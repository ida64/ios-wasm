mod gl;
use gl::{Discard, Late, Parking, Threads};
use n42_core::boot::{self, Handoff};
use n42_core::bus::Ram;
use n42_core::cpu::CpuState;
use n42_core::firmware::{devicetree::Node, img3, macho};
use n42_core::machine::{self, Button, CORES, Clock, Machine, ResetReason, RunExit, SHUT_DOWN_TIME, TouchPhase};
use n42_core::dev::{display::{self, Csc, Frame}, usb_net::Cable};
use n42_net::Router;
use n42_core::storage::hfs::{Kind, Volume};
use n42_core::storage::gpt::{Gpt, SubRange};
use n42_core::storage::overlay::{CompositeDisk, DISK_BYTES, FileLog, Layout, LogHost, Opening, Overlay, SYSTEM_ROOM};
use n42_core::storage::setup::{self, GuestFiles, Logs, Opened, Step};
use n42_core::storage::{IoError, ReadAt, WriteAt, prepare, udif::Udif, zip::Zip};
use std::collections::{BTreeMap, VecDeque};
use std::io::{Read, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::{Arc, Mutex, atomic::{AtomicBool, AtomicU32, Ordering::Relaxed}};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use std::{env, fs, process::ExitCode};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn show(v: &[u8]) -> String {
    let text = v.strip_suffix(&[0]).unwrap_or(v);
    if text.len() > 1 && text.iter().all(|b| (0x20..0x7f).contains(b) || *b == 0) && text[0] != 0 {
        return format!("{:?}", String::from_utf8_lossy(text));
    }
    if v.len() % 4 == 0 && v.len() <= 256 {
        return v.chunks(4).map(|c| format!("{:#x}", u32::from_le_bytes(c.try_into().unwrap()))).collect::<Vec<_>>().join(" ");
    }
    format!("<{} bytes>", v.len())
}
fn dump(n: &Node, path: &str) {
    let path = format!("{path}/{}", n.name());
    println!("{path}");
    for p in &n.properties { println!("  {}{} = {}", p.name, if p.placeholder { " (bootloader)" } else { "" }, show(&p.value)) }
    for c in &n.children { dump(c, &path) }
}
struct HostFile { file: fs::File, len: u64 }
impl HostFile {
    fn open(path: &str) -> Res<Self> {
        let file = fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let len = file.metadata()?.len();
        Ok(Self { file, len })
    }
}
impl ReadAt for HostFile {
    fn len(&self) -> u64 { self.len }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        self.file.read_exact_at(out, offset).map_err(|e| IoError::Host(e.to_string()))
    }
}

/// Changes that are forgotten when the program ends.
#[derive(Default)]
struct MemoryLog(Mutex<Vec<u8>>);
impl LogHost for MemoryLog {
    fn len(&self) -> u64 { self.0.lock().unwrap().len() as u64 }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        let log = self.0.lock().unwrap();
        let from = log.get(offset as usize..).and_then(|l| l.get(..out.len())).ok_or(IoError::OutOfRange)?;
        out.copy_from_slice(from);
        Ok(())
    }
    fn append(&self, data: &[u8]) -> Result<(), IoError> { self.0.lock().unwrap().extend_from_slice(data); Ok(()) }
    fn truncate(&self, len: u64) -> Result<(), IoError> { self.0.lock().unwrap().truncate(len as usize); Ok(()) }
    fn flush(&self) -> Result<(), IoError> { Ok(()) }
}
/// The log of changes `name` in the state directory, or in memory without one.
fn change_log(state: Option<&str>, name: &str) -> Res<Arc<dyn LogHost>> {
    let Some(dir) = state else { return Ok(Arc::new(MemoryLog::default())) };
    fs::create_dir_all(dir)?;
    Ok(Arc::new(FileLog::open(&Path::new(dir).join(name))?))
}
fn io(e: IoError) -> String { format!("{e:?}") }
/// The disk of the user's root image under the log of changes.
fn root_disk(zip: &Zip, log: Arc<dyn LogHost>) -> Res<(Arc<Overlay>, Layout)> {
    let entry = zip.find(ROOT_IMAGE).ok_or_else(|| format!("no {ROOT_IMAGE} in the restore image"))?;
    let image: Arc<dyn ReadAt> = Arc::new(Udif::open(Arc::new(zip.open_entry(entry).map_err(io)?)).map_err(io)?);
    let table = Gpt::read(&*image).map_err(io)?;
    let system = table.find_hfsx(&*image).map_err(io)?;
    let volume = SubRange::new(image.clone(), system.start, system.len).map_err(io)?;
    let base = CompositeDisk::new(Arc::new(volume), DISK_BYTES, SYSTEM_ROOM).map_err(io)?;
    let (id, layout, room) = (base.id(), base.layout(), base.room());
    Ok((Arc::new(Opening::new(Arc::new(base), id, log).with_room(room).run().map_err(io)?), layout))
}
/// Local files are always ready, so the preparation never has to wait.
struct Console;
impl setup::Host for Console {
    fn wait(&self, _: u32) {}
    fn progress(&self, _: Step, _: u32) {}
    fn note(&self, line: &str) { eprintln!("[host] {line}") }
}
/// A program of ours for the system volume; the disk is prepared without it if it was not built.
fn guest_file(dir: &Path, name: &str) -> Res<Option<Vec<u8>>> {
    let path = dir.join(name);
    match fs::read(&path) {
        Ok(data) => Ok(Some(data)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => { eprintln!("[host] no {}, booting without it", path.display()); Ok(None) }
        Err(e) => Err(format!("{}: {e}", path.display()).into()),
    }
}
const ROOT_IMAGE: &str = "058-74968-065.dmg";
const MAX_MEMBER: usize = 64 << 20;
const SLICE: u64 = 1_000_000;
/// Time between two reports of who used the processor.
const REPORT: Duration = Duration::from_secs(30);

#[derive(Default)]
struct BootOptions { args: Option<String>, log: Option<String>, state: Option<String>, limit: Option<u64>, seed: Option<u8>, until: Option<String>, guest: Option<String>, screenshot: Option<String>, screens: Option<String>, processes: bool, lockstep: bool, no_gpu: bool,
    /// Plug in the network adapter. The guest gets an address, but there is no internet behind it.
    network: bool,
    /// Mark the emulated phone as activated, on the saved data volume only.
    activated: bool,
    /// Uncompressed ustar archive to install from Saurik's repository.
    cydia: Option<String>,
    /// File with input for the guest; see `Control`.
    control: Option<String>,
    /// Print the user stacks of this process, sampled every `SLICE` instructions.
    profile: Option<String>,
    /// Stop a minute after the last process of this name has ended.
    until_end: Option<String>,
    /// Host time per boot.
    seconds: Option<u64>,
    /// How often to start again when the guest asks for a restart.
    restarts: Option<u32> }
fn boot_options(mut rest: &[&str]) -> Res<BootOptions> {
    let mut o = BootOptions::default();
    while let [name, tail @ ..] = rest {
        match *name {
            "--processes" => { o.processes = true; rest = tail; continue }
            "--activated" => { o.activated = true; rest = tail; continue }
            "--network" => { o.network = true; rest = tail; continue }
            "--no-gpu" => { o.no_gpu = true; rest = tail; continue }
            "--lockstep" => { o.lockstep = true; rest = tail; continue }
            _ => {}
        }
        let [value, tail @ ..] = tail else { return Err(format!("{name} needs a value").into()) };
        match *name {
            "--args" => o.args = Some(value.to_string()),
            "--log" => o.log = Some(value.to_string()),
            "--state" => o.state = Some(value.to_string()),
            "--limit" => o.limit = Some(value.parse()?),
            "--screenshot" => o.screenshot = Some(value.to_string()),
            "--screens" => o.screens = Some(value.to_string()),
            "--guest" => o.guest = Some(value.to_string()),
            "--cydia" => o.cydia = Some(value.to_string()),
            "--profile" => o.profile = Some(value.to_string()),
            "--control" => o.control = Some(value.to_string()),
            "--seconds" => o.seconds = Some(value.parse()?),
            "--restarts" => o.restarts = Some(value.parse()?),
            "--until-end" => o.until_end = Some(value.to_string()),
            "--until" => o.until = Some(value.to_string()),
            "--seed" => o.seed = Some(value.parse()?),
            _ => return Err(format!("unknown option {name}").into()),
        }
        rest = tail;
    }
    Ok(o)
}
/// Runs the machine without a display. Only bytes the guest sent to its console UART go to
/// stdout and to the log file; everything the host has to say goes to stderr.
fn boot(ipsw: &str, o: BootOptions) -> Res<()> {
    let mut entropy = [0; 72];
    match o.seed {
        Some(seed) => entropy = [seed; 72],
        None => fs::File::open("/dev/urandom")?.read_exact(&mut entropy)?,
    }
    let (seed, nonce) = entropy.split_first_chunk().unwrap();
    let mut config = boot::Config::new(*seed, u64::from_le_bytes(nonce.try_into()?));
    if let Some(args) = &o.args { config.command_line = args.clone() }

    let started = Instant::now();
    // A repeatable run needs a repeatable calendar too.
    let unix_time = if o.seed.is_some() { 1_500_000_000 } else { SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs() as u32 };
    let state = |name| change_log(o.state.as_deref(), name);
    let logs = Logs { disk: state("disk.log")?, flash: state("nand.log")?, index: state("index.log")?, plan: state("plan.log")? };
    let guest = Path::new(o.guest.as_deref().unwrap_or("target/guest"));
    let first_boot = guest_file(guest, "HorizonSetup")?;
    let opengles = guest_file(guest, "OpenGLES")?;
    let cydia = o.cydia.as_deref().map(fs::read).transpose()?;
    let files = GuestFiles { first_boot: first_boot.as_deref(), opengles: opengles.as_deref(), cydia: cydia.as_deref(), activated: o.activated, timezone: None };
    let Opened { kernel, tree, disk, layout, flash } =
        setup::open(Arc::new(HostFile::open(ipsw)?), &logs, &files, config.boot_nonce.to_le_bytes(), unix_time, &Console)?;
    eprintln!("[host] storage ready after {:.1} s", started.elapsed().as_secs_f64());
    eprintln!("[host] boot-args: {}", config.command_line);

    let mut log = o.log.as_ref().map(fs::File::create).transpose()?;
    let mut restarts = o.restarts.unwrap_or(0);
    loop {
        let host = Instant::now();
        let parking = Arc::new(Parking::default());
        let mut machine = Machine::new(machine::Config {
            gl: Some(Box::new(Threads(parking.clone()))),
            clock: if o.lockstep { Clock::Virtual } else { Clock::Host(Box::new(move || host.elapsed().as_nanos() as u64)) },
            disk: Some(disk.clone()), nand: Some(flash.clone()), network: o.network.then(network), unix_time, ecid: config.ecid, ..Default::default()
        }).map_err(io)?;
        let gpu = Arc::new(AtomicBool::new(!o.no_gpu));
        if o.no_gpu && let Some(gl) = machine.gl().cloned() { machine.set_hypercall(Box::new(Late { gl, on: gpu.clone() })) }
        let handoff = boot::load(&machine.ram, &kernel, tree.clone(), &config)?;
        eprintln!("[host] {handoff:#x?}");
        machine.set_framebuffer(handoff.framebuffer);
        machine.boot(|cpu: &mut CpuState| handoff.enter(cpu));
        run_machine(&machine, &handoff, &o, log.as_mut(), &parking, &gpu)?;
        let data = SubRange::new(disk.clone(), layout.data_start, layout.data_len).map_err(io)?;
        match prepare::drop_drawings(Arc::new(data), unix_time) {
            Ok(n) => eprintln!("[host] deleted {n} images that the guest drew without a GPU"),
            Err(e) => eprintln!("[host] images that the guest drew without a GPU stay on the data volume: {e:?}"),
        }
        disk.flush().and_then(|()| flash.flush()).map_err(io)?;
        if machine.reset_reason() != Some(ResetReason::Restart) || restarts == 0 { return Ok(()) }
        restarts -= 1;
        eprintln!("[host] restarting");
        // The kernel wants fresh entropy for every boot.
        for b in &mut config.random_seed { *b = b.wrapping_mul(5).wrapping_add(1) }
    }
}
/// A cable to a router that prints a line for every frame from the guest.
fn network() -> Arc<Cable> {
    let cable = Arc::new(Cable::new(|_| {}));
    // Ends with the machine, which holds the other reference.
    let end = Arc::downgrade(&cable);
    std::thread::spawn(move || {
        let started = Instant::now();
        let now = || started.elapsed().as_secs_f64() * 1000.0;
        let mut router = Router::new(0, now());
        while let Some(cable) = end.upgrade() {
            while let Some(frame) = cable.receive() {
                eprintln!("[network] {} bytes to {:02x?}, type {:02x?}", frame.len(), &frame[..6], &frame[12..14]);
                router.frame(frame);
            }
            router.poll(now());
            while let Some(frame) = router.next_frame() { cable.send(&frame); }
            std::thread::sleep(Duration::from_millis(2));
        }
    });
    cable
}
/// Runs until the machine or a limit ends it, then reports the state.
fn run_machine(machine: &Machine, handoff: &Handoff, o: &BootOptions, log: Option<&mut fs::File>, parking: &Parking, gpu: &AtomicBool) -> Res<()> {
    let started = Instant::now();
    let ended = AtomicBool::new(false);
    let profile = o.processes.then(|| Profile::new(handoff, o.profile.as_deref()));
    let watched = std::thread::scope(|threads| {
        if let Some(gl) = machine.gl() {
            let ended = &ended;
            threads.spawn(move || {
                let mut gpu = Discard::new(gl, parking);
                while !ended.load(Relaxed) { gpu.run() }
                gpu.report();
            });
        }
        let watched = if o.lockstep { watch(machine, handoff, o, log, gpu, || machine.run_lockstep(SLICE)) } else {
            for core in 0..CORES {
                let profile = profile.as_ref();
                threads.spawn(move || while matches!(machine.run(core, SLICE, None), RunExit::Budget | RunExit::Idle) {
                    if let Some(p) = profile { p.sample(machine, core) }
                });
            }
            threads.spawn(|| loop {
                machine.run_devices();
                if matches!(machine.wait_devices(10_000_000), RunExit::Stopped | RunExit::Reset) { break }
            });
            let mut due = Instant::now() + REPORT;
            let watched = watch(machine, handoff, o, log, gpu, || {
                std::thread::sleep(Duration::from_millis(20));
                if let Some(p) = &profile && Instant::now() >= due {
                    p.report(machine);
                    due += REPORT;
                }
                if machine.reset_reason().is_some() { RunExit::Reset } else { RunExit::Budget }
            });
            machine.stop();
            watched
        };
        ended.store(true, Relaxed);
        watched
    });
    let (stop, total) = watched?;
    if let Some(p) = &profile { p.report(machine) }
    eprintln!("\n[host] stopped: {stop}; reset reason {:?}", machine.reset_reason());
    eprintln!("[host] {total} bytes of serial output, guest time {:.3} s, host time {:.1} s",
        machine.now() as f64 / 24e6, started.elapsed().as_secs_f64());
    for core in 0..CORES {
        let c = machine.cpu(core);
        eprintln!("[host] core {core}: {} instructions, next pc {:#010x}, lr {:#010x}, sp {:#010x}, cpsr {:#010x} ({}{})",
            machine.instructions(core), c.next_pc, c.r[14], c.r[13], c.cpsr, mode(c.cpsr), if c.thumb() { ", Thumb" } else { "" });
        eprintln!("[host]   dfsr {:#x} dfar {:#010x} ifsr {:#x} ifar {:#010x}", c.cp15.dfsr, c.cp15.dfar, c.cp15.ifsr, c.cp15.ifar);
    }
    report_display(machine, o.screenshot.as_deref())?;
    for line in machine.diagnostics() { eprintln!("[host] {line}") }
    Ok(())
}
/// Passes on the serial output while `advance` runs the machine. Returns why it ended and the
/// number of bytes the guest printed.
fn watch(machine: &Machine, handoff: &Handoff, o: &BootOptions, mut log: Option<&mut fs::File>, gpu: &AtomicBool, mut advance: impl FnMut() -> RunExit) -> Res<(String, usize)> {
    let started = Instant::now();
    let (mut serial, mut total, mut text) = (Vec::new(), 0, Vec::new());
    let mut processes = Processes::new(handoff);
    let (mut seen, mut gone, mut asked) = (false, None, None::<Instant>);
    let mut control = o.control.as_deref().map(|file| Control { file, gpu, read: 0, due: VecDeque::new() });
    let mut screens = o.screens.as_deref().map(|prefix| Screens { prefix, count: 0, last: Vec::new(), due: started });
    for round in 1u64.. {
        let exit = advance();
        machine.take_serial(&mut serial);
        if !serial.is_empty() {
            total += serial.len();
            let mut out = std::io::stdout().lock();
            out.write_all(&serial)?;
            out.flush()?;
            if let Some(f) = &mut log { f.write_all(&serial)? }
            if let Some(wanted) = &o.until {
                text.extend_from_slice(&serial);
                if text.windows(wanted.len().max(1)).any(|w| w == wanted.as_bytes()) { return Ok((format!("printed {wanted:?}"), total)) }
                text.drain(..text.len().saturating_sub(wanted.len()));
            }
            serial.clear();
        }
        if (o.processes || o.until_end.is_some()) && round.is_multiple_of(4) { processes.update(machine) }
        if let Some(s) = &mut screens { s.update(machine)? }
        if let Some(c) = &mut control && c.update(machine) {
            if asked.is_some() || !machine.shut_down() { return Ok(("asked to stop".into(), total)) }
            eprintln!("[host] {:.3} s: asked the guest to switch itself off", machine.now() as f64 / 24e6);
            asked = Some(Instant::now());
        }
        if asked.is_some_and(|at| at.elapsed() >= SHUT_DOWN_TIME) { return Ok(("the guest did not switch itself off".into(), total)) }
        if let Some(name) = &o.until_end {
            if processes.known.values().any(|(_, n)| n.starts_with(name.as_str())) { seen = true; gone = None }
            else if seen && gone.get_or_insert_with(Instant::now).elapsed() > Duration::from_secs(60) { return Ok((format!("{name} ended"), total)) }
        }
        if exit != RunExit::Budget { return Ok((format!("{exit:?}"), total)) }
        if o.limit.is_some_and(|l| instructions(machine) >= l) { return Ok(("instruction limit".into(), total)) }
        if o.seconds.is_some_and(|s| started.elapsed().as_secs() >= s) { return Ok(("time limit".into(), total)) }
    }
    unreachable!()
}
/// Executed by all cores so far.
fn instructions(machine: &Machine) -> u64 { (0..CORES).map(|c| machine.instructions(c)).sum() }

/// Follows the kernel's process table, for a timeline. The addresses and offsets hold for this
/// kernel only: `proc_name` 0x8027d558 (hash table), `proc_pid`, `proc_ppid`, `proc_selfname`.
struct Processes { table: u32, known: BTreeMap<u32, (u32, String)> }
impl Processes {
    /// The kernel's own translation table follows the 16 KiB one it starts with.
    fn new(handoff: &Handoff) -> Self { Self { table: handoff.top_of_kernel_data + 0x4000, known: BTreeMap::new() } }
    const HASH_MASK: u32 = 0x8045_0980;
    const HASH_TABLE: u32 = 0x8045_0984;
    fn read<const N: usize>(ram: &Ram, table: u32, va: u32) -> Option<[u8; N]> { Self::read_in(ram, table & !0x3fff, va) }
    /// Name and pid of the process that `cpu` runs: thread, its task, the task's process, as in
    /// current_proc 0x802f3762. `table` is the kernel's.
    fn current(ram: &Ram, table: u32, cpu: &CpuState) -> Option<(String, u32)> {
        let word = |va| Self::read(ram, table, va).map(u32::from_le_bytes);
        let proc = word(word(cpu.cp15.tpidrprw.wrapping_add(0x264))?.wrapping_add(0x22c))?;
        let name = Self::read::<16>(ram, table, proc.wrapping_add(0x180))?;
        Some((String::from_utf8_lossy(name.split(|b| *b == 0).next().unwrap_or(&[])).into_owned(), word(proc.wrapping_add(8))?))
    }
    fn read_in<const N: usize>(ram: &Ram, table: u32, va: u32) -> Option<[u8; N]> {
        let first = ram.read_u32(table + (va >> 20) * 4)?;
        let pa = match first & 3 {
            1 => {
                let second = ram.read_u32((first & !0x3ff) + (va >> 12 & 0xff) * 4)?;
                if second & 2 == 0 { return None }
                second & !0xfff | va & 0xfff
            }
            2 | 3 => first & !0xf_ffff | va & 0xf_ffff,
            _ => return None,
        };
        let mut out = [0; N];
        ram.read(pa, &mut out).then_some(out)
    }
    /// All processes as pid, parent and name; `None` while the table does not exist or is changing.
    fn list(&self, machine: &Machine) -> Option<BTreeMap<u32, (u32, String)>> {
        let table = self.table;
        let word = |va| Self::read(&machine.ram, table, va).map(u32::from_le_bytes);
        let (mask, heads) = (word(Self::HASH_MASK)?, word(Self::HASH_TABLE)?);
        if heads == 0 || mask > 0xffff { return None }
        let (mut found, mut steps) = (BTreeMap::new(), 0);
        for slot in 0..=mask {
            let mut proc = word(heads.checked_add(slot * 4)?)?;
            while proc != 0 {
                steps += 1;
                if proc > 0xffff_0000 || steps > 4096 { return None }
                let name = Self::read::<16>(&machine.ram, table, proc + 0x180)?;
                let name = String::from_utf8_lossy(name.split(|b| *b == 0).next().unwrap_or(&[])).into_owned();
                found.insert(word(proc + 8)?, (word(proc + 0x14)?, name));
                proc = word(proc + 0x6c)?;
            }
        }
        Some(found)
    }
    fn update(&mut self, machine: &Machine) {
        let Some(now) = self.list(machine) else { return };
        let ran = instructions(machine);
        let stamp = format!("{:9.3} s {:7} M", machine.now() as f64 / 24e6, ran / 1_000_000);
        for (pid, (parent, name)) in &now {
            if self.known.get(pid).is_none_or(|(_, old)| old != name) { eprintln!("[proc] {stamp}  {pid} {name} (parent {parent})") }
        }
        for (pid, (_, name)) in self.known.iter().filter(|(pid, _)| !now.contains_key(pid)) { eprintln!("[proc] {stamp}  {pid} {name} ended") }
        self.known = now;
    }
}

/// Which process each core was in after every slice of instructions, as a share of the CPU time.
struct Profile<'a> { table: u32, wanted: Option<&'a str>, time: Mutex<BTreeMap<(u32, String), [u64; 2]>>, cache: AtomicU32 }
impl<'a> Profile<'a> {
    fn new(handoff: &Handoff, wanted: Option<&'a str>) -> Self {
        Self { table: Processes::new(handoff).table, wanted, time: Mutex::default(), cache: AtomicU32::new(0) }
    }
    /// Called by the core's own thread between two slices.
    fn sample(&self, machine: &Machine, core: usize) {
        let cpu = machine.cpu(core);
        let Some((name, pid)) = Processes::current(&machine.ram, self.table, &cpu) else { return };
        let user = cpu.cpsr & 0x1f == 0x10;
        if self.wanted.is_some_and(|w| name.starts_with(w)) {
            if user { self.stack(machine, &cpu) } else { eprintln!("[kernel] {:x} {:x}", cpu.next_pc, cpu.r[14]) }
        }
        self.time.lock().unwrap().entry((pid, name)).or_default()[!user as usize] += 1;
    }
    /// Prints the return addresses of a user thread, relative to the shared cache.
    fn stack(&self, machine: &Machine, cpu: &CpuState) {
        let n = cpu.cp15.ttbcr & 7;
        let table = cpu.cp15.ttbr0 & !((0x4000 >> n) - 1);
        let mut base = self.cache.load(Relaxed);
        if base == 0 {
            let found = (0x1a00_0000u32..0x3000_0000).step_by(0x4000).find(|va| Processes::read_in(&machine.ram, table, *va) == Some(*b"dyld_v1 "));
            let Some(va) = found else { return };
            self.cache.store(va, Relaxed);
            eprintln!("[stack] shared cache at {va:#x}");
            base = va;
        }
        let mut frames = vec![cpu.next_pc, cpu.r[14]];
        let mut fp = cpu.r[7];
        while frames.len() < 24 && let (Some(next), Some(lr)) = (Processes::read_in(&machine.ram, table, fp), Processes::read_in(&machine.ram, table, fp.wrapping_add(4))) {
            frames.push(u32::from_le_bytes(lr));
            let next = u32::from_le_bytes(next);
            if next <= fp { break }
            fp = next;
        }
        let text: Vec<_> = frames.iter().map(|f| if *f >= base { format!("+{:x}", f - base) } else { format!("{f:x}") }).collect();
        eprintln!("[stack] {}", text.join(" "));
    }
    /// Prints the shares since the last report.
    fn report(&self, machine: &Machine) {
        let time = std::mem::take(&mut *self.time.lock().unwrap());
        let total: u64 = time.values().flatten().sum();
        eprintln!("[cpu] until {:.0} s: {total} million instructions", machine.now() as f64 / 24e6);
        let mut rows: Vec<_> = time.iter().collect();
        rows.sort_by_key(|(_, t)| std::cmp::Reverse(t[0] + t[1]));
        for ((pid, name), [user, kernel]) in rows.into_iter().take(16) {
            eprintln!("[cpu] {:5.1} %  user {user:6}  kernel {kernel:6}  {pid} {name}", (user + kernel) as f64 * 100.0 / total as f64);
        }
    }
}

/// Input for the guest, from lines that are appended to a file during the run. Times are in milliseconds:
/// `tap X Y`, `swipe X0 Y0 X1 Y1 TIME`, `press BUTTON TIME` (home, power, up, down), `gpu` (ends --no-gpu),
/// `stop` (lets the guest switch itself off; a second one ends the run at once).
struct Control<'a> { file: &'a str, gpu: &'a AtomicBool, read: usize, due: VecDeque<(Instant, Input)> }
enum Input { Touch(TouchPhase, u16, u16), Button(Button, bool), Gpu, Stop }
impl Control<'_> {
    /// Returns true once the run should end.
    fn update(&mut self, machine: &Machine) -> bool {
        // The file may appear later.
        let text = fs::read_to_string(self.file).unwrap_or_default();
        while let Some(line) = text.get(self.read..).and_then(|t| t.split_once('\n')).map(|(line, _)| line) {
            self.read += line.len() + 1;
            if self.queue(line).is_none() { eprintln!("[host] not understood: {line:?}") }
        }
        while self.due.front().is_some_and(|(at, _)| *at <= Instant::now()) {
            match self.due.pop_front().unwrap().1 {
                Input::Touch(phase, x, y) => if !machine.touch(0, phase, x, y) { eprintln!("[host] the guest does not take the touch at {x},{y}") },
                Input::Button(button, down) => machine.button(button, down),
                Input::Gpu => { self.gpu.store(true, Relaxed); eprintln!("[host] {:.3} s: the GPU is there now", machine.now() as f64 / 24e6) }
                Input::Stop => return true,
            }
        }
        false
    }
    fn queue(&mut self, line: &str) -> Option<()> {
        let mut at = self.due.back().map_or_else(Instant::now, |(at, _)| *at + Duration::from_millis(100));
        let words: Vec<_> = line.split_whitespace().collect();
        let n = |i: usize| words.get(i)?.parse::<u16>().ok();
        let step = Duration::from_millis(20);
        match *words.first()? {
            "gpu" => self.due.push_back((at, Input::Gpu)),
            "stop" => self.due.push_back((at, Input::Stop)),
            "tap" => {
                self.due.push_back((at, Input::Touch(TouchPhase::Down, n(1)?, n(2)?)));
                self.due.push_back((at + step * 5, Input::Touch(TouchPhase::Up, n(1)?, n(2)?)));
            }
            "swipe" => {
                let (from, to) = ((n(1)?, n(2)?), (n(3)?, n(4)?));
                let steps = i32::from(n(5)?) / 20 + 1;
                let between = |a: u16, b: u16, i: i32| (i32::from(a) + (i32::from(b) - i32::from(a)) * i / steps) as u16;
                self.due.push_back((at, Input::Touch(TouchPhase::Down, from.0, from.1)));
                for i in 1..=steps {
                    at += step;
                    self.due.push_back((at, Input::Touch(TouchPhase::Move, between(from.0, to.0, i), between(from.1, to.1, i))));
                }
                self.due.push_back((at + step, Input::Touch(TouchPhase::Up, to.0, to.1)));
            }
            "press" => {
                let button = |down| Some(Input::Button(match *words.get(1)? {
                    "home" => Button::Home, "power" => Button::Power, "up" => Button::VolumeUp, "down" => Button::VolumeDown, _ => return None,
                }, down));
                let time = Duration::from_millis(n(2)?.into());
                self.due.push_back((at, button(true)?));
                self.due.push_back((at + time, button(false)?));
            }
            _ => return None,
        }
        Some(())
    }
}

/// Copies files and directories out of the data volume, whose root is /private/var in the guest.
fn copy_files(ipsw: &str, state: &str, from: &str, to: &str) -> Res<()> {
    let zip = Zip::open(Arc::new(HostFile::open(ipsw)?)).map_err(io)?;
    let (disk, l) = root_disk(&zip, change_log(Some(state), "disk.log")?)?;
    let mut volume = Volume::open(Arc::new(SubRange::new(disk, l.data_start, l.data_len).map_err(io)?), 0).map_err(io)?;
    let start = volume.stat(from).map_err(io)?.ok_or_else(|| format!("no {from} on the data volume"))?;
    let mut queue = vec![(start, Path::new(to).to_path_buf())];
    while let Some((entry, place)) = queue.pop() {
        match entry.kind {
            Kind::Directory => {
                fs::create_dir_all(&place)?;
                for e in volume.list(&entry).map_err(io)? {
                    // Names come from the guest and must stay inside `to`.
                    let name = e.name.replace(['/', '\0'], ":");
                    if name != "." && name != ".." { queue.push((e, place.join(name))) }
                }
            }
            Kind::File => match volume.read(&entry, MAX_MEMBER) {
                Ok(data) => { fs::write(&place, data)?; println!("{}", place.display()) }
                Err(e) => eprintln!("{}: {}", place.display(), io(e)),
            },
            Kind::Symlink | Kind::Other => {}
        }
    }
    Ok(())
}

/// Says what is on screen and saves it as a BMP file.
fn report_display(machine: &Machine, file: Option<&str>) -> Res<()> {
    let Some(frame) = machine.scanout() else { eprintln!("[host] display off"); return Ok(()) };
    eprintln!("[host] display {}x{}, sequence {}, {} vsyncs", frame.width, frame.height, frame.sequence, machine.display_output().vsyncs());
    for l in frame.layers.iter().flatten() {
        eprintln!("[host]   {:?} {:?} {:?} at {:?}, base {:#x}, stride {}, alpha {}", l.kind, l.format, l.blend, l.dest, l.planes[0].base, l.planes[0].stride, l.alpha);
    }
    if frame.csc != Csc::IDENTITY { eprintln!("[host]   colour matrix {:?}", frame.csc) }
    match &frame.gamma {
        None => eprintln!("[host]   no gamma table"),
        Some(g) => for channel in 0..3 {
            let curve: Vec<_> = (0..16).map(|i| (i * 64, g.apply(channel, i * 64))).filter(|(from, to)| from != to).collect();
            eprintln!("[host]   gamma {channel}: differs from identity at {curve:?}");
        },
    }
    if let Some(file) = file { save_picture(file, &frame, &picture(machine, &frame)?)? }
    Ok(())
}
/// The frame as the panel shows it, four bytes per pixel.
fn picture(machine: &Machine, frame: &Frame) -> Res<Vec<u8>> {
    let mut rgba = vec![0; frame.width as usize * frame.height as usize * 4];
    if !display::compose(frame, &machine.ram, &mut rgba) { return Err("the picture could not be composed".into()) }
    Ok(rgba)
}
fn save_picture(file: &str, frame: &Frame, rgba: &[u8]) -> Res<()> {
    let mut bmp = b"BM".to_vec();
    for v in [54 + rgba.len() as u32, 0, 54, 40, frame.width, frame.height.wrapping_neg(), 32 << 16 | 1, 0, 0, 0, 0, 0, 0] { bmp.extend(v.to_le_bytes()) }
    bmp.extend(rgba.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0], 0]));
    Ok(fs::write(file, bmp)?)
}
/// Saves a picture whenever more than 1 % of the pixels differ from the last one saved.
struct Screens<'a> { prefix: &'a str, count: u32, last: Vec<u8>, due: Instant }
impl Screens<'_> {
    fn update(&mut self, machine: &Machine) -> Res<()> {
        if Instant::now() < self.due { return Ok(()) }
        self.due = Instant::now() + Duration::from_secs(1);
        let Some(frame) = machine.scanout() else { return Ok(()) };
        let rgba = picture(machine, &frame)?;
        let changed = rgba.chunks_exact(4).zip(self.last.chunks_exact(4)).filter(|(a, b)| a != b).count();
        if self.last.len() == rgba.len() && changed <= rgba.len() / 400 { return Ok(()) }
        self.count += 1;
        let file = format!("{}-{:02}.bmp", self.prefix, self.count);
        eprintln!("[host] {:.3} s: new picture {file}, sequence {}", machine.now() as f64 / 24e6, frame.sequence);
        save_picture(&file, &frame, &rgba)?;
        self.last = rgba;
        Ok(())
    }
}
fn mode(cpsr: u32) -> &'static str {
    match cpsr & 0x1f {
        0x10 => "user", 0x11 => "FIQ", 0x12 => "IRQ", 0x13 => "supervisor", 0x17 => "abort", 0x1b => "undefined", 0x1f => "system",
        _ => "invalid mode",
    }
}
fn run() -> Res<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["dt", file] => dump(&Node::parse(img3::data(&fs::read(file)?)?)?, ""),
        ["kernel", file, out] => {
            let image = fs::read(file)?;
            println!("encrypted: {}", img3::tag(&image, b"KBAG")?.is_some());
            let kernel = boot::unpack_kernel(&image)?;
            let m = macho::parse(&kernel)?;
            println!("entry {:#x}", m.entry);
            for s in &m.segments { println!("{:<18} va {:#010x}+{:#09x} file {:#09x}+{:#09x}", s.name, s.vmaddr, s.vmsize, s.fileoff, s.filesize) }
            fs::write(out, kernel)?;
        }
        ["files", ipsw, state, from, to] => copy_files(ipsw, state, from, to)?,
        ["boot", ipsw, ref rest @ ..] => boot(ipsw, boot_options(rest)?)?,
        _ => return Err("usage: n42-cli dt <img3> | kernel <img3> <out> | boot <ipsw> [--args LINE] [--log FILE] [--screenshot FILE.bmp] [--screens PREFIX] [--state DIR] [--guest DIR] [--limit INSTRUCTIONS] [--until TEXT] [--until-end PROCESS] [--seconds N] [--restarts N] [--processes] [--profile PROCESS] [--lockstep] [--no-gpu] [--activated] [--network] [--control FILE] [--seed N]\n       n42-cli files <ipsw> <state-dir> <path-on-data-volume> <out>".into()),
    }
    Ok(())
}
fn main() -> ExitCode {
    match run() { Ok(()) => ExitCode::SUCCESS, Err(e) => { eprintln!("error: {e}"); ExitCode::FAILURE } }
}
