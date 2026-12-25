//! Runs the machine with the JIT in node, without a browser: scripts/jit-lab.mjs is the other half.
//! Generated code needs a wasm engine, so the native command line cannot do this.
#![cfg(target_arch = "wasm32")]
use n42_core::boot;
use n42_core::cpu::CpuState;
use n42_core::jit::cache::{self, CodeCache};
use n42_core::jit::emit::JitCpu;
use n42_core::machine::{self, BlockEngine, CORES, Clock, Machine, RunExit};
use n42_core::storage::overlay::LogHost;
use n42_core::storage::setup::{self, GuestFiles, Logs};
use n42_core::storage::{IoError, ReadAt};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

#[path = "../../web/src/jit_host.rs"]
mod jit_host;
use jit_host::{JsHost, Runner, Translator};

mod host {
    #[link(wasm_import_module = "lab")]
    unsafe extern "C" {
        /// Size of an input file; negative if there is none.
        pub fn size(file: u32) -> f64;
        pub fn read(file: u32, offset: f64, out: *mut u8, len: usize) -> u32;
        /// Milliseconds.
        pub fn now() -> f64;
        /// Stream 0 is the host's log, 1 the guest's console.
        pub fn write(stream: u32, text: *const u8, len: usize);
    }
}
fn log(text: &str) {
    // SAFETY: the host only reads the text during the call.
    unsafe { host::write(0, text.as_ptr(), text.len()) }
}
// SAFETY: no arguments.
fn now() -> f64 { unsafe { host::now() } }

// Input files, in the order of the script's list.
const IPSW: u32 = 0;
const FIRST_BOOT: u32 = 1;
const PROGRAM: u32 = 2;

struct File { id: u32, len: u64 }
impl File {
    fn open(id: u32) -> Option<Self> {
        // SAFETY: plain values.
        let len = unsafe { host::size(id) };
        (len >= 0.0).then_some(Self { id, len: len as u64 })
    }
    fn all(&self) -> Result<Vec<u8>, String> {
        let mut data = vec![0; self.len as usize];
        self.read_at(0, &mut data).map_err(io)?;
        Ok(data)
    }
}
impl ReadAt for File {
    fn len(&self) -> u64 { self.len }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        if offset.checked_add(out.len() as u64).is_none_or(|end| end > self.len) { return Err(IoError::OutOfRange) }
        // SAFETY: the host writes `out.len()` bytes to `out`.
        match unsafe { host::read(self.id, offset as f64, out.as_mut_ptr(), out.len()) } { 1 => Ok(()), _ => Err(IoError::Host("read".into())) }
    }
}
/// Changes that are forgotten at the end. In pieces, because growing one buffer would need twice its size.
#[derive(Default)]
struct MemoryLog(Mutex<(u64, Vec<Box<[u8]>>)>);
const PIECE: usize = 1 << 20;
impl MemoryLog {
    /// Calls `f` with the parts of `at..at + len`, which must exist, and their offsets in the range.
    fn parts(log: &mut [Box<[u8]>], at: u64, len: usize, mut f: impl FnMut(&mut [u8], usize)) {
        let mut done = 0;
        while done < len {
            let from = at as usize + done;
            let part = &mut log[from / PIECE][from % PIECE..];
            let n = part.len().min(len - done);
            f(&mut part[..n], done);
            done += n;
        }
    }
}
impl LogHost for MemoryLog {
    fn len(&self) -> u64 { self.0.lock().unwrap().0 }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        let log = &mut *self.0.lock().unwrap();
        if offset.checked_add(out.len() as u64).is_none_or(|end| end > log.0) { return Err(IoError::OutOfRange) }
        Self::parts(&mut log.1, offset, out.len(), |part, i| out[i..i + part.len()].copy_from_slice(part));
        Ok(())
    }
    fn append(&self, data: &[u8]) -> Result<(), IoError> {
        let log = &mut *self.0.lock().unwrap();
        let (at, end) = (log.0, log.0 + data.len() as u64);
        while ((log.1.len() * PIECE) as u64) < end { log.1.push(vec![0; PIECE].into()) }
        Self::parts(&mut log.1, at, data.len(), |part, i| part.copy_from_slice(&data[i..i + part.len()]));
        log.0 = end;
        Ok(())
    }
    fn truncate(&self, len: u64) -> Result<(), IoError> {
        let log = &mut *self.0.lock().unwrap();
        log.0 = log.0.min(len);
        log.1.truncate((log.0 as usize).div_ceil(PIECE));
        Ok(())
    }
    fn flush(&self) -> Result<(), IoError> { Ok(()) }
}
fn io(e: IoError) -> String { format!("{e:?}") }

// ---- Settings ----

/// By number: mode (0 interpreter, 1 translated, 2 checked), hot threshold, 1 for host time (needed
/// with threads), number of cores, megabytes the browser may use for modules, 1 to
/// count fallbacks, table slots, 1 if a thread runs `translate`.
static SETTINGS: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
fn setting(i: usize) -> u32 { SETTINGS[i].load(Relaxed) }
#[unsafe(no_mangle)]
extern "C" fn set(i: usize, value: u32) { SETTINGS[i].store(value, Relaxed) }

fn config() -> machine::Config {
    let mode = setting(0);
    machine::Config {
        // SAFETY of `now`: see there.
        clock: if setting(2) != 0 { Clock::Host(Box::new(|| (now() * 1e6) as u64)) } else { Clock::Virtual },
        jit: (mode != 0).then(|| cache::Config { hot: setting(1), budget: (setting(4) as usize) << 20, slots: setting(6) }),
        shadow: mode == 2,
        ..Default::default()
    }
}

// ---- Machine ----

static MACHINE: OnceLock<Machine> = OnceLock::new();
/// Translation table of the kernel.
static KERNEL_TABLE: AtomicU32 = AtomicU32::new(0);
fn machine() -> &'static Machine { MACHINE.get().expect("no machine") }

/// Files are always ready, so nothing waits.
struct Console;
impl setup::Host for Console {
    fn wait(&self, _: u32) {}
    fn progress(&self, _: setup::Step, _: u32) {}
    fn note(&self, line: &str) { log(line) }
}
/// The same preparation as `n42-cli boot --seed 7`, so that runs can be compared with it.
fn create() -> Result<Machine, String> {
    const SEED: u8 = 7;
    const UNIX_TIME: u32 = 1_500_000_000;
    let mut boot = boot::Config::new([SEED; 64], u64::from_le_bytes([SEED; 8]));
    if setting(3) == 1 { boot.command_line += " cpus=1" }
    let helper = File::open(FIRST_BOOT).ok_or("no first-boot helper; run guest/firstboot/build.sh")?.all()?;
    let files = GuestFiles { first_boot: Some(&helper), opengles: None, cydia: None, activated: false, timezone: None };
    let empty = || Arc::new(MemoryLog::default());
    let logs = Logs { disk: empty(), flash: empty(), index: empty(), plan: empty() };
    let image = Arc::new(File::open(IPSW).ok_or("no restore image")?);
    let opened = setup::open(image, &logs, &files, boot.boot_nonce.to_le_bytes(), UNIX_TIME, &Console).map_err(|e| e.to_string())?;
    let machine = Machine::new(machine::Config {
        disk: Some(opened.disk), nand: Some(opened.flash), unix_time: UNIX_TIME, ecid: boot.ecid, ..config()
    }).map_err(io)?;
    let handoff = boot::load(&machine.ram, &opened.kernel, opened.tree, &boot).map_err(|e| e.to_string())?;
    log(&format!("boot-args: {}", boot.command_line));
    KERNEL_TABLE.store(handoff.top_of_kernel_data + 0x4000, Relaxed);
    machine.set_framebuffer(handoff.framebuffer);
    machine.boot(|cpu| handoff.enter(cpu));
    Ok(machine)
}
#[unsafe(no_mangle)]
extern "C" fn boot_kernel() -> u32 {
    std::panic::set_hook(Box::new(|info| log(&format!("PANIC {info}"))));
    match create() {
        Ok(m) => MACHINE.set(m).is_ok() as u32,
        Err(e) => { log(&e); 0 }
    }
}

// ---- Bodies of the functions generated code imports ----

/// Calls of each.
static HELPERS: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
fn count(i: usize) { HELPERS[i].store(HELPERS[i].load(Relaxed).wrapping_add(1), Relaxed) }
// SAFETY (all three): only generated code calls them, with the argument its block received.
#[unsafe(no_mangle)]
unsafe extern "C" fn jit_load(cpu: *mut JitCpu, va: u32, info: u32) -> u32 { count(0); unsafe { machine().jit_load(cpu, va, info) } }
#[unsafe(no_mangle)]
unsafe extern "C" fn jit_store(cpu: *mut JitCpu, va: u32, info: u32, value: u32) -> u32 { count(1); unsafe { machine().jit_store(cpu, va, info, value) } }
#[unsafe(no_mangle)]
unsafe extern "C" fn jit_host_addr(cpu: *mut JitCpu, va: u32, info: u32) -> u32 { count(2); unsafe { machine().jit_host_addr(cpu, va, info) } }

// ---- Running ----

struct Engines { runners: Vec<Runner>, compile_ms: f64, compiled: usize }
thread_local! { static ENGINES: RefCell<Option<Engines>> = const { RefCell::new(None) } }
impl Engines {
    /// Engines for `cores`, all on this thread.
    fn new(m: &Machine, cores: std::ops::Range<usize>) -> Result<Self, String> {
        let host = JsHost::new(m.code().map_or(0, |c: &CodeCache| c.config().slots))?;
        let mut runners = cores.map(|core| Runner::with_host(m, core, host.share(), setting(7) == 0)).collect::<Result<Vec<_>, _>>()?;
        if setting(5) != 0 { for r in &mut runners { r.engine.trace_fallbacks() } }
        Ok(Self { runners, compile_ms: 0.0, compiled: 0 })
    }
    fn compile(&mut self, m: &Machine) {
        let start = now();
        self.compiled += self.runners[0].compile(m);
        self.compile_ms += now() - start;
        for r in &mut self.runners { if let Some(error) = r.engine.take_error() { log(&format!("install failed: {error:?}")) } }
    }
    fn with<R>(m: &Machine, cores: std::ops::Range<usize>, f: impl FnOnce(&mut Self) -> R) -> R {
        ENGINES.with_borrow_mut(|e| f(e.get_or_insert_with(|| Self::new(m, cores).unwrap())))
    }
}
fn code(exit: RunExit) -> u32 { match exit { RunExit::Budget => 0, RunExit::Idle => 1, RunExit::Stopped => 2, RunExit::Reset => 3 } }
fn drain_serial(m: &Machine) {
    let mut out = Vec::new();
    m.take_serial(&mut out);
    // SAFETY: as in `log`.
    if !out.is_empty() { unsafe { host::write(1, out.as_ptr(), out.len()) } }
}
/// Runs both cores and the devices on this thread for `slices` times `slice` instructions.
#[unsafe(no_mangle)]
extern "C" fn lockstep(slice: u32, slices: u32) -> u32 {
    let m = machine();
    let mut exit = RunExit::Budget;
    for _ in 0..slices {
        exit = if m.code().is_none() { m.run_lockstep(slice.into()) } else {
            Engines::with(m, 0..CORES, |e| {
                let [a, b] = &mut e.runners[..] else { unreachable!() };
                let exit = m.run_lockstep_with(slice.into(), &mut [&mut a.engine as &mut dyn BlockEngine, &mut b.engine]);
                e.compile(m);
                exit
            })
        };
        if exit != RunExit::Budget { break }
    }
    drain_serial(m);
    code(exit)
}
/// Runs one core on its own thread.
#[unsafe(no_mangle)]
extern "C" fn core(id: usize, budget: u32) -> u32 {
    let m = machine();
    if m.code().is_none() { return code(m.run(id, budget.into(), None)) }
    Engines::with(m, id..id + 1, |e| {
        let exit = m.run(id, budget.into(), Some(&mut e.runners[0].engine));
        e.compile(m);
        code(exit)
    })
}
/// Translates on its own thread for about `ms`.
#[unsafe(no_mangle)]
extern "C" fn translate(ms: u32) -> u32 {
    thread_local! { static TRANSLATOR: RefCell<Option<Translator>> = const { RefCell::new(None) } }
    TRANSLATOR.with_borrow_mut(|t| t.get_or_insert_with(|| Translator::new(machine())).run(machine(), ms) as u32)
}
/// Counters for a timeline.
#[unsafe(no_mangle)]
extern "C" fn cache_stats() { if let Some(code) = machine().code() { log(&format!("[cache] {:?}", code.stats())) } }
/// Runs the devices on their own thread for about `ms`.
#[unsafe(no_mangle)]
extern "C" fn devices(ms: f64) -> u32 {
    let (m, end) = (machine(), now() + ms);
    let mut exit = RunExit::Idle;
    while now() < end && exit == RunExit::Idle {
        m.run_devices();
        exit = m.wait_devices(4_000_000);
    }
    drain_serial(m);
    code(exit)
}
#[unsafe(no_mangle)]
extern "C" fn stop() { machine().stop() }
#[unsafe(no_mangle)]
extern "C" fn instructions(core: usize) -> f64 { machine().instructions(core) as f64 }

#[unsafe(no_mangle)]
extern "C" fn report() {
    let m = machine();
    log(&format!("guest time {:.3} s, reset {:?}", m.now() as f64 / 24e6, m.reset_reason()));
    if let Some(code) = m.code() { log(&format!("{:?}", code.stats())) }
    ENGINES.with_borrow(|e| if let Some(e) = e {
        log(&format!("compiled {} regions in {:.0} ms on this thread", e.compiled, e.compile_ms));
        for Runner { engine, .. } in &e.runners {
            log(&format!("{:?}", engine.stats()));
            let Some(map) = engine.fallbacks() else { continue };
            let mut list: Vec<_> = map.iter().collect();
            list.sort_unstable_by_key(|(_, n)| std::cmp::Reverse(**n));
            log(&format!("fallbacks: {}", map.values().sum::<u64>()));
            for (insn, n) in list.iter().take(60) { log(&format!("  {n:9} {} {:08x}", if **insn >> 32 != 0 { "thumb" } else { "arm  " }, **insn as u32)) }
        }
    });
    log(&format!("helper calls (load, store, address): {HELPERS:?}"));
    if let Some(s) = m.shadow_stats() { log(&format!("{s:?}")) }
    if let Some(d) = m.divergence() { log(&format!("DIVERGENCE\n{d}")) }
    for core in 0..CORES {
        let c = m.cpu(core);
        log(&format!("core {core}: {} instructions, next pc {:#010x}, lr {:#010x}, cpsr {:#010x}", m.instructions(core), c.next_pc, c.r[14], c.cpsr));
    }
}

// ---- Processes ----

thread_local! { static KNOWN: RefCell<BTreeMap<u32, String>> = const { RefCell::new(BTreeMap::new()) } }
/// Reads kernel memory; addresses and offsets below are those of `Processes` in the command line tool.
fn kernel_word(m: &Machine, va: u32) -> Option<u32> {
    let first = m.ram.read_u32((KERNEL_TABLE.load(Relaxed) & !0x3fff) + (va >> 20) * 4)?;
    let pa = match first & 3 {
        1 => match m.ram.read_u32((first & !0x3ff) + (va >> 12 & 0xff) * 4)? { s if s & 2 != 0 => s & !0xfff | va & 0xfff, _ => return None },
        2 | 3 => first & !0xf_ffff | va & 0xf_ffff,
        _ => return None,
    };
    m.ram.read_u32(pa)
}
/// Logs which processes started and ended since the last call.
#[unsafe(no_mangle)]
extern "C" fn processes() {
    let m = machine();
    let list = || -> Option<BTreeMap<u32, String>> {
        let (mask, heads) = (kernel_word(m, 0x8045_0980)?, kernel_word(m, 0x8045_0984)?);
        if heads == 0 || mask > 0xffff { return None }
        let (mut found, mut steps) = (BTreeMap::new(), 0);
        for slot in 0..=mask {
            let mut at = kernel_word(m, heads.checked_add(slot * 4)?)?;
            while at != 0 {
                steps += 1;
                if at > 0xffff_0000 || at % 4 != 0 || steps > 4096 { return None }
                let mut name = Vec::new();
                for i in 0..4 { name.extend(kernel_word(m, at + 0x180 + i * 4)?.to_le_bytes()) }
                let name = String::from_utf8_lossy(name.split(|b| *b == 0).next()?).into_owned();
                found.insert(kernel_word(m, at + 8)?, name);
                at = kernel_word(m, at + 0x6c)?;
            }
        }
        Some(found)
    };
    let Some(new) = list() else { return };
    KNOWN.with_borrow_mut(|old| {
        let ran: u64 = (0..CORES).map(|c| m.instructions(c)).sum();
        let stamp = format!("{:9.3} s {:7} M", m.now() as f64 / 24e6, ran / 1_000_000);
        for (pid, name) in &new { if old.get(pid) != Some(name) { log(&format!("[proc] {stamp}  {pid} {name}")) } }
        for (pid, name) in old.iter().filter(|(pid, _)| !new.contains_key(pid)) { log(&format!("[proc] {stamp}  {pid} {name} ended")) }
        *old = new;
    });
}

// ---- Small programs ----

/// Loads a flat program at the start of DRAM and starts core 0 in it; see scripts/jit-programs.S.
#[unsafe(no_mangle)]
extern "C" fn load_program() -> u32 {
    std::panic::set_hook(Box::new(|info| log(&format!("PANIC {info}"))));
    let load = || -> Result<Machine, String> {
        let m = Machine::new(machine::Config { ram_size: 0x40_0000, ..config() }).map_err(io)?;
        let program = File::open(PROGRAM).ok_or("no program")?.all()?;
        if !m.ram.write(n42_core::bus::DRAM_BASE, &program) { return Err("program too large".into()) }
        m.boot(|cpu: &mut CpuState| cpu.next_pc = n42_core::bus::DRAM_BASE + 0x100);
        Ok(m)
    };
    match load() { Ok(m) => MACHINE.set(m).is_ok() as u32, Err(e) => { log(&e); 0 } }
}
/// A word of guest memory.
#[unsafe(no_mangle)]
extern "C" fn word(pa: u32) -> u32 { machine().ram.read_u32(pa).unwrap_or(0) }
#[unsafe(no_mangle)]
extern "C" fn host_alloc(size: usize, align: usize) -> *mut u8 {
    let Ok(layout) = std::alloc::Layout::from_size_align(size, align) else { return std::ptr::null_mut() };
    // SAFETY: the script never asks for zero bytes.
    unsafe { std::alloc::alloc_zeroed(layout) }
}
