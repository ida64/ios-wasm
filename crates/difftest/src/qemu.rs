//! The reference: QEMU's `virt` machine with a Cortex-A15, driven as an external program. Cases
//! and results travel through a shared, sparse file that backs guest RAM.
use crate::case::{Case, DATA, DATA_LEN, Field, Flat, RESULT, get};
use crate::engine::{Outcome, Run, faulting_pc};
use crate::layout::{BASE, HEADER, SLOT_LIST, runner_tables};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// QEMU's RAM starts at 1 GiB; the file begins there.
const FILE_BASE: u32 = 0x4000_0000;
const DONE: u32 = 0x600d_ca5e;
const STALL: Duration = Duration::from_secs(5);

pub struct Reference { pub program: PathBuf, runner: Vec<u8>, dir: PathBuf }

/// Deletes the file and stops QEMU however a run ends.
struct Session { path: PathBuf, child: Option<Child> }
impl Drop for Session {
    fn drop(&mut self) {
        if let Some(child) = &mut self.child { let _ = child.kill(); let _ = child.wait(); }
        let _ = std::fs::remove_file(&self.path);
    }
}

impl Reference {
    pub fn new(program: impl AsRef<Path>) -> Result<Self, String> {
        let runner = crate::asm::assemble(include_str!("runner.S"))?;
        if runner.len() > 0x1000 { return Err("runner does not fit its page".into()) }
        Ok(Self { program: program.as_ref().into(), runner, dir: std::env::temp_dir() })
    }

    /// Runs the cases `layout` accepted; `cases` and `slots` have the same length.
    pub fn run(&self, cases: &[Case], slots: &[u32], ram_size: u32) -> Result<Vec<Run>, String> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = self.dir.join(format!("n42-difftest-{}-{}.ram", std::process::id(), NEXT.fetch_add(1, Relaxed)));
        let mut session = Session { path: path.clone(), child: None };
        let io = |e: std::io::Error| format!("{}: {e}", path.display());
        let file = File::options().read(true).write(true).create_new(true).open(&path).map_err(io)?;
        let write = |pa: u32, bytes: &[u8]| file.write_all_at(bytes, (pa - FILE_BASE) as u64).map_err(io);
        file.set_len((BASE - FILE_BASE + ram_size) as u64).map_err(io)?;
        write(BASE, &self.runner)?;
        for (at, bytes) in runner_tables() { write(at, &bytes)? }
        for (case, slot) in cases.iter().zip(slots) { write(*slot, &case.image(*slot))? }
        write(SLOT_LIST, &slots.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>())?;
        write(HEADER, &(cases.len() as u32).to_le_bytes())?;

        let header = || { let mut b = [0; 16]; file.read_exact_at(&mut b, (HEADER - FILE_BASE) as u64).map(|_| b).map_err(io) };
        // A case that hangs or destroys the runner costs only itself: restart after it.
        loop {
            session.child = Some(self.spawn(&path, ram_size)?);
            let mut seen = (0, Instant::now());
            loop {
                let h = header()?;
                if get(&h, 12) == 1 { break }
                let exited = session.child.as_mut().unwrap().try_wait().map_err(io)?;
                if get(&h, 4) != seen.0 { seen = (get(&h, 4), Instant::now()) }
                if let Some(status) = exited {
                    if get(&header()?, 12) == 1 { break }
                    let mut text = String::new();
                    if let Some(mut e) = session.child.as_mut().unwrap().stderr.take() { let _ = std::io::Read::read_to_string(&mut e, &mut text); }
                    return Err(format!("QEMU stopped early ({status}) at case {}: {text}", get(&h, 8)));
                }
                if seen.1.elapsed() > STALL { break }
                std::thread::sleep(Duration::from_millis(2));
            }
            let mut child = session.child.take().unwrap();
            let _ = child.kill();
            let _ = child.wait();
            let h = header()?;
            if get(&h, 12) == 1 { break }
            if get(&h, 4) == 0 { return Err("QEMU never started the runner".into()) }
            if get(&h, 4) as usize == cases.len() { break }
        }

        cases.iter().zip(slots).map(|(_, slot)| {
            let mut out = vec![0; (DATA + DATA_LEN - RESULT) as usize];
            file.read_exact_at(&mut out, (slot + RESULT - FILE_BASE) as u64).map_err(io)?;
            if get(&out, 0x200) != DONE { return Ok(Run::Failed("reference hung or was destroyed by this case".into())) }
            let state = Flat::of_result(&out);
            let pc = faulting_pc(state.get(Field::Vector), get(&out, 0x70), get(&out, 0x40));
            Ok(Run::Done(Box::new(Outcome { state, data: out.split_off((DATA - RESULT) as usize), pc, before: None })))
        }).collect()
    }

    fn spawn(&self, path: &Path, ram_size: u32) -> Result<Child, String> {
        let size = BASE - FILE_BASE + ram_size;
        Command::new(&self.program)
            .args(["-machine", "virt,memory-backend=ram", "-cpu", "cortex-a15", "-accel", "tcg,thread=single"])
            .args(["-nodefaults", "-display", "none", "-serial", "none", "-monitor", "none", "-no-reboot"])
            .args(["-m", &format!("{}M", size >> 20)])
            .args(["-object", &format!("memory-backend-file,id=ram,share=on,size={size},mem-path={}", path.display())])
            .args(["-device", &format!("loader,addr={BASE:#x},cpu-num=0")])
            .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped())
            .spawn().map_err(|e| format!("{}: {e}", self.program.display()))
    }
}
