//! `WasmHost` and `BlockHost` for a browser worker; web/jit.js is the other half.
#![cfg(target_arch = "wasm32")]
use n42_core::jit::WasmHost;
use n42_core::jit::cache::{BlockHost, InstallError};
use n42_core::jit::emit::JitCpu;
use n42_core::machine::{BlockEngine, CodeHost, Compiler, JitEngine, Machine, RunExit};

mod js {
    #[link(wasm_import_module = "jit")]
    unsafe extern "C" {
        pub fn grow(slots: u32) -> u32;
        pub fn install(module: *const u8, len: usize, base: u32) -> u32;
        pub fn release(base: u32, count: u32);
        pub fn error(out: *mut u8, capacity: usize) -> usize;
        pub fn warm(module: *const u8, len: usize, count: u32, cpu: *mut super::JitCpu);
    }
}

fn last_error() -> String {
    let mut text = [0; 256];
    // SAFETY: the host writes at most `text.len()` bytes to `text`.
    let len = unsafe { js::error(text.as_mut_ptr(), text.len()) };
    String::from_utf8_lossy(&text[..len.min(256)]).into_owned()
}
fn grow(slots: u32) -> Result<u32, String> {
    // SAFETY: only appends entries to this worker's table.
    match unsafe { js::grow(slots) } { 0 => Err(last_error()), first => Ok(first) }
}

/// The function table of one worker. Not `Send`: another thread has another table.
pub struct JsHost {
    base: u32,
    slots: u32,
    /// Free entries for modules installed one at a time.
    singles: Vec<u32>,
    _worker: std::marker::PhantomData<*mut ()>,
}
impl JsHost {
    /// Reserves `slots` entries (`cache::Config::slots`). Every CPU worker must do this before its
    /// table grows in any other way, so that `base` is the same in all of them.
    pub fn new(slots: u32) -> Result<Self, String> {
        Ok(Self { base: grow(slots)?, slots, singles: Vec::new(), _worker: std::marker::PhantomData })
    }
    /// A second handle for a thread that runs both cores. Each releases only what it installed, and
    /// no slot is used again before both have.
    pub fn share(&self) -> Self { Self { singles: Vec::new(), ..*self } }
    /// Table index of slot 0, for `CpuView::attach`.
    pub fn base(&self) -> u32 { self.base }

    fn install_at(&mut self, module: &[u8], base: u32) -> Result<(), InstallError> {
        // SAFETY: the host only reads `module` during the call.
        match unsafe { js::install(module.as_ptr(), module.len(), base) } {
            0 => Ok(()),
            2 => Err(InstallError::OutOfMemory),
            _ => Err(InstallError::Invalid(last_error())),
        }
    }
}
impl BlockHost for JsHost {
    fn install(&mut self, module: &[u8], base: u32, count: u32) -> Result<(), InstallError> {
        assert!(base >= self.base && base - self.base + count <= self.slots);
        self.install_at(module, base)
    }
    fn release_range(&mut self, base: u32, count: u32) {
        // SAFETY: the cache releases only its own slots, after the last CPU has left them.
        unsafe { js::release(base, count) }
    }
}
impl WasmHost for JsHost {
    fn instantiate(&mut self, module: &[u8]) -> Result<u32, String> {
        let index = match self.singles.pop() { Some(i) => i, None => grow(1)? };
        match self.install_at(module, index) {
            Ok(()) => Ok(index),
            Err(e) => { self.singles.push(index); Err(format!("{e:?}")) }
        }
    }
    fn release(&mut self, index: u32) {
        // SAFETY: `index` came from `instantiate`, and the caller no longer runs it.
        unsafe { js::release(index, 1) }
        self.singles.push(index);
    }
}
impl CodeHost for JsHost {
    unsafe fn call(&mut self, index: u32, cpu: *mut JitCpu) -> i32 {
        // SAFETY: on wasm32 a function pointer is a table index, and the caller promises that a block,
        // which has this type, is installed there.
        let block: extern "C" fn(*mut JitCpu) -> i32 = unsafe { std::mem::transmute(index as usize) };
        block(cpu)
    }
}

/// Runs one core with translated code, on that core's worker.
pub struct Runner {
    pub engine: JitEngine<JsHost>,
    /// Without one a `Translator` runs on another worker.
    compiler: Option<Compiler>,
}
/// Instructions between two looks at the queue of blocks to translate.
const ROUND: u64 = 100_000;
/// Blocks per module; larger batches cost less per block but hold the core up for longer.
const BATCH: usize = 32;
impl Runner {
    /// Before anything else grows this worker's function table. `Config::jit` must be set.
    /// `translate`: between its rounds, translate what is waiting; otherwise a `Translator` must.
    pub fn new(machine: &Machine, core: usize, translate: bool) -> Result<Self, String> {
        let host = JsHost::new(machine.code().ok_or("Config::jit is not set")?.config().slots)?;
        Self::with_host(machine, core, host, translate)
    }
    pub fn with_host(machine: &Machine, core: usize, host: JsHost, translate: bool) -> Result<Self, String> {
        let base = host.base();
        Ok(Self { engine: JitEngine::new(machine, core, host, base)?, compiler: translate.then(|| Compiler::new(machine, true)) })
    }
    /// Like `Machine::run`.
    pub fn run(&mut self, machine: &Machine, core: usize, budget: u64) -> RunExit {
        let mut left = budget;
        loop {
            let round = ROUND.min(left);
            let exit = machine.run(core, round, Some(&mut self.engine as &mut dyn BlockEngine));
            self.compile(machine);
            left -= round;
            if exit != RunExit::Budget || left == 0 { return exit }
        }
    }
    /// Translates what is waiting. Returns the number of blocks.
    pub fn compile(&mut self, machine: &Machine) -> usize {
        let Some(compiler) = &mut self.compiler else { return 0 };
        let mut total = 0;
        loop {
            match machine.compile(compiler, 1, BATCH) { 0 => return total, n => total += n }
        }
    }
}

/// Translates for both cores on a worker of its own, which also makes the browser compile each
/// module, so that the cores find it finished.
pub struct Translator { compiler: Compiler, idle: Box<JitCpu>, waited: u32 }
impl Translator {
    pub fn new(machine: &Machine) -> Self {
        Self { compiler: Compiler::new(machine, true), idle: JitCpu::new(0), waited: 0 }
    }
    /// Works or waits for about `rounds` milliseconds. Returns the number of blocks.
    pub fn run(&mut self, machine: &Machine, rounds: u32) -> usize {
        let Some(code) = machine.code() else { return 0 };
        let mut total = 0;
        for _ in 0..rounds {
            // A full batch at once; a smaller one only after a few rounds, because every module costs
            // the browser about as much memory as three blocks.
            let min = if self.waited >= 4 { 1 } else { 2 * BATCH };
            let idle = &raw mut *self.idle;
            let n = machine.compile_with(&mut self.compiler, min, 2 * BATCH, |wasm, count| {
                // SAFETY: the host reads `wasm` and calls its blocks with `idle`, whose budget is 0, so
                // that they return at once. Nothing else uses `idle`.
                unsafe { js::warm(wasm.as_ptr(), wasm.len(), count, idle) }
            });
            total += n;
            self.waited = if n == 0 { self.waited + 1 } else { 0 };
            if n == 0 { code.wait_for_work(std::time::Duration::from_millis(1)); std::thread::sleep(std::time::Duration::from_millis(1)) }
        }
        total
    }
}
