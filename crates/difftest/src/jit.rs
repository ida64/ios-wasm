//! The generated-code side, for wasm32: cases run as translated WebAssembly modules inside node and
//! are compared with the interpreter running in the same instance. `jit.mjs` is the host.
use crate::case::{Case, Insn};
use crate::engine::Engine;
use crate::generate::{CLASSES, generate};
use crate::mem::{Nothing, TestMem};
use crate::report::describe;
use crate::run::{Side, bad, compare, shrink, swapped};
use n42_core::bus::Ram;
use n42_core::cpu::mmu::Vm;
use n42_core::cpu::{CpuState, Maintenance, Trap, arm, thumb};
use n42_core::jit::cache::{self, LINKS};
use n42_core::jit::emit::{self, Emitter, JitCpu, Source, links};
use n42_core::jit::translate::{self, key_flags, translate};
use n42_core::jit::{BlockExit, BlockKey};
use std::cell::RefCell;
use std::collections::HashMap;

#[link(wasm_import_module = "env")]
unsafe extern "C" {
    fn js_install(module: *const u8, length: usize, base: u32) -> u32;
    fn js_grow(slots: u32) -> u32;
    fn js_log(text: *const u8, length: usize);
    fn js_disassemble(word: u32, isa: u32, out: *mut u8, capacity: usize) -> usize;
}
// SAFETY (all calls): node reads or writes only the given range, which is a live slice.
fn log(text: &str) { unsafe { js_log(text.as_ptr(), text.len()) } }
fn disassemble(i: Insn) -> String {
    let mut out = [0; 200];
    let n = unsafe { js_disassemble(i.word, i.isa as u32, out.as_mut_ptr(), out.len()) };
    String::from_utf8_lossy(&out[..n]).into_owned()
}

/// Table slots; a block occupies one until the next case.
const SLOTS: u32 = 512;
/// Small, so that budget exits happen inside loops.
const BUDGET: i32 = 40;

struct Jit {
    cpu: Box<JitCpu>,
    emitter: Emitter,
    ram_base: u32,
    blocks: HashMap<BlockKey, u32>,
    waiting: HashMap<BlockKey, Vec<usize>>,
    cells: Vec<Box<[u32; LINKS]>>,
    first: u32,
    epoch: u32,
    options: Options,
}
#[derive(Clone, Copy, PartialEq)]
struct Options { fold_literals: bool, max_insns: u16, tail_calls: bool, sabotage: bool }
#[derive(Clone, Copy, Default)]
struct Counts { translated: u64, interpreted: u64 }
thread_local! {
    static JIT: RefCell<Option<Box<Jit>>> = const { RefCell::new(None) };
    static OPTIONS: std::cell::Cell<Options> = const { std::cell::Cell::new(Options { fold_literals: false, max_insns: 64, tail_calls: true, sabotage: false }) };
    static COUNTS: RefCell<Counts> = const { RefCell::new(Counts { translated: 0, interpreted: 0 }) };
    /// Text of the region being compiled, for the panic hook.
    static COMPILING: RefCell<String> = const { RefCell::new(String::new()) };
    static HAND: RefCell<Vec<Case>> = const { RefCell::new(Vec::new()) };
}

/// What the helpers may touch while generated code runs: the block was entered with this pointer.
unsafe fn with_vm<T>(cpu: *mut JitCpu, f: impl FnOnce(&mut Vm<Nothing>, &CpuState) -> T) -> T {
    // SAFETY: `RAM` is set right before entering generated code and outlives it; the generated code
    // has written its state back and does not run while the helper does.
    unsafe {
        let cpu = &*cpu;
        f(&mut Vm { ram: &*RAM.get(), tlb: &cpu.ctx.tlb, host: Nothing }, &cpu.ctx.state)
    }
}
thread_local! { static RAM: std::cell::Cell<*const Ram> = const { std::cell::Cell::new(std::ptr::null()) }; }

#[unsafe(no_mangle)]
unsafe extern "C" fn jit_load(cpu: *mut JitCpu, va: u32, info: u32) -> u32 {
    unsafe { with_vm(cpu, |m, c| emit::load(m, c, va, info)).map_or(0, |v| { (*cpu).value = v; 1 }) }
}
#[unsafe(no_mangle)]
unsafe extern "C" fn jit_store(cpu: *mut JitCpu, va: u32, info: u32, value: u32) -> u32 {
    unsafe { with_vm(cpu, |m, c| emit::store(m, c, va, info, value)) as u32 }
}
#[unsafe(no_mangle)]
unsafe extern "C" fn jit_host_addr(cpu: *mut JitCpu, va: u32, info: u32) -> u32 {
    unsafe { with_vm(cpu, |m, c| emit::host_addr(m.tlb, m.ram, c, va, info, |_| false)) }
}

impl Jit {
    fn new() -> Self {
        let first = unsafe { js_grow(SLOTS) };
        Self {
            cpu: JitCpu::new(0), emitter: Emitter::new(emit::Config { ram_base: 0, tail_calls: true }), ram_base: 0,
            blocks: HashMap::new(), waiting: HashMap::new(), cells: Vec::new(), first, epoch: 0,
            options: OPTIONS.get(),
        }
    }

    /// Table index of the block at `key`, or 0 if its first instruction is not translated.
    fn block(&mut self, key: BlockKey, ram: &Ram) -> u32 {
        if let Some(index) = self.blocks.get(&key) { return *index }
        let mut page = [0; 4096];
        if !ram.read(key.pa & !0xfff, &mut page) || self.cells.len() as u32 == SLOTS { return 0 }
        if self.options.sabotage && key.flags & translate::KEY_THUMB == 0 {
            for w in page.as_chunks_mut::<4>().0 { let word = u32::from_le_bytes(*w); *w = swapped(word).unwrap_or(word).to_le_bytes() }
        }
        let region = translate(key, &page, &translate::Config { fold_literals: self.options.fold_literals, max_insns: self.options.max_insns });
        if region.insns == 0 { self.blocks.insert(key, 0); return 0 }
        COMPILING.set(format!("{key:x?}\n{region}"));
        let cells = Box::new([0u32; LINKS]);
        let at = cells.as_ptr() as usize;
        let index = self.first + self.cells.len() as u32;
        let module = self.emitter.emit(&[Source { region: &region, links: at as u32 }]);
        if unsafe { js_install(module.as_ptr(), module.len(), index) } == 0 { panic!("invalid module") }
        COMPILING.take();
        self.cells.push(cells);
        self.blocks.insert(key, index);
        // SAFETY: cells live as long as the blocks that use them, and nothing else borrows them.
        let link = |cell: usize, to: u32| unsafe { (cell as *mut u32).write_volatile(to) };
        for cell in self.waiting.remove(&key).unwrap_or_default() { link(cell, index) }
        for (i, exit) in links(&region).iter().enumerate() {
            let Some(cache::Exit { va, flags }) = *exit else { continue };
            let target = BlockKey { pa: key.pa & !0xfff | va & 0xfff, va, flags };
            match self.blocks.get(&target) {
                Some(&to) => link(at + i * 4, to),
                None => self.waiting.entry(target).or_default().push(at + i * 4),
            }
        }
        index
    }

    /// The interpreter's `step`, except that it runs whole blocks while they are translated.
    fn step(&mut self, cpu: &mut CpuState, mem: &mut TestMem, insn: u32, wide: bool) -> Result<(), Trap> {
        let pc = cpu.r[15];
        let interpret = |cpu: &mut CpuState, mem: &mut TestMem| if cpu.thumb() { thumb::step(cpu, mem, insn, wide) } else { arm::step(cpu, mem, insn) };
        let base = mem.ram.base() as u32;
        if self.ram_base != base { self.ram_base = base; self.emitter = Emitter::new(emit::Config { ram_base: base, tail_calls: self.options.tail_calls }) }
        if self.epoch != cpu.tlb_epoch {
            self.epoch = cpu.tlb_epoch;
            self.blocks.clear();
            self.waiting.clear();
            self.cells.clear();
            self.cpu.clear_jumps();
            self.cpu.ctx.tlb.maintain(Maintenance::TlbAll);
        }
        let resume = cpu.next_pc;
        self.cpu.ctx.state.clone_from(cpu);
        self.cpu.ctx.state.next_pc = pc;
        self.cpu.ctx.tlb.sync(&self.cpu.ctx.state);
        RAM.set(mem.ram);
        let index = match (Vm { ram: mem.ram, tlb: &self.cpu.ctx.tlb, host: Nothing }).fetch_address(cpu, pc) {
            Ok(pa) => { let key = BlockKey { pa, va: pc, flags: key_flags(cpu) }; let index = self.block(key, mem.ram); if index != 0 { self.cpu.remember(&key, index) } index }
            Err(_) => 0,
        };
        if index == 0 { COUNTS.with_borrow_mut(|c| c.interpreted += 1); return interpret(cpu, mem) }
        self.cpu.prepare(BUDGET);
        // SAFETY: the index holds a block installed for this case, of exactly this type.
        let run: extern "C" fn(*mut JitCpu) -> i32 = unsafe { std::mem::transmute(index as usize) };
        let exit = run(&raw mut *self.cpu);
        COUNTS.with_borrow_mut(|c| c.translated += (BUDGET - self.cpu.budget).max(0) as u64);
        cpu.clone_from(&self.cpu.ctx.state);
        if exit == BlockExit::Interpret as i32 && cpu.next_pc == pc {
            // The instruction this step was given (again, after a loop) needs the interpreter.
            COUNTS.with_borrow_mut(|c| c.interpreted += 1);
            cpu.next_pc = resume;
            cpu.r[15] = pc;
            return interpret(cpu, mem);
        }
        Ok(())
    }
}

fn interpreter() -> Engine<'static> { Engine::interpreter(true, false) }
fn generated() -> Engine<'static> {
    fn step(c: &mut CpuState, m: &mut TestMem, insn: u32, wide: bool) -> Result<(), Trap> {
        JIT.with_borrow_mut(|jit| jit.get_or_insert_with(|| Box::new(Jit::new())).step(c, m, insn, wide))
    }
    Engine { arm: Box::new(|c, m, i| step(c, m, i, false)), thumb: Box::new(step), core_mmu: true, core_exceptions: false }
}

#[unsafe(no_mangle)]
extern "C" fn difftest_alloc(length: usize) -> *mut u8 { Vec::with_capacity(length).leak().as_mut_ptr() }

/// Accepts the output of `n42-difftest --hand-code`.
#[unsafe(no_mangle)]
unsafe extern "C" fn difftest_hand(text: *const u8, length: usize) {
    std::panic::set_hook(Box::new(|p| {
        log(&p.to_string());
        let region = COMPILING.take();
        if !region.is_empty() { log(&format!("while compiling {region}")) }
    }));
    // SAFETY: the host filled a buffer from `difftest_alloc`.
    let text = std::str::from_utf8(unsafe { std::slice::from_raw_parts(text, length) }).unwrap();
    let code: Vec<Vec<u8>> = text.lines().map(|l| (0..l.len() / 2).map(|i| u8::from_str_radix(&l[i * 2..i * 2 + 2], 16).unwrap()).collect()).collect();
    HAND.set(crate::hand::cases_from(&code));
}
/// Index of a class by name, `CLASSES.len()` for "hand", or -1.
#[unsafe(no_mangle)]
unsafe extern "C" fn difftest_class(name: *const u8, length: usize) -> i32 {
    // SAFETY: as above.
    let name = unsafe { std::slice::from_raw_parts(name, length) };
    CLASSES.iter().chain(&["hand"]).position(|c| c.as_bytes() == name).map_or(-1, |i| i as i32)
}

/// Compares cases `first..first + count`; describes up to `show` mismatches. Returns how many
/// differ, plus the skipped ones shifted left by 16.
#[unsafe(no_mangle)]
extern "C" fn difftest_run(class: usize, seed: u32, first: u32, count: u32, show: u32) -> u32 {
    let (want, got) = (Side::Steps(&interpreter), Side::Steps(&generated));
    let name = CLASSES.get(class).copied().unwrap_or("hand");
    let cases: Vec<Case> = if name == "hand" { HAND.with_borrow(|h| h.iter().skip(first as usize).take(count as usize).cloned().collect()) } else { (first..first + count).map(|i| generate(name, seed.into(), i)).collect() };
    let verdicts = match compare(&cases, &want, &got) { Ok(v) => v, Err(e) => { log(&e); return count } };
    let (mut different, mut skipped) = (0, 0);
    for (i, (case, verdict)) in cases.iter().zip(&verdicts).enumerate() {
        if matches!(verdict, crate::run::Verdict::Skipped(_)) { skipped += 1 }
        if !bad(verdict) { continue }
        different += 1;
        if different > show { continue }
        log(&format!("-- {name}/{} index {}", case.name, first + i as u32));
        let before = COUNTS.with_borrow(|c| *c);
        match shrink(case, &want, &got) {
            Ok((small, v)) if bad(&v) => log(&describe(&small, &v, disassemble)),
            Ok(_) => log(&format!("   not reproducible alone:\n{}", describe(case, verdict, disassemble))),
            Err(e) => log(&e),
        }
        COUNTS.with_borrow_mut(|c| *c = before);
    }
    different | skipped << 16
}
/// Instructions executed as generated code (`which` = 0) or by the interpreter.
#[unsafe(no_mangle)]
extern "C" fn difftest_count(which: u32) -> f64 { COUNTS.with_borrow(|c| if which == 0 { c.translated } else { c.interpreted }) as f64 }
/// Call before the first run.
#[unsafe(no_mangle)]
extern "C" fn difftest_options(fold_literals: u32, max_insns: u32, tail_calls: u32, sabotage: u32) {
    OPTIONS.set(Options { fold_literals: fold_literals != 0, max_insns: max_insns.clamp(1, 200) as u16, tail_calls: tail_calls != 0, sabotage: sabotage != 0 });
}
