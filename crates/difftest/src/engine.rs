//! Runs a case through a pair of `step` functions and models what the reference observes at the
//! end: the exception that stopped it, entered as the architecture defines.
use crate::case::{BKPT_ARM, BKPT_THUMB, CODE_VA, Case, DATA, DATA_LEN, Field, Flat, bank};
use crate::mem::TestMem;
use n42_core::cpu::state::{CPSR_A, CPSR_I, CPSR_T};
use n42_core::cpu::{Access, CpuState, Fault, Trap, arm, exception, thumb};

pub type StepArm<'a> = dyn FnMut(&mut CpuState, &mut TestMem, u32) -> Result<(), Trap> + 'a;
pub type StepThumb<'a> = dyn FnMut(&mut CpuState, &mut TestMem, u32, bool) -> Result<(), Trap> + 'a;

/// Two functions with the interpreter's signatures. A call may execute more than one instruction
/// (a translated block) as long as it stops before a breakpoint and keeps `next_pc` correct.
pub struct Engine<'a> {
    pub arm: Box<StepArm<'a>>,
    pub thumb: Box<StepThumb<'a>>,
    /// Use `cpu::mmu` and `cpu::exception` instead of the harness's own models.
    pub core_mmu: bool,
    pub core_exceptions: bool,
}

impl Engine<'_> {
    pub fn interpreter(core_mmu: bool, core_exceptions: bool) -> Self {
        Engine { arm: Box::new(|c, m, i| arm::step(c, m, i)), thumb: Box::new(|c, m, i, w| thumb::step(c, m, i, w)), core_mmu, core_exceptions }
    }
}

/// How a run ended. Both sides are reduced to this before they are compared.
#[derive(Clone, Debug)]
pub struct Outcome {
    pub state: Flat,
    pub data: Vec<u8>,
    /// Address of the instruction that trapped, or of the breakpoint that ended the case.
    pub pc: u32,
    /// State before the last instruction; only a candidate knows it.
    pub before: Option<Flat>,
}
#[derive(Clone, Debug)]
pub enum Run {
    Done(Box<Outcome>),
    /// The candidate panicked, or the reference produced no result.
    Failed(String),
    /// Not comparable: a loop, or a trap that only means something to the host (HVC, WFI, WFE).
    Skipped(&'static str),
}

const STEP_LIMIT: u32 = 256;
pub const FSR_DEBUG: u32 = 2;

pub const UND: u32 = 1;
pub const SVC: u32 = 2;
pub const PABT: u32 = 3;
pub const DABT: u32 = 4;

/// Address of the instruction an exception refers to, from its link register.
pub fn faulting_pc(vector: u32, lr: u32, spsr: u32) -> u32 {
    let thumb = spsr & CPSR_T != 0;
    lr.wrapping_sub(match vector { UND | SVC => if thumb { 2 } else { 4 }, DABT => 8, _ => 4 })
}

pub fn switch_mode(cpu: &mut CpuState, mode: u32) {
    let (old, new) = (bank(cpu.cpsr), bank(mode));
    if old != new {
        cpu.banked_sp[old] = cpu.r[13];
        cpu.banked_lr[old] = cpu.r[14];
        if old == 5 { cpu.fiq_r8_r12.copy_from_slice(&cpu.r[8..13]); let usr = cpu.usr_r8_r12; cpu.r[8..13].copy_from_slice(&usr) }
        if new == 5 { cpu.usr_r8_r12.copy_from_slice(&cpu.r[8..13]); let fiq = cpu.fiq_r8_r12; cpu.r[8..13].copy_from_slice(&fiq) }
        cpu.r[13] = cpu.banked_sp[new];
        cpu.r[14] = cpu.banked_lr[new];
    }
    cpu.cpsr = cpu.cpsr & !0x1f | mode & 0x1f;
}

/// IT state advanced past one instruction.
pub fn advance_it(cpsr: u32) -> u32 {
    let it = cpsr >> 8 & 0xfc | cpsr >> 25 & 3;
    let it = if it & 7 == 0 { 0 } else { it & 0xe0 | it << 1 & 0x1f };
    cpsr & !0x0600_fc00 | (it & 0xfc) << 8 | (it & 3) << 25
}

/// Exception entry with VBAR vectors, SCTLR.TE and SCTLR.EE clear.
pub fn enter(cpu: &mut CpuState, vector: u32, pc: u32) {
    let spsr = cpu.cpsr;
    let thumb = spsr & CPSR_T != 0;
    let lr = pc.wrapping_add(match vector { UND | SVC => if thumb { 2 } else { 4 }, DABT => 8, _ => 4 });
    let (mode, mask) = match vector { UND => (0x1b, CPSR_I), SVC => (0x13, CPSR_I), _ => (0x17, CPSR_I | CPSR_A) };
    switch_mode(cpu, mode);
    cpu.cpsr = (cpu.cpsr | mask) & !(CPSR_T | 0x0600_fc00 | 1 << 24 | 1 << 9);
    cpu.r[14] = lr;
    cpu.spsr[bank(mode)] = spsr;
}

/// Runs `case`, whose image is already in `mem` at `slot`.
pub fn run(engine: &mut Engine, mem: &mut TestMem, case: &Case, slot: u32) -> Run {
    let mut cpu = case.cpu_at(slot);
    mem.begin(&mut cpu);
    let code = case.cpu.r[15]..case.code_end();
    let mut before = Flat::of(&cpu);
    let mut stop = None;
    let mut saved_cpsr = 0;
    for _ in 0..STEP_LIMIT {
        let pc = cpu.next_pc;
        let thumb = cpu.thumb();
        let len = if thumb { 2 } else { 4 };
        cpu.r[15] = pc;
        let first = match mem.fetch(&cpu, pc, len) {
            Ok(word) => word,
            Err(trap) => { stop = Some((trap, pc)); break }
        };
        let end = if thumb { first == BKPT_THUMB as u32 } else { first == BKPT_ARM };
        // Outside the case there is nothing but breakpoints (or literals nobody may branch to).
        if !code.contains(&pc) && thumb != case.cpu.thumb() && pc >> 12 == CODE_VA >> 12 {
            return Run::Skipped("reached the code page's breakpoints in the other instruction set");
        }
        if end || !code.contains(&pc) { stop = Some((Trap::Breakpoint, pc)); break }
        let wide = thumb && first >> 11 >= 0x1d;
        let word = if wide {
            match mem.fetch(&cpu, pc.wrapping_add(2), 2) {
                Ok(second) => first << 16 | second,
                // The abort address is the second halfword's, the return address the instruction's.
                Err(trap) => { stop = Some((trap, pc)); break }
            }
        } else { first };
        cpu.next_pc = pc.wrapping_add(if wide { 4 } else { len });
        before = Flat::of(&cpu);
        let old_cpsr = cpu.cpsr;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if thumb { (engine.thumb)(&mut cpu, mem, word, wide) } else { (engine.arm)(&mut cpu, mem, word) }
        }));
        match result {
            Err(panic) => {
                let text = panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()));
                return Run::Failed(format!("panicked: {}", text.unwrap_or_default()));
            }
            Ok(Ok(())) => {}
            Ok(Err(trap)) => {
                // SVC returns to the next instruction, so its saved IT state is the advanced one.
                saved_cpsr = cpu.cpsr;
                if matches!(trap, Trap::Svc(_)) && cpu.cpsr == old_cpsr && thumb { cpu.cpsr = advance_it(old_cpsr) }
                stop = Some((trap, pc));
                break;
            }
        }
    }
    if mem.reached_runner { return Run::Skipped("reached the runner's pages") }
    let Some((trap, pc)) = stop else { return Run::Skipped("step limit") };
    let vector = match trap {
        Trap::Undefined => UND,
        Trap::Svc(_) => SVC,
        Trap::Breakpoint => { cpu.cp15.ifsr = FSR_DEBUG; PABT }
        Trap::Fault(Fault { access: Access::Fetch, fsr, far }) => { cpu.cp15.ifsr = fsr; cpu.cp15.ifar = far; PABT }
        Trap::Fault(Fault { fsr, far, .. }) => { cpu.cp15.dfsr = fsr; cpu.cp15.dfar = far; DABT }
        Trap::Hypercall(_) => return Run::Skipped("hypercall"),
        Trap::Wfi | Trap::Wfe => return Run::Skipped("wait for interrupt or event"),
    };
    if engine.core_exceptions {
        // `take` advances ITSTATE for SVC itself.
        if vector == SVC { cpu.cpsr = saved_cpsr }
        exception::take(&mut cpu, trap);
        if cpu.next_pc != cpu.cp15.vbar + vector * 4 { return Run::Failed(format!("took the wrong vector: {:#x}", cpu.next_pc)) }
    } else { enter(&mut cpu, vector, pc) }
    let mut state = Flat::of(&cpu);
    state.words[crate::case::FIELDS.iter().position(|f| *f == Field::Vector).unwrap()] = vector;
    let mut data = vec![0; DATA_LEN as usize];
    assert!(mem.ram.read(slot + DATA, &mut data));
    Run::Done(Box::new(Outcome { state, data, pc, before: Some(before) }))
}
