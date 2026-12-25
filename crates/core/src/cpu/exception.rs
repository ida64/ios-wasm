//! Exception entry. Register banking and the CPSR live in `arm`; returns go through
//! `arm::exception_return` with the SPSR of the current mode.
use super::cp15::{SCTLR_EE, SCTLR_RESET, SCTLR_TE, SCTLR_V};
use super::state::{CPSR_A, CPSR_F, CPSR_I, CPSR_T};
use super::{Access, CpuState, Trap, arm, thumb};

const CPSR_E: u32 = 1 << 9;
/// Mode, T, E, J and ITSTATE: replaced as a whole on entry.
const REPLACED: u32 = 0x0700_fe3f;
const HIGH_VECTORS: u32 = 0xffff_0000;
/// IFSR status of a debug event (BKPT).
const FSR_DEBUG_EVENT: u32 = 2;
const FSR_WNR: u32 = 1 << 11;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exception {
    Undefined,
    Svc,
    PrefetchAbort,
    DataAbort,
    Irq,
    /// The generic timer interrupt: an IRQ with its own vector.
    Decrementer,
    Fiq,
}

/// Puts the CPU in its reset state, ready to fetch from the reset vector.
pub fn reset(cpu: &mut CpuState) {
    let epoch = cpu.tlb_epoch.wrapping_add(1);
    *cpu = CpuState::new(cpu.cpu_id);
    cpu.tlb_epoch = epoch;
    cpu.cp15.sctlr = SCTLR_RESET;
}

/// Takes an exception. For synchronous exceptions `r[15]` is the instruction that caused it;
/// for interrupts and SVC, `next_pc` is the instruction to resume at.
/// Abort status and address registers are set by [`take`], not here.
pub fn enter(cpu: &mut CpuState, exception: Exception) {
    use Exception::*;
    let (pc, next) = (cpu.r[15], cpu.next_pc);
    let (mode, vector, masks, lr) = match exception {
        Undefined => (0x1b, 0x04, CPSR_I, pc.wrapping_add(if cpu.thumb() { 2 } else { 4 })),
        Svc => (0x13, 0x08, CPSR_I, next),
        PrefetchAbort => (0x17, 0x0c, CPSR_I | CPSR_A, pc.wrapping_add(4)),
        DataAbort => (0x17, 0x10, CPSR_I | CPSR_A, pc.wrapping_add(8)),
        Irq => (0x12, 0x18, CPSR_I | CPSR_A, next.wrapping_add(4)),
        Decrementer => (0x12, 0x1c, CPSR_I | CPSR_A, next.wrapping_add(4)),
        Fiq => (0x11, 0x1c, CPSR_I | CPSR_A | CPSR_F, next.wrapping_add(4)),
    };
    let sctlr = cpu.cp15.sctlr;
    let saved = cpu.cpsr;
    let mut cpsr = saved & !REPLACED | mode | masks;
    if sctlr & SCTLR_TE != 0 { cpsr |= CPSR_T }
    if sctlr & SCTLR_EE != 0 { cpsr |= CPSR_E }
    arm::set_cpsr(cpu, cpsr);
    if let Some(spsr) = arm::spsr(cpu) { *spsr = saved }
    cpu.r[14] = lr;
    // An interrupted LDREX/STREX sequence must start over.
    cpu.excl_valid = 0;
    let base = if sctlr & SCTLR_V != 0 { HIGH_VECTORS } else { cpu.cp15.vbar };
    cpu.next_pc = base.wrapping_add(vector);
}

/// Turns a trap from `step` into the exception the guest sees, fault registers included.
/// Traps the machine handles itself come back; execution then resumes at `next_pc`, and ITSTATE
/// has already been moved past the instruction.
pub fn take(cpu: &mut CpuState, trap: Trap) -> Option<Trap> {
    let exception = match trap {
        Trap::Undefined => Exception::Undefined,
        Trap::Svc(_) => {
            if cpu.thumb() { thumb::advance_it(cpu) }
            Exception::Svc
        }
        // IFAR is UNKNOWN for a debug event, so it keeps its value.
        Trap::Breakpoint => {
            cpu.cp15.ifsr = FSR_DEBUG_EVENT;
            Exception::PrefetchAbort
        }
        Trap::Fault(f) if f.access == Access::Fetch => {
            cpu.cp15.ifsr = f.fsr & !FSR_WNR;
            cpu.cp15.ifar = f.far;
            Exception::PrefetchAbort
        }
        Trap::Fault(f) => {
            cpu.cp15.dfsr = f.fsr;
            cpu.cp15.dfar = f.far;
            Exception::DataAbort
        }
        Trap::Hypercall(_) | Trap::Wfi | Trap::Wfe => {
            if cpu.thumb() { thumb::advance_it(cpu) }
            return Some(trap);
        }
    };
    enter(cpu, exception);
    None
}

/// The interrupt to take before the next instruction, if any input is asserted and unmasked.
/// `irq` is the AIC output and has priority over `timer`, which shares its mask bit.
pub fn pending(cpu: &CpuState, irq: bool, timer: bool, fiq: bool) -> Option<Exception> {
    if fiq && cpu.cpsr & CPSR_F == 0 { return Some(Exception::Fiq) }
    if cpu.cpsr & CPSR_I != 0 { return None }
    if irq { return Some(Exception::Irq) }
    timer.then_some(Exception::Decrementer)
}

#[cfg(test)]
mod tests {
    use super::super::Fault;
    use super::super::state::{Bank, C, N};
    use super::*;

    const USR: u32 = 0x10;
    const MODES: [(u32, Bank); 7] = [
        (0x10, Bank::Usr), (0x11, Bank::Fiq), (0x12, Bank::Irq), (0x13, Bank::Svc),
        (0x17, Bank::Abt), (0x1b, Bank::Und), (0x1f, Bank::Usr),
    ];

    /// Every register of every bank holds a distinct value; the CPU is in user mode.
    fn cpu(cpsr: u32) -> CpuState {
        let mut c = CpuState::new(0);
        c.cpsr = USR;
        for i in 0..13 { c.r[i] = i as u32 }
        c.r[13] = 0xd00;
        c.r[14] = 0xe00;
        for b in 1..6 {
            c.banked_sp[b] = 0xd00 + b as u32;
            c.banked_lr[b] = 0xe00 + b as u32;
        }
        c.fiq_r8_r12 = [0xf8, 0xf9, 0xfa, 0xfb, 0xfc];
        arm::set_cpsr(&mut c, cpsr);
        c.r[15] = 0x1000;
        c.next_pc = if c.thumb() { 0x1002 } else { 0x1004 };
        c
    }

    #[test]
    fn every_mode_switch_shows_the_right_bank_and_loses_nothing() {
        for (from, from_bank) in MODES {
            for (to, to_bank) in MODES {
                let mut c = cpu(from);
                assert_eq!((c.r[13], c.r[14]), (0xd00 + from_bank as u32, 0xe00 + from_bank as u32));
                arm::set_cpsr(&mut c, to);
                assert_eq!((c.r[13], c.r[14]), (0xd00 + to_bank as u32, 0xe00 + to_bank as u32), "{from:x}->{to:x}");
                let high = if to_bank == Bank::Fiq { [0xf8, 0xf9, 0xfa, 0xfb, 0xfc] } else { [8, 9, 10, 11, 12] };
                assert_eq!(c.r[8..13], high);
                assert_eq!(c.r[..8], [0, 1, 2, 3, 4, 5, 6, 7]);
                c.r[13] = 0x5555;
                c.r[12] = 0x6666;
                arm::set_cpsr(&mut c, from);
                arm::set_cpsr(&mut c, to);
                assert_eq!((c.r[13], c.r[12]), (0x5555, 0x6666));
            }
        }
    }

    #[test]
    fn entry_sets_mode_vector_masks_and_link_for_arm_and_thumb() {
        use Exception::*;
        let i = CPSR_I;
        let ia = CPSR_I | CPSR_A;
        for (e, mode, vector, masks, lr_arm, lr_thumb) in [
            (Undefined, 0x1b, 0x04, i, 0x1004, 0x1002),
            (Svc, 0x13, 0x08, i, 0x1004, 0x1002),
            (PrefetchAbort, 0x17, 0x0c, ia, 0x1004, 0x1004),
            (DataAbort, 0x17, 0x10, ia, 0x1008, 0x1008),
            (Irq, 0x12, 0x18, ia, 0x1008, 0x1006),
            (Decrementer, 0x12, 0x1c, ia, 0x1008, 0x1006),
            (Fiq, 0x11, 0x1c, ia | CPSR_F, 0x1008, 0x1006),
        ] {
            for (from, _) in MODES {
                for (state, lr) in [(0, lr_arm), (CPSR_T, lr_thumb)] {
                    let old = from | state | N | C;
                    let mut c = cpu(old);
                    c.excl_valid = 1;
                    enter(&mut c, e);
                    assert_eq!(c.cpsr, mode | masks | N | C, "{e:?} from {old:x}");
                    assert_eq!(c.next_pc, vector);
                    assert_eq!(c.r[14], lr, "{e:?} from {old:x}");
                    assert_eq!(arm::spsr(&mut c).copied(), Some(old));
                    assert_eq!(c.excl_valid, 0);
                }
            }
        }
    }

    #[test]
    fn returning_through_spsr_restores_mode_registers_and_state() {
        use Exception::*;
        for e in [Undefined, Svc, PrefetchAbort, DataAbort, Irq, Decrementer, Fiq] {
            for (from, _) in MODES {
                for state in [0, CPSR_T | 0x0600_fc00] {
                    let mut c = cpu(from | state);
                    let before = c.clone();
                    enter(&mut c, e);
                    c.r[13] = 0;
                    let saved = *arm::spsr(&mut c).unwrap();
                    arm::exception_return(&mut c, 0x1000, saved);
                    assert_eq!((c.cpsr, c.next_pc), (before.cpsr, 0x1000));
                    let same = arm::bank(c.cpsr) == arm::bank(match e {
                        Undefined => 0x1b, Svc => 0x13, PrefetchAbort | DataAbort => 0x17, Fiq => 0x11, _ => 0x12,
                    });
                    if !same { assert_eq!(c.r[..15], before.r[..15], "{e:?} from {from:x}") }
                }
            }
        }
    }

    #[test]
    fn return_aligns_to_the_restored_instruction_set() {
        let mut c = cpu(0x13);
        arm::exception_return(&mut c, 0x2003, USR | CPSR_T);
        assert_eq!(c.next_pc, 0x2002);
        let mut c = cpu(0x13);
        arm::exception_return(&mut c, 0x2003, USR);
        assert_eq!(c.next_pc, 0x2000);
    }

    #[test]
    fn vectors_follow_vbar_v_te_and_ee() {
        let mut c = cpu(USR | CPSR_E);
        c.cp15.vbar = 0x8000_0020;
        enter(&mut c, Exception::Irq);
        assert_eq!((c.next_pc, c.cpsr & (CPSR_T | CPSR_E)), (0x8000_0038, 0));

        let mut c = cpu(USR);
        c.cp15.vbar = 0x8000_0020;
        c.cp15.sctlr = SCTLR_V | SCTLR_TE | SCTLR_EE;
        enter(&mut c, Exception::Decrementer);
        assert_eq!((c.next_pc, c.cpsr & (CPSR_T | CPSR_E)), (0xffff_001c, CPSR_T | CPSR_E));
    }

    #[test]
    fn masks_only_ever_get_added() {
        let mut c = cpu(USR | CPSR_A | CPSR_F);
        enter(&mut c, Exception::Svc);
        assert_eq!(c.cpsr & 0x1c0, CPSR_A | CPSR_F | CPSR_I);
        let mut c = cpu(USR);
        enter(&mut c, Exception::DataAbort);
        assert_eq!(c.cpsr & CPSR_F, 0);
    }

    #[test]
    fn aborts_set_their_own_fault_registers() {
        let mut c = cpu(USR);
        let fault = |access, fsr, far| Trap::Fault(Fault { access, fsr, far });
        assert_eq!(take(&mut c, fault(Access::Write, 0x807, 0x4000)), None);
        assert_eq!((c.cp15.dfsr, c.cp15.dfar, c.cp15.ifsr, c.cp15.ifar), (0x807, 0x4000, 0, 0));
        assert_eq!((c.next_pc, c.r[14]), (0x10, 0x1008));

        // The faulting page can be the second half of a Thumb instruction.
        let mut c = cpu(USR | CPSR_T);
        assert_eq!(take(&mut c, fault(Access::Fetch, 0x005, 0x1002)), None);
        assert_eq!((c.cp15.ifsr, c.cp15.ifar, c.cp15.dfsr), (5, 0x1002, 0));
        assert_eq!((c.next_pc, c.r[14]), (0x0c, 0x1004));

        let mut c = cpu(USR | CPSR_T);
        assert_eq!(take(&mut c, Trap::Breakpoint), None);
        assert_eq!((c.cp15.ifsr, c.next_pc, c.r[14]), (2, 0x0c, 0x1004));
    }

    #[test]
    fn it_state_advances_past_svc_but_not_past_a_fault() {
        // ITSTATE 0b0000_1100: EQ, two instructions left.
        let it = 0x0000_0c00;
        let mut c = cpu(USR | CPSR_T | it);
        assert_eq!(take(&mut c, Trap::Svc(0)), None);
        assert_eq!(arm::spsr(&mut c).copied(), Some(USR | CPSR_T | 0x0000_1800));
        assert_eq!(c.cpsr & 0x0600_fc00, 0);

        let mut c = cpu(USR | CPSR_T | it);
        assert_eq!(take(&mut c, Trap::Undefined), None);
        assert_eq!(arm::spsr(&mut c).copied(), Some(USR | CPSR_T | it));
    }

    #[test]
    fn machine_traps_leave_the_mode_alone() {
        for t in [Trap::Wfi, Trap::Wfe, Trap::Hypercall(0x4e42)] {
            let mut c = cpu(USR);
            let before = c.clone();
            assert_eq!(take(&mut c, t), Some(t));
            assert_eq!(c, before);
        }
    }

    #[test]
    fn interrupt_priority_and_masking() {
        use Exception::*;
        let c = cpu(USR);
        assert_eq!(pending(&c, true, true, true), Some(Fiq));
        assert_eq!(pending(&c, true, true, false), Some(Irq));
        assert_eq!(pending(&c, false, true, false), Some(Decrementer));
        assert_eq!(pending(&c, false, false, false), None);
        let c = cpu(USR | CPSR_I);
        assert_eq!(pending(&c, true, true, false), None);
        assert_eq!(pending(&c, true, true, true), Some(Fiq));
        let c = cpu(USR | CPSR_F);
        assert_eq!(pending(&c, false, true, true), Some(Decrementer));
        assert_eq!(pending(&c, false, false, true), None);
    }

    #[test]
    fn reset_masks_everything_and_starts_at_zero() {
        let mut c = cpu(USR);
        c.cpu_id = 1;
        c.cp15.vbar = 0x8000_0000;
        c.tlb_epoch = 7;
        reset(&mut c);
        assert_eq!((c.cpsr, c.next_pc, c.cpu_id, c.tlb_epoch), (0x1d3, 0, 1, 8));
        assert_eq!((c.cp15.sctlr, c.cp15.vbar, c.cp15.cntv_cval), (SCTLR_RESET, 0, u64::MAX));
    }
}
