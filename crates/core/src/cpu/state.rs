//! Architectural state. `repr(C)`: generated wasm addresses fields through `offset_of!`.
pub const N: u32 = 1 << 31;
pub const Z: u32 = 1 << 30;
pub const C: u32 = 1 << 29;
pub const V: u32 = 1 << 28;
pub const CPSR_T: u32 = 1 << 5;
pub const CPSR_F: u32 = 1 << 6;
pub const CPSR_I: u32 = 1 << 7;
pub const CPSR_A: u32 = 1 << 8;

/// Index into the banked arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Bank { Usr, Svc, Abt, Und, Irq, Fiq }

#[repr(C)]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cp15 {
    pub sctlr: u32, pub actlr: u32, pub cpacr: u32,
    pub ttbr0: u32, pub ttbr1: u32, pub ttbcr: u32, pub dacr: u32,
    pub dfsr: u32, pub ifsr: u32, pub dfar: u32, pub ifar: u32, pub par: u32,
    pub prrr: u32, pub nmrr: u32, pub vbar: u32, pub contextidr: u32,
    pub tpidrurw: u32, pub tpidruro: u32, pub tpidrprw: u32, pub csselr: u32,
    pub cntkctl: u32, pub cntv_ctl: u32, pub cntv_cval: u64, pub cntvoff: u64,
    /// Implementation-defined, performance-monitor and debug registers; `cp15` owns the index mapping.
    pub imp: [[u32; 32]; 4],
}

#[repr(C)]
#[derive(Clone, Debug, PartialEq)]
pub struct CpuState {
    /// Current-mode registers. While an instruction executes, `r[15]` is its own address
    /// (not +8/+4) and `next_pc` is where execution continues; branches write `next_pc`.
    pub r: [u32; 16],
    pub next_pc: u32,
    /// Full CPSR, flags and IT state included.
    pub cpsr: u32,
    pub fpscr: u32, pub fpexc: u32,
    pub d: [u64; 32],
    /// Inactive copies; the current mode's live values are in `r`.
    pub banked_sp: [u32; 6], pub banked_lr: [u32; 6], pub spsr: [u32; 6],
    pub usr_r8_r12: [u32; 5], pub fiq_r8_r12: [u32; 5],
    /// Local exclusive monitor.
    pub excl_valid: u32, pub excl_va: u32, pub excl_bytes: u32, pub excl_value: u64,
    /// Bumped on every TLB invalidation or translation-regime change.
    pub tlb_epoch: u32,
    pub cpu_id: u32,
    pub cp15: Cp15,
}
impl CpuState {
    /// Reset state: supervisor mode, interrupts masked, MMU off.
    pub fn new(cpu_id: u32) -> Self {
        Self {
            r: [0; 16], next_pc: 0, cpsr: 0x1d3, fpscr: 0, fpexc: 0, d: [0; 32],
            banked_sp: [0; 6], banked_lr: [0; 6], spsr: [0; 6], usr_r8_r12: [0; 5], fiq_r8_r12: [0; 5],
            excl_valid: 0, excl_va: 0, excl_bytes: 0, excl_value: 0, tlb_epoch: 0, cpu_id,
            cp15: Cp15 { cntv_cval: u64::MAX, ..Default::default() },
        }
    }
    pub fn thumb(&self) -> bool { self.cpsr & CPSR_T != 0 }
    pub fn privileged(&self) -> bool { self.cpsr & 0x1f != 0x10 }
    /// Value an instruction reads from register `n` (applies the PC offset).
    pub fn reg(&self, n: usize) -> u32 {
        if n == 15 { self.r[15].wrapping_add(if self.thumb() { 4 } else { 8 }) } else { self.r[n] }
    }
    /// BX-style branch: bit 0 selects Thumb.
    pub fn branch_exchange(&mut self, target: u32) {
        if target & 1 != 0 { self.cpsr |= CPSR_T; self.next_pc = target & !1 }
        else { self.cpsr &= !CPSR_T; self.next_pc = target & !3 }
    }
    /// ARM condition check for `cond` in 0..=15.
    pub fn condition(&self, cond: u32) -> bool {
        let f = |b: u32| self.cpsr & b != 0;
        let base = match cond >> 1 & 7 {
            0 => f(Z), 1 => f(C), 2 => f(N), 3 => f(V),
            4 => f(C) && !f(Z), 5 => f(N) == f(V), 6 => !f(Z) && f(N) == f(V), _ => return true,
        };
        base != (cond & 1 != 0)
    }
}
