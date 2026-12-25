//! ARMv7s (Swift) CPU. `step` functions take the instruction already fetched.
pub mod arm;
pub mod cp15;
pub mod exception;
pub mod mmu;
pub mod neon;
pub mod state;
pub mod thumb;
pub mod vfp;

use crate::bus::Size;
pub use state::CpuState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access { Read, Write, Fetch }

/// `fsr` is the short-descriptor DFSR/IFSR value, including the WnR bit for writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault { pub access: Access, pub fsr: u32, pub far: u32 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trap {
    Fault(Fault),
    Undefined,
    Svc(u32),
    Breakpoint,
    /// `HVC #imm`, accepted from every mode; it is the guest-to-host call.
    Hypercall(u32),
    Wfi,
    Wfe,
}

/// TLB and instruction-cache maintenance. Payloads are the raw register value:
/// MVA in bits 31:12, ASID in bits 7:0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Maintenance {
    TlbAll,
    TlbAsid(u32),
    TlbMva(u32),
    TlbMvaAllAsid(u32),
    IcacheAll,
    IcacheMva(u32),
}

/// Virtual memory as one CPU sees it. `user` forces unprivileged permissions (LDRT/STRT).
pub trait Memory {
    fn read(&mut self, cpu: &CpuState, va: u32, size: Size, user: bool) -> Result<u32, Trap>;
    fn write(&mut self, cpu: &CpuState, va: u32, size: Size, value: u32, user: bool) -> Result<(), Trap>;
    fn read64(&mut self, cpu: &CpuState, va: u32) -> Result<u64, Trap>;
    fn write64(&mut self, cpu: &CpuState, va: u32, value: u64) -> Result<(), Trap>;
    /// Atomic compare-and-swap of `bytes` (1, 2, 4 or 8), used by STREX. Returns whether it stored.
    fn compare_exchange(&mut self, cpu: &CpuState, va: u32, bytes: u32, old: u64, new: u64) -> Result<bool, Trap>;
    /// Applies maintenance to this CPU's TLB and translated code, and to the other cores' when
    /// `broadcast` is set. The default suits memories that cache nothing.
    fn maintain(&mut self, _cpu: &CpuState, _op: Maintenance, _broadcast: bool) {}
    /// Translates `va` to a full physical address without accessing it (ATS1C*).
    /// Memories without translation report `Undefined`.
    fn translate(&mut self, _cpu: &CpuState, _va: u32, _access: Access, _user: bool) -> Result<u32, Trap> {
        Err(Trap::Undefined)
    }
    /// Physical counter in 24 MHz ticks: monotonic and common to all cores, before `cntvoff`.
    /// Memories without a clock report `Undefined`.
    fn now(&mut self) -> Result<u64, Trap> { Err(Trap::Undefined) }
}
