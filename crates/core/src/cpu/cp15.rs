//! Coprocessor 15 (system control, generic timer) and 14 (debug) register access.
//!
//! Registers are named by `key`: one hex digit each for opc1, CRn, CRm and opc2, so
//! `MRC p15, 0, Rt, c13, c0, 4` is `0x0d04`.
//!
//! Registers that are only stored and read back live in `Cp15::imp`: word `i` belongs to
//! `STORED[i]`, words 120-122 are `CNTP_CVAL` and the OS lock, and words 124-127 are a bitmap of
//! the stored registers the guest has touched, reported by [`touched`].
//!
//! Memory is coherent and data caches are not modelled, so data-cache maintenance does nothing.
//! It does not raise the translation faults the architecture allows for unmapped addresses.
use super::{Access, CpuState, Maintenance, Memory, Trap};
use super::state::{C, N, V, Z};
use std::sync::atomic::{Ordering::SeqCst, fence};

pub const SCTLR_V: u32 = 1 << 13;
pub const SCTLR_EE: u32 = 1 << 25;
pub const SCTLR_TE: u32 = 1 << 30;
/// Reset value, which is also the set of bits that always read as one.
pub const SCTLR_RESET: u32 = 0x00c5_0078;
/// M, A, C, SW, Z, I, V, RR, EE, TRE, AFE and TE.
const SCTLR_WRITABLE: u32 = 0x7200_7c07;

const TIMER_HZ: u32 = 24_000_000;
const MIDR: u32 = 0x610f_0000;
/// 64-byte lines, PIPT instruction cache.
const CTR: u32 = 0x8444_c004;
/// Split L1, unified L2; coherency at L2, unification at L1.
const CLIDR: u32 = 0x0a20_0023;
/// L1D and L1I: 32 KiB, 8 ways, 64 sets. L2: 1 MiB, 8 ways, 2048 sets.
const CCSIDR: [u32; 3] = [0x7007_e03a, 0x2007_e03a, 0x70ff_e03a];
/// ID_PFR0-1, DFR0, AFR0, MMFR0-3: no ThumbEE, no Virtualization Extensions, v7.1 debug through
/// cp14 only, implementation-defined performance monitors, PXN, 32-bit physical addresses.
const ID_FEATURES: [u32; 8] =
    [0x0000_0131, 0x0001_0011, 0x0f00_0055, 0, 0x1020_1104, 0x2000_0000, 0x0124_0000, 0x0010_2211];
/// ID_ISAR0-5 and two reserved registers; ISAR0 announces SDIV/UDIV in both instruction sets.
const ID_ISAR: [u32; 8] =
    [0x0210_1110, 0x1311_2111, 0x2123_2041, 0x0111_2131, 0x1001_1142, 0, 0, 0];
/// Six breakpoints, two watchpoints, v7.1 debug: the comparators this kernel programs.
const DBGDIDR: u32 = 0x1515_0000;
const DBGDSCR_UDCC_DIS: u32 = 1 << 12;
/// RXfull and TXfull: no debugger is attached, so the channel is always empty.
const DBGDSCR_FULL: u32 = 3 << 29;
const OS_LOCK_KEY: u32 = 0xc5ac_ce55;

const CP14: u16 = 0x8000;
/// Keys of the stored registers in ascending order; bit 15 marks coprocessor 14.
const STORED: [u16; 87] = [
    0x0510, 0x0511, // ADFSR, AIFSR
    0x09c0, 0x09c1, 0x09c3, 0x09c5, 0x09d0, 0x09d1, 0x09d2, 0x09e0, 0x09e1, // architected PMU
    0x09f0, 0x09f1, 0x09f2, 0x09f3, 0x09f4, 0x09f5, 0x09f6, 0x09f7, // Apple PMU control
    0x0a30, 0x0a31, // AMAIR0, AMAIR1
    0x0e00, 0x0e21, // CNTFRQ, CNTP_CTL
    0x0f24, 0x0fc0, 0x0fc1, 0x0fc2, 0x0fc3,
    0x1902, 0x1903, // L2CTLR, L2ECTLR
    0x19f0, 0x19f1, 0x19f2, 0x19f3, 0x19f4, 0x19f5, 0x19f6, 0x19f7, // Apple PMU counters 0-3
    0x1f01, 0x1f02, 0x1f03, 0x1f04, 0x1f20, 0x1f22, 0x1f25, 0x1f26, 0x1f27, 0x1f36,
    0x29f0, 0x29f1, 0x29f2, 0x29f3, 0x29f4, 0x29f5, 0x29f6, 0x29f7, // Apple PMU counters 4-7
    0x2f03, 0x2f04, 0x2f05, 0x2f06, 0x3f02, 0x3f03, 0x3f05, 0x4f04, 0x4f05, 0x4f06,
    // DBGBVR0-5, DBGBCR0-5, DBGWVR0-1, DBGWCR0-1 and, at 0x0022, DBGDSCRext
    0x8004, 0x8005, 0x8006, 0x8007, 0x8014, 0x8015, 0x8016, 0x8017, 0x8022, 0x8024, 0x8025,
    0x8034, 0x8035, 0x8044, 0x8045, 0x8054, 0x8055,
    0x8060, 0x8070, 0x8134, 0x8144, // DBGWFAR, DBGVCR, DBGOSDLR, DBGPRCR
];
const CNTFRQ: usize = slot(0x0e00);
const CNTP_CTL: usize = slot(0x0e21);
const PMCNTEN: usize = slot(0x09c1);
const PMOVSR: usize = slot(0x09c3);
const PMUSERENR: usize = slot(0x09e0);
const PMINTEN: usize = slot(0x09e1);
const DBGDSCR: usize = slot(0x8022);
const CNTP_CVAL: usize = 120;
const OS_LOCK: usize = 122;
const TOUCHED: usize = 124;

const fn slot(key: u16) -> usize {
    let mut i = 0;
    while STORED[i] != key { i += 1 }
    i
}

fn imp(cpu: &CpuState, i: usize) -> u32 { cpu.cp15.imp[i / 32][i % 32] }
fn imp_mut(cpu: &mut CpuState, i: usize) -> &mut u32 { &mut cpu.cp15.imp[i / 32][i % 32] }

/// Finds a register that is stored but has no effect, and records that the guest used it.
fn stored(cpu: &mut CpuState, key: u16) -> Result<&mut u32, Trap> {
    let i = STORED.binary_search(&key).map_err(|_| Trap::Undefined)?;
    *imp_mut(cpu, TOUCHED + i / 32) |= 1 << (i % 32);
    Ok(imp_mut(cpu, i))
}

/// Stored-only registers the guest has accessed, as (coprocessor, key).
pub fn touched(cpu: &CpuState) -> impl Iterator<Item = (u32, u16)> + '_ {
    STORED.iter().enumerate()
        .filter(|&(i, _)| imp(cpu, TOUCHED + i / 32) >> (i % 32) & 1 != 0)
        .map(|(_, &key)| (if key & CP14 != 0 { 14 } else { 15 }, key & !CP14))
}

/// Executes MRC, MCR, MRRC or MCRR on coprocessor 14 or 15 in A32 encoding. Everything else,
/// CDP included, is undefined.
pub fn step<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Result<(), Trap> {
    if insn >> 28 == 15 { return Err(Trap::Undefined) }
    let cp15 = match insn >> 8 & 15 { 15 => true, 14 => false, _ => return Err(Trap::Undefined) };
    let load = insn >> 20 & 1 != 0;
    let rt = (insn >> 12 & 15) as usize;
    if insn >> 24 & 15 == 14 && insn & 0x10 != 0 {
        let key = ((insn >> 21 & 7) << 12 | (insn >> 16 & 15) << 8 | (insn & 15) << 4 | insn >> 5 & 7) as u16;
        if !cpu.privileged() && !user_access(cpu, cp15, key, load) { return Err(Trap::Undefined) }
        if load {
            let v = if cp15 { read(cpu, mem, key)? } else { debug_read(cpu, key)? };
            if rt == 15 {
                let flags = N | Z | C | V;
                cpu.cpsr = cpu.cpsr & !flags | v & flags;
            } else {
                cpu.r[rt] = v;
            }
            return Ok(());
        }
        if rt == 15 { return Err(Trap::Undefined) }
        let v = cpu.r[rt];
        return if cp15 { write(cpu, mem, key, v) } else { debug_write(cpu, key, v) };
    }
    if insn >> 21 & 0x7f == 0x62 {
        let rt2 = (insn >> 16 & 15) as usize;
        if rt == 15 || rt2 == 15 { return Err(Trap::Undefined) }
        let (op, crm) = (insn >> 4 & 15, insn & 15);
        if load {
            let v = if cp15 { read64(cpu, mem, op, crm)? } else { debug_read64(cpu, op, crm)? };
            cpu.r[rt] = v as u32;
            cpu.r[rt2] = (v >> 32) as u32;
            return Ok(());
        }
        let v = (cpu.r[rt2] as u64) << 32 | cpu.r[rt] as u64;
        return if cp15 { write64(cpu, op, crm, v) } else { Err(Trap::Undefined) };
    }
    Err(Trap::Undefined)
}

/// Whether user mode may use a 32-bit register transfer.
fn user_access(cpu: &CpuState, cp15: bool, key: u16, load: bool) -> bool {
    let timer = |bits: u32| cpu.cp15.cntkctl & bits != 0;
    if !cp15 {
        return match key {
            0x0000 | 0x0010 | 0x0100 | 0x0200 => load && debug_channel_open(cpu),
            0x0050 => debug_channel_open(cpu),
            0x7000 => load,
            _ => false,
        };
    }
    match key {
        0x0d02 => true,
        0x0d03 => load,
        0x0754 | 0x07a4 | 0x07a5 => !load, // CP15ISB, CP15DSB, CP15DMB
        0x0e00 => load && timer(3),
        0x0e20 | 0x0e21 => timer(1 << 9),
        0x0e30 | 0x0e31 => timer(1 << 8),
        0x09c0..=0x09d2 => imp(cpu, PMUSERENR) & 1 != 0,
        0x09e0 => load,
        _ => false,
    }
}
fn debug_channel_open(cpu: &CpuState) -> bool { imp(cpu, DBGDSCR) & DBGDSCR_UDCC_DIS == 0 }

fn read<M: Memory>(cpu: &mut CpuState, mem: &mut M, key: u16) -> Result<u32, Trap> {
    let c = &cpu.cp15;
    Ok(match key {
        0x0d04 => c.tpidrprw,
        0x0d03 => c.tpidruro,
        0x0d02 => c.tpidrurw,
        0x0d01 => c.contextidr,
        0x0d00 => 0, // FCSEIDR: no fast context switch extension
        0x0000 | 0x0004 | 0x0007 => MIDR,
        0x0001 => CTR,
        0x0002 | 0x0003 | 0x0006 => 0, // TCMTR, TLBTR, REVIDR
        0x0005 => 0x8000_0000 | cpu.cpu_id & 0xff,
        0x0010..=0x0017 => ID_FEATURES[(key & 7) as usize],
        0x0020..=0x0027 => ID_ISAR[(key & 7) as usize],
        0x0030..=0x007f => 0, // reserved identification space
        0x1000 => CCSIDR.get(c.csselr as usize).copied().unwrap_or(0),
        0x1001 => CLIDR,
        0x1007 => 0, // AIDR
        0x2000 => c.csselr,
        0x0100 => c.sctlr | SCTLR_RESET,
        0x0101 => c.actlr,
        0x0102 => c.cpacr,
        0x0200 => c.ttbr0,
        0x0201 => c.ttbr1,
        0x0202 => c.ttbcr,
        0x0300 => c.dacr,
        0x0500 => c.dfsr,
        0x0501 => c.ifsr,
        0x0600 => c.dfar,
        0x0602 => c.ifar,
        0x0740 => c.par,
        0x0a20 => c.prrr,
        0x0a21 => c.nmrr,
        0x0c00 => c.vbar,
        0x0e00 => match imp(cpu, CNTFRQ) { 0 => TIMER_HZ, hz => hz },
        0x0e10 => c.cntkctl,
        0x0e20 => physical_cval(cpu).wrapping_sub(mem.now()?) as u32,
        0x0e21 => timer_control(imp(cpu, CNTP_CTL), mem.now()?, physical_cval(cpu)),
        0x0e30 => c.cntv_cval.wrapping_sub(virtual_count(cpu, mem.now()?)) as u32,
        0x0e31 => timer_control(c.cntv_ctl, virtual_count(cpu, mem.now()?), c.cntv_cval),
        0x09c2 => *stored(cpu, 0x09c1)?, // PMCNTENCLR
        0x09c4 | 0x09c6 | 0x09c7 => 0,   // PMSWINC (write-only), PMCEID0, PMCEID1
        0x09e2 => *stored(cpu, 0x09e1)?, // PMINTENCLR
        _ if key & CP14 == 0 => *stored(cpu, key)?,
        _ => return Err(Trap::Undefined),
    })
}

fn write<M: Memory>(cpu: &mut CpuState, mem: &mut M, key: u16, v: u32) -> Result<(), Trap> {
    let c = &mut cpu.cp15;
    let epoch = &mut cpu.tlb_epoch;
    match key {
        0x0200 => update(&mut c.ttbr0, v, epoch),
        0x0201 => update(&mut c.ttbr1, v, epoch),
        0x0202 => update(&mut c.ttbcr, v & 0x37, epoch),
        0x0300 => update(&mut c.dacr, v, epoch),
        0x0d01 => update(&mut c.contextidr, v, epoch),
        0x0a20 => update(&mut c.prrr, v, epoch),
        0x0a21 => update(&mut c.nmrr, v, epoch),
        0x0100 => update(&mut c.sctlr, v & SCTLR_WRITABLE | SCTLR_RESET, epoch),
        0x0101 => c.actlr = v,
        0x0102 => c.cpacr = v & 0xc0f0_0000, // cp10, cp11, D32DIS and ASEDIS
        0x0d00 => {}
        0x0d02 => c.tpidrurw = v,
        0x0d03 => c.tpidruro = v,
        0x0d04 => c.tpidrprw = v,
        0x2000 => c.csselr = v & 0xf,
        0x0500 => c.dfsr = v,
        0x0501 => c.ifsr = v,
        0x0600 => c.dfar = v,
        0x0602 => c.ifar = v,
        // The kernel also writes the PMSA region numbers here; they do not exist on this CPU.
        0x0601 | 0x0610..=0x0681 if key & 7 < 2 => {}
        0x0740 => c.par = v,
        0x0c00 => c.vbar = v & !0x1f,

        0x0780..=0x0783 => {
            let access = if key & 1 != 0 { Access::Write } else { Access::Read };
            // Known limit: `Memory::translate` returns only the address, so SS (bit 1) and the
            // attributes (bits 10:2) read as 0, and a supersection has PA[23:12] filled in like a
            // small page. The address, F and the fault status are correct.
            cpu.cp15.par = match mem.translate(cpu, v, access, key & 2 != 0) {
                Ok(pa) => pa & !0xfff,
                Err(Trap::Fault(f)) => (f.fsr >> 7 & 0x20 | f.fsr >> 6 & 0x10 | f.fsr & 0xf) << 1 | 1,
                Err(other) => return Err(other),
            };
        }

        0x0710 => mem.maintain(cpu, Maintenance::IcacheAll, true),
        0x0750 | 0x0770 => mem.maintain(cpu, Maintenance::IcacheAll, false),
        // Reaches the whole inner-shareable domain with the Multiprocessing Extensions.
        0x0751 => mem.maintain(cpu, Maintenance::IcacheMva(v), true),
        0x0754 | 0x07a4 | 0x07a5 => fence(SeqCst),
        // Wait-for-interrupt slot (a no-op in ARMv7), branch predictor, data cache and prefetch.
        0x0704 | 0x0716 | 0x0756 | 0x0757 | 0x0760..=0x0762 | 0x07a1 | 0x07a2 | 0x07b1 | 0x07d1
        | 0x07e1 | 0x07e2 => {}
        // Apple's outer cache maintenance.
        0x0fa0..=0x0fa2 | 0x0fe0..=0x0fe2 => {}

        0x0830 => tlb(cpu, mem, Maintenance::TlbAll, true),
        0x0831 => tlb(cpu, mem, Maintenance::TlbMva(v), true),
        0x0832 => tlb(cpu, mem, Maintenance::TlbAsid(v), true),
        0x0833 => tlb(cpu, mem, Maintenance::TlbMvaAllAsid(v), true),
        0x0850 | 0x0860 | 0x0870 => tlb(cpu, mem, Maintenance::TlbAll, false),
        0x0851 | 0x0861 | 0x0871 => tlb(cpu, mem, Maintenance::TlbMva(v), false),
        0x0852 | 0x0862 | 0x0872 => tlb(cpu, mem, Maintenance::TlbAsid(v), false),
        0x0873 => tlb(cpu, mem, Maintenance::TlbMvaAllAsid(v), false),

        0x0e10 => c.cntkctl = v & 0x3ff,
        0x0e20 => {
            let cval = mem.now()?.wrapping_add(v as i32 as u64);
            set_physical_cval(cpu, cval);
        }
        0x0e21 => *imp_mut(cpu, CNTP_CTL) = v & 3,
        0x0e30 => {
            let now = mem.now()?;
            cpu.cp15.cntv_cval = virtual_count(cpu, now).wrapping_add(v as i32 as u64);
        }
        0x0e31 => c.cntv_ctl = v & 3,

        0x09c1 => *stored(cpu, STORED[PMCNTEN])? |= v,
        0x09c2 => *stored(cpu, STORED[PMCNTEN])? &= !v,
        0x09c3 => *stored(cpu, STORED[PMOVSR])? &= !v,
        0x09c4 => {} // PMSWINC: there are no event counters
        0x09e1 => *stored(cpu, STORED[PMINTEN])? |= v,
        0x09e2 => *stored(cpu, STORED[PMINTEN])? &= !v,
        _ if key & CP14 == 0 => *stored(cpu, key)? = v,
        _ => return Err(Trap::Undefined),
    }
    Ok(())
}

/// Writes a register that takes part in translation.
fn update(register: &mut u32, v: u32, epoch: &mut u32) {
    if *register != v {
        *register = v;
        *epoch = epoch.wrapping_add(1);
    }
}

fn tlb<M: Memory>(cpu: &mut CpuState, mem: &mut M, op: Maintenance, broadcast: bool) {
    cpu.tlb_epoch = cpu.tlb_epoch.wrapping_add(1);
    mem.maintain(cpu, op, broadcast);
}

// ---- Generic timer ----

fn virtual_count(cpu: &CpuState, now: u64) -> u64 { now.wrapping_sub(cpu.cp15.cntvoff) }
fn physical_cval(cpu: &CpuState) -> u64 {
    (imp(cpu, CNTP_CVAL + 1) as u64) << 32 | imp(cpu, CNTP_CVAL) as u64
}
fn set_physical_cval(cpu: &mut CpuState, v: u64) {
    *imp_mut(cpu, CNTP_CVAL) = v as u32;
    *imp_mut(cpu, CNTP_CVAL + 1) = (v >> 32) as u32;
}
/// CNTx_CTL as read: ISTATUS is computed and only meaningful while ENABLE is set.
fn timer_control(ctl: u32, count: u64, cval: u64) -> u32 {
    ctl & 3 | ((ctl & 1 != 0 && count >= cval) as u32) << 2
}

/// Level of the virtual timer interrupt at guest time `now`.
pub fn virtual_timer_pending(cpu: &CpuState, now: u64) -> bool {
    cpu.cp15.cntv_ctl & 3 == 1 && virtual_count(cpu, now) >= cpu.cp15.cntv_cval
}
/// Guest time at which the virtual timer interrupt asserts; `None` when it cannot.
pub fn virtual_timer_deadline(cpu: &CpuState) -> Option<u64> {
    if cpu.cp15.cntv_ctl & 3 != 1 { return None }
    cpu.cp15.cntv_cval.checked_add(cpu.cp15.cntvoff)
}

fn read64<M: Memory>(cpu: &CpuState, mem: &mut M, op: u32, crm: u32) -> Result<u64, Trap> {
    timer64_access(cpu, op, crm)?;
    match op {
        0 => mem.now(),
        1 => Ok(virtual_count(cpu, mem.now()?)),
        2 => Ok(physical_cval(cpu)),
        _ => Ok(cpu.cp15.cntv_cval),
    }
}
fn write64(cpu: &mut CpuState, op: u32, crm: u32, v: u64) -> Result<(), Trap> {
    timer64_access(cpu, op, crm)?;
    match op {
        2 => set_physical_cval(cpu, v),
        3 => cpu.cp15.cntv_cval = v,
        _ => return Err(Trap::Undefined),
    }
    Ok(())
}
/// Accepts CNTPCT, CNTVCT, CNTP_CVAL and CNTV_CVAL (opc1 0-3), subject to CNTKCTL in user mode.
fn timer64_access(cpu: &CpuState, op: u32, crm: u32) -> Result<(), Trap> {
    let user_bit = match (crm, op) {
        (14, 0) => 1,
        (14, 1) => 1 << 1,
        (14, 2) => 1 << 9,
        (14, 3) => 1 << 8,
        _ => return Err(Trap::Undefined),
    };
    if cpu.privileged() || cpu.cp15.cntkctl & user_bit != 0 { Ok(()) } else { Err(Trap::Undefined) }
}

// ---- Coprocessor 14: debug registers without a debugger; comparators never match ----

fn debug_read(cpu: &mut CpuState, key: u16) -> Result<u32, Trap> {
    Ok(match key {
        0x0000 => DBGDIDR,
        0x0010 => imp(cpu, DBGDSCR),              // DBGDSCRint
        0x0050 => 0,                              // DBGDTRRXint
        0x0100 | 0x0200 | 0x07e6 => 0,            // DBGDRAR, DBGDSAR, DBGAUTHSTATUS
        0x0114 => 1 << 3 | imp(cpu, OS_LOCK) << 1, // DBGOSLSR: lock implemented
        0x0154 => 1 | imp(cpu, OS_LOCK) << 5,     // DBGPRSR: powered up
        0x7000 | 0x7100 | 0x7200 => 0,            // trivial Jazelle
        _ => *stored(cpu, key | CP14)?,
    })
}
fn debug_write(cpu: &mut CpuState, key: u16, v: u32) -> Result<(), Trap> {
    match key {
        0x0050 | 0x7100 | 0x7200 => {} // DBGDTRTXint: nobody reads the channel
        0x0104 => *imp_mut(cpu, OS_LOCK) = (v == OS_LOCK_KEY) as u32,
        0x0022 => *stored(cpu, key | CP14)? = v & !DBGDSCR_FULL,
        _ => *stored(cpu, key | CP14)? = v,
    }
    Ok(())
}
/// 64-bit DBGDRAR and DBGDSAR: no memory-mapped debug registers.
fn debug_read64(cpu: &CpuState, op: u32, crm: u32) -> Result<u64, Trap> {
    if op != 0 || !matches!(crm, 1 | 2) { return Err(Trap::Undefined) }
    if cpu.privileged() || debug_channel_open(cpu) { Ok(0) } else { Err(Trap::Undefined) }
}

#[cfg(test)]
mod tests {
    use super::super::Fault;
    use super::*;
    use crate::bus::Size;

    struct Mock {
        now: u64,
        log: Vec<(Maintenance, bool)>,
        translated: Vec<(u32, Access, bool)>,
        result: Result<u32, Trap>,
    }
    fn mock() -> Mock { Mock { now: 0, log: vec![], translated: vec![], result: Err(Trap::Undefined) } }
    impl Memory for Mock {
        fn read(&mut self, _: &CpuState, _: u32, _: Size, _: bool) -> Result<u32, Trap> { unreachable!() }
        fn write(&mut self, _: &CpuState, _: u32, _: Size, _: u32, _: bool) -> Result<(), Trap> { unreachable!() }
        fn read64(&mut self, _: &CpuState, _: u32) -> Result<u64, Trap> { unreachable!() }
        fn write64(&mut self, _: &CpuState, _: u32, _: u64) -> Result<(), Trap> { unreachable!() }
        fn compare_exchange(&mut self, _: &CpuState, _: u32, _: u32, _: u64, _: u64) -> Result<bool, Trap> { unreachable!() }
        fn maintain(&mut self, _: &CpuState, op: Maintenance, broadcast: bool) { self.log.push((op, broadcast)) }
        fn translate(&mut self, _: &CpuState, va: u32, access: Access, user: bool) -> Result<u32, Trap> {
            self.translated.push((va, access, user));
            self.result
        }
        fn now(&mut self) -> Result<u64, Trap> { Ok(self.now) }
    }

    fn encode(cp: u32, load: bool, key: u32, rt: u32) -> u32 {
        0xee00_0010 | (key >> 12 & 7) << 21 | (load as u32) << 20 | (key >> 8 & 15) << 16
            | rt << 12 | cp << 8 | (key & 7) << 5 | key >> 4 & 15
    }
    fn encode64(cp: u32, load: bool, op: u32, crm: u32) -> u32 {
        0xec40_0000 | (load as u32) << 20 | 1 << 16 | cp << 8 | op << 4 | crm
    }
    fn mrc(c: &mut CpuState, m: &mut Mock, cp: u32, key: u32) -> Result<u32, Trap> {
        step(c, m, encode(cp, true, key, 3)).map(|_| c.r[3])
    }
    fn mcr(c: &mut CpuState, m: &mut Mock, cp: u32, key: u32, v: u32) -> Result<(), Trap> {
        c.r[2] = v;
        step(c, m, encode(cp, false, key, 2))
    }
    const UNDEF: Result<u32, Trap> = Err(Trap::Undefined);

    /// Every register transfer in the 14G61 kernel and its kexts, as (cp, reads, writes).
    const KERNEL: [(u32, &[u32], &[u32]); 2] = [
        (15, &[
            0x0000, 0x0001, 0x0005, 0x0010, 0x0011, 0x0012, 0x0013, 0x0014, 0x0015, 0x0016, 0x0017,
            0x0020, 0x0021, 0x0022, 0x0023, 0x0024, 0x0025, 0x0026, 0x0027, 0x0100, 0x0101, 0x0102,
            0x0200, 0x0201, 0x0202, 0x0500, 0x0501, 0x0510, 0x0511, 0x0600, 0x0602, 0x0740,
            0x09c0, 0x09c1, 0x09c2, 0x09c3, 0x09c4, 0x09c5, 0x09d0, 0x09d1, 0x09d2,
            0x09f0, 0x09f1, 0x09f2, 0x09f3, 0x09f4, 0x09f5, 0x09f6, 0x0c00, 0x0d01, 0x0d02, 0x0d03,
            0x0d04, 0x0e30, 0x0f24, 0x0fc0, 0x0fc1, 0x0fc2, 0x0fc3, 0x1000, 0x1001, 0x1902,
            0x19f0, 0x19f1, 0x19f2, 0x19f3, 0x19f4, 0x19f5, 0x19f6, 0x19f7, 0x1f01, 0x1f02, 0x1f03,
            0x1f04, 0x1f22, 0x1f25, 0x1f26, 0x1f27, 0x1f36, 0x2000, 0x29f0, 0x29f1, 0x29f2, 0x29f3,
            0x29f4, 0x29f5, 0x29f6, 0x29f7, 0x2f03, 0x2f04, 0x2f05, 0x2f06, 0x3f02, 0x3f03, 0x3f05,
            0x4f04, 0x4f05, 0x4f06,
        ], &[
            0x0100, 0x0101, 0x0102, 0x0200, 0x0201, 0x0202, 0x0300, 0x0500, 0x0501, 0x0600, 0x0601,
            0x0610, 0x0611, 0x0620, 0x0621, 0x0630, 0x0631, 0x0640, 0x0641, 0x0650, 0x0651, 0x0660,
            0x0661, 0x0670, 0x0671, 0x0680, 0x0681, 0x0750, 0x0751, 0x0756, 0x0760, 0x0761, 0x0762,
            0x0770, 0x0780, 0x0781, 0x0782, 0x07a1, 0x07a2, 0x07e1, 0x07e2, 0x0830, 0x0831, 0x0832,
            0x0833, 0x0870, 0x0872, 0x09c0, 0x09c1, 0x09c2, 0x09c3, 0x09c4, 0x09c5, 0x09d0, 0x09d1,
            0x09d2, 0x09e0, 0x09e1, 0x09e2, 0x09f0, 0x09f1, 0x09f2, 0x09f3, 0x09f4, 0x09f5, 0x09f6,
            0x0a20, 0x0a21, 0x0c00, 0x0d01, 0x0d02, 0x0d03, 0x0d04, 0x0e10, 0x0e30, 0x0e31, 0x0f24,
            0x0fa0, 0x0fa1, 0x0fa2, 0x0fc0, 0x0fc1, 0x0fc2, 0x0fc3, 0x0fe0, 0x0fe1, 0x0fe2, 0x1902,
            0x19f0, 0x19f1, 0x19f2, 0x19f3, 0x19f4, 0x19f5, 0x19f6, 0x19f7, 0x1f01, 0x1f02, 0x1f03,
            0x1f04, 0x1f20, 0x1f22, 0x1f36, 0x2000, 0x29f0, 0x29f1, 0x29f2, 0x29f3, 0x29f4, 0x29f5,
            0x29f6, 0x29f7, 0x3f02, 0x3f03, 0x4f04,
        ]),
        (14, &[0x0000, 0x0010, 0x0050], &[
            0x0004, 0x0005, 0x0006, 0x0007, 0x0014, 0x0015, 0x0016, 0x0017, 0x0022, 0x0024, 0x0025,
            0x0034, 0x0035, 0x0044, 0x0045, 0x0050, 0x0054, 0x0055, 0x0104,
        ]),
    ];
    /// The subset user mode may use with every enable bit clear.
    const USER_READS: [(u32, u32); 6] =
        [(15, 0x0d02), (15, 0x0d03), (15, 0x09e0), (14, 0x0000), (14, 0x0010), (14, 0x0050)];

    #[test]
    fn every_kernel_encoding_is_handled_and_closed_to_user_mode() {
        for (cp, reads, writes) in KERNEL {
            for (keys, load) in [(reads, true), (writes, false)] {
                for &key in keys {
                    let (mut c, mut m) = (CpuState::new(0), mock());
                    m.result = Ok(0);
                    assert_eq!(step(&mut c, &mut m, encode(cp, load, key, 1)), Ok(()), "p{cp} {key:04x} {load}");
                    let mut c = CpuState::new(0);
                    c.cpsr = 0x10;
                    let user = if load { USER_READS.contains(&(cp, key)) } else { matches!((cp, key), (15, 0x0d02) | (14, 0x0050)) };
                    let before = c.clone();
                    let result = step(&mut c, &mut m, encode(cp, load, key, 1));
                    assert_eq!(result.is_ok(), user, "user p{cp} {key:04x} {load}");
                    if !user { assert_eq!(c, before) }
                }
            }
        }
    }

    #[test]
    fn literal_encodings_reach_the_right_registers() {
        let (mut c, mut m) = (CpuState::new(1), mock());
        c.cp15.tpidrprw = 0x1234;
        step(&mut c, &mut m, 0xee1d_df90).unwrap(); // mrc p15, 0, sp, c13, c0, 4
        assert_eq!(c.r[13], 0x1234);
        step(&mut c, &mut m, 0xee10_6fb0).unwrap(); // mrc p15, 0, r6, c0, c0, 5
        assert_eq!(c.r[6], 0x8000_0001);
        m.now = 0x5_0000_0007;
        c.cp15.cntvoff = 7;
        step(&mut c, &mut m, 0xec51_3f0e).unwrap(); // mrrc p15, 0, r3, r1, c14 (CNTPCT)
        assert_eq!((c.r[3], c.r[1]), (7, 5));
        step(&mut c, &mut m, 0xec51_3f1e).unwrap(); // mrrc p15, 1, r3, r1, c14 (CNTVCT)
        assert_eq!((c.r[3], c.r[1]), (0, 5));
    }

    #[test]
    fn stored_table_is_sorted_and_fits() {
        assert!(STORED.windows(2).all(|w| w[0] < w[1]));
        assert!(STORED.len() <= CNTP_CVAL);
    }

    #[test]
    fn stored_registers_are_independent_and_reported() {
        let (mut c, mut m) = (CpuState::new(0), mock());
        assert_eq!(touched(&c).count(), 0);
        mcr(&mut c, &mut m, 15, 0x1f03, 0x8188_0000).unwrap();
        mcr(&mut c, &mut m, 14, 0x0054, 0x4000).unwrap();
        assert_eq!(mrc(&mut c, &mut m, 15, 0x1f03), Ok(0x8188_0000));
        assert_eq!(mrc(&mut c, &mut m, 14, 0x0054), Ok(0x4000));
        assert_eq!(mrc(&mut c, &mut m, 15, 0x1f02), Ok(0));
        assert_eq!(touched(&c).collect::<Vec<_>>(), [(15, 0x1f02), (15, 0x1f03), (14, 0x0054)]);
        // cp14 keys must not be reachable as cp15 registers or the other way round.
        assert_eq!(mrc(&mut c, &mut m, 15, 0x0054), Ok(0));
        assert_eq!(mrc(&mut c, &mut m, 14, 0x1f03), UNDEF);
    }

    #[test]
    fn unknown_and_malformed_encodings_are_undefined_without_side_effects() {
        let (mut c, mut m) = (CpuState::new(0), mock());
        let before = c.clone();
        for insn in [
            encode(15, true, 0x5f77, 0), encode(14, true, 0x0064, 0), encode(14, true, 0x0026, 0),
            encode(15, false, 0x0000, 0),      // write to MIDR
            encode(15, true, 0x0870, 0),       // read of a TLB operation
            encode(15, false, 0x0100, 15),     // MCR from PC
            0xfe1d_df90,                       // MRC2
            0xee00_0f00, 0xee00_0e00,          // CDP
            0xed80_5e00,                       // STC p14
            encode64(15, true, 0, 2), encode64(15, false, 0, 14), encode64(15, false, 1, 14),
            encode64(14, false, 0, 1), 0xec5f_0f0e,
        ] {
            assert_eq!(step(&mut c, &mut m, insn), Err(Trap::Undefined), "{insn:08x}");
        }
        assert_eq!(c, before);
        assert!(m.log.is_empty());
    }

    #[test]
    fn no_encoding_panics() {
        let mut m = mock();
        for cp in [14u32, 15] {
            for bits in 0..0x1_0000u32 {
                let mut c = CpuState::new(0);
                c.cp15.csselr = 0xf;
                let _ = step(&mut c, &mut m, encode(cp, bits & 0x8000 != 0, bits & 0x7ff7, bits & 15));
            }
            for bits in 0..0x200u32 {
                let _ = step(&mut CpuState::new(0), &mut m, encode64(cp, bits & 0x100 != 0, bits >> 4 & 15, bits & 15));
            }
        }
    }

    #[test]
    fn cache_geometry_follows_csselr() {
        let (mut c, mut m) = (CpuState::new(0), mock());
        for (level, size) in [(0, 32 << 10), (1, 32 << 10), (2, 1 << 20)] {
            mcr(&mut c, &mut m, 15, 0x2000, level).unwrap();
            let v = mrc(&mut c, &mut m, 15, 0x1000).unwrap();
            let sets = (v >> 13 & 0x7fff) + 1;
            assert!(sets.is_power_of_two());
            assert_eq!((16 << (v & 7)) * ((v >> 3 & 0x3ff) + 1) * sets, size);
        }
        mcr(&mut c, &mut m, 15, 0x2000, 0xf).unwrap();
        assert_eq!(mrc(&mut c, &mut m, 15, 0x1000), Ok(0));
    }

    #[test]
    fn sctlr_keeps_fixed_bits() {
        let (mut c, mut m) = (CpuState::new(0), mock());
        assert_eq!(mrc(&mut c, &mut m, 15, 0x0100), Ok(SCTLR_RESET));
        mcr(&mut c, &mut m, 15, 0x0100, u32::MAX).unwrap();
        assert_eq!(mrc(&mut c, &mut m, 15, 0x0100), Ok(SCTLR_WRITABLE | SCTLR_RESET));
        mcr(&mut c, &mut m, 15, 0x0100, 0).unwrap();
        assert_eq!(c.cp15.sctlr, SCTLR_RESET);
    }

    #[test]
    fn translation_registers_bump_the_epoch_only_when_they_change() {
        for key in [0x0100, 0x0200, 0x0201, 0x0202, 0x0300, 0x0a20, 0x0a21, 0x0d01] {
            let (mut c, mut m) = (CpuState::new(0), mock());
            mcr(&mut c, &mut m, 15, key, 1).unwrap();
            assert_eq!(c.tlb_epoch, 1, "{key:04x}");
            mcr(&mut c, &mut m, 15, key, 1).unwrap();
            assert_eq!(c.tlb_epoch, 1, "{key:04x}");
        }
    }

    #[test]
    fn maintenance_reaches_memory_with_scope_and_operand() {
        use Maintenance::*;
        let v = 0x4000_1012;
        for (key, op, broadcast, bumps) in [
            (0x0830, TlbAll, true, 1), (0x0831, TlbMva(v), true, 1), (0x0832, TlbAsid(v), true, 1),
            (0x0833, TlbMvaAllAsid(v), true, 1), (0x0850, TlbAll, false, 1), (0x0861, TlbMva(v), false, 1),
            (0x0870, TlbAll, false, 1), (0x0871, TlbMva(v), false, 1), (0x0872, TlbAsid(v), false, 1),
            (0x0873, TlbMvaAllAsid(v), false, 1), (0x0710, IcacheAll, true, 0), (0x0750, IcacheAll, false, 0),
            (0x0751, IcacheMva(v), true, 0),
        ] {
            let (mut c, mut m) = (CpuState::new(0), mock());
            mcr(&mut c, &mut m, 15, key, v).unwrap();
            assert_eq!(m.log, [(op, broadcast)], "{key:04x}");
            assert_eq!(c.tlb_epoch, bumps, "{key:04x}");
        }
    }

    #[test]
    fn address_translation_fills_par_and_never_aborts() {
        let (mut c, mut m) = (CpuState::new(0), mock());
        m.result = Ok(0x8765_4321);
        for (key, access, user) in [
            (0x0780, Access::Read, false), (0x0781, Access::Write, false),
            (0x0782, Access::Read, true), (0x0783, Access::Write, true),
        ] {
            mcr(&mut c, &mut m, 15, key, 0xc000_0321).unwrap();
            assert_eq!(m.translated.pop(), Some((0xc000_0321, access, user)));
            assert_eq!(mrc(&mut c, &mut m, 15, 0x0740), Ok(0x8765_4000));
        }
        // Page permission fault (0b01111), then an external abort on a walk (ExT, 0b01110).
        for (fsr, par) in [(0x80f, 0x1f), (0x140e, 0x7d)] {
            m.result = Err(Trap::Fault(Fault { access: Access::Write, fsr, far: 0 }));
            mcr(&mut c, &mut m, 15, 0x0781, 0).unwrap();
            assert_eq!(c.cp15.par, par, "{fsr:x}");
        }
        assert_eq!((c.cp15.dfsr, c.cp15.dfar), (0, 0));
        m.result = Err(Trap::Undefined);
        assert_eq!(mcr(&mut c, &mut m, 15, 0x0780, 0), Err(Trap::Undefined));
    }

    #[test]
    fn virtual_timer_counts_down_and_fires() {
        let (mut c, mut m) = (CpuState::new(0), mock());
        c.cp15.cntvoff = 1000;
        m.now = 5000;
        mcr(&mut c, &mut m, 15, 0x0e30, 100).unwrap();
        assert_eq!(c.cp15.cntv_cval, 4100);
        assert_eq!(virtual_timer_deadline(&c), None);
        mcr(&mut c, &mut m, 15, 0x0e31, 1).unwrap();
        assert_eq!(virtual_timer_deadline(&c), Some(5100));
        assert_eq!(mrc(&mut c, &mut m, 15, 0x0e31), Ok(1));
        assert!(!virtual_timer_pending(&c, 5099));
        assert!(virtual_timer_pending(&c, 5100));
        m.now = 5103;
        assert_eq!(mrc(&mut c, &mut m, 15, 0x0e30), Ok(-3i32 as u32));
        assert_eq!(mrc(&mut c, &mut m, 15, 0x0e31), Ok(5));
        // Masking keeps the status bit but drops the interrupt.
        mcr(&mut c, &mut m, 15, 0x0e31, 7).unwrap();
        assert_eq!(c.cp15.cntv_ctl, 3);
        assert_eq!(mrc(&mut c, &mut m, 15, 0x0e31), Ok(7));
        assert!(!virtual_timer_pending(&c, 5103));
        assert_eq!(virtual_timer_deadline(&c), None);
        // A negative TVAL is already due.
        mcr(&mut c, &mut m, 15, 0x0e30, -1i32 as u32).unwrap();
        mcr(&mut c, &mut m, 15, 0x0e31, 1).unwrap();
        assert!(virtual_timer_pending(&c, m.now));
        c.cp15.cntv_cval = u64::MAX;
        assert_eq!(virtual_timer_deadline(&c), None);
    }

    #[test]
    fn physical_timer_is_separate_from_the_virtual_one() {
        let (mut c, mut m) = (CpuState::new(0), mock());
        m.now = 0x1_0000_0000;
        mcr(&mut c, &mut m, 15, 0x0e20, 16).unwrap();
        mcr(&mut c, &mut m, 15, 0x0e21, 1).unwrap();
        step(&mut c, &mut m, encode64(15, true, 2, 14)).unwrap();
        assert_eq!((c.r[0], c.r[1]), (16, 1));
        m.now += 16;
        assert_eq!(mrc(&mut c, &mut m, 15, 0x0e21), Ok(5));
        assert_eq!(c.cp15.cntv_cval, u64::MAX);
        (c.r[0], c.r[1]) = (9, 2);
        step(&mut c, &mut m, encode64(15, false, 3, 14)).unwrap();
        assert_eq!(c.cp15.cntv_cval, 0x2_0000_0009);
    }

    #[test]
    fn cntkctl_opens_each_timer_to_user_mode() {
        let mut m = mock();
        for (enable, single, wide) in [
            (0, vec![], vec![]),
            (1, vec![0x0e00], vec![0]),
            (1 << 1, vec![0x0e00], vec![1]),
            (1 << 8, vec![0x0e30, 0x0e31], vec![3]),
            (1 << 9, vec![0x0e20, 0x0e21], vec![2]),
        ] {
            let mut c = CpuState::new(0);
            c.cpsr = 0x10;
            c.cp15.cntkctl = enable;
            for key in [0x0e00, 0x0e10, 0x0e20, 0x0e21, 0x0e30, 0x0e31] {
                assert_eq!(mrc(&mut c, &mut m, 15, key).is_ok(), single.contains(&key), "{enable:x} {key:04x}");
            }
            for op in 0..4 {
                assert_eq!(step(&mut c, &mut m, encode64(15, true, op, 14)).is_ok(), wide.contains(&op), "{enable:x} {op}");
            }
            assert_eq!(mcr(&mut c, &mut m, 15, 0x0e00, 1), Err(Trap::Undefined));
        }
    }

    #[test]
    fn user_mode_barriers_and_thread_registers() {
        let (mut c, mut m) = (CpuState::new(0), mock());
        c.cpsr = 0x10;
        c.cp15.tpidruro = 0x77;
        for key in [0x0754, 0x07a4, 0x07a5] { mcr(&mut c, &mut m, 15, key, 0).unwrap() }
        mcr(&mut c, &mut m, 15, 0x0d02, 0x55).unwrap();
        assert_eq!(mrc(&mut c, &mut m, 15, 0x0d02), Ok(0x55));
        assert_eq!(mrc(&mut c, &mut m, 15, 0x0d03), Ok(0x77));
        assert_eq!(mcr(&mut c, &mut m, 15, 0x0d03, 0), Err(Trap::Undefined));
        assert_eq!(mrc(&mut c, &mut m, 15, 0x0d04), UNDEF);
    }

    #[test]
    fn user_mode_performance_monitors_need_pmuserenr() {
        let (mut c, mut m) = (CpuState::new(0), mock());
        mcr(&mut c, &mut m, 15, 0x09e0, 1).unwrap();
        c.cpsr = 0x10;
        assert_eq!(mrc(&mut c, &mut m, 15, 0x09d0), Ok(0));
        assert_eq!(mrc(&mut c, &mut m, 15, 0x09e1), UNDEF);
        assert_eq!(mcr(&mut c, &mut m, 15, 0x09e0, 0), Err(Trap::Undefined));
    }

    #[test]
    fn set_and_clear_registers_share_state() {
        let (mut c, mut m) = (CpuState::new(0), mock());
        mcr(&mut c, &mut m, 15, 0x09c1, 0x8000_0003).unwrap();
        mcr(&mut c, &mut m, 15, 0x09c2, 1).unwrap();
        assert_eq!(mrc(&mut c, &mut m, 15, 0x09c1), Ok(0x8000_0002));
        assert_eq!(mrc(&mut c, &mut m, 15, 0x09c2), Ok(0x8000_0002));
    }

    #[test]
    fn debug_status_to_flags_and_os_lock() {
        let (mut c, mut m) = (CpuState::new(0), mock());
        mcr(&mut c, &mut m, 14, 0x0022, u32::MAX).unwrap();
        step(&mut c, &mut m, encode(14, true, 0x0010, 15)).unwrap();
        assert_eq!(c.cpsr >> 28, 0b1001);
        mcr(&mut c, &mut m, 14, 0x0104, OS_LOCK_KEY).unwrap();
        assert_eq!(mrc(&mut c, &mut m, 14, 0x0114), Ok(0b1010));
        mcr(&mut c, &mut m, 14, 0x0104, 0).unwrap();
        assert_eq!(mrc(&mut c, &mut m, 14, 0x0114), Ok(0b1000));
        // UDCCdis is now set, which closes the channel to user mode.
        c.cpsr = 0x10;
        assert_eq!(mrc(&mut c, &mut m, 14, 0x0010), UNDEF);
    }
}
