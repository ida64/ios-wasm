//! A32 integer instructions. Before `step` the caller sets `r[15]` to the instruction's address and
//! `next_pc` to `r[15] + 4`. On `Err` from a memory access no register has been changed.
//! UNPREDICTABLE encodings that would write the PC or a missing SPSR are treated as undefined.
use super::state::{Bank, C, CPSR_A, CPSR_F, CPSR_I, N, V, Z};
use super::{Access, CpuState, Fault, Memory, Trap, cp15, neon, vfp};
use crate::bus::Size;
use std::sync::atomic::{Ordering::SeqCst, fence};

const Q: u32 = 1 << 27;
const GE: u32 = 0xf << 16;
const CPSR_E: u32 = 1 << 9;
const MODE: u32 = 0x1f;
/// SCTLR.SW: SWP and SWPB are undefined unless it is set.
const SCTLR_SW: u32 = 1 << 10;

type Exec = Result<(), Trap>;

pub fn step<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Result<(), Trap> {
    let cond = insn >> 28;
    if cond == 15 { return unconditional(cpu, mem, insn) }
    if cond != 14 && !cpu.condition(cond) { return Ok(()) }
    match insn >> 25 & 7 {
        0 => register_group(cpu, mem, insn),
        1 => immediate_group(cpu, insn),
        3 if bit(insn, 4) => media(cpu, insn),
        2 | 3 => load_store(cpu, mem, insn),
        4 => block_transfer(cpu, mem, insn),
        5 => {
            let target = branch_target(cpu, insn);
            if bit(insn, 24) { cpu.r[14] = cpu.r[15].wrapping_add(4) }
            cpu.next_pc = target;
            Ok(())
        }
        7 if bit(insn, 24) => Err(Trap::Svc(insn & 0xff_ffff)),
        _ => match insn >> 8 & 15 {
            10 | 11 => vfp::step(cpu, mem, insn),
            14 | 15 => cp15::step(cpu, mem, insn),
            _ => Err(Trap::Undefined),
        },
    }
}

#[inline]
fn bit(insn: u32, n: u32) -> bool { insn >> n & 1 != 0 }
/// Register number at `lsb`.
#[inline]
fn field(insn: u32, lsb: u32) -> usize { (insn >> lsb & 15) as usize }

#[inline]
fn put(cpu: &mut CpuState, rd: usize, value: u32) -> Exec {
    if rd == 15 { return Err(Trap::Undefined) }
    cpu.r[rd] = value;
    Ok(())
}
#[inline]
fn put64(cpu: &mut CpuState, hi: usize, lo: usize, value: u64) -> Exec {
    if hi == 15 || lo == 15 { return Err(Trap::Undefined) }
    cpu.r[lo] = value as u32;
    cpu.r[hi] = (value >> 32) as u32;
    Ok(())
}
#[inline]
fn get64(cpu: &CpuState, hi: usize, lo: usize) -> u64 { (cpu.reg(hi) as u64) << 32 | cpu.reg(lo) as u64 }

fn branch_target(cpu: &CpuState, insn: u32) -> u32 {
    cpu.reg(15).wrapping_add(((insn << 8) as i32 >> 6) as u32)
}

// ---- Status registers and banking ----

/// Register bank of a mode number; `None` for modes this CPU does not have.
pub fn bank(mode: u32) -> Option<Bank> {
    Some(match mode & MODE {
        0x10 | 0x1f => Bank::Usr,
        0x11 => Bank::Fiq,
        0x12 => Bank::Irq,
        0x13 => Bank::Svc,
        0x17 => Bank::Abt,
        0x1b => Bank::Und,
        _ => return None,
    })
}
fn current_bank(cpu: &CpuState) -> Bank { bank(cpu.cpsr).unwrap_or(Bank::Usr) }

/// Writes the whole CPSR and swaps banked registers when the mode changes.
/// An invalid mode number leaves the mode as it was.
pub fn set_cpsr(cpu: &mut CpuState, value: u32) {
    let from = current_bank(cpu);
    let Some(to) = bank(value) else {
        cpu.cpsr = value & !MODE | cpu.cpsr & MODE;
        return;
    };
    cpu.cpsr = value;
    if from == to { return }
    cpu.banked_sp[from as usize] = cpu.r[13];
    cpu.banked_lr[from as usize] = cpu.r[14];
    cpu.r[13] = cpu.banked_sp[to as usize];
    cpu.r[14] = cpu.banked_lr[to as usize];
    if from == Bank::Fiq {
        cpu.fiq_r8_r12.copy_from_slice(&cpu.r[8..13]);
        cpu.r[8..13].copy_from_slice(&cpu.usr_r8_r12);
    } else if to == Bank::Fiq {
        cpu.usr_r8_r12.copy_from_slice(&cpu.r[8..13]);
        cpu.r[8..13].copy_from_slice(&cpu.fiq_r8_r12);
    }
}

/// `MSR CPSR_<fields>`: execution state is never written, control bits only when privileged.
pub fn write_cpsr(cpu: &mut CpuState, value: u32, fields: u32) {
    let privileged = cpu.privileged();
    let mut mask = 0;
    if bit(fields, 3) { mask |= N | Z | C | V | Q }
    if bit(fields, 2) { mask |= GE }
    if bit(fields, 1) { mask |= if privileged { CPSR_E | CPSR_A } else { CPSR_E } }
    if bit(fields, 0) && privileged { mask |= CPSR_I | CPSR_F | MODE }
    set_cpsr(cpu, cpu.cpsr & !mask | value & mask);
}

/// SPSR of the current mode; `None` in User and System mode.
pub fn spsr(cpu: &mut CpuState) -> Option<&mut u32> {
    match current_bank(cpu) {
        Bank::Usr => None,
        b => Some(&mut cpu.spsr[b as usize]),
    }
}

/// Restores `cpsr`, execution state included, and continues at `pc`.
pub fn exception_return(cpu: &mut CpuState, pc: u32, cpsr: u32) {
    // Jazelle and the reserved bits stay clear.
    set_cpsr(cpu, cpsr & 0xfe0f_ffff);
    cpu.next_pc = pc & if cpu.thumb() { !1 } else { !3 };
}

/// User-mode register `n` (below 15) seen from any mode.
fn user_reg(cpu: &mut CpuState, n: usize) -> &mut u32 {
    match (current_bank(cpu), n) {
        (Bank::Usr, _) => &mut cpu.r[n],
        (_, 13) => &mut cpu.banked_sp[Bank::Usr as usize],
        (_, 14) => &mut cpu.banked_lr[Bank::Usr as usize],
        (Bank::Fiq, 8..=12) => &mut cpu.usr_r8_r12[n - 8],
        _ => &mut cpu.r[n],
    }
}

fn msr(cpu: &mut CpuState, insn: u32, value: u32) -> Exec {
    let fields = insn >> 16 & 15;
    if bit(insn, 22) { return write_spsr(cpu, value, fields) }
    write_cpsr(cpu, value, fields);
    Ok(())
}
/// `MSR SPSR_<fields>`; undefined in User and System mode.
pub(super) fn write_spsr(cpu: &mut CpuState, value: u32, fields: u32) -> Exec {
    let mut mask = 0;
    for (i, bits) in [0xff, 0xff00, GE, 0xff00_0000].into_iter().enumerate() {
        if bit(fields, i as u32) { mask |= bits }
    }
    let spsr = spsr(cpu).ok_or(Trap::Undefined)?;
    *spsr = *spsr & !mask | value & mask;
    Ok(())
}

// ---- Data processing ----

/// Immediate shift; `amount` 0 encodes LSL #0, LSR #32, ASR #32 and RRX. Returns the carry out too.
#[inline]
pub(super) fn shift_by_immediate(v: u32, kind: u32, amount: u32, carry: bool) -> (u32, bool) {
    match (kind, amount) {
        (0, 0) => (v, carry),
        (0, _) => (v << amount, bit(v, 32 - amount)),
        (1, 0) => (0, bit(v, 31)),
        (1, _) => (v >> amount, bit(v, amount - 1)),
        (2, 0) => ((v as i32 >> 31) as u32, bit(v, 31)),
        (2, _) => ((v as i32 >> amount) as u32, bit(v, amount - 1)),
        (_, 0) => ((carry as u32) << 31 | v >> 1, bit(v, 0)),
        _ => (v.rotate_right(amount), bit(v, amount - 1)),
    }
}
/// Shift by the low byte of a register.
pub(super) fn shift_by_register(v: u32, kind: u32, amount: u32, carry: bool) -> (u32, bool) {
    match (kind, amount) {
        (_, 0) => (v, carry),
        (3, _) if amount % 32 == 0 => (v, bit(v, 31)),
        (3, _) => shift_by_immediate(v, 3, amount % 32, carry),
        (_, 1..=31) => shift_by_immediate(v, kind, amount, carry),
        (0, 32) => (0, bit(v, 0)),
        (1, 32) | (2, _) => shift_by_immediate(v, kind, 0, carry),
        _ => (0, false),
    }
}
/// Sum, carry out, signed overflow.
#[inline]
pub(super) fn add_with_carry(a: u32, b: u32, carry: bool) -> (u32, bool, bool) {
    let sum = a as u64 + b as u64 + carry as u64;
    let r = sum as u32;
    (r, sum >> 32 != 0, (a ^ r) & (b ^ r) & N != 0)
}
pub(super) fn set_nz(cpu: &mut CpuState, negative: bool, zero: bool) {
    cpu.cpsr = cpu.cpsr & !(N | Z) | if negative { N } else { 0 } | if zero { Z } else { 0 };
}

fn data_processing(cpu: &mut CpuState, insn: u32, b: u32, shift_carry: bool) -> Exec {
    let (op, rd) = (insn >> 21 & 15, field(insn, 12));
    let a = cpu.reg(field(insn, 16));
    let (carry, v) = (cpu.cpsr & C != 0, cpu.cpsr & V != 0);
    let logical = |r: u32| (r, shift_carry, v);
    let (r, c, v) = match op {
        0 | 8 => logical(a & b),
        1 | 9 => logical(a ^ b),
        2 | 10 => add_with_carry(a, !b, true),
        3 => add_with_carry(b, !a, true),
        4 | 11 => add_with_carry(a, b, false),
        5 => add_with_carry(a, b, carry),
        6 => add_with_carry(a, !b, carry),
        7 => add_with_carry(b, !a, carry),
        12 => logical(a | b),
        13 => logical(b),
        14 => logical(a & !b),
        _ => logical(!b),
    };
    let (compare, set_flags) = (op & 12 == 8, bit(insn, 20));
    if rd == 15 && !compare {
        if set_flags {
            let saved = *spsr(cpu).ok_or(Trap::Undefined)?;
            exception_return(cpu, r, saved);
        } else {
            cpu.branch_exchange(r);
        }
        return Ok(());
    }
    if !compare { cpu.r[rd] = r }
    if set_flags {
        set_nz(cpu, r & N != 0, r == 0);
        cpu.cpsr = cpu.cpsr & !(C | V) | if c { C } else { 0 } | if v { V } else { 0 };
    }
    Ok(())
}

fn register_group<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Exec {
    if insn & 0x90 == 0x90 {
        return if insn & 0x60 != 0 { extra_load_store(cpu, mem, insn) }
            else if bit(insn, 24) { synchronization(cpu, mem, insn) }
            else { multiply(cpu, insn) };
    }
    if insn & 0x0190_0000 == 0x0100_0000 {
        return if bit(insn, 7) { halfword_multiply(cpu, insn) } else { miscellaneous(cpu, insn) };
    }
    let (rm, kind, carry) = (cpu.reg(field(insn, 0)), insn >> 5 & 3, cpu.cpsr & C != 0);
    let (b, c) = if bit(insn, 4) { shift_by_register(rm, kind, cpu.reg(field(insn, 8)) & 0xff, carry) }
        else { shift_by_immediate(rm, kind, insn >> 7 & 31, carry) };
    data_processing(cpu, insn, b, c)
}

fn immediate_group(cpu: &mut CpuState, insn: u32) -> Exec {
    let rotate = insn >> 7 & 30;
    let imm = (insn & 0xff).rotate_right(rotate);
    if insn & 0x0190_0000 != 0x0100_0000 {
        let carry = if rotate == 0 { cpu.cpsr & C != 0 } else { bit(imm, 31) };
        return data_processing(cpu, insn, imm, carry);
    }
    let (rd, imm16) = (field(insn, 12), insn >> 4 & 0xf000 | insn & 0xfff);
    match insn >> 21 & 3 {
        0 => put(cpu, rd, imm16),
        2 => put(cpu, rd, imm16 << 16 | cpu.r[rd] & 0xffff),
        1 if insn >> 16 & 15 == 0 => match insn & 0xff {
            2 => Err(Trap::Wfe),
            3 => Err(Trap::Wfi),
            // NOP, YIELD, SEV, DBG and the unallocated hints. `Trap` has no way to signal an event.
            _ => Ok(()),
        },
        _ => msr(cpu, insn, imm),
    }
}

fn miscellaneous(cpu: &mut CpuState, insn: u32) -> Exec {
    let op = insn >> 21 & 3;
    let (rd, rm) = (field(insn, 12), cpu.reg(field(insn, 0)));
    let imm16 = insn >> 4 & 0xfff0 | insn & 15;
    match (insn >> 4 & 7, op) {
        // Bit 9 selects the banked-register forms of the Virtualization Extensions.
        (0, _) if bit(insn, 9) => Err(Trap::Undefined),
        (0, 0) => put(cpu, rd, cpu.cpsr & 0xf8ff_03df),
        (0, 2) => {
            let v = *spsr(cpu).ok_or(Trap::Undefined)?;
            put(cpu, rd, v)
        }
        (0, _) => msr(cpu, insn, rm),
        // BXJ behaves as BX without Jazelle.
        (1 | 2, 1) => { cpu.branch_exchange(rm); Ok(()) }
        (1, 3) => put(cpu, rd, rm.leading_zeros()),
        (3, 1) => {
            cpu.r[14] = cpu.r[15].wrapping_add(4);
            cpu.branch_exchange(rm);
            Ok(())
        }
        (5, _) => {
            if rd == 15 { return Err(Trap::Undefined) }
            let mut n = cpu.reg(field(insn, 16)) as i32 as i64;
            if bit(op, 1) { n = saturate(cpu, 2 * n, i32::MIN as i64, i32::MAX as i64) as i32 as i64 }
            let m = rm as i32 as i64;
            let sum = if bit(op, 0) { m - n } else { m + n };
            cpu.r[rd] = saturate(cpu, sum, i32::MIN as i64, i32::MAX as i64);
            Ok(())
        }
        (7, 1) => Err(Trap::Breakpoint),
        (7, 2) => Err(Trap::Hypercall(imm16)),
        _ => Err(Trap::Undefined),
    }
}

// ---- Multiply ----

/// Clamps to `lo..=hi`, setting Q if that changed the value.
pub(super) fn saturate(cpu: &mut CpuState, v: i64, lo: i64, hi: i64) -> u32 {
    let r = v.clamp(lo, hi);
    if r != v { cpu.cpsr |= Q }
    r as u32
}
/// Truncates an accumulation to 32 bits, setting Q on signed overflow.
pub(super) fn accumulate(cpu: &mut CpuState, v: i64) -> u32 {
    if v != v as i32 as i64 { cpu.cpsr |= Q }
    v as u32
}
/// Signed halfword of `v`.
fn half(v: u32, top: bool) -> i64 { (if top { v >> 16 } else { v }) as i16 as i64 }

fn multiply(cpu: &mut CpuState, insn: u32) -> Exec {
    let (hi, lo) = (field(insn, 16), field(insn, 12));
    let (m, n, acc) = (cpu.reg(field(insn, 8)), cpu.reg(field(insn, 0)), cpu.reg(lo));
    let set_flags = bit(insn, 20);
    let unsigned = m as u64 * n as u64;
    let signed = (m as i32 as i64 * n as i32 as i64) as u64;
    let long = match insn >> 21 & 7 {
        op @ (0 | 1) => {
            let r = (unsigned as u32).wrapping_add(if op == 1 { acc } else { 0 });
            put(cpu, hi, r)?;
            if set_flags { set_nz(cpu, r & N != 0, r == 0) }
            return Ok(());
        }
        2 | 3 if set_flags => return Err(Trap::Undefined),
        2 => unsigned + acc as u64 + cpu.reg(hi) as u64,
        3 => return put(cpu, hi, acc.wrapping_sub(unsigned as u32)),
        4 => unsigned,
        5 => unsigned.wrapping_add(get64(cpu, hi, lo)),
        6 => signed,
        _ => signed.wrapping_add(get64(cpu, hi, lo)),
    };
    put64(cpu, hi, lo, long)?;
    if set_flags { set_nz(cpu, long >> 63 != 0, long == 0) }
    Ok(())
}

fn halfword_multiply(cpu: &mut CpuState, insn: u32) -> Exec {
    let (rd, ra) = (field(insn, 16), field(insn, 12));
    let (m, n) = (cpu.reg(field(insn, 8)), cpu.reg(field(insn, 0)));
    let y = half(m, bit(insn, 6));
    let product = half(n, bit(insn, 5)) * y;
    let wide = (n as i32 as i64 * y) >> 16;
    if rd == 15 { return Err(Trap::Undefined) }
    let acc = cpu.reg(ra) as i32 as i64;
    cpu.r[rd] = match insn >> 21 & 3 {
        0 => accumulate(cpu, product + acc),
        1 if bit(insn, 5) => wide as u32,
        1 => accumulate(cpu, wide + acc),
        2 => return put64(cpu, rd, ra, get64(cpu, rd, ra).wrapping_add(product as u64)),
        _ => product as u32,
    };
    Ok(())
}

/// Dual, most-significant-word multiplies and divides (media space, op1 = 0b10xxx).
fn media_multiply(cpu: &mut CpuState, insn: u32) -> Exec {
    let (rd, ra) = (field(insn, 16), field(insn, 12));
    let (m, n) = (cpu.reg(field(insn, 8)), cpu.reg(field(insn, 0)));
    if rd == 15 { return Err(Trap::Undefined) }
    let (op2, modifier) = (insn >> 6 & 3, bit(insn, 5));
    let acc = if ra == 15 { 0 } else { cpu.r[ra] as i32 as i64 };
    let dual = || {
        let m = if modifier { m.rotate_right(16) } else { m };
        let (low, high) = (half(n, false) * half(m, false), half(n, true) * half(m, true));
        if op2 == 0 { low + high } else { low - high }
    };
    cpu.r[rd] = match (insn >> 20 & 7, op2) {
        (0, 0 | 1) => accumulate(cpu, dual() + acc),
        (4, 0 | 1) => return put64(cpu, rd, ra, get64(cpu, rd, ra).wrapping_add(dual() as u64)),
        (1, 0) if !modifier => if m == 0 { 0 } else { (n as i32).wrapping_div(m as i32) as u32 },
        (3, 0) if !modifier => n.checked_div(m).unwrap_or(0),
        (5, 0 | 3) => {
            let product = n as i32 as i64 * m as i32 as i64;
            let acc = acc << 32;
            let r = if op2 == 0 { acc.wrapping_add(product) } else { acc.wrapping_sub(product) };
            (r.wrapping_add(if modifier { 1 << 31 } else { 0 }) >> 32) as u32
        }
        _ => return Err(Trap::Undefined),
    };
    Ok(())
}

// ---- Media ----

fn media(cpu: &mut CpuState, insn: u32) -> Exec {
    let (op1, op2) = (insn >> 20 & 31, insn >> 5 & 7);
    let (rn, rd, rm) = (field(insn, 16), field(insn, 12), field(insn, 0));
    let (lsb, msb) = (insn >> 7 & 31, insn >> 16 & 31);
    match op1 {
        0..=7 => {
            if rd == 15 { return Err(Trap::Undefined) }
            cpu.r[rd] = parallel(cpu, op1, op2, cpu.reg(rn), cpu.reg(rm)).ok_or(Trap::Undefined)?;
            Ok(())
        }
        8..=15 => pack_saturate_extend(cpu, insn),
        16..=23 => media_multiply(cpu, insn),
        // USADA8; here Rd is in the Rn field and the accumulator in the Rd field.
        24 if op2 == 0 => {
            let (a, b) = (cpu.reg(rm).to_le_bytes(), cpu.reg(field(insn, 8)).to_le_bytes());
            let sum: u32 = a.iter().zip(b).map(|(a, b)| a.abs_diff(b) as u32).sum();
            put(cpu, rn, sum.wrapping_add(if rd == 15 { 0 } else { cpu.r[rd] }))
        }
        26 | 27 | 30 | 31 if op2 & 3 == 2 => {
            if lsb + msb > 31 { return Err(Trap::Undefined) }
            let up = cpu.reg(rm) << (31 - lsb - msb);
            put(cpu, rd, if op1 < 28 { (up as i32 >> (31 - msb)) as u32 } else { up >> (31 - msb) })
        }
        28 | 29 if op2 & 3 == 0 => {
            if msb < lsb { return Err(Trap::Undefined) }
            let mask = u32::MAX >> (31 - msb) & u32::MAX << lsb;
            let source = if rm == 15 { 0 } else { cpu.r[rm] << lsb };
            put(cpu, rd, cpu.r[rd] & !mask | source & mask)
        }
        _ => Err(Trap::Undefined),
    }
}

/// Parallel add/subtract: `op1` is A32 bits 22:20, `op2` bits 7:5. The plain forms set GE.
pub(super) fn parallel(cpu: &mut CpuState, op1: u32, op2: u32, a: u32, b: u32) -> Option<u32> {
    let (unsigned, form) = (bit(op1, 2), op1 & 3);
    if form == 0 { return None }
    // `subtract` has one bit per lane; the exchanging forms cross the halfwords of the second operand.
    let (width, exchange, subtract) = match op2 {
        0 => (16, false, 0),
        1 => (16, true, 0b01),
        2 => (16, true, 0b10),
        3 => (16, false, 0b11),
        4 => (8, false, 0),
        7 => (8, false, 0b1111),
        _ => return None,
    };
    let b = if exchange { b.rotate_right(16) } else { b };
    let mask = (1u32 << width) - 1;
    let (lo, hi) = if unsigned { (0, mask as i32) } else { (-(1 << (width - 1)), (1 << (width - 1)) - 1) };
    let (mut result, mut ge) = (0, 0);
    for lane in 0..32 / width {
        let at = lane * width;
        let get = |v: u32| {
            let up = v << (32 - width - at);
            if unsigned { (up >> (32 - width)) as i32 } else { up as i32 >> (32 - width) }
        };
        let sub = bit(subtract, lane);
        let r = if sub { get(a) - get(b) } else { get(a) + get(b) };
        let set = if unsigned && !sub { r > hi } else { r >= 0 };
        if set { ge |= ((1 << (width / 8)) - 1) << (at / 8) }
        let r = match form { 1 => r, 2 => r.clamp(lo, hi), _ => r >> 1 };
        result |= (r as u32 & mask) << at;
    }
    if form == 1 { cpu.cpsr = cpu.cpsr & !GE | ge << 16 }
    Some(result)
}

fn pack_saturate_extend(cpu: &mut CpuState, insn: u32) -> Exec {
    let (op, op2) = (insn >> 20 & 7, insn >> 5 & 7);
    let (rn, rd, m) = (field(insn, 16), field(insn, 12), cpu.reg(field(insn, 0)));
    let (unsigned, amount) = (bit(op, 2), insn >> 7 & 31);
    if rd == 15 { return Err(Trap::Undefined) }
    cpu.r[rd] = match (op, op2) {
        (0, 0 | 4) => cpu.reg(rn) & 0xffff | m << amount & 0xffff_0000,
        (0, 2 | 6) => cpu.reg(rn) & 0xffff_0000 | shift_by_immediate(m, 2, amount, false).0 & 0xffff,
        (0, 5) => {
            let ge = cpu.cpsr >> 16;
            let mask = (0..4).fold(0, |mask, i| if bit(ge, i) { mask | 0xff << (8 * i) } else { mask });
            cpu.reg(rn) & mask | m & !mask
        }
        (2 | 3 | 6 | 7, 0 | 2 | 4 | 6) => {
            let v = if bit(insn, 6) { shift_by_immediate(m, 2, amount, false).0 } else { m << amount };
            let (lo, hi) = limits(unsigned, insn >> 16 & 31);
            saturate(cpu, v as i32 as i64, lo, hi)
        }
        (2 | 6, 1) => {
            let (lo, hi) = limits(unsigned, insn >> 16 & 15);
            let low = saturate(cpu, half(m, false), lo, hi) & 0xffff;
            low | saturate(cpu, half(m, true), lo, hi) << 16
        }
        (0 | 2 | 3 | 4 | 6 | 7, 3) => {
            let v = m.rotate_right(insn >> 7 & 24);
            let base = if rn == 15 { 0 } else { cpu.r[rn] };
            match (op & 3, unsigned) {
                (0, _) => {
                    let lane = |v: u32| if unsigned { v & 0xff } else { v as u8 as i8 as u32 };
                    let low = base.wrapping_add(lane(v)) & 0xffff;
                    low | (base >> 16).wrapping_add(lane(v >> 16)) << 16
                }
                (2, false) => base.wrapping_add(v as i8 as u32),
                (2, true) => base.wrapping_add(v & 0xff),
                (_, false) => base.wrapping_add(v as i16 as u32),
                (_, true) => base.wrapping_add(v & 0xffff),
            }
        }
        (3, 1) => m.swap_bytes(),
        (3, 5) => m.swap_bytes().rotate_right(16),
        (7, 1) => m.reverse_bits(),
        (7, 5) => (m as u16).swap_bytes() as i16 as u32,
        _ => return Err(Trap::Undefined),
    };
    Ok(())
}
/// Range of SSAT/USAT for the encoded saturate-to field.
fn limits(unsigned: bool, field: u32) -> (i64, i64) {
    if unsigned { (0, (1 << field) - 1) } else { (-(1 << field), (1 << field) - 1) }
}

// ---- Memory ----

pub(super) fn load<M: Memory>(cpu: &CpuState, mem: &mut M, va: u32, size: Size, user: bool) -> Result<u32, Trap> {
    let v = mem.read(cpu, va, size, user)?;
    Ok(if cpu.cpsr & CPSR_E == 0 { v } else { swap_endian(v, size) })
}
pub(super) fn store<M: Memory>(cpu: &CpuState, mem: &mut M, va: u32, size: Size, v: u32, user: bool) -> Exec {
    let v = match size { Size::Byte => v & 0xff, Size::Half => v & 0xffff, Size::Word => v };
    mem.write(cpu, va, size, if cpu.cpsr & CPSR_E == 0 { v } else { swap_endian(v, size) }, user)
}
fn swap_endian(v: u32, size: Size) -> u32 {
    match size { Size::Byte => v, Size::Half => (v as u16).swap_bytes() as u32, Size::Word => v.swap_bytes() }
}
/// Converts between a doubleword in memory (little-endian) and a register pair, first register low.
pub(super) fn pair_order(cpu: &CpuState, v: u64) -> u64 {
    if cpu.cpsr & CPSR_E == 0 { v } else { v.swap_bytes().rotate_right(32) }
}
/// Alignment check of the accesses that need it whatever SCTLR.A says.
pub(super) fn aligned(va: u32, bytes: u32, access: Access) -> Exec {
    if va & (bytes - 1) == 0 { return Ok(()) }
    let fsr = if access == Access::Write { 0x801 } else { 1 };
    Err(Trap::Fault(Fault { access, fsr, far: va }))
}

fn load_store<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Exec {
    let (pre, is_load) = (bit(insn, 24), bit(insn, 20));
    let (rn, rt) = (field(insn, 16), field(insn, 12));
    let size = if bit(insn, 22) { Size::Byte } else { Size::Word };
    let offset = if bit(insn, 25) {
        shift_by_immediate(cpu.reg(field(insn, 0)), insn >> 5 & 3, insn >> 7 & 31, cpu.cpsr & C != 0).0
    } else { insn & 0xfff };
    let (va, write_back) = address(cpu, insn, rn, offset);
    let user = !pre && bit(insn, 21);
    if write_back.is_some() && rn == 15 || is_load && rt == 15 && size == Size::Byte { return Err(Trap::Undefined) }
    if !is_load {
        store(cpu, mem, va, size, cpu.reg(rt), user)?;
        if let Some(base) = write_back { cpu.r[rn] = base }
        return Ok(());
    }
    let v = load(cpu, mem, va, size, user)?;
    if let Some(base) = write_back { cpu.r[rn] = base }
    if rt == 15 { cpu.branch_exchange(v) } else { cpu.r[rt] = v }
    Ok(())
}

/// Access address and the new base, if any, from the P, U and W bits.
#[inline]
fn address(cpu: &CpuState, insn: u32, rn: usize, offset: u32) -> (u32, Option<u32>) {
    let base = cpu.reg(rn);
    let target = if bit(insn, 23) { base.wrapping_add(offset) } else { base.wrapping_sub(offset) };
    if !bit(insn, 24) { (base, Some(target)) } else { (target, bit(insn, 21).then_some(target)) }
}

/// Halfword, signed and doubleword transfers.
fn extra_load_store<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Exec {
    let (rn, rt) = (field(insn, 16), field(insn, 12));
    let offset = if bit(insn, 22) { insn >> 4 & 0xf0 | insn & 15 } else { cpu.reg(field(insn, 0)) };
    let (va, write_back) = address(cpu, insn, rn, offset);
    let user = !bit(insn, 24) && bit(insn, 21);
    if write_back.is_some() && rn == 15 { return Err(Trap::Undefined) }
    let op = insn >> 5 & 3;
    if !bit(insn, 20) && op != 1 {
        if user || rt % 2 != 0 || rt == 14 { return Err(Trap::Undefined) }
        let is_store = op == 3;
        aligned(va, 4, if is_store { Access::Write } else { Access::Read })?;
        // A doubleword-aligned LDRD/STRD is single-copy atomic.
        if is_store {
            let v = pair_order(cpu, get64(cpu, rt + 1, rt));
            if va % 8 == 0 { mem.write64(cpu, va, v)? } else {
                mem.write(cpu, va, Size::Word, v as u32, false)?;
                mem.write(cpu, va.wrapping_add(4), Size::Word, (v >> 32) as u32, false)?;
            }
            if let Some(base) = write_back { cpu.r[rn] = base }
            return Ok(());
        }
        let v = if va % 8 == 0 { mem.read64(cpu, va)? } else {
            let low = mem.read(cpu, va, Size::Word, false)?;
            (mem.read(cpu, va.wrapping_add(4), Size::Word, false)? as u64) << 32 | low as u64
        };
        if let Some(base) = write_back { cpu.r[rn] = base }
        return put64(cpu, rt + 1, rt, pair_order(cpu, v));
    }
    if !bit(insn, 20) {
        store(cpu, mem, va, Size::Half, cpu.reg(rt), user)?;
        if let Some(base) = write_back { cpu.r[rn] = base }
        return Ok(());
    }
    if rt == 15 { return Err(Trap::Undefined) }
    let v = match op {
        1 => load(cpu, mem, va, Size::Half, user)?,
        2 => load(cpu, mem, va, Size::Byte, user)? as i8 as u32,
        _ => load(cpu, mem, va, Size::Half, user)? as i16 as u32,
    };
    if let Some(base) = write_back { cpu.r[rn] = base }
    cpu.r[rt] = v;
    Ok(())
}

/// SWP and the exclusive loads and stores.
fn synchronization<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Exec {
    let (rn, op) = (field(insn, 16), insn >> 20 & 15);
    if op & 8 == 0 { return swap(cpu, mem, insn) }
    if insn & 0xf00 != 0xf00 || rn == 15 { return Err(Trap::Undefined) }
    let (bytes, size) = match op >> 1 & 3 { 0 => (4, Size::Word), 1 => (8, Size::Word), 2 => (1, Size::Byte), _ => (2, Size::Half) };
    let va = cpu.r[rn];
    if bit(op, 0) {
        let rt = field(insn, 12);
        if rt == 15 || bytes == 8 && (rt % 2 != 0 || rt == 14) { return Err(Trap::Undefined) }
        aligned(va, bytes, Access::Read)?;
        let raw = if bytes == 8 { mem.read64(cpu, va)? } else { mem.read(cpu, va, size, false)? as u64 };
        (cpu.excl_valid, cpu.excl_va, cpu.excl_bytes, cpu.excl_value) = (1, va, bytes, raw);
        if bytes == 8 { return put64(cpu, rt + 1, rt, pair_order(cpu, raw)) }
        cpu.r[rt] = if cpu.cpsr & CPSR_E == 0 { raw as u32 } else { swap_endian(raw as u32, size) };
        return Ok(());
    }
    let (rd, rt) = (field(insn, 12), field(insn, 0));
    if rd == 15 || rt == 15 || bytes == 8 && (rt % 2 != 0 || rt == 14) { return Err(Trap::Undefined) }
    aligned(va, bytes, Access::Write)?;
    let new = match size {
        Size::Word if bytes == 8 => pair_order(cpu, get64(cpu, rt + 1, rt)),
        _ => {
            let v = cpu.r[rt] & u32::MAX >> (32 - 8 * bytes);
            (if cpu.cpsr & CPSR_E == 0 { v } else { swap_endian(v, size) }) as u64
        }
    };
    let held = cpu.excl_valid != 0 && cpu.excl_va == va && cpu.excl_bytes == bytes;
    let stored = held && mem.compare_exchange(cpu, va, bytes, cpu.excl_value, new)?;
    cpu.excl_valid = 0;
    cpu.r[rd] = !stored as u32;
    Ok(())
}

fn swap<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Exec {
    let (rn, rt, rt2) = (field(insn, 16), field(insn, 12), field(insn, 0));
    let (bytes, size) = match insn >> 20 & 7 { 0 => (4, Size::Word), 4 => (1, Size::Byte), _ => return Err(Trap::Undefined) };
    if cpu.cp15.sctlr & SCTLR_SW == 0 || rn == 15 || rt == 15 || rt2 == 15 { return Err(Trap::Undefined) }
    let va = cpu.r[rn];
    aligned(va, bytes, Access::Write)?;
    let old = mem.read(cpu, va, size, false)?;
    let new = if bytes == 1 { cpu.r[rt2] & 0xff } else { cpu.r[rt2] };
    let big = cpu.cpsr & CPSR_E != 0;
    let new = if big { swap_endian(new, size) } else { new };
    if mem.compare_exchange(cpu, va, bytes, old as u64, new as u64)? {
        cpu.r[rt] = if big { swap_endian(old, size) } else { old };
    } else {
        // Another CPU wrote in between: run the instruction again.
        cpu.next_pc = cpu.r[15];
    }
    Ok(())
}

/// Lowest address and written-back base of a multiple transfer of `count` words.
fn block_range(insn: u32, base: u32, count: u32) -> (u32, u32) {
    let (pre, up) = (bit(insn, 24), bit(insn, 23));
    let end = if up { base.wrapping_add(4 * count) } else { base.wrapping_sub(4 * count) };
    ((if up { base } else { end }).wrapping_add(if pre == up { 4 } else { 0 }), end)
}

fn block_transfer<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Exec {
    let (list, rn) = (insn & 0xffff, field(insn, 16));
    let (special, write_back, is_load) = (bit(insn, 22), bit(insn, 21), bit(insn, 20));
    let returns = special && is_load && bit(list, 15);
    let user_bank = special && !returns;
    if list == 0 || rn == 15 || user_bank && write_back { return Err(Trap::Undefined) }
    let saved = if returns { *spsr(cpu).ok_or(Trap::Undefined)? } else { 0 };
    let (mut va, end) = block_range(insn, cpu.r[rn], list.count_ones());
    aligned(va, 4, if is_load { Access::Read } else { Access::Write })?;
    let mut values = [0; 16];
    let mut rest = list;
    while rest != 0 {
        let n = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        if is_load { values[n] = load(cpu, mem, va, Size::Word, false)? } else {
            let v = if user_bank && n != 15 { *user_reg(cpu, n) } else { cpu.reg(n) };
            store(cpu, mem, va, Size::Word, v, false)?;
        }
        va = va.wrapping_add(4);
    }
    if write_back { cpu.r[rn] = end }
    if !is_load { return Ok(()) }
    let mut rest = list & 0x7fff;
    while rest != 0 {
        let n = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        if user_bank { *user_reg(cpu, n) = values[n] } else { cpu.r[n] = values[n] }
    }
    if returns { exception_return(cpu, values[15], saved) }
    else if bit(list, 15) { cpu.branch_exchange(values[15]) }
    Ok(())
}

// ---- Unconditional space ----

fn unconditional<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Exec {
    match insn >> 25 & 7 {
        0 if insn & 0x01f1_0020 == 0x0100_0000 => cps(cpu, insn),
        0 if insn & 0x01ff_00f0 == 0x0101_0000 => {
            cpu.cpsr = cpu.cpsr & !CPSR_E | insn & CPSR_E;
            Ok(())
        }
        1 => neon::step(cpu, mem, insn),
        2 if insn & 0x0110_0000 == 0 => neon::step(cpu, mem, insn),
        2 if insn & 0x01f0_0000 == 0x0170_0000 => {
            match insn >> 4 & 15 {
                1 => cpu.excl_valid = 0,
                4..=6 => fence(SeqCst),
                _ => return Err(Trap::Undefined),
            }
            Ok(())
        }
        // PLD, PLDW, PLI and the unallocated memory hints.
        2 if insn & 0x0030_0000 == 0x0010_0000 => Ok(()),
        3 if insn & 0x0030_0010 == 0x0010_0000 => Ok(()),
        4 if insn & 0x0050_0000 == 0x0040_0000 => store_return_state(cpu, mem, insn),
        4 if insn & 0x0050_0000 == 0x0010_0000 => return_from_exception(cpu, mem, insn),
        5 => {
            let target = branch_target(cpu, insn) | insn >> 23 & 2;
            cpu.r[14] = cpu.r[15].wrapping_add(4);
            cpu.branch_exchange(target | 1);
            Ok(())
        }
        _ => Err(Trap::Undefined),
    }
}

fn cps(cpu: &mut CpuState, insn: u32) -> Exec {
    let (imod, change_mode) = (insn >> 18 & 3, bit(insn, 17));
    if imod == 1 || imod == 0 && !change_mode { return Err(Trap::Undefined) }
    if !cpu.privileged() { return Ok(()) }
    // The A, I and F bits sit at the same positions in the instruction and the CPSR.
    let bits = insn & (CPSR_A | CPSR_I | CPSR_F);
    let mut value = match imod { 2 => cpu.cpsr & !bits, 3 => cpu.cpsr | bits, _ => cpu.cpsr };
    if change_mode { value = value & !MODE | insn & MODE }
    set_cpsr(cpu, value);
    Ok(())
}

/// SRS: pushes LR and SPSR on another mode's stack.
fn store_return_state<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Exec {
    let target = bank(insn).ok_or(Trap::Undefined)?;
    let saved = *spsr(cpu).ok_or(Trap::Undefined)?;
    let same = target == current_bank(cpu);
    let base = if same { cpu.r[13] } else { cpu.banked_sp[target as usize] };
    let (va, end) = block_range(insn, base, 2);
    aligned(va, 4, Access::Write)?;
    store(cpu, mem, va, Size::Word, cpu.r[14], false)?;
    store(cpu, mem, va.wrapping_add(4), Size::Word, saved, false)?;
    if bit(insn, 21) { *(if same { &mut cpu.r[13] } else { &mut cpu.banked_sp[target as usize] }) = end }
    Ok(())
}

/// RFE.
fn return_from_exception<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Exec {
    let rn = field(insn, 16);
    if rn == 15 || !cpu.privileged() { return Err(Trap::Undefined) }
    let (va, end) = block_range(insn, cpu.r[rn], 2);
    aligned(va, 4, Access::Read)?;
    let pc = load(cpu, mem, va, Size::Word, false)?;
    let cpsr = load(cpu, mem, va.wrapping_add(4), Size::Word, false)?;
    if bit(insn, 21) { cpu.r[rn] = end }
    exception_return(cpu, pc, cpsr);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u32 = 0x1000;
    const CODE: u32 = 0x1100;
    const AL: u32 = 0xe000_0000;

    /// One mapped page at `BASE`; everything else aborts. `lose_race` makes compare-and-swap fail.
    struct Page { bytes: [u8; 0x1000], lose_race: bool, user_accesses: u32 }
    impl Page {
        fn new() -> Self { Self { bytes: [0; 0x1000], lose_race: false, user_accesses: 0 } }
        fn at(va: u32, len: u32, access: Access) -> Result<usize, Trap> {
            let off = va.wrapping_sub(BASE);
            if off <= 0x1000 - len { return Ok(off as usize) }
            Err(Trap::Fault(Fault { access, fsr: if access == Access::Write { 0x807 } else { 7 }, far: va }))
        }
        fn get(&self, va: u32, len: u32) -> Result<u64, Trap> {
            let at = Self::at(va, len, Access::Read)?;
            Ok(self.bytes[at..at + len as usize].iter().rev().fold(0, |v, b| v << 8 | *b as u64))
        }
        fn set(&mut self, va: u32, len: u32, v: u64) -> Exec {
            let at = Self::at(va, len, Access::Write)?;
            self.bytes[at..at + len as usize].copy_from_slice(&v.to_le_bytes()[..len as usize]);
            Ok(())
        }
        fn word(&self, va: u32) -> u32 { self.get(va, 4).unwrap() as u32 }
        fn fill(&mut self, va: u32, words: &[u32]) {
            for (i, w) in words.iter().enumerate() { self.set(va + 4 * i as u32, 4, *w as u64).unwrap() }
        }
    }
    impl Memory for Page {
        fn read(&mut self, _: &CpuState, va: u32, size: Size, user: bool) -> Result<u32, Trap> {
            self.user_accesses += user as u32;
            Ok(self.get(va, size as u32)? as u32)
        }
        fn write(&mut self, _: &CpuState, va: u32, size: Size, value: u32, user: bool) -> Exec {
            self.user_accesses += user as u32;
            self.set(va, size as u32, value as u64)
        }
        fn read64(&mut self, _: &CpuState, va: u32) -> Result<u64, Trap> { self.get(va, 8) }
        fn write64(&mut self, _: &CpuState, va: u32, value: u64) -> Exec { self.set(va, 8, value) }
        fn compare_exchange(&mut self, _: &CpuState, va: u32, bytes: u32, old: u64, new: u64) -> Result<bool, Trap> {
            if self.get(va, bytes)? != old || self.lose_race { return Ok(false) }
            self.set(va, bytes, new)?;
            Ok(true)
        }
    }

    fn cpu(regs: &[u32]) -> CpuState {
        let mut cpu = CpuState::new(0);
        cpu.r[..regs.len()].copy_from_slice(regs);
        at_code(&mut cpu);
        cpu
    }
    fn at_code(cpu: &mut CpuState) { (cpu.r[15], cpu.next_pc) = (CODE, CODE + 4) }
    /// Runs one register-only instruction with C as given; returns r0 and NZCV as a nibble.
    fn alu(insn: u32, r1: u32, r2: u32, carry: bool) -> (u32, u32) {
        let mut cpu = cpu(&[0, r1, r2]);
        if carry { cpu.cpsr |= C }
        step(&mut cpu, &mut Page::new(), insn).unwrap();
        assert_eq!(cpu.next_pc, CODE + 4);
        (cpu.r[0], cpu.cpsr >> 28)
    }
    /// The instruction must abort and leave the registers alone.
    fn aborts(cpu: &mut CpuState, mem: &mut Page, insn: u32, fsr: u32, far: u32) {
        let before = cpu.clone();
        match step(cpu, mem, insn) {
            Err(Trap::Fault(f)) => assert_eq!((f.fsr, f.far), (fsr, far), "{insn:08x}"),
            other => panic!("{insn:08x}: {other:?}"),
        }
        assert_eq!(*cpu, before, "{insn:08x}");
    }

    #[test]
    fn arithmetic_flags() {
        // (instruction, r1, r2, carry in, result, NZCV)
        for (insn, a, b, c, r, flags) in [
            (0xe0910002, 0x7fff_ffff, 1, false, 0x8000_0000, 0b1001), // adds
            (0xe0910002, 0xffff_ffff, 1, false, 0, 0b0110),
            (0xe0510002, 5, 5, false, 0, 0b0110), // subs
            (0xe0510002, 0, 1, true, 0xffff_ffff, 0b1000),
            (0xe0510002, 0x8000_0000, 1, false, 0x7fff_ffff, 0b0011),
            (0xe0b10002, 0xffff_ffff, 0, true, 0, 0b0110), // adcs
            (0xe0b10002, 0x7fff_ffff, 0xffff_ffff, true, 0x7fff_ffff, 0b0010),
            (0xe0d10002, 5, 5, false, 0xffff_ffff, 0b1000), // sbcs
            (0xe0d10002, 5, 5, true, 0, 0b0110),
            (0xe2f10000, 1, 0, true, 0xffff_ffff, 0b1000), // rscs r0, r1, #0
            (0xe1510002, 1, 2, true, 0, 0b1000),           // cmp leaves r0
        ] {
            assert_eq!(alu(insn, a, b, c), (r, flags), "{insn:08x} {a:x} {b:x}");
        }
    }

    #[test]
    fn shifter_results_and_carry() {
        const X: u32 = 0x8000_0001;
        for (insn, amount, c, r, carry) in [
            (0xe1b00001, 0, true, X, true), // lsl #0 keeps C
            (0xe1b00081, 0, false, 2, true), // lsl #1
            (0xe1b00021, 0, false, 0, true), // lsr #32
            (0xe1b00041, 0, false, 0xffff_ffff, true), // asr #32
            (0xe1b00261, 0, true, 0x1800_0000, false), // ror #4
            (0xe1b00061, 0, true, 0xc000_0000, true), // rrx
            (0xe1b00061, 0, false, 0x4000_0000, true),
            (0xe1b00211, 0, true, X, true), // lsl r2
            (0xe1b00211, 0x100, false, X, false), // only the low byte counts
            (0xe1b00211, 31, false, 0x8000_0000, false),
            (0xe1b00211, 32, false, 0, true),
            (0xe1b00211, 33, true, 0, false),
            (0xe1b00231, 0, true, X, true), // lsr r2
            (0xe1b00231, 32, false, 0, true),
            (0xe1b00231, 33, true, 0, false),
            (0xe1b00251, 0, true, X, true), // asr r2
            (0xe1b00251, 32, false, 0xffff_ffff, true),
            (0xe1b00251, 200, false, 0xffff_ffff, true),
            (0xe1b00271, 0, true, X, true), // ror r2
            (0xe1b00271, 32, false, X, true),
            (0xe1b00271, 36, true, 0x1800_0000, false),
            (0xe3b004ff, 0, false, 0xff00_0000, true), // rotated immediate sets C
            (0xe3b000ff, 0, true, 0xff, true), // unrotated keeps it
        ] {
            let (value, flags) = alu(insn, X, amount, c);
            assert_eq!((value, flags >> 1 & 1 != 0), (r, carry), "{insn:08x} by {amount}");
        }
    }

    #[test]
    fn failed_condition_does_nothing() {
        let mut cpu = cpu(&[7, 1, 2]);
        cpu.cpsr |= Z;
        let before = cpu.clone();
        for insn in [0x1091_0002, 0x1f00_1234, 0x1591_0000] { step(&mut cpu, &mut Page::new(), insn).unwrap() }
        assert_eq!(cpu, before);
    }

    #[test]
    fn pc_relative_operands() {
        let mut mem = Page::new();
        mem.fill(CODE, &[0xa, 0xb, 0xc, 0xd, 0xe, 0xf]);
        for (insn, r0) in [
            (0xe28f0004, CODE + 12), // add r0, pc, #4
            (0xe1a0000f, CODE + 8),  // mov r0, pc
            (0xe59f0008, 0xe),       // ldr r0, [pc, #8]
            (0xe71f0101, 0xb),       // ldr r0, [pc, -r1, lsl #2] with r1 = 1
        ] {
            let mut cpu = cpu(&[0, 1]);
            step(&mut cpu, &mut mem, insn).unwrap();
            assert_eq!(cpu.r[0], r0, "{insn:08x}");
        }
        let mut cpu = cpu(&[0, 0x1800]);
        step(&mut cpu, &mut mem, 0xe1cf_20d8).unwrap(); // ldrd r2, r3, [pc, #8]
        assert_eq!(cpu.r[2..4], [0xe, 0xf]);
        step(&mut cpu, &mut mem, 0xe581_f000).unwrap(); // str pc, [r1]
        assert_eq!(mem.word(0x1800), CODE + 8);
    }

    #[test]
    fn branches_interwork() {
        let mut mem = Page::new();
        mem.fill(0x1800, &[0x2001]);
        // (instruction, r1, destination, Thumb, linked)
        for (insn, r1, target, thumb, link) in [
            (0xeb00_003e, 0, CODE + 0x100, false, true), // bl
            (0xeaff_fffe, 0, CODE, false, false),        // b .
            (0xfaff_fffe, 0, CODE, true, true),          // blx, H = 0
            (0xfbff_fffe, 0, CODE + 2, true, true),      // blx, H = 1
            (0xe12f_ff31, 0x3003, 0x3002, true, true),   // blx r1
            (0xe12f_ff11, 0x3000, 0x3000, false, false), // bx r1
            (0xe591_f000, 0x1800, 0x2000, true, false),  // ldr pc, [r1]
            (0xe1a0_f001, 0x3001, 0x3000, true, false),  // mov pc, r1
        ] {
            let mut cpu = cpu(&[0, r1]);
            step(&mut cpu, &mut mem, insn).unwrap();
            assert_eq!((cpu.next_pc, cpu.thumb()), (target, thumb), "{insn:08x}");
            assert_eq!(cpu.r[14], if link { CODE + 4 } else { 0 }, "{insn:08x}");
        }
    }

    #[test]
    fn single_transfers_index_and_extend() {
        let mut mem = Page::new();
        mem.fill(0x1800, &[0x8182_8384, 0x1122_3344, 0x5566_7788]);
        // (instruction, r1 before, r0 after, r1 after); r2 = 4
        for (insn, before, r0, after) in [
            (0xe491_0004, 0x1800, 0x8182_8384, 0x1804), // ldr r0, [r1], #4
            (0xe531_0004, 0x1804, 0x8182_8384, 0x1800), // ldr r0, [r1, #-4]!
            (0xe1f1_00d1, 0x1800, 0xffff_ff83, 0x1801), // ldrsb r0, [r1, #1]!
            (0xe091_00b2, 0x1800, 0x8384, 0x1804),      // ldrh r0, [r1], r2
            (0xe1d1_00f2, 0x1800, 0xffff_8182, 0x1800), // ldrsh r0, [r1, #2]
        ] {
            let mut cpu = cpu(&[0, before, 4]);
            step(&mut cpu, &mut mem, insn).unwrap();
            assert_eq!((cpu.r[0], cpu.r[1]), (r0, after), "{insn:08x}");
        }
        assert_eq!(mem.user_accesses, 0);
        step(&mut cpu(&[0, 0x1800]), &mut mem, 0xe4b1_0004).unwrap(); // ldrt
        assert_eq!(mem.user_accesses, 1);
        let mut cpu = cpu(&[0, 0x1800, 0xaaaa, 0xbbbb]);
        step(&mut cpu, &mut mem, 0xe1e1_20f8).unwrap(); // strd r2, r3, [r1, #8]!
        assert_eq!((cpu.r[1], mem.word(0x1808), mem.word(0x180c)), (0x1808, 0xaaaa, 0xbbbb));
    }

    #[test]
    fn aborted_transfers_keep_registers() {
        let mut mem = Page::new();
        let end = BASE + 0x1000;
        for insn in [0xe491_0004, 0xe4b1_0004, 0xe091_00b2] { aborts(&mut cpu(&[0, end, 4]), &mut mem, insn, 7, end) }
        aborts(&mut cpu(&[0, end - 4]), &mut mem, 0xe5a1_0004, 0x807, end); // str r0, [r1, #4]!
        aborts(&mut cpu(&[0, end - 8]), &mut mem, 0xe1e1_20f8, 0x807, end); // strd r2, r3, [r1, #8]!
        aborts(&mut cpu(&[0, end - 12]), &mut mem, 0xe1e1_20d8, 7, end); // ldrd crossing the end
        aborts(&mut cpu(&[end - 8]), &mut mem, 0xe8b0_000e, 7, end); // third word of ldmia r0!
        aborts(&mut cpu(&[end - 8]), &mut mem, 0xe8a0_000e, 0x807, end); // third word of stmia r0!
        aborts(&mut cpu(&[0x1802]), &mut mem, 0xe8b0_000e, 1, 0x1802); // misaligned ldm
        aborts(&mut cpu(&[0x1802]), &mut mem, 0xe8a0_000e, 0x801, 0x1802);
        aborts(&mut cpu(&[0, 0x1802]), &mut mem, 0xe191_0f9f, 1, 0x1802); // misaligned ldrex
        aborts(&mut cpu(&[0, 0x1804]), &mut mem, 0xe1b1_4f9f, 1, 0x1804); // ldrexd needs 8 bytes
        let mut irq = cpu(&[]);
        (irq.cpsr, irq.r[13], irq.spsr[Bank::Irq as usize]) = (0x192, end - 4, 0x10);
        aborts(&mut irq, &mut mem, 0xe8fd_8010, 7, end); // ldmia sp!, {r4, pc}^
        aborts(&mut irq, &mut mem, 0xf8bd_0a00, 7, end); // rfeia sp!
    }

    #[test]
    fn block_transfer_modes() {
        let mut mem = Page::new();
        mem.fill(0x1800, &[0, 1, 2, 3, 4, 5, 6, 7]);
        for (insn, first, base) in [
            (0xe8b0_000e, 4, 0x181c), // ldmia r0!
            (0xe9b0_000e, 5, 0x181c), // ldmib
            (0xe830_000e, 2, 0x1804), // ldmda
            (0xe930_000e, 1, 0x1804), // ldmdb
        ] {
            let mut cpu = cpu(&[0x1810]);
            step(&mut cpu, &mut mem, insn).unwrap();
            assert_eq!(cpu.r[..4], [base, first, first + 1, first + 2], "{insn:08x}");
        }
        let mut cpu = cpu(&[]);
        (cpu.r[4], cpu.r[13], cpu.r[14]) = (0x44, 0x1900, 0x3001);
        step(&mut cpu, &mut mem, 0xe92d_4010).unwrap(); // push {r4, lr}
        assert_eq!((cpu.r[13], mem.word(0x18f8), mem.word(0x18fc)), (0x18f8, 0x44, 0x3001));
        cpu.r[4] = 0;
        step(&mut cpu, &mut mem, 0xe8bd_8010).unwrap(); // pop {r4, pc}
        assert_eq!((cpu.r[4], cpu.r[13], cpu.next_pc, cpu.thumb()), (0x44, 0x1900, 0x3000, true));
    }

    #[test]
    fn user_bank_transfers() {
        let mut mem = Page::new();
        for (mode, r8_banked) in [(0x13, false), (0x11, true)] {
            let mut cpu = cpu(&[0x1800]);
            set_cpsr(&mut cpu, 0x1d0);
            (cpu.r[8], cpu.r[13], cpu.r[14]) = (8, 13, 14);
            set_cpsr(&mut cpu, 0x1c0 | mode);
            (cpu.r[13], cpu.r[14]) = (0xdead, 0xbeef);
            if r8_banked { cpu.r[8] = 0xf8 }
            step(&mut cpu, &mut mem, 0xe8c0_6100).unwrap(); // stmia r0, {r8, sp, lr}^
            assert_eq!([mem.word(0x1800), mem.word(0x1804), mem.word(0x1808)], [8, 13, 14]);
            mem.fill(0x1800, &[80, 130, 140]);
            step(&mut cpu, &mut mem, 0xe8d0_6100).unwrap(); // ldmia r0, {r8, sp, lr}^
            assert_eq!([cpu.r[8], cpu.r[13], cpu.r[14]], [if r8_banked { 0xf8 } else { 80 }, 0xdead, 0xbeef]);
            set_cpsr(&mut cpu, 0x1d0);
            assert_eq!([cpu.r[8], cpu.r[13], cpu.r[14]], [80, 130, 140]);
        }
    }

    #[test]
    fn exception_returns() {
        let mut mem = Page::new();
        let irq = || {
            let mut cpu = cpu(&[]);
            cpu.banked_sp[Bank::Usr as usize] = 0x5000;
            set_cpsr(&mut cpu, 0x192);
            cpu.spsr[Bank::Irq as usize] = 0x2000_0030; // user, Thumb, C
            (cpu.r[13], cpu.r[14]) = (0x1800, 0x3006);
            cpu
        };
        let mut cpu = irq();
        step(&mut cpu, &mut mem, 0xe25e_f004).unwrap(); // subs pc, lr, #4
        assert_eq!((cpu.cpsr, cpu.next_pc, cpu.r[13]), (0x2000_0030, 0x3002, 0x5000));
        step(&mut cpu, &mut mem, 0xe25e_f004).expect_err("no SPSR in User mode");

        mem.fill(0x1800, &[0x44, 0x3002]);
        let mut cpu = irq();
        step(&mut cpu, &mut mem, 0xe8fd_8010).unwrap(); // ldmia sp!, {r4, pc}^
        assert_eq!((cpu.r[4], cpu.cpsr, cpu.next_pc, cpu.r[13]), (0x44, 0x2000_0030, 0x3002, 0x5000));
        assert_eq!(cpu.banked_sp[Bank::Irq as usize], 0x1808);

        let mut cpu = irq();
        cpu.banked_sp[Bank::Svc as usize] = 0x1900;
        step(&mut cpu, &mut mem, 0xf96d_0513).unwrap(); // srsdb sp!, #0x13
        assert_eq!((mem.word(0x18f8), mem.word(0x18fc)), (0x3006, 0x2000_0030));
        step(&mut cpu, &mut mem, 0xf102_0013).unwrap(); // cps #0x13
        assert_eq!(cpu.r[13], 0x18f8);
        step(&mut cpu, &mut mem, 0xf8bd_0a00).unwrap(); // rfeia sp!
        assert_eq!((cpu.cpsr, cpu.next_pc, cpu.r[13]), (0x2000_0030, 0x3006, 0x5000));
        assert_eq!(cpu.banked_sp[Bank::Svc as usize], 0x1900);
    }

    #[test]
    fn status_register_access_respects_privilege() {
        let mut mem = Page::new();
        let mut cpu = cpu(&[0xffff_ffff]);
        step(&mut cpu, &mut mem, 0xf10a_00df).unwrap(); // cpsie if, #0x1f
        assert_eq!(cpu.cpsr, 0x11f);
        step(&mut cpu, &mut mem, 0xe321_f012).unwrap(); // msr cpsr_c, #0x12
        assert_eq!(cpu.cpsr, 0x112);
        step(&mut cpu, &mut mem, 0xe16f_f000).unwrap(); // msr spsr_fsxc, r0
        step(&mut cpu, &mut mem, 0xe14f_0000).unwrap(); // mrs r0, spsr
        assert_eq!(cpu.r[0], 0xff0f_ffff);
        set_cpsr(&mut cpu, 0x10);
        step(&mut cpu, &mut mem, 0xe12f_f000).unwrap(); // msr cpsr_fsxc, r0
        assert_eq!(cpu.cpsr, N | Z | C | V | Q | GE | CPSR_E | 0x10);
        step(&mut cpu, &mut mem, 0xf10c_0080).unwrap(); // cpsid i
        assert_eq!(cpu.cpsr & CPSR_I, 0);
        assert_eq!(step(&mut cpu, &mut mem, 0xe14f_0000), Err(Trap::Undefined));
    }

    #[test]
    fn exclusives() {
        let mut mem = Page::new();
        mem.fill(0x1800, &[0x1111_1111, 0x2222_2222]);
        let mut cpu = cpu(&[0, 0x1800, 9, 0xabcd_ef01]);
        let (ldrex, strex) = (0xe191_0f9f, 0xe181_2f93); // ldrex r0, [r1]; strex r2, r3, [r1]
        step(&mut cpu, &mut mem, strex).unwrap();
        assert_eq!((cpu.r[2], mem.word(0x1800)), (1, 0x1111_1111), "no reservation");

        step(&mut cpu, &mut mem, ldrex).unwrap();
        step(&mut cpu, &mut mem, strex).unwrap();
        assert_eq!((cpu.r[0], cpu.r[2], mem.word(0x1800)), (0x1111_1111, 0, 0xabcd_ef01));
        step(&mut cpu, &mut mem, strex).unwrap();
        assert_eq!(cpu.r[2], 1, "the first strex consumed the reservation");

        step(&mut cpu, &mut mem, ldrex).unwrap();
        mem.fill(0x1800, &[5]);
        step(&mut cpu, &mut mem, strex).unwrap();
        assert_eq!((cpu.r[2], mem.word(0x1800)), (1, 5), "another CPU stored");

        for between in [0xf57f_f01f, 0xe1d1_0f9f] { // clrex; ldrexb (size mismatch)
            step(&mut cpu, &mut mem, ldrex).unwrap();
            step(&mut cpu, &mut mem, between).unwrap();
            step(&mut cpu, &mut mem, strex).unwrap();
            assert_eq!((cpu.r[2], mem.word(0x1800)), (1, 5));
        }
        step(&mut cpu, &mut mem, ldrex).unwrap();
        cpu.r[1] = 0x1804;
        step(&mut cpu, &mut mem, strex).unwrap();
        assert_eq!((cpu.r[2], mem.word(0x1804)), (1, 0x2222_2222), "different address");

        step(&mut cpu, &mut mem, 0xe1d1_0f9f).unwrap(); // ldrexb r0, [r1]
        step(&mut cpu, &mut mem, 0xe1c1_2f93).unwrap(); // strexb r2, r3, [r1]
        assert_eq!((cpu.r[2], mem.word(0x1804)), (0, 0x2222_2201));

        cpu.r[1] = 0x1800;
        (cpu.r[6], cpu.r[7]) = (0x66, 0x77);
        step(&mut cpu, &mut mem, 0xe1b1_4f9f).unwrap(); // ldrexd r4, r5, [r1]
        step(&mut cpu, &mut mem, 0xe1a1_2f96).unwrap(); // strexd r2, r6, r7, [r1]
        assert_eq!((cpu.r[4], cpu.r[5], cpu.r[2]), (5, 0x2222_2201, 0));
        assert_eq!((mem.word(0x1800), mem.word(0x1804)), (0x66, 0x77));
    }

    #[test]
    fn swp_needs_sctlr_and_restarts_after_a_lost_race() {
        let mut mem = Page::new();
        mem.fill(0x1800, &[5]);
        let mut cpu = cpu(&[0, 0x1800, 7]);
        let swp = 0xe101_0092; // swp r0, r2, [r1]
        assert_eq!(step(&mut cpu, &mut mem, swp), Err(Trap::Undefined));
        cpu.cp15.sctlr |= SCTLR_SW;
        mem.lose_race = true;
        step(&mut cpu, &mut mem, swp).unwrap();
        assert_eq!((cpu.r[0], cpu.next_pc), (0, CODE));
        mem.lose_race = false;
        at_code(&mut cpu);
        step(&mut cpu, &mut mem, swp).unwrap();
        assert_eq!((cpu.r[0], mem.word(0x1800), cpu.next_pc), (5, 7, CODE + 4));
    }

    #[test]
    fn big_endian_data() {
        let mut mem = Page::new();
        mem.fill(0x1800, &[0x1122_3344, 0x5566_7788]);
        let mut cpu = cpu(&[0, 0x1800]);
        for insn in [0xf101_0200, 0xe1c1_20d0, 0xe1d1_00b0] { step(&mut cpu, &mut mem, insn).unwrap() } // setend be; ldrd r2, r3, [r1]; ldrh r0, [r1]
        assert_eq!((cpu.r[2], cpu.r[3], cpu.r[0]), (0x4433_2211, 0x8877_6655, 0x4433));
    }

    #[test]
    fn traps() {
        for (insn, trap) in [
            (0xef00_1234, Trap::Svc(0x1234)),
            (0xe144_e472, Trap::Hypercall(0x4e42)),
            (0xe120_0172, Trap::Breakpoint),
            (0xe320_f003, Trap::Wfi),
            (0xe320_f002, Trap::Wfe),
            (0xe7f0_00f0, Trap::Undefined), // udf #0
        ] {
            let mut cpu = cpu(&[]);
            let before = cpu.clone();
            assert_eq!(step(&mut cpu, &mut Page::new(), insn), Err(trap), "{insn:08x}");
            assert_eq!(cpu, before);
        }
    }

    #[test]
    fn media_and_multiplies() {
        // (instruction, r1, r2, r3, r0, sets Q)
        for (insn, r1, r2, r3, r0, q) in [
            (0xe710_f211, 0x8000_0000, 0xffff_ffff, 0, 0x8000_0000, false), // sdiv overflow
            (0xe710_f211, 0xffff_fff9, 2, 0, 0xffff_fffd, false),
            (0xe730_f211, 7, 0, 0, 0, false), // udiv by zero
            (0xe043_0291, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0, false), // umaal, r0 starts at 0
            (0xe100_3281, 0x8000, 0x8000, 0x4000_0000, 0x8000_0000, true), // smlabb
            (0xe102_0051, 0x7fff_ffff, 1, 0, 0x7fff_ffff, true), // qadd
            (0xe162_0051, 0, 0x4000_0000, 0, 0x8000_0001, true), // qdsub
            (0xe6a7_0011, 0x80, 0, 0, 0x7f, true), // ssat #8
            (0xe6e8_0251, 0xffff_0000, 0, 0, 0, true), // usat #8, asr #4
            (0xe661_0f72, 0x0001_0005, 0x0002_0003, 0, 2, false), // uqsub16
            (0xe631_0f92, 0x7f80_01ff, 0x7f80_01ff, 0, 0x7f80_01ff, false), // shadd8
            (0xe681_0452, 0x1234_5678, 0xabcd_ef01, 0, 0x1234_cdef, false), // pkhtb, asr #8
            (0xe681_0472, 0x0001_0001, 0x80ff_0100, 0, 0xff81_0002, false), // sxtab16, ror #8
            (0xe7a7_0251, 0xf80, 0, 0, 0xffff_fff8, false), // sbfx #4, #8
            (0xe7cb_0411, 0xfa, 0, 0, 0xa00, false), // bfi #8, #4
            (0xe16f_0f11, 0, 0, 0, 32, false), // clz
            (0xe6ff_0f31, 1, 0, 0, 0x8000_0000, false), // rbit
            (0xe6bf_0fb1, 0x1122_3344, 0, 0, 0x2211_4433, false), // rev16
            (0xe6ff_0fb1, 0x80, 0, 0, 0xffff_8000, false), // revsh
            (0xe750_3231, 0x4000_0000, 2, 1, 2, false), // smmlar rounds up
            (0xe780_f211, 0xff00_0102, 0x00ff_0201, 0, 0x200, false), // usad8
        ] {
            let mut cpu = cpu(&[0, r1, r2, r3]);
            step(&mut cpu, &mut Page::new(), insn).unwrap();
            assert_eq!((cpu.r[0], cpu.cpsr & Q != 0), (r0, q), "{insn:08x}");
        }
    }

    #[test]
    fn parallel_ge_flags_drive_sel() {
        let mut cpu = cpu(&[0, 0xff01_80ff, 0x01fe_8001]);
        step(&mut cpu, &mut Page::new(), 0xe651_0f92).unwrap(); // uadd8 r0, r1, r2
        assert_eq!((cpu.r[0], cpu.cpsr >> 16 & 15), (0x00ff_0000, 0b1011));
        step(&mut cpu, &mut Page::new(), 0xe681_0fb2).unwrap(); // sel r0, r1, r2
        assert_eq!(cpu.r[0], 0xfffe_80ff);
        (cpu.r[1], cpu.r[2]) = (0x0001_0002, 0x0003_0004);
        step(&mut cpu, &mut Page::new(), 0xe611_0f32).unwrap(); // sasx r0, r1, r2
        assert_eq!((cpu.r[0], cpu.cpsr >> 16 & 15), (0x0005_ffff, 0b1100));
    }

    #[test]
    fn any_integer_encoding_is_safe() {
        let mut mem = Page::new();
        let mut x = 0x1234_5678u32;
        let mut next = || { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x };
        for i in 0..400_000u32 {
            let insn = next() & !AL | if i % 4 == 0 { 0xf000_0000 } else { AL };
            // Leave the delegated spaces to their own tests.
            if insn >> 26 & 3 == 3 || insn >> 28 == 15 && (insn >> 25 & 7 == 1 || insn >> 24 & 15 == 4) { continue }
            let mut cpu = cpu(&[]);
            for r in &mut cpu.r[..15] { *r = if next() % 2 == 0 { BASE + next() % 0x1000 & !3 } else { next() } }
            cpu.cp15.sctlr = SCTLR_SW;
            let regs = cpu.r;
            let result = step(&mut cpu, &mut mem, insn);
            assert_eq!(cpu.r[15], CODE, "{insn:08x}");
            assert!(bank(cpu.cpsr).is_some(), "{insn:08x}");
            if let Err(Trap::Fault(_)) = result { assert_eq!(cpu.r, regs, "{insn:08x}") }
        }
    }
}
