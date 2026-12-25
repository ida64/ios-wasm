//! Thumb-2 (T16 and T32) interpreter.
//!
//! Encodings the architecture leaves UNPREDICTABLE either behave like their nearest defined form
//! or raise `Trap::Undefined`; none of them corrupts `r[15]`.
use super::{Access, CpuState, Memory, Trap, arm, cp15, neon, state::*, vfp};
use crate::bus::Size;
use std::sync::atomic::{Ordering::SeqCst, fence};

type Done = Result<(), Trap>;

/// CPSR bits holding ITSTATE: IT[7:2] in 15:10, IT[1:0] in 26:25.
const IT_MASK: u32 = 0x0600_fc00;
const NZCV: u32 = N | Z | C | V;
const CPSR_E: u32 = 1 << 9;
/// Execution state (IT, J, T) reads as zero through MRS.
const MRS_MASK: u32 = 0xf8ff_03df;

/// Whether `first` is the leading halfword of a 32-bit instruction.
pub fn is_wide(first: u16) -> bool { first >= 0xe800 }

/// Executes one instruction; for `wide`, the first halfword is in the upper 16 bits.
///
/// Every `Err` leaves ITSTATE as it was before the instruction. Traps that resume at `next_pc`
/// (`Svc`, `Hypercall`, `Wfi`, `Wfe`) therefore need [`advance_it`] before CPSR is saved or
/// execution continues.
pub fn step<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32, wide: bool) -> Done {
    let it = cpu.cpsr & IT_MASK;
    if it == 0 { return execute(cpu, mem, insn, wide, false) }
    // BKPT ignores the IT condition.
    let run = cpu.condition(it_state(cpu.cpsr) >> 4) || (!wide && insn >> 8 == 0xbe);
    // Advanced first because an exception return replaces ITSTATE itself.
    advance_it(cpu);
    if !run { return Ok(()) }
    let result = execute(cpu, mem, insn, wide, true);
    if result.is_err() { cpu.cpsr = cpu.cpsr & !IT_MASK | it }
    result
}

/// Moves ITSTATE to the next instruction; does nothing outside an IT block.
pub fn advance_it(cpu: &mut CpuState) {
    let it = it_state(cpu.cpsr);
    let next = if it & 7 == 0 { 0 } else { it & 0xe0 | it << 1 & 0x1f };
    cpu.cpsr = cpu.cpsr & !IT_MASK | it_bits(next);
}
fn it_state(cpsr: u32) -> u32 { cpsr >> 8 & 0xfc | cpsr >> 25 & 3 }
fn it_bits(it: u32) -> u32 { (it & 0xfc) << 8 | (it & 3) << 25 }

fn execute<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32, wide: bool, in_it: bool) -> Done {
    if !wide { return narrow(cpu, mem, insn, in_it) }
    match insn >> 27 & 3 {
        1 => match insn >> 25 & 3 {
            0 if insn & 1 << 22 == 0 => load_store_multiple(cpu, mem, insn),
            0 => load_store_dual(cpu, mem, insn),
            1 => shifted_register(cpu, insn),
            _ => coprocessor(cpu, mem, insn),
        },
        2 if insn & 0x8000 != 0 => branch_or_system(cpu, insn),
        2 if insn & 1 << 25 == 0 => modified_immediate(cpu, insn),
        2 => plain_immediate(cpu, insn),
        3 if insn & 1 << 26 != 0 => coprocessor(cpu, mem, insn),
        3 => match insn >> 24 & 3 {
            2 => data_register(cpu, insn),
            3 if insn & 1 << 23 == 0 => multiply(cpu, insn),
            3 => long_multiply(cpu, insn),
            1 if insn & 1 << 20 == 0 => neon::step(cpu, mem, 0xf400_0000 | insn & 0x00ff_ffff),
            _ => load_store_single(cpu, mem, insn),
        },
        _ => Err(Trap::Undefined),
    }
}

fn coprocessor<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Done {
    if insn >> 24 & 3 == 3 {
        return neon::step(cpu, mem, 0xf200_0000 | (insn >> 28 & 1) << 24 | insn & 0x00ff_ffff);
    }
    // 0xEC-0xEE already is the A32 encoding with condition AL; the 0xFC-0xFE forms are unallocated.
    match insn >> 8 & 15 {
        _ if insn >> 28 != 0xe => Err(Trap::Undefined),
        10 | 11 => vfp::step(cpu, mem, insn),
        14 | 15 => cp15::step(cpu, mem, insn),
        _ => Err(Trap::Undefined),
    }
}

// ---- Shared helpers ----

fn field(insn: u32, shift: u32) -> usize { (insn >> shift & 15) as usize }
fn low(insn: u32, shift: u32) -> usize { (insn >> shift & 7) as usize }
fn sext(value: u32, bits: u32) -> u32 { ((value << (32 - bits)) as i32 >> (32 - bits)) as u32 }
fn aligned_pc(cpu: &CpuState) -> u32 { cpu.reg(15) & !3 }
fn branch(cpu: &mut CpuState, target: u32) { cpu.next_pc = target & !1 }

/// Writes a destination that must not be the PC. Call before changing any other state.
fn set(cpu: &mut CpuState, n: usize, value: u32) -> Done {
    if n == 15 { return Err(Trap::Undefined) }
    cpu.r[n] = value;
    Ok(())
}

/// A result with the complete NZCV it would set.
struct Alu { value: u32, nzcv: u32 }
fn nz(value: u32) -> u32 { value & N | if value == 0 { Z } else { 0 } }
fn logical(cpu: &CpuState, value: u32, carry: bool) -> Alu {
    Alu { value, nzcv: nz(value) | if carry { C } else { 0 } | cpu.cpsr & V }
}
fn add(a: u32, b: u32, carry: bool) -> Alu {
    let (value, c, v) = arm::add_with_carry(a, b, carry);
    Alu { value, nzcv: nz(value) | if c { C } else { 0 } | if v { V } else { 0 } }
}
fn sub(a: u32, b: u32) -> Alu { add(a, !b, true) }
fn set_flags(cpu: &mut CpuState, nzcv: u32) { cpu.cpsr = cpu.cpsr & !NZCV | nzcv }
fn carry(cpu: &CpuState) -> bool { cpu.cpsr & C != 0 }

/// imm3:imm2 of the T32 shifted-register and bitfield encodings.
fn imm5(insn: u32) -> u32 { insn >> 10 & 0x1c | insn >> 6 & 3 }
/// i:imm3:imm8.
fn imm12(insn: u32) -> u32 { insn >> 15 & 0x800 | insn >> 4 & 0x700 | insn & 0xff }

fn expand_imm(imm12: u32, carry: bool) -> (u32, bool) {
    let b = imm12 & 0xff;
    match imm12 >> 8 {
        0 => (b, carry),
        1 => (b << 16 | b, carry),
        2 => (b << 24 | b << 8, carry),
        3 => (b * 0x0101_0101, carry),
        _ => { let r = (0x80 | imm12 & 0x7f).rotate_right(imm12 >> 7); (r, r & N != 0) }
    }
}

fn sat32(cpu: &mut CpuState, value: i64) -> u32 { arm::saturate(cpu, value, i32::MIN as i64, i32::MAX as i64) }

// ---- 16-bit instructions ----

fn narrow<M: Memory>(cpu: &mut CpuState, mem: &mut M, op: u32, in_it: bool) -> Done {
    let (rd, rn, rm) = (low(op, 0), low(op, 3), low(op, 6));
    let imm5 = op >> 6 & 31;
    let (r8, imm8) = (low(op, 8), op & 0xff);
    match op >> 11 & 31 {
        kind @ 0..=2 => {
            let (value, c) = arm::shift_by_immediate(cpu.r[rn], kind, imm5, carry(cpu));
            let out = logical(cpu, value, c);
            narrow_result(cpu, rd, out, in_it);
        }
        3 => {
            let b = if op & 0x400 != 0 { rm as u32 } else { cpu.r[rm] };
            let a = cpu.r[rn];
            let out = if op & 0x200 != 0 { sub(a, b) } else { add(a, b, false) };
            narrow_result(cpu, rd, out, in_it);
        }
        4 => { let out = logical(cpu, imm8, carry(cpu)); narrow_result(cpu, r8, out, in_it) }
        5 => set_flags(cpu, sub(cpu.r[r8], imm8).nzcv),
        6 => { let out = add(cpu.r[r8], imm8, false); narrow_result(cpu, r8, out, in_it) }
        7 => { let out = sub(cpu.r[r8], imm8); narrow_result(cpu, r8, out, in_it) }
        8 if op & 0x400 == 0 => narrow_data(cpu, op, in_it),
        8 => return special_data(cpu, op),
        9 => cpu.r[r8] = arm::load(cpu, mem, aligned_pc(cpu).wrapping_add(imm8 << 2), Size::Word, false)?,
        10 | 11 => {
            let va = cpu.r[rn].wrapping_add(cpu.r[rm]);
            let (size, signed, load) = match op >> 9 & 7 {
                0 => (Size::Word, false, false),
                1 => (Size::Half, false, false),
                2 => (Size::Byte, false, false),
                3 => (Size::Byte, true, true),
                4 => (Size::Word, false, true),
                5 => (Size::Half, false, true),
                6 => (Size::Byte, false, true),
                _ => (Size::Half, true, true),
            };
            return narrow_transfer(cpu, mem, rd, va, size, signed, load);
        }
        kind @ 12..=17 => {
            let size = match kind { 12 | 13 => Size::Word, 14 | 15 => Size::Byte, _ => Size::Half };
            let va = cpu.r[rn].wrapping_add(imm5 * size as u32);
            return narrow_transfer(cpu, mem, rd, va, size, false, kind & 1 != 0);
        }
        kind @ 18..=19 => {
            let va = cpu.r[13].wrapping_add(imm8 << 2);
            return narrow_transfer(cpu, mem, r8, va, Size::Word, false, kind & 1 != 0);
        }
        20 => cpu.r[r8] = aligned_pc(cpu).wrapping_add(imm8 << 2),
        21 => cpu.r[r8] = cpu.r[13].wrapping_add(imm8 << 2),
        22 | 23 => return misc(cpu, mem, op),
        24 => {
            let end = store_multiple(cpu, mem, cpu.r[r8], imm8)?;
            cpu.r[r8] = end;
        }
        25 => {
            let base = cpu.r[r8];
            let regs = load_multiple(cpu, mem, base, imm8)?;
            cpu.r[r8] = base.wrapping_add(4 * imm8.count_ones());
            set_multiple(cpu, &regs, imm8);
        }
        26 | 27 => match op >> 8 & 15 {
            14 => return Err(Trap::Undefined),
            15 => return Err(Trap::Svc(imm8)),
            cond => if cpu.condition(cond) { branch(cpu, cpu.reg(15).wrapping_add(sext(imm8, 8) << 1)) },
        },
        28 => branch(cpu, cpu.reg(15).wrapping_add(sext(op & 0x7ff, 11) << 1)),
        _ => return Err(Trap::Undefined),
    }
    Ok(())
}

/// 16-bit data processing sets flags only outside IT blocks.
fn narrow_result(cpu: &mut CpuState, rd: usize, out: Alu, in_it: bool) {
    cpu.r[rd] = out.value;
    if !in_it { set_flags(cpu, out.nzcv) }
}

fn narrow_transfer<M: Memory>(
    cpu: &mut CpuState, mem: &mut M, rt: usize, va: u32, size: Size, signed: bool, load: bool,
) -> Done {
    if !load { return arm::store(cpu, mem, va, size, cpu.r[rt], false) }
    let value = arm::load(cpu, mem, va, size, false)?;
    cpu.r[rt] = if signed { sext(value, 8 * size as u32) } else { value };
    Ok(())
}

fn narrow_data(cpu: &mut CpuState, op: u32, in_it: bool) {
    let rd = low(op, 0);
    let (a, b, c) = (cpu.r[rd], cpu.r[low(op, 3)], carry(cpu));
    let shifted = |cpu: &CpuState, kind| {
        let (value, c) = arm::shift_by_register(a, kind, b & 0xff, c);
        logical(cpu, value, c)
    };
    let out = match op >> 6 & 15 {
        0 => logical(cpu, a & b, c),
        1 => logical(cpu, a ^ b, c),
        2 => shifted(cpu, 0),
        3 => shifted(cpu, 1),
        4 => shifted(cpu, 2),
        5 => add(a, b, c),
        6 => add(a, !b, c),
        7 => shifted(cpu, 3),
        8 => return set_flags(cpu, logical(cpu, a & b, c).nzcv),
        9 => sub(0, b),
        10 => return set_flags(cpu, sub(a, b).nzcv),
        11 => return set_flags(cpu, add(a, b, false).nzcv),
        12 => logical(cpu, a | b, c),
        13 => logical(cpu, a.wrapping_mul(b), c),
        14 => logical(cpu, a & !b, c),
        _ => logical(cpu, !b, c),
    };
    narrow_result(cpu, rd, out, in_it);
}

/// High-register ADD, CMP and MOV, and BX/BLX.
fn special_data(cpu: &mut CpuState, op: u32) -> Done {
    let rd = low(op, 0) | (op >> 4 & 8) as usize;
    let value = cpu.reg(field(op, 3));
    match op >> 8 & 3 {
        1 => set_flags(cpu, sub(cpu.reg(rd), value).nzcv),
        3 => {
            if op & 0x80 != 0 { cpu.r[14] = cpu.r[15].wrapping_add(2) | 1 }
            cpu.branch_exchange(value);
        }
        kind => {
            let value = if kind == 0 { cpu.reg(rd).wrapping_add(value) } else { value };
            if rd == 15 { branch(cpu, value) } else { cpu.r[rd] = value }
        }
    }
    Ok(())
}

fn misc<M: Memory>(cpu: &mut CpuState, mem: &mut M, op: u32) -> Done {
    let (rd, rm) = (low(op, 0), cpu.r[low(op, 3)]);
    match op >> 8 & 15 {
        0 => {
            let imm = (op & 0x7f) << 2;
            cpu.r[13] = if op & 0x80 != 0 { cpu.r[13].wrapping_sub(imm) } else { cpu.r[13].wrapping_add(imm) };
        }
        1 | 3 | 9 | 11 => {
            if (cpu.r[rd] == 0) != (op & 0x800 != 0) {
                branch(cpu, cpu.reg(15).wrapping_add(op >> 3 & 0x40 | op >> 2 & 0x3e));
            }
        }
        2 => cpu.r[rd] = match op >> 6 & 3 {
            0 => sext(rm, 16),
            1 => sext(rm, 8),
            2 => rm & 0xffff,
            _ => rm & 0xff,
        },
        4 | 5 => {
            let list = op & 0xff | (op & 0x100) << 6;
            let base = cpu.r[13].wrapping_sub(4 * list.count_ones());
            store_multiple(cpu, mem, base, list)?;
            cpu.r[13] = base;
        }
        6 => match op >> 5 & 7 {
            2 => cpu.cpsr = cpu.cpsr & !CPSR_E | (op & 8) << 6,
            3 => if cpu.privileged() {
                let mask = (op & 7) << 6;
                if op & 0x10 != 0 { cpu.cpsr |= mask } else { cpu.cpsr &= !mask }
            },
            _ => return Err(Trap::Undefined),
        },
        10 => cpu.r[rd] = match op >> 6 & 3 {
            0 => rm.swap_bytes(),
            1 => rev16(rm),
            3 => sext(rm.swap_bytes() >> 16, 16),
            _ => return Err(Trap::Undefined),
        },
        12 | 13 => {
            let list = op & 0xff | (op & 0x100) << 7;
            let regs = load_multiple(cpu, mem, cpu.r[13], list)?;
            cpu.r[13] = cpu.r[13].wrapping_add(4 * list.count_ones());
            set_multiple(cpu, &regs, list);
        }
        14 => return Err(Trap::Breakpoint),
        15 if op & 15 != 0 => cpu.cpsr = cpu.cpsr & !IT_MASK | it_bits(op & 0xff),
        15 => return hint(op >> 4 & 15),
        _ => return Err(Trap::Undefined),
    }
    Ok(())
}
fn rev16(v: u32) -> u32 { v.swap_bytes().rotate_right(16) }

fn hint(op: u32) -> Done {
    match op { 2 => Err(Trap::Wfe), 3 => Err(Trap::Wfi), _ => Ok(()) }
}

// ---- Load/store multiple, dual, exclusive ----

fn load_multiple<M: Memory>(cpu: &CpuState, mem: &mut M, base: u32, list: u32) -> Result<[u32; 16], Trap> {
    if list == 0 { return Err(Trap::Undefined) }
    arm::aligned(base, 4, Access::Read)?;
    let (mut regs, mut va, mut left) = ([0; 16], base, list);
    while left != 0 {
        regs[left.trailing_zeros() as usize & 15] = arm::load(cpu, mem, va, Size::Word, false)?;
        va = va.wrapping_add(4);
        left &= left - 1;
    }
    Ok(regs)
}
fn set_multiple(cpu: &mut CpuState, regs: &[u32; 16], list: u32) {
    for n in 0..15 { if list >> n & 1 != 0 { cpu.r[n] = regs[n] } }
    if list & 0x8000 != 0 { cpu.branch_exchange(regs[15]) }
}
/// Returns the address after the last word.
fn store_multiple<M: Memory>(cpu: &CpuState, mem: &mut M, base: u32, list: u32) -> Result<u32, Trap> {
    if list == 0 { return Err(Trap::Undefined) }
    arm::aligned(base, 4, Access::Write)?;
    let (mut va, mut left) = (base, list);
    while left != 0 {
        arm::store(cpu, mem, va, Size::Word, cpu.reg(left.trailing_zeros() as usize & 15), false)?;
        va = va.wrapping_add(4);
        left &= left - 1;
    }
    Ok(va)
}

fn load_store_multiple<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Done {
    let (rn, list) = (field(insn, 16), insn & 0xffff);
    let (load, writeback) = (insn & 1 << 20 != 0, insn & 1 << 21 != 0);
    let mode = insn >> 23 & 3;
    if mode == 0 || mode == 3 { return exception_frame(cpu, mem, insn, mode == 3) }
    if rn == 15 { return Err(Trap::Undefined) }
    let bytes = 4 * list.count_ones();
    let (start, end) = if mode == 1 {
        (cpu.r[rn], cpu.r[rn].wrapping_add(bytes))
    } else {
        let start = cpu.r[rn].wrapping_sub(bytes);
        (start, start)
    };
    if load {
        let regs = load_multiple(cpu, mem, start, list)?;
        if writeback { cpu.r[rn] = end }
        set_multiple(cpu, &regs, list);
    } else {
        store_multiple(cpu, mem, start, list)?;
        if writeback { cpu.r[rn] = end }
    }
    Ok(())
}

/// SRS and RFE.
fn exception_frame<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32, increment: bool) -> Done {
    let writeback = insn & 1 << 21 != 0;
    let range = |base: u32| if increment { (base, base.wrapping_add(8)) }
        else { (base.wrapping_sub(8), base.wrapping_sub(8)) };
    if insn & 1 << 20 != 0 {
        let rn = field(insn, 16);
        if rn == 15 || !cpu.privileged() { return Err(Trap::Undefined) }
        let (va, end) = range(cpu.r[rn]);
        arm::aligned(va, 4, Access::Read)?;
        let pc = arm::load(cpu, mem, va, Size::Word, false)?;
        let psr = arm::load(cpu, mem, va.wrapping_add(4), Size::Word, false)?;
        if writeback { cpu.r[rn] = end }
        arm::exception_return(cpu, pc, psr);
        return Ok(());
    }
    let bank = arm::bank(insn).ok_or(Trap::Undefined)?;
    let psr = *arm::spsr(cpu).ok_or(Trap::Undefined)?;
    let current = arm::bank(cpu.cpsr) == Some(bank);
    let (va, end) = range(if current { cpu.r[13] } else { cpu.banked_sp[bank as usize] });
    arm::aligned(va, 4, Access::Write)?;
    arm::store(cpu, mem, va, Size::Word, cpu.r[14], false)?;
    arm::store(cpu, mem, va.wrapping_add(4), Size::Word, psr, false)?;
    if writeback { if current { cpu.r[13] = end } else { cpu.banked_sp[bank as usize] = end } }
    Ok(())
}

/// LDRD/STRD, the exclusives and TBB/TBH.
fn load_store_dual<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Done {
    let (rn, rt, rt2) = (field(insn, 16), field(insn, 12), field(insn, 8));
    let (index, up) = (insn & 1 << 24 != 0, insn & 1 << 23 != 0);
    let (writeback, load) = (insn & 1 << 21 != 0, insn & 1 << 20 != 0);
    let offset = (insn & 0xff) << 2;
    if !index && !writeback {
        if !up { return exclusive(cpu, mem, insn, 4, offset) }
        return match insn >> 4 & 15 {
            kind @ 0..=1 if load => {
                let index = cpu.reg(field(insn, 0));
                let base = cpu.reg(rn);
                let (va, size) = if kind == 0 { (base.wrapping_add(index), Size::Byte) }
                    else { (base.wrapping_add(index << 1), Size::Half) };
                let entry = arm::load(cpu, mem, va, size, false)?;
                branch(cpu, cpu.reg(15).wrapping_add(entry << 1));
                Ok(())
            }
            4 => exclusive(cpu, mem, insn, 1, 0),
            5 => exclusive(cpu, mem, insn, 2, 0),
            7 => exclusive(cpu, mem, insn, 8, 0),
            _ => Err(Trap::Undefined),
        };
    }
    if rt == 15 || rt2 == 15 || (rn == 15 && (!load || writeback)) { return Err(Trap::Undefined) }
    let base = if rn == 15 { aligned_pc(cpu) } else { cpu.r[rn] };
    let moved = if up { base.wrapping_add(offset) } else { base.wrapping_sub(offset) };
    let va = if index { moved } else { base };
    let second = va.wrapping_add(4);
    if load {
        arm::aligned(va, 4, Access::Read)?;
        let a = arm::load(cpu, mem, va, Size::Word, false)?;
        let b = arm::load(cpu, mem, second, Size::Word, false)?;
        if writeback { cpu.r[rn] = moved }
        (cpu.r[rt], cpu.r[rt2]) = (a, b);
    } else {
        arm::aligned(va, 4, Access::Write)?;
        arm::store(cpu, mem, va, Size::Word, cpu.r[rt], false)?;
        arm::store(cpu, mem, second, Size::Word, cpu.r[rt2], false)?;
        if writeback { cpu.r[rn] = moved }
    }
    Ok(())
}

/// The monitor keeps the raw little-endian memory value, which `compare_exchange` expects.
fn exclusive<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32, bytes: u32, offset: u32) -> Done {
    let (rn, rt, rt2) = (field(insn, 16), field(insn, 12), field(insn, 8));
    if rn == 15 || rt == 15 || (bytes == 8 && rt2 == 15) { return Err(Trap::Undefined) }
    let va = cpu.r[rn].wrapping_add(offset);
    let size = match bytes { 1 => Size::Byte, 2 => Size::Half, _ => Size::Word };
    if insn & 1 << 20 != 0 {
        arm::aligned(va, bytes, Access::Read)?;
        let raw = if bytes == 8 { mem.read64(cpu, va)? } else { mem.read(cpu, va, size, false)? as u64 };
        (cpu.excl_valid, cpu.excl_va, cpu.excl_bytes, cpu.excl_value) = (1, va, bytes, raw);
        if bytes == 8 {
            let pair = arm::pair_order(cpu, raw);
            (cpu.r[rt], cpu.r[rt2]) = (pair as u32, (pair >> 32) as u32);
        } else {
            cpu.r[rt] = data_order(cpu, raw as u32, bytes);
        }
        return Ok(());
    }
    let rd = if bytes == 4 { rt2 } else { field(insn, 0) };
    if rd == 15 { return Err(Trap::Undefined) }
    arm::aligned(va, bytes, Access::Write)?;
    let value = if bytes == 8 { arm::pair_order(cpu, cpu.r[rt] as u64 | (cpu.r[rt2] as u64) << 32) }
        else { data_order(cpu, cpu.r[rt] & u32::MAX >> (32 - 8 * bytes), bytes) as u64 };
    let held = cpu.excl_valid != 0 && cpu.excl_va == va && cpu.excl_bytes == bytes;
    let stored = held && mem.compare_exchange(cpu, va, bytes, cpu.excl_value, value)?;
    cpu.excl_valid = 0;
    cpu.r[rd] = !stored as u32;
    Ok(())
}
/// Converts a zero-extended value of up to four bytes between register and memory order.
fn data_order(cpu: &CpuState, value: u32, bytes: u32) -> u32 {
    if cpu.cpsr & CPSR_E == 0 { value } else { value.swap_bytes() >> (32 - 8 * bytes) }
}

// ---- Load/store single ----

fn load_store_single<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Done {
    let (rn, rt) = (field(insn, 16), field(insn, 12));
    let (signed, load) = (insn & 1 << 24 != 0, insn & 1 << 20 != 0);
    let size = match insn >> 21 & 3 {
        0 => Size::Byte,
        1 => Size::Half,
        2 if !signed => Size::Word,
        _ => return Err(Trap::Undefined),
    };
    let (mut user, mut writeback) = (false, None);
    let base = cpu.reg(rn);
    let va = if rn == 15 {
        if !load { return Err(Trap::Undefined) }
        let (base, imm) = (base & !3, insn & 0xfff);
        if insn & 1 << 23 != 0 { base.wrapping_add(imm) } else { base.wrapping_sub(imm) }
    } else if insn & 1 << 23 != 0 {
        base.wrapping_add(insn & 0xfff)
    } else if insn & 0x800 != 0 {
        let imm = insn & 0xff;
        let moved = if insn & 0x200 != 0 { base.wrapping_add(imm) } else { base.wrapping_sub(imm) };
        match insn >> 8 & 7 {
            4 => moved,
            6 => { user = true; moved }
            5 | 7 => { writeback = Some(moved); moved }
            1 | 3 => { writeback = Some(moved); base }
            _ => return Err(Trap::Undefined),
        }
    } else if insn & 0x7c0 == 0 {
        base.wrapping_add(cpu.reg(field(insn, 0)) << (insn >> 4 & 3))
    } else {
        return Err(Trap::Undefined);
    };
    if rt == 15 && (!load || size != Size::Word || user) {
        // Byte and halfword loads to the PC are the preload hints.
        return if load && !user && writeback.is_none() { Ok(()) } else { Err(Trap::Undefined) };
    }
    if !load {
        arm::store(cpu, mem, va, size, cpu.r[rt], user)?;
        if let Some(v) = writeback { cpu.r[rn] = v }
        return Ok(());
    }
    let value = arm::load(cpu, mem, va, size, user)?;
    if let Some(v) = writeback { cpu.r[rn] = v }
    if rt == 15 { cpu.branch_exchange(value) }
    else { cpu.r[rt] = if signed { sext(value, 8 * size as u32) } else { value } }
    Ok(())
}

// ---- Data processing ----

/// The operations shared by the modified-immediate and shifted-register forms.
fn data_processing(cpu: &mut CpuState, insn: u32, b: u32, shift_carry: bool) -> Done {
    let (rn, rd) = (field(insn, 16), field(insn, 8));
    let set_nzcv = insn & 1 << 20 != 0;
    let (a, c) = (cpu.reg(rn), carry(cpu));
    let op = insn >> 21 & 15;
    let out = match op {
        0 => logical(cpu, a & b, shift_carry),
        1 => logical(cpu, a & !b, shift_carry),
        2 => logical(cpu, if rn == 15 { b } else { a | b }, shift_carry),
        3 => logical(cpu, if rn == 15 { !b } else { a | !b }, shift_carry),
        4 => logical(cpu, a ^ b, shift_carry),
        8 => add(a, b, false),
        10 => add(a, b, c),
        11 => add(a, !b, c),
        13 => sub(a, b),
        14 => sub(b, a),
        _ => return Err(Trap::Undefined),
    };
    // TST, TEQ, CMN and CMP are the flag-setting forms with Rd = PC.
    if rd != 15 { cpu.r[rd] = out.value }
    else if !set_nzcv || !matches!(op, 0 | 4 | 8 | 13) { return Err(Trap::Undefined) }
    if set_nzcv { set_flags(cpu, out.nzcv) }
    Ok(())
}

fn modified_immediate(cpu: &mut CpuState, insn: u32) -> Done {
    let (b, c) = expand_imm(imm12(insn), carry(cpu));
    data_processing(cpu, insn, b, c)
}

fn shifted_register(cpu: &mut CpuState, insn: u32) -> Done {
    if insn & 0x8000 != 0 { return Err(Trap::Undefined) }
    let (b, c) = arm::shift_by_immediate(cpu.reg(field(insn, 0)), insn >> 4 & 3, imm5(insn), carry(cpu));
    if insn >> 21 & 15 != 6 { return data_processing(cpu, insn, b, c) }
    // PKHBT / PKHTB.
    if insn & (1 << 20 | 1 << 4) != 0 { return Err(Trap::Undefined) }
    let a = cpu.reg(field(insn, 16));
    let (top, bottom) = if insn & 1 << 5 != 0 { (a, b) } else { (b, a) };
    set(cpu, field(insn, 8), top & 0xffff_0000 | bottom & 0xffff)
}

fn plain_immediate(cpu: &mut CpuState, insn: u32) -> Done {
    let (rn, rd) = (field(insn, 16), field(insn, 8));
    let base = if rn == 15 { aligned_pc(cpu) } else { cpu.r[rn] };
    let imm16 = (insn >> 16 & 15) << 12 | imm12(insn);
    let (lsb, low5) = (imm5(insn), insn & 31);
    let source = cpu.reg(rn);
    let value = match insn >> 20 & 31 {
        0 => base.wrapping_add(imm12(insn)),
        4 => imm16,
        10 => base.wrapping_sub(imm12(insn)),
        12 => cpu.reg(rd) & 0xffff | imm16 << 16,
        op @ (16 | 18 | 24 | 26) => {
            if rd == 15 { return Err(Trap::Undefined) }
            let unsigned = op & 8 != 0;
            // SSAT encodes its width minus one.
            let limits = |bits: u32| if unsigned { (0, (1i64 << bits) - 1) } else { (-(1i64 << bits), (1i64 << bits) - 1) };
            if op & 2 != 0 && lsb == 0 {
                let (min, max) = limits(low5 & 15);
                let lo = arm::saturate(cpu, source as i16 as i64, min, max) & 0xffff;
                let hi = arm::saturate(cpu, (source as i32 >> 16) as i64, min, max);
                hi << 16 | lo
            } else {
                let (min, max) = limits(low5);
                let (shifted, _) = arm::shift_by_immediate(source, op & 2, lsb, false);
                arm::saturate(cpu, shifted as i32 as i64, min, max)
            }
        }
        op @ (20 | 28) => {
            if lsb + low5 > 31 { return Err(Trap::Undefined) }
            let left = source << (31 - lsb - low5);
            if op == 20 { (left as i32 >> (31 - low5)) as u32 } else { left >> (31 - low5) }
        }
        22 => {
            if low5 < lsb { return Err(Trap::Undefined) }
            let mask = (u32::MAX >> (31 - (low5 - lsb))) << lsb;
            let bits = if rn == 15 { 0 } else { source << lsb };
            cpu.reg(rd) & !mask | bits & mask
        }
        _ => return Err(Trap::Undefined),
    };
    set(cpu, rd, value)
}

fn data_register(cpu: &mut CpuState, insn: u32) -> Done {
    let (rn, rd) = (field(insn, 16), field(insn, 8));
    let (a, b) = (cpu.reg(rn), cpu.reg(field(insn, 0)));
    let (op1, op2) = (insn >> 20 & 15, insn >> 4 & 15);
    if insn >> 12 & 15 != 15 || rd == 15 { return Err(Trap::Undefined) }
    if op1 < 8 {
        if op2 == 0 {
            let (value, c) = arm::shift_by_register(a, op1 >> 1, b & 0xff, carry(cpu));
            let out = logical(cpu, value, c);
            if op1 & 1 != 0 { set_flags(cpu, out.nzcv) }
            return set(cpu, rd, value);
        }
        if op2 & 12 != 8 { return Err(Trap::Undefined) }
        let a = if rn == 15 { 0 } else { a };
        let v = b.rotate_right(8 * (op2 & 3));
        let pair = |lo: u32, hi: u32| {
            a.wrapping_add(lo) & 0xffff | (a >> 16).wrapping_add(hi) << 16
        };
        let value = match op1 {
            0 => a.wrapping_add(sext(v, 16)),
            1 => a.wrapping_add(v & 0xffff),
            2 => pair(sext(v, 8), sext(v >> 16, 8)),
            3 => pair(v & 0xff, v >> 16 & 0xff),
            4 => a.wrapping_add(sext(v, 8)),
            5 => a.wrapping_add(v & 0xff),
            _ => return Err(Trap::Undefined),
        };
        return set(cpu, rd, value);
    }
    if op2 < 8 {
        // Same operations as A32, which numbers them differently.
        let op1_a32 = (op2 & 3) + 1 + (op2 & 4);
        let op2_a32 = match op1 & 7 { 1 => 0, 2 => 1, 6 => 2, 5 => 3, 0 => 4, 4 => 7, _ => return Err(Trap::Undefined) };
        if op2 & 3 == 3 { return Err(Trap::Undefined) }
        let value = arm::parallel(cpu, op1_a32, op2_a32, a, b).ok_or(Trap::Undefined)?;
        return set(cpu, rd, value);
    }
    let (n, m) = (a as i32 as i64, b as i32 as i64);
    let value = match (op1, op2) {
        (8, 8) => sat32(cpu, m + n),
        (8, 9) => { let d = sat32(cpu, 2 * n) as i32 as i64; sat32(cpu, m + d) }
        (8, 10) => sat32(cpu, m - n),
        (8, 11) => { let d = sat32(cpu, 2 * n) as i32 as i64; sat32(cpu, m - d) }
        (9, 8) => b.swap_bytes(),
        (9, 9) => rev16(b),
        (9, 10) => b.reverse_bits(),
        (9, 11) => sext(b.swap_bytes() >> 16, 16),
        (10, 8) => {
            // One GE bit selects each byte.
            let ge = cpu.cpsr >> 16;
            let mask = (0..4).fold(0, |m, i| if ge >> i & 1 != 0 { m | 0xff << (8 * i) } else { m });
            a & mask | b & !mask
        }
        (11, 8) => b.leading_zeros(),
        _ => return Err(Trap::Undefined),
    };
    set(cpu, rd, value)
}

// ---- Multiply and divide ----

fn half(value: u32, top: bool) -> i64 { if top { (value as i32 >> 16) as i64 } else { value as i16 as i64 } }

fn multiply(cpu: &mut CpuState, insn: u32) -> Done {
    let (ra, rd) = (field(insn, 12), field(insn, 8));
    let (a, b) = (cpu.reg(field(insn, 16)), cpu.reg(field(insn, 0)));
    let (op1, op2) = (insn >> 20 & 7, insn >> 4 & 15);
    if rd == 15 || op2 > 3 { return Err(Trap::Undefined) }
    let acc = if ra == 15 { 0 } else { cpu.r[ra] };
    let (n_top, m_top) = (op2 & 2 != 0, op2 & 1 != 0);
    let (sa, sb, sacc) = (a as i32 as i64, b as i32 as i64, acc as i32 as i64);
    let sum = match (op1, op2) {
        (0, 0) => return set(cpu, rd, a.wrapping_mul(b).wrapping_add(acc)),
        (0, 1) if ra != 15 => return set(cpu, rd, acc.wrapping_sub(a.wrapping_mul(b))),
        (1, _) => half(a, n_top) * half(b, m_top) + sacc,
        (2 | 4, 0 | 1) => {
            let hi = half(a, true) * half(b, !m_top);
            half(a, false) * half(b, m_top) + if op1 == 2 { hi } else { -hi } + sacc
        }
        (3, 0 | 1) => (sa * half(b, m_top) >> 16) + sacc,
        // The accumulator occupies the top word, so the 64-bit sum may wrap.
        (5, 0 | 1) => return set(cpu, rd, top_word((sacc << 32).wrapping_add(sa * sb), m_top)),
        (6, 0 | 1) if ra != 15 => return set(cpu, rd, top_word((sacc << 32).wrapping_sub(sa * sb), m_top)),
        (7, 0) => {
            let (x, y) = (a.to_le_bytes(), b.to_le_bytes());
            let sad = (0..4).fold(0, |s, i| s + x[i].abs_diff(y[i]) as u32);
            return set(cpu, rd, acc.wrapping_add(sad));
        }
        _ => return Err(Trap::Undefined),
    };
    cpu.r[rd] = arm::accumulate(cpu, sum);
    Ok(())
}
fn top_word(value: i64, round: bool) -> u32 {
    (if round { value.wrapping_add(0x8000_0000) } else { value } >> 32) as u32
}

fn long_multiply(cpu: &mut CpuState, insn: u32) -> Done {
    let (lo, hi) = (field(insn, 12), field(insn, 8));
    let (a, b) = (cpu.reg(field(insn, 16)), cpu.reg(field(insn, 0)));
    let (op1, op2) = (insn >> 20 & 7, insn >> 4 & 15);
    // Division by zero yields zero; the A profile has no trap for it.
    match (op1, op2) {
        (1, 15) => return set(cpu, hi, if b == 0 { 0 } else { (a as i32).wrapping_div(b as i32) as u32 }),
        (3, 15) => return set(cpu, hi, a.checked_div(b).unwrap_or(0)),
        _ => {}
    }
    if lo == 15 || hi == 15 { return Err(Trap::Undefined) }
    let signed = (a as i32 as i64).wrapping_mul(b as i32 as i64) as u64;
    let unsigned = a as u64 * b as u64;
    let acc = cpu.r[lo] as u64 | (cpu.r[hi] as u64) << 32;
    let value = match (op1, op2) {
        (0, 0) => signed,
        (2, 0) => unsigned,
        (4, 0) => acc.wrapping_add(signed),
        (4, 8..=11) => acc.wrapping_add((half(a, op2 & 2 != 0) * half(b, op2 & 1 != 0)) as u64),
        (4 | 5, 12 | 13) => {
            let cross = op2 & 1 != 0;
            let (x, y) = (half(a, false) * half(b, cross), half(a, true) * half(b, !cross));
            acc.wrapping_add(if op1 == 4 { x + y } else { x - y } as u64)
        }
        (6, 0) => acc.wrapping_add(unsigned),
        (6, 6) => unsigned + cpu.r[lo] as u64 + cpu.r[hi] as u64,
        _ => return Err(Trap::Undefined),
    };
    (cpu.r[lo], cpu.r[hi]) = (value as u32, (value >> 32) as u32);
    Ok(())
}

// ---- Branches and system instructions ----

fn branch_or_system(cpu: &mut CpuState, insn: u32) -> Done {
    let s = insn >> 26 & 1;
    let (j1, j2) = (insn >> 13 & 1, insn >> 11 & 1);
    let imm11 = insn & 0x7ff;
    if insn & 0x5000 == 0 {
        let cond = insn >> 22 & 15;
        if cond >= 14 { return system(cpu, insn) }
        if cpu.condition(cond) {
            let imm = s << 19 | j2 << 18 | j1 << 17 | (insn >> 16 & 0x3f) << 11 | imm11;
            branch(cpu, cpu.reg(15).wrapping_add(sext(imm, 20) << 1));
        }
        return Ok(());
    }
    let (i1, i2) = (!(j1 ^ s) & 1, !(j2 ^ s) & 1);
    let offset = sext(s << 23 | i1 << 22 | i2 << 21 | (insn >> 16 & 0x3ff) << 11 | imm11, 24) << 1;
    let link = cpu.r[15].wrapping_add(4) | 1;
    match insn >> 12 & 5 {
        1 => branch(cpu, cpu.reg(15).wrapping_add(offset)),
        5 => { branch(cpu, cpu.reg(15).wrapping_add(offset)); cpu.r[14] = link }
        _ => {
            if insn & 1 != 0 { return Err(Trap::Undefined) }
            cpu.branch_exchange(aligned_pc(cpu).wrapping_add(offset) & !3);
            cpu.r[14] = link;
        }
    }
    Ok(())
}

fn system(cpu: &mut CpuState, insn: u32) -> Done {
    let (rn, rd) = (field(insn, 16), field(insn, 8));
    let spsr = insn & 1 << 20 != 0;
    if insn & 0x7000 != 0 { return Err(Trap::Undefined) }
    match insn >> 20 & 0x7f {
        // Bit 5 selects the banked-register forms of the virtualization extensions.
        0x38 | 0x39 if insn & 0x20 == 0 => {
            let (value, fields) = (cpu.reg(rn), insn >> 8 & 15);
            if rn == 15 { return Err(Trap::Undefined) }
            if spsr { return arm::write_spsr(cpu, value, fields) }
            arm::write_cpsr(cpu, value, fields);
        }
        0x3a => {
            let (imod, change_mode) = (insn >> 9 & 3, insn & 0x100 != 0);
            if imod == 0 && !change_mode { return hint(insn & 0xff) }
            if imod == 1 { return Err(Trap::Undefined) }
            if !cpu.privileged() { return Ok(()) }
            let mask = (insn >> 5 & 7) << 6;
            let mut value = match imod { 2 => cpu.cpsr & !mask, 3 => cpu.cpsr | mask, _ => cpu.cpsr };
            if change_mode { value = value & !31 | insn & 31 }
            arm::set_cpsr(cpu, value);
        }
        0x3b => match insn >> 4 & 15 {
            2 => cpu.excl_valid = 0,
            4..=6 => fence(SeqCst),
            _ => return Err(Trap::Undefined),
        },
        // Without Jazelle, BXJ is BX.
        0x3c => cpu.branch_exchange(cpu.reg(rn)),
        0x3d => {
            let psr = *arm::spsr(cpu).ok_or(Trap::Undefined)?;
            arm::exception_return(cpu, cpu.r[14].wrapping_sub(insn & 0xff), psr);
        }
        0x3e | 0x3f if insn & 0x20 == 0 => {
            let value = if spsr { *arm::spsr(cpu).ok_or(Trap::Undefined)? } else { cpu.cpsr & MRS_MASK };
            return set(cpu, rd, value);
        }
        0x7e => return Err(Trap::Hypercall((insn >> 16 & 15) << 12 | insn & 0xfff)),
        _ => return Err(Trap::Undefined),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::Fault;

    const BASE: u32 = 0x1000;
    /// Flat little-endian memory at `BASE`; everything else faults.
    struct Flat(Vec<u8>);
    impl Flat {
        fn new() -> Self { Self(vec![0; 0x400]) }
        fn range(&self, va: u32, bytes: u32, access: Access) -> Result<std::ops::Range<usize>, Trap> {
            let at = va.wrapping_sub(BASE) as usize;
            if at + bytes as usize <= self.0.len() { return Ok(at..at + bytes as usize) }
            Err(Trap::Fault(Fault { access, fsr: 5, far: va }))
        }
        fn get(&self, va: u32, bytes: u32) -> Result<u64, Trap> {
            let mut out = [0; 8];
            out[..bytes as usize].copy_from_slice(&self.0[self.range(va, bytes, Access::Read)?]);
            Ok(u64::from_le_bytes(out))
        }
        fn put(&mut self, va: u32, bytes: u32, v: u64) -> Done {
            let range = self.range(va, bytes, Access::Write)?;
            self.0[range].copy_from_slice(&v.to_le_bytes()[..bytes as usize]);
            Ok(())
        }
        fn word(&self, va: u32) -> u32 { self.get(va, 4).unwrap() as u32 }
    }
    impl Memory for Flat {
        fn read(&mut self, _: &CpuState, va: u32, size: Size, _: bool) -> Result<u32, Trap> { Ok(self.get(va, size as u32)? as u32) }
        fn write(&mut self, _: &CpuState, va: u32, size: Size, v: u32, _: bool) -> Done { self.put(va, size as u32, v.into()) }
        fn read64(&mut self, _: &CpuState, va: u32) -> Result<u64, Trap> { self.get(va, 8) }
        fn write64(&mut self, _: &CpuState, va: u32, v: u64) -> Done { self.put(va, 8, v) }
        fn compare_exchange(&mut self, _: &CpuState, va: u32, bytes: u32, old: u64, new: u64) -> Result<bool, Trap> {
            if self.get(va, bytes)? != old { return Ok(false) }
            self.put(va, bytes, new)?;
            Ok(true)
        }
    }

    fn cpu(regs: &[u32]) -> CpuState {
        let mut cpu = CpuState::new(0);
        cpu.cpsr |= CPSR_T;
        cpu.r[..regs.len()].copy_from_slice(regs);
        cpu.next_pc = 0x8000;
        cpu
    }
    /// Runs `insn` at `next_pc`; values above 0xffff are 32-bit instructions.
    fn run(cpu: &mut CpuState, mem: &mut Flat, insn: u32) -> Done {
        let wide = insn > 0xffff;
        assert_eq!(is_wide(if wide { insn >> 16 } else { insn } as u16), wide);
        cpu.r[15] = cpu.next_pc;
        cpu.next_pc = cpu.next_pc.wrapping_add(if wide { 4 } else { 2 });
        step(cpu, mem, insn, wide)
    }
    fn one(regs: &[u32], insn: u32) -> CpuState {
        let mut cpu = cpu(regs);
        run(&mut cpu, &mut Flat::new(), insn).unwrap();
        cpu
    }

    #[test]
    fn it_blocks_of_every_length() {
        // Mask nibble for an EQ block and the condition of each slot.
        let blocks = [
            (0x8, "T"), (0x4, "TT"), (0xc, "TE"), (0x2, "TTT"), (0x6, "TTE"), (0xa, "TET"), (0xe, "TEE"),
            (0x1, "TTTT"), (0x3, "TTTE"), (0x5, "TTET"), (0x7, "TTEE"),
            (0x9, "TETT"), (0xb, "TETE"), (0xd, "TEET"), (0xf, "TEEE"),
        ];
        for (mask, slots) in blocks {
            for z in [false, true] {
                let mut cpu = cpu(&[0; 5]);
                if z { cpu.cpsr |= Z }
                let before = cpu.cpsr;
                let mem = &mut Flat::new();
                run(&mut cpu, mem, 0xbf00 | mask).unwrap();
                // MOVS rN, #1 sets flags only after the block.
                for (n, slot) in slots.bytes().enumerate() {
                    run(&mut cpu, mem, 0x2001 | (n as u32) << 8).unwrap();
                    assert_eq!(cpu.r[n], ((slot == b'T') == z) as u32, "{slots} z={z} slot {n}");
                    assert_eq!(cpu.cpsr & !IT_MASK, before);
                }
                assert_eq!(cpu.cpsr, before);
                run(&mut cpu, mem, 0x2401).unwrap();
                assert_eq!((cpu.r[4], cpu.cpsr & NZCV), (1, 0));
            }
        }
    }
    #[test]
    fn it_flag_rules() {
        let mem = &mut Flat::new();
        // ITTE EQ; CMP r0,#1 clears Z, so the second slot is skipped and the third runs.
        let mut c = cpu(&[0, 0, 0, 0]);
        c.cpsr |= Z;
        for insn in [0xbf06, 0x2801, 0x2101, 0x2201] { run(&mut c, mem, insn).unwrap() }
        assert_eq!((c.r[1], c.r[2], c.cpsr & NZCV), (0, 1, N));
        assert_eq!(c.cpsr & IT_MASK, 0);
        // A 32-bit S form does set flags inside a block.
        let mut c = cpu(&[0]);
        for insn in [0xbf18, 0xf05f_00ff] { run(&mut c, mem, insn).unwrap() }
        assert_eq!(c.cpsr & NZCV, 0);
        let mut c = cpu(&[1]);
        for insn in [0xbf18, 0xf05f_0000] { run(&mut c, mem, insn).unwrap() }
        assert_eq!(c.cpsr & NZCV, Z);
    }
    #[test]
    fn exceptions_see_the_unadvanced_it_state() {
        // Bases: r0 faults on its second word, r1 and SP fault at once.
        let regs = [BASE + 0x3fc, 0x40, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0x40, 14];
        for insn in [
            0x680a, 0x600a, 0xb40c, 0xbc0c, 0xc80c, 0xc00c, 0xe8b0_000c, 0xe8f0_2302, 0xe8e0_2302, 0xe921_000c,
            0xf851_3f04, 0xf841_3f04, 0xe840_2300, 0xe8b1_c000, 0xde01, 0xbe01, 0xdf80, 0xf7e4_8e42, 0xbf30,
        ] {
            let mut c = cpu(&regs);
            let mem = &mut Flat::new();
            c.next_pc = 0x8002;
            if insn == 0xe840_2300 { (c.excl_valid, c.excl_va, c.excl_bytes) = (1, c.r[0] + 4, 4); c.r[0] += 4 }
            run(&mut c, mem, 0xbf1c).unwrap();
            let before = c.clone();
            assert!(run(&mut c, mem, insn).is_err(), "{insn:#x}");
            assert_ne!(c.cpsr & IT_MASK, 0);
            assert_eq!(c.cpsr, before.cpsr, "{insn:#x}");
            assert_eq!(c.r[..15], before.r[..15], "{insn:#x}");
        }
        // BKPT ignores a failed condition; everything else becomes a NOP.
        let mut c = cpu(&[]);
        let mem = &mut Flat::new();
        run(&mut c, mem, 0xbf04).unwrap();
        assert_eq!(run(&mut c, mem, 0xbe01), Err(Trap::Breakpoint));
        assert_eq!(run(&mut c, mem, 0xdf80), Ok(()));
        assert_ne!(c.cpsr & IT_MASK, 0);
        assert_eq!(run(&mut c, mem, 0xde01), Ok(()));
        assert_eq!(c.cpsr & IT_MASK, 0);
        assert_eq!(run(&mut c, mem, 0xdf80), Err(Trap::Svc(0x80)));
        assert_eq!(run(&mut c, mem, 0xf7e4_8e42), Err(Trap::Hypercall(0x4e42)));
    }
    #[test]
    fn exception_return_replaces_it_state() {
        let mut c = cpu(&[]);
        let mem = &mut Flat::new();
        // Return into the middle of a user-mode ITTE NE block.
        c.spsr[Bank::Svc as usize] = 0x10 | CPSR_T | it_bits(0x16);
        c.r[14] = 0x4006;
        run(&mut c, mem, 0xbf18).unwrap();
        run(&mut c, mem, 0xf3de_8f04).unwrap();
        assert_eq!((c.cpsr, c.next_pc), (0x10 | CPSR_T | it_bits(0x16), 0x4002));
    }
    #[test]
    fn branch_ranges() {
        let pc = 0x8004u32;
        for (insn, offset, link) in [
            (0xd07f, 254, false), (0xd080, -256, false), (0xe3ff, 2046, false), (0xe400, -2048, false),
            (0xf03f_afff, 1048574, false), (0xf400_8000, -1048576, false),
            (0xf3ff_97ff, 16777214, false), (0xf400_9000, -16777216, false),
            (0xf3ff_d7ff, 16777214, true), (0xf400_d000, -16777216, true),
            (0xf3ff_c7fe, 16777212, true), (0xf400_c000, -16777216, true),
        ] {
            let mut c = cpu(&[]);
            c.cpsr |= Z;
            run(&mut c, &mut Flat::new(), insn).unwrap();
            assert_eq!(c.next_pc, pc.wrapping_add_signed(offset), "{insn:#x}");
            assert_eq!(c.r[14], if link { 0x8005 } else { 0 });
            assert_eq!(c.thumb(), insn >> 12 & 0xf != 0xc || insn < 0x1_0000);
        }
        // BLX aligns the PC first.
        let mut c = cpu(&[]);
        c.next_pc = 0x8002;
        run(&mut c, &mut Flat::new(), 0xf000_e804).unwrap();
        assert_eq!((c.next_pc, c.r[14], c.thumb()), (0x800c, 0x8007, false));
        assert_eq!(one(&[], 0xd07f).next_pc, 0x8002);
        assert_eq!(one(&[], 0xf03f_afff).next_pc, 0x8004);
    }
    #[test]
    fn compare_and_table_branches() {
        assert_eq!(one(&[0, 0], 0xb3f9).next_pc, 0x8004 + 126);
        assert_eq!(one(&[0, 1], 0xb3f9).next_pc, 0x8002);
        assert_eq!(one(&[0, 0, 1], 0xb912).next_pc, 0x8008);
        assert_eq!(one(&[0, 0, 0], 0xb912).next_pc, 0x8002);
        let mem = &mut Flat::new();
        mem.put(BASE + 3, 1, 0xff).unwrap();
        mem.put(BASE + 6, 2, 0xffff).unwrap();
        let mut c = cpu(&[BASE, 3]);
        run(&mut c, mem, 0xe8d0_f001).unwrap();
        assert_eq!(c.next_pc, 0x8004 + 0x1fe);
        c.next_pc = 0x8000;
        run(&mut c, mem, 0xe8d0_f011).unwrap();
        assert_eq!(c.next_pc, 0x8004 + 0x1fffe);
        // The table follows a halfword-aligned TBB [pc, r1].
        mem.put(BASE + 0x16 + 3, 1, 5).unwrap();
        c.next_pc = BASE + 0x12;
        run(&mut c, mem, 0xe8df_f001).unwrap();
        assert_eq!(c.next_pc, BASE + 0x16 + 10);
        assert_eq!(one(&[0, 6], 0x448f).next_pc, 0x800a);
        let c = one(&[0, 0, 0, 0x9001], 0x4798);
        assert_eq!((c.next_pc, c.r[14], c.thumb()), (0x9000, 0x8003, true));
    }
    #[test]
    fn dual_transfers() {
        let base = BASE + 0x20;
        for (insn, va, end, load) in [
            (0xe970_2302, base - 8, base - 8, true), (0xe8f0_2302, base, base + 8, true),
            (0xe9d0_2302, base + 8, base, true), (0xe9e0_2302, base + 8, base + 8, false),
            (0xe860_2302, base, base - 8, false),
        ] {
            let mem = &mut Flat::new();
            let mut c = cpu(&[base, 0, 0x1111, 0x2222]);
            if load { mem.put(va, 8, 0x2222_0000_1111).unwrap(); (c.r[2], c.r[3]) = (0, 0) }
            run(&mut c, mem, insn).unwrap();
            assert_eq!((c.r[0], c.r[2], c.r[3]), (end, 0x1111, 0x2222), "{insn:#x}");
            assert_eq!(mem.get(va, 8), Ok(0x2222_0000_1111));
        }
        // Word alignment is mandatory, eight-byte alignment is not.
        let mut c = cpu(&[BASE + 4]);
        assert_eq!(run(&mut c, &mut Flat::new(), 0xe9d0_2302), Ok(()));
        for (insn, access, fsr) in [(0xe8f0_2302, Access::Read, 1), (0xe860_2302, Access::Write, 0x801)] {
            let mut c = cpu(&[BASE + 2]);
            let fault = Trap::Fault(Fault { access, fsr, far: BASE + 2 });
            assert_eq!(run(&mut c, &mut Flat::new(), insn), Err(fault));
            assert_eq!(c.r[0], BASE + 2);
        }
    }
    #[test]
    fn pc_relative_loads_align_the_pc() {
        let mem = &mut Flat::new();
        for (i, b) in mem.0.iter_mut().enumerate() { *b = (i as u32 * 7 >> 2) as u8 ^ i as u8 }
        for pc in [BASE + 0x40, BASE + 0x42] {
            let base = BASE + 0x44;
            let mut load = |insn| { let mut c = cpu(&[]); c.next_pc = pc; run(&mut c, mem, insn).unwrap(); c };
            let ldr = load(0x4a02).r[2];
            let ldr_w = load(0xf8df_2009).r[2];
            let back = load(0xf85f_2004).r[2];
            let half = load(0xf9bf_2008).r[2];
            let (dual, dual_back) = (load(0xe9df_2304), load(0xe95f_2304));
            assert_eq!(load(0xa202).r[2], base + 8);
            assert_eq!(load(0xf2af_0204).r[2], base - 4);
            let target = load(0xf8df_f008);
            assert_eq!(ldr, mem.word(base + 8));
            assert_eq!(ldr_w, mem.word(base + 9));
            assert_eq!(back, mem.word(base - 4));
            assert_eq!(half, mem.word(base + 8) as i16 as u32);
            assert_eq!((dual.r[2], dual.r[3]), (mem.word(base + 16), mem.word(base + 20)));
            assert_eq!((dual_back.r[2], dual_back.r[3]), (mem.word(base - 16), mem.word(base - 12)));
            assert_eq!(target.thumb(), mem.word(base + 8) & 1 != 0);
        }
    }
    #[test]
    fn modified_immediates_and_carry() {
        // Rotated constants set C from bit 31; the replicated ones leave it.
        for (insn, value, carry) in [
            (0xf05f_4000, 0x8000_0000, Some(true)), (0xf05f_40ff, 0x7f80_0000, Some(false)),
            (0xf45f_70ff, 0x1fe, Some(false)), (0xf05f_00ff, 0xff, None), (0xf05f_10ab, 0x00ab_00ab, None),
            (0xf05f_20ab, 0xab00_ab00, None), (0xf05f_30ab, 0xabab_abab, None),
        ] {
            for c_in in [0, C] {
                let mut c = cpu(&[]);
                c.cpsr |= c_in | V;
                run(&mut c, &mut Flat::new(), insn).unwrap();
                assert_eq!(c.r[0], value);
                assert_eq!(c.cpsr & C != 0, carry.unwrap_or(c_in != 0), "{insn:#x}");
                assert_eq!(c.cpsr & (N | Z | V), value & N | V);
            }
        }
        let c = one(&[7, 0x8000_00ff], 0xf011_4000);
        assert_eq!((c.r[0], c.cpsr & NZCV), (0x8000_0000, N | C));
        assert_eq!(one(&[7, 0x8000_00ff], 0xf031_407f).r[0], 0xff);
        let c = one(&[7, 0xff], 0xf091_0fff);
        assert_eq!((c.r[0], c.cpsr & NZCV), (7, Z));
    }
    #[test]
    fn exclusives() {
        let mem = &mut Flat::new();
        mem.put(BASE + 4, 4, 0x1234).unwrap();
        let mut c = cpu(&[BASE, 0, 0, 9]);
        run(&mut c, mem, 0xe850_2f01).unwrap();
        c.r[2] += 1;
        run(&mut c, mem, 0xe840_2301).unwrap();
        assert_eq!((c.r[3], mem.word(BASE + 4)), (0, 0x1235));
        // The monitor is gone, and another CPU's write is noticed.
        run(&mut c, mem, 0xe840_2301).unwrap();
        assert_eq!(c.r[3], 1);
        run(&mut c, mem, 0xe850_2f01).unwrap();
        mem.put(BASE + 4, 4, 7).unwrap();
        run(&mut c, mem, 0xe840_2301).unwrap();
        assert_eq!((c.r[3], mem.word(BASE + 4)), (1, 7));
        run(&mut c, mem, 0xe850_2f01).unwrap();
        run(&mut c, mem, 0xf3bf_8f2f).unwrap();
        run(&mut c, mem, 0xe840_2301).unwrap();
        assert_eq!(c.r[3], 1);
        run(&mut c, mem, 0xe8d0_237f).unwrap();
        assert_eq!((c.r[2], c.r[3]), (0, 7));
        (c.r[2], c.r[3]) = (0xaa, 0xbb);
        run(&mut c, mem, 0xe8c0_2374).unwrap();
        assert_eq!((c.r[4], mem.get(BASE, 8)), (0, Ok(0xbb_0000_00aa)));
        c.r[0] = BASE + 4;
        assert!(matches!(run(&mut c, mem, 0xe8d0_237f), Err(Trap::Fault(f)) if f.fsr == 1));
        c.r[2] = 0x1ff;
        run(&mut c, mem, 0xe8d0_2f4f).unwrap();
        assert_eq!(c.r[2], 0xbb);
        c.r[2] = 0x1ff;
        run(&mut c, mem, 0xe8c0_2f44).unwrap();
        assert_eq!((c.r[4], mem.word(BASE + 4)), (0, 0xff));
    }
    #[test]
    fn arithmetic() {
        let min = 0x8000_0000u32;
        for (insn, regs, value) in [
            (0xfb91_f0f2, [0, min, u32::MAX, 0], min),
            (0xfb91_f0f2, [0, -7i32 as u32, 2, 0], -3i32 as u32),
            (0xfb91_f0f2, [0, 5, 0, 0], 0),
            (0xfbb1_f0f2, [0, min, 3, 0], 0x2aaa_aaaa),
            (0xf361_100b, [0xffff_ffff, 0x5a, 0, 0], 0xffff_f5af),
            (0xf36f_701f, [0xffff_ffff, 0, 0, 0], 0x0fff_ffff),
            (0xf341_7003, [0, 0x9000_0000, 0, 0], 0xffff_fff9),
            (0xf3c1_001f, [0, 0x9000_0001, 0, 0], 0x9000_0001),
            (0xfb11_3002, [0, 0xffff, 3, 10], 7),
            (0xfb51_f012, [0, 0x4000_0000, 2, 0], 1),
            (0xfa82_f091, [0, 1, 0x3fff_ffff, 0], 0x7fff_ffff),
            (0xfab1_f081, [0, 0, 0, 0], 32),
            (0xfa91_f0a1, [0, 1, 0, 0], min),
            (0xfa91_f0b1, [0, 0x1280, 0, 0], 0xffff_8012),
            (0xeac1_0022, [0, 0x1234_5678, min, 0], 0x1234_ffff),
            (0xfa31_f092, [0, 0x0001_ffff, 0xff00_0200, 0], 0x0100_0001),
            (0xfb71_3002, [0, 0x00ff_1020, 0xff00_2010, 1], 0x21f),
            (0xfb01_3002, [0, 7, 6, 5], 47),
            (0xfb01_3012, [0, 7, 6, 5], -37i32 as u32),
            (0xfad1_f052, [0, 5 << 16 | 1, 3 << 16 | 2, 0], 2 << 16),
            (0xfaa1_f062, [0, 8 << 16 | 4, 2 << 16 | 6, 0], 7 << 16 | 1),
        ] {
            let c = one(&regs, insn);
            assert_eq!(c.r[0], value, "{insn:#x}");
            assert_eq!(c.cpsr & (1 << 27), 0, "{insn:#x}");
        }
        // Saturation sticks in Q.
        for (insn, regs, value) in [
            (0xf321_1007, [0, 0x7fff_ffff, 0], 0x7f), (0xf321_1007, [0, min, 0], 0xffff_ff80),
            (0xf3a1_0005, [0, 0x7fff_8000, 0], 0x001f_0000), (0xfa82_f091, [0, 0, 0x4000_0000], 0x7fff_ffff),
        ] {
            let c = one(&regs, insn);
            assert_eq!((c.r[0], c.cpsr >> 27 & 1), (value, 1), "{insn:#x}");
        }
        let c = one(&[u32::MAX, u32::MAX, u32::MAX, u32::MAX], 0xfbe2_0163);
        assert_eq!((c.r[0], c.r[1]), (u32::MAX, u32::MAX));
        // SADD8 sets GE for the lanes that are not negative; SEL uses it.
        let mut c = cpu(&[0, 0x01ff_00fe, 0x0000_0101]);
        let mem = &mut Flat::new();
        run(&mut c, mem, 0xfa81_f002).unwrap();
        assert_eq!((c.r[0], c.cpsr >> 16 & 15), (0x01ff_01ff, 0b1010));
        run(&mut c, mem, 0xfaa1_f082).unwrap();
        assert_eq!(c.r[0], 0x0100_0001);
        // RRXS and a register shift by more than 32.
        let mut c = cpu(&[0, 1]);
        c.cpsr |= C;
        run(&mut c, mem, 0xea5f_0031).unwrap();
        assert_eq!((c.r[0], c.cpsr & NZCV), (min, N | C));
        assert_eq!(one(&[5, 1, 33], 0xfa11_f002).r[0], 0);
    }
    #[test]
    fn multiple_transfers() {
        let mem = &mut Flat::new();
        let mut c = cpu(&[0, 0, 0x22, 0x33]);
        c.r[13] = BASE + 0x10;
        run(&mut c, mem, 0xb40c).unwrap();
        assert_eq!((c.r[13], mem.word(BASE + 8), mem.word(BASE + 12)), (BASE + 8, 0x22, 0x33));
        mem.put(BASE + 12, 4, 0x9000).unwrap();
        run(&mut c, mem, 0xbd04).unwrap();
        assert_eq!((c.r[2], c.r[13], c.next_pc, c.thumb()), (0x22, BASE + 0x10, 0x9000, false));
        // A base in the list keeps the loaded value.
        let mut c = cpu(&[0, 0, BASE + 8]);
        run(&mut c, mem, 0xca0c).unwrap();
        assert_eq!((c.r[2], c.r[3]), (0x22, 0x9000));
        let mut c = cpu(&[BASE + 2]);
        assert!(matches!(run(&mut c, mem, 0xc80c), Err(Trap::Fault(f)) if f.fsr == 1 && f.far == BASE + 2));
    }
    #[test]
    fn coprocessor_encodings_reach_their_units() {
        let mem = &mut Flat::new();
        mem.put(BASE + 0x4c, 8, 0x1234_5678_9abc_def0).unwrap();
        let mut c = cpu(&[BASE + 0x50]);
        assert_eq!(run(&mut c, mem, 0xef22_0844), Err(Trap::Undefined));
        (c.cp15.cpacr, c.fpexc) = (0xf << 20, 1 << 30);
        (c.d[2], c.d[4]) = (7 << 32 | 9, 2 << 32 | 3);
        // VADD.I32 and VSUB.I32 q0, q1, q2 differ only in the U bit, which T32 moves.
        run(&mut c, mem, 0xef22_0844).unwrap();
        assert_eq!(c.d[0], 9 << 32 | 12);
        run(&mut c, mem, 0xff22_0844).unwrap();
        assert_eq!(c.d[0], 5 << 32 | 6);
        // VLDR d0, [pc, #8] at a halfword-aligned address, then VLD1.32 {d0}, [r0]!.
        c.next_pc = BASE + 0x42;
        run(&mut c, mem, 0xed9f_0b02).unwrap();
        assert_eq!(c.d[0], 0x1234_5678_9abc_def0);
        run(&mut c, mem, 0xf920_078d).unwrap();
        assert_eq!((c.d[0], c.r[0]), (0x1234_5678, BASE + 0x58));
        run(&mut c, mem, 0xee10_0f10).unwrap();
        assert_eq!(c.r[0], 0x610f_0000);
        assert_eq!(run(&mut c, mem, 0xfe10_0f10), Err(Trap::Undefined));
    }
    #[test]
    fn system_registers() {
        let mem = &mut Flat::new();
        let mut c = cpu(&[0xf800_0010]);
        c.cpsr &= !(CPSR_I | CPSR_F);
        run(&mut c, mem, 0xb673).unwrap();
        assert_eq!(c.cpsr & (CPSR_A | CPSR_I | CPSR_F), CPSR_A | CPSR_I | CPSR_F);
        c.r[13] = 0x1111;
        run(&mut c, mem, 0xf3af_8112).unwrap();
        assert_eq!((c.cpsr & 31, c.r[13], c.banked_sp[Bank::Svc as usize]), (0x12, 0, 0x1111));
        // MRS hides T; MSR CPSR_fs cannot change the mode.
        run(&mut c, mem, 0xf3ef_8100).unwrap();
        assert_eq!(c.r[1], c.cpsr & !CPSR_T);
        run(&mut c, mem, 0xf380_8c00).unwrap();
        assert_eq!((c.cpsr >> 27, c.cpsr & 31), (31, 0x12));
        // SRSDB onto the supervisor stack, then RFE back through it.
        c.banked_sp[Bank::Svc as usize] = BASE + 0x20;
        (c.r[14], c.spsr[Bank::Irq as usize]) = (0x9000, 0x10 | CPSR_T);
        run(&mut c, mem, 0xe82d_c013).unwrap();
        assert_eq!(c.banked_sp[Bank::Svc as usize], BASE + 0x18);
        assert_eq!((mem.word(BASE + 0x18), mem.word(BASE + 0x1c)), (0x9000, 0x10 | CPSR_T));
        c.r[0] = BASE + 0x18;
        run(&mut c, mem, 0xe9b0_c000).unwrap();
        assert_eq!((c.r[0], c.next_pc, c.cpsr), (BASE + 0x20, 0x9000, 0x10 | CPSR_T));
        // User mode: no SPSR, no return, and CPS does nothing.
        for insn in [0xf3de_8f04, 0xf3ff_8000, 0xe9b0_c000, 0xe82d_c013] {
            assert_eq!(run(&mut c, mem, insn), Err(Trap::Undefined));
        }
        run(&mut c, mem, 0xf3af_8112).unwrap();
        assert_eq!(c.cpsr & 31, 0x10);
    }
}
