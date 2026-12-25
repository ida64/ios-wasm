//! A32/T32 decoder and translator to the block IR.
//!
//! `translate` explores guest code from the entry address inside one 4 KiB page, across direct
//! branches in both directions, and lifts it into one [`Region`]. Instructions it does not know end
//! the block with an `Interpret` exit before any of their effects, as do UNPREDICTABLE encodings, so
//! the interpreter alone defines those.
//!
//! Condition flags are lazy: flag-setting instructions only record operands in variables, and
//! [`Kinds`] says statically how N/Z, C and V derive from them at each point. Conditions use the
//! operands directly; NZCV is packed only in exit stubs and where paths with different kinds meet.
use super::ir::{Bin, Bin::*, Un, Un::*, *};
use super::{BlockExit, BlockKey, simd};
use crate::cpu::state::{CPSR_A, CPSR_F, CPSR_I, CPSR_T, CpuState};
use std::mem::offset_of;

/// `BlockKey::flags` layout. Everything the generated code assumes about the CPU is in the key.
pub const KEY_THUMB: u32 = 1;
pub const KEY_PRIVILEGED: u32 = 1 << 1;
/// VFP and Advanced SIMD instructions do not trap.
pub const KEY_VFP: u32 = 1 << 2;
/// Big-endian data or strict alignment checking: everything is left to the interpreter.
pub const KEY_STRICT: u32 = 1 << 3;
/// The page can be written through the mapping the code runs from. Its literals are then ordinary data
/// that another core may change, so they are read from memory each time.
pub const KEY_WRITABLE: u32 = 1 << 4;
/// ITSTATE.
pub const KEY_IT_SHIFT: u32 = 8;
/// FPSCR AHP, DN, FZ, RMode, Stride and Len, at their FPSCR positions.
pub const KEY_FPSCR: u32 = 0x07f7_0000;

const PAGE: u32 = 0x1000;
const IT_BITS: u32 = 0x0600_fc00;
/// CPSR fields.
const NZCV: u32 = 0xf000_0000;
const GE: u32 = 0x000f_0000;
const CPSR_Q: u32 = 1 << 27;
const CPSR_E: u32 = 1 << 9;
const MODE: u32 = 0x1f;
const MAX_OPS: usize = 40_000;

/// `BlockKey::flags` for the block starting at the CPU's `next_pc`, without `KEY_WRITABLE`.
pub fn key_flags(cpu: &CpuState) -> u32 {
    let privileged = cpu.privileged();
    let access = |shift: u32| match cpu.cp15.cpacr >> shift & 3 { 3 => true, 1 => privileged, _ => false };
    let vfp = cpu.fpexc & 1 << 30 != 0 && cpu.cp15.cpacr >> 30 == 0 && access(20) && access(22);
    let strict = cpu.cpsr & 1 << 9 != 0 || cpu.cp15.sctlr & 2 != 0;
    let it = cpu.cpsr >> 25 & 3 | cpu.cpsr >> 8 & 0xfc;
    cpu.thumb() as u32 | (privileged as u32) << 1 | (vfp as u32) << 2 | (strict as u32) << 3
        | it << KEY_IT_SHIFT | cpu.fpscr & KEY_FPSCR
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Guest instructions explored per region, at most 200.
    pub max_insns: u16,
    /// Turn PC-relative loads from the code page into constants, unless `KEY_WRITABLE` is set. Requires
    /// that any write to the page discards its translations.
    pub fold_literals: bool,
}
impl Default for Config { fn default() -> Self { Self { max_insns: 64, fold_literals: true } } }

// ---------------------------------------------------------------------------------------------
// Decoded instructions

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Alu { And, Eor, Sub, Rsb, Add, Adc, Sbc, Rsc, Tst, Teq, Cmp, Cmn, Orr, Mov, Bic, Mvn, Orn }
use Alu::*;
const ARM_ALU: [Alu; 16] = [And, Eor, Sub, Rsb, Add, Adc, Sbc, Rsc, Tst, Teq, Cmp, Cmn, Orr, Mov, Bic, Mvn];
impl Alu { fn compare(self) -> bool { matches!(self, Tst | Teq | Cmp | Cmn) } }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sh { Lsl, Lsr, Asr, Ror, Rrx }

#[derive(Clone, Copy, Debug, PartialEq)]
enum Src {
    /// Value and shifter carry-out, if the immediate form produces one.
    Imm(u32, Option<bool>),
    Reg(u8),
    /// Amount 1..=31, or 32 for LSR and ASR.
    Shift(u8, Sh, u8),
    ShiftReg(u8, Sh, u8),
}
fn imm(v: u32) -> Src { Src::Imm(v, None) }
/// Immediate-shifted register with the architectural encoding of amount 0.
fn shift_imm(rm: u32, ty: u32, n: u32) -> Src {
    let rm = rm as u8;
    match (ty & 3, n) {
        (0, 0) => Src::Reg(rm),
        (0, n) => Src::Shift(rm, Sh::Lsl, n as u8),
        (1, n) => Src::Shift(rm, Sh::Lsr, if n == 0 { 32 } else { n as u8 }),
        (2, n) => Src::Shift(rm, Sh::Asr, if n == 0 { 32 } else { n as u8 }),
        (_, 0) => Src::Shift(rm, Sh::Rrx, 1),
        (_, n) => Src::Shift(rm, Sh::Ror, n as u8),
    }
}
const SHIFTS: [Sh; 4] = [Sh::Lsl, Sh::Lsr, Sh::Asr, Sh::Ror];

#[derive(Clone, Copy, Debug, PartialEq)]
enum I {
    Interpret,
    /// NOP, YIELD, SEV and preload hints.
    Nop,
    /// IT, with the ITSTATE of the next instruction.
    It(u8),
    Alu { op: Alu, s: bool, rd: u8, rn: u8, src: Src },
    Movt { rd: u8, imm: u16 },
    /// rd = ra +/- rn * rm; `ra` 15 means none.
    Mul { s: bool, sub: bool, rd: u8, rn: u8, rm: u8, ra: u8 },
    MulLong { s: bool, signed: bool, acc: bool, lo: u8, hi: u8, rn: u8, rm: u8 },
    Umaal { lo: u8, hi: u8, rn: u8, rm: u8 },
    /// 16x16; `x`/`y` select the top halves of rn/rm. `ra` 15 means none.
    MulHalf { rd: u8, rn: u8, rm: u8, ra: u8, x: bool, y: bool },
    /// 32x16 >> 16.
    MulWide { rd: u8, rn: u8, rm: u8, ra: u8, y: bool },
    MulLongHalf { lo: u8, hi: u8, rn: u8, rm: u8, x: bool, y: bool },
    /// Most significant word multiply; `ra` 15 means none.
    MulTop { rd: u8, rn: u8, rm: u8, ra: u8, sub: bool, round: bool },
    Div { signed: bool, rd: u8, rn: u8, rm: u8 },
    /// Extend `bits` of rm rotated right by `rot`; `rn` 15 means no addend.
    Ext { signed: bool, bits: u8, rd: u8, rn: u8, rm: u8, rot: u8 },
    /// `rn` 15 is BFC.
    Bfi { rd: u8, rn: u8, lsb: u8, width: u8 },
    Bfx { signed: bool, rd: u8, rn: u8, lsb: u8, width: u8 },
    Rev { rd: u8, rm: u8 },
    Rev16 { rd: u8, rm: u8 },
    Revsh { rd: u8, rm: u8 },
    Rbit { rd: u8, rm: u8 },
    Clz { rd: u8, rm: u8 },
    Pkh { tb: bool, rd: u8, rn: u8, src: Src },
    Sat { signed: bool, bits: u8, rd: u8, src: Src },
    /// Parallel add/subtract; `form` is A32 bits 22:20, `lanes` bits 7:5.
    Par { form: u8, lanes: u8, rd: u8, rn: u8, rm: u8 },
    Sel { rd: u8, rn: u8, rm: u8 },
    /// Single load or store. In Thumb and ARM a base of 15 is the word-aligned PC.
    Mem { load: bool, mem: Mem, user: bool, rt: u8, rn: u8, off: Src, add: bool, pre: bool, wb: bool },
    Dual { load: bool, rt: u8, rt2: u8, rn: u8, off: Src, add: bool, pre: bool, wb: bool },
    Multi { load: bool, rn: u8, list: u16, up: bool, before: bool, wb: bool },
    /// Exclusive load; `rt2` only for `Mem::I64`.
    Ldrex { mem: Mem, rt: u8, rt2: u8, rn: u8, off: u16 },
    Strex { mem: Mem, rd: u8, rt: u8, rt2: u8, rn: u8, off: u16 },
    Clrex,
    Fence,
    Isb,
    /// Read of a thread ID register at this `CpuState` offset.
    ReadTls { rt: u8, off: u16 },
    B { target: u32 },
    Bl { target: u32, thumb: bool },
    /// BX, or BLX (register) if `link`.
    Bx { rm: u8, link: bool },
    Cbz { rn: u8, nonzero: bool, target: u32 },
    Tb { rn: u8, rm: u8, half: bool },
    /// MRS from the CPSR.
    Mrs { rd: u8 },
    /// MSR to the CPSR bits in `mask`. Mode and endianness are only accepted unchanged.
    Msr { src: Src, mask: u32 },
    /// CPS without a mode change: sets or clears these of A, I and F.
    Cps { disable: bool, bits: u16 },
    /// VFP/NEON, in A32 encoding.
    Simd(u32),
}

#[derive(Clone, Copy, Debug)]
struct Insn { pc: u32, len: u8, cond: u8, it: u8, op: I }

/// How control leaves an instruction.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow { Seq, Jump(u32), Cond(u32), End, CondEnd }

fn it_advance(it: u8) -> u8 { if it & 7 == 0 { 0 } else { it & 0xe0 | it << 1 & 0x1f } }

impl Insn {
    fn next_pc(&self) -> u32 { self.pc.wrapping_add(self.len as u32) }
    fn next_it(&self) -> u8 { match self.op { I::It(it) => it, _ => it_advance(self.it) } }
    fn flow(&self) -> Flow {
        let always = self.cond == 14;
        match self.op {
            I::Interpret | I::Isb => Flow::End,
            // Unmasking an interrupt leaves the region, so that a pending one is taken.
            I::Cps { disable: false, .. } => if always { Flow::End } else { Flow::CondEnd },
            I::Msr { .. } if self.may_unmask() => Flow::CondEnd,
            I::B { target } => if always { Flow::Jump(target) } else { Flow::Cond(target) },
            I::Cbz { target, .. } => Flow::Cond(target),
            I::Bl { .. } | I::Bx { .. } | I::Tb { .. } | I::Alu { rd: 15, .. } | I::Mem { load: true, rt: 15, .. } =>
                if always { Flow::End } else { Flow::CondEnd },
            I::Multi { load: true, list, .. } if list & 0x8000 != 0 => if always { Flow::End } else { Flow::CondEnd },
            _ => Flow::Seq,
        }
    }
    fn may_unmask(&self) -> bool { matches!(self.op, I::Msr { mask, .. } if mask & (CPSR_I | CPSR_F) != 0) }
    fn sets_flags(&self) -> bool {
        matches!(self.op, I::Msr { .. } | I::Alu { s: true, .. } | I::Mul { s: true, .. } | I::MulLong { s: true, .. } | I::Simd(_))
    }
    /// Only writes core registers, so it can be predicated with selects.
    fn selectable(&self) -> bool {
        !self.sets_flags() && matches!(self.op, I::Nop | I::Alu { .. } | I::Movt { .. } | I::Mul { .. } | I::Ext { .. } | I::Bfi { .. } | I::Bfx { .. }
            | I::Rev { .. } | I::Rev16 { .. } | I::Revsh { .. } | I::Rbit { .. } | I::Clz { .. } | I::Pkh { .. } | I::Sel { .. } | I::Mrs { .. })
    }
}

fn sext(v: u32, bits: u32) -> u32 { ((v << (32 - bits)) as i32 >> (32 - bits)) as u32 }
fn f(w: u32, lsb: u32) -> u8 { (w >> lsb & 15) as u8 }
fn bit(w: u32, n: u32) -> bool { w >> n & 1 != 0 }

struct Decoder<'a> { page: &'a [u8; PAGE as usize], base: u32, flags: u32 }

impl Decoder<'_> {
    fn half(&self, pc: u32) -> Option<u32> {
        let o = pc.wrapping_sub(self.base) as usize;
        Some(u16::from_le_bytes([*self.page.get(o)?, *self.page.get(o.checked_add(1)?)?]) as u32)
    }
    /// `pc` is inside the page and aligned for the instruction set.
    fn decode(&self, pc: u32, it: u8) -> Insn {
        let bad = Insn { pc, len: 2, cond: 14, it, op: I::Interpret };
        if self.flags & KEY_STRICT != 0 { return bad }
        let Some(lo) = self.half(pc) else { return bad };
        if self.flags & KEY_THUMB == 0 {
            let Some(hi) = self.half(pc.wrapping_add(2)) else { return bad };
            let w = hi << 16 | lo;
            let (cond, op) = if w >> 28 == 15 { (14, self.a32_uncond(w, pc)) } else { ((w >> 28) as u8, self.a32(w, pc)) };
            return Insn { pc, len: 4, cond, it: 0, op };
        }
        let cond = if it == 0 { 14 } else { it >> 4 };
        if cond == 15 { return bad }
        if lo >> 11 < 0x1d {
            if it == 0 && lo >> 12 == 13 && lo >> 9 != 0x6f {
                return Insn { len: 2, cond: f(lo, 8), op: I::B { target: pc.wrapping_add(4).wrapping_add(sext(lo, 8) << 1) }, ..bad };
            }
            return Insn { cond, op: self.t16(lo, pc, it), ..bad };
        }
        let Some(hi) = self.half(pc.wrapping_add(2)) else { return bad };
        // Conditional branch (T3) carries its own condition.
        if lo >> 11 == 0x1e && hi & 0xd000 == 0x8000 && lo >> 7 & 7 != 7 {
            if it != 0 { return Insn { len: 4, ..bad } }
            let off = (lo >> 10 & 1) << 20 | (hi >> 11 & 1) << 19 | (hi >> 13 & 1) << 18 | (lo & 0x3f) << 12 | (hi & 0x7ff) << 1;
            return Insn { len: 4, cond: f(lo, 6), op: I::B { target: pc.wrapping_add(4).wrapping_add(sext(off, 21)) }, ..bad };
        }
        Insn { len: 4, cond, op: self.t32(lo, hi, pc, it), ..bad }
    }

    /// MSR with the field mask of the instruction (bit 0 = control).
    fn msr(&self, fields: u32, src: Src) -> I {
        let mut mask = 0;
        if bit(fields, 3) { mask |= NZCV | CPSR_Q }
        if bit(fields, 2) { mask |= GE }
        if bit(fields, 1) { mask |= CPSR_E }
        if self.flags & KEY_PRIVILEGED != 0 {
            if bit(fields, 1) { mask |= CPSR_A }
            if bit(fields, 0) { mask |= CPSR_I | CPSR_F | MODE }
        }
        I::Msr { src, mask }
    }
    /// CPSIE (`imod` 2) or CPSID (3) with A, I and F in bits 2:0. Has no effect in user mode.
    fn cps(&self, imod: u32, aif: u32) -> I {
        if self.flags & KEY_PRIVILEGED == 0 { I::Nop } else { I::Cps { disable: imod == 3, bits: (aif << 6) as u16 } }
    }
    fn simd(&self, w: u32) -> I { if self.flags & KEY_VFP != 0 { I::Simd(w) } else { I::Interpret } }

    /// Coprocessor 14/15 register transfers, same layout in both instruction sets.
    fn cp15(&self, w: u32) -> I {
        let (rt, op2) = (f(w, 12), w >> 5 & 7);
        if w & 0x0fe0_0f10 != 0x0e00_0f10 || rt == 15 { return I::Interpret }
        if !bit(w, 20) {
            return match (f(w, 16), f(w, 0), op2) {
                (7, 10, 4 | 5) => I::Fence,
                (7, 5, 4) => I::Isb,
                _ => I::Interpret,
            };
        }
        if f(w, 16) != 13 || f(w, 0) != 0 { return I::Interpret }
        let off = match op2 {
            2 => offset_of!(CpuState, cp15.tpidrurw),
            3 => offset_of!(CpuState, cp15.tpidruro),
            4 if self.flags & KEY_PRIVILEGED != 0 => offset_of!(CpuState, cp15.tpidrprw),
            _ => return I::Interpret,
        };
        I::ReadTls { rt, off: off as u16 }
    }

    fn coproc(&self, w: u32) -> I {
        match w >> 8 & 15 {
            10 | 11 if w >> 24 & 15 != 15 => self.simd(w),
            15 if w >> 24 & 15 == 14 && bit(w, 4) => self.cp15(w),
            _ => I::Interpret,
        }
    }

    fn a32_uncond(&self, w: u32, pc: u32) -> I {
        if w >> 25 == 0x79 || w & 0xff10_0000 == 0xf400_0000 { return self.simd(w) }
        if w >> 25 == 0x7d {
            let off = sext(w, 24) << 2 | w >> 23 & 2;
            return I::Bl { target: pc.wrapping_add(8).wrapping_add(off), thumb: true };
        }
        // PLD, PLDW and PLI, immediate then register forms.
        if w & 0xff30_f000 == 0xf510_f000 || w & 0xff70_f000 == 0xf450_f000
            || w & 0xff30_f010 == 0xf710_f000 || w & 0xff70_f010 == 0xf650_f000 { return I::Nop }
        if w & 0xfffb_fe3f == 0xf108_0000 { return self.cps(w >> 18 & 3, w >> 6 & 7) }
        if w & 0xffff_ff00 == 0xf57f_f000 {
            return match w >> 4 & 15 { 1 if w & 15 == 15 => I::Clrex, 4 | 5 => I::Fence, 6 => I::Isb, _ => I::Interpret };
        }
        I::Interpret
    }

    fn a32(&self, w: u32, pc: u32) -> I {
        let (rn, rd, rs, rm) = (f(w, 16), f(w, 12), f(w, 8), f(w, 0));
        let (p, u, wbit, l) = (bit(w, 24), bit(w, 23), bit(w, 21), bit(w, 20));
        match w >> 25 & 7 {
            0 if w & 0x90 == 0x90 => self.a32_extra(w),
            0 if w & 0x0190_0000 == 0x0100_0000 => {
                if w & 0x0fff_ffd0 == 0x012f_ff10 { return if rm == 15 { I::Interpret } else { I::Bx { rm, link: bit(w, 5) } } }
                if w & 0x0fff_0ff0 == 0x016f_0f10 && rd != 15 && rm != 15 { return I::Clz { rd, rm } }
                if w & 0x0fff_0fff == 0x010f_0000 && rd != 15 { return I::Mrs { rd } }
                if w & 0x0ff0_fff0 == 0x0120_f000 && rn != 0 && rm != 15 { return self.msr(rn as u32, Src::Reg(rm)) }
                if w & 0x90 == 0x80 { return half_mul(w >> 21 & 3, rn, rd, rs, rm, bit(w, 5), bit(w, 6)) }
                I::Interpret
            }
            0 => {
                let src = if !bit(w, 4) { shift_imm(rm as u32, w >> 5, w >> 7 & 31) } else {
                    if [rn, rd, rs, rm].contains(&15) { return I::Interpret }
                    Src::ShiftReg(rm, SHIFTS[(w >> 5 & 3) as usize], rs)
                };
                alu_a32(w, src)
            }
            1 if w & 0x01b0_0000 == 0x0100_0000 => {
                let v = (w >> 4 & 0xf000 | w & 0xfff) as u16;
                match (rd, bit(w, 22)) { (15, _) => I::Interpret, (_, true) => I::Movt { rd, imm: v }, _ => mov(rd, v as u32) }
            }
            1 if w & 0x0ff0_f000 == 0x0320_f000 && rn != 0 => self.msr(rn as u32, imm((w & 0xff).rotate_right(w >> 7 & 30))),
            1 if w & 0x0190_0000 == 0x0100_0000 => if matches!(w & 0x0fff_ffff, 0x0320_f000 | 0x0320_f001 | 0x0320_f004) { I::Nop } else { I::Interpret },
            1 => {
                let rot = w >> 7 & 30;
                let v = (w & 0xff).rotate_right(rot);
                alu_a32(w, Src::Imm(v, (rot != 0).then_some(v >> 31 != 0)))
            }
            3 if bit(w, 4) => self.a32_media(w),
            2 | 3 => {
                let off = if !bit(w, 25) { imm(w & 0xfff) } else { shift_imm(rm as u32, w >> 5, w >> 7 & 31) };
                if bit(w, 25) && rm == 15 { return I::Interpret }
                let byte = bit(w, 22);
                let wb = !p || wbit;
                if wb && (rn == 15 || rn == rd) || rd == 15 && (byte || !l) { return I::Interpret }
                I::Mem { load: l, mem: if byte { Mem::U8 } else { Mem::I32 }, user: !p && wbit, rt: rd, rn, off, add: u, pre: p, wb }
            }
            4 => {
                let list = w as u16;
                if bit(w, 22) || rn == 15 || list == 0 || wbit && l && list >> rn & 1 != 0
                    || wbit && !l && list >> rn & 1 != 0 && list.trailing_zeros() != rn as u32 { return I::Interpret }
                I::Multi { load: l, rn, list, up: u, before: p, wb: wbit }
            }
            5 => {
                let target = pc.wrapping_add(8).wrapping_add(sext(w, 24) << 2);
                if p { I::Bl { target, thumb: false } } else { I::B { target } }
            }
            _ => self.coproc(w),
        }
    }

    /// Multiplies, exclusives and the halfword/doubleword loads and stores.
    fn a32_extra(&self, w: u32) -> I {
        let (rn, rd, rs, rm) = (f(w, 16), f(w, 12), f(w, 8), f(w, 0));
        let (p, u, wbit, l) = (bit(w, 24), bit(w, 23), bit(w, 21), bit(w, 20));
        let sh = w >> 5 & 3;
        if sh == 0 && !p {
            // Here rd is Ra/RdLo and rn is Rd/RdHi.
            if [rs, rm, rn].contains(&15) { return I::Interpret }
            let long = |signed, acc| if rd == 15 || rd == rn { I::Interpret } else { I::MulLong { s: l, signed, acc, lo: rd, hi: rn, rn: rm, rm: rs } };
            return match w >> 21 & 7 {
                0 if rd == 0 => I::Mul { s: l, sub: false, rd: rn, rn: rm, rm: rs, ra: 15 },
                1 if rd != 15 => I::Mul { s: l, sub: false, rd: rn, rn: rm, rm: rs, ra: rd },
                2 if !l && rd != 15 && rd != rn => I::Umaal { lo: rd, hi: rn, rn: rm, rm: rs },
                3 if !l && rd != 15 => I::Mul { s: false, sub: true, rd: rn, rn: rm, rm: rs, ra: rd },
                4 => long(false, false), 5 => long(false, true), 6 => long(true, false), 7 => long(true, true),
                _ => I::Interpret,
            };
        }
        if sh == 0 {
            if !u || w & 0xf00 != 0xf00 || rn == 15 { return I::Interpret }
            let mem = [Mem::I32, Mem::I64, Mem::U8, Mem::U16][(w >> 21 & 3) as usize];
            let dual = mem == Mem::I64;
            if l {
                if rm != 15 || rd == 15 || dual && (rd & 1 != 0 || rd == 14) { return I::Interpret }
                return I::Ldrex { mem, rt: rd, rt2: rd + dual as u8, rn, off: 0 };
            }
            return strex(mem, rd, rm, if dual { if rm & 1 != 0 || rm == 14 { return I::Interpret } rm + 1 } else { rm }, rn, 0);
        }
        let off = if bit(w, 22) { imm(w >> 4 & 0xf0 | w & 15) } else {
            if rs != 0 || rm == 15 { return I::Interpret }
            Src::Reg(rm)
        };
        let wb = !p || wbit;
        if !p && wbit || rd == 15 || wb && (rn == 15 || rn == rd) { return I::Interpret }
        if !l && sh != 1 {
            let load = sh == 2;
            if rd & 1 != 0 || rd == 14 || wb && rn == rd + 1 || matches!(off, Src::Reg(m) if load && (m == rd || m == rd + 1)) { return I::Interpret }
            return I::Dual { load, rt: rd, rt2: rd + 1, rn, off, add: u, pre: p, wb };
        }
        let mem = [Mem::U16, Mem::S8, Mem::S16][sh as usize - 1];
        I::Mem { load: l, mem, user: false, rt: rd, rn, off, add: u, pre: p, wb }
    }

    fn a32_media(&self, w: u32) -> I {
        let (rn, rd, rs, rm) = (f(w, 16), f(w, 12), f(w, 8), f(w, 0));
        let op2 = w >> 5 & 7;
        if rm == 15 && w >> 21 & 0x7f != 0x3e { return I::Interpret }
        match w >> 20 & 0x1f {
            form @ (1..=3 | 5..=7) if rs == 15 && rn != 15 && rd != 15 && !matches!(op2, 5 | 6) => I::Par { form: form as u8, lanes: op2 as u8, rd, rn, rm },
            8 if rd != 15 && rn != 15 && op2 & 1 == 0 => I::Pkh { tb: bit(w, 6), rd, rn, src: shift_imm(rm as u32, w >> 5 & 2, w >> 7 & 31) },
            8 if op2 == 5 && rs == 15 && rd != 15 && rn != 15 => I::Sel { rd, rn, rm },
            op @ (10 | 11 | 14 | 15) if op2 == 3 && w & 0x300 == 0 && rd != 15 =>
                I::Ext { signed: op < 12, bits: if op & 1 != 0 { 16 } else { 8 }, rd, rn, rm, rot: (w >> 7 & 24) as u8 },
            op @ (10 | 11 | 14 | 15 | 26..=31) if op2 & 1 == 0 && op < 16 && rd != 15 => {
                let signed = op < 12;
                I::Sat { signed, bits: (w >> 16 & 31) as u8 + signed as u8, rd, src: shift_imm(rm as u32, w >> 5 & 2, w >> 7 & 31) }
            }
            11 | 15 if w & 0xf0f00 != 0xf0f00 || rd == 15 => I::Interpret,
            11 if op2 == 1 => I::Rev { rd, rm },
            11 if op2 == 5 => I::Rev16 { rd, rm },
            15 if op2 == 1 => I::Rbit { rd, rm },
            15 if op2 == 5 => I::Revsh { rd, rm },
            17 | 19 if op2 == 0 && rd == 15 && rn != 15 && rs != 15 => I::Div { signed: w >> 21 & 1 == 0, rd: rn, rn: rm, rm: rs },
            21 if rn != 15 && rs != 15 && matches!(op2, 0 | 1 | 6 | 7) && (op2 < 6 || rd != 15) =>
                I::MulTop { rd: rn, rn: rm, rm: rs, ra: rd, sub: op2 >= 6, round: op2 & 1 != 0 },
            26 | 27 | 30 | 31 if op2 & 3 == 2 && rd != 15 => bfx(w >> 22 & 1 == 0, rd, rm, w >> 7 & 31, w >> 16 & 31),
            28 | 29 if op2 & 3 == 0 && rd != 15 => bfi(rd, rm, w >> 7 & 31, w >> 16 & 31),
            _ => I::Interpret,
        }
    }

    fn t16(&self, h: u32, pc: u32, it: u8) -> I {
        let s = it == 0;
        // A PC write inside an IT block is only defined for its last instruction.
        let mid_it = it != 0 && it & 15 != 8;
        let (r0, r3, r6, r8) = ((h & 7) as u8, (h >> 3 & 7) as u8, (h >> 6 & 7) as u8, (h >> 8 & 7) as u8);
        let imm5 = h >> 6 & 31;
        let word = (h & 0xff) << 2;
        let mem = |load, mem, rt, rn, off| I::Mem { load, mem, user: false, rt, rn, off, add: true, pre: true, wb: false };
        match h >> 11 {
            0 if imm5 == 0 && !s => I::Interpret,
            op @ 0..=2 => I::Alu { op: Mov, s, rd: r0, rn: 0, src: shift_imm(r3 as u32, op, imm5) },
            3 => I::Alu { op: if bit(h, 9) { Sub } else { Add }, s, rd: r0, rn: r3, src: if bit(h, 10) { imm(r6 as u32) } else { Src::Reg(r6) } },
            op @ 4..=7 => match op & 3 {
                0 => I::Alu { op: Mov, s, rd: r8, rn: 0, src: imm(h & 0xff) },
                1 => compare(Cmp, r8, imm(h & 0xff)),
                k => I::Alu { op: if k == 2 { Add } else { Sub }, s, rd: r8, rn: r8, src: imm(h & 0xff) },
            },
            8 if !bit(h, 10) => {
                let alu = |op, src| I::Alu { op, s, rd: r0, rn: r0, src };
                let rm = Src::Reg(r3);
                match h >> 6 & 15 {
                    0 => alu(And, rm), 1 => alu(Eor, rm),
                    k @ (2 | 3 | 4 | 7) => alu(Mov, Src::ShiftReg(r0, SHIFTS[(k as usize - 2).min(3)], r3)),
                    5 => alu(Adc, rm), 6 => alu(Sbc, rm),
                    8 => compare(Tst, r0, rm),
                    9 => I::Alu { op: Rsb, s, rd: r0, rn: r3, src: imm(0) },
                    10 => compare(Cmp, r0, rm), 11 => compare(Cmn, r0, rm),
                    12 => alu(Orr, rm),
                    13 => I::Mul { s, sub: false, rd: r0, rn: r3, rm: r0, ra: 15 },
                    14 => alu(Bic, rm), _ => alu(Mvn, rm),
                }
            }
            8 => {
                let (rdn, rm) = (r0 | (h >> 4 & 8) as u8, f(h, 3));
                match h >> 8 & 3 {
                    1 => if rdn == 15 || rm == 15 { I::Interpret } else { compare(Cmp, rdn, Src::Reg(rm)) },
                    3 => if h & 7 != 0 || rm == 15 || mid_it { I::Interpret } else { I::Bx { rm, link: bit(h, 7) } },
                    k => {
                        if rdn == 15 && (mid_it || k == 0 && rm == 15) { return I::Interpret }
                        I::Alu { op: if k == 0 { Add } else { Mov }, s: false, rd: rdn, rn: rdn, src: Src::Reg(rm) }
                    }
                }
            }
            9 => mem(true, Mem::I32, r8, 15, imm(word)),
            10 | 11 => {
                let (load, m) = [(false, Mem::I32), (false, Mem::U16), (false, Mem::U8), (true, Mem::S8),
                    (true, Mem::I32), (true, Mem::U16), (true, Mem::U8), (true, Mem::S16)][(h >> 9 & 7) as usize];
                mem(load, m, r0, r3, Src::Reg(r6))
            }
            op @ 12..=15 => {
                let byte = op >= 14;
                mem(op & 1 != 0, if byte { Mem::U8 } else { Mem::I32 }, r0, r3, imm(if byte { imm5 } else { imm5 << 2 }))
            }
            op @ (16 | 17) => mem(op == 17, Mem::U16, r0, r3, imm(imm5 << 1)),
            op @ (18 | 19) => mem(op == 19, Mem::I32, r8, 13, imm(word)),
            20 => mov(r8, (pc.wrapping_add(4) & !3).wrapping_add(word)),
            21 => I::Alu { op: Add, s: false, rd: r8, rn: 13, src: imm(word) },
            22 | 23 => self.t16_misc(h, pc, it, mid_it),
            op @ (24 | 25) => {
                let list = h as u16 & 0xff;
                let has = list >> r8 & 1 != 0;
                if list == 0 || op == 24 && has && list.trailing_zeros() != r8 as u32 { return I::Interpret }
                I::Multi { load: op == 25, rn: r8, list, up: true, before: false, wb: op == 24 || !has }
            }
            28 if !mid_it => I::B { target: pc.wrapping_add(4).wrapping_add(sext(h, 11) << 1) },
            _ => I::Interpret,
        }
    }

    fn t16_misc(&self, h: u32, pc: u32, it: u8, mid_it: bool) -> I {
        let (rd, rm) = ((h & 7) as u8, (h >> 3 & 7) as u8);
        match h >> 8 & 15 {
            6 if h & 0xe8 == 0x60 && it == 0 => self.cps(2 | h >> 4 & 1, h & 7),
            0 => I::Alu { op: if bit(h, 7) { Sub } else { Add }, s: false, rd: 13, rn: 13, src: imm((h & 0x7f) << 2) },
            1 | 3 | 9 | 11 if it == 0 =>
                I::Cbz { rn: rd, nonzero: bit(h, 11), target: pc.wrapping_add(4).wrapping_add(h >> 3 & 0x40 | h >> 2 & 0x3e) },
            2 => I::Ext { signed: !bit(h, 7), bits: if bit(h, 6) { 8 } else { 16 }, rd, rn: 15, rm, rot: 0 },
            4 | 5 if h & 0x1ff != 0 => I::Multi { load: false, rn: 13, list: (h & 0xff | (h & 0x100) << 6) as u16, up: false, before: true, wb: true },
            12 | 13 if h & 0x1ff != 0 && !(mid_it && bit(h, 8)) =>
                I::Multi { load: true, rn: 13, list: (h & 0xff | (h & 0x100) << 7) as u16, up: true, before: false, wb: true },
            10 => match h >> 6 & 3 { 0 => I::Rev { rd, rm }, 1 => I::Rev16 { rd, rm }, 3 => I::Revsh { rd, rm }, _ => I::Interpret },
            15 => {
                let (first, mask) = (h >> 4 & 15, h & 15);
                if mask == 0 { return if matches!(first, 0 | 1 | 4) { I::Nop } else { I::Interpret } }
                if it != 0 || first == 15 || first == 14 && !mask.is_power_of_two() { I::Interpret } else { I::It(h as u8) }
            }
            _ => I::Interpret,
        }
    }

    fn t32(&self, a: u32, b: u32, pc: u32, it: u8) -> I {
        let w = a << 16 | b;
        let mid_it = it != 0 && it & 15 != 8;
        let (rn, rt, rd, rm) = (f(a, 0), f(b, 12), f(b, 8), f(b, 0));
        // Advanced SIMD and coprocessor instructions, moved to their A32 encodings.
        if a & 0xef00 == 0xef00 { return self.simd(0xf200_0000 | (a >> 12 & 1) << 24 | w & 0x00ff_ffff) }
        if a & 0xff10 == 0xf900 { return self.simd(0xf400_0000 | w & 0x00ff_ffff) }
        if a & 0xfc00 == 0xec00 { return self.coproc(w) }
        if a & 0xfc00 == 0xfc00 { return I::Interpret }
        match a >> 11 & 3 {
            1 if a & 0x0240 == 0 => {
                let (l, wb, list) = (bit(a, 4), bit(a, 5), b as u16);
                let up = match a >> 7 & 3 { 1 => true, 2 => false, _ => return I::Interpret };
                let pc_lr = if l { list >> 14 == 3 || list >> 15 == 1 && mid_it } else { list >> 15 == 1 };
                if rn == 15 || list.count_ones() < 2 || bit(b, 13) || pc_lr || wb && list >> rn & 1 != 0 { return I::Interpret }
                I::Multi { load: l, rn, list, up, before: !up, wb }
            }
            1 if a & 0x0240 == 0x0040 => self.t32_dual(a, b, mid_it),
            1 => {
                let (op, s) = (a >> 5 & 15, bit(a, 4));
                if bit(b, 15) || rm == 15 { return I::Interpret }
                let src = shift_imm(rm as u32, b >> 4, b >> 10 & 0x1c | b >> 6 & 3);
                if op == 6 { return if s || bit(b, 4) || [rn, rd].iter().any(|r| *r == 15 || *r == 13) || rm == 13 { I::Interpret } else { I::Pkh { tb: bit(b, 5), rd, rn, src } } }
                if rm == 13 && !(op == 2 && rn == 15) { return I::Interpret }
                t32_alu(op, s, rn, rd, src)
            }
            2 if !bit(b, 15) => {
                let imm12 = (a & 0x400) << 1 | b >> 4 & 0x700 | b & 0xff;
                if !bit(a, 9) {
                    let Some(src) = thumb_expand(imm12) else { return I::Interpret };
                    return t32_alu(a >> 5 & 15, bit(a, 4), rn, rd, src);
                }
                let (imm16, lsb) = ((a & 15) << 12 | imm12, b >> 10 & 0x1c | b >> 6 & 3);
                let align = pc.wrapping_add(4) & !3;
                if bit(a, 4) || rd == 15 { return I::Interpret }
                let op = a >> 4 & 31;
                if matches!(op, 0 | 10) && rn != 15 {
                    if rd == 13 && rn != 13 { return I::Interpret }
                    return I::Alu { op: if op == 0 { Add } else { Sub }, s: false, rd, rn, src: imm(imm12) };
                }
                if rd == 13 { return I::Interpret }
                match op {
                    0 => mov(rd, align.wrapping_add(imm12)),
                    10 => mov(rd, align.wrapping_sub(imm12)),
                    4 => mov(rd, imm16),
                    12 => I::Movt { rd, imm: imm16 as u16 },
                    16 | 18 | 24 | 26 if rn != 15 && rn != 13 && b & 0x20 == 0 && !(op & 2 != 0 && lsb == 0) => {
                        let signed = op < 24;
                        I::Sat { signed, bits: (b & 31) as u8 + signed as u8, rd, src: shift_imm(rn as u32, op & 2, lsb) }
                    }
                    20 | 28 if rn != 15 && rn != 13 && b & 0x20 == 0 => bfx(op == 20, rd, rn, lsb, b & 31),
                    22 if rn != 13 && b & 0x20 == 0 => bfi(rd, rn, lsb, b & 31),
                    _ => I::Interpret,
                }
            }
            2 => {
                let (s, j1, j2) = (a >> 10 & 1, b >> 13 & 1, b >> 11 & 1);
                let off = sext(s << 24 | (j1 ^ s ^ 1) << 23 | (j2 ^ s ^ 1) << 22 | (a & 0x3ff) << 12 | (b & 0x7ff) << 1, 25);
                let next = pc.wrapping_add(4);
                match b >> 12 & 5 {
                    0 => match (a, b) {
                        (0xf3bf, 0x8f2f) => I::Clrex,
                        (0xf3bf, 0x8f40..=0x8f5f) => I::Fence,
                        (0xf3bf, 0x8f60..=0x8f6f) => I::Isb,
                        (0xf3af, 0x8000 | 0x8001 | 0x8004) => I::Nop,
                        (0xf3af, _) if b & 0xfd1f == 0x8400 && it == 0 => self.cps(b >> 9 & 3, b >> 5 & 7),
                        (0xf380..=0xf38f, _) if b & 0xf0ff == 0x8000 && rd != 0 && rn != 13 && rn != 15 => self.msr(rd as u32, Src::Reg(rn)),
                        (0xf3ef, _) if b & 0xf0ff == 0x8000 && rd != 13 && rd != 15 => I::Mrs { rd },
                        _ => I::Interpret,
                    },
                    _ if mid_it => I::Interpret,
                    1 => I::B { target: next.wrapping_add(off) },
                    5 => I::Bl { target: next.wrapping_add(off), thumb: true },
                    _ if b & 1 == 0 => I::Bl { target: (next & !3).wrapping_add(off), thumb: false },
                    _ => I::Interpret,
                }
            }
            _ if a & 0xfe00 == 0xf800 => t32_mem(a, b, rn, rt, rm, mid_it),
            _ if a & 0xff00 == 0xfa00 && rt == 15 => {
                if [rd, rm].iter().any(|r| *r == 13 || *r == 15) || rn == 13 { return I::Interpret }
                let op = a >> 4 & 15;
                match (op, b >> 4 & 15) {
                    (0..=7, 0) if rn != 15 => I::Alu { op: Mov, s: op & 1 != 0, rd, rn: 0, src: Src::ShiftReg(rn, SHIFTS[op as usize >> 1], rm) },
                    (0 | 1 | 4 | 5, 8..=11) => I::Ext { signed: op & 1 == 0, bits: if op < 4 { 16 } else { 8 }, rd, rn, rm, rot: (b >> 1 & 24) as u8 },
                    (8..=14, k @ (0..=2 | 4..=6)) if rn != 15 && op != 11 =>
                        I::Par { form: k as u8 + 1, lanes: [4, 0, 1, 0, 7, 3, 2][op as usize - 8], rd, rn, rm },
                    (9, k @ 8..=11) if rn == rm => [I::Rev { rd, rm }, I::Rev16 { rd, rm }, I::Rbit { rd, rm }, I::Revsh { rd, rm }][k as usize - 8],
                    (10, 8) if rn != 15 => I::Sel { rd, rn, rm },
                    (11, 8) if rn == rm => I::Clz { rd, rm },
                    _ => I::Interpret,
                }
            }
            _ if a & 0xff00 == 0xfb00 => {
                let bad = |r: u8| r == 13 || r == 15;
                if bad(rn) || bad(rm) || bad(rd) || rt == 13 { return I::Interpret }
                let op2 = b >> 4 & 15;
                let long = |signed, acc| if rt == 15 || rt == rd { I::Interpret } else { I::MulLong { s: false, signed, acc, lo: rt, hi: rd, rn, rm } };
                match (a >> 4 & 15, op2) {
                    (0, 0) => I::Mul { s: false, sub: false, rd, rn, rm, ra: rt },
                    (0, 1) if rt != 15 => I::Mul { s: false, sub: true, rd, rn, rm, ra: rt },
                    (1, 0..=3) => I::MulHalf { rd, rn, rm, ra: rt, x: bit(b, 5), y: bit(b, 4) },
                    (3, 0 | 1) => I::MulWide { rd, rn, rm, ra: rt, y: bit(b, 4) },
                    (5, 0 | 1) => I::MulTop { rd, rn, rm, ra: rt, sub: false, round: bit(b, 4) },
                    (6, 0 | 1) if rt != 15 => I::MulTop { rd, rn, rm, ra: rt, sub: true, round: bit(b, 4) },
                    (8, 0) => long(true, false), (10, 0) => long(false, false), (12, 0) => long(true, true), (14, 0) => long(false, true),
                    (12, 8..=11) if rt != 15 && rt != rd => I::MulLongHalf { lo: rt, hi: rd, rn, rm, x: bit(b, 5), y: bit(b, 4) },
                    (14, 6) if rt != 15 && rt != rd => I::Umaal { lo: rt, hi: rd, rn, rm },
                    (k @ (9 | 11), 15) if rt == 15 => I::Div { signed: k == 9, rd, rn, rm },
                    _ => I::Interpret,
                }
            }
            _ => I::Interpret,
        }
    }

    /// LDRD/STRD, exclusives and table branches.
    fn t32_dual(&self, a: u32, b: u32, mid_it: bool) -> I {
        let (rn, rt, rd, rm) = (f(a, 0), f(b, 12), f(b, 8), f(b, 0));
        let bad = |r: u8| r == 13 || r == 15;
        let (p, u, wb, l) = (bit(a, 8), bit(a, 7), bit(a, 5), bit(a, 4));
        let off = (b & 0xff) << 2;
        if p || wb {
            if bad(rt) || bad(rd) || l && rt == rd || rn == 15 && (wb || !l) || wb && (rn == rt || rn == rd) { return I::Interpret }
            return I::Dual { load: l, rt, rt2: rd, rn, off: imm(off), add: u, pre: p, wb: wb || !p };
        }
        if !u {
            if rn == 15 { return I::Interpret }
            if !l { return if bad(rt) || bad(rd) { I::Interpret } else { strex(Mem::I32, rd, rt, rt, rn, off as u16) } }
            return if bad(rt) || rd != 15 { I::Interpret } else { I::Ldrex { mem: Mem::I32, rt, rt2: rt, rn, off: off as u16 } };
        }
        let op = b >> 4 & 15;
        if l && op <= 1 { return if b >> 8 != 0xf0 || bad(rm) || rn == 13 || mid_it { I::Interpret } else { I::Tb { rn, rm, half: op == 1 } } }
        let mem = match op { 4 => Mem::U8, 5 => Mem::U16, 7 => Mem::I64, _ => return I::Interpret };
        let dual = mem == Mem::I64;
        if rn == 15 || bad(rt) || dual && bad(rd) || !dual && rd != 15 { return I::Interpret }
        let rt2 = if dual { rd } else { rt };
        if !l { return if bad(rm) { I::Interpret } else { strex(mem, rm, rt, rt2, rn, 0) } }
        if rm != 15 || dual && rt == rt2 { I::Interpret } else { I::Ldrex { mem, rt, rt2, rn, off: 0 } }
    }
}

fn mov(rd: u8, v: u32) -> I { I::Alu { op: Mov, s: false, rd, rn: 0, src: imm(v) } }
fn compare(op: Alu, rn: u8, src: Src) -> I { I::Alu { op, s: true, rd: 0, rn, src } }
fn bfx(signed: bool, rd: u8, rn: u8, lsb: u32, widthm1: u32) -> I {
    if rn == 15 || lsb + widthm1 > 31 { I::Interpret } else { I::Bfx { signed, rd, rn, lsb: lsb as u8, width: widthm1 as u8 + 1 } }
}
fn bfi(rd: u8, rn: u8, lsb: u32, msb: u32) -> I {
    if msb < lsb { I::Interpret } else { I::Bfi { rd, rn, lsb: lsb as u8, width: (msb - lsb) as u8 + 1 } }
}
fn strex(mem: Mem, rd: u8, rt: u8, rt2: u8, rn: u8, off: u16) -> I {
    if [rd, rt, rt2].contains(&15) || rd == rn || rd == rt || rd == rt2 { I::Interpret } else { I::Strex { mem, rd, rt, rt2, rn, off } }
}
/// SMLAxy, SMLAWy/SMULWy, SMLALxy and SMULxy with A32 operand fields.
fn half_mul(op: u32, hi: u8, lo: u8, rm: u8, rn: u8, x: bool, y: bool) -> I {
    if [hi, rm, rn].contains(&15) { return I::Interpret }
    match op {
        0 if lo != 15 => I::MulHalf { rd: hi, rn, rm, ra: lo, x, y },
        1 if !x && lo != 15 => I::MulWide { rd: hi, rn, rm, ra: lo, y },
        1 if x && lo == 0 => I::MulWide { rd: hi, rn, rm, ra: 15, y },
        2 if lo != 15 && lo != hi => I::MulLongHalf { lo, hi, rn, rm, x, y },
        3 if lo == 0 => I::MulHalf { rd: hi, rn, rm, ra: 15, x, y },
        _ => I::Interpret,
    }
}
fn alu_a32(w: u32, src: Src) -> I {
    let (op, s, rn, rd) = (ARM_ALU[(w >> 21 & 15) as usize], bit(w, 20), f(w, 16), f(w, 12));
    // S with Rd = PC is an exception return; non-zero "should be zero" fields are UNPREDICTABLE.
    let bad = if op.compare() { rd != 0 } else { rd == 15 && s || matches!(op, Mov | Mvn) && rn != 0 };
    if bad { I::Interpret } else { I::Alu { op, s, rd, rn, src } }
}
fn thumb_expand(imm12: u32) -> Option<Src> {
    let b = imm12 & 0xff;
    if imm12 >> 10 == 0 {
        let v = match imm12 >> 8 { 0 => b, _ if b == 0 => return None, 1 => b * 0x0001_0001, 2 => b * 0x0100_0100, _ => b * 0x0101_0101 };
        return Some(imm(v));
    }
    let v = (0x80 | b & 0x7f).rotate_right(imm12 >> 7);
    Some(Src::Imm(v, Some(v >> 31 != 0)))
}
fn t32_alu(op: u32, s: bool, rn: u8, rd: u8, src: Src) -> I {
    let bad = |r: u8| r == 13 || r == 15;
    let cmp = |op| if rn == 15 || rn == 13 && op != Cmp && op != Cmn { I::Interpret } else { compare(op, rn, src) };
    let op = match op {
        0 if rd == 15 && s => return cmp(Tst),
        4 if rd == 15 && s => return cmp(Teq),
        8 if rd == 15 && s => return cmp(Cmn),
        13 if rd == 15 && s => return cmp(Cmp),
        2 if rn == 15 => {
            if rd == 15 || rd == 13 && (s || !matches!(src, Src::Reg(_))) || src == Src::Reg(13) && s { return I::Interpret }
            return I::Alu { op: Mov, s, rd, rn: 0, src };
        }
        3 if rn == 15 => return if bad(rd) { I::Interpret } else { I::Alu { op: Mvn, s, rd, rn: 0, src } },
        0 => And, 1 => Bic, 2 => Orr, 3 => Orn, 4 => Eor, 8 => Add, 10 => Adc, 11 => Sbc, 13 => Sub, 14 => Rsb,
        _ => return I::Interpret,
    };
    let sp_ok = matches!(op, Add | Sub);
    if rn == 15 || rd == 15 || rn == 13 && !sp_ok || rd == 13 && !(sp_ok && rn == 13) { return I::Interpret }
    I::Alu { op, s, rd, rn, src }
}
fn t32_mem(a: u32, b: u32, rn: u8, rt: u8, rm: u8, mid_it: bool) -> I {
    let (signed, load, up) = (bit(a, 8), bit(a, 4), bit(a, 7));
    let mem = match (a >> 5 & 3, signed) {
        (0, false) => Mem::U8, (0, true) => Mem::S8, (1, false) => Mem::U16, (1, true) => Mem::S16, (2, false) => Mem::I32,
        _ => return I::Interpret,
    };
    let mut op = (imm(b & 0xfff), true, true, false, false); // offset, add, pre, writeback, user
    if rn == 15 {
        if !load { return I::Interpret }
        op.1 = up;
    } else if !up {
        op = if bit(b, 11) {
            let (p, u, w) = (bit(b, 10), bit(b, 9), bit(b, 8));
            if !p && !w { return I::Interpret }
            (imm(b & 0xff), u, p, w, p && u && !w)
        } else {
            if b >> 6 & 31 != 0 || rm == 13 || rm == 15 { return I::Interpret }
            (shift_imm(rm as u32, 0, b >> 4 & 3), true, true, false, false)
        };
    }
    let (off, add, pre, wb, user) = op;
    if rt == 15 {
        if !load || wb || user { return I::Interpret }
        if mem != Mem::I32 { return I::Nop } // preload hints
        if mid_it { return I::Interpret }
    }
    if rt == 13 && (mem != Mem::I32 || user) || wb && rn == rt { return I::Interpret }
    I::Mem { load, mem, user, rt, rn, off, add, pre, wb }
}

// ---------------------------------------------------------------------------------------------
// Lazy flags

/// Where a flag comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// `Var::FLAGS`.
    Packed,
    /// N/Z: the result in `Var::NZ`; C: 0 or 1 in `Var::C`; V: bit 31 of `Var::A`.
    Own,
    /// Of `A - B`.
    Sub,
    /// Of `A + B`.
    Add,
}
/// `lazy`: the kind applies only while the flag's `Var::LAZY_*` is 1, else the flag is packed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Part { kind: Kind, lazy: bool }
/// Sources of N/Z, C and V. All parts of kind Sub/Add, and an Own V, refer to the same instruction,
/// because everything that writes A and B sets all three.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Kinds([Part; 3]);

const PART_MASK: [u32; 3] = [0xc000_0000, 1 << 29, 1 << 28];
const LAZY: [Var; 3] = [Var::LAZY_NZ, Var::LAZY_C, Var::LAZY_V];
impl Kinds {
    const PACKED: Kinds = Kinds::all(Kind::Packed);
    const fn all(kind: Kind) -> Kinds { Kinds([Part { kind, lazy: false }; 3]) }
    /// Common representation of two paths, `None` if both must be packed.
    fn merge(self, o: Kinds) -> Option<Kinds> {
        let mut r = self;
        for (a, b) in r.0.iter_mut().zip(o.0) {
            *a = match (a.kind, b.kind) {
                (x, y) if x == y => Part { kind: x, lazy: a.lazy || b.lazy },
                (Kind::Packed, k) | (k, Kind::Packed) => Part { kind: k, lazy: true },
                _ => return None,
            };
        }
        Some(r)
    }
    /// Variables an exit needs to reconstruct the CPSR.
    fn vars(self) -> u32 {
        let mut m = 0;
        for (i, p) in self.0.iter().enumerate() {
            m |= match (p.kind, i) {
                (Kind::Packed, _) => Var::FLAGS.bit(),
                (Kind::Own, 0) => Var::NZ.bit(),
                (Kind::Own, 1) => Var::C.bit(),
                (Kind::Own, _) => Var::A.bit(),
                _ => Var::A.bit() | Var::B.bit(),
            };
            if p.lazy { m |= LAZY[i].bit() | Var::FLAGS.bit() }
        }
        m
    }
}

// ---------------------------------------------------------------------------------------------
// Builder

#[derive(Clone, Copy, PartialEq)]
struct ExitDesc { code: BlockExit, pc: Option<u32>, it: u8, thumb: bool, kinds: Kinds, stay: bool }

struct Blk { spans: Vec<Span>, term: Term, out: Kinds, entry: Kinds, insns: u16 }

/// Emits IR for the current instruction. The VFP/NEON lowering in `simd` uses the public methods.
/// Everything that can fail (`load`, `store`, `host_addr`, `guard`) must precede the instruction's
/// first register, state or `host_store` write, or be idempotent when re-executed.
pub struct Builder {
    flags: u32,
    pub(super) insts: Vec<Op>,
    pub(super) pool: Vec<[u8; 16]>,
    exits: Vec<ExitDesc>,
    blocks: Vec<Blk>,
    order: Vec<u16>,
    cur: u16,
    start: u16,
    pc: u32,
    it: u8,
    /// Values currently held by the variables, where known in this block.
    vars: [Option<Val>; Var::COUNT],
    kinds: Kinds,
    /// Result matching N/Z when their kind is Sub or Add and it was computed in this block.
    result: Option<Val>,
    /// While set, register writes only happen if the condition's truth equals the flag.
    pred: Option<(Val, bool)>,
    s: [Option<Val>; 32],
    d: [Option<Val>; 32],
    df: [Option<Val>; 32],
    q: [Option<Val>; 16],
    fpscr: Option<Val>,
    /// What `simd` has proven on the current straight line; reset at every block start.
    pub facts: simd::Facts,
}

const NO_TERM: Term = Term::Jump(Target::Exit(ExitId(u16::MAX)));

impl Builder {
    pub(super) fn new(flags: u32) -> Self {
        Self {
            flags, insts: Vec::with_capacity(512), pool: Vec::new(), exits: Vec::new(), blocks: Vec::new(), order: Vec::new(),
            cur: 0, start: 0, pc: 0, it: 0, vars: [None; Var::COUNT], kinds: Kinds::PACKED, result: None, pred: None,
            s: [None; 32], d: [None; 32], df: [None; 32], q: [None; 16], fpscr: None, facts: Default::default(),
        }
    }
    fn reset(&mut self, blocks: usize) {
        self.insts.clear();
        self.pool.clear();
        self.exits.clear();
        self.order.clear();
        self.blocks.clear();
        for _ in 0..blocks { self.new_block(); }
    }

    pub fn op(&mut self, op: Op) -> Val { self.insts.push(op); Val((self.insts.len() - 1) as u16) }
    fn known(&self, v: Val) -> Option<u32> { match self.insts[v.0 as usize] { Op::I32(c) => Some(c), _ => None } }
    pub fn ty(&self, v: Val) -> Option<Ty> { op_ty(&self.insts, v) }
    pub fn i32(&mut self, v: u32) -> Val { self.op(Op::I32(v)) }
    pub fn i64(&mut self, v: u64) -> Val { self.op(Op::I64(v)) }
    /// Raw bits.
    pub fn f32(&mut self, v: u32) -> Val { self.op(Op::F32(v)) }
    /// Raw bits.
    pub fn f64(&mut self, v: u64) -> Val { self.op(Op::F64(v)) }
    fn intern(&mut self, v: [u8; 16]) -> PoolId {
        let i = self.pool.iter().position(|p| *p == v).unwrap_or_else(|| { self.pool.push(v); self.pool.len() - 1 });
        PoolId(i as u16)
    }
    pub fn v128(&mut self, v: [u8; 16]) -> Val { let id = self.intern(v); self.op(Op::V128(id)) }
    pub fn shuffle(&mut self, mask: [u8; 16], a: Val, b: Val) -> Val { let mask = self.intern(mask); self.op(Op::Shuffle { mask, a, b }) }
    pub fn un(&mut self, op: Un, a: Val) -> Val {
        if let (I32Eqz, Some(c)) = (op, self.known(a)) { return self.i32((c == 0) as u32) }
        self.op(Op::Un(op, a))
    }
    pub fn bin(&mut self, op: Bin, a: Val, b: Val) -> Val {
        match (self.known(a), self.known(b)) {
            (Some(x), Some(y)) => if let Some(v) = fold(op, x, y) { return self.i32(v) },
            (_, Some(0)) if matches!(op, I32Add | I32Sub | I32Or | I32Xor | I32Shl | I32ShrU | I32ShrS | I32Rotl | I32Rotr) => return a,
            (Some(0), _) if matches!(op, I32Add | I32Or | I32Xor) => return b,
            (_, Some(0)) if op == I32Eq => return self.un(I32Eqz, a),
            (_, Some(u32::MAX)) if op == I32And => return a,
            _ => {}
        }
        self.op(Op::Bin(op, a, b))
    }
    /// `bin` with a constant second operand.
    pub fn bini(&mut self, op: Bin, a: Val, b: u32) -> Val { let b = self.i32(b); self.bin(op, a, b) }
    pub fn select(&mut self, c: Val, t: Val, f: Val) -> Val {
        if t == f { return t }
        match self.known(c) { Some(0) => f, Some(_) => t, None => self.op(Op::Select { c, t, f }) }
    }
    /// Bits of `t` where `mask` is 1, else of `f`.
    pub fn bitselect(&mut self, t: Val, f: Val, mask: Val) -> Val { self.op(Op::BitSelect { t, f, mask }) }
    pub fn extract(&mut self, lane: Lane, idx: u8, a: Val) -> Val { self.op(Op::Extract { lane, idx, a }) }
    pub fn replace(&mut self, lane: Lane, idx: u8, a: Val, v: Val) -> Val { self.op(Op::Replace { lane, idx, a, v }) }

    fn get(&mut self, v: Var) -> Val {
        if let Some(x) = self.vars[v.0 as usize] { return x }
        let x = self.op(Op::Get(v));
        self.vars[v.0 as usize] = Some(x);
        x
    }
    fn set(&mut self, v: Var, x: Val) {
        if self.vars[v.0 as usize] == Some(x) { return }
        self.op(Op::Set(v, x));
        self.vars[v.0 as usize] = Some(x);
    }
    pub fn thumb(&self) -> bool { self.flags & KEY_THUMB != 0 }
    /// Address of the current instruction.
    pub fn pc(&self) -> u32 { self.pc }
    /// Value the current instruction reads from core register `n`, 15 included.
    pub fn reg(&mut self, n: u32) -> Val {
        if n == 15 { let v = self.pc.wrapping_add(if self.thumb() { 4 } else { 8 }); return self.i32(v) }
        self.get(Var(n as u8))
    }
    /// Writes core register `n`, which must not be 15.
    pub fn set_reg(&mut self, n: u32, v: Val) {
        debug_assert!(n < 15);
        let v = match self.pred {
            None => v,
            Some((c, true)) => { let old = self.reg(n); self.select(c, v, old) }
            Some((c, false)) => { let old = self.reg(n); self.select(c, old, v) }
        };
        self.set(Var(n as u8), v);
    }

    fn exit(&mut self, e: ExitDesc) -> ExitId {
        let i = self.exits.iter().rposition(|x| *x == e).unwrap_or_else(|| { self.exits.push(e); self.exits.len() - 1 });
        ExitId(i as u16)
    }
    fn next_exit(&mut self, pc: u32, it: u8, thumb: bool) -> ExitId {
        self.exit(ExitDesc { code: BlockExit::Next, pc: Some(pc), it, thumb, kinds: self.kinds, stay: false })
    }
    /// Exit after unmasking an interrupt: the caller must look for a pending one first.
    fn stay_exit(&mut self, pc: u32, it: u8) -> ExitId {
        let thumb = self.thumb();
        self.exit(ExitDesc { code: BlockExit::Next, pc: Some(pc), it, thumb, kinds: self.kinds, stay: true })
    }
    /// Exit that runs the current instruction in the interpreter.
    pub fn resume(&mut self) -> ExitId {
        self.exit(ExitDesc { code: BlockExit::Interpret, pc: Some(self.pc), it: self.it, thumb: self.thumb(), kinds: self.kinds, stay: false })
    }
    /// Leaves to the interpreter at the current instruction if the I32 `cond` is zero.
    pub fn guard(&mut self, cond: Val) { let exit = self.resume(); self.op(Op::Guard { cond, exit }); }
    /// Guest load of at most 32 bits; any alignment, MMIO allowed.
    pub fn load(&mut self, addr: Val, mem: Mem, user: bool) -> Val { let exit = self.resume(); self.op(Op::Load { addr, mem, user, exit }) }
    pub fn store(&mut self, addr: Val, val: Val, mem: Mem, user: bool) { let exit = self.resume(); self.op(Op::Store { addr, val, mem, user, exit }); }
    /// Checks a whole access of 1..=64 bytes once; see `Op::HostAddr`.
    pub fn host_addr(&mut self, addr: Val, len: u32, align: u32, write: bool) -> Val {
        debug_assert!((1..=64).contains(&len) && align.is_power_of_two());
        let exit = self.resume();
        self.op(Op::HostAddr { addr, len: len as u8, align: align as u8, write, exit })
    }
    pub fn host_load(&mut self, ptr: Val, off: u32, mem: Mem) -> Val { self.op(Op::HostLoad { ptr, off: off as u8, mem, atomic: false }) }
    pub fn host_store(&mut self, ptr: Val, off: u32, mem: Mem, val: Val) { self.op(Op::HostStore { ptr, off: off as u8, val, mem }); }
    pub fn load_state(&mut self, off: usize, ty: Ty) -> Val { self.op(Op::LoadState { off: off as u16, ty }) }
    pub fn store_state(&mut self, off: usize, val: Val) { self.op(Op::StoreState { off: off as u16, val }); }

    /// S register as F32, `n` < 32.
    pub fn s(&mut self, n: u32) -> Val {
        let n = n as usize & 31;
        if let Some(v) = self.s[n] { return v }
        let v = self.load_state(offset_of!(CpuState, d) + n * 4, Ty::F32);
        self.s[n] = Some(v);
        v
    }
    pub fn set_s(&mut self, n: u32, v: Val) {
        let n = n as usize & 31;
        self.store_state(offset_of!(CpuState, d) + n * 4, v);
        self.s[n] = Some(v);
        (self.d[n / 2], self.df[n / 2], self.q[n / 4]) = (None, None, None);
    }
    /// D register as I64, `n` < 32.
    pub fn d(&mut self, n: u32) -> Val {
        let n = n as usize & 31;
        if let Some(v) = self.d[n] { return v }
        let v = match self.df[n] { Some(x) => self.un(I64ReinterpretF64, x), None => self.load_state(offset_of!(CpuState, d) + n * 8, Ty::I64) };
        self.d[n] = Some(v);
        v
    }
    /// D register as F64.
    pub fn df(&mut self, n: u32) -> Val {
        let n = n as usize & 31;
        if let Some(v) = self.df[n] { return v }
        let v = match self.d[n] { Some(x) => self.un(F64ReinterpretI64, x), None => self.load_state(offset_of!(CpuState, d) + n * 8, Ty::F64) };
        self.df[n] = Some(v);
        v
    }
    fn write_d(&mut self, n: usize, v: Val) {
        self.store_state(offset_of!(CpuState, d) + n * 8, v);
        (self.d[n], self.df[n], self.q[n / 2]) = (None, None, None);
        if n < 16 { (self.s[n * 2], self.s[n * 2 + 1]) = (None, None) }
    }
    /// Writes a D register from an I64.
    pub fn set_d(&mut self, n: u32, v: Val) { let n = n as usize & 31; self.write_d(n, v); self.d[n] = Some(v) }
    /// Writes a D register from an F64.
    pub fn set_df(&mut self, n: u32, v: Val) { let n = n as usize & 31; self.write_d(n, v); self.df[n] = Some(v) }
    /// Q register, `n` < 16.
    pub fn q(&mut self, n: u32) -> Val {
        let n = n as usize & 15;
        if let Some(v) = self.q[n] { return v }
        // Two recent 64-bit stores would not forward to a 128-bit load.
        let v = match (self.d[n * 2], self.d[n * 2 + 1]) {
            (Some(a), Some(b)) => { let v = self.un(I64x2Splat, a); self.replace(Lane::I64x2, 1, v, b) }
            _ => self.load_state(offset_of!(CpuState, d) + n * 16, Ty::V128),
        };
        self.q[n] = Some(v);
        v
    }
    pub fn set_q(&mut self, n: u32, v: Val) {
        let n = n as usize & 15;
        self.store_state(offset_of!(CpuState, d) + n * 16, v);
        for d in [n * 2, n * 2 + 1] {
            (self.d[d], self.df[d]) = (None, None);
            if d < 16 { (self.s[d * 2], self.s[d * 2 + 1]) = (None, None) }
        }
        self.q[n] = Some(v);
    }
    /// FPSCR mode bits (`KEY_FPSCR`) the region was compiled for.
    pub fn fpscr_mode(&self) -> u32 { self.flags & KEY_FPSCR }
    pub fn fpscr(&mut self) -> Val {
        if let Some(v) = self.fpscr { return v }
        let v = self.load_state(offset_of!(CpuState, fpscr), Ty::I32);
        self.fpscr = Some(v);
        v
    }
    /// The mode bits must stay as they are.
    pub fn set_fpscr(&mut self, v: Val) { self.store_state(offset_of!(CpuState, fpscr), v); self.fpscr = Some(v) }

    // Flags ---------------------------------------------------------------------------------

    /// Sets NZCV from bits 31:28.
    pub fn set_nzcv(&mut self, v: Val) { self.set(Var::FLAGS, v); self.kinds = Kinds::PACKED; self.result = None }
    fn set_nz(&mut self, r: Val) { self.set(Var::NZ, r); self.kinds.0[0] = Part { kind: Kind::Own, lazy: false }; self.result = None }
    fn set_c(&mut self, c: Val) { self.set(Var::C, c); self.kinds.0[1] = Part { kind: Kind::Own, lazy: false } }
    /// Flags of `a - b` or `a + b`; `r` is the result if the instruction needs it anyway.
    fn set_arith(&mut self, kind: Kind, a: Val, b: Val, r: Option<Val>) {
        self.set(Var::A, a);
        self.set(Var::B, b);
        self.kinds = Kinds::all(kind);
        self.result = r;
    }
    fn lazy(&mut self, part: usize, v: Val, packed_bit: u32) -> Val {
        if !self.kinds.0[part].lazy { return v }
        let p = self.packed(packed_bit);
        let l = self.get(LAZY[part]);
        self.select(l, v, p)
    }
    fn packed(&mut self, bit: u32) -> Val { let v = self.get(Var::FLAGS); let v = self.bini(I32ShrU, v, bit); self.bini(I32And, v, 1) }
    fn arith(&mut self) -> (Val, Val) { (self.get(Var::A), self.get(Var::B)) }
    /// A value with the sign N and zero iff Z, for a non-packed N/Z source.
    fn nz(&mut self) -> Val {
        match self.kinds.0[0].kind {
            Kind::Own => self.get(Var::NZ),
            k => {
                if let Some(r) = self.result { return r }
                let (a, b) = self.arith();
                let r = self.bin(if k == Kind::Sub { I32Sub } else { I32Add }, a, b);
                self.result = Some(r);
                r
            }
        }
    }
    fn flag_z(&mut self) -> Val {
        if self.kinds.0[0].kind == Kind::Packed { return self.packed(30) }
        let r = self.nz();
        let z = self.un(I32Eqz, r);
        self.lazy(0, z, 30)
    }
    fn flag_n(&mut self) -> Val {
        if self.kinds.0[0].kind == Kind::Packed { return self.packed(31) }
        let r = self.nz();
        let n = self.bini(I32ShrU, r, 31);
        self.lazy(0, n, 31)
    }
    fn flag_c(&mut self) -> Val {
        let c = match self.kinds.0[1].kind {
            Kind::Packed => return self.packed(29),
            Kind::Own => self.get(Var::C),
            Kind::Sub => { let (a, b) = self.arith(); self.bin(I32GeU, a, b) }
            Kind::Add => { let (a, b) = self.arith(); let r = self.bin(I32Add, a, b); self.bin(I32LtU, r, a) }
        };
        self.lazy(1, c, 29)
    }
    fn flag_v(&mut self) -> Val {
        let sign = match self.kinds.0[2].kind {
            Kind::Packed => return self.packed(28),
            Kind::Own => self.get(Var::A),
            k => {
                let (a, b) = self.arith();
                let r = self.bin(if k == Kind::Sub { I32Sub } else { I32Add }, a, b);
                let x = self.bin(I32Xor, a, r);
                let y = if k == Kind::Sub { self.bin(I32Xor, a, b) } else { self.bin(I32Xor, b, r) };
                self.bin(I32And, x, y)
            }
        };
        let v = self.bini(I32ShrU, sign, 31);
        self.lazy(2, v, 28)
    }
    /// NZCV in bits 31:28, other bits zero.
    fn pack(&mut self) -> Val {
        let mask = (0..3).filter(|i| self.kinds.0[*i].kind == Kind::Packed).fold(0, |m, i| m | PART_MASK[i]);
        let mut acc = if mask == 0 { self.i32(0) } else { let v = self.get(Var::FLAGS); self.bini(I32And, v, mask) };
        for (part, bits) in [(0, &[31, 30][..]), (1, &[29]), (2, &[28])] {
            if self.kinds.0[part].kind == Kind::Packed { continue }
            for b in bits {
                let v = match b { 31 => self.flag_n(), 30 => self.flag_z(), 29 => self.flag_c(), _ => self.flag_v() };
                let v = self.bini(I32Shl, v, *b);
                acc = self.bin(I32Or, acc, v);
            }
        }
        acc
    }
    /// I32 that is non-zero iff condition `cond` (0..=13) holds.
    fn condition(&mut self, cond: u8) -> Val {
        let static_nz = self.kinds.0[0].kind != Kind::Packed && !self.kinds.0[0].lazy;
        if self.kinds == Kinds::all(Kind::Sub) && !(cond < 2 && self.result.is_some()) && !matches!(cond, 4..=7) {
            let op = [I32Eq, I32Ne, I32GeU, I32LtU, I32Eq, I32Eq, I32Eq, I32Eq, I32GtU, I32LeU, I32GeS, I32LtS, I32GtS, I32LeS][cond as usize];
            let (a, b) = self.arith();
            return self.bin(op, a, b);
        }
        match cond {
            1 if static_nz => return self.nz(),
            4 | 5 if static_nz => { let r = self.nz(); return self.bini(if cond == 4 { I32LtS } else { I32GeS }, r, 0) }
            _ => {}
        }
        let base = match cond >> 1 {
            0 => self.flag_z(),
            1 => self.flag_c(),
            2 => self.flag_n(),
            3 => self.flag_v(),
            4 => { let (c, z) = (self.flag_c(), self.flag_z()); let nz = self.un(I32Eqz, z); self.bin(I32And, c, nz) }
            k => {
                // LT, or LE; the condition with bit 0 clear is their inverse.
                let (n, v) = (self.flag_n(), self.flag_v());
                let mut lt = self.bin(I32Xor, n, v);
                if k == 6 { let z = self.flag_z(); lt = self.bin(I32Or, lt, z) }
                return if cond & 1 != 0 { lt } else { self.un(I32Eqz, lt) };
            }
        };
        if cond & 1 != 0 { self.un(I32Eqz, base) } else { base }
    }

    // Blocks --------------------------------------------------------------------------------

    fn new_block(&mut self) -> BlockId {
        self.blocks.push(Blk { spans: Vec::new(), term: NO_TERM, out: Kinds::PACKED, entry: Kinds::PACKED, insns: 0 });
        BlockId((self.blocks.len() - 1) as u16)
    }
    fn forget(&mut self) {
        self.vars = [None; Var::COUNT];
        self.result = None;
        (self.s, self.d, self.df, self.q, self.fpscr) = ([None; 32], [None; 32], [None; 32], [None; 16], None);
        self.facts = Default::default();
    }
    /// Starts lifting `id` after all its forward predecessors; false if nothing reaches it.
    fn begin(&mut self, id: BlockId, force: &mut Force) -> bool {
        let entry = id.0 == 0;
        let mut kinds = if entry { Some(Kinds::PACKED) } else { None };
        let mut conflict = *force == Force::Packed;
        let mut join = |k: Kinds| match kinds {
            None => kinds = Some(k),
            Some(x) => match x.merge(k) { Some(m) => kinds = Some(m), None => conflict = true },
        };
        let mut reached = entry;
        for p in &self.order {
            let p = &self.blocks[*p as usize];
            if p.term.targets().any(|t| t == Target::Block(id)) { join(p.out); reached = true }
        }
        if !reached { return false }
        if let Force::Merge(k) = *force { join(k) }
        let kinds = if conflict { *force = Force::Packed; Kinds::PACKED } else { kinds.unwrap_or(Kinds::PACKED) };
        for i in 0..self.order.len() {
            let p = self.order[i];
            if self.blocks[p as usize].term.targets().any(|t| t == Target::Block(id)) { self.convert(p, kinds) }
        }
        self.order.push(id.0);
        self.cur = id.0;
        self.start = self.insts.len() as u16;
        self.forget();
        self.kinds = kinds;
        self.blocks[id.0 as usize].entry = kinds;
        true
    }
    fn end(&mut self, term: Term) {
        let span = Span { start: self.start, end: self.insts.len() as u16 };
        let b = &mut self.blocks[self.cur as usize];
        b.spans.push(span);
        b.term = term;
        b.out = self.kinds;
    }
    /// Appends code to finished block `p` that turns its flags into the representation `to`. What
    /// `p` had stays valid, so its other successors are unaffected.
    fn convert(&mut self, p: u16, to: Kinds) {
        let from = self.blocks[p as usize].out;
        if from == to { return }
        self.forget();
        self.kinds = from;
        let start = self.insts.len() as u16;
        if (0..3).any(|i| to.0[i].kind == Kind::Packed && from.0[i].kind != Kind::Packed) {
            let v = self.pack();
            self.set(Var::FLAGS, v);
        }
        for i in 0..3 {
            if to.0[i].lazy && !from.0[i].lazy {
                let v = self.i32((from.0[i].kind != Kind::Packed) as u32);
                self.set(LAZY[i], v);
            }
        }
        let span = Span { start, end: self.insts.len() as u16 };
        self.blocks[p as usize].spans.push(span);
    }

    // Instructions --------------------------------------------------------------------------

    /// Second operand and its shifter carry-out (0 or 1), `None` when C is unchanged.
    fn src(&mut self, src: Src, carry: bool) -> (Val, Option<Val>) {
        let (rm, sh, n) = match src {
            Src::Imm(v, c) => return (self.i32(v), c.filter(|_| carry).map(|c| self.i32(c as u32))),
            Src::Reg(r) => return (self.reg(r as u32), None),
            Src::Shift(r, sh, n) => (r, sh, n as u32),
            Src::ShiftReg(rm, sh, rs) => return self.shift_reg(rm, sh, rs, carry),
        };
        let x = self.reg(rm as u32);
        let v = match (sh, n) {
            (Sh::Lsl, n) => self.bini(I32Shl, x, n),
            (Sh::Lsr, 32) => self.i32(0),
            (Sh::Lsr, n) => self.bini(I32ShrU, x, n),
            (Sh::Asr, n) => self.bini(I32ShrS, x, n.min(31)),
            (Sh::Ror, n) => self.bini(I32Rotr, x, n),
            (Sh::Rrx, _) => {
                let c = self.flag_c();
                let (c, x) = (self.bini(I32Shl, c, 31), self.bini(I32ShrU, x, 1));
                self.bin(I32Or, c, x)
            }
        };
        if !carry { return (v, None) }
        let pos = match sh { Sh::Lsl => 32 - n, Sh::Rrx => 0, _ => n - 1 };
        let c = self.bini(I32ShrU, x, pos);
        (v, Some(self.bini(I32And, c, 1)))
    }
    fn shift_reg(&mut self, rm: u8, sh: Sh, rs: u8, carry: bool) -> (Val, Option<Val>) {
        let (x, amount) = (self.reg(rm as u32), self.reg(rs as u32));
        let n = self.bini(I32And, amount, 0xff);
        if sh == Sh::Ror {
            let v = self.bin(I32Rotr, x, n);
            if !carry { return (v, None) }
            let c = self.bini(I32ShrU, v, 31);
            let old = self.flag_c();
            return (v, Some(self.select(n, c, old)));
        }
        if !carry {
            let small = self.bini(I32LtU, n, 32);
            if sh == Sh::Asr { let max = self.i32(31); let n = self.select(small, n, max); return (self.bin(I32ShrS, x, n), None) }
            let v = self.bin(if sh == Sh::Lsl { I32Shl } else { I32ShrU }, x, n);
            let zero = self.i32(0);
            return (self.select(small, v, zero), None);
        }
        // Shift in 64 bits with one extra position that catches the last bit shifted out.
        let (small, max) = (self.bini(I32LtU, n, 63), self.i32(63));
        let clamped = self.select(small, n, max);
        let count = self.un(I64ExtendI32U, clamped);
        let one = self.i64(1);
        let wide = self.un(if sh == Sh::Asr { I64ExtendI32S } else { I64ExtendI32U }, x);
        let (v, c) = if sh == Sh::Lsl {
            let t = self.bin(I64Shl, wide, count);
            let k = self.i64(32);
            let c = self.bin(I64ShrU, t, k);
            (self.un(I32WrapI64, t), self.un(I32WrapI64, c))
        } else {
            let wide = self.bin(I64Shl, wide, one);
            let t = self.bin(if sh == Sh::Asr { I64ShrS } else { I64ShrU }, wide, count);
            let v = self.bin(I64ShrU, t, one);
            (self.un(I32WrapI64, v), self.un(I32WrapI64, t))
        };
        let c = self.bini(I32And, c, 1);
        let old = self.flag_c();
        (v, Some(self.select(n, c, old)))
    }

    /// Result of a data-processing instruction (`None` for compares), with flags set if `s`.
    fn alu(&mut self, op: Alu, s: bool, rn: u8, src: Src) -> Option<Val> {
        let logical = matches!(op, And | Eor | Tst | Teq | Orr | Mov | Bic | Mvn | Orn);
        let (b, carry) = self.src(src, s && logical);
        let a = if matches!(op, Mov | Mvn) { b } else { self.reg(rn as u32) };
        if logical {
            let nb = if matches!(op, Bic | Mvn | Orn) { self.bini(I32Xor, b, u32::MAX) } else { b };
            let r = match op {
                And | Tst | Bic => self.bin(I32And, a, nb),
                Eor | Teq => self.bin(I32Xor, a, b),
                Orr | Orn => self.bin(I32Or, a, nb),
                _ => nb,
            };
            if s { self.set_nz(r); if let Some(c) = carry { self.set_c(c) } }
            return (!op.compare()).then_some(r);
        }
        let (kind, a, b) = match op {
            Sub | Cmp => (Kind::Sub, a, b),
            Rsb => (Kind::Sub, b, a),
            Add | Cmn => (Kind::Add, a, b),
            _ => {
                let c = self.flag_c();
                let (a, b) = match op {
                    Sbc => (a, self.bini(I32Xor, b, u32::MAX)),
                    Rsc => (b, self.bini(I32Xor, a, u32::MAX)),
                    _ => (a, b),
                };
                let t = self.bin(I32Add, a, b);
                let r = self.bin(I32Add, t, c);
                if s {
                    // Carry out of a + b, or out of adding the carry in to it.
                    let (c1, c2) = (self.bin(I32LtU, t, a), self.bin(I32LtU, r, t));
                    let carry = self.bin(I32Or, c1, c2);
                    let (x, y) = (self.bin(I32Xor, a, r), self.bin(I32Xor, b, r));
                    let over = self.bin(I32And, x, y);
                    self.set(Var::A, over);
                    self.kinds.0[2] = Part { kind: Kind::Own, lazy: false };
                    self.set_nz(r);
                    self.set_c(carry);
                }
                return Some(r);
            }
        };
        let r = (!op.compare()).then(|| self.bin(if kind == Kind::Sub { I32Sub } else { I32Add }, a, b));
        if s { self.set_arith(kind, a, b, r) }
        r
    }

    fn wide(&mut self, signed: bool, r: Val) -> Val { self.un(if signed { I64ExtendI32S } else { I64ExtendI32U }, r) }
    fn pair(&mut self, lo: u8, hi: u8) -> Val {
        let (lo, hi) = (self.reg(lo as u32), self.reg(hi as u32));
        let (lo, hi, k) = (self.wide(false, lo), self.wide(false, hi), self.i64(32));
        let hi = self.bin(I64Shl, hi, k);
        self.bin(I64Or, lo, hi)
    }
    fn split(&mut self, v: Val) -> (Val, Val) {
        let k = self.i64(32);
        let hi = self.bin(I64ShrU, v, k);
        (self.un(I32WrapI64, v), self.un(I32WrapI64, hi))
    }
    fn half_reg(&mut self, r: u8, top: bool) -> Val {
        let v = self.reg(r as u32);
        if top { self.bini(I32ShrS, v, 16) } else { self.un(I32Extend16S, v) }
    }
    /// CPSR.Q |= `q` (0 or 1).
    fn set_q_flag(&mut self, q: Val) {
        let (c, q) = (self.get(Var::CPSR), self.bini(I32Shl, q, 27));
        let c = self.bin(I32Or, c, q);
        self.set(Var::CPSR, c);
    }
    /// One parallel add or subtract on the lanes of two vectors: the low word of the result and, for
    /// the plain forms, the GE bits.
    fn parallel(&mut self, form: u8, bytes: bool, sub: bool, mut a: Val, mut b: Val) -> (Val, Option<Val>) {
        let unsigned = form & 4 != 0;
        let pick = |b, h| if bytes { b } else { h };
        let saturate = match (unsigned, sub) {
            (true, true) => pick(I8x16SubSatU, I16x8SubSatU), (true, false) => pick(I8x16AddSatU, I16x8AddSatU),
            (false, true) => pick(I8x16SubSatS, I16x8SubSatS), (false, false) => pick(I8x16AddSatS, I16x8AddSatS),
        };
        let mut ge = None;
        let r = match form & 3 {
            1 => {
                let r = self.bin(match (bytes, sub) { (true, true) => I8x16Sub, (true, false) => I8x16Add, (false, true) => I16x8Sub, _ => I16x8Add }, a, b);
                let set = if !unsigned {
                    // Saturation keeps the sign of the exact result.
                    let (t, zero) = (self.bin(saturate, a, b), self.v128([0; 16]));
                    self.bin(pick(I8x16GeS, I16x8GeS), t, zero)
                } else if sub { self.bin(pick(I8x16GeU, I16x8GeU), a, b) } else { self.bin(pick(I8x16LtU, I16x8LtU), r, a) };
                let m = self.un(I8x16Bitmask, set);
                ge = Some(self.bini(I32And, m, 15));
                r
            }
            2 => self.bin(saturate, a, b),
            _ => {
                // Halving, from the rounding average of unsigned lanes: with top = 2^(n-1),
                // (a - b) >> 1 = avgr(a, !b) - top and (a + b) >> 1 = !avgr(!a, !b). Signed lanes are
                // biased by top, which a difference cancels.
                let top = self.v128(std::array::from_fn(|i| if bytes || i % 2 == 1 { 0x80 } else { 0 }));
                if !unsigned { a = self.bin(V128Xor, a, top); b = self.bin(V128Xor, b, top) }
                let nb = self.un(V128Not, b);
                if !sub { a = self.un(V128Not, a) }
                let mut r = self.bin(pick(I8x16AvgrU, I16x8AvgrU), a, nb);
                if !sub { r = self.un(V128Not, r) }
                if sub || !unsigned { r = self.bin(V128Xor, r, top) }
                r
            }
        };
        (self.extract(Lane::I32x4, 0, r), ge)
    }
    /// `p + ra` with Q on signed overflow; just `p` if `ra` is 15.
    fn accumulate(&mut self, rd: u8, p: Val, ra: u8) {
        let mut r = p;
        if ra != 15 {
            let a = self.reg(ra as u32);
            r = self.bin(I32Add, p, a);
            let (x, y) = (self.bin(I32Xor, p, r), self.bin(I32Xor, a, r));
            let o = self.bin(I32And, x, y);
            let o = self.bini(I32ShrU, o, 31);
            self.set_q_flag(o);
        }
        self.set_reg(rd as u32, r);
    }

    /// Base plus offset: the access address and the write-back value.
    fn address(&mut self, rn: u8, off: Src, add: bool, pre: bool) -> (Val, Val) {
        let base = if rn == 15 { let pc = self.pc.wrapping_add(if self.thumb() { 4 } else { 8 }) & !3; self.i32(pc) } else { self.reg(rn as u32) };
        let (o, _) = self.src(off, false);
        let sum = self.bin(if add { I32Add } else { I32Sub }, base, o);
        (if pre { sum } else { base }, sum)
    }

    /// Lifts a sequential instruction. False if it must be interpreted; then nothing was changed.
    fn lift(&mut self, op: I, literals: Option<&mut Literals>) -> bool {
        match op {
            I::Interpret => return false,
            I::Simd(w) => { let (thumb, pc) = (self.thumb(), self.pc); return simd::translate(self, w, thumb, pc) }
            I::Nop | I::It(_) => {}
            I::Alu { op, s, rd, rn, src } => if let Some(r) = self.alu(op, s, rn, src) { self.set_reg(rd as u32, r) },
            I::Movt { rd, imm } => {
                let v = self.reg(rd as u32);
                let v = self.bini(I32And, v, 0xffff);
                let v = self.bini(I32Or, v, (imm as u32) << 16);
                self.set_reg(rd as u32, v);
            }
            I::Mul { s, sub, rd, rn, rm, ra } => {
                let (a, b) = (self.reg(rn as u32), self.reg(rm as u32));
                let mut r = self.bin(I32Mul, a, b);
                if ra != 15 { let a = self.reg(ra as u32); r = self.bin(if sub { I32Sub } else { I32Add }, a, r) }
                if s { self.set_nz(r) }
                self.set_reg(rd as u32, r);
            }
            I::MulLong { s, signed, acc, lo, hi, rn, rm } => {
                let (a, b) = (self.reg(rn as u32), self.reg(rm as u32));
                let (a, b) = (self.wide(signed, a), self.wide(signed, b));
                let mut r = self.bin(I64Mul, a, b);
                if acc { let c = self.pair(lo, hi); r = self.bin(I64Add, r, c) }
                let (l, h) = self.split(r);
                if s {
                    let nonzero = self.bini(I32Ne, l, 0);
                    let nz = self.bin(I32Or, h, nonzero);
                    self.set_nz(nz);
                }
                self.set_reg(lo as u32, l);
                self.set_reg(hi as u32, h);
            }
            I::Umaal { lo, hi, rn, rm } => {
                let [a, b, c, d] = [rn, rm, lo, hi].map(|r| { let v = self.reg(r as u32); self.wide(false, v) });
                let mut r = self.bin(I64Mul, a, b);
                r = self.bin(I64Add, r, c);
                r = self.bin(I64Add, r, d);
                let (l, h) = self.split(r);
                self.set_reg(lo as u32, l);
                self.set_reg(hi as u32, h);
            }
            I::MulHalf { rd, rn, rm, ra, x, y } => {
                let (a, b) = (self.half_reg(rn, x), self.half_reg(rm, y));
                let p = self.bin(I32Mul, a, b);
                self.accumulate(rd, p, ra);
            }
            I::MulWide { rd, rn, rm, ra, y } => {
                let (a, b) = (self.reg(rn as u32), self.half_reg(rm, y));
                let (a, b, k) = (self.wide(true, a), self.wide(true, b), self.i64(16));
                let p = self.bin(I64Mul, a, b);
                let p = self.bin(I64ShrS, p, k);
                let p = self.un(I32WrapI64, p);
                self.accumulate(rd, p, ra);
            }
            I::MulLongHalf { lo, hi, rn, rm, x, y } => {
                let (a, b) = (self.half_reg(rn, x), self.half_reg(rm, y));
                let p = self.bin(I32Mul, a, b);
                let (p, c) = (self.wide(true, p), self.pair(lo, hi));
                let r = self.bin(I64Add, p, c);
                let (l, h) = self.split(r);
                self.set_reg(lo as u32, l);
                self.set_reg(hi as u32, h);
            }
            I::MulTop { rd, rn, rm, ra, sub, round } => {
                let (a, b) = (self.reg(rn as u32), self.reg(rm as u32));
                let (a, b) = (self.wide(true, a), self.wide(true, b));
                let mut r = self.bin(I64Mul, a, b);
                if ra != 15 {
                    let (c, k) = (self.reg(ra as u32), self.i64(32));
                    let c = self.wide(false, c);
                    let c = self.bin(I64Shl, c, k);
                    r = self.bin(if sub { I64Sub } else { I64Add }, c, r);
                }
                if round { let k = self.i64(0x8000_0000); r = self.bin(I64Add, r, k) }
                let (_, h) = self.split(r);
                self.set_reg(rd as u32, h);
            }
            I::Div { signed, rd, rn, rm } => {
                let (a, b) = (self.reg(rn as u32), self.reg(rm as u32));
                // x / 0 is 0 and MIN / -1 is MIN on ARM; both trap in wasm, so divide by 1 instead.
                let zero = self.un(I32Eqz, b);
                let mut unsafe_ = zero;
                if signed {
                    let (min, neg) = (self.bini(I32Eq, a, 1 << 31), self.bini(I32Eq, b, u32::MAX));
                    let over = self.bin(I32And, min, neg);
                    unsafe_ = self.bin(I32Or, zero, over);
                }
                let one = self.i32(1);
                let divisor = self.select(unsafe_, one, b);
                let q = self.op(Op::Bin(if signed { I32DivS } else { I32DivU }, a, divisor));
                let none = self.i32(0);
                let r = self.select(zero, none, q);
                self.set_reg(rd as u32, r);
            }
            I::Ext { signed, bits, rd, rn, rm, rot } => {
                let v = self.reg(rm as u32);
                let v = self.bini(I32Rotr, v, rot as u32);
                let mut r = match (signed, bits) {
                    (true, 8) => self.un(I32Extend8S, v),
                    (true, _) => self.un(I32Extend16S, v),
                    (false, n) => self.bini(I32And, v, (1 << n) - 1),
                };
                if rn != 15 { let a = self.reg(rn as u32); r = self.bin(I32Add, a, r) }
                self.set_reg(rd as u32, r);
            }
            I::Bfi { rd, rn, lsb, width } => {
                let mask = (u32::MAX >> (32 - width)) << lsb;
                let old = self.reg(rd as u32);
                let mut r = self.bini(I32And, old, !mask);
                if rn != 15 {
                    let v = self.reg(rn as u32);
                    let v = self.bini(I32Shl, v, lsb as u32);
                    let v = self.bini(I32And, v, mask);
                    r = self.bin(I32Or, r, v);
                }
                self.set_reg(rd as u32, r);
            }
            I::Bfx { signed, rd, rn, lsb, width } => {
                let v = self.reg(rn as u32);
                let r = if signed {
                    let v = self.bini(I32Shl, v, 32 - lsb as u32 - width as u32);
                    self.bini(I32ShrS, v, 32 - width as u32)
                } else {
                    let v = self.bini(I32ShrU, v, lsb as u32);
                    self.bini(I32And, v, u32::MAX >> (32 - width))
                };
                self.set_reg(rd as u32, r);
            }
            I::Rev { rd, rm } | I::Rbit { rd, rm } => {
                let mut v = self.reg(rm as u32);
                let (l, r) = (self.bini(I32Rotl, v, 8), self.bini(I32Rotr, v, 8));
                let (l, r) = (self.bini(I32And, l, 0x00ff_00ff), self.bini(I32And, r, 0xff00_ff00));
                v = self.bin(I32Or, l, r);
                if matches!(op, I::Rbit { .. }) {
                    for (n, m) in [(4, 0x0f0f_0f0f), (2, 0x3333_3333), (1, 0x5555_5555)] {
                        let (l, r) = (self.bini(I32And, v, m), self.bini(I32ShrU, v, n));
                        let (l, r) = (self.bini(I32Shl, l, n), self.bini(I32And, r, m));
                        v = self.bin(I32Or, l, r);
                    }
                }
                self.set_reg(rd as u32, v);
            }
            I::Rev16 { rd, rm } | I::Revsh { rd, rm } => {
                let v = self.reg(rm as u32);
                let (l, r) = (self.bini(I32Shl, v, 8), self.bini(I32ShrU, v, 8));
                let (l, r) = (self.bini(I32And, l, 0xff00_ff00), self.bini(I32And, r, 0x00ff_00ff));
                let mut v = self.bin(I32Or, l, r);
                if matches!(op, I::Revsh { .. }) { v = self.un(I32Extend16S, v) }
                self.set_reg(rd as u32, v);
            }
            I::Clz { rd, rm } => { let v = self.reg(rm as u32); let r = self.un(I32Clz, v); self.set_reg(rd as u32, r) }
            I::Pkh { tb, rd, rn, src } => {
                let (b, _) = self.src(src, false);
                let a = self.reg(rn as u32);
                let (hi, lo) = if tb { (a, b) } else { (b, a) };
                let (hi, lo) = (self.bini(I32And, hi, 0xffff_0000), self.bini(I32And, lo, 0xffff));
                let r = self.bin(I32Or, hi, lo);
                self.set_reg(rd as u32, r);
            }
            I::Sat { signed, bits, rd, src } => {
                let (v, _) = self.src(src, false);
                let (min, max) = if signed { ((u32::MAX << (bits - 1)), (1u32 << (bits - 1)) - 1) } else { (0, (1u32 << bits) - 1) };
                let (lo, hi) = (self.i32(min), self.i32(max));
                let (under, over) = (self.bin(I32LtS, v, lo), self.bin(I32GtS, v, hi));
                let r = self.select(over, hi, v);
                let r = self.select(under, lo, r);
                let q = self.bin(I32Or, under, over);
                self.set_q_flag(q);
                self.set_reg(rd as u32, r);
            }
            I::Par { form, lanes, rd, rn, rm } => {
                let (a, mut b) = (self.reg(rn as u32), self.reg(rm as u32));
                let exchange = matches!(lanes, 1 | 2);
                if exchange { b = self.bini(I32Rotr, b, 16) }
                let (a, b) = (self.un(I32x4Splat, a), self.un(I32x4Splat, b));
                let (bytes, sub) = (lanes >= 4, matches!(lanes, 1 | 3 | 7));
                let (mut r, mut ge) = self.parallel(form, bytes, sub, a, b);
                if exchange {
                    // `lanes` 1 subtracts in the low halfword and adds in the high one, 2 the reverse.
                    let (high, high_ge) = self.parallel(form, bytes, !sub, a, b);
                    let (l, h) = (self.bini(I32And, r, 0xffff), self.bini(I32And, high, 0xffff_0000));
                    r = self.bin(I32Or, l, h);
                    if let (Some(low), Some(high)) = (ge, high_ge) {
                        let (l, h) = (self.bini(I32And, low, 3), self.bini(I32And, high, 12));
                        ge = Some(self.bin(I32Or, l, h));
                    }
                }
                if let Some(ge) = ge {
                    let ge = self.bini(I32Shl, ge, 16);
                    let cpsr = self.get(Var::CPSR);
                    let cpsr = self.bini(I32And, cpsr, !GE);
                    let cpsr = self.bin(I32Or, cpsr, ge);
                    self.set(Var::CPSR, cpsr);
                }
                self.set_reg(rd as u32, r);
            }
            I::Sel { rd, rn, rm } => {
                let (a, b, cpsr) = (self.reg(rn as u32), self.reg(rm as u32), self.get(Var::CPSR));
                let ge = self.bini(I32ShrU, cpsr, 16);
                let ge = self.bini(I32And, ge, 15);
                let m = self.bini(I32Mul, ge, 0x0020_4081);
                let m = self.bini(I32And, m, 0x0101_0101);
                let m = self.bini(I32Mul, m, 0xff);
                let x = self.bin(I32Xor, a, b);
                let x = self.bin(I32And, x, m);
                let r = self.bin(I32Xor, x, b);
                self.set_reg(rd as u32, r);
            }
            I::Mem { load, mem, user, rt, rn, off, add, pre, wb } => {
                let (addr, sum) = self.address(rn, off, add, pre);
                if !load {
                    let v = self.reg(rt as u32);
                    self.store(addr, v, mem, user);
                    if wb { self.set_reg(rn as u32, sum) }
                    return true;
                }
                let v = self.load_or_fold(addr, mem, user, literals);
                if wb { self.set_reg(rn as u32, sum) }
                if rt == 15 { self.set(Var::PC, v) } else { self.set_reg(rt as u32, v) }
            }
            I::Dual { load, rt, rt2, rn, off, add, pre, wb } => {
                let (addr, sum) = self.address(rn, off, add, pre);
                let p = self.host_addr(addr, 8, 4, !load);
                if load {
                    let (a, b) = (self.host_load(p, 0, Mem::I32), self.host_load(p, 4, Mem::I32));
                    if wb { self.set_reg(rn as u32, sum) }
                    self.set_reg(rt as u32, a);
                    self.set_reg(rt2 as u32, b);
                } else {
                    let (a, b) = (self.reg(rt as u32), self.reg(rt2 as u32));
                    self.host_store(p, 0, Mem::I32, a);
                    self.host_store(p, 4, Mem::I32, b);
                    if wb { self.set_reg(rn as u32, sum) }
                }
            }
            I::Multi { load, rn, list, up, before, wb } => {
                let len = list.count_ones() * 4;
                let base = self.reg(rn as u32);
                let last = if up { self.bini(I32Add, base, len) } else { self.bini(I32Sub, base, len) };
                let addr = match (up, before) {
                    (true, false) => base,
                    (true, true) => self.bini(I32Add, base, 4),
                    (false, true) => last,
                    (false, false) => self.bini(I32Add, last, 4),
                };
                let p = self.host_addr(addr, len, 4, !load);
                let regs = (0..16u8).filter(|r| list >> r & 1 != 0);
                if load {
                    let mut vals = [p; 16];
                    for (i, _) in regs.clone().enumerate() { vals[i] = self.host_load(p, i as u32 * 4, Mem::I32) }
                    if wb { self.set_reg(rn as u32, last) }
                    for (i, r) in regs.enumerate() { if r == 15 { self.set(Var::PC, vals[i]) } else { self.set_reg(r as u32, vals[i]) } }
                } else {
                    for (i, r) in regs.enumerate() { let v = self.reg(r as u32); self.host_store(p, i as u32 * 4, Mem::I32, v) }
                    if wb { self.set_reg(rn as u32, last) }
                }
            }
            I::Ldrex { mem, rt, rt2, rn, off } => {
                let base = self.reg(rn as u32);
                let addr = self.bini(I32Add, base, off as u32);
                let p = self.host_addr(addr, mem.bytes(), mem.bytes(), false);
                let v = self.op(Op::HostLoad { ptr: p, off: 0, mem, atomic: true });
                let (one, bytes) = (self.i32(1), self.i32(mem.bytes()));
                let wide = if mem == Mem::I64 { v } else { self.wide(false, v) };
                self.store_state(offset_of!(CpuState, excl_valid), one);
                self.store_state(offset_of!(CpuState, excl_va), addr);
                self.store_state(offset_of!(CpuState, excl_bytes), bytes);
                self.store_state(offset_of!(CpuState, excl_value), wide);
                if mem == Mem::I64 { let (l, h) = self.split(v); self.set_reg(rt as u32, l); self.set_reg(rt2 as u32, h) } else { self.set_reg(rt as u32, v) }
            }
            I::Strex { mem, rd, rt, rt2, rn, off } => {
                let base = self.reg(rn as u32);
                let addr = self.bini(I32Add, base, off as u32);
                let p = self.host_addr(addr, mem.bytes(), mem.bytes(), true);
                let valid = self.load_state(offset_of!(CpuState, excl_valid), Ty::I32);
                let va = self.load_state(offset_of!(CpuState, excl_va), Ty::I32);
                let bytes = self.load_state(offset_of!(CpuState, excl_bytes), Ty::I32);
                let old = self.load_state(offset_of!(CpuState, excl_value), Ty::I64);
                let (valid, va, bytes) = (self.bini(I32Ne, valid, 0), self.bin(I32Eq, va, addr), self.bini(I32Eq, bytes, mem.bytes()));
                let cond = self.bin(I32And, valid, va);
                let cond = self.bin(I32And, cond, bytes);
                let (old, new) = if mem == Mem::I64 { (old, self.pair(rt, rt2)) } else { (self.un(I32WrapI64, old), self.reg(rt as u32)) };
                let ok = self.op(Op::HostCas { ptr: p, cond, old, new, mem });
                let zero = self.i32(0);
                self.store_state(offset_of!(CpuState, excl_valid), zero);
                let failed = self.un(I32Eqz, ok);
                self.set_reg(rd as u32, failed);
            }
            I::Clrex => { let zero = self.i32(0); self.store_state(offset_of!(CpuState, excl_valid), zero) }
            I::Fence => { self.op(Op::Fence); }
            I::Msr { src, mask } => { self.msr(src, mask); }
            I::Cps { disable: true, bits } => {
                let cpsr = self.get(Var::CPSR);
                let cpsr = self.bini(I32Or, cpsr, bits as u32);
                self.set(Var::CPSR, cpsr);
            }
            I::Mrs { rd } => {
                // The execution state (IT, J, T) reads as zero.
                let (nzcv, cpsr) = (self.pack(), self.get(Var::CPSR));
                let rest = self.bini(I32And, cpsr, 0x08ff_03df);
                let v = self.bin(I32Or, rest, nzcv);
                self.set_reg(rd as u32, v);
            }
            I::ReadTls { rt, off } => { let v = self.load_state(off as usize, Ty::I32); self.set_reg(rt as u32, v) }
            I::Isb | I::Cps { .. } | I::B { .. } | I::Bl { .. } | I::Bx { .. } | I::Cbz { .. } | I::Tb { .. } => unreachable!("handled as terminators"),
        }
        true
    }

    fn load_or_fold(&mut self, addr: Val, mem: Mem, user: bool, literals: Option<&mut Literals>) -> Val {
        if let (Some(lit), Some(a)) = (literals, self.known(addr))
            && let Some(v) = lit.read(a, mem) { return self.i32(v) }
        self.load(addr, mem, user)
    }

    /// Writes CPSR bits; returns an I32 that is non-zero if this unmasked an interrupt.
    fn msr(&mut self, src: Src, mask: u32) -> Val {
        let (v, _) = self.src(src, false);
        let old = self.get(Var::CPSR);
        let fixed = mask & (MODE | CPSR_E);
        if fixed != 0 {
            let x = self.bin(I32Xor, v, old);
            let x = self.bini(I32And, x, fixed);
            let same = self.un(I32Eqz, x);
            self.guard(same);
        }
        if mask & NZCV != 0 { self.set_nzcv(v) }
        let keep = self.bini(I32And, old, !(mask & !(NZCV | fixed)));
        let new = self.bini(I32And, v, mask & !(NZCV | fixed));
        let new = self.bin(I32Or, keep, new);
        self.set(Var::CPSR, new);
        let cleared = self.bini(I32Xor, v, u32::MAX);
        let cleared = self.bin(I32And, old, cleared);
        self.bini(I32And, cleared, mask & (CPSR_I | CPSR_F))
    }

    /// Lifts an instruction that always leaves the region, and ends the block.
    fn lift_exit(&mut self, insn: &Insn, literals: Option<&mut Literals>) {
        let (thumb, next) = (self.thumb(), insn.next_pc());
        let interwork = match insn.op {
            I::Isb => {
                self.op(Op::Fence);
                let e = self.next_exit(next, insn.next_it(), thumb);
                return self.end(Term::Jump(Target::Exit(e)));
            }
            I::Cps { bits, .. } => {
                let cpsr = self.get(Var::CPSR);
                let cpsr = self.bini(I32And, cpsr, !(bits as u32));
                self.set(Var::CPSR, cpsr);
                let e = self.stay_exit(next, insn.next_it());
                return self.end(Term::Jump(Target::Exit(e)));
            }
            I::Bl { target, thumb: to } => {
                let lr = self.i32(next | thumb as u32);
                self.set_reg(14, lr);
                let e = self.next_exit(target, 0, to);
                return self.end(Term::Jump(Target::Exit(e)));
            }
            I::Bx { rm, link } => {
                let v = self.reg(rm as u32);
                if link { let lr = self.i32(next | thumb as u32); self.set_reg(14, lr) }
                self.set(Var::PC, v);
                true
            }
            I::Tb { rn, rm, half } => {
                let (a, b) = (self.reg(rn as u32), self.reg(rm as u32));
                let b = self.bini(I32Shl, b, half as u32);
                let addr = self.bin(I32Add, a, b);
                let v = self.load(addr, if half { Mem::U16 } else { Mem::U8 }, false);
                let v = self.bini(I32Shl, v, 1);
                let v = self.bini(I32Add, v, self.pc.wrapping_add(4));
                self.set(Var::PC, v);
                false
            }
            I::Alu { op, s, rn, src, .. } => {
                // In Thumb state ADD and MOV to PC do not interwork.
                if let Some(v) = self.alu(op, s, rn, src) { self.set(Var::PC, v) }
                !thumb
            }
            op => {
                if !self.lift(op, literals) {
                    let e = self.resume();
                    return self.end(Term::Jump(Target::Exit(e)));
                }
                true
            }
        };
        let v = self.get(Var::PC);
        if let Some(t) = self.known(v) {
            let to = if interwork { t & 1 != 0 } else { thumb };
            let e = self.next_exit(if to { t & !1 } else { t & !3 }, 0, to);
            return self.end(Term::Jump(Target::Exit(e)));
        }
        let mask = if interwork {
            let t = self.bini(I32And, v, 1);
            let t5 = self.bini(I32Shl, t, 5);
            let cpsr = self.get(Var::CPSR);
            let cpsr = self.bini(I32And, cpsr, !CPSR_T);
            let cpsr = self.bin(I32Or, cpsr, t5);
            self.set(Var::CPSR, cpsr);
            let t1 = self.bini(I32Shl, t, 1);
            self.bini(I32Or, t1, !3)
        } else { self.i32(if thumb { !1 } else { !3 }) };
        let v = self.bin(I32And, v, mask);
        self.set(Var::PC, v);
        let e = self.exit(ExitDesc { code: BlockExit::Next, pc: None, it: 0, thumb, kinds: self.kinds, stay: false });
        self.end(Term::Jump(Target::Exit(e)));
    }
}

fn fold(op: Bin, x: u32, y: u32) -> Option<u32> {
    let (sx, sy) = (x as i32, y as i32);
    Some(match op {
        I32Add => x.wrapping_add(y), I32Sub => x.wrapping_sub(y), I32Mul => x.wrapping_mul(y),
        I32And => x & y, I32Or => x | y, I32Xor => x ^ y,
        I32Shl => x.wrapping_shl(y), I32ShrU => x.wrapping_shr(y), I32ShrS => sx.wrapping_shr(y) as u32,
        I32Rotl => x.rotate_left(y & 31), I32Rotr => x.rotate_right(y & 31),
        I32Eq => (x == y) as u32, I32Ne => (x != y) as u32,
        I32LtU => (x < y) as u32, I32LeU => (x <= y) as u32, I32GtU => (x > y) as u32, I32GeU => (x >= y) as u32,
        I32LtS => (sx < sy) as u32, I32LeS => (sx <= sy) as u32, I32GtS => (sx > sy) as u32, I32GeS => (sx >= sy) as u32,
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------------------
// Region formation

/// The code page as constant data, and the guest bytes the translation has used so far.
struct Literals<'a> { page: &'a [u8; PAGE as usize], base: u32, lo: u32, hi: u32 }
impl Literals<'_> {
    fn touch(&mut self, off: u32, len: u32) { self.lo = self.lo.min(off); self.hi = self.hi.max(off + len) }
    fn read(&mut self, addr: u32, mem: Mem) -> Option<u32> {
        let off = addr.wrapping_sub(self.base);
        let len = mem.bytes();
        if off >= PAGE || off + len > PAGE { return None }
        let mut b = [0; 4];
        b[..len as usize].copy_from_slice(&self.page[off as usize..(off + len) as usize]);
        self.touch(off, len);
        let v = u32::from_le_bytes(b);
        Some(match mem { Mem::S8 => sext(v, 8), Mem::S16 => sext(v, 16), _ => v })
    }
}

/// Requirement on the flag representation at a loop header, found by earlier attempts.
#[derive(Clone, Copy, PartialEq)]
enum Force { None, Merge(Kinds), Packed }

/// Guest basic block: indices into the decoded instructions, followed across single-entry jumps.
#[derive(Default)]
struct GuestBlock { insns: Vec<u16>, next: Vec<u16> }

struct Graph {
    insns: Vec<Insn>,
    /// Instruction index + 1 by halfword offset in the page.
    at: Box<[u16; PAGE as usize / 2]>,
    base: u32,
    /// In reverse postorder; 0 is the entry.
    blocks: Vec<GuestBlock>,
    /// Block by the index of its first instruction, `u16::MAX` if none.
    block_of: Vec<u16>,
    /// Edges that would enter a loop beside its first block and are turned into exits.
    cut: Vec<(u16, u16)>,
}

impl Graph {
    fn slot(&self, pc: u32) -> Option<usize> {
        let off = pc.wrapping_sub(self.base);
        (off < PAGE && off & 1 == 0).then_some(off as usize / 2)
    }
    /// The explored instruction at `pc` if it was decoded with the same IT state.
    fn find(&self, pc: u32, it: u8) -> Option<u16> {
        let i = self.at[self.slot(pc)?].checked_sub(1)?;
        (self.insns[i as usize].it == it).then_some(i)
    }

    fn explore(key: BlockKey, dec: &Decoder, cfg: &Config) -> Self {
        let mut g = Graph { insns: Vec::with_capacity(64), at: Box::new([0; PAGE as usize / 2]), base: dec.base, blocks: Vec::new(), block_of: Vec::new(), cut: Vec::new() };
        let align = if key.flags & KEY_THUMB != 0 { 1 } else { 3 };
        let max = cfg.max_insns.clamp(1, 200) as usize;
        let mut queue = std::collections::VecDeque::from([(key.va, (key.flags >> KEY_IT_SHIFT) as u8)]);
        while let Some((mut pc, mut it)) = queue.pop_front() {
            while let Some(slot) = g.slot(pc) {
                if g.at[slot] != 0 || g.insns.len() == max || pc & align != 0 { break }
                let mut insn = dec.decode(pc, it);
                if insn.cond != 14 && insn.may_unmask() { insn.op = I::Interpret }
                if insn.op == I::Interpret { insn.cond = 14 }
                g.insns.push(insn);
                g.at[slot] = g.insns.len() as u16;
                (pc, it) = (insn.next_pc(), insn.next_it());
                match insn.flow() {
                    Flow::Seq | Flow::CondEnd => {}
                    Flow::Jump(t) => { queue.push_back((t, 0)); break }
                    Flow::Cond(t) => queue.push_back((t, 0)),
                    Flow::End => break,
                }
            }
        }
        g.form_blocks();
        g
    }

    fn form_blocks(&mut self) {
        let n = self.insns.len();
        let mut preds = vec![0u8; n];
        let mut leader = vec![false; n];
        leader[0] = true;
        // Successors: (fall-through, branch target).
        let succ: Vec<[Option<u16>; 2]> = (0..n as u16).map(|i| {
            let n = &self.insns[i as usize];
            let (pc, it) = (n.next_pc(), n.next_it());
            match n.flow() {
                Flow::Seq | Flow::CondEnd => [self.find(pc, it), None],
                Flow::Jump(t) => [None, self.find(t, 0)],
                Flow::Cond(t) => [self.find(pc, it), self.find(t, 0)],
                Flow::End => [None, None],
            }
        }).collect();
        for (i, s) in succ.iter().enumerate() {
            let branches = matches!(self.insns[i].flow(), Flow::Cond(_) | Flow::CondEnd);
            for j in s.iter().flatten() {
                preds[*j as usize] = preds[*j as usize].saturating_add(1);
                leader[*j as usize] |= branches || preds[*j as usize] > 1;
            }
        }
        let build = |first: u16| {
            let mut b = GuestBlock::default();
            let mut i = first;
            loop {
                b.insns.push(i);
                let s = succ[i as usize];
                match (self.insns[i as usize].flow(), s) {
                    (Flow::Seq, [Some(j), _]) | (Flow::Jump(_), [_, Some(j)]) if !leader[j as usize] => i = j,
                    _ => { b.next.extend(s.iter().flatten()); break }
                }
            }
            // Visiting the highest address first places it last, which keeps loop bodies together.
            b.next.sort_unstable_by_key(|j| std::cmp::Reverse(self.insns[*j as usize].pc));
            b
        };
        // Depth-first postorder with an explicit stack of (block, next successor).
        self.block_of = vec![u16::MAX; n];
        let mut seen = vec![false; n];
        seen[0] = true;
        let mut stack = vec![(0u16, build(0), 0usize)];
        while let Some((_, b, k)) = stack.last_mut() {
            if let Some(&j) = b.next.get(*k) {
                *k += 1;
                if !std::mem::replace(&mut seen[j as usize], true) { stack.push((j, build(j), 0)) }
            } else if let Some((_, b, _)) = stack.pop() { self.blocks.push(b) }
        }
        self.blocks.reverse();
        for (i, b) in self.blocks.iter().enumerate() { self.block_of[b.insns[0] as usize] = i as u16 }
        self.cut_loop_entries();
    }

    fn cut_loop_entries(&mut self) {
        let edges: Vec<(u16, u16)> = self.blocks.iter().enumerate()
            .flat_map(|(i, b)| b.next.iter().map(move |j| (i as u16, *j)))
            .map(|(i, j)| (i, self.block_of[j as usize])).collect();
        let spans = loop_spans(edges.iter().filter(|(a, b)| b <= a).map(|(a, b)| (*b, *a)).collect());
        self.cut = edges.into_iter().filter(|(a, b)| spans.iter().any(|(first, last)| a < first && first < b && b <= last)).collect();
    }
}

/// Merges `(first, last)` back-edge spans until they are nested or disjoint; outer loops come first.
fn loop_spans(mut v: Vec<(u16, u16)>) -> Vec<(u16, u16)> {
    loop {
        v.sort_unstable_by_key(|(a, b)| (*a, std::cmp::Reverse(*b)));
        v.dedup_by_key(|s| s.0);
        let mut changed = false;
        for i in 0..v.len() {
            for j in i + 1..v.len() {
                if v[j].0 <= v[i].1 && v[j].1 > v[i].1 { v[i].1 = v[j].1; changed = true }
            }
        }
        if !changed { return v }
    }
}

struct Lifter<'a, 'p> { b: Builder, g: &'a Graph, force: Vec<Force>, lit: Literals<'p>, fold: bool, insns: u32 }

impl Lifter<'_, '_> {
    fn position(&mut self, n: &Insn) { self.b.pc = n.pc; self.b.it = n.it }
    fn lift(&mut self, n: &Insn) -> bool {
        self.position(n);
        let lit = if self.fold { Some(&mut self.lit) } else { None };
        if !self.b.lift(n.op, lit) { return false }
        self.count(n);
        true
    }
    fn count(&mut self, n: &Insn) { self.insns += 1; self.lit.touch(n.pc.wrapping_sub(self.g.base), n.len as u32) }
    fn account(&mut self, n: usize) { self.b.blocks[self.b.cur as usize].insns += n as u16 }
    /// Ends the block by interpreting the current instruction.
    fn bail(&mut self) { let e = self.b.resume(); self.b.end(Term::Jump(Target::Exit(e))) }

    fn edge(&mut self, from: u16, pc: u32, it: u8) -> Target {
        let exit = |s: &mut Self| { let thumb = s.b.thumb(); s.b.next_exit(pc, it, thumb) };
        let to = self.g.find(pc, it).map(|i| self.g.block_of[i as usize]).filter(|b| *b != u16::MAX);
        match to {
            Some(to) if !self.g.cut.contains(&(from, to)) => if to > from { Target::Block(BlockId(to)) } else { Target::Loop(BlockId(to), exit(self)) },
            _ => Target::Exit(exit(self)),
        }
    }

    /// Lifts everything once; the flag representation of a loop header may prove wrong at its back edges.
    fn attempt(&mut self) -> bool {
        self.b.reset(self.g.blocks.len());
        (self.lit.lo, self.lit.hi, self.insns) = (PAGE, 0, 0);
        for i in 0..self.g.blocks.len() as u16 {
            if self.b.begin(BlockId(i), &mut self.force[i as usize]) { self.block(i) }
        }
        let back: Vec<(u16, u16)> = self.b.order.iter()
            .flat_map(|p| self.b.blocks[*p as usize].term.targets().filter_map(|t| match t { Target::Loop(h, _) => Some((*p, h.0)), _ => None })).collect();
        let mut ok = true;
        for (p, h) in &back {
            let (entry, out) = (self.b.blocks[*h as usize].entry, self.b.blocks[*p as usize].out);
            let force = &mut self.force[*h as usize];
            if *force == Force::Packed { continue }
            let known = match *force { Force::Merge(k) => entry.merge(k), _ => Some(entry) };
            match known.and_then(|k| k.merge(out)) {
                Some(m) if m == entry => {}
                Some(m) => { *force = Force::Merge(m); ok = false }
                None => { *force = Force::Packed; ok = false }
            }
        }
        if ok { for (p, h) in back { let to = self.b.blocks[h as usize].entry; self.b.convert(p, to) } }
        ok
    }

    fn block(&mut self, id: u16) {
        let g = self.g;
        let list = &g.blocks[id as usize].insns;
        let mut i = 0;
        while i < list.len() {
            let n = g.insns[list[i] as usize];
            let (next, next_it) = (n.next_pc(), n.next_it());
            self.position(&n);
            if self.b.insts.len() > MAX_OPS {
                let thumb = self.b.thumb();
                let e = self.b.next_exit(n.pc, n.it, thumb);
                return self.b.end(Term::Jump(Target::Exit(e)));
            }
            match n.flow() {
                Flow::Seq if n.cond != 14 => {
                    let Some(used) = self.conditional(&list[i..]) else { return };
                    i += used;
                    if i == list.len() {
                        let last = &g.insns[list[i - 1] as usize];
                        let t = self.edge(id, last.next_pc(), last.next_it());
                        self.b.end(Term::Jump(t));
                    }
                    continue;
                }
                Flow::Seq => {
                    if !self.lift(&n) { return self.bail() }
                    self.account(1);
                    if i + 1 == list.len() { let t = self.edge(id, next, next_it); self.b.end(Term::Jump(t)) }
                }
                Flow::Jump(t) => {
                    self.count(&n);
                    self.account(1);
                    if i + 1 == list.len() { let t = self.edge(id, t, 0); self.b.end(Term::Jump(t)) }
                }
                Flow::Cond(t) => {
                    let cond = match n.op {
                        I::Cbz { rn, nonzero, .. } => { let v = self.b.reg(rn as u32); if nonzero { v } else { self.b.un(I32Eqz, v) } }
                        _ => self.b.condition(n.cond),
                    };
                    self.count(&n);
                    self.account(1);
                    let (then, other) = (self.edge(id, t, 0), self.edge(id, next, next_it));
                    self.b.end(Term::Branch { cond, then, other });
                }
                Flow::CondEnd if let I::Msr { src, mask } = n.op => {
                    let cond = self.b.msr(src, mask);
                    self.count(&n);
                    self.account(1);
                    let (then, other) = (Target::Exit(self.b.stay_exit(next, next_it)), self.edge(id, next, next_it));
                    self.b.end(Term::Branch { cond, then, other });
                }
                flow @ (Flow::End | Flow::CondEnd) => {
                    if flow == Flow::CondEnd {
                        let cond = self.b.condition(n.cond);
                        self.account(1);
                        let other = self.edge(id, next, next_it);
                        let then = self.b.new_block();
                        self.b.end(Term::Branch { cond, then: Target::Block(then), other });
                        self.b.begin(then, &mut Force::None);
                    } else if n.op != I::Interpret { self.account(1) }
                    if n.op != I::Interpret { self.count(&n) }
                    let lit = if self.fold { Some(&mut self.lit) } else { None };
                    self.b.lift_exit(&n, lit);
                }
            }
            i += 1;
        }
    }

    /// Lifts the leading run of instructions under one condition or its inverse, and returns its
    /// length; `None` if no path continues.
    fn conditional(&mut self, list: &[u16]) -> Option<usize> {
        let g = self.g;
        let first = g.insns[list[0] as usize].cond;
        let mut run: Vec<Insn> = Vec::with_capacity(4);
        for i in list {
            let n = g.insns[*i as usize];
            if n.cond >> 1 != first >> 1 || n.flow() != Flow::Seq { break }
            run.push(n);
            // Later instructions must look at the new flags.
            if n.sets_flags() { break }
        }
        let cond = self.b.condition(first);
        self.account(run.len());
        if run.len() <= 4 && run.iter().all(Insn::selectable) {
            for n in &run {
                self.b.pred = Some((cond, n.cond == first));
                self.lift(n);
            }
            self.b.pred = None;
            return Some(run.len());
        }
        let has_else = run.iter().any(|n| n.cond != first);
        let then = self.b.new_block();
        let other = if has_else { Some(self.b.new_block()) } else { None };
        let join = self.b.new_block();
        self.b.end(Term::Branch { cond, then: Target::Block(then), other: Target::Block(other.unwrap_or(join)) });
        for (block, on) in [(Some(then), true), (other, false)] {
            let Some(block) = block else { continue };
            self.b.begin(block, &mut Force::None);
            if run.iter().filter(|n| (n.cond == first) == on).all(|n| self.lift(n)) { self.b.end(Term::Jump(Target::Block(join))) } else { self.bail() }
        }
        self.b.begin(join, &mut Force::None).then_some(run.len())
    }
}

/// Translates the code at `key`. `page` is a snapshot of the 4 KiB guest page containing it.
/// The caller must discard the result if the page's code changes during or after the call.
pub fn translate(key: BlockKey, page: &[u8; PAGE as usize], cfg: &Config) -> Region {
    let base = key.va & !(PAGE - 1);
    let dec = Decoder { page, base, flags: key.flags };
    let aligned = key.va & if key.flags & KEY_THUMB != 0 { 1 } else { 3 } == 0;
    if !aligned { return refuse(key) }
    let g = Graph::explore(key, &dec, cfg);
    let force = vec![Force::None; g.blocks.len()];
    let lit = Literals { page, base, lo: PAGE, hi: 0 };
    let mut l = Lifter { b: Builder::new(key.flags), g: &g, force, lit, fold: cfg.fold_literals && key.flags & KEY_WRITABLE == 0, insns: 0 };
    // Every failed attempt weakens a header's representation; give up on laziness if it drags on.
    let mut tries = 0;
    while !l.attempt() {
        tries += 1;
        if tries == 6 { l.force.fill(Force::Packed) }
    }
    if l.insns == 0 { return refuse(key) }
    let span = (base + l.lit.lo, base.wrapping_add(l.lit.hi));
    finish(key, l.b, span, l.insns)
}

/// A region that only asks for its first instruction to be interpreted.
fn refuse(key: BlockKey) -> Region {
    Region {
        key, insts: Vec::new(),
        blocks: vec![Block { ops: Span::default(), term: Term::Jump(Target::Exit(ExitId(0))), insns: 0 }],
        exits: vec![Exit { code: BlockExit::Interpret, pc: Some(key.va), flags: key.flags, stub: None, stay: false }],
        loops: Vec::new(), pool: Vec::new(), load: 0, store: 0, span: (key.va, key.va.wrapping_add(2)), insns: 0,
    }
}

// ---------------------------------------------------------------------------------------------
// Dead code elimination and final layout

const REGS: u32 = 0x7fff;

struct Liveness<'a> { b: &'a Builder, needed: Vec<bool>, live_in: Vec<u32> }
impl Liveness<'_> {
    fn exit(&self, e: ExitId) -> u32 {
        let e = &self.b.exits[e.0 as usize];
        REGS | Var::CPSR.bit() | e.kinds.vars() | if e.pc.is_none() { Var::PC.bit() } else { 0 }
    }
    /// Marks what block `id` needs and returns the variables live on entry.
    fn scan(&mut self, id: u16) -> u32 {
        let b = self.b;
        let blk = &b.blocks[id as usize];
        let mut live = blk.term.targets().fold(0, |m, t| m | match t {
            Target::Block(b) => self.live_in[b.0 as usize],
            Target::Loop(b, e) => self.live_in[b.0 as usize] | self.exit(e),
            Target::Exit(e) => self.exit(e),
        });
        if let Term::Branch { cond, .. } = blk.term { self.needed[cond.0 as usize] = true }
        // State bytes overwritten later in the block with no possible exit or read in between.
        let mut dead: Vec<(u16, u16)> = Vec::new();
        for i in blk.spans.iter().rev().flat_map(|s| s.range().rev()) {
            let op = &b.insts[i];
            match *op {
                Op::Set(v, _) => {
                    if live & v.bit() == 0 { continue }
                    live &= !v.bit();
                }
                Op::StoreState { off, val } => {
                    let end = off + size(b.ty(val));
                    if dead.iter().any(|(a, z)| *a <= off && end <= *z) { continue }
                    dead.push((off, end));
                }
                _ if !op.has_effect() && !self.needed[i] => continue,
                Op::Get(v) => live |= v.bit(),
                Op::LoadState { off, ty } => { let end = off + size(Some(ty)); dead.retain(|(a, z)| end <= *a || *z <= off) }
                _ => {}
            }
            if let Some(e) = op.exit() { live |= self.exit(e); dead.clear() }
            self.needed[i] = true;
            op.uses(|v| self.needed[v.0 as usize] = true);
        }
        live
    }
}
fn size(ty: Option<Ty>) -> u16 { match ty { Some(Ty::I32 | Ty::F32) | None => 4, Some(Ty::I64 | Ty::F64) => 8, Some(Ty::V128) => 16 } }

fn finish(key: BlockKey, mut b: Builder, span: (u32, u32), insns: u32) -> Region {
    let mut l = Liveness { b: &b, needed: Vec::new(), live_in: vec![0; b.blocks.len()] };
    // Live sets only grow, so repeat until the loops settle; marks from the last pass are complete.
    loop {
        l.needed.clear();
        l.needed.resize(b.insts.len(), false);
        let mut changed = false;
        for id in b.order.iter().rev() {
            let live = l.scan(*id);
            changed |= std::mem::replace(&mut l.live_in[*id as usize], live) != live;
        }
        if !changed { break }
    }
    let needed = l.needed;

    let mut rank = vec![u16::MAX; b.blocks.len()];
    for (i, id) in b.order.iter().enumerate() { rank[*id as usize] = i as u16 }
    let mut insts: Vec<Op> = Vec::with_capacity(b.insts.len());
    let mut map = vec![Val(u16::MAX); b.insts.len()];
    let mut exit_map = vec![u16::MAX; b.exits.len()];
    let mut used_exits: Vec<u16> = Vec::new();
    let mut use_exit = |e: ExitId| {
        let slot = &mut exit_map[e.0 as usize];
        if *slot == u16::MAX { *slot = used_exits.len() as u16; used_exits.push(e.0) }
        ExitId(*slot)
    };
    let mut blocks = Vec::with_capacity(b.order.len());
    let mut back = Vec::new();
    for (i, id) in b.order.iter().enumerate() {
        let blk = &b.blocks[*id as usize];
        let start = insts.len() as u16;
        for i in blk.spans.iter().flat_map(|s| s.range()) {
            if !needed[i] { continue }
            let mut op = b.insts[i];
            op.map_uses(|v| map[v.0 as usize]);
            if let Op::Load { exit, .. } | Op::Store { exit, .. } | Op::HostAddr { exit, .. } | Op::Guard { exit, .. } = &mut op { *exit = use_exit(*exit) }
            map[i] = Val(insts.len() as u16);
            insts.push(op);
        }
        let mut target = |t| match t {
            Target::Block(b) => Target::Block(BlockId(rank[b.0 as usize])),
            Target::Loop(b, e) => { let h = rank[b.0 as usize]; back.push((h, i as u16)); Target::Loop(BlockId(h), use_exit(e)) }
            Target::Exit(e) => Target::Exit(use_exit(e)),
        };
        let term = match blk.term {
            Term::Jump(t) => Term::Jump(target(t)),
            Term::Branch { cond, then, other } => Term::Branch { cond: map[cond.0 as usize], then: target(then), other: target(other) },
        };
        blocks.push(Block { ops: Span { start, end: insts.len() as u16 }, term, insns: blk.insns });
    }

    // Exit stubs, shared by exits with the same flag sources and instruction-set state.
    let packs = insts.iter().any(|op| matches!(op, Op::Set(Var::FLAGS, _)));
    let (entry_it, entry_thumb) = ((key.flags >> KEY_IT_SHIFT) as u8, key.flags & KEY_THUMB != 0);
    let descs: Vec<ExitDesc> = used_exits.iter().map(|e| b.exits[*e as usize]).collect();
    let mut stubs: Vec<(ExitDesc, Span)> = Vec::new();
    std::mem::swap(&mut b.insts, &mut insts);
    let mut exits = Vec::with_capacity(descs.len());
    for e in &descs {
        let mut flags = key.flags & !(KEY_THUMB | 0xff << KEY_IT_SHIFT) | (e.it as u32) << KEY_IT_SHIFT;
        if e.pc.is_some() { flags |= e.thumb as u32 }
        let same = |x: &ExitDesc| x.kinds == e.kinds && x.it == e.it && x.thumb == e.thumb;
        let stub = if e.kinds == Kinds::PACKED && !packs && e.it == entry_it && e.thumb == entry_thumb { None }
            else if let Some((_, s)) = stubs.iter().find(|(x, _)| same(x)) { Some(*s) }
            else {
                b.forget();
                b.kinds = e.kinds;
                let start = b.insts.len() as u16;
                let mut cpsr = b.get(Var::CPSR);
                let (mut clear, mut set) = (0, 0);
                if e.it != entry_it { clear |= IT_BITS; set |= (e.it as u32 & 3) << 25 | (e.it as u32 & 0xfc) << 8 }
                if e.thumb != entry_thumb { clear |= CPSR_T; if e.thumb { set |= CPSR_T } }
                let nzcv = (e.kinds != Kinds::PACKED || packs).then(|| b.pack());
                if nzcv.is_some() { clear |= 0xf000_0000 }
                cpsr = b.bini(I32And, cpsr, !clear);
                cpsr = b.bini(I32Or, cpsr, set);
                if let Some(v) = nzcv { cpsr = b.bin(I32Or, cpsr, v) }
                b.set(Var::CPSR, cpsr);
                let s = compact(&mut b.insts, start);
                stubs.push((*e, s));
                Some(s)
            };
        exits.push(Exit { code: e.code, pc: e.pc, flags, stub, stay: e.stay });
    }
    let insts = std::mem::take(&mut b.insts);

    let (mut load, mut store) = (0, 0);
    for op in &insts {
        match op { Op::Get(v) => load |= v.bit(), Op::Set(v, _) => store |= v.bit(), _ => {} }
    }
    store &= REGS | Var::CPSR.bit();
    // A variable stored at every exit must hold its old value on paths that do not set it.
    load = (load | store) & (REGS | Var::CPSR.bit() | Var::FLAGS.bit());
    if packs { load |= Var::FLAGS.bit() }
    let loops = loop_spans(back).into_iter().map(|(a, b)| Loop { first: BlockId(a), last: BlockId(b) }).collect();
    Region { key, insts, blocks, exits, loops, pool: std::mem::take(&mut b.pool), load, store, span, insns }
}

/// Removes unused operations from the straight-line tail `insts[start..]`.
fn compact(insts: &mut Vec<Op>, start: u16) -> Span {
    let base = start as usize;
    let mut needed = vec![false; insts.len() - base];
    for i in (0..needed.len()).rev() {
        needed[i] |= insts[base + i].has_effect();
        if needed[i] { insts[base + i].uses(|v| needed[v.0 as usize - base] = true) }
    }
    let mut map = vec![Val(0); needed.len()];
    let mut out = base;
    for i in 0..needed.len() {
        if !needed[i] { continue }
        let mut op = insts[base + i];
        op.map_uses(|v| map[v.0 as usize - base]);
        map[i] = Val(out as u16);
        insts[out] = op;
        out += 1;
    }
    insts.truncate(out);
    Span { start, end: out as u16 }
}

#[cfg(test)]
pub mod tests {
    use super::super::ir::eval::{self, Flat};
    use super::*;
    use crate::cpu::{Trap, arm, thumb};

    const CODE: u32 = 0x8000_4000;
    const DATA: u32 = CODE + 0x1000;
    /// Return address outside all memory.
    const STOP: u32 = 0x9000_0000;

    fn page(mem: &Flat, va: u32) -> &[u8; 4096] {
        let i = ((va & !0xfff) - mem.base) as usize;
        mem.bytes[i..i + 4096].try_into().unwrap()
    }
    fn translate_at(cpu: &CpuState, mem: &Flat, cfg: &Config) -> Region {
        let va = cpu.next_pc;
        let r = translate(BlockKey { pa: va, va, flags: key_flags(cpu) }, page(mem, va), cfg);
        eval::verify(&r);
        r
    }
    /// Translates `code` as if it were at the CPU's `next_pc`; the rest of the page is zero.
    pub fn region(code: &[u8], cpu: &CpuState) -> Region {
        let base = cpu.next_pc & !0xfff;
        let mut mem = Flat { base, bytes: vec![0; 4096], faults: vec![] };
        let at = (cpu.next_pc - base) as usize;
        mem.bytes[at..at + code.len()].copy_from_slice(code);
        translate_at(cpu, &mem, &Config::default())
    }

    /// User-mode CPU at `code`, with data pointers in r1 and sp and `STOP` in lr.
    fn setup(code: &[u32], thumb: bool) -> (CpuState, Flat) {
        let mut mem = Flat { base: CODE, bytes: vec![0; 0x3000], faults: vec![] };
        for (i, w) in code.iter().enumerate() { mem.bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes()) }
        for i in 0x1000..0x3000 { mem.bytes[i] = (i * 7 >> 2) as u8 }
        let mut cpu = CpuState::new(0);
        cpu.cpsr = 0x10 | (thumb as u32) << 5;
        cpu.next_pc = CODE;
        cpu.r[1] = DATA + 0x100;
        cpu.r[13] = DATA + 0x800;
        cpu.r[14] = STOP | thumb as u32;
        (cpu, mem)
    }
    fn interpret(cpu: &mut CpuState, mem: &mut Flat) -> Result<(), Trap> {
        let pc = cpu.next_pc;
        let i = (pc - mem.base) as usize;
        let half = |i: usize| u16::from_le_bytes([mem.bytes[i], mem.bytes[i + 1]]);
        let (a, b) = (half(i), half(i + 2));
        cpu.r[15] = pc;
        let r = if !cpu.thumb() {
            cpu.next_pc = pc.wrapping_add(4);
            arm::step(cpu, mem, (b as u32) << 16 | a as u32)
        } else if thumb::is_wide(a) {
            cpu.next_pc = pc.wrapping_add(4);
            thumb::step(cpu, mem, (a as u32) << 16 | b as u32, true)
        } else {
            cpu.next_pc = pc.wrapping_add(2);
            thumb::step(cpu, mem, a as u32, false)
        };
        cpu.r[15] = 0;
        if r.is_err() { cpu.next_pc = pc }
        r
    }

    /// Runs the code in the interpreter and as regions, and requires the state at every region exit
    /// to occur, in order, in the interpreter's trace. Returns the final state.
    fn check(cpu: &CpuState, mem: &Flat, cfg: &Config, budget: u32) -> (CpuState, Flat) {
        check_within(cpu, mem, cfg, budget, 2000).expect("endless test")
    }
    /// `None` if the interpreter runs for `limit` instructions.
    fn check_within(cpu: &CpuState, mem: &Flat, cfg: &Config, budget: u32, limit: usize) -> Option<(CpuState, Flat)> {
        let mut trace = vec![(cpu.clone(), mem.clone())];
        let inside = |pc: u32| pc.wrapping_sub(CODE) < 0x1000;
        let mut stopped = false;
        while !stopped && trace.len() < limit {
            let (mut c, mut m) = trace.last().unwrap().clone();
            if !inside(c.next_pc) { break }
            stopped = interpret(&mut c, &mut m).is_err();
            if !stopped { trace.push((c, m)) }
        }
        if trace.len() == limit { return None }
        let (mut c, mut m) = (cpu.clone(), mem.clone());
        let mut at = 0;
        while inside(c.next_pc) {
            let r = translate_at(&c, &m, cfg);
            let before = c.next_pc;
            let code = eval::run(&r, &mut c, &mut m, budget);
            match trace[at..].iter().position(|(tc, tm)| *tc == c && *tm == m) {
                Some(n) => at += n,
                None => {
                    let near = trace[at..].iter().find(|(tc, _)| tc.next_pc == c.next_pc);
                    panic!("no such state after block {before:x}\n got {c:x?}\nwant {near:x?}\n{r}");
                }
            }
            if code == BlockExit::Interpret {
                if interpret(&mut c, &mut m).is_err() { break }
                at += 1;
                assert!(trace[at] == (c.clone(), m.clone()));
            }
        }
        assert_eq!(at, trace.len() - 1);
        Some((c, m))
    }
    fn check_all(cpu: &CpuState, mem: &Flat) -> (CpuState, Flat) {
        let end = check(cpu, mem, &Config::default(), u32::MAX);
        for (max_insns, budget) in [(200, 0), (3, 7), (1, 0)] {
            assert!(check(cpu, mem, &Config { max_insns, fold_literals: max_insns == 3 }, budget) == end);
        }
        end
    }

    /// 1: ldrb r3,[r1],#1 / strb r3,[r0],#1 / adds r4,r4,r3 / subs r2,r2,#1 / bne 1b / bx lr
    const COPY: &[u32] = &[0x3b01f811, 0x3b01f800, 0x1e5218e4, 0x4770d1f8];
    /// 1: cmp r0,r1 / subgt r0,r0,r1 / suble r1,r1,r0 / cmpne r1,#0 / bne 1b / movs r2,r0,lsr #3 / bx lr
    const GCD: &[u32] = &[0xe1500001, 0xc0400001, 0xd0411000, 0x13510000, 0x1afffffa, 0xe1b021a0, 0xe12fff1e];
    /// cmp r0,#5 / itete hi / strhi r0,[r1] / ldrls r3,[r1,#4] / addhi r2,r2,#1 / strls r2,[r1,#8] / cmp r0,#1 / it ne / cmpne r2,#2 / beq 1f / ittt mi / addmi r5,r5,#7 / lslsmi r6,r5,#3 / movmi r7,r6 / 1: tst r0,#8 / ite eq / moveq r8,#1 / movne r8,#2 / bx lr
    const IT_MIX: &[u32] = &[0xbf8b2805, 0x684b6008, 0x608a1c52, 0xbf182801, 0xd0042a02, 0x1dedbf42, 0x06c5ea5f, 0xf0104637, 0xbf0c0f08, 0x0801f04f, 0x0802f04f, 0x00004770];
    /// push {r4,r5,r7,lr} / movs r4,#0 / movs r5,#4 / b 3f / 1: movs r3,#3 / 2: add r4,r4,r3 / subs r3,#1 / bgt 2b / str r4,[r1],#4 / 3: subs r5,#1 / bpl 1b / cbz r0,4f / lsrs r0,r0,#1 / 4: adc r0,r0,r4 / pop {r4,r5,r7,pc}
    const NESTED: &[u32] = &[0x2400b5b0, 0xe0052504, 0x441c2303, 0xdcfc3b01, 0x4b04f841, 0xd5f73d01, 0x0840b100, 0x0004eb40, 0x0000bdb0];
    /// adds r4,r0,r2 / adcs r5,r1,r3 / mrs r12,cpsr / subs r6,r0,r2 / sbcs r7,r1,r3 / rscs r8,r1,r3 / movs r9,r0,rrx / adc r10,r9,r1 / lsls r0,r0,r2 / orrs r11,r0,r3,ror r2 / asrs r1,r1,r3 / umlals r4,r5,r0,r1 / sdiv r2,r1,r3 / smlabt r3,r1,r2,r4 / bx lr
    const WIDE: &[u32] = &[0xe0904002, 0xe0b15003, 0xe10fc000, 0xe0506002, 0xe0d17003, 0xe0f18003, 0xe1b09060, 0xe0a9a001, 0xe1b00210, 0xe190b273, 0xe1b01351, 0xe0b54190, 0xe712f311, 0xe10342c1, 0xe12fff1e];
    /// 1: ldrex r2,[r1] / add r2,r0 / strex r3,r2,[r1] / cmp r3,#0 / bne 1b / dmb ish / ldrexd r4,r5,[r1] / adds r4,#1 / adc r5,r5,#0 / strexd r3,r4,r5,[r1] / strex r6,r2,[r1] / clrex / bx lr
    const LOCK: &[u32] = &[0x2f00e851, 0xe8414402, 0x2b002300, 0xf3bfd1f8, 0xe8d18f5b, 0x3401457f, 0x0500f145, 0x4573e8c1, 0x2600e841, 0x8f2ff3bf, 0x00004770];
    /// cmp r0,#3 / bhi 5f / tbb [pc,r0] / .byte 2,4,6,8 / 1: movs r2,#10 / b 5f / 2: movs r2,#20 / b 5f / 3: ldr r2,lit / b 5f / 4: ldr r2,[pc,#8] / 5: bx lr / .align 2 / lit: .word 0x12345678 / .word 0x9abcdef0
    const TABLE: &[u32] = &[0xd80a2803, 0xf000e8df, 0x08060402, 0xe004220a, 0xe0022214, 0xe0004a01, 0x47704a02, 0x12345678, 0x9abcdef0];
    /// cmp r0,#4 / bhs 2f / 1: add r2,r2,#1 / 2: eor r2,r2,r0 / subs r0,r0,#1 / bpl 1b / bx lr
    const MIDLOOP: &[u32] = &[0xe3500004, 0x2a000000, 0xe2822001, 0xe0222000, 0xe2500001, 0x5afffffb, 0xe12fff1e];
    /// cmp r0,#0 / adds r3,r0,#1 / ldmia r1!,{r4,r5,r6} / subs r3,#2 / it eq / ldrdeq r8,r9,[r1],#8 / strd r4,r5,[r1,#-8]! / ldr r7,[r1,r0,lsl #2] / bx lr
    const FAULTS: &[u32] = &[0x1c432800, 0x3b02c970, 0xe8f1bf08, 0xe9618902, 0xf8514502, 0x47707020];

    #[test]
    fn copy_loop_is_one_region_with_exact_faults() {
        let (mut cpu, mut mem) = setup(COPY, true);
        cpu.r[0] = DATA + 0x400;
        cpu.r[2] = 20;
        let r = translate_at(&cpu, &mem, &Config::default());
        assert_eq!(r.loops, [Loop { first: BlockId(0), last: BlockId(0) }]);
        assert!(matches!(r.blocks[0].term, Term::Branch { then: Target::Loop(BlockId(0), _), .. }));
        let (end, m) = check_all(&cpu, &mem);
        assert_eq!(m.bytes[0x1400..0x1414], mem.bytes[0x1100..0x1114]);
        assert_eq!((end.next_pc, end.r[2]), (STOP, 0));
        mem.faults.push(DATA + 0x40a..DATA + 0x40b);
        let (end, _) = check_all(&cpu, &mem);
        assert_eq!((end.next_pc, end.r[0], end.r[2]), (CODE + 4, DATA + 0x40a, 10));
    }

    #[test]
    fn conditional_execution_matches_the_interpreter() {
        for (a, b) in [(48, 36), (7, 7), (0, 0), (1000, 35), (35, 1000), (1, 2)] {
            let (mut cpu, mem) = setup(GCD, false);
            (cpu.r[0], cpu.r[1]) = (a, b);
            check_all(&cpu, &mem);
        }
        for (a, b) in [(0, 0), (1, 1), (1, 9), (2, 2), (5, 2), (6, 1), (8, 0), (9, 5), (0x8000_0001, 7)] {
            let (mut cpu, mem) = setup(IT_MIX, true);
            (cpu.r[0], cpu.r[2], cpu.r[5]) = (a, b, u32::rotate_left(a, 5));
            check_all(&cpu, &mem);
        }
    }

    #[test]
    fn nested_loops_and_calls() {
        for a in 0..4 {
            let (mut cpu, mem) = setup(NESTED, true);
            cpu.r[0] = a;
            let r = translate_at(&cpu, &mem, &Config::default());
            assert!(r.loops.len() == 2 && r.insns == 15, "{r}");
            assert_eq!(check_all(&cpu, &mem).0.next_pc, STOP);
        }
    }

    #[test]
    fn entering_a_loop_in_the_middle() {
        for a in 0..7 {
            let (mut cpu, mem) = setup(MIDLOOP, false);
            cpu.r[0] = a;
            check_all(&cpu, &mem);
        }
    }

    #[test]
    fn carries_and_wide_arithmetic() {
        let v = [0, 1, 31, 32, 33, 0xff, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0x1234_5678];
        for i in 0..10_000 {
            let (mut cpu, mem) = setup(WIDE, false);
            for r in 0..4 { cpu.r[r] = v[i / 10usize.pow(r as u32) % 10] }
            cpu.cpsr |= (i as u32 & 15) << 28;
            check(&cpu, &mem, &Config::default(), 0);
        }
    }

    #[test]
    fn exclusives_follow_the_local_monitor() {
        let (mut cpu, mem) = setup(LOCK, true);
        cpu.r[0] = 5;
        let (end, m) = check_all(&cpu, &mem);
        assert_eq!((end.r[3], end.r[6]), (0, 1));
        assert_ne!(m, mem);
        // The monitor of another address or size must not let a store through.
        cpu.next_pc = CODE + 6;
        (cpu.excl_valid, cpu.excl_va, cpu.excl_bytes) = (1, cpu.r[1], 8);
        assert_eq!(check(&cpu, &mem, &Config { max_insns: 1, ..Default::default() }, 0).0.next_pc, STOP);
    }

    #[test]
    fn literals_and_table_branches() {
        for a in 0..6 {
            let (mut cpu, mem) = setup(TABLE, true);
            cpu.r[0] = a;
            check_all(&cpu, &mem);
        }
        let (mut cpu, mem) = setup(TABLE, true);
        cpu.next_pc = CODE + 0x14;
        let r = translate_at(&cpu, &mem, &Config::default());
        assert!(!r.insts.iter().any(|op| matches!(op, Op::Load { .. })) && r.insts.contains(&Op::I32(0x1234_5678)), "{r}");
        assert_eq!(r.span, (CODE + 0x14, CODE + 0x20));
    }

    #[test]
    fn multiple_transfers_probe_once_and_fault_exactly() {
        let (mut cpu, mut mem) = setup(FAULTS, true);
        let r = translate_at(&cpu, &mem, &Config::default());
        assert_eq!(r.insts.iter().filter(|op| matches!(op, Op::HostAddr { .. })).count(), 3);
        for a in 0..3 {
            cpu.r[0] = a;
            for fault in 0x0fc..0x114 {
                mem.faults = vec![DATA + fault..DATA + fault + 1];
                check_all(&cpu, &mem);
            }
        }
        // Crossing a page is left to the interpreter.
        mem.faults.clear();
        cpu.r[1] = DATA + 0xff8;
        check_all(&cpu, &mem);
        cpu.r[1] += 1;
        assert_eq!(check_all(&cpu, &mem).0.next_pc, CODE + 4);
    }

    #[test]
    fn compare_and_branch_uses_the_operands() {
        // cmp r0, r1; blt .+8; bx lr
        let (cpu, mem) = setup(&[0xe150_0001, 0xba00_0001, 0xe12f_ff1e], false);
        let r = translate_at(&cpu, &mem, &Config::default());
        let Term::Branch { cond, .. } = r.blocks[0].term else { panic!("{r}") };
        assert!(matches!(r.op(cond), Op::Bin(I32LtS, ..)));
        assert!(!r.insts.iter().any(|op| matches!(op, Op::Set(Var::FLAGS | Var::NZ | Var::C, _))), "{r}");
        // Two comparisons in a row: the first leaves no trace.
        let (cpu, mem) = setup(&[0xe150_0001, 0xe152_0003, 0xe12f_ff1e], false);
        let r = translate_at(&cpu, &mem, &Config::default());
        assert_eq!(r.insts.iter().filter(|op| matches!(op, Op::Set(Var::A, _))).count(), 1, "{r}");
    }

    #[test]
    fn unhandled_instructions_exit_before_any_effect() {
        // add r0, r0, #1; svc #0
        let (cpu, mem) = setup(&[0xe280_0001, 0xef00_0000], false);
        let r = translate_at(&cpu, &mem, &Config::default());
        let Term::Jump(Target::Exit(e)) = r.blocks[0].term else { panic!("{r}") };
        assert_eq!((r.exits[e.0 as usize].code, r.exits[e.0 as usize].pc, r.insns), (BlockExit::Interpret, Some(CODE + 4), 1));
        let (mut cpu, mem) = setup(&[0xef00_0000], false);
        assert_eq!(translate_at(&cpu, &mem, &Config::default()).insns, 0);
        cpu.cpsr |= 1 << 9;
        assert_eq!(key_flags(&cpu) & KEY_STRICT, KEY_STRICT);
    }

    /// Exits on the way to which something was unmasked return to the dispatcher.
    #[test]
    fn interrupt_masking_stays_in_generated_code() {
        // cpsid i; mrs r2, cpsr; msr cpsr_fc, r0; cpsid if; add r3, #1; cpsie if; bx lr
        let arm: &[u32] = &[0xf10c_0080, 0xe10f_2000, 0xe129_f000, 0xf10c_00c0, 0xe283_3001, 0xf108_00c0, 0xe12f_ff1e];
        // cpsid i; mrs r2, cpsr; msr cpsr_fc, r0; cpsid if; adds r3, #1; cpsie if; bx lr
        let thumb: &[u32] = &[0xf3ef_b672, 0xf380_8200, 0xb673_8900, 0xb663_3301, 0x0000_4770];
        for (code, t) in [(arm, false), (thumb, true)] {
            for mode in [0x10, 0x13] {
                for (masks, value) in [(0, 0x9000_0000), (0x80, 0x6000_00c0), (0xc0, 0x3800_0040), (0xc0, 0x2000_00d2), (0, 0x2000_02c0)] {
                    let (mut cpu, mem) = setup(code, t);
                    cpu.cpsr = mode | (t as u32) << 5 | masks;
                    cpu.r[0] = value | if value & MODE == 0 { mode } else { 0 };
                    cpu.banked_lr = [cpu.r[14]; 6];
                    let r = translate_at(&cpu, &mem, &Config::default());
                    let stay: Vec<_> = r.exits.iter().filter(|e| e.stay).collect();
                    assert_eq!(stay.len(), if mode == 0x10 { 0 } else { 2 }, "{r}");
                    assert!(stay.iter().all(|e| e.code == BlockExit::Next && e.stub.is_some()));
                    assert_eq!(check_all(&cpu, &mem).0.next_pc, STOP);
                }
            }
        }
    }

    #[test]
    fn parallel_arithmetic_matches_the_interpreter() {
        let mut rng = Rng(8);
        let lanes = [0, 1, 0x7f, 0x80, 0x81, 0xfe, 0xff, 0x55];
        for i in 0..36_000 {
            let mut word = || (0..4).fold(0, |a, _| a << 8 | lanes[(rng.next() >> 20) as usize % 8]);
            let (a, b) = (word(), word());
            let (form, op) = ([1, 2, 3, 5, 6, 7][i % 6], [0, 1, 2, 3, 4, 7][i / 6 % 6]);
            let (mut cpu, mem) = if i & 64 == 0 { setup(&[0xe600_2f11 | form << 20 | op << 5, 0xe12f_ff1e], false) } else {
                let (u, k) = (form >> 2, (form & 3) - 1);
                setup(&[0xf200_fa80 | [1, 2, 6, 5, 0, 0, 0, 4][op as usize] << 4 | (u << 2 | k) << 20 | 1 << 16, 0x4770], true)
            };
            (cpu.r[0], cpu.r[1]) = (a, b);
            assert_eq!(translate_at(&cpu, &mem, &Config::default()).insns, 2);
            check(&cpu, &mem, &Config::default(), 0);
        }
    }

    #[test]
    fn regions_stay_inside_their_page() {
        let (mut cpu, mut mem) = setup(&[], true);
        // adds r0, #1 up to the last halfword, which starts a 32-bit instruction.
        for i in 0..0x7ff { mem.bytes[i * 2..i * 2 + 2].copy_from_slice(&[0x01, 0x30]) }
        mem.bytes[0xffe..0x1002].copy_from_slice(&[0x4f, 0xf0, 0x07, 0x00]); // mov.w r0, #7
        cpu.next_pc = CODE + 0xff0;
        let r = translate_at(&cpu, &mem, &Config::default());
        assert_eq!((r.insns, r.span), (7, (CODE + 0xff0, CODE + 0xffe)));
        assert!(r.exits.iter().any(|e| e.code == BlockExit::Interpret && e.pc == Some(CODE + 0xffe)));
        cpu.next_pc = CODE + 0xf80;
        assert_eq!(translate_at(&cpu, &mem, &Config { max_insns: 10, ..Default::default() }).insns, 10);
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
        }
        fn cpu(&mut self, cpu: &mut CpuState) {
            for r in &mut cpu.r[..15] {
                let v = self.next();
                *r = match v >> 28 { 0..=6 => DATA + (v & 0x1ffc), 7 => DATA + (v & 0x1fff), 8 | 9 => v & 63, 10 => u32::MAX, 11 => 1 << (v & 31), _ => v << 4 };
            }
            cpu.cpsr = cpu.cpsr & 0x3f | self.next() & 0xf80f_0000;
        }
    }
    /// Interprets random instruction words and requires identical results from whatever is translated.
    fn random_words(thumb: bool, seed: u64, count: u32, mut word: impl FnMut(&mut Rng) -> u32) -> u32 {
        let mut rng = Rng(seed);
        let (mut cpu, mem) = setup(&[], thumb);
        let mut image = mem.clone();
        let cfg = Config { max_insns: 1, fold_literals: false };
        let mut translated = 0;
        for _ in 0..count {
            let w = word(&mut rng);
            // A 32-bit Thumb instruction has its first halfword at the lower address.
            let bytes = if thumb { w.rotate_right(16) } else { w }.to_le_bytes();
            cpu.next_pc = CODE + 0x800;
            image.bytes[0x800..0x804].copy_from_slice(&bytes);
            rng.cpu(&mut cpu);
            if thumb && rng.next() & 3 == 0 {
                let it = 8 | rng.next() & 0xf0 | if rng.next() & 1 != 0 { 4 } else { 0 };
                if it < 0xe0 { cpu.cpsr |= (it & 3) << 25 | (it & 0xfc) << 8 }
            }
            cpu.cpsr = cpu.cpsr & !0x1ff | (thumb as u32) << 5 | if rng.next() & 1 != 0 { 0x13 | rng.next() & 0x1c0 } else { 0x10 };
            let r = translate_at(&cpu, &image, &cfg);
            if r.insns == 0 { continue }
            translated += 1;
            let (mut c1, mut m1) = (cpu.clone(), image.clone());
            let code = eval::run(&r, &mut c1, &mut m1, 0);
            if code == BlockExit::Interpret { assert!(c1 == cpu && m1 == image, "{w:08x} changed state before a fault\n{r}"); continue }
            let (mut c2, mut m2) = (cpu.clone(), image.clone());
            let res = interpret(&mut c2, &mut m2);
            assert!(res.is_ok() && c1 == c2 && m1 == m2, "{w:08x} {res:?}\n was {cpu:x?}\n got {c1:x?}\nwant {c2:x?}\n{r}");
        }
        translated
    }
    #[test]
    fn random_instructions_match_the_interpreter() {
        assert!(random_words(false, 1, 40_000, |r| if r.next() & 1 != 0 { r.next() | 0xe000_0000 & !0x1000_0000 } else { r.next() }) > 10_000);
        assert!(random_words(true, 2, 40_000, |r| (0xe800 + r.next() % 0x1800) << 16 | r.next() & 0xffff) > 5_000);
        assert!(random_words(true, 3, 20_000, |r| r.next() % 0xe800 << 16 | 0xbf00) > 10_000);
    }
    /// A random program of `len` halfwords or words: data processing with many flag users, loads,
    /// stores, IT blocks and branches to anywhere in the program, even into 32-bit instructions.
    fn random_program(rng: &mut Rng, flags: u32, len: usize) -> Vec<u8> {
        let blank = [0; 4096];
        let dec = Decoder { page: &blank, base: 0, flags };
        let (thumb, vfp) = (flags & KEY_THUMB != 0, flags & KEY_VFP != 0);
        let mut out = Vec::new();
        let step = if thumb { 2 } else { 4 };
        while out.len() < len * step {
            let r = rng.next();
            let to = (rng.next() as usize % len * step) as i32 - out.len() as i32;
            let (reg, small) = (r >> 4 & 7, r >> 8 & 15);
            if small == 15 && reg < 4 {
                // CPSIE, CPSID, MRS or MSR.
                let word = match (reg, thumb) {
                    (0 | 1, true) => { out.extend((0xb660 | (reg << 4 | r >> 16 & 7) as u16).to_le_bytes()); continue }
                    (2, true) => 0x8000_f3ef | (r >> 16 & 7) << 24,
                    (_, true) => 0x8000_f380 | (r >> 16 & 7) | (1 + r % 15) << 24,
                    (0 | 1, _) => 0xf108_0000 | reg << 18 | (r >> 16 & 7) << 6,
                    (2, _) => 0xe10f_0000 | (r >> 16 & 7) << 12,
                    _ => 0x0120_f000 | (r % 15) << 28 | (1 + (r >> 20) % 15) << 16 | r >> 16 & 7,
                };
                out.extend(word.to_le_bytes());
                continue;
            }
            let word = match (rng.next() % 8, thumb) {
                (5..=7, _) if vfp => {
                    // VFP/NEON; the A32 and T32 encodings differ in the first byte only.
                    let (a, t) = [(0xee, 0xee), (0xf2, 0xef), (0xf3, 0xff), (0xed, 0xed), (0xf4, 0xf9), (0xec, 0xec)][(r >> 24) as usize % 6];
                    let low = r & 0xff_ffff & if a < 0xf0 { 0xff_fbff } else { !0 } | if a < 0xf0 { 0xa00 } else { 0 };
                    if thumb { (t << 24 | low).rotate_right(16) } else { a << 24 | low }
                }
                (0, true) => { let h = 0xd000 | (r % 14) << 8 | (to - 4 >> 1) as u32 & 0xff; out.extend((h as u16).to_le_bytes()); continue }
                (1, true) => { let h = 0xbf00 | (r % 14) << 4 | small.max(1); out.extend((h as u16).to_le_bytes()); continue }
                (2 | 3, true) => { let h = [0x2800, 0x4280, 0x4200, 0x4140, 0x1c40, 0x1e40, 0x0840, 0x4180][reg as usize] | r >> 16 & 0x3f; out.extend((h as u16).to_le_bytes()); continue }
                (4 | 5, true) => { let h = r % 0xd000; if dec.t16(h, 0, 0) != I::Interpret { out.extend((h as u16).to_le_bytes()) } continue }
                (_, true) => { let (a, b) = (0xe800 + r % 0x1400, rng.next() & 0xffff); if dec.t32(a, b, 0, 0) == I::Interpret { continue } a | b << 16 }
                (0, _) => 0x0a00_0000 | (r % 14) << 28 | (to - 8 >> 2) as u32 & 0xff_ffff,
                (1..=3, _) => (r % 15) << 28 | [0x0150_0000, 0x0350_0000, 0x0110_0000, 0x00b0_0000, 0x0250_0000, 0x0090_0000, 0x01b0_0060, 0x02d0_0000][reg as usize] | rng.next() & 0x7_7007 & if reg < 3 { 0x7_0007 } else { !0 },
                _ => { let w = r & 0x0fff_ffff | if small < 8 { 0xe000_0000 } else { small % 14 << 28 }; if dec.a32(w, 0) == I::Interpret { continue } w }
            };
            out.extend(word.to_le_bytes());
        }
        out
    }
    fn random_programs(thumb: bool, vfp: bool, seed: u64, count: u32) -> u32 {
        let mut rng = Rng(seed);
        let mut finished = 0;
        for _ in 0..count {
            let (mut cpu, mut mem) = setup(&[], thumb);
            let len = 4 + rng.next() as usize % 16;
            if vfp {
                (cpu.fpexc, cpu.cp15.cpacr, cpu.fpscr) = (1 << 30, 0xf << 20, 0x0300_0000);
                for d in &mut cpu.d { *d = (rng.next() as u64) << 32 | rng.next() as u64 }
            }
            let code = random_program(&mut rng, key_flags(&cpu), len);
            mem.bytes[..code.len()].copy_from_slice(&code);
            // The program must not read or change itself.
            mem.faults = vec![CODE..DATA];
            rng.cpu(&mut cpu);
            if rng.next() & 1 != 0 { cpu.cpsr |= 0x13 | rng.next() & 0x1c0 }
            for (max_insns, budget) in [(64, 40), (64, 0), (5, 0)] {
                finished += check_within(&cpu, &mem, &Config { max_insns, fold_literals: false }, budget, 200).is_some() as u32;
            }
        }
        finished
    }
    #[test]
    fn random_programs_match_the_interpreter() {
        for vfp in [false, true] {
            assert!(random_programs(true, vfp, 5, 400) > 600);
            assert!(random_programs(false, vfp, 6, 400) > 600);
        }
    }
}
