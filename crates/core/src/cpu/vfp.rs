//! VFPv4-D32 scalar floating point (coprocessors 10 and 11).
//!
//! Arithmetic is done on integers so that NaN payloads, the four rounding modes and the cumulative
//! flags do not depend on the host. Host floats are used only when they cannot differ.
use super::{Access, CpuState, Fault, Memory, Trap};
use crate::bus::Size;

/// Implementer `a` (0x61), VFPv3-or-later hardware without a separate subarchitecture.
pub const FPSID: u32 = 0x6103_0000;
/// 32 D registers, single and double precision, divide, square root, all rounding modes;
/// no trapped exceptions and no short vectors.
pub const MVFR0: u32 = 0x1011_0222;
/// Advanced SIMD with half-precision conversion and fused multiply-accumulate.
pub const MVFR1: u32 = 0x1111_1111;

pub const FPEXC_EN: u32 = 1 << 30;
/// Implemented FPSCR bits. The trap enables read as zero, as MVFR0 announces.
pub const FPSCR_MASK: u32 = 0xfff7_009f;
pub const FPSCR_IOC: u32 = 1;
pub const FPSCR_DZC: u32 = 1 << 1;
pub const FPSCR_OFC: u32 = 1 << 2;
pub const FPSCR_UFC: u32 = 1 << 3;
pub const FPSCR_IXC: u32 = 1 << 4;
pub const FPSCR_IDC: u32 = 1 << 7;
pub const FPSCR_LEN: u32 = 7 << 16;
pub const FPSCR_RMODE: u32 = 3 << 22;
pub const FPSCR_FZ: u32 = 1 << 24;
pub const FPSCR_DN: u32 = 1 << 25;
pub const FPSCR_AHP: u32 = 1 << 26;

// FPSCR.RMode encodings.
const NEAREST: u32 = 0;
const UP: u32 = 1;
const DOWN: u32 = 2;
const TO_ZERO: u32 = 3;

type Step = Result<(), Trap>;

/// Checks CPACR and, unless `system` (FPEXC and ID register access), FPEXC.EN.
fn check_enabled(cpu: &CpuState, system: bool) -> Step {
    let access = match cpu.cp15.cpacr >> 20 & 3 { 3 => true, 1 => cpu.privileged(), _ => false };
    if access && (system || cpu.fpexc & FPEXC_EN != 0) { Ok(()) } else { Err(Trap::Undefined) }
}

/// Executes one A32-encoded coprocessor 10/11 instruction whose condition has already passed.
/// Thumb callers pass the T32 word, which has the same layout with an always-true condition.
pub fn step<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Step {
    if insn >> 28 == 15 || insn >> 9 & 7 != 5 { return Err(Trap::Undefined) }
    match (insn >> 24 & 15, bit(insn, 4)) {
        (0xc | 0xd, _) => {
            check_enabled(cpu, false)?;
            if insn & 0x01a0_0000 == 0 { core_pair(cpu, insn) } else { load_store(cpu, mem, insn) }
        }
        (0xe, false) => {
            check_enabled(cpu, false)?;
            if bit(insn, 8) { data_processing::<F64>(cpu, insn) } else { data_processing::<F32>(cpu, insn) }
        }
        (0xe, true) if bit(insn, 8) => core_scalar(cpu, insn),
        (0xe, true) => match insn >> 21 & 7 {
            0 => core_single(cpu, insn),
            7 => system_register(cpu, insn),
            _ => Err(Trap::Undefined),
        },
        _ => Err(Trap::Undefined),
    }
}

fn bit(insn: u32, n: u32) -> bool { insn >> n & 1 != 0 }
fn field(insn: u32, shift: u32) -> usize { (insn >> shift & 15) as usize }
fn vd<F: Float>(insn: u32) -> usize { F::index(field(insn, 12), insn >> 22 & 1) }
fn vn<F: Float>(insn: u32) -> usize { F::index(field(insn, 16), insn >> 7 & 1) }
fn vm<F: Float>(insn: u32) -> usize { F::index(field(insn, 0), insn >> 5 & 1) }

fn load_store<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Step {
    let (pre, up, writeback, load) = (bit(insn, 24), bit(insn, 23), bit(insn, 21), bit(insn, 20));
    let double = bit(insn, 8);
    if pre == up && writeback { return Err(Trap::Undefined) }
    let n = field(insn, 16);
    let base = if n == 15 { cpu.reg(15) & !3 } else { cpu.r[n] };
    let words = insn & 0xff;
    let moved = if up { base.wrapping_add(words * 4) } else { base.wrapping_sub(words * 4) };
    let first = if double { vd::<F64>(insn) } else { vd::<F32>(insn) };
    let single_register = pre && !writeback;
    let (mut va, count) = if single_register { (moved, 1) } else {
        // An odd word count is FLDMX/FSTMX: the extra word only moves the address.
        let count = if double { words / 2 } else { words } as usize;
        if count == 0 || first + count > 32 || (double && count > 16) || (n == 15 && writeback) {
            return Err(Trap::Undefined);
        }
        (if up { base } else { moved }, count)
    };
    if va & 3 != 0 {
        let (access, fsr) = if load { (Access::Read, 1) } else { (Access::Write, 1 | 1 << 11) };
        return Err(Trap::Fault(Fault { access, fsr, far: va }));
    }
    for i in first..first + count {
        match (double, load) {
            (true, true) => cpu.d[i] = read_double(cpu, mem, va)?,
            (true, false) => write_double(cpu, mem, va, cpu.d[i])?,
            (false, true) => { let v = mem.read(cpu, va, Size::Word, false)?; F32::put(cpu, i, v.into()) }
            (false, false) => mem.write(cpu, va, Size::Word, F32::get(cpu, i) as u32, false)?,
        }
        va = va.wrapping_add(if double { 8 } else { 4 });
    }
    if writeback { cpu.r[n] = moved }
    Ok(())
}

// Doubles need only word alignment, so one may straddle two pages.
fn read_double<M: Memory>(cpu: &CpuState, mem: &mut M, va: u32) -> Result<u64, Trap> {
    if va & 7 == 0 { return mem.read64(cpu, va) }
    let low = mem.read(cpu, va, Size::Word, false)?;
    let high = mem.read(cpu, va.wrapping_add(4), Size::Word, false)?;
    Ok(u64::from(high) << 32 | u64::from(low))
}
fn write_double<M: Memory>(cpu: &CpuState, mem: &mut M, va: u32, v: u64) -> Step {
    if va & 7 == 0 { return mem.write64(cpu, va, v) }
    mem.write(cpu, va, Size::Word, v as u32, false)?;
    mem.write(cpu, va.wrapping_add(4), Size::Word, (v >> 32) as u32, false)
}

/// VMOV between two core registers and a D register or two consecutive S registers.
fn core_pair(cpu: &mut CpuState, insn: u32) -> Step {
    let (t, t2) = (field(insn, 12), field(insn, 16));
    let (to_core, double) = (bit(insn, 20), bit(insn, 8));
    let m = if double { vm::<F64>(insn) } else { vm::<F32>(insn) };
    if insn & 0x0040_00d0 != 0x0040_0010 || t == 15 || t2 == 15 || (to_core && t == t2) || (!double && m == 31) {
        return Err(Trap::Undefined);
    }
    if to_core {
        let v = if double { cpu.d[m] } else { F32::get(cpu, m) | F32::get(cpu, m + 1) << 32 };
        (cpu.r[t], cpu.r[t2]) = (v as u32, (v >> 32) as u32);
    } else {
        let (low, high) = (u64::from(cpu.r[t]), u64::from(cpu.r[t2]));
        if double { cpu.d[m] = high << 32 | low } else { F32::put(cpu, m, low); F32::put(cpu, m + 1, high) }
    }
    Ok(())
}

fn core_single(cpu: &mut CpuState, insn: u32) -> Step {
    check_enabled(cpu, false)?;
    let (t, n) = (field(insn, 12), vn::<F32>(insn));
    if t == 15 { return Err(Trap::Undefined) }
    if bit(insn, 20) { cpu.r[t] = F32::get(cpu, n) as u32 } else { let v = cpu.r[t]; F32::put(cpu, n, v.into()) }
    Ok(())
}

/// VMOV between a core register and an 8, 16 or 32-bit lane, and VDUP from a core register.
fn core_scalar(cpu: &mut CpuState, insn: u32) -> Step {
    check_enabled(cpu, false)?;
    let (t, d) = (field(insn, 12), vn::<F64>(insn));
    let (to_core, bit23) = (bit(insn, 20), bit(insn, 23));
    let opc = insn >> 19 & 0xc | insn >> 5 & 3;
    let dup = bit23 && !to_core;
    let (size, lane) = if dup {
        match (bit(insn, 22), bit(insn, 5)) {
            (false, false) => (32, 0),
            (false, true) => (16, 0),
            (true, false) => (8, 0),
            _ => return Err(Trap::Undefined),
        }
    } else if opc & 8 != 0 { (8, opc & 7) }
    else if opc & 1 != 0 { (16, opc >> 1 & 3) }
    else if opc & 2 == 0 && !bit23 { (32, opc >> 2 & 1) }
    else { return Err(Trap::Undefined) };
    // Everything but the 32-bit VMOV is Advanced SIMD, which CPACR.ASEDIS turns off.
    if t == 15 || ((dup || size != 32) && bit(cpu.cp15.cpacr, 31)) { return Err(Trap::Undefined) }
    let mask = u64::MAX >> (64 - size);
    if dup {
        let quad = bit(insn, 21);
        if bit(insn, 6) || (quad && d & 1 != 0) { return Err(Trap::Undefined) }
        // Multiplying by a word with bit 0 of every lane set copies the value to all lanes.
        let v = (u64::from(cpu.r[t]) & mask) * (u64::MAX / mask);
        cpu.d[d] = v;
        if quad { cpu.d[d + 1] = v }
        return Ok(());
    }
    let shift = lane * size;
    if to_core {
        let v = (cpu.d[d] >> shift & mask) as u32;
        let extend = 32 - size;
        cpu.r[t] = if bit23 { v } else { ((v << extend) as i32 >> extend) as u32 };
    } else {
        cpu.d[d] = cpu.d[d] & !(mask << shift) | (u64::from(cpu.r[t]) & mask) << shift;
    }
    Ok(())
}

fn system_register(cpu: &mut CpuState, insn: u32) -> Step {
    let (t, reg) = (field(insn, 12), field(insn, 16));
    let is_fpscr = reg == 1;
    check_enabled(cpu, !is_fpscr)?;
    if !is_fpscr && (!cpu.privileged() || t == 15) { return Err(Trap::Undefined) }
    if bit(insn, 20) {
        let v = match reg {
            0 => FPSID,
            1 => cpu.fpscr,
            6 => MVFR1,
            7 => MVFR0,
            8 => cpu.fpexc,
            _ => return Err(Trap::Undefined),
        };
        if t == 15 { cpu.cpsr = cpu.cpsr & 0x0fff_ffff | v & 0xf000_0000 } else { cpu.r[t] = v }
        return Ok(());
    }
    match reg {
        _ if t == 15 => return Err(Trap::Undefined),
        0 => {} // Read-only; a write only serialises.
        1 => cpu.fpscr = cpu.r[t] & FPSCR_MASK,
        8 => cpu.fpexc = cpu.r[t] & FPEXC_EN,
        _ => return Err(Trap::Undefined),
    }
    Ok(())
}

fn data_processing<F: Float>(cpu: &mut CpuState, insn: u32) -> Step {
    let op = bit(insn, 6);
    let opc1 = insn >> 21 & 4 | insn >> 20 & 3;
    if opc1 == 7 { return extension::<F>(cpu, insn) }
    if cpu.fpscr & FPSCR_LEN != 0 || (opc1 == 4 && op) { return Err(Trap::Undefined) }
    let d = vd::<F>(insn);
    let (n, m) = (F::get(cpu, vn::<F>(insn)), F::get(cpu, vm::<F>(insn)));
    let acc = F::get(cpu, d);
    let sign = F::SIGN;
    let flip = if op { sign } else { 0 };
    let s = &mut cpu.fpscr;
    let v = match opc1 {
        0 => { let p = mul::<F>(n, m, s); add::<F>(acc, p ^ flip, false, s) }
        1 => { let p = mul::<F>(n, m, s); add::<F>(acc ^ sign, p ^ flip, false, s) }
        2 => mul::<F>(n, m, s) ^ flip,
        3 => add::<F>(n, m, op, s),
        4 => div::<F>(n, m, s),
        5 => mul_add::<F>(acc ^ sign, n ^ flip, m, s),
        _ => mul_add::<F>(acc, n ^ flip, m, s),
    };
    F::put(cpu, d, v);
    Ok(())
}

/// One-operand instructions, comparisons, conversions and VMOV (immediate).
fn extension<F: Float>(cpu: &mut CpuState, insn: u32) -> Step {
    let opc2 = insn >> 16 & 15;
    let b7 = bit(insn, 7);
    let (d, m) = (vd::<F>(insn), vm::<F>(insn));
    if cpu.fpscr & FPSCR_LEN != 0 && (!bit(insn, 6) || opc2 < 2) { return Err(Trap::Undefined) }
    if !bit(insn, 6) {
        if insn & 0xa0 != 0 { return Err(Trap::Undefined) }
        F::put(cpu, d, expand_immediate::<F>(opc2 << 4 | insn & 15));
        return Ok(());
    }
    let raw = F::get(cpu, m);
    let s = &mut cpu.fpscr;
    match (opc2, b7) {
        (0, false) => F::put(cpu, d, raw),
        (0, true) => F::put(cpu, d, raw & !F::SIGN),
        (1, false) => F::put(cpu, d, raw ^ F::SIGN),
        (1, true) => { let v = sqrt::<F>(raw, s); F::put(cpu, d, v) }
        (2 | 3, top) if F::FRAC == 23 => {
            let shift = if top { 16 } else { 0 };
            let v = if opc2 == 2 { half_to_single((raw >> shift) as u16, s) } else {
                let half = u64::from(single_to_half(raw as u32, s));
                F::get(cpu, d) & !(0xffff << shift) | half << shift
            };
            F::put(cpu, d, v);
        }
        (4 | 5, signal_quiet) => {
            let other = if opc2 == 5 { 0 } else { raw };
            compare::<F>(F::get(cpu, d), other, signal_quiet, &mut cpu.fpscr);
        }
        (7, true) if F::FRAC == 52 => { let v = convert::<F64, F32>(raw, s); F32::put(cpu, vd::<F32>(insn), v) }
        (7, true) => { let v = convert::<F32, F64>(raw, s); F64::put(cpu, vd::<F64>(insn), v) }
        (8, signed) => {
            let v = F32::get(cpu, vm::<F32>(insn)) as u32;
            let v = if signed { i64::from(v as i32) } else { i64::from(v) };
            let v = from_fixed::<F>(v, 0, &mut cpu.fpscr);
            F::put(cpu, d, v);
        }
        (12 | 13, to_zero) => {
            let mode = if to_zero { TO_ZERO } else { *s >> 22 & 3 };
            let v = to_fixed::<F>(raw, 0, 32, opc2 == 12, mode, s);
            F32::put(cpu, vd::<F32>(insn), v as u64);
        }
        (10 | 11 | 14 | 15, word) => {
            let size: u32 = if word { 32 } else { 16 };
            let Some(fraction) = size.checked_sub((insn & 15) << 1 | insn >> 5 & 1) else { return Err(Trap::Undefined) };
            let unsigned = opc2 & 1 != 0;
            let raw = F::get(cpu, d);
            let s = &mut cpu.fpscr;
            let v = if opc2 & 4 != 0 { to_fixed::<F>(raw, fraction, size, unsigned, TO_ZERO, s) as u64 } else {
                let extend = 64 - size;
                let v = if unsigned { (raw << extend >> extend) as i64 } else { (raw << extend) as i64 >> extend };
                // Fixed to floating point always rounds to nearest.
                let mut nearest = *s & !FPSCR_RMODE;
                let v = from_fixed::<F>(v, fraction, &mut nearest);
                *s |= nearest;
                v
            };
            F::put(cpu, d, v);
        }
        _ => return Err(Trap::Undefined),
    }
    Ok(())
}

fn expand_immediate<F: Float>(imm: u32) -> u64 {
    let imm = u64::from(imm);
    let low_exponent = if imm & 0x40 != 0 { (1 << (F::EXP - 3)) - 1 } else { 1 << (F::EXP - 3) };
    let exponent = low_exponent << 2 | imm >> 4 & 3;
    (imm >> 7) << (F::EXP + F::FRAC) | exponent << F::FRAC | (imm & 15) << (F::FRAC - 4)
}

#[derive(Clone, Copy)]
pub enum HostOp { Add, Sub, Mul, Div, Sqrt }

/// An IEEE 754 binary interchange format; values are held in the low bits of a `u64`.
pub trait Format {
    const FRAC: u32;
    const EXP: u32;
    const SIGN: u64 = 1 << (Self::FRAC + Self::EXP);
    const INFINITY: u64 = ((1 << Self::EXP) - 1) << Self::FRAC;
    const QUIET: u64 = 1 << (Self::FRAC - 1);
    const DEFAULT_NAN: u64 = Self::INFINITY | Self::QUIET;
    /// Exponent of the least significant bit of a denormal.
    const MIN_LSB: i32 = 2 - (1 << (Self::EXP - 1)) - Self::FRAC as i32;
}

/// A format with registers and host arithmetic.
pub trait Float: Format {
    /// Register number from the 4-bit field and the extra bit of an instruction.
    fn index(v: usize, x: u32) -> usize;
    fn get(cpu: &CpuState, i: usize) -> u64;
    fn put(cpu: &mut CpuState, i: usize, v: u64);
    fn host(op: HostOp, a: u64, b: u64) -> u64;
}

pub struct F16;
pub struct F32;
pub struct F64;
impl Format for F16 { const FRAC: u32 = 10; const EXP: u32 = 5; }
impl Format for F32 { const FRAC: u32 = 23; const EXP: u32 = 8; }
impl Format for F64 { const FRAC: u32 = 52; const EXP: u32 = 11; }

impl Float for F32 {
    fn index(v: usize, x: u32) -> usize { v << 1 | x as usize }
    fn get(cpu: &CpuState, i: usize) -> u64 { cpu.d[i >> 1] >> (32 * (i & 1)) & 0xffff_ffff }
    fn put(cpu: &mut CpuState, i: usize, v: u64) {
        let shift = 32 * (i & 1);
        let d = &mut cpu.d[i >> 1];
        *d = *d & !(0xffff_ffff << shift) | (v & 0xffff_ffff) << shift;
    }
    fn host(op: HostOp, a: u64, b: u64) -> u64 {
        let (a, b) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
        let r = match op {
            HostOp::Add => a + b, HostOp::Sub => a - b, HostOp::Mul => a * b,
            HostOp::Div => a / b, HostOp::Sqrt => a.sqrt(),
        };
        r.to_bits().into()
    }
}
impl Float for F64 {
    fn index(v: usize, x: u32) -> usize { (x as usize) << 4 | v }
    fn get(cpu: &CpuState, i: usize) -> u64 { cpu.d[i] }
    fn put(cpu: &mut CpuState, i: usize, v: u64) { cpu.d[i] = v }
    fn host(op: HostOp, a: u64, b: u64) -> u64 {
        let (a, b) = (f64::from_bits(a), f64::from_bits(b));
        let r = match op {
            HostOp::Add => a + b, HostOp::Sub => a - b, HostOp::Mul => a * b,
            HostOp::Div => a / b, HostOp::Sqrt => a.sqrt(),
        };
        r.to_bits()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Class { Finite, Infinite, Quiet, Signalling }

/// An operand; the magnitude of a finite one is `sig * 2^exp`.
#[derive(Clone, Copy)]
struct Operand { bits: u64, class: Class, sign: bool, exp: i32, sig: u64 }
impl Operand {
    fn infinite(&self) -> bool { self.class == Class::Infinite }
    fn zero(&self) -> bool { self.class == Class::Finite && self.sig == 0 }
    fn exact(&self) -> Exact { Exact { sign: self.sign, exp: self.exp, sig: self.sig.into() } }
    /// Significand shifted up to bit 63, with its exponent. `sig` must not be zero.
    fn normalized(&self) -> (u64, i32) {
        let shift = self.sig.leading_zeros();
        (self.sig << shift, self.exp - shift as i32)
    }
}

/// An unrounded result, `sig * 2^exp` with `sig < 2^127`. Bit 0 of `sig` may stand for any
/// non-zero remainder below it, provided `sig` has at least two bits more than the result format.
#[derive(Clone, Copy)]
struct Exact { sign: bool, exp: i32, sig: u128 }

fn unpack<F: Format>(bits: u64, fpscr: &mut u32) -> Operand {
    let sign = bits & F::SIGN != 0;
    let mut sig = bits & ((1 << F::FRAC) - 1);
    let e = (bits & F::INFINITY) >> F::FRAC;
    let (class, exp) = if e == 0 {
        if sig != 0 && *fpscr & FPSCR_FZ != 0 { *fpscr |= FPSCR_IDC; sig = 0 }
        (Class::Finite, F::MIN_LSB)
    } else if bits & F::INFINITY != F::INFINITY {
        sig |= 1 << F::FRAC;
        (Class::Finite, F::MIN_LSB + e as i32 - 1)
    } else if sig == 0 { (Class::Infinite, 0) }
    else if sig & F::QUIET != 0 { (Class::Quiet, 0) }
    else { (Class::Signalling, 0) };
    Operand { bits, class, sign, exp, sig }
}

fn signed<F: Format>(sign: bool, magnitude: u64) -> u64 { if sign { F::SIGN | magnitude } else { magnitude } }

fn invalid<F: Format>(fpscr: &mut u32) -> u64 { *fpscr |= FPSCR_IOC; F::DEFAULT_NAN }

/// NaN result, if any operand is one: the first signalling NaN, else the first quiet one.
fn propagate_nan<F: Format>(operands: &[Operand], fpscr: &mut u32) -> Option<u64> {
    let first = |class| operands.iter().find(|o| o.class == class);
    let nan = match first(Class::Signalling) {
        Some(nan) => { *fpscr |= FPSCR_IOC; nan }
        None => first(Class::Quiet)?,
    };
    Some(if *fpscr & FPSCR_DN != 0 { F::DEFAULT_NAN } else { nan.bits | F::QUIET })
}

/// Rounds `sig / 2^shift` to an integer; also returns whether that was inexact.
fn round_shift(sig: u128, shift: u32, sign: bool, mode: u32) -> (u128, bool) {
    const HALF: u128 = 1 << 127;
    if shift == 0 { return (sig, false) }
    let (whole, rest) = if shift < 128 { (sig >> shift, sig << (128 - shift)) } else { (0, u128::from(sig != 0)) };
    let up = match mode {
        NEAREST => rest > HALF || (rest == HALF && whole & 1 != 0),
        UP => !sign && rest != 0,
        DOWN => sign && rest != 0,
        _ => false,
    };
    (whole + u128::from(up), rest != 0)
}

fn round_pack<F: Format>(v: Exact, fpscr: &mut u32) -> u64 {
    if v.sig == 0 { return signed::<F>(v.sign, 0) }
    let half = F::EXP == 5;
    let mode = *fpscr >> 22 & 3;
    let lsb = v.exp + 127 - v.sig.leading_zeros() as i32 - F::FRAC as i32;
    // Tininess is detected before rounding.
    let tiny = lsb < F::MIN_LSB;
    if tiny && !half && *fpscr & FPSCR_FZ != 0 { *fpscr |= FPSCR_UFC; return signed::<F>(v.sign, 0) }
    let lsb = lsb.max(F::MIN_LSB);
    let (sig, inexact) = if lsb > v.exp { round_shift(v.sig, (lsb - v.exp) as u32, v.sign, mode) }
        else { (v.sig << (v.exp - lsb), false) };
    // The implicit bit of a normal `sig` adds one to the exponent field; a denormal has none.
    let bits = (((lsb - F::MIN_LSB) as u64) << F::FRAC) + sig as u64;
    if half && *fpscr & FPSCR_AHP != 0 {
        // The alternative format has no infinity: exponent 31 is an ordinary binade.
        if bits >= F::SIGN { *fpscr |= FPSCR_IOC; return signed::<F>(v.sign, F::SIGN - 1) }
    } else if bits >= F::INFINITY {
        *fpscr |= FPSCR_OFC | FPSCR_IXC;
        let to_infinity = match mode { NEAREST => true, UP => !v.sign, DOWN => v.sign, _ => false };
        return signed::<F>(v.sign, F::INFINITY - u64::from(!to_infinity));
    }
    if inexact { *fpscr |= if tiny { FPSCR_UFC | FPSCR_IXC } else { FPSCR_IXC } }
    signed::<F>(v.sign, bits)
}

/// Host result when it must equal the architectural one: rounding to nearest, inexactness already
/// recorded, and all values normal and clear of the smallest binade, so no other flag can change.
fn host<F: Float>(op: HostOp, a: u64, b: u64, fpscr: u32) -> Option<u64> {
    let ordinary = |v: u64| ((v & F::INFINITY) >> F::FRAC).wrapping_sub(2) < (1 << F::EXP) - 3;
    if fpscr & (FPSCR_RMODE | FPSCR_IXC) != FPSCR_IXC || !ordinary(a) || !ordinary(b) { return None }
    Some(F::host(op, a, b)).filter(|r| ordinary(*r))
}

/// Exact or safely truncated sum of two finite values below 2^107 units each.
fn sum(a: Exact, b: Exact, fpscr: u32) -> Exact {
    let zero_sign = fpscr >> 22 & 3 == DOWN;
    match (a.sig == 0, b.sig == 0) {
        (true, true) => return Exact { sign: if a.sign == b.sign { a.sign } else { zero_sign }, ..a },
        (true, false) => return b,
        (false, true) => return a,
        _ => {}
    }
    // Leading one at bit 124: room for the carry, and at least 18 zero bits below either operand,
    // so whatever the alignment shift loses is far below the rounding position.
    let normalize = |v: Exact| {
        let shift = v.sig.leading_zeros() - 3;
        Exact { sig: v.sig << shift, exp: v.exp - shift as i32, ..v }
    };
    let (a, b) = (normalize(a), normalize(b));
    let (big, small) = if (a.exp, a.sig) >= (b.exp, b.sig) { (a, b) } else { (b, a) };
    let shift = (big.exp - small.exp) as u32;
    let aligned = if shift < 128 {
        let kept = small.sig >> shift;
        kept | u128::from(kept << shift != small.sig)
    } else { 1 };
    if big.sign == small.sign { return Exact { sig: big.sig + aligned, ..big } }
    let sig = big.sig - aligned;
    Exact { sign: if sig == 0 { zero_sign } else { big.sign }, exp: big.exp, sig }
}

/// `a + b`, or `a - b` if `subtract`. All operations take the FPSCR for the rounding mode and
/// the DN and FZ controls, and set its cumulative flags.
pub fn add<F: Float>(a: u64, b: u64, subtract: bool, fpscr: &mut u32) -> u64 {
    let op = if subtract { HostOp::Sub } else { HostOp::Add };
    if let Some(v) = host::<F>(op, a, b, *fpscr) { return v }
    let (a, mut b) = (unpack::<F>(a, fpscr), unpack::<F>(b, fpscr));
    if let Some(nan) = propagate_nan::<F>(&[a, b], fpscr) { return nan }
    b.sign ^= subtract;
    if a.infinite() && b.infinite() && a.sign != b.sign { return invalid::<F>(fpscr) }
    if a.infinite() { return signed::<F>(a.sign, F::INFINITY) }
    if b.infinite() { return signed::<F>(b.sign, F::INFINITY) }
    round_pack::<F>(sum(a.exact(), b.exact(), *fpscr), fpscr)
}

fn product(a: Operand, b: Operand) -> Exact {
    Exact { sign: a.sign != b.sign, exp: a.exp + b.exp, sig: u128::from(a.sig) * u128::from(b.sig) }
}

pub fn mul<F: Float>(a: u64, b: u64, fpscr: &mut u32) -> u64 {
    if let Some(v) = host::<F>(HostOp::Mul, a, b, *fpscr) { return v }
    let (a, b) = (unpack::<F>(a, fpscr), unpack::<F>(b, fpscr));
    if let Some(nan) = propagate_nan::<F>(&[a, b], fpscr) { return nan }
    if (a.infinite() && b.zero()) || (a.zero() && b.infinite()) { return invalid::<F>(fpscr) }
    if a.infinite() || b.infinite() { return signed::<F>(a.sign != b.sign, F::INFINITY) }
    round_pack::<F>(product(a, b), fpscr)
}

/// `acc + a * b` with a single rounding.
pub fn mul_add<F: Float>(acc: u64, a: u64, b: u64, fpscr: &mut u32) -> u64 {
    let (acc, a, b) = (unpack::<F>(acc, fpscr), unpack::<F>(a, fpscr), unpack::<F>(b, fpscr));
    let bad_product = (a.infinite() && b.zero()) || (a.zero() && b.infinite());
    // An invalid product takes precedence over a quiet, but not a signalling, NaN addend.
    if bad_product && acc.class != Class::Signalling { return invalid::<F>(fpscr) }
    if let Some(nan) = propagate_nan::<F>(&[acc, a, b], fpscr) { return nan }
    let sign = a.sign != b.sign;
    let infinite = a.infinite() || b.infinite();
    if infinite && acc.infinite() && acc.sign != sign { return invalid::<F>(fpscr) }
    if infinite { return signed::<F>(sign, F::INFINITY) }
    if acc.infinite() { return signed::<F>(acc.sign, F::INFINITY) }
    round_pack::<F>(sum(acc.exact(), product(a, b), *fpscr), fpscr)
}

pub fn div<F: Float>(a: u64, b: u64, fpscr: &mut u32) -> u64 {
    if let Some(v) = host::<F>(HostOp::Div, a, b, *fpscr) { return v }
    let (a, b) = (unpack::<F>(a, fpscr), unpack::<F>(b, fpscr));
    if let Some(nan) = propagate_nan::<F>(&[a, b], fpscr) { return nan }
    let sign = a.sign != b.sign;
    if (a.infinite() && b.infinite()) || (a.zero() && b.zero()) { return invalid::<F>(fpscr) }
    if a.infinite() { return signed::<F>(sign, F::INFINITY) }
    if b.zero() { *fpscr |= FPSCR_DZC; return signed::<F>(sign, F::INFINITY) }
    if a.zero() || b.infinite() { return signed::<F>(sign, 0) }
    let ((x, x_exp), (y, y_exp)) = (a.normalized(), b.normalized());
    let (x, y) = (u128::from(x) << 62, u128::from(y));
    let quotient = x / y;
    let sig = quotient << 1 | u128::from(quotient * y != x);
    round_pack::<F>(Exact { sign, exp: x_exp - y_exp - 63, sig }, fpscr)
}

pub fn sqrt<F: Float>(a: u64, fpscr: &mut u32) -> u64 {
    if a & F::SIGN == 0 && let Some(v) = host::<F>(HostOp::Sqrt, a, a, *fpscr) { return v }
    let a = unpack::<F>(a, fpscr);
    if let Some(nan) = propagate_nan::<F>(&[a], fpscr) { return nan }
    if a.zero() { return signed::<F>(a.sign, 0) }
    if a.sign { return invalid::<F>(fpscr) }
    if a.infinite() { return F::INFINITY }
    let (sig, exp) = a.normalized();
    // Widen to 125-126 bits, keeping the exponent even.
    let widen = 62 - (exp & 1) as u32;
    let wide = u128::from(sig) << widen;
    let root = wide.isqrt();
    let sig = root << 1 | u128::from(root * root != wide);
    round_pack::<F>(Exact { sign: false, exp: (exp - widen as i32) / 2 - 1, sig }, fpscr)
}

/// Sets FPSCR.NZCV. `signal_quiet` makes quiet NaNs raise Invalid Operation too (VCMPE).
pub fn compare<F: Format>(a: u64, b: u64, signal_quiet: bool, fpscr: &mut u32) {
    let (a, b) = (unpack::<F>(a, fpscr), unpack::<F>(b, fpscr));
    let is = |class| a.class == class || b.class == class;
    let signalling = is(Class::Signalling);
    let nzcv = if signalling || is(Class::Quiet) {
        if signalling || signal_quiet { *fpscr |= FPSCR_IOC }
        0b0011
    } else {
        // Magnitudes order like their encodings; flushed operands count as zero.
        let key = |o: Operand| {
            let magnitude = if o.zero() { 0 } else { (o.bits & !F::SIGN) as i64 };
            if o.sign { -magnitude } else { magnitude }
        };
        match key(a).cmp(&key(b)) {
            std::cmp::Ordering::Less => 0b1000,
            std::cmp::Ordering::Equal => 0b0110,
            std::cmp::Ordering::Greater => 0b0010,
        }
    };
    *fpscr = *fpscr & 0x0fff_ffff | nzcv << 28;
}

/// Converts between single and double precision.
pub fn convert<From: Format, To: Format>(a: u64, fpscr: &mut u32) -> u64 {
    let a = unpack::<From>(a, fpscr);
    match a.class {
        Class::Finite => round_pack::<To>(a.exact(), fpscr),
        Class::Infinite => signed::<To>(a.sign, To::INFINITY),
        _ => convert_nan::<From, To>(a, fpscr),
    }
}

/// Keeps the sign and the most significant payload bits.
fn convert_nan<From: Format, To: Format>(a: Operand, fpscr: &mut u32) -> u64 {
    if a.class == Class::Signalling { *fpscr |= FPSCR_IOC }
    if *fpscr & FPSCR_DN != 0 { return To::DEFAULT_NAN }
    let payload = if To::FRAC > From::FRAC { a.sig << (To::FRAC - From::FRAC) } else { a.sig >> (From::FRAC - To::FRAC) };
    signed::<To>(a.sign, To::DEFAULT_NAN | payload)
}

pub fn half_to_single(a: u16, fpscr: &mut u32) -> u64 {
    let bits = u64::from(a);
    if *fpscr & FPSCR_AHP != 0 && bits & F16::INFINITY == F16::INFINITY {
        let v = Exact { sign: bits & F16::SIGN != 0, exp: F16::MIN_LSB + 30, sig: u128::from(bits & 0x3ff | 0x400) };
        return round_pack::<F32>(v, fpscr);
    }
    // Flush-to-zero does not apply to half-precision operands.
    let mut s = *fpscr & !FPSCR_FZ;
    let v = convert::<F16, F32>(bits, &mut s);
    *fpscr |= s;
    v
}

pub fn single_to_half(a: u32, fpscr: &mut u32) -> u16 {
    let v = unpack::<F32>(a.into(), fpscr);
    let alternative = *fpscr & FPSCR_AHP != 0;
    let bits = match v.class {
        Class::Finite => round_pack::<F16>(v.exact(), fpscr),
        // The alternative format can represent neither infinities nor NaNs.
        Class::Infinite if alternative => { *fpscr |= FPSCR_IOC; signed::<F16>(v.sign, F16::SIGN - 1) }
        Class::Infinite => signed::<F16>(v.sign, F16::INFINITY),
        _ if alternative => { *fpscr |= FPSCR_IOC; signed::<F16>(v.sign, 0) }
        _ => convert_nan::<F32, F16>(v, fpscr),
    };
    bits as u16
}

/// Converts `v / 2^fraction`.
pub fn from_fixed<F: Format>(v: i64, fraction: u32, fpscr: &mut u32) -> u64 {
    round_pack::<F>(Exact { sign: v < 0, exp: -(fraction as i32), sig: v.unsigned_abs().into() }, fpscr)
}

/// Converts `a * 2^fraction` to a saturated integer of `size` (at most 32) bits, rounding as
/// FPSCR.RMode value `mode` says. `fraction` must not exceed `size`.
pub fn to_fixed<F: Format>(a: u64, fraction: u32, size: u32, unsigned: bool, mode: u32, fpscr: &mut u32) -> i64 {
    let a = unpack::<F>(a, fpscr);
    let (magnitude, inexact) = match a.class {
        Class::Infinite => (u128::MAX, false),
        Class::Finite => {
            let exp = a.exp + fraction as i32;
            if exp <= 0 { round_shift(a.sig.into(), exp.unsigned_abs(), a.sign, mode) }
            // Normal significands have at least 24 bits, so larger exponents are out of range.
            else { (u128::from(a.sig) << exp.min(64), false) }
        }
        _ => { *fpscr |= FPSCR_IOC; return 0 }
    };
    let limit = match (unsigned, a.sign) {
        (true, false) => (1 << size) - 1,
        (true, true) => 0,
        (false, false) => (1 << (size - 1)) - 1,
        (false, true) => 1 << (size - 1),
    };
    if magnitude > limit { *fpscr |= FPSCR_IOC } else if inexact { *fpscr |= FPSCR_IXC }
    let v = magnitude.min(limit) as i64;
    if a.sign { -v } else { v }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 256 bytes at address 0x1000; everything else faults.
    struct Flat([u8; 256]);
    impl Flat {
        fn new() -> Self { Self(std::array::from_fn(|i| i as u8)) }
        fn at(va: u32, len: usize, access: Access) -> Result<std::ops::Range<usize>, Trap> {
            let start = va.wrapping_sub(0x1000) as usize;
            if start < 256 && start + len <= 256 { Ok(start..start + len) }
            else { Err(Trap::Fault(Fault { access, fsr: 5, far: va })) }
        }
        fn word(&self, va: u32) -> u32 { u32::from_le_bytes(self.0[Self::at(va, 4, Access::Read).unwrap()].try_into().unwrap()) }
    }
    impl Memory for Flat {
        fn read(&mut self, _: &CpuState, va: u32, _: Size, _: bool) -> Result<u32, Trap> {
            Self::at(va, 4, Access::Read)?;
            Ok(self.word(va))
        }
        fn write(&mut self, _: &CpuState, va: u32, _: Size, value: u32, _: bool) -> Result<(), Trap> {
            self.0[Self::at(va, 4, Access::Write)?].copy_from_slice(&value.to_le_bytes());
            Ok(())
        }
        fn read64(&mut self, _: &CpuState, va: u32) -> Result<u64, Trap> {
            Ok(u64::from_le_bytes(self.0[Self::at(va, 8, Access::Read)?].try_into().unwrap()))
        }
        fn write64(&mut self, _: &CpuState, va: u32, value: u64) -> Result<(), Trap> {
            self.0[Self::at(va, 8, Access::Write)?].copy_from_slice(&value.to_le_bytes());
            Ok(())
        }
        fn compare_exchange(&mut self, _: &CpuState, _: u32, _: u32, _: u64, _: u64) -> Result<bool, Trap> { unreachable!() }
    }

    fn enabled() -> CpuState {
        let mut cpu = CpuState::new(0);
        cpu.cp15.cpacr = 0xf << 20;
        cpu.fpexc = FPEXC_EN;
        cpu
    }
    fn run(cpu: &mut CpuState, insn: u32) { step(cpu, &mut Flat::new(), insn).unwrap() }
    /// Runs `op s0, s1, s2`; returns the new s0 and FPSCR.
    fn single(insn: u32, fpscr: u32, s: [u32; 3]) -> (u32, u32) {
        let mut cpu = enabled();
        cpu.fpscr = fpscr;
        cpu.d[0] = u64::from(s[1]) << 32 | u64::from(s[0]);
        cpu.d[1] = s[2].into();
        run(&mut cpu, insn);
        assert_eq!(cpu.d[0] >> 32, u64::from(s[1]), "s1 changed");
        (cpu.d[0] as u32, cpu.fpscr)
    }
    /// Runs `op d0, d1, d2`; returns the new d0 and FPSCR.
    fn double(insn: u32, fpscr: u32, d: [u64; 3]) -> (u64, u32) {
        let mut cpu = enabled();
        cpu.fpscr = fpscr;
        cpu.d[..3].copy_from_slice(&d);
        run(&mut cpu, insn);
        (cpu.d[0], cpu.fpscr)
    }

    const VADD: u32 = 0xee30_0a81;
    const VSUB: u32 = 0xee30_0ac1;
    const VMUL: u32 = 0xee20_0a81;
    const VDIV: u32 = 0xee80_0a81;
    const VSQRT: u32 = 0xeeb1_0ac1;
    const VMLA: u32 = 0xee00_0a81;
    const VMLS: u32 = 0xee00_0ac1;
    const VNMLA: u32 = 0xee10_0ac1;
    const VNMLS: u32 = 0xee10_0a81;
    const VFMA: u32 = 0xeea0_0a81;
    const VFMS: u32 = 0xeea0_0ac1;
    const VFNMA: u32 = 0xee90_0ac1;
    const VFNMS: u32 = 0xee90_0a81;
    const VNEG: u32 = 0xeeb1_0a41;
    const VCMP: u32 = 0xeeb4_0a41;
    const VCMPE: u32 = 0xeeb4_0ac1;
    const VCVT_S32: u32 = 0xeebd_0ac1;
    const VCVT_U32: u32 = 0xeebc_0ac1;
    const VCVTR_S32: u32 = 0xeebd_0a41;
    const VCVT_F64_F32: u32 = 0xeeb7_0ac1;
    const VCVT_F32_F64: u32 = 0xeeb7_0bc2;
    const VCVTB_F32_F16: u32 = 0xeeb2_0a41;
    const VCVTT_F16_F32: u32 = 0xeeb3_0ac1;

    const ONE: u32 = 0x3f80_0000;
    const INF: u32 = 0x7f80_0000;
    const MIN_NORMAL: u32 = 0x0080_0000;
    const MINUS: u32 = 1 << 31;
    const QNAN: u32 = 0x7fc0_1234;
    const SNAN: u32 = 0xff80_5678;
    const DEFAULT: u32 = 0x7fc0_0000;
    const MODES: [u32; 4] = [NEAREST << 22, UP << 22, DOWN << 22, TO_ZERO << 22];
    fn f(v: f32) -> u32 { v.to_bits() }

    #[test]
    fn nans_propagate_signalling_first_then_in_operand_order() {
        assert_eq!(single(VADD, 0, [0, QNAN, ONE]), (QNAN, 0));
        assert_eq!(single(VADD, 0, [0, QNAN, QNAN | 1]), (QNAN, 0));
        assert_eq!(single(VADD, 0, [0, QNAN, SNAN]), (SNAN | 1 << 22, FPSCR_IOC));
        assert_eq!(single(VADD, FPSCR_DN, [0, QNAN, ONE]), (DEFAULT, FPSCR_DN));
        assert_eq!(single(VADD, FPSCR_DN, [0, SNAN, ONE]), (DEFAULT, FPSCR_DN | FPSCR_IOC));
        assert_eq!(single(VDIV, 0, [0, ONE, SNAN]), (SNAN | 1 << 22, FPSCR_IOC));
        assert_eq!(single(VSQRT, 0, [0, 0, QNAN]), (QNAN, 0));
        // VSUB leaves the sign of a NaN alone, VMLS negates the product even when it is one.
        assert_eq!(single(VSUB, 0, [0, ONE, QNAN]).0, QNAN);
        assert_eq!(single(VMLS, 0, [ONE, ONE, QNAN]).0, QNAN | MINUS);
        // Sign operations are not arithmetic: no quieting and no flags.
        assert_eq!(single(VNEG, FPSCR_DN, [0, 0, SNAN]), (SNAN ^ MINUS, FPSCR_DN));
    }

    #[test]
    fn invalid_operations_return_the_default_nan() {
        for (insn, n, m) in [(VADD, INF, INF | MINUS), (VSUB, INF, INF), (VMUL, 0, INF), (VDIV, 0, 0), (VDIV, INF, INF), (VSQRT, 0, f(-1.0))] {
            assert_eq!(single(insn, 0, [0, n, m]), (DEFAULT, FPSCR_IOC), "{insn:#x}");
        }
        assert_eq!(single(VDIV, 0, [0, f(-1.0), 0]), (INF | MINUS, FPSCR_DZC));
        assert_eq!(single(VDIV, 0, [0, INF, 0]), (INF, 0));
        // 0 * inf wins over a quiet NaN addend but not over a signalling one.
        assert_eq!(single(VFMA, 0, [QNAN, 0, INF]), (DEFAULT, FPSCR_IOC));
        assert_eq!(single(VFMA, 0, [SNAN, 0, INF]), (SNAN | 1 << 22, FPSCR_IOC));
        assert_eq!(single(VFMA, 0, [INF, INF, f(-1.0)]), (DEFAULT, FPSCR_IOC));
    }

    #[test]
    fn zero_results_have_the_right_sign() {
        for mode in MODES {
            let cancelled = if mode == DOWN << 22 { MINUS } else { 0 };
            assert_eq!(single(VSUB, mode, [0, ONE, ONE]), (cancelled, mode));
            assert_eq!(single(VADD, mode, [0, 0, MINUS]), (cancelled, mode));
            assert_eq!(single(VADD, mode, [0, MINUS, MINUS]), (MINUS, mode));
            assert_eq!(single(VFMA, mode, [f(-6.0), f(2.0), f(3.0)]), (cancelled, mode));
        }
        assert_eq!(single(VMUL, 0, [0, MINUS, ONE]), (MINUS, 0));
        assert_eq!(single(VSQRT, 0, [0, 0, MINUS]), (MINUS, 0));
        assert_eq!(single(VDIV, 0, [0, MINUS, INF]), (MINUS, 0));
    }

    #[test]
    fn denormals_are_exact_unless_flushed() {
        // Exact denormal results raise nothing.
        assert_eq!(single(VADD, 0, [0, 1, 2]), (3, 0));
        assert_eq!(single(VSUB, 0, [0, MIN_NORMAL, 1]), (MIN_NORMAL - 1, 0));
        assert_eq!(single(VMUL, 0, [0, 3, f(0.5)]), (2, FPSCR_UFC | FPSCR_IXC));
        assert_eq!(single(VDIV, 0, [0, MIN_NORMAL, f(4.0)]), (MIN_NORMAL / 4, 0));
        // Flushed operands raise Input Denormal, flushed results only Underflow.
        let fz = FPSCR_FZ;
        assert_eq!(single(VADD, fz, [0, 1, ONE]), (ONE, fz | FPSCR_IDC));
        assert_eq!(single(VMUL, fz, [0, 1 | MINUS, ONE]), (MINUS, fz | FPSCR_IDC));
        assert_eq!(single(VSUB, fz, [0, MIN_NORMAL, MIN_NORMAL + 1]), (MINUS, fz | FPSCR_UFC));
        assert_eq!(single(VCMP, fz, [1, 0, MINUS | 5]).1, 0b0110 << 28 | fz | FPSCR_IDC);
        // Tiny before rounding, although it would round up to the smallest normal.
        let (almost_one, tiny) = (ONE - 1, FPSCR_UFC | FPSCR_IXC);
        assert_eq!(single(VMUL, 0, [0, MIN_NORMAL, almost_one]), (MIN_NORMAL, tiny));
        assert_eq!(single(VMUL, fz, [0, MIN_NORMAL, almost_one]), (0, fz | FPSCR_UFC));
        // The host-arithmetic path must not hide either flag.
        assert_eq!(single(VMUL, FPSCR_IXC, [0, MIN_NORMAL, almost_one]), (MIN_NORMAL, tiny));
        assert_eq!(double(0xee21_0b02, fz, [0, 1, f64::to_bits(1.0)]), (0, fz | FPSCR_IDC));
    }

    #[test]
    fn rounding_modes_apply_to_arithmetic() {
        // 1 + 2^-24 is halfway between 1 and the next single.
        let half_ulp = 0x3380_0000;
        for (mode, positive, negative) in [(0, ONE, ONE), (1, ONE + 1, ONE), (2, ONE, ONE + 1), (3, ONE, ONE)] {
            let fpscr = mode << 22 | FPSCR_IXC;
            for start in [mode << 22, fpscr] {
                assert_eq!(single(VADD, start, [0, ONE, half_ulp]), (positive, fpscr));
                assert_eq!(single(VADD, start, [0, ONE | MINUS, half_ulp | MINUS]), (negative | MINUS, fpscr));
            }
        }
        assert_eq!(single(VADD, 0, [0, ONE + 1, half_ulp]).0, ONE + 2);
        let third = |mode: u32| double(0xee81_0b02, mode << 22, [0, f64::to_bits(1.0), f64::to_bits(3.0)]).0;
        assert_eq!([0, 1, 2, 3].map(third), [0x3fd5_5555_5555_5555, 0x3fd5_5555_5555_5556, 0x3fd5_5555_5555_5555, 0x3fd5_5555_5555_5555]);
        let max = INF - 1;
        let overflow = |mode: u32| single(VADD, mode << 22, [0, max, max]);
        let flags = FPSCR_OFC | FPSCR_IXC;
        assert_eq!([0, 1, 2, 3].map(|m| overflow(m).0), [INF, INF, max, max]);
        assert_eq!(overflow(0).1, flags);
        assert_eq!(single(VSQRT, 0, [0, 0, f(2.0)]), (f(std::f32::consts::SQRT_2), FPSCR_IXC));
    }

    #[test]
    fn multiply_accumulate_variants() {
        let s = [f(10.0), f(2.0), f(3.0)];
        for (chained, fused, want) in [(VMLA, VFMA, 16.0), (VMLS, VFMS, 4.0), (VNMLA, VFNMA, -16.0), (VNMLS, VFNMS, -4.0)] {
            assert_eq!(single(chained, 0, s), (f(want), 0));
            assert_eq!(single(fused, 0, s), (f(want), 0));
        }
        // (1 + 2^-23)^2 - (1 + 2^-22) = 2^-46 survives only without intermediate rounding.
        let s = [f(-1.0) + 2, ONE + 1, ONE + 1];
        assert_eq!(single(VFMA, 0, s), (0x2880_0000, 0));
        assert_eq!(single(VMLA, 0, s), (0, FPSCR_IXC));
    }

    #[test]
    fn comparisons_set_nzcv() {
        let flags = |insn, a, b| single(insn, 0xf000_0000, [a, 0, b]).1;
        assert_eq!(flags(VCMP, ONE, f(2.0)), 0x8000_0000);
        assert_eq!(flags(VCMP, f(-1.0), f(-2.0)), 0x2000_0000);
        assert_eq!(flags(VCMP, 0, MINUS), 0x6000_0000);
        assert_eq!(flags(VCMP, INF | MINUS, INF), 0x8000_0000);
        assert_eq!(flags(VCMP, QNAN, ONE), 0x3000_0000);
        assert_eq!(flags(VCMPE, QNAN, ONE), 0x3000_0000 | FPSCR_IOC);
        assert_eq!(flags(VCMP, ONE, SNAN), 0x3000_0000 | FPSCR_IOC);
        assert_eq!(flags(0xeeb5_0a40, ONE, QNAN), 0x2000_0000); // vcmp.f32 s0, #0
    }

    #[test]
    fn integer_conversions_saturate() {
        let signed = |v| { let (r, s) = single(VCVT_S32, 0, [0, 0, v]); (r as i32, s) };
        let unsigned = |v| single(VCVT_U32, 0, [0, 0, v]);
        assert_eq!(signed(f(2147483648.0)), (i32::MAX, FPSCR_IOC));
        assert_eq!(signed(f(-2147483648.0)), (i32::MIN, 0));
        assert_eq!(signed(f(-3e9)), (i32::MIN, FPSCR_IOC));
        assert_eq!(signed(INF | MINUS), (i32::MIN, FPSCR_IOC));
        assert_eq!(signed(QNAN), (0, FPSCR_IOC));
        assert_eq!(signed(f(-1.75)), (-1, FPSCR_IXC));
        assert_eq!(unsigned(f(4294967040.0)), (0xffff_ff00, 0));
        assert_eq!(unsigned(f(4294967296.0)), (u32::MAX, FPSCR_IOC));
        assert_eq!(unsigned(f(-0.75)), (0, FPSCR_IXC));
        assert_eq!(unsigned(f(-1.0)), (0, FPSCR_IOC));
        assert_eq!(unsigned(INF), (u32::MAX, FPSCR_IOC));
        // vcvtr.s32.f32 uses FPSCR.RMode; 2.5 and 3.5 show ties to even.
        let rounded = |mode: u32, v: f32| single(VCVTR_S32, mode << 22, [0, 0, f(v)]).0 as i32;
        assert_eq!([0, 1, 2, 3].map(|m| rounded(m, 2.5)), [2, 3, 2, 2]);
        assert_eq!([0, 1, 2, 3].map(|m| rounded(m, -2.5)), [-2, -2, -3, -2]);
        assert_eq!(rounded(0, 3.5), 4);
        // vcvtr.s32.f64: only rounding up leaves the range.
        let edge = f64::to_bits(2147483647.5);
        assert_eq!(double(0xeebd_0b42, DOWN << 22, [0, 0, edge]), (0x7fff_ffff, DOWN << 22 | FPSCR_IXC));
        assert_eq!(double(0xeebd_0b42, UP << 22, [0, 0, edge]), (0x7fff_ffff, UP << 22 | FPSCR_IOC));
        // vcvt.f32.s32 and vcvt.f32.u32
        assert_eq!(single(0xeeb8_0ac1, 0, [0, 0, u32::MAX]), (f(-1.0), 0));
        assert_eq!(single(0xeeb8_0a41, 0, [0, 0, u32::MAX]), (f(4294967296.0), FPSCR_IXC));
        assert_eq!(single(0xeeb8_0a41, TO_ZERO << 22, [0, 0, u32::MAX]).0, 0x4f7f_ffff);
    }

    #[test]
    fn fixed_point_conversions() {
        assert_eq!(single(0xeebe_0a64, 0, [f(-1.5), 0, 0]), (-192i32 as u32, 0)); // vcvt.s16.f32 #7
        assert_eq!(single(0xeebe_0a64, 0, [f(300.0), 0, 0]), (0x7fff, FPSCR_IOC));
        assert_eq!(single(0xeebf_0a40, 0, [f(1.0), 0, 0]), (0xffff, FPSCR_IOC)); // vcvt.u16.f32 #16
        assert_eq!(single(0xeebf_0ac0, 0, [f(0.5), 0, 0]), (1 << 31, 0)); // vcvt.u32.f32 #32
        // Only the low half of the source counts, and the result fills a whole D register.
        assert_eq!(single(0xeeba_0a64, 0, [0x1234_ff40, 0, 0]), (f(-1.5), 0)); // vcvt.f32.s16 #7
        assert_eq!(double(0xeebe_0b64, 0, [f64::to_bits(-1.5), 0, 0]), (-192i64 as u64, 0)); // vcvt.s16.f64 #7
        // Fixed to floating point ignores FPSCR.RMode: vcvt.f32.u32 #32
        assert_eq!(single(0xeebb_0ac0, TO_ZERO << 22, [u32::MAX, 0, 0]), (ONE, TO_ZERO << 22 | FPSCR_IXC));
        // More fraction bits than the size holds: vcvt.s16.f32 with imm4:i = 17
        assert_eq!(step(&mut enabled(), &mut Flat::new(), 0xeebe_0a68), Err(Trap::Undefined));
    }

    #[test]
    fn precision_conversions() {
        // The source, s2, is the low half of d1.
        let widen = |fpscr, v: u32| double(VCVT_F64_F32, fpscr, [0, v.into(), 0]);
        assert_eq!(widen(0, SNAN), (0xfff8_0acf_0000_0000, FPSCR_IOC));
        assert_eq!(widen(0, 1), (0x36a0_0000_0000_0000, 0));
        assert_eq!(widen(FPSCR_FZ, 1), (0, FPSCR_FZ | FPSCR_IDC));
        let narrow = |fpscr, v: f64| { let (r, s) = double(VCVT_F32_F64, fpscr, [0, 0, v.to_bits()]); (r as u32, s) };
        assert_eq!(narrow(0, 1e300), (INF, FPSCR_OFC | FPSCR_IXC));
        assert_eq!(narrow(0, 1e-40).1, FPSCR_UFC | FPSCR_IXC);
        assert_eq!(narrow(FPSCR_FZ, -1e-40), (MINUS, FPSCR_FZ | FPSCR_UFC));
    }

    #[test]
    fn half_precision_conversions() {
        let widen = |fpscr, v| single(VCVTB_F32_F16, fpscr, [0, 0, v]);
        assert_eq!(widen(0, 0xffff_3c00), (ONE, 0));
        // Half denormals are never flushed.
        assert_eq!(widen(FPSCR_FZ, 1), (0x3380_0000, FPSCR_FZ));
        assert_eq!(widen(0, 0x7c00), (INF, 0));
        assert_eq!(widen(0, 0x7c01), (0x7fc0_2000, FPSCR_IOC));
        assert_eq!(widen(FPSCR_AHP, 0x7fff), (f(131008.0), FPSCR_AHP));
        // vcvtt writes the top half only.
        let narrow = |fpscr, v| {
            let (r, s) = single(VCVTT_F16_F32, fpscr, [0xaaaa_5555, 0, v]);
            assert_eq!(r & 0xffff, 0x5555);
            (r >> 16, s)
        };
        assert_eq!(narrow(0, f(-2.0)), (0xc000, 0));
        assert_eq!(narrow(0, f(65520.0)), (0x7c00, FPSCR_OFC | FPSCR_IXC));
        assert_eq!(narrow(FPSCR_FZ, 0x3380_0000), (1, FPSCR_FZ));
        assert_eq!(narrow(FPSCR_AHP, f(65536.0)), (0x7c00, FPSCR_AHP));
        assert_eq!(narrow(FPSCR_AHP, INF | MINUS), (0xffff, FPSCR_AHP | FPSCR_IOC));
        assert_eq!(narrow(FPSCR_AHP, QNAN | MINUS), (0x8000, FPSCR_AHP | FPSCR_IOC));
    }

    #[test]
    fn disabled_vfp_is_undefined() {
        let user = |mut cpu: CpuState| { cpu.cpsr = 0x10; cpu };
        let try_step = |mut cpu: CpuState, insn| {
            let before = cpu.clone();
            let result = step(&mut cpu, &mut Flat::new(), insn);
            if result.is_err() { assert_eq!(cpu, before) }
            result
        };
        let (vldr, vmrs_fpscr, vmrs_fpexc, vmsr_fpexc) = (0xedd1_1a02, 0xeef1_2a10, 0xeef8_2a10, 0xeee8_2a10);
        let mut off = enabled();
        off.r[1] = 0x1000;
        off.fpexc = 0;
        // vmov s7, r3; vmov s6, s7, r3, r4; vmov.32 d19[1], r3
        for insn in [VADD, vldr, vmrs_fpscr, 0xee03_3a90, 0xec44_3a13, 0xee23_3b90] {
            assert_eq!(try_step(off.clone(), insn), Err(Trap::Undefined), "{insn:#x}");
        }
        // The kernel must still be able to turn it on, user code must not.
        off.r[2] = FPEXC_EN;
        for insn in [vmrs_fpexc, vmsr_fpexc] {
            assert_eq!(try_step(off.clone(), insn), Ok(()));
            assert_eq!(try_step(user(enabled()), insn), Err(Trap::Undefined));
        }
        assert_eq!(try_step(user(enabled()), vmrs_fpscr), Ok(()));
        let access = |cpacr| { let mut cpu = enabled(); cpu.cp15.cpacr = cpacr; cpu };
        assert_eq!(try_step(access(0), VADD), Err(Trap::Undefined));
        assert_eq!(try_step(access(0), vmrs_fpexc), Err(Trap::Undefined));
        assert_eq!(try_step(access(5 << 20), VADD), Ok(()));
        assert_eq!(try_step(user(access(5 << 20)), VADD), Err(Trap::Undefined));
        let mut vector = enabled();
        vector.fpscr = 1 << 16;
        assert_eq!(try_step(vector.clone(), VADD), Err(Trap::Undefined));
        assert_eq!(try_step(vector, VCMP), Ok(()));
    }

    #[test]
    fn system_registers() {
        let mut cpu = enabled();
        cpu.r[2] = u32::MAX;
        run(&mut cpu, 0xeee1_2a10); // vmsr fpscr, r2
        assert_eq!(cpu.fpscr, FPSCR_MASK);
        cpu.fpscr = 0x6000_0010;
        run(&mut cpu, 0xeef1_fa10); // vmrs apsr_nzcv, fpscr
        assert_eq!(cpu.cpsr, 0x6000_01d3);
        run(&mut cpu, 0xeef7_2a10); // vmrs r2, mvfr0
        assert_eq!(cpu.r[2], MVFR0);
        run(&mut cpu, 0xeef6_2a10); // vmrs r2, mvfr1
        assert_eq!(cpu.r[2], MVFR1);
    }

    #[test]
    fn register_moves() {
        let mut cpu = enabled();
        for (insn, i, want) in [(0xeef7_2a00, 5, f(1.0)), (0xeefc_2a00, 5, f(-0.125))] { // vmov.f32 s5, #imm
            run(&mut cpu, insn);
            assert_eq!(F32::get(&cpu, i) as u32, want);
        }
        assert_eq!(cpu.d[2] as u32, 0);
        run(&mut cpu, 0xeef3_4b0f); // vmov.f64 d20, #31.0
        assert_eq!(cpu.d[20], f64::to_bits(31.0));
        (cpu.r[3], cpu.r[4]) = (0x1122_3384, 0x5566_7788);
        run(&mut cpu, 0xec44_3a13); // vmov s6, s7, r3, r4
        assert_eq!(cpu.d[3], 0x5566_7788_1122_3384);
        run(&mut cpu, 0xec44_3b33); // vmov d19, r3, r4
        assert_eq!(cpu.d[19], 0x5566_7788_1122_3384);
        run(&mut cpu, 0xee63_3bb0); // vmov.8 d19[5], r3
        assert_eq!(cpu.d[19], 0x5566_8488_1122_3384);
        run(&mut cpu, 0xee73_3bb0); // vmov.s8 r3, d19[5]
        assert_eq!(cpu.r[3], 0xffff_ff84);
        run(&mut cpu, 0xeeb3_3bb0); // vmov.u16 r3, d19[2]
        assert_eq!(cpu.r[3], 0x8488);
        run(&mut cpu, 0xee33_3bb0); // vmov.s16 r3, d19[2]
        assert_eq!(cpu.r[3], 0xffff_8488);
        run(&mut cpu, 0xee33_3b90); // vmov.32 r3, d19[1]
        assert_eq!(cpu.r[3], 0x5566_8488);
        run(&mut cpu, 0xeea2_3bb0); // vdup.16 q9, r3
        assert_eq!(cpu.d[18..20], [0x8488_8488_8488_8488; 2]);
        run(&mut cpu, 0xeec3_3b90); // vdup.8 d19, r3
        assert_eq!(cpu.d[18..20], [0x8488_8488_8488_8488, 0x8888_8888_8888_8888]);
    }

    #[test]
    fn loads_and_stores() {
        let mut mem = Flat::new();
        let mut cpu = enabled();
        cpu.r[1] = 0x1010;
        step(&mut cpu, &mut mem, 0xedd1_1a02).unwrap(); // vldr s3, [r1, #8]
        assert_eq!(cpu.d[1], 0x1b1a_1918_0000_0000);
        cpu.r[15] = 0x1010;
        step(&mut cpu, &mut mem, 0xeddf_3b01).unwrap(); // vldr d19, [pc, #4]: not 8-byte aligned
        assert_eq!(cpu.d[19], 0x2322_2120_1f1e_1d1c);
        step(&mut cpu, &mut mem, 0xecb1_8b05).unwrap(); // fldmiax r1!, {d8, d9}
        assert_eq!((cpu.d[8], cpu.d[9], cpu.r[1]), (0x1716_1514_1312_1110, 0x1f1e_1d1c_1b1a_1918, 0x1024));
        cpu.r[13] = 0x1100;
        for i in 8..16 { cpu.d[i] = 0x0101_0101_0101_0101 * i as u64 }
        let saved = cpu.d;
        step(&mut cpu, &mut mem, 0xed2d_8b10).unwrap(); // vpush {d8-d15}
        assert_eq!((cpu.r[13], mem.word(0x10c0), mem.word(0x10fc)), (0x10c0, 0x0808_0808, 0x0f0f_0f0f));
        cpu.d[8..16].fill(0);
        step(&mut cpu, &mut mem, 0xecbd_8b10).unwrap(); // vpop {d8-d15}
        assert_eq!((cpu.r[13], cpu.d), (0x1100, saved));
    }

    #[test]
    fn faulting_transfers_leave_the_base_register() {
        let fault = |access, fsr, far| Err(Trap::Fault(Fault { access, fsr, far }));
        let mut mem = Flat::new();
        let mut cpu = enabled();
        cpu.r[1] = 0x10f8;
        assert_eq!(step(&mut cpu, &mut mem, 0xeca1_8b06), fault(Access::Write, 5, 0x1100)); // vstmia r1!, {d8-d10}
        assert_eq!(cpu.r[1], 0x10f8);
        cpu.r[1] = 0x1002;
        assert_eq!(step(&mut cpu, &mut mem, 0xedd1_1a02), fault(Access::Read, 1, 0x100a)); // vldr s3, [r1, #8]
        assert_eq!(step(&mut cpu, &mut mem, 0xedc1_3b01), fault(Access::Write, 0x801, 0x1006)); // vstr d19, [r1, #4]
        // vldmia r1, {d31, d32} does not exist.
        assert_eq!(step(&mut cpu, &mut mem, 0xecd1_fb04), Err(Trap::Undefined));
    }
}
