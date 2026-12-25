//! Advanced SIMD in A32 encoding: data processing (`1111001x`) and element/structure loads and
//! stores (`11110100`). Transfers between core and extension registers are in `vfp`.
//!
//! Float arithmetic uses the standard FPSCR value: round to nearest, flush-to-zero, default NaN.
//! It is computed in f64 rounded to odd, so the single rounding to f32 is correct and exact.
use super::{Access, CpuState, Fault, Memory, Trap};
use crate::bus::Size;

type Q = [u64; 2];
type Done = Result<(), Trap>;

const IOC: u32 = 1;
const DZC: u32 = 1 << 1;
const OFC: u32 = 1 << 2;
const UFC: u32 = 1 << 3;
const IXC: u32 = 1 << 4;
const IDC: u32 = 1 << 7;
const QC: u32 = 1 << 27;
const AHP: u32 = 1 << 26;
const SIGN: u32 = 1 << 31;
const DEFAULT_NAN: u32 = 0x7fc0_0000;
const INF: u32 = 0x7f80_0000;

/// Executes `insn`; `Trap::Undefined` for anything that is not an ARMv7 Advanced SIMD encoding.
pub fn step<M: Memory>(cpu: &mut CpuState, mem: &mut M, insn: u32) -> Done {
    if !enabled(cpu) { return Err(Trap::Undefined) }
    if insn >> 25 == 0b111_1001 { data_processing(cpu, insn) }
    else if insn >> 24 == 0xf4 && insn & 1 << 20 == 0 { load_store(cpu, mem, insn) }
    else { Err(Trap::Undefined) }
}

fn enabled(cpu: &CpuState) -> bool {
    let cpacr = cpu.cp15.cpacr;
    let access = |shift: u32| match cpacr >> shift & 3 { 3 => true, 1 => cpu.privileged(), _ => false };
    cpu.fpexc & 1 << 30 != 0 && cpacr & 1 << 31 == 0 && access(20) && access(22)
}

// Lanes

const fn mask(bits: u32) -> u64 { u64::MAX >> (64 - bits) }
const fn sext(v: u64, bits: u32) -> i64 { (v << (64 - bits)) as i64 >> (64 - bits) }
/// Repeats a `bits`-wide value over 64 bits.
const fn splat(v: u64, bits: u32) -> u64 { v.wrapping_mul(u64::MAX / mask(bits)) }
/// Extends a lane of at most 32 bits.
fn ext(v: u64, bits: u32, unsigned: bool) -> i64 { if unsigned { v as i64 } else { sext(v, bits) } }
/// Extends a lane of any size.
fn int(v: u64, bits: u32, unsigned: bool) -> i128 { if unsigned { v as i128 } else { sext(v, bits) as i128 } }
fn ones(c: bool) -> u64 { if c { u64::MAX } else { 0 } }

fn get(cpu: &CpuState, i: usize, regs: usize) -> Q { [cpu.d[i], if regs == 2 { cpu.d[i + 1] } else { 0 }] }
fn put(cpu: &mut CpuState, i: usize, regs: usize, v: Q) { cpu.d[i..i + regs].copy_from_slice(&v[..regs]) }

/// Lane layout of an operation: `8 << size` bit lanes in `regs` doublewords.
#[derive(Clone, Copy)]
struct Lanes { size: u32, regs: usize }
impl Lanes {
    /// Applies `f` to every lane triple; results are truncated to the lane.
    #[inline(always)]
    fn zip3(self, a: Q, b: Q, c: Q, mut f: impl FnMut(u64, u64, u64) -> u64) -> Q {
        let (bits, mut out) = (8 << self.size, [0; 2]);
        let m = mask(bits);
        for r in 0..self.regs {
            let mut s = 0;
            while s < 64 {
                out[r] |= (f(a[r] >> s & m, b[r] >> s & m, c[r] >> s & m) & m) << s;
                s += bits;
            }
        }
        out
    }
    #[inline(always)]
    fn zip(self, a: Q, b: Q, mut f: impl FnMut(u64, u64) -> u64) -> Q { self.zip3(a, b, [0; 2], |a, b, _| f(a, b)) }
    #[inline(always)]
    fn map(self, a: Q, mut f: impl FnMut(u64) -> u64) -> Q { self.zip3(a, [0; 2], [0; 2], |a, _, _| f(a)) }
}

/// Extends each lane of a doubleword to twice its size (`size` is the narrow one, at most 2).
fn widen(size: u32, v: u64, unsigned: bool) -> Q {
    let bits = 8 << size;
    let mut out = [0; 2];
    for i in 0..64 / bits {
        let at = i * bits * 2;
        let lane = ext(v >> (i * bits) & mask(bits), bits, unsigned) as u64 & mask(bits * 2);
        out[(at / 64) as usize] |= lane << (at % 64);
    }
    out
}
/// Maps each double-size lane to a lane of `size`.
#[inline(always)]
fn narrow(size: u32, v: Q, mut f: impl FnMut(u64) -> u64) -> u64 {
    let bits = 8 << size;
    let mut out = 0;
    for i in 0..64 / bits {
        let at = i * bits * 2;
        out |= (f(v[(at / 64) as usize] >> (at % 64) & mask(bits * 2)) & mask(bits)) << (i * bits);
    }
    out
}
fn evens(size: u32, v: Q) -> u64 { narrow(size, v, |x| x) }
fn odds(size: u32, v: Q) -> u64 { narrow(size, v, |x| x >> (8 << size)) }
fn interleave(size: u32, a: u64, b: u64) -> Q {
    let (a, b) = (widen(size, a, true), widen(size, b, true));
    std::array::from_fn(|i| a[i] | b[i] << (8 << size))
}

/// Shifts left by `by`, or right when negative. Left shifts of `bits` or more give a value
/// whose low `bits` bits are zero and which saturates unless `v` is zero.
fn shift(v: i128, by: i32, bits: u32, round: bool) -> i128 {
    if by >= bits as i32 { return v.signum() << bits }
    if by >= 0 { return v << by }
    let s = by.unsigned_abs().min(66);
    (v + if round { 1 << (s - 1) } else { 0 }) >> s
}
fn sat(v: i128, bits: u32, unsigned: bool, fl: &mut u32) -> u64 {
    let (lo, hi) = if unsigned { (0, (1 << bits) - 1) } else { (-1 << (bits - 1), (1 << (bits - 1)) - 1) };
    let r = v.clamp(lo, hi);
    if r != v { *fl |= QC }
    r as u64
}
fn polynomial(a: u64, b: u64) -> u64 { (0..8).filter(|i| b >> i & 1 != 0).fold(0, |r, i| r ^ a << i) }

// Floating point. Lanes are f32 bit patterns in the low half of a u64.

fn unpack(x: u64, fl: &mut u32) -> f64 {
    let x = x as u32;
    let fraction = x & 0x7f_ffff;
    if x & INF == 0 {
        if fraction != 0 { *fl |= IDC }
        return f32::from_bits(x & SIGN) as f64;
    }
    if x & INF == INF && fraction != 0 {
        if fraction & 0x40_0000 == 0 { *fl |= IOC }
        return f64::NAN;
    }
    f32::from_bits(x) as f64
}
fn bits32(v: f64) -> u64 { (v as f32).to_bits() as u64 }
/// Rounds an exact or rounded-to-odd value.
fn round32(v: f64, fl: &mut u32) -> u64 {
    if v.is_nan() { return DEFAULT_NAN as u64 }
    if v == 0.0 || v.is_infinite() { return bits32(v) }
    if v.abs() < f32::MIN_POSITIVE as f64 {
        *fl |= UFC;
        return bits32(0f64.copysign(v));
    }
    let r = v as f32;
    if r.is_infinite() { *fl |= OFC | IXC } else if r as f64 != v { *fl |= IXC }
    r.to_bits() as u64
}
/// Sum rounded to odd.
fn sum(a: f64, b: f64) -> f64 {
    let s = a + b;
    if !s.is_finite() { return s }
    let t = s - a;
    let err = (a - (s - t)) + (b - t);
    if err == 0.0 || s.to_bits() & 1 != 0 { return s }
    f64::from_bits(if (err > 0.0) == (s > 0.0) { s.to_bits() + 1 } else { s.to_bits() - 1 })
}
fn neg(x: u64) -> u64 { x ^ SIGN as u64 }
fn abs(x: u64) -> u64 { x & !(SIGN as u64) }
fn fma(d: u64, n: u64, m: u64, fl: &mut u32) -> u64 {
    let (d, n, m) = (unpack(d, fl), unpack(n, fl), unpack(m, fl));
    let p = n * m;
    if p.is_nan() && !n.is_nan() && !m.is_nan() { *fl |= IOC }
    let r = sum(d, p);
    if r.is_nan() && !d.is_nan() && !p.is_nan() { *fl |= IOC }
    round32(r, fl)
}
fn fadd(a: u64, b: u64, fl: &mut u32) -> u64 {
    let (a, b) = (unpack(a, fl), unpack(b, fl));
    let r = sum(a, b);
    if r.is_nan() && !a.is_nan() && !b.is_nan() { *fl |= IOC }
    round32(r, fl)
}
fn fsub(a: u64, b: u64, fl: &mut u32) -> u64 { fadd(a, neg(b), fl) }
fn fmul(a: u64, b: u64, fl: &mut u32) -> u64 {
    let (a, b) = (unpack(a, fl), unpack(b, fl));
    let r = a * b;
    if r.is_nan() && !a.is_nan() && !b.is_nan() { *fl |= IOC }
    round32(r, fl)
}
fn fminmax(a: u64, b: u64, min: bool, fl: &mut u32) -> u64 {
    let (a, b) = (unpack(a, fl), unpack(b, fl));
    if a.is_nan() || b.is_nan() { return DEFAULT_NAN as u64 }
    // Equal values differ at most in the sign of zero.
    if a == b { return if min { bits32(a) | bits32(b) } else { bits32(a) & bits32(b) } }
    bits32(if (a < b) == min { a } else { b })
}
#[derive(Clone, Copy)]
enum Cmp { Eq, Ge, Gt }
fn fcmp(a: u64, b: u64, cmp: Cmp, fl: &mut u32) -> u64 {
    let (a, b) = (unpack(a, fl), unpack(b, fl));
    ones(match cmp {
        Cmp::Eq => a == b,
        _ if a.is_nan() || b.is_nan() => { *fl |= IOC; false }
        Cmp::Ge => a >= b,
        Cmp::Gt => a > b,
    })
}
/// `c - a * b`, where a product of zero and infinity counts as zero.
fn step_product(c: f64, a: u64, b: u64, fl: &mut u32) -> f64 {
    let (a, b) = (unpack(a, fl), unpack(b, fl));
    if a.is_nan() || b.is_nan() { return f64::NAN }
    let p = a * b;
    if p.is_nan() { return c }
    sum(c, -(f32::from_bits(round32(p, fl) as u32) as f64))
}
fn fixed_to_float(v: i64, fraction: u32, fl: &mut u32) -> u64 { round32(v as f64 / (1u64 << fraction) as f64, fl) }
fn float_to_fixed(x: u64, fraction: u32, unsigned: bool, fl: &mut u32) -> u64 {
    let v = unpack(x, fl) * (1u64 << fraction) as f64;
    if v.is_nan() { *fl |= IOC; return 0 }
    let (lo, hi) = if unsigned { (0.0, u32::MAX as f64) } else { (i32::MIN as f64, i32::MAX as f64) };
    let t = v.trunc();
    if t < lo || t > hi { *fl |= IOC } else if t != v { *fl |= IXC }
    t.clamp(lo, hi) as i64 as u64
}
fn half_to_single(h: u64, ahp: bool, fl: &mut u32) -> u64 {
    let (sign, exp, fraction) = ((h & 0x8000) << 16, h >> 10 & 31, h & 0x3ff);
    if exp == 31 && !ahp {
        if fraction == 0 { return sign | INF as u64 }
        if fraction & 0x200 == 0 { *fl |= IOC }
        return DEFAULT_NAN as u64;
    }
    // Half-precision subnormals are not flushed.
    let (m, e) = if exp == 0 { (fraction, 1) } else { (fraction | 0x400, exp) };
    sign | bits32((m << e) as f64 / (1u64 << 25) as f64)
}
fn single_to_half(x: u64, ahp: bool, fl: &mut u32) -> u64 {
    let (sign, v) = (x >> 16 & 0x8000, unpack(x, fl).abs());
    if v.is_nan() { return if ahp { *fl |= IOC; sign } else { 0x7e00 } }
    if v == 0.0 { return sign }
    if v.is_infinite() { return if ahp { *fl |= IOC; sign | 0x7fff } else { sign | 0x7c00 } }
    let exact_exp = (x >> 23 & 0xff) as i32 - 127;
    let exp = exact_exp.max(-14);
    // In units of the last place of the result; exact.
    let q = v * f64::from_bits(((1023 + 10 - exp) as u64) << 52);
    let n = q.round_ties_even();
    let r = ((exp + 14) as u64) * 1024 + n as u64;
    if ahp && r > 0x7fff { *fl |= IOC; return sign | 0x7fff }
    if !ahp && r >= 0x7c00 { *fl |= OFC | IXC; return sign | 0x7c00 }
    if n != q { *fl |= if exact_exp < -14 { IXC | UFC } else { IXC } }
    sign | r
}
/// 256 times the reciprocal of `(a + 1/2) / 512`, for `a` in 256..512.
fn recip_estimate(a: u64) -> u64 { ((1 << 19) / (2 * a + 1)).div_ceil(2) }
/// 256 times the reciprocal square root of `a / 512`, for `a` in 128..512.
fn rsqrt_estimate(a: u64) -> u64 {
    // The top nine bits are used below one half, the top eight above.
    let v = if a < 256 { (a as f64 + 0.5) / 512.0 } else { ((a >> 1) as f64 + 0.5) / 256.0 };
    (256.0 / v.sqrt() + 0.5) as u64
}
fn float_recip_estimate(x: u64, fl: &mut u32) -> u64 {
    let v = unpack(x, fl);
    let (sign, exp) = (x & SIGN as u64, x >> 23 & 0xff);
    if v.is_nan() { return DEFAULT_NAN as u64 }
    if v.is_infinite() { return sign }
    if v == 0.0 { *fl |= DZC; return sign | INF as u64 }
    if exp >= 253 { *fl |= UFC; return sign }
    sign | (253 - exp) << 23 | (recip_estimate(256 | x >> 15 & 0xff) & 0xff) << 15
}
fn float_rsqrt_estimate(x: u64, fl: &mut u32) -> u64 {
    let v = unpack(x, fl);
    let (sign, exp) = (x & SIGN as u64, x >> 23 & 0xff);
    if v.is_nan() { return DEFAULT_NAN as u64 }
    if v == 0.0 { *fl |= DZC; return sign | INF as u64 }
    if v < 0.0 { *fl |= IOC; return DEFAULT_NAN as u64 }
    if v.is_infinite() { return 0 }
    let fraction = 256 | x >> 15 & 0xff;
    let a = if exp & 1 == 0 { fraction } else { fraction >> 1 };
    ((380 - exp) / 2) << 23 | (rsqrt_estimate(a) & 0xff) << 15
}

// Data processing

struct Regs { d: usize, n: usize, m: usize }
fn registers(i: u32) -> Regs {
    Regs {
        d: (i >> 12 & 15 | i >> 18 & 16) as usize,
        n: (i >> 16 & 15 | i >> 3 & 16) as usize,
        m: (i & 15 | i >> 1 & 16) as usize,
    }
}

fn data_processing(cpu: &mut CpuState, i: u32) -> Done {
    let (u, size, q) = (i >> 24 & 1 != 0, i >> 20 & 3, i >> 6 & 1 != 0);
    let regs = 1 + q as usize;
    let Regs { d, n, m } = registers(i);
    if i & 1 << 23 == 0 {
        if q && (d | n | m) & 1 != 0 { return Err(Trap::Undefined) }
        let (a, b) = (get(cpu, n, regs), get(cpu, m, regs));
        return same_length(cpu, u, size, regs, i >> 7 & 0x1e | i >> 4 & 1, d, a, b);
    }
    if i & 1 << 4 != 0 {
        return if i >> 19 & 7 == 0 && i & 1 << 7 == 0 { modified_immediate(cpu, i, d, regs) } else { shift_immediate(cpu, i) };
    }
    if size != 3 {
        return if q { by_scalar(cpu, i) } else { different_length(cpu, u, size, i >> 8 & 15, d, n, m) };
    }
    if !u {
        let at = i >> 8 & 15;
        if q && (d | n | m) & 1 != 0 || !q && at > 7 { return Err(Trap::Undefined) }
        let (a, b) = (get(cpu, n, regs), get(cpu, m, regs));
        let all = if q { [a[0], a[1], b[0], b[1]] } else { [a[0], b[0], 0, 0] };
        let (word, s) = ((at / 8) as usize, at % 8 * 8);
        let pick = |w: usize| if s == 0 { all[w] } else { all[w] >> s | all[w + 1] << (64 - s) };
        let v = [pick(word), if q { pick(word + 1) } else { 0 }];
        put(cpu, d, regs, v);
        return Ok(());
    }
    match i >> 8 & 15 {
        0..=7 => two_misc(cpu, i, d, m, regs),
        8..=11 => table_lookup(cpu, i, d, n, m),
        12 if i & 1 << 7 == 0 => {
            let lane = i >> 16 & 15;
            if lane & 7 == 0 || q && d & 1 != 0 { return Err(Trap::Undefined) }
            let bits = 8 << lane.trailing_zeros();
            let index = lane >> (lane.trailing_zeros() + 1);
            let v = splat(cpu.d[m] >> (index * bits) & mask(bits), bits);
            put(cpu, d, regs, [v; 2]);
            Ok(())
        }
        _ => Err(Trap::Undefined),
    }
}

/// Three registers of the same length; `op` is bits 11:8 and 4 of the encoding.
#[allow(clippy::too_many_arguments)]
fn same_length(cpu: &mut CpuState, u: bool, size: u32, regs: usize, op: u32, d: usize, n: Q, m: Q) -> Done {
    let float = op >= 0x18;
    // Float encodings use the low size bit as precision and the high one as opcode.
    if float && size & 1 != 0 { return Err(Trap::Undefined) }
    if size == 3 && !matches!(op, 1 | 3 | 5 | 8..=11 | 16) { return Err(Trap::Undefined) }
    let hi = size & 2 != 0;
    let s = Lanes { size: if float { 2 } else { size }, regs };
    let bits = 8 << s.size;
    let x = |v: u64| ext(v, bits, u);
    let old = get(cpu, d, regs);
    let mut fl = 0;
    let f = &mut fl;
    // Pairwise operations combine neighbouring lanes of Vm:Vn; doubleword only.
    let pairs = || ([evens(s.size, [n[0], m[0]]), 0], [odds(s.size, [n[0], m[0]]), 0]);
    let v = match (op, u) {
        (0x00, _) => s.zip(n, m, |a, b| ((x(a) + x(b)) >> 1) as u64),
        (0x01, _) => s.zip(n, m, |a, b| sat(int(a, bits, u) + int(b, bits, u), bits, u, f)),
        (0x02, _) => s.zip(n, m, |a, b| ((x(a) + x(b) + 1) >> 1) as u64),
        (0x03, _) => std::array::from_fn(|i| {
            let (d, n, m) = (old[i], n[i], m[i]);
            match (u, size) {
                (false, 0) => n & m,
                (false, 1) => n & !m,
                (false, 2) => n | m,
                (false, _) => n | !m,
                (true, 0) => n ^ m,
                (true, 1) => n & d | m & !d,
                (true, 2) => n & m | d & !m,
                (true, _) => n & !m | d & m,
            }
        }),
        (0x04, _) => s.zip(n, m, |a, b| ((x(a) - x(b)) >> 1) as u64),
        (0x05, _) => s.zip(n, m, |a, b| sat(int(a, bits, u) - int(b, bits, u), bits, u, f)),
        (0x06, _) => s.zip(n, m, |a, b| ones(x(a) > x(b))),
        (0x07, _) => s.zip(n, m, |a, b| ones(x(a) >= x(b))),
        // The shift count is the signed low byte of the lane of Vn.
        (0x08 | 0x0a, _) => s.zip(n, m, |by, v| shift(int(v, bits, u), by as i8 as i32, bits, op == 0x0a) as u64),
        (0x09 | 0x0b, _) => s.zip(n, m, |by, v| sat(shift(int(v, bits, u), by as i8 as i32, bits, op == 0x0b), bits, u, f)),
        (0x0c, _) => s.zip(n, m, |a, b| x(a).max(x(b)) as u64),
        (0x0d, _) => s.zip(n, m, |a, b| x(a).min(x(b)) as u64),
        (0x0e, _) => s.zip(n, m, |a, b| x(a).abs_diff(x(b))),
        (0x0f, _) => s.zip3(old, n, m, |d, a, b| d.wrapping_add(x(a).abs_diff(x(b)))),
        (0x10, false) => s.zip(n, m, u64::wrapping_add),
        (0x10, true) => s.zip(n, m, u64::wrapping_sub),
        (0x11, false) => s.zip(n, m, |a, b| ones(a & b != 0)),
        (0x11, true) => s.zip(n, m, |a, b| ones(a == b)),
        (0x12, false) => s.zip3(old, n, m, |d, a, b| d.wrapping_add(a.wrapping_mul(b))),
        (0x12, true) => s.zip3(old, n, m, |d, a, b| d.wrapping_sub(a.wrapping_mul(b))),
        (0x13, false) => s.zip(n, m, u64::wrapping_mul),
        (0x13, true) if size == 0 => s.zip(n, m, polynomial),
        (0x14, _) if regs == 1 => { let (a, b) = pairs(); s.zip(a, b, |a, b| x(a).max(x(b)) as u64) }
        (0x15, _) if regs == 1 => { let (a, b) = pairs(); s.zip(a, b, |a, b| x(a).min(x(b)) as u64) }
        (0x16, _) if size != 0 => {
            let round = if u { 1 << (bits - 1) } else { 0 };
            s.zip(n, m, |a, b| sat((int(a, bits, false) * int(b, bits, false) * 2 + round) >> bits, bits, false, f))
        }
        (0x17, false) if regs == 1 => { let (a, b) = pairs(); s.zip(a, b, u64::wrapping_add) }
        (0x19, false) => s.zip3(old, n, m, |d, a, b| fma(d, if hi { neg(a) } else { a }, b, f)),
        (0x1a, false) => s.zip(n, m, |a, b| if hi { fsub(a, b, f) } else { fadd(a, b, f) }),
        (0x1a, true) if hi => s.zip(n, m, |a, b| abs(fsub(a, b, f))),
        (0x1a, true) if regs == 1 => { let (a, b) = pairs(); s.zip(a, b, |a, b| fadd(a, b, f)) }
        (0x1b, false) => s.zip3(old, n, m, |d, a, b| {
            let p = fmul(a, b, f);
            fadd(d, if hi { neg(p) } else { p }, f)
        }),
        (0x1b, true) if !hi => s.zip(n, m, |a, b| fmul(a, b, f)),
        (0x1c, false) if !hi => s.zip(n, m, |a, b| fcmp(a, b, Cmp::Eq, f)),
        (0x1c, true) => s.zip(n, m, |a, b| fcmp(a, b, if hi { Cmp::Gt } else { Cmp::Ge }, f)),
        (0x1d, true) => s.zip(n, m, |a, b| fcmp(abs(a), abs(b), if hi { Cmp::Gt } else { Cmp::Ge }, f)),
        (0x1e, false) => s.zip(n, m, |a, b| fminmax(a, b, hi, f)),
        (0x1e, true) if regs == 1 => { let (a, b) = pairs(); s.zip(a, b, |a, b| fminmax(a, b, hi, f)) }
        (0x1f, false) if hi => s.zip(n, m, |a, b| { let r = step_product(3.0, a, b, f); round32(r / 2.0, f) }),
        (0x1f, false) => s.zip(n, m, |a, b| { let r = step_product(2.0, a, b, f); round32(r, f) }),
        _ => return Err(Trap::Undefined),
    };
    put(cpu, d, regs, v);
    cpu.fpscr |= fl;
    Ok(())
}

/// Long, wide and narrowing three-register operations; `size` is that of the narrow lanes.
fn different_length(cpu: &mut CpuState, u: bool, size: u32, op: u32, d: usize, n: usize, m: usize) -> Done {
    let wide = Lanes { size: size + 1, regs: 2 };
    let bits = 8 << size;
    if matches!(op, 4 | 6) {
        if (n | m) & 1 != 0 { return Err(Trap::Undefined) }
        let round = if u { 1 << (bits - 1) } else { 0u64 };
        let v = wide.zip(get(cpu, n, 2), get(cpu, m, 2), |a, b| {
            (if op == 4 { a.wrapping_add(b) } else { a.wrapping_sub(b) }).wrapping_add(round)
        });
        cpu.d[d] = odds(size, v);
        return Ok(());
    }
    if d & 1 != 0 { return Err(Trap::Undefined) }
    if matches!(op, 1 | 3) {
        if n & 1 != 0 { return Err(Trap::Undefined) }
        let (a, b) = (get(cpu, n, 2), widen(size, cpu.d[m], u));
        let v = if op == 1 { wide.zip(a, b, u64::wrapping_add) } else { wide.zip(a, b, u64::wrapping_sub) };
        put(cpu, d, 2, v);
        return Ok(());
    }
    long(cpu, u, size, op, d, cpu.d[n], cpu.d[m])
}

/// Operations widening both operands; `d` is even.
fn long(cpu: &mut CpuState, u: bool, size: u32, op: u32, d: usize, n: u64, m: u64) -> Done {
    let s = Lanes { size: size + 1, regs: 2 };
    let bits = 16 << size;
    let polynomial_op = op == 14;
    let (a, b) = (widen(size, n, u || polynomial_op), widen(size, m, u || polynomial_op));
    let old = get(cpu, d, 2);
    let x = |v: u64| sext(v, bits);
    let mut fl = 0;
    let f = &mut fl;
    let doubled = |a: u64, b: u64, f: &mut u32| sat(x(a) as i128 * x(b) as i128 * 2, bits, false, f);
    let v = match op {
        0 => s.zip(a, b, u64::wrapping_add),
        2 => s.zip(a, b, u64::wrapping_sub),
        5 => s.zip3(old, a, b, |d, a, b| d.wrapping_add(x(a).abs_diff(x(b)))),
        7 => s.zip(a, b, |a, b| x(a).abs_diff(x(b))),
        8 => s.zip3(old, a, b, |d, a, b| d.wrapping_add(a.wrapping_mul(b))),
        10 => s.zip3(old, a, b, |d, a, b| d.wrapping_sub(a.wrapping_mul(b))),
        12 => s.zip(a, b, u64::wrapping_mul),
        9 | 11 if !u && size != 0 => s.zip3(old, a, b, |d, a, b| {
            let p = x(doubled(a, b, f)) as i128;
            sat(x(d) as i128 + if op == 9 { p } else { -p }, bits, false, f)
        }),
        13 if !u && size != 0 => s.zip(a, b, |a, b| doubled(a, b, f)),
        14 if !u && size == 0 => s.zip(a, b, polynomial),
        _ => return Err(Trap::Undefined),
    };
    put(cpu, d, 2, v);
    cpu.fpscr |= fl;
    Ok(())
}

/// Two registers and a scalar: the scalar is repeated and handled as a three-register form.
fn by_scalar(cpu: &mut CpuState, i: u32) -> Done {
    let (top, size, op) = (i >> 24 & 1 != 0, i >> 20 & 3, i >> 8 & 15);
    let Regs { d, n, m } = registers(i);
    let scalar = match size {
        1 => splat(cpu.d[m & 7] >> ((m >> 3) * 16) & 0xffff, 16),
        2 => splat(cpu.d[m & 15] >> ((m >> 4) * 32) & 0xffff_ffff, 32),
        _ => return Err(Trap::Undefined),
    };
    if op & 2 != 0 && op < 12 {
        if d & 1 != 0 { return Err(Trap::Undefined) }
        return long(cpu, top, size, 8 + (op >> 2) * 2 + (op & 1), d, cpu.d[n], scalar);
    }
    let regs = 1 + top as usize;
    if top && (d | n) & 1 != 0 { return Err(Trap::Undefined) }
    let (op, u, size) = match op {
        0 => (0x12, false, size),
        4 => (0x12, true, size),
        8 => (0x13, false, size),
        1 if size == 2 => (0x1b, false, 0),
        5 if size == 2 => (0x1b, false, 2),
        9 if size == 2 => (0x1b, true, 0),
        12 => (0x16, false, size),
        13 => (0x16, true, size),
        _ => return Err(Trap::Undefined),
    };
    same_length(cpu, u, size, regs, op, d, get(cpu, n, regs), [scalar; 2])
}

fn shift_immediate(cpu: &mut CpuState, i: u32) -> Done {
    let (u, op, imm, q) = (i >> 24 & 1 != 0, i >> 8 & 15, i >> 16 & 0x3f, i >> 6 & 1 != 0);
    let Regs { d, m, .. } = registers(i);
    let long_lanes = i & 1 << 7 != 0;
    // The highest set bit of L:imm6 gives the lane size; the bits below it hold the count.
    let size = if long_lanes { 3 } else { imm.ilog2() - 3 };
    let bits = 8 << size;
    let left = if long_lanes { imm } else { imm - bits };
    let right = bits - left;
    let mut fl = 0;
    let f = &mut fl;

    if op >= 8 && op != 14 && op != 15 {
        if long_lanes { return Err(Trap::Undefined) }
        if op == 10 {
            if q || d & 1 != 0 { return Err(Trap::Undefined) }
            let v = Lanes { size: size + 1, regs: 2 }.map(widen(size, cpu.d[m], u), |a| a << left);
            put(cpu, d, 2, v);
            return Ok(());
        }
        if op > 10 || m & 1 != 0 { return Err(Trap::Undefined) }
        let wide = bits * 2;
        let shifted = |a: u64, unsigned: bool| shift(int(a, wide, unsigned), -(right as i32), wide, q);
        let v = get(cpu, m, 2);
        cpu.d[d] = match (op, u) {
            (8, false) => narrow(size, v, |a| shifted(a, true) as u64),
            (8, true) => narrow(size, v, |a| sat(shifted(a, false), bits, true, f)),
            _ => narrow(size, v, |a| sat(shifted(a, u), bits, u, f)),
        };
        cpu.fpscr |= fl;
        return Ok(());
    }

    let regs = 1 + q as usize;
    if q && (d | m) & 1 != 0 { return Err(Trap::Undefined) }
    let s = Lanes { size, regs };
    let (old, v) = (get(cpu, d, regs), get(cpu, m, regs));
    let shr = |a: u64, round: bool| shift(int(a, bits, u), -(right as i32), bits, round) as u64;
    let r = match (op, u) {
        (0 | 2, _) => s.map(v, |a| shr(a, op == 2)),
        (1 | 3, _) => s.zip(old, v, |d, a| d.wrapping_add(shr(a, op == 3))),
        (4, true) => {
            let keep = !mask(bits).checked_shr(right).unwrap_or(0);
            s.zip(old, v, |d, a| d & keep | a.checked_shr(right).unwrap_or(0))
        }
        (5, false) => s.map(v, |a| a << left),
        (5, true) => s.zip(old, v, |d, a| d & !(u64::MAX << left) | a << left),
        (6, true) => s.map(v, |a| sat(shift(int(a, bits, false), left as i32, bits, false), bits, true, f)),
        (7, _) => s.map(v, |a| sat(shift(int(a, bits, u), left as i32, bits, false), bits, u, f)),
        (14, _) if size == 2 => s.map(v, |a| fixed_to_float(ext(a, 32, u), right, f)),
        (15, _) if size == 2 => s.map(v, |a| float_to_fixed(a, right, u, f)),
        _ => return Err(Trap::Undefined),
    };
    put(cpu, d, regs, r);
    cpu.fpscr |= fl;
    Ok(())
}

fn modified_immediate(cpu: &mut CpuState, i: u32, d: usize, regs: usize) -> Done {
    let (cmode, op) = (i >> 8 & 15, i & 1 << 5 != 0);
    let imm = (i >> 17 & 0x80 | i >> 12 & 0x70 | i & 15) as u64;
    if regs == 2 && d & 1 != 0 { return Err(Trap::Undefined) }
    let v = match cmode {
        0..=7 => splat(imm << (cmode / 2 * 8), 32),
        8..=11 => splat(imm << (cmode / 2 % 2 * 8), 16),
        12 => splat(imm << 8 | 0xff, 32),
        13 => splat(imm << 16 | 0xffff, 32),
        14 if !op => splat(imm, 8),
        14 => (0..8).filter(|b| imm >> b & 1 != 0).fold(0, |v, b| v | 0xff << (b * 8)),
        _ if !op => splat((imm & 0x80) << 24 | (if imm & 0x40 != 0 { 0x3e00_0000 } else { 0x4000_0000 }) | (imm & 0x3f) << 19, 32),
        _ => return Err(Trap::Undefined),
    };
    for r in &mut cpu.d[d..d + regs] {
        *r = match (cmode, op) {
            (14, _) => v,
            (0..=11, false) if cmode & 1 != 0 => *r | v,
            (0..=11, true) if cmode & 1 != 0 => *r & !v,
            (_, false) => v,
            (_, true) => !v,
        };
    }
    Ok(())
}

fn table_lookup(cpu: &mut CpuState, i: u32, d: usize, n: usize, m: usize) -> Done {
    let count = (i >> 8 & 3) as usize + 1;
    let Some(regs) = cpu.d.get(n..n + count) else { return Err(Trap::Undefined) };
    let mut table = [0; 4];
    table[..count].copy_from_slice(regs);
    let extend = i & 1 << 6 != 0;
    let v = Lanes { size: 0, regs: 1 }.zip([cpu.d[d], 0], [cpu.d[m], 0], |old, at| {
        if at < count as u64 * 8 { table[at as usize / 8] >> (at % 8 * 8) } else if extend { old } else { 0 }
    });
    cpu.d[d] = v[0];
    Ok(())
}

/// Two registers, miscellaneous.
fn two_misc(cpu: &mut CpuState, i: u32, d: usize, m: usize, regs: usize) -> Done {
    let (size, group, op) = (i >> 18 & 3, i >> 16 & 3, i >> 7 & 15);
    let q = regs == 2;
    let bits = 8 << size;
    let s = Lanes { size, regs };
    let undefined = Err(Trap::Undefined);
    let mut fl = 0;
    let f = &mut fl;

    // Narrowing and widening forms use bit 6 as part of the opcode.
    if group == 2 && matches!(op, 4..=6 | 12 | 14) {
        let half = op >= 12;
        let ahp = cpu.fpscr & AHP != 0;
        if size == 3 || half && (size != 1 || q) { return undefined }
        if op == 6 || op == 14 {
            if q || d & 1 != 0 { return undefined }
            let v = widen(size, cpu.d[m], true);
            let wide = Lanes { size: size + 1, regs: 2 };
            let v = if half { wide.map(v, |a| half_to_single(a, ahp, f)) } else { wide.map(v, |a| a << bits) };
            put(cpu, d, 2, v);
        } else {
            if m & 1 != 0 { return undefined }
            let v = get(cpu, m, 2);
            cpu.d[d] = match (op, q) {
                (12, _) => narrow(size, v, |a| single_to_half(a, ahp, f)),
                (4, false) => evens(size, v),
                (4, true) => narrow(size, v, |a| sat(int(a, bits * 2, false), bits, true, f)),
                _ => narrow(size, v, |a| sat(int(a, bits * 2, q), bits, q, f)),
            };
        }
        cpu.fpscr |= fl;
        return Ok(());
    }

    if q && (d | m) & 1 != 0 { return undefined }
    let (old, v) = (get(cpu, d, regs), get(cpu, m, regs));
    if size == 3 { return undefined }
    let r = match (group, op) {
        (0, 0..=2) if op + size < 3 => v.map(|x| (size..3 - op).fold(x, |x, k| {
            let (b, low) = (8 << k, splat(mask(8 << k), 16 << k));
            (x & low) << b | x >> b & low
        })),
        (0, 4 | 5 | 12 | 13) => {
            let u = op & 1 != 0;
            let add = |a: u64| (ext(a & mask(bits), bits, u) + ext(a >> bits, bits, u)) as u64;
            let wide = Lanes { size: size + 1, regs };
            if op < 12 { wide.map(v, add) } else { wide.zip(old, v, |d, a| d.wrapping_add(add(a))) }
        }
        (0, 8) => s.map(v, |a| {
            let a = sext(a, bits);
            ((a ^ a >> 63).leading_zeros() + bits - 65) as u64
        }),
        (0, 9) => s.map(v, |a| (a.leading_zeros() + bits - 64) as u64),
        (0, 10) if size == 0 => s.map(v, |a| a.count_ones() as u64),
        (0, 11) if size == 0 => v.map(|a| !a),
        (0, 14) => s.map(v, |a| sat(int(a, bits, false).abs(), bits, false, f)),
        (0, 15) => s.map(v, |a| sat(-int(a, bits, false), bits, false, f)),
        (1, 0..=4) => s.map(v, |a| {
            let a = sext(a, bits);
            ones(match op { 0 => a > 0, 1 => a >= 0, 2 => a == 0, 3 => a <= 0, _ => a < 0 })
        }),
        (1, 6) => s.map(v, |a| sext(a, bits).unsigned_abs()),
        (1, 7) => s.map(v, u64::wrapping_neg),
        (1, 8..=12) if size == 2 => s.map(v, |a| match op {
            8 => fcmp(a, 0, Cmp::Gt, f),
            9 => fcmp(a, 0, Cmp::Ge, f),
            10 => fcmp(a, 0, Cmp::Eq, f),
            11 => fcmp(0, a, Cmp::Ge, f),
            _ => fcmp(0, a, Cmp::Gt, f),
        }),
        (1, 14) if size == 2 => s.map(v, abs),
        (1, 15) if size == 2 => s.map(v, neg),
        (2, 0..=3) => {
            let (new_d, new_m) = match op {
                0 if size == 0 => (v, old),
                1 => {
                    let low = splat(mask(bits), bits * 2);
                    (std::array::from_fn(|i| old[i] & low | (v[i] & low) << bits),
                     std::array::from_fn(|i| old[i] >> bits & low | v[i] & !low))
                }
                2 if q => ([evens(size, old), evens(size, v)], [odds(size, old), odds(size, v)]),
                3 if q => (interleave(size, old[0], v[0]), interleave(size, old[1], v[1])),
                2 if size < 2 => {
                    let both = [old[0], v[0]];
                    ([evens(size, both), 0], [odds(size, both), 0])
                }
                3 if size < 2 => {
                    let both = interleave(size, old[0], v[0]);
                    (both, [both[1], 0])
                }
                _ => return undefined,
            };
            put(cpu, m, regs, new_m);
            new_d
        }
        (3, 8) if size == 2 => s.map(v, |a| if a >> 31 == 0 { u64::MAX } else { recip_estimate(a >> 23) << 23 }),
        (3, 9) if size == 2 => s.map(v, |a| if a >> 30 == 0 { u64::MAX } else { rsqrt_estimate(a >> 23) << 23 }),
        (3, 10) if size == 2 => s.map(v, |a| float_recip_estimate(a, f)),
        (3, 11) if size == 2 => s.map(v, |a| float_rsqrt_estimate(a, f)),
        (3, 12 | 13) if size == 2 => s.map(v, |a| fixed_to_float(ext(a, 32, op == 13), 0, f)),
        (3, _) if size == 2 && op >= 14 => s.map(v, |a| float_to_fixed(a, 0, op == 15, f)),
        _ => return undefined,
    };
    put(cpu, d, regs, r);
    cpu.fpscr |= fl;
    Ok(())
}

// Element and structure loads and stores

/// Largest naturally aligned access of at most 8 bytes that starts at `va`.
fn chunk(va: u32, left: usize) -> usize { 1 << va.trailing_zeros().min(left.ilog2()).min(3) }

fn read_bytes<M: Memory>(cpu: &CpuState, mem: &mut M, va: u32, out: &mut [u8]) -> Done {
    let mut i = 0;
    while i < out.len() {
        let at = va.wrapping_add(i as u32);
        let n = chunk(at, out.len() - i);
        let v = match n {
            8 => mem.read64(cpu, at)?,
            4 => mem.read(cpu, at, Size::Word, false)? as u64,
            2 => mem.read(cpu, at, Size::Half, false)? as u64,
            _ => mem.read(cpu, at, Size::Byte, false)? as u64,
        };
        out[i..i + n].copy_from_slice(&v.to_le_bytes()[..n]);
        i += n;
    }
    Ok(())
}
fn write_bytes<M: Memory>(cpu: &CpuState, mem: &mut M, va: u32, data: &[u8]) -> Done {
    let mut i = 0;
    while i < data.len() {
        let at = va.wrapping_add(i as u32);
        let n = chunk(at, data.len() - i);
        let mut b = [0; 8];
        b[..n].copy_from_slice(&data[i..i + n]);
        let v = u64::from_le_bytes(b);
        match n {
            8 => mem.write64(cpu, at, v)?,
            4 => mem.write(cpu, at, Size::Word, v as u32, false)?,
            2 => mem.write(cpu, at, Size::Half, v as u32, false)?,
            _ => mem.write(cpu, at, Size::Byte, v as u32, false)?,
        }
        i += n;
    }
    Ok(())
}

fn load_store<M: Memory>(cpu: &mut CpuState, mem: &mut M, i: u32) -> Done {
    let (load, rn, rm) = (i & 1 << 21 != 0, (i >> 16 & 15) as usize, (i & 15) as usize);
    let d = (i >> 12 & 15 | i >> 18 & 16) as usize;
    let kind = i >> 8 & 15;
    let undefined = Err(Trap::Undefined);
    if rn == 15 { return undefined }
    let va = cpu.r[rn];

    let len = if i & 1 << 23 == 0 {
        // Structures of `n` registers spaced `inc` apart, repeated for `groups` consecutive registers.
        let (n, inc, groups) = match kind {
            0 | 1 => (4, 1 + kind as usize, 1),
            2 => (1, 1, 4),
            3 => (2, 2, 2),
            4 | 5 => (3, kind as usize - 3, 1),
            6 => (1, 1, 3),
            7 => (1, 1, 1),
            8 | 9 => (2, kind as usize - 7, 1),
            10 => (1, 1, 2),
            _ => return undefined,
        };
        let (size, align) = (i >> 6 & 3, i >> 4 & 3);
        let bad_align = match kind { 4..=7 => align > 1, 8..=10 => align == 3, _ => false };
        if bad_align || size == 3 && n != 1 || d + (n - 1) * inc + groups > 32 { return undefined }
        check_alignment(cpu, va, if align == 0 { 1 } else { 4 << align }, 1 << size, !load)?;
        let len = n * groups * 8;
        let mut bytes = [0; 32];
        if load {
            read_bytes(cpu, mem, va, &mut bytes[..len])?;
            if n == 1 {
                for (r, b) in cpu.d[d..d + groups].iter_mut().zip(bytes.as_chunks().0) { *r = u64::from_le_bytes(*b) }
            } else {
                let mut regs = [0; 4];
                structures(size, n, groups, |r, shift, at| regs[r] |= lane_from(&bytes[at..at + (1 << size)]) << shift);
                for g in 0..groups { for k in 0..n { cpu.d[d + g + k * inc] = regs[g * n + k] } }
            }
        } else {
            if n == 1 {
                for (r, b) in cpu.d[d..d + groups].iter().zip(bytes.as_chunks_mut().0) { *b = r.to_le_bytes() }
            } else {
                structures(size, n, groups, |r, shift, at| {
                    let v = cpu.d[d + r / n + r % n * inc] >> shift;
                    bytes[at..at + (1 << size)].copy_from_slice(&v.to_le_bytes()[..1 << size]);
                });
            }
            write_bytes(cpu, mem, va, &bytes[..len])?;
        }
        len
    } else if kind >= 12 {
        // One structure to all lanes.
        if !load { return undefined }
        let n = (kind & 3) as usize + 1;
        let (size, two, aligned) = (i >> 6 & 3, (i >> 5 & 1) as usize, i & 1 << 4 != 0);
        let align = match (n, size, aligned) {
            (4, 3, true) => 16,
            (_, 3, _) | (1, 0, true) | (3, _, true) => return undefined,
            (_, _, false) => 1,
            (4, 2, true) => 8,
            _ => (n as u32) << size,
        };
        let size = size.min(2);
        // For VLD1 bit 5 selects two consecutive registers instead of the spacing.
        let (inc, copies) = if n == 1 { (1, 1 + two) } else { (1 + two, 1) };
        if d + (n - 1) * inc + copies > 32 { return undefined }
        check_alignment(cpu, va, align, 1 << size, false)?;
        let (len, bits) = (n << size, 8 << size);
        let mut bytes = [0; 16];
        read_bytes(cpu, mem, va, &mut bytes[..len])?;
        for (k, b) in bytes[..len].chunks_exact(1 << size).enumerate() {
            cpu.d[d + k * inc..][..copies].fill(splat(lane_from(b), bits));
        }
        len
    } else {
        // One structure to or from one lane.
        let (n, size, ia) = ((kind & 3) as usize + 1, kind >> 2, i >> 4 & 15);
        // Bits of index_align below the lane index: the register spacing (from halfwords up), then alignment.
        let low = ia & ((2 << size) - 1);
        let (spaced, a) = if size == 0 { (false, low) } else { (low >> size != 0, low & ((1 << size) - 1)) };
        let align = match (n, size, a) {
            (_, _, 0) => 1,
            (1, 1, 1) => 2,
            (1, 2, 3) => 4,
            (2, _, 1) => 2 << size,
            (4, 0 | 1, 1) => 4 << size,
            (4, 2, 1 | 2) => 4 << a,
            _ => return undefined,
        };
        let inc = 1 + spaced as usize;
        if n == 1 && spaced || d + (n - 1) * inc > 31 { return undefined }
        check_alignment(cpu, va, align, 1 << size, !load)?;
        let (len, bits) = (n << size, 8 << size);
        let shift = (ia >> (size + 1)) * bits;
        let mut bytes = [0; 16];
        if load {
            read_bytes(cpu, mem, va, &mut bytes[..len])?;
            for (k, b) in bytes[..len].chunks_exact(1 << size).enumerate() {
                let r = &mut cpu.d[d + k * inc];
                *r = *r & !(mask(bits) << shift) | lane_from(b) << shift;
            }
        } else {
            for (k, b) in bytes[..len].chunks_exact_mut(1 << size).enumerate() {
                b.copy_from_slice(&(cpu.d[d + k * inc] >> shift).to_le_bytes()[..1 << size]);
            }
            write_bytes(cpu, mem, va, &bytes[..len])?;
        }
        len
    };
    match rm {
        15 => {}
        13 => cpu.r[rn] = va.wrapping_add(len as u32),
        _ => cpu.r[rn] = va.wrapping_add(cpu.r[rm]),
    }
    Ok(())
}

/// Visits every element of `groups` runs of `n`-register structures in memory order, passing the
/// register (`group * n + k`), the bit offset of its lane and the byte offset in memory.
fn structures(size: u32, n: usize, groups: usize, mut f: impl FnMut(usize, u32, usize)) {
    let mut at = 0;
    for g in 0..groups {
        for lane in 0..8u32 >> size {
            for k in 0..n {
                f(g * n + k, lane * (8 << size), at);
                at += 1 << size;
            }
        }
    }
}
fn lane_from(b: &[u8]) -> u64 { b.iter().rev().fold(0, |v, b| v << 8 | *b as u64) }

/// An explicit alignment is always checked, the element size only with SCTLR.A set.
fn check_alignment(cpu: &CpuState, va: u32, align: u32, element: u32, write: bool) -> Done {
    let need = if cpu.cp15.sctlr & 2 != 0 { align.max(element.min(4)) } else { align };
    if va.is_multiple_of(need) { return Ok(()) }
    let (access, wnr) = if write { (Access::Write, 1 << 11) } else { (Access::Read, 0) };
    Err(Trap::Fault(Fault { access, fsr: 1 | wnr, far: va }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u32 = 0x1000;
    /// 128 bytes at `BASE`; anything else faults. Only naturally aligned accesses are allowed.
    #[derive(Clone, Debug, PartialEq)]
    struct Mem([u8; 128]);
    impl Mem {
        fn slot(&mut self, va: u32, n: usize, access: Access) -> Result<&mut [u8], Trap> {
            assert_eq!(va as usize % n, 0, "unaligned access");
            let at = va.wrapping_sub(BASE) as usize;
            self.0.get_mut(at..at.saturating_add(n)).ok_or(Trap::Fault(Fault { access, fsr: 7, far: va }))
        }
    }
    impl Memory for Mem {
        fn read(&mut self, _: &CpuState, va: u32, size: Size, _: bool) -> Result<u32, Trap> {
            Ok(lane_from(self.slot(va, size as usize, Access::Read)?) as u32)
        }
        fn write(&mut self, _: &CpuState, va: u32, size: Size, v: u32, _: bool) -> Done {
            self.slot(va, size as usize, Access::Write)?.copy_from_slice(&v.to_le_bytes()[..size as usize]);
            Ok(())
        }
        fn read64(&mut self, _: &CpuState, va: u32) -> Result<u64, Trap> { Ok(lane_from(self.slot(va, 8, Access::Read)?)) }
        fn write64(&mut self, _: &CpuState, va: u32, v: u64) -> Done {
            self.slot(va, 8, Access::Write)?.copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn compare_exchange(&mut self, _: &CpuState, _: u32, _: u32, _: u64, _: u64) -> Result<bool, Trap> { unreachable!() }
    }
    fn cpu() -> CpuState {
        let mut c = CpuState::new(0);
        c.fpexc = 1 << 30;
        c.cp15.cpacr = 0xf << 20;
        c.d = std::array::from_fn(|i| 0x0101_0101_0101_0101 * i as u64);
        c
    }
    fn run(c: &mut CpuState, insn: u32) -> Done { step(c, &mut Mem([0; 128]), insn) }

    /// Initial q8 (destination), q9 (Vn) and q2 (Vm).
    type Inputs = [Q; 3];
    /// Assembly, encoding, inputs, expected d16 or q8, expected FPSCR flags. Encodings come from
    /// an assembler and results from the equivalent AArch64 instructions on real hardware.
    type Row = (&'static str, u32, &'static Inputs, &'static [u64], u32);
    /// As `Row`, with the expected second operand instead of flags.
    type PermuteRow = (&'static str, u32, &'static Inputs, &'static [u64], &'static [u64]);

    fn loaded(inputs: &Inputs) -> CpuState {
        let mut c = cpu();
        c.d[16..18].copy_from_slice(&inputs[0]);
        c.d[18..20].copy_from_slice(&inputs[1]);
        c.d[4..6].copy_from_slice(&inputs[2]);
        c
    }
    /// Checks results and that nothing else changed.
    fn check(rows: &[Row]) {
        for &(name, insn, inputs, expected, flags) in rows {
            let mut c = loaded(inputs);
            let mut want = c.clone();
            want.d[16..16 + expected.len()].copy_from_slice(expected);
            want.fpscr |= flags;
            assert_eq!(run(&mut c, insn), Ok(()), "{name}");
            assert_eq!((&c.d[16..18], c.fpscr), (&want.d[16..18], want.fpscr), "{name}: {:x?} {:#x}", &c.d[16..18], c.fpscr);
            assert_eq!(c, want, "{name}");
        }
    }
    #[test]
    fn three_registers_same_length() { check(SAME_LENGTH); check(SAME_LENGTH_FLOAT) }
    #[test]
    fn three_registers_different_length() { check(DIFFERENT_LENGTH) }
    #[test]
    fn two_registers_and_a_scalar() { check(BY_SCALAR) }
    #[test]
    fn shifts_by_immediate() { check(SHIFT_IMMEDIATE) }
    #[test]
    fn modified_immediates() { check(MODIFIED_IMMEDIATE) }
    #[test]
    fn extract_and_duplicate() { check(EXTRACT_AND_DUPLICATE) }
    #[test]
    fn two_registers_miscellaneous() { check(TWO_REGISTER_MISC) }
    #[test]
    fn permutes_write_both_registers() {
        for &(name, insn, inputs, d, m) in PERMUTE {
            let mut c = loaded(inputs);
            let mut want = c.clone();
            want.d[16..16 + d.len()].copy_from_slice(d);
            want.d[4..4 + m.len()].copy_from_slice(m);
            assert_eq!(run(&mut c, insn), Ok(()), "{name}");
            assert_eq!(c, want, "{name}");
        }
    }

    #[test]
    fn float_special_cases() {
        const ONE: u32 = 0x3f80_0000;
        const NAN: u32 = DEFAULT_NAN;
        const SNAN: u32 = 0xff80_0001;
        const QNAN: u32 = 0xffc1_2345;
        const MIN: u32 = 0x0080_0000;
        const MAX: u32 = 0x7f7f_ffff;
        const TWO: u32 = 0x4000_0000;
        const ALL: u32 = u32::MAX;
        // Encoding for d16, d18, d4; d, n, m; result and flags.
        let rows: &[(&str, u32, [u32; 3], u32, u32)] = &[
            ("vadd", 0xf242_0d84, [0, INF, INF | SIGN], NAN, IOC),
            ("vadd", 0xf242_0d84, [0, ONE, SNAN], NAN, IOC),
            ("vadd", 0xf242_0d84, [0, QNAN, ONE], NAN, 0),
            ("vadd", 0xf242_0d84, [0, MAX, MAX], INF, OFC | IXC),
            ("vadd", 0xf242_0d84, [0, 1, SIGN | 1], 0, IDC),
            ("vadd", 0xf242_0d84, [0, SIGN, SIGN], SIGN, 0),
            // One minus a value far below its last place, and an exact tie to even.
            ("vsub", 0xf262_0d84, [0, ONE, MIN], ONE, IXC),
            ("vsub", 0xf262_0d84, [0, ONE, 0x3300_0000], ONE, IXC),
            ("vsub", 0xf262_0d84, [0, ONE, 0x3300_0001], 0x3f7f_ffff, IXC),
            ("vsub", 0xf262_0d84, [0, MIN, 0x00c0_0000], SIGN, UFC),
            ("vmul", 0xf342_0d94, [0, 0, INF], NAN, IOC),
            // Would round up to the smallest normal, but is flushed before rounding.
            ("vmul", 0xf342_0d94, [0, 0x00ff_ffff, 0x3f00_0000], 0, UFC),
            // 1 + 2^-23 squared: only the fused form keeps the 2^-46 term.
            ("vfma", 0xf242_0c94, [0xbf80_0002, 0x3f80_0001, 0x3f80_0001], 0x2880_0000, 0),
            ("vmla", 0xf242_0d94, [0xbf80_0002, 0x3f80_0001, 0x3f80_0001], 0, IXC),
            ("vfma", 0xf242_0c94, [QNAN, 0, INF], NAN, IOC),
            ("vfma", 0xf242_0c94, [INF | SIGN, INF, ONE], NAN, IOC),
            ("vmax", 0xf242_0f84, [0, 0, SIGN], 0, 0),
            ("vmin", 0xf262_0f84, [0, 0, SIGN], SIGN, 0),
            ("vmax", 0xf242_0f84, [0, QNAN, ONE], NAN, 0),
            ("vceq", 0xf242_0e84, [0, QNAN, QNAN], 0, 0),
            ("vceq", 0xf242_0e84, [0, SNAN, ONE], 0, IOC),
            ("vceq", 0xf242_0e84, [0, 0, SIGN], ALL, 0),
            ("vcge", 0xf342_0e84, [0, QNAN, ONE], 0, IOC),
            ("vrecps", 0xf242_0f94, [0, INF, 0], TWO, 0),
            ("vrecps", 0xf242_0f94, [0, ONE, TWO], 0, 0),
            ("vrsqrts", 0xf262_0f94, [0, 0, INF], 0x3fc0_0000, 0),
            ("vrsqrts", 0xf262_0f94, [0, ONE, ONE], ONE, 0),
            ("vrecpe", 0xf3fb_0504, [0, 0, ONE], 0x3f7f_8000, 0),
            ("vrecpe", 0xf3fb_0504, [0, 0, SIGN | MIN], 0xfe7f_8000, 0),
            ("vrecpe", 0xf3fb_0504, [0, 0, 0x7e80_0000], 0, UFC),
            ("vrecpe", 0xf3fb_0504, [0, 0, SIGN | INF], SIGN, 0),
            ("vrecpe", 0xf3fb_0504, [0, 0, SIGN], SIGN | INF, DZC),
            ("vrecpe", 0xf3fb_0504, [0, 0, QNAN], NAN, 0),
            ("vrsqrte", 0xf3fb_0584, [0, 0, ONE], 0x3f7f_8000, 0),
            ("vrsqrte", 0xf3fb_0584, [0, 0, 0x4080_0000], 0x3eff_8000, 0),
            ("vrsqrte", 0xf3fb_0584, [0, 0, TWO], 0x3f34_8000, 0),
            ("vrsqrte", 0xf3fb_0584, [0, 0, SIGN | ONE], NAN, IOC),
            ("vrsqrte", 0xf3fb_0584, [0, 0, SIGN], SIGN | INF, DZC),
            ("vrsqrte", 0xf3fb_0584, [0, 0, INF], 0, 0),
            ("vcvt.s32.f32", 0xf3fb_0704, [0, 0, QNAN], 0, IOC),
            ("vcvt.s32.f32", 0xf3fb_0704, [0, 0, 0x4f00_0000], 0x7fff_ffff, IOC),
            ("vcvt.s32.f32", 0xf3fb_0704, [0, 0, 0xcf00_0000], 0x8000_0000, 0),
            ("vcvt.s32.f32", 0xf3fb_0704, [0, 0, 0xbfc0_0000], ALL, IXC),
            ("vcvt.u32.f32", 0xf3fb_0784, [0, 0, SIGN | ONE], 0, IOC),
            ("vcvt.u32.f32", 0xf3fb_0784, [0, 0, 0xbf00_0000], 0, IXC),
            ("vcvt.f32.s32", 0xf3fb_0604, [0, 0, ALL], SIGN | ONE, 0),
            ("vcvt.f32.u32", 0xf3fb_0684, [0, 0, ALL], 0x4f80_0000, IXC),
        ];
        for &(name, insn, values, result, flags) in rows {
            let mut c = loaded(&values.map(|v| [splat(v as u64, 32); 2]));
            assert_eq!(run(&mut c, insn), Ok(()), "{name}");
            assert_eq!((c.d[16], c.fpscr), (splat(result as u64, 32), flags), "{name} {values:x?}: {:x} {:x}", c.d[16], c.fpscr);
        }
    }

    #[test]
    fn half_precision_conversions() {
        // Single, half with IEEE format and flags, half with the alternative format and flags.
        for (x, ieee, ieee_flags, alternative, alternative_flags) in [
            (0x477f_e000u32, 0x7bff, 0, 0x7bff, 0),
            (0x477f_f000, 0x7c00, OFC | IXC, 0x7c00, IXC),
            (0xc7ff_e000, 0xfc00, OFC | IXC, 0xffff, 0),
            (0x4800_0000, 0x7c00, OFC | IXC, 0x7fff, IOC),
            (0xff80_0000, 0xfc00, 0, 0xffff, IOC),
            (0xffc0_0000, 0x7e00, 0, 0x8000, IOC),
            (0x7f80_0001, 0x7e00, IOC, 0, IOC),
            (0x3380_0000, 0x0001, 0, 0x0001, 0),
            (0x3300_0000, 0x0000, UFC | IXC, 0x0000, UFC | IXC),
            (0xb300_0001, 0x8001, UFC | IXC, 0x8001, UFC | IXC),
            (0x0000_0001, 0x0000, IDC, 0x0000, IDC),
        ] {
            for (fpscr, half, flags) in [(0, ieee, ieee_flags), (AHP, alternative, alternative_flags)] {
                let mut c = loaded(&[[0; 2], [0; 2], [splat(x as u64, 32); 2]]);
                c.fpscr = fpscr;
                assert_eq!(run(&mut c, 0xf3f6_0604), Ok(()));
                assert_eq!((c.d[16], c.fpscr), (splat(half, 16), fpscr | flags), "{x:x} {fpscr:x}: {:x} {:x}", c.d[16], c.fpscr);
            }
        }
        for (half, ieee, flags, alternative) in [
            (0x3c00, ONE_AND_HALF - 0x40_0000, 0, ONE_AND_HALF - 0x40_0000),
            (0x3e00, ONE_AND_HALF, 0, ONE_AND_HALF),
            (0x8001, 0xb380_0000, 0, 0xb380_0000),
            (0x03ff, 0x387f_c000, 0, 0x387f_c000),
            (0x7c00, INF, 0, 0x4780_0000),
            (0xfc01, DEFAULT_NAN, IOC, 0xc780_2000),
            (0x7fff, DEFAULT_NAN, 0, 0x47ff_e000),
        ] {
            for (fpscr, single, flags) in [(0, ieee, flags), (AHP, alternative, 0)] {
                let mut c = loaded(&[[0; 2], [0; 2], [splat(half, 16); 2]]);
                c.fpscr = fpscr;
                assert_eq!(run(&mut c, 0xf3f6_0704), Ok(()));
                assert_eq!((c.d[17], c.fpscr), (splat(single as u64, 32), fpscr | flags), "{half:x} {fpscr:x}");
            }
        }
    }
    const ONE_AND_HALF: u32 = 0x3fc0_0000;

    #[test]
    fn saturation_flag_is_sticky() {
        let mut c = loaded(&[[0; 2], [u64::MAX, 0], [1, 0]]);
        assert_eq!(run(&mut c, 0xf342_0094), Ok(())); // vqadd.u8 d16, d18, d4
        assert_eq!((c.d[16], c.fpscr), (u64::MAX, QC));
        c.d[18] = 0;
        assert_eq!(run(&mut c, 0xf342_0094), Ok(()));
        assert_eq!((c.d[16], c.fpscr), (1, QC));
    }

    #[test]
    fn register_and_scalar_fields() {
        // Every register starts as its own number repeated in each byte.
        for (name, insn, d, expected) in [
            ("vadd.i64 d31, d15, d16", 0xf27f_f820, 31, 0x1f1f_1f1f_1f1f_1f1f),
            ("vadd.i64 d1, d31, d14", 0xf23f_188e, 1, 0x2d2d_2d2d_2d2d_2d2d),
            ("vmul.i16 d0, d1, d7[3]", 0xf291_086f, 0, splat(0x0101 * 0x0707 % 0x1_0000, 16)),
            ("vmul.i32 d0, d1, d15[1]", 0xf2a1_086f, 0, splat(0x0101_0101 * 0x0f0f_0f0f % 0x1_0000_0000, 32)),
        ] {
            let mut c = cpu();
            let mut want = c.clone();
            want.d[d] = expected;
            assert_eq!(run(&mut c, insn), Ok(()), "{name}");
            assert_eq!(c, want, "{name}");
        }
    }

    #[test]
    fn table_lookup_bounds() {
        let indexes = u64::from_le_bytes([0, 7, 8, 15, 16, 24, 31, 32]);
        for (name, insn, expected) in [
            ("vtbl.8 d0, {d30}, d1", 0xf3be_0881, [0x80, 0x87, 0, 0, 0, 0, 0, 0]),
            ("vtbl.8 d0, {d28, d29}, d1", 0xf3bc_0981, [0x80, 0x87, 0x88, 0x8f, 0, 0, 0, 0]),
            ("vtbl.8 d0, {d28-d30}, d1", 0xf3bc_0a81, [0x80, 0x87, 0x88, 0x8f, 0x90, 0, 0, 0]),
            ("vtbl.8 d0, {d28-d31}, d1", 0xf3bc_0b81, [0x80, 0x87, 0x88, 0x8f, 0x90, 0x98, 0x9f, 0]),
            ("vtbx.8 d0, {d30}, d1", 0xf3be_08c1, [0x80, 0x87, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55]),
            ("vtbx.8 d0, {d28-d30}, d1", 0xf3bc_0ac1, [0x80, 0x87, 0x88, 0x8f, 0x90, 0x55, 0x55, 0x55]),
        ] {
            let mut c = cpu();
            let first = (insn >> 16 & 15 | 16) as usize;
            for (r, d) in c.d[first..].iter_mut().enumerate() { *d = u64::from_le_bytes(std::array::from_fn(|b| (0x80 + r * 8 + b) as u8)) }
            c.d[0] = 0x5555_5555_5555_5555;
            c.d[1] = indexes;
            assert_eq!(run(&mut c, insn), Ok(()), "{name}");
            assert_eq!(c.d[0].to_le_bytes(), expected, "{name}");
        }
    }

    /// Byte `k` of memory holds `k`; registers start as 0xee bytes. r1 is the base, r2 is 0x40.
    #[test]
    fn element_and_structure_loads() {
        for &(name, insn, writeback, expected) in LOADS {
            let mut c = cpu();
            c.d = [0xeeee_eeee_eeee_eeee; 32];
            (c.r[1], c.r[2]) = (BASE, 0x40);
            let mut want = c.clone();
            for &(r, v) in expected { want.d[r] = v }
            want.r[1] += writeback;
            let mut mem = Mem(std::array::from_fn(|i| i as u8));
            assert_eq!(step(&mut c, &mut mem, insn), Ok(()), "{name}");
            assert_eq!(c.d, want.d, "{name}: {:x?}", c.d);
            assert_eq!(c, want, "{name}");
        }
    }
    /// Byte `k` of register `r` holds `8 * r + k`; the expected words are followed by zeroes.
    #[test]
    fn element_and_structure_stores() {
        for &(name, insn, writeback, expected) in STORES {
            let mut c = cpu();
            c.d = std::array::from_fn(|r| u64::from_le_bytes(std::array::from_fn(|k| (8 * r + k) as u8)));
            (c.r[1], c.r[2]) = (BASE, 0x40);
            let mut want = c.clone();
            want.r[1] += writeback;
            let (mut mem, mut bytes) = (Mem([0; 128]), Mem([0; 128]));
            for (b, w) in bytes.0.as_chunks_mut().0.iter_mut().zip(expected) { *b = w.to_le_bytes() }
            assert_eq!(step(&mut c, &mut mem, insn), Ok(()), "{name}");
            assert_eq!(mem, bytes, "{name}");
            assert_eq!(c, want, "{name}");
        }
    }
    #[test]
    fn unaligned_and_faulting_transfers() {
        let start = |va: u32| { let mut c = cpu(); c.r[1] = va; c };
        let fault = |access, fsr, far| Err(Trap::Fault(Fault { access, fsr, far }));
        let mut mem = Mem(std::array::from_fn(|i| i as u8));

        // vst1.8 {d3-d6}, [r1]! and vld1.32 {d3, d4}, [r1]! at an odd address.
        let mut c = start(BASE + 65);
        assert_eq!(step(&mut c, &mut mem, 0xf401_320d), Ok(()));
        assert_eq!(mem.0[64..98], std::array::from_fn::<u8, 34, _>(|i| if i == 0 { 64 } else if i == 33 { 97 } else { 3 + (i as u8 - 1) / 8 }));
        let mut c = start(BASE + 1);
        assert_eq!(step(&mut c, &mut mem, 0xf421_3a8d), Ok(()));
        assert_eq!((c.d[3], c.d[4], c.r[1]), (0x0807_0605_0403_0201, 0x100f_0e0d_0c0b_0a09, BASE + 17));

        // SCTLR.A checks the element size: vld1.32 faults, vld1.8 {d3}, [r1] does not.
        let mut c = start(BASE + 1);
        c.cp15.sctlr = 2;
        let before = c.clone();
        assert_eq!(step(&mut c, &mut mem, 0xf421_3a8d), fault(Access::Read, 1, BASE + 1));
        assert_eq!(c, before);
        assert_eq!(step(&mut c, &mut mem, 0xf421_370f), Ok(()));

        // An explicit alignment always applies: vst1.32 {d3}, [r1:64]!
        let (mut c, stored) = (start(BASE + 4), mem.clone());
        let before = c.clone();
        assert_eq!(step(&mut c, &mut mem, 0xf401_379d), fault(Access::Write, 0x801, BASE + 4));
        assert_eq!((&c, &mem), (&before, &stored));

        // The second doubleword is unmapped: nothing is loaded or written back.
        let mut c = start(BASE + 120);
        let before = c.clone();
        assert_eq!(step(&mut c, &mut mem, 0xf421_3a8d), fault(Access::Read, 7, BASE + 128));
        assert_eq!(c, before);
    }

    #[test]
    fn undefined_encodings() {
        for (why, insn) in [
            ("odd Q destination", 0xf242_18c4),
            ("odd Q source", 0xf243_08c4),
            ("vhadd.s64", 0xf272_0084),
            ("vqdmulh.s8", 0xf242_0b84),
            ("vmul.p16", 0xf352_0994),
            ("vpadd.i8 q", 0xf242_0bd4),
            ("vceq.f with size 01", 0xf252_0e84),
            ("vaddl to an odd register", 0xf2c2_1084),
            ("vqdmull.u16", 0xf3d2_0d84),
            ("vmull.p16", 0xf2d2_0e84),
            ("vqshlu with U clear", 0xf2c9_0614),
            ("fixed-point vcvt below 32 fraction bits field", 0xf2d0_0e14),
            ("cmode 1111 with op set", 0xf2c0_0f30),
            ("vext d beyond 7", 0xf2f2_0884),
            ("vdup with no lane size", 0xf3f0_0c04),
            ("vtbl past d31", 0xf3bf_2a8f),
            ("vrev64.64", 0xf3fc_0004),
            ("vzip.32 d", 0xf3fa_0184),
            ("vld1 past d31", 0xf468_f6c2),
            ("vld1 from pc", 0xf42f_0656),
            ("vst1 to all lanes", 0xf481_3c0f),
            ("vld2.64", 0xf421_38cf),
            ("vld3 to all lanes with alignment", 0xf4a1_3e1f),
            ("bit 20 of a load", 0xf431_370f),
            ("pld", 0xf5d1_f000),
            ("not advanced simd", 0xe280_0000),
        ] {
            let mut c = cpu();
            c.r[1] = BASE;
            let before = c.clone();
            assert_eq!(run(&mut c, insn), Err(Trap::Undefined), "{why}");
            assert_eq!(c, before, "{why}");
        }
    }
    #[test]
    fn access_controls() {
        for (cpacr, fpexc, user, allowed) in [
            (0xf << 20, 1 << 30, true, true),
            (0xf << 20, 0, false, false),
            (0, 1 << 30, false, false),
            (0x5 << 20, 1 << 30, false, true),
            (0x5 << 20, 1 << 30, true, false),
            (0x3 << 20, 1 << 30, false, false),
            (1 << 31 | 0xf << 20, 1 << 30, false, false),
        ] {
            let mut c = cpu();
            (c.cp15.cpacr, c.fpexc) = (cpacr, fpexc);
            if user { c.cpsr = c.cpsr & !0x1f | 0x10 }
            let expected = if allowed { Ok(()) } else { Err(Trap::Undefined) };
            assert_eq!(run(&mut c, 0xf242_0094), expected, "{cpacr:x} {fpexc:x} {user}");
        }
    }

    const I8: Inputs = [[0x7f8001ff_10325476, 0x80007f01_ff55aa10], [0x7f8080ff_01807f00, 0x5533c40f_f0fe0281], [0x01807fff_ff017f00, 0xaa333c0f_1002fe81]];
    const I16: Inputs = [[0x7fff8000_0001ffff, 0x12347f00_80010000], [0x7fff8000_8000ffff, 0x1234c0de_00ff4000], [0x00018000_7fffffff, 0xff003c01_00ff0003]];
    const I32: Inputs = [[0x7fffffff_80000000, 0x00000001_7fff0000], [0x7fffffff_80000000, 0xffffffff_12345678], [0x00000001_80000000, 0xc0000000_00009abc]];
    const I64: Inputs = [[0x7fffffff_fffffff0, 0x80000000_00000001], [0x7fffffff_ffffffff, 0x80000000_00000000], [0x00000000_00000001, 0xffffffff_ffffff00]];
    const S8: Inputs = [[0x00000000_00000000, 0x00000000_00000000], [0x00010708_7ffff980, 0xf8f7fe03_ff08f801], [0xff8101ff_01818001, 0x80807f10_ff007fc0]];
    const S16: Inputs = [[0x00000000_00000000, 0x00000000_00000000], [0x0001000f_1210fff0, 0x00f1007f_0080fffe], [0x80010001_ffff8000, 0x8000ffff_7fff7ffe]];
    const S32: Inputs = [[0x00000000_00000000, 0x00000000_00000000], [0x00000001_000000e0, 0xffffffe1_0000001f], [0xc0000000_80000000, 0x80000000_00000001]];
    const S64: Inputs = [[0x00000000_00000000, 0x00000000_00000000], [0x00000000_0000003f, 0x00000000_000000c1], [0x00000000_00000003, 0xc0000000_00000000]];
    const N16: Inputs = [[0x00000000_00000000, 0x00000000_00000000], [0x00000000_00000000, 0x00000000_00000000], [0x007f0080_ff80ff7f, 0x00ff0100_7fff8000]];
    const N32: Inputs = [[0x00000000_00000000, 0x00000000_00000000], [0x00000000_00000000, 0x00000000_00000000], [0x00007fff_ffff7fff, 0x00010000_80000000]];
    const N64: Inputs = [[0x00000000_00000000, 0x00000000_00000000], [0x00000000_00000000, 0x00000000_00000000], [0x00000000_80000000, 0xffffffff_7fffffff]];
    const F: Inputs = [[0x3f800000_c0400000, 0x4b800000_00800001], [0x3f800001_40a00000, 0x7f000000_80800000], [0x3f800001_bf000000, 0x40400000_00800001]];
    const C: Inputs = [[0x00000000_00000000, 0x00000000_00000000], [0x00000000_00000000, 0x00000000_00000000], [0x3fc00000_c0200000, 0x4f800000_00000001]];
    const SAME_LENGTH: &[Row] = &[
        ("vhadd.s8 q8,q9,q2", 0xf24200c4, &I8, &[0x4080ffff_00c07f00, 0xff33000f_00000081], 0),
        ("vrhadd.s8 q8,q9,q2", 0xf24201c4, &I8, &[0x408000ff_00c17f00, 0x0033000f_00000081], 0),
        ("vhsub.s8 q8,q9,q2", 0xf24202c4, &I8, &[0x3f008000_01bf0000, 0x5500c400_f0fe0200], 0),
        ("vmax.s8 q8,q9,q2", 0xf24206c4, &I8, &[0x7f807fff_01017f00, 0x55333c0f_10020281], 0),
        ("vmin.s8 q8,q9,q2", 0xf24206d4, &I8, &[0x018080ff_ff807f00, 0xaa33c40f_f0fefe81], 0),
        ("vabd.s8 q8,q9,q2", 0xf24207c4, &I8, &[0x7e00ff00_02810000, 0xab007800_20040400], 0),
        ("vaba.s8 q8,q9,q2", 0xf24207d4, &I8, &[0xfd8000ff_12b35476, 0x2b00f701_1f59ae10], 0),
        ("vcgt.s8 q8,q9,q2", 0xf24203c4, &I8, &[0xff000000_ff000000, 0xff000000_0000ff00], 0),
        ("vcge.s8 q8,q9,q2", 0xf24203d4, &I8, &[0xffff00ff_ff00ffff, 0xffff00ff_0000ffff], 0),
        ("vhadd.s8 d16,d18,d4", 0xf2420084, &I8, &[0x4080ffff_00c07f00], 0),
        ("vrhadd.s8 d16,d18,d4", 0xf2420184, &I8, &[0x408000ff_00c17f00], 0),
        ("vhsub.s8 d16,d18,d4", 0xf2420284, &I8, &[0x3f008000_01bf0000], 0),
        ("vmax.s8 d16,d18,d4", 0xf2420684, &I8, &[0x7f807fff_01017f00], 0),
        ("vmin.s8 d16,d18,d4", 0xf2420694, &I8, &[0x018080ff_ff807f00], 0),
        ("vabd.s8 d16,d18,d4", 0xf2420784, &I8, &[0x7e00ff00_02810000], 0),
        ("vaba.s8 d16,d18,d4", 0xf2420794, &I8, &[0xfd8000ff_12b35476], 0),
        ("vcgt.s8 d16,d18,d4", 0xf2420384, &I8, &[0xff000000_ff000000], 0),
        ("vcge.s8 d16,d18,d4", 0xf2420394, &I8, &[0xffff00ff_ff00ffff], 0),
        ("vpmax.s8 d16,d18,d4", 0xf2420a84, &I8, &[0x017f017f_7fff017f], 0),
        ("vpmin.s8 d16,d18,d4", 0xf2420a94, &I8, &[0x80ffff00_80808000], 0),
        ("vhadd.s16 q8,q9,q2", 0xf25200c4, &I16, &[0x40008000_ffffffff, 0x089afe6f_00ff2001], 0),
        ("vrhadd.s16 q8,q9,q2", 0xf25201c4, &I16, &[0x40008000_0000ffff, 0x089afe70_00ff2002], 0),
        ("vhsub.s16 q8,q9,q2", 0xf25202c4, &I16, &[0x3fff0000_80000000, 0x099ac26e_00001ffe], 0),
        ("vmax.s16 q8,q9,q2", 0xf25206c4, &I16, &[0x7fff8000_7fffffff, 0x12343c01_00ff4000], 0),
        ("vmin.s16 q8,q9,q2", 0xf25206d4, &I16, &[0x00018000_8000ffff, 0xff00c0de_00ff0003], 0),
        ("vabd.s16 q8,q9,q2", 0xf25207c4, &I16, &[0x7ffe0000_ffff0000, 0x13347b23_00003ffd], 0),
        ("vaba.s16 q8,q9,q2", 0xf25207d4, &I16, &[0xfffd8000_0000ffff, 0x2568fa23_80013ffd], 0),
        ("vcgt.s16 q8,q9,q2", 0xf25203c4, &I16, &[0xffff0000_00000000, 0xffff0000_0000ffff], 0),
        ("vcge.s16 q8,q9,q2", 0xf25203d4, &I16, &[0xffffffff_0000ffff, 0xffff0000_ffffffff], 0),
        ("vhadd.s32 q8,q9,q2", 0xf26200c4, &I32, &[0x40000000_80000000, 0xdfffffff_091a789a], 0),
        ("vrhadd.s32 q8,q9,q2", 0xf26201c4, &I32, &[0x40000000_80000000, 0xe0000000_091a789a], 0),
        ("vhsub.s32 q8,q9,q2", 0xf26202c4, &I32, &[0x3fffffff_00000000, 0x1fffffff_0919ddde], 0),
        ("vmax.s32 q8,q9,q2", 0xf26206c4, &I32, &[0x7fffffff_80000000, 0xffffffff_12345678], 0),
        ("vmin.s32 q8,q9,q2", 0xf26206d4, &I32, &[0x00000001_80000000, 0xc0000000_00009abc], 0),
        ("vabd.s32 q8,q9,q2", 0xf26207c4, &I32, &[0x7ffffffe_00000000, 0x3fffffff_1233bbbc], 0),
        ("vaba.s32 q8,q9,q2", 0xf26207d4, &I32, &[0xfffffffd_80000000, 0x40000000_9232bbbc], 0),
        ("vcgt.s32 q8,q9,q2", 0xf26203c4, &I32, &[0xffffffff_00000000, 0xffffffff_ffffffff], 0),
        ("vcge.s32 q8,q9,q2", 0xf26203d4, &I32, &[0xffffffff_ffffffff, 0xffffffff_ffffffff], 0),
        ("vqadd.s8 q8,q9,q2", 0xf24200d4, &I8, &[0x7f80fffe_00817f00, 0xff66001e_00000080], QC),
        ("vqsub.s8 q8,q9,q2", 0xf24202d4, &I8, &[0x7e008000_02800000, 0x7f008800_e0fc0400], QC),
        ("vshl.s8 q8,q2,q9", 0xf24204c4, &S8, &[0xff028000_00c0ff00, 0xffff1f80_ff000080], 0),
        ("vqshl.s8 q8,q2,q9", 0xf24204d4, &S8, &[0xff807f80_7fc0ff00, 0xffff1f7f_ff000080], QC),
        ("vrshl.s8 q8,q2,q9", 0xf24205c4, &S8, &[0xff028000_00c1ff00, 0x00002080_00000080], 0),
        ("vqrshl.s8 q8,q2,q9", 0xf24205d4, &S8, &[0xff807f80_7fc1ff00, 0x0000207f_00000080], QC),
        ("vqadd.s8 d16,d18,d4", 0xf2420094, &I8, &[0x7f80fffe_00817f00], QC),
        ("vqsub.s8 d16,d18,d4", 0xf2420294, &I8, &[0x7e008000_02800000], QC),
        ("vshl.s8 d16,d4,d18", 0xf2420484, &S8, &[0xff028000_00c0ff00], 0),
        ("vqshl.s8 d16,d4,d18", 0xf2420494, &S8, &[0xff807f80_7fc0ff00], QC),
        ("vrshl.s8 d16,d4,d18", 0xf2420584, &S8, &[0xff028000_00c1ff00], 0),
        ("vqrshl.s8 d16,d4,d18", 0xf2420594, &S8, &[0xff807f80_7fc1ff00], QC),
        ("vqadd.s16 q8,q9,q2", 0xf25200d4, &I16, &[0x7fff8000_fffffffe, 0x1134fcdf_01fe4003], QC),
        ("vqsub.s16 q8,q9,q2", 0xf25202d4, &I16, &[0x7ffe0000_80000000, 0x133484dd_00003ffd], QC),
        ("vshl.s16 q8,q2,q9", 0xf25204c4, &S16, &[0x00028000_0000ffff, 0xffff0000_00001fff], 0),
        ("vqshl.s16 q8,q2,q9", 0xf25204d4, &S16, &[0x80007fff_8000ffff, 0xffff8000_00001fff], QC),
        ("vrshl.s16 q8,q2,q9", 0xf25205c4, &S16, &[0x00028000_00000000, 0xffff0000_00002000], 0),
        ("vqrshl.s16 q8,q2,q9", 0xf25205d4, &S16, &[0x80007fff_80000000, 0xffff8000_00002000], QC),
        ("vqadd.s32 q8,q9,q2", 0xf26200d4, &I32, &[0x7fffffff_80000000, 0xbfffffff_1234f134], QC),
        ("vqsub.s32 q8,q9,q2", 0xf26202d4, &I32, &[0x7ffffffe_00000000, 0x3fffffff_1233bbbc], 0),
        ("vshl.s32 q8,q2,q9", 0xf26204c4, &S32, &[0x80000000_ffffffff, 0xffffffff_80000000], 0),
        ("vqshl.s32 q8,q2,q9", 0xf26204d4, &S32, &[0x80000000_ffffffff, 0xffffffff_7fffffff], QC),
        ("vrshl.s32 q8,q2,q9", 0xf26205c4, &S32, &[0x80000000_00000000, 0xffffffff_80000000], 0),
        ("vqrshl.s32 q8,q2,q9", 0xf26205d4, &S32, &[0x80000000_00000000, 0xffffffff_7fffffff], QC),
        ("vqadd.s64 q8,q9,q2", 0xf27200d4, &I64, &[0x7fffffff_ffffffff, 0x80000000_00000000], QC),
        ("vqsub.s64 q8,q9,q2", 0xf27202d4, &I64, &[0x7fffffff_fffffffe, 0x80000000_00000100], 0),
        ("vshl.s64 q8,q2,q9", 0xf27204c4, &S64, &[0x80000000_00000000, 0xffffffff_ffffffff], 0),
        ("vqshl.s64 q8,q2,q9", 0xf27204d4, &S64, &[0x7fffffff_ffffffff, 0xffffffff_ffffffff], QC),
        ("vrshl.s64 q8,q2,q9", 0xf27205c4, &S64, &[0x80000000_00000000, 0x00000000_00000000], 0),
        ("vqrshl.s64 q8,q2,q9", 0xf27205d4, &S64, &[0x7fffffff_ffffffff, 0x00000000_00000000], QC),
        ("vhadd.u8 q8,q9,q2", 0xf34200c4, &I8, &[0x40807fff_80407f00, 0x7f33800f_80808081], 0),
        ("vrhadd.u8 q8,q9,q2", 0xf34201c4, &I8, &[0x408080ff_80417f00, 0x8033800f_80808081], 0),
        ("vhsub.u8 q8,q9,q2", 0xf34202c4, &I8, &[0x3f000000_813f0000, 0xd5004400_707e8200], 0),
        ("vmax.u8 q8,q9,q2", 0xf34206c4, &I8, &[0x7f8080ff_ff807f00, 0xaa33c40f_f0fefe81], 0),
        ("vmin.u8 q8,q9,q2", 0xf34206d4, &I8, &[0x01807fff_01017f00, 0x55333c0f_10020281], 0),
        ("vabd.u8 q8,q9,q2", 0xf34207c4, &I8, &[0x7e000100_fe7f0000, 0x55008800_e0fcfc00], 0),
        ("vaba.u8 q8,q9,q2", 0xf34207d4, &I8, &[0xfd8002ff_0eb15476, 0xd5000701_df51a610], 0),
        ("vcgt.u8 q8,q9,q2", 0xf34203c4, &I8, &[0xff00ff00_00ff0000, 0x0000ff00_ffff0000], 0),
        ("vcge.u8 q8,q9,q2", 0xf34203d4, &I8, &[0xffffffff_00ffffff, 0x00ffffff_ffff00ff], 0),
        ("vhadd.u16 q8,q9,q2", 0xf35200c4, &I16, &[0x40008000_7fffffff, 0x889a7e6f_00ff2001], 0),
        ("vrhadd.u16 q8,q9,q2", 0xf35201c4, &I16, &[0x40008000_8000ffff, 0x889a7e70_00ff2002], 0),
        ("vhsub.u16 q8,q9,q2", 0xf35202c4, &I16, &[0x3fff0000_00000000, 0x899a426e_00001ffe], 0),
        ("vmax.u16 q8,q9,q2", 0xf35206c4, &I16, &[0x7fff8000_8000ffff, 0xff00c0de_00ff4000], 0),
        ("vmin.u16 q8,q9,q2", 0xf35206d4, &I16, &[0x00018000_7fffffff, 0x12343c01_00ff0003], 0),
        ("vabd.u16 q8,q9,q2", 0xf35207c4, &I16, &[0x7ffe0000_00010000, 0xeccc84dd_00003ffd], 0),
        ("vaba.u16 q8,q9,q2", 0xf35207d4, &I16, &[0xfffd8000_0002ffff, 0xff0003dd_80013ffd], 0),
        ("vcgt.u16 q8,q9,q2", 0xf35203c4, &I16, &[0xffff0000_ffff0000, 0x0000ffff_0000ffff], 0),
        ("vcge.u16 q8,q9,q2", 0xf35203d4, &I16, &[0xffffffff_ffffffff, 0x0000ffff_ffffffff], 0),
        ("vhadd.u32 q8,q9,q2", 0xf36200c4, &I32, &[0x40000000_80000000, 0xdfffffff_091a789a], 0),
        ("vrhadd.u32 q8,q9,q2", 0xf36201c4, &I32, &[0x40000000_80000000, 0xe0000000_091a789a], 0),
        ("vhsub.u32 q8,q9,q2", 0xf36202c4, &I32, &[0x3fffffff_00000000, 0x1fffffff_0919ddde], 0),
        ("vmax.u32 q8,q9,q2", 0xf36206c4, &I32, &[0x7fffffff_80000000, 0xffffffff_12345678], 0),
        ("vmin.u32 q8,q9,q2", 0xf36206d4, &I32, &[0x00000001_80000000, 0xc0000000_00009abc], 0),
        ("vabd.u32 q8,q9,q2", 0xf36207c4, &I32, &[0x7ffffffe_00000000, 0x3fffffff_1233bbbc], 0),
        ("vaba.u32 q8,q9,q2", 0xf36207d4, &I32, &[0xfffffffd_80000000, 0x40000000_9232bbbc], 0),
        ("vcgt.u32 q8,q9,q2", 0xf36203c4, &I32, &[0xffffffff_00000000, 0xffffffff_ffffffff], 0),
        ("vcge.u32 q8,q9,q2", 0xf36203d4, &I32, &[0xffffffff_ffffffff, 0xffffffff_ffffffff], 0),
        ("vqadd.u8 q8,q9,q2", 0xf34200d4, &I8, &[0x80ffffff_ff81fe00, 0xff66ff1e_ffffffff], QC),
        ("vqsub.u8 q8,q9,q2", 0xf34202d4, &I8, &[0x7e000100_007f0000, 0x00008800_e0fc0000], QC),
        ("vshl.u8 q8,q2,q9", 0xf34204c4, &S8, &[0xff028000_00400100, 0x00001f80_7f000080], 0),
        ("vqshl.u8 q8,q2,q9", 0xf34204d4, &S8, &[0xffff80ff_ff400100, 0x00001f80_7f0000ff], QC),
        ("vrshl.u8 q8,q2,q9", 0xf34205c4, &S8, &[0xff028000_00410100, 0x01002080_80000080], 0),
        ("vqrshl.u8 q8,q2,q9", 0xf34205d4, &S8, &[0xffff80ff_ff410100, 0x01002080_800000ff], QC),
        ("vqadd.u16 q8,q9,q2", 0xf35200d4, &I16, &[0x8000ffff_ffffffff, 0xfffffcdf_01fe4003], QC),
        ("vqsub.u16 q8,q9,q2", 0xf35202d4, &I16, &[0x7ffe0000_00010000, 0x000084dd_00003ffd], QC),
        ("vshl.u16 q8,q2,q9", 0xf35204c4, &S16, &[0x00028000_00000000, 0x00010000_00001fff], 0),
        ("vqshl.u16 q8,q2,q9", 0xf35204d4, &S16, &[0xffff8000_ffff0000, 0x0001ffff_00001fff], QC),
        ("vrshl.u16 q8,q2,q9", 0xf35205c4, &S16, &[0x00028000_00000001, 0x00010000_00002000], 0),
        ("vqrshl.u16 q8,q2,q9", 0xf35205d4, &S16, &[0xffff8000_ffff0001, 0x0001ffff_00002000], QC),
        ("vqadd.u32 q8,q9,q2", 0xf36200d4, &I32, &[0x80000000_ffffffff, 0xffffffff_1234f134], QC),
        ("vqsub.u32 q8,q9,q2", 0xf36202d4, &I32, &[0x7ffffffe_00000000, 0x3fffffff_1233bbbc], 0),
        ("vshl.u32 q8,q2,q9", 0xf36204c4, &S32, &[0x80000000_00000000, 0x00000001_80000000], 0),
        ("vqshl.u32 q8,q2,q9", 0xf36204d4, &S32, &[0xffffffff_00000000, 0x00000001_80000000], QC),
        ("vrshl.u32 q8,q2,q9", 0xf36205c4, &S32, &[0x80000000_00000001, 0x00000001_80000000], 0),
        ("vqrshl.u32 q8,q2,q9", 0xf36205d4, &S32, &[0xffffffff_00000001, 0x00000001_80000000], QC),
        ("vqadd.u64 q8,q9,q2", 0xf37200d4, &I64, &[0x80000000_00000000, 0xffffffff_ffffffff], QC),
        ("vqsub.u64 q8,q9,q2", 0xf37202d4, &I64, &[0x7fffffff_fffffffe, 0x00000000_00000000], QC),
        ("vshl.u64 q8,q2,q9", 0xf37204c4, &S64, &[0x80000000_00000000, 0x00000000_00000001], 0),
        ("vqshl.u64 q8,q2,q9", 0xf37204d4, &S64, &[0xffffffff_ffffffff, 0x00000000_00000001], QC),
        ("vrshl.u64 q8,q2,q9", 0xf37205c4, &S64, &[0x80000000_00000000, 0x00000000_00000002], 0),
        ("vqrshl.u64 q8,q2,q9", 0xf37205d4, &S64, &[0xffffffff_ffffffff, 0x00000000_00000002], QC),
        ("vtst.8 q8,q9,q2", 0xf24208d4, &I8, &[0xffff00ff_ff00ff00, 0x00ffffff_ffffffff], 0),
        ("vceq.i8 q8,q9,q2", 0xf34208d4, &I8, &[0x00ff00ff_0000ffff, 0x00ff00ff_000000ff], 0),
        ("vmla.i8 q8,q9,q2", 0xf24209c4, &I8, &[0xfe808100_0fb25576, 0xf2296fe2_ff51a611], 0),
        ("vmls.i8 q8,q9,q2", 0xf34209c4, &I8, &[0x008081fe_11b25376, 0x0ed78f20_ff59ae0f], 0),
        ("vmul.i8 q8,q9,q2", 0xf24209d4, &I8, &[0x7f008001_ff800100, 0x7229f0e1_00fcfc01], 0),
        ("vtst.8 d16,d18,d4", 0xf2420894, &I8, &[0xffff00ff_ff00ff00], 0),
        ("vceq.i8 d16,d18,d4", 0xf3420894, &I8, &[0x00ff00ff_0000ffff], 0),
        ("vmla.i8 d16,d18,d4", 0xf2420984, &I8, &[0xfe808100_0fb25576], 0),
        ("vmls.i8 d16,d18,d4", 0xf3420984, &I8, &[0x008081fe_11b25376], 0),
        ("vmul.i8 d16,d18,d4", 0xf2420994, &I8, &[0x7f008001_ff800100], 0),
        ("vpadd.i8 d16,d18,d4", 0xf2420b94, &I8, &[0x817e007f_ff7f817f], 0),
        ("vtst.16 q8,q9,q2", 0xf25208d4, &I16, &[0xffffffff_0000ffff, 0xffff0000_ffff0000], 0),
        ("vceq.i16 q8,q9,q2", 0xf35208d4, &I16, &[0x0000ffff_0000ffff, 0x00000000_ffff0000], 0),
        ("vmla.i16 q8,q9,q2", 0xf25209c4, &I16, &[0xfffe8000_80010000, 0xde3447de_7e02c000], 0),
        ("vmls.i16 q8,q9,q2", 0xf35209c4, &I16, &[0x00008000_8001fffe, 0x4634b622_82004000], 0),
        ("vmul.i16 q8,q9,q2", 0xf25209d4, &I16, &[0x7fff0000_80000001, 0xcc00c8de_fe01c000], 0),
        ("vceq.i16 d16,d18,d4", 0xf3520894, &I16, &[0x0000ffff_0000ffff], 0),
        ("vmla.i16 d16,d18,d4", 0xf2520984, &I16, &[0xfffe8000_80010000], 0),
        ("vmls.i16 d16,d18,d4", 0xf3520984, &I16, &[0x00008000_8001fffe], 0),
        ("vmul.i16 d16,d18,d4", 0xf2520994, &I16, &[0x7fff0000_80000001], 0),
        ("vpadd.i16 d16,d18,d4", 0xf2520b94, &I16, &[0x80017ffe_ffff7fff], 0),
        ("vtst.32 q8,q9,q2", 0xf26208d4, &I32, &[0xffffffff_ffffffff, 0xffffffff_ffffffff], 0),
        ("vceq.i32 q8,q9,q2", 0xf36208d4, &I32, &[0x00000000_ffffffff, 0x00000000_00000000], 0),
        ("vmla.i32 q8,q9,q2", 0xf26209c4, &I32, &[0xfffffffe_80000000, 0x40000001_5a72b020], 0),
        ("vmls.i32 q8,q9,q2", 0xf36209c4, &I32, &[0x00000000_80000000, 0xc0000001_a58b4fe0], 0),
        ("vmul.i32 q8,q9,q2", 0xf26209d4, &I32, &[0x7fffffff_00000000, 0x40000000_da73b020], 0),
        ("vadd.i8 q8,q9,q2", 0xf24208c4, &I8, &[0x8000fffe_0081fe00, 0xff66001e_00000002], 0),
        ("vsub.i8 q8,q9,q2", 0xf34208c4, &I8, &[0x7e000100_027f0000, 0xab008800_e0fc0400], 0),
        ("vadd.i8 d16,d18,d4", 0xf2420884, &I8, &[0x8000fffe_0081fe00], 0),
        ("vsub.i8 d16,d18,d4", 0xf3420884, &I8, &[0x7e000100_027f0000], 0),
        ("vadd.i16 q8,q9,q2", 0xf25208c4, &I16, &[0x80000000_fffffffe, 0x1134fcdf_01fe4003], 0),
        ("vsub.i16 q8,q9,q2", 0xf35208c4, &I16, &[0x7ffe0000_00010000, 0x133484dd_00003ffd], 0),
        ("vadd.i16 d16,d18,d4", 0xf2520884, &I16, &[0x80000000_fffffffe], 0),
        ("vsub.i16 d16,d18,d4", 0xf3520884, &I16, &[0x7ffe0000_00010000], 0),
        ("vadd.i32 q8,q9,q2", 0xf26208c4, &I32, &[0x80000000_00000000, 0xbfffffff_1234f134], 0),
        ("vsub.i32 q8,q9,q2", 0xf36208c4, &I32, &[0x7ffffffe_00000000, 0x3fffffff_1233bbbc], 0),
        ("vadd.i64 q8,q9,q2", 0xf27208c4, &I64, &[0x80000000_00000000, 0x7fffffff_ffffff00], 0),
        ("vsub.i64 q8,q9,q2", 0xf37208c4, &I64, &[0x7fffffff_fffffffe, 0x80000000_00000100], 0),
        ("vqdmulh.s16 q8,q9,q2", 0xf2520bc4, &I16, &[0x00007fff_80010000, 0xffdbe267_00010001], QC),
        ("vqrdmulh.s16 q8,q9,q2", 0xf3520bc4, &I16, &[0x00017fff_80010000, 0xffdce268_00020002], QC),
        ("vqdmulh.s16 d16,d18,d4", 0xf2520b84, &I16, &[0x00007fff_80010000], QC),
        ("vqrdmulh.s16 d16,d18,d4", 0xf3520b84, &I16, &[0x00017fff_80010000], QC),
        ("vqdmulh.s32 q8,q9,q2", 0xf2620bc4, &I32, &[0x00000000_7fffffff, 0x00000000_00001601], QC),
        ("vqrdmulh.s32 q8,q9,q2", 0xf3620bc4, &I32, &[0x00000001_7fffffff, 0x00000001_00001602], QC),
        ("vmul.p8 q8,q9,q2", 0xf34209d4, &I8, &[0x7f008055_ff805500, 0x2205f055_00fcfc01], 0),
        ("vand q8,q9,q2", 0xf24201d4, &I8, &[0x018000ff_01007f00, 0x0033040f_10020281], 0),
        ("vbic q8,q9,q2", 0xf25201d4, &I8, &[0x7e008000_00800000, 0x5500c000_e0fc0000], 0),
        ("vorr q8,q9,q2", 0xf26201d4, &I8, &[0x7f80ffff_ff817f00, 0xff33fc0f_f0fefe81], 0),
        ("vorn q8,q9,q2", 0xf27201d4, &I8, &[0xffff80ff_01feffff, 0x55ffc7ff_ffff03ff], 0),
        ("veor q8,q9,q2", 0xf34201d4, &I8, &[0x7e00ff00_fe810000, 0xff00f800_e0fcfc00], 0),
        ("vbsl q8,q9,q2", 0xf35201d4, &I8, &[0x7f807eff_ef017f00, 0x2a33440f_f0565681], 0),
        ("vbit q8,q9,q2", 0xf36201d4, &I8, &[0x7f8000ff_01327f76, 0x0033470f_ff570291], 0),
        ("vbif q8,q9,q2", 0xf37201d4, &I8, &[0x7f8081ff_10805400, 0xd500fc01_f0fcaa00], 0),
        ("vand d16,d18,d4", 0xf2420194, &I8, &[0x018000ff_01007f00], 0),
        ("vbic d16,d18,d4", 0xf2520194, &I8, &[0x7e008000_00800000], 0),
        ("vorr d16,d18,d4", 0xf2620194, &I8, &[0x7f80ffff_ff817f00], 0),
        ("vorn d16,d18,d4", 0xf2720194, &I8, &[0xffff80ff_01feffff], 0),
        ("veor d16,d18,d4", 0xf3420194, &I8, &[0x7e00ff00_fe810000], 0),
        ("vbsl d16,d18,d4", 0xf3520194, &I8, &[0x7f807eff_ef017f00], 0),
        ("vbit d16,d18,d4", 0xf3620194, &I8, &[0x7f8000ff_01327f76], 0),
        ("vbif d16,d18,d4", 0xf3720194, &I8, &[0x7f8081ff_10805400], 0),
    ];
    const SAME_LENGTH_FLOAT: &[Row] = &[
        ("vfma.f32 q8,q9,q2", 0xf2420cd4, &F, &[0x40000001_c0b00000, 0x7f800000_00800001], 0x14),
        ("vfms.f32 q8,q9,q2", 0xf2620cd4, &F, &[0xb4800000_bf000000, 0xff800000_00800001], 0x14),
        ("vadd.f32 q8,q9,q2", 0xf2420dc4, &F, &[0x40000001_40900000, 0x7f000000_00000000], 0x18),
        ("vsub.f32 q8,q9,q2", 0xf2620dc4, &F, &[0x00000000_40b00000, 0x7f000000_81000000], 0x10),
        ("vabd.f32 q8,q9,q2", 0xf3620dc4, &F, &[0x00000000_40b00000, 0x7f000000_01000000], 0x10),
        ("vmul.f32 q8,q9,q2", 0xf3420dd4, &F, &[0x3f800002_c0200000, 0x7f800000_80000000], 0x1c),
        ("vceq.f32 q8,q9,q2", 0xf2420ec4, &F, &[0xffffffff_00000000, 0x00000000_00000000], 0),
        ("vcge.f32 q8,q9,q2", 0xf3420ec4, &F, &[0xffffffff_ffffffff, 0xffffffff_00000000], 0),
        ("vcgt.f32 q8,q9,q2", 0xf3620ec4, &F, &[0x00000000_ffffffff, 0xffffffff_00000000], 0),
        ("vacge.f32 q8,q9,q2", 0xf3420ed4, &F, &[0xffffffff_ffffffff, 0xffffffff_00000000], 0),
        ("vacgt.f32 q8,q9,q2", 0xf3620ed4, &F, &[0x00000000_ffffffff, 0xffffffff_00000000], 0),
        ("vmax.f32 q8,q9,q2", 0xf2420fc4, &F, &[0x3f800001_40a00000, 0x7f000000_00800001], 0),
        ("vmin.f32 q8,q9,q2", 0xf2620fc4, &F, &[0x3f800001_bf000000, 0x40400000_80800000], 0),
        ("vmla.f32 q8,q9,q2", 0xf2420dd4, &F, &[0x40000001_c0b00000, 0x7f800000_00800001], 0x1c),
        ("vmls.f32 q8,q9,q2", 0xf2620dd4, &F, &[0xb4800000_bf000000, 0xff800000_00800001], 0x1c),
        ("vrecps.f32 q8,q9,q2", 0xf2420fd4, &F, &[0x3f7ffffc_40900000, 0xff800000_40000000], 0x1c),
        ("vrsqrts.f32 q8,q9,q2", 0xf2620fd4, &F, &[0x3f7ffffe_40300000, 0xff800000_3fc00000], 0x1c),
        ("vfma.f32 d16,d18,d4", 0xf2420c94, &F, &[0x40000001_c0b00000], 0x10),
        ("vfms.f32 d16,d18,d4", 0xf2620c94, &F, &[0xb4800000_bf000000], 0x10),
        ("vadd.f32 d16,d18,d4", 0xf2420d84, &F, &[0x40000001_40900000], 0),
        ("vsub.f32 d16,d18,d4", 0xf2620d84, &F, &[0x00000000_40b00000], 0),
        ("vabd.f32 d16,d18,d4", 0xf3620d84, &F, &[0x00000000_40b00000], 0),
        ("vmul.f32 d16,d18,d4", 0xf3420d94, &F, &[0x3f800002_c0200000], 0x10),
        ("vceq.f32 d16,d18,d4", 0xf2420e84, &F, &[0xffffffff_00000000], 0),
        ("vcge.f32 d16,d18,d4", 0xf3420e84, &F, &[0xffffffff_ffffffff], 0),
        ("vcgt.f32 d16,d18,d4", 0xf3620e84, &F, &[0x00000000_ffffffff], 0),
        ("vacge.f32 d16,d18,d4", 0xf3420e94, &F, &[0xffffffff_ffffffff], 0),
        ("vacgt.f32 d16,d18,d4", 0xf3620e94, &F, &[0x00000000_ffffffff], 0),
        ("vmax.f32 d16,d18,d4", 0xf2420f84, &F, &[0x3f800001_40a00000], 0),
        ("vmin.f32 d16,d18,d4", 0xf2620f84, &F, &[0x3f800001_bf000000], 0),
        ("vmla.f32 d16,d18,d4", 0xf2420d94, &F, &[0x40000001_c0b00000], 0x10),
        ("vmls.f32 d16,d18,d4", 0xf2620d94, &F, &[0xb4800000_bf000000], 0x10),
        ("vrecps.f32 d16,d18,d4", 0xf2420f94, &F, &[0x3f7ffffc_40900000], 0x10),
        ("vrsqrts.f32 d16,d18,d4", 0xf2620f94, &F, &[0x3f7ffffe_40300000], 0x10),
        ("vpadd.f32 d16,d18,d4", 0xf3420d84, &F, &[0x3f000002_40c00000], 0x10),
        ("vpmax.f32 d16,d18,d4", 0xf3420f84, &F, &[0x3f800001_40a00000], 0),
        ("vpmin.f32 d16,d18,d4", 0xf3620f84, &F, &[0xbf000000_3f800001], 0),
    ];
    const DIFFERENT_LENGTH: &[Row] = &[
        ("vaddl.s8 q8,d18,d4", 0xf2c20084, &I8, &[0x0000ff81_00fe0000, 0x0080ff00_fffffffe], 0),
        ("vsubl.s8 q8,d18,d4", 0xf2c20284, &I8, &[0x0002ff7f_00000000, 0x007e0000_ff010000], 0),
        ("vabal.s8 q8,d18,d4", 0xf2c20584, &I8, &[0x7f820280_10325476, 0x807e7f01_0054aa10], 0),
        ("vabdl.s8 q8,d18,d4", 0xf2c20784, &I8, &[0x00020081_00000000, 0x007e0000_00ff0000], 0),
        ("vmlal.s8 q8,d18,d4", 0xf2c20884, &I8, &[0x7f7f017f_4f335476, 0x807fbf01_bfd5aa11], 0),
        ("vmlsl.s8 q8,d18,d4", 0xf2c20a84, &I8, &[0x7f81027f_d1315476, 0x7f813f01_3ed5aa0f], 0),
        ("vmull.s8 q8,d18,d4", 0xf2c20c84, &I8, &[0xffffff80_3f010000, 0x007f4000_c0800001], 0),
        ("vaddw.s8 q8,q9,d4", 0xf2c20184, &I8, &[0x7f7f8100_01ff7f00, 0x5534c38f_f17d0280], 0),
        ("vsubw.s8 q8,q9,d4", 0xf2c20384, &I8, &[0x7f8180fe_01017f00, 0x5532c48f_f07f0282], 0),
        ("vaddl.u8 q8,d18,d4", 0xf3c20084, &I8, &[0x01000081_00fe0000, 0x00800100_00ff01fe], 0),
        ("vsubl.u8 q8,d18,d4", 0xf3c20284, &I8, &[0xff02007f_00000000, 0x007e0000_00010000], 0),
        ("vabal.u8 q8,d18,d4", 0xf3c20584, &I8, &[0x807e027e_10325476, 0x807e7f01_ff56aa10], 0),
        ("vabdl.u8 q8,d18,d4", 0xf3c20784, &I8, &[0x00fe007f_00000000, 0x007e0000_00010000], 0),
        ("vmlal.u8 q8,d18,d4", 0xf3c20884, &I8, &[0x807f027f_4f335476, 0x807fbf01_3ed5a811], 0),
        ("vmlsl.u8 q8,d18,d4", 0xf3c20a84, &I8, &[0x7e81017f_d1315476, 0x7f813f01_bfd5ac0f], 0),
        ("vmull.u8 q8,d18,d4", 0xf3c20c84, &I8, &[0x00ff0080_3f010000, 0x007f4000_3f80fe01], 0),
        ("vaddw.u8 q8,q9,d4", 0xf3c20184, &I8, &[0x807f8100_01ff7f00, 0x5534c48f_f17d0380], 0),
        ("vsubw.u8 q8,q9,d4", 0xf3c20384, &I8, &[0x7e8180fe_01017f00, 0x5532c38f_f07f0182], 0),
        ("vaddhn.i16 d16,q9,q2", 0xf2c20484, &I16, &[0x11fc0140_8000ffff], 0),
        ("vraddhn.i16 d16,q9,q2", 0xf3c20484, &I16, &[0x11fd0240_80000000], 0),
        ("vsubhn.i16 d16,q9,q2", 0xf2c20684, &I16, &[0x1384003f_7f000000], 0),
        ("vrsubhn.i16 d16,q9,q2", 0xf3c20684, &I16, &[0x13850040_80000000], 0),
        ("vaddl.s16 q8,d18,d4", 0xf2d20084, &I16, &[0xffffffff_fffffffe, 0x00008000_ffff0000], 0),
        ("vsubl.s16 q8,d18,d4", 0xf2d20284, &I16, &[0xffff0001_00000000, 0x00007ffe_00000000], 0),
        ("vabal.s16 q8,d18,d4", 0xf2d20584, &I16, &[0x80007fff_0001ffff, 0x1234fefe_80010000], 0),
        ("vabdl.s16 q8,d18,d4", 0xf2d20784, &I16, &[0x0000ffff_00000000, 0x00007ffe_00000000], 0),
        ("vmlal.s16 q8,d18,d4", 0xf2d20884, &I16, &[0x40000000_00020000, 0x1234feff_c0010000], 0),
        ("vmlsl.s16 q8,d18,d4", 0xf2d20a84, &I16, &[0xbfff0000_0001fffe, 0x1233ff01_40010000], 0),
        ("vmull.s16 q8,d18,d4", 0xf2d20c84, &I16, &[0xc0008000_00000001, 0x00007fff_40000000], 0),
        ("vaddw.s16 q8,q9,d4", 0xf2d20184, &I16, &[0x7fffffff_8000fffe, 0x1234c0df_00fec000], 0),
        ("vsubw.s16 q8,q9,d4", 0xf2d20384, &I16, &[0x7fff0001_80010000, 0x1234c0dd_00ffc000], 0),
        ("vaddl.u16 q8,d18,d4", 0xf3d20084, &I16, &[0x0000ffff_0001fffe, 0x00008000_00010000], 0),
        ("vsubl.u16 q8,d18,d4", 0xf3d20284, &I16, &[0x00000001_00000000, 0x00007ffe_00000000], 0),
        ("vabal.u16 q8,d18,d4", 0xf3d20584, &I16, &[0x7fff8001_0001ffff, 0x1234fefe_80010000], 0),
        ("vabdl.u16 q8,d18,d4", 0xf3d20784, &I16, &[0x00000001_00000000, 0x00007ffe_00000000], 0),
        ("vmlal.u16 q8,d18,d4", 0xf3d20884, &I16, &[0xbfff0000_00000000, 0x1234feff_c0010000], 0),
        ("vmlsl.u16 q8,d18,d4", 0xf3d20a84, &I16, &[0x40000000_0003fffe, 0x1233ff01_40010000], 0),
        ("vmull.u16 q8,d18,d4", 0xf3d20c84, &I16, &[0x3fff8000_fffe0001, 0x00007fff_40000000], 0),
        ("vaddw.u16 q8,q9,d4", 0xf3d20184, &I16, &[0x7fffffff_8001fffe, 0x1234c0df_00ffc000], 0),
        ("vsubw.u16 q8,q9,d4", 0xf3d20384, &I16, &[0x7fff0001_80000000, 0x1234c0dd_00fec000], 0),
        ("vaddhn.i32 d16,q9,q2", 0xf2d20484, &I32, &[0xbfff1234_80000000], 0),
        ("vraddhn.i32 d16,q9,q2", 0xf3d20484, &I32, &[0xc0001235_80000000], 0),
        ("vsubhn.i32 d16,q9,q2", 0xf2d20684, &I32, &[0x3fff1233_7fff0000], 0),
        ("vrsubhn.i32 d16,q9,q2", 0xf3d20684, &I32, &[0x40001234_80000000], 0),
        ("vqdmlal.s16 q8,d18,d4", 0xf2d20984, &I16, &[0x00008000_00020001, 0x12357efe_0000ffff], QC),
        ("vqdmlsl.s16 q8,d18,d4", 0xf2d20b84, &I16, &[0x7fffffff_0001fffd, 0x12337f02_80000000], QC),
        ("vqdmull.s16 q8,d18,d4", 0xf2d20d84, &I16, &[0x80010000_00000002, 0x0000fffe_7fffffff], QC),
        ("vaddl.s32 q8,d18,d4", 0xf2e20084, &I32, &[0xffffffff_00000000, 0x00000000_80000000], 0),
        ("vsubl.s32 q8,d18,d4", 0xf2e20284, &I32, &[0x00000000_00000000, 0x00000000_7ffffffe], 0),
        ("vabal.s32 q8,d18,d4", 0xf2e20584, &I32, &[0x7fffffff_80000000, 0x00000001_fffefffe], 0),
        ("vabdl.s32 q8,d18,d4", 0xf2e20784, &I32, &[0x00000000_00000000, 0x00000000_7ffffffe], 0),
        ("vmlal.s32 q8,d18,d4", 0xf2e20884, &I32, &[0xbfffffff_80000000, 0x00000001_fffeffff], 0),
        ("vmlsl.s32 q8,d18,d4", 0xf2e20a84, &I32, &[0x3fffffff_80000000, 0x00000000_ffff0001], 0),
        ("vmull.s32 q8,d18,d4", 0xf2e20c84, &I32, &[0x40000000_00000000, 0x00000000_7fffffff], 0),
        ("vaddw.s32 q8,q9,d4", 0xf2e20184, &I32, &[0x7fffffff_00000000, 0xffffffff_12345679], 0),
        ("vsubw.s32 q8,q9,d4", 0xf2e20384, &I32, &[0x80000000_00000000, 0xffffffff_12345677], 0),
        ("vaddl.u32 q8,d18,d4", 0xf3e20084, &I32, &[0x00000001_00000000, 0x00000000_80000000], 0),
        ("vsubl.u32 q8,d18,d4", 0xf3e20284, &I32, &[0x00000000_00000000, 0x00000000_7ffffffe], 0),
        ("vabal.u32 q8,d18,d4", 0xf3e20584, &I32, &[0x7fffffff_80000000, 0x00000001_fffefffe], 0),
        ("vabdl.u32 q8,d18,d4", 0xf3e20784, &I32, &[0x00000000_00000000, 0x00000000_7ffffffe], 0),
        ("vmlal.u32 q8,d18,d4", 0xf3e20884, &I32, &[0xbfffffff_80000000, 0x00000001_fffeffff], 0),
        ("vmlsl.u32 q8,d18,d4", 0xf3e20a84, &I32, &[0x3fffffff_80000000, 0x00000000_ffff0001], 0),
        ("vmull.u32 q8,d18,d4", 0xf3e20c84, &I32, &[0x40000000_00000000, 0x00000000_7fffffff], 0),
        ("vaddw.u32 q8,q9,d4", 0xf3e20184, &I32, &[0x80000000_00000000, 0xffffffff_12345679], 0),
        ("vsubw.u32 q8,q9,d4", 0xf3e20384, &I32, &[0x7fffffff_00000000, 0xffffffff_12345677], 0),
        ("vaddhn.i64 d16,q9,q2", 0xf2e20484, &I64, &[0x7fffffff_80000000], 0),
        ("vraddhn.i64 d16,q9,q2", 0xf3e20484, &I64, &[0x80000000_80000000], 0),
        ("vsubhn.i64 d16,q9,q2", 0xf2e20684, &I64, &[0x80000000_7fffffff], 0),
        ("vrsubhn.i64 d16,q9,q2", 0xf3e20684, &I64, &[0x80000000_80000000], 0),
        ("vqdmlal.s32 q8,d18,d4", 0xf2e20984, &I32, &[0x7fffffff_ffffffff, 0x00000002_7ffefffe], QC),
        ("vqdmlsl.s32 q8,d18,d4", 0xf2e20b84, &I32, &[0xffffffff_80000001, 0x00000000_7fff0002], QC),
        ("vqdmull.s32 q8,d18,d4", 0xf2e20d84, &I32, &[0x7fffffff_ffffffff, 0x00000000_fffffffe], QC),
        ("vmull.p8 q8,d18,d4", 0xf2c20e84, &I8, &[0x00ff0080_15550000, 0x007f4000_3f805555], 0),
    ];
    const BY_SCALAR: &[Row] = &[
        ("vmla.i16 q8,q9,d4[1]", 0xf3d200cc, &I16, &[0x80000000_80018000, 0x0000be22_ff02c000], 0),
        ("vmls.i16 q8,q9,d4[1]", 0xf3d204cc, &I16, &[0x7ffe0000_80017ffe, 0x24683fde_01004000], 0),
        ("vmul.i16 q8,q9,d4[1]", 0xf3d208cc, &I16, &[0x00018000_80008001, 0xedcc3f22_7f01c000], 0),
        ("vqdmulh.s16 q8,q9,d4[1]", 0xf3d20ccc, &I16, &[0x7ffe8001_8001ffff, 0x1233c0de_00fe3fff], 0),
        ("vqrdmulh.s16 q8,q9,d4[1]", 0xf3d20dcc, &I16, &[0x7ffe8001_8001ffff, 0x1234c0de_00ff4000], 0),
        ("vmla.i16 d16,d18,d4[1]", 0xf2d200cc, &I16, &[0x80000000_80018000], 0),
        ("vmls.i16 d16,d18,d4[1]", 0xf2d204cc, &I16, &[0x7ffe0000_80017ffe], 0),
        ("vmul.i16 d16,d18,d4[1]", 0xf2d208cc, &I16, &[0x00018000_80008001], 0),
        ("vqdmulh.s16 d16,d18,d4[1]", 0xf2d20ccc, &I16, &[0x7ffe8001_8001ffff], 0),
        ("vqrdmulh.s16 d16,d18,d4[1]", 0xf2d20dcc, &I16, &[0x7ffe8001_8001ffff], 0),
        ("vmlal.s16 q8,d18,d4[1]", 0xf2d202cc, &I16, &[0x40000000_00018000, 0x52337f01_40018000], 0),
        ("vmlsl.s16 q8,d18,d4[1]", 0xf2d206cc, &I16, &[0xbfff0000_00027ffe, 0xd2357eff_c0008000], 0),
        ("vmull.s16 q8,d18,d4[1]", 0xf2d20acc, &I16, &[0xc0008000_ffff8001, 0x3fff0001_c0008000], 0),
        ("vmlal.u16 q8,d18,d4[1]", 0xf3d202cc, &I16, &[0xbfff0000_80008000, 0x52337f01_c0008000], 0),
        ("vmlsl.u16 q8,d18,d4[1]", 0xf3d206cc, &I16, &[0x40000000_80037ffe, 0xd2357eff_40018000], 0),
        ("vmull.u16 q8,d18,d4[1]", 0xf3d20acc, &I16, &[0x3fff8000_7ffe8001, 0x3fff0001_3fff8000], 0),
        ("vqdmlal.s16 q8,d18,d4[1]", 0xf2d203cc, &I16, &[0x00008000_00010001, 0x7fffffff_80000000], QC),
        ("vqdmlsl.s16 q8,d18,d4[1]", 0xf2d207cc, &I16, &[0x7fffffff_0002fffd, 0x92367efe_00000000], QC),
        ("vqdmull.s16 q8,d18,d4[1]", 0xf2d20bcc, &I16, &[0x80010000_ffff0002, 0x7ffe0002_80010000], 0),
        ("vmul.f32 d16,d18,d4[0]", 0xf2e209c4, &F, &[0xbf000001_c0200000], 0),
        ("vmla.f32 d16,d18,d4[0]", 0xf2e201c4, &F, &[0x3efffffe_c0b00000], 0),
        ("vmls.f32 d16,d18,d4[0]", 0xf2e205c4, &F, &[0x3fc00000_bf000000], 0x10),
        ("vmla.i32 q8,q9,d4[1]", 0xf3e200e4, &I32, &[0xfffffffe_00000000, 0x00000000_92335678], 0),
        ("vmls.i32 q8,q9,d4[1]", 0xf3e204e4, &I32, &[0x00000000_00000000, 0x00000002_6dcaa988], 0),
        ("vmul.i32 q8,q9,d4[1]", 0xf3e208e4, &I32, &[0x7fffffff_80000000, 0xffffffff_12345678], 0),
        ("vqdmulh.s32 q8,q9,d4[1]", 0xf3e20ce4, &I32, &[0x00000000_ffffffff, 0xffffffff_00000000], 0),
        ("vqrdmulh.s32 q8,q9,d4[1]", 0xf3e20de4, &I32, &[0x00000001_ffffffff, 0x00000000_00000000], 0),
        ("vmul.f32 q8,q9,d4[1]", 0xf3e209e4, &F, &[0x3f800002_40a00001, 0x7f000001_80800001], 0x10),
        ("vmla.f32 q8,q9,d4[1]", 0xf3e201e4, &F, &[0x40000001_40000002, 0x7f000001_00000000], 0x10),
        ("vmls.f32 q8,q9,d4[1]", 0xf3e205e4, &F, &[0xb4800000_c1000000, 0xff000001_01000001], 0x10),
        ("vmlal.s32 q8,d18,d4[1]", 0xf2e202e4, &I32, &[0x7fffffff_00000000, 0x00000001_fffeffff], 0),
        ("vmlsl.s32 q8,d18,d4[1]", 0xf2e206e4, &I32, &[0x80000000_00000000, 0x00000000_ffff0001], 0),
        ("vmull.s32 q8,d18,d4[1]", 0xf2e20ae4, &I32, &[0xffffffff_80000000, 0x00000000_7fffffff], 0),
        ("vmlal.u32 q8,d18,d4[1]", 0xf3e202e4, &I32, &[0x80000000_00000000, 0x00000001_fffeffff], 0),
        ("vmlsl.u32 q8,d18,d4[1]", 0xf3e206e4, &I32, &[0x7fffffff_00000000, 0x00000000_ffff0001], 0),
        ("vmull.u32 q8,d18,d4[1]", 0xf3e20ae4, &I32, &[0x00000000_80000000, 0x00000000_7fffffff], 0),
        ("vqdmlal.s32 q8,d18,d4[1]", 0xf2e203e4, &I32, &[0x7ffffffe_80000000, 0x00000002_7ffefffe], 0),
        ("vqdmlsl.s32 q8,d18,d4[1]", 0xf2e207e4, &I32, &[0x7fffffff_ffffffff, 0x00000000_7fff0002], QC),
        ("vqdmull.s32 q8,d18,d4[1]", 0xf2e20be4, &I32, &[0xffffffff_00000000, 0x00000000_fffffffe], 0),
    ];
    const SHIFT_IMMEDIATE: &[Row] = &[
        ("vshr.s8 q8,q2,#8", 0xf2c80054, &I8, &[0x00ff00ff_ff000000, 0xff000000_0000ffff], 0),
        ("vsra.s8 q8,q2,#8", 0xf2c80154, &I8, &[0x7f7f01fe_0f325476, 0x7f007f01_ff55a90f], 0),
        ("vrshr.s8 q8,q2,#8", 0xf2c80254, &I8, &[0x00000000_00000000, 0x00000000_00000000], 0),
        ("vrsra.s8 q8,q2,#8", 0xf2c80354, &I8, &[0x7f8001ff_10325476, 0x80007f01_ff55aa10], 0),
        ("vshr.u8 q8,q2,#8", 0xf3c80054, &I8, &[0x00000000_00000000, 0x00000000_00000000], 0),
        ("vsra.u8 q8,q2,#8", 0xf3c80154, &I8, &[0x7f8001ff_10325476, 0x80007f01_ff55aa10], 0),
        ("vrshr.u8 q8,q2,#8", 0xf3c80254, &I8, &[0x00010001_01000000, 0x01000000_00000101], 0),
        ("vrsra.u8 q8,q2,#8", 0xf3c80354, &I8, &[0x7f810100_11325476, 0x81007f01_ff55ab11], 0),
        ("vsri.8 q8,q2,#8", 0xf3c80454, &I8, &[0x7f8001ff_10325476, 0x80007f01_ff55aa10], 0),
        ("vsli.8 q8,q2,#7", 0xf3cf0554, &I8, &[0xff0081ff_90b2d476, 0x00807f81_7f552a90], 0),
        ("vshl.i8 q8,q2,#7", 0xf2cf0554, &I8, &[0x80008080_80808000, 0x00800080_00000080], 0),
        ("vqshl.s8 q8,q2,#7", 0xf2cf0754, &I8, &[0x7f807f80_807f7f00, 0x807f7f7f_7f7f8080], QC),
        ("vqshl.u8 q8,q2,#7", 0xf3cf0754, &I8, &[0x80ffffff_ff80ff00, 0xffffffff_ffffffff], QC),
        ("vqshlu.s8 q8,q2,#7", 0xf3cf0654, &I8, &[0x8000ff00_0080ff00, 0x00ffffff_ffff0000], QC),
        ("vshr.s8 d16,d4,#8", 0xf2c80014, &I8, &[0x00ff00ff_ff000000], 0),
        ("vsra.s8 d16,d4,#8", 0xf2c80114, &I8, &[0x7f7f01fe_0f325476], 0),
        ("vrshr.s8 d16,d4,#8", 0xf2c80214, &I8, &[0x00000000_00000000], 0),
        ("vrsra.s8 d16,d4,#8", 0xf2c80314, &I8, &[0x7f8001ff_10325476], 0),
        ("vsri.8 d16,d4,#8", 0xf3c80414, &I8, &[0x7f8001ff_10325476], 0),
        ("vsli.8 d16,d4,#7", 0xf3cf0514, &I8, &[0xff0081ff_90b2d476], 0),
        ("vshl.i8 d16,d4,#7", 0xf2cf0514, &I8, &[0x80008080_80808000], 0),
        ("vqshl.s8 d16,d4,#7", 0xf2cf0714, &I8, &[0x7f807f80_807f7f00], QC),
        ("vqshlu.s8 d16,d4,#7", 0xf3cf0614, &I8, &[0x8000ff00_0080ff00], QC),
        ("vshr.s16 q8,q2,#7", 0xf2d90054, &I16, &[0x0000ff00_00ffffff, 0xfffe0078_00010000], 0),
        ("vsra.s16 q8,q2,#7", 0xf2d90154, &I16, &[0x7fff7f00_0100fffe, 0x12327f78_80020000], 0),
        ("vrshr.s16 q8,q2,#7", 0xf2d90254, &I16, &[0x0000ff00_01000000, 0xfffe0078_00020000], 0),
        ("vrsra.s16 q8,q2,#7", 0xf2d90354, &I16, &[0x7fff7f00_0101ffff, 0x12327f78_80030000], 0),
        ("vshr.u16 q8,q2,#7", 0xf3d90054, &I16, &[0x00000100_00ff01ff, 0x01fe0078_00010000], 0),
        ("vsra.u16 q8,q2,#7", 0xf3d90154, &I16, &[0x7fff8100_010001fe, 0x14327f78_80020000], 0),
        ("vrshr.u16 q8,q2,#7", 0xf3d90254, &I16, &[0x00000100_01000200, 0x01fe0078_00020000], 0),
        ("vrsra.u16 q8,q2,#7", 0xf3d90354, &I16, &[0x7fff8100_010101ff, 0x14327f78_80030000], 0),
        ("vshl.i16 q8,q2,#1", 0xf2d10554, &I16, &[0x00020000_fffefffe, 0xfe007802_01fe0006], 0),
        ("vqshl.s16 q8,q2,#1", 0xf2d10754, &I16, &[0x00028000_7ffffffe, 0xfe007802_01fe0006], QC),
        ("vqshl.u16 q8,q2,#1", 0xf3d10754, &I16, &[0x0002ffff_fffeffff, 0xffff7802_01fe0006], QC),
        ("vqshlu.s16 q8,q2,#1", 0xf3d10654, &I16, &[0x00020000_fffe0000, 0x00007802_01fe0006], QC),
        ("vshl.i16 d16,d4,#1", 0xf2d10514, &I16, &[0x00020000_fffefffe], 0),
        ("vshr.s32 q8,q2,#15", 0xf2f10054, &I32, &[0x00000000_ffff0000, 0xffff8000_00000001], 0),
        ("vsra.s32 q8,q2,#15", 0xf2f10154, &I32, &[0x7fffffff_7fff0000, 0xffff8001_7fff0001], 0),
        ("vrshr.s32 q8,q2,#15", 0xf2f10254, &I32, &[0x00000000_ffff0000, 0xffff8000_00000001], 0),
        ("vrsra.s32 q8,q2,#15", 0xf2f10354, &I32, &[0x7fffffff_7fff0000, 0xffff8001_7fff0001], 0),
        ("vshr.u32 q8,q2,#15", 0xf3f10054, &I32, &[0x00000000_00010000, 0x00018000_00000001], 0),
        ("vsra.u32 q8,q2,#15", 0xf3f10154, &I32, &[0x7fffffff_80010000, 0x00018001_7fff0001], 0),
        ("vrshr.u32 q8,q2,#15", 0xf3f10254, &I32, &[0x00000000_00010000, 0x00018000_00000001], 0),
        ("vrsra.u32 q8,q2,#15", 0xf3f10354, &I32, &[0x7fffffff_80010000, 0x00018001_7fff0001], 0),
        ("vshl.i32 q8,q2,#16", 0xf2f00554, &I32, &[0x00010000_00000000, 0x00000000_9abc0000], 0),
        ("vqshl.s32 q8,q2,#16", 0xf2f00754, &I32, &[0x00010000_80000000, 0x80000000_7fffffff], QC),
        ("vqshl.u32 q8,q2,#16", 0xf3f00754, &I32, &[0x00010000_ffffffff, 0xffffffff_9abc0000], QC),
        ("vqshlu.s32 q8,q2,#16", 0xf3f00654, &I32, &[0x00010000_00000000, 0x00000000_9abc0000], QC),
        ("vshr.s64 q8,q2,#64", 0xf2c000d4, &I64, &[0x00000000_00000000, 0xffffffff_ffffffff], 0),
        ("vsra.s64 q8,q2,#64", 0xf2c001d4, &I64, &[0x7fffffff_fffffff0, 0x80000000_00000000], 0),
        ("vrshr.s64 q8,q2,#64", 0xf2c002d4, &I64, &[0x00000000_00000000, 0x00000000_00000000], 0),
        ("vrsra.s64 q8,q2,#64", 0xf2c003d4, &I64, &[0x7fffffff_fffffff0, 0x80000000_00000001], 0),
        ("vshr.u64 q8,q2,#64", 0xf3c000d4, &I64, &[0x00000000_00000000, 0x00000000_00000000], 0),
        ("vsra.u64 q8,q2,#64", 0xf3c001d4, &I64, &[0x7fffffff_fffffff0, 0x80000000_00000001], 0),
        ("vrshr.u64 q8,q2,#64", 0xf3c002d4, &I64, &[0x00000000_00000000, 0x00000000_00000001], 0),
        ("vrsra.u64 q8,q2,#64", 0xf3c003d4, &I64, &[0x7fffffff_fffffff0, 0x80000000_00000002], 0),
        ("vshl.i64 q8,q2,#63", 0xf2ff05d4, &I64, &[0x80000000_00000000, 0x00000000_00000000], 0),
        ("vqshl.s64 q8,q2,#63", 0xf2ff07d4, &I64, &[0x7fffffff_ffffffff, 0x80000000_00000000], QC),
        ("vqshl.u64 q8,q2,#63", 0xf3ff07d4, &I64, &[0x80000000_00000000, 0xffffffff_ffffffff], QC),
        ("vqshlu.s64 q8,q2,#63", 0xf3ff06d4, &I64, &[0x80000000_00000000, 0x00000000_00000000], QC),
        ("vqshrun.s16 d16,q2,#1", 0xf3cf0814, &N16, &[0x7f80ff00_3f400000], QC),
        ("vqrshrun.s16 d16,q2,#1", 0xf3cf0854, &N16, &[0x8080ff00_40400000], QC),
        ("vqshrn.s16 d16,q2,#1", 0xf2cf0914, &N16, &[0x7f7f7f80_3f40c0bf], QC),
        ("vqshrn.u16 d16,q2,#1", 0xf3cf0914, &N16, &[0x7f80ffff_3f40ffff], QC),
        ("vqrshrn.s16 d16,q2,#1", 0xf2cf0954, &N16, &[0x7f7f7f80_4040c0c0], QC),
        ("vqrshrn.u16 d16,q2,#1", 0xf3cf0954, &N16, &[0x8080ffff_4040ffff], QC),
        ("vshrn.i16 d16,q2,#5", 0xf2cb0814, &N16, &[0x0708ff00_0304fcfb], 0),
        ("vrshrn.i16 d16,q2,#5", 0xf2cb0854, &N16, &[0x08080000_0404fcfc], 0),
        ("vmovl.s8 q8,d4", 0xf2c80a14, &I8, &[0xffff0001_007f0000, 0x0001ff80_007fffff], 0),
        ("vshll.s8 q8,d4,#7", 0xf2cf0a14, &I8, &[0xff800080_3f800000, 0x0080c000_3f80ff80], 0),
        ("vmovl.u8 q8,d4", 0xf3c80a14, &I8, &[0x00ff0001_007f0000, 0x00010080_007f00ff], 0),
        ("vshll.u8 q8,d4,#7", 0xf3cf0a14, &I8, &[0x7f800080_3f800000, 0x00804000_3f807f80], 0),
        ("vqshrun.s32 d16,q2,#1", 0xf3df0814, &N32, &[0x80000000_3fff0000], QC),
        ("vqrshrun.s32 d16,q2,#1", 0xf3df0854, &N32, &[0x80000000_40000000], QC),
        ("vqshrn.s32 d16,q2,#1", 0xf2df0914, &N32, &[0x7fff8000_3fffbfff], QC),
        ("vqshrn.u32 d16,q2,#1", 0xf3df0914, &N32, &[0x8000ffff_3fffffff], QC),
        ("vqrshrn.s32 d16,q2,#1", 0xf2df0954, &N32, &[0x7fff8000_4000c000], QC),
        ("vqrshrn.u32 d16,q2,#1", 0xf3df0954, &N32, &[0x8000ffff_4000ffff], QC),
        ("vshrn.i32 d16,q2,#9", 0xf2d70814, &N32, &[0x00800000_003fffbf], 0),
        ("vrshrn.i32 d16,q2,#9", 0xf2d70854, &N32, &[0x00800000_0040ffc0], 0),
        ("vmovl.s16 q8,d4", 0xf2d00a14, &I16, &[0x00007fff_ffffffff, 0x00000001_ffff8000], 0),
        ("vshll.s16 q8,d4,#15", 0xf2df0a14, &I16, &[0x3fff8000_ffff8000, 0x00008000_c0000000], 0),
        ("vmovl.u16 q8,d4", 0xf3d00a14, &I16, &[0x00007fff_0000ffff, 0x00000001_00008000], 0),
        ("vshll.u16 q8,d4,#15", 0xf3df0a14, &I16, &[0x3fff8000_7fff8000, 0x00008000_40000000], 0),
        ("vqshrun.s64 d16,q2,#1", 0xf3ff0814, &N64, &[0x00000000_40000000], QC),
        ("vqrshrun.s64 d16,q2,#1", 0xf3ff0854, &N64, &[0x00000000_40000000], QC),
        ("vqshrn.s64 d16,q2,#1", 0xf2ff0914, &N64, &[0xbfffffff_40000000], 0),
        ("vqshrn.u64 d16,q2,#1", 0xf3ff0914, &N64, &[0xffffffff_40000000], QC),
        ("vqrshrn.s64 d16,q2,#1", 0xf2ff0954, &N64, &[0xc0000000_40000000], 0),
        ("vqrshrn.u64 d16,q2,#1", 0xf3ff0954, &N64, &[0xffffffff_40000000], QC),
        ("vshrn.i64 d16,q2,#17", 0xf2ef0814, &N64, &[0xffffbfff_00004000], 0),
        ("vrshrn.i64 d16,q2,#17", 0xf2ef0854, &N64, &[0xffffc000_00004000], 0),
        ("vmovl.s32 q8,d4", 0xf2e00a14, &I32, &[0xffffffff_80000000, 0x00000000_00000001], 0),
        ("vshll.s32 q8,d4,#31", 0xf2ff0a14, &I32, &[0xc0000000_00000000, 0x00000000_80000000], 0),
        ("vmovl.u32 q8,d4", 0xf3e00a14, &I32, &[0x00000000_80000000, 0x00000000_00000001], 0),
        ("vshll.u32 q8,d4,#31", 0xf3ff0a14, &I32, &[0x40000000_00000000, 0x00000000_80000000], 0),
        ("vcvt.f32.s32 q8,q2,#16", 0xf2f00e54, &I32, &[0x37800000_c7000000, 0xc6800000_3f1abc00], 0),
        ("vcvt.s32.f32 q8,q2,#16", 0xf2f00f54, &C, &[0x00018000_fffd8000, 0x7fffffff_00000000], 0x81),
        ("vcvt.f32.u32 q8,q2,#16", 0xf3f00e54, &I32, &[0x37800000_47000000, 0x47400000_3f1abc00], 0),
        ("vcvt.u32.f32 q8,q2,#16", 0xf3f00f54, &C, &[0x00018000_00000000, 0xffffffff_00000000], 0x81),
        ("vcvt.f32.s32 d16,d4,#16", 0xf2f00e14, &I32, &[0x37800000_c7000000], 0),
    ];
    const MODIFIED_IMMEDIATE: &[Row] = &[
        ("vmov.i32 q8,#0xa5", 0xf3c20055, &I8, &[0x000000a5_000000a5, 0x000000a5_000000a5], 0),
        ("vmov.i16 q8,#0xa5", 0xf3c20855, &I8, &[0x00a500a5_00a500a5, 0x00a500a5_00a500a5], 0),
        ("vmvn.i32 q8,#0xa5", 0xf3c20075, &I8, &[0xffffff5a_ffffff5a, 0xffffff5a_ffffff5a], 0),
        ("vmvn.i16 q8,#0xa5", 0xf3c20875, &I8, &[0xff5aff5a_ff5aff5a, 0xff5aff5a_ff5aff5a], 0),
        ("vorr.i32 q8,#0xa5", 0xf3c20155, &I8, &[0x7f8001ff_103254f7, 0x80007fa5_ff55aab5], 0),
        ("vorr.i16 q8,#0xa5", 0xf3c20955, &I8, &[0x7fa501ff_10b754f7, 0x80a57fa5_fff5aab5], 0),
        ("vbic.i32 q8,#0xa5", 0xf3c20175, &I8, &[0x7f80015a_10325452, 0x80007f00_ff55aa10], 0),
        ("vbic.i16 q8,#0xa5", 0xf3c20975, &I8, &[0x7f00015a_10125452, 0x80007f00_ff50aa10], 0),
        ("vmov.i32 q8,#0xa500", 0xf3c20255, &I8, &[0x0000a500_0000a500, 0x0000a500_0000a500], 0),
        ("vmov.i16 q8,#0xa500", 0xf3c20a55, &I8, &[0xa500a500_a500a500, 0xa500a500_a500a500], 0),
        ("vmvn.i32 q8,#0xa500", 0xf3c20275, &I8, &[0xffff5aff_ffff5aff, 0xffff5aff_ffff5aff], 0),
        ("vmvn.i16 q8,#0xa500", 0xf3c20a75, &I8, &[0x5aff5aff_5aff5aff, 0x5aff5aff_5aff5aff], 0),
        ("vorr.i32 q8,#0xa500", 0xf3c20355, &I8, &[0x7f80a5ff_1032f576, 0x8000ff01_ff55af10], 0),
        ("vorr.i16 q8,#0xa500", 0xf3c20b55, &I8, &[0xff80a5ff_b532f576, 0xa500ff01_ff55af10], 0),
        ("vbic.i32 q8,#0xa500", 0xf3c20375, &I8, &[0x7f8000ff_10325076, 0x80005a01_ff550a10], 0),
        ("vbic.i16 q8,#0xa500", 0xf3c20b75, &I8, &[0x5a8000ff_10325076, 0x00005a01_5a550a10], 0),
        ("vmov.i32 q8,#0xa50000", 0xf3c20455, &I8, &[0x00a50000_00a50000, 0x00a50000_00a50000], 0),
        ("vmvn.i32 q8,#0xa50000", 0xf3c20475, &I8, &[0xff5affff_ff5affff, 0xff5affff_ff5affff], 0),
        ("vorr.i32 q8,#0xa50000", 0xf3c20555, &I8, &[0x7fa501ff_10b75476, 0x80a57f01_fff5aa10], 0),
        ("vbic.i32 q8,#0xa50000", 0xf3c20575, &I8, &[0x7f0001ff_10125476, 0x80007f01_ff50aa10], 0),
        ("vmov.i32 q8,#0xa5000000", 0xf3c20655, &I8, &[0xa5000000_a5000000, 0xa5000000_a5000000], 0),
        ("vmvn.i32 q8,#0xa5000000", 0xf3c20675, &I8, &[0x5affffff_5affffff, 0x5affffff_5affffff], 0),
        ("vorr.i32 q8,#0xa5000000", 0xf3c20755, &I8, &[0xff8001ff_b5325476, 0xa5007f01_ff55aa10], 0),
        ("vbic.i32 q8,#0xa5000000", 0xf3c20775, &I8, &[0x5a8001ff_10325476, 0x00007f01_5a55aa10], 0),
        ("vmov.i32 q8,#0xa5ff", 0xf3c20c55, &I8, &[0x0000a5ff_0000a5ff, 0x0000a5ff_0000a5ff], 0),
        ("vmvn.i32 q8,#0xa5ff", 0xf3c20c75, &I8, &[0xffff5a00_ffff5a00, 0xffff5a00_ffff5a00], 0),
        ("vmov.i32 q8,#0xa5ffff", 0xf3c20d55, &I8, &[0x00a5ffff_00a5ffff, 0x00a5ffff_00a5ffff], 0),
        ("vmvn.i32 q8,#0xa5ffff", 0xf3c20d75, &I8, &[0xff5a0000_ff5a0000, 0xff5a0000_ff5a0000], 0),
        ("vmov.i8 q8,#0xa5", 0xf3c20e55, &I8, &[0xa5a5a5a5_a5a5a5a5, 0xa5a5a5a5_a5a5a5a5], 0),
        ("vmov.i64 q8,#0xff00ff0000ff00ff", 0xf3c20e75, &I8, &[0xff00ff00_00ff00ff, 0xff00ff00_00ff00ff], 0),
        ("vmov.f32 q8,#1.0", 0xf2c70f50, &I8, &[0x3f800000_3f800000, 0x3f800000_3f800000], 0),
        ("vmov.f32 q8,#-0.125", 0xf3c40f50, &I8, &[0xbe000000_be000000, 0xbe000000_be000000], 0),
        ("vmov.f32 q8,#31.0", 0xf2c30f5f, &I8, &[0x41f80000_41f80000, 0x41f80000_41f80000], 0),
        ("vmov.f32 q8,#-2.5", 0xf3c00f54, &I8, &[0xc0200000_c0200000, 0xc0200000_c0200000], 0),
        ("vmov.i32 d16,#0xa5", 0xf3c20015, &I8, &[0x000000a5_000000a5], 0),
        ("vmov.i16 d16,#0xa5", 0xf3c20815, &I8, &[0x00a500a5_00a500a5], 0),
        ("vmvn.i32 d16,#0xa5", 0xf3c20035, &I8, &[0xffffff5a_ffffff5a], 0),
        ("vmvn.i16 d16,#0xa5", 0xf3c20835, &I8, &[0xff5aff5a_ff5aff5a], 0),
        ("vorr.i32 d16,#0xa5", 0xf3c20115, &I8, &[0x7f8001ff_103254f7], 0),
        ("vorr.i16 d16,#0xa5", 0xf3c20915, &I8, &[0x7fa501ff_10b754f7], 0),
        ("vbic.i32 d16,#0xa5", 0xf3c20135, &I8, &[0x7f80015a_10325452], 0),
        ("vbic.i16 d16,#0xa5", 0xf3c20935, &I8, &[0x7f00015a_10125452], 0),
    ];
    const EXTRACT_AND_DUPLICATE: &[Row] = &[
        ("vdup.8 q8,d4[0]", 0xf3f10c44, &I8, &[0x00000000_00000000, 0x00000000_00000000], 0),
        ("vdup.8 q8,d4[7]", 0xf3ff0c44, &I8, &[0x01010101_01010101, 0x01010101_01010101], 0),
        ("vdup.16 q8,d4[0]", 0xf3f20c44, &I16, &[0xffffffff_ffffffff, 0xffffffff_ffffffff], 0),
        ("vdup.16 q8,d4[3]", 0xf3fe0c44, &I16, &[0x00010001_00010001, 0x00010001_00010001], 0),
        ("vdup.32 q8,d4[0]", 0xf3f40c44, &I32, &[0x80000000_80000000, 0x80000000_80000000], 0),
        ("vdup.32 q8,d4[1]", 0xf3fc0c44, &I32, &[0x00000001_00000001, 0x00000001_00000001], 0),
        ("vext.8 q8,q9,q2,#0", 0xf2f200c4, &I8, &[0x7f8080ff_01807f00, 0x5533c40f_f0fe0281], 0),
        ("vext.8 q8,q9,q2,#3", 0xf2f203c4, &I8, &[0xfe02817f_8080ff01, 0x017f0055_33c40ff0], 0),
        ("vext.8 q8,q9,q2,#8", 0xf2f208c4, &I8, &[0x5533c40f_f0fe0281, 0x01807fff_ff017f00], 0),
        ("vext.8 q8,q9,q2,#15", 0xf2f20fc4, &I8, &[0x807fffff_017f0055, 0x333c0f10_02fe8101], 0),
        ("vdup.8 d16,d4[0]", 0xf3f10c04, &I8, &[0x00000000_00000000], 0),
        ("vdup.8 d16,d4[7]", 0xf3ff0c04, &I8, &[0x01010101_01010101], 0),
        ("vdup.16 d16,d4[0]", 0xf3f20c04, &I16, &[0xffffffff_ffffffff], 0),
        ("vdup.16 d16,d4[3]", 0xf3fe0c04, &I16, &[0x00010001_00010001], 0),
        ("vdup.32 d16,d4[0]", 0xf3f40c04, &I32, &[0x80000000_80000000], 0),
        ("vdup.32 d16,d4[1]", 0xf3fc0c04, &I32, &[0x00000001_00000001], 0),
        ("vext.8 d16,d18,d4,#0", 0xf2f20084, &I8, &[0x7f8080ff_01807f00], 0),
        ("vext.8 d16,d18,d4,#3", 0xf2f20384, &I8, &[0x017f007f_8080ff01], 0),
        ("vext.8 d16,d18,d4,#7", 0xf2f20784, &I8, &[0x807fffff_017f007f], 0),
    ];
    const TWO_REGISTER_MISC: &[Row] = &[
        ("vshll.i8 q8,d4,#8", 0xf3f20304, &I8, &[0xff000100_7f000000, 0x01008000_7f00ff00], 0),
        ("vmovn.i16 d16,q2", 0xf3f20204, &N16, &[0xff00ff00_7f80807f], 0),
        ("vqmovun.s16 d16,q2", 0xf3f20244, &N16, &[0xffffff00_7f800000], QC),
        ("vqmovn.s16 d16,q2", 0xf3f20284, &N16, &[0x7f7f7f80_7f7f8080], QC),
        ("vqmovn.u16 d16,q2", 0xf3f202c4, &N16, &[0xffffffff_7f80ffff], QC),
        ("vshll.i16 q8,d4,#16", 0xf3f60304, &I16, &[0x7fff0000_ffff0000, 0x00010000_80000000], 0),
        ("vmovn.i32 d16,q2", 0xf3f60204, &N32, &[0x00000000_7fff7fff], 0),
        ("vqmovun.s32 d16,q2", 0xf3f60244, &N32, &[0xffff0000_7fff0000], QC),
        ("vqmovn.s32 d16,q2", 0xf3f60284, &N32, &[0x7fff8000_7fff8000], QC),
        ("vqmovn.u32 d16,q2", 0xf3f602c4, &N32, &[0xffffffff_7fffffff], QC),
        ("vshll.i32 q8,d4,#32", 0xf3fa0304, &I32, &[0x80000000_00000000, 0x00000001_00000000], 0),
        ("vmovn.i64 d16,q2", 0xf3fa0204, &N64, &[0x7fffffff_80000000], 0),
        ("vqmovun.s64 d16,q2", 0xf3fa0244, &N64, &[0x00000000_80000000], QC),
        ("vqmovn.s64 d16,q2", 0xf3fa0284, &N64, &[0x80000000_7fffffff], QC),
        ("vqmovn.u64 d16,q2", 0xf3fa02c4, &N64, &[0xffffffff_80000000], QC),
        ("vcvt.f32.s32 q8,q2", 0xf3fb0644, &I32, &[0x3f800000_cf000000, 0xce800000_471abc00], 0),
        ("vcvt.s32.f32 q8,q2", 0xf3fb0744, &C, &[0x00000001_fffffffe, 0x7fffffff_00000000], 0x91),
        ("vcvt.f32.u32 q8,q2", 0xf3fb06c4, &I32, &[0x3f800000_4f000000, 0x4f400000_471abc00], 0),
        ("vcvt.u32.f32 q8,q2", 0xf3fb07c4, &C, &[0x00000001_00000000, 0xffffffff_00000000], 0x91),
        ("vrecpe.u32 q8,q2", 0xf3fb0444, &I32, &[0xffffffff_ff800000, 0xaa800000_ffffffff], 0),
        ("vrsqrte.u32 q8,q2", 0xf3fb04c4, &I32, &[0xffffffff_b4800000, 0x93800000_ffffffff], 0),
        ("vrecpe.f32 q8,q2", 0xf3fb0544, &C, &[0x3f2a8000_becc8000, 0x2f7f8000_7f800000], 0x82),
        ("vrsqrte.f32 q8,q2", 0xf3fb05c4, &C, &[0x3f510000_7fc00000, 0x377f8000_7f800000], 0x83),
        ("vcgt.f32 q8,q2,#0", 0xf3f90444, &C, &[0xffffffff_00000000, 0xffffffff_00000000], 0x80),
        ("vcge.f32 q8,q2,#0", 0xf3f904c4, &C, &[0xffffffff_00000000, 0xffffffff_ffffffff], 0x80),
        ("vceq.f32 q8,q2,#0", 0xf3f90544, &C, &[0x00000000_00000000, 0x00000000_ffffffff], 0x80),
        ("vcle.f32 q8,q2,#0", 0xf3f905c4, &C, &[0x00000000_ffffffff, 0x00000000_ffffffff], 0x80),
        ("vclt.f32 q8,q2,#0", 0xf3f90644, &C, &[0x00000000_ffffffff, 0x00000000_00000000], 0x80),
        ("vabs.f32 q8,q2", 0xf3f90744, &C, &[0x3fc00000_40200000, 0x4f800000_00000001], 0),
        ("vneg.f32 q8,q2", 0xf3f907c4, &C, &[0xbfc00000_40200000, 0xcf800000_80000001], 0),
        ("vcgt.s8 q8,q2,#0", 0xf3f10044, &I8, &[0xff00ff00_00ffff00, 0x00ffffff_ffff0000], 0),
        ("vcge.s8 q8,q2,#0", 0xf3f100c4, &I8, &[0xff00ff00_00ffffff, 0x00ffffff_ffff0000], 0),
        ("vceq.i8 q8,q2,#0", 0xf3f10144, &I8, &[0x00000000_000000ff, 0x00000000_00000000], 0),
        ("vcle.s8 q8,q2,#0", 0xf3f101c4, &I8, &[0x00ff00ff_ff0000ff, 0xff000000_0000ffff], 0),
        ("vclt.s8 q8,q2,#0", 0xf3f10244, &I8, &[0x00ff00ff_ff000000, 0xff000000_0000ffff], 0),
        ("vabs.s8 q8,q2", 0xf3f10344, &I8, &[0x01807f01_01017f00, 0x56333c0f_1002027f], 0),
        ("vneg.s8 q8,q2", 0xf3f103c4, &I8, &[0xff808101_01ff8100, 0x56cdc4f1_f0fe027f], 0),
        ("vqabs.s8 q8,q2", 0xf3f00744, &I8, &[0x017f7f01_01017f00, 0x56333c0f_1002027f], QC),
        ("vqneg.s8 q8,q2", 0xf3f007c4, &I8, &[0xff7f8101_01ff8100, 0x56cdc4f1_f0fe027f], QC),
        ("vcls.s8 q8,q2", 0xf3f00444, &I8, &[0x06000007_07060007, 0x00010103_02050600], 0),
        ("vclz.i8 q8,q2", 0xf3f004c4, &I8, &[0x07000100_00070108, 0x00020204_03060000], 0),
        ("vrev64.8 q8,q2", 0xf3f00044, &I8, &[0x007f01ff_ff7f8001, 0x81fe0210_0f3c33aa], 0),
        ("vrev32.8 q8,q2", 0xf3f000c4, &I8, &[0xff7f8001_007f01ff, 0x0f3c33aa_81fe0210], 0),
        ("vpaddl.s8 q8,q2", 0xf3f00244, &I8, &[0xff81007e_0000007f, 0xffdd004b_0012ff7f], 0),
        ("vpadal.s8 q8,q2", 0xf3f00644, &I8, &[0x7f01027d_103254f5, 0x7fdd7f4c_ff67a98f], 0),
        ("vpaddl.u8 q8,q2", 0xf3f002c4, &I8, &[0x0081017e_0100007f, 0x00dd004b_0012017f], 0),
        ("vpadal.u8 q8,q2", 0xf3f006c4, &I8, &[0x8001037d_113254f5, 0x80dd7f4c_ff67ab8f], 0),
        ("vcgt.s16 q8,q2,#0", 0xf3f50044, &I16, &[0xffff0000_ffff0000, 0x0000ffff_ffffffff], 0),
        ("vcge.s16 q8,q2,#0", 0xf3f500c4, &I16, &[0xffff0000_ffff0000, 0x0000ffff_ffffffff], 0),
        ("vceq.i16 q8,q2,#0", 0xf3f50144, &I16, &[0x00000000_00000000, 0x00000000_00000000], 0),
        ("vcle.s16 q8,q2,#0", 0xf3f501c4, &I16, &[0x0000ffff_0000ffff, 0xffff0000_00000000], 0),
        ("vclt.s16 q8,q2,#0", 0xf3f50244, &I16, &[0x0000ffff_0000ffff, 0xffff0000_00000000], 0),
        ("vabs.s16 q8,q2", 0xf3f50344, &I16, &[0x00018000_7fff0001, 0x01003c01_00ff0003], 0),
        ("vneg.s16 q8,q2", 0xf3f503c4, &I16, &[0xffff8000_80010001, 0x0100c3ff_ff01fffd], 0),
        ("vqabs.s16 q8,q2", 0xf3f40744, &I16, &[0x00017fff_7fff0001, 0x01003c01_00ff0003], QC),
        ("vqneg.s16 q8,q2", 0xf3f407c4, &I16, &[0xffff7fff_80010001, 0x0100c3ff_ff01fffd], QC),
        ("vcls.s16 q8,q2", 0xf3f40444, &I16, &[0x000e0000_0000000f, 0x00070001_0007000d], 0),
        ("vclz.i16 q8,q2", 0xf3f404c4, &I16, &[0x000f0000_00010000, 0x00000002_0008000e], 0),
        ("vrev64.16 q8,q2", 0xf3f40044, &I16, &[0xffff7fff_80000001, 0x000300ff_3c01ff00], 0),
        ("vrev32.16 q8,q2", 0xf3f400c4, &I16, &[0x80000001_ffff7fff, 0x3c01ff00_000300ff], 0),
        ("vpaddl.s16 q8,q2", 0xf3f40244, &I16, &[0xffff8001_00007ffe, 0x00003b01_00000102], 0),
        ("vpadal.s16 q8,q2", 0xf3f40644, &I16, &[0x7fff0001_00027ffd, 0x1234ba01_80010102], 0),
        ("vpaddl.u16 q8,q2", 0xf3f402c4, &I16, &[0x00008001_00017ffe, 0x00013b01_00000102], 0),
        ("vpadal.u16 q8,q2", 0xf3f406c4, &I16, &[0x80000001_00037ffd, 0x1235ba01_80010102], 0),
        ("vcgt.s32 q8,q2,#0", 0xf3f90044, &I32, &[0xffffffff_00000000, 0x00000000_ffffffff], 0),
        ("vcge.s32 q8,q2,#0", 0xf3f900c4, &I32, &[0xffffffff_00000000, 0x00000000_ffffffff], 0),
        ("vceq.i32 q8,q2,#0", 0xf3f90144, &I32, &[0x00000000_00000000, 0x00000000_00000000], 0),
        ("vcle.s32 q8,q2,#0", 0xf3f901c4, &I32, &[0x00000000_ffffffff, 0xffffffff_00000000], 0),
        ("vclt.s32 q8,q2,#0", 0xf3f90244, &I32, &[0x00000000_ffffffff, 0xffffffff_00000000], 0),
        ("vabs.s32 q8,q2", 0xf3f90344, &I32, &[0x00000001_80000000, 0x40000000_00009abc], 0),
        ("vneg.s32 q8,q2", 0xf3f903c4, &I32, &[0xffffffff_80000000, 0x40000000_ffff6544], 0),
        ("vqabs.s32 q8,q2", 0xf3f80744, &I32, &[0x00000001_7fffffff, 0x40000000_00009abc], QC),
        ("vqneg.s32 q8,q2", 0xf3f807c4, &I32, &[0xffffffff_7fffffff, 0x40000000_ffff6544], QC),
        ("vcls.s32 q8,q2", 0xf3f80444, &I32, &[0x0000001e_00000000, 0x00000001_0000000f], 0),
        ("vclz.i32 q8,q2", 0xf3f804c4, &I32, &[0x0000001f_00000000, 0x00000000_00000010], 0),
        ("vrev64.32 q8,q2", 0xf3f80044, &I32, &[0x80000000_00000001, 0x00009abc_c0000000], 0),
        ("vpaddl.s32 q8,q2", 0xf3f80244, &I32, &[0xffffffff_80000001, 0xffffffff_c0009abc], 0),
        ("vpadal.s32 q8,q2", 0xf3f80644, &I32, &[0x7fffffff_00000001, 0x00000001_3fff9abc], 0),
        ("vpaddl.u32 q8,q2", 0xf3f802c4, &I32, &[0x00000000_80000001, 0x00000000_c0009abc], 0),
        ("vpadal.u32 q8,q2", 0xf3f806c4, &I32, &[0x80000000_00000001, 0x00000002_3fff9abc], 0),
        ("vrev16.8 q8,q2", 0xf3f00144, &I8, &[0x8001ff7f_01ff007f, 0x33aa0f3c_021081fe], 0),
        ("vcnt.8 q8,q2", 0xf3f00544, &I8, &[0x01010708_08010700, 0x04040404_01010702], 0),
        ("vmvn q8,q2", 0xf3f005c4, &I8, &[0xfe7f8000_00fe80ff, 0x55ccc3f0_effd017e], 0),
        ("vcvt.f32.s32 d16,d4", 0xf3fb0604, &I32, &[0x3f800000_cf000000], 0),
        ("vrecpe.u32 d16,d4", 0xf3fb0404, &I32, &[0xffffffff_ff800000], 0),
        ("vrsqrte.u32 d16,d4", 0xf3fb0484, &I32, &[0xffffffff_b4800000], 0),
        ("vcgt.f32 d16,d4,#0", 0xf3f90404, &C, &[0xffffffff_00000000], 0),
        ("vcge.f32 d16,d4,#0", 0xf3f90484, &C, &[0xffffffff_00000000], 0),
        ("vceq.f32 d16,d4,#0", 0xf3f90504, &C, &[0x00000000_00000000], 0),
        ("vcle.f32 d16,d4,#0", 0xf3f90584, &C, &[0x00000000_ffffffff], 0),
        ("vclt.f32 d16,d4,#0", 0xf3f90604, &C, &[0x00000000_ffffffff], 0),
        ("vabs.f32 d16,d4", 0xf3f90704, &C, &[0x3fc00000_40200000], 0),
        ("vneg.f32 d16,d4", 0xf3f90784, &C, &[0xbfc00000_40200000], 0),
        ("vcgt.s8 d16,d4,#0", 0xf3f10004, &I8, &[0xff00ff00_00ffff00], 0),
        ("vcge.s8 d16,d4,#0", 0xf3f10084, &I8, &[0xff00ff00_00ffffff], 0),
        ("vceq.i8 d16,d4,#0", 0xf3f10104, &I8, &[0x00000000_000000ff], 0),
        ("vcle.s8 d16,d4,#0", 0xf3f10184, &I8, &[0x00ff00ff_ff0000ff], 0),
        ("vclt.s8 d16,d4,#0", 0xf3f10204, &I8, &[0x00ff00ff_ff000000], 0),
        ("vqabs.s8 d16,d4", 0xf3f00704, &I8, &[0x017f7f01_01017f00], QC),
        ("vqneg.s8 d16,d4", 0xf3f00784, &I8, &[0xff7f8101_01ff8100], QC),
        ("vcls.s8 d16,d4", 0xf3f00404, &I8, &[0x06000007_07060007], 0),
        ("vclz.i8 d16,d4", 0xf3f00484, &I8, &[0x07000100_00070108], 0),
        ("vrev64.8 d16,d4", 0xf3f00004, &I8, &[0x007f01ff_ff7f8001], 0),
        ("vrev32.8 d16,d4", 0xf3f00084, &I8, &[0xff7f8001_007f01ff], 0),
        ("vpaddl.s8 d16,d4", 0xf3f00204, &I8, &[0xff81007e_0000007f], 0),
        ("vpadal.s8 d16,d4", 0xf3f00604, &I8, &[0x7f01027d_103254f5], 0),
        ("vcgt.s16 d16,d4,#0", 0xf3f50004, &I16, &[0xffff0000_ffff0000], 0),
        ("vcge.s16 d16,d4,#0", 0xf3f50084, &I16, &[0xffff0000_ffff0000], 0),
        ("vceq.i16 d16,d4,#0", 0xf3f50104, &I16, &[0x00000000_00000000], 0),
        ("vcle.s16 d16,d4,#0", 0xf3f50184, &I16, &[0x0000ffff_0000ffff], 0),
        ("vclt.s16 d16,d4,#0", 0xf3f50204, &I16, &[0x0000ffff_0000ffff], 0),
        ("vclz.i16 d16,d4", 0xf3f40484, &I16, &[0x000f0000_00010000], 0),
        ("vcgt.s32 d16,d4,#0", 0xf3f90004, &I32, &[0xffffffff_00000000], 0),
        ("vcge.s32 d16,d4,#0", 0xf3f90084, &I32, &[0xffffffff_00000000], 0),
        ("vceq.i32 d16,d4,#0", 0xf3f90104, &I32, &[0x00000000_00000000], 0),
        ("vcle.s32 d16,d4,#0", 0xf3f90184, &I32, &[0x00000000_ffffffff], 0),
        ("vclt.s32 d16,d4,#0", 0xf3f90204, &I32, &[0x00000000_ffffffff], 0),
        ("vrev16.8 d16,d4", 0xf3f00104, &I8, &[0x8001ff7f_01ff007f], 0),
        ("vcnt.8 d16,d4", 0xf3f00504, &I8, &[0x01010708_08010700], 0),
        ("vmvn d16,d4", 0xf3f00584, &I8, &[0xfe7f8000_00fe80ff], 0),
        ("vcvt.f16.f32 d16,q2", 0xf3f60604, &C, &[0x7c000000_3e00c100], 0x94),
        ("vcvt.f32.f16 q8,d4", 0xf3f60704, &I16, &[0x7fc00000_7fc00000, 0x33800000_80000000], 0),
    ];
    const PERMUTE: &[PermuteRow] = &[
        ("vtrn.8 q8,q2", 0xf3f200c4, &I8, &[0x8080ffff_01320076, 0x33000f01_02558110], &[0x017f7f01_ff107f54, 0xaa803c7f_10fffeaa]),
        ("vuzp.8 q8,q2", 0xf3f20144, &I8, &[0x00015510_80ff3276, 0x330f0281_80ff0100], &[0x807fffaa_7f011054, 0xaa3c10fe_017fff7f]),
        ("vzip.8 q8,q2", 0xf3f201c4, &I8, &[0xff100132_7f540076, 0x017f8080_7f01ffff], &[0x10ff0255_feaa8110, 0xaa803300_3c7f0f01]),
        ("vtrn.16 q8,q2", 0xf3f600c4, &I16, &[0x80008000_ffffffff, 0x3c017f00_00030000], &[0x00017fff_7fff0001, 0xff001234_00ff8001]),
        ("vuzp.16 q8,q2", 0xf3f60144, &I16, &[0x7f000000_8000ffff, 0x3c010003_8000ffff], &[0x12348001_7fff0001, 0xff0000ff_00017fff]),
        ("vzip.16 q8,q2", 0xf3f601c4, &I16, &[0x7fff0001_ffffffff, 0x00017fff_80008000], &[0x00ff8001_00030000, 0xff001234_3c017f00]),
        ("vtrn.32 q8,q2", 0xf3fa00c4, &I32, &[0x80000000_80000000, 0x00009abc_7fff0000], &[0x00000001_7fffffff, 0xc0000000_00000001]),
        ("vuzp.32 q8,q2", 0xf3fa0144, &I32, &[0x7fff0000_80000000, 0x00009abc_80000000], &[0x00000001_7fffffff, 0xc0000000_00000001]),
        ("vzip.32 q8,q2", 0xf3fa01c4, &I32, &[0x80000000_80000000, 0x00000001_7fffffff], &[0x00009abc_7fff0000, 0xc0000000_00000001]),
        ("vswp q8,q2", 0xf3f20044, &I8, &[0x01807fff_ff017f00, 0xaa333c0f_1002fe81], &[0x7f8001ff_10325476, 0x80007f01_ff55aa10]),
        ("vtrn.8 d16,d4", 0xf3f20084, &I8, &[0x8080ffff_01320076], &[0x017f7f01_ff107f54]),
        ("vuzp.8 d16,d4", 0xf3f20104, &I8, &[0x80ff0100_80ff3276], &[0x017fff7f_7f011054]),
        ("vzip.8 d16,d4", 0xf3f20184, &I8, &[0xff100132_7f540076], &[0x017f8080_7f01ffff]),
        ("vswp d16,d4", 0xf3f20004, &I8, &[0x01807fff_ff017f00], &[0x7f8001ff_10325476]),
    ];
    /// Assembly, encoding, writeback amount, expected registers.
    type LoadRow = (&'static str, u32, u32, &'static [(usize, u64)]);
    const LOADS: &[LoadRow] = &[
        ("vld1.8 {d3},[r1]", 0xf421370f, 0, &[(3, 0x07060504_03020100)]),
        ("vld1.16 {d3},[r1:64]", 0xf421375f, 0, &[(3, 0x07060504_03020100)]),
        ("vld1.32 {d3},[r1]", 0xf421378f, 0, &[(3, 0x07060504_03020100)]),
        ("vld1.64 {d3},[r1:64]", 0xf42137df, 0, &[(3, 0x07060504_03020100)]),
        ("vld1.8 {d3,d4},[r1:128]!", 0xf4213a2d, 16, &[(3, 0x07060504_03020100), (4, 0x0f0e0d0c_0b0a0908)]),
        ("vld1.16 {d3,d4,d5},[r1:64],r2", 0xf4213652, 64, &[(3, 0x07060504_03020100), (4, 0x0f0e0d0c_0b0a0908), (5, 0x17161514_13121110)]),
        ("vld1.64 {d3,d4,d5,d6},[r1:256]!", 0xf42132fd, 32, &[(3, 0x07060504_03020100), (4, 0x0f0e0d0c_0b0a0908), (5, 0x17161514_13121110), (6, 0x1f1e1d1c_1b1a1918)]),
        ("vld2.8 {d3,d4},[r1:128]", 0xf421382f, 0, &[(3, 0x0e0c0a08_06040200), (4, 0x0f0d0b09_07050301)]),
        ("vld2.8 {d3,d5},[r1]!", 0xf421390d, 16, &[(3, 0x0e0c0a08_06040200), (5, 0x0f0d0b09_07050301)]),
        ("vld2.8 {d16,d17,d18,d19},[r1:256],r2", 0xf4610332, 64, &[(16, 0x0e0c0a08_06040200), (17, 0x1e1c1a18_16141210), (18, 0x0f0d0b09_07050301), (19, 0x1f1d1b19_17151311)]),
        ("vld3.8 {d3,d4,d5},[r1:64]!", 0xf421341d, 24, &[(3, 0x15120f0c_09060300), (4, 0x1613100d_0a070401), (5, 0x1714110e_0b080502)]),
        ("vld3.8 {d3,d5,d7},[r1],r2", 0xf4213502, 64, &[(3, 0x15120f0c_09060300), (5, 0x1613100d_0a070401), (7, 0x1714110e_0b080502)]),
        ("vld4.8 {d3,d4,d5,d6},[r1:256]!", 0xf421303d, 32, &[(3, 0x1c181410_0c080400), (4, 0x1d191511_0d090501), (5, 0x1e1a1612_0e0a0602), (6, 0x1f1b1713_0f0b0703)]),
        ("vld4.8 {d25,d27,d29,d31},[r1]", 0xf461910f, 0, &[(25, 0x1c181410_0c080400), (27, 0x1d191511_0d090501), (29, 0x1e1a1612_0e0a0602), (31, 0x1f1b1713_0f0b0703)]),
        ("vld2.16 {d3,d4},[r1:128]", 0xf421386f, 0, &[(3, 0x0d0c0908_05040100), (4, 0x0f0e0b0a_07060302)]),
        ("vld2.16 {d3,d5},[r1]!", 0xf421394d, 16, &[(3, 0x0d0c0908_05040100), (5, 0x0f0e0b0a_07060302)]),
        ("vld2.16 {d16,d17,d18,d19},[r1:256],r2", 0xf4610372, 64, &[(16, 0x0d0c0908_05040100), (17, 0x1d1c1918_15141110), (18, 0x0f0e0b0a_07060302), (19, 0x1f1e1b1a_17161312)]),
        ("vld3.16 {d3,d4,d5},[r1:64]!", 0xf421345d, 24, &[(3, 0x13120d0c_07060100), (4, 0x15140f0e_09080302), (5, 0x17161110_0b0a0504)]),
        ("vld3.16 {d3,d5,d7},[r1],r2", 0xf4213542, 64, &[(3, 0x13120d0c_07060100), (5, 0x15140f0e_09080302), (7, 0x17161110_0b0a0504)]),
        ("vld4.16 {d3,d4,d5,d6},[r1:256]!", 0xf421307d, 32, &[(3, 0x19181110_09080100), (4, 0x1b1a1312_0b0a0302), (5, 0x1d1c1514_0d0c0504), (6, 0x1f1e1716_0f0e0706)]),
        ("vld4.16 {d25,d27,d29,d31},[r1]", 0xf461914f, 0, &[(25, 0x19181110_09080100), (27, 0x1b1a1312_0b0a0302), (29, 0x1d1c1514_0d0c0504), (31, 0x1f1e1716_0f0e0706)]),
        ("vld2.32 {d3,d4},[r1:128]", 0xf42138af, 0, &[(3, 0x0b0a0908_03020100), (4, 0x0f0e0d0c_07060504)]),
        ("vld2.32 {d3,d5},[r1]!", 0xf421398d, 16, &[(3, 0x0b0a0908_03020100), (5, 0x0f0e0d0c_07060504)]),
        ("vld2.32 {d16,d17,d18,d19},[r1:256],r2", 0xf46103b2, 64, &[(16, 0x0b0a0908_03020100), (17, 0x1b1a1918_13121110), (18, 0x0f0e0d0c_07060504), (19, 0x1f1e1d1c_17161514)]),
        ("vld3.32 {d3,d4,d5},[r1:64]!", 0xf421349d, 24, &[(3, 0x0f0e0d0c_03020100), (4, 0x13121110_07060504), (5, 0x17161514_0b0a0908)]),
        ("vld3.32 {d3,d5,d7},[r1],r2", 0xf4213582, 64, &[(3, 0x0f0e0d0c_03020100), (5, 0x13121110_07060504), (7, 0x17161514_0b0a0908)]),
        ("vld4.32 {d3,d4,d5,d6},[r1:256]!", 0xf42130bd, 32, &[(3, 0x13121110_03020100), (4, 0x17161514_07060504), (5, 0x1b1a1918_0b0a0908), (6, 0x1f1e1d1c_0f0e0d0c)]),
        ("vld4.32 {d25,d27,d29,d31},[r1]", 0xf461918f, 0, &[(25, 0x13121110_03020100), (27, 0x17161514_07060504), (29, 0x1b1a1918_0b0a0908), (31, 0x1f1e1d1c_0f0e0d0c)]),
        ("vld1.8 {d3[5]},[r1]!", 0xf4a130ad, 1, &[(3, 0xeeee00ee_eeeeeeee)]),
        ("vld1.16 {d3[0]},[r1:16]!", 0xf4a1341d, 2, &[(3, 0xeeeeeeee_eeee0100)]),
        ("vld1.16 {d3[2]},[r1:16]!", 0xf4a1349d, 2, &[(3, 0xeeee0100_eeeeeeee)]),
        ("vld1.32 {d3[1]},[r1:32]!", 0xf4a138bd, 4, &[(3, 0x03020100_eeeeeeee)]),
        ("vld2.8 {d3[5],d4[5]},[r1:16]!", 0xf4a131bd, 2, &[(3, 0xeeee00ee_eeeeeeee), (4, 0xeeee01ee_eeeeeeee)]),
        ("vld2.16 {d3[0],d4[0]},[r1:32]!", 0xf4a1351d, 4, &[(3, 0xeeeeeeee_eeee0100), (4, 0xeeeeeeee_eeee0302)]),
        ("vld2.16 {d3[2],d4[2]},[r1:32]!", 0xf4a1359d, 4, &[(3, 0xeeee0100_eeeeeeee), (4, 0xeeee0302_eeeeeeee)]),
        ("vld2.16 {d3[2],d5[2]},[r1],r2", 0xf4a135a2, 64, &[(3, 0xeeee0100_eeeeeeee), (5, 0xeeee0302_eeeeeeee)]),
        ("vld2.32 {d3[1],d4[1]},[r1:64]!", 0xf4a1399d, 8, &[(3, 0x03020100_eeeeeeee), (4, 0x07060504_eeeeeeee)]),
        ("vld2.32 {d3[1],d5[1]},[r1],r2", 0xf4a139c2, 64, &[(3, 0x03020100_eeeeeeee), (5, 0x07060504_eeeeeeee)]),
        ("vld3.8 {d3[5],d4[5],d5[5]},[r1]!", 0xf4a132ad, 3, &[(3, 0xeeee00ee_eeeeeeee), (4, 0xeeee01ee_eeeeeeee), (5, 0xeeee02ee_eeeeeeee)]),
        ("vld3.16 {d3[0],d4[0],d5[0]},[r1]!", 0xf4a1360d, 6, &[(3, 0xeeeeeeee_eeee0100), (4, 0xeeeeeeee_eeee0302), (5, 0xeeeeeeee_eeee0504)]),
        ("vld3.16 {d3[2],d4[2],d5[2]},[r1]!", 0xf4a1368d, 6, &[(3, 0xeeee0100_eeeeeeee), (4, 0xeeee0302_eeeeeeee), (5, 0xeeee0504_eeeeeeee)]),
        ("vld3.16 {d3[2],d5[2],d7[2]},[r1],r2", 0xf4a136a2, 64, &[(3, 0xeeee0100_eeeeeeee), (5, 0xeeee0302_eeeeeeee), (7, 0xeeee0504_eeeeeeee)]),
        ("vld3.32 {d3[1],d4[1],d5[1]},[r1]!", 0xf4a13a8d, 12, &[(3, 0x03020100_eeeeeeee), (4, 0x07060504_eeeeeeee), (5, 0x0b0a0908_eeeeeeee)]),
        ("vld3.32 {d3[1],d5[1],d7[1]},[r1],r2", 0xf4a13ac2, 64, &[(3, 0x03020100_eeeeeeee), (5, 0x07060504_eeeeeeee), (7, 0x0b0a0908_eeeeeeee)]),
        ("vld4.8 {d3[5],d4[5],d5[5],d6[5]},[r1:32]!", 0xf4a133bd, 4, &[(3, 0xeeee00ee_eeeeeeee), (4, 0xeeee01ee_eeeeeeee), (5, 0xeeee02ee_eeeeeeee), (6, 0xeeee03ee_eeeeeeee)]),
        ("vld4.16 {d3[0],d4[0],d5[0],d6[0]},[r1:64]!", 0xf4a1371d, 8, &[(3, 0xeeeeeeee_eeee0100), (4, 0xeeeeeeee_eeee0302), (5, 0xeeeeeeee_eeee0504), (6, 0xeeeeeeee_eeee0706)]),
        ("vld4.16 {d3[2],d4[2],d5[2],d6[2]},[r1:64]!", 0xf4a1379d, 8, &[(3, 0xeeee0100_eeeeeeee), (4, 0xeeee0302_eeeeeeee), (5, 0xeeee0504_eeeeeeee), (6, 0xeeee0706_eeeeeeee)]),
        ("vld4.16 {d3[2],d5[2],d7[2],d9[2]},[r1],r2", 0xf4a137a2, 64, &[(3, 0xeeee0100_eeeeeeee), (5, 0xeeee0302_eeeeeeee), (7, 0xeeee0504_eeeeeeee), (9, 0xeeee0706_eeeeeeee)]),
        ("vld4.32 {d3[1],d4[1],d5[1],d6[1]},[r1:128]!", 0xf4a13bad, 16, &[(3, 0x03020100_eeeeeeee), (4, 0x07060504_eeeeeeee), (5, 0x0b0a0908_eeeeeeee), (6, 0x0f0e0d0c_eeeeeeee)]),
        ("vld4.32 {d3[1],d5[1],d7[1],d9[1]},[r1],r2", 0xf4a13bc2, 64, &[(3, 0x03020100_eeeeeeee), (5, 0x07060504_eeeeeeee), (7, 0x0b0a0908_eeeeeeee), (9, 0x0f0e0d0c_eeeeeeee)]),
        ("vld1.8 {d3[]},[r1]!", 0xf4a13c0d, 1, &[(3, 0x00000000_00000000)]),
        ("vld1.8 {d3[],d4[]},[r1]", 0xf4a13c2f, 0, &[(3, 0x00000000_00000000), (4, 0x00000000_00000000)]),
        ("vld2.8 {d3[],d4[]},[r1:16]!", 0xf4a13d1d, 2, &[(3, 0x00000000_00000000), (4, 0x01010101_01010101)]),
        ("vld2.8 {d3[],d5[]},[r1]", 0xf4a13d2f, 0, &[(3, 0x00000000_00000000), (5, 0x01010101_01010101)]),
        ("vld3.8 {d3[],d4[],d5[]},[r1]!", 0xf4a13e0d, 3, &[(3, 0x00000000_00000000), (4, 0x01010101_01010101), (5, 0x02020202_02020202)]),
        ("vld3.8 {d3[],d5[],d7[]},[r1]", 0xf4a13e2f, 0, &[(3, 0x00000000_00000000), (5, 0x01010101_01010101), (7, 0x02020202_02020202)]),
        ("vld4.8 {d3[],d4[],d5[],d6[]},[r1:32]!", 0xf4a13f1d, 4, &[(3, 0x00000000_00000000), (4, 0x01010101_01010101), (5, 0x02020202_02020202), (6, 0x03030303_03030303)]),
        ("vld4.8 {d3[],d5[],d7[],d9[]},[r1]", 0xf4a13f2f, 0, &[(3, 0x00000000_00000000), (5, 0x01010101_01010101), (7, 0x02020202_02020202), (9, 0x03030303_03030303)]),
        ("vld1.16 {d3[]},[r1:16]!", 0xf4a13c5d, 2, &[(3, 0x01000100_01000100)]),
        ("vld1.16 {d3[],d4[]},[r1]", 0xf4a13c6f, 0, &[(3, 0x01000100_01000100), (4, 0x01000100_01000100)]),
        ("vld2.16 {d3[],d4[]},[r1:32]!", 0xf4a13d5d, 4, &[(3, 0x01000100_01000100), (4, 0x03020302_03020302)]),
        ("vld2.16 {d3[],d5[]},[r1]", 0xf4a13d6f, 0, &[(3, 0x01000100_01000100), (5, 0x03020302_03020302)]),
        ("vld3.16 {d3[],d4[],d5[]},[r1]!", 0xf4a13e4d, 6, &[(3, 0x01000100_01000100), (4, 0x03020302_03020302), (5, 0x05040504_05040504)]),
        ("vld3.16 {d3[],d5[],d7[]},[r1]", 0xf4a13e6f, 0, &[(3, 0x01000100_01000100), (5, 0x03020302_03020302), (7, 0x05040504_05040504)]),
        ("vld4.16 {d3[],d4[],d5[],d6[]},[r1:64]!", 0xf4a13f5d, 8, &[(3, 0x01000100_01000100), (4, 0x03020302_03020302), (5, 0x05040504_05040504), (6, 0x07060706_07060706)]),
        ("vld4.16 {d3[],d5[],d7[],d9[]},[r1]", 0xf4a13f6f, 0, &[(3, 0x01000100_01000100), (5, 0x03020302_03020302), (7, 0x05040504_05040504), (9, 0x07060706_07060706)]),
        ("vld1.32 {d3[]},[r1:32]!", 0xf4a13c9d, 4, &[(3, 0x03020100_03020100)]),
        ("vld1.32 {d3[],d4[]},[r1]", 0xf4a13caf, 0, &[(3, 0x03020100_03020100), (4, 0x03020100_03020100)]),
        ("vld2.32 {d3[],d4[]},[r1:64]!", 0xf4a13d9d, 8, &[(3, 0x03020100_03020100), (4, 0x07060504_07060504)]),
        ("vld2.32 {d3[],d5[]},[r1]", 0xf4a13daf, 0, &[(3, 0x03020100_03020100), (5, 0x07060504_07060504)]),
        ("vld3.32 {d3[],d4[],d5[]},[r1]!", 0xf4a13e8d, 12, &[(3, 0x03020100_03020100), (4, 0x07060504_07060504), (5, 0x0b0a0908_0b0a0908)]),
        ("vld3.32 {d3[],d5[],d7[]},[r1]", 0xf4a13eaf, 0, &[(3, 0x03020100_03020100), (5, 0x07060504_07060504), (7, 0x0b0a0908_0b0a0908)]),
        ("vld4.32 {d3[],d4[],d5[],d6[]},[r1:128]!", 0xf4a13fdd, 16, &[(3, 0x03020100_03020100), (4, 0x07060504_07060504), (5, 0x0b0a0908_0b0a0908), (6, 0x0f0e0d0c_0f0e0d0c)]),
        ("vld4.32 {d3[],d5[],d7[],d9[]},[r1]", 0xf4a13faf, 0, &[(3, 0x03020100_03020100), (5, 0x07060504_07060504), (7, 0x0b0a0908_0b0a0908), (9, 0x0f0e0d0c_0f0e0d0c)]),
    ];
    const STORES: &[(&str, u32, u32, &[u64])] = &[
        ("vst1.8 {d3},[r1]", 0xf401370f, 0, &[0x1f1e1d1c_1b1a1918]),
        ("vst1.16 {d3},[r1:64]", 0xf401375f, 0, &[0x1f1e1d1c_1b1a1918]),
        ("vst1.32 {d3},[r1]", 0xf401378f, 0, &[0x1f1e1d1c_1b1a1918]),
        ("vst1.64 {d3},[r1:64]", 0xf40137df, 0, &[0x1f1e1d1c_1b1a1918]),
        ("vst1.8 {d3,d4},[r1:128]!", 0xf4013a2d, 16, &[0x1f1e1d1c_1b1a1918, 0x27262524_23222120]),
        ("vst1.16 {d3,d4,d5},[r1:64],r2", 0xf4013652, 64, &[0x1f1e1d1c_1b1a1918, 0x27262524_23222120, 0x2f2e2d2c_2b2a2928]),
        ("vst1.64 {d3,d4,d5,d6},[r1:256]!", 0xf40132fd, 32, &[0x1f1e1d1c_1b1a1918, 0x27262524_23222120, 0x2f2e2d2c_2b2a2928, 0x37363534_33323130]),
        ("vst2.8 {d3,d4},[r1:128]", 0xf401382f, 0, &[0x231b221a_21192018, 0x271f261e_251d241c]),
        ("vst2.8 {d3,d5},[r1]!", 0xf401390d, 16, &[0x2b1b2a1a_29192818, 0x2f1f2e1e_2d1d2c1c]),
        ("vst2.8 {d16,d17,d18,d19},[r1:256],r2", 0xf4410332, 64, &[0x93839282_91819080, 0x97879686_95859484, 0x9b8b9a8a_99899888, 0x9f8f9e8e_9d8d9c8c]),
        ("vst3.8 {d3,d4,d5},[r1:64]!", 0xf401341d, 24, &[0x221a2921_19282018, 0x1d2c241c_2b231b2a, 0x2f271f2e_261e2d25]),
        ("vst3.8 {d3,d5,d7},[r1],r2", 0xf4013502, 64, &[0x2a1a3929_19382818, 0x1d3c2c1c_3b2b1b3a, 0x3f2f1f3e_2e1e3d2d]),
        ("vst4.8 {d3,d4,d5,d6},[r1:256]!", 0xf401303d, 32, &[0x31292119_30282018, 0x332b231b_322a221a, 0x352d251d_342c241c, 0x372f271f_362e261e]),
        ("vst4.8 {d25,d27,d29,d31},[r1]", 0xf441910f, 0, &[0xf9e9d9c9_f8e8d8c8, 0xfbebdbcb_faeadaca, 0xfdedddcd_fcecdccc, 0xffefdfcf_feeedece]),
        ("vst2.16 {d3,d4},[r1:128]", 0xf401386f, 0, &[0x23221b1a_21201918, 0x27261f1e_25241d1c]),
        ("vst2.16 {d3,d5},[r1]!", 0xf401394d, 16, &[0x2b2a1b1a_29281918, 0x2f2e1f1e_2d2c1d1c]),
        ("vst2.16 {d16,d17,d18,d19},[r1:256],r2", 0xf4410372, 64, &[0x93928382_91908180, 0x97968786_95948584, 0x9b9a8b8a_99988988, 0x9f9e8f8e_9d9c8d8c]),
        ("vst3.16 {d3,d4,d5},[r1:64]!", 0xf401345d, 24, &[0x1b1a2928_21201918, 0x25241d1c_2b2a2322, 0x2f2e2726_1f1e2d2c]),
        ("vst3.16 {d3,d5,d7},[r1],r2", 0xf4013542, 64, &[0x1b1a3938_29281918, 0x2d2c1d1c_3b3a2b2a, 0x3f3e2f2e_1f1e3d3c]),
        ("vst4.16 {d3,d4,d5,d6},[r1:256]!", 0xf401307d, 32, &[0x31302928_21201918, 0x33322b2a_23221b1a, 0x35342d2c_25241d1c, 0x37362f2e_27261f1e]),
        ("vst4.16 {d25,d27,d29,d31},[r1]", 0xf441914f, 0, &[0xf9f8e9e8_d9d8c9c8, 0xfbfaebea_dbdacbca, 0xfdfcedec_dddccdcc, 0xfffeefee_dfdecfce]),
        ("vst2.32 {d3,d4},[r1:128]", 0xf40138af, 0, &[0x23222120_1b1a1918, 0x27262524_1f1e1d1c]),
        ("vst2.32 {d3,d5},[r1]!", 0xf401398d, 16, &[0x2b2a2928_1b1a1918, 0x2f2e2d2c_1f1e1d1c]),
        ("vst2.32 {d16,d17,d18,d19},[r1:256],r2", 0xf44103b2, 64, &[0x93929190_83828180, 0x97969594_87868584, 0x9b9a9998_8b8a8988, 0x9f9e9d9c_8f8e8d8c]),
        ("vst3.32 {d3,d4,d5},[r1:64]!", 0xf401349d, 24, &[0x23222120_1b1a1918, 0x1f1e1d1c_2b2a2928, 0x2f2e2d2c_27262524]),
        ("vst3.32 {d3,d5,d7},[r1],r2", 0xf4013582, 64, &[0x2b2a2928_1b1a1918, 0x1f1e1d1c_3b3a3938, 0x3f3e3d3c_2f2e2d2c]),
        ("vst4.32 {d3,d4,d5,d6},[r1:256]!", 0xf40130bd, 32, &[0x23222120_1b1a1918, 0x33323130_2b2a2928, 0x27262524_1f1e1d1c, 0x37363534_2f2e2d2c]),
        ("vst4.32 {d25,d27,d29,d31},[r1]", 0xf441918f, 0, &[0xdbdad9d8_cbcac9c8, 0xfbfaf9f8_ebeae9e8, 0xdfdedddc_cfcecdcc, 0xfffefdfc_efeeedec]),
        ("vst1.8 {d3[5]},[r1]!", 0xf48130ad, 1, &[0x00000000_0000001d]),
        ("vst1.16 {d3[0]},[r1:16]!", 0xf481341d, 2, &[0x00000000_00001918]),
        ("vst1.16 {d3[2]},[r1:16]!", 0xf481349d, 2, &[0x00000000_00001d1c]),
        ("vst1.32 {d3[1]},[r1:32]!", 0xf48138bd, 4, &[0x00000000_1f1e1d1c]),
        ("vst2.8 {d3[5],d4[5]},[r1:16]!", 0xf48131bd, 2, &[0x00000000_0000251d]),
        ("vst2.16 {d3[0],d4[0]},[r1:32]!", 0xf481351d, 4, &[0x00000000_21201918]),
        ("vst2.16 {d3[2],d4[2]},[r1:32]!", 0xf481359d, 4, &[0x00000000_25241d1c]),
        ("vst2.16 {d3[2],d5[2]},[r1],r2", 0xf48135a2, 64, &[0x00000000_2d2c1d1c]),
        ("vst2.32 {d3[1],d4[1]},[r1:64]!", 0xf481399d, 8, &[0x27262524_1f1e1d1c]),
        ("vst2.32 {d3[1],d5[1]},[r1],r2", 0xf48139c2, 64, &[0x2f2e2d2c_1f1e1d1c]),
        ("vst3.8 {d3[5],d4[5],d5[5]},[r1]!", 0xf48132ad, 3, &[0x00000000_002d251d]),
        ("vst3.16 {d3[0],d4[0],d5[0]},[r1]!", 0xf481360d, 6, &[0x00002928_21201918]),
        ("vst3.16 {d3[2],d4[2],d5[2]},[r1]!", 0xf481368d, 6, &[0x00002d2c_25241d1c]),
        ("vst3.16 {d3[2],d5[2],d7[2]},[r1],r2", 0xf48136a2, 64, &[0x00003d3c_2d2c1d1c]),
        ("vst3.32 {d3[1],d4[1],d5[1]},[r1]!", 0xf4813a8d, 12, &[0x27262524_1f1e1d1c, 0x00000000_2f2e2d2c]),
        ("vst3.32 {d3[1],d5[1],d7[1]},[r1],r2", 0xf4813ac2, 64, &[0x2f2e2d2c_1f1e1d1c, 0x00000000_3f3e3d3c]),
        ("vst4.8 {d3[5],d4[5],d5[5],d6[5]},[r1:32]!", 0xf48133bd, 4, &[0x00000000_352d251d]),
        ("vst4.16 {d3[0],d4[0],d5[0],d6[0]},[r1:64]!", 0xf481371d, 8, &[0x31302928_21201918]),
        ("vst4.16 {d3[2],d4[2],d5[2],d6[2]},[r1:64]!", 0xf481379d, 8, &[0x35342d2c_25241d1c]),
        ("vst4.16 {d3[2],d5[2],d7[2],d9[2]},[r1],r2", 0xf48137a2, 64, &[0x4d4c3d3c_2d2c1d1c]),
        ("vst4.32 {d3[1],d4[1],d5[1],d6[1]},[r1:128]!", 0xf4813bad, 16, &[0x27262524_1f1e1d1c, 0x37363534_2f2e2d2c]),
        ("vst4.32 {d3[1],d5[1],d7[1],d9[1]},[r1],r2", 0xf4813bc2, 64, &[0x2f2e2d2c_1f1e1d1c, 0x4f4e4d4c_3f3e3d3c]),
    ];
}
