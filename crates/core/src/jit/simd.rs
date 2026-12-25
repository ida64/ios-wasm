//! Lowers VFP and Advanced SIMD instructions (A32 encodings) to the IR.
//!
//! WebAssembly arithmetic rounds to nearest, keeps subnormals, leaves NaN payloads open and has no
//! exception flags. A result is therefore used only when none of that can be seen: operands and
//! results are zero or normal and finite, and FPSCR.IXC, the one cumulative flag ordinary
//! arithmetic raises, is already set. The same goes for lane saturation and FPSCR.QC. Anything else
//! fails a guard and runs in the interpreter, which also sets the flag that lets later blocks pass.
//!
//! `cpu::vfp` and `cpu::neon` define correct behaviour, including which encodings are undefined.
use super::ir::{Bin, Lane, Mem, Un, Val};
use super::translate::Builder;

const IXC: u32 = 1 << 4;
const QC_BIT: u32 = 27;
const RMODE: u32 = 3 << 22;
const LEN: u32 = 7 << 16;

/// What the straight-line code so far has proven. Reset at every label, around conditional
/// instructions, and when anything else writes an FP register or FPSCR.
#[derive(Clone, Copy, Default)]
pub struct Facts {
    /// Bit `n`: word `n` of the register file (S`n`, or half of D`n/2`) is an f32 that is neither subnormal nor NaN.
    single: u64,
    /// Bit `n`: D`n` is an f64 that is neither subnormal nor NaN.
    double: u32,
    /// FPSCR.IXC is set.
    inexact: bool,
}

/// Lowers `insn`, whose condition the caller handles. When the result is `false` nothing but unused
/// values and guards has been added, and the interpreter must run the instruction.
pub fn translate(b: &mut Builder, insn: u32, thumb: bool, pc: u32) -> bool {
    let facts = b.facts;
    let mut l = Lower { b, ok: None, ok4: None, single: 0, double: 0 };
    let done = match insn >> 24 {
        0xf2 | 0xf3 => l.neon(insn),
        0xf4 => l.structures(insn),
        0xec | 0xed if insn >> 9 & 7 == 5 => l.transfer(insn, thumb, pc),
        0xee if insn >> 9 & 7 == 5 => l.scalar(insn),
        _ => None,
    };
    if done.is_none() { b.facts = facts }
    done.is_some()
}

/// A floating-point format and the instructions that work on it.
struct Format {
    fraction: u32,
    /// Smallest normal number and infinity, shifted left by one.
    normal: u64, infinity: u64,
    shl: Bin, sub: Bin, lt: Bin, ge: Bin, eq: Bin, and: Bin, or: Bin,
    feq: Bin, arith: [Bin; 4], sqrt: Un,
}
/// Four single-precision lanes; checks give lane masks.
const LANES: Format = Format {
    fraction: 23, normal: 0x0100_0000, infinity: 0xff00_0000,
    shl: Bin::I32x4Shl, sub: Bin::I32x4Sub, lt: Bin::I32x4LtU, ge: Bin::I32x4GeU, eq: Bin::I32x4Eq,
    and: Bin::V128And, or: Bin::V128Or, feq: Bin::F32x4Eq,
    arith: [Bin::F32x4Add, Bin::F32x4Sub, Bin::F32x4Mul, Bin::F32x4Div], sqrt: Un::F32x4Sqrt,
};
const SINGLE: Format = Format {
    fraction: 23, normal: 0x0100_0000, infinity: 0xff00_0000,
    shl: Bin::I32Shl, sub: Bin::I32Sub, lt: Bin::I32LtU, ge: Bin::I32GeU, eq: Bin::I32Eq,
    and: Bin::I32And, or: Bin::I32Or, feq: Bin::F32Eq,
    arith: [Bin::F32Add, Bin::F32Sub, Bin::F32Mul, Bin::F32Div], sqrt: Un::F32Sqrt,
};
const DOUBLE: Format = Format {
    fraction: 52, normal: 1 << 53, infinity: 0x7ff << 53,
    shl: Bin::I64Shl, sub: Bin::I64Sub, lt: Bin::I64LtU, ge: Bin::I64GeU, eq: Bin::I64Eq,
    and: Bin::I32And, or: Bin::I32Or, feq: Bin::F64Eq,
    arith: [Bin::F64Add, Bin::F64Sub, Bin::F64Mul, Bin::F64Div], sqrt: Un::F64Sqrt,
};
impl Format {
    fn double(&self) -> bool { self.fraction == 52 }
    fn vector(&self) -> bool { matches!(self.shl, Bin::I32x4Shl) }
}
const ADD: usize = 0;
const SUB: usize = 1;
const MUL: usize = 2;
const DIV: usize = 3;

/// A floating-point value, and whether it is known to be neither subnormal nor NaN.
#[derive(Clone, Copy)]
struct Float { v: Val, clean: bool }

#[derive(Clone, Copy, PartialEq)]
enum Saturate { Signed, Unsigned, SignedToUnsigned }

// Instructions by lane size.
const ADDS: [Bin; 4] = [Bin::I8x16Add, Bin::I16x8Add, Bin::I32x4Add, Bin::I64x2Add];
const SUBS: [Bin; 4] = [Bin::I8x16Sub, Bin::I16x8Sub, Bin::I32x4Sub, Bin::I64x2Sub];
const SHL: [Bin; 4] = [Bin::I8x16Shl, Bin::I16x8Shl, Bin::I32x4Shl, Bin::I64x2Shl];
const SHR: [[Bin; 4]; 2] = [
    [Bin::I8x16ShrS, Bin::I16x8ShrS, Bin::I32x4ShrS, Bin::I64x2ShrS],
    [Bin::I8x16ShrU, Bin::I16x8ShrU, Bin::I32x4ShrU, Bin::I64x2ShrU],
];
const EQ: [Bin; 4] = [Bin::I8x16Eq, Bin::I16x8Eq, Bin::I32x4Eq, Bin::I64x2Eq];
const NE: [Bin; 4] = [Bin::I8x16Ne, Bin::I16x8Ne, Bin::I32x4Ne, Bin::I64x2Ne];
// Signed, then unsigned.
const GT: [[Bin; 3]; 2] = [[Bin::I8x16GtS, Bin::I16x8GtS, Bin::I32x4GtS], [Bin::I8x16GtU, Bin::I16x8GtU, Bin::I32x4GtU]];
const GE: [[Bin; 3]; 2] = [[Bin::I8x16GeS, Bin::I16x8GeS, Bin::I32x4GeS], [Bin::I8x16GeU, Bin::I16x8GeU, Bin::I32x4GeU]];
const MIN: [[Bin; 3]; 2] = [[Bin::I8x16MinS, Bin::I16x8MinS, Bin::I32x4MinS], [Bin::I8x16MinU, Bin::I16x8MinU, Bin::I32x4MinU]];
const MAX: [[Bin; 3]; 2] = [[Bin::I8x16MaxS, Bin::I16x8MaxS, Bin::I32x4MaxS], [Bin::I8x16MaxU, Bin::I16x8MaxU, Bin::I32x4MaxU]];
const ADD_SAT: [[Bin; 2]; 2] = [[Bin::I8x16AddSatS, Bin::I16x8AddSatS], [Bin::I8x16AddSatU, Bin::I16x8AddSatU]];
const SUB_SAT: [[Bin; 2]; 2] = [[Bin::I8x16SubSatS, Bin::I16x8SubSatS], [Bin::I8x16SubSatU, Bin::I16x8SubSatU]];
const ABS: [Un; 3] = [Un::I8x16Abs, Un::I16x8Abs, Un::I32x4Abs];
const NEG: [Un; 3] = [Un::I8x16Neg, Un::I16x8Neg, Un::I32x4Neg];
const WIDEN: [[Un; 3]; 2] = [
    [Un::I16x8ExtendLowI8x16S, Un::I32x4ExtendLowI16x8S, Un::I64x2ExtendLowI32x4S],
    [Un::I16x8ExtendLowI8x16U, Un::I32x4ExtendLowI16x8U, Un::I64x2ExtendLowI32x4U],
];
const LONG_MUL: [[Bin; 3]; 2] = [
    [Bin::I16x8ExtmulLowI8x16S, Bin::I32x4ExtmulLowI16x8S, Bin::I64x2ExtmulLowI32x4S],
    [Bin::I16x8ExtmulLowI8x16U, Bin::I32x4ExtmulLowI16x8U, Bin::I64x2ExtmulLowI32x4U],
];
const PAIRWISE: [[Un; 2]; 2] = [
    [Un::I16x8ExtaddPairwiseI8x16S, Un::I32x4ExtaddPairwiseI16x8S],
    [Un::I16x8ExtaddPairwiseI8x16U, Un::I32x4ExtaddPairwiseI16x8U],
];

fn bit(insn: u32, n: u32) -> bool { insn >> n & 1 != 0 }
/// Refuses the instruction unless `c` holds.
fn need(c: bool) -> Option<()> { c.then_some(()) }
/// D register numbers of an encoding.
fn vd(i: u32) -> u32 { i >> 12 & 15 | i >> 18 & 16 }
fn vn(i: u32) -> u32 { i >> 16 & 15 | i >> 3 & 16 }
fn vm(i: u32) -> u32 { i & 15 | i >> 1 & 16 }
/// `Facts::single` bits of a D or Q register.
fn words(q: bool, d: u32) -> u64 { (if q { 15 } else { 3 }) << (2 * d) }
/// Repeats the low `8 << size` bits of `v` over a vector.
fn repeat(size: usize, v: u64) -> [u8; 16] { std::array::from_fn(|i| (v >> (i % (1 << size) * 8)) as u8) }
/// Shuffle taking lane `f(i)` of the 32-byte concatenation for lane `i`.
fn lanes(size: usize, f: impl Fn(usize) -> usize) -> [u8; 16] {
    std::array::from_fn(|i| (f(i >> size) << size | i & ((1 << size) - 1)) as u8)
}

struct Lower<'a> {
    b: &'a mut Builder,
    /// Conditions (an i32, and a vector of 32-bit lane masks) the instruction still has to check.
    ok: Option<Val>,
    ok4: Option<Val>,
    /// Float operands, as in `Facts`. Whatever checks them rejects subnormal numbers and NaNs.
    single: u64,
    double: u32,
}

impl Lower<'_> {
    fn un(&mut self, op: Un, a: Val) -> Val { self.b.un(op, a) }
    fn bin(&mut self, op: Bin, a: Val, b: Val) -> Val { self.b.bin(op, a, b) }
    /// `op` with an i32 constant.
    fn bini(&mut self, op: Bin, a: Val, b: u32) -> Val { let b = self.b.i32(b); self.b.bin(op, a, b) }
    /// Vector with every `8 << size` bit lane equal to `v`.
    fn rep(&mut self, size: usize, v: u64) -> Val { self.b.v128(repeat(size, v)) }
    fn and(&mut self, a: Val, b: Val) -> Val { self.bin(Bin::V128And, a, b) }
    fn or(&mut self, a: Val, b: Val) -> Val { self.bin(Bin::V128Or, a, b) }
    fn xor(&mut self, a: Val, b: Val) -> Val { self.bin(Bin::V128Xor, a, b) }
    fn not(&mut self, a: Val) -> Val { self.un(Un::V128Not, a) }
    fn add(&mut self, size: usize, a: Val, b: Val) -> Val { self.bin(ADDS[size], a, b) }
    fn sub(&mut self, size: usize, a: Val, b: Val) -> Val { self.bin(SUBS[size], a, b) }
    fn shl(&mut self, size: usize, a: Val, n: u32) -> Val { if n == 0 { a } else { self.bini(SHL[size], a, n) } }
    /// Right shift by up to the lane width.
    fn shr(&mut self, size: usize, unsigned: bool, a: Val, n: u32) -> Val {
        let bits = 8 << size;
        if n == 0 { return a }
        if n == bits && unsigned { return self.rep(3, 0) }
        self.bini(SHR[unsigned as usize][size], a, n.min(bits - 1))
    }
    /// Right shift rounding half up; `n` is at least 1.
    fn shr_round(&mut self, size: usize, unsigned: bool, a: Val, n: u32) -> Val {
        let (q, r, one) = (self.shr(size, unsigned, a, n), self.shr(size, true, a, n - 1), self.rep(size, 1));
        let r = self.and(r, one);
        self.add(size, q, r)
    }
    /// Lane masks of `a != 0`.
    fn nonzero(&mut self, size: usize, a: Val) -> Val { let z = self.rep(3, 0); self.bin(NE[size], a, z) }
    fn shuffle(&mut self, size: usize, a: Val, b: Val, f: impl Fn(usize) -> usize) -> Val {
        self.b.shuffle(lanes(size, f), a, b)
    }
    /// Even-numbered lanes of `a`, then of `b`.
    fn evens(&mut self, size: usize, a: Val, b: Val) -> Val { self.shuffle(size, a, b, |i| 2 * i) }
    fn odds(&mut self, size: usize, a: Val, b: Val) -> Val { self.shuffle(size, a, b, |i| 2 * i + 1) }
    /// Even and odd lanes of the low halves of `a` and `b`, each in a low half.
    fn halves(&mut self, size: usize, a: Val, b: Val) -> (Val, Val) {
        let n = 8 >> size;
        let at = move |i: usize| if i % n * 2 < n { i % n * 2 } else { i % n * 2 + n };
        (self.shuffle(size, a, b, at), self.shuffle(size, a, b, move |i| at(i) + 1))
    }
    fn mul(&mut self, size: usize, a: Val, b: Val) -> Val {
        match size {
            0 => {
                let (low, high) = (self.rep(1, 0xff), self.rep(1, 0xff00));
                let e = self.bin(Bin::I16x8Mul, a, b);
                let (x, y) = (self.shr(1, true, a, 8), self.and(b, high));
                let (e, o) = (self.and(e, low), self.bin(Bin::I16x8Mul, x, y));
                self.or(e, o)
            }
            1 => self.bin(Bin::I16x8Mul, a, b),
            _ => self.bin(Bin::I32x4Mul, a, b),
        }
    }

    // Registers. A D operand is repeated in both halves, so checks over all lanes stay exact; only
    // the low half of a D result counts.

    fn get(&mut self, q: bool, n: u32) -> Val {
        if q { return self.b.q(n / 2) }
        let d = self.b.d(n);
        self.un(Un::I64x2Splat, d)
    }
    fn put(&mut self, q: bool, n: u32, v: Val) {
        if q { self.forget(n, 2); return self.b.set_q(n / 2, v) }
        let v = self.b.extract(Lane::I64x2, 0, v);
        self.put_d(n, v);
    }
    fn put_d(&mut self, n: u32, v: Val) {
        self.forget(n, 1);
        self.b.set_d(n, v);
    }
    /// Drops what is known about `count` D registers.
    fn forget(&mut self, d: u32, count: u32) {
        self.b.facts.single &= !(((1 << (2 * count)) - 1) << (2 * d));
        self.b.facts.double &= !(((1 << count) - 1) << d);
    }
    /// D registers `lo` and `hi` as one vector.
    fn pair(&mut self, lo: u32, hi: u32) -> Val {
        if lo % 2 == 0 && hi == lo + 1 { return self.b.q(lo / 2) }
        let (a, b) = (self.get(false, lo), self.b.d(hi));
        self.b.replace(Lane::I64x2, 1, a, b)
    }
    fn put_pair(&mut self, lo: u32, hi: u32, v: Val) {
        if lo % 2 == 0 && hi == lo + 1 { return self.put(true, lo, v) }
        let (a, b) = (self.b.extract(Lane::I64x2, 0, v), self.b.extract(Lane::I64x2, 1, v));
        self.put_d(lo, a);
        self.put_d(hi, b);
    }
    /// Lane `lane` of D`d`, extended to an i32.
    fn lane(&mut self, size: usize, unsigned: bool, d: u32, lane: u32) -> Val {
        let q = self.b.q(d / 2);
        let kind = match (size, unsigned) {
            (0, false) => Lane::I8x16S, (0, true) => Lane::I8x16U,
            (1, false) => Lane::I16x8S, (1, true) => Lane::I16x8U,
            _ => Lane::I32x4,
        };
        self.b.extract(kind, (lane + (d % 2) * (8 >> size)) as u8, q)
    }
    fn put_lane(&mut self, size: usize, d: u32, lane: u32, v: Val) {
        let q = self.b.q(d / 2);
        let kind = [Lane::I8x16U, Lane::I16x8U, Lane::I32x4][size];
        let q = self.b.replace(kind, (lane + (d % 2) * (8 >> size)) as u8, q, v);
        self.forget(d, 1);
        self.b.set_q(d / 2, q);
    }

    // Checks

    fn require(&mut self, c: Val) {
        self.ok = Some(match self.ok { Some(ok) => self.bin(Bin::I32And, ok, c), None => c });
    }
    fn require4(&mut self, c: Val) {
        self.ok4 = Some(match self.ok4 { Some(ok) => self.and(ok, c), None => c });
    }
    fn check(&mut self, f: &Format, c: Val) { if f.vector() { self.require4(c) } else { self.require(c) } }
    /// Emits the collected checks; must come before the instruction's first effect.
    fn guard(&mut self) {
        if let Some(c) = self.ok4.take() { let c = self.un(Un::I32x4AllTrue, c); self.require(c) }
        if let Some(c) = self.ok.take() { self.b.guard(c) }
        self.b.facts.single |= self.single;
        self.b.facts.double |= self.double;
    }
    /// The instruction may be inexact.
    fn inexact(&mut self) {
        if self.b.facts.inexact { return }
        let s = self.b.fpscr();
        let c = self.bini(Bin::I32And, s, IXC);
        self.b.guard(c);
        self.b.facts.inexact = true;
    }
    /// As `inexact`, for VFP instructions, which use the FPSCR rounding mode.
    fn rounds(&mut self) -> Option<()> {
        need(self.b.fpscr_mode() & RMODE == 0)?;
        self.inexact();
        Some(())
    }
    /// Lanes with bits set in `mask` saturated, which sets the sticky FPSCR.QC.
    fn saturated(&mut self, mask: Val) {
        let any = self.un(Un::V128AnyTrue, mask);
        let (none, s) = (self.un(Un::I32Eqz, any), self.b.fpscr());
        let s = self.bini(Bin::I32ShrU, s, QC_BIT);
        let s = self.bini(Bin::I32And, s, 1);
        let c = self.bin(Bin::I32Or, none, s);
        self.require(c);
    }

    // Floating point

    fn constant(&mut self, f: &Format, v: u64) -> Val {
        if f.vector() { self.rep(2, v) } else if f.double() { self.b.i64(v) } else { self.b.i32(v as u32) }
    }
    /// The encoding without its sign, shifted left by one.
    fn magnitude(&mut self, f: &Format, x: Val) -> Val {
        if f.vector() { return self.shl(2, x, 1) }
        let x = self.un(if f.double() { Un::I64ReinterpretF64 } else { Un::I32ReinterpretF32 }, x);
        let one = self.constant(f, 1);
        self.bin(f.shl, x, one)
    }
    /// Requires that `x` is not subnormal.
    fn not_subnormal(&mut self, f: &Format, x: Float) {
        if x.clean { return }
        let (t, one, n) = (self.magnitude(f, x.v), self.constant(f, 1), self.constant(f, f.normal - 1));
        let t = self.bin(f.sub, t, one);
        let c = self.bin(f.ge, t, n);
        self.check(f, c);
    }
    fn not_nan(&mut self, f: &Format, x: Float) {
        if x.clean { return }
        let c = self.bin(f.feq, x.v, x.v);
        self.check(f, c);
    }
    /// Requires a result to be normal, or zero where `zero` says that zero is exact. `strict`
    /// excludes the smallest normal number, which a tiny value may have been rounded up to: the
    /// architecture detects tininess before rounding.
    fn normal_result(&mut self, f: &Format, r: Val, zero: Option<Val>, strict: bool) {
        let (t, k) = (self.magnitude(f, r), strict as u64);
        let (low, span, none) =
            (self.constant(f, f.normal + k), self.constant(f, f.infinity - f.normal - k), self.constant(f, 0));
        let u = self.bin(f.sub, t, low);
        let (normal, mut z) = (self.bin(f.lt, u, span), self.bin(f.eq, t, none));
        if let Some(exact) = zero { z = self.bin(f.and, z, exact) }
        let c = self.bin(f.or, normal, z);
        self.check(f, c);
    }
    /// Lane or scalar test for either zero.
    fn is_zero(&mut self, f: &Format, x: Val) -> Val {
        let zero = if f.vector() { self.rep(3, 0) } else if f.double() { self.b.f64(0) } else { self.b.f32(0) };
        self.bin(f.feq, x, zero)
    }
    /// Infinite and NaN operands need no check of their own, as they never give a normal result;
    /// division by infinity gives a zero that `normal_result` rejects.
    fn arith(&mut self, f: &Format, op: usize, a: Float, b: Float) -> Float {
        self.not_subnormal(f, a);
        self.not_subnormal(f, b);
        let r = self.bin(f.arith[op], a.v, b.v);
        // Sums of normal numbers are exact whenever they are tiny.
        let zero = if op < MUL { None } else {
            let z = self.is_zero(f, a.v);
            Some(if op == DIV { z } else { let y = self.is_zero(f, b.v); self.bin(f.or, z, y) })
        };
        self.normal_result(f, r, zero, op >= MUL);
        Float { v: r, clean: true }
    }
    /// `acc + a * b` with one rounding, in single precision.
    fn fused(&mut self, acc: Float, a: Float, b: Float) -> Float {
        for x in [acc, a, b] { self.not_subnormal(&SINGLE, x) }
        let [c, a, b] = [acc, a, b].map(|x| self.un(Un::F64PromoteF32, x.v));
        let p = self.bin(Bin::F64Mul, a, b);
        let s = self.bin(Bin::F64Add, p, c);
        let r = self.un(Un::F32DemoteF64, s);
        // Rounding twice is wrong only if the f64 sum lies halfway between two f32 values.
        let bits = self.un(Un::I64ReinterpretF64, s);
        let bits = self.un(Un::I32WrapI64, bits);
        let bits = self.bini(Bin::I32And, bits, 0x1fff_ffff);
        let c = self.bini(Bin::I32Ne, bits, 0x1000_0000);
        self.require(c);
        let zero = self.is_zero(&DOUBLE, s);
        self.normal_result(&SINGLE, r, Some(zero), true);
        Float { v: r, clean: true }
    }
    fn flip(&mut self, f: &Format, x: Float) -> Float {
        let v = if f.vector() { let s = self.rep(2, 1 << 31); self.xor(x.v, s) }
            else { self.un(if f.double() { Un::F64Neg } else { Un::F32Neg }, x.v) };
        Float { v, ..x }
    }
    /// Four halves in the low words of the lanes to singles. Infinities and NaNs are rejected.
    fn half_to_single(&mut self, h: Val) -> Val {
        let (rest, exp, scale) = (self.rep(2, 0x7fff), self.rep(2, 0x7c00), self.rep(2, 0x7780_0000));
        let (m, e) = (self.and(h, rest), self.and(h, exp));
        let c = self.bin(Bin::I32x4Ne, e, exp);
        self.require4(c);
        let sign = self.xor(h, m);
        // Scaling by 2^112 corrects the exponent bias and normalises subnormals, exactly.
        let (m, sign) = (self.shl(2, m, 13), self.shl(2, sign, 16));
        let v = self.bin(Bin::F32x4Mul, m, scale);
        self.or(v, sign)
    }
    /// Four singles to halves in the low words of the lanes; results must be zero or normal.
    fn single_to_half(&mut self, x: Val) -> Val {
        let (rest, low, span) = (self.rep(2, 0x7fff_ffff), self.rep(2, 0x3880_0000), self.rep(2, 0x477f_f000 - 0x3880_0000));
        let a = self.and(x, rest);
        let (off, zero) = (self.sub(2, a, low), self.rep(3, 0));
        let (normal, zero) = (self.bin(Bin::I32x4LtU, off, span), self.bin(Bin::I32x4Eq, a, zero));
        let c = self.or(normal, zero);
        self.require4(c);
        // Rebias, then round half to even at bit 13.
        let (bias, half, one) = (self.rep(2, 0x3800_0000), self.rep(2, 0xfff), self.rep(2, 1));
        let t = self.sub(2, a, bias);
        let odd = self.shr(2, true, t, 13);
        let odd = self.and(odd, one);
        let r = self.add(2, t, half);
        let r = self.add(2, r, odd);
        let r = self.shr(2, true, r, 13);
        let r = self.and(r, normal);
        let (s, sign) = (self.shr(2, true, x, 16), self.rep(2, 0x8000));
        let s = self.and(s, sign);
        self.or(r, s)
    }

    // VFP

    fn read(&mut self, f: &Format, n: u32) -> Float {
        if f.double() {
            self.double |= 1 << n;
            return Float { v: self.b.df(n), clean: self.b.facts.double >> n & 1 != 0 };
        }
        self.single |= 1 << n;
        Float { v: self.b.s(n), clean: self.b.facts.single >> n & 1 != 0 }
    }
    fn write(&mut self, f: &Format, n: u32, x: Float) {
        if f.double() {
            self.forget(n, 1);
            self.b.set_df(n, x.v);
            self.b.facts.double |= (x.clean as u32) << n;
        } else {
            self.b.set_s(n, x.v);
            let facts = &mut self.b.facts;
            facts.double &= !(1 << (n / 2));
            facts.single = facts.single & !(1 << n) | (x.clean as u64) << n;
        }
    }
    fn write_word(&mut self, n: u32, v: Val) {
        let v = self.un(Un::F32ReinterpretI32, v);
        self.write(&SINGLE, n, Float { v, clean: false });
    }
    fn read_word(&mut self, n: u32) -> Val { let v = self.b.s(n); self.un(Un::I32ReinterpretF32, v) }

    /// VLDR, VSTR, VLDM, VSTM, and VMOV with two core registers.
    fn transfer(&mut self, i: u32, thumb: bool, pc: u32) -> Option<()> {
        let double = bit(i, 8);
        if i & 0x01a0_0000 == 0 { return self.core_pair(i, double) }
        let (pre, up, writeback, load) = (bit(i, 24), bit(i, 23), bit(i, 21), bit(i, 20));
        need(!(pre == up && writeback))?;
        let (rn, bytes) = (i >> 16 & 15, (i & 0xff) * 4);
        let base = if rn == 15 { self.b.i32(pc.wrapping_add(if thumb { 4 } else { 8 }) & !3) } else { self.b.reg(rn) };
        let moved = self.bini(Bin::I32Add, base, if up { bytes } else { bytes.wrapping_neg() });
        let first = if double { vd(i) } else { i >> 11 & 30 | i >> 22 & 1 };
        let single = pre && !writeback;
        let words = if single { 1 + double as u32 } else { i & 0xff };
        let count = if double { words / 2 } else { words };
        need(count != 0 && first + count <= 32 && count <= if double { 16 } else { 32 } && !(rn == 15 && writeback))?;
        let va = if single || !up { moved } else { base };
        // One probe covers up to 64 bytes. All of them come before the first effect.
        let len = count * if double { 8 } else { 4 };
        let second = if len > 64 {
            let next = self.bini(Bin::I32Add, va, 64);
            Some((va, next))
        } else { None };
        let host = self.b.host_addr(va, len.min(64), 4, !load);
        let host2 = second.map(|(_, next)| self.b.host_addr(next, len - 64, 4, !load));
        if double {
            self.move_doubles(host, first, count.min(8), load);
            if let Some(h) = host2 { self.move_doubles(h, first + 8, count - 8, load) }
        } else {
            for k in 0..count {
                let (host, off) = if k < 16 { (host, k * 4) } else { (host2?, k * 4 - 64) };
                if load {
                    let v = self.b.host_load(host, off, Mem::F32);
                    self.write(&SINGLE, first + k, Float { v, clean: false });
                } else {
                    let v = self.b.s(first + k);
                    self.b.host_store(host, off, Mem::F32, v);
                }
            }
        }
        if writeback { self.b.set_reg(rn, moved) }
        Some(())
    }
    /// Loads or stores consecutive D registers, two at a time where they form a Q register.
    fn move_doubles(&mut self, host: Val, first: u32, count: u32, load: bool) {
        let mut k = 0;
        while k < count {
            let (r, off) = (first + k, k * 8);
            let q = r % 2 == 0 && k + 1 < count;
            match (load, q) {
                (true, true) => { let v = self.b.host_load(host, off, Mem::V128); self.put(true, r, v) }
                (true, false) => { let v = self.b.host_load(host, off, Mem::I64); self.put_d(r, v) }
                (false, true) => { let v = self.b.q(r / 2); self.b.host_store(host, off, Mem::V128, v) }
                (false, false) => { let v = self.b.d(r); self.b.host_store(host, off, Mem::I64, v) }
            }
            k += 1 + q as u32;
        }
    }
    fn core_pair(&mut self, i: u32, double: bool) -> Option<()> {
        let (t, t2, load) = (i >> 12 & 15, i >> 16 & 15, bit(i, 20));
        let s = (i & 15) << 1 | i >> 5 & 1;
        need(i & 0x0040_00d0 == 0x0040_0010 && t != 15 && t2 != 15 && !(load && t == t2) && (double || s != 31))?;
        match (double, load) {
            (true, true) => {
                let v = self.b.d(vm(i));
                let c = self.b.i64(32);
                let high = self.bin(Bin::I64ShrU, v, c);
                let (low, high) = (self.un(Un::I32WrapI64, v), self.un(Un::I32WrapI64, high));
                self.b.set_reg(t, low);
                self.b.set_reg(t2, high);
            }
            (true, false) => {
                let (low, high) = (self.b.reg(t), self.b.reg(t2));
                let (low, high) = (self.un(Un::I64ExtendI32U, low), self.un(Un::I64ExtendI32U, high));
                let c = self.b.i64(32);
                let high = self.bin(Bin::I64Shl, high, c);
                let v = self.bin(Bin::I64Or, low, high);
                self.put_d(vm(i), v);
            }
            (false, true) => {
                let (a, b) = (self.read_word(s), self.read_word(s + 1));
                self.b.set_reg(t, a);
                self.b.set_reg(t2, b);
            }
            (false, false) => {
                let (a, b) = (self.b.reg(t), self.b.reg(t2));
                self.write_word(s, a);
                self.write_word(s + 1, b);
            }
        }
        Some(())
    }

    /// Data processing and single-register transfers (`1110` in bits 27:24).
    fn scalar(&mut self, i: u32) -> Option<()> {
        let double = bit(i, 8);
        if bit(i, 4) {
            return if double { self.core_lane(i) } else {
                match i >> 21 & 7 { 0 => self.core_single(i), 7 => self.status(i), _ => None }
            };
        }
        need(self.b.fpscr_mode() & LEN == 0)?;
        let f = if double { &DOUBLE } else { &SINGLE };
        let index = |four: u32, one: u32| if double { four | one << 4 } else { four << 1 | one };
        let d = index(i >> 12 & 15, i >> 22 & 1);
        let n = index(i >> 16 & 15, i >> 7 & 1);
        let m = index(i & 15, i >> 5 & 1);
        let op = bit(i, 6);
        let opc = i >> 21 & 4 | i >> 20 & 3;
        if opc == 7 { return self.extension(i, f, d, m) }
        need(!(opc == 4 && op) && !(opc >= 5 && double))?;
        self.rounds()?;
        let (a, b) = (self.read(f, n), self.read(f, m));
        let r = match opc {
            2 => { let p = self.arith(f, MUL, a, b); if op { self.flip(f, p) } else { p } }
            3 => self.arith(f, if op { SUB } else { ADD }, a, b),
            4 => self.arith(f, DIV, a, b),
            _ => {
                let mut acc = self.read(f, d);
                if opc == 1 || opc == 5 { acc = self.flip(f, acc) }
                if opc < 2 {
                    let p = self.arith(f, MUL, a, b);
                    self.arith(f, if op { SUB } else { ADD }, acc, p)
                } else {
                    let a = if op { self.flip(f, a) } else { a };
                    self.fused(acc, a, b)
                }
            }
        };
        self.guard();
        self.write(f, d, r);
        Some(())
    }

    /// One-operand instructions, comparisons, conversions and VMOV (immediate).
    fn extension(&mut self, i: u32, f: &Format, d: u32, m: u32) -> Option<()> {
        let (opc, b7, double) = (i >> 16 & 15, bit(i, 7), f.double());
        if !bit(i, 6) {
            need(i & 0xa0 == 0)?;
            let imm = opc << 4 | i & 15;
            let (sign, exp, frac) = ((imm >> 7) as u64, imm >> 6 & 1, (imm & 0x3f) as u64);
            let v = if double {
                self.b.f64(sign << 63 | (if exp != 0 { 0x3fc } else { 0x400u64 }) << 52 | frac << 48)
            } else {
                self.b.f32((sign as u32) << 31 | (if exp != 0 { 0x3e00_0000 } else { 0x4000_0000 }) | (frac as u32) << 19)
            };
            self.write(f, d, Float { v, clean: true });
            return Some(());
        }
        // The other precision's names for the operand fields.
        let (sd, dd) = (i >> 11 & 30 | i >> 22 & 1, vd(i));
        let sm = (i & 15) << 1 | i >> 5 & 1;
        match (opc, b7) {
            (0, false) => { let x = self.read(f, m); self.write(f, d, x) }
            (0, true) => {
                let x = self.read(f, m);
                let v = self.un(if double { Un::F64Abs } else { Un::F32Abs }, x.v);
                self.write(f, d, Float { v, ..x });
            }
            (1, false) => { let x = self.read(f, m); let x = self.flip(f, x); self.write(f, d, x) }
            (1, true) => {
                self.rounds()?;
                let x = self.read(f, m);
                self.not_subnormal(f, x);
                let r = self.un(f.sqrt, x.v);
                self.normal_result(f, r, None, false);
                self.guard();
                self.write(f, d, Float { v: r, clean: true });
            }
            (2, top) if !double => {
                let w = self.read_word(m);
                let w = self.bini(Bin::I32ShrU, w, if top { 16 } else { 0 });
                let h = self.un(Un::I32x4Splat, w);
                let low = self.rep(2, 0xffff);
                let h = self.and(h, low);
                let v = self.half_to_single(h);
                let v = self.b.extract(Lane::F32x4, 0, v);
                self.guard();
                self.write(f, d, Float { v, clean: true });
            }
            (3, top) if !double => {
                self.rounds()?;
                let x = self.b.s(m);
                let x = self.un(Un::F32x4Splat, x);
                let h = self.single_to_half(x);
                let mut h = self.b.extract(Lane::I32x4, 0, h);
                if top { h = self.bini(Bin::I32Shl, h, 16) }
                let old = self.read_word(d);
                let old = self.bini(Bin::I32And, old, if top { 0xffff } else { 0xffff_0000 });
                let v = self.bin(Bin::I32Or, old, h);
                self.guard();
                self.write_word(d, v);
            }
            (4 | 5, _) => {
                let a = self.read(f, d);
                let b = if opc == 5 {
                    Float { v: if double { self.b.f64(0) } else { self.b.f32(0) }, clean: true }
                } else { self.read(f, m) };
                self.compare(f, a, b);
            }
            (7, true) if double => {
                self.rounds()?;
                let x = self.read(f, m);
                self.not_subnormal(f, x);
                let r = self.un(Un::F32DemoteF64, x.v);
                let zero = self.is_zero(f, x.v);
                self.normal_result(&SINGLE, r, Some(zero), true);
                self.guard();
                self.write(&SINGLE, sd, Float { v: r, clean: true });
            }
            (7, true) => {
                let x = self.read(f, m);
                self.not_subnormal(f, x);
                self.not_nan(f, x);
                let v = self.un(Un::F64PromoteF32, x.v);
                self.guard();
                self.write(&DOUBLE, dd, Float { v, clean: true });
            }
            (8, signed) => {
                // Every 32-bit integer is a double.
                if !double { self.rounds()? }
                let w = self.read_word(sm);
                let v = self.un(match (double, signed) {
                    (true, true) => Un::F64ConvertI32S, (true, false) => Un::F64ConvertI32U,
                    (false, true) => Un::F32ConvertI32S, (false, false) => Un::F32ConvertI32U,
                }, w);
                self.write(f, d, Float { v, clean: true });
            }
            (12 | 13, to_zero) => {
                need(to_zero || self.b.fpscr_mode() & RMODE == 0)?;
                let x = self.read(f, m);
                let v = self.to_integer(f, x, 0, 32, opc == 12, !to_zero);
                self.guard();
                self.write_word(sd, v);
            }
            (10 | 11 | 14 | 15, word) => {
                let size: u32 = if word { 32 } else { 16 };
                let fraction = size.checked_sub((i & 15) << 1 | i >> 5 & 1)?;
                let unsigned = opc & 1 != 0;
                if opc & 4 != 0 {
                    let x = self.read(f, d);
                    let v = self.to_integer(f, x, fraction, size, unsigned, false);
                    self.guard();
                    if double {
                        let v = self.un(if unsigned { Un::I64ExtendI32U } else { Un::I64ExtendI32S }, v);
                        self.put_d(d, v);
                    } else { self.write_word(d, v) }
                } else {
                    let v = if double { let v = self.b.d(d); self.un(Un::I32WrapI64, v) } else { self.read_word(d) };
                    let v = match (word, unsigned) {
                        (true, _) => v,
                        (_, true) => self.bini(Bin::I32And, v, 0xffff),
                        _ => self.un(Un::I32Extend16S, v),
                    };
                    let v = self.un(if unsigned { Un::F64ConvertI32U } else { Un::F64ConvertI32S }, v);
                    let scale = self.b.f64((1023 - fraction as u64) << 52);
                    let mut v = self.bin(Bin::F64Mul, v, scale);
                    if !double {
                        self.inexact();
                        v = self.un(Un::F32DemoteF64, v);
                    }
                    self.write(f, d, Float { v, clean: true });
                }
            }
            _ => return None,
        }
        Some(())
    }
    /// `x * 2^fraction` as an integer of `size` bits, extended to an i32. Saturation is rejected.
    fn to_integer(&mut self, f: &Format, x: Float, fraction: u32, size: u32, unsigned: bool, nearest: bool) -> Val {
        self.inexact();
        self.not_subnormal(f, x);
        let mut v = if f.double() { x.v } else { self.un(Un::F64PromoteF32, x.v) };
        if fraction != 0 {
            let scale = self.b.f64((1023 + fraction as u64) << 52);
            v = self.bin(Bin::F64Mul, v, scale);
        }
        if nearest { v = self.un(Un::F64Nearest, v) }
        let (low, high) = if unsigned { (-1.0, (1u64 << size) as f64) }
            else { (-((1u64 << (size - 1)) as f64) - 1.0, (1u64 << (size - 1)) as f64) };
        let (low, high) = (self.b.f64(low.to_bits()), self.b.f64(high.to_bits()));
        let (above, below) = (self.bin(Bin::F64Gt, v, low), self.bin(Bin::F64Lt, v, high));
        self.require(above);
        self.require(below);
        self.un(if unsigned { Un::I32TruncSatF64U } else { Un::I32TruncSatF64S }, v)
    }
    fn compare(&mut self, f: &Format, a: Float, b: Float) {
        for x in [a, b] {
            self.not_subnormal(f, x);
            self.not_nan(f, x);
        }
        self.guard();
        let (lt, eq) = (self.bin(if f.double() { Bin::F64Lt } else { Bin::F32Lt }, a.v, b.v), self.bin(f.feq, a.v, b.v));
        // N = less, Z = equal, C = not less, V = unordered, which was rejected.
        let ge = self.un(Un::I32Eqz, lt);
        let (n, z, c) = (self.bini(Bin::I32Shl, lt, 31), self.bini(Bin::I32Shl, eq, 30), self.bini(Bin::I32Shl, ge, 29));
        let nz = self.bin(Bin::I32Or, n, z);
        let nzc = self.bin(Bin::I32Or, nz, c);
        let old = self.b.fpscr();
        let old = self.bini(Bin::I32And, old, 0x0fff_ffff);
        let v = self.bin(Bin::I32Or, old, nzc);
        self.b.set_fpscr(v);
    }

    fn core_single(&mut self, i: u32) -> Option<()> {
        let (t, s) = (i >> 12 & 15, i >> 15 & 30 | i >> 7 & 1);
        need(t != 15)?;
        if bit(i, 20) { let v = self.read_word(s); self.b.set_reg(t, v) } else { let v = self.b.reg(t); self.write_word(s, v) }
        Some(())
    }
    /// VMOV between a core register and a lane, and VDUP from a core register.
    fn core_lane(&mut self, i: u32) -> Option<()> {
        let (t, d, load, b23) = (i >> 12 & 15, vn(i), bit(i, 20), bit(i, 23));
        need(t != 15)?;
        if b23 && !load {
            let (q, size) = (bit(i, 21), match (bit(i, 22), bit(i, 5)) { (false, false) => 2, (false, true) => 1, (true, false) => 0, _ => return None });
            need(!bit(i, 6) && !(q && d % 2 != 0))?;
            let v = self.b.reg(t);
            let v = self.un([Un::I8x16Splat, Un::I16x8Splat, Un::I32x4Splat][size], v);
            self.put(q, d, v);
            return Some(());
        }
        let opc = i >> 19 & 12 | i >> 5 & 3;
        let (size, lane) = if opc & 8 != 0 { (0, opc & 7) } else if opc & 1 != 0 { (1, opc >> 1 & 3) }
            else { need(opc & 2 == 0 && !b23)?; (2, opc >> 2 & 1) };
        if load { let v = self.lane(size, b23, d, lane); self.b.set_reg(t, v) }
        else { let v = self.b.reg(t); self.put_lane(size, d, lane, v) }
        Some(())
    }
    /// VMRS from FPSCR. Writes may change how later code is compiled, so the interpreter does them.
    fn status(&mut self, i: u32) -> Option<()> {
        need(bit(i, 20) && i >> 16 & 15 == 1)?;
        let (t, s) = (i >> 12 & 15, self.b.fpscr());
        if t == 15 { self.b.set_nzcv(s) } else { self.b.set_reg(t, s) }
        Some(())
    }

    // Advanced SIMD data processing

    fn neon(&mut self, i: u32) -> Option<()> {
        let (u, size, q) = (bit(i, 24), (i >> 20 & 3) as usize, bit(i, 6));
        let (d, n, m) = (vd(i), vn(i), vm(i));
        if !bit(i, 23) {
            need(!(q && (d | n | m) & 1 != 0))?;
            let (a, b) = (self.get(q, n), self.get(q, m));
            return self.same_length(u, size, q, i >> 7 & 0x1e | i >> 4 & 1, d, (a, words(q, n)), (b, words(q, m)));
        }
        if bit(i, 4) {
            return if i >> 19 & 7 == 0 && !bit(i, 7) { self.modified_immediate(i, d, q) } else { self.shift_immediate(i) };
        }
        if size != 3 { return if q { self.by_scalar(i) } else { self.different_length(u, size, i >> 8 & 15, d, n, m) } }
        if !u {
            let at = (i >> 8 & 15) as usize;
            need(!(q && (d | n | m) & 1 != 0) && (q || at < 8))?;
            let (a, b) = (self.get(q, n), self.get(q, m));
            let v = self.shuffle(0, a, b, |k| if q { k + at } else if k % 8 + at < 8 { k % 8 + at } else { k % 8 + at + 8 });
            self.put(q, d, v);
            return Some(());
        }
        match i >> 8 & 15 {
            0..=7 => self.two_registers(i, d, m, q),
            8..=11 => self.table(i, d, n, m),
            12 if !bit(i, 7) => {
                let imm = i >> 16 & 15;
                need(imm & 7 != 0 && !(q && d & 1 != 0))?;
                let size = imm.trailing_zeros();
                let v = self.dup(size as usize, m, imm >> (size + 1));
                self.put(q, d, v);
                Some(())
            }
            _ => None,
        }
    }
    /// A vector whose lanes come from the words `words` of the register file, as an operand of an
    /// instruction whose checks apply to every lane.
    fn floats(&mut self, v: Val, words: u64) -> Float {
        self.single |= words;
        Float { v, clean: self.b.facts.single & words == words }
    }
    fn put_floats(&mut self, q: bool, d: u32, x: Float) {
        self.guard();
        self.put(q, d, x.v);
        if x.clean { self.b.facts.single |= words(q, d) }
    }
    fn dup(&mut self, size: usize, d: u32, lane: u32) -> Val {
        let at = (lane + d % 2 * (8 >> size)) as usize;
        let q = self.b.q(d / 2);
        self.shuffle(size, q, q, |_| at)
    }

    /// Three registers of the same length; `op` is bits 11:8 and 4 of the encoding. Operands come
    /// with the words of the register file they consist of.
    #[allow(clippy::too_many_arguments)]
    fn same_length(&mut self, u: bool, size: usize, q: bool, op: u32, d: u32, n: (Val, u64), m: (Val, u64)) -> Option<()> {
        if op >= 0x18 { return self.float_lanes(u, size, q, op, d, n, m) }
        need(size < 3 || matches!(op, 1 | 3 | 5 | 8 | 16))?;
        let (a, b, k) = (n.0, m.0, u as usize);
        let v = match op {
            // Halving: the sum is `2 * (a & b) + (a ^ b)`, or `2 * (a | b) - (a ^ b)`.
            0x00 | 0x02 if op == 2 && u && size < 2 => self.bin([Bin::I8x16AvgrU, Bin::I16x8AvgrU][size], a, b),
            0x00 | 0x02 => {
                let x = self.xor(a, b);
                let x = self.shr(size, u, x, 1);
                if op == 0 { let y = self.and(a, b); self.add(size, y, x) } else { let y = self.or(a, b); self.sub(size, y, x) }
            }
            0x04 => {
                let (x, y, one) = (self.shr(size, u, a, 1), self.shr(size, u, b, 1), self.rep(size, 1));
                let borrow = self.bin(Bin::V128Andnot, b, a);
                let borrow = self.and(borrow, one);
                let r = self.sub(size, x, y);
                self.sub(size, r, borrow)
            }
            0x01 | 0x05 => {
                let (r, over) = self.add_saturating(size, u, op == 5, a, b);
                self.saturated(over);
                r
            }
            0x03 => match (u, size) {
                (false, 0) => self.and(a, b),
                (false, 1) => self.bin(Bin::V128Andnot, a, b),
                (false, 2) => if a == b { a } else { self.or(a, b) },
                (false, _) => { let b = self.not(b); self.or(a, b) }
                (true, 0) => if a == b { self.rep(3, 0) } else { self.xor(a, b) },
                (true, 1) => { let old = self.get(q, d); self.b.bitselect(a, b, old) }
                (true, 2) => { let old = self.get(q, d); self.b.bitselect(a, old, b) }
                (true, _) => { let old = self.get(q, d); self.b.bitselect(old, a, b) }
            },
            0x06 => self.bin(GT[k][size], a, b),
            0x07 => self.bin(GE[k][size], a, b),
            0x08 if size < 2 => self.shift_uniform(size, u, a, b),
            0x08 => self.shift_lanes(size, u, q, a, b),
            0x0c => self.bin(MAX[k][size], a, b),
            0x0d => self.bin(MIN[k][size], a, b),
            0x0e | 0x0f => {
                let r = self.difference(size, u, a, b);
                if op == 0x0e { r } else { let old = self.get(q, d); self.add(size, old, r) }
            }
            0x10 => if u { self.sub(size, a, b) } else { self.add(size, a, b) },
            0x11 if u => self.bin(EQ[size], a, b),
            0x11 => { let x = self.and(a, b); self.nonzero(size, x) }
            0x12 => {
                let (p, old) = (self.mul(size, a, b), self.get(q, d));
                if u { self.sub(size, old, p) } else { self.add(size, old, p) }
            }
            0x13 if !u => self.mul(size, a, b),
            0x14 | 0x15 if !q => {
                let (x, y) = self.halves(size, a, b);
                self.bin(if op == 0x14 { MAX } else { MIN }[k][size], x, y)
            }
            0x17 if !u && !q => { let (x, y) = self.halves(size, a, b); self.add(size, x, y) }
            0x16 if size != 0 => {
                // Only the square of the most negative number saturates.
                let low = self.rep(size, 1 << ((8 << size) - 1));
                let (x, y) = (self.bin(EQ[size], a, low), self.bin(EQ[size], b, low));
                let over = self.and(x, y);
                self.saturated(over);
                self.doubling_high(size, u, a, b, over)
            }
            _ => return None,
        };
        self.guard();
        let clean = op == 3 && !u && size == 2 && a == b && self.b.facts.single & n.1 == n.1;
        self.put(q, d, v);
        if clean { self.b.facts.single |= words(q, d) }
        Some(())
    }
    fn difference(&mut self, size: usize, u: bool, a: Val, b: Val) -> Val {
        let (x, y) = (self.bin(MAX[u as usize][size], a, b), self.bin(MIN[u as usize][size], a, b));
        self.sub(size, x, y)
    }
    /// Saturating sum or difference, and a vector that is non-zero if a lane saturated.
    fn add_saturating(&mut self, size: usize, u: bool, sub: bool, a: Val, b: Val) -> (Val, Val) {
        let wrapped = if sub { self.sub(size, a, b) } else { self.add(size, a, b) };
        if size < 2 {
            let r = self.bin(if sub { SUB_SAT } else { ADD_SAT }[u as usize][size], a, b);
            return (r, self.xor(r, wrapped));
        }
        let bits = 8 << size;
        if !u {
            // Overflow: the result's sign differs from that of `a`, and from that of `b` or, when
            // subtracting, `a` and `b` differ.
            let (x, y) = (self.xor(a, wrapped), if sub { self.xor(a, b) } else { self.xor(b, wrapped) });
            let over = self.and(x, y);
            let over = self.shr(size, false, over, bits - 1);
            let (sign, low) = (self.shr(size, false, wrapped, bits - 1), self.rep(size, 1 << (bits - 1)));
            let limit = self.xor(sign, low);
            return (self.b.bitselect(limit, wrapped, over), over);
        }
        // Carry out of the top bit, or borrow into it.
        let over = if sub {
            let (x, y) = (self.bin(Bin::V128Andnot, b, a), self.xor(a, b));
            let y = self.bin(Bin::V128Andnot, wrapped, y);
            self.or(x, y)
        } else {
            let (x, y) = (self.and(a, b), self.or(a, b));
            let y = self.bin(Bin::V128Andnot, y, wrapped);
            self.or(x, y)
        };
        let over = self.shr(size, false, over, bits - 1);
        (if sub { self.bin(Bin::V128Andnot, wrapped, over) } else { self.or(wrapped, over) }, over)
    }
    /// High half of the doubled product, rounded if `round`; `over` marks lanes that saturate.
    fn doubling_high(&mut self, size: usize, round: bool, a: Val, b: Val, over: Val) -> Val {
        if size == 1 && round { return self.bin(Bin::I16x8Q15mulrSatS, a, b) }
        let high = if size == 1 { Bin::I32x4ExtmulHighI16x8S } else { Bin::I64x2ExtmulHighI32x4S };
        let bits = 8 << size;
        let [low, high] = [LONG_MUL[0][size], high].map(|op| {
            let p = self.bin(op, a, b);
            let p = if round { let r = self.rep(size + 1, 1 << (bits - 2)); self.add(size + 1, p, r) } else { p };
            self.shr(size + 1, false, p, bits - 1)
        });
        let r = self.evens(size, low, high);
        // Saturating lanes hold the most negative number here, one too many.
        self.xor(r, over)
    }
    /// VSHL (register) with byte or halfword lanes, for the usual case of equal counts.
    fn shift_uniform(&mut self, size: usize, u: bool, counts: Val, v: Val) -> Val {
        // Both halves of a D operand are equal, so all lanes may be compared.
        let first = self.b.extract(Lane::I8x16U, 0, counts);
        let low = self.rep(size, 0xff);
        let (all, same) = (self.and(counts, low), self.un([Un::I8x16Splat, Un::I16x8Splat][size], first));
        let differ = self.xor(all, same);
        let differ = self.un(Un::V128AnyTrue, differ);
        let c = self.un(Un::I32Eqz, differ);
        self.require(c);
        let (by, bits) = (self.un(Un::I32Extend8S, first), self.b.i32(8 << size));
        let (zero, none) = (self.b.i32(0), self.rep(3, 0));
        let right = self.bin(Bin::I32Sub, zero, by);
        let left = self.bin(SHL[size], v, by);
        let fits = self.bin(Bin::I32LtU, by, bits);
        let left = self.b.select(fits, left, none);
        let fits = self.bin(Bin::I32LtU, right, bits);
        let right = if u {
            let r = self.bin(SHR[1][size], v, right);
            self.b.select(fits, r, none)
        } else {
            let most = self.b.i32((8 << size) - 1);
            let n = self.b.select(fits, right, most);
            self.bin(SHR[0][size], v, n)
        };
        let is_left = self.bin(Bin::I32GeS, by, zero);
        self.b.select(is_left, left, right)
    }
    /// VSHL (register) with word or doubleword lanes, one lane at a time.
    fn shift_lanes(&mut self, size: usize, u: bool, q: bool, counts: Val, v: Val) -> Val {
        let mut out = v;
        for lane in 0..(16 >> size) / if q { 1 } else { 2 } {
            let (by, x) = if size == 2 {
                let (c, x) = (self.b.extract(Lane::I32x4, lane, counts), self.b.extract(Lane::I32x4, lane, v));
                (c, self.un(if u { Un::I64ExtendI32U } else { Un::I64ExtendI32S }, x))
            } else {
                let (c, x) = (self.b.extract(Lane::I64x2, lane, counts), self.b.extract(Lane::I64x2, lane, v));
                (self.un(Un::I32WrapI64, c), x)
            };
            let by = self.un(Un::I32Extend8S, by);
            let (zero, none) = (self.b.i32(0), self.b.i64(0));
            let right = self.bin(Bin::I32Sub, zero, by);
            let n = self.un(Un::I64ExtendI32U, by);
            let left = self.bin(Bin::I64Shl, x, n);
            let fits = self.bini(Bin::I32LtU, by, 64);
            let left = self.b.select(fits, left, none);
            let fits = self.bini(Bin::I32LtU, right, 64);
            let right = if u {
                let n = self.un(Un::I64ExtendI32U, right);
                let r = self.bin(Bin::I64ShrU, x, n);
                self.b.select(fits, r, none)
            } else {
                let most = self.b.i32(63);
                let n = self.b.select(fits, right, most);
                let n = self.un(Un::I64ExtendI32U, n);
                self.bin(Bin::I64ShrS, x, n)
            };
            let is_left = self.bin(Bin::I32GeS, by, zero);
            let r = self.b.select(is_left, left, right);
            out = if size == 2 { let r = self.un(Un::I32WrapI64, r); self.b.replace(Lane::I32x4, lane, out, r) }
                else { self.b.replace(Lane::I64x2, lane, out, r) };
        }
        out
    }

    /// Float operations on three registers, which always round to nearest and flush to zero.
    #[allow(clippy::too_many_arguments)]
    fn float_lanes(&mut self, u: bool, size: usize, q: bool, op: u32, d: u32, n: (Val, u64), m: (Val, u64)) -> Option<()> {
        need(size & 1 == 0)?;
        let (hi, f) = (size & 2 != 0, &LANES);
        let (mut a, mut b) = (self.floats(n.0, n.1), self.floats(m.0, m.1));
        if u && matches!(op, 0x1a | 0x1e) && !(op == 0x1a && hi) {
            need(!q)?;
            let (x, y) = self.halves(2, a.v, b.v);
            let clean = a.clean && b.clean;
            (a, b) = (Float { v: x, clean }, Float { v: y, clean });
        }
        let r = match (op, u) {
            (0x19, false) => {
                self.inexact();
                let acc = self.get(q, d);
                let acc = self.floats(acc, words(q, d));
                if hi { a = self.flip(f, a) }
                let mut out = acc.v;
                for lane in 0..if q { 4 } else { 2 } {
                    let [x, y, z] = [acc, a, b].map(|x| Float { v: self.b.extract(Lane::F32x4, lane, x.v), clean: x.clean });
                    let r = self.fused(x, y, z);
                    out = self.b.replace(Lane::F32x4, lane, out, r.v);
                }
                Float { v: out, clean: true }
            }
            (0x1a, _) => {
                self.inexact();
                let r = self.arith(f, if hi { SUB } else { ADD }, a, b);
                if u && hi { Float { v: self.un(Un::F32x4Abs, r.v), clean: true } } else { r }
            }
            (0x1b, false) => {
                self.inexact();
                let acc = self.get(q, d);
                let acc = self.floats(acc, words(q, d));
                let p = self.arith(f, MUL, a, b);
                self.arith(f, if hi { SUB } else { ADD }, acc, p)
            }
            (0x1b, true) if !hi => { self.inexact(); self.arith(f, MUL, a, b) }
            (0x1c, false) if !hi => self.compare_lanes(Bin::F32x4Eq, a, b),
            (0x1c, true) => self.compare_lanes(if hi { Bin::F32x4Gt } else { Bin::F32x4Ge }, a, b),
            (0x1d, true) => {
                a.v = self.un(Un::F32x4Abs, a.v);
                b.v = self.un(Un::F32x4Abs, b.v);
                self.compare_lanes(if hi { Bin::F32x4Gt } else { Bin::F32x4Ge }, a, b)
            }
            (0x1e, _) => {
                let r = self.compare_lanes(if hi { Bin::F32x4Min } else { Bin::F32x4Max }, a, b);
                Float { clean: true, ..r }
            }
            (0x1f, false) => {
                // Newton steps: 2 - a * b and (3 - a * b) / 2.
                self.inexact();
                let c = self.rep(2, if hi { 0x4040_0000 } else { 0x4000_0000 });
                let p = self.arith(f, MUL, a, b);
                let r = self.arith(f, SUB, Float { v: c, clean: true }, p);
                if hi { let half = self.rep(2, 0x3f00_0000); Float { v: self.bin(Bin::F32x4Mul, r.v, half), clean: true } } else { r }
            }
            _ => return None,
        };
        self.put_floats(q, d, r);
        Some(())
    }
    /// An operation that is exact for all numbers, so only subnormals and NaNs are rejected.
    fn compare_lanes(&mut self, op: Bin, a: Float, b: Float) -> Float {
        for x in [a, b] {
            self.not_subnormal(&LANES, x);
            self.not_nan(&LANES, x);
        }
        Float { v: self.bin(op, a.v, b.v), clean: false }
    }

    /// Long, wide and narrowing three-register operations; `size` is that of the narrow lanes.
    fn different_length(&mut self, u: bool, size: usize, op: u32, d: u32, n: u32, m: u32) -> Option<()> {
        let wide = size + 1;
        if matches!(op, 4 | 6) {
            need((n | m) & 1 == 0)?;
            let (a, b) = (self.get(true, n), self.get(true, m));
            let mut v = if op == 4 { self.add(wide, a, b) } else { self.sub(wide, a, b) };
            if u { let r = self.rep(wide, 1 << ((8 << size) - 1)); v = self.add(wide, v, r) }
            let v = self.odds(size, v, v);
            self.put(false, d, v);
            return Some(());
        }
        need(d & 1 == 0 && !(matches!(op, 1 | 3) && n & 1 != 0))?;
        let b = self.get(false, m);
        if op < 4 {
            let extend = WIDEN[u as usize][size];
            let a = if op & 1 != 0 { self.get(true, n) } else { let a = self.get(false, n); self.un(extend, a) };
            let b = self.un(extend, b);
            let v = if op < 2 { self.add(wide, a, b) } else { self.sub(wide, a, b) };
            self.put(true, d, v);
            return Some(());
        }
        let a = self.get(false, n);
        self.long(u, size, op, d, a, b)
    }
    fn long(&mut self, u: bool, size: usize, op: u32, d: u32, a: Val, b: Val) -> Option<()> {
        let wide = size + 1;
        let v = match op {
            5 | 7 => {
                let r = self.difference(size, u, a, b);
                let r = self.un(WIDEN[1][size], r);
                if op == 7 { r } else { let old = self.get(true, d); self.add(wide, old, r) }
            }
            8 | 10 | 12 => {
                let p = self.bin(LONG_MUL[u as usize][size], a, b);
                if op == 12 { p } else {
                    let old = self.get(true, d);
                    if op == 8 { self.add(wide, old, p) } else { self.sub(wide, old, p) }
                }
            }
            9 | 11 | 13 if !u && size != 0 => {
                let p = self.bin(LONG_MUL[0][size], a, b);
                // Doubling overflows only for the square of the most negative number.
                let top = self.rep(wide, 1 << ((16 << size) - 2));
                let over = self.bin(EQ[wide], p, top);
                let p = self.shl(wide, p, 1);
                let p = self.xor(p, over);
                if op == 13 { self.saturated(over); p } else {
                    let old = self.get(true, d);
                    let (r, over2) = self.add_saturating(wide, false, op == 11, old, p);
                    let over = self.or(over, over2);
                    self.saturated(over);
                    r
                }
            }
            _ => return None,
        };
        self.guard();
        self.put(true, d, v);
        Some(())
    }
    /// Two registers and a scalar: the scalar is repeated and handled as a three-register form.
    fn by_scalar(&mut self, i: u32) -> Option<()> {
        let (top, size, op) = (bit(i, 24), (i >> 20 & 3) as usize, i >> 8 & 15);
        let (d, n, m) = (vd(i), vn(i), vm(i));
        let (reg, lane) = match size { 1 => (m & 7, m >> 3), 2 => (m & 15, m >> 4), _ => return None };
        if op & 2 != 0 && op < 12 {
            need(d & 1 == 0)?;
            let (a, b) = (self.get(false, n), self.dup(size, reg, lane));
            return self.long(top, size, 8 + (op >> 2) * 2 + (op & 1), d, a, b);
        }
        need(!(top && (d | n) & 1 != 0))?;
        let (op, u, size3) = match op {
            0 => (0x12, false, size),
            4 => (0x12, true, size),
            8 => (0x13, false, size),
            1 if size == 2 => (0x1b, false, 0),
            5 if size == 2 => (0x1b, false, 2),
            9 if size == 2 => (0x1b, true, 0),
            12 => (0x16, false, size),
            13 => (0x16, true, size),
            _ => return None,
        };
        let (a, b) = (self.get(top, n), self.dup(size, reg, lane));
        // The word only matters to float operations, whose scalar is one.
        self.same_length(u, size3, top, op, d, (a, words(top, n)), (b, 1 << (2 * reg + lane)))
    }

    /// Narrows double-size lanes with saturation; also gives the mask of lanes that saturated.
    fn narrow(&mut self, to: Saturate, size: usize, x: Val) -> (Val, Val) {
        let (wide, bits) = (size + 1, 8 << size);
        if size < 2 && to != Saturate::Unsigned {
            let signed = to == Saturate::Signed;
            let op = match (size, signed) {
                (0, true) => Bin::I8x16NarrowI16x8S, (0, false) => Bin::I8x16NarrowI16x8U,
                (_, true) => Bin::I16x8NarrowI32x4S, (_, false) => Bin::I16x8NarrowI32x4U,
            };
            let r = self.bin(op, x, x);
            let back = self.un(WIDEN[!signed as usize][size], r);
            return (r, self.xor(back, x));
        }
        let shifted = if to == Saturate::Signed {
            let half = self.rep(wide, 1 << (bits - 1));
            self.add(wide, x, half)
        } else { x };
        let over = self.shr(wide, true, shifted, bits);
        let over = self.nonzero(wide, over);
        let limit = match to {
            Saturate::Unsigned => over,
            Saturate::Signed => {
                let (s, top) = (self.shr(wide, false, x, 2 * bits - 1), self.rep(wide, (1 << (bits - 1)) - 1));
                self.xor(s, top)
            }
            Saturate::SignedToUnsigned => { let s = self.shr(wide, false, x, 2 * bits - 1); self.not(s) }
        };
        let r = self.b.bitselect(limit, x, over);
        (self.evens(size, r, r), over)
    }

    fn shift_immediate(&mut self, i: u32) -> Option<()> {
        let (u, op, imm, q) = (bit(i, 24), i >> 8 & 15, i >> 16 & 0x3f, bit(i, 6));
        let (d, m) = (vd(i), vm(i));
        // The highest set bit of L:imm6 gives the lane size; the bits below it hold the count.
        let size = if bit(i, 7) { 3 } else { imm.ilog2() as usize - 3 };
        let bits = 8 << size;
        let left = if size == 3 { imm } else { imm - bits };
        let right = bits - left;
        if matches!(op, 8..=10) {
            need(size < 3)?;
            let wide = size + 1;
            if op == 10 {
                need(!q && d & 1 == 0)?;
                let v = self.get(false, m);
                let v = self.un(WIDEN[u as usize][size], v);
                let v = self.shl(wide, v, left);
                self.put(true, d, v);
                return Some(());
            }
            need(m & 1 == 0)?;
            let x = self.get(true, m);
            // VSHRN and VRSHRN drop the high bits, so either right shift does.
            let logical = if op == 8 { !u } else { u };
            let x = if q { self.shr_round(wide, logical, x, right) } else { self.shr(wide, logical, x, right) };
            let v = if op == 8 && !u { self.evens(size, x, x) } else {
                let to = match (op, u) {
                    (8, _) => Saturate::SignedToUnsigned, (_, true) => Saturate::Unsigned, _ => Saturate::Signed,
                };
                let (v, over) = self.narrow(to, size, x);
                self.saturated(over);
                v
            };
            self.guard();
            self.put(false, d, v);
            return Some(());
        }
        need(!(q && (d | m) & 1 != 0))?;
        let x = self.get(q, m);
        let v = match (op, u) {
            (0..=3, _) => {
                let r = if op & 2 != 0 { self.shr_round(size, u, x, right) } else { self.shr(size, u, x, right) };
                if op & 1 == 0 { r } else { let old = self.get(q, d); self.add(size, old, r) }
            }
            (4, true) if right == bits => return Some(()),
            (4, true) => {
                let (r, old) = (self.shr(size, true, x, right), self.get(q, d));
                let mask = self.rep(size, u64::MAX >> (64 - bits) >> right);
                self.b.bitselect(r, old, mask)
            }
            (5, false) => self.shl(size, x, left),
            (5, true) => {
                let (r, old, mask) = (self.shl(size, x, left), self.get(q, d), self.rep(size, u64::MAX << left));
                self.b.bitselect(r, old, mask)
            }
            (6, true) | (7, _) => {
                let r = self.shl(size, x, left);
                let back = self.shr(size, u, r, left);
                let mut over = self.bin(NE[size], back, x);
                let sign = self.shr(size, false, x, bits - 1);
                let limit = match (op, u) {
                    (6, _) => { over = self.or(over, sign); self.not(sign) }
                    (_, true) => over,
                    _ => { let top = self.rep(size, u64::MAX >> (65 - bits)); self.xor(sign, top) }
                };
                self.saturated(over);
                self.b.bitselect(limit, r, over)
            }
            (14, _) if size == 2 => { let r = self.lanes_to_float(u, x, right); self.put_floats(q, d, r); return Some(()) }
            (15, _) if size == 2 => { let x = self.floats(x, words(q, m)); self.lanes_to_integer(u, x, right) }
            _ => return None,
        };
        self.guard();
        self.put(q, d, v);
        Some(())
    }
    fn lanes_to_float(&mut self, u: bool, x: Val, fraction: u32) -> Float {
        self.inexact();
        let mut v = self.un(if u { Un::F32x4ConvertI32x4U } else { Un::F32x4ConvertI32x4S }, x);
        if fraction != 0 { let s = self.rep(2, (127 - fraction as u64) << 23); v = self.bin(Bin::F32x4Mul, v, s) }
        Float { v, clean: true }
    }
    fn lanes_to_integer(&mut self, u: bool, x: Float, fraction: u32) -> Val {
        self.inexact();
        self.not_subnormal(&LANES, x);
        let mut v = x.v;
        if fraction != 0 { let s = self.rep(2, (127 + fraction as u64) << 23); v = self.bin(Bin::F32x4Mul, v, s) }
        // The most negative integer goes to the interpreter as well.
        let (low, high) = if u { (0xbf80_0000, 0x4f80_0000) } else { (0xcf00_0000, 0x4f00_0000) };
        let (low, high) = (self.rep(2, low), self.rep(2, high));
        let (above, below) = (self.bin(Bin::F32x4Gt, v, low), self.bin(Bin::F32x4Lt, v, high));
        self.require4(above);
        self.require4(below);
        self.un(if u { Un::I32x4TruncSatF32x4U } else { Un::I32x4TruncSatF32x4S }, v)
    }

    fn modified_immediate(&mut self, i: u32, d: u32, q: bool) -> Option<()> {
        let (cmode, op) = (i >> 8 & 15, bit(i, 5));
        let imm = (i >> 17 & 0x80 | i >> 12 & 0x70 | i & 15) as u64;
        need(!(q && d & 1 != 0))?;
        let (size, v) = match cmode {
            0..=7 => (2, imm << (cmode / 2 * 8)),
            8..=11 => (1, imm << (cmode / 2 % 2 * 8)),
            12 => (2, imm << 8 | 0xff),
            13 => (2, imm << 16 | 0xffff),
            14 if !op => (0, imm),
            14 => (3, (0..8).filter(|b| imm >> b & 1 != 0).fold(0, |v, b| v | 0xff << (b * 8))),
            _ if !op => (2, (imm & 0x80) << 24 | (if imm & 0x40 != 0 { 0x3e00_0000 } else { 0x4000_0000 }) | (imm & 0x3f) << 19),
            _ => return None,
        };
        let combine = cmode < 12 && cmode & 1 != 0;
        let v = if combine {
            let (c, old) = (self.rep(size, v), self.get(q, d));
            if op { self.bin(Bin::V128Andnot, old, c) } else { self.or(old, c) }
        } else {
            self.rep(size, if op && cmode != 14 { !v } else { v })
        };
        self.put(q, d, v);
        // VMOV.F32 #imm, and zero, which is how registers are usually cleared.
        if !combine && (cmode == 15 || imm == 0 && !op && cmode < 12) { self.b.facts.single |= words(q, d) }
        Some(())
    }

    fn table(&mut self, i: u32, d: u32, n: u32, m: u32) -> Option<()> {
        let count = (i >> 8 & 3) + 1;
        need(n + count <= 32)?;
        let at = self.get(false, m);
        let low = if count == 1 { self.get(false, n) } else { self.pair(n, n + 1) };
        // An index past the table gives zero.
        let mut r = self.bin(Bin::I8x16Swizzle, low, at);
        if count > 2 {
            let high = if count == 3 { self.get(false, n + 2) } else { self.pair(n + 2, n + 3) };
            let sixteen = self.rep(0, 16);
            let at = self.sub(0, at, sixteen);
            let h = self.bin(Bin::I8x16Swizzle, high, at);
            r = self.or(r, h);
        }
        let extend = bit(i, 6);
        if extend || count % 2 != 0 {
            let limit = self.rep(0, 8 * count as u64);
            let inside = self.bin(Bin::I8x16LtU, at, limit);
            r = if extend { let old = self.get(false, d); self.b.bitselect(r, old, inside) } else { self.and(r, inside) };
        }
        self.put(false, d, r);
        Some(())
    }

    /// Two registers, miscellaneous.
    fn two_registers(&mut self, i: u32, d: u32, m: u32, q: bool) -> Option<()> {
        let (size, group, op) = ((i >> 18 & 3) as usize, i >> 16 & 3, i >> 7 & 15);
        need(size < 3)?;
        // Narrowing and widening forms use bit 6 as part of the opcode.
        if group == 2 && matches!(op, 4..=6 | 12 | 14) {
            need(op < 12 || size == 1 && !q)?;
            if op == 6 || op == 14 {
                need(!q && d & 1 == 0)?;
                let v = self.get(false, m);
                let v = self.un(WIDEN[1][size], v);
                if op == 6 {
                    let v = self.shl(size + 1, v, 8 << size);
                    self.put(true, d, v);
                } else {
                    let v = self.half_to_single(v);
                    self.put_floats(true, d, Float { v, clean: true });
                }
                return Some(());
            }
            need(m & 1 == 0)?;
            let x = self.get(true, m);
            let v = if op == 12 {
                self.inexact();
                let h = self.single_to_half(x);
                self.evens(1, h, h)
            } else if op == 4 && !q { self.evens(size, x, x) } else {
                let to = match (op, q) { (4, _) => Saturate::SignedToUnsigned, (_, true) => Saturate::Unsigned, _ => Saturate::Signed };
                let (v, over) = self.narrow(to, size, x);
                self.saturated(over);
                v
            };
            self.guard();
            self.put(false, d, v);
            return Some(());
        }
        need(!(q && (d | m) & 1 != 0))?;
        if group == 2 { return self.permute(op, size, q, d, m) }
        let x = self.get(q, m);
        let v = match (group, op) {
            (0, 0..=2) => {
                let container = 8 >> op;
                need(1 << size < container)?;
                self.shuffle(0, x, x, |k| k ^ (container - (1 << size)))
            }
            (0, 4 | 5 | 12 | 13) => {
                let u = op & 1 != 0;
                let r = if size < 2 { self.un(PAIRWISE[u as usize][size], x) } else {
                    let (low, high) = (self.shl(3, x, 32), self.shr(3, u, x, 32));
                    let low = self.shr(3, u, low, 32);
                    self.add(3, low, high)
                };
                if op < 12 { r } else { let old = self.get(q, d); self.add(size + 1, old, r) }
            }
            (0, 9) if size == 2 => {
                let mut out = x;
                for lane in 0..if q { 4 } else { 2 } {
                    let v = self.b.extract(Lane::I32x4, lane, x);
                    let v = self.un(Un::I32Clz, v);
                    out = self.b.replace(Lane::I32x4, lane, out, v);
                }
                out
            }
            (0, 10) if size == 0 => self.un(Un::I8x16Popcnt, x),
            (0, 11) if size == 0 => self.not(x),
            (0, 14 | 15) => {
                let low = self.rep(size, 1 << ((8 << size) - 1));
                let over = self.bin(EQ[size], x, low);
                self.saturated(over);
                let r = self.un(if op == 14 { ABS } else { NEG }[size], x);
                self.xor(r, over)
            }
            (1, 0..=4) => {
                let zero = self.rep(3, 0);
                match op {
                    0 => self.bin(GT[0][size], x, zero),
                    1 => self.bin(GE[0][size], x, zero),
                    2 => self.bin(EQ[size], x, zero),
                    3 => self.bin(GE[0][size], zero, x),
                    _ => self.bin(GT[0][size], zero, x),
                }
            }
            (1, 6) => self.un(ABS[size], x),
            (1, 7) => self.un(NEG[size], x),
            (1, 8..=12) if size == 2 => {
                let float = self.floats(x, words(q, m));
                let zero = Float { v: self.rep(3, 0), clean: true };
                match op {
                    8 => self.compare_lanes(Bin::F32x4Gt, float, zero),
                    9 => self.compare_lanes(Bin::F32x4Ge, float, zero),
                    10 => self.compare_lanes(Bin::F32x4Eq, float, zero),
                    11 => self.compare_lanes(Bin::F32x4Ge, zero, float),
                    _ => self.compare_lanes(Bin::F32x4Gt, zero, float),
                }.v
            }
            (1, 14 | 15) if size == 2 => {
                let v = self.un(if op == 14 { Un::F32x4Abs } else { Un::F32x4Neg }, x);
                // Only the sign changes, and nothing was checked.
                let clean = self.b.facts.single & words(q, m) == words(q, m);
                self.put_floats(q, d, Float { v, clean });
                return Some(());
            }
            (3, 10 | 11) if size == 2 => { let r = self.estimate(op == 11, x); self.put_floats(q, d, r); return Some(()) }
            (3, 12 | 13) if size == 2 => { let r = self.lanes_to_float(op == 13, x, 0); self.put_floats(q, d, r); return Some(()) }
            (3, 14 | 15) if size == 2 => { let x = self.floats(x, words(q, m)); self.lanes_to_integer(op == 15, x, 0) }
            _ => return None,
        };
        self.guard();
        self.put(q, d, v);
        Some(())
    }
    /// VRECPE and VRSQRTE for operands with a normal estimate. Both take the top eight fraction bits
    /// and give the nearest eight-bit fraction; the f32 arithmetic is exact enough for every input.
    fn estimate(&mut self, root: bool, x: Val) -> Float {
        let (low, span) = if root { (0x0080_0000, 0x7f00_0000) } else { (0x0100_0000, 0xfc00_0000u64) };
        let t = if root { x } else { self.shl(2, x, 1) };
        let (low, span) = (self.rep(2, low), self.rep(2, span));
        let t2 = self.sub(2, t, low);
        let c = self.bin(Bin::I32x4LtU, t2, span);
        self.require4(c);
        let (exp, eight, one) = (self.shr(2, true, x, 23), self.rep(2, 0xff), self.rep(2, 1));
        let exp = self.and(exp, eight);
        let frac = self.shr(2, true, x, 15);
        let (frac, implicit) = (self.and(frac, eight), self.rep(2, 0x100));
        let a = self.or(frac, implicit);
        let (value, exp) = if root {
            // An odd exponent halves the fraction; the lowest bit is dropped otherwise.
            let odd = self.and(exp, one);
            let odd = self.sub(2, implicit, odd);
            let even = self.bin(Bin::I32x4Eq, odd, implicit);
            // In units of 1/512 plus half a unit of the kept precision: `a | 1` or `(a >> 1) + 1/2`,
            // both doubled here.
            let (keep, half) = (self.or(a, one), self.shr(2, true, a, 1));
            let (keep, half) = (self.shl(2, keep, 1), self.shl(2, half, 1));
            let half = self.or(half, one);
            let v = self.b.bitselect(keep, half, even);
            let v = self.un(Un::F32x4ConvertI32x4S, v);
            let v = self.un(Un::F32x4Sqrt, v);
            // 256 / sqrt(v / 1024)
            let k = self.rep(2, 0x4600_0000);
            let bias = self.rep(2, 380);
            let e = self.sub(2, bias, exp);
            (self.bin(Bin::F32x4Div, k, v), self.shr(2, true, e, 1))
        } else {
            let v = self.shl(2, a, 1);
            let v = self.or(v, one);
            let v = self.un(Un::F32x4ConvertI32x4S, v);
            let (k, bias) = (self.rep(2, 0x4880_0000), self.rep(2, 253));
            (self.bin(Bin::F32x4Div, k, v), self.sub(2, bias, exp))
        };
        let half = self.rep(2, 0x3f00_0000);
        let r = self.bin(Bin::F32x4Add, value, half);
        let r = self.un(Un::I32x4TruncSatF32x4S, r);
        let r = self.and(r, eight);
        let (r, exp, sign) = (self.shl(2, r, 15), self.shl(2, exp, 23), self.rep(2, 1 << 31));
        let (r, sign) = (self.or(r, exp), self.and(x, sign));
        Float { v: self.or(r, sign), clean: true }
    }
    /// VSWP, VTRN, VUZP and VZIP.
    fn permute(&mut self, op: u32, size: usize, q: bool, d: u32, m: u32) -> Option<()> {
        need(if op == 0 { size == 0 } else { op == 1 || op < 4 && (q || size < 2) })?;
        let (a, b) = (self.get(q, d), self.get(q, m));
        let n = 16 >> size;
        let (x, y) = match (op, q) {
            (0, _) => (b, a),
            (1, _) => (self.shuffle(size, a, b, |i| if i % 2 == 0 { i } else { i - 1 + n }),
                       self.shuffle(size, a, b, |i| if i % 2 == 0 { i + 1 } else { i + n })),
            (2, true) => (self.evens(size, a, b), self.odds(size, a, b)),
            (2, false) => self.halves(size, a, b),
            _ => {
                let low = self.shuffle(size, a, b, |i| i / 2 + i % 2 * n);
                (low, if q { self.shuffle(size, a, b, |i| i / 2 + n / 2 + i % 2 * n) } else { self.shuffle(3, low, low, |_| 1) })
            }
        };
        self.put(q, m, y);
        self.put(q, d, x);
        Some(())
    }

    // Element and structure loads and stores

    fn structures(&mut self, i: u32) -> Option<()> {
        let (load, rn, rm, d, kind) = (bit(i, 21), i >> 16 & 15, i & 15, vd(i), i >> 8 & 15);
        need(rn != 15 && !bit(i, 20))?;
        let va = self.b.reg(rn);
        let len = if !bit(i, 23) { self.multiple(i, va, load, d, kind)? }
            else if kind >= 12 { self.all_lanes(i, va, load, d, kind & 3)? }
            else { self.one_lane(i, va, load, d, kind)? };
        if rm != 15 {
            let v = if rm == 13 { self.bini(Bin::I32Add, va, len) } else { let r = self.b.reg(rm); self.bin(Bin::I32Add, va, r) };
            self.b.set_reg(rn, v);
        }
        Some(())
    }
    fn multiple(&mut self, i: u32, va: Val, load: bool, d: u32, kind: u32) -> Option<u32> {
        // Structures of `n` registers spaced `inc` apart, repeated for `groups` consecutive registers.
        let (n, inc, groups) = match kind {
            0 | 1 => (4, 1 + kind, 1),
            2 => (1, 1, 4),
            3 => (2, 2, 2),
            4 | 5 => (3, kind - 3, 1),
            6 => (1, 1, 3),
            7 => (1, 1, 1),
            8 | 9 => (2, kind - 7, 1),
            10 => (1, 1, 2),
            _ => return None,
        };
        let (size, align) = (i >> 6 & 3, i >> 4 & 3);
        need(match kind { 4..=7 => align < 2, 8..=10 => align < 3, _ => true })?;
        need((size != 3 || n == 1) && d + (n - 1) * inc + groups <= 32)?;
        let (count, len) = (n * groups, n * groups * 8);
        let host = self.b.host_addr(va, len, if align == 0 { 1 } else { 4 << align }, !load);
        if n == 1 {
            self.move_doubles(host, d, count, load);
            return Some(len);
        }
        // Registers in ascending order, and where byte `j` of the `k`-th is in memory.
        let place = |k: u32| (k / groups, k % groups);
        let reg = |k: u32| { let (field, group) = place(k); d + group + field * inc };
        let at = |k: u32, j: u32| {
            let (field, group) = place(k);
            (group * n * 8 + (((j >> size) * n + field) << size) + (j & ((1 << size) - 1))) as usize
        };
        if load {
            let low = self.b.host_load(host, 0, Mem::V128);
            let high = match count {
                2 => low,
                3 => { let v = self.b.host_load(host, 16, Mem::I64); self.un(Un::I64x2Splat, v) }
                _ => self.b.host_load(host, 16, Mem::V128),
            };
            let mut k = 0;
            while k < count {
                let next = (k + 1).min(count - 1);
                let v = self.b.shuffle(std::array::from_fn(|j| at(if j < 8 { k } else { next }, j as u32 % 8) as u8), low, high);
                if next == k { self.put(false, reg(k), v) } else { self.put_pair(reg(k), reg(next), v) }
                k += 2;
            }
        } else {
            let low = self.pair(reg(0), reg(1));
            let high = match count {
                2 => low,
                3 => self.get(false, reg(2)),
                _ => self.pair(reg(2), reg(3)),
            };
            let mut from = [0u8; 32];
            for k in 0..count { for j in 0..8 { from[at(k, j)] = (k * 8 + j) as u8 } }
            let half = |h: usize| std::array::from_fn(|j| from[h * 16 + j]);
            let v = self.b.shuffle(half(0), low, high);
            self.b.host_store(host, 0, Mem::V128, v);
            if count > 2 {
                let v = self.b.shuffle(half(1), low, high);
                if count == 3 {
                    let v = self.b.extract(Lane::I64x2, 0, v);
                    self.b.host_store(host, 16, Mem::I64, v);
                } else { self.b.host_store(host, 16, Mem::V128, v) }
            }
        }
        Some(len)
    }
    /// One structure of `n + 1` elements to all lanes.
    fn all_lanes(&mut self, i: u32, va: Val, load: bool, d: u32, n: u32) -> Option<u32> {
        need(load)?;
        let n = n + 1;
        let (size, two, aligned) = (i >> 6 & 3, i >> 5 & 1, bit(i, 4));
        let align = match (n, size, aligned) {
            (4, 3, true) => 16,
            (_, 3, _) | (1, 0, true) | (3, _, true) => return None,
            (_, _, false) => 1,
            (4, 2, true) => 8,
            _ => n << size,
        };
        let size = size.min(2) as usize;
        // For VLD1 bit 5 selects two consecutive registers instead of the spacing.
        let (inc, copies) = if n == 1 { (1, 1 + two) } else { (1 + two, 1) };
        need(d + (n - 1) * inc + copies <= 32)?;
        let len = n << size;
        let host = self.b.host_addr(va, len, align, false);
        for k in 0..n {
            let v = self.b.host_load(host, k << size, [Mem::U8, Mem::U16, Mem::I32][size]);
            let v = self.un([Un::I8x16Splat, Un::I16x8Splat, Un::I32x4Splat][size], v);
            let r = d + k * inc;
            if copies == 2 { self.put_pair(r, r + 1, v) } else { self.put(false, r, v) }
        }
        Some(len)
    }
    /// One structure to or from one lane.
    fn one_lane(&mut self, i: u32, va: Val, load: bool, d: u32, kind: u32) -> Option<u32> {
        let (n, size, ia) = ((kind & 3) + 1, kind >> 2, i >> 4 & 15);
        // Bits of index_align below the lane index: the register spacing, then the alignment.
        let low = ia & ((2 << size) - 1);
        let (spaced, a) = if size == 0 { (0, low) } else { (low >> size, low & ((1 << size) - 1)) };
        let align = match (n, size, a) {
            (_, _, 0) => 1,
            (1, 1, 1) => 2,
            (1, 2, 3) => 4,
            (2, _, 1) => 2 << size,
            (4, 0 | 1, 1) => 4 << size,
            (4, 2, 1 | 2) => 4 << a,
            _ => return None,
        };
        let inc = 1 + spaced;
        need(!(n == 1 && spaced != 0) && d + (n - 1) * inc <= 31)?;
        let (len, lane, mem) = (n << size, ia >> (size + 1), [Mem::U8, Mem::U16, Mem::I32][size as usize]);
        let host = self.b.host_addr(va, len, align, !load);
        for k in 0..n {
            let r = d + k * inc;
            if load {
                let v = self.b.host_load(host, k << size, mem);
                self.put_lane(size as usize, r, lane, v);
            } else {
                let v = self.lane(size as usize, true, r, lane);
                self.b.host_store(host, k << size, mem, v);
            }
        }
        Some(len)
    }
}

/// Reference semantics of the pure IR operations, for tests. Values of all types are zero-extended.
#[cfg(test)]
pub mod eval {
    use super::{Bin, Lane, Un};

    fn mask(bits: u32) -> u128 { u128::MAX >> (128 - bits) }
    fn sx(v: u128, bits: u32) -> i128 { (v << (128 - bits)) as i128 >> (128 - bits) }
    fn map(bits: u32, a: u128, f: impl Fn(u128) -> u128) -> u128 { zip(bits, a, 0, |a, _| f(a)) }
    fn zip(bits: u32, a: u128, b: u128, f: impl Fn(u128, u128) -> u128) -> u128 {
        (0..128 / bits).fold(0, |r, i| r | (f(a >> (i * bits) & mask(bits), b >> (i * bits) & mask(bits)) & mask(bits)) << (i * bits))
    }
    /// Lanes of `bits` made from the lanes of half that size in the low or high half of `a`.
    fn widen(bits: u32, high: bool, signed: bool, a: u128) -> u128 {
        let half = bits / 2;
        let a = if high { a >> 64 } else { a };
        (0..128 / bits).fold(0, |r, i| {
            let v = a >> (i * half) & mask(half);
            r | (if signed { sx(v, half) as u128 } else { v } & mask(bits)) << (i * bits)
        })
    }
    fn narrow(bits: u32, a: u128, b: u128, lo: i128, hi: i128) -> u128 {
        let half = |v: u128| (0..128 / bits).fold(0, |r, i| {
            r | (sx(v >> (i * bits) & mask(bits), bits).clamp(lo, hi) as u128 & mask(bits / 2)) << (i * bits / 2)
        });
        half(a) | half(b) << 64
    }
    fn pairwise(bits: u32, a: u128, signed: bool) -> u128 {
        let half = bits / 2;
        map(bits, a, |v| {
            let (x, y) = (v & mask(half), v >> half);
            if signed { (sx(x, half) + sx(y, half)) as u128 } else { x + y }
        })
    }
    fn all_true(bits: u32, a: u128) -> u128 { (0..128 / bits).all(|i| a >> (i * bits) & mask(bits) != 0) as u128 }
    fn bitmask(bits: u32, a: u128) -> u128 { (0..128 / bits).fold(0, |r, i| r | (a >> (i * bits + bits - 1) & 1) << i) }
    fn ones(c: bool) -> u128 { if c { u128::MAX } else { 0 } }

    fn s(v: u128) -> f32 { f32::from_bits(v as u32) }
    fn d(v: u128) -> f64 { f64::from_bits(v as u64) }
    // WebAssembly leaves the sign and payload of computed NaNs open: give one no guest would see.
    fn us(v: f32) -> u128 { if v.is_nan() { 0xffc0_dead } else { v.to_bits() as u128 } }
    fn ud(v: f64) -> u128 { if v.is_nan() { 0xfff8_0000_dead_beef } else { v.to_bits() as u128 } }
    fn min32(a: f32, b: f32) -> f32 { if a.is_nan() || b.is_nan() { f32::NAN } else if a == b { f32::from_bits(a.to_bits() | b.to_bits()) } else { a.min(b) } }
    fn max32(a: f32, b: f32) -> f32 { if a.is_nan() || b.is_nan() { f32::NAN } else if a == b { f32::from_bits(a.to_bits() & b.to_bits()) } else { a.max(b) } }
    fn min64(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if a == b { f64::from_bits(a.to_bits() | b.to_bits()) } else { a.min(b) } }
    fn max64(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if a == b { f64::from_bits(a.to_bits() & b.to_bits()) } else { a.max(b) } }

    pub fn un(op: Un, a: u128) -> u128 {
        use Un::*;
        let (w, l) = (a as u32, a as u64);
        match op {
            I32Eqz => (w == 0) as u128,
            I32Clz => w.leading_zeros() as u128,
            I32Ctz => w.trailing_zeros() as u128,
            I32Popcnt => w.count_ones() as u128,
            I32Extend8S => w as i8 as i32 as u32 as u128,
            I32Extend16S => w as i16 as i32 as u32 as u128,
            I64Eqz => (l == 0) as u128,
            I32WrapI64 => w as u128,
            I64Clz => l.leading_zeros() as u128,
            I64Ctz => l.trailing_zeros() as u128,
            I64Popcnt => l.count_ones() as u128,
            I64Extend8S => l as i8 as i64 as u64 as u128,
            I64Extend16S => l as i16 as i64 as u64 as u128,
            I64Extend32S | I64ExtendI32S => w as i32 as i64 as u64 as u128,
            I64ExtendI32U => w as u128,
            F32Abs => (w & !(1 << 31)) as u128,
            F32Neg => (w ^ 1 << 31) as u128,
            F32Ceil => us(s(a).ceil()),
            F32Floor => us(s(a).floor()),
            F32Trunc => us(s(a).trunc()),
            F32Nearest => us(s(a).round_ties_even()),
            F32Sqrt => us(s(a).sqrt()),
            F64Abs => (l & !(1 << 63)) as u128,
            F64Neg => (l ^ 1 << 63) as u128,
            F64Ceil => ud(d(a).ceil()),
            F64Floor => ud(d(a).floor()),
            F64Trunc => ud(d(a).trunc()),
            F64Nearest => ud(d(a).round_ties_even()),
            F64Sqrt => ud(d(a).sqrt()),
            F32ConvertI32S => us(w as i32 as f32),
            F32ConvertI32U => us(w as f32),
            F32ReinterpretI32 | I32ReinterpretF32 | F64ReinterpretI64 | I64ReinterpretF64 => a,
            F32ConvertI64S => us(l as i64 as f32),
            F32ConvertI64U => us(l as f32),
            F32DemoteF64 => us(d(a) as f32),
            F64ConvertI32S => ud(w as i32 as f64),
            F64ConvertI32U => ud(w as f64),
            F64ConvertI64S => ud(l as i64 as f64),
            F64ConvertI64U => ud(l as f64),
            F64PromoteF32 => ud(s(a) as f64),
            I32TruncSatF32S => s(a) as i32 as u32 as u128,
            I32TruncSatF32U => s(a) as u32 as u128,
            I32TruncSatF64S => d(a) as i32 as u32 as u128,
            I32TruncSatF64U => d(a) as u32 as u128,
            I64TruncSatF32S => s(a) as i64 as u64 as u128,
            I64TruncSatF32U => s(a) as u64 as u128,
            I64TruncSatF64S => d(a) as i64 as u64 as u128,
            I64TruncSatF64U => d(a) as u64 as u128,
            I8x16Splat => map(8, 0, |_| a),
            I16x8Splat => map(16, 0, |_| a),
            I32x4Splat | F32x4Splat => map(32, 0, |_| a),
            I64x2Splat | F64x2Splat => map(64, 0, |_| a),
            V128AnyTrue => (a != 0) as u128,
            I8x16AllTrue => all_true(8, a),
            I16x8AllTrue => all_true(16, a),
            I32x4AllTrue => all_true(32, a),
            I64x2AllTrue => all_true(64, a),
            I8x16Bitmask => bitmask(8, a),
            I16x8Bitmask => bitmask(16, a),
            I32x4Bitmask => bitmask(32, a),
            I64x2Bitmask => bitmask(64, a),
            V128Not => !a,
            F32x4DemoteF64x2Zero => us(d(a) as f32) | us(d(a >> 64) as f32) << 32,
            F64x2PromoteLowF32x4 => ud(s(a) as f64) | ud(s(a >> 32) as f64) << 64,
            I8x16Abs => map(8, a, |v| sx(v, 8).unsigned_abs()),
            I16x8Abs => map(16, a, |v| sx(v, 16).unsigned_abs()),
            I32x4Abs => map(32, a, |v| sx(v, 32).unsigned_abs()),
            I64x2Abs => map(64, a, |v| sx(v, 64).unsigned_abs()),
            I8x16Neg => map(8, a, u128::wrapping_neg),
            I16x8Neg => map(16, a, u128::wrapping_neg),
            I32x4Neg => map(32, a, u128::wrapping_neg),
            I64x2Neg => map(64, a, u128::wrapping_neg),
            I8x16Popcnt => map(8, a, |v| v.count_ones() as u128),
            F32x4Ceil => map(32, a, |v| un(F32Ceil, v)),
            F32x4Floor => map(32, a, |v| un(F32Floor, v)),
            F32x4Trunc => map(32, a, |v| un(F32Trunc, v)),
            F32x4Nearest => map(32, a, |v| un(F32Nearest, v)),
            F32x4Abs => map(32, a, |v| un(F32Abs, v)),
            F32x4Neg => map(32, a, |v| un(F32Neg, v)),
            F32x4Sqrt => map(32, a, |v| un(F32Sqrt, v)),
            F64x2Ceil => map(64, a, |v| un(F64Ceil, v)),
            F64x2Floor => map(64, a, |v| un(F64Floor, v)),
            F64x2Trunc => map(64, a, |v| un(F64Trunc, v)),
            F64x2Nearest => map(64, a, |v| un(F64Nearest, v)),
            F64x2Abs => map(64, a, |v| un(F64Abs, v)),
            F64x2Neg => map(64, a, |v| un(F64Neg, v)),
            F64x2Sqrt => map(64, a, |v| un(F64Sqrt, v)),
            I16x8ExtaddPairwiseI8x16S => pairwise(16, a, true),
            I16x8ExtaddPairwiseI8x16U => pairwise(16, a, false),
            I32x4ExtaddPairwiseI16x8S => pairwise(32, a, true),
            I32x4ExtaddPairwiseI16x8U => pairwise(32, a, false),
            I16x8ExtendLowI8x16S => widen(16, false, true, a),
            I16x8ExtendHighI8x16S => widen(16, true, true, a),
            I16x8ExtendLowI8x16U => widen(16, false, false, a),
            I16x8ExtendHighI8x16U => widen(16, true, false, a),
            I32x4ExtendLowI16x8S => widen(32, false, true, a),
            I32x4ExtendHighI16x8S => widen(32, true, true, a),
            I32x4ExtendLowI16x8U => widen(32, false, false, a),
            I32x4ExtendHighI16x8U => widen(32, true, false, a),
            I64x2ExtendLowI32x4S => widen(64, false, true, a),
            I64x2ExtendHighI32x4S => widen(64, true, true, a),
            I64x2ExtendLowI32x4U => widen(64, false, false, a),
            I64x2ExtendHighI32x4U => widen(64, true, false, a),
            I32x4TruncSatF32x4S => map(32, a, |v| un(I32TruncSatF32S, v)),
            I32x4TruncSatF32x4U => map(32, a, |v| un(I32TruncSatF32U, v)),
            F32x4ConvertI32x4S => map(32, a, |v| un(F32ConvertI32S, v)),
            F32x4ConvertI32x4U => map(32, a, |v| un(F32ConvertI32U, v)),
            I32x4TruncSatF64x2SZero => un(I32TruncSatF64S, a & mask(64)) | un(I32TruncSatF64S, a >> 64) << 32,
            I32x4TruncSatF64x2UZero => un(I32TruncSatF64U, a & mask(64)) | un(I32TruncSatF64U, a >> 64) << 32,
            F64x2ConvertLowI32x4S => un(F64ConvertI32S, a) | un(F64ConvertI32S, a >> 32) << 64,
            F64x2ConvertLowI32x4U => un(F64ConvertI32U, a) | un(F64ConvertI32U, a >> 32) << 64,
        }
    }

    pub fn bin(op: Bin, a: u128, b: u128) -> u128 {
        use Bin::*;
        // Integer comparison and arithmetic by kind, lane size and signedness.
        let cmp = |bits: u32, signed: bool, f: fn(&i128, &i128) -> bool| zip(bits, a, b, |x, y| {
            ones(if signed { f(&sx(x, bits), &sx(y, bits)) } else { f(&(x as i128), &(y as i128)) })
        });
        let sat = |bits: u32, signed: bool, sub: bool| zip(bits, a, b, |x, y| {
            let (x, y, lo, hi) = if signed { (sx(x, bits), sx(y, bits), -(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1) }
                else { (x as i128, y as i128, 0, (1i128 << bits) - 1) };
            (if sub { x - y } else { x + y }).clamp(lo, hi) as u128
        });
        let pick = |bits: u32, signed: bool, max: bool| zip(bits, a, b, |x, y| {
            let less = if signed { sx(x, bits) < sx(y, bits) } else { x < y };
            if less != max { x } else { y }
        });
        let shl = |bits: u32| map(bits, a, |v| v << (b as u32 % bits));
        let shr = |bits: u32, signed: bool| map(bits, a, |v| {
            if signed { (sx(v, bits) >> (b as u32 % bits)) as u128 } else { v >> (b as u32 % bits) }
        });
        let ext = |bits: u32, high: bool, signed: bool| {
            zip(bits, widen(bits, high, signed, a), widen(bits, high, signed, b), |x, y| x.wrapping_mul(y))
        };
        let low32 = |v: u128| v & mask(32);
        let low64 = |v: u128| v & mask(64);
        match op {
            I32Eq => (a == b) as u128,
            I32Ne => (a != b) as u128,
            I32LtS => cmp(32, true, i128::lt) & 1,
            I32LtU => cmp(32, false, i128::lt) & 1,
            I32GtS => cmp(32, true, i128::gt) & 1,
            I32GtU => cmp(32, false, i128::gt) & 1,
            I32LeS => cmp(32, true, i128::le) & 1,
            I32LeU => cmp(32, false, i128::le) & 1,
            I32GeS => cmp(32, true, i128::ge) & 1,
            I32GeU => cmp(32, false, i128::ge) & 1,
            I32Add => low32(a.wrapping_add(b)),
            I32Sub => low32(a.wrapping_sub(b)),
            I32Mul => low32(a.wrapping_mul(b)),
            I32DivS => (a as i32).checked_div(b as i32).expect("i32.div_s trap") as u32 as u128,
            I32DivU => (a as u32).checked_div(b as u32).expect("i32.div_u trap") as u128,
            I32And | I64And | V128And => a & b,
            I32Or | I64Or | V128Or => a | b,
            I32Xor | I64Xor | V128Xor => a ^ b,
            I32Shl => low32(shl(32)),
            I32ShrS => low32(shr(32, true)),
            I32ShrU => low32(shr(32, false)),
            I32Rotl => (a as u32).rotate_left(b as u32 % 32) as u128,
            I32Rotr => (a as u32).rotate_right(b as u32 % 32) as u128,
            I64Eq => (a == b) as u128,
            I64Ne => (a != b) as u128,
            I64LtS => cmp(64, true, i128::lt) & 1,
            I64LtU => cmp(64, false, i128::lt) & 1,
            I64GtS => cmp(64, true, i128::gt) & 1,
            I64GtU => cmp(64, false, i128::gt) & 1,
            I64LeS => cmp(64, true, i128::le) & 1,
            I64LeU => cmp(64, false, i128::le) & 1,
            I64GeS => cmp(64, true, i128::ge) & 1,
            I64GeU => cmp(64, false, i128::ge) & 1,
            I64Add => low64(a.wrapping_add(b)),
            I64Sub => low64(a.wrapping_sub(b)),
            I64Mul => low64(a.wrapping_mul(b)),
            I64DivS => (a as i64).checked_div(b as i64).expect("i64.div_s trap") as u64 as u128,
            I64DivU => (a as u64).checked_div(b as u64).expect("i64.div_u trap") as u128,
            I64Shl => low64(shl(64)),
            I64ShrS => low64(shr(64, true)),
            I64ShrU => low64(shr(64, false)),
            I64Rotl => (a as u64).rotate_left(b as u32 % 64) as u128,
            I64Rotr => (a as u64).rotate_right(b as u32 % 64) as u128,
            F32Eq => (s(a) == s(b)) as u128,
            F32Ne => (s(a) != s(b)) as u128,
            F32Lt => (s(a) < s(b)) as u128,
            F32Gt => (s(a) > s(b)) as u128,
            F32Le => (s(a) <= s(b)) as u128,
            F32Ge => (s(a) >= s(b)) as u128,
            F64Eq => (d(a) == d(b)) as u128,
            F64Ne => (d(a) != d(b)) as u128,
            F64Lt => (d(a) < d(b)) as u128,
            F64Gt => (d(a) > d(b)) as u128,
            F64Le => (d(a) <= d(b)) as u128,
            F64Ge => (d(a) >= d(b)) as u128,
            F32Add => us(s(a) + s(b)),
            F32Sub => us(s(a) - s(b)),
            F32Mul => us(s(a) * s(b)),
            F32Div => us(s(a) / s(b)),
            F32Min => us(min32(s(a), s(b))),
            F32Max => us(max32(s(a), s(b))),
            F32Copysign => a & 0x7fff_ffff | b & 0x8000_0000,
            F64Add => ud(d(a) + d(b)),
            F64Sub => ud(d(a) - d(b)),
            F64Mul => ud(d(a) * d(b)),
            F64Div => ud(d(a) / d(b)),
            F64Min => ud(min64(d(a), d(b))),
            F64Max => ud(max64(d(a), d(b))),
            F64Copysign => a & (1 << 63) - 1 | b & 1 << 63,
            I8x16Shl => shl(8), I16x8Shl => shl(16), I32x4Shl => shl(32), I64x2Shl => shl(64),
            I8x16ShrS => shr(8, true), I16x8ShrS => shr(16, true), I32x4ShrS => shr(32, true), I64x2ShrS => shr(64, true),
            I8x16ShrU => shr(8, false), I16x8ShrU => shr(16, false), I32x4ShrU => shr(32, false), I64x2ShrU => shr(64, false),
            I8x16Swizzle => map(8, b, |i| if i < 16 { a >> (i * 8) } else { 0 }),
            I8x16Eq => cmp(8, false, i128::eq), I16x8Eq => cmp(16, false, i128::eq), I32x4Eq => cmp(32, false, i128::eq), I64x2Eq => cmp(64, false, i128::eq),
            I8x16Ne => cmp(8, false, i128::ne), I16x8Ne => cmp(16, false, i128::ne), I32x4Ne => cmp(32, false, i128::ne), I64x2Ne => cmp(64, false, i128::ne),
            I8x16LtS => cmp(8, true, i128::lt), I16x8LtS => cmp(16, true, i128::lt), I32x4LtS => cmp(32, true, i128::lt), I64x2LtS => cmp(64, true, i128::lt),
            I8x16GtS => cmp(8, true, i128::gt), I16x8GtS => cmp(16, true, i128::gt), I32x4GtS => cmp(32, true, i128::gt), I64x2GtS => cmp(64, true, i128::gt),
            I8x16LeS => cmp(8, true, i128::le), I16x8LeS => cmp(16, true, i128::le), I32x4LeS => cmp(32, true, i128::le), I64x2LeS => cmp(64, true, i128::le),
            I8x16GeS => cmp(8, true, i128::ge), I16x8GeS => cmp(16, true, i128::ge), I32x4GeS => cmp(32, true, i128::ge), I64x2GeS => cmp(64, true, i128::ge),
            I8x16LtU => cmp(8, false, i128::lt), I16x8LtU => cmp(16, false, i128::lt), I32x4LtU => cmp(32, false, i128::lt),
            I8x16GtU => cmp(8, false, i128::gt), I16x8GtU => cmp(16, false, i128::gt), I32x4GtU => cmp(32, false, i128::gt),
            I8x16LeU => cmp(8, false, i128::le), I16x8LeU => cmp(16, false, i128::le), I32x4LeU => cmp(32, false, i128::le),
            I8x16GeU => cmp(8, false, i128::ge), I16x8GeU => cmp(16, false, i128::ge), I32x4GeU => cmp(32, false, i128::ge),
            F32x4Eq => zip(32, a, b, |x, y| ones(s(x) == s(y))), F32x4Ne => zip(32, a, b, |x, y| ones(s(x) != s(y))),
            F32x4Lt => zip(32, a, b, |x, y| ones(s(x) < s(y))), F32x4Gt => zip(32, a, b, |x, y| ones(s(x) > s(y))),
            F32x4Le => zip(32, a, b, |x, y| ones(s(x) <= s(y))), F32x4Ge => zip(32, a, b, |x, y| ones(s(x) >= s(y))),
            F64x2Eq => zip(64, a, b, |x, y| ones(d(x) == d(y))), F64x2Ne => zip(64, a, b, |x, y| ones(d(x) != d(y))),
            F64x2Lt => zip(64, a, b, |x, y| ones(d(x) < d(y))), F64x2Gt => zip(64, a, b, |x, y| ones(d(x) > d(y))),
            F64x2Le => zip(64, a, b, |x, y| ones(d(x) <= d(y))), F64x2Ge => zip(64, a, b, |x, y| ones(d(x) >= d(y))),
            V128Andnot => a & !b,
            I8x16NarrowI16x8S => narrow(16, a, b, -128, 127),
            I8x16NarrowI16x8U => narrow(16, a, b, 0, 255),
            I16x8NarrowI32x4S => narrow(32, a, b, -0x8000, 0x7fff),
            I16x8NarrowI32x4U => narrow(32, a, b, 0, 0xffff),
            I8x16Add => zip(8, a, b, u128::wrapping_add), I16x8Add => zip(16, a, b, u128::wrapping_add),
            I32x4Add => zip(32, a, b, u128::wrapping_add), I64x2Add => zip(64, a, b, u128::wrapping_add),
            I8x16Sub => zip(8, a, b, u128::wrapping_sub), I16x8Sub => zip(16, a, b, u128::wrapping_sub),
            I32x4Sub => zip(32, a, b, u128::wrapping_sub), I64x2Sub => zip(64, a, b, u128::wrapping_sub),
            I16x8Mul => zip(16, a, b, u128::wrapping_mul), I32x4Mul => zip(32, a, b, u128::wrapping_mul), I64x2Mul => zip(64, a, b, u128::wrapping_mul),
            I8x16AddSatS => sat(8, true, false), I8x16AddSatU => sat(8, false, false), I8x16SubSatS => sat(8, true, true), I8x16SubSatU => sat(8, false, true),
            I16x8AddSatS => sat(16, true, false), I16x8AddSatU => sat(16, false, false), I16x8SubSatS => sat(16, true, true), I16x8SubSatU => sat(16, false, true),
            I8x16MinS => pick(8, true, false), I8x16MinU => pick(8, false, false), I8x16MaxS => pick(8, true, true), I8x16MaxU => pick(8, false, true),
            I16x8MinS => pick(16, true, false), I16x8MinU => pick(16, false, false), I16x8MaxS => pick(16, true, true), I16x8MaxU => pick(16, false, true),
            I32x4MinS => pick(32, true, false), I32x4MinU => pick(32, false, false), I32x4MaxS => pick(32, true, true), I32x4MaxU => pick(32, false, true),
            I8x16AvgrU => zip(8, a, b, |x, y| (x + y + 1) >> 1), I16x8AvgrU => zip(16, a, b, |x, y| (x + y + 1) >> 1),
            I16x8Q15mulrSatS => zip(16, a, b, |x, y| (((sx(x, 16) * sx(y, 16)) + 0x4000) >> 15).min(0x7fff) as u128),
            I32x4DotI16x8S => zip(32, a, b, |x, y| {
                let part = |k: u32| sx(x >> k & 0xffff, 16) * sx(y >> k & 0xffff, 16);
                (part(0) + part(16)) as u128
            }),
            I16x8ExtmulLowI8x16S => ext(16, false, true), I16x8ExtmulHighI8x16S => ext(16, true, true),
            I16x8ExtmulLowI8x16U => ext(16, false, false), I16x8ExtmulHighI8x16U => ext(16, true, false),
            I32x4ExtmulLowI16x8S => ext(32, false, true), I32x4ExtmulHighI16x8S => ext(32, true, true),
            I32x4ExtmulLowI16x8U => ext(32, false, false), I32x4ExtmulHighI16x8U => ext(32, true, false),
            I64x2ExtmulLowI32x4S => ext(64, false, true), I64x2ExtmulHighI32x4S => ext(64, true, true),
            I64x2ExtmulLowI32x4U => ext(64, false, false), I64x2ExtmulHighI32x4U => ext(64, true, false),
            F32x4Add => zip(32, a, b, |x, y| bin(F32Add, x, y)), F32x4Sub => zip(32, a, b, |x, y| bin(F32Sub, x, y)),
            F32x4Mul => zip(32, a, b, |x, y| bin(F32Mul, x, y)), F32x4Div => zip(32, a, b, |x, y| bin(F32Div, x, y)),
            F32x4Min => zip(32, a, b, |x, y| bin(F32Min, x, y)), F32x4Max => zip(32, a, b, |x, y| bin(F32Max, x, y)),
            F32x4Pmin => zip(32, a, b, |x, y| if s(y) < s(x) { y } else { x }), F32x4Pmax => zip(32, a, b, |x, y| if s(x) < s(y) { y } else { x }),
            F64x2Add => zip(64, a, b, |x, y| bin(F64Add, x, y)), F64x2Sub => zip(64, a, b, |x, y| bin(F64Sub, x, y)),
            F64x2Mul => zip(64, a, b, |x, y| bin(F64Mul, x, y)), F64x2Div => zip(64, a, b, |x, y| bin(F64Div, x, y)),
            F64x2Min => zip(64, a, b, |x, y| bin(F64Min, x, y)), F64x2Max => zip(64, a, b, |x, y| bin(F64Max, x, y)),
            F64x2Pmin => zip(64, a, b, |x, y| if d(y) < d(x) { y } else { x }), F64x2Pmax => zip(64, a, b, |x, y| if d(x) < d(y) { y } else { x }),
        }
    }

    fn lane_bits(lane: Lane) -> u32 { 128 / lane.count() as u32 }
    pub fn extract(lane: Lane, idx: u8, a: u128) -> u128 {
        let bits = lane_bits(lane);
        let v = a >> (idx as u32 * bits) & mask(bits);
        if matches!(lane, Lane::I8x16S | Lane::I16x8S) { sx(v, bits) as u32 as u128 } else { v }
    }
    pub fn replace(lane: Lane, idx: u8, a: u128, v: u128) -> u128 {
        let (bits, at) = (lane_bits(lane), idx as u32 * lane_bits(lane));
        a & !(mask(bits) << at) | (v & mask(bits)) << at
    }
    pub fn shuffle(lanes: &[u8; 16], a: u128, b: u128) -> u128 {
        let (a, b) = (a.to_le_bytes(), b.to_le_bytes());
        u128::from_le_bytes(lanes.map(|i| if i < 16 { a[i as usize] } else { b[i as usize - 16] }))
    }
}

#[cfg(test)]
mod tests {
    use super::super::ir::eval::{Flat, run};
    use super::super::translate::tests::region;
    use crate::cpu::state::CPSR_T;
    use crate::cpu::{CpuState, Trap, neon, vfp};

    /// Code sits just below the data, so that literal loads reach it.
    const CODE: u32 = DATA - 64;
    const DATA: u32 = 0x8000_1000;
    const BYTES: u32 = 512;

    #[derive(Clone)]
    struct Machine { cpu: CpuState, mem: Flat }
    impl Machine {
        /// The model: the interpreter.
        fn step(&mut self, insn: u32) -> Result<(), Trap> {
            if insn >> 28 == 15 { neon::step(&mut self.cpu, &mut self.mem, insn) } else { vfp::step(&mut self.cpu, &mut self.mem, insn) }
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) }
        fn below(&mut self, n: u64) -> u64 { (self.next() >> 20) % n }
        fn pick<T: Copy>(&mut self, v: &[T]) -> T { v[self.below(v.len() as u64) as usize] }
    }
    const SINGLES: [u32; 24] = [
        0, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x3f00_0000, 0x4040_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x0080_0000, 0x8080_0000,
        0x007f_ffff, 1, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x7f80_0001, 0x4f00_0000, 0xcf00_0000, 0x4f80_0000, 0x4eff_ffff,
        0x3eff_ffff, 0x477f_efff, 0x477f_f000, 0x387f_ffff,
    ];
    const DOUBLES: [u64; 16] = [
        0, 1 << 63, 0x3ff << 52, 0x3fe << 52, 0x7fef_ffff_ffff_ffff, 1 << 52, (1 << 52) - 1, 1, 0x7ff << 52, 0xfff << 52,
        0x7ff8 << 48, 0x7ff0_0000_0000_0001, 0x41df_ffff_ffc0_0000, 0xc1e0_0000_0000_0000, 0x3810_0000_0000_0000, 0x47ef_ffff_f000_0000,
    ];
    /// Register contents: ordinary numbers if `plain`, else anything.
    fn double_word(r: &mut Rng, plain: bool) -> u64 {
        let single = |r: &mut Rng| match r.below(6) {
            0 => 0,
            1 | 2 => (r.below(4096) as f32 / 16.0 - 100.0).to_bits(),
            _ => (r.next() as u32) & 0x807f_ffff | (112 + r.below(32) as u32) << 23,
        } as u64;
        if plain {
            return match r.below(5) {
                0 => (r.below(100_000) as f64 / 8.0 - 1000.0).to_bits(),
                1 => r.next() & 0x800f_ffff_ffff_ffff | (1008 + r.below(32)) << 52,
                _ => single(r) | single(r) << 32,
            };
        }
        match r.below(9) {
            0 | 1 => r.next(),
            2 | 3 => r.pick(&SINGLES) as u64 | (r.pick(&SINGLES) as u64) << 32,
            4 => r.pick(&DOUBLES),
            5 => r.pick(&SINGLES) as u64 | single(r) << 32,
            6 => { let b = r.pick(&[0u64, 1, 0x7f, 0x80, 0x81, 0xff]); (0..8).fold(0, |v, i| v | if r.below(3) == 0 { r.below(256) } else { b } << (i * 8)) }
            7 => { let h = r.pick(&[0u64, 1, 0x7fff, 0x8000, 0xffff, 0xfff8, 8, 0xfff0]); h | h << 16 | h << 32 | r.pick(&[h, 0x7c00, 0x3c00]) << 48 }
            _ => r.pick(&[0, 1, 1 << 63, u64::MAX, u64::MAX >> 1, 0x8000_0000_8000_0000, 0x7fff_ffff_7fff_ffff, 0xffff_ffe0, 33, 64, 0xc0]),
        }
    }
    fn machine(r: &mut Rng, plain: bool) -> Machine {
        let mut cpu = CpuState::new(0);
        cpu.cp15.cpacr = 0xf << 20;
        cpu.fpexc = 1 << 30;
        cpu.cpsr = 0x10 | (r.below(16) as u32) << 28;
        for d in &mut cpu.d { *d = double_word(r, plain) }
        // Flush-to-zero and default NaN are what iOS threads run with, but nothing may depend on it.
        cpu.fpscr = if plain { 0x0300_0010 } else { r.pick(&[0x0300_0010, 0x0300_0010, 0, 0x10, 0x0800_0010, 0x0300_0000, 0x0080_0010, 0x0700_009f, 0xf800_0010]) };
        for x in &mut cpu.r { *x = DATA + 128 + r.below(if plain { 32 } else { 256 }) as u32 * if r.below(8) == 0 { 1 } else { 4 } }
        cpu.r[15] = 0;
        cpu.next_pc = CODE;
        if r.below(4) == 0 { cpu.cpsr |= CPSR_T }
        let mut mem = Flat { base: DATA, bytes: vec![0; BYTES as usize], faults: vec![] };
        for b in mem.bytes.chunks_exact_mut(8) { b.copy_from_slice(&double_word(r, plain).to_le_bytes()) }
        Machine { cpu, mem }
    }
    /// Checks the translation of `insns` against the model from state `m`. Returns the number of
    /// instructions that ran translated, or `None` if one of them is left to the interpreter.
    fn check(insns: &[u32], m: &Machine) -> Option<usize> {
        let thumb = m.cpu.thumb();
        let mut code = vec![];
        for &i in insns {
            let w = match i >> 24 {
                _ if !thumb => i,
                0xf4 => i | 0x0d00_0000,
                0xf2 | 0xf3 => 0xef00_0000 | (i & 1 << 24) << 4 | i & 0x00ff_ffff,
                _ => i,
            };
            let w = if thumb { w.rotate_right(16) } else { w };
            code.extend(w.to_le_bytes());
        }
        // UDF, which every translation stops at.
        code.extend(if thumb { 0xde00_de00u32 } else { 0xe7f0_00f0 }.to_le_bytes());
        let r = region(&code, &m.cpu);
        let mut jit = m.clone();
        run(&r, &mut jit.cpu, &mut jit.mem, 1000);
        let done = ((jit.cpu.next_pc - CODE) / 4) as usize;
        assert!(done <= insns.len());
        let mut model = m.clone();
        for &i in &insns[..done] {
            model.cpu.r[15] = model.cpu.next_pc;
            assert_eq!(model.step(i), Ok(()), "{i:08x} of {insns:08x?} is not valid");
            model.cpu.r[15] = 0;
            model.cpu.next_pc += 4;
        }
        assert!(jit.cpu == model.cpu && jit.mem == model.mem, "{insns:08x?}\n from {:x?}\n  jit {:x?}\nmodel {:x?}\n{r}", m.cpu, jit.cpu, model.cpu);
        (r.insns as usize >= insns.len()).then_some(done)
    }
    /// A random encoding from the three spaces; most have legal register numbers.
    fn encoding(r: &mut Rng, few: bool) -> u32 {
        let x = r.next() as u32;
        let mut i = match r.below(8) {
            0..=3 => 0xf200_0000 | x & 0x01ff_ffff,
            4 => 0xf400_0000 | x & 0x00ef_ffff,
            5 | 6 => 0xee00_0a00 | x & 0x00ff_f1ff,
            _ => 0xec00_0a00 | x & 0x01ff_f13f,
        };
        if r.below(4) != 0 && i >> 28 == 15 { i &= !0x0000_1001; if i >> 24 != 0xf4 { i &= !0x0001_0000 } }
        if few { i &= !0x0040_c0a8; if i >> 24 != 0xf4 && i >> 25 != 0x76 { i &= !0x0008_0080 } }
        i
    }

    #[test]
    fn single_instructions_match_the_interpreter() {
        let mut r = Rng(0x1234_5678_9abc_def1);
        let (mut translated, mut ran) = (0u32, 0u32);
        for _ in 0..60_000 {
            let i = encoding(&mut r, false);
            let plain = r.below(3) == 0;
            let m = machine(&mut r, plain);
            if let Some(n) = check(&[i], &m) { translated += 1; ran += n as u32 }
        }
        // Not vacuous: many encodings are handled, and most of those also pass their guards.
        assert!(translated > 15_000 && ran * 3 > translated * 2, "{ran} of {translated}");
    }
    /// Products, quotients and fused sums next to the smallest normal number, the largest one and
    /// the midpoints between neighbours, where rounding and tininess detection are delicate.
    #[test]
    fn results_at_the_edges_match_the_interpreter() {
        let mut r = Rng(0x0dd5_1234_9876_5431);
        let mut ran = 0;
        for k in 0..15_000u32 {
            let mut m = machine(&mut r, true);
            let near = |r: &mut Rng, v: u64| v.wrapping_add(r.below(5)).wrapping_sub(2);
            let a = 1.0 + (r.next() >> 41) as f64 / (1u64 << 23) as f64;
            // The low halves of D0, D1 and D2 are S0, S2 and S4: a product near a chosen value.
            let target = f32::from_bits(near(&mut r, [0x0080_0000, 0x7f7f_ffff, 0x3f80_0000][k as usize % 3]) as u32) as f64;
            let scale = [2f64.powi(-60), 2f64.powi(60), 1.0][k as usize % 3];
            let (x, y) = ((a * scale) as f32, (target / (a * scale)) as f32);
            m.cpu.d[1] = x.to_bits() as u64 * 0x1_0000_0001;
            m.cpu.d[2] = near(&mut r, y.to_bits() as u64) as u32 as u64 * 0x1_0000_0001;
            // The accumulator moves the sum onto a midpoint of its neighbours, or cancels it.
            let p = f32::from_bits(m.cpu.d[1] as u32) as f64 * f32::from_bits(m.cpu.d[2] as u32) as f64;
            m.cpu.d[0] = r.pick(&[-p as f32, (p * 2f64.powi(24)) as f32, (p * 2f64.powi(25)) as f32, (p * 2f64.powi(-24)) as f32]).to_bits() as u64 * 0x1_0000_0001;
            // VMUL, VMLA, VMLS, VFMA, VDIV in S registers, then VMUL, VMLA and VFMA in D registers.
            for i in [0xee21_0a02, 0xee01_0a02, 0xee01_0a42, 0xeea1_0a02, 0xee81_0a02, 0xf301_0d12, 0xf201_0d12, 0xf201_0c12] {
                ran += check(&[i], &m).unwrap();
            }
            let target = f64::from_bits(near(&mut r, [1 << 52, 0x7fef_ffff_ffff_ffff, 0x3ff << 52][k as usize % 3]));
            let scale = [2f64.powi(-500), 2f64.powi(500), 1.0][k as usize % 3];
            m.cpu.d[1] = (a * scale).to_bits();
            m.cpu.d[2] = near(&mut r, (target / (a * scale)).to_bits());
            // VMUL.F64 and VDIV.F64, and VCVT.F32.F64 next to a single-precision edge.
            for i in [0xee21_0b02, 0xee81_0b02] { ran += check(&[i], &m).unwrap() }
            let edge = f32::from_bits(near(&mut r, [0x0080_0000, 0x7f7f_fffd, 0x3f80_0000][k as usize % 3]) as u32) as f64;
            let edge = edge * (1.0 + r.pick(&[-1.0, 0.0, 1.0]) * 2f64.powi(-25));
            m.cpu.d[2] = near(&mut r, edge.to_bits());
            ran += check(&[0xeeb7_0bc2], &m).unwrap();
        }
        assert!(ran > 60_000, "{ran}");
    }
    /// Every distinct operand of the estimates and of half-to-single conversion, and singles around
    /// half-precision midpoints.
    #[test]
    fn estimates_and_halves_match_the_interpreter() {
        let mut m = machine(&mut Rng(1), true);
        let mut ran = 0;
        let mut both = |m: &mut Machine, v: [u32; 4], insns: &[u32]| {
            m.cpu.d[2] = v[0] as u64 | (v[1] as u64) << 32;
            m.cpu.d[3] = v[2] as u64 | (v[3] as u64) << 32;
            for &i in insns { ran += check(&[i], m).unwrap() }
        };
        // VRECPE.F32 and VRSQRTE.F32 on D2; the result depends on the top 17 bits.
        for x in (0..1u32 << 16).step_by(2) { both(&mut m, [x << 16, (x + 1) << 16 | 0xffff, 0, 0], &[0xf3bb_0502, 0xf3bb_0582]) }
        // VCVT.F32.F16 on D2, then VCVTB and VCVTT.
        for x in (0..1u32 << 16).step_by(4) {
            both(&mut m, [x | (x + 1) << 16, (x + 2) | (x + 3) << 16, 0, 0], &[0xf3b6_0702]);
            if x % 32 == 0 { both(&mut m, [x + x / 32 % 32 << 16 | 0x3c00, 0, 0, 0], &[0xeeb2_0a42, 0xeeb2_0ac2]) }
        }
        // VCVT.F16.F32 on Q1, then VCVTB on S4, from the smallest normal half to infinity.
        for x in (0..1u32 << 16).step_by(3) {
            let v = (x & 0x8000) << 16 | (0x1_c400 + (x & 0x7fff)) << 13;
            both(&mut m, [v, v | 0xfff, v | 0x1000, v | 0x1001], &[0xf3b6_0602]);
            if x % 8 == 0 { both(&mut m, [v | 0x1000, 0, 0, 0], &[0xeeb3_0a42]) }
        }
        assert!(ran > 90_000, "{ran}");
    }
    /// Every way of writing a register must end what is known about the registers it overlaps.
    #[test]
    fn overlapping_writes_end_facts() {
        let mut m = machine(&mut Rng(5), true);
        (m.cpu.r[0], m.cpu.r[1]) = (1, 0);
        m.cpu.d[1] = 0x3f80_0001_3f80_0001;
        m.cpu.d[2] = 0x3f80_0001_3f80_0001;
        // VADD.F32 S0, S2, S4, a write that leaves 1 in S0, VADD.F32 S6, S0, S2: VMOV S0, R0;
        // VMOV D0, R0, R1; VMOV.32 D0[0], R0; VMOV.I32 D0, #1; VMOV.I32 Q0, #1.
        for write in [0xee00_0a10, 0xec41_0b10, 0xee00_0b10, 0xf280_0011, 0xf280_0051] {
            assert_eq!(check(&[0xee31_0a02, write, 0xee30_3a01], &m), Some(2), "{write:x}");
        }
        // VADD.F64 D0, D1, D2, then VMOV S1, R1 or VMOV.32 D0[1], R1, then VADD.F64 D3, D0, D1.
        for write in [0xee00_1a90, 0xee20_1b10] {
            assert_eq!(check(&[0xee31_0b02, write, 0xee30_3b01], &m), Some(2), "{write:x}");
        }
    }
    /// Facts proven by one instruction must still hold when a later one relies on them.
    #[test]
    fn sequences_match_the_interpreter() {
        let mut r = Rng(0xfeed_beef_1234_0001);
        let mut long = 0;
        for _ in 0..8_000 {
            let probe = machine(&mut r, true);
            let mut insns = vec![];
            while insns.len() < 6 {
                let i = encoding(&mut r, true);
                if check(&[i], &probe).is_some() { insns.push(i) }
            }
            let plain = r.below(2) == 0;
            let m = machine(&mut r, plain);
            long += (check(&insns, &m) >= Some(4)) as u32;
        }
        assert!(long > 800, "{long}");
    }
}
