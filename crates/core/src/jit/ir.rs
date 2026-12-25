//! Block IR between the ARM decoder (`translate`), the VFP/NEON lowering (`simd`) and `emit`.
//!
//! A [`Region`] is a small control-flow graph of guest code from one 4 KiB page. All operations of
//! all blocks live in `Region::insts`; a [`Val`] is the index of the operation that defines it and
//! is only used inside the block (or exit stub) containing that definition.
//!
//! Mutable state is held in 32-bit variables ([`Var`]), one wasm local each:
//! * at region entry every variable in `Region::load` is read from `Var::home()`; all others are 0;
//! * a `Get` yields the variable's value at that point, so it must not be moved past a `Set` of the
//!   same variable;
//! * leaving through an [`Exit`] means: run its `stub`, write every variable in `Region::store` back
//!   to its home, set `next_pc` to `Exit::pc` (or to `Var::PC` when `None`) and return `Exit::code`.
//!
//! VFP/NEON registers and other state are accessed in place with `LoadState`/`StoreState`.
//!
//! Precise faults: every operation that can fail names an exit with `BlockExit::Interpret` and the
//! address of its instruction. The translator orders operations so that no guest-visible effect of
//! an instruction precedes its last operation that can fail, except idempotent earlier stores.
//!
//! Structure: blocks are ordered so that `Target::Block` always goes to a higher index and
//! `Target::Loop` to the same or a lower one. `Region::loops` lists the loop spans, which are
//! disjoint or nested and are only entered through their first block, so they map to wasm `loop`s.
use super::{BlockExit, BlockKey};
use crate::cpu::state::CpuState;
use std::fmt;
use std::mem::offset_of;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Val(pub u16);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u16);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExitId(pub u16);
/// Index into `Region::pool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PoolId(pub u16);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty { I32, I64, F32, F64, V128 }

/// A 32-bit mutable variable. 0..=14 are the guest registers R0-R14.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Var(pub u8);
impl Var {
    /// Target of an exit without a static `pc`, already aligned for its instruction set.
    pub const PC: Var = Var(15);
    pub const CPSR: Var = Var(16);
    /// NZCV in bits 31:28 (other bits are junk), loaded from the CPSR; only exit stubs write it back.
    pub const FLAGS: Var = Var(17);
    // Sources of lazily evaluated flags; their meaning is private to `translate`.
    pub const NZ: Var = Var(18);
    pub const C: Var = Var(19);
    pub const A: Var = Var(20);
    pub const B: Var = Var(21);
    pub const LAZY_NZ: Var = Var(22);
    pub const LAZY_C: Var = Var(23);
    pub const LAZY_V: Var = Var(24);
    pub const COUNT: usize = 25;
    pub fn bit(self) -> u32 { 1 << self.0 }
    /// Byte offset in `CpuState` that the variable is loaded from.
    pub fn home(self) -> Option<usize> {
        match self.0 {
            0..=14 => Some(offset_of!(CpuState, r) + self.0 as usize * 4),
            16 | 17 => Some(offset_of!(CpuState, cpsr)),
            _ => None,
        }
    }
}
impl fmt::Debug for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const NAMES: [&str; 10] = ["pc", "cpsr", "flags", "nz", "c", "a", "b", "lazy_nz", "lazy_c", "lazy_v"];
        match self.0 { n @ 0..=14 => write!(f, "r{n}"), n => f.write_str(NAMES.get(n as usize - 15).unwrap_or(&"?")) }
    }
}

/// Width and conversion of one memory access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mem { U8, S8, U16, S16, I32, I64, F32, F64, V128 }
impl Mem {
    pub fn bytes(self) -> u32 {
        match self { Mem::U8 | Mem::S8 => 1, Mem::U16 | Mem::S16 => 2, Mem::I32 | Mem::F32 => 4, Mem::I64 | Mem::F64 => 8, Mem::V128 => 16 }
    }
    /// Type of the loaded or stored value.
    pub fn ty(self) -> Ty {
        match self { Mem::I64 => Ty::I64, Mem::F32 => Ty::F32, Mem::F64 => Ty::F64, Mem::V128 => Ty::V128, _ => Ty::I32 }
    }
}

/// Opcode plus the scalar type; discriminants are encoded as described at [`Un::wasm`].
macro_rules! wasm_ops {
    ($(#[$m:meta])* $name:ident -> $sig:ty { $([$($t:ident)*] $($v:ident = $c:literal),+;)+ }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(u16)]
        pub enum $name { $($($v = $c),+),+ }
        impl $name {
            /// Operand types, then the result type.
            pub fn sig(self) -> $sig { match self { $($($name::$v)|+ => ($(Ty::$t),*)),+ } }
            /// `(prefix byte, opcode)`. The opcode after a prefix is LEB128 encoded.
            pub fn wasm(self) -> (Option<u8>, u32) {
                let c = self as u16;
                if c < 0x100 { (None, c as u32) } else { (Some((c >> 8) as u8), c as u32 & 0xff) }
            }
            #[cfg(test)]
            pub const ALL: &'static [$name] = &[$($($name::$v),+),+];
        }
    };
}

wasm_ops! {
    /// One-operand operations; each is exactly the wasm instruction of the same name.
    Un -> (Ty, Ty) {
        [I32 I32] I32Eqz = 0x45, I32Clz = 0x67, I32Ctz = 0x68, I32Popcnt = 0x69, I32Extend8S = 0xc0, I32Extend16S = 0xc1;
        [I64 I32] I64Eqz = 0x50, I32WrapI64 = 0xa7;
        [I64 I64] I64Clz = 0x79, I64Ctz = 0x7a, I64Popcnt = 0x7b, I64Extend8S = 0xc2, I64Extend16S = 0xc3, I64Extend32S = 0xc4;
        [I32 I64] I64ExtendI32S = 0xac, I64ExtendI32U = 0xad;
        [F32 F32] F32Abs = 0x8b, F32Neg = 0x8c, F32Ceil = 0x8d, F32Floor = 0x8e, F32Trunc = 0x8f, F32Nearest = 0x90, F32Sqrt = 0x91;
        [F64 F64] F64Abs = 0x99, F64Neg = 0x9a, F64Ceil = 0x9b, F64Floor = 0x9c, F64Trunc = 0x9d, F64Nearest = 0x9e, F64Sqrt = 0x9f;
        [I32 F32] F32ConvertI32S = 0xb2, F32ConvertI32U = 0xb3, F32ReinterpretI32 = 0xbe;
        [I64 F32] F32ConvertI64S = 0xb4, F32ConvertI64U = 0xb5;
        [F64 F32] F32DemoteF64 = 0xb6;
        [I32 F64] F64ConvertI32S = 0xb7, F64ConvertI32U = 0xb8;
        [I64 F64] F64ConvertI64S = 0xb9, F64ConvertI64U = 0xba, F64ReinterpretI64 = 0xbf;
        [F32 F64] F64PromoteF32 = 0xbb;
        [F32 I32] I32ReinterpretF32 = 0xbc, I32TruncSatF32S = 0xfc00, I32TruncSatF32U = 0xfc01;
        [F64 I32] I32TruncSatF64S = 0xfc02, I32TruncSatF64U = 0xfc03;
        [F32 I64] I64TruncSatF32S = 0xfc04, I64TruncSatF32U = 0xfc05;
        [F64 I64] I64ReinterpretF64 = 0xbd, I64TruncSatF64S = 0xfc06, I64TruncSatF64U = 0xfc07;
        [I32 V128] I8x16Splat = 0xfd0f, I16x8Splat = 0xfd10, I32x4Splat = 0xfd11;
        [I64 V128] I64x2Splat = 0xfd12;
        [F32 V128] F32x4Splat = 0xfd13;
        [F64 V128] F64x2Splat = 0xfd14;
        [V128 I32] V128AnyTrue = 0xfd53, I8x16AllTrue = 0xfd63, I8x16Bitmask = 0xfd64, I16x8AllTrue = 0xfd83, I16x8Bitmask = 0xfd84,
            I32x4AllTrue = 0xfda3, I32x4Bitmask = 0xfda4, I64x2AllTrue = 0xfdc3, I64x2Bitmask = 0xfdc4;
        [V128 V128] V128Not = 0xfd4d, F32x4DemoteF64x2Zero = 0xfd5e, F64x2PromoteLowF32x4 = 0xfd5f,
            I8x16Abs = 0xfd60, I8x16Neg = 0xfd61, I8x16Popcnt = 0xfd62,
            F32x4Ceil = 0xfd67, F32x4Floor = 0xfd68, F32x4Trunc = 0xfd69, F32x4Nearest = 0xfd6a,
            F64x2Ceil = 0xfd74, F64x2Floor = 0xfd75, F64x2Trunc = 0xfd7a, F64x2Nearest = 0xfd94,
            I16x8ExtaddPairwiseI8x16S = 0xfd7c, I16x8ExtaddPairwiseI8x16U = 0xfd7d,
            I32x4ExtaddPairwiseI16x8S = 0xfd7e, I32x4ExtaddPairwiseI16x8U = 0xfd7f,
            I16x8Abs = 0xfd80, I16x8Neg = 0xfd81,
            I16x8ExtendLowI8x16S = 0xfd87, I16x8ExtendHighI8x16S = 0xfd88, I16x8ExtendLowI8x16U = 0xfd89, I16x8ExtendHighI8x16U = 0xfd8a,
            I32x4Abs = 0xfda0, I32x4Neg = 0xfda1,
            I32x4ExtendLowI16x8S = 0xfda7, I32x4ExtendHighI16x8S = 0xfda8, I32x4ExtendLowI16x8U = 0xfda9, I32x4ExtendHighI16x8U = 0xfdaa,
            I64x2Abs = 0xfdc0, I64x2Neg = 0xfdc1,
            I64x2ExtendLowI32x4S = 0xfdc7, I64x2ExtendHighI32x4S = 0xfdc8, I64x2ExtendLowI32x4U = 0xfdc9, I64x2ExtendHighI32x4U = 0xfdca,
            F32x4Abs = 0xfde0, F32x4Neg = 0xfde1, F32x4Sqrt = 0xfde3, F64x2Abs = 0xfdec, F64x2Neg = 0xfded, F64x2Sqrt = 0xfdef,
            I32x4TruncSatF32x4S = 0xfdf8, I32x4TruncSatF32x4U = 0xfdf9, F32x4ConvertI32x4S = 0xfdfa, F32x4ConvertI32x4U = 0xfdfb,
            I32x4TruncSatF64x2SZero = 0xfdfc, I32x4TruncSatF64x2UZero = 0xfdfd, F64x2ConvertLowI32x4S = 0xfdfe, F64x2ConvertLowI32x4U = 0xfdff;
    }
}
wasm_ops! {
    /// Two-operand operations; each is exactly the wasm instruction of the same name, so shift
    /// counts are modulo the width and `Div*` traps: guard the operands.
    Bin -> (Ty, Ty, Ty) {
        [I32 I32 I32] I32Eq = 0x46, I32Ne = 0x47, I32LtS = 0x48, I32LtU = 0x49, I32GtS = 0x4a, I32GtU = 0x4b,
            I32LeS = 0x4c, I32LeU = 0x4d, I32GeS = 0x4e, I32GeU = 0x4f,
            I32Add = 0x6a, I32Sub = 0x6b, I32Mul = 0x6c, I32DivS = 0x6d, I32DivU = 0x6e, I32And = 0x71, I32Or = 0x72, I32Xor = 0x73,
            I32Shl = 0x74, I32ShrS = 0x75, I32ShrU = 0x76, I32Rotl = 0x77, I32Rotr = 0x78;
        [I64 I64 I32] I64Eq = 0x51, I64Ne = 0x52, I64LtS = 0x53, I64LtU = 0x54, I64GtS = 0x55, I64GtU = 0x56,
            I64LeS = 0x57, I64LeU = 0x58, I64GeS = 0x59, I64GeU = 0x5a;
        [I64 I64 I64] I64Add = 0x7c, I64Sub = 0x7d, I64Mul = 0x7e, I64DivS = 0x7f, I64DivU = 0x80, I64And = 0x83, I64Or = 0x84, I64Xor = 0x85,
            I64Shl = 0x86, I64ShrS = 0x87, I64ShrU = 0x88, I64Rotl = 0x89, I64Rotr = 0x8a;
        [F32 F32 I32] F32Eq = 0x5b, F32Ne = 0x5c, F32Lt = 0x5d, F32Gt = 0x5e, F32Le = 0x5f, F32Ge = 0x60;
        [F64 F64 I32] F64Eq = 0x61, F64Ne = 0x62, F64Lt = 0x63, F64Gt = 0x64, F64Le = 0x65, F64Ge = 0x66;
        [F32 F32 F32] F32Add = 0x92, F32Sub = 0x93, F32Mul = 0x94, F32Div = 0x95, F32Min = 0x96, F32Max = 0x97, F32Copysign = 0x98;
        [F64 F64 F64] F64Add = 0xa0, F64Sub = 0xa1, F64Mul = 0xa2, F64Div = 0xa3, F64Min = 0xa4, F64Max = 0xa5, F64Copysign = 0xa6;
        [V128 I32 V128] I8x16Shl = 0xfd6b, I8x16ShrS = 0xfd6c, I8x16ShrU = 0xfd6d, I16x8Shl = 0xfd8b, I16x8ShrS = 0xfd8c, I16x8ShrU = 0xfd8d,
            I32x4Shl = 0xfdab, I32x4ShrS = 0xfdac, I32x4ShrU = 0xfdad, I64x2Shl = 0xfdcb, I64x2ShrS = 0xfdcc, I64x2ShrU = 0xfdcd;
        [V128 V128 V128] I8x16Swizzle = 0xfd0e,
            I8x16Eq = 0xfd23, I8x16Ne = 0xfd24, I8x16LtS = 0xfd25, I8x16LtU = 0xfd26, I8x16GtS = 0xfd27, I8x16GtU = 0xfd28,
            I8x16LeS = 0xfd29, I8x16LeU = 0xfd2a, I8x16GeS = 0xfd2b, I8x16GeU = 0xfd2c,
            I16x8Eq = 0xfd2d, I16x8Ne = 0xfd2e, I16x8LtS = 0xfd2f, I16x8LtU = 0xfd30, I16x8GtS = 0xfd31, I16x8GtU = 0xfd32,
            I16x8LeS = 0xfd33, I16x8LeU = 0xfd34, I16x8GeS = 0xfd35, I16x8GeU = 0xfd36,
            I32x4Eq = 0xfd37, I32x4Ne = 0xfd38, I32x4LtS = 0xfd39, I32x4LtU = 0xfd3a, I32x4GtS = 0xfd3b, I32x4GtU = 0xfd3c,
            I32x4LeS = 0xfd3d, I32x4LeU = 0xfd3e, I32x4GeS = 0xfd3f, I32x4GeU = 0xfd40,
            F32x4Eq = 0xfd41, F32x4Ne = 0xfd42, F32x4Lt = 0xfd43, F32x4Gt = 0xfd44, F32x4Le = 0xfd45, F32x4Ge = 0xfd46,
            F64x2Eq = 0xfd47, F64x2Ne = 0xfd48, F64x2Lt = 0xfd49, F64x2Gt = 0xfd4a, F64x2Le = 0xfd4b, F64x2Ge = 0xfd4c,
            V128And = 0xfd4e, V128Andnot = 0xfd4f, V128Or = 0xfd50, V128Xor = 0xfd51,
            I8x16NarrowI16x8S = 0xfd65, I8x16NarrowI16x8U = 0xfd66, I16x8NarrowI32x4S = 0xfd85, I16x8NarrowI32x4U = 0xfd86,
            I8x16Add = 0xfd6e, I8x16AddSatS = 0xfd6f, I8x16AddSatU = 0xfd70, I8x16Sub = 0xfd71, I8x16SubSatS = 0xfd72, I8x16SubSatU = 0xfd73,
            I8x16MinS = 0xfd76, I8x16MinU = 0xfd77, I8x16MaxS = 0xfd78, I8x16MaxU = 0xfd79, I8x16AvgrU = 0xfd7b,
            I16x8Q15mulrSatS = 0xfd82,
            I16x8Add = 0xfd8e, I16x8AddSatS = 0xfd8f, I16x8AddSatU = 0xfd90, I16x8Sub = 0xfd91, I16x8SubSatS = 0xfd92, I16x8SubSatU = 0xfd93,
            I16x8Mul = 0xfd95, I16x8MinS = 0xfd96, I16x8MinU = 0xfd97, I16x8MaxS = 0xfd98, I16x8MaxU = 0xfd99, I16x8AvgrU = 0xfd9b,
            I16x8ExtmulLowI8x16S = 0xfd9c, I16x8ExtmulHighI8x16S = 0xfd9d, I16x8ExtmulLowI8x16U = 0xfd9e, I16x8ExtmulHighI8x16U = 0xfd9f,
            I32x4Add = 0xfdae, I32x4Sub = 0xfdb1, I32x4Mul = 0xfdb5, I32x4MinS = 0xfdb6, I32x4MinU = 0xfdb7, I32x4MaxS = 0xfdb8, I32x4MaxU = 0xfdb9,
            I32x4DotI16x8S = 0xfdba,
            I32x4ExtmulLowI16x8S = 0xfdbc, I32x4ExtmulHighI16x8S = 0xfdbd, I32x4ExtmulLowI16x8U = 0xfdbe, I32x4ExtmulHighI16x8U = 0xfdbf,
            I64x2Add = 0xfdce, I64x2Sub = 0xfdd1, I64x2Mul = 0xfdd5, I64x2Eq = 0xfdd6, I64x2Ne = 0xfdd7,
            I64x2LtS = 0xfdd8, I64x2GtS = 0xfdd9, I64x2LeS = 0xfdda, I64x2GeS = 0xfddb,
            I64x2ExtmulLowI32x4S = 0xfddc, I64x2ExtmulHighI32x4S = 0xfddd, I64x2ExtmulLowI32x4U = 0xfdde, I64x2ExtmulHighI32x4U = 0xfddf,
            F32x4Add = 0xfde4, F32x4Sub = 0xfde5, F32x4Mul = 0xfde6, F32x4Div = 0xfde7, F32x4Min = 0xfde8, F32x4Max = 0xfde9, F32x4Pmin = 0xfdea, F32x4Pmax = 0xfdeb,
            F64x2Add = 0xfdf0, F64x2Sub = 0xfdf1, F64x2Mul = 0xfdf2, F64x2Div = 0xfdf3, F64x2Min = 0xfdf4, F64x2Max = 0xfdf5, F64x2Pmin = 0xfdf6, F64x2Pmax = 0xfdf7;
    }
}

/// Vector shape for single-lane access. `S`/`U` select the extension of extracted small lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lane { I8x16S, I8x16U, I16x8S, I16x8U, I32x4, I64x2, F32x4, F64x2 }
impl Lane {
    pub fn count(self) -> u8 {
        match self { Lane::I8x16S | Lane::I8x16U => 16, Lane::I16x8S | Lane::I16x8U => 8, Lane::I32x4 | Lane::F32x4 => 4, Lane::I64x2 | Lane::F64x2 => 2 }
    }
    pub fn ty(self) -> Ty { match self { Lane::I64x2 => Ty::I64, Lane::F32x4 => Ty::F32, Lane::F64x2 => Ty::F64, _ => Ty::I32 } }
    /// `extract_lane` opcode after the 0xfd prefix.
    pub fn extract(self) -> u32 {
        match self {
            Lane::I8x16S => 0x15, Lane::I8x16U => 0x16, Lane::I16x8S => 0x18, Lane::I16x8U => 0x19,
            Lane::I32x4 => 0x1b, Lane::I64x2 => 0x1d, Lane::F32x4 => 0x1f, Lane::F64x2 => 0x21,
        }
    }
    /// `replace_lane` opcode after the 0xfd prefix.
    pub fn replace(self) -> u32 {
        match self {
            Lane::I8x16S | Lane::I8x16U => 0x17, Lane::I16x8S | Lane::I16x8U => 0x1a,
            Lane::I32x4 => 0x1c, Lane::I64x2 => 0x1e, Lane::F32x4 => 0x20, Lane::F64x2 => 0x22,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    I32(u32),
    I64(u64),
    /// Raw bits.
    F32(u32),
    /// Raw bits.
    F64(u64),
    V128(PoolId),
    Get(Var),
    Set(Var, Val),
    /// Naturally aligned access to `CpuState` at a byte offset.
    LoadState { off: u16, ty: Ty },
    StoreState { off: u16, val: Val },
    Un(Un, Val),
    Bin(Bin, Val, Val),
    /// `t` if the I32 `c` is non-zero, else `f`; both are already evaluated.
    Select { c: Val, t: Val, f: Val },
    /// Bits of `t` where `mask` is 1, else of `f` (wasm operand order `t f mask`).
    BitSelect { t: Val, f: Val, mask: Val },
    Extract { lane: Lane, idx: u8, a: Val },
    Replace { lane: Lane, idx: u8, a: Val, v: Val },
    /// `i8x16.shuffle` with the byte indices in the pool.
    Shuffle { mask: PoolId, a: Val, b: Val },
    /// Guest virtual load of at most 32 bits (`U8`..`I32`). Any alignment, MMIO and page crossing
    /// are allowed. `user` forces unprivileged permissions. A fault leaves through `exit`.
    Load { addr: Val, mem: Mem, user: bool, exit: ExitId },
    Store { addr: Val, val: Val, mem: Mem, user: bool, exit: ExitId },
    /// Handle (I32) for direct access to guest bytes `addr..addr + len`, `len` <= 64, used only as the
    /// `ptr` of `HostLoad`, `HostStore` and `HostCas`. Leaves through `exit` when
    /// `addr` is not a multiple of `align` (a power of two), the range crosses a page, faults, is not
    /// DRAM, or is written while holding translated code that cannot be invalidated in place.
    /// Valid until the end of the instruction that created it.
    HostAddr { addr: Val, len: u8, align: u8, write: bool, exit: ExitId },
    /// Cannot fail. `atomic` accesses are naturally aligned (never `V128`).
    HostLoad { ptr: Val, off: u8, mem: Mem, atomic: bool },
    HostStore { ptr: Val, off: u8, val: Val, mem: Mem },
    /// If the I32 `cond` is non-zero, sequentially consistent compare-and-swap at `ptr`.
    /// `mem` is `U8`, `U16`, `I32` or `I64`; `old` and `new` have its type, and bits of them above the
    /// access width are ignored. I32 result: 1 if it stored, else 0.
    HostCas { ptr: Val, cond: Val, old: Val, new: Val, mem: Mem },
    /// Leaves through `exit` if the I32 is zero.
    Guard { cond: Val, exit: ExitId },
    /// Sequentially consistent fence.
    Fence,
}

impl Op {
    /// Calls `f` for every operand.
    pub fn uses(&self, mut f: impl FnMut(Val)) {
        self.clone().map_uses(|v| { f(v); v });
    }
    /// Replaces every operand.
    pub fn map_uses(&mut self, mut f: impl FnMut(Val) -> Val) {
        match self {
            Op::I32(_) | Op::I64(_) | Op::F32(_) | Op::F64(_) | Op::V128(_) | Op::Get(_) | Op::LoadState { .. } | Op::Fence => {}
            Op::Set(_, a) | Op::StoreState { val: a, .. } | Op::Un(_, a) | Op::Extract { a, .. } | Op::Load { addr: a, .. }
            | Op::HostAddr { addr: a, .. } | Op::HostLoad { ptr: a, .. } | Op::Guard { cond: a, .. } => *a = f(*a),
            Op::Bin(_, a, b) | Op::Replace { a, v: b, .. } | Op::Shuffle { a, b, .. } | Op::Store { addr: a, val: b, .. }
            | Op::HostStore { ptr: a, val: b, .. } => { *a = f(*a); *b = f(*b) }
            Op::Select { c: a, t: b, f: c } | Op::BitSelect { t: a, f: b, mask: c } => { *a = f(*a); *b = f(*b); *c = f(*c) }
            Op::HostCas { ptr, cond, old, new, .. } => { *ptr = f(*ptr); *cond = f(*cond); *old = f(*old); *new = f(*new) }
        }
    }
    /// The exit taken when the operation fails.
    pub fn exit(&self) -> Option<ExitId> {
        match *self {
            Op::Load { exit, .. } | Op::Store { exit, .. } | Op::HostAddr { exit, .. } | Op::Guard { exit, .. } => Some(exit),
            _ => None,
        }
    }
    /// Whether the operation must be kept, in order, even if its result is unused.
    pub fn has_effect(&self) -> bool {
        self.exit().is_some() || matches!(self, Op::Set(..) | Op::StoreState { .. } | Op::HostStore { .. } | Op::HostCas { .. } | Op::Fence)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// A later block.
    Block(BlockId),
    /// The first block of an enclosing loop. If the emulator wants control back it leaves through
    /// `exit` (`BlockExit::Next` at the loop's first instruction) instead.
    Loop(BlockId, ExitId),
    Exit(ExitId),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Term {
    Jump(Target),
    /// `then` if the I32 `cond` is non-zero.
    Branch { cond: Val, then: Target, other: Target },
}
impl Term {
    pub fn targets(&self) -> impl Iterator<Item = Target> {
        let (a, b) = match *self { Term::Jump(t) => (t, None), Term::Branch { then, other, .. } => (then, Some(other)) };
        std::iter::once(a).chain(b)
    }
}

/// Operations `start..end` of `Region::insts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span { pub start: u16, pub end: u16 }
impl Span { pub fn range(self) -> std::ops::Range<usize> { self.start as usize..self.end as usize } }

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub ops: Span,
    pub term: Term,
    /// Guest instructions this block accounts for.
    pub insns: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exit {
    pub code: BlockExit,
    /// Guest address to continue at, or `None` when it is in `Var::PC`.
    pub pc: Option<u32>,
    /// `BlockKey::flags` of the successor. For a dynamic `pc` the Thumb bit is unknown and reads as 0.
    pub flags: u32,
    /// Straight-line code bringing `Var::CPSR` up to date; run it before storing the variables.
    pub stub: Option<Span>,
    /// Return to the caller even if the successor is translated: an interrupt that was already
    /// pending may just have been unmasked. Only with `BlockExit::Next`.
    pub stay: bool,
}

/// Blocks `first..=last`, entered from outside only at `first`, the target of its back edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loop { pub first: BlockId, pub last: BlockId }

#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub key: BlockKey,
    pub insts: Vec<Op>,
    /// Never empty; block 0 is the entry and may be the first block of a loop.
    pub blocks: Vec<Block>,
    pub exits: Vec<Exit>,
    /// Outer loops first, in order of `first`.
    pub loops: Vec<Loop>,
    pub pool: Vec<[u8; 16]>,
    /// Bit masks over `Var` of the variables loaded at entry and stored at exits.
    pub load: u32,
    pub store: u32,
    /// Guest virtual bytes the translation depends on, code and folded literals: `span.0..span.1`.
    /// Always inside the page of `key.va`; `span.1` is exclusive and may be the end of the page.
    pub span: (u32, u32),
    /// Guest instructions translated. Zero means the first one must be interpreted.
    pub insns: u32,
}

impl Region {
    pub fn op(&self, v: Val) -> &Op { &self.insts[v.0 as usize] }
    /// Type of the value an operation defines, `None` if it defines none.
    pub fn ty(&self, v: Val) -> Option<Ty> { op_ty(&self.insts, v) }
}

/// Type of the value defined by `insts[v]`.
pub fn op_ty(insts: &[Op], v: Val) -> Option<Ty> {
    let mut v = v;
    loop {
        return Some(match insts[v.0 as usize] {
            Op::I32(_) | Op::Get(_) | Op::Load { .. } | Op::HostAddr { .. } | Op::HostCas { .. } => Ty::I32,
            Op::I64(_) => Ty::I64,
            Op::F32(_) => Ty::F32,
            Op::F64(_) => Ty::F64,
            Op::V128(_) | Op::BitSelect { .. } | Op::Replace { .. } | Op::Shuffle { .. } => Ty::V128,
            Op::LoadState { ty, .. } => ty,
            Op::Un(op, _) => op.sig().1,
            Op::Bin(op, ..) => op.sig().2,
            Op::Extract { lane, .. } => lane.ty(),
            Op::HostLoad { mem, .. } => mem.ty(),
            Op::Select { t, .. } => { v = t; continue }
            Op::Set(..) | Op::StoreState { .. } | Op::Store { .. } | Op::HostStore { .. } | Op::Guard { .. } | Op::Fence => return None,
        });
    }
}

impl fmt::Display for Region {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "region {:08x} flags {:x}, {} insns, load {:x}, store {:x}", self.key.va, self.key.flags, self.insns, self.load, self.store)?;
        let ops = |f: &mut fmt::Formatter<'_>, s: Span| s.range().try_for_each(|i| writeln!(f, "  %{i} = {:?}", self.insts[i]));
        for (i, b) in self.blocks.iter().enumerate() {
            writeln!(f, "b{i}: {} insns", b.insns)?;
            ops(f, b.ops)?;
            writeln!(f, "  {:?}", b.term)?;
        }
        for (i, e) in self.exits.iter().enumerate() {
            writeln!(f, "exit{i}: {:?} pc {:x?} flags {:x}", e.code, e.pc, e.flags)?;
            if let Some(s) = e.stub { ops(f, s)? }
        }
        writeln!(f, "loops {:?}", self.loops)
    }
}

/// Reference semantics of a region, for tests.
#[cfg(test)]
pub mod eval {
    use super::*;
    use crate::bus::Size;
    use crate::cpu::{Access, Fault, Memory, Trap};
    use crate::jit::simd::eval as pure;
    use std::ops::Range;

    /// Guest memory; accesses outside `bytes` or touching `faults` fail.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Flat { pub base: u32, pub bytes: Vec<u8>, pub faults: Vec<Range<u32>> }
    impl Flat {
        fn at(&self, va: u32, len: u32) -> Option<usize> {
            let off = va.checked_sub(self.base)?;
            let end = off.checked_add(len)?;
            (end as usize <= self.bytes.len() && !self.faults.iter().any(|f| va < f.end && f.start < va + len)).then_some(off as usize)
        }
        fn get(&self, i: usize, len: u32) -> u128 {
            let mut b = [0; 16];
            b[..len as usize].copy_from_slice(&self.bytes[i..i + len as usize]);
            u128::from_le_bytes(b)
        }
        fn put(&mut self, i: usize, len: u32, v: u128) { self.bytes[i..i + len as usize].copy_from_slice(&v.to_le_bytes()[..len as usize]) }
        fn check(&self, va: u32, len: u32, access: Access) -> Result<usize, Trap> {
            self.at(va, len).ok_or(Trap::Fault(Fault { access, fsr: 5, far: va }))
        }
    }
    impl Memory for Flat {
        fn read(&mut self, _: &CpuState, va: u32, size: Size, _: bool) -> Result<u32, Trap> {
            Ok(self.get(self.check(va, size as u32, Access::Read)?, size as u32) as u32)
        }
        fn write(&mut self, _: &CpuState, va: u32, size: Size, v: u32, _: bool) -> Result<(), Trap> {
            let i = self.check(va, size as u32, Access::Write)?;
            self.put(i, size as u32, v as u128);
            Ok(())
        }
        fn read64(&mut self, _: &CpuState, va: u32) -> Result<u64, Trap> { Ok(self.get(self.check(va, 8, Access::Read)?, 8) as u64) }
        fn write64(&mut self, _: &CpuState, va: u32, v: u64) -> Result<(), Trap> {
            let i = self.check(va, 8, Access::Write)?;
            self.put(i, 8, v as u128);
            Ok(())
        }
        fn compare_exchange(&mut self, _: &CpuState, va: u32, bytes: u32, old: u64, new: u64) -> Result<bool, Trap> {
            let i = self.check(va, bytes, Access::Write)?;
            let same = self.get(i, bytes) == old as u128;
            if same { self.put(i, bytes, new as u128) }
            Ok(same)
        }
    }

    fn width(ty: Ty) -> usize { match ty { Ty::I32 | Ty::F32 => 4, Ty::I64 | Ty::F64 => 8, Ty::V128 => 16 } }
    fn state(cpu: &mut CpuState, off: usize, len: usize) -> &mut [u8] {
        assert!(off % len.min(8) == 0 && off + len <= size_of::<CpuState>());
        // SAFETY: in bounds of a `repr(C)` struct of integers without padding at the accessed fields.
        unsafe { std::slice::from_raw_parts_mut((cpu as *mut CpuState).cast::<u8>().add(off), len) }
    }
    fn load_state(cpu: &mut CpuState, off: usize, len: usize) -> u128 {
        let mut b = [0; 16];
        b[..len].copy_from_slice(state(cpu, off, len));
        u128::from_le_bytes(b)
    }

    struct Machine<'a> { r: &'a Region, cpu: &'a mut CpuState, mem: &'a mut Flat, vars: [u32; Var::COUNT], vals: Vec<u128> }
    impl Machine<'_> {
        /// Runs `ops`; `Err` is the exit taken by a failing operation.
        fn ops(&mut self, ops: Span) -> Result<(), ExitId> {
            for i in ops.range() { self.vals[i] = self.step(&self.r.insts[i])? }
            Ok(())
        }
        fn step(&mut self, op: &Op) -> Result<u128, ExitId> {
            let x = |v: Val| self.vals[v.0 as usize];
            Ok(match *op {
                Op::I32(c) | Op::F32(c) => c as u128,
                Op::I64(c) | Op::F64(c) => c as u128,
                Op::V128(p) => u128::from_le_bytes(self.r.pool[p.0 as usize]),
                Op::Get(v) => self.vars[v.0 as usize] as u128,
                Op::Set(v, a) => { self.vars[v.0 as usize] = x(a) as u32; 0 }
                Op::LoadState { off, ty } => load_state(self.cpu, off as usize, width(ty)),
                Op::StoreState { off, val } => {
                    let (n, v) = (width(self.r.ty(val).unwrap()), x(val).to_le_bytes());
                    state(self.cpu, off as usize, n).copy_from_slice(&v[..n]);
                    0
                }
                Op::Un(op, a) => pure::un(op, x(a)),
                Op::Bin(op, a, b) => pure::bin(op, x(a), x(b)),
                Op::Select { c, t, f } => if x(c) as u32 != 0 { x(t) } else { x(f) },
                Op::BitSelect { t, f, mask } => x(t) & x(mask) | x(f) & !x(mask),
                Op::Extract { lane, idx, a } => pure::extract(lane, idx, x(a)),
                Op::Replace { lane, idx, a, v } => pure::replace(lane, idx, x(a), x(v)),
                Op::Shuffle { mask, a, b } => pure::shuffle(&self.r.pool[mask.0 as usize], x(a), x(b)),
                Op::Load { addr, mem, exit, .. } => {
                    let v = self.mem.get(self.mem.at(x(addr) as u32, mem.bytes()).ok_or(exit)?, mem.bytes()) as u32;
                    (match mem { Mem::S8 => v as i8 as u32, Mem::S16 => v as i16 as u32, _ => v }) as u128
                }
                Op::Store { addr, val, mem, exit, .. } => {
                    let v = x(val);
                    let i = self.mem.at(x(addr) as u32, mem.bytes()).ok_or(exit)?;
                    self.mem.put(i, mem.bytes(), v);
                    0
                }
                Op::HostAddr { addr, len, align, exit, .. } => {
                    let (va, len) = (x(addr) as u32, len as u32);
                    if va % align as u32 != 0 || va & 0xfff > 0x1000 - len { return Err(exit) }
                    self.mem.at(va, len).ok_or(exit)? as u128
                }
                Op::HostLoad { ptr, off, mem, .. } => {
                    let v = self.mem.get(x(ptr) as usize + off as usize, mem.bytes());
                    match mem { Mem::S8 => v as i8 as u32 as u128, Mem::S16 => v as i16 as u32 as u128, _ => v }
                }
                Op::HostStore { ptr, off, val, mem } => { let (p, v) = (x(ptr) as usize + off as usize, x(val)); self.mem.put(p, mem.bytes(), v); 0 }
                Op::HostCas { ptr, cond, old, new, mem } => {
                    let (p, n, old, new) = (x(ptr) as usize, mem.bytes(), x(old), x(new));
                    let ok = x(cond) as u32 != 0 && self.mem.get(p, n) == old & (u128::MAX >> (128 - 8 * n));
                    if ok { self.mem.put(p, n, new) }
                    ok as u128
                }
                Op::Guard { cond, exit } => if x(cond) as u32 == 0 { return Err(exit) } else { 0 },
                Op::Fence => 0,
            })
        }
    }

    /// Runs the region from its entry. Back edges are taken until `budget` guest instructions have run.
    pub fn run(r: &Region, cpu: &mut CpuState, mem: &mut Flat, budget: u32) -> BlockExit {
        verify(r);
        let mut vars = [0; Var::COUNT];
        for i in 0..Var::COUNT {
            if r.load >> i & 1 != 0 { vars[i] = load_state(cpu, Var(i as u8).home().unwrap(), 4) as u32 }
        }
        let mut m = Machine { r, cpu, mem, vars, vals: vec![0; r.insts.len()] };
        let (mut at, mut spent) = (0, 0);
        let exit = loop {
            let b = &r.blocks[at];
            spent += b.insns as u32;
            let target = match m.ops(b.ops) {
                Err(e) => break e,
                Ok(()) => match b.term {
                    Term::Jump(t) => t,
                    Term::Branch { cond, then, other } => if m.vals[cond.0 as usize] as u32 != 0 { then } else { other },
                },
            };
            match target {
                Target::Block(b) => at = b.0 as usize,
                Target::Loop(b, e) => if spent >= budget { break e } else { at = b.0 as usize },
                Target::Exit(e) => break e,
            }
        };
        let exit = &r.exits[exit.0 as usize];
        if let Some(s) = exit.stub { m.ops(s).unwrap() }
        for i in 0..Var::COUNT {
            if r.store >> i & 1 != 0 { state(m.cpu, Var(i as u8).home().unwrap(), 4).copy_from_slice(&m.vars[i].to_le_bytes()) }
        }
        m.cpu.next_pc = exit.pc.unwrap_or(m.vars[Var::PC.0 as usize]);
        exit.code
    }

    /// Checks everything the module documentation promises to `emit`.
    pub fn verify(r: &Region) {
        let check = |span: Span, stub: bool| {
            for i in span.range() {
                let op = &r.insts[i];
                op.uses(|v| assert!(v.0 >= span.start && (v.0 as usize) < i, "%{i} uses %{} out of scope\n{r}", v.0));
                let ty = |v: Val| r.ty(v).unwrap();
                match *op {
                    Op::Un(o, a) => assert_eq!(o.sig().0, ty(a), "%{i}\n{r}"),
                    Op::Bin(o, a, b) => assert_eq!((o.sig().0, o.sig().1), (ty(a), ty(b)), "%{i}\n{r}"),
                    Op::Select { c, t, f } => assert!(ty(c) == Ty::I32 && ty(t) == ty(f), "%{i}\n{r}"),
                    Op::Set(v, a) => assert!(ty(a) == Ty::I32 && (v.home().is_none() || v == Var::FLAGS || r.store & v.bit() != 0), "%{i}\n{r}"),
                    Op::Get(v) => assert!(v.home().is_none() || r.load & v.bit() != 0, "%{i}\n{r}"),
                    Op::HostStore { val, mem, .. } => assert_eq!(ty(val), mem.ty(), "%{i}\n{r}"),
                    Op::Extract { lane, idx, .. } | Op::Replace { lane, idx, .. } => assert!(idx < lane.count()),
                    Op::Load { mem, .. } | Op::Store { mem, .. } => assert!(mem.bytes() <= 4),
                    Op::HostCas { old, new, mem, .. } => assert!(ty(old) == mem.ty() && ty(new) == mem.ty()),
                    _ => {}
                }
                if let Some(e) = op.exit() { assert!(!stub && r.exits[e.0 as usize].code == BlockExit::Interpret) }
            }
        };
        assert_eq!(r.store & !r.load, 0);
        assert_eq!(r.span.0 >> 12, r.key.va >> 12);
        assert_eq!(r.span.1.wrapping_sub(1) >> 12, r.key.va >> 12);
        for e in &r.exits { if let Some(s) = e.stub { check(s, true) } }
        for (i, b) in r.blocks.iter().enumerate() {
            check(b.ops, false);
            if let Term::Branch { cond, .. } = b.term { assert!(b.ops.range().contains(&(cond.0 as usize))) }
            for t in b.term.targets() {
                let to = match t {
                    Target::Exit(e) => { assert!((e.0 as usize) < r.exits.len()); continue }
                    Target::Block(t) => { assert!(t.0 as usize > i && (t.0 as usize) < r.blocks.len(), "{r}"); t }
                    Target::Loop(t, e) => {
                        assert!(t.0 as usize <= i && r.exits[e.0 as usize].pc.is_some(), "{r}");
                        assert!(r.loops.iter().any(|l| l.first == t && l.last.0 as usize >= i), "{r}");
                        t
                    }
                };
                for l in &r.loops {
                    let inside = |b: u16| l.first.0 <= b && b <= l.last.0;
                    assert!(inside(i as u16) || !inside(to.0) || to == l.first, "edge b{i} -> b{} enters {l:?}\n{r}", to.0);
                }
            }
        }
        for (i, a) in r.loops.iter().enumerate() {
            for b in &r.loops[i + 1..] { assert!(b.first > a.first && (b.first > a.last || b.last <= a.last)) }
        }
    }
}
