//! Minimal WebAssembly binary encoder. Section sizes are written as padded five-byte LEB128 numbers
//! and patched when the section ends, so a reused `Encoder` does not allocate.

/// Value types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Ty { I32 = 0x7f, I64 = 0x7e, F32 = 0x7d, F64 = 0x7c, V128 = 0x7b }

/// Opcodes used by `emit` besides those named in the IR.
#[rustfmt::skip]
pub mod op {
    pub const UNREACHABLE: u8 = 0x00; pub const RETURN: u8 = 0x0f; pub const DROP: u8 = 0x1a; pub const SELECT: u8 = 0x1b;
    pub const I32_EQZ: u8 = 0x45; pub const I32_EQ: u8 = 0x46; pub const I32_LT_S: u8 = 0x48; pub const I32_GT_S: u8 = 0x4a;
    pub const I32_LE_S: u8 = 0x4c; pub const I64_EQ: u8 = 0x51;
    pub const I32_ADD: u8 = 0x6a; pub const I32_SUB: u8 = 0x6b; pub const I32_AND: u8 = 0x71; pub const I32_OR: u8 = 0x72; pub const I32_XOR: u8 = 0x73;
    pub const I32_SHL: u8 = 0x74; pub const I32_SHR_U: u8 = 0x76; pub const I64_OR: u8 = 0x84; pub const I64_EXTEND_I32_U: u8 = 0xad;
    pub const I32_REINTERPRET_F32: u8 = 0xbc; pub const F32_REINTERPRET_I32: u8 = 0xbe; pub const F64_REINTERPRET_I64: u8 = 0xbf;
    pub const I32_EXTEND8_S: u8 = 0xc0; pub const I32_EXTEND16_S: u8 = 0xc1;
    pub const I32_LOAD: u8 = 0x28; pub const I64_LOAD: u8 = 0x29; pub const F32_LOAD: u8 = 0x2a; pub const F64_LOAD: u8 = 0x2b;
    pub const I32_LOAD8_S: u8 = 0x2c; pub const I32_LOAD8_U: u8 = 0x2d; pub const I32_LOAD16_S: u8 = 0x2e; pub const I32_LOAD16_U: u8 = 0x2f;
    pub const I32_STORE: u8 = 0x36; pub const I64_STORE: u8 = 0x37; pub const F32_STORE: u8 = 0x38; pub const F64_STORE: u8 = 0x39;
    pub const I32_STORE8: u8 = 0x3a; pub const I32_STORE16: u8 = 0x3b;
    /// After prefix 0xfe.
    pub const ATOMIC_I32_LOAD: u8 = 0x10; pub const ATOMIC_I64_LOAD: u8 = 0x11; pub const ATOMIC_I32_LOAD8_U: u8 = 0x12; pub const ATOMIC_I32_LOAD16_U: u8 = 0x13;
    pub const ATOMIC_I32_CMPXCHG: u8 = 0x48; pub const ATOMIC_I64_CMPXCHG: u8 = 0x49; pub const ATOMIC_I32_CMPXCHG8_U: u8 = 0x4a; pub const ATOMIC_I32_CMPXCHG16_U: u8 = 0x4b;
    /// After prefix 0xfd.
    pub const V128_LOAD: u32 = 0x00; pub const V128_STORE: u32 = 0x0b; pub const V128_CONST: u32 = 0x0c;
    pub const I8X16_SHUFFLE: u32 = 0x0d; pub const V128_BITSELECT: u32 = 0x52;
}

const SEC_TYPE: u8 = 1;
const SEC_IMPORT: u8 = 2;
const SEC_FUNCTION: u8 = 3;
const SEC_EXPORT: u8 = 7;
const SEC_ELEMENT: u8 = 9;
const SEC_CODE: u8 = 10;

/// Position of a five-byte size field waiting for its value.
#[must_use]
pub struct Patch(usize);

/// Bytes of a module, or of the instructions of one function.
#[derive(Default)]
pub struct Encoder { pub bytes: Vec<u8> }

impl Encoder {
    /// Starts a module, keeping the allocation.
    pub fn begin(&mut self) {
        self.bytes.clear();
        self.bytes.extend_from_slice(b"\0asm\x01\0\0\0");
    }
    pub fn byte(&mut self, b: u8) { self.bytes.push(b) }
    pub fn u32(&mut self, mut v: u32) {
        while v >= 0x80 { self.bytes.push(v as u8 | 0x80); v >>= 7 }
        self.bytes.push(v as u8);
    }
    pub fn s64(&mut self, mut v: i64) {
        loop {
            let b = v as u8 & 0x7f;
            v >>= 7;
            if (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0) { return self.bytes.push(b) }
            self.bytes.push(b | 0x80);
        }
    }
    pub fn name(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.bytes.extend_from_slice(s.as_bytes());
    }

    fn size_field(&mut self) -> Patch {
        self.bytes.extend_from_slice(&[0x80, 0x80, 0x80, 0x80, 0]);
        Patch(self.bytes.len())
    }
    fn patch(&mut self, p: Patch) {
        let v = (self.bytes.len() - p.0) as u32;
        for i in 0..5 {
            self.bytes[p.0 - 5 + i] = (v >> (7 * i)) as u8 & 0x7f | if i < 4 { 0x80 } else { 0 };
        }
    }
    fn section(&mut self, id: u8, count: u32) -> Patch {
        self.byte(id);
        let p = self.size_field();
        self.u32(count);
        p
    }

    /// Type section; a type's index is its position.
    pub fn types(&mut self, types: &[(&[Ty], &[Ty])]) {
        let p = self.section(SEC_TYPE, types.len() as u32);
        for (params, results) in types {
            self.byte(0x60);
            for list in [params, results] {
                self.u32(list.len() as u32);
                self.bytes.extend(list.iter().map(|t| *t as u8));
            }
        }
        self.patch(p);
    }
    /// Imports `memory` (shared, any size), `table` (funcref), the immutable i32 global `base` and
    /// functions `(name, type index)`, all from module `env`.
    pub fn imports(&mut self, functions: &[(&str, u32)]) {
        let p = self.section(SEC_IMPORT, functions.len() as u32 + 3);
        self.import("memory", 2);
        self.byte(3);
        self.u32(0);
        self.u32(65536);
        self.import("table", 1);
        self.bytes.extend_from_slice(&[0x70, 0, 0]);
        self.import("base", 3);
        self.bytes.extend_from_slice(&[Ty::I32 as u8, 0]);
        for &(name, ty) in functions {
            self.import(name, 0);
            self.u32(ty);
        }
        self.patch(p);
    }
    fn import(&mut self, name: &str, kind: u8) {
        self.name("env");
        self.name(name);
        self.byte(kind);
    }
    /// Declares `count` functions of type `ty` and installs them at table slots `base`, `base + 1`,
    /// ...; the first is also exported as `run`. `first` is its index, which is the number of
    /// imported functions. `count` bodies must follow in a code section.
    pub fn functions(&mut self, first: u32, count: u32, ty: u32) {
        let p = self.section(SEC_FUNCTION, count);
        for _ in 0..count { self.u32(ty) }
        self.patch(p);
        let p = self.section(SEC_EXPORT, 1);
        self.name("run");
        self.byte(0);
        self.u32(first);
        self.patch(p);
        let p = self.section(SEC_ELEMENT, 1);
        self.bytes.extend_from_slice(&[0, 0x23, 0, 0x0b]);
        self.u32(count);
        for i in 0..count { self.u32(first + i) }
        self.patch(p);
    }
    pub fn begin_code(&mut self, count: u32) -> Patch { self.section(SEC_CODE, count) }
    pub fn end_code(&mut self, p: Patch) { self.patch(p) }
    /// A function body; `locals` follow the parameters.
    pub fn body(&mut self, locals: &[Ty], code: &[u8]) {
        let p = self.size_field();
        self.u32(locals.chunk_by(|a, b| a == b).count() as u32);
        for run in locals.chunk_by(|a, b| a == b) {
            self.u32(run.len() as u32);
            self.byte(run[0] as u8);
        }
        self.bytes.extend_from_slice(code);
        self.end();
        self.patch(p);
    }

    pub fn op(&mut self, op: u8) { self.byte(op) }
    pub fn i32(&mut self, v: u32) { self.byte(0x41); self.s64(v as i32 as i64) }
    pub fn i64(&mut self, v: u64) { self.byte(0x42); self.s64(v as i64) }
    pub fn f32(&mut self, bits: u32) { self.byte(0x43); self.bytes.extend_from_slice(&bits.to_le_bytes()) }
    pub fn f64(&mut self, bits: u64) { self.byte(0x44); self.bytes.extend_from_slice(&bits.to_le_bytes()) }
    pub fn v128(&mut self, v: &[u8; 16]) { self.simd(op::V128_CONST); self.bytes.extend_from_slice(v) }
    pub fn get(&mut self, local: u32) { self.byte(0x20); self.u32(local) }
    pub fn set(&mut self, local: u32) { self.byte(0x21); self.u32(local) }
    pub fn tee(&mut self, local: u32) { self.byte(0x22); self.u32(local) }
    /// `align` is the log2 of the alignment hint.
    pub fn mem(&mut self, op: u8, align: u32, offset: u32) { self.byte(op); self.u32(align); self.u32(offset) }
    /// Atomic accesses trap unless the address has exactly the natural alignment `align`.
    pub fn atomic(&mut self, op: u8, align: u32, offset: u32) {
        self.bytes.extend_from_slice(&[0xfe, op]);
        self.u32(align);
        self.u32(offset);
    }
    pub fn fence(&mut self) { self.bytes.extend_from_slice(&[0xfe, 0x03, 0x00]) }
    pub fn simd(&mut self, op: u32) { self.byte(0xfd); self.u32(op) }
    pub fn simd_mem(&mut self, op: u32, align: u32, offset: u32) { self.simd(op); self.u32(align); self.u32(offset) }
    pub fn lane(&mut self, op: u32, lane: u8) { self.simd(op); self.byte(lane) }
    pub fn shuffle(&mut self, lanes: &[u8; 16]) { self.simd(op::I8X16_SHUFFLE); self.bytes.extend_from_slice(lanes) }
    pub fn block(&mut self) { self.bytes.extend_from_slice(&[0x02, 0x40]) }
    pub fn block_value(&mut self, ty: Ty) { self.bytes.extend_from_slice(&[0x02, ty as u8]) }
    pub fn loop_(&mut self) { self.bytes.extend_from_slice(&[0x03, 0x40]) }
    pub fn if_(&mut self) { self.bytes.extend_from_slice(&[0x04, 0x40]) }
    pub fn if_value(&mut self, ty: Ty) { self.bytes.extend_from_slice(&[0x04, ty as u8]) }
    pub fn else_(&mut self) { self.byte(0x05) }
    pub fn end(&mut self) { self.byte(0x0b) }
    pub fn br(&mut self, depth: u32) { self.byte(0x0c); self.u32(depth) }
    pub fn br_if(&mut self, depth: u32) { self.byte(0x0d); self.u32(depth) }
    pub fn call(&mut self, function: u32) { self.byte(0x10); self.u32(function) }
    pub fn call_indirect(&mut self, ty: u32) { self.byte(0x11); self.u32(ty); self.byte(0) }
    pub fn return_call_indirect(&mut self, ty: u32) { self.byte(0x13); self.u32(ty); self.byte(0) }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn leb(v: i64) -> Vec<u8> { let mut m = Encoder::default(); m.s64(v); m.bytes }
    #[test]
    fn signed_leb_boundaries() {
        assert_eq!(leb(0), [0]);
        assert_eq!(leb(63), [0x3f]);
        assert_eq!(leb(64), [0xc0, 0]);
        assert_eq!(leb(-64), [0x40]);
        assert_eq!(leb(-65), [0xbf, 0x7f]);
        assert_eq!(leb(i32::MIN as i64), [0x80, 0x80, 0x80, 0x80, 0x78]);
        assert_eq!(leb(i64::MIN), [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x7f]);
    }
}
