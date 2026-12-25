//! ARM/Thumb to WebAssembly compiler. The interpreter in `cpu` defines correct behaviour.
pub mod cache;
pub mod emit;
pub mod ir;
pub mod simd;
pub mod translate;
pub mod wasm;

/// Identity of a translated block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockKey { pub pa: u32, pub va: u32, pub flags: u32 }

/// Instantiates generated modules; implemented by the browser and by the native test host.
/// Every block has type `(cpu_state_ptr: i32) -> i32`; the result is a `BlockExit` value.
pub trait WasmHost {
    /// Returns the function-table index of the module's exported `run`.
    fn instantiate(&mut self, module: &[u8]) -> Result<u32, String>;
    fn release(&mut self, index: u32);
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum BlockExit {
    /// Continue at `next_pc`.
    Next = 0,
    /// Run the instruction at `next_pc` in the interpreter; no state of it was changed.
    Interpret = 1,
}
