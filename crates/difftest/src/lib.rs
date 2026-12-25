//! Differential tester: the same ARMv7 cases run on QEMU (the reference), on the interpreter, on
//! generated WebAssembly, or on anything else with the interpreter's `step` signatures, and every
//! architectural difference is reported and shrunk to one instruction.
#[cfg(not(target_arch = "wasm32"))]
pub mod asm;
pub mod case;
pub mod engine;
pub mod generate;
pub mod hand;
#[cfg(target_arch = "wasm32")]
mod jit;
pub mod layout;
pub mod mem;
#[cfg(not(target_arch = "wasm32"))]
pub mod qemu;
pub mod report;
pub mod rng;
pub mod run;
