//! OpenGL ES bridge: the guest library issues `HVC #HVC_GLES`, the host renders on the real GPU.
//! Registers: r0 = operation (line index in guest/gles/ops.txt), r1 = VA of argument words,
//! r2 = number of words. The result is returned in r0.
pub mod formats;
pub mod protocol;
pub mod shader;
pub mod surface;

pub const HVC_GLES: u32 = 0x4e42;
