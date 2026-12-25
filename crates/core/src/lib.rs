//! iPhone 5 (n42ap, S5L8950X) machine emulator core. Firmware is always supplied by the user.
pub mod boot;
pub mod bus;
pub mod cpu;
pub mod dev;
pub mod firmware;
pub mod gpu;
pub mod jit;
pub mod machine;
pub mod storage;
