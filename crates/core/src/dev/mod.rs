//! S5L8950X and n42ap device models. MMIO models implement `bus::Device`.
pub mod aic;
pub mod audio;
pub mod cdma;
pub mod dart;
pub mod display;
pub mod ehci;
pub mod gpio;
pub mod hdq;
pub mod i2c;
pub mod iop;
pub mod jpeg;
pub mod multitouch;
pub mod nand;
pub mod pmgr;
pub mod pmu;
pub mod scaler;
pub mod sensors;
pub mod sha;
pub mod spi;
pub mod uart;
pub mod usb_disk;
pub mod usb_net;
pub mod usb_phy;
pub mod wdt;

/// A slave on an I2C bus. `false`/`None` is a NACK.
pub trait I2cSlave: Send {
    fn address(&self) -> u8;
    fn start(&mut self, read: bool) -> bool;
    fn write(&mut self, byte: u8) -> bool;
    fn read(&mut self) -> u8;
    fn stop(&mut self) {}
}
/// A slave on an SPI bus; full duplex.
pub trait SpiSlave: Send {
    fn select(&mut self, active: bool);
    fn transfer(&mut self, out: u8) -> u8;
}
/// GPIO pads as other devices see them. Pin numbers are the device tree's.
pub trait Pins: Send + Sync {
    fn drive(&self, pin: u32, level: bool);
    fn level(&self, pin: u32) -> bool;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsbResult { Ok(usize), Nak, Stall }
/// A USB device attached to a host-controller port.
pub trait UsbDevice: Send {
    fn reset(&mut self);
    fn setup(&mut self, packet: [u8; 8]) -> UsbResult;
    fn data_in(&mut self, endpoint: u8, out: &mut [u8]) -> UsbResult;
    fn data_out(&mut self, endpoint: u8, data: &[u8]) -> UsbResult;
}
