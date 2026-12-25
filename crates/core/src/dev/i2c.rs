//! I2C controllers of the S5L8950X: a PA Semi style command FIFO in front of a bus of slaves.
//!
//! Evidence. K = AppleS5L8940XI2CController in the 14G61 kernel, L = register and bit names in Linux i2c-pasemi.
//! - 0x00 MTXFIFO, 0x04 MRXFIFO, 0x14 SMSTA, 0x18 IMASK, 0x1c CTL, 0x28 REV: K and L.
//! - 0x08 FIFO levels, transmit in 7:0 and receive in 15:8: K (progress and timeout checks).
//! - 0x2c receive threshold in 15:8, raising SMSTA bit 20: K (every read waits for it, never for "ended").
//! - IMASK gates SMSTA onto the interrupt; status is write-one-to-clear; CTL 9/10 reset the FIFOs: K and L.
//!
//! Transfers finish within the register write that queues them, so bus timing, arbitration loss, clock
//! stretching and the jam and timeout bits are not modelled. REV is unknown on this chip and reads 0, for
//! which the driver takes its spinlock path instead of using the hold register at 0x44.
use super::pmu::Pmu;
use super::sensors::SensorBus;
use super::{I2cSlave, Pins};
use crate::bus::{Ctx, Device, Size};

const MTXFIFO: u32 = 0x00;
const MRXFIFO: u32 = 0x04;
const FIFO_LEVEL: u32 = 0x08;
const SMSTA: u32 = 0x14;
const IMASK: u32 = 0x18;
const CTL: u32 = 0x1c;
const RX_THRESHOLD: u32 = 0x2c;

const TX_START: u16 = 1 << 8;
const TX_STOP: u16 = 1 << 9;
const TX_READ: u16 = 1 << 10;
const RX_EMPTY: u32 = 1 << 8;

const STA_ACTIVE: u32 = 1 << 28;
const STA_ENDED: u32 = 1 << 27;
const STA_NACK: u32 = 1 << 21;
const STA_RX_LEVEL: u32 = 1 << 20;
const STA_RX_NOT_EMPTY: u32 = 1 << 19;
const STA_TX_EMPTY: u32 = 1 << 16;

const CTL_RESET_TX: u32 = 1 << 9;
const CTL_RESET_RX: u32 = 1 << 10;

/// The driver asks for at most 128 bytes per read and 128 per write plus the address byte.
const RX_DEPTH: usize = 128;
const TX_DEPTH: usize = 256;

/// AIC interrupt, SDA pad and SCL pad of each controller (device tree i2c0 to i2c2, pads as port * 8 + pin).
const WIRING: [(usize, u32, u32); 3] = [(0x12, 0x3a, 0x3b), (0x13, 0x3c, 0x3d), (0x14, 0x58, 0x59)];

struct Fifo<const N: usize> { data: [u16; N], head: usize, len: usize }
impl<const N: usize> Fifo<N> {
    fn new() -> Self { Self { data: [0; N], head: 0, len: 0 } }
    /// A full FIFO drops the value.
    fn push(&mut self, v: u16) {
        if self.len < N { self.data[(self.head + self.len) % N] = v; self.len += 1; }
    }
    fn pop(&mut self) -> Option<u16> {
        if self.len == 0 { return None }
        let v = self.data[self.head];
        self.head = (self.head + 1) % N;
        self.len -= 1;
        Some(v)
    }
    fn clear(&mut self) { self.len = 0; }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Bus {
    Idle,
    /// Index of the addressed slave and the transfer direction.
    Open { slave: usize, read: bool },
    /// A byte was refused: commands are dropped up to the stop that ends the transfer.
    Refused,
}

pub struct I2c {
    irq: usize,
    slaves: Vec<Box<dyn I2cSlave>>,
    pmu: Option<Pmu>,
    sensors: Option<SensorBus>,
    tx: Fifo<TX_DEPTH>,
    rx: Fifo<RX_DEPTH>,
    bus: Bus,
    /// Bytes of the current read command still to fetch, and whether a stop follows them.
    read_left: u16,
    read_stop: bool,
    status: u32,
    regs: [u32; 64],
    unmodelled: u64,
}

impl I2c {
    /// `index` is the device tree's: 0 for 0x33200000, 1 for 0x33300000, 2 for 0x33400000.
    /// The bus pull-ups hold both pads high; the driver reads them before every transfer.
    pub fn new(index: usize, pins: &dyn Pins) -> Self {
        let (irq, sda, scl) = WIRING[index];
        pins.drive(sda, true);
        pins.drive(scl, true);
        Self {
            irq, slaves: Vec::new(), pmu: None, sensors: None, tx: Fifo::new(), rx: Fifo::new(), bus: Bus::Idle,
            read_left: 0, read_stop: false, status: 0, regs: [0; 64], unmodelled: 0,
        }
    }
    pub fn attach(&mut self, slave: Box<dyn I2cSlave>) { self.slaves.push(slave) }
    /// Attaches the PMU; this controller's `deadline` and `tick` then also run the PMU's clock.
    pub fn attach_pmu(&mut self, pmu: Pmu) {
        self.pmu = Some(pmu.clone());
        self.attach(Box::new(pmu));
    }
    /// Attaches the sensors of this bus; `deadline` and `tick` then also run their clocks.
    pub fn attach_sensors(&mut self, bus: SensorBus) {
        self.slaves.extend(bus.slaves());
        self.sensors = Some(bus);
    }
    fn run_clocks(&self, now: u64) {
        if let Some(pmu) = &self.pmu { pmu.tick(now) }
        if let Some(sensors) = &self.sensors { sensors.tick(now) }
    }
    /// Offsets of accessed registers that are only stored and read back.
    pub fn unmodelled(&self) -> impl Iterator<Item = u32> + '_ {
        (0..64).filter(|i| self.unmodelled >> i & 1 != 0).map(|i| i * 4)
    }

    fn status(&self) -> u32 {
        let threshold = (self.regs[RX_THRESHOLD as usize / 4] >> 8 & 0xff) as usize;
        let mut v = self.status;
        if matches!(self.bus, Bus::Open { .. }) { v |= STA_ACTIVE }
        if threshold != 0 && self.rx.len >= threshold { v |= STA_RX_LEVEL }
        if self.rx.len != 0 { v |= STA_RX_NOT_EMPTY }
        if self.tx.len == 0 { v |= STA_TX_EMPTY }
        v
    }
    fn update_irq(&self, ctx: &Ctx) {
        ctx.irq.set(self.irq, self.status() & self.regs[IMASK as usize / 4] != 0);
    }

    fn stop(&mut self) {
        if let Bus::Open { slave, .. } = self.bus { self.slaves[slave].stop() }
        self.bus = Bus::Idle;
        self.status |= STA_ENDED;
    }
    fn refuse(&mut self, last: bool) {
        self.stop();
        self.status |= STA_NACK;
        if !last { self.bus = Bus::Refused }
    }
    fn start(&mut self, address: u8, last: bool) {
        let read = address & 1 != 0;
        let found = self.slaves.iter().position(|s| s.address() == address >> 1);
        // A repeated start that addresses another slave ends the first one's part of the transfer.
        if let Bus::Open { slave, .. } = self.bus && Some(slave) != found { self.slaves[slave].stop() }
        self.bus = Bus::Idle;
        match found {
            Some(slave) if self.slaves[slave].start(read) => {
                self.bus = Bus::Open { slave, read };
                if last { self.stop() }
            }
            _ => self.refuse(last),
        }
    }
    /// Runs queued commands until the FIFO is empty or a read has filled the receive FIFO.
    fn run(&mut self) {
        loop {
            if self.read_left != 0 {
                let Bus::Open { slave, .. } = self.bus else { self.read_left = 0; continue };
                while self.read_left != 0 && self.rx.len < RX_DEPTH {
                    self.rx.push(self.slaves[slave].read().into());
                    self.read_left -= 1;
                }
                if self.read_left != 0 { return }
                if self.read_stop { self.stop() }
            }
            let Some(command) = self.tx.pop() else { return };
            let (byte, last) = (command as u8, command & TX_STOP != 0);
            match self.bus {
                Bus::Refused => if last { self.bus = Bus::Idle },
                _ if command & TX_START != 0 => self.start(byte, last),
                Bus::Open { read: true, .. } if command & TX_READ != 0 && byte != 0 => {
                    self.read_left = byte.into();
                    self.read_stop = last;
                }
                Bus::Open { slave, read: false } if command & TX_READ == 0 => {
                    if !self.slaves[slave].write(byte) { self.refuse(last) } else if last { self.stop() }
                }
                // Not a sequence the driver produces: only the stop has an effect.
                _ => if last { self.stop() },
            }
        }
    }
}

impl Device for I2c {
    fn read(&mut self, ctx: &Ctx, offset: u32, size: Size) -> u32 {
        let word = match offset & !3 {
            MRXFIFO => match self.rx.pop() {
                Some(v) => { self.run(); self.update_irq(ctx); v.into() }
                None => RX_EMPTY,
            },
            FIFO_LEVEL => (self.tx.len.min(0xff) | self.rx.len << 8) as u32,
            SMSTA => self.status(),
            o if o < 0x100 => {
                if !matches!(o, IMASK | CTL | RX_THRESHOLD) { self.unmodelled |= 1 << (o / 4) }
                self.regs[o as usize / 4]
            }
            _ => 0,
        };
        let v = word >> (8 * (offset & 3));
        match size { Size::Byte => v & 0xff, Size::Half => v & 0xffff, Size::Word => v }
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, _size: Size, value: u32) {
        match offset & !3 {
            MTXFIFO => {
                if value as u16 & TX_START != 0 { self.run_clocks(ctx.now) }
                self.tx.push(value as u16);
                self.run();
            }
            SMSTA => {
                self.status &= !value;
                if value & STA_NACK != 0 && self.bus == Bus::Refused { self.bus = Bus::Idle }
            }
            CTL => {
                if value & CTL_RESET_TX != 0 {
                    self.tx.clear();
                    self.read_left = 0;
                    if self.bus == Bus::Refused { self.bus = Bus::Idle }
                }
                if value & CTL_RESET_RX != 0 { self.rx.clear() }
                // The driver keeps bits 31:8 when it sets the divider, so the resets must clear themselves.
                self.regs[CTL as usize / 4] = value & !(CTL_RESET_TX | CTL_RESET_RX);
                self.run();
            }
            o @ (IMASK | RX_THRESHOLD) => self.regs[o as usize / 4] = value,
            MRXFIFO | FIFO_LEVEL => {}
            o if o < 0x100 => {
                self.unmodelled |= 1 << (o / 4);
                self.regs[o as usize / 4] = value;
            }
            _ => {}
        }
        self.update_irq(ctx);
    }
    fn deadline(&self) -> Option<u64> {
        let pmu = self.pmu.as_ref().and_then(Pmu::deadline);
        pmu.into_iter().chain(self.sensors.as_ref().and_then(SensorBus::deadline)).min()
    }
    fn tick(&mut self, ctx: &Ctx) { self.run_clocks(ctx.now) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{IrqLines, Ram};
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Pads(Mutex<Vec<(u32, bool)>>);
    impl Pins for Pads {
        fn drive(&self, pin: u32, level: bool) { self.0.lock().unwrap().push((pin, level)) }
        fn level(&self, _: u32) -> bool { true }
    }
    #[derive(Default)]
    struct Log { written: Vec<u8>, starts: Vec<bool>, stops: u32, next: u8 }
    /// Accepts writes up to 0xee and returns consecutive bytes.
    struct Probe(Arc<Mutex<Log>>);
    impl I2cSlave for Probe {
        fn address(&self) -> u8 { 0x74 }
        fn start(&mut self, read: bool) -> bool { self.0.lock().unwrap().starts.push(read); true }
        fn write(&mut self, byte: u8) -> bool { self.0.lock().unwrap().written.push(byte); byte != 0xee }
        fn read(&mut self) -> u8 { let mut l = self.0.lock().unwrap(); l.next = l.next.wrapping_add(1); l.next }
        fn stop(&mut self) { self.0.lock().unwrap().stops += 1 }
    }
    struct Rig { dev: I2c, log: Arc<Mutex<Log>>, ram: Ram, irq: IrqLines }
    impl Rig {
        fn new() -> Self {
            let log = Arc::new(Mutex::new(Log::default()));
            let mut dev = I2c::new(0, &Pads::default());
            dev.attach(Box::new(Probe(log.clone())));
            Self { dev, log, ram: Ram::new(4), irq: IrqLines::default() }
        }
        fn w(&mut self, o: u32, v: u32) {
            self.dev.write(&Ctx { ram: &self.ram, irq: &self.irq, now: 0 }, o, Size::Word, v)
        }
        fn r(&mut self, o: u32) -> u32 {
            self.dev.read(&Ctx { ram: &self.ram, irq: &self.irq, now: 0 }, o, Size::Word)
        }
        fn irq(&self) -> bool { self.irq.word(0) >> 0x12 & 1 != 0 }
    }

    #[test]
    fn pads_idle_high() {
        let pads = Pads::default();
        I2c::new(2, &pads);
        assert_eq!(*pads.0.lock().unwrap(), [(0x58, true), (0x59, true)]);
    }
    #[test]
    fn write_transfer_ends_with_one_interrupt() {
        let mut t = Rig::new();
        for v in [0x1e8, 0x12, 0x34, 0x256] { t.w(MTXFIFO, v) }
        assert!(!t.irq());
        t.w(IMASK, 0x0880_0040);
        assert!(t.irq());
        let s = t.r(SMSTA);
        assert_eq!(s & (STA_ENDED | STA_NACK | STA_ACTIVE), STA_ENDED);
        t.w(IMASK, 0);
        t.w(SMSTA, s);
        assert_eq!(t.r(SMSTA) & STA_ENDED, 0);
        t.w(IMASK, 0x0880_0040);
        assert!(!t.irq());
        let l = t.log.lock().unwrap();
        assert_eq!((&l.written[..], &l.starts[..], l.stops), (&[0x12, 0x34, 0x56][..], &[false][..], 1));
    }
    #[test]
    fn read_transfer_signals_the_threshold_and_drains() {
        let mut t = Rig::new();
        // The driver's read: register number with a stop, then start, count and stop.
        for v in [0x1e8, 0x249, 0x1e9, 0x604] { t.w(MTXFIFO, v) }
        t.w(RX_THRESHOLD, 4 << 8);
        t.w(IMASK, 0x00b0_0040);
        assert!(t.irq());
        assert_eq!(t.r(FIFO_LEVEL), 4 << 8);
        let s = t.r(SMSTA);
        assert_eq!(s & (STA_ENDED | STA_RX_LEVEL | STA_NACK), STA_ENDED | STA_RX_LEVEL);
        t.w(SMSTA, s);
        for i in 1..=4 { assert_eq!(t.r(MRXFIFO), i) }
        assert_eq!(t.r(MRXFIFO), RX_EMPTY);
        assert!(!t.irq());
        assert_eq!(t.log.lock().unwrap().starts, [false, true]);
    }
    #[test]
    fn long_read_stalls_until_the_fifo_drains() {
        let mut t = Rig::new();
        for v in [0x1e9, 0x4c8, 0x202] { t.w(MTXFIFO, v) }
        assert_eq!(t.r(FIFO_LEVEL), 128 << 8 | 1);
        assert_ne!(t.r(SMSTA) & STA_ACTIVE, 0);
        for i in 1..=200 { assert_eq!(t.r(MRXFIFO), i) }
        assert_eq!(t.r(SMSTA) & (STA_ACTIVE | STA_ENDED), STA_ENDED);
    }
    #[test]
    fn absent_address_is_refused_and_the_bus_recovers() {
        let mut t = Rig::new();
        for v in [0x120, 0x201, 0x121, 0x601] { t.w(MTXFIFO, v) }
        t.w(RX_THRESHOLD, 1 << 8);
        t.w(IMASK, 0x00b0_0040);
        assert!(t.irq());
        let s = t.r(SMSTA);
        assert_eq!(s & (STA_ENDED | STA_NACK | STA_RX_LEVEL), STA_ENDED | STA_NACK);
        t.w(CTL, 0x610);
        assert_eq!(t.r(CTL), 0x10);
        t.w(SMSTA, s);
        assert!(!t.irq());
        t.w(MTXFIFO, 0x1e8);
        t.w(MTXFIFO, 0x211);
        assert_eq!(t.r(SMSTA) & (STA_ENDED | STA_NACK), STA_ENDED);
        assert_eq!(t.log.lock().unwrap().written, [0x11]);
    }
    #[test]
    fn refused_data_byte_drops_the_rest() {
        let mut t = Rig::new();
        for v in [0x1e8, 0xee, 0x11, 0x222] { t.w(MTXFIFO, v) }
        assert_ne!(t.r(SMSTA) & STA_NACK, 0);
        let l = t.log.lock().unwrap();
        assert_eq!((&l.written[..], l.stops), (&[0xee][..], 1));
    }
    #[test]
    fn deadline_is_the_earlier_of_pmu_and_sensors() {
        let mut t = Rig::new();
        let pads: Arc<dyn Pins> = Arc::new(Pads::default());
        t.dev = I2c::new(0, &*pads);
        t.dev.attach_pmu(Pmu::new(pads.clone(), 0));
        t.dev.attach_sensors(crate::dev::sensors::Sensors::new(pads).i2c0);
        assert_eq!(t.dev.deadline(), None);
        // PMU alarm at 100 s, then the gyroscope's sampling, which is due sooner, then the gyroscope off.
        for v in [0x1e8, 0x5e, 100, 0, 0, 0, 0x241] { t.w(MTXFIFO, v) }
        assert_eq!(t.dev.deadline(), Some(2_400_000_000));
        for v in [0x1d4, 0x20, 0x20f] { t.w(MTXFIFO, v) }
        assert!(t.dev.deadline().unwrap() < 24_000_000);
        for v in [0x1d4, 0x20, 0x200] { t.w(MTXFIFO, v) }
        assert_eq!(t.dev.deadline(), Some(2_400_000_000));
    }
    #[test]
    fn arbitrary_guest_writes_do_not_panic() {
        let mut t = Rig::new();
        let mut x = 0x1234_5678u32;
        for _ in 0..200_000 {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            let o = if x & 1 != 0 { MTXFIFO } else { x >> 8 & 0xfff };
            if x & 2 != 0 { t.w(o, x >> 20 | 0xe8 * (x >> 4 & 1)) } else { t.r(o); }
        }
    }
}
