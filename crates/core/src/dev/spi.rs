//! SPI controllers ("spi-1,samsung", `spi-version` 1): SPI1 carries the touch controller, SPI3 the
//! audio codec.
//!
//! Register evidence is AppleSamsungSPI in the 14G61 kernel (load address 0x807de000); the names of
//! the bits agree with Linux's public description of the same block:
//!   +0x00 control: bit 0 run, bits 2 and 3 empty the transmit and receive FIFO
//!   +0x04 configuration: bits 5-6 mode (1 programmed I/O, 2 DMA), bits 7, 8 and 21 interrupt
//!         enables for status bits 0, 1 and 22, bit 13 least significant bit first, bits 15-16
//!         word size (1, 2 or 4 bytes)
//!   +0x08 status: bit 0 receive count reached, bit 1 FIFOs want service, bit 22 transmit count
//!         reached, all cleared by writing one; bits 6-10 transmit and 11-15 receive FIFO level
//!   +0x0c chip-select pin, only used with `spi-internal-cs`, which this board does not have
//!   +0x10 transmit data  +0x20 receive data  +0x30 clock divider  +0x34 receive count
//!   +0x38 delay between words  +0x4c transmit count
//!
//! Words move as soon as they are written, so the clock divider and the delay are only stored.
//! The driver never reads the counts back; that they count down is this model's choice.
use super::cdma::DmaPort;
use super::pmgr::{Registers, lane};
use super::{Pins, SpiSlave};
use crate::bus::{Ctx, Device, Size};
use std::sync::Arc;

pub const SIZE: u32 = 0x1000;

/// Where a controller sits. `select` is the pad of `function-spi_cs0`, active low.
#[derive(Clone, Copy, Debug)]
pub struct Port { pub base: u32, pub irq: usize, pub select: u32 }
pub const SPI1: Port = Port { base: 0x3210_0000, irq: 0x1d, select: 0x0601 };
pub const SPI3: Port = Port { base: 0x3230_0000, irq: 0x1f, select: 0x0a07 };

const CONTROL: u32 = 0x00;
const CONFIG: u32 = 0x04;
const STATUS: u32 = 0x08;
const PIN: u32 = 0x0c;
pub const TX_DATA: u32 = 0x10;
pub const RX_DATA: u32 = 0x20;
const CLOCK_DIVIDER: u32 = 0x30;
const RX_COUNT: u32 = 0x34;
const WORD_DELAY: u32 = 0x38;
const TX_COUNT: u32 = 0x4c;

const RUN: u32 = 1;
const TX_RESET: u32 = 1 << 2;
const RX_RESET: u32 = 1 << 3;

const MODE: u32 = 3 << 5;
const MODE_DMA: u32 = 2 << 5;
const LSB_FIRST: u32 = 1 << 13;

const RX_DONE: u32 = 1;
const SERVICE: u32 = 1 << 1;
const TX_DONE: u32 = 1 << 22;
/// Configuration bit that lets a status bit interrupt.
const ENABLES: [(u32, u32); 3] = [(1 << 7, RX_DONE), (1 << 8, SERVICE), (1 << 21, TX_DONE)];

const DEPTH: usize = 16;

#[derive(Default)]
struct Fifo { words: [u32; DEPTH], head: usize, len: usize }
impl Fifo {
    /// A full FIFO drops the word.
    fn push(&mut self, word: u32) {
        if self.len == DEPTH { return }
        self.words[(self.head + self.len) % DEPTH] = word;
        self.len += 1;
    }
    fn pop(&mut self) -> Option<u32> {
        if self.len == 0 { return None }
        let word = self.words[self.head];
        self.head = (self.head + 1) % DEPTH;
        self.len -= 1;
        Some(word)
    }
}

pub struct Spi {
    port: Port,
    slave: Box<dyn SpiSlave>,
    pins: Arc<dyn Pins>,
    regs: Registers,
    status: u32,
    tx: Fifo,
    rx: Fifo,
    tx_left: u32,
    rx_left: u32,
    selected: bool,
}

impl Spi {
    pub fn new(port: Port, slave: Box<dyn SpiSlave>, pins: Arc<dyn Pins>) -> Self {
        Self {
            port, slave, pins, regs: Registers::new(SIZE), status: 0, tx: Fifo::default(), rx: Fifo::default(),
            tx_left: 0, rx_left: 0, selected: false,
        }
    }
    /// Offsets the guest touched that are only stored, each once.
    pub fn unmodelled(&self) -> impl Iterator<Item = u32> + '_ { self.regs.unmodelled() }

    /// The driver moves the chip-select pad between a transfer's FIFO reset and its mode change, and
    /// back after the mode is off. Looking at the pad on every control and configuration write
    /// therefore sees every edge.
    fn sample_select(&mut self) {
        let active = !self.pins.level(self.port.select);
        if active != self.selected {
            self.selected = active;
            self.slave.select(active);
        }
    }

    fn word_bytes(&self) -> usize { 1 << (self.regs.get(CONFIG) >> 15 & 3).min(2) }

    fn exchange(&mut self, out: u32) -> u32 {
        if !self.selected { return u32::MAX >> (32 - 8 * self.word_bytes()) }
        let lsb_first = self.regs.get(CONFIG) & LSB_FIRST != 0;
        let bytes = self.word_bytes();
        let mut word = 0;
        for i in 0..bytes {
            let shift = 8 * if lsb_first { i } else { bytes - 1 - i };
            let byte = (out >> shift) as u8;
            let answer = if lsb_first { self.slave.transfer(byte.reverse_bits()).reverse_bits() } else { self.slave.transfer(byte) };
            word |= u32::from(answer) << shift;
        }
        word
    }

    /// Moves words until a FIFO or a count stops the transfer.
    fn shift(&mut self) {
        if self.regs.get(CONTROL) & RUN == 0 { return }
        while self.rx_left == 0 || self.rx.len < DEPTH {
            let out = if self.tx_left != 0 {
                let Some(word) = self.tx.pop() else { return };
                self.tx_left -= 1;
                if self.tx_left == 0 { self.status |= TX_DONE }
                word
            } else if self.rx_left != 0 && self.regs.get(CONFIG) & MODE != 0 {
                u32::MAX
            } else {
                return
            };
            let word = self.exchange(out);
            self.status |= SERVICE;
            if self.rx_left != 0 {
                self.rx.push(word);
                self.rx_left -= 1;
                if self.rx_left == 0 { self.status |= RX_DONE }
            }
        }
    }

    fn update_irq(&self, ctx: &Ctx) {
        let config = self.regs.get(CONFIG);
        ctx.irq.set(self.port.irq, ENABLES.iter().any(|(enable, bit)| config & enable != 0 && self.status & bit != 0));
    }

    fn pop_rx(&mut self) -> u32 {
        let word = self.rx.pop().unwrap_or(0);
        self.shift();
        word
    }
}

impl Device for Spi {
    fn read(&mut self, ctx: &Ctx, offset: u32, size: Size) -> u32 {
        let word = match offset & !3 {
            STATUS => self.status | (self.tx.len as u32) << 6 | (self.rx.len as u32) << 11,
            RX_DATA => {
                let word = self.pop_rx();
                self.update_irq(ctx);
                word
            }
            RX_COUNT => self.rx_left,
            TX_COUNT => self.tx_left,
            at @ (CONTROL | CONFIG | PIN | TX_DATA | CLOCK_DIVIDER | WORD_DELAY) => self.regs.get(at),
            at => { self.regs.note(at); self.regs.get(at) }
        };
        lane(word, offset, size)
    }

    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        let (at, shift) = (offset & !3, 8 * (offset & 3));
        let mask = lane(u32::MAX, 0, size) << shift;
        let value = self.regs.get(at) & !mask | value << shift & mask;
        match at {
            CONTROL => {
                if value & TX_RESET != 0 { self.tx.len = 0 }
                if value & RX_RESET != 0 { self.rx.len = 0 }
                self.regs.set(at, value & !(TX_RESET | RX_RESET));
                self.sample_select();
            }
            CONFIG => {
                self.regs.set(at, value);
                self.sample_select();
            }
            STATUS => self.status &= !value,
            TX_DATA => self.tx.push(value),
            RX_COUNT => self.rx_left = value,
            TX_COUNT => self.tx_left = value,
            RX_DATA => {}
            _ => {
                if !matches!(at, PIN | CLOCK_DIVIDER | WORD_DELAY) { self.regs.note(at) }
                self.regs.set(at, value);
            }
        }
        self.shift();
        self.update_irq(ctx);
    }
}

/// The request lines of `dma-channels`; only SPI1 has any.
impl DmaPort for Spi {
    fn available(&mut self, _ctx: &Ctx, fifo: u32) -> usize {
        let on = fifo == self.port.base + RX_DATA && self.regs.get(CONFIG) & MODE == MODE_DMA;
        if on { self.rx.len * self.word_bytes() } else { 0 }
    }
    fn receive(&mut self, ctx: &Ctx, _fifo: u32, out: &mut [u8]) {
        for bytes in out.chunks_mut(self.word_bytes()) {
            let word = self.pop_rx().to_le_bytes();
            bytes.copy_from_slice(&word[..bytes.len()]);
        }
        self.update_irq(ctx);
    }
    fn room(&mut self, _ctx: &Ctx, fifo: u32) -> usize {
        let on = fifo == self.port.base + TX_DATA && self.regs.get(CONFIG) & MODE == MODE_DMA;
        if on { (DEPTH - self.tx.len) * self.word_bytes() } else { 0 }
    }
    fn transmit(&mut self, ctx: &Ctx, _fifo: u32, data: &[u8]) {
        for bytes in data.chunks(self.word_bytes()) {
            let mut word = [0; 4];
            word[..bytes.len()].copy_from_slice(bytes);
            self.tx.push(u32::from_le_bytes(word));
            self.shift();
        }
        self.update_irq(ctx);
    }
}

/// The transfer sequences of AppleSamsungSPI, for tests of this file and of the slaves.
#[cfg(test)]
pub(super) mod driver {
    use super::*;
    use crate::bus::{IrqLines, Ram};
    use crate::dev::gpio::{Gpio, Pads};

    /// 8-bit words, mode 0, most significant bit first.
    const BASE_CONFIG: u32 = 0x4018;

    pub struct Bus { pub spi: Spi, pub gpio: Gpio, pub pads: Arc<Pads>, pub irq: Arc<IrqLines>, pub ram: Ram }

    impl Bus {
        pub fn new(port: Port, slave: impl FnOnce(Arc<Pads>) -> Box<dyn SpiSlave>) -> Self {
            let irq = Arc::new(IrqLines::default());
            let gpio = Gpio::new(irq.clone());
            let pads = gpio.pads();
            let mut bus = Self { spi: Spi::new(port, slave(pads.clone()), pads.clone()), gpio, pads, irq, ram: Ram::new(4) };
            bus.pad(port.select, true);
            bus
        }
        pub fn read(&mut self, offset: u32) -> u32 {
            self.spi.read(&Ctx { ram: &self.ram, irq: &self.irq, now: 0 }, offset, Size::Word)
        }
        pub fn write(&mut self, offset: u32, value: u32) {
            self.spi.write(&Ctx { ram: &self.ram, irq: &self.irq, now: 0 }, offset, Size::Word, value)
        }
        pub fn line(&self) -> bool { self.irq.word(self.spi.port.irq / 32) >> (self.spi.port.irq % 32) & 1 != 0 }
        /// Makes a pad an output, given as `port << 8 | bit`.
        pub fn pad(&mut self, pad: u32, level: bool) {
            let offset = 4 * ((pad >> 8) * 8 + (pad & 7));
            self.gpio.write(&Ctx { ram: &self.ram, irq: &self.irq, now: 0 }, offset, Size::Word, 0x202 | u32::from(level));
        }
        fn start(&mut self, rx: usize, tx: usize) {
            self.write(RX_COUNT, rx as u32);
            self.write(TX_COUNT, tx as u32);
            self.write(CLOCK_DIVIDER, 4);
            self.write(WORD_DELAY, 0);
            self.write(STATUS, 0x40_000f);
            self.write(CONFIG, BASE_CONFIG);
            self.write(CONTROL, 0xd);
            self.pad(self.spi.port.select, false);
        }
        fn finish(&mut self) {
            self.write(CONFIG, BASE_CONFIG);
            self.pad(self.spi.port.select, true);
        }
        /// Programmed I/O as in 0x807e0480, with the interrupt handler's loop at 0x807e1024.
        pub fn transfer(&mut self, out: &[u8]) -> Vec<u8> {
            let mut answer = Vec::new();
            self.start(out.len(), out.len());
            self.write(CONFIG, BASE_CONFIG | 0x20);
            let mut sent = out.len().min(DEPTH);
            for &byte in &out[..sent] { self.write(TX_DATA, byte.into()) }
            self.write(CONFIG, BASE_CONFIG | 0x20 | if sent == out.len() { 0x80 } else { 0x100 });
            while answer.len() < out.len() {
                assert!(self.line(), "the driver would sleep forever after {} of {} bytes", answer.len(), out.len());
                loop {
                    let status = self.read(STATUS);
                    self.write(STATUS, status);
                    let level = status >> 11 & 0x1f;
                    if level == 0 { break }
                    for _ in 0..level { answer.push(self.read(RX_DATA) as u8) }
                    for _ in 0..16 - (status >> 6 & 0x1f) {
                        if sent == out.len() { break }
                        self.write(TX_DATA, out[sent].into());
                        sent += 1;
                    }
                }
                if sent == out.len() { self.write(CONFIG, BASE_CONFIG | 0xa0) }
            }
            self.finish();
            assert!(!self.line());
            answer
        }
        /// Transmit-only DMA as in 0x807dfdf0.
        pub fn send_by_dma(&mut self, out: &[u8]) {
            let fifo = self.spi.port.base + TX_DATA;
            self.start(0, out.len());
            let ctx = Ctx { ram: &self.ram, irq: &self.irq, now: 0 };
            assert_eq!(self.spi.room(&ctx, fifo), 0, "requests start with the mode");
            self.write(CONFIG, BASE_CONFIG | MODE_DMA);
            let mut left = out;
            while !left.is_empty() {
                let ctx = Ctx { ram: &self.ram, irq: &self.irq, now: 0 };
                let n = self.spi.room(&ctx, fifo).min(left.len());
                assert_ne!(n, 0, "the channel would wait forever");
                self.spi.transmit(&ctx, fifo, &left[..n]);
                left = &left[n..];
            }
            assert_eq!(self.read(STATUS) >> 6 & 0x1f, 0);
            self.finish();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::driver::Bus;
    use super::*;
    use std::sync::Mutex;

    /// Answers every byte with its complement and logs what it saw.
    #[derive(Clone, Default)]
    struct Echo(Arc<Mutex<Vec<String>>>);
    impl SpiSlave for Echo {
        fn select(&mut self, active: bool) { self.0.lock().unwrap().push(if active { "[" } else { "]" }.into()) }
        fn transfer(&mut self, out: u8) -> u8 { self.0.lock().unwrap().push(format!("{out:02x}")); !out }
    }
    fn rig() -> (Bus, Echo) {
        let echo = Echo::default();
        let slave = echo.clone();
        (Bus::new(SPI1, |_| Box::new(slave)), echo)
    }
    impl Echo { fn log(&self) -> String { std::mem::take(&mut *self.0.lock().unwrap()).concat() } }

    #[test]
    fn programmed_transfers_of_any_length_complete() {
        let (mut bus, echo) = rig();
        for len in [1, 2, 15, 16, 17, 31, 32, 33, 300] {
            let out: Vec<u8> = (0..len).map(|i| i as u8).collect();
            assert_eq!(bus.transfer(&out), out.iter().map(|b| !b).collect::<Vec<_>>());
        }
        echo.log();
        // Each transfer is its own transaction even though nothing happens on the bus in between.
        bus.transfer(&[1]);
        bus.transfer(&[2]);
        assert_eq!(echo.log(), "][01][02");
    }

    #[test]
    fn a_full_receive_fifo_stops_the_clock() {
        let (mut bus, echo) = rig();
        bus.pad(SPI1.select, false);
        bus.write(RX_COUNT, 40);
        bus.write(TX_COUNT, 40);
        bus.write(CONTROL, 0xd);
        for i in 0..40 { bus.write(TX_DATA, i) }
        // 16 words arrived, 16 wait, 8 were lost to the full transmit FIFO.
        assert_eq!(bus.read(STATUS), SERVICE | 16 << 6 | 16 << 11);
        assert_eq!(echo.log().len(), 1 + 2 * 16);
        assert_eq!(bus.read(RX_DATA), 0xff);
        assert_eq!(bus.read(STATUS) >> 6 & 0x3ff, 15 | 16 << 5);
        assert_eq!(bus.read(RX_COUNT), 40 - 17);
    }

    #[test]
    fn dma_moves_both_directions() {
        let (mut bus, echo) = rig();
        bus.send_by_dma(&[0x5a; 100]);
        assert_eq!(echo.log().matches("5a").count(), 100);

        bus.pad(SPI1.select, false);
        bus.write(RX_COUNT, 40);
        bus.write(TX_COUNT, 40);
        bus.write(CONTROL, 0xd);
        bus.write(CONFIG, MODE_DMA);
        let ctx = Ctx { ram: &bus.ram, irq: &bus.irq, now: 0 };
        let (tx, rx) = (SPI1.base + TX_DATA, SPI1.base + RX_DATA);
        let (mut sent, mut got) = (0u8, Vec::new());
        while got.len() < 40 {
            let n = bus.spi.room(&ctx, tx).min(40 - sent as usize);
            let data: Vec<u8> = (sent..sent + n as u8).collect();
            bus.spi.transmit(&ctx, tx, &data);
            sent += n as u8;
            let mut data = vec![0; bus.spi.available(&ctx, rx)];
            assert!(!data.is_empty());
            bus.spi.receive(&ctx, rx, &mut data);
            got.extend(data);
        }
        assert_eq!(got, (0..40).map(|i: u8| !i).collect::<Vec<_>>());
        assert_eq!(bus.spi.available(&ctx, tx) + bus.spi.room(&ctx, rx), 0);
    }

    #[test]
    fn word_size_and_bit_order() {
        let (mut bus, echo) = rig();
        bus.pad(SPI1.select, false);
        bus.write(CONTROL, 1);
        for (config, sent, answer) in [(1 << 15, "1234", 0xedcb), (1 << 15 | LSB_FIRST, "2c48", 0xedcb), (2 << 15, "00001234", 0xffff_edcb)] {
            bus.write(CONFIG, config);
            bus.write(RX_COUNT, 1);
            bus.write(TX_COUNT, 1);
            bus.write(TX_DATA, 0x1234);
            assert_eq!(bus.read(RX_DATA), answer);
            assert_eq!(echo.log().trim_start_matches('['), sent);
        }
    }

    #[test]
    fn unselected_slaves_hear_nothing_and_unknown_registers_are_reported() {
        let (mut bus, echo) = rig();
        bus.write(RX_COUNT, 1);
        bus.write(TX_COUNT, 1);
        bus.write(CONTROL, 1);
        bus.write(TX_DATA, 0);
        assert_eq!((bus.read(RX_DATA), echo.log().as_str()), (0xff, ""));
        bus.write(0x44, 7);
        assert_eq!(bus.read(0x44), 7);
        assert_eq!(bus.spi.unmodelled().collect::<Vec<_>>(), [0x44]);
    }
}
