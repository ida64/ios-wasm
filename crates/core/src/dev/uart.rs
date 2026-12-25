//! Samsung-style UART ("uart-1,samsung", uart-version 1) as used by UART1-6.
//!
//! Register offsets and bits are the ones the kernel console and AppleSamsungSerial use. The
//! generic serial clock is the 24 MHz reference, so guest ticks are baud clock periods.
use crate::bus::{Ctx, Device, Size};

/// UART1 to UART6; the kernel console is the last one, the gas gauge the one before.
pub const BASE: [u32; 6] = [0x3260_0000, 0x3270_0000, 0x3280_0000, 0x3290_0000, 0x32a0_0000, 0x32b0_0000];
pub const IRQ: [usize; 6] = [0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b];
pub const SIZE: u32 = 0x1000;

const ULCON: u32 = 0x00;
const UCON: u32 = 0x04;
const UFCON: u32 = 0x08;
const UMCON: u32 = 0x0c;
const UTRSTAT: u32 = 0x10;
const UERSTAT: u32 = 0x14;
const UFSTAT: u32 = 0x18;
const UMSTAT: u32 = 0x1c;
const UTXH: u32 = 0x20;
const URXH: u32 = 0x24;
const UBRDIV: u32 = 0x28;
/// Measured baud period and the per-bit sample points: stored only.
const UABRCNT: u32 = 0x2c;
const SAMPLE_POINTS: [u32; 2] = [0x34, 0x38];

/// Mode fields: 0 off, 1 interrupt or polling, 2 and 3 DMA.
const UCON_RX_MODE: u32 = 3;
const UCON_TX_MODE: u32 = 3 << 2;
const UCON_BREAK: u32 = 1 << 4;
const UCON_RX_TIMEOUT: u32 = 1 << 7;

const UFCON_ENABLE: u32 = 1 << 0;
/// Receive and transmit FIFO resets; they read back as zero.
const UFCON_RESETS: u32 = 3 << 1;
const UFCON_RX_RESET: u32 = 1 << 1;
const UFCON_TX_RESET: u32 = 1 << 2;
const UMCON_AUTO_FLOW: u32 = 1 << 4;

// UTRSTAT: three live flags, then latched interrupts that are cleared by writing one.
const RX_READY: u32 = 1 << 0;
const TX_BUFFER_EMPTY: u32 = 1 << 1;
const TX_IDLE: u32 = 1 << 2;
const INT_RX_TIMEOUT: u32 = 1 << 3;
const INT_RX: u32 = 1 << 4;
const INT_TX: u32 = 1 << 5;
const INT_ERROR: u32 = 1 << 6;
const INT_AUTOBAUD: u32 = 1 << 8;
const INT_ALL: u32 = INT_RX_TIMEOUT | INT_RX | INT_TX | INT_ERROR | INT_AUTOBAUD;

const ERR_OVERRUN: u32 = 1 << 0;
const ERR_BREAK: u32 = 1 << 3;

const FIFO_DEPTH: usize = 16;
/// Idle time, in characters, after which a partly filled receive FIFO interrupts.
const TIMEOUT_CHARS: u64 = 4;

/// One event on the receive line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Line { Byte(u8), Break }

/// What the UART's pads are wired to: a sink for transmitted bytes and a source of received ones.
pub trait SerialPort: Send {
    fn send(&mut self, byte: u8);
    /// The guest starts or stops holding its transmit line low.
    fn set_break(&mut self, _active: bool) {}
    /// True if `receive` has something. It must stay true until it is taken.
    fn ready(&self) -> bool { false }
    fn receive(&mut self) -> Option<Line> { None }
}

/// A UART with nothing attached.
pub struct Unconnected;
impl SerialPort for Unconnected {
    fn send(&mut self, _byte: u8) {}
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pacing {
    /// Characters take the time the programmed baud rate gives them.
    Baud,
    /// Characters move at once, and the peer waits while the receive FIFO is full. For the
    /// console and other peers where the wait would only cost guest time.
    Immediate,
}

/// DMA request lines, high while the FIFO is past its trigger level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaRequest { pub rx: bool, pub tx: bool }

struct Fifo { data: [u8; FIFO_DEPTH], head: usize, len: usize }
impl Fifo {
    const fn new() -> Self { Self { data: [0; FIFO_DEPTH], head: 0, len: 0 } }
    /// The caller has checked that there is room.
    fn push(&mut self, byte: u8) {
        self.data[(self.head + self.len) % FIFO_DEPTH] = byte;
        self.len += 1;
    }
    fn pop(&mut self) -> Option<u8> {
        if self.len == 0 { return None }
        let byte = self.data[self.head];
        self.head = (self.head + 1) % FIFO_DEPTH;
        self.len -= 1;
        Some(byte)
    }
}

pub struct Uart<P> {
    port: P,
    irq: usize,
    irq_level: bool,
    pacing: Pacing,
    /// Everything that only stores; also backs the unmodelled offsets.
    regs: [u32; SIZE as usize / 4],
    unmodelled: [u64; SIZE as usize / 4 / 64],
    pending: u32,
    errors: u32,
    tx: Fifo,
    rx: Fifo,
    /// The character on the transmit line and the time its stop bit ends.
    shifting: Option<(u8, u64)>,
    /// Earliest time the next received character can be complete.
    rx_next: u64,
    timeout_at: Option<u64>,
}

impl<P: SerialPort> Uart<P> {
    pub fn new(irq: usize, pacing: Pacing, port: P) -> Self {
        Self {
            port, irq, irq_level: false, pacing,
            regs: [0; SIZE as usize / 4], unmodelled: [0; SIZE as usize / 4 / 64],
            pending: 0, errors: 0, tx: Fifo::new(), rx: Fifo::new(),
            shifting: None, rx_next: 0, timeout_at: None,
        }
    }
    pub fn port(&mut self) -> &mut P { &mut self.port }

    /// Offsets the guest touched that have no behaviour here.
    pub fn unmodelled(&self) -> impl Iterator<Item = u32> + '_ {
        (0..SIZE / 4).filter(|i| self.unmodelled[*i as usize / 64] >> (i % 64) & 1 != 0).map(|i| i * 4)
    }
    pub fn dma_request(&self) -> DmaRequest {
        let ucon = self.reg(UCON);
        DmaRequest {
            rx: ucon & 2 != 0 && self.rx.len >= self.rx_trigger(),
            tx: ucon & 8 != 0 && self.tx.len <= self.tx_trigger(),
        }
    }

    fn reg(&self, offset: u32) -> u32 { self.regs[offset as usize / 4] }
    fn depth(&self) -> usize { if self.reg(UFCON) & UFCON_ENABLE != 0 { FIFO_DEPTH } else { 1 } }
    fn rx_trigger(&self) -> usize {
        let ufcon = self.reg(UFCON);
        if ufcon & UFCON_ENABLE != 0 { ((ufcon >> 4 & 3) as usize + 1) * 4 } else { 1 }
    }
    fn tx_trigger(&self) -> usize {
        let ufcon = self.reg(UFCON);
        if ufcon & UFCON_ENABLE != 0 { (ufcon >> 6 & 3) as usize * 4 } else { 0 }
    }
    /// Time of one character: start bit, data, parity and stop bits.
    fn char_ticks(&self) -> u64 {
        let (div, line) = (self.reg(UBRDIV), self.reg(ULCON));
        let bit = u64::from((div & 0xffff) + 1) * u64::from(16 - (div >> 16 & 0xf));
        let bits = 1 + 5 + (line & 3) + (line >> 2 & 1) + 1 + (line >> 5 & 1);
        bit * u64::from(bits)
    }
    fn line_ticks(&self) -> u64 {
        match self.pacing { Pacing::Baud => self.char_ticks(), Pacing::Immediate => 0 }
    }
    /// The peer has to hold its next character back.
    fn rx_held(&self) -> bool {
        let flow = self.pacing == Pacing::Immediate || self.reg(UMCON) & UMCON_AUTO_FLOW != 0;
        flow && self.rx.len >= self.depth()
    }

    /// The enable bits sit eight places above their UTRSTAT bits.
    fn enabled(ucon: u32) -> u32 { ucon >> 8 & INT_ALL }
    fn latch(&mut self, interrupt: u32) { self.pending |= interrupt & Self::enabled(self.reg(UCON)) }
    fn arm_timeout(&mut self, now: u64) {
        let on = self.reg(UCON) & UCON_RX_TIMEOUT != 0 && self.rx.len != 0;
        self.timeout_at = on.then(|| now.saturating_add(self.char_ticks() * TIMEOUT_CHARS));
    }
    fn accept(&mut self, line: Line, now: u64) {
        let byte = match line {
            Line::Byte(byte) => byte,
            Line::Break => { self.errors |= ERR_BREAK; self.latch(INT_ERROR); 0 }
        };
        if self.rx.len >= self.depth() {
            self.errors |= ERR_OVERRUN;
            self.latch(INT_ERROR);
            return;
        }
        self.rx.push(byte);
        if self.rx.len >= self.rx_trigger() { self.latch(INT_RX) }
        self.arm_timeout(now);
    }

    /// Moves characters up to `now`.
    fn advance(&mut self, now: u64) {
        let ticks = self.line_ticks();
        let mut start = now;
        loop {
            match self.shifting {
                Some((byte, done)) if done <= now => {
                    self.shifting = None;
                    self.port.send(byte);
                    start = done;
                }
                Some(_) => break,
                None => {
                    if self.reg(UCON) & UCON_TX_MODE == 0 { break }
                    let Some(byte) = self.tx.pop() else { break };
                    if self.tx.len == self.tx_trigger() { self.latch(INT_TX) }
                    self.shifting = Some((byte, start.saturating_add(ticks)));
                }
            }
        }
        if self.reg(UCON) & UCON_RX_MODE != 0 {
            // At most one character per call when paced: a late host must not cause an overrun.
            while now >= self.rx_next && !self.rx_held() {
                let Some(line) = self.port.receive() else { break };
                self.accept(line, now);
                if self.pacing == Pacing::Baud { self.rx_next = now.saturating_add(ticks); break }
            }
        }
        if self.timeout_at.is_some_and(|t| t <= now) {
            self.timeout_at = None;
            self.latch(INT_RX_TIMEOUT);
        }
    }
    fn update_irq(&mut self, ctx: &Ctx) {
        let level = self.pending & Self::enabled(self.reg(UCON)) != 0;
        if level != self.irq_level {
            self.irq_level = level;
            ctx.irq.set(self.irq, level);
        }
    }
    fn write_ucon(&mut self, now: u64, value: u32) {
        let old = std::mem::replace(&mut self.regs[UCON as usize / 4], value);
        // The latches only fill while enabled, so a condition that already holds counts now.
        let mut rising = Self::enabled(value) & !Self::enabled(old);
        if self.rx.len < self.rx_trigger() { rising &= !INT_RX }
        if self.tx.len > self.tx_trigger() { rising &= !INT_TX }
        if self.errors == 0 { rising &= !INT_ERROR }
        self.pending |= rising & (INT_RX | INT_TX | INT_ERROR);
        // The driver restarts the receive timeout by turning it off and on again.
        const TIMEOUT: u32 = UCON_RX_TIMEOUT | INT_RX_TIMEOUT << 8;
        if (old ^ value) & TIMEOUT != 0 { self.arm_timeout(now) }
        if (old ^ value) & UCON_BREAK != 0 { self.port.set_break(value & UCON_BREAK != 0) }
    }
    fn note(&mut self, offset: u32) {
        if offset != UABRCNT && !SAMPLE_POINTS.contains(&offset) {
            let i = offset as usize / 4;
            self.unmodelled[i / 64] |= 1 << (i % 64);
        }
    }
}

impl<P: SerialPort> Device for Uart<P> {
    fn read(&mut self, ctx: &Ctx, offset: u32, size: Size) -> u32 {
        let register = offset & (SIZE - 4);
        self.advance(ctx.now);
        let value = match register {
            ULCON | UCON | UFCON | UMCON | UBRDIV => self.reg(register),
            UTRSTAT => {
                let mut v = self.pending;
                if self.rx.len != 0 { v |= RX_READY }
                if self.tx.len == 0 {
                    v |= TX_BUFFER_EMPTY;
                    if self.shifting.is_none() { v |= TX_IDLE }
                }
                v
            }
            UERSTAT => std::mem::take(&mut self.errors),
            UFSTAT => {
                let (rx, tx) = (self.rx.len as u32, self.tx.len as u32);
                rx & 0xf | (tx & 0xf) << 4 | rx >> 4 << 8 | tx >> 4 << 9
            }
            // Clear to send is always asserted.
            UMSTAT => 1,
            UTXH => 0,
            URXH => match self.rx.pop() {
                Some(byte) => {
                    self.arm_timeout(ctx.now);
                    self.advance(ctx.now);
                    byte.into()
                }
                None => 0,
            },
            _ => { self.note(register); self.reg(register) }
        };
        self.update_irq(ctx);
        let value = value >> (offset % 4 * 8);
        match size { Size::Byte => value & 0xff, Size::Half => value & 0xffff, Size::Word => value }
    }

    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        let register = offset & (SIZE - 4);
        let value = match size { Size::Byte => value & 0xff, Size::Half => value & 0xffff, Size::Word => value };
        self.advance(ctx.now);
        match register {
            ULCON | UMCON | UBRDIV => self.regs[register as usize / 4] = value,
            UCON => self.write_ucon(ctx.now, value),
            UFCON => {
                if value & UFCON_RX_RESET != 0 { self.rx.len = 0; self.timeout_at = None }
                if value & UFCON_TX_RESET != 0 { self.tx.len = 0 }
                self.regs[UFCON as usize / 4] = value & !UFCON_RESETS;
            }
            UTRSTAT => self.pending &= !value,
            UERSTAT | UFSTAT | UMSTAT | URXH => {}
            UTXH => if self.tx.len < self.depth() { self.tx.push(value as u8) },
            _ => { self.note(register); self.regs[register as usize / 4] = value }
        }
        self.advance(ctx.now);
        self.update_irq(ctx);
    }

    fn deadline(&self) -> Option<u64> {
        let tx = self.shifting.map(|(_, done)| done);
        let rx = (self.reg(UCON) & UCON_RX_MODE != 0 && !self.rx_held() && self.port.ready()).then_some(self.rx_next);
        [tx, rx, self.timeout_at].into_iter().flatten().min()
    }
    fn tick(&mut self, ctx: &Ctx) {
        self.advance(ctx.now);
        self.update_irq(ctx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{DRAM_BASE, IrqLines, Ram};
    use std::collections::VecDeque;

    #[derive(Default)]
    struct Peer { sent: Vec<u8>, input: VecDeque<Line> }
    impl SerialPort for Peer {
        fn send(&mut self, byte: u8) { self.sent.push(byte) }
        fn ready(&self) -> bool { !self.input.is_empty() }
        fn receive(&mut self) -> Option<Line> { self.input.pop_front() }
    }

    const LINE: usize = 0x1b;
    /// 115200 baud 8N1 from 24 MHz: 13 * 16 ticks a bit, ten bits a character.
    const DIV: u32 = 12;
    const CHAR: u64 = 2080;
    const RX_INTS: u32 = 1 << 7 | 1 << 11 | 1 << 12 | 1 << 14;

    struct Rig { uart: Uart<Peer>, ram: Ram, irq: IrqLines, now: u64 }
    impl Rig {
        fn new(pacing: Pacing) -> Self {
            let mut rig = Self { uart: Uart::new(LINE, pacing, Peer::default()), ram: Ram::new(4), irq: IrqLines::default(), now: 1000 };
            rig.write(ULCON, 3);
            rig.write(UBRDIV, DIV);
            rig.write(UFCON, 0xc1);
            rig.write(UCON, 0x405);
            rig
        }
        fn read(&mut self, offset: u32) -> u32 {
            self.uart.read(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word)
        }
        fn write(&mut self, offset: u32, value: u32) {
            self.uart.write(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word, value)
        }
        /// Runs device time forward the way the machine does, deadline by deadline.
        fn run(&mut self, ticks: u64) {
            let end = self.now + ticks;
            while let Some(t) = self.uart.deadline().filter(|t| *t <= end) {
                self.now = self.now.max(t);
                self.uart.tick(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now });
            }
            self.now = end;
        }
        fn feed(&mut self, bytes: impl IntoIterator<Item = u8>) {
            self.uart.port().input.extend(bytes.into_iter().map(Line::Byte));
        }
        fn irq(&self) -> bool { self.irq.word(LINE / 32) >> (LINE % 32) & 1 != 0 }
    }

    #[test]
    fn receive_threshold_interrupts_and_acknowledges() {
        let mut r = Rig::new(Pacing::Baud);
        r.write(UCON, 0x405 | RX_INTS);
        r.feed(*b"abcd");
        r.run(CHAR * 2);
        assert_eq!(r.read(UFSTAT), 3);
        assert!(!r.irq());
        r.run(CHAR);
        assert_eq!(r.read(UTRSTAT) & INT_ALL, INT_RX);
        assert!(r.irq());
        r.write(UTRSTAT, INT_RX);
        assert!(!r.irq());
        assert_eq!([0; 4].map(|_| r.read(URXH) as u8), *b"abcd");
        assert_eq!(r.read(UTRSTAT) & RX_READY, 0);
        r.run(CHAR * 10);
        assert!(!r.irq(), "an empty FIFO must not time out");
    }

    #[test]
    fn a_masked_interrupt_does_not_reach_the_line() {
        let mut r = Rig::new(Pacing::Baud);
        r.feed(*b"abcdef");
        r.run(CHAR * 20);
        assert!(!r.irq());
        r.write(UCON, 0x405 | RX_INTS);
        assert!(r.irq(), "enabling sees the FIFO already past its trigger");
        r.write(UCON, 0x405);
        assert!(!r.irq());
    }

    #[test]
    fn a_short_message_times_out_once_and_the_kick_restarts_it() {
        let mut r = Rig::new(Pacing::Baud);
        r.write(UCON, 0x405 | RX_INTS);
        r.feed(*b"x");
        r.run(CHAR * 3);
        assert!(!r.irq());
        r.write(UCON, (0x405 | RX_INTS) & !0x880);
        r.write(UCON, 0x405 | RX_INTS);
        r.run(CHAR * 3);
        assert!(!r.irq());
        r.run(CHAR);
        assert_eq!(r.read(UTRSTAT) & INT_ALL, INT_RX_TIMEOUT);
        r.write(UTRSTAT, INT_RX_TIMEOUT);
        r.run(CHAR * 20);
        assert!(!r.irq());
        assert_eq!(r.read(URXH), u32::from(b'x'));
    }

    #[test]
    fn overrun_keeps_the_oldest_bytes_and_reports_once() {
        let mut r = Rig::new(Pacing::Baud);
        r.write(UCON, 0x405 | 1 << 14);
        r.feed(0..17);
        r.run(CHAR * 15);
        assert_eq!(r.read(UFSTAT), 1 << 8, "sixteen bytes read as full with a zero count");
        assert!(!r.irq());
        r.run(CHAR);
        assert!(r.irq());
        r.write(UTRSTAT, INT_ERROR);
        assert!(!r.irq());
        assert_eq!(r.read(UERSTAT), ERR_OVERRUN);
        assert_eq!(r.read(UERSTAT), 0);
        let got: Vec<u32> = (0..16).map(|_| r.read(URXH)).collect();
        assert_eq!(got, (0..16).collect::<Vec<_>>());
        assert_eq!(r.read(UTRSTAT) & RX_READY, 0);
    }

    #[test]
    fn flow_control_holds_the_peer_instead_of_overrunning() {
        for (pacing, umcon) in [(Pacing::Baud, UMCON_AUTO_FLOW), (Pacing::Immediate, 0)] {
            let mut r = Rig::new(pacing);
            r.write(UMCON, umcon);
            r.feed(0..40);
            r.run(CHAR * 60);
            for want in 0..40 {
                assert_eq!(r.read(URXH), want);
                r.run(CHAR);
            }
            assert_eq!(r.read(UERSTAT), 0);
        }
    }

    #[test]
    fn transmit_drains_at_the_baud_rate_and_interrupts_at_the_trigger() {
        let mut r = Rig::new(Pacing::Baud);
        for i in 0..18 { r.write(UTXH, i) }
        assert_eq!(r.read(UFSTAT), 1 << 9, "one byte shifting, sixteen queued, one refused");
        r.write(UCON, 0x405 | 1 << 13);
        r.run(CHAR * 4 - 1);
        assert!(!r.irq());
        r.run(1);
        assert_eq!(r.read(UFSTAT) >> 4, 12);
        assert!(r.irq());
        r.write(UTRSTAT, INT_TX);
        assert!(!r.irq());
        r.run(CHAR * 12);
        assert_eq!(r.read(UTRSTAT) & (TX_BUFFER_EMPTY | TX_IDLE), TX_BUFFER_EMPTY);
        r.run(CHAR);
        assert_eq!(r.read(UTRSTAT) & (TX_BUFFER_EMPTY | TX_IDLE), TX_BUFFER_EMPTY | TX_IDLE);
        assert_eq!(r.uart.port().sent, (0..17).collect::<Vec<u8>>());
    }

    #[test]
    fn kernel_console_polling_never_waits_when_immediate() {
        let mut r = Rig::new(Pacing::Immediate);
        r.write(UFCON, 3);
        for b in *b"panic: not really\n" {
            assert_ne!(r.read(UTRSTAT) & TX_IDLE, 0);
            r.write(UTXH, b.into());
        }
        assert_eq!(r.uart.port().sent, b"panic: not really\n");
        assert_eq!(r.uart.deadline(), None);
    }

    #[test]
    fn a_break_is_a_zero_byte_with_an_error() {
        let mut r = Rig::new(Pacing::Baud);
        r.write(UCON, 0x405 | 1 << 14);
        r.uart.port().input.push_back(Line::Break);
        r.run(CHAR);
        assert!(r.irq());
        assert_eq!(r.read(UERSTAT), ERR_BREAK);
        assert_eq!(r.read(UFSTAT), 1);
        assert_eq!(r.read(URXH), 0);
    }

    #[test]
    fn dma_requests_follow_the_fifo_levels() {
        let mut r = Rig::new(Pacing::Baud);
        assert_eq!(r.uart.dma_request(), DmaRequest { rx: false, tx: false });
        r.write(UCON, 0x40f);
        r.feed(*b"wxyz");
        r.run(CHAR * 2);
        assert_eq!(r.uart.dma_request(), DmaRequest { rx: false, tx: true });
        r.run(CHAR);
        for i in 0..14 { r.write(UTXH, i) }
        assert_eq!(r.uart.dma_request(), DmaRequest { rx: true, tx: false });
        r.read(URXH);
        r.run(CHAR);
        assert_eq!(r.uart.dma_request(), DmaRequest { rx: false, tx: true });
    }

    #[test]
    fn fifo_resets_drop_data_and_unknown_registers_are_kept_and_noted() {
        let mut r = Rig::new(Pacing::Baud);
        r.feed(*b"ab");
        r.run(CHAR * 3);
        r.write(UFCON, 0xc7);
        assert_eq!((r.read(UFCON), r.read(UFSTAT)), (0xc1, 0));
        r.write(0x100, 0x1234_5678);
        r.write(0x34, 7);
        assert_eq!((r.read(0x100), r.read(0x34)), (0x1234_5678, 7));
        let ctx = Ctx { ram: &r.ram, irq: &r.irq, now: r.now };
        assert_eq!(r.uart.read(&ctx, 0xffff_ffff, Size::Byte), 0);
        assert_eq!(r.uart.unmodelled().collect::<Vec<_>>(), [0x100, 0xffc]);
        assert_eq!(r.ram.read_u32(DRAM_BASE), Some(0));
    }
}
