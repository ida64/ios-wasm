//! HDQ battery gas gauge ("gas-gauge,bq27540") on UART5.
//!
//! HDQ is one open-drain wire, so the host receives everything it sends. AppleHDQGasGauge runs it
//! from a UART at 57600 baud 8N2 with one character per bit, least significant bit first: the low
//! pulse of 0xfe is a one, that of 0xc0 a zero. A transaction is a break, a command byte whose top
//! bit means write, then eight data bits from the host or from the gauge.
//!
//! The battery is virtual: 1440 mAh, full, idle and at 25 degrees Celsius.
use super::uart::{Line, SerialPort};
use std::collections::VecDeque;

const ONE: u8 = 0xfe;
const ZERO: u8 = 0xc0;
/// A transaction puts at most a break and 16 characters on the wire.
const QUEUE: usize = 32;

const CAPACITY_MAH: u16 = 1440;
/// 0.1 K.
const TEMPERATURE: u16 = 2982;
/// Not 3600: the battery daemon takes 3600 mV at no current for a gauge that has reset.
const VOLTAGE_MV: u16 = 4250;
const CYCLES: u16 = 1;
/// Battery detected (3), open-circuit voltage taken (7), fully charged (9). Bits 1 and 2 would be
/// the low-charge alarms.
const FLAGS: u16 = 1 << 3 | 1 << 7 | 1 << 9;
/// Minutes. All ones would mean "not discharging", but the driver re-reads that value ten times.
const TIME_TO_EMPTY: u16 = 6000;
/// Unity resistance scale.
const RES_SCALE: u16 = 1000;
/// What the current log returns when it holds no more entries.
const LOG_END: u16 = 0x7fff;

const DEVICE_TYPE: u16 = 0x0540;
/// The daemon picks its register set by version. This one needs no lifetime or resistance blocks.
const FIRMWARE: u16 = 0x0300;
const CHEMISTRY: u16 = 0x0128;

/// Control status: impedance tracking on and voltages good (0, 1), sealed (13, 14).
const STATUS: u16 = 1 << 0 | 1 << 1 | 1 << 13 | 1 << 14;
const STATUS_INTERRUPTS: u16 = 1 << 8;
const STATUS_LOG: u16 = 1 << 9;

const BLOCK_CLASS: u8 = 0x3e;
const BLOCK_INDEX: u8 = 0x3f;
const BLOCK_DATA: u8 = 0x40;
const BLOCK_DATA_END: u8 = 0x5f;
const BLOCK_SUM: u8 = 0x60;
const BLOCK_CONTROL: u8 = 0x61;
const BLOCKS: usize = 9;
/// `battery-id-block` in the device tree; the serial number is its first 18 characters.
const ID_BLOCK: usize = 2;
const SERIAL: &[u8; 18] = b"VIRTUALBATTERY0001";

#[derive(Clone, Copy)]
enum Phase {
    /// Nothing is understood until the next break.
    Idle,
    Break,
    Command { bits: u8, count: u8 },
    Data { command: u8, bits: u8, count: u8 },
}

pub struct HdqGauge {
    phase: Phase,
    wire: VecDeque<Line>,
    status: u16,
    subcommand: u16,
    result: u16,
    /// Data-memory window: class, index and mode as written, and the 32 bytes they select.
    class: u8,
    index: u8,
    control: u8,
    window: [u8; 32],
    /// Manufacturer information blocks, the only data memory a sealed gauge opens.
    blocks: [[u8; 32]; BLOCKS],
    unmodelled: u128,
}

impl Default for HdqGauge {
    fn default() -> Self { Self::new() }
}

impl HdqGauge {
    pub fn new() -> Self {
        let mut blocks = [[0; 32]; BLOCKS];
        blocks[ID_BLOCK][..SERIAL.len()].copy_from_slice(SERIAL);
        Self {
            phase: Phase::Idle, wire: VecDeque::with_capacity(QUEUE),
            status: STATUS, subcommand: 0, result: STATUS,
            class: 0, index: 0, control: 0, window: [0; 32], blocks, unmodelled: 0,
        }
    }
    /// Commands the guest used that have no behaviour here. They read as zero.
    pub fn unmodelled(&self) -> impl Iterator<Item = u8> + '_ {
        (0..128u8).filter(|c| self.unmodelled >> c & 1 != 0)
    }

    fn put(&mut self, line: Line) {
        if self.wire.len() < QUEUE { self.wire.push_back(line) }
    }

    fn read(&mut self, command: u8) -> u8 {
        let word = match command & 0x7e {
            0x00 => self.result,
            0x04 => LOG_END,
            0x06 => TEMPERATURE,
            0x08 => VOLTAGE_MV,
            0x0a => FLAGS,
            // Nominal, full available, remaining, full charge, best possible, filtered remaining, design.
            0x0c | 0x0e | 0x10 | 0x12 | 0x22 | 0x32 | 0x3c | 0x72 => CAPACITY_MAH,
            0x16 => TIME_TO_EMPTY,
            // Average current, time to full, depth of discharge (now, at the last rest), charge passed.
            0x14 | 0x18 | 0x1c | 0x34 | 0x36 => 0,
            0x2a => CYCLES,
            0x2c => 100,
            0x38 => CAPACITY_MAH,
            0x6a => RES_SCALE,
            // Impedance tracking state.
            0x6e => 0,
            0x3e => u16::from_le_bytes([self.class, self.index]),
            0x40..=0x5e => {
                let i = usize::from(command & 0x7e) - usize::from(BLOCK_DATA);
                u16::from_le_bytes([self.window[i], self.window[i + 1]])
            }
            0x60 => u16::from_le_bytes([self.checksum(), self.control]),
            _ => { self.unmodelled |= 1 << (command & 0x7f); 0 }
        };
        word.to_le_bytes()[usize::from(command & 1)]
    }

    fn write(&mut self, command: u8, value: u8) {
        match command {
            0x00 => self.subcommand = self.subcommand & 0xff00 | u16::from(value),
            0x01 => {
                self.subcommand = self.subcommand & 0xff | u16::from(value) << 8;
                self.execute();
            }
            BLOCK_CLASS => self.class = value,
            BLOCK_INDEX => {
                self.index = value;
                self.window = self.selected().map_or([0; 32], |i| self.blocks[i]);
            }
            BLOCK_DATA..=BLOCK_DATA_END => self.window[usize::from(command - BLOCK_DATA)] = value,
            // The matching checksum commits the window.
            BLOCK_SUM => if value == self.checksum() {
                if let Some(i) = self.selected() { self.blocks[i] = self.window }
            },
            BLOCK_CONTROL => self.control = value,
            _ => self.unmodelled |= 1 << (command & 0x7f),
        }
    }

    fn selected(&self) -> Option<usize> {
        let i = usize::from(self.index);
        (self.control == 1 && i < BLOCKS).then_some(i)
    }
    fn checksum(&self) -> u8 { !self.window.iter().fold(0u8, |sum, b| sum.wrapping_add(*b)) }

    fn execute(&mut self) {
        match self.subcommand {
            0x0000 => {}
            0x0001 => { self.result = DEVICE_TYPE; return }
            0x0002 => { self.result = FIRMWARE; return }
            0x0008 => { self.result = CHEMISTRY; return }
            0x0015 => self.status |= STATUS_INTERRUPTS,
            0x0016 => self.status &= !STATUS_INTERRUPTS,
            0x0018 => self.status |= STATUS_LOG,
            0x0019 => self.status &= !STATUS_LOG,
            0x0041 => self.status = STATUS,
            _ => { self.unmodelled |= 1; self.result = 0; return }
        }
        self.result = self.status;
    }
}

/// Reads one bit from the length of a character's low pulse. A character with a second pulse, or
/// a pulse between or beyond the HDQ limits, is not a bit.
fn decode(byte: u8) -> Option<bool> {
    let zeros = byte.trailing_zeros();
    if byte.leading_ones() + zeros != 8 { return None }
    match zeros { 0 | 1 => Some(true), 4..=7 => Some(false), _ => None }
}

impl SerialPort for HdqGauge {
    fn send(&mut self, byte: u8) {
        self.put(Line::Byte(byte));
        let (bits, count) = match self.phase {
            Phase::Idle | Phase::Break => return,
            Phase::Command { bits, count } | Phase::Data { bits, count, .. } => (bits, count),
        };
        let Some(one) = decode(byte) else { self.phase = Phase::Idle; return };
        let bits = bits | u8::from(one) << count;
        let count = count + 1;
        self.phase = match self.phase {
            Phase::Command { .. } if count < 8 => Phase::Command { bits, count },
            Phase::Command { .. } if bits & 0x80 != 0 => Phase::Data { command: bits & 0x7f, bits: 0, count: 0 },
            Phase::Command { .. } => {
                let value = self.read(bits);
                for i in 0..8 { self.put(Line::Byte(if value >> i & 1 != 0 { ONE } else { ZERO })) }
                Phase::Idle
            }
            Phase::Data { command, .. } if count < 8 => Phase::Data { command, bits, count },
            Phase::Data { command, .. } => { self.write(command, bits); Phase::Idle }
            idle => idle,
        };
    }
    fn set_break(&mut self, active: bool) {
        if active {
            // A new break abandons whatever was on the wire.
            self.wire.clear();
            self.phase = Phase::Break;
        } else if let Phase::Break = self.phase {
            self.put(Line::Break);
            self.phase = Phase::Command { bits: 0, count: 0 };
        }
    }
    fn ready(&self) -> bool { !self.wire.is_empty() }
    fn receive(&mut self) -> Option<Line> { self.wire.pop_front() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{Ctx, Device, IrqLines, Ram, Size};
    use crate::dev::uart::{IRQ, Pacing, Uart};

    fn encode(bits: u32, count: u32) -> Vec<u8> {
        (0..count).map(|i| if bits >> i & 1 != 0 { ONE } else { ZERO }).collect()
    }
    fn start(g: &mut HdqGauge) {
        g.set_break(true);
        g.set_break(false);
        assert_eq!(g.receive(), Some(Line::Break));
    }
    fn exchange(g: &mut HdqGauge, chars: &[u8]) -> Vec<u8> {
        for c in chars { g.send(*c) }
        std::iter::from_fn(|| g.receive()).map(|l| match l { Line::Byte(b) => b, Line::Break => panic!("break") }).collect()
    }
    fn read8(g: &mut HdqGauge, command: u8) -> u8 {
        start(g);
        let sent = encode(command.into(), 8);
        let got = exchange(g, &sent);
        assert_eq!(got[..8], sent, "echo");
        assert_eq!(got.len(), 16);
        // The driver's own threshold.
        got[8..].iter().enumerate().fold(0, |v, (i, c)| v | u8::from(*c > 0xf8) << i)
    }
    fn write8(g: &mut HdqGauge, command: u8, value: u8) {
        start(g);
        let sent = encode(u32::from(command | 0x80) | u32::from(value) << 8, 16);
        assert_eq!(exchange(g, &sent), sent, "a write is only echoed");
    }
    fn read16(g: &mut HdqGauge, command: u8) -> u16 {
        u16::from_le_bytes([read8(g, command), read8(g, command + 1)])
    }
    fn control(g: &mut HdqGauge, subcommand: u16) -> u16 {
        write8(g, 0, subcommand as u8);
        write8(g, 1, (subcommand >> 8) as u8);
        read16(g, 0)
    }

    #[test]
    fn the_battery_is_full_and_healthy() {
        let g = &mut HdqGauge::new();
        assert_eq!(read16(g, 0x06), 2982);
        assert_eq!(read16(g, 0x08), 4250);
        assert_eq!([0x10, 0x32, 0x12, 0x3c].map(|c| read16(g, c)), [1440; 4]);
        assert_eq!(read16(g, 0x2c), 100);
        assert_eq!(read16(g, 0x14), 0);
        assert_eq!(read16(g, 0x0a) & 0b110, 0, "no low-charge alarm");
        // Each all-ones word costs the driver ten retries.
        for c in [0x04, 0x06, 0x08, 0x0a, 0x0c, 0x0e, 0x10, 0x12, 0x14, 0x16, 0x18, 0x1c, 0x22, 0x2a, 0x2c, 0x32, 0x6e] {
            assert_ne!(read16(g, c), 0xffff, "{c:#x}");
        }
        assert_eq!(g.unmodelled().count(), 0);
    }

    #[test]
    fn control_subcommands_change_and_report_state() {
        let g = &mut HdqGauge::new();
        assert_eq!(control(g, 1), 0x540);
        assert_eq!(control(g, 2), FIRMWARE);
        assert_eq!(control(g, 0) & STATUS_LOG, 0);
        assert_ne!(control(g, 0x18) & STATUS_LOG, 0);
        assert_eq!(read16(g, 4), LOG_END);
        assert_eq!(control(g, 0x19) & STATUS_LOG, 0);
        assert_ne!(control(g, 0x15) & STATUS_INTERRUPTS, 0);
        assert_eq!(control(g, 0x41), STATUS);
        assert_eq!(control(g, 0xdead), 0);
        assert_eq!(control(g, 0), STATUS);
    }

    fn block(g: &mut HdqGauge, index: u8) -> [u8; 32] {
        write8(g, BLOCK_CONTROL, 1);
        write8(g, BLOCK_INDEX, index);
        let data = std::array::from_fn(|i| read8(g, BLOCK_DATA + i as u8));
        let sum = data.iter().fold(read8(g, BLOCK_SUM), |s, b| s.wrapping_add(*b));
        assert_eq!(sum, 0xff, "the driver's checksum test");
        data
    }

    #[test]
    fn data_blocks_commit_only_with_the_right_checksum() {
        let g = &mut HdqGauge::new();
        assert_eq!(block(g, 2)[..18], *SERIAL);
        for (sum_error, want) in [(1, 0), (0, 0x5a)] {
            block(g, 1);
            for i in 0..32 { write8(g, BLOCK_DATA + i, 0x5a) }
            write8(g, BLOCK_SUM, !0x5au8.wrapping_mul(32) ^ sum_error);
            assert_eq!(block(g, 2)[..18], *SERIAL);
            assert_eq!(block(g, 1), [want; 32]);
        }
        assert_eq!(block(g, 0xff), [0; 32], "an index past the end selects nothing");
        write8(g, BLOCK_SUM, 0xff);
        assert_eq!(block(g, 2)[..18], *SERIAL);
    }

    #[test]
    fn malformed_input_is_echoed_and_ignored_until_the_next_break() {
        let g = &mut HdqGauge::new();
        let command = encode(0x08, 8);
        assert_eq!(exchange(g, &command), command, "no break yet");
        for bad in [0x00, 0x55, 0xfc, 0xf8, 0x7f, 0xdf] {
            start(g);
            let mut sent = encode(0x08, 3);
            sent.push(bad);
            sent.extend(encode(0x08, 8));
            assert_eq!(exchange(g, &sent), sent, "{bad:#x}");
        }
        // A write cut short by a break changes nothing.
        write8(g, BLOCK_CLASS, 0x11);
        start(g);
        exchange(g, &encode(0x22be, 15));
        assert_eq!(read8(g, BLOCK_CLASS), 0x11);
        // Bytes after a complete transaction are not a second one.
        start(g);
        let twice = [encode(0x08, 8), encode(0x08, 8)].concat();
        assert_eq!(exchange(g, &twice).len(), 24);
        // A flood without any reader stays bounded.
        for _ in 0..1000 { g.send(0) }
        assert!(std::iter::from_fn(|| g.receive()).count() <= QUEUE);
        assert_eq!(read16(g, 0x08), VOLTAGE_MV);
    }

    /// The driver's register sequence, with received data collected only by interrupt.
    #[test]
    fn reads_and_writes_work_through_the_uart() {
        for pacing in [Pacing::Baud, Pacing::Immediate] {
            let (ram, irq) = (Ram::new(4), IrqLines::default());
            let mut now = 0u64;
            let mut uart = Uart::new(IRQ[4], pacing, HdqGauge::new());
            macro_rules! wr { ($o:expr, $v:expr) => { uart.write(&Ctx { ram: &ram, irq: &irq, now }, $o, Size::Word, $v) } }
            macro_rules! rd { ($o:expr) => { uart.read(&Ctx { ram: &ram, irq: &irq, now }, $o, Size::Word) } }
            // 57600 8N2, FIFO on, receive and error interrupts on.
            wr!(0x00, 7);
            wr!(0x28, 25);
            wr!(0x08, 0x1c1);
            const UCON: u32 = 0x405 | 0x880 | 1 << 12 | 1 << 14;
            wr!(0x04, UCON);
            macro_rules! collect { ($count:expr) => {{
                let (mut got, mut errors) = (Vec::new(), 0);
                let limit = now + 2_400_000;
                while got.len() < $count {
                    now = uart.deadline().expect("the UART went quiet").max(now);
                    assert!(now < limit, "the driver gives up after 100 ms");
                    uart.tick(&Ctx { ram: &ram, irq: &irq, now });
                    if irq.word(0) >> IRQ[4] & 1 == 0 { continue }
                    let status = rd!(0x10);
                    wr!(0x10, status & 0x178);
                    if status & 1 << 6 != 0 { errors |= rd!(0x14) }
                    let level = rd!(0x18);
                    for _ in 0..(level & 0xf | level >> 4 & 0x10) { got.push(rd!(0x24) as u8) }
                }
                (got, errors)
            }} }
            macro_rules! transact { ($chars:expr, $reply:expr) => {{
                wr!(0x08, 0x1c7);
                wr!(0x04, UCON | 1 << 4);
                now += 200 * 24;
                wr!(0x04, UCON);
                now += 40 * 24;
                assert_eq!(collect!(1), (vec![0], 1 << 3));
                for c in &$chars { wr!(0x20, u32::from(*c)) }
                let (got, errors) = collect!($chars.len() + $reply);
                assert_eq!((&got[..$chars.len()], errors), (&$chars[..], 0));
                got[$chars.len()..].iter().enumerate().fold(0u8, |v, (i, c)| v | u8::from(*c > 0xf8) << i)
            }} }
            transact!(encode(0x33be, 16), 0);
            assert_eq!(transact!(encode(0x3e, 8), 8), 0x33);
            assert_eq!(transact!(encode(0x2c, 8), 8), 100);
        }
    }
}
