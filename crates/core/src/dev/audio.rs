//! Audio: three I2S ports, two multi-channel ports (MCA), the I2S switch, the audio clock dividers,
//! the audio engine's processor (AE2) and the CS42L65 codec's control port.
//!
//! Evidence is the 14G61 kernel: AppleSamsungI2S 0x811a4000, AppleAE2Audio 0x810bd000 (MCA and
//! switch), AppleA5AE2 0x805ed000, EmbeddedIOP 0x81133000, AppleCS42L65Audio 0x8103e000 with its
//! bases 0x80a32000 and 0x80a59000, AppleS5L8950X 0x8114b000. Register names are this file's own.
//!
//! I2S (`i2s-version` 3; 0x811a4b60 stop, 0x811a4f4c configure, 0x811a5590 start):
//!   +0x00 control: bit 0 clocks on, bit 1 reads as one once they are off (the driver waits for it)
//!   +0x04 format: bits 3-4 bit clocks per frame (0: 32, 1: 48 or 64, 3: see +0x40), bits 5-6
//!         transmit sample size (16, 20, 24), bit 7 or bits 8-10 bit clock divider (1, or 2n + 2),
//!         bit 20 clocks come from outside
//!   +0x08 transmit enable  +0x10 transmit data  +0x30 receive format, bits 2-3 sample size
//!   +0x34 receive enable   +0x38 receive data   +0x3c written 1 before every start
//!   +0x40 bit clocks per frame
//! MCA (0x810bfbfc configure, 0x810c07c0 start, 0x810c0aa4 stop, 0x810c1454 interrupt):
//!   +0x00 version, 0 here  +0x04 FIFO depths, 0x80 expected (0x810bf29c)
//!   +0x08 32 minus the sample size, transmit in 7:0, receive in 15:8
//!   +0x0c format: bit 0 master, bit 1 run, bits 8-10 divider 2n + 2, bits 12-16 slots - 1, bits
//!         20-22 slot size (1: 16, 2: 20, 3: 24, 0 and 4: 32)
//!   +0x10 interrupt enable  +0x14 padding bits per frame  +0x18, +0x2c transmit, receive (bit 0 on)
//!   +0x24, +0x38 mask of used slots  +0x28, +0x3c transmit, receive data
//!   +0x40 errors, cleared by writing one: 12 transmit underflow, 13 transmit overflow, 28 receive
//!         underflow, 29 receive overflow, 31 framing
//!   +0x44 resets (0x301), reads as zero when done
//! Switch (0x810be4a0, 0x810be550): +0x00..+0x54 routes, +0xffc version.
//! Audio dividers inside PMGR (0x8114e15c): at +0x2b0 + 0x10 n control, twice the output frequency,
//!   and that minus the reference; control bits 9 and 30 are busy flags.
//!
//! Data does not follow the switch: port 0 goes to the listener's codec stream and MCA 0 to its
//! speaker stream, whatever is routed. All other ports run at their rate and drop what they get.
use super::cdma::DmaPort;
use super::pmgr::{Registers, lane};
use super::{Pins, SpiSlave};
use crate::bus::{Ctx, Device, Size};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::{Acquire, Relaxed, Release}, fence};

const TICKS_PER_SECOND: u64 = 24_000_000;

// ---- Playback rings ----

/// What a listener can hear: the codec's outputs (headphones, receiver) and the speaker amplifier.
pub const STREAMS: usize = 2;
pub const CODEC_STREAM: usize = 0;
pub const SPEAKER_STREAM: usize = 1;

/// Frames in a ring; a power of two.
pub const RING_FRAMES: usize = 1 << 14;
/// Words before the frames of a ring. web/audio.js has the same layout.
pub const RING_HEADER: usize = 16;
pub const RING_WORDS: usize = RING_HEADER + RING_FRAMES;
/// Frames ever written and read; both wrap.
const HEAD: usize = 0;
const TAIL: usize = 1;
/// Frames per second, valid once `HEAD` has moved.
const RATE: usize = 2;
const RUNNING: usize = 3;
/// Times the guest itself had no data in time.
const GAPS: usize = 4;
/// Written by the listener: frames it was too late for, and times it found too few.
const LOST: usize = 5;
const STARVED: usize = 6;
/// Distance to the writer at which a reader could see frames change under it.
const RING_MARGIN: u32 = 2048;
/// Where a late reader continues, in frames behind the writer.
const RING_RESUME: u32 = 2048;

/// Samples on their way to a listener, one ring per stream. Single producer, single consumer. The
/// producer never waits: without a listener it keeps overwriting the oldest frames.
pub struct Output(Box<[AtomicU32]>);

impl Default for Output { fn default() -> Self { Self::new() } }

impl Output {
    pub fn new() -> Self { Self((0..STREAMS * RING_WORDS).map(|_| AtomicU32::new(0)).collect()) }
    /// `STREAMS` rings of `RING_WORDS` words each, for a listener in shared memory.
    pub fn address(&self) -> *const u32 { self.0.as_ptr().cast() }

    fn ring(&self, stream: usize) -> &[AtomicU32] { &self.0[stream * RING_WORDS..][..RING_WORDS] }
    pub fn rate(&self, stream: usize) -> u32 { self.ring(stream)[RATE].load(Relaxed) }
    pub fn running(&self, stream: usize) -> bool { self.ring(stream)[RUNNING].load(Relaxed) != 0 }
    /// Times the guest ran out of data, frames lost to a late listener, times the listener starved.
    pub fn faults(&self, stream: usize) -> [u32; 3] { [GAPS, LOST, STARVED].map(|i| self.ring(stream)[i].load(Relaxed)) }

    /// The consumer's side, for one listener per stream: moves the oldest frames, left then right,
    /// to the front of `out`, fills the rest with silence and returns how many frames were real.
    pub fn read(&self, stream: usize, out: &mut [[i16; 2]]) -> usize {
        let ring = self.ring(stream);
        let head = ring[HEAD].load(Acquire);
        let mut tail = ring[TAIL].load(Relaxed);
        if head.wrapping_sub(tail) > RING_FRAMES as u32 - RING_MARGIN {
            let resume = head.wrapping_sub(RING_RESUME);
            ring[LOST].fetch_add(resume.wrapping_sub(tail), Relaxed);
            tail = resume;
        }
        let n = (head.wrapping_sub(tail) as usize).min(out.len());
        for (i, frame) in out.iter_mut().enumerate() {
            let at = tail.wrapping_add(i as u32) as usize % RING_FRAMES;
            let word = if i < n { ring[RING_HEADER + at].load(Relaxed) } else { 0 };
            *frame = [word as i16, (word >> 16) as i16];
        }
        if n < out.len() { ring[STARVED].fetch_add(1, Relaxed); }
        ring[TAIL].store(tail.wrapping_add(n as u32), Release);
        n
    }

    fn set_state(&self, stream: usize, rate: Option<u32>) {
        let ring = self.ring(stream);
        if let Some(rate) = rate { ring[RATE].store(rate, Relaxed) }
        ring[RUNNING].store(rate.is_some().into(), Release);
    }
}

/// Appends frames to a ring and publishes them when dropped.
struct Writer<'a> { ring: &'a [AtomicU32], head: u32 }
impl<'a> Writer<'a> {
    fn new(ring: &'a [AtomicU32]) -> Self { Self { ring, head: ring[HEAD].load(Relaxed) } }
    fn push(&mut self, [left, right]: [i16; 2]) {
        let word = u32::from(left as u16) | u32::from(right as u16) << 16;
        self.ring[RING_HEADER + self.head as usize % RING_FRAMES].store(word, Relaxed);
        self.head = self.head.wrapping_add(1);
    }
}
impl Drop for Writer<'_> {
    fn drop(&mut self) { self.ring[HEAD].store(self.head, Release) }
}

// ---- Pacing ----

/// Samples a FIFO holds. The MCA driver expects this depth; for the I2S ports it is assumed.
const FIFO_SAMPLES: u64 = 0x80;
/// Longest delay of the emulator that a transfer catches up with; anything longer is a pause.
const MAX_LATE: u64 = TICKS_PER_SECOND / 10;
/// How often DMA asks a port that is switched off.
const IDLE_POLL: u64 = TICKS_PER_SECOND / 1000;
const MAX_FRAME: usize = 32 * 4;

/// Layout of the samples in the DMA buffer and frames per second as a fraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Format { channels: u32, bits: u32, rate: (u64, u64) }
impl Format {
    fn width(&self) -> u32 { if self.bits <= 16 { 2 } else { 4 } }
    fn frame(&self) -> u32 { self.width() * self.channels }
    fn hertz(&self) -> u32 { ((self.rate.0 + self.rate.1 / 2) / self.rate.1) as u32 }
}

/// One direction of a port: a FIFO whose far end moves with guest time.
///
/// Time that passes while DMA waits for this FIFO is the emulator's delay, not the guest's: such a
/// transfer catches up, so that it completes when the samples were due. Only when DMA had nothing
/// to do does the FIFO really run over or empty.
struct Direction {
    format: Option<Format>,
    epoch: u64,
    /// Bytes moved since `epoch`.
    moved: u64,
    /// DMA was told to come back later and has not been here since.
    waiting: bool,
    /// When it was here last. One visit may take several transfers to catch up.
    visited: u64,
    partial: [u8; MAX_FRAME],
    partial_len: usize,
}

impl Direction {
    fn new() -> Self { Self { format: None, epoch: 0, moved: 0, waiting: false, visited: 0, partial: [0; MAX_FRAME], partial_len: 0 } }
    fn start(&mut self, now: u64, format: Format) {
        (self.format, self.epoch, self.moved, self.partial_len) = (Some(format), now, 0, 0);
    }
    fn stop(&mut self) { self.format = None }

    fn depth(format: &Format) -> u64 { (FIFO_SAMPLES / u64::from(format.channels)).max(2) }
    /// Frames due at `now`.
    fn due(&self, format: &Format, now: u64) -> u64 {
        let (n, d) = format.rate;
        let ticks = u128::from(now.saturating_sub(self.epoch));
        (ticks * u128::from(n) / (u128::from(d) * u128::from(TICKS_PER_SECOND))) as u64
    }
    /// First tick at which `frames` are due.
    fn time_of(&self, format: &Format, frames: u64) -> u64 {
        let (n, d) = format.rate;
        let ticks = (u128::from(frames) * u128::from(d) * u128::from(TICKS_PER_SECOND)).div_ceil(u128::from(n));
        self.epoch.saturating_add(ticks as u64)
    }

    /// Bytes that may move now, and whether the FIFO ran over or empty before.
    fn level(&mut self, now: u64, transmit: bool) -> (usize, bool) {
        let Some(format) = self.format else { return (0, false) };
        let (frame, depth) = (u64::from(format.frame()), Self::depth(&format));
        let (mut due, moved) = (self.due(&format, now), self.moved / frame);
        let limit = if transmit { moved } else { moved + depth };
        let mut failed = false;
        if due > limit && !((self.waiting || self.visited == now) && now - self.time_of(&format, limit).min(now) <= MAX_LATE) {
            // Before the first transfer the FIFO is merely not in use yet.
            failed = self.moved != 0;
            (self.epoch, self.moved, self.partial_len, due) = (now, 0, 0, 0);
        }
        let ready = if transmit { due + depth } else { due };
        ((ready * frame).saturating_sub(self.moved) as usize, failed)
    }
    /// When DMA should come back: at the next multiple of half a FIFO, so that buffers of whole
    /// halves complete without jitter.
    fn retry(&mut self, now: u64, transmit: bool) -> u64 {
        self.waiting = true;
        let Some(format) = self.format else { return now + IDLE_POLL };
        let depth = Self::depth(&format);
        let half = depth / 2;
        let next = (self.moved / u64::from(format.frame()) / half + 1) * half;
        (now + 1).max(self.time_of(&format, if transmit { next.saturating_sub(depth) } else { next }))
    }
    fn take(&mut self, now: u64, bytes: usize) {
        self.moved += bytes as u64;
        (self.waiting, self.visited) = (false, now);
    }

    /// Splits DMA data into frames, across transfers, and hands on the first two channels.
    fn frames(&mut self, format: Format, mut data: &[u8], mut push: impl FnMut([i16; 2])) {
        let size = (format.frame() as usize).min(MAX_FRAME);
        let decode = |frame: &[u8]| {
            let sample = |channel: usize| match format.width() {
                2 => i16::from_le_bytes([frame[2 * channel], frame[2 * channel + 1]]),
                _ => {
                    let at = &frame[4 * channel..];
                    let word = u32::from_le_bytes([at[0], at[1], at[2], at[3]]);
                    ((word << (32 - format.bits.clamp(1, 32))) >> 16) as i16
                }
            };
            let left = sample(0);
            [left, if format.channels > 1 { sample(1) } else { left }]
        };
        if self.partial_len != 0 {
            let n = (size - self.partial_len.min(size)).min(data.len());
            self.partial[self.partial_len..self.partial_len + n].copy_from_slice(&data[..n]);
            self.partial_len += n;
            data = &data[n..];
            if self.partial_len < size { return }
            push(decode(&self.partial[..size]));
            self.partial_len = 0;
        }
        let whole = data.chunks_exact(size);
        let rest = whole.remainder();
        whole.for_each(|frame| push(decode(frame)));
        self.partial[..rest.len()].copy_from_slice(rest);
        self.partial_len = rest.len();
    }
}

// ---- Register blocks ----

const I2S: usize = 3;
const PORTS: usize = I2S + 2;
/// Address, transmit and receive data offsets, interrupt and divider of each port. The I2S driver of
/// this version never enables its interrupts (0x63 to 0x65).
struct Wiring { base: u32, tx: u32, rx: u32, irq: Option<usize>, divider: u32 }
const WIRING: [Wiring; PORTS] = [
    Wiring { base: 0x3419_0000, tx: 0x10, rx: 0x38, irq: None, divider: 0 },
    Wiring { base: 0x3419_1000, tx: 0x10, rx: 0x38, irq: None, divider: 1 },
    Wiring { base: 0x3419_2000, tx: 0x10, rx: 0x38, irq: None, divider: 2 },
    Wiring { base: 0x3419_6000, tx: 0x28, rx: 0x3c, irq: Some(0xa8), divider: 6 },
    Wiring { base: 0x3419_7000, tx: 0x28, rx: 0x3c, irq: Some(0x66), divider: 3 },
];
/// Which port feeds which stream.
const HEARD: [Option<usize>; PORTS] = [Some(CODEC_STREAM), None, None, Some(SPEAKER_STREAM), None];

const SWITCH: u32 = 0x5000;
const SWITCH_ROUTES: u32 = 0x54;
const SWITCH_VERSION: u32 = 0xffc;
/// 2.0 is the lowest version for which the driver accepts every route of the device tree.
const SWITCH_VERSION_2: u32 = 0x2_0000;
const DIVIDERS: u32 = 0x6000;
const DIVIDER_BUSY: u32 = 1 << 30 | 1 << 9;
/// Set while a divider's counts are in use; the driver leaves 0x80010000 behind when it stops one.
const DIVIDER_ON: u32 = 1 << 28;

const I2S_CONTROL: u32 = 0x00;
const I2S_FORMAT: u32 = 0x04;
const I2S_TX: u32 = 0x08;
const I2S_RX_FORMAT: u32 = 0x30;
const I2S_RX: u32 = 0x34;
const I2S_PREPARE: u32 = 0x3c;
const I2S_FRAME: u32 = 0x40;
const I2S_ON: u32 = 1;
const I2S_STOPPED: u32 = 1 << 1;
const I2S_SLAVE: u32 = 1 << 20;

const MCA_FIFO: u32 = 0x04;
const MCA_SHIFT: u32 = 0x08;
const MCA_FORMAT: u32 = 0x0c;
const MCA_ENABLE: u32 = 0x10;
const MCA_PADDING: u32 = 0x14;
const MCA_TX: u32 = 0x18;
const MCA_TX_SLOTS: u32 = 0x24;
const MCA_RX: u32 = 0x2c;
const MCA_RX_SLOTS: u32 = 0x38;
const MCA_STATUS: u32 = 0x40;
const MCA_RESET: u32 = 0x44;
const MCA_MASTER: u32 = 1;
const MCA_RUN: u32 = 1 << 1;
const MCA_TX_UNDERFLOW: u32 = 1 << 12;
const MCA_RX_OVERFLOW: u32 = 1 << 29;

/// Rates of the codec's register 0x12, bits 0 to 3 (0x81040e40).
const CODEC_RATES: [u32; 10] = [0, 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000];
const DEFAULT_RATE: u32 = 44100;

struct Port { tx: Direction, rx: Direction }

/// The ports, the switch and the dividers. Map it at `WINDOWS`, after PMGR, and attach it to CDMA at
/// every address of `fifos`. It needs no `tick`: DMA asks it when to come back.
pub struct Audio {
    regs: Registers,
    ports: [Port; PORTS],
    output: Arc<Output>,
    codec_rate: Arc<AtomicU32>,
}

/// Physical address, length and device offset, as `Machine` takes them.
pub const WINDOWS: [(u32, u32, u32); 4] = [
    (0x3419_0000, 0x3000, 0x0000), (0x3419_6000, 0x2000, 0x3000), (0x3fa0_1000, 0x1000, SWITCH),
    (0x3f10_02b0, 0x70, DIVIDERS),
];
/// The FIFO addresses in the `dma-channels` properties.
pub fn fifos() -> impl Iterator<Item = u32> { WIRING.iter().flat_map(|w| [w.base + w.tx, w.base + w.rx]) }

impl Audio {
    /// The codec has to exist first: it is the clock master of the speaker's port.
    pub fn new(codec: &Codec) -> Self {
        Self {
            regs: Registers::new(DIVIDERS + 0x70),
            ports: std::array::from_fn(|_| Port { tx: Direction::new(), rx: Direction::new() }),
            output: Arc::new(Output::new()),
            codec_rate: codec.rate.clone(),
        }
    }
    pub fn output(&self) -> Arc<Output> { self.output.clone() }
    /// Device offsets the guest used that are only stored, each once.
    pub fn unmodelled(&self) -> impl Iterator<Item = u32> + '_ { self.regs.unmodelled() }

    fn port_reg(&self, port: usize, offset: u32) -> u32 { self.regs.get(port as u32 * 0x1000 + offset) }

    /// Frames per second of `port` when each frame takes `bits` cycles of its divided clock.
    fn master_rate(&self, port: usize, division: u32, bits: u32) -> Option<(u64, u64)> {
        let at = DIVIDERS + 0x10 * WIRING[port].divider;
        if self.regs.get(at) & DIVIDER_ON == 0 { return None }
        let rate = (u64::from(self.regs.get(at + 4)), 2 * u64::from(division) * u64::from(bits));
        (rate.1 != 0 && (4_000..=200_000).contains(&(rate.0 / rate.1))).then_some(rate)
    }
    fn codec_rate(&self) -> u32 {
        match self.codec_rate.load(Relaxed) { 0 => DEFAULT_RATE, rate => rate }
    }

    fn format(&self, port: usize, transmit: bool) -> Format {
        let reg = |offset| self.port_reg(port, offset);
        let (channels, bits, master);
        if port < I2S {
            let format = reg(I2S_FORMAT);
            let size = if transmit { format >> 5 & 3 } else { reg(I2S_RX_FORMAT) >> 2 & 3 };
            (channels, bits) = (2, 16 + 4 * size);
            master = if format & I2S_SLAVE != 0 { None } else {
                let division = if format & 1 << 7 != 0 { 1 } else { 2 * (format >> 8 & 7) + 2 };
                match format >> 3 & 3 {
                    0 => self.master_rate(port, division, 32),
                    3 => self.master_rate(port, division, reg(I2S_FRAME)),
                    // The register does not tell 48 from 64; the codec's own rate does.
                    _ => {
                        let near = |r: &(u64, u64)| (r.0 / r.1).abs_diff(self.codec_rate().into()) <= 100;
                        let wide = self.master_rate(port, division, 64);
                        self.master_rate(port, division, 48).filter(near).or(wide)
                    }
                }
            };
        } else {
            let (format, shift, mask) = (reg(MCA_FORMAT), reg(MCA_SHIFT) >> if transmit { 0 } else { 8 },
                reg(if transmit { MCA_TX_SLOTS } else { MCA_RX_SLOTS }));
            let slots = (format >> 12 & 0x1f) + 1;
            channels = match mask.count_ones() { 0 => slots, n => n };
            bits = 32 - (shift & 0x1f);
            let slot = match format >> 20 & 7 { 1 => 16, 2 => 20, 3 => 24, _ => 32 };
            let padding = reg(MCA_PADDING);
            let frame = slots * slot + (padding & 0xffff) + (padding >> 16);
            master = if format & MCA_MASTER == 0 { None } else { self.master_rate(port, 2 * (format >> 8 & 7) + 2, frame) };
        }
        Format { channels, bits, rate: master.unwrap_or((self.codec_rate().into(), 1)) }
    }

    /// Starts and stops both directions of a port after a register write.
    fn update(&mut self, now: u64, port: usize) {
        let on = if port < I2S { self.port_reg(port, I2S_CONTROL) & I2S_ON } else { self.port_reg(port, MCA_FORMAT) & MCA_RUN };
        for transmit in [true, false] {
            let enable = match (port < I2S, transmit) {
                (true, true) => self.port_reg(port, I2S_TX) != 0,
                (true, false) => self.port_reg(port, I2S_RX) != 0,
                (false, true) => self.port_reg(port, MCA_TX) & 1 != 0,
                (false, false) => self.port_reg(port, MCA_RX) & 1 != 0,
            };
            let run = on != 0 && enable;
            let direction = if transmit { &self.ports[port].tx } else { &self.ports[port].rx };
            if run == direction.format.is_some() { continue }
            let format = run.then(|| self.format(port, transmit));
            if let Some(stream) = HEARD[port].filter(|_| transmit) { self.output.set_state(stream, format.map(|f| f.hertz())) }
            let direction = if transmit { &mut self.ports[port].tx } else { &mut self.ports[port].rx };
            match format { Some(format) => direction.start(now, format), None => direction.stop() }
        }
    }

    fn update_irq(&self, ctx: &Ctx, port: usize) {
        let Some(irq) = WIRING[port].irq else { return };
        ctx.irq.set(irq, self.port_reg(port, MCA_STATUS) != 0 && self.port_reg(port, MCA_ENABLE) & 1 != 0);
    }
    fn fail(&mut self, ctx: &Ctx, port: usize, transmit: bool) {
        if let Some(stream) = HEARD[port].filter(|_| transmit) { self.output.ring(stream)[GAPS].fetch_add(1, Relaxed); }
        if port < I2S { return }
        let at = port as u32 * 0x1000 + MCA_STATUS;
        self.regs.set(at, self.regs.get(at) | if transmit { MCA_TX_UNDERFLOW } else { MCA_RX_OVERFLOW });
        self.update_irq(ctx, port);
    }

    fn write_port(&mut self, ctx: &Ctx, port: usize, offset: u32, value: u32) {
        let at = port as u32 * 0x1000 + offset;
        let wiring = &WIRING[port];
        let known = if port < I2S {
            matches!(offset, I2S_CONTROL | I2S_FORMAT | I2S_TX | I2S_RX_FORMAT | I2S_RX | I2S_PREPARE | I2S_FRAME)
        } else { offset <= MCA_RESET && offset != wiring.tx };
        // The drivers only feed the FIFOs by DMA.
        if !known { self.regs.note(at) }
        match offset {
            MCA_STATUS if port >= I2S => self.regs.set(at, self.regs.get(at) & !value),
            0 | MCA_FIFO | MCA_RESET if port >= I2S => {}
            _ => self.regs.set(at, value),
        }
        self.update(ctx.now, port);
        if port >= I2S { self.update_irq(ctx, port) }
    }
    fn read_port(&mut self, port: usize, offset: u32) -> u32 {
        let at = port as u32 * 0x1000 + offset;
        let value = self.regs.get(at);
        if offset == WIRING[port].rx { return 0 }
        match offset {
            I2S_CONTROL if port < I2S => value & !I2S_STOPPED | if value & I2S_ON == 0 { I2S_STOPPED } else { 0 },
            MCA_FIFO if port >= I2S => (FIFO_SAMPLES << 16 | FIFO_SAMPLES) as u32,
            0..=MCA_RESET => value,
            _ => { self.regs.note(at); value }
        }
    }

    /// Finds the port and direction of a FIFO address.
    fn fifo(fifo: u32) -> Option<(usize, bool)> {
        WIRING.iter().enumerate().find_map(|(i, w)| match fifo.wrapping_sub(w.base) {
            at if at == w.tx => Some((i, true)),
            at if at == w.rx => Some((i, false)),
            _ => None,
        })
    }
    fn level(&mut self, ctx: &Ctx, fifo: u32, transmit: bool) -> usize {
        let Some((port, _)) = Self::fifo(fifo).filter(|f| f.1 == transmit) else { return 0 };
        let direction = if transmit { &mut self.ports[port].tx } else { &mut self.ports[port].rx };
        let (bytes, failed) = direction.level(ctx.now, transmit);
        if failed { self.fail(ctx, port, transmit) }
        bytes
    }
}

impl Device for Audio {
    fn read(&mut self, _ctx: &Ctx, offset: u32, size: Size) -> u32 {
        let at = offset & !3;
        let word = match at {
            0..SWITCH => self.read_port((at >> 12) as usize, at & 0xfff),
            _ if at == SWITCH + SWITCH_VERSION => SWITCH_VERSION_2,
            SWITCH..DIVIDERS if at - SWITCH >= SWITCH_ROUTES => { self.regs.note(at); self.regs.get(at) }
            _ => self.regs.get(at),
        };
        lane(word, offset, size)
    }
    /// The drivers only use words.
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        if size != Size::Word || offset % 4 != 0 { return self.regs.note(offset) }
        match offset {
            0..SWITCH => self.write_port(ctx, (offset >> 12) as usize, offset & 0xfff, value),
            SWITCH..DIVIDERS => {
                if offset - SWITCH >= SWITCH_ROUTES { self.regs.note(offset) }
                self.regs.set(offset, value);
            }
            _ => self.regs.set(offset, if offset % 0x10 == 0 { value & !DIVIDER_BUSY } else { value }),
        }
    }
}

impl DmaPort for Audio {
    fn available(&mut self, ctx: &Ctx, fifo: u32) -> usize { self.level(ctx, fifo, false) }
    /// Nothing is connected to the inputs.
    fn receive(&mut self, ctx: &Ctx, fifo: u32, out: &mut [u8]) {
        out.fill(0);
        if let Some((port, false)) = Self::fifo(fifo) { self.ports[port].rx.take(ctx.now, out.len()) }
    }
    fn room(&mut self, ctx: &Ctx, fifo: u32) -> usize { self.level(ctx, fifo, true) }
    fn transmit(&mut self, ctx: &Ctx, fifo: u32, data: &[u8]) {
        let Some((port, true)) = Self::fifo(fifo) else { return };
        let direction = &mut self.ports[port].tx;
        let Some(format) = direction.format else { return };
        direction.take(ctx.now, data.len());
        if let Some(stream) = HEARD[port] {
            let mut writer = Writer::new(self.output.ring(stream));
            direction.frames(format, data, |frame| writer.push(frame));
        }
    }
    fn retry_at(&mut self, ctx: &Ctx, fifo: u32) -> Option<u64> {
        let (port, transmit) = Self::fifo(fifo)?;
        let port = &mut self.ports[port];
        Some(if transmit { &mut port.tx } else { &mut port.rx }.retry(ctx.now, transmit))
    }
}

// ---- Codec ----

/// Pad of the codec's `interrupts` property; active low, like the touch controller's.
pub const CODEC_INTERRUPT: u32 = 0xd2;

/// 128 registers on each of 256 pages, numbered `page << 8 | register` as in the driver.
const CODEC_REGISTERS: usize = 1 << 16;
const POWER: usize = 0x06;
const POWERED_DOWN: u8 = 1;
const SAMPLE_RATE: usize = 0x12;
const POWER_STATUS: usize = 0x4b;
const POWER_DOWN_DONE: u8 = 1 << 7;
/// Headset events, cleared by reading, and their masks, where a set bit is off (0x80a5cc10).
const EVENT_MASKS: usize = 0x73;
const EVENTS: usize = 0x75;
/// Window to the coefficient memories: which one, with bit 7 set for writing, and its two ports.
const MEMORY_SELECT: usize = 0x332;
const MEMORY_WRITE: usize = 0x334;
const MEMORY_READ: usize = 0x335;
/// The largest memory the driver uses has 512 bytes, the highest number is 24.
const MEMORY_BYTES: usize = 512;
const MEMORIES: usize = 32;

/// CS42L65 on SPI3. A transfer is any number of frames of: 0x6c (write) or 0x6d (read), page,
/// register in bits 0-6 with bit 7 for auto-increment, byte count minus one, data (0x80a39658,
/// 0x80a3973c, 0x80a39824). A read answers in the bytes after its header.
///
/// Registers keep what is written. Identification (0x8103f1c4), power-down (0x81040a08), sample rate
/// (0x81040e40), headset events and coefficient memory (0x81042094) behave as the driver expects; no
/// headset is ever plugged in, and volume, mixer and equaliser settings do not change the sound.
pub struct Codec {
    regs: Box<[u8]>,
    memories: Box<[u8]>,
    cursor: usize,
    header: [u8; 4],
    position: usize,
    rate: Arc<AtomicU32>,
    pins: Arc<dyn Pins>,
}

impl Codec {
    pub fn new(pins: Arc<dyn Pins>) -> Self {
        let mut regs = vec![0; CODEC_REGISTERS].into_boxed_slice();
        // Chip identification, and a revision without the workarounds for 0xa0.
        regs[1..6].copy_from_slice(&[0x42, 0xa6, 0x50, 0, 0xb0]);
        regs[POWER] = POWERED_DOWN;
        regs[POWER_STATUS] = POWER_DOWN_DONE;
        let codec = Self {
            regs, memories: vec![0; MEMORIES * MEMORY_BYTES].into(), cursor: 0, header: [0; 4], position: 0,
            rate: Arc::default(), pins,
        };
        codec.update_interrupt();
        codec
    }

    fn update_interrupt(&self) {
        let pending = (0..2).any(|i| self.regs[EVENTS + i] & !self.regs[EVENT_MASKS + i] != 0);
        self.pins.drive(CODEC_INTERRUPT, !pending);
    }
    fn memory(&mut self) -> &mut u8 {
        let memory = usize::from(self.regs[MEMORY_SELECT] & 0x7f) % MEMORIES;
        let at = memory * MEMORY_BYTES + self.cursor % MEMORY_BYTES;
        self.cursor += 1;
        &mut self.memories[at]
    }
    fn read(&mut self, at: usize) -> u8 {
        match at {
            MEMORY_READ => *self.memory(),
            _ if (EVENTS..EVENTS + 2).contains(&at) => {
                let value = std::mem::take(&mut self.regs[at]);
                self.update_interrupt();
                value
            }
            _ => self.regs[at],
        }
    }
    fn write(&mut self, at: usize, value: u8) {
        match at {
            1..=5 | POWER_STATUS => {}
            MEMORY_WRITE => if self.regs[MEMORY_SELECT] & 0x80 != 0 { *self.memory() = value },
            _ if (EVENTS..EVENTS + 2).contains(&at) => {}
            _ => self.regs[at] = value,
        }
        match at {
            // The driver starts its wait after this write, so the ramp-down may be over at once.
            POWER => self.regs[POWER_STATUS] = if value & POWERED_DOWN != 0 { POWER_DOWN_DONE } else { 0 },
            SAMPLE_RATE => {
                let rate = CODEC_RATES.get(usize::from(value & 0xf)).copied().unwrap_or(0);
                self.rate.store(rate, Relaxed);
            }
            MEMORY_SELECT => self.cursor = 0,
            _ if (EVENT_MASKS..EVENT_MASKS + 2).contains(&at) => self.update_interrupt(),
            _ => {}
        }
    }
}

impl SpiSlave for Codec {
    fn select(&mut self, _active: bool) { self.position = 0 }
    fn transfer(&mut self, out: u8) -> u8 {
        if let Some(byte) = self.header.get_mut(self.position) {
            *byte = out;
            // Not addressed to this chip: stay here until the next selection.
            if self.position != 0 || out & !1 == 0x6c { self.position += 1 }
            return 0;
        }
        let [chip, page, register, last] = self.header;
        let index = self.position - self.header.len();
        let linear = (usize::from(page) << 7 | usize::from(register & 0x7f)) + if register & 0x80 != 0 { index } else { 0 };
        let at = (linear >> 7 & 0xff) << 8 | linear & 0x7f;
        let answer = if chip & 1 != 0 { self.read(at) } else { self.write(at, out); 0 };
        self.position = if index == usize::from(last) { 0 } else { self.position + 1 };
        answer
    }
}

// ---- Audio engine processor ----

/// Interrupt towards the kernel.
const AE2_IRQ: usize = 0x61;
const AE2_CONTROL: u32 = 0x0004;
const AE2_FIRMWARE: u32 = 0x0008;
const AE2_RING: u32 = 0x1020;
const AE2_ACKNOWLEDGE: u32 = 0x1024;
const AE2_MESSAGE: u32 = 0x10;
const AE2_MEMORY: u32 = 0x2000;
const AE2_MEMORY_BUSY: u32 = 1 << 16;
const AE2_SRAM: u32 = 0x1_0000;

/// `ConfigurationOffset` and size of the image in `IOP_s5l8950xae2_firmware`.
const AE2_CONFIG: u32 = 0x5_a080;
const AE2_IMAGE: u32 = 0x6_6000;
/// The rings run as `iop` describes.
const ENDPOINTS: usize = 10;
const SLOT: u32 = 64;
const MAX_SLOTS: u32 = 256;

/// The processor that decodes AAC and MP3 and runs sidetone filters. Its firmware is not executed.
/// The kernel starts it on demand and panics if that fails or if it stops answering pings, so this
/// model keeps the message protocol alive and returns every request for work undone.
///
///   +0x0004 bits 0-1 run (0x805edc18)  +0x0008 firmware address
///   +0x1008 interrupt enable  +0x1020 bit 4 message to the processor, bit 5 its NMI (0x805ede24)
///   +0x1024 bit 4 acknowledges a message from it (0x805ed940)
///   +0x2000 memory configuration, bit 16 reads as zero when done  +0x2010.. clock gates
pub struct Ae2 { regs: Registers, running: bool, next: [(u32, u32); ENDPOINTS] }
pub const AE2_WINDOWS: [(u32, u32, u32); 4] = [
    (0x341e_0000, 0x2000, 0x0000), (0x341a_0000, 0x1000, AE2_MEMORY), (0x341c_1000, 0x2000, 0x3000),
    (0x3400_0000, 0x3_0000, AE2_SRAM),
];

impl Default for Ae2 { fn default() -> Self { Self::new() } }

impl Ae2 {
    pub fn new() -> Self { Self { regs: Registers::new(AE2_SRAM + 0x3_0000), running: false, next: [(0, 0); ENDPOINTS] } }
    pub fn unmodelled(&self) -> impl Iterator<Item = u32> + '_ { self.regs.unmodelled() }

    /// Returns every posted message of every ring; true if there were any.
    fn serve(&mut self, ctx: &Ctx) -> bool {
        let physical = |address: u32| if address >= 0xc000_0000 { address - 0x4000_0000 } else { address };
        let firmware = self.regs.get(AE2_FIRMWARE);
        if !self.running || ctx.ram.offset(firmware, AE2_IMAGE).is_none() { return false }
        fence(Acquire);
        let mut replied = false;
        // Rings 1 and 2 run the other way.
        for endpoint in (0..ENDPOINTS).filter(|e| !matches!(e, 1 | 2)) {
            let entry = firmware + AE2_CONFIG + 0x10 + 8 * endpoint as u32;
            let (Some(ring), Some(slots)) = (ctx.ram.read_u32(entry), ctx.ram.read_u32(entry + 4)) else { continue };
            let base = physical(ring);
            if !(1..=MAX_SLOTS).contains(&slots) || base % SLOT != 0 || ctx.ram.offset(base, slots * SLOT).is_none() { continue }
            let next = &mut self.next[endpoint];
            if next.0 != base { *next = (base, 0) }
            for _ in 0..slots {
                let slot = base + next.1 % slots * SLOT;
                let Some(item) = ctx.ram.read_u32(slot).filter(|word| word & 1 == 0) else { break };
                let message = physical(item & !3);
                // Status 0 is success for control messages. Codec and filter commands start with
                // 0 and only succeed when it becomes 1 (0x811ed7f8, 0x80cdcf9a), so they fail.
                if endpoint == 0 && ctx.ram.offset(message, 8).is_some() {
                    let known = matches!(&ctx.ram.read_u32(message).unwrap_or(0).to_be_bytes(), b"nop " | b"slep" | b"inst" | b"spnd" | b"rsum");
                    let _ = ctx.ram.write_u32(message + 4, u32::from(!known));
                }
                fence(Release);
                let _ = ctx.ram.write_u32(slot, item & !3 | 1);
                next.1 = (next.1 + 1) % slots;
                replied = true;
            }
        }
        replied
    }
    fn message(&mut self, ctx: &Ctx) { if self.serve(ctx) { ctx.irq.set(AE2_IRQ, true) } }
}

impl Device for Ae2 {
    fn read(&mut self, _ctx: &Ctx, offset: u32, size: Size) -> u32 {
        let word = self.regs.get(offset);
        lane(if offset & !3 == AE2_MEMORY { word & !AE2_MEMORY_BUSY } else { word }, offset, size)
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        let (at, shift) = (offset & !3, 8 * (offset & 3));
        let mask = lane(u32::MAX, 0, size) << shift;
        let value = self.regs.get(at) & !mask | value << shift & mask;
        match at {
            AE2_RING if value & AE2_MESSAGE != 0 => return self.message(ctx),
            AE2_ACKNOWLEDGE => {
                if value & AE2_MESSAGE != 0 { ctx.irq.set(AE2_IRQ, false) }
                return;
            }
            _ => self.regs.set(at, value),
        }
        match at {
            AE2_CONTROL => {
                let run = value & 3 != 0;
                if run != std::mem::replace(&mut self.running, run) && run { self.message(ctx) }
            }
            AE2_FIRMWARE | 0x1008 | AE2_SRAM.. => {}
            _ if (AE2_MEMORY..AE2_MEMORY + 0x2c).contains(&at) => {}
            _ => self.regs.note(at),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::cdma::{Cdma, IRQ_BASE};
    use super::super::spi::{SPI3, driver::Bus};
    use super::*;
    use crate::bus::{DRAM_BASE, IrqLines, Ram};
    use crate::dev::gpio::Pads;
    use std::sync::Mutex;

    const CHAIN: u32 = DRAM_BASE;
    const BUFFER: u32 = DRAM_BASE + 0x1_0000;
    const I2S0: u32 = 0;
    const MCA0: u32 = 0x3000;
    const TX: u32 = 1;
    const RX: u32 = 2;

    struct Board { ram: Ram, irq: IrqLines, now: u64, dma: Cdma, audio: Arc<Mutex<Audio>>, output: Arc<Output>, codec: Codec }
    impl Board {
        fn new() -> Self {
            let pads: Arc<Pads> = crate::dev::gpio::Gpio::new(Arc::default()).pads();
            let codec = Codec::new(pads);
            let audio = Audio::new(&codec);
            let output = audio.output();
            let audio = Arc::new(Mutex::new(audio));
            let mut dma = Cdma::new();
            for fifo in fifos() { dma.attach(fifo, Box::new(audio.clone())) }
            let mut board = Self { ram: Ram::new(0x20_0000), irq: IrqLines::default(), now: 1000, dma, audio, output, codec };
            board.dma(0, !0);
            board
        }
        fn dma(&mut self, offset: u32, value: u32) {
            self.dma.write(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word, value)
        }
        fn set(&mut self, offset: u32, value: u32) {
            self.audio.lock().unwrap().write(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word, value)
        }
        fn get(&mut self, offset: u32) -> u32 {
            self.audio.lock().unwrap().read(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word)
        }
        fn line(&self, irq: usize) -> bool { self.irq.word(irq / 32) >> (irq % 32) & 1 != 0 }
        fn finished(&self, ch: u32) -> bool { self.line(IRQ_BASE + ch as usize) }
        /// `buffers` descriptors of `len` bytes; the last one raises the channel's interrupt.
        fn play(&mut self, ch: u32, fifo: u32, transmit: bool, buffers: u32, len: u32) {
            for i in 0..=buffers {
                let at = CHAIN + 0x4000 * ch + 32 * i;
                let flags = if i == buffers { 0 } else { 3 | u32::from(i + 1 == buffers) << 8 };
                for (j, word) in [at + 32, flags, BUFFER + i * len, len].into_iter().enumerate() {
                    assert!(self.ram.write_u32(at + 4 * j as u32, word));
                }
            }
            let base = ch * 0x1000;
            for (offset, value) in [(0, 2), (4, u32::from(transmit) << 1 | 1 << 2), (8, fifo), (0xc, buffers * len), (0x14, CHAIN + 0x4000 * ch), (0, 1 << 3 | 3 << 19 | 1)] {
                self.dma(base + offset, value);
            }
        }
        /// Lets DMA run at its own deadlines, but never sooner than `step` after the last time.
        fn run(&mut self, until: u64, step: u64, done: impl Fn(&Self) -> bool) {
            while !done(self) {
                let next = self.dma.deadline().unwrap_or(u64::MAX).max(self.now + step);
                if next > until {
                    self.now = until;
                    return;
                }
                self.now = next;
                self.dma.tick(&Ctx { ram: &self.ram, irq: &self.irq, now: next });
            }
        }
        /// The driver's sequence for divider `n` (0x8114e15c).
        fn divider(&mut self, n: u32, hertz: u32) {
            let at = DIVIDERS + 0x10 * n;
            for (offset, value) in [(0, 0x8200_0000), (0, 0x9200_0000), (4, 2 * hertz), (8, (2 * hertz).wrapping_sub(342_000_000)), (0, 0x9200_0400), (0, 0x9200_0c00), (0, 0x9200_0800)] {
                self.set(at + offset, value);
                assert_eq!(self.get(at) & 0x4000_0200, 0, "the driver waits for the divider");
            }
        }
        /// Port 0 as clock master with 16-bit stereo in frames of 64 clocks (0x811a4f4c).
        fn start_codec_port(&mut self, rate: u32) {
            self.divider(0, 64 * rate);
            for (offset, value) in [(I2S_PREPARE, 1), (I2S_FORMAT, 0x0300_0008 | 0x80 | 1), (I2S_RX_FORMAT, 0x1200), (I2S_TX, 0), (I2S_RX, 0), (I2S_CONTROL, 0x15), (I2S_TX, 0x1f8_0006)] {
                self.set(I2S0 + offset, value);
            }
        }
        /// MCA 0 as the speaker uses it: slave, 8 slots of 16 bits, one of them played (0x810bfbfc).
        fn configure_speaker(&mut self) {
            for (offset, value) in [
                (MCA_RESET, 0x301), (MCA_ENABLE, 0), (MCA_SHIFT, 0x1010), (0x20, 0xffff_0004), (MCA_PADDING, 0), (MCA_TX_SLOTS, 1),
                (MCA_RX_SLOTS, 0xf), (MCA_TX, 0x108), (MCA_RX, 0x108), (MCA_ENABLE, 1), (MCA_STATUS, 0xb000_3000), (MCA_FORMAT, 0x0010_7000),
            ] { self.set(MCA0 + offset, value) }
            assert_eq!(self.get(MCA0 + MCA_RESET), 0);
        }
    }
    fn ticks(frames: u64, rate: u64) -> u64 { frames * TICKS_PER_SECOND / rate }

    #[test]
    fn playback_ends_when_its_last_frame_enters_the_fifo() {
        for rate in [8000, 11025, 44100, 48000] {
            let mut b = Board::new();
            b.play(TX, 0x3419_0010, true, 40, 0x1000);
            b.start_codec_port(rate);
            let start = b.now;
            b.run(u64::MAX, 0, |b| b.finished(TX));
            // 40960 frames, 64 of them still in the FIFO; it is refilled in halves.
            let expected = ticks(40960 - 64, rate.into());
            assert!((b.now - start).abs_diff(expected) <= 1, "{rate}: {} instead of {expected}", b.now - start);
            assert_eq!((b.output.rate(CODEC_STREAM), b.output.faults(CODEC_STREAM)[0]), (rate, 0));
        }
    }

    #[test]
    fn a_late_device_thread_does_not_stretch_playback() {
        let mut b = Board::new();
        b.play(TX, 0x3419_0010, true, 40, 0x1000);
        b.start_codec_port(48000);
        let (start, step) = (b.now, ticks(1, 200));
        b.run(u64::MAX, step, |b| b.finished(TX));
        let expected = ticks(40960 - 64, 48000);
        let took = b.now - start;
        assert!((expected..=expected + step).contains(&took), "{took} instead of {expected}");
        assert_eq!(b.output.faults(CODEC_STREAM)[0], 0);
    }

    #[test]
    fn dma_armed_before_or_after_the_port_starts_at_the_start_and_stops_with_it() {
        let mut b = Board::new();
        b.play(TX, 0x3419_0010, true, 40, 0x1000);
        b.run(100_000, 0, |_| false);
        assert_eq!(b.output.0[HEAD].load(Relaxed), 0);
        assert_ne!(b.get(I2S0) & 2, 0);
        b.start_codec_port(48000);
        assert_eq!(b.get(I2S0) & 2, 0);
        let start = b.now;
        b.run(start + ticks(4800, 48000), 0, |_| false);
        assert_eq!(b.output.0[HEAD].load(Relaxed), 4800 + 64);
        assert!(b.output.running(CODEC_STREAM));
        // The driver stops the port first and waits for bit 1, then aborts DMA (0x811a55ec, 0x811a4b60).
        b.set(I2S0 + I2S_TX, 0);
        b.set(I2S0, 0x34);
        assert_ne!(b.get(I2S0) & 2, 0);
        b.run(b.now + 1_000_000, 0, |_| false);
        assert_eq!(b.output.0[HEAD].load(Relaxed), 4800 + 64);
        assert!(!b.output.running(CODEC_STREAM));
    }

    #[test]
    fn a_guest_without_data_underruns_and_the_speaker_port_reports_it() {
        let mut b = Board::new();
        b.configure_speaker();
        b.codec.write(SAMPLE_RATE, 9);
        b.play(TX, 0x3419_6028, true, 1, 0x800);
        b.set(MCA0 + MCA_TX, 0x109);
        b.set(MCA0 + MCA_FORMAT, 0x0010_7002);
        let start = b.now;
        b.run(u64::MAX, 0, |b| b.finished(TX));
        assert_eq!(b.now - start, ticks(1024 - 128, 48000));
        assert!(!b.line(0xa8));
        // The next buffer comes 20 ms after the FIFO ran empty.
        b.now += ticks(128, 48000) + ticks(1, 50);
        b.dma(TX << 12, 1 << 19);
        b.play(TX, 0x3419_6028, true, 1, 0x800);
        assert_eq!(b.output.faults(SPEAKER_STREAM)[0], 1);
        assert_eq!(b.get(MCA0 + MCA_STATUS), MCA_TX_UNDERFLOW);
        assert!(b.line(0xa8));
        b.set(MCA0 + MCA_STATUS, 0xb000_3000);
        assert!(!b.line(0xa8));
        // It plays from now on, not from when it was due.
        let restart = b.now;
        b.run(u64::MAX, 0, |b| b.finished(TX));
        assert_eq!(b.now - restart, ticks(1024 - 128, 48000));
        assert_eq!((b.output.0[RING_WORDS + HEAD].load(Relaxed), b.output.rate(SPEAKER_STREAM)), (2048, 48000));
    }

    #[test]
    fn capture_is_silence_on_schedule() {
        let mut b = Board::new();
        assert!(b.ram.write(BUFFER, &[0x55; 0x2100]));
        b.play(RX, 0x3419_0038, false, 2, 0x1000);
        b.start_codec_port(44100);
        b.set(I2S0 + I2S_RX, 6);
        let start = b.now;
        b.run(u64::MAX, 0, |b| b.finished(RX));
        assert!((b.now - start).abs_diff(ticks(2048, 44100)) <= 1);
        let mut data = [1; 0x2100];
        assert!(b.ram.read(BUFFER, &mut data));
        assert!(data[..0x2000].iter().all(|b| *b == 0) && data[0x2000..].iter().all(|b| *b == 0x55));
    }

    #[test]
    fn capture_nobody_fetches_overflows() {
        let mut b = Board::new();
        b.configure_speaker();
        b.set(MCA0 + MCA_RX, 0x109);
        b.set(MCA0 + MCA_FORMAT, 0x0010_7002);
        b.play(RX, 0x3419_603c, false, 1, 0x100);
        b.run(u64::MAX, 0, |b| b.finished(RX));
        assert!(!b.line(0xa8));
        b.now += TICKS_PER_SECOND;
        b.dma(RX << 12, 1 << 19);
        b.play(RX, 0x3419_603c, false, 1, 0x100);
        assert_eq!(b.get(MCA0 + MCA_STATUS), MCA_RX_OVERFLOW);
        assert!(b.line(0xa8));
    }

    #[test]
    fn samples_arrive_in_order_whatever_the_format_and_the_transfer_size() {
        let mut b = Board::new();
        b.configure_speaker();
        let ctx = Ctx { ram: &b.ram, irq: &b.irq, now: 0 };
        let mut audio = b.audio.lock().unwrap();
        let mut play = |shift: u32, slots: u32, data: &[u8]| {
            audio.write(&ctx, MCA0 + MCA_FORMAT, Size::Word, 0x0010_1000);
            audio.write(&ctx, MCA0 + MCA_SHIFT, Size::Word, shift);
            audio.write(&ctx, MCA0 + MCA_TX_SLOTS, Size::Word, slots);
            audio.write(&ctx, MCA0 + MCA_TX, Size::Word, 1);
            audio.write(&ctx, MCA0 + MCA_FORMAT, Size::Word, 0x0010_1002);
            // Pieces that end inside samples and frames.
            for piece in data.chunks(3) { audio.transmit(&ctx, 0x3419_6028, piece) }
            let mut out = [[0; 2]; 3];
            let n = b.output.read(SPEAKER_STREAM, &mut out);
            out[..n].to_vec()
        };
        assert_eq!(play(0x10, 1, &[1, 0, 2, 0, 0xff, 0xff]), [[1, 1], [2, 2], [-1, -1]]);
        assert_eq!(play(0x10, 3, &[1, 0, 2, 0, 3, 0, 4, 0]), [[1, 2], [3, 4]]);
        assert_eq!(play(0x08, 3, &[0, 0x34, 0x12, 0, 0, 0, 0x80, 0xff]), [[0x1234, i16::MIN]]);
        assert_eq!(play(0x00, 7, &[0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 9, 9]), [[1, 2]]);
    }

    #[test]
    fn a_ring_reports_starving_and_late_listeners() {
        let output = Output::new();
        let push = |from: u32, n: u32| {
            let mut w = Writer::new(output.ring(SPEAKER_STREAM));
            for i in from..from + n { w.push([i as i16, -(i as i16)]) }
        };
        push(1, 5);
        let mut out = [[7; 2]; 8];
        assert_eq!(output.read(SPEAKER_STREAM, &mut out), 5);
        assert_eq!(out, [[1, -1], [2, -2], [3, -3], [4, -4], [5, -5], [0, 0], [0, 0], [0, 0]]);
        assert_eq!(output.faults(SPEAKER_STREAM), [0, 0, 1]);
        // Nobody listens for a while: the writer goes on, the reader skips to recent frames.
        push(0, 20_000);
        assert_eq!(output.read(SPEAKER_STREAM, &mut out), 8);
        assert_eq!(out[0][0], (20_000 - RING_RESUME) as i16);
        assert_eq!(output.faults(SPEAKER_STREAM), [0, 20_000 - RING_RESUME, 1]);
        assert_eq!(output.read(CODEC_STREAM, &mut out), 0);
        // The counters wrap.
        for i in [HEAD, TAIL] { output.0[i].store(u32::MAX - 1, Relaxed) }
        let mut w = Writer::new(output.ring(CODEC_STREAM));
        for i in 0..4 { w.push([i, i]) }
        drop(w);
        assert_eq!((output.read(CODEC_STREAM, &mut out), out[3]), (4, [3, 3]));
    }

    #[test]
    fn identification_registers_of_the_blocks() {
        let mut b = Board::new();
        assert_eq!((b.get(MCA0), b.get(MCA0 + MCA_FIFO)), (0, 0x80_0080));
        assert_eq!(b.get(SWITCH + SWITCH_VERSION), 0x2_0000);
        b.set(SWITCH + 0x50, 1);
        assert_eq!(b.get(SWITCH + 0x50), 1);
        assert_eq!(b.audio.lock().unwrap().unmodelled().count(), 0);
        b.set(MCA0 + 0x80, 5);
        b.get(I2S0 + 0x410);
        assert_eq!(b.audio.lock().unwrap().unmodelled().collect::<Vec<_>>(), [0x410, MCA0 + 0x80]);
    }

    #[test]
    fn no_register_value_panics() {
        let mut b = Board::new();
        let mut seed = 1u64;
        for i in 0..200_000u32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let offset = (seed >> 40) as u32 % (DIVIDERS + 0x70) & !3;
            let offset = if i % 2 == 0 { offset & 0xf07f } else { offset };
            b.now += seed >> 48;
            b.set(offset.min(DIVIDERS + 0x6c), seed as u32);
            b.get(offset.min(DIVIDERS + 0x6c));
            let ctx = Ctx { ram: &b.ram, irq: &b.irq, now: b.now };
            let mut audio = b.audio.lock().unwrap();
            for fifo in fifos() {
                let n = audio.room(&ctx, fifo).min(64);
                audio.transmit(&ctx, fifo, &[1; 64][..n]);
                let n = audio.available(&ctx, fifo).min(64);
                audio.receive(&ctx, fifo, &mut [1; 64][..n]);
                assert!(audio.retry_at(&ctx, fifo).unwrap() > b.now);
            }
        }
    }

    // ---- Codec ----

    /// AppleEmbeddedAudio's accessors over the real SPI controller and pads.
    struct Driver(Bus);
    impl Driver {
        fn new() -> Self { Self(Bus::new(SPI3, |pads| Box::new(Codec::new(pads)))) }
        fn write(&mut self, at: u16, data: &[u8]) {
            let mut frame = vec![0x6c, (at >> 8) as u8, at as u8 & 0x7f | 0x80, (data.len() - 1) as u8];
            frame.extend(data);
            self.0.transfer(&frame);
        }
        fn read(&mut self, at: u16, n: usize) -> Vec<u8> {
            let mut frame = vec![0; n + 4];
            frame[..4].copy_from_slice(&[0x6d, (at >> 8) as u8, at as u8 & 0x7f | 0x80, (n - 1) as u8]);
            self.0.transfer(&frame)[4..].to_vec()
        }
        fn update(&mut self, at: u16, mask: u8, value: u8) {
            let old = self.read(at, 1)[0];
            self.write(at, &[old & !mask | value]);
        }
        fn pad(&self) -> bool { self.0.pads.level(CODEC_INTERRUPT) }
    }

    #[test]
    fn codec_identifies_itself_and_keeps_registers() {
        let mut d = Driver::new();
        let id = d.read(1, 3);
        assert!(id[0] == 0x42 && id[1] == 0xa6 && id[2] & 0xf0 == 0x50);
        assert!(d.read(5, 1)[0] > 0xa0);
        d.write(0x301, &[1, 2, 3]);
        assert_eq!(d.read(0x300, 5), [0, 1, 2, 3, 0]);
        d.write(0xc96f, &[0xe]);
        assert_eq!((d.read(0xc96f, 1), d.read(0x496f, 1)), (vec![0xe], vec![0]));
        d.write(1, &[0]);
        assert_eq!(d.read(1, 1), [0x42]);
        // A count of 0 stands for one byte and 255 for 256; without auto-increment they hit one register.
        d.0.transfer(&[0x6c, 2, 0x46, 1, 8, 9]);
        assert_eq!(d.read(0x246, 2), [9, 0]);
        // Another chip's address is not answered.
        d.0.transfer(&[0x40, 2, 0x46, 0, 1]);
        assert_eq!(d.read(0x246, 1), [9]);
    }

    #[test]
    fn codec_shutdown_handshake() {
        let mut d = Driver::new();
        // Start (0x8103f208) and stop (0x81040a08).
        d.write(0x9901, &[0]);
        d.update(6, 1, 0);
        assert_eq!(d.read(0x4b, 1)[0] >> 7, 0);
        d.update(6, 1, 1);
        assert_eq!(d.read(0x4b, 1)[0] >> 7, 1, "the driver logs a timeout after 100 tries");
        d.update(6, 0x40, 0x40);
        d.write(0x9901, &[0xa5]);
        assert_eq!(d.read(6, 1), [0x41]);
        d.update(6, 1, 0);
        assert_eq!(d.read(0x4b, 1)[0] >> 7, 0);
    }

    #[test]
    fn codec_coefficients_read_back() {
        let mut d = Driver::new();
        // Several frames in one transfer, then the data port without auto-increment (0x81042094).
        let select = |d: &mut Driver, memory: u8| {
            d.0.transfer(&[0x6c, 3, 0x33, 0, 1, 0x6c, 3, 0x33, 0, 0, 0x6c, 3, 0x32, 0, memory & 0x80, 0x6c, 3, 0x32, 0, memory]);
        };
        let data: Vec<u8> = (0..60).collect();
        select(&mut d, 0x90);
        let mut frame = vec![0x6c, 3, 0x34, 59];
        frame.extend(&data);
        d.0.transfer(&frame);
        select(&mut d, 0x10);
        let mut frame = vec![0; 64];
        frame[..4].copy_from_slice(&[0x6d, 3, 0x35, 59]);
        assert_eq!(d.0.transfer(&frame)[4..], data);
        select(&mut d, 0x11);
        assert_eq!(d.0.transfer(&frame)[4..], [0; 60]);
    }

    #[test]
    fn codec_interrupt_follows_unmasked_events() {
        let pads = crate::dev::gpio::Gpio::new(Arc::default()).pads();
        let mut codec = Codec::new(pads.clone());
        assert!(pads.level(CODEC_INTERRUPT) && Driver::new().pad());
        codec.regs[EVENTS] = 0x40;
        codec.write(EVENT_MASKS, 0xff);
        assert!(pads.level(CODEC_INTERRUPT));
        codec.write(EVENT_MASKS, 0xbf);
        assert!(!pads.level(CODEC_INTERRUPT));
        assert_eq!((codec.read(EVENTS), codec.read(EVENTS)), (0x40, 0));
        assert!(pads.level(CODEC_INTERRUPT));
    }

    // ---- Audio engine processor ----

    #[test]
    fn audio_engine_answers_pings_and_refuses_work() {
        let (ram, irq) = (Ram::new(0x20_0000), IrqLines::default());
        let ctx = Ctx { ram: &ram, irq: &irq, now: 0 };
        let line = || irq.word(3) >> 1 & 1 != 0;
        let (firmware, control, codec, message) = (DRAM_BASE + 0x1000, DRAM_BASE + 0x10_0000, DRAM_BASE + 0x10_1000, DRAM_BASE + 0x10_2000);
        for (endpoint, ring) in [(0, control), (7, codec)] {
            assert!(ram.write_u32(firmware + AE2_CONFIG + 0x10 + 8 * endpoint, ring + 0x4000_0000));
            assert!(ram.write_u32(firmware + AE2_CONFIG + 0x14 + 8 * endpoint, 2));
            for slot in 0..2 { assert!(ram.write_u32(ring + 64 * slot, 1)) }
        }
        let mut ae2 = Ae2::new();
        // Start as in 0x805edc18.
        ae2.write(&ctx, AE2_MEMORY, Size::Word, u32::MAX);
        assert_eq!(ae2.read(&ctx, AE2_MEMORY, Size::Word) & AE2_MEMORY_BUSY, 0, "\"IOP failed to start\" panic");
        ae2.write(&ctx, AE2_FIRMWARE, Size::Word, firmware);
        ae2.write(&ctx, AE2_CONTROL, Size::Word, 0xff_0003);
        for turn in 0..5 {
            let (ping, unknown) = ((u32::from_be_bytes(*b"nop "), 0), (7, 1));
            let (opcode, status) = if turn == 3 { unknown } else { ping };
            for (ring, opcode, preset, status) in [(control, opcode, u32::MAX, status), (codec, 6, 0, 0)] {
                let slot = ring + 64 * (turn % 2);
                assert!(ram.write_u32(message, opcode) && ram.write_u32(message + 4, preset));
                assert!(ram.write_u32(slot, message + 0x4000_0000));
                ae2.write(&ctx, AE2_RING, Size::Word, AE2_MESSAGE);
                assert_eq!(ram.read_u32(message + 4), Some(status));
                assert_eq!(ram.read_u32(slot), Some((message + 0x4000_0000) | 1));
                assert!(line());
                ae2.write(&ctx, AE2_ACKNOWLEDGE, Size::Word, AE2_MESSAGE);
                assert!(!line());
            }
        }
        // Rings and firmware outside memory are ignored, and so is everything once it is stopped.
        assert!(ram.write_u32(firmware + AE2_CONFIG + 0x10, u32::MAX & !63));
        ae2.write(&ctx, AE2_RING, Size::Word, AE2_MESSAGE);
        ae2.write(&ctx, AE2_FIRMWARE, Size::Word, u32::MAX);
        ae2.write(&ctx, AE2_RING, Size::Word, AE2_MESSAGE);
        ae2.write(&ctx, AE2_CONTROL, Size::Word, 0);
        ae2.write(&ctx, AE2_RING, Size::Word, AE2_MESSAGE);
        assert!(!line());
    }
}
