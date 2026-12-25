//! CDMA controller at 0x3700_0000 (`cdma-version` 5) and its AES filter at 0x3780_0000.
//!
//! Page 0 holds clock gates; channel N lives at N * 0x1000 and drives AIC input 0x32 + N.
//! Channels 1 and 2 are the two ends of the memory-to-memory path, the rest serve peripheral
//! FIFOs. Register evidence (AppleCDMA in the 14G61 kernel, and the boot loader's driver):
//!   +0x00 control/status   +0x04 device configuration   +0x08 device address (DAR)
//!   +0x0c bytes remaining (DBR, wraps below zero)       +0x10 memory address (MAR)
//!   +0x14 descriptor address (CAR)   +0x18 error status   +0x20 early-completion CAR
//! A descriptor is 32 bytes: next, flags, buffer, length, and for command 2 an IV at +0x10.
//! Other descriptor bytes are the driver's own.
//!
//! The error status codes, the clear-on-halt run bit and the effect of the key mask are not
//! visible in either driver and are this model's choice. Burst size and memory attributes are
//! stored but have no effect: a request line only says how many bytes may move now.
use crate::bus::{Ctx, Device, Size};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, PoisonError};

pub const BASE: u32 = 0x3700_0000;
/// Covers both register blocks: the AES filter sits at `AES_OFFSET` in the same device.
pub const SIZE: u32 = AES_OFFSET + 0x9000;
pub const AES_OFFSET: u32 = 0x80_0000;
/// Channel N interrupts on AIC input `IRQ_BASE + N`.
pub const IRQ_BASE: usize = 0x32;
/// Channels are numbered 1..=43; number 0 is the global page.
pub const CHANNELS: usize = 44;

/// A peripheral's side of its DMA FIFOs. `fifo` is the physical address a channel was given;
/// `available`/`room` are the request line, in bytes the peripheral can move at `ctx.now`.
pub trait DmaPort: Send {
    fn available(&mut self, _ctx: &Ctx, _fifo: u32) -> usize { 0 }
    /// Device to memory; `out` is never longer than `available` said.
    fn receive(&mut self, _ctx: &Ctx, _fifo: u32, _out: &mut [u8]) {}
    fn room(&mut self, _ctx: &Ctx, _fifo: u32) -> usize { 0 }
    /// Memory to device; `data` is never longer than `room` said.
    fn transmit(&mut self, _ctx: &Ctx, _fifo: u32, _data: &[u8]) {}
    /// When to look again after the request line was idle. A device whose owner calls
    /// `Cdma::tick` on every FIFO change may return `None`.
    fn retry_at(&mut self, ctx: &Ctx, _fifo: u32) -> Option<u64> { Some(ctx.now + POLL_TICKS) }
}

/// Lets a device be mapped on the bus and attached here at the same time.
impl<T: DmaPort + ?Sized> DmaPort for Arc<Mutex<T>> {
    fn available(&mut self, ctx: &Ctx, fifo: u32) -> usize { lock(self).available(ctx, fifo) }
    fn receive(&mut self, ctx: &Ctx, fifo: u32, out: &mut [u8]) { lock(self).receive(ctx, fifo, out) }
    fn room(&mut self, ctx: &Ctx, fifo: u32) -> usize { lock(self).room(ctx, fifo) }
    fn transmit(&mut self, ctx: &Ctx, fifo: u32, data: &[u8]) { lock(self).transmit(ctx, fifo, data) }
    fn retry_at(&mut self, ctx: &Ctx, fifo: u32) -> Option<u64> { lock(self).retry_at(ctx, fifo) }
}
fn lock<T: ?Sized>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> { m.lock().unwrap_or_else(PoisonError::into_inner) }

const POLL_TICKS: u64 = 2400;
/// Work done per channel before other devices get a turn, and the guest time charged for it.
const SLICE: u32 = 0x1_0000;
const SLICE_TICKS: u64 = 2400;
/// Slice cost of one descriptor, so chains that move no data also end a slice.
const DESCRIPTOR_COST: u32 = 64;
const CHUNK: usize = 2048;

// Control/status register.
const RUN: u32 = 1;
const ABORT: u32 = 1 << 1;
const PAUSE: u32 = 1 << 2;
const IRQ_HALT: u32 = 1 << 3;
const IRQ_COMMAND: u32 = 1 << 4;
const MEMORY_TO_MEMORY: u32 = 1 << 7;
const STATE_SHIFT: u32 = 16;
const ERROR: u32 = 1 << 18;
const PAUSED: u32 = 1 << 21;
/// Bits that read back as written; the rest is status or acts when written.
const CONTROL_MASK: u32 = 0xffc0_fffc;

const TO_DEVICE: u32 = 1 << 1;

// Descriptor flags. Bits 8 and 9 raise status bits 19 and 20 when the descriptor completes.
const USE_AES: u32 = 1 << 16;
const RESTART_AES: u32 = 1 << 17;

/// First and second channel of the memory-to-memory path.
const SOURCE: usize = 1;
const SINK: usize = 2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum State { #[default] Idle = 0, Running = 1, Stopped = 2 }

/// Values of the error status register; the hardware's own encoding is unknown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Fault { None = 0, Descriptor = 1, Command = 2, Buffer = 4, Aes = 8 }

struct Active { next: u32, flags: u32, left: u32 }

struct Channel {
    control: u32,
    state: State,
    pending: u32,
    config: u32,
    fifo: u32,
    remaining: u32,
    memory: u32,
    descriptor: u32,
    fault: Fault,
    active: Option<Active>,
}

impl Channel {
    fn new() -> Self {
        Self {
            control: 0, state: State::Idle, pending: 0, config: 0, fifo: 0, remaining: 0, memory: 0,
            descriptor: 0, fault: Fault::None, active: None,
        }
    }
    fn left(&self) -> usize { self.active.as_ref().map_or(0, |a| a.left as usize) }
    fn flags(&self) -> u32 { self.active.as_ref().map_or(0, |a| a.flags) }
}

/// Bytes between the two ends of a transfer: `pos..ready` may leave, `ready..end` still waits for
/// the rest of its AES block.
struct Pipe { buf: [u8; CHUNK], pos: usize, ready: usize, end: usize }

impl Pipe {
    fn new() -> Self { Self { buf: [0; CHUNK], pos: 0, ready: 0, end: 0 } }
    fn clear(&mut self) { (self.pos, self.ready, self.end) = (0, 0, 0) }
    /// Moves a partial block to the front; only valid once everything ready has left.
    fn compact(&mut self) -> usize {
        self.buf.copy_within(self.ready..self.end, 0);
        self.end -= self.ready;
        (self.pos, self.ready) = (0, 0);
        self.end
    }
}

#[derive(Default)]
pub struct Diagnostics {
    /// Registers without a model that the guest touched, with their last value.
    pub unmodelled: BTreeMap<u32, u32>,
    /// FIFO addresses channels were started on although nothing is attached there (first 64).
    pub unclaimed: BTreeSet<u32>,
    /// Bit N: a transfer used hardware key N, for which this model has only a made-up value.
    pub synthetic_keys: u16,
    /// A transfer used a non-zero key mask, whose effect is inferred.
    pub masked_key: bool,
    /// Latest channel error: channel, cause and descriptor address.
    pub fault: Option<(usize, Fault, u32)>,
}

pub struct Cdma {
    clocks: u64,
    channels: Vec<Channel>,
    pipes: Vec<Pipe>,
    aes: Engine,
    ports: Vec<(u32, Box<dyn DmaPort>)>,
    deadline: Option<u64>,
    diagnostics: Diagnostics,
}

impl Default for Cdma { fn default() -> Self { Self::new() } }

impl Cdma {
    pub fn new() -> Self {
        Self {
            clocks: 0,
            channels: (0..CHANNELS).map(|_| Channel::new()).collect(),
            pipes: (0..CHANNELS).map(|_| Pipe::new()).collect(),
            aes: Engine::default(),
            ports: Vec::new(),
            deadline: None,
            diagnostics: Diagnostics::default(),
        }
    }

    /// Connects a peripheral FIFO by the physical address in the node's `dma-channels` property.
    /// Request numbers cannot serve as the key: the device tree reuses them between blocks.
    pub fn attach(&mut self, fifo: u32, port: Box<dyn DmaPort>) {
        self.ports.retain(|(at, _)| *at != fifo);
        self.ports.push((fifo, port));
    }

    pub fn diagnostics(&self) -> &Diagnostics { &self.diagnostics }

    fn runnable(&self, ch: usize) -> bool {
        let c = &self.channels[ch];
        c.state == State::Running && c.control & PAUSE == 0 && self.clocks >> ch & 1 != 0
    }

    fn update_irq(&self, ctx: &Ctx, ch: usize) {
        let c = &self.channels[ch];
        let mut enabled = 0;
        if c.control & IRQ_HALT != 0 { enabled |= ERROR | 1 << 19 }
        if c.control & IRQ_COMMAND != 0 { enabled |= ERROR | 1 << 20 }
        ctx.irq.set(IRQ_BASE + ch, c.pending & enabled != 0);
    }

    fn fail(&mut self, ctx: &Ctx, ch: usize, fault: Fault) {
        let c = &mut self.channels[ch];
        c.state = State::Stopped;
        c.active = None;
        c.fault = fault;
        c.pending |= ERROR;
        self.diagnostics.fault = Some((ch, fault, c.descriptor));
        self.update_irq(ctx, ch);
    }

    fn complete(&mut self, ctx: &Ctx, ch: usize, next: u32, flags: u32) {
        let c = &mut self.channels[ch];
        c.active = None;
        c.descriptor = next;
        c.pending |= (flags >> 8 & 3) << 19;
        self.update_irq(ctx, ch);
    }

    fn advance(&mut self, ctx: &Ctx, ch: usize, n: usize) {
        let c = &mut self.channels[ch];
        c.memory = c.memory.wrapping_add(n as u32);
        c.remaining = c.remaining.wrapping_sub(n as u32);
        let Some(a) = &mut c.active else { return };
        a.left -= n as u32;
        if a.left == 0 {
            let (next, flags) = (a.next, a.flags);
            self.complete(ctx, ch, next, flags);
        }
    }

    /// Makes sure `ch` has a buffer to work on, following the chain if needed.
    fn load(&mut self, ctx: &Ctx, ch: usize, fuel: &mut u32) -> bool {
        while self.runnable(ch) {
            if self.channels[ch].active.is_some() { return true }
            if *fuel == 0 { return false }
            *fuel = fuel.saturating_sub(DESCRIPTOR_COST);
            let mut raw = [0; 32];
            if !ctx.ram.read(self.channels[ch].descriptor, &mut raw) {
                self.fail(ctx, ch, Fault::Descriptor);
                return false;
            }
            let word = |i: usize| u32::from_le_bytes([raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]);
            let (next, flags, address, len) = (word(0), word(4), word(8), word(12));
            let filter = (self.channels[ch].control >> 8 & 0xff) as usize;
            match flags & 0xf {
                0 => {
                    self.channels[ch].state = State::Idle;
                    return false;
                }
                2 => {
                    let Some(f) = self.aes.owned(filter, ch) else {
                        self.fail(ctx, ch, Fault::Aes);
                        return false;
                    };
                    f.iv = std::array::from_fn(|i| word(16 + 4 * i));
                    self.complete(ctx, ch, next, flags);
                }
                3 => {
                    if len == 0 || ctx.ram.offset(address, len).is_none() {
                        self.fail(ctx, ch, Fault::Buffer);
                        return false;
                    }
                    if flags & USE_AES != 0 {
                        if !self.aes.prepare(filter, ch, flags & RESTART_AES != 0, &mut self.diagnostics) {
                            self.fail(ctx, ch, Fault::Aes);
                            return false;
                        }
                        if flags & RESTART_AES != 0 {
                            let p = &mut self.pipes[ch];
                            p.end = p.ready;
                        }
                    }
                    let c = &mut self.channels[ch];
                    c.memory = address;
                    c.active = Some(Active { next, flags, left: len });
                }
                _ => {
                    self.fail(ctx, ch, Fault::Command);
                    return false;
                }
            }
        }
        false
    }

    /// Runs one channel (or the memory-to-memory pair) until it blocks or its slice ends, and
    /// returns when it wants to run again.
    fn run(&mut self, ctx: &Ctx, ch: usize) -> Option<u64> {
        let c = &self.channels[ch];
        let paired = c.control & MEMORY_TO_MEMORY != 0;
        if paired && ch > SINK {
            self.fail(ctx, ch, Fault::Command);
            return None;
        }
        let (fifo, width) = (c.fifo, 1usize << (c.config >> 2 & 3).min(2));
        // `src`/`dst` are the ends that walk descriptors; `None` is the peripheral.
        let (src, dst) = match (paired, c.config & TO_DEVICE != 0) {
            (true, _) => (Some(SOURCE), Some(SINK)),
            (_, true) => (Some(ch), None),
            (_, false) => (None, Some(ch)),
        };
        // The channel whose flags and filter apply also owns the pipe.
        let owner = if paired { SOURCE } else { ch };
        let port = self.ports.iter().position(|(at, _)| *at == fifo);
        if !paired && port.is_none() {
            if self.diagnostics.unclaimed.len() < 64 { self.diagnostics.unclaimed.insert(fifo); }
            return None;
        }
        let mut fuel = SLICE;
        let mut retry = None;
        loop {
            // Both ends look at their next descriptor even when only one can move, so an end that
            // has finished reaches its stop command and reads as idle.
            let source_ready = src.is_none_or(|s| self.load(ctx, s, &mut fuel));
            let sink_ready = dst.is_none_or(|d| self.load(ctx, d, &mut fuel));
            if !sink_ready { break }
            let (pos, ready) = (self.pipes[owner].pos, self.pipes[owner].ready);
            if pos < ready {
                let mut n = ready - pos;
                if let Some(d) = dst {
                    n = n.min(self.channels[d].left());
                    if !ctx.ram.write(self.channels[d].memory, &self.pipes[owner].buf[pos..pos + n]) {
                        self.fail(ctx, d, Fault::Buffer);
                        break;
                    }
                    self.advance(ctx, d, n);
                } else if let Some(p) = port {
                    self.ports[p].1.transmit(ctx, fifo, &self.pipes[owner].buf[pos..ready]);
                }
                self.pipes[owner].pos += n;
                continue;
            }
            if fuel == 0 || !source_ready { break }
            let filtered = self.channels[owner].flags() & USE_AES != 0;
            let held = self.pipes[owner].compact();
            if held > 0 && !filtered {
                self.fail(ctx, owner, Fault::Aes);
                break;
            }
            let mut n = (CHUNK - held).min(self.channels[owner].left());
            if let Some(p) = port.filter(|_| !paired) {
                // A buffer may end inside an AES block; the block still has to come in whole.
                if src.is_none() && filtered { n = n.max(16 - held) }
                let unit = width.min(n);
                let port = &mut self.ports[p].1;
                let level = if src.is_none() { port.available(ctx, fifo) } else { port.room(ctx, fifo).saturating_sub(held) };
                n = n.min(level);
                n -= n % unit;
                if n == 0 {
                    retry = port.retry_at(ctx, fifo);
                    break;
                }
            }
            let end = held + n;
            let into = &mut self.pipes[owner].buf[held..end];
            if let Some(s) = src {
                if !ctx.ram.read(self.channels[s].memory, into) {
                    self.fail(ctx, s, Fault::Buffer);
                    break;
                }
            } else if let Some(p) = port {
                self.ports[p].1.receive(ctx, fifo, into);
            }
            let whole = if filtered { end - end % 16 } else { end };
            if filtered {
                let filter = (self.channels[owner].control >> 8 & 0xff) as usize;
                self.aes.crypt(filter, &mut self.pipes[owner].buf[..whole]);
            }
            let pipe = &mut self.pipes[owner];
            (pipe.ready, pipe.end) = (whole, end);
            if let Some(s) = src { self.advance(ctx, s, n) }
            fuel = fuel.saturating_sub(n as u32);
        }
        if fuel == 0 { Some(ctx.now + SLICE_TICKS) } else { retry }
    }

    fn pump(&mut self, ctx: &Ctx) {
        let mut deadline = None;
        for ch in 1..CHANNELS {
            if !self.runnable(ch) { continue }
            let again = self.run(ctx, ch);
            deadline = [deadline, again].into_iter().flatten().min();
        }
        self.deadline = deadline;
    }

    fn write_control(&mut self, ctx: &Ctx, ch: usize, value: u32) {
        let c = &mut self.channels[ch];
        c.pending &= !value;
        c.control = value & CONTROL_MASK;
        if value & ABORT != 0 {
            // CAR, MAR and DBR stay: the driver reads the residue from them after an abort.
            c.state = State::Stopped;
            c.active = None;
        } else if value & RUN != 0 && c.state != State::Running {
            c.state = State::Running;
            c.fault = Fault::None;
        }
        self.update_irq(ctx, ch);
        self.pump(ctx);
    }

    fn read_word(&mut self, offset: u32) -> u32 {
        if let Some(at) = offset.checked_sub(AES_OFFSET) {
            if let Some(v) = self.aes.read(at) { return v }
        } else if offset < 0x1000 {
            match offset {
                0x00 | 0x10 => return self.clocks as u32,
                0x04 | 0x14 => return (self.clocks >> 32) as u32,
                0x08 | 0x0c => return 0,
                _ => {}
            }
        } else if let Some(c) = self.channels.get(offset as usize >> 12) {
            match offset & 0xfff {
                0x00 => {
                    let paused = if c.control & PAUSE != 0 { PAUSED } else { 0 };
                    let run = if c.state == State::Running { RUN } else { 0 };
                    return c.control | c.pending | (c.state as u32) << STATE_SHIFT | paused | run;
                }
                0x04 => return c.config,
                0x08 => return c.fifo,
                0x0c => return c.remaining,
                0x10 => return c.memory,
                // Data is in memory before CAR moves on, so there is no early completion.
                0x14 | 0x20 => return c.descriptor,
                0x18 => return c.fault as u32,
                _ => {}
            }
        }
        if mapped(offset) { *self.diagnostics.unmodelled.entry(offset).or_insert(0) } else { 0 }
    }

    fn write_word(&mut self, ctx: &Ctx, offset: u32, value: u32) {
        if let Some(at) = offset.checked_sub(AES_OFFSET) {
            if self.aes.write(at, value) { return }
        } else if offset < 0x1000 {
            let bits = u64::from(value) << (offset % 8 * 8);
            match offset {
                0x00 | 0x04 => {
                    self.clocks |= bits;
                    return self.pump(ctx);
                }
                0x08 | 0x0c => {
                    self.clocks &= !bits;
                    return;
                }
                _ => {}
            }
        } else if (offset as usize >> 12) < CHANNELS {
            let ch = offset as usize >> 12;
            let c = &mut self.channels[ch];
            match offset & 0xfff {
                0x00 => return self.write_control(ctx, ch, value),
                0x04 => return c.config = value,
                0x08 => return c.fifo = value,
                0x0c => {
                    c.remaining = value;
                    // The byte count is set once per request, on either end of a pair by itself.
                    // Anything still in the pipe belongs to a request that was cut short.
                    if ch != SINK { self.pipes[ch].clear() }
                    return;
                }
                0x10 => return c.memory = value,
                0x14 => return c.descriptor = value,
                0x18 | 0x20 => return,
                _ => {}
            }
        }
        if mapped(offset) { self.diagnostics.unmodelled.insert(offset, value); }
    }
}

/// The two register blocks of the device tree; the space between them is empty.
fn mapped(offset: u32) -> bool { offset < 0x2_d000 || (AES_OFFSET..SIZE).contains(&offset) }

impl Device for Cdma {
    fn read(&mut self, _ctx: &Ctx, offset: u32, size: Size) -> u32 {
        let word = self.read_word(offset & !3);
        match size {
            Size::Word => word,
            Size::Half => word >> (8 * (offset & 2)) & 0xffff,
            Size::Byte => word >> (8 * (offset & 3)) & 0xff,
        }
    }
    /// The drivers only use words; narrower writes are recorded and otherwise ignored.
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        if size == Size::Word && offset % 4 == 0 { self.write_word(ctx, offset, value) }
        else if mapped(offset) { self.diagnostics.unmodelled.insert(offset, value); }
    }
    fn deadline(&self) -> Option<u64> { self.deadline }
    fn tick(&mut self, ctx: &Ctx) { self.pump(ctx) }
}

/// Stand-in for the fused UID (index 0) and GID (1..=7) keys. These are fixed made-up values: no
/// device key is known or used, and nothing encrypted for a real device can be decrypted.
fn fused_key(index: u32) -> [u8; 32] {
    let mut key = *b"synthetic fused key, not Apple's";
    key[0] ^= index as u8;
    key
}

// Filter control register.
const FILTER_MASKED: u32 = 1 << 1;
const FILTER_ENCRYPT: u32 = 1 << 16;
const FILTER_CBC: u32 = 1 << 17;
const FILTER_SOFTWARE_KEY: u32 = 1 << 20;

#[derive(Default)]
struct Filter { control: u32, iv: [u32; 4], key: [u32; 8], chain: [u8; 16], cipher: Option<Aes> }

/// Registers of the AES block, relative to `AES_OFFSET`:
///   +0x000 hardware keys disabled until reset   +0x010 key mask
///   +0x0fc key slot flags: enable, and two lock bytes   +0x100 eight 32-byte key slots
///   +0x400 key generator: seed, +0x420 configuration, count, control, busy, +0x430 status
///   N * 0x1000 filter N (1..=8): +0x00 control, +0x10 IV, +0x20 key
/// Key select values: 0 UID, 1..=7 GID, 8..=15 key slots.
#[derive(Default)]
struct Engine {
    disabled: u32,
    mask: [u32; 8],
    slot_flags: u32,
    slots: [[u32; 8]; 8],
    seed: [u32; 8],
    generator: [u32; 2],
    generator_locked: bool,
    generator_status: u32,
    filters: [Filter; 8],
}

impl Engine {
    fn owned(&mut self, filter: usize, ch: usize) -> Option<&mut Filter> {
        self.filters.get_mut(filter.checked_sub(1)?).filter(|f| f.control >> 8 & 0xff == ch as u32)
    }

    fn prepare(&mut self, filter: usize, ch: usize, restart: bool, diagnostics: &mut Diagnostics) -> bool {
        let (disabled, mask, slots) = (self.disabled, self.mask, self.slots);
        let Some(f) = self.owned(filter, ch) else { return false };
        if restart {
            for (b, w) in f.chain.chunks_exact_mut(4).zip(f.iv) { b.copy_from_slice(&w.to_le_bytes()) }
        }
        if f.cipher.is_some() { return true }
        let len = match f.control >> 18 & 3 { 0 => 16, 1 => 24, 2 => 32, _ => return false };
        let select = f.control >> 21 & 15;
        let mut key = if f.control & FILTER_SOFTWARE_KEY != 0 { bytes(f.key) } else if select >= 8 {
            bytes(slots[select as usize - 8])
        } else if disabled >> select & 1 != 0 {
            return false;
        } else {
            diagnostics.synthetic_keys |= 1 << select;
            fused_key(select)
        };
        if f.control & FILTER_MASKED != 0 {
            diagnostics.masked_key |= mask != [0; 8];
            for (k, m) in key.iter_mut().zip(bytes(mask)) { *k ^= m }
        }
        f.cipher = Aes::new(&key[..len]);
        f.cipher.is_some()
    }

    /// `prepare` has succeeded for `filter`; `data` is whole blocks.
    fn crypt(&mut self, filter: usize, data: &mut [u8]) {
        let Some(f) = filter.checked_sub(1).and_then(|i| self.filters.get_mut(i)) else { return };
        let Some(cipher) = &f.cipher else { return };
        let (encrypt, cbc) = (f.control & FILTER_ENCRYPT != 0, f.control & FILTER_CBC != 0);
        for block in data.as_chunks_mut::<16>().0 {
            match (encrypt, cbc) {
                (true, false) => cipher.encrypt(block),
                (false, false) => cipher.decrypt(block),
                (true, true) => {
                    xor(block, &f.chain);
                    cipher.encrypt(block);
                    f.chain = *block;
                }
                (false, true) => {
                    let input = *block;
                    cipher.decrypt(block);
                    xor(block, &f.chain);
                    f.chain = input;
                }
            }
        }
    }

    /// The real generator derives a per-device key; this one only keeps the interface and gives
    /// a repeatable result that depends on seed, configuration and count.
    fn generate(&mut self) {
        if self.generator_locked {
            self.generator_status |= 2;
            return;
        }
        let Some(cipher) = Aes::new(&fused_key(0)) else { return };
        let mut out = bytes(self.seed);
        let mut chain = [0; 16];
        for (b, w) in chain.chunks_exact_mut(4).zip(self.generator) { b.copy_from_slice(&w.to_le_bytes()) }
        for block in out.as_chunks_mut::<16>().0 {
            xor(block, &chain);
            cipher.encrypt(block);
            chain = *block;
        }
        self.slots[7] = std::array::from_fn(|i| u32::from_le_bytes([out[4 * i], out[4 * i + 1], out[4 * i + 2], out[4 * i + 3]]));
        self.generator_status |= 1;
        self.forget_ciphers();
    }

    fn forget_ciphers(&mut self) { for f in &mut self.filters { f.cipher = None } }

    fn read(&self, at: u32) -> Option<u32> {
        let i = (at & 0x1f) as usize / 4;
        Some(match at {
            0x000 => self.disabled,
            0x010..=0x02c => self.mask[(at as usize - 0x10) / 4],
            0x0fc => self.slot_flags,
            // Key slots do not read back.
            0x100..=0x1fc => 0,
            0x400..=0x41c => self.seed[i],
            0x420 | 0x424 => self.generator[i],
            0x428 => u32::from(self.generator_locked) << 1,
            0x42c => 0,
            0x430 => self.generator_status,
            0x1000.. => {
                let f = self.filters.get((at as usize >> 12) - 1)?;
                match at & 0xfff {
                    0x00 => f.control,
                    0x10..=0x1c => f.iv[i - 4],
                    0x20..=0x3c => f.key[i],
                    _ => return None,
                }
            }
            _ => return None,
        })
    }

    /// Returns whether the register has a model.
    fn write(&mut self, at: u32, value: u32) -> bool {
        let i = (at & 0x1f) as usize / 4;
        match at {
            0x000 => self.disabled |= value,
            0x010..=0x02c => self.mask[(at as usize - 0x10) / 4] = value,
            0x0fc => {
                self.slot_flags = value | self.slot_flags & 0xff_ff00;
                return true;
            }
            0x100..=0x1fc => {
                let slot = (at as usize - 0x100) / 32;
                if self.slot_flags & 0x1_0100 << slot != 0 { return true }
                self.slots[slot][i] = value;
            }
            0x400..=0x41c => self.seed[i] = value,
            0x420 | 0x424 => self.generator[i] = value,
            0x428 => {
                self.generator_locked |= value & 2 != 0;
                if value & 1 != 0 { self.generate() }
                return true;
            }
            0x42c => return true,
            0x430 => {
                self.generator_status &= !value;
                return true;
            }
            0x1000.. => {
                let Some(f) = self.filters.get_mut((at as usize >> 12) - 1) else { return false };
                match at & 0xfff {
                    0x00 => f.control = value,
                    0x10..=0x1c => {
                        f.iv[i - 4] = value;
                        return true;
                    }
                    0x20..=0x3c => f.key[i] = value,
                    _ => return false,
                }
                f.cipher = None;
                return true;
            }
            _ => return false,
        }
        self.forget_ciphers();
        true
    }
}

fn bytes(words: [u32; 8]) -> [u8; 32] {
    let mut out = [0; 32];
    for (b, w) in out.chunks_exact_mut(4).zip(words) { b.copy_from_slice(&w.to_le_bytes()) }
    out
}
fn xor(block: &mut [u8; 16], with: &[u8; 16]) { for (b, w) in block.iter_mut().zip(with) { *b ^= w } }

const fn double(x: u8) -> u8 { x << 1 ^ if x & 0x80 != 0 { 0x1b } else { 0 } }

struct Tables { sbox: [u8; 256], inverse: [u8; 256], encrypt: [u32; 256], decrypt: [u32; 256] }

static TABLES: Tables = tables();

/// Substitution boxes from the field definition, and per-byte round tables for a little-endian
/// column whose first byte is the input; the other rows are rotations.
const fn tables() -> Tables {
    // Powers of the generator 3; the inverse of g^i is g^(255 - i).
    let mut power = [0u8; 256];
    let mut x = 1u8;
    let mut i = 0;
    while i < 256 {
        power[i] = x;
        x ^= double(x);
        i += 1;
    }
    let mut t = Tables { sbox: [0; 256], inverse: [0; 256], encrypt: [0; 256], decrypt: [0; 256] };
    t.sbox[0] = 0x63;
    i = 0;
    while i < 255 {
        let v = power[255 - i];
        t.sbox[power[i] as usize] = v ^ v.rotate_left(1) ^ v.rotate_left(2) ^ v.rotate_left(3) ^ v.rotate_left(4) ^ 0x63;
        i += 1;
    }
    i = 0;
    while i < 256 {
        let s = t.sbox[i];
        t.inverse[s as usize] = i as u8;
        t.encrypt[i] = u32::from_le_bytes([double(s), s, s, double(s) ^ s]);
        let (b, i2) = (i as u8, double(i as u8));
        let i4 = double(i2);
        let i8 = double(i4);
        t.decrypt[s as usize] = u32::from_le_bytes([i8 ^ i4 ^ i2, i8 ^ b, i8 ^ i4 ^ b, i8 ^ i2 ^ b]);
        i += 1;
    }
    t
}

/// AES block cipher with a 128, 192 or 256-bit key.
pub struct Aes { encrypt: [u32; 60], decrypt: [u32; 60], rounds: usize }

impl Aes {
    pub fn new(key: &[u8]) -> Option<Self> {
        if !matches!(key.len(), 16 | 24 | 32) { return None }
        let (t, n) = (&TABLES, key.len() / 4);
        let rounds = n + 6;
        let sub = |w: u32| u32::from_le_bytes(w.to_le_bytes().map(|b| t.sbox[b as usize]));
        let mut encrypt = [0; 60];
        for (w, b) in encrypt.iter_mut().zip(key.chunks_exact(4)) { *w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) }
        let mut constant = 1;
        for i in n..4 * (rounds + 1) {
            let mut w = encrypt[i - 1];
            if i % n == 0 {
                w = sub(w.rotate_right(8)) ^ u32::from(constant);
                constant = double(constant);
            } else if n == 8 && i % n == 4 {
                w = sub(w);
            }
            encrypt[i] = encrypt[i - n] ^ w;
        }
        // Equivalent inverse cipher: rounds reversed, inner round keys through the column mix.
        let mut decrypt = [0; 60];
        for round in 0..=rounds {
            for c in 0..4 {
                let w = encrypt[4 * (rounds - round) + c];
                decrypt[4 * round + c] = if round == 0 || round == rounds { w } else {
                    let [a, b, c, d] = sub(w).to_le_bytes().map(|b| t.decrypt[b as usize]);
                    a ^ b.rotate_left(8) ^ c.rotate_left(16) ^ d.rotate_left(24)
                };
            }
        }
        Some(Self { encrypt, decrypt, rounds })
    }

    pub fn encrypt(&self, block: &mut [u8; 16]) { self.apply(block, &self.encrypt, &TABLES.encrypt, &TABLES.sbox, 1) }
    pub fn decrypt(&self, block: &mut [u8; 16]) { self.apply(block, &self.decrypt, &TABLES.decrypt, &TABLES.inverse, 3) }

    /// `step` is the column distance row 1 is shifted by: 1 to encrypt, 3 (that is, -1) to decrypt.
    #[inline(always)]
    fn apply(&self, block: &mut [u8; 16], keys: &[u32; 60], table: &[u32; 256], last: &[u8; 256], step: usize) {
        let mut s: [u32; 4] = std::array::from_fn(|c| {
            u32::from_le_bytes([block[4 * c], block[4 * c + 1], block[4 * c + 2], block[4 * c + 3]]) ^ keys[c]
        });
        let byte = |s: &[u32; 4], c: usize, row: usize| (s[(c + row * step) & 3] >> (8 * row) & 0xff) as usize;
        for round in 1..self.rounds {
            s = std::array::from_fn(|c| {
                table[byte(&s, c, 0)] ^ table[byte(&s, c, 1)].rotate_left(8) ^ table[byte(&s, c, 2)].rotate_left(16)
                    ^ table[byte(&s, c, 3)].rotate_left(24) ^ keys[4 * round + c]
            });
        }
        for c in 0..4 {
            let w = u32::from_le_bytes(std::array::from_fn(|row| last[byte(&s, c, row)])) ^ keys[4 * self.rounds + c];
            block[4 * c..4 * c + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{DRAM_BASE, IrqLines, Ram};
    use std::collections::VecDeque;

    fn unhex(s: &str) -> Vec<u8> { (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect() }

    const FIFO: u32 = 0x3210_0020;
    const PLAIN: &str = "6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e5130c81c46a35ce411e5fbc1191a0a52eff69f2445df4f9b17ad2b417be66c3710";
    const IV: &str = "000102030405060708090a0b0c0d0e0f";
    /// NIST SP 800-38A: key, ECB and CBC ciphertext of `PLAIN`.
    const NIST: [(&str, &str, &str); 3] = [
        ("2b7e151628aed2a6abf7158809cf4f3c",
         "3ad77bb40d7a3660a89ecaf32466ef97f5d3d58503b9699de785895a96fdbaaf43b1cd7f598ece23881b00e3ed0306887b0c785e27e8ad3f8223207104725dd4",
         "7649abac8119b246cee98e9b12e9197d5086cb9b507219ee95db113a917678b273bed6b8e3c1743b7116e69e222295163ff1caa1681fac09120eca307586e1a7"),
        ("8e73b0f7da0e6452c810f32b809079e562f8ead2522c6b7b",
         "bd334f1d6e45f25ff712a214571fa5cc974104846d0ad3ad7734ecb3ecee4eefef7afd2270e2e60adce0ba2face6444e9a4b41ba738d6c72fb16691603c18e0e",
         "4f021db243bc633d7178183a9fa071e8b4d9ada9ad7dedf4e5e738763f69145a571b242012fb7ae07fa9baac3df102e008b0e27988598881d920a9e64f5615cd"),
        ("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4",
         "f3eed1bdb5d2a03c064b5a7e3db181f8591ccb10d410ed26dc5ba74a31362870b6ed21b99ca6f4f9f153e7b1beafed1d23304b7a39f9f3ff067d8d8f9e24ecc7",
         "f58c4c04d6e5f1ba779eabfb5f7bfbd69cfc4e967edb808d679f777bc6702c7d39f23369a9d9bacfa530e26304231461b2eb05e2c39be9fcda6c19078c6a9d1b"),
    ];

    /// A peripheral with one FIFO that takes `room` bytes and gives what is in `data`.
    #[derive(Default)]
    struct Fifo { data: VecDeque<u8>, sent: Vec<u8>, room: usize }
    impl DmaPort for Fifo {
        fn available(&mut self, _: &Ctx, _: u32) -> usize { self.data.len() }
        fn receive(&mut self, _: &Ctx, _: u32, out: &mut [u8]) { for b in out { *b = self.data.pop_front().unwrap() } }
        fn room(&mut self, _: &Ctx, _: u32) -> usize { self.room }
        fn transmit(&mut self, _: &Ctx, _: u32, data: &[u8]) {
            self.room -= data.len();
            self.sent.extend_from_slice(data);
        }
    }

    struct Rig { ram: Ram, irq: IrqLines, now: u64, dma: Cdma }
    impl Rig {
        fn new() -> Self {
            let mut rig = Self { ram: Ram::new(0x20_0000), irq: IrqLines::default(), now: 0, dma: Cdma::new() };
            rig.set(0, !0);
            rig.set(4, !0);
            rig
        }
        fn set(&mut self, offset: u32, value: u32) {
            self.dma.write(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word, value);
        }
        fn get(&mut self, offset: u32) -> u32 {
            self.dma.read(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word)
        }
        fn tick(&mut self) {
            self.now = self.dma.deadline().expect("nothing scheduled");
            self.dma.tick(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now });
        }
        fn irq(&self, ch: usize) -> bool { let n = IRQ_BASE + ch; self.irq.word(n / 32) >> (n % 32) & 1 != 0 }
        fn descriptor(&self, at: u32, words: [u32; 4]) {
            for (i, w) in words.into_iter().enumerate() { assert!(self.ram.write_u32(at + 4 * i as u32, w)) }
        }
        /// Writes consecutive descriptors ending in a stop command, the way both drivers do.
        fn chain(&self, at: u32, items: &[(u32, u32, u32)]) {
            for (i, &(flags, address, len)) in items.iter().enumerate() {
                let here = at + 32 * i as u32;
                self.descriptor(here, [here + 32, flags, address, len]);
            }
            self.descriptor(at + 32 * items.len() as u32, [0; 4]);
        }
        fn bytes(&self, at: u32, n: usize) -> Vec<u8> {
            let mut v = vec![0; n];
            assert!(self.ram.read(at, &mut v));
            v
        }
        fn start(&mut self, ch: u32, config: u32, chain: u32, len: u32, control: u32) {
            let base = ch * 0x1000;
            self.set(base, 2);
            self.set(base + 4, config);
            self.set(base + 8, FIFO);
            self.set(base + 0xc, len);
            self.set(base + 0x14, chain);
            self.set(base, control);
        }
        fn filter(&mut self, n: u32, control: u32, key: &[u8], iv: &[u8]) {
            let base = AES_OFFSET + n * 0x1000;
            self.set(base, control);
            for (at, b) in [(0x10, iv), (0x20, key)] {
                for (i, w) in b.chunks(4).enumerate() { self.set(base + at + 4 * i as u32, u32::from_le_bytes(w.try_into().unwrap())) }
            }
        }
        /// The kernel's order: prepare both channels, then set the run bits, source first.
        fn copy(&mut self, source: u32, sink: u32, len: u32) {
            for (ch, chain, control) in [(1, source, 0x188), (2, sink, 0x88)] {
                self.set(ch * 0x1000, 2);
                self.set(ch * 0x1000 + 0x14, chain);
                self.set(ch * 0x1000, control);
                self.set(ch * 0x1000 + 0xc, len);
            }
            for ch in [0x1000, 0x2000] {
                let control = self.get(ch);
                self.set(ch, control | 1);
            }
        }
    }

    const A: u32 = DRAM_BASE;
    const B: u32 = DRAM_BASE + 0x1000;
    const DATA: u32 = DRAM_BASE + 0x1_0000;
    const OUT: u32 = DRAM_BASE + 0x10_0000;

    #[test]
    fn fips_197_examples() {
        for (key, want) in [(16, "69c4e0d86a7b0430d8cdb78070b4c55a"), (24, "dda97ca4864cdfe06eaf70a0ec0d7191"), (32, "8ea2b7ca516745bfeafc49904b496089")] {
            let key: Vec<u8> = (0..key).collect();
            let plain: [u8; 16] = std::array::from_fn(|i| 0x11 * i as u8);
            let aes = Aes::new(&key).unwrap();
            let mut block = plain;
            aes.encrypt(&mut block);
            assert_eq!(block.to_vec(), unhex(want));
            aes.decrypt(&mut block);
            assert_eq!(block, plain);
        }
        assert!(Aes::new(&[0; 20]).is_none());
    }

    #[test]
    fn nist_vectors_through_the_channels() {
        for (i, (key, ecb, cbc)) in NIST.into_iter().enumerate() {
            for (mode, cipher) in [(0, ecb), (FILTER_CBC, cbc)] {
                for (direction, input, output) in [(FILTER_ENCRYPT, PLAIN, cipher), (0, cipher, PLAIN)] {
                    let mut rig = Rig::new();
                    rig.filter(1, 0x10_0100 | (i as u32) << 18 | mode | direction, &unhex(key), &unhex(IV));
                    // Buffers split inside AES blocks, differently on each side.
                    assert!(rig.ram.write(DATA + 1, &unhex(input)));
                    rig.chain(A, &[(0x3_0003, DATA + 1, 5), (0x1_0003, DATA + 6, 30), (0x1_0103, DATA + 36, 29)]);
                    rig.chain(B, &[(3, OUT, 23), (0x103, OUT + 0x100, 41)]);
                    rig.copy(A, B, 64);
                    let mut got = rig.bytes(OUT, 23);
                    got.extend(rig.bytes(OUT + 0x100, 41));
                    assert_eq!(got, unhex(output));
                    for ch in [1, 2] {
                        assert!(rig.irq(ch as usize));
                        let status = rig.get(ch * 0x1000);
                        assert_eq!(status & 0x3f_0000, 0x8_0000, "completion only, idle");
                        rig.set(ch * 0x1000, status);
                        assert!(!rig.irq(ch as usize));
                        assert_eq!(rig.get(ch * 0x1000 + 0xc), 0);
                    }
                }
            }
        }
    }

    #[test]
    fn a_long_request_keeps_its_cbc_chain_across_batches() {
        let mut rig = Rig::new();
        let (key, cbc) = (unhex(NIST[0].0), unhex(NIST[0].2));
        rig.filter(1, 0x13_0100, &key, &unhex(IV));
        assert!(rig.ram.write(DATA, &unhex(PLAIN)));
        rig.chain(A, &[(0x3_0103, DATA, 40)]);
        rig.chain(B, &[(0x103, OUT, 64)]);
        rig.copy(A, B, 64);
        assert!(rig.irq(1) && !rig.irq(2));
        // The interrupt handler reprograms the source without touching the byte count.
        rig.chain(A, &[(0x1_0103, DATA + 40, 24)]);
        for (offset, v) in [(0x1000, 0x8_0188), (0x1000, 2), (0x1014, A), (0x1000, 0x188), (0x1000, 0x189)] { rig.set(offset, v) }
        assert_eq!(rig.bytes(OUT, 64), cbc);
        assert!(rig.irq(2));

        // The other way round: the sink's batch ends first, inside an AES block.
        rig.chain(A, &[(0x3_0103, DATA, 64)]);
        rig.chain(B, &[(0x103, OUT + 0x100, 24)]);
        rig.copy(A, B, 64);
        assert!(!rig.irq(1) || rig.get(0x1000) & 0x3_0000 == 0, "a finished source is idle");
        rig.chain(B, &[(0x103, OUT + 0x118, 40)]);
        for (offset, v) in [(0x2000, 0x8_0088), (0x2000, 2), (0x2014, B), (0x2000, 0x88), (0x2000, 0x89)] { rig.set(offset, v) }
        assert_eq!(rig.bytes(OUT + 0x100, 64), cbc);
        assert_eq!(rig.get(0x1000) & 0x3f_0000, 0x8_0000);
    }

    #[test]
    fn hardware_keys_are_synthetic_and_can_be_disabled() {
        let mut rig = Rig::new();
        rig.filter(1, 0x3_0100, &[], &[0; 16]);
        rig.chain(A, &[(0x3_0103, DATA, 16)]);
        rig.chain(B, &[(0x103, OUT, 16)]);
        rig.copy(A, B, 16);
        let mut want = [0; 16];
        Aes::new(&fused_key(0)[..16]).unwrap().encrypt(&mut want);
        assert_eq!(rig.bytes(OUT, 16), want);
        assert_eq!(rig.dma.diagnostics().synthetic_keys, 1);
        rig.set(AES_OFFSET, 1);
        rig.copy(A, B, 16);
        assert_eq!(rig.get(0x1018), Fault::Aes as u32);
        rig.set(AES_OFFSET, 0);
        assert_eq!(rig.get(AES_OFFSET), 1, "stays disabled");
    }

    #[test]
    fn locked_key_slots_keep_their_value() {
        let mut rig = Rig::new();
        let key = unhex(NIST[2].0);
        let load = |rig: &mut Rig, key: &[u8]| for (i, w) in key.chunks(4).enumerate() {
            rig.set(AES_OFFSET + 0x140 + 4 * i as u32, u32::from_le_bytes(w.try_into().unwrap()));
        };
        load(&mut rig, &key);
        rig.set(AES_OFFSET + 0xfc, 0x404);
        load(&mut rig, &[0; 32]);
        rig.filter(1, 10 << 21 | 0x9_0100, &[], &[0; 16]);
        assert!(rig.ram.write(DATA, &unhex(PLAIN)));
        rig.chain(A, &[(0x3_0103, DATA, 64)]);
        rig.chain(B, &[(0x103, OUT, 64)]);
        rig.copy(A, B, 64);
        assert_eq!(rig.bytes(OUT, 64), unhex(NIST[2].1));
    }

    #[test]
    fn peripheral_transfers_follow_the_request_line() {
        let mut rig = Rig::new();
        let port = Arc::new(Mutex::new(Fifo { room: 5, ..Fifo::default() }));
        rig.dma.attach(FIFO, Box::new(port.clone()));
        assert!(rig.ram.write(DATA, b"0123456789"));
        rig.chain(A, &[(0x3, DATA, 4), (0x303, DATA + 4, 6)]);
        rig.start(0x11, 0x2_0082, A, 0, 0x19);
        assert_eq!(port.lock().unwrap().sent, b"01234");
        assert_eq!((rig.get(0x1_1014), rig.get(0x1_1010)), (A + 32, DATA + 5));
        assert_eq!(rig.get(0x1_100c), 5u32.wrapping_neg());
        assert!(!rig.irq(0x11));
        rig.tick();
        assert_eq!(port.lock().unwrap().sent.len(), 5);
        port.lock().unwrap().room = 100;
        rig.tick();
        assert_eq!(port.lock().unwrap().sent, b"0123456789");
        assert!(rig.irq(0x11));
        assert_eq!(rig.get(0x1_1000) & 0x3f_0000, 0x18_0000);
        assert_eq!(rig.dma.deadline(), None);

        // The driver appends by overwriting the old terminator and setting the run bit again.
        let end = rig.get(0x1_1014);
        rig.descriptor(end + 32, [0; 4]);
        rig.descriptor(end, [end + 32, 0x303, DATA, 3]);
        rig.set(0x1_1000, 0x18_0019);
        assert_eq!(port.lock().unwrap().sent, b"0123456789012");
    }

    #[test]
    fn device_to_memory_moves_whole_fifo_words() {
        let mut rig = Rig::new();
        let port = Arc::new(Mutex::new(Fifo { data: (0..7).collect(), ..Fifo::default() }));
        rig.dma.attach(FIFO, Box::new(port.clone()));
        rig.chain(A, &[(0x103, DATA, 8)]);
        rig.start(5, 8, A, 8, 0x1c_0009);
        assert_eq!(rig.get(0x500c), 4);
        port.lock().unwrap().data.push_back(7);
        rig.tick();
        assert_eq!(rig.bytes(DATA, 8), (0..8).collect::<Vec<u8>>());
        assert_eq!(rig.get(0x5000) & 0x3f_0000, 0x8_0000);
    }

    #[test]
    fn iv_descriptors_restart_the_chain_for_each_sector() {
        let mut rig = Rig::new();
        let port = Arc::new(Mutex::new(Fifo::default()));
        rig.dma.attach(FIFO, Box::new(port.clone()));
        let sector = unhex(NIST[0].2);
        port.lock().unwrap().data.extend(sector.iter().chain(&sector));
        rig.filter(2, 0x12_0500, &unhex(NIST[0].0), &[0; 16]);
        rig.chain(A, &[(2, 0, 0), (0x3_0003, DATA, 50), (0x1_0003, DATA + 50, 14), (2, 0, 0), (0x3_0103, DATA + 64, 64)]);
        for at in [A, A + 96] { assert!(rig.ram.write(at + 16, &unhex(IV))) }
        rig.start(5, 8, A, 128, 0x1c_0209);
        assert_eq!(rig.bytes(DATA, 128), unhex(PLAIN).repeat(2));
        assert!(rig.irq(5));
    }

    #[test]
    fn pause_and_abort_leave_a_readable_position() {
        let mut rig = Rig::new();
        let port = Arc::new(Mutex::new(Fifo { room: 6, ..Fifo::default() }));
        rig.dma.attach(FIFO, Box::new(port.clone()));
        rig.chain(A, &[(0x303, DATA, 16)]);
        rig.start(0x11, 0x82, A, 0, 0x19);
        let control = rig.get(0x1_1000);
        rig.set(0x1_1000, control | 0x24);
        assert_eq!(rig.get(0x1_1000) & 0x23_0000, 0x21_0000);
        port.lock().unwrap().room = 4;
        assert_eq!(rig.dma.deadline(), None);
        rig.set(0x1_1000, control);
        assert_eq!(rig.get(0x1_1010), DATA + 10);
        rig.set(0x1_1000, control | 4);
        rig.set(0x1_1000, 2);
        assert_eq!(rig.get(0x1_1000) & 0x3f_0000, 0x2_0000);
        assert_eq!((rig.get(0x1_1014), rig.get(0x1_1010)), (A, DATA + 10));
        port.lock().unwrap().room = 100;
        rig.dma.tick(&Ctx { ram: &rig.ram, irq: &rig.irq, now: 1 });
        assert_eq!(port.lock().unwrap().sent.len(), 10);
        assert!(!rig.irq(0x11));
    }

    #[test]
    fn bad_descriptors_stop_with_an_error() {
        let end = DRAM_BASE + 0x20_0000;
        for (chain, item, fault) in [
            (0, None, Fault::Descriptor),
            (end - 16, None, Fault::Descriptor),
            (u32::MAX, None, Fault::Descriptor),
            (A, Some([0, 0x107, DATA, 4]), Fault::Command),
            (A, Some([0, 0x103, DATA, 0]), Fault::Buffer),
            (A, Some([0, 0x103, end - 4, 8]), Fault::Buffer),
            (A, Some([0, 0x103, DATA, u32::MAX]), Fault::Buffer),
            (A, Some([0, 0x103, 0x3f10_0000, 4]), Fault::Buffer),
            (A, Some([0, 0x1_0103, DATA, 16]), Fault::Aes),
            (A, Some([0, 0x102, 0, 0]), Fault::Aes),
        ] {
            let mut rig = Rig::new();
            rig.dma.attach(FIFO, Box::new(Fifo { data: vec![1; 64].into(), room: 64, ..Fifo::default() }));
            if let Some(words) = item { rig.descriptor(A, words) }
            for config in [0, 2] {
                rig.start(6, config, chain, 0, 0x1c_0009);
                assert_eq!(rig.get(0x6000) & 0x3f_0000, 0x6_0000, "{fault:?}");
                assert_eq!(rig.get(0x6018), fault as u32);
                assert!(rig.irq(6));
                rig.set(0x6000, 0x4_0000);
                assert!(!rig.irq(6));
            }
            assert_eq!(rig.dma.diagnostics().fault, Some((6, fault, chain)));
        }
    }

    #[test]
    fn cyclic_chains_yield_and_can_be_aborted() {
        // Data in a ring, in both ends of a copy.
        let mut rig = Rig::new();
        rig.descriptor(A, [A, 0x3, DATA, 4]);
        rig.descriptor(B, [B, 0x3, OUT, 4]);
        rig.copy(A, B, 4);
        for _ in 0..3 { rig.tick() }
        for ch in [0x1000, 0x2000] { rig.set(ch, 2) }
        assert_eq!(rig.dma.deadline(), None);

        // IV loads in a ring never reach any data.
        rig.dma.attach(FIFO, Box::new(Fifo::default()));
        rig.filter(3, 0x700, &[], &[]);
        rig.descriptor(A, [A, 2, 0, 0]);
        rig.start(7, 0, A, 0, 0x309);
        for _ in 0..3 { rig.tick() }
        rig.set(0x7000, 2);
        assert_eq!(rig.dma.deadline(), None);
    }

    #[test]
    fn stray_accesses_are_harmless() {
        let mut rig = Rig::new();
        rig.start(8, 0, A, 0, 9);
        assert_eq!(rig.dma.diagnostics().unclaimed.iter().copied().collect::<Vec<_>>(), [FIFO]);
        for offset in (0..SIZE).step_by(0x3fc).chain((AES_OFFSET - 64..SIZE).step_by(4)) {
            let offset = offset & !3;
            rig.set(offset, 0xffff_ffff);
            rig.get(offset);
        }
        assert!(rig.dma.diagnostics().unmodelled.keys().all(|&at| mapped(at)));
        rig.set(0x3024, 7);
        assert_eq!(rig.get(0x3024), 7);
    }

    #[test]
    fn key_generator_finishes_until_locked() {
        let mut rig = Rig::new();
        rig.set(AES_OFFSET + 0x424, 1);
        rig.set(AES_OFFSET + 0x428, 1);
        assert_eq!((rig.get(AES_OFFSET + 0x42c), rig.get(AES_OFFSET + 0x430)), (0, 1));
        rig.set(AES_OFFSET + 0x430, 3);
        rig.set(AES_OFFSET + 0x428, 2);
        rig.set(AES_OFFSET + 0x428, 1);
        assert_eq!(rig.get(AES_OFFSET + 0x430), 2);
    }
}
