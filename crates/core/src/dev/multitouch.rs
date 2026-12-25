//! Touch controller "multi-touch,n41" on SPI1: boot loader, reports and touch frames.
//!
//! Evidence, unless marked otherwise, is the 14G61 software itself: AppleMultitouchN1SPI in the
//! kernel (load address 0x80854000) for both SPI protocols, MultitouchSupport for frame and report
//! layouts, MultitouchHID for the meaning of contact fields. Marked "choice" is what none of them
//! shows, because they ignore it or accept several values.
//!
//! After reset the ROM speaks HBPP: big-endian 16-bit opcodes, 32-bit values with the low half
//! first. A packet is answered by a status word that the next transfer reads:
//!   1aa1 read status   18e1 no operation   19c1 wake   1f01 calibrate
//!   3001 words16 address32 sum16 data... sum32   load memory; 4bc1 means accepted
//!   1e33 address32 mask32 value32 sum16          write a register; 4ad1 means done
//!   1c73 address32 sum16                         read a register
//!   1d53 address32 00010000 sum16                start the firmware
//!
//! The firmware exchanges 16-byte packets whose last two bytes are a little-endian sum of the
//! others. Its answer to a packet comes with the following transfer; when none is due, that is the
//! e1 header, which holds the length of the waiting frame and the last three commands:
//!   e1 header   e2 interface   e3 report length   e4 set report   e6, e7 get short, long report
//!   ea, eb read frame   ee wake
//! A waiting frame holds the attention line low.
use super::{Pins, SpiSlave};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Pad of the device tree's `interrupts`; active low.
pub const ATTENTION: u32 = 0xc9;
/// Pad of `function-reset`; active low.
pub const RESET: u32 = 0x1c07;

pub const SCREEN: (f32, f32) = (640.0, 1136.0);
/// Millimetres / 100. MultitouchSupport's own values for family 0x57.
const SURFACE: (u16, u16) = (5000, 8900);
/// Electrodes, from that library's electrode pitch for the family and the surface size.
const ROWS: u8 = 20;
const COLUMNS: u8 = 10;
const FAMILY: u8 = 0x57;
/// The restore image's firmware for this board is "0x0266.bin".
const FIRMWARE_VERSION: [u8; 2] = [0x02, 0x66];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase { Down, Move, Up, Cancel }

/// A handle; clones share one controller. Give one to [`super::spi::Spi`] and keep one.
#[derive(Clone)]
pub struct Multitouch(Arc<Mutex<Controller>>);

impl Multitouch {
    pub fn new(pins: Arc<dyn Pins>) -> Self {
        pins.drive(ATTENTION, true);
        Self(Arc::new(Mutex::new(Controller::new(pins))))
    }
    fn lock(&self) -> MutexGuard<'_, Controller> { self.0.lock().unwrap_or_else(PoisonError::into_inner) }

    /// A finger event in display pixels at guest time `now`. `id` is the host's name for the finger.
    /// Returns false if the event was ignored: the controller is off or not started, the finger is
    /// unknown, or there is no room for it. An accepted `Down` always gets its `Up` or `Cancel`
    /// through, however late the guest reads.
    pub fn touch(&self, now: u64, id: u32, x: f32, y: f32, phase: Phase) -> bool {
        let mut controller = self.lock();
        controller.sample_reset();
        controller.touch(now, id, x, y, phase)
    }
    /// Looks at the reset pad. The driver only pulls it, without a transfer, when it switches the
    /// controller off; call this now and then so that a waiting frame releases the attention line.
    pub fn poll(&self) { self.lock().sample_reset() }
    /// Loader registers the driver accessed and their values; none has a function here.
    pub fn loader_registers(&self) -> Vec<(u32, u32)> {
        let controller = self.lock();
        controller.memory[..controller.memory_used].to_vec()
    }
    /// Reports the guest asked for that this controller does not have.
    pub fn refused_reports(&self) -> Vec<u8> {
        let refused = self.lock().refused;
        (0..=255u8).filter(|id| refused[*id as usize / 64] >> (id % 64) & 1 != 0).collect()
    }
}

impl SpiSlave for Multitouch {
    fn select(&mut self, active: bool) { if active { self.lock().begin() } }
    fn transfer(&mut self, out: u8) -> u8 { self.lock().transfer(out) }
}

fn sum16(bytes: &[u8]) -> u16 { bytes.iter().fold(0, |s: u16, b| s.wrapping_add((*b).into())) }

// ---- Contacts and frames ----

const FINGERS: usize = 5;
/// Contact stages of MultitouchSupport.
const MAKE: u8 = 3;
const TOUCHING: u8 = 4;
const BREAK: u8 = 5;
const OUT_OF_RANGE: u8 = 7;
/// Finger names by path: index to little finger, then the thumb. MultitouchHID treats 1 to 5 as
/// fingers; which one is which is a choice.
const NAMES: [u8; FINGERS] = [2, 3, 4, 5, 1];
/// A palm. When a touching finger turns into one, MultitouchHID sends the cancel event.
const PALM: u8 = 6;
/// Total signal, in 1/256: 1.0 while touching and less while lifting (choice).
const FULL_SIGNAL: u16 = 0x100;
const LIFTING_SIGNAL: u16 = 0x40;
/// Ellipse axes of a finger tip in mm / 100 (choice), standing upright.
const AXES: (u16, u16) = (700, 600);
const UPRIGHT: u16 = 0x4000;

const FRAME_TYPE: u8 = 0x44;
const FRAME_HEADER: usize = 24;
const CONTACT_BYTES: usize = 30;
const FRAME_MAX: usize = FRAME_HEADER + FINGERS * CONTACT_BYTES;

#[derive(Clone, Copy)]
struct Contact { id: u32, x: i16, y: i16, vx: i16, vy: i16, time: u32, edge: bool }

impl Contact {
    fn at(id: u32, (x, y): (i16, i16), time: u32, edge: bool) -> Self { Self { id, x, y, vx: 0, vy: 0, time, edge } }
    fn move_to(&mut self, (x, y): (i16, i16), time: u32) {
        let elapsed = time.saturating_sub(self.time).max(1) as i32;
        // The final event of a finger usually repeats its last position.
        if (x, y) != (self.x, self.y) || elapsed > STALE {
            // mm / 100 per ms to mm / 8 per second.
            let speed = |from: i16, to: i16| ((to as i32 - from as i32) * 80 / elapsed).clamp(-32767, 32767) as i16;
            (self.vx, self.vy) = (speed(self.x, x), speed(self.y, y));
        }
        (self.x, self.y, self.time) = (x, y, time);
    }
}
/// Milliseconds after which a finger that sent nothing counts as still.
const STALE: i32 = 32;

/// Whether a finger that touches down here may start an edge gesture: UIKit ignores the others for Control
/// Center, Notification Center and the back swipe. The zone is UIKit's own fallback, 13 points at the top
/// and the sides and 11 at the bottom; the real firmware's is unknown.
fn at_edge(x: f32, y: f32) -> bool { x < 26.0 || x >= SCREEN.0 - 26.0 || y < 26.0 || y >= SCREEN.1 - 22.0 }

/// Display pixels to mm / 100 from the bottom left corner: MultitouchHID flips the vertical axis.
fn surface(x: f32, y: f32) -> (i16, i16) {
    let axis = |v: f32, screen: f32, surface: u16| (v.clamp(0.0, screen - 1.0) / screen * f32::from(surface)) as i16;
    (axis(x, SCREEN.0, SURFACE.0), SURFACE.1 as i16 - axis(y, SCREEN.1, SURFACE.1))
}

#[derive(Clone, Copy, Default)]
struct Finger { path: u8, stage: u8, name: u8, x: i16, y: i16, vx: i16, vy: i16, edge: bool }

impl Finger {
    fn encode(&self, out: &mut [u8]) {
        let (signal, axes) = match self.stage {
            OUT_OF_RANGE => (0, (0, 0)),
            BREAK => (LIFTING_SIGNAL, AXES),
            _ => (FULL_SIGNAL, AXES),
        };
        // Signal per contact size, as MultitouchSupport derives it when a frame leaves it out.
        let density = u32::from(signal) * 400 / 648;
        out[0] = self.path;
        out[1] = self.stage;
        out[2] = self.name;
        out[3] = 1; // hand
        let words = [
            self.x as u16, self.y as u16, self.vx as u16, self.vy as u16, axes.0, axes.1, UPRIGHT,
            signal, density as u16, density as u16,
        ];
        for (at, word) in out[4..].chunks_exact_mut(2).zip(words) { at.copy_from_slice(&word.to_le_bytes()) }
        // 24 to 27 stay zero: a second angle and force, for which this panel has no sensor.
        out[28] = self.edge.into();
    }
}

#[derive(Clone, Copy, Default)]
struct Frame { number: u8, time: u32, fingers: [Finger; FINGERS], count: usize }

impl Frame {
    fn fingers(&self) -> &[Finger] { &self.fingers[..self.count] }
    fn len(&self) -> usize { FRAME_HEADER + self.count * CONTACT_BYTES }
    fn encode(&self, out: &mut [u8]) {
        out[0] = FRAME_TYPE;
        out[1] = self.number;
        out[2] = FRAME_HEADER as u8;
        out[4..8].copy_from_slice(&self.time.to_le_bytes());
        out[16] = self.count as u8;
        out[17] = CONTACT_BYTES as u8;
        for (finger, at) in self.fingers().iter().zip(out[FRAME_HEADER..].chunks_exact_mut(CONTACT_BYTES)) { finger.encode(at) }
    }
    /// Whether `newer` may take this frame's place: both only move the same fingers.
    fn superseded_by(&self, newer: &Frame) -> bool {
        self.count == newer.count
            && self.fingers().iter().zip(newer.fingers()).all(|(a, b)| a.path == b.path && a.stage == TOUCHING && b.stage == TOUCHING)
    }
}

const QUEUE: usize = 32;
/// Movement beyond this many waiting frames replaces the newest one, to keep the delay short.
const BACKLOG: usize = 4;
/// Frames that lifting `fingers` fingers one after the other takes: two each and a final empty one.
fn to_lift(fingers: usize) -> usize { if fingers == 0 { 0 } else { 2 * fingers + 1 } }

// ---- SPI side ----

const PACKET: usize = 16;
/// Frame header (5), frame and sum (2).
const REPLY_MAX: usize = 5 + FRAME_MAX + 2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Idle,
    /// The e1 packet, and whether it announced a frame.
    Header(bool),
    Answer(u8, u8),
    Frame,
}
#[derive(Clone, Copy)]
struct Reply { kind: Kind, len: usize, bytes: [u8; REPLY_MAX] }

impl Reply {
    const IDLE: Self = Self { kind: Kind::Idle, len: 0, bytes: [0; REPLY_MAX] };
    /// `body` followed by its sum; packets are padded to 16 bytes.
    fn sealed(kind: Kind, body: &[u8]) -> Self {
        let mut reply = Self { kind, len: (body.len() + 2).max(PACKET), ..Self::IDLE };
        reply.bytes[..body.len()].copy_from_slice(body);
        reply.bytes[reply.len - 2..reply.len].copy_from_slice(&sum16(body).to_le_bytes());
        reply
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode { Reset, Loader, Running }

#[derive(Clone, Copy)]
enum Step { Opcode, Packet(u16, usize), Data(u32, u32), DataSum(u32), Ignore }

const ACKNOWLEDGE: u16 = 0x1aa1;
const NO_OPERATION: u16 = 0x18e1;
const WAKE: u16 = 0x19c1;
const CALIBRATE: u16 = 0x1f01;
const LOAD: u16 = 0x3001;
const WRITE: u16 = 0x1e33;
const READ: u16 = 0x1c73;
const START: u16 = 0x1d53;
const LOADED: u16 = 0x4bc1;
const DONE: u16 = 0x4ad1;
/// Choice: one of the other words the driver knows as loader answers.
const REJECTED: u16 = 0x4879;

fn low_first(b: &[u8]) -> u32 { u32::from_be_bytes([b[2], b[3], b[0], b[1]]) }

/// Reports the guest may set, with the lengths its callers use. They are stored and read back;
/// none changes this model. 0x9d orientation, 0xa6 proximity reset, 0xaf and 0xbf what to detect.
const SETTINGS: [(u8, usize); 7] = [(0x70, 1), (0x71, 1), (0x9d, 8), (0xa6, 4), (0xaf, 1), (0xbf, 8), (0xc8, 1)];
const REPORT_MAX: usize = 16;

struct Controller {
    pins: Arc<dyn Pins>,
    mode: Mode,

    reply: Reply,
    next: Option<Reply>,
    sent: usize,
    received: [u8; PACKET],
    filled: usize,

    step: Step,
    loaded: bool,
    /// Loader registers the driver wrote.
    memory: [(u32, u32); 16],
    memory_used: usize,

    /// The driver has begun to ask the firmware for its properties.
    ready: bool,
    settings: [[u8; 8]; SETTINGS.len()],
    refused: [u64; 4],
    /// Command, argument and result of the last commands, newest first.
    history: [[u8; 3]; 3],

    contacts: [Option<Contact>; FINGERS],
    queue: [Frame; QUEUE],
    head: usize,
    waiting: usize,
    number: u8,
    last_time: u32,
    /// The newest positions are not in the queue yet.
    moved: bool,
}

impl Controller {
    fn new(pins: Arc<dyn Pins>) -> Self {
        Self {
            pins, mode: Mode::Loader,
            reply: Reply::IDLE, next: None, sent: 0, received: [0; PACKET], filled: 0,
            step: Step::Opcode, loaded: false, memory: [(0, 0); 16], memory_used: 0,
            ready: false, settings: [[0; 8]; SETTINGS.len()], refused: [0; 4], history: [[0; 3]; 3],
            contacts: [None; FINGERS], queue: [Frame::default(); QUEUE], head: 0, waiting: 0, number: 0, last_time: 0, moved: false,
        }
    }

    fn sample_reset(&mut self) {
        let asserted = !self.pins.level(RESET);
        match self.mode {
            Mode::Reset if !asserted => self.mode = Mode::Loader,
            Mode::Loader | Mode::Running if asserted => {
                *self = Self {
                    mode: Mode::Reset, refused: self.refused, last_time: self.last_time, ..Self::new(Arc::clone(&self.pins))
                };
                self.pins.drive(ATTENTION, true);
            }
            _ => {}
        }
    }

    fn begin(&mut self) {
        self.sample_reset();
        (self.sent, self.filled, self.step) = (0, 0, Step::Opcode);
        self.reply = match (self.mode, self.next.take()) {
            (_, Some(reply)) => reply,
            (Mode::Running, None) => self.header(),
            _ => Reply::IDLE,
        };
    }

    fn transfer(&mut self, out: u8) -> u8 {
        let at = self.sent;
        self.sent = at.saturating_add(1);
        let answer = match self.mode {
            Mode::Reset => return 0,
            _ if at < self.reply.len => self.reply.bytes[at],
            // Choice: the driver accepts any loader word here.
            Mode::Loader => NO_OPERATION.to_be_bytes()[at % 2],
            Mode::Running => 0,
        };
        if self.mode == Mode::Loader { self.load(out) } else { self.collect(out) }
        if self.reply.kind == Kind::Frame && self.sent == self.reply.len { self.frame_read() }
        answer
    }

    // ---- Loader ----

    fn load(&mut self, byte: u8) {
        match self.step {
            Step::Ignore => return,
            Step::Data(left, sum) => {
                let sum = sum.wrapping_add(byte.into());
                self.step = if left == 1 { Step::DataSum(sum) } else { Step::Data(left - 1, sum) };
                return
            }
            _ => {}
        }
        self.received[self.filled] = byte;
        self.filled += 1;
        let packet = self.received;
        match self.step {
            Step::Opcode if self.filled == 2 => {
                let opcode = u16::from_be_bytes([packet[0], packet[1]]);
                self.step = match opcode {
                    ACKNOWLEDGE | NO_OPERATION | WAKE | CALIBRATE => Step::Opcode,
                    LOAD => Step::Packet(opcode, 8),
                    WRITE => Step::Packet(opcode, 14),
                    READ => Step::Packet(opcode, 6),
                    START => Step::Packet(opcode, 10),
                    _ => Step::Ignore,
                };
                self.filled = 0;
            }
            Step::Packet(opcode, len) if self.filled == len => {
                self.filled = 0;
                let (body, sum) = packet[..len].split_at(len - 2);
                self.step = Step::Opcode;
                if sum16(body).to_be_bytes() == sum { self.packet(opcode, body) } else { self.reject() }
            }
            Step::DataSum(sum) if self.filled == 4 => {
                self.filled = 0;
                self.step = Step::Opcode;
                if low_first(&packet) == sum { self.loaded = true; self.status(LOADED) } else { self.reject() }
            }
            _ => {}
        }
    }

    fn packet(&mut self, opcode: u16, body: &[u8]) {
        match opcode {
            LOAD => {
                let words = u32::from(u16::from_be_bytes([body[0], body[1]]));
                self.step = if words == 0 { Step::DataSum(0) } else { Step::Data(4 * words, 0) };
            }
            WRITE => {
                let (address, mask, value) = (low_first(body), low_first(&body[4..]), low_first(&body[8..]));
                let value = self.register(address) & !mask | value & mask;
                self.set_register(address, value);
                self.status(DONE);
            }
            READ => {
                let address = low_first(body);
                let value = self.register(address);
                self.set_register(address, value);
                let value = value.to_be_bytes();
                let mut reply = Reply { len: 8, ..Reply::IDLE };
                // The first word is a choice, the driver skips it.
                reply.bytes[..2].copy_from_slice(&DONE.to_be_bytes());
                reply.bytes[2..6].copy_from_slice(&[value[2], value[3], value[0], value[1]]);
                let sum = sum16(&value).to_be_bytes();
                reply.bytes[6..8].copy_from_slice(&sum);
                self.next = Some(reply);
            }
            _ if self.loaded => {
                self.mode = Mode::Running;
                // Whatever else this transfer holds is not a command.
                self.filled = PACKET;
            }
            _ => self.reject(),
        }
    }

    fn status(&mut self, word: u16) {
        let mut reply = Reply { len: 2, ..Reply::IDLE };
        reply.bytes[..2].copy_from_slice(&word.to_be_bytes());
        self.next = Some(reply);
    }
    fn reject(&mut self) {
        self.step = Step::Ignore;
        self.status(REJECTED);
    }

    /// Registers read zero until written.
    fn register(&self, address: u32) -> u32 {
        self.memory[..self.memory_used].iter().find(|(a, _)| *a == address).map_or(0, |(_, v)| *v)
    }
    fn set_register(&mut self, address: u32, value: u32) {
        if let Some(entry) = self.memory[..self.memory_used].iter_mut().find(|(a, _)| *a == address) { return entry.1 = value }
        if let Some(entry) = self.memory.get_mut(self.memory_used) {
            *entry = (address, value);
            self.memory_used += 1;
        }
    }

    // ---- Firmware ----

    fn header(&self) -> Reply {
        let len = if self.waiting == 0 { 0 } else { self.queue[self.head].len() as u16 + 2 };
        let mut body = [0; PACKET - 2];
        body[0] = 0xe1;
        body[1..3].copy_from_slice(&len.to_le_bytes());
        let [last, before, oldest] = self.history;
        body[3..6].copy_from_slice(&before);
        body[6..9].copy_from_slice(&last);
        body[9..12].copy_from_slice(&oldest);
        Reply::sealed(Kind::Header(len != 0), &body)
    }

    fn collect(&mut self, byte: u8) {
        if self.filled == PACKET { return }
        self.received[self.filled] = byte;
        self.filled += 1;
        if self.filled == PACKET { self.command() }
    }

    fn command(&mut self) {
        let packet = self.received;
        let [command, argument, stage, ..] = packet;
        let data_phase = matches!(command, 0xe6 | 0xe7 | 0xea | 0xeb) && stage == 1;
        // The same packet clocks out the answer to its first copy.
        let repeated = self.reply.kind == Kind::Answer(command, argument);
        if command & 0xf0 != 0xe0 || data_phase || repeated { return }
        let done = sum16(&packet[..14]).to_le_bytes() == packet[14..] && match command {
            0xe1 | 0xee => return,
            0xe2 => {
                self.ready = true;
                // Interface version 1 and the driver's default packet size; it only publishes them.
                self.answer(command, argument, &[1, 0x00, 0x14])
            }
            0xe3 => {
                let len = self.report(argument).map(|r| r.1);
                if len.is_none() { self.refused[argument as usize / 64] |= 1 << (argument % 64) }
                self.answer(command, argument, &[u8::from(len.is_none()), len.unwrap_or(0) as u8, 0])
            }
            0xe4 => self.set_report(argument, &packet[3..14], packet[2].into()),
            0xe6 | 0xe7 => match self.report(argument) {
                Some((data, len)) if packet[3..5] == [len as u8, 0] && (len < 12) == (command == 0xe6) => {
                    let mut body = [0; 1 + REPORT_MAX];
                    body[1..].copy_from_slice(&data);
                    self.answer(command, argument, &body[..1 + len])
                }
                _ => false,
            },
            0xea | 0xeb => {
                // Otherwise the driver has just read a length of zero and stops here.
                if self.reply.kind == Kind::Header(true) { self.next = Some(self.frame_reply(command, argument)) }
                true
            }
            _ => false,
        };
        self.history = [[command, argument, u8::from(!done)], self.history[0], self.history[1]];
    }

    fn answer(&mut self, command: u8, argument: u8, rest: &[u8]) -> bool {
        let mut body = [0; 3 + REPORT_MAX];
        (body[0], body[1]) = (command, argument);
        body[2..2 + rest.len()].copy_from_slice(rest);
        self.next = Some(Reply::sealed(Kind::Answer(command, argument), &body[..(2 + rest.len()).max(PACKET - 2)]));
        true
    }

    fn report(&self, id: u8) -> Option<([u8; REPORT_MAX], usize)> {
        let mut data = [0; REPORT_MAX];
        let mut fill = |bytes: &[u8]| { data[..bytes.len()].copy_from_slice(bytes); bytes.len() };
        let len = match id {
            // Rejection thresholds; the last is the library's default for "none given".
            0xa1 => fill(&[0, 0, 0, 0, 0, 1]),
            // One region: type, first row, rows, row step, first column, columns, column step.
            0xd0 => fill(&[1, 1, 0, ROWS, 1, 0, COLUMNS, 0]),
            0xd1 => fill(&[FAMILY]),
            // Little-endian, rows, columns, version.
            0xd3 => fill(&[1, ROWS, COLUMNS, FIRMWARE_VERSION[0], FIRMWARE_VERSION[1]]),
            // Buttons.
            0xd7 => fill(&[0]),
            // Size, then the left, bottom, right and top edge of the display on it.
            0xd9 => {
                let ([w0, w1], [h0, h1]) = (SURFACE.0.to_le_bytes(), SURFACE.1.to_le_bytes());
                fill(&[w0, w1, 0, 0, h0, h1, 0, 0, 0, 0, 0, 0, w0, w1, h0, h1])
            }
            // Critical errors.
            0x7f => fill(&[0; 4]),
            _ => {
                let at = SETTINGS.iter().position(|s| s.0 == id)?;
                fill(&self.settings[at][..SETTINGS[at].1])
            }
        };
        Some((data, len))
    }
    fn set_report(&mut self, id: u8, data: &[u8], len: usize) -> bool {
        let Some(at) = SETTINGS.iter().position(|s| *s == (id, len)) else { return false };
        self.settings[at][..len].copy_from_slice(&data[..len]);
        true
    }

    fn frame_reply(&self, command: u8, tag: u8) -> Reply {
        let frame = &self.queue[self.head];
        let len = frame.len();
        let mut reply = Reply { kind: Kind::Frame, len: 5 + len + 2, ..Reply::IDLE };
        (reply.bytes[0], reply.bytes[1]) = (command, tag);
        reply.bytes[2..4].copy_from_slice(&(len as u16 + 2).to_le_bytes());
        // Makes the first five bytes add up to zero.
        reply.bytes[4] = (sum16(&reply.bytes[..4]) as u8).wrapping_neg();
        frame.encode(&mut reply.bytes[5..5 + len]);
        let sum = sum16(&reply.bytes[5..5 + len]).to_le_bytes();
        reply.bytes[5 + len..reply.len].copy_from_slice(&sum);
        reply
    }

    /// Releases the attention line for a moment, so that the next frame is a new edge.
    fn frame_read(&mut self) {
        self.reply.kind = Kind::Idle;
        self.pins.drive(ATTENTION, true);
        self.head = (self.head + 1) % QUEUE;
        self.waiting -= 1;
        if self.waiting != 0 { self.pins.drive(ATTENTION, false) }
        if self.moved { self.report_motion() }
    }

    // ---- Fingers ----

    fn active(&self) -> usize { self.contacts.iter().flatten().count() }

    fn touch(&mut self, now: u64, id: u32, x: f32, y: f32, phase: Phase) -> bool {
        if !self.ready { return false }
        let position = (!x.is_nan() && !y.is_nan()).then(|| surface(x, y));
        let time = ((now / 24_000) as u32).max(self.last_time.saturating_add(1));
        let slot = self.contacts.iter().position(|c| c.is_some_and(|c| c.id == id));
        match (phase, slot) {
            (Phase::Down, None) => {
                let Some(position) = position else { return false };
                if self.waiting + 1 + to_lift(self.active() + 1) > QUEUE { return false }
                let Some(slot) = self.contacts.iter().position(Option::is_none) else { return false };
                self.contacts[slot] = Some(Contact::at(id, position, time, at_edge(x, y)));
                self.push(self.snapshot(time, Some((slot, MAKE, NAMES[slot]))));
            }
            (Phase::Down | Phase::Move, Some(slot)) => {
                let (Some(position), Some(c)) = (position, &mut self.contacts[slot]) else { return false };
                if position == (c.x, c.y) { return true }
                c.move_to(position, time);
                self.last_time = time;
                self.report_motion();
            }
            (Phase::Up | Phase::Cancel, Some(slot)) => {
                // First the finger lifts, or turns into a palm, then it leaves.
                let (stage, name) = if phase == Phase::Up { (BREAK, NAMES[slot]) } else { (TOUCHING, PALM) };
                if let (Phase::Up, Some(position), Some(c)) = (phase, position, &mut self.contacts[slot]) { c.move_to(position, time) }
                self.push(self.snapshot(time, Some((slot, stage, name))));
                self.push(self.snapshot(time + 1, Some((slot, OUT_OF_RANGE, name))));
                self.contacts[slot] = None;
                if self.active() == 0 { self.push(self.snapshot(time + 2, None)) }
            }
            (_, None) => return false,
        }
        true
    }

    /// All fingers as they are now, with another stage and name for one of them.
    fn snapshot(&self, time: u32, change: Option<(usize, u8, u8)>) -> Frame {
        let mut frame = Frame { time, ..Frame::default() };
        for (slot, contact) in self.contacts.iter().enumerate() {
            let Some(c) = contact else { continue };
            let (stage, name) = match change {
                Some((changed, stage, name)) if changed == slot => (stage, name),
                _ => (TOUCHING, NAMES[slot]),
            };
            let still = time.saturating_sub(c.time) as i32 > STALE;
            let (vx, vy) = if still { (0, 0) } else { (c.vx, c.vy) };
            frame.fingers[frame.count] = Finger { path: slot as u8 + 1, stage, name, x: c.x, y: c.y, vx, vy, edge: c.edge };
            frame.count += 1;
        }
        frame
    }

    /// Queues the current positions, replaces the newest frame with them, or leaves them for later.
    fn report_motion(&mut self) {
        let mut frame = self.snapshot(self.last_time, None);
        // A frame whose length the driver has already read stays as it is.
        let announced = matches!(self.reply.kind, Kind::Header(true) | Kind::Frame) && self.waiting == 1;
        let newest = (self.head + self.waiting + QUEUE - 1) % QUEUE;
        let replaceable = self.waiting != 0 && !announced && self.queue[newest].superseded_by(&frame);
        let room = self.waiting + 1 + to_lift(self.active()) <= QUEUE;
        if replaceable && (self.waiting >= BACKLOG || !room) {
            frame.number = self.queue[newest].number;
            self.queue[newest] = frame;
            self.moved = false;
        } else if room {
            self.push(frame);
        } else {
            self.moved = true;
        }
    }

    /// Callers have made sure that there is room; see `to_lift`.
    fn push(&mut self, mut frame: Frame) {
        debug_assert!(self.waiting < QUEUE);
        self.number = self.number.wrapping_add(1);
        frame.number = self.number;
        self.last_time = frame.time;
        self.queue[(self.head + self.waiting) % QUEUE] = frame;
        self.waiting += 1;
        self.moved = false;
        if self.waiting == 1 { self.pins.drive(ATTENTION, false) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{Ctx, Device, Size};
    use crate::dev::gpio::Pads;
    use crate::dev::spi::{SPI1, driver::Bus};

    fn be(v: u32) -> [u8; 4] { let b = v.to_be_bytes(); [b[2], b[3], b[0], b[1]] }

    /// AppleMultitouchN1SPI, as far as the wire can tell.
    struct Driver { bus: Bus, touch: Multitouch, tag: u8, now: u64 }

    #[derive(Debug, PartialEq, Clone, Copy)]
    struct Seen { path: u8, stage: u8, name: u8, x: i16, y: i16, vx: i16, vy: i16, signal: u16, edge: bool }
    #[derive(Debug, Clone)]
    struct SeenFrame { number: u8, time: u32, fingers: Vec<Seen> }

    impl Driver {
        fn new() -> Self {
            let mut touch = None;
            let bus = Bus::new(SPI1, |pads: Arc<Pads>| {
                let t = touch.insert(Multitouch::new(pads)).clone();
                Box::new(t)
            });
            Self { bus, touch: touch.unwrap(), tag: 1, now: 24_000_000 }
        }
        fn started() -> Self {
            let mut d = Self::new();
            d.reset();
            assert!(d.in_loader());
            assert!(d.download(0x1000_9000, &[1, 2, 3, 4], false));
            d.start();
            d.properties();
            d
        }
        fn filler() -> [u8; 16] {
            let mut out = [0x18, 0xe1, 0x18, 0xe1, 0x18, 0xe1, 0x18, 0xe1, 0x18, 0xe1, 0x18, 0xe1, 0x18, 0xe1, 0x18, 0xe1];
            out[..2].copy_from_slice(&[0x1a, 0xa1]);
            out
        }
        fn reset(&mut self) {
            self.bus.pad(RESET, false);
            assert_eq!(self.bus.transfer(&Self::filler()), [0; 16]);
            self.bus.pad(RESET, true);
        }
        fn in_loader(&mut self) -> bool {
            let answer = self.bus.transfer(&Self::filler());
            answer[..4].chunks(2).all(|w| matches!([w[0], w[1]], [0x18, 0xe1] | [0x1a, 0xa1] | [0x1f, 0x01] | [0x48, 0x79] | [0x49, 0x69] | [0x4a, 0xd1] | [0x4b, 0xc1]))
        }
        fn acknowledge(&mut self) -> [u8; 2] { self.bus.transfer(&[0x1a, 0xa1]).try_into().unwrap() }
        fn data_packet(address: u32, data: &[u8]) -> Vec<u8> {
            let mut out = vec![0x18, 0xe1, 0x30, 0x01];
            out.extend((data.len() as u16 / 4).to_be_bytes());
            out.extend(be(address));
            out.extend(sum16(&out[4..10]).to_be_bytes());
            out.extend(data);
            out.extend(be(data.iter().map(|b| u32::from(*b)).sum()));
            out
        }
        fn download(&mut self, address: u32, data: &[u8], dma: bool) -> bool {
            let packet = Self::data_packet(address, data);
            if dma { self.bus.send_by_dma(&packet) } else { self.bus.transfer(&packet); }
            self.acknowledge() == [0x4b, 0xc1]
        }
        fn write_register(&mut self, address: u32, value: u32) {
            let mut out = vec![0x1e, 0x33];
            for v in [address, u32::MAX, value] { out.extend(be(v)) }
            out.extend(sum16(&out[2..]).to_be_bytes());
            self.bus.transfer(&out);
            assert_eq!(self.acknowledge(), [0x4a, 0xd1]);
        }
        fn read_register(&mut self, address: u32) -> u32 {
            let mut out = vec![0x1c, 0x73];
            out.extend(be(address));
            out.extend(sum16(&out[2..]).to_be_bytes());
            self.bus.transfer(&out);
            low_first(&self.bus.transfer(&Self::filler()[..8])[2..6])
        }
        fn start(&mut self) {
            let mut out = vec![0x1d, 0x53];
            out.extend(be(0x1000_3400));
            out.extend([0, 1, 0, 0]);
            out.extend(sum16(&out[2..]).to_be_bytes());
            self.bus.transfer(&out);
        }
        fn sealed(body: &[u8]) -> [u8; 16] {
            let mut out = [0; 16];
            out[..body.len()].copy_from_slice(body);
            let sum = sum16(&out[..14]).to_le_bytes();
            out[14..].copy_from_slice(&sum);
            out
        }
        fn wake(&mut self) { self.bus.transfer(&Self::sealed(&[0xee])); }
        /// Sends a packet twice; the second transfer returns the answer.
        fn ask(&mut self, body: &[u8]) -> Option<Vec<u8>> {
            self.wake();
            let out = Self::sealed(body);
            self.bus.transfer(&out);
            let answer = self.bus.transfer(&out);
            (answer[0] == out[0] && sum16(&answer[..14]).to_le_bytes() == answer[14..]).then_some(answer)
        }
        fn report_len(&mut self, id: u8) -> Option<usize> {
            let answer = self.ask(&[0xe3, id])?;
            (answer[2] == 0).then(|| u16::from_le_bytes([answer[3], answer[4]]).into())
        }
        fn report(&mut self, id: u8) -> Option<Vec<u8>> {
            let len = self.report_len(id)?;
            self.wake();
            let command = if len < 12 { 0xe6 } else { 0xe7 };
            let first = Self::sealed(&[command, id, 0, len as u8, 0]);
            self.bus.transfer(&first);
            let mut second = first.to_vec();
            second[2] = 1;
            if len >= 12 {
                second[14..].fill(0);
                second.resize(len + 5, 0);
                second[len + 3..].copy_from_slice(&first[14..]);
            }
            let answer = self.bus.transfer(&second);
            let sum = if len < 12 { 14 } else { len + 3 };
            assert_eq!(answer[0], command);
            assert_eq!(sum16(&answer[..sum]).to_le_bytes(), answer[sum..sum + 2]);
            Some(answer[3..3 + len].to_vec())
        }
        fn set_report(&mut self, id: u8, data: &[u8]) -> bool {
            if self.report_len(id) != Some(data.len()) { return false }
            self.wake();
            let mut body = vec![0xe4, id, data.len() as u8];
            body.extend(data);
            self.bus.transfer(&Self::sealed(&body));
            let status = self.bus.transfer(&Self::sealed(&[0xe1]));
            assert_eq!(sum16(&status[..14]).to_le_bytes(), status[14..]);
            assert_eq!((status[0], &status[6..8]), (0xe1, &[0xe4, id][..]));
            status[8] == 0
        }
        fn properties(&mut self) {
            let interface = self.ask(&[0xe2]).unwrap();
            assert_eq!(u16::from_le_bytes([interface[3], interface[4]]), 0x1400);
            assert_eq!(self.report(0xd1).unwrap(), [0x57]);
            assert_eq!(self.report(0xd3).unwrap(), [1, 20, 10, 2, 0x66]);
            assert_eq!(self.report(0xd0).unwrap(), [1, 1, 0, 20, 1, 0, 10, 0]);
            assert_eq!(self.report(0xa1).unwrap(), [0, 0, 0, 0, 0, 1]);
            assert_eq!(self.report(0xd9).unwrap(), [0x88, 0x13, 0, 0, 0xc4, 0x22, 0, 0, 0, 0, 0, 0, 0x88, 0x13, 0xc4, 0x22]);
        }

        fn attention(&self) -> bool { !self.bus.pads.level(ATTENTION) }
        fn read_length(&mut self) -> usize {
            let header = self.bus.transfer(&Self::sealed(&[0xeb, self.tag]));
            assert_eq!(header[0] & 0xf0, 0xe0);
            assert_eq!(sum16(&header[..14]).to_le_bytes(), header[14..], "frame length sum");
            u16::from_le_bytes([header[1], header[2]]).into()
        }
        /// One interrupt: 0x8085d7a0.
        fn read_frame(&mut self) -> Option<SeenFrame> {
            let len = self.read_length();
            let frame = (len != 0).then(|| self.read_data(len));
            self.tag ^= 3;
            frame
        }
        fn read_data(&mut self, len: usize) -> SeenFrame {
            let mut out = vec![0; len + 5];
            out[..3].copy_from_slice(&[0xeb, self.tag, 1]);
            let sum = sum16(&out[..14]).to_le_bytes();
            out[len + 3..].copy_from_slice(&sum);
            let answer = self.bus.transfer(&out);
            assert!(matches!(answer[0], 0xea | 0xeb));
            assert_eq!(sum16(&answer[..5]) & 0xff, 0, "frame header sum");
            assert_eq!(usize::from(u16::from_le_bytes([answer[2], answer[3]])), len);
            let frame = &answer[5..len + 3];
            assert_eq!(sum16(frame).to_le_bytes(), answer[len + 3..], "frame sum");
            // MultitouchSupport's parser for type 0x44.
            let u16_at = |at: usize| u16::from_le_bytes([frame[at], frame[at + 1]]);
            assert_eq!((frame[0], frame[2], u16_at(14), frame[17]), (0x44, 24, 0, 30));
            assert_eq!(frame.len(), 24 + 30 * usize::from(frame[16]));
            let fingers = frame[24..].chunks(30).map(|c| {
                let at = |i: usize| i16::from_le_bytes([c[i], c[i + 1]]);
                assert_eq!((&c[24..28], c[29]), (&[0; 4][..], 0), "angle, force and unused flags");
                Seen { path: c[0], stage: c[1], name: c[2], x: at(4), y: at(6), vx: at(8), vy: at(10), signal: at(18) as u16, edge: c[28] == 1 }
            });
            SeenFrame { number: frame[1], time: u32::from_le_bytes(frame[4..8].try_into().unwrap()), fingers: fingers.collect() }
        }
        fn drain(&mut self) -> Vec<SeenFrame> {
            let mut frames = Vec::new();
            while self.attention() { frames.push(self.read_frame().unwrap()) }
            assert!(self.read_frame().is_none());
            frames
        }
        fn touch(&mut self, id: u32, x: f32, y: f32, phase: Phase) -> bool {
            self.now += 8 * 24_000;
            self.touch.touch(self.now, id, x, y, phase)
        }
    }
    fn stages(frames: &[SeenFrame], path: u8) -> Vec<u8> {
        frames.iter().flat_map(|f| &f.fingers).filter(|f| f.path == path).map(|f| f.stage).collect()
    }
    /// What MultitouchHID makes of a position, in display pixels.
    fn pixels(f: &Seen) -> (f32, f32) { (f32::from(f.x) / 5000.0 * 640.0, (1.0 - f32::from(f.y) / 8900.0) * 1136.0) }
    fn near(a: (f32, f32), b: (f32, f32)) -> bool { (a.0 - b.0).abs() < 0.3 && (a.1 - b.1).abs() < 0.3 }

    #[test]
    fn bring_up_as_the_driver_does_it() {
        let mut d = Driver::new();
        assert!(!d.touch(1, 10.0, 10.0, Phase::Down), "no firmware yet");
        d.bus.pad(RESET, false);
        d.bus.transfer(&[0x19, 0xc1]);
        d.reset();
        assert!(d.in_loader());
        // Asking the ROM for a report must not look like running firmware.
        assert_eq!(d.report_len(0xd3), None);
        assert!(d.in_loader());
        assert!(d.download(0x1000_9600, &[0x11; 0x80], false));
        assert!(d.download(0x1000_9000, &[0xfe; 0x3f0], true));
        assert!(d.download(0x1000_93f0, &[0xfe; 0x10], false));
        let firmware: Vec<u8> = (0..64_324u32).map(|i| ((i * 7) >> 3) as u8).collect();
        assert!(d.download(0, &firmware, true));
        assert_eq!(d.read_register(0x1000_8ffc), 0);
        for (address, value) in [(0x1000_3060, 0x17d3), (0x1000_3058, 6), (0x1000_3518, 1)] {
            d.write_register(address, value);
            assert_eq!(d.read_register(address), value);
        }
        d.bus.transfer(&[0x1f, 0x01]);
        d.acknowledge();
        assert!(d.in_loader());
        d.start();
        assert!(!d.in_loader());
        d.properties();
        assert_eq!(d.report(0xd7).unwrap(), [0]);
        assert!(d.set_report(0xaf, &[0x7b]) && d.set_report(0x9d, &[0, 1, 2, 3, 4, 5, 6, 7]));
        assert_eq!(d.report(0xaf).unwrap(), [0x7b]);
        assert_eq!(d.report(0x9d).unwrap(), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(d.report(0x7e), None);
        assert_eq!(d.touch.refused_reports(), [0x7e]);
        assert!(!d.attention());
        assert!(d.touch(1, 10.0, 10.0, Phase::Down));
    }

    #[test]
    fn damaged_downloads_are_refused_and_can_be_repeated() {
        let mut d = Driver::new();
        d.reset();
        let good = Driver::data_packet(0, &[9; 64]);
        for damaged in [4, 7, 20, good.len() - 1] {
            let mut packet = good.clone();
            packet[damaged] ^= 1;
            d.bus.transfer(&packet);
            assert_ne!(d.acknowledge(), [0x4b, 0xc1], "byte {damaged}");
        }
        d.start();
        assert!(d.in_loader(), "nothing to start");
        d.bus.transfer(&good);
        assert_eq!(d.acknowledge(), [0x4b, 0xc1]);
        d.start();
        assert!(!d.in_loader());
    }

    #[test]
    fn tap() {
        let mut d = Driver::started();
        assert!(d.touch(77, 396.0, 860.0, Phase::Down));
        assert!(d.touch(77, 396.0, 860.0, Phase::Up));
        let frames = d.drain();
        assert_eq!(stages(&frames, 1), [MAKE, BREAK, OUT_OF_RANGE]);
        assert!(frames[3].fingers.is_empty());
        assert!(frames.windows(2).all(|w| w[1].number == w[0].number.wrapping_add(1) && w[1].time > w[0].time));
        for f in &frames[..3] { assert!(near(pixels(&f.fingers[0]), (396.0, 860.0)), "{f:?}") }
        // The library ends the range event when the signal is gone.
        assert_eq!(frames[..3].iter().map(|f| f.fingers[0].signal).collect::<Vec<_>>(), [256, 64, 0]);
        assert_eq!(frames[0].fingers[0].name, 2);
    }

    #[test]
    fn a_finger_belongs_to_the_edge_it_started_at() {
        for (from, to, edge) in [((320.0, 1130.0), (320.0, 600.0), true), ((320.0, 2.0), (320.0, 600.0), true), ((3.0, 600.0), (300.0, 600.0), true), ((320.0, 600.0), (320.0, 1130.0), false)] {
            let mut t = Driver::started();
            t.touch(1, from.0, from.1, Phase::Down);
            t.touch(1, to.0, to.1, Phase::Move);
            t.touch(1, to.0, to.1, Phase::Up);
            let frames = t.drain();
            let flags: Vec<bool> = frames.iter().flat_map(|f| &f.fingers).map(|f| f.edge).collect();
            assert!(flags.len() >= 4 && flags.iter().all(|e| *e == edge), "{from:?}: {flags:?}");
        }
    }
    #[test]
    fn corners_stay_on_the_surface() {
        let mut d = Driver::started();
        for (i, (x, y, at)) in [(-5.0, -5.0, (0.0, 0.0)), (640.0, 1136.0, (639.0, 1135.0)), (f32::INFINITY, 0.0, (639.0, 0.0))].into_iter().enumerate() {
            assert!(d.touch(i as u32, x, y, Phase::Down));
            let frames = d.drain();
            assert!(near(pixels(&frames[0].fingers[i]), at), "{frames:?}");
        }
        // A lift counts even if the host has no position for it.
        assert!(!d.touch(9, f32::NAN, 0.0, Phase::Down) && !d.touch(0, f32::NAN, 0.0, Phase::Move));
        assert!(d.touch(0, f32::NAN, 0.0, Phase::Up));
        assert_eq!(stages(&d.drain(), 1), [BREAK, OUT_OF_RANGE]);
    }

    #[test]
    fn drag_reports_positions_and_speed() {
        let mut d = Driver::started();
        d.touch(1, 100.0, 1000.0, Phase::Down);
        let mut frames = d.drain();
        for i in 1..=20 {
            assert!(d.touch(1, 100.0, 1000.0 - 20.0 * i as f32, Phase::Move));
            frames.extend(d.drain());
        }
        d.touch(1, 100.0, 600.0, Phase::Up);
        frames.extend(d.drain());
        assert_eq!(stages(&frames, 1), [vec![MAKE], vec![TOUCHING; 20], vec![BREAK, OUT_OF_RANGE]].concat());
        assert!(near(pixels(&frames[10].fingers[0]), (100.0, 800.0)));
        // 20 pixels of 8900/1136 in 8 ms are 196 mm/s upwards, in units of 1/8.
        let f = frames[10].fingers[0];
        assert!(f.vx == 0 && (1550..1590).contains(&f.vy), "{f:?}");
    }

    #[test]
    fn unread_movement_is_merged() {
        let mut d = Driver::started();
        d.touch(1, 0.0, 0.0, Phase::Down);
        for i in 1..=200 { d.touch(1, i as f32, 0.0, Phase::Move); }
        d.touch(1, 200.0, 0.0, Phase::Up);
        let frames = d.drain();
        assert_eq!(stages(&frames, 1), [MAKE, TOUCHING, TOUCHING, TOUCHING, BREAK, OUT_OF_RANGE]);
        assert!(near(pixels(&frames[3].fingers[0]), (200.0, 0.0)));
    }

    #[test]
    fn two_finger_pinch() {
        let mut d = Driver::started();
        d.touch(10, 300.0, 500.0, Phase::Down);
        d.touch(20, 340.0, 540.0, Phase::Down);
        let mut frames = d.drain();
        assert_eq!(frames[1].fingers.iter().map(|f| (f.path, f.stage, f.name)).collect::<Vec<_>>(), [(1, TOUCHING, 2), (2, MAKE, 3)]);
        for i in 1..=10 {
            d.touch(10, 300.0 - 10.0 * i as f32, 500.0, Phase::Move);
            d.touch(20, 340.0 + 10.0 * i as f32, 540.0, Phase::Move);
            frames.extend(d.drain());
        }
        let last = frames.last().unwrap();
        assert!(near(pixels(&last.fingers[0]), (200.0, 500.0)) && near(pixels(&last.fingers[1]), (440.0, 540.0)));
        d.touch(10, 200.0, 500.0, Phase::Up);
        d.touch(20, 440.0, 540.0, Phase::Up);
        let lifts = d.drain();
        assert_eq!(stages(&lifts, 1), [BREAK, OUT_OF_RANGE]);
        assert_eq!(stages(&lifts, 2), [TOUCHING, TOUCHING, BREAK, OUT_OF_RANGE]);
        assert!(lifts.last().unwrap().fingers.is_empty());
    }

    #[test]
    fn lifts_survive_a_full_queue() {
        let mut d = Driver::started();
        for id in 0..5 { assert!(d.touch(id, 100.0 * id as f32, 50.0, Phase::Down)) }
        assert!(!d.touch(5, 0.0, 0.0, Phase::Down), "a sixth finger");
        // Taps beside four resting fingers until the controller refuses one.
        assert!(d.touch(4, 400.0, 50.0, Phase::Up));
        let mut taps = 1;
        while d.touch(100, 1.0, 1.0, Phase::Down) {
            assert!(d.touch(100, 1.0, 1.0, Phase::Up));
            taps += 1;
            assert!(taps < 100);
        }
        assert!(!d.touch(100, 1.0, 1.0, Phase::Up), "the refused tap has no lift either");
        for i in 0..50 { assert!(d.touch(0, i as f32, 60.0, Phase::Move)) }
        for id in 0..4 { assert!(d.touch(id, 320.0, 700.0, Phase::Up)) }
        let frames = d.drain();
        assert!(frames.len() <= QUEUE);
        assert_eq!(stages(&frames, 5), [MAKE, BREAK, OUT_OF_RANGE].repeat(taps));
        for path in 1..=4 {
            let stages = stages(&frames, path);
            let (touching, end) = stages[1..].split_at(stages.len() - 3);
            assert_eq!((stages[0], end), (MAKE, &[BREAK, OUT_OF_RANGE][..]), "path {path}");
            assert!(touching.iter().all(|s| *s == TOUCHING));
        }
        let up = frames.iter().flat_map(|f| &f.fingers).find(|f| f.path == 1 && f.stage == BREAK).unwrap();
        assert!(near(pixels(up), (320.0, 700.0)));
        assert!(d.touch(100, 1.0, 1.0, Phase::Down));
    }

    #[test]
    fn movement_without_room_follows_when_there_is_some() {
        let mut d = Driver::started();
        while d.touch(1, 5.0, 5.0, Phase::Down) { d.touch(1, 5.0, 5.0, Phase::Up); }
        // Leaves room for exactly one more tap, whose first frame cannot take the movement.
        for _ in 0..4 { d.read_frame().unwrap(); }
        assert!(d.touch(1, 5.0, 5.0, Phase::Down));
        assert_eq!(d.waiting() + to_lift(1), QUEUE);
        assert!(d.touch(1, 300.0, 300.0, Phase::Move));
        let frames = d.drain();
        let last = frames.last().unwrap();
        assert_eq!(last.fingers[0].stage, TOUCHING);
        assert!(near(pixels(&last.fingers[0]), (300.0, 300.0)));
    }
    impl Driver { fn waiting(&self) -> usize { self.touch.lock().waiting } }

    #[test]
    fn cancelled_fingers_become_palms() {
        let mut d = Driver::started();
        d.touch(1, 50.0, 60.0, Phase::Down);
        d.touch(2, 500.0, 600.0, Phase::Down);
        d.drain();
        assert!(d.touch(1, 0.0, 0.0, Phase::Cancel));
        let frames = d.drain();
        let first: Vec<_> = frames.iter().map(|f| (f.fingers[0].stage, f.fingers[0].name)).collect();
        assert_eq!(first, [(TOUCHING, PALM), (OUT_OF_RANGE, PALM)]);
        assert!(near(pixels(&frames[0].fingers[0]), (50.0, 60.0)), "the last known position");
        assert_eq!(stages(&frames, 2), [TOUCHING, TOUCHING]);
        assert!(!d.touch(1, 0.0, 0.0, Phase::Up));
    }

    #[test]
    fn frames_may_arrive_at_any_point_of_a_transfer() {
        let mut d = Driver::started();
        // The driver has clocked out "nothing waiting" when the finger comes down.
        let mut touch = d.touch.clone();
        touch.select(true);
        let out = Driver::sealed(&[0xeb, 1]);
        for (i, byte) in out.into_iter().enumerate() {
            if i == 8 { assert!(touch.touch(d.now, 1, 1.0, 1.0, Phase::Down)) }
            let answer = touch.transfer(byte);
            assert!(!(1..3).contains(&i) || answer == 0);
        }
        touch.select(false);
        assert_eq!(stages(&d.drain(), 1), [MAKE]);
        // Movement after the length was read does not change the announced frame.
        d.touch(1, 2.0, 1.0, Phase::Move);
        let len = d.read_length();
        d.touch(2, 9.0, 9.0, Phase::Down);
        assert_eq!(d.read_data(len).fingers.len(), 1);
        assert_eq!(d.drain()[0].fingers.len(), 2);
    }

    #[test]
    fn every_frame_is_an_edge_and_reset_withdraws_them() {
        const GROUP: u32 = ATTENTION / 32;
        let mut d = Driver::started();
        let gpio = |d: &mut Driver, offset: u32, value: Option<u32>| {
            let ctx = Ctx { ram: &d.bus.ram, irq: &d.bus.irq, now: 0 };
            match value {
                Some(v) => { d.bus.gpio.write(&ctx, offset, Size::Word, v); 0 }
                None => d.bus.gpio.read(&ctx, offset, Size::Word),
            }
        };
        let bit = 1 << (ATTENTION % 32);
        gpio(&mut d, 4 * ATTENTION, Some(0x200 | 5 << 1));
        gpio(&mut d, 0x840 + 4 * GROUP, Some(bit));
        d.touch(1, 1.0, 1.0, Phase::Down);
        d.touch(1, 1.0, 1.0, Phase::Up);
        for left in (0..4).rev() {
            assert_eq!(gpio(&mut d, 0x880 + 4 * GROUP, None), bit);
            gpio(&mut d, 0x880 + 4 * GROUP, Some(bit));
            d.read_frame().unwrap();
            assert_eq!(d.attention(), left != 0);
        }
        assert_eq!(gpio(&mut d, 0x880 + 4 * GROUP, None), 0);

        d.touch(1, 1.0, 1.0, Phase::Down);
        assert!(d.attention());
        d.bus.pad(RESET, false);
        d.touch.poll();
        assert!(!d.attention());
        assert!(!d.touch(1, 1.0, 1.0, Phase::Up));
        d.bus.pad(RESET, true);
        assert!(d.in_loader());
    }

    #[test]
    fn guest_nonsense_is_harmless() {
        let mut state = 1u32;
        let mut random = move || { state ^= state << 13; state ^= state >> 17; state ^= state << 5; state };
        for running in [false, true] {
            let mut d = if running { Driver::started() } else { Driver::new() };
            for _ in 0..3000 {
                let mut out: Vec<u8> = (0..random() % 40).map(|_| random() as u8).collect();
                let first = [0xe1u8, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xeb, 0x18][random() as usize % 9];
                if let Some(b) = out.first_mut() { *b = first }
                if out.len() == 16 && random() % 2 == 0 {
                    let sum = sum16(&out[..14]).to_le_bytes();
                    out[14..].copy_from_slice(&sum);
                }
                d.bus.transfer(&out);
                let phase = [Phase::Down, Phase::Move, Phase::Up, Phase::Cancel][random() as usize % 4];
                d.touch(random() % 8, random() as f32, random() as f32, phase);
                assert!(d.waiting() + to_lift(d.touch.lock().active()) <= QUEUE);
            }
        }
    }
}
