//! Small I2C parts of n42ap: motion sensors, light sensor, compass, connector controller, backlight, amplifier.
//!
//! Evidence. Each part lists the 14G61 driver that was read for it. "Datasheet" means ST LIS3DSH and L3GD20,
//! AMS TSL2581 and AKM AK8963, whose register maps the drivers' use agrees with. The register names of the
//! connector controller, the backlight and the amplifier are descriptive: no public datasheet exists.
//!
//! Clock. `I2cSlave` carries no time, so whatever starts on a register write starts at the next
//! [`SensorBus::tick`]; until then `deadline` answers 0. Tick a bus at its deadline, and ideally with the
//! current time before each transfer. Host inputs are atomics: a browser's main thread must not block.
use super::{I2cSlave, Pins};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

const MILLISECOND: u64 = 24_000;

// ---- Host side ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Orientation {
    Portrait, PortraitUpsideDown,
    /// Home button on the right.
    LandscapeLeft,
    /// Home button on the left.
    LandscapeRight,
    FaceUp, FaceDown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Speaker {
    pub on: bool,
    /// The amplifier's volume register as the driver wrote it: 0x19 is mute, 0x34 its nominal level.
    pub volume: u8,
}

/// Inputs and outputs of the parts. Every method is lock-free and may be called from any thread.
pub struct Host {
    acceleration: AtomicU64,
    rotation: AtomicU64,
    field: AtomicU64,
    millilux: AtomicU32,
    usb: AtomicBool,
    vbus: AtomicBool,
    supply: OnceLock<Box<dyn Fn(bool) + Send + Sync>>,
    backlight_on: AtomicBool,
    backlight_code: AtomicU16,
    /// Amplifier power register in 15:8, volume in 7:0.
    speaker: AtomicU16,
}

fn pack(v: [i16; 3]) -> u64 { v.iter().rev().fold(0, |a, &x| a << 16 | u64::from(x as u16)) }
fn unpack(v: u64) -> [i16; 3] { std::array::from_fn(|i| (v >> (16 * i)) as i16) }

impl Host {
    fn new() -> Self {
        let host = Self {
            acceleration: AtomicU64::new(0), rotation: AtomicU64::new(0), field: AtomicU64::new(0),
            millilux: AtomicU32::new(300_000), usb: AtomicBool::new(true), vbus: AtomicBool::new(true),
            backlight_on: AtomicBool::new(false), backlight_code: AtomicU16::new(BACKLIGHT_MAX),
            speaker: AtomicU16::new(0), supply: OnceLock::new(),
        };
        host.set_orientation(Orientation::Portrait);
        host
    }
    /// Holds the device still in this orientation, with the magnetic field of a place at mid latitude.
    /// Upright the back faces north; lying down the top edge does.
    pub fn set_orientation(&self, o: Orientation) {
        // Horizontal and downward field in 0.1 microtesla.
        const H: i16 = 200;
        const D: i16 = 420;
        let (acceleration, field) = match o {
            Orientation::Portrait => ([0, -1000, 0], [0, -D, -H]),
            Orientation::PortraitUpsideDown => ([0, 1000, 0], [0, D, -H]),
            Orientation::LandscapeLeft => ([-1000, 0, 0], [-D, 0, -H]),
            Orientation::LandscapeRight => ([1000, 0, 0], [D, 0, -H]),
            Orientation::FaceUp => ([0, 0, -1000], [0, H, -D]),
            Orientation::FaceDown => ([0, 0, 1000], [0, H, D]),
        };
        self.set_acceleration(acceleration);
        self.set_magnetic_field(field);
    }
    /// Thousandths of g in iOS axes and sign: lying face up is z = -1000, upright y = -1000.
    pub fn set_acceleration(&self, milli_g: [i16; 3]) { self.acceleration.store(pack(milli_g), Relaxed) }
    /// Tenths of a degree per second around the device axes, right-handed.
    pub fn set_rotation_rate(&self, deci_degrees: [i16; 3]) { self.rotation.store(pack(deci_degrees), Relaxed) }
    /// Tenths of a microtesla along the device axes.
    pub fn set_magnetic_field(&self, deci_microtesla: [i16; 3]) { self.field.store(pack(deci_microtesla), Relaxed) }
    pub fn set_light(&self, millilux: u32) { self.millilux.store(millilux, Relaxed) }
    /// Plugs or unplugs a USB cable with a powered host. The connector controller sees it at the next tick:
    /// its bus' `deadline` answers 0 from here on.
    pub fn set_usb_power(&self, attached: bool) { self.usb.store(attached, Relaxed) }
    /// Whether the connector carries 5 V right now. It collapses when the kernel loads it during the power
    /// handshake, which the kernel checks through the PMU's voltage reading.
    pub fn vbus(&self) -> bool { self.vbus.load(Relaxed) }
    /// Connects the 5 V line to the PMU: `f` gets the level now and on every change, before the guest can
    /// see the event that belongs to it. The first call wins. `f` runs with i2c0's parts locked.
    pub fn connect_supply(&self, f: impl Fn(bool) + Send + Sync + 'static) {
        f(self.vbus());
        let _ = self.supply.set(Box::new(f));
    }
    fn set_vbus(&self, on: bool) {
        if self.vbus.swap(on, Relaxed) != on && let Some(f) = self.supply.get() { f(on) }
    }

    /// A word iOS writes to the DWI controller (0x3f700014) to set the backlight: 0xa0000000 | 11-bit code.
    pub fn set_backlight_word(&self, word: u32) {
        if word >> 28 == 0xa { self.backlight_code.store(word as u16 & BACKLIGHT_MAX, Relaxed) }
    }
    /// LED current as a fraction of full scale; 0 while the driver chip is off. The code is exponential:
    /// the device tree's table has 3 mA at 0x544 and 25 mA at 0x7ff, which is 0.304 % per step.
    pub fn brightness(&self) -> f32 {
        let code = self.backlight_code.load(Relaxed);
        if code == 0 || !self.backlight_on.load(Relaxed) { return 0.0 }
        1.003_04_f32.powi(i32::from(code) - i32::from(BACKLIGHT_MAX))
    }
    pub fn speaker(&self) -> Speaker {
        let v = self.speaker.load(Relaxed);
        Speaker { on: v >> 8 == 0, volume: v as u8 }
    }
}

// ---- Bus side ----

struct Regs { v: [u8; 256], accessed: [u32; 8] }
impl Regs {
    fn new(defaults: &[(u8, u8)]) -> Self {
        let mut regs = Self { v: [0; 256], accessed: [0; 8] };
        for &(reg, v) in defaults { regs.v[usize::from(reg)] = v }
        regs
    }
    fn get(&self, reg: u8) -> u8 { self.v[usize::from(reg)] }
    fn set(&mut self, reg: u8, v: u8) { self.v[usize::from(reg)] = v }
    fn word(&self, low: u8) -> u16 { u16::from_le_bytes([self.get(low), self.get(low.wrapping_add(1))]) }
    /// Records an access to a register that is only stored and read back.
    fn note(&mut self, reg: u8) { self.accessed[usize::from(reg) / 32] |= 1 << (reg % 32) }
}

/// One part. `command` is the byte that follows the address: a register number plus the part's own flags.
trait Chip: Send {
    fn address(&self) -> u8;
    fn select(&mut self, _command: u8) {}
    fn read(&mut self, command: u8) -> u8;
    fn write(&mut self, command: u8, v: u8);
    /// The command in effect for the byte after this one.
    fn next(&self, command: u8) -> u8;
    fn tick(&mut self, _now: u64) {}
    fn deadline(&self) -> Option<u64> { None }
    fn regs(&self) -> &Regs;
}

struct Port { chip: Box<dyn Chip>, command: u8, expect_command: bool }

/// The parts on one I2C bus. Clones share them. `Pins::drive` is called with the bus locked.
#[derive(Clone)]
pub struct SensorBus(Arc<Mutex<Vec<Port>>>);

impl SensorBus {
    fn new(chips: Vec<Box<dyn Chip>>) -> Self {
        let port = |chip| Port { chip, command: 0, expect_command: false };
        Self(Arc::new(Mutex::new(chips.into_iter().map(port).collect())))
    }
    fn lock(&self) -> MutexGuard<'_, Vec<Port>> { self.0.lock().unwrap_or_else(PoisonError::into_inner) }
    pub fn slaves(&self) -> Vec<Box<dyn I2cSlave>> {
        self.lock().iter().enumerate()
            .map(|(index, p)| Box::new(Slave { bus: self.clone(), index, address: p.chip.address() }) as _)
            .collect()
    }
    /// Next guest time at which `tick` must run. Changes with transfers on this bus.
    pub fn deadline(&self) -> Option<u64> { self.lock().iter().filter_map(|p| p.chip.deadline()).min() }
    pub fn tick(&self, now: u64) { for p in self.lock().iter_mut() { p.chip.tick(now) } }
    /// (address, register) pairs that were accessed but are only stored and read back.
    pub fn unmodelled(&self) -> Vec<(u8, u8)> {
        let ports = self.lock();
        let of = |p: &Port| {
            let (address, accessed) = (p.chip.address(), p.chip.regs().accessed);
            (0..=255u8).filter(move |r| accessed[usize::from(r / 32)] >> (r % 32) & 1 != 0).map(move |r| (address, r))
        };
        ports.iter().flat_map(of).collect()
    }
}

struct Slave { bus: SensorBus, index: usize, address: u8 }
impl I2cSlave for Slave {
    fn address(&self) -> u8 { self.address }
    fn start(&mut self, read: bool) -> bool {
        self.bus.lock()[self.index].expect_command = !read;
        true
    }
    fn write(&mut self, byte: u8) -> bool {
        let mut ports = self.bus.lock();
        let p = &mut ports[self.index];
        if p.expect_command {
            p.expect_command = false;
            p.command = byte;
            p.chip.select(byte);
        } else {
            p.chip.write(p.command, byte);
            p.command = p.chip.next(p.command);
        }
        true
    }
    fn read(&mut self) -> u8 {
        let mut ports = self.bus.lock();
        let p = &mut ports[self.index];
        let v = p.chip.read(p.command);
        p.command = p.chip.next(p.command);
        v
    }
}

/// All parts, in the state of a device standing upright and still in a lit room with a USB cable attached.
/// The light sensor also has a node on i2c2; both probe for it, so it must be on one bus only.
pub struct Sensors { pub i2c0: SensorBus, pub i2c1: SensorBus, pub host: Arc<Host> }

impl Sensors {
    pub fn new(pins: Arc<dyn Pins>) -> Self {
        let host = Arc::new(Host::new());
        // The amplifier's fault interrupt, active low. No fault is ever raised.
        pins.drive(AMPLIFIER_PIN, true);
        Self {
            i2c0: SensorBus::new(vec![
                Box::new(Gyroscope::new(pins.clone(), host.clone())),
                Box::new(Tristar::new(pins.clone(), host.clone())),
                Box::new(Backlight { regs: Regs::new(&[]), host: host.clone() }),
                Box::new(Amplifier::new(host.clone())),
            ]),
            i2c1: SensorBus::new(vec![
                Box::new(Accelerometer::new(pins.clone(), host.clone())),
                Box::new(LightSensor::new(pins, host.clone())),
                Box::new(Compass::new(host.clone())),
            ]),
            host,
        }
    }
}

// ---- Shared pieces ----

/// An interrupt output. Remembers its level so that pads are touched on changes only.
struct Line { pins: Arc<dyn Pins>, pin: u32, level: bool }
impl Line {
    fn new(pins: Arc<dyn Pins>, pin: u32, level: bool) -> Self {
        pins.drive(pin, level);
        Self { pins, pin, level }
    }
    fn set(&mut self, level: bool) {
        if level != self.level { self.level = level; self.pins.drive(self.pin, level) }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Timer {
    Off,
    /// Starts at the next tick and then takes this many ticks.
    Armed(u64),
    Due(u64),
}
impl Timer {
    /// True once, when the time has come.
    fn poll(&mut self, now: u64) -> bool {
        match *self {
            Timer::Armed(ticks) => { *self = Timer::Due(now.saturating_add(ticks)); false }
            Timer::Due(due) if due <= now => { *self = Timer::Off; true }
            _ => false,
        }
    }
    fn deadline(self) -> Option<u64> {
        match self { Timer::Off => None, Timer::Armed(_) => Some(0), Timer::Due(due) => Some(due) }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FifoMode { Bypass, Fill, Stream }

/// Sampling and the 32-sample FIFO, the same in both ST parts. The modes that switch on an interrupt event
/// stay in their first phase.
struct Sampler {
    fifo: [[i16; 3]; 32],
    head: usize,
    len: usize,
    latest: [i16; 3],
    /// The output registers hold an unread sample, and whether one was lost.
    fresh: bool,
    lost: bool,
    period: u64,
    timer: Timer,
    /// A conversion has finished since power-up.
    live: bool,
}
impl Sampler {
    fn new() -> Self {
        Self {
            fifo: [[0; 3]; 32], head: 0, len: 0, latest: [0; 3], fresh: false, lost: false, period: 0,
            timer: Timer::Off, live: false,
        }
    }
    /// 0 powers down.
    fn set_period(&mut self, period: u64) {
        if period == self.period { return }
        self.period = period;
        if period == 0 { self.timer = Timer::Off; self.live = false } else { self.timer = Timer::Armed(period) }
    }
    /// Number of conversions that ended up to `now`, as far as the FIFO can tell them apart.
    fn elapsed(&mut self, now: u64) -> usize {
        let Timer::Due(due) = self.timer else { self.timer.poll(now); return 0 };
        if now < due || self.period == 0 { return 0 }
        let n = (now - due) / self.period + 1;
        self.timer = Timer::Due(due.saturating_add(n.saturating_mul(self.period)));
        n.min(33) as usize
    }
    fn push(&mut self, sample: [i16; 3], mode: FifoMode) {
        self.latest = sample;
        self.lost |= self.fresh;
        self.fresh = true;
        self.live = true;
        if mode == FifoMode::Bypass || self.len == 32 && mode == FifoMode::Fill { return }
        if self.len == 32 { self.head = (self.head + 1) % 32; self.len -= 1 }
        self.fifo[(self.head + self.len) % 32] = sample;
        self.len += 1;
    }
    /// Byte `i` (0 to 5) of the output registers. The last one completes the sample.
    fn output(&mut self, i: u8, mode: FifoMode, now: impl FnOnce() -> [i16; 3]) -> u8 {
        let i = usize::from(i);
        let queued = mode != FifoMode::Bypass && self.len != 0;
        // Without the FIFO nobody ticks between two reads, so take over what was converted meanwhile.
        if i == 0 && mode == FifoMode::Bypass && self.live { self.latest = now() }
        let sample = if queued { self.fifo[self.head] } else { self.latest };
        if i == 5 {
            if queued { self.head = (self.head + 1) % 32; self.len -= 1 }
            self.fresh = false;
            self.lost = false;
        }
        sample[i / 2].to_le_bytes()[i % 2]
    }
    fn status(&self, mode: FifoMode) -> u8 {
        let ready = if mode == FifoMode::Bypass { self.fresh } else { self.len != 0 };
        (u8::from(ready) * 0x0f) | (u8::from(self.lost) * 0xf0)
    }
    /// The drivers wait for one sample more than the programmed level, so the flag means "exceeded".
    fn above(&self, level: u8) -> bool { self.len > usize::from(level & 0x1f) }
    fn full(&self) -> bool { self.len == 32 }
    fn source(&self, level: u8) -> u8 {
        u8::from(self.above(level)) << 7 | u8::from(self.full()) << 6 | u8::from(self.len == 0) << 5
            | self.len.min(31) as u8
    }
    fn deadline(&self, every_sample: bool) -> Option<u64> {
        if every_sample || !self.fresh || !self.live { self.timer.deadline() } else { None }
    }
}

fn fifo_mode(control: u8, enabled: bool) -> FifoMode {
    match control >> 5 {
        1 if enabled => FifoMode::Fill,
        2 | 3 if enabled => FifoMode::Stream,
        _ => FifoMode::Bypass,
    }
}

fn clamp(v: i64) -> i16 { v.clamp(i16::MIN.into(), i16::MAX.into()) as i16 }

const OUT_FIRST: u8 = 0x28;
const OUT_LAST: u8 = 0x2d;
const FIFO_CTRL: u8 = 0x2e;
const FIFO_SRC: u8 = 0x2f;
const WHO_AM_I: u8 = 0x0f;
const STATUS: u8 = 0x27;
/// Bit 7 of an ST command advances the register after each byte.
const ST_INCREMENT: u8 = 0x80;

fn st_next(command: u8, increment: bool, mode: FifoMode) -> u8 {
    let reg = command & 0x7f;
    if !increment { return command }
    // In FIFO modes a burst wraps, so that one read drains many samples.
    let next = if reg == OUT_LAST && mode != FifoMode::Bypass { OUT_FIRST } else { (reg + 1) & 0x7f };
    command & ST_INCREMENT | next
}

// ---- Accelerometer ----
//
// ST AP3DSH, register compatible with the LIS3DSH. AppleAP3DSH (0x810f36d0): probe wants register 0x0f to be
// 0x3f; setup writes 0x20..=0x25 in one burst; range in 0x24 bits 5:3 with 0.06, 0.12, 0.18, 0.24 and 0.49 mg per
// digit; fast sampling uses the FIFO and INT1, wake on motion uses state machine 1 and INT2 and acknowledges
// by reading 0x5f; temperature is 36 degrees minus register 0x0c.

/// First and second entry of the node's `interrupts`, both active high.
const ACCEL_INT1: u32 = 0x1e;
const ACCEL_INT2: u32 = 0xe4;
const ACCEL_DEFAULTS: [(u8, u8); 4] = [(0x0c, 11), (0x0d, 0x21), (WHO_AM_I, 0x3f), (A_CTRL6, 0x10)];
const A_STAT: u8 = 0x18;
const A_CTRL4: u8 = 0x20;
const A_CTRL1: u8 = 0x21;
const A_CTRL3: u8 = 0x23;
const A_CTRL5: u8 = 0x24;
const A_CTRL6: u8 = 0x25;
const ACCEL_PERIODS: [u64; 10] =
    [0, 7_680_000, 3_840_000, 1_920_000, 960_000, 480_000, 240_000, 60_000, 30_000, 15_000];

/// One of the two programmable state machines. Conditions on zero crossings and reversed thresholds and all
/// commands except stop and continue are not modelled: the machine then halts and the opcode's register is
/// reported.
#[derive(Default)]
struct StateMachine {
    pc: u8,
    elapsed: u32,
    halted: bool,
    /// Axes under observation.
    axes: u8,
    fired: bool,
    /// The axes that caused the last event.
    event: u8,
}

impl StateMachine {
    fn restart(&mut self, mask: u8) {
        *self = Self { axes: mask & 0xfc, fired: self.fired, event: self.event, ..Self::default() };
    }

    /// Mask bits (+x, -x, +y, -y, +z, -z from bit 7 down) whose value is above the threshold.
    fn above(&self, threshold: u8, v: [i16; 3], signed: bool) -> u8 {
        let limit = i32::from(threshold & 0x7f) * 256;
        let mut hits = 0;
        for (i, v) in v.into_iter().enumerate() {
            let v = i32::from(v);
            let (plus, minus) = if signed { (v, -v) } else { (v.abs(), v.abs()) };
            hits |= u8::from(plus > limit) << (7 - 2 * i) | u8::from(minus > limit) << (6 - 2 * i);
        }
        hits & self.axes
    }

    /// Runs one sample. Returns the register of an opcode that is not modelled.
    fn step(&mut self, regs: &Regs, base: u8, v: [i16; 3]) -> Option<u8> {
        if self.halted { return None }
        let settings = regs.get(base + 0x1b);
        let mask = regs.get(base + 0x1a);
        self.elapsed = self.elapsed.saturating_add(1);
        for _ in 0..17 {
            let at = base + self.pc;
            let (reset, next) = (regs.get(at) >> 4, regs.get(at) & 15);
            if reset == next {
                if next > 1 { self.halted = true; return Some(at) }
                if settings & 1 != 0 { self.fired = true; self.event = self.axes }
                if next == 0 { self.halted = true } else { self.restart(mask) }
                return None;
            }
            let (high, low) = (self.above(regs.get(base + 0x17), v, settings & 0x20 != 0),
                self.above(regs.get(base + 0x16), v, settings & 0x20 != 0));
            let test = |condition| Some(match condition {
                0 => false,
                1 => self.elapsed >= regs.word(base + 0x14).into(),
                2 => self.elapsed >= regs.word(base + 0x12).into(),
                3 => self.elapsed >= regs.get(base + 0x11).into(),
                4 => self.elapsed >= regs.get(base + 0x10).into(),
                5 => high != 0,
                6 => low != 0,
                7 => high != self.axes,
                8 => low != self.axes,
                9 => high == self.axes,
                10 => low == 0,
                _ => return None,
            });
            let (Some(reset), Some(advance)) = (test(reset), test(next)) else { self.halted = true; return Some(at) };
            if reset { self.restart(mask); return None }
            if !advance { return None }
            // Later conditions look at the axes that crossed the threshold.
            match next { 5 => self.axes = high, 6 => self.axes = low, _ => {} }
            self.pc = (self.pc + 1) % 16;
            self.elapsed = 0;
            let op = regs.get(base + self.pc);
            if op >> 4 != op & 15 { return None }
        }
        None
    }
}

struct Accelerometer {
    regs: Regs,
    sampler: Sampler,
    machines: [StateMachine; 2],
    int1: Line,
    int2: Line,
    host: Arc<Host>,
}

impl Accelerometer {
    fn new(pins: Arc<dyn Pins>, host: Arc<Host>) -> Self {
        Self {
            regs: Regs::new(&ACCEL_DEFAULTS), sampler: Sampler::new(), machines: Default::default(),
            int1: Line::new(pins.clone(), ACCEL_INT1, false), int2: Line::new(pins, ACCEL_INT2, false), host,
        }
    }
    fn mode(&self) -> FifoMode { fifo_mode(self.regs.get(FIFO_CTRL), self.regs.get(A_CTRL6) & 0x40 != 0) }
    fn sample(&self) -> [i16; 3] {
        let micro_g = match self.regs.get(A_CTRL5) >> 3 & 7 { 0 => 60, 1 => 120, 2 => 180, 3 => 240, _ => 490 };
        let enabled = self.regs.get(A_CTRL4);
        let v = unpack(self.host.acceleration.load(Relaxed)).map(i64::from);
        // Inverse of the node's `orientation`.
        let v = [v[0], v[1], -v[2]];
        std::array::from_fn(|i| if enabled >> i & 1 != 0 { clamp(v[i] * 1000 / micro_g) } else { 0 })
    }
    fn running(&self, i: u8) -> bool {
        self.regs.get(A_CTRL1 + i) & 1 != 0 && !self.machines[usize::from(i)].halted
    }
    fn update(&mut self) {
        let (ctrl3, ctrl6, level) = (self.regs.get(A_CTRL3), self.regs.get(A_CTRL6), self.regs.get(FIFO_CTRL));
        let s = &self.sampler;
        let queue = self.mode() != FifoMode::Bypass;
        let fired = |pin| (0..2).any(|i| self.machines[i].fired && self.regs.v[usize::from(A_CTRL1) + i] >> 3 & 1 == pin);
        let int1 = ctrl3 & 0x80 != 0 && s.status(self.mode()) & 0x0f != 0
            || queue && (ctrl6 & 2 != 0 && s.full() || ctrl6 & 4 != 0 && s.above(level) || ctrl6 & 8 != 0 && s.len == 0)
            || fired(0);
        let int2 = fired(1);
        let active = ctrl3 & 0x40 != 0;
        // A disabled output floats and is read as inactive.
        self.int1.set(ctrl3 & 0x08 != 0 && int1 == active);
        self.int2.set(ctrl3 & 0x10 != 0 && int2 == active);
    }
}

impl Chip for Accelerometer {
    fn address(&self) -> u8 { 0x1d }
    fn regs(&self) -> &Regs { &self.regs }
    fn next(&self, command: u8) -> u8 {
        st_next(command, command & ST_INCREMENT != 0 || self.regs.get(A_CTRL6) & 0x10 != 0, self.mode())
    }
    fn read(&mut self, command: u8) -> u8 {
        let reg = command & 0x7f;
        let mode = self.mode();
        let v = match reg {
            0x0c..=WHO_AM_I | A_CTRL4..=A_CTRL6 | FIFO_CTRL => self.regs.get(reg),
            A_STAT => u8::from(self.machines[0].fired) << 3 | u8::from(self.machines[1].fired) << 2
                | u8::from(self.sampler.lost) << 1 | self.sampler.status(mode) & 1,
            STATUS => self.sampler.status(mode),
            OUT_FIRST..=OUT_LAST => {
                let now = self.sample();
                self.sampler.output(reg - OUT_FIRST, mode, || now)
            }
            FIFO_SRC => self.sampler.source(self.regs.get(FIFO_CTRL)),
            0x5f | 0x7f => {
                let m = &mut self.machines[usize::from(reg == 0x7f)];
                if std::mem::take(&mut m.fired) { m.event } else { 0 }
            }
            0x40..=0x7f => self.regs.get(reg),
            _ => { self.regs.note(reg); self.regs.get(reg) }
        };
        self.update();
        v
    }
    fn write(&mut self, command: u8, v: u8) {
        let reg = command & 0x7f;
        match reg {
            0x0c..=WHO_AM_I | A_STAT | STATUS..=OUT_LAST | FIFO_SRC | 0x5f | 0x7f => return,
            A_CTRL1 | 0x22 => {
                let i = reg - A_CTRL1;
                if v & 1 != 0 && self.regs.get(reg) & 1 == 0 {
                    self.machines[usize::from(i)].restart(self.regs.get(0x5a + 0x20 * i));
                }
                self.regs.set(reg, v);
            }
            A_CTRL3 if v & 1 != 0 => {
                // Soft reset.
                let accessed = self.regs.accessed;
                self.regs = Regs::new(&ACCEL_DEFAULTS);
                self.regs.accessed = accessed;
                self.sampler = Sampler::new();
                self.machines = Default::default();
            }
            A_CTRL6 => self.regs.set(reg, v & 0x7f),
            A_CTRL4..=A_CTRL5 | FIFO_CTRL | 0x40..=0x7f => self.regs.set(reg, v),
            _ => { self.regs.note(reg); self.regs.set(reg, v) }
        }
        let rate = usize::from(self.regs.get(A_CTRL4) >> 4);
        self.sampler.set_period(ACCEL_PERIODS.get(rate).copied().unwrap_or(0));
        if self.mode() == FifoMode::Bypass { self.sampler.len = 0 }
        self.update();
    }
    fn tick(&mut self, now: u64) {
        let n = self.sampler.elapsed(now);
        if n == 0 { return }
        let (sample, mode) = (self.sample(), self.mode());
        for _ in 0..n {
            self.sampler.push(sample, mode);
            for i in 0..2 {
                let m = &mut self.machines[usize::from(i)];
                // Pulsed instead of latched interrupts end with the next sample.
                if self.regs.get(A_CTRL3) & 0x20 != 0 { m.fired = false }
                if self.regs.get(A_CTRL1 + i) & 1 == 0 { continue }
                if let Some(reg) = m.step(&self.regs, 0x40 + 0x20 * i, sample) { self.regs.note(reg) }
            }
        }
        self.update();
    }
    fn deadline(&self) -> Option<u64> {
        self.sampler.deadline(self.mode() != FifoMode::Bypass || self.running(0) || self.running(1))
    }
}

// ---- Gyroscope ----
//
// ST AP3GDL, register compatible with the L3GD20. AppleAP3GDL (0x80e544c0): probe accepts 0xd3, 0xd4, 0xd5 and
// 0xd7 in register 0x0f; 0xd4 is the L3GD20's documented value. Setup writes 0x20..=0x24, range in 0x23 bits 5:4
// with 8.75, 17.5 and 70 mdps per digit; the FIFO reports on INT2; INT1 reads the event source at 0x31;
// temperature is 36 degrees minus register 0x26. Its rates are nominal: 100, 200, 400 and 800 Hz.
//
// Not modelled: the high-pass filter, the WAIT bit of the INT1 duration and the undocumented bit 7 of
// register 0x13 that the driver sets.

const GYRO_INT1: u32 = 0xe1;
const GYRO_INT2: u32 = 0x43;
const G_CTRL1: u8 = 0x20;
const G_CTRL3: u8 = 0x22;
const G_CTRL4: u8 = 0x23;
const G_CTRL5: u8 = 0x24;
const G_INT_CFG: u8 = 0x30;
const G_INT_SRC: u8 = 0x31;
const G_INT_DURATION: u8 = 0x38;
const GYRO_PERIODS: [u64; 4] = [240_000, 120_000, 60_000, 30_000];

struct Gyroscope {
    regs: Regs,
    sampler: Sampler,
    /// INT1 event bits of the last sample (or the latched ones), and for how many samples they held.
    source: u8,
    held: u32,
    int1: Line,
    int2: Line,
    host: Arc<Host>,
}

impl Gyroscope {
    fn new(pins: Arc<dyn Pins>, host: Arc<Host>) -> Self {
        Self {
            regs: Regs::new(&[(WHO_AM_I, 0xd4), (G_CTRL1, 0x07), (0x26, 11)]), sampler: Sampler::new(),
            source: 0, held: 0, int1: Line::new(pins.clone(), GYRO_INT1, false),
            int2: Line::new(pins, GYRO_INT2, false), host,
        }
    }
    fn mode(&self) -> FifoMode { fifo_mode(self.regs.get(FIFO_CTRL), self.regs.get(G_CTRL5) & 0x40 != 0) }
    fn sample(&self) -> [i16; 3] {
        let micro_dps = match self.regs.get(G_CTRL4) >> 4 & 3 { 0 => 8_750, 1 => 17_500, _ => 70_000 };
        let v = unpack(self.host.rotation.load(Relaxed)).map(i64::from);
        // Inverse of the node's `orientation`.
        [-v[0], v[1], -v[2]].map(|v| clamp(v * 100_000 / micro_dps))
    }
    fn events(&mut self, sample: [i16; 3]) {
        let config = self.regs.get(G_INT_CFG);
        let mut hits = 0;
        for (i, v) in (0u8..).zip(sample) {
            let limit = u16::from_be_bytes([self.regs.get(0x32 + 2 * i) & 0x7f, self.regs.get(0x33 + 2 * i)]);
            let hit = if v.unsigned_abs() > limit { 2 } else { 1 };
            hits |= hit << (2 * i);
        }
        hits &= config & 0x3f;
        let met = if config & 0x80 != 0 { hits != 0 && hits == config & 0x3f } else { hits != 0 };
        self.held = if met { self.held.saturating_add(1) } else { 0 };
        let active = self.held > u32::from(self.regs.get(G_INT_DURATION) & 0x7f);
        let latched = config & 0x40 != 0 && self.source & 0x40 != 0;
        if !latched { self.source = u8::from(active) << 6 | hits }
    }
    fn update(&mut self) {
        let ctrl3 = self.regs.get(G_CTRL3);
        let (s, mode) = (&self.sampler, self.mode());
        let queue = mode != FifoMode::Bypass;
        let int1 = ctrl3 & 0x80 != 0 && self.source & 0x40 != 0;
        let int2 = ctrl3 & 8 != 0 && s.status(mode) & 0x0f != 0
            || queue && (ctrl3 & 4 != 0 && s.above(self.regs.get(FIFO_CTRL)) || ctrl3 & 2 != 0 && s.full()
                || ctrl3 & 1 != 0 && s.len == 0);
        self.int1.set(int1 != (ctrl3 & 0x20 != 0));
        self.int2.set(int2);
    }
}

impl Chip for Gyroscope {
    fn address(&self) -> u8 { 0x6a }
    fn regs(&self) -> &Regs { &self.regs }
    fn next(&self, command: u8) -> u8 { st_next(command, command & ST_INCREMENT != 0, self.mode()) }
    fn read(&mut self, command: u8) -> u8 {
        let reg = command & 0x7f;
        let mode = self.mode();
        let v = match reg {
            WHO_AM_I | G_CTRL1..=0x26 | FIFO_CTRL | G_INT_CFG | 0x32..=G_INT_DURATION => self.regs.get(reg),
            STATUS => self.sampler.status(mode),
            OUT_FIRST..=OUT_LAST => {
                let now = self.sample();
                // Bit 6 of CTRL4 selects big-endian output.
                let i = (reg - OUT_FIRST) ^ (self.regs.get(G_CTRL4) >> 6 & 1);
                self.sampler.output(i, mode, || now)
            }
            FIFO_SRC => self.sampler.source(self.regs.get(FIFO_CTRL)),
            G_INT_SRC => std::mem::take(&mut self.source),
            _ => { self.regs.note(reg); self.regs.get(reg) }
        };
        self.update();
        v
    }
    fn write(&mut self, command: u8, v: u8) {
        let reg = command & 0x7f;
        match reg {
            WHO_AM_I | 0x26..=OUT_LAST | FIFO_SRC | G_INT_SRC => return,
            // The boot bit reloads the factory trim and clears itself.
            G_CTRL5 => self.regs.set(reg, v & 0x7f),
            G_CTRL1..=0x25 | FIFO_CTRL | 0x32..=G_INT_DURATION => self.regs.set(reg, v),
            G_INT_CFG => { self.regs.set(reg, v); self.source = 0; self.held = 0 }
            _ => { self.regs.note(reg); self.regs.set(reg, v) }
        }
        let ctrl1 = self.regs.get(G_CTRL1);
        // Powered but without any axis the part sleeps.
        let on = ctrl1 & 8 != 0 && ctrl1 & 7 != 0;
        self.sampler.set_period(if on { GYRO_PERIODS[usize::from(ctrl1 >> 6)] } else { 0 });
        if self.mode() == FifoMode::Bypass { self.sampler.len = 0 }
        self.update();
    }
    fn tick(&mut self, now: u64) {
        let n = self.sampler.elapsed(now);
        if n == 0 { return }
        let (sample, mode) = (self.sample(), self.mode());
        for _ in 0..n {
            self.sampler.push(sample, mode);
            if self.regs.get(G_INT_CFG) & 0x3f != 0 { self.events(sample) }
        }
        self.update();
    }
    fn deadline(&self) -> Option<u64> {
        self.sampler.deadline(self.mode() != FifoMode::Bypass || self.regs.get(G_INT_CFG) & 0x3f != 0)
    }
}

// ---- Ambient light sensor ----
//
// AMS TSL2581. AppleTSL2581 (0x8083976c): with `probe-for-hardware` any answered read of register 0 counts as
// present, no identity is compared, and the interrupt pad must not be stuck low. Commands have bit 7 set; the
// driver reads the data one byte at a time, writes thresholds as words (0xa3, 0xa5) and clears the interrupt
// with the special function 0xe1. A cycle is 2.7 ms.

const LIGHT_INT: u32 = 0xe6;
const L_CONTROL: u8 = 0x00;
const L_TIMING: u8 = 0x01;
const L_INTERRUPT: u8 = 0x02;
const L_GAIN: u8 = 0x07;
const L_ID: u8 = 0x12;
const L_DATA: u8 = 0x14;
const LIGHT_CYCLE: u64 = 64_800;

struct LightSensor {
    regs: Regs,
    timer: Timer,
    channels: [u16; 2],
    /// High bytes, held from the read of the low byte.
    high: [u8; 2],
    outside: u8,
    pending: bool,
    int: Line,
    host: Arc<Host>,
}

impl LightSensor {
    fn new(pins: Arc<dyn Pins>, host: Arc<Host>) -> Self {
        Self {
            regs: Regs::new(&[(L_ID, 0x90)]), timer: Timer::Off, channels: [0; 2], high: [0; 2],
            outside: 0, pending: false, int: Line::new(pins, LIGHT_INT, true), host,
        }
    }
    fn cycles(&self) -> u64 { u64::from(self.regs.get(L_TIMING).wrapping_neg()) }
    /// Inverts the driver's formula for the node's uncalibrated curve 3, lux = (10486 ch0 - 27034 ch1) / 2^14 at
    /// 148 cycles and gain 8, for light with an infrared share of ch1 = 0.2 ch0.
    fn convert(&self) -> [u16; 2] {
        let gain = match self.regs.get(L_GAIN) & 3 { 0 => [1, 1], 1 => [8, 8], 2 => [16, 16], _ => [107, 115] };
        let cycles = self.cycles();
        // 200 klx is more than direct sunlight; the bound keeps the product within 64 bits.
        let light = u64::from(self.host.millilux.load(Relaxed).min(200_000_000)) * cycles;
        let limit = (cycles * 1024).saturating_sub(1).min(0xffff);
        // 16384 / (10486 - 0.2 * 27034) counts per lux, in millilux and at the reference setting.
        let count = |gain: u64, share: u64| (light * gain * 16_384 * 2 * share / (50_792 * 1000 * 148 * 8)).min(limit) as u16;
        [count(gain[0], 5), count(gain[1], 1)]
    }
    fn update(&mut self) {
        self.int.set(!(self.pending && self.regs.get(L_INTERRUPT) & 0x30 != 0));
    }
    fn restart(&mut self) {
        let on = self.regs.get(L_CONTROL) & 3 == 3 && self.cycles() != 0;
        self.timer = if on { Timer::Armed(self.cycles() * LIGHT_CYCLE) } else { Timer::Off };
    }
}

impl Chip for LightSensor {
    fn address(&self) -> u8 { 0x29 }
    fn regs(&self) -> &Regs { &self.regs }
    fn select(&mut self, command: u8) {
        if command == 0xe1 { self.pending = false; self.update() }
    }
    fn next(&self, command: u8) -> u8 {
        match command >> 5 & 3 {
            1 | 2 => command & 0xe0 | (command + 1) & 0x1f,
            _ => command,
        }
    }
    fn read(&mut self, command: u8) -> u8 {
        let reg = command & 0x1f;
        match reg {
            _ if command & 0x80 == 0 || command >> 5 & 3 == 3 => 0,
            L_CONTROL => self.regs.get(reg) | u8::from(self.pending) << 5,
            L_TIMING..=L_GAIN | L_ID => self.regs.get(reg),
            L_DATA..=0x17 => {
                let channel = usize::from(reg - L_DATA) / 2;
                if reg & 1 != 0 { return self.high[channel] }
                let [low, high] = self.channels[channel].to_le_bytes();
                self.high[channel] = high;
                low
            }
            _ => { self.regs.note(reg); self.regs.get(reg) }
        }
    }
    fn write(&mut self, command: u8, v: u8) {
        if command & 0x80 == 0 || command >> 5 & 3 == 3 { return }
        let reg = command & 0x1f;
        let old = self.regs.get(reg);
        match reg {
            L_ID..=0x17 => return,
            // Bits 4 (data valid) and 5 (interrupt) are status.
            L_CONTROL => {
                self.regs.set(reg, v & 3 | if v & 3 == 3 { old & 0x10 } else { 0 });
                if (v ^ old) & 3 != 0 { self.restart() }
            }
            L_TIMING => { self.regs.set(reg, v); if v != old { self.restart() } }
            L_INTERRUPT => { self.regs.set(reg, v); self.outside = 0 }
            0x03..=L_GAIN => self.regs.set(reg, v),
            _ => { self.regs.note(reg); self.regs.set(reg, v) }
        }
        self.update();
    }
    fn tick(&mut self, now: u64) {
        if !self.timer.poll(now) { return }
        self.timer = Timer::Due(now.saturating_add(self.cycles() * LIGHT_CYCLE));
        self.channels = self.convert();
        self.regs.set(L_CONTROL, self.regs.get(L_CONTROL) | 0x10);
        let config = self.regs.get(L_INTERRUPT);
        let inside = (self.regs.word(0x03)..=self.regs.word(0x05)).contains(&self.channels[0]);
        self.outside = if inside { 0 } else { self.outside.saturating_add(1) };
        // Persistence 0 reports every conversion; interrupt mode 3 is a test mode that always reports.
        let persistence = config & 15;
        self.pending |= config & 0x30 != 0
            && (config & 0x30 == 0x30 || persistence == 0 || self.outside >= persistence);
        self.update();
    }
    fn deadline(&self) -> Option<u64> { self.timer.deadline() }
}

// ---- Compass ----
//
// AKM AK8963. AppleAKM8963 (0x812c89cc): probe only needs register 0 to answer and logs it, 0x48 is the
// datasheet's identity. Setup reads the factory sensitivity in fuse mode, then uses single 16-bit measurements
// (0x11), waits 7.3 ms and polls for up to 0.1 s. Mode 9, which the datasheet lacks, measures the temperature: status bit
// 4, then 35 + (120 - register 0x13) * 10 / 16 degrees. The node has no interrupt.
//
// Not modelled: the external trigger mode, the self-test field and switching the I2C interface off.

const C_ST1: u8 = 0x02;
const C_ST2: u8 = 0x09;
const C_CNTL1: u8 = 0x0a;
const C_CNTL2: u8 = 0x0b;
const C_TEMPERATURE: u8 = 0x13;
const COMPASS_CONVERSION: u64 = 172_800;

struct Compass {
    regs: Regs,
    timer: Timer,
    field: [i16; 3],
    ready: bool,
    lost: bool,
    warm: bool,
    overflow: bool,
    /// The data registers are being read and must not change until ST2 is.
    held: bool,
    host: Arc<Host>,
}

impl Compass {
    fn new(host: Arc<Host>) -> Self {
        Self {
            // A sensitivity of 128 means a factor of one. Temperature: 25 degrees.
            regs: Regs::new(&[(0x00, 0x48), (0x01, 0x9a), (0x10, 128), (0x11, 128), (0x12, 128), (C_TEMPERATURE, 136)]),
            timer: Timer::Off, field: [0; 3], ready: false, lost: false, warm: false, overflow: false, held: false, host,
        }
    }
    fn mode(&self) -> u8 { self.regs.get(C_CNTL1) & 15 }
    fn start(&mut self) {
        self.timer = match self.mode() {
            1 | 8 | 9 => Timer::Armed(COMPASS_CONVERSION),
            2 => Timer::Armed(3_000_000),
            6 => Timer::Armed(240_000),
            _ => Timer::Off,
        };
    }
    fn measure(&mut self) {
        let field = unpack(self.host.field.load(Relaxed)).map(i64::from);
        // 0.15 microtesla per digit with 16 bits, 0.6 with 14.
        let (per_digit, limit) = if self.regs.get(C_CNTL1) & 0x10 != 0 { (15, 32_760) } else { (60, 8_190) };
        self.overflow = field.iter().map(|v| v.abs()).sum::<i64>() >= 49_120;
        self.field = field.map(|v| (v * 10 / per_digit).clamp(-limit, limit) as i16);
        self.lost |= self.ready;
        self.ready = true;
    }
}

impl Chip for Compass {
    fn address(&self) -> u8 { 0x0c }
    fn regs(&self) -> &Regs { &self.regs }
    fn next(&self, command: u8) -> u8 { match command { 0x0c => 0, 0x12 => 0x10, c => c.wrapping_add(1) } }
    fn read(&mut self, reg: u8) -> u8 {
        match reg {
            0x00 | 0x01 | C_CNTL1 | C_CNTL2 => self.regs.get(reg),
            C_ST1 => u8::from(self.ready) | u8::from(self.lost) << 1 | u8::from(self.warm) << 4,
            0x03..=0x08 => {
                self.ready = false;
                self.held = matches!(self.mode(), 2 | 6);
                let i = usize::from(reg - 3);
                self.field[i / 2].to_le_bytes()[i % 2]
            }
            C_ST2 => {
                self.ready = false;
                self.lost = false;
                self.held = false;
                self.regs.get(C_CNTL1) & 0x10 | u8::from(self.overflow) << 3
            }
            // The fuses are only connected in their own mode.
            0x10..=0x12 => if self.mode() == 15 { self.regs.get(reg) } else { 0 },
            C_TEMPERATURE => { self.warm = false; self.regs.get(reg) }
            _ => { self.regs.note(reg); self.regs.get(reg) }
        }
    }
    fn write(&mut self, reg: u8, v: u8) {
        match reg {
            0x00..=C_ST2 | 0x10..=C_TEMPERATURE => {}
            C_CNTL1 => {
                self.regs.set(reg, v);
                self.ready = false;
                self.warm = false;
                self.held = false;
                self.start();
            }
            C_CNTL2 if v & 1 != 0 => {
                let accessed = self.regs.accessed;
                *self = Self::new(self.host.clone());
                self.regs.accessed = accessed;
            }
            C_CNTL2 => {}
            _ => { self.regs.note(reg); self.regs.set(reg, v) }
        }
    }
    fn tick(&mut self, now: u64) {
        if !self.timer.poll(now) { return }
        match self.mode() {
            9 => self.warm = true,
            2 | 6 => {
                if self.held { self.lost = true } else { self.measure() }
                self.start();
                self.timer.poll(now);
                return;
            }
            _ => self.measure(),
        }
        // One-shot modes end in power-down; the output width stays.
        self.regs.set(C_CNTL1, self.regs.get(C_CNTL1) & 0x10);
    }
    fn deadline(&self) -> Option<u64> { self.timer.deadline() }
}

// ---- Connector controller ----
//
// "Tristar", NXP CBTL1608 or TI THS7383. The node's `compatible` selects AppleTriStarBuiltIn with the class
// AppleTHS7383 (0x80a743b4), from which the registers are taken. Its start only needs register 0x0f to answer; the
// value is published, not compared, and the real one is unknown. The accessory protocol and the cable's identifier
// 10 0c 00 00 00 00 are described at nyansatan.github.io/lightning.
//
// The pin multiplexers (0x01 to 0x03) are stored without effect: no debug or UART cable is modelled. The cable
// answers requests 0x70, 0x72, 0x74, 0x76, 0x78 and 0x7a, with empty serial numbers. It ignores all others, above all
// 0x84, which tells an accessory the phone's model and system version. Silence raises no event: the driver's own
// 100 ms timer ends the request, and only that result (0x809e5a3c, states 19 and 20) makes it go on. Event bit 5 is
// for damaged replies, which the driver repeats 20 times; it is never raised.
//
// Power handshake (0x809eb73c). After request 0x70 without its bit 7 the cable only passes a trickle. The driver
// expects the voltage to be there, loads the line (control bit 0), expects the voltage to collapse, and then sends
// 0x70 with bit 7, which allows the full current. A line that is dead before the load makes it start over; one that
// stands the load is reported as "power handshake verification failed". A cable lifts the limit by itself after
// about 20 ms; here it stays until bit 7 or a new identification, because a slow guest would miss the time.

const TRISTAR_INT: u32 = 0x1f;
const T_CONTROL: u8 = 0x05;
const T_STATUS: u8 = 0x0c;
const T_EVENT: u8 = 0x0d;
const T_MASK: u8 = 0x0e;
const T_REVISION: u8 = 0x0f;
/// Requests are written from here upwards; replies end at `T_FIFO_END` and run downwards.
const T_FIFO: u8 = 0x20;
const T_FIFO_END: u8 = 0x3f;
const T_START: u8 = 0x40;
const T_REPLY_LENGTH: u8 = 0x41;

const EVENT_POWER: u8 = 0x01;
const EVENT_CONNECT: u8 = 0x04;
const EVENT_IDENTIFIED: u8 = 0x08;
const EVENT_REPLY: u8 = 0x10;

const CONTROL_LOAD: u8 = 0x01;
const CONTROL_REORIENT: u8 = 0x02;
const CONTROL_BREAK: u8 = 0x04;
const CONTROL_ID_RESET: u8 = 0x08;

const CABLE_ID: [u8; 7] = [0x75, 0x10, 0x0c, 0, 0, 0, 0];

struct Tristar {
    regs: Regs,
    attached: bool,
    identified: bool,
    vbus: bool,
    events: u8,
    identify: Timer,
    transfer: Timer,
    /// The cable limits the current, so that the line cannot stand the controller's load.
    limited: bool,
    request_length: usize,
    reply_length: usize,
    int: Line,
    host: Arc<Host>,
}

impl Tristar {
    /// Starts with the cable already identified, as iBoot leaves it.
    fn new(pins: Arc<dyn Pins>, host: Arc<Host>) -> Self {
        let mut t = Self {
            regs: Regs::new(&[(T_MASK, 0xff), (T_REVISION, 0x10)]), attached: true, identified: false, vbus: true, events: 0,
            identify: Timer::Off, transfer: Timer::Off, limited: false, request_length: 1, reply_length: 1,
            int: Line::new(pins, TRISTAR_INT, false), host,
        };
        t.identify();
        t
    }
    fn reply(&mut self, reply: &[u8]) {
        for (reg, &b) in (T_FIFO..=T_FIFO_END).rev().zip(reply) { self.regs.set(reg, b) }
    }
    /// The controller asks for the identifier on its own, with the host number 2.
    fn identify(&mut self) {
        for (reg, b) in (T_FIFO..).zip([0x74, 0x00, 0x02]) { self.regs.set(reg, b) }
        self.reply(&CABLE_ID);
        self.identified = true;
        self.limited = false;
        self.update_vbus();
    }
    fn update_vbus(&mut self) {
        let on = self.attached && !(self.limited && self.regs.get(T_CONTROL) & CONTROL_LOAD != 0);
        if self.vbus != on { self.events |= EVENT_POWER }
        self.vbus = on;
        self.host.set_vbus(on);
    }
    fn finish_transfer(&mut self) {
        let mut reply = [0; 32];
        let known = self.attached && self.regs.get(T_CONTROL) & CONTROL_ID_RESET == 0;
        let request = self.regs.get(T_FIFO);
        match request {
            _ if !known => return,
            0x70 => {
                self.limited = self.request_length < 2 || self.regs.get(T_FIFO + 1) & 0x80 == 0;
                self.update_vbus();
            }
            0x72 | 0x76 | 0x78 | 0x7a => {}
            0x74 => {
                reply[..CABLE_ID.len()].copy_from_slice(&CABLE_ID);
                self.limited = false;
                self.update_vbus();
            }
            _ => return,
        }
        reply[0] = request | 1;
        self.reply(&reply[..self.reply_length]);
        self.events |= EVENT_REPLY;
    }
    fn update(&mut self) { self.int.set(self.events & !self.regs.get(T_MASK) != 0) }
}

impl Chip for Tristar {
    fn address(&self) -> u8 { 0x1a }
    fn regs(&self) -> &Regs { &self.regs }
    fn next(&self, command: u8) -> u8 { command.wrapping_add(1) }
    fn read(&mut self, reg: u8) -> u8 {
        match reg {
            // Bits 1:0 supply present, 2 nothing connected, 6 the plug is upside down, 7 identified.
            T_STATUS => (u8::from(self.vbus) * 3) | u8::from(!self.attached) << 2 | u8::from(self.identified) << 7,
            T_EVENT => {
                let events = std::mem::take(&mut self.events);
                self.update();
                events
            }
            T_CONTROL | T_MASK | T_REVISION | T_FIFO..=T_REPLY_LENGTH => self.regs.get(reg),
            _ => { self.regs.note(reg); self.regs.get(reg) }
        }
    }
    fn write(&mut self, reg: u8, v: u8) {
        match reg {
            T_STATUS | T_EVENT | T_REVISION => {}
            T_MASK => { self.regs.set(reg, v); self.update() }
            T_CONTROL => {
                let was_reset = self.regs.get(reg) & CONTROL_ID_RESET != 0;
                self.regs.set(reg, v & !(CONTROL_REORIENT | CONTROL_BREAK));
                if v & CONTROL_ID_RESET != 0 {
                    self.identified = false;
                    self.identify = Timer::Off;
                } else if (was_reset || v & CONTROL_REORIENT != 0) && self.attached {
                    self.identified = false;
                    self.identify = Timer::Armed(3 * MILLISECOND);
                }
                self.update_vbus();
                self.update();
            }
            T_FIFO..=T_FIFO_END => self.regs.set(reg, v),
            // Bit 0 cancels. Both lengths are stored as (n - 1) * 2.
            T_REPLY_LENGTH if v & 1 != 0 => self.transfer = Timer::Off,
            T_REPLY_LENGTH => self.reply_length = usize::from(v >> 1).min(31) + 1,
            T_START => if v & 1 != 0 {
                self.request_length = usize::from(v >> 1).min(31) + 1;
                self.transfer = Timer::Armed(MILLISECOND);
            },
            _ => { self.regs.note(reg); self.regs.set(reg, v) }
        }
    }
    fn tick(&mut self, now: u64) {
        let attached = self.host.usb.load(Relaxed);
        if attached != self.attached {
            self.attached = attached;
            self.identified = false;
            self.events |= EVENT_CONNECT;
            self.limited = false;
            self.update_vbus();
            let wait = attached && self.regs.get(T_CONTROL) & CONTROL_ID_RESET == 0;
            self.identify = if wait { Timer::Armed(3 * MILLISECOND) } else { Timer::Off };
        }
        if self.identify.poll(now) { self.identify(); self.events |= EVENT_IDENTIFIED }
        if self.transfer.poll(now) { self.finish_transfer() }
        self.update();
    }
    fn deadline(&self) -> Option<u64> {
        if self.host.usb.load(Relaxed) != self.attached { return Some(0) }
        [self.identify, self.transfer].into_iter().filter_map(Timer::deadline).min()
    }
}

// ---- Backlight ----
//
// TI LM3534. AppleLMBacklight (0x80e0c258) reads four registers from 0x10, compares nothing, and switches the
// LEDs with bit 0 of 0x10. It never writes a brightness: AppleARMBacklight sends that through
// `function-backlight_update` to the DWI controller, see `Host::set_backlight_word`.

const B_CONFIG: u8 = 0x10;
const BACKLIGHT_MAX: u16 = 0x7ff;

struct Backlight { regs: Regs, host: Arc<Host> }
impl Chip for Backlight {
    fn address(&self) -> u8 { 0x63 }
    fn regs(&self) -> &Regs { &self.regs }
    fn next(&self, command: u8) -> u8 { command.wrapping_add(1) }
    fn read(&mut self, reg: u8) -> u8 {
        if reg != B_CONFIG { self.regs.note(reg) }
        self.regs.get(reg)
    }
    fn write(&mut self, reg: u8, v: u8) {
        self.regs.set(reg, v);
        if reg == B_CONFIG { self.host.backlight_on.store(v & 1 != 0, Relaxed) } else { self.regs.note(reg) }
    }
}

// ---- Speaker amplifier ----
//
// Cirrus Logic CS35L19, control port only. AppleCS35L19Amp (0x80db1de4) reads three bytes from register 1 with the
// increment bit set and wants 35 ax; a1 9x is the CS35L19. A revision in register 5 from 0xb0 on makes the
// driver write extra tuning. Register 6 is the power control (0 plays), 0x10 the volume, 0x15 and 0x16 are
// interrupt status, cleared by reading. Everything else is tuning that is stored and read back. The reset
// line (GPIO 0x2a) does not clear the registers; the driver writes all of them after each reset.

const AMPLIFIER_PIN: u32 = 0x05;
const S_POWER: u8 = 0x06;
const S_VOLUME: u8 = 0x10;

struct Amplifier { regs: Regs, host: Arc<Host> }
impl Amplifier {
    fn new(host: Arc<Host>) -> Self {
        let regs = Regs::new(&[(0x01, 0x35), (0x02, 0xa1), (0x03, 0x90), (0x05, 0xb0), (S_POWER, 0x87), (S_VOLUME, 0x19)]);
        let amplifier = Self { regs, host };
        amplifier.publish();
        amplifier
    }
    fn publish(&self) {
        self.host.speaker.store(u16::from_be_bytes([self.regs.get(S_POWER), self.regs.get(S_VOLUME)]), Relaxed);
    }
}
impl Chip for Amplifier {
    fn address(&self) -> u8 { 0x40 }
    fn regs(&self) -> &Regs { &self.regs }
    fn next(&self, command: u8) -> u8 {
        if command & 0x80 != 0 { command.wrapping_add(1) | 0x80 } else { command }
    }
    fn read(&mut self, command: u8) -> u8 {
        let reg = command & 0x7f;
        if !matches!(reg, 0x01..=0x03 | 0x05 | S_POWER | S_VOLUME | 0x15 | 0x16) { self.regs.note(reg) }
        self.regs.get(reg)
    }
    fn write(&mut self, command: u8, v: u8) {
        let reg = command & 0x7f;
        match reg {
            0x01..=0x05 | 0x15 | 0x16 => {}
            S_POWER | S_VOLUME => { self.regs.set(reg, v); self.publish() }
            _ => { self.regs.note(reg); self.regs.set(reg, v) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Board(Mutex<[bool; 256]>);
    impl Pins for Board {
        fn drive(&self, pin: u32, level: bool) { self.0.lock().unwrap()[pin as usize] = level }
        fn level(&self, pin: u32) -> bool { self.0.lock().unwrap()[pin as usize] }
    }

    struct Rig { pins: Arc<Board>, s: Sensors, now: u64 }
    impl Rig {
        fn new() -> Self {
            let pins = Arc::new(Board(Mutex::new([false; 256])));
            Self { s: Sensors::new(pins.clone()), pins, now: 1_000_000_000 }
        }
        fn slave(&self, address: u8) -> Box<dyn I2cSlave> {
            self.s.i2c0.slaves().into_iter().chain(self.s.i2c1.slaves()).find(|s| s.address() == address).unwrap()
        }
        fn read<const N: usize>(&self, address: u8, command: u8) -> [u8; N] {
            let mut s = self.slave(address);
            assert!(s.start(false) && s.write(command) && s.start(true));
            let v = std::array::from_fn(|_| s.read());
            s.stop();
            v
        }
        fn get(&self, address: u8, command: u8) -> u8 { self.read::<1>(address, command)[0] }
        fn write(&self, address: u8, command: u8, data: &[u8]) {
            let mut s = self.slave(address);
            assert!(s.start(false) && s.write(command));
            for &b in data { assert!(s.write(b)) }
            s.stop();
        }
        fn next(&self) -> Option<u64> { [self.s.i2c0.deadline(), self.s.i2c1.deadline()].into_iter().flatten().min() }
        /// Runs every deadline within the next `ticks`, as the machine does.
        fn run(&mut self, ticks: u64) {
            let end = self.now + ticks;
            while let Some(due) = self.next().filter(|&d| d <= end) {
                self.now = self.now.max(due);
                self.s.i2c0.tick(self.now);
                self.s.i2c1.tick(self.now);
            }
            self.now = end;
        }
        fn level(&self, pin: u32) -> bool { self.pins.level(pin) }
        fn axes(&self, address: u8) -> [i16; 3] {
            let b = self.read::<6>(address, 0xa8);
            std::array::from_fn(|i| i16::from_le_bytes([b[2 * i], b[2 * i + 1]]))
        }
    }

    const ACCEL: u8 = 0x1d;
    const GYRO: u8 = 0x6a;
    const LIGHT: u8 = 0x29;
    const COMPASS: u8 = 0x0c;
    const TRISTAR: u8 = 0x1a;
    const BACKLIGHT: u8 = 0x63;
    const AMP: u8 = 0x40;

    #[test]
    fn a_still_device_needs_no_time() {
        let r = Rig::new();
        assert_eq!(r.next(), None);
        for (pin, idle) in [(0x1e, false), (0xe4, false), (0xe1, false), (0x43, false), (0x1f, false), (0xe6, true), (5, true)] {
            assert_eq!(r.level(pin), idle, "pin {pin:#x}");
        }
    }

    // AppleAP3DSH: initial configuration (0x810f4024) and polled samples (0x810f49ec).
    #[test]
    fn accelerometer_probes_and_reports_gravity() {
        let mut r = Rig::new();
        assert_eq!(r.get(ACCEL, 0x0f), 0x3f);
        r.write(ACCEL, 0xa0, &[0x67, 0, 0, 0x40, 0xd8, 0x10]);
        assert_eq!(r.read::<6>(ACCEL, 0xa0), [0x67, 0, 0, 0x40, 0xd8, 0x10]);
        assert_eq!(r.get(ACCEL, 0x27), 0);
        r.run(240_000);
        assert_eq!(r.get(ACCEL, 0x27), 0x0f);
        // 8 g range: 0.24 mg per digit.
        assert_eq!(r.axes(ACCEL), [0, -4166, 0]);
        assert_eq!(r.get(ACCEL, 0x27), 0);
        // Face up is z = -1 g to iOS; the driver negates the part's z axis. No tick is needed in between.
        r.s.host.set_orientation(Orientation::FaceUp);
        assert_eq!(r.axes(ACCEL), [0, 0, 4166]);
        r.write(ACCEL, 0x24, &[0]);
        assert_eq!(r.axes(ACCEL), [0, 0, 16666]);
        assert_eq!(36 - r.get(ACCEL, 0x0c) as i8, 25);
    }

    // Fast sampling (0x810f4300) and the FIFO handler (0x810f4638).
    #[test]
    fn accelerometer_fifo_interrupts_above_the_watermark() {
        let mut r = Rig::new();
        r.write(ACCEL, 0xa0, &[0x67, 0, 0, 0x40, 0xd8, 0x10]);
        r.write(ACCEL, 0x20, &[0x77]);
        r.write(ACCEL, 0x2e, &[0x45]);
        r.write(ACCEL, 0x23, &[0x48]);
        r.write(ACCEL, 0x25, &[0x56]);
        r.run(5 * 60_000);
        assert_eq!((r.get(ACCEL, 0x2f), r.level(0x1e)), (0x05, false));
        r.run(60_000);
        assert_eq!((r.get(ACCEL, 0x2f), r.level(0x1e)), (0x86, true));
        // One burst drains the queue because the address wraps from 0x2d to 0x28.
        let burst = r.read::<36>(ACCEL, 0xa8);
        assert!(burst.chunks(6).all(|s| s == [0, 0, 0xba, 0xef, 0, 0]));
        assert_eq!((r.get(ACCEL, 0x2f), r.level(0x1e)), (0x20, false));
        // Left alone it fills up, reports 31 with the full flag and keeps the newest samples.
        r.run(40 * 60_000);
        assert_eq!((r.get(ACCEL, 0x2f), r.level(0x1e)), (0xdf, true));
        r.s.host.set_orientation(Orientation::FaceDown);
        r.run(60_000);
        let all = r.read::<192>(ACCEL, 0xa8);
        assert_eq!(all[..6], [0, 0, 0xba, 0xef, 0, 0]);
        assert_eq!(all[186..], [0, 0, 0, 0, 0xba, 0xef]);
        // Leaving FIFO mode empties it.
        r.run(3 * 60_000);
        r.write(ACCEL, 0x25, &[0x10]);
        assert_eq!((r.get(ACCEL, 0x2f), r.level(0x1e)), (0x20, false));
    }

    #[test]
    fn a_fifo_started_late_does_not_catch_up() {
        let mut r = Rig::new();
        r.run(1 << 40);
        r.write(ACCEL, 0xa0, &[0x77, 0, 0, 0x48, 0xd8, 0x56]);
        r.write(ACCEL, 0x2e, &[0x45]);
        assert_eq!(r.s.i2c1.deadline(), Some(0));
        r.run(60_000);
        assert_eq!(r.get(ACCEL, 0x2f), 0x01);
    }

    // Wake on motion (0x810f4df0): 1.5 g for three samples.
    #[test]
    fn accelerometer_reports_lasting_motion_on_int2() {
        let mut r = Rig::new();
        r.write(ACCEL, 0xa0, &[0x67, 0, 0, 0x40, 0xd8, 0x10]);
        for (reg, v) in [(0x40, 0x05), (0x41, 0x81), (0x42, 0x11), (0x56, 23), (0x57, 24), (0x5a, 0xa8), (0x5b, 1), (0x54, 3), (0x21, 9), (0x23, 0x50)] {
            r.write(ACCEL, reg, &[v]);
        }
        r.run(50 * 240_000);
        assert!(!r.level(0xe4), "gravity alone must not wake");
        r.s.host.set_acceleration([-2000, -1000, 0]);
        r.run(2 * 240_000);
        r.s.host.set_acceleration([0, -1000, 0]);
        r.run(10 * 240_000);
        assert!(!r.level(0xe4), "too short");
        r.s.host.set_acceleration([-2000, -1000, 0]);
        r.run(6 * 240_000);
        assert!(r.level(0xe4) && !r.level(0x1e));
        assert_eq!(r.get(ACCEL, 0x18) & 8, 8);
        r.s.host.set_acceleration([0, -1000, 0]);
        r.run(240_000);
        assert_eq!(r.get(ACCEL, 0x5f), 0x80);
        assert!(!r.level(0xe4));
        assert!(r.s.i2c1.unmodelled().is_empty());
    }

    #[test]
    fn unknown_state_machine_opcodes_halt_and_are_reported() {
        let mut r = Rig::new();
        r.write(ACCEL, 0xa0, &[0x67, 0, 0, 0x40, 0xd8, 0x10]);
        r.write(ACCEL, 0x40, &[0x0f]);
        r.write(ACCEL, 0x21, &[1]);
        r.run(10 * 240_000);
        assert_eq!(r.s.i2c1.unmodelled(), [(ACCEL, 0x40)]);
    }

    // AppleAP3GDL: configuration (0x80e54eb4), FIFO setup (0x80e552d8) and handler (0x80e555fc).
    #[test]
    fn gyroscope_probes_samples_and_interrupts() {
        let mut r = Rig::new();
        assert!([0xd3, 0xd4, 0xd5, 0xd7].contains(&r.get(GYRO, 0x0f)));
        r.write(GYRO, 0xa0, &[0x17, 0, 0, 0xa0, 0]);
        r.write(GYRO, 0x2e, &[0x41]);
        r.run(1_000_000);
        assert_eq!(r.next(), None, "powered down");
        r.write(GYRO, 0x20, &[0x6f]);
        r.run(120_000);
        assert_eq!(r.get(GYRO, 0x27), 0x0f);
        assert_eq!(r.axes(GYRO), [0; 3]);
        // 100 degrees per second around each device axis at 70 mdps per digit, through the mounting matrix.
        r.s.host.set_rotation_rate([1000, 1000, 1000]);
        assert_eq!(r.axes(GYRO), [-1428, 1428, -1428]);
        r.write(GYRO, 0x23, &[0x80]);
        assert_eq!(r.axes(GYRO), [-11428, 11428, -11428]);
        r.write(GYRO, 0x24, &[0x40]);
        r.write(GYRO, 0x2e, &[0x42]);
        r.write(GYRO, 0x22, &[6]);
        r.run(2 * 120_000);
        assert!(!r.level(0x43));
        r.run(120_000);
        assert!(r.level(0x43) && !r.level(0xe1));
        assert_eq!(r.get(GYRO, 0x2f), 0x83);
        r.read::<18>(GYRO, 0xa8);
        assert!(!r.level(0x43));
        assert_eq!(36 - r.get(GYRO, 0x26) as i8, 25);
    }

    #[test]
    fn gyroscope_rate_event_latches_until_read() {
        let mut r = Rig::new();
        r.write(GYRO, 0xa0, &[0x6f, 0, 0x80, 0xa0, 0]);
        // More than 50 degrees per second around x.
        r.write(GYRO, 0xb2, &[0x02, 0xca]);
        r.write(GYRO, 0x30, &[0x42]);
        r.run(10 * 120_000);
        assert!(!r.level(0xe1));
        r.s.host.set_rotation_rate([600, 0, 0]);
        r.run(120_000);
        r.s.host.set_rotation_rate([0; 3]);
        r.run(5 * 120_000);
        assert!(r.level(0xe1));
        assert_eq!(r.get(GYRO, 0x31), 0x42);
        assert!(!r.level(0xe1));
        // Active-low output, `config_int_active_low` in the driver.
        r.write(GYRO, 0x22, &[0xa0]);
        assert!(r.level(0xe1));
    }

    /// The driver's lux computation (0x8083a9ec) without calibration data.
    fn lux(r: &Rig, cycles: i64, gain: i64) -> i64 {
        let word = |low: u8| i64::from(r.get(LIGHT, 0x80 | low)) | i64::from(r.get(LIGHT, 0x81 | low)) << 8;
        let (ch0, ch1) = (word(0x14), word(0x16));
        if ch0 >= (cycles * 1024 - 1).min(0xfffe) { return 5000 }
        let scale = |v: i64| v * (148 * 1024 / cycles) / 1024 * 8 / gain;
        let (ch0, ch1) = (scale(ch0), scale(ch1));
        let ratio = (ch1 * 1024 / ch0 + 1) >> 1;
        let curves: [(i64, i64, i64); 5] = [
            (0x2c, -0xd5aa, -405), (0x33, 0x31461, 0x627d), (0x8d, 0x699a, 0x28f6), (0xc8, 0x7d2f, 0x3867), (0x29a, 0x3972, 0x19d3),
        ];
        let (_, slope, intercept) = curves.into_iter().find(|c| ratio <= c.0).unwrap();
        (intercept * ch0 - slope * ch1 + 0x2000) >> 14
    }

    #[test]
    fn light_sensor_reports_the_light_level() {
        let mut r = Rig::new();
        // Probe: register 0 answers and the pad is high.
        assert_eq!((r.get(LIGHT, 0x80), r.level(0xe6)), (0, true));
        assert_eq!(r.get(LIGHT, 0x92) & 0xf0, 0x90);
        r.write(LIGHT, 0x81, &[148u8.wrapping_neg()]);
        r.write(LIGHT, 0x87, &[1]);
        r.write(LIGHT, 0x80, &[3]);
        assert_eq!(r.get(LIGHT, 0x80), 3);
        r.run(148 * 64_800);
        assert_eq!(r.get(LIGHT, 0x80), 0x13);
        assert!((298..=302).contains(&lux(&r, 148, 8)));
        r.s.host.set_light(2_000_000);
        r.run(148 * 64_800);
        assert!((1980..=2020).contains(&lux(&r, 148, 8)));
        r.s.host.set_light(u32::MAX);
        r.run(148 * 64_800);
        assert_eq!(lux(&r, 148, 8), 5000);
        r.write(LIGHT, 0x80, &[0]);
        assert_eq!(r.next(), None);
    }

    // Enable sequence (0x8083b6fc) and handler (0x8083ae74).
    #[test]
    fn light_sensor_interrupts_on_change_only() {
        let mut r = Rig::new();
        r.write(LIGHT, 0x80, &[1]);
        r.write(LIGHT, 0x87, &[1]);
        r.write(LIGHT, 0x81, &[0xdb]);
        r.write(LIGHT, 0x82, &[0x10]);
        r.write(LIGHT, 0x80, &[3]);
        r.write(LIGHT, 0xa3, &[0, 0]);
        r.write(LIGHT, 0xa5, &[0, 0]);
        r.run(37 * 64_800);
        assert!(!r.level(0xe6));
        assert_eq!(r.get(LIGHT, 0x80) & 0x20, 0x20);
        r.get(LIGHT, 0xe1);
        assert!(r.level(0xe6));
        // Two conversions in a row outside a window around the present level.
        let level = u16::from_le_bytes([r.get(LIGHT, 0x94), r.get(LIGHT, 0x95)]);
        r.write(LIGHT, 0xa3, &(level - 10).to_le_bytes());
        r.write(LIGHT, 0xa5, &(level + 10).to_le_bytes());
        assert_eq!(r.read::<4>(LIGHT, 0xc3), { let ([a, b], [c, d]) = ((level - 10).to_le_bytes(), (level + 10).to_le_bytes()); [a, b, c, d] });
        r.write(LIGHT, 0x82, &[0x12]);
        r.run(20 * 37 * 64_800);
        assert!(r.level(0xe6));
        r.s.host.set_light(10_000);
        r.run(37 * 64_800);
        assert!(r.level(0xe6));
        r.run(37 * 64_800);
        assert!(!r.level(0xe6));
    }

    // AppleAKM8963: setup (0x812c8b70), sample (0x812c8d5c), temperature (0x812c8c98).
    #[test]
    fn compass_probes_and_measures_once_per_request() {
        let mut r = Rig::new();
        assert_eq!(r.get(COMPASS, 0x00), 0x48);
        assert_eq!(r.get(COMPASS, 0x10), 0);
        r.write(COMPASS, 0x0a, &[0x0f]);
        assert_eq!(r.read::<3>(COMPASS, 0x10), [128; 3]);
        r.write(COMPASS, 0x0a, &[0x10]);
        r.write(COMPASS, 0x0a, &[0x11]);
        assert_eq!(r.get(COMPASS, 0x02), 0);
        r.run(7300 * 24);
        assert_eq!(r.get(COMPASS, 0x02), 1);
        let b = r.read::<6>(COMPASS, 0x03);
        let field: [i16; 3] = std::array::from_fn(|i| i16::from_le_bytes([b[2 * i], b[2 * i + 1]]));
        // Upright: 42 microtesla down, 20 out of the back, at 0.15 per digit.
        assert_eq!(field, [0, -280, -133]);
        assert_eq!(r.get(COMPASS, 0x02), 0);
        assert_eq!((r.get(COMPASS, 0x0a), r.next()), (0x10, None));
        r.write(COMPASS, 0x0a, &[9]);
        r.run(7300 * 24);
        assert_eq!(r.get(COMPASS, 0x02), 0x10);
        assert_eq!(35 + (120 - i32::from(r.get(COMPASS, 0x13))) * 10 / 16, 25);
    }

    #[test]
    fn compass_keeps_data_stable_and_flags_overflow_in_continuous_mode() {
        let mut r = Rig::new();
        r.write(COMPASS, 0x0a, &[0x16]);
        r.run(240_000);
        let before = r.read::<6>(COMPASS, 0x03);
        r.s.host.set_magnetic_field([30_000, 20_000, 0]);
        r.run(3 * 240_000);
        assert_eq!(r.read::<6>(COMPASS, 0x03), before);
        assert_eq!(r.get(COMPASS, 0x09), 0x10);
        r.run(240_000);
        assert_eq!(r.get(COMPASS, 0x02), 1);
        assert_eq!(r.get(COMPASS, 0x09), 0x18);
    }

    fn request(r: &mut Rig, data: &[u8], reply: usize) -> (u8, Vec<u8>) {
        r.write(TRISTAR, 0x20, data);
        r.write(TRISTAR, 0x41, &[(reply as u8 - 1) * 2]);
        r.write(TRISTAR, 0x40, &[(data.len() as u8 - 1) * 2 | 1]);
        r.run(2 * MILLISECOND);
        assert!(r.level(0x1f));
        let event = r.get(TRISTAR, 0x0d);
        assert!(!r.level(0x1f));
        let bytes = r.read::<32>(TRISTAR, 0x20);
        (event & 0x38, bytes.iter().rev().take(reply).copied().collect())
    }
    /// A request the cable stays silent on, ended by the driver as in 0x809e6b40.
    fn ignored(r: &mut Rig, data: &[u8]) {
        r.write(TRISTAR, 0x20, data);
        r.write(TRISTAR, 0x41, &[0]);
        r.write(TRISTAR, 0x40, &[(data.len() as u8 - 1) * 2 | 1]);
        r.run(100 * MILLISECOND);
        assert!(!r.level(0x1f));
        assert_eq!(r.get(TRISTAR, 0x0d) & 0x38, 0);
        r.write(TRISTAR, 0x41, &[1]);
    }

    // AppleTHS7383: start (0x80a743b4), identifier (0x80a74548), events (0x80a74d5c), transfers (0x80a74e88).
    #[test]
    fn tristar_reports_a_powered_usb_cable() {
        let mut r = Rig::new();
        let supply = Arc::new(Mutex::new(Vec::new()));
        let log = supply.clone();
        r.s.host.connect_supply(move |on| log.lock().unwrap().push(on));
        r.get(TRISTAR, 0x0f);
        r.write(TRISTAR, 0x0e, &[0xc1]);
        // Connected, identified, not turned over, supply present.
        assert_eq!(r.get(TRISTAR, 0x0c), 0x83);
        assert_eq!(r.read::<7>(TRISTAR, 0x39), [0, 0, 0, 0, 0x0c, 0x10, 0x75]);
        assert_eq!(r.read::<3>(TRISTAR, 0x20), [0x74, 0, 2]);
        assert_eq!(request(&mut r, &[0x72], 5), (0x10, vec![0x73, 0, 0, 0, 0]));
        assert_eq!(request(&mut r, &[0x74, 0, 2], 7).1, CABLE_ID);
        // The handshake: the line holds until the driver loads it, however late, and recovers after.
        assert_eq!(request(&mut r, &[0x70, 0, 0], 1), (0x10, vec![0x71]));
        r.run(1000 * MILLISECOND);
        assert!(r.s.host.vbus());
        r.write(TRISTAR, 0x05, &[1]);
        assert_eq!((r.s.host.vbus(), r.get(TRISTAR, 0x0c), r.get(TRISTAR, 0x05)), (false, 0x80, 1));
        r.write(TRISTAR, 0x05, &[0]);
        assert!(r.s.host.vbus());
        assert_eq!(*supply.lock().unwrap(), [true, false, true]);
        // With the full current allowed the line stands the load.
        assert_eq!(request(&mut r, &[0x70, 0x80, 0], 1), (0x10, vec![0x71]));
        r.write(TRISTAR, 0x05, &[1]);
        assert!(r.s.host.vbus());
        r.write(TRISTAR, 0x05, &[0]);
        // The phone's model and system version, sent for information.
        for data in [[0x84, 0, 0, 1, 0], [0x84, 1, 0, 1, 0]] { ignored(&mut r, &data) }
    }

    #[test]
    fn tristar_interrupts_on_plug_and_unplug() {
        let mut r = Rig::new();
        r.write(TRISTAR, 0x0e, &[0xc1]);
        r.s.host.set_usb_power(false);
        assert_eq!(r.s.i2c0.deadline(), Some(0));
        r.run(0);
        assert!(r.level(0x1f) && !r.s.host.vbus());
        assert_eq!(r.get(TRISTAR, 0x0d) & 0xfe, 4);
        assert_eq!((r.get(TRISTAR, 0x0c), r.level(0x1f)), (4, false));
        ignored(&mut r, &[0x74, 0, 2]);
        r.s.host.set_usb_power(true);
        r.run(0);
        assert_eq!(r.get(TRISTAR, 0x0d) & 0xfe, 4);
        assert_eq!(r.get(TRISTAR, 0x0c), 3);
        r.run(3 * MILLISECOND);
        assert!(r.level(0x1f));
        assert_eq!((r.get(TRISTAR, 0x0d), r.get(TRISTAR, 0x0c)), (8, 0x83));
        // The driver asks for a new identification (0x80a74cd8).
        r.write(TRISTAR, 0x05, &[2]);
        assert_eq!((r.get(TRISTAR, 0x05), r.get(TRISTAR, 0x0c)), (0, 3));
        r.run(3 * MILLISECOND);
        assert_eq!(r.get(TRISTAR, 0x0d), 8);
        // With interrupts off nothing reaches the pad.
        r.write(TRISTAR, 0x0e, &[0xff]);
        r.s.host.set_usb_power(false);
        r.run(0);
        assert!(!r.level(0x1f));
    }

    #[test]
    fn oversized_tristar_lengths_are_bounded() {
        let mut r = Rig::new();
        r.write(TRISTAR, 0x20, &[0x78; 32]);
        r.write(TRISTAR, 0x41, &[0xfe]);
        r.write(TRISTAR, 0x40, &[0xff]);
        r.run(2 * MILLISECOND);
        assert_eq!(r.get(TRISTAR, 0x3f), 0x79);
        assert_eq!(r.get(TRISTAR, 0x40), 0);
    }

    // AppleLMBacklight: start (0x80e0c258) and enable (0x80e0cb3c).
    #[test]
    fn backlight_follows_enable_and_code() {
        let r = Rig::new();
        assert_eq!(r.read::<4>(BACKLIGHT, 0x10), [0; 4]);
        assert_eq!(r.s.host.brightness(), 0.0);
        r.write(BACKLIGHT, 0x10, &[1, 2, 3, 4]);
        assert_eq!(r.read::<4>(BACKLIGHT, 0x10), [1, 2, 3, 4]);
        assert_eq!(r.s.host.brightness(), 1.0);
        // 3 mA of 25 mA.
        r.s.host.set_backlight_word(0xa000_0544);
        assert!((r.s.host.brightness() - 0.12).abs() < 0.001);
        r.s.host.set_backlight_word(0x2000_0001);
        assert!((r.s.host.brightness() - 0.12).abs() < 0.001);
        r.s.host.set_backlight_word(0xa000_0000);
        assert_eq!(r.s.host.brightness(), 0.0);
    }

    // AppleCS35L19Amp: identity check (0x80db1de4) and power sequence (0x80db3a70, 0x80db4610).
    #[test]
    fn amplifier_identifies_and_exposes_power() {
        let r = Rig::new();
        let [a, b, c] = r.read::<3>(AMP, 0x81);
        assert_eq!((a, b, c & 0xf0), (0x35, 0xa1, 0x90));
        assert_eq!(r.read::<2>(AMP, 0x01), [0x35, 0x35]);
        assert!(!r.s.host.speaker().on);
        r.write(AMP, 0x06, &[0]);
        r.write(AMP, 0x10, &[0x34]);
        assert_eq!(r.s.host.speaker(), Speaker { on: true, volume: 0x34 });
        r.write(AMP, 0x06, &[0x87]);
        assert!(!r.s.host.speaker().on);
        assert_eq!((r.get(AMP, 0x15), r.level(5)), (0, true));
    }

    #[test]
    fn every_register_can_be_accessed_and_identities_are_read_only() {
        let mut r = Rig::new();
        let ids = [(ACCEL, 0x0f), (GYRO, 0x0f), (LIGHT, 0x92), (COMPASS, 0x00), (TRISTAR, 0x0f), (AMP, 0x01)];
        let before = ids.map(|(a, reg)| r.get(a, reg));
        for (a, _) in ids.into_iter().chain([(BACKLIGHT, 0)]) {
            for reg in 0..=255 {
                for v in [0xff, 0x55, 0x00, 0xfe] {
                    r.write(a, reg, &[v; 40]);
                    r.read::<40>(a, reg);
                    r.s.i2c0.tick(r.now);
                    r.s.i2c1.tick(r.now);
                    r.now += 10_000_000;
                }
            }
        }
        assert_eq!(ids.map(|(a, reg)| r.get(a, reg)), before);
        r.s.i2c0.tick(u64::MAX);
        r.s.i2c1.tick(u64::MAX);
    }

    #[test]
    fn unmodelled_registers_are_stored_and_reported_once() {
        let r = Rig::new();
        for _ in 0..2 {
            r.write(GYRO, 0x13, &[0x80]);
            r.write(TRISTAR, 0x01, &[0x61]);
            r.write(AMP, 0x3a, &[0x12]);
        }
        assert_eq!([r.get(GYRO, 0x13), r.get(TRISTAR, 0x01), r.get(AMP, 0x3a)], [0x80, 0x61, 0x12]);
        assert_eq!(r.s.i2c0.unmodelled(), [(GYRO, 0x13), (TRISTAR, 0x01), (AMP, 0x3a)]);
    }
}
