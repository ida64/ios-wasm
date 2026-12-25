//! Power manager ("pmgr,s5l8950x") and the small blocks around it: memory controller and bridge
//! tunables, die temperature sensors, PWM and the chip identity.
//!
//! Clocks and power domains have no effect on the device models. The registers settle at once, so
//! that every loop in the kernel and in iBoot that waits for one of them ends.
use crate::bus::{Ctx, Device, Size};

/// Selects the bytes of an access from the word that contains them.
pub(super) fn lane(word: u32, offset: u32, size: Size) -> u32 {
    let v = word >> (8 * (offset & 3));
    match size { Size::Byte => v & 0xff, Size::Half => v & 0xffff, Size::Word => v }
}

/// Registers that keep what is written to them. On its own it serves blocks that have no model.
pub struct Registers { words: Box<[u32]>, noted: Box<[u64]> }

impl Registers {
    /// `size` in bytes.
    pub fn new(size: u32) -> Self {
        let words = size as usize / 4;
        Self { words: vec![0; words].into(), noted: vec![0; words.div_ceil(64)].into() }
    }
    pub(super) fn get(&self, offset: u32) -> u32 { self.words.get(offset as usize / 4).copied().unwrap_or(0) }
    pub(super) fn set(&mut self, offset: u32, value: u32) {
        if let Some(w) = self.words.get_mut(offset as usize / 4) { *w = value }
    }
    /// Records an access to a register without a model.
    pub(super) fn note(&mut self, offset: u32) {
        let word = offset as usize / 4;
        if let Some(w) = self.noted.get_mut(word / 64) { *w |= 1 << (word % 64) }
    }
    /// Offsets of the registers without a model that the guest accessed, each once.
    pub fn unmodelled(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.words.len()).filter(|i| self.noted[i / 64] >> (i % 64) & 1 != 0).map(|i| 4 * i as u32)
    }
}

impl Device for Registers {
    fn read(&mut self, _ctx: &Ctx, offset: u32, size: Size) -> u32 {
        self.note(offset);
        lane(self.get(offset), offset, size)
    }
    fn write(&mut self, _ctx: &Ctx, offset: u32, size: Size, value: u32) {
        self.note(offset);
        let mask = lane(u32::MAX, 0, size) << (8 * (offset & 3));
        self.set(offset, self.get(offset) & !mask | value << (8 * (offset & 3)) & mask);
    }
}

/// Windows (address, length, device offset) of the memory controller and the three bridges, the
/// other seven regions of the device tree's pmgr node. The kernel only stores tunables there.
pub const TUNABLES: [(u32, u32, u32); 7] = [
    (0x3f80_0000, 0x1000, 0x0000),
    (0x38c0_0000, 0x1000, 0x1000),
    (0x38d0_0000, 0x1000, 0x2000),
    (0x38e0_0000, 0x1000, 0x3000),
    (0x38f0_0000, 0x1000, 0x4000),
    (0x3a50_0000, 0x1000, 0x5000),
    (0x3a60_0000, 0x1000, 0x6000),
];
pub const TUNABLES_SIZE: u32 = 0x7000;

// ---- Power manager ----

pub const BASE: u32 = 0x3f10_0000;
/// The watchdog's window at 0x3f103020 lies inside and belongs to `wdt`.
pub const SIZE: u32 = 0x7000;

/// Nine PLLs, 0x18 bytes apart, and one more without a lock bit.
const PLLS: u32 = 9;
const PLL_STRIDE: u32 = 0x18;
const LAST_PLL: u32 = 0x100;
const PLL_ENABLE: u32 = 1 << 31;
const PLL_BYPASS: u32 = 1 << 30;
const PLL_LOCKED: u32 = 1 << 29;
/// One word per PLL, `LAST_PLL` at the end: `PLL_BYPASS` once the PLL is off.
const PLL_STATUS: u32 = 0x2010;
const PLL_STATUS_LAST: u32 = PLL_STATUS + 4 * PLLS;

/// Clock dividers and source selectors.
const CLOCKS: u32 = 0x140;
const CLOCKS_LAST: u32 = CLOCKS + 4 * 0x5a;
const CLOCK_ENABLE: u32 = 1 << 31;
const CLOCK_BUSY: u32 = 1 << 30;

/// Seven fractional dividers for the audio clocks: control and two counts, 0x10 bytes apart.
const NCOS: u32 = 0x2b0;
const NCOS_END: u32 = NCOS + 7 * 0x10;
const NCO_BUSY: u32 = 1 << 30 | 1 << 9;

/// Sixteen performance states of five words, 0x20 bytes apart.
const PERF_STATES: u32 = 0x400;
const PERF_STATES_END: u32 = 0x600;

/// One word per power domain.
const DOMAINS: u32 = 0x1000;
const DOMAINS_LAST: u32 = DOMAINS + 4 * 0x51;
const TARGET: u32 = 0xf;
const ACTUAL: u32 = 0xf << 4;
/// The domain has been without power since this was last cleared by writing one.
const LOST_POWER: u32 = 1 << 8;
/// Domains that iBoot leaves on and whose device-clocks entry says so: display (22, 25, 26), CDIO,
/// CDMA, UART0, UART6 and DWI. The kernel switches all others off before it uses them.
const ON_AT_BOOT: [u32; 8] = [22, 25, 26, 30, 31, 62, 68, 77];

/// Performance state request. Bits 0 to 22 select states, bits 24 to 30 start a change, and bit 31
/// reads as one while the request is being taken over.
const PERF_REQUEST: u32 = 0x1700;
const PERF_SELECT: u32 = 0x00ff_ffff;
const PERF_START_FIRST: u32 = 1 << 29;
const PERF_START_SECOND: u32 = 1 << 30;
/// Assumed length of a voltage change in ticks. The kernel takes the time after it has started a
/// change and compares it with the completion time, so completion must not appear earlier.
const RAMP: u64 = 2400;

/// Temperature of each CPU: valid flag and an 8-bit reading.
const CPU_TEMPERATURES: [u32; 2] = [0x1684, 0x1688];
const CPU_TEMPERATURE_VALID: u32 = 1 << 31;

/// Temperature all sensors report.
const CELSIUS: u32 = 35;

#[derive(Clone, Copy, Default)]
struct Completion { last: u64, next: Option<u64> }
impl Completion {
    fn at(&mut self, now: u64) -> u64 {
        if self.next.is_some_and(|t| t <= now) { self.last = self.next.take().unwrap_or_default() }
        self.last
    }
    fn start(&mut self, now: u64) {
        self.at(now);
        self.next = Some(now.saturating_add(RAMP));
    }
}

pub struct Pmgr {
    regs: Registers,
    /// Completion of the first and of the second step of a change.
    done: [Completion; 2],
}

impl Default for Pmgr {
    fn default() -> Self { Self::new() }
}

impl Pmgr {
    /// The state iBoot hands to the kernel: all PLLs and clocks run.
    pub fn new() -> Self {
        let mut regs = Registers::new(SIZE);
        for i in 0..PLLS { regs.set(i * PLL_STRIDE, PLL_ENABLE | PLL_LOCKED) }
        regs.set(LAST_PLL, PLL_ENABLE);
        for offset in (CLOCKS..=CLOCKS_LAST).step_by(4) { regs.set(offset, CLOCK_ENABLE) }
        for n in ON_AT_BOOT { regs.set(DOMAINS + 4 * n, TARGET | ACTUAL) }
        Self { regs, done: [Completion::default(); 2] }
    }
    pub fn unmodelled(&self) -> impl Iterator<Item = u32> + '_ { self.regs.unmodelled() }

    fn read_word(&mut self, now: u64, offset: u32) -> u32 {
        if let Some((step, low)) = completion(offset) {
            let time = self.done[step].at(now);
            return if low { time as u32 } else { (time >> 32) as u32 };
        }
        match offset {
            PLL_STATUS..=PLL_STATUS_LAST => {
                let i = (offset - PLL_STATUS) / 4;
                self.regs.get(if i < PLLS { i * PLL_STRIDE } else { LAST_PLL }) & PLL_BYPASS
            }
            _ if CPU_TEMPERATURES.contains(&offset) => {
                // Kernel: degrees = reading * 1.1801 - 44.158, from the device tree's slope and offset.
                CPU_TEMPERATURE_VALID | (CELSIUS * 10_000 + 441_580) / 11_801
            }
            _ => {
                if !is_modelled(offset) { self.regs.note(offset) }
                self.regs.get(offset)
            }
        }
    }
    fn write_word(&mut self, now: u64, offset: u32, value: u32) {
        let stored = match offset {
            _ if is_pll_control(offset) => {
                let running = value & (PLL_ENABLE | PLL_BYPASS) == PLL_ENABLE;
                value & !PLL_LOCKED | if running { PLL_LOCKED } else { 0 }
            }
            CLOCKS..=CLOCKS_LAST => value & !CLOCK_BUSY,
            NCOS..NCOS_END if offset % 0x10 == 0 => value & !NCO_BUSY,
            DOMAINS..=DOMAINS_LAST => domain(self.regs.get(offset), value),
            PERF_REQUEST => {
                // The start bits are common to both performance domains.
                if value & PERF_START_FIRST != 0 { self.done[0].start(now) }
                if value & PERF_START_SECOND != 0 { self.done[1].start(now) }
                value & PERF_SELECT
            }
            PLL_STATUS..=PLL_STATUS_LAST => return,
            _ if completion(offset).is_some() || CPU_TEMPERATURES.contains(&offset) => return,
            _ => {
                if !is_modelled(offset) { self.regs.note(offset) }
                value
            }
        };
        self.regs.set(offset, stored);
    }
}

fn is_pll_control(offset: u32) -> bool { offset < PLLS * PLL_STRIDE && offset % PLL_STRIDE == 0 }
/// Guest times at which the first and the second step of the last performance change were complete.
/// Gives the step and whether the register is the low word; performance domain 1 comes first.
fn completion(offset: u32) -> Option<(usize, bool)> {
    match offset {
        0x1704 | 0x171c => Some((0, false)),
        0x1708 | 0x1720 => Some((0, true)),
        0x170c | 0x1724 => Some((1, false)),
        0x1710 | 0x1728 => Some((1, true)),
        _ => None,
    }
}
/// Registers whose stored value is their complete behaviour, as far as the kernel can tell.
fn is_modelled(offset: u32) -> bool {
    offset < PLLS * PLL_STRIDE && offset % PLL_STRIDE <= 4
        || matches!(offset, LAST_PLL | CLOCKS..=CLOCKS_LAST | NCOS..NCOS_END | DOMAINS..=DOMAINS_LAST | PERF_REQUEST)
        || (PERF_STATES..PERF_STATES_END).contains(&offset) && offset % 0x20 <= 0x10
}
/// New value of a power domain register: the actual state follows the target at once.
fn domain(old: u32, value: u32) -> u32 {
    let target = value & TARGET;
    let mut lost = old & LOST_POWER & !value;
    if target == 0 && old & ACTUAL != 0 { lost = LOST_POWER }
    value & !(ACTUAL | LOST_POWER) | target << 4 | lost
}

impl Device for Pmgr {
    fn read(&mut self, ctx: &Ctx, offset: u32, size: Size) -> u32 {
        lane(self.read_word(ctx.now, offset & !3), offset, size)
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        if size == Size::Word { self.write_word(ctx.now, offset, value) } else { self.regs.note(offset) }
    }
}

// ---- Die temperature sensors ----

pub const TEMPERATURE_BASE: u32 = 0x3f10_c000;
pub const TEMPERATURE_SIZE: u32 = 0x1000;

/// Two sensors, 0x40 bytes apart. Their alarm interrupts (0xaa and 0xab) are not modelled; the
/// device tree sets no alarm temperature, so the kernel leaves them off.
pub struct TempSensors(Registers);

impl Default for TempSensors {
    fn default() -> Self { Self::new() }
}
impl TempSensors {
    pub fn new() -> Self { Self(Registers::new(TEMPERATURE_SIZE)) }
    pub fn unmodelled(&self) -> impl Iterator<Item = u32> + '_ { self.0.unmodelled() }
}

impl Device for TempSensors {
    fn read(&mut self, _ctx: &Ctx, offset: u32, size: Size) -> u32 {
        /// Units of 1/64 degree.
        const READING: u32 = CELSIUS * 64;
        let word = if offset < 0x80 {
            match offset & 0x3c {
                0x10 => READING,
                0x14 => READING << 16 | READING,
                // Sum and count of the samples since the kernel's last look: always one.
                0x18 => READING,
                0x1c => 1,
                0x00 | 0x04 | 0x08 | 0x0c => self.0.get(offset),
                _ => { self.0.note(offset); self.0.get(offset) }
            }
        } else { self.0.note(offset); self.0.get(offset) };
        lane(word, offset, size)
    }
    fn write(&mut self, _ctx: &Ctx, offset: u32, size: Size, value: u32) {
        if size != Size::Word || offset >= 0x80 || offset & 0x3c > 0x0c { self.0.note(offset) }
        if size == Size::Word { self.0.set(offset, value) }
    }
}

// ---- PWM ----

pub const PWM_BASE: u32 = 0x3350_0000;
pub const PWM_SIZE: u32 = 0x1000;

const PWM_CONTROL: u32 = 0x18;
const PWM_CAPTURE: u32 = 0x24;
const PWM_CAPTURE_END: u32 = 0x3c;
/// Capture status bits and the bits that acknowledge them.
const PWM_CAPTURE_FLAGS: u32 = 0xf << 5;

/// Three channels with an on and an off count and a control word each. No waveform is generated.
/// Nothing on the board feeds the capture inputs, so captures read zero and interrupt 0x10 stays low.
pub struct Pwm(Registers);

impl Default for Pwm {
    fn default() -> Self { Self::new() }
}
impl Pwm {
    pub fn new() -> Self { Self(Registers::new(PWM_SIZE)) }
    pub fn unmodelled(&self) -> impl Iterator<Item = u32> + '_ { self.0.unmodelled() }
}

impl Device for Pwm {
    fn read(&mut self, _ctx: &Ctx, offset: u32, size: Size) -> u32 {
        if offset >= PWM_CAPTURE_END { self.0.note(offset) }
        lane(self.0.get(offset), offset, size)
    }
    fn write(&mut self, _ctx: &Ctx, offset: u32, size: Size, value: u32) {
        if size != Size::Word { return self.0.note(offset) }
        match offset {
            PWM_CONTROL..PWM_CAPTURE => self.0.set(offset, value & !PWM_CAPTURE_FLAGS),
            PWM_CAPTURE..PWM_CAPTURE_END => {}
            _ => {
                if offset >= PWM_CAPTURE_END { self.0.note(offset) }
                self.0.set(offset, value);
            }
        }
    }
}

// ---- Chip identity ----

pub const CHIP_ID_BASE: u32 = 0x3f50_0000;
pub const CHIP_ID_SIZE: u32 = 0x1000;

const FUSES: u32 = 0x00;
const PRODUCTION: u32 = 1;
const SECURE: u32 = 1 << 1;
const IDENTITY: u32 = 0x20;
/// Revision B1: major in bits 13 to 15, minor in bits 10 to 12 of the second identity word.
const REVISION_B1: u32 = 1 << 13 | 1 << 10;

/// Fuses with the 42-bit unique chip identifier and the revision, as iBoot decodes them for the
/// device tree. The chip number 0x8950 is not in a register, and the kernel reads none of this.
pub struct ChipId(Registers);

impl ChipId {
    pub fn new(ecid: u64) -> Self {
        let field = |at: u32, bits: u32| (ecid >> at) as u32 & ((1 << bits) - 1);
        let mut regs = Registers::new(CHIP_ID_SIZE);
        regs.set(FUSES, PRODUCTION | SECURE);
        regs.set(IDENTITY, field(21, 21) | field(16, 5) << 21 | field(2, 6) << 26);
        regs.set(IDENTITY + 4, field(0, 2) | field(8, 8) << 2 | REVISION_B1);
        Self(regs)
    }
    pub fn unmodelled(&self) -> impl Iterator<Item = u32> + '_ { self.0.unmodelled() }
}

impl Device for ChipId {
    fn read(&mut self, _ctx: &Ctx, offset: u32, size: Size) -> u32 {
        if !matches!(offset & !3, FUSES | IDENTITY | 0x24) { self.0.note(offset) }
        lane(self.0.get(offset), offset, size)
    }
    /// Fuses are read-only.
    fn write(&mut self, _ctx: &Ctx, offset: u32, _size: Size, _value: u32) { self.0.note(offset) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{IrqLines, Ram};

    struct Rig<D> { dev: D, ram: Ram, irq: IrqLines, now: u64 }
    impl<D: Device> Rig<D> {
        fn new(dev: D) -> Self { Self { dev, ram: Ram::new(4), irq: IrqLines::default(), now: 1 << 33 } }
        fn read(&mut self, offset: u32) -> u32 {
            self.dev.read(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word)
        }
        fn write(&mut self, offset: u32, value: u32) {
            self.dev.write(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word, value)
        }
    }
    impl Rig<Pmgr> {
        /// The kernel's state change of a power domain, including its wait.
        fn set_domain(&mut self, n: u32, state: u32) {
            let offset = DOMAINS + 4 * n;
            let v = self.read(offset);
            self.write(offset, v & 0xffff_fef0 | state);
            let v = self.read(offset);
            assert_eq!(v & TARGET, state);
            assert_eq!((v ^ v >> 4) & 0xf, 0, "domain {n} did not settle");
        }
        fn lost_power(&mut self, n: u32) -> bool { self.read(DOMAINS + 4 * n) & LOST_POWER != 0 }
        fn done(&mut self, high: u32) -> u64 {
            u64::from(self.read(high)) << 32 | u64::from(self.read(high + 4))
        }
    }

    #[test]
    fn power_domains_acknowledge_every_state() {
        let mut t = Rig::new(Pmgr::new());
        for n in 0..=0x51 { for state in [0xf, 4, 0, 0xf] { t.set_domain(n, state) } }
    }
    #[test]
    fn a_domain_reports_power_loss_until_acknowledged() {
        let mut t = Rig::new(Pmgr::new());
        let (n, offset) = (32, DOMAINS + 4 * 32);
        t.set_domain(n, 0xf);
        t.set_domain(n, 4);
        assert!(!t.lost_power(n), "clock gating keeps the state");
        // Power gating as the kernel does it: write the value back to clear the flag, then switch off.
        let v = t.read(offset);
        t.write(offset, v);
        t.set_domain(n, 0);
        t.set_domain(n, 0xf);
        assert!(t.lost_power(n), "switching on does not clear the flag");
        let v = t.read(offset);
        t.write(offset, v);
        assert!(!t.lost_power(n));
        assert_eq!(t.read(offset) & 0xff, 0xff);
    }
    #[test]
    fn a_device_reset_pulse_leaves_the_domain_as_it_was() {
        let mut t = Rig::new(Pmgr::new());
        let offset = DOMAINS + 4 * 70;
        t.set_domain(70, 0xf);
        let before = t.read(offset);
        t.write(offset, before | 1 << 31);
        assert_eq!(t.read(offset), before | 1 << 31);
        t.write(offset, before);
        assert_eq!(t.read(offset), before);
    }
    #[test]
    fn boot_state_shows_the_display_and_console_powered() {
        let mut t = Rig::new(Pmgr::new());
        for (n, on) in [(26, true), (68, true), (31, true), (32, false), (58, false)] {
            assert_eq!(t.read(DOMAINS + 4 * n) & 0xf == 0xf, on, "domain {n}");
        }
    }
    #[test]
    fn plls_lock_when_enabled_and_report_bypass_when_off() {
        let mut t = Rig::new(Pmgr::new());
        for (i, control) in (0..9).map(|i| (i, i * 0x18)).chain([(9, 0x100)]) {
            assert_eq!(t.read(0x2010 + 4 * i), 0);
            t.write(control, 0x4000_0000);
            assert_eq!(t.read(control) & PLL_LOCKED, 0);
            assert_eq!(t.read(0x2010 + 4 * i), 0x4000_0000);
            t.write(control + 4, 0xc4_0400);
            t.write(control, 0x8800_0000);
            if i < 9 { assert_ne!(t.read(control) & PLL_LOCKED, 0) }
            assert_eq!((t.read(control + 4), t.read(0x2010 + 4 * i)), (0xc4_0400, 0));
        }
    }
    #[test]
    fn busy_bits_are_clear_after_any_write() {
        let mut t = Rig::new(Pmgr::new());
        for offset in (0x144..=0x2a8).step_by(4) {
            t.write(offset, u32::MAX);
            assert_eq!(t.read(offset), !CLOCK_BUSY);
        }
        for nco in 0..7 {
            let control = 0x2b0 + 0x10 * nco;
            for command in [0x8200_0000, 0x8001_0000, 0x9200_0000, 0x9200_0400, 0x9200_0c00, u32::MAX] {
                t.write(control, command);
                assert_eq!(t.read(control) & 0x4000_0200, 0);
            }
            t.write(control + 4, 0x1234_5678);
            assert_eq!(t.read(control + 4), 0x1234_5678);
        }
        for start in [0x0100_0000, 0x0200_0000, 0x2000_0000, 0x4000_0000, 0x8000_0000] {
            t.write(0x1700, start | 0x32_1321);
            assert_eq!(t.read(0x1700), 0x32_1321, "start bits must not survive into the next request");
        }
    }
    #[test]
    fn a_performance_change_completes_after_it_was_requested() {
        let mut t = Rig::new(Pmgr::new());
        t.write(0x1700, 0x2000_0011);
        t.now += 5;
        t.write(0x1700, 0x4000_0021);
        t.now += 40;
        // The kernel reads the clock only now and waits for completion times after it.
        let requested = t.now;
        for high in [0x1704, 0x170c, 0x171c, 0x1724] { assert!(t.done(high) < requested) }
        t.now += RAMP;
        for high in [0x1704, 0x171c] {
            assert!(t.done(high) >= requested && t.done(high) < t.done(high + 8));
            assert!(t.done(high + 8) <= t.now);
        }
    }
    #[test]
    fn a_new_change_keeps_the_previous_completion() {
        let mut c = Completion::default();
        c.start(100);
        c.start(100 + RAMP);
        assert_eq!(c.at(101 + RAMP), 100 + RAMP);
    }
    #[test]
    fn temperatures_are_plausible_in_the_units_of_the_kernel() {
        let mut t = Rig::new(TempSensors::new());
        for sensor in [0, 0x40] {
            t.write(sensor, 0x184f1);
            assert_eq!(t.read(sensor), 0x184f1);
            assert_eq!(t.read(sensor + 0x10) & 0xffff, 35 * 64);
            assert_eq!(t.read(sensor + 0x14) >> 16, 35 * 64);
            assert_eq!(t.read(sensor + 0x18) / t.read(sensor + 0x1c), 35 * 64);
        }
        assert_eq!(t.dev.unmodelled().count(), 0);
        let mut t = Rig::new(Pmgr::new());
        for offset in CPU_TEMPERATURES {
            let v = t.read(offset);
            assert_eq!(v >> 31, 1);
            let celsius = f64::from(v & 0xff) * 1.1801 - 44.158;
            assert!((34.0..36.0).contains(&celsius), "{celsius}");
        }
    }
    #[test]
    fn pwm_keeps_its_settings_and_never_reports_a_capture() {
        let mut t = Rig::new(Pwm::new());
        for channel in 0..3 {
            t.write(8 * channel, 0x100);
            t.write(8 * channel + 4, 0x200);
            t.write(0x18 + 4 * channel, 0x4207);
            assert_eq!((t.read(8 * channel), t.read(8 * channel + 4), t.read(0x18 + 4 * channel)), (0x100, 0x200, 0x4207));
            t.write(0x18 + 4 * channel, 0x809 | 0x80 | 0x60);
            assert_eq!(t.read(0x18 + 4 * channel), 0x809);
            assert_eq!((t.read(0x24 + 8 * channel), t.read(0x28 + 8 * channel)), (0, 0));
        }
        assert_eq!(t.dev.unmodelled().count(), 0);
    }
    #[test]
    fn chip_identity_decodes_to_the_given_ecid() {
        let ecid = 0x2a5_1234_5678;
        let mut t = Rig::new(ChipId::new(ecid));
        t.write(0x20, 0);
        let (a, b) = (u64::from(t.read(0x20)), u64::from(t.read(0x24)));
        let lot = a & 0x1f_ffff;
        assert_eq!(((((lot << 5 | a >> 21 & 0x1f) << 8 | b >> 2 & 0xff) << 6 | a >> 26) << 2) | b & 3, ecid);
        assert_eq!(b >> 9 & 0x70 | b >> 10 & 7, 0x11, "revision B1");
    }
    #[test]
    fn plain_registers_merge_narrow_writes_and_list_accesses_once() {
        let mut t = Rig::new(Registers::new(TUNABLES_SIZE));
        t.write(0x20c, 0x2040_0100);
        let ctx = Ctx { ram: &t.ram, irq: &t.irq, now: 0 };
        t.dev.write(&ctx, 0x20e, Size::Half, 0xffff_abcd);
        t.dev.write(&ctx, 0x20d, Size::Byte, 0x77);
        assert_eq!(t.dev.read(&ctx, 0x20e, Size::Half), 0xabcd);
        assert_eq!(t.read(0x20c), 0xabcd_7700);
        t.write(0xffff_fffc, 1);
        assert_eq!(t.read(0xffff_fffc), 0);
        assert_eq!(t.dev.unmodelled().collect::<Vec<_>>(), [0x20c]);
    }
    #[test]
    fn unknown_registers_store_and_are_listed_once() {
        let mut t = Rig::new(Pmgr::new());
        for v in [0x82, 0x2000082] { t.write(0x168 + 0x500, v) }
        assert_eq!(t.read(0x668), 0x2000082);
        t.set_domain(9, 0xf);
        t.write(0x400, 7);
        assert_eq!(t.dev.unmodelled().collect::<Vec<_>>(), [0x668]);
    }
}
