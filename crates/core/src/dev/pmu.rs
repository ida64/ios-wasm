//! Dialog D1972 power management unit, I2C0 address 0x74.
//!
//! Evidence is AppleD1972PMU in the 14G61 kernel unless noted; addresses are kernel virtual addresses.
//! - One address byte with auto-increment; 0x5e.. is banked by 0x1e: AppleDialogPMU 0x810de9ec, 0x810deaf0.
//! - 0x01-0x09 events, cleared by reading: read at 0x810e4d02, never written; public A6 bring-up notes.
//! - 0x0a-0x11 live status, same layout as the events: 0x810e8784, 0x810e7990. Byte 0: menu, hold, ringer,
//!   2 = external power, 6 = USB power (names at 0x810e535a, use at 0x810e9e8c); byte 1: 1-2 charging,
//!   3 charge end, 5 ADC event; bytes 2-3: GPIO 0-11; byte 5 bit 0: RTC alarm.
//! - 0x12-0x1a masks, 1 = masked: 0x810e4e60, 0x810e4ec6. Pin 6, level: device tree `interrupts`.
//! - 0x1b bit 0 standby, bit 1 sleep, bit 2 input suspend: 0x810e7d18, 0x810e58d8, 0x810e9c38.
//! - 0x20-0x26 LDO enables, 0x2d-0x38 and 0x7f-0x82 LDO voltages: table used at 0x810e74cc.
//! - 0x3f input limit, 0x43 charge current, 0x45 its live value, 0x4c average current: 0x810e9834-0x810e9bc6,
//!   0x810e73e0; the fall to 0x03 without USB power: Linux apple-pmu-charger.
//! - 0x48 ADC channel, start in bit 5; 0x49 bits 3:0 and 0x4a the result: 0x810e6440.
//! - 0x5e-0x61 alarm and 0x62 bit 6 its enable, 0x64-0x67 counter, all in seconds: 0x810e5c20, 0x810e5c5e.
//! - 0x5a-0x5d and 0x8d-0x94 ADC calibration: 0x810e3e42-0x810e3ef0, 0x810e6dc6.
//! - 0x68-0x73 GPIO configuration, below 0x60 an output with its level in bit 1: 0x810e7678, 0x810e778c.
//! - 0x99 watchdog: 0x810eadf0, and the restart path 0x810e7e60.
//! - 0xa5-0xa8, 0xb6-0xb7 calendar offset from the counter: 0x810ea2c2. 0xb0 bit 4 halt flag: 0x810e7bf6.
//! - Bank 1 0x5f start in bit 7, 0x60-0x61 result, rail meters: 0x810e6688.
//!
//! Everything else is stored and read back. The rail meters read 0; the watchdog has no timer (see `Power`).
use super::{I2cSlave, Pins};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

const ADDRESS: u8 = 0x74;
const IRQ_PIN: u32 = 6;
const TICKS_PER_SECOND: u64 = 24_000_000;

const EVENTS: usize = 0x01;
const STATUS: usize = 0x0a;
const MASKS: usize = 0x12;
const CONTROL: usize = 0x1b;
const PAGE: usize = 0x1e;
const INPUT_LIMIT: usize = 0x3f;
const CHARGE_LIMIT: usize = 0x43;
const CHARGE_CURRENT: usize = 0x45;
const ADC_CONTROL: usize = 0x48;
const ADC_RESULT: usize = 0x49;
const ALARM: usize = 0x5e;
const ALARM_CONTROL: usize = 0x62;
const RTC: usize = 0x64;
const GPIO: usize = 0x68;
const WATCHDOG: usize = 0x99;
const RTC_OFFSET: usize = 0xa5;
const BOOT_FLAGS: usize = 0xb0;
const RTC_OFFSET_FRACTION: usize = 0xb6;

const EXTERNAL_POWER: u8 = 1 << 3 | 1 << 6;
const CHARGING: u8 = 1 << 1;
const CHARGE_END: u8 = 1 << 3;
const ADC_DONE: u8 = 1 << 5;
const RTC_ALARM: u8 = 1 << 0;

const GPIO_COUNT: usize = 12;
/// First register that differs between the two banks.
const BANKED: usize = 0x5e;
const METER_CONTROL: usize = 0x5f;

/// Minimum and step in mV, highest code, voltage register, enable register, enable bit; LDO 1 to 23.
/// Outputs without a voltage register are switches.
const LDOS: [(u16, u8, u8, u8, u8, u8); 23] = [
    (2500, 50, 21, 0x2d, 0x20, 0x40), (1490, 5, 63, 0x2e, 0x20, 0x80), (2500, 50, 16, 0x2f, 0x21, 0x01),
    (1800, 50, 30, 0x30, 0x21, 0x02), (2500, 50, 22, 0x31, 0x21, 0x04), (2500, 50, 22, 0x32, 0x21, 0x08),
    (1500, 100, 22, 0x33, 0x21, 0x10), (2000, 50, 31, 0x34, 0x21, 0x20), (1200, 100, 18, 0x35, 0x21, 0x40),
    (2500, 50, 21, 0x36, 0x21, 0x80), (1700, 50, 26, 0x37, 0x22, 0x01), (600, 25, 28, 0x38, 0x22, 0x02),
    (5000, 50, 20, 0x7f, 0x22, 0x04), (5000, 50, 20, 0x80, 0x22, 0x08), (5000, 50, 20, 0x81, 0x22, 0x10),
    (5000, 50, 31, 0x82, 0x22, 0x40), (0, 0, 0, 0, 0x22, 0x80), (0, 0, 0, 0, 0x23, 0x10),
    (0, 0, 0, 0, 0x23, 0x20), (0, 0, 0, 0, 0x23, 0x40), (0, 0, 0, 0, 0x23, 0x80),
    (0, 0, 0, 0, 0x25, 0x20), (0, 0, 0, 0, 0x26, 0x08),
];

/// What the guest last asked of the power supply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Power {
    On,
    /// Sleep is armed and takes effect once the cores stop. An unmasked event returns to `On`: the wake.
    Sleep,
    /// Standby. Stays until `restart`.
    Off,
    /// The watchdog was enabled, which on this device tree only the restart path does. Its period is
    /// unknown, so the reset is reported at once. Stays until `restart`.
    Reset,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button { Menu = 0, Hold = 1, Ringer = 2 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Charge { Idle, Charging, Full }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ldo { pub enabled: bool, pub millivolts: u32 }

struct State {
    pins: Arc<dyn Pins>,
    regs: [u8; 256],
    /// Bank 1; only `BANKED..` is used.
    bank1: [u8; 256],
    pointer: u8,
    pointer_set: bool,
    irq: bool,
    now: u64,
    /// Value of the RTC counter at guest time 0.
    rtc_base: u32,
    alarm: Option<u64>,
    millivolts: u32,
    charge: Charge,
    accessed: [u32; 8],
}

struct Shared { power: AtomicU8, state: Mutex<State> }

/// Handle to the PMU. Clones share one device: one sits on the I2C bus, the others serve the machine.
/// `Pins::drive` is called with the PMU locked and must not call back into it.
#[derive(Clone)]
pub struct Pmu(Arc<Shared>);

impl Pmu {
    /// Powers up with the cable attached. The RTC counter starts at `unix_time`, so a zero calendar
    /// offset gives the right date.
    pub fn new(pins: Arc<dyn Pins>, unix_time: u32) -> Self {
        pins.drive(IRQ_PIN, true);
        let mut state = State {
            pins, regs: [0; 256], bank1: [0; 256], pointer: 0, pointer_set: false, irq: false, now: 0,
            rtc_base: unix_time, alarm: None, millivolts: 4100, charge: Charge::Idle, accessed: [0; 8],
        };
        state.reset();
        state.regs[STATUS] = EXTERNAL_POWER;
        Self(Arc::new(Shared { power: AtomicU8::new(Power::On as u8), state: Mutex::new(state) }))
    }
    fn lock(&self) -> MutexGuard<'_, State> { self.0.state.lock().unwrap() }

    pub fn power(&self) -> Power {
        match self.0.power.load(Relaxed) {
            1 => Power::Sleep, 2 => Power::Off, 3 => Power::Reset, _ => Power::On,
        }
    }
    /// True once the kernel has marked this shutdown as "halt while charging": with a cable attached it
    /// resets instead of entering standby, and iBoot shows the charging screen. Check it on any reset.
    pub fn halt_requested(&self) -> bool { self.lock().regs[BOOT_FLAGS] & 0x10 != 0 }
    /// Back to the state iBoot hands over. The clock, calendar offset, cable and battery are kept.
    pub fn restart(&self) {
        let mut s = self.lock();
        s.reset();
        self.0.power.store(Power::On as u8, Relaxed);
        self.update(&mut s);
    }

    /// Next guest time at which `tick` must run.
    pub fn deadline(&self) -> Option<u64> { self.lock().alarm }
    pub fn tick(&self, now: u64) {
        let mut s = self.lock();
        s.now = s.now.max(now);
        if s.alarm.is_some_and(|t| t <= s.now) {
            s.alarm = None;
            s.regs[EVENTS + 5] |= RTC_ALARM;
            self.update(&mut s);
        }
    }

    pub fn set_cable(&self, attached: bool) {
        let mut s = self.lock();
        if (s.regs[STATUS] & EXTERNAL_POWER != 0) == attached { return }
        s.regs[STATUS] ^= EXTERNAL_POWER;
        s.regs[EVENTS] |= EXTERNAL_POWER;
        if !attached { s.regs[INPUT_LIMIT] = 3 }
        self.update(&mut s);
    }
    pub fn set_battery(&self, millivolts: u32, charge: Charge) {
        let mut s = self.lock();
        s.millivolts = millivolts;
        if charge == Charge::Full && s.charge != charge { s.regs[EVENTS + 1] |= CHARGE_END }
        s.charge = charge;
        let bits = match charge { Charge::Idle => 0, Charge::Charging => CHARGING, Charge::Full => CHARGE_END };
        s.regs[STATUS + 1] = s.regs[STATUS + 1] & !(CHARGING | CHARGE_END) | bits;
        self.update(&mut s);
    }
    /// The buttons' connection to the PMU, which wakes the device. Their GPIO pads are separate.
    pub fn set_button(&self, button: Button, pressed: bool) { self.lock_input(0, button as u32, pressed) }
    /// Drives PMU GPIO `n` (0 to 11) from outside; any change is an event.
    pub fn set_gpio(&self, n: usize, level: bool) {
        if n < GPIO_COUNT { self.lock_input(2 + n / 8, n as u32 % 8, level) }
    }
    fn lock_input(&self, byte: usize, bit: u32, level: bool) {
        let mut s = self.lock();
        if (s.regs[STATUS + byte] >> bit & 1 != 0) == level { return }
        s.regs[STATUS + byte] ^= 1 << bit;
        s.regs[EVENTS + byte] |= 1 << bit;
        self.update(&mut s);
    }
    /// Level of PMU GPIO `n` if the guest configured it as an output.
    pub fn gpio(&self, n: usize) -> Option<bool> {
        if n >= GPIO_COUNT { return None }
        let config = self.lock().regs[GPIO + n];
        (config < 0x60).then_some(config & 2 != 0)
    }
    /// Regulator `n`, numbered from 1 as in the kernel.
    pub fn ldo(&self, n: usize) -> Option<Ldo> {
        let &(min, step, max, voltage, enable, bit) = LDOS.get(n.checked_sub(1)?)?;
        let s = self.lock();
        // Codes above the last step are outside the table; the output cannot exceed its maximum.
        let code = if voltage == 0 { 0 } else { s.regs[voltage as usize] & if max == 63 { 63 } else { 31 } };
        Some(Ldo {
            enabled: s.regs[enable as usize] & bit != 0,
            millivolts: u32::from(min) + u32::from(step) * u32::from(code.min(max)),
        })
    }
    /// Bank 0 registers the guest accessed that are only stored and read back.
    pub fn unmodelled(&self) -> Vec<u8> {
        let accessed = self.lock().accessed;
        (0..=255u8).filter(|&r| accessed[r as usize / 32] >> (r % 32) & 1 != 0 && !modelled(r.into())).collect()
    }

    /// Recomputes the interrupt pin and the wake after events, masks or the control register changed.
    fn update(&self, s: &mut State) {
        let pending = (0..9).any(|i| s.regs[EVENTS + i] & !s.regs[MASKS + i] != 0);
        if pending != s.irq {
            s.irq = pending;
            s.pins.drive(IRQ_PIN, !pending);
        }
        if pending && self.power() == Power::Sleep {
            s.regs[CONTROL] &= !2;
            self.0.power.store(Power::On as u8, Relaxed);
        }
    }
    fn write_register(&self, s: &mut State, r: usize, v: u8) {
        if s.regs[PAGE] == 1 && r >= BANKED {
            // A finished conversion clears its start bit.
            s.bank1[r] = if r == METER_CONTROL { v & 0x7f } else { v };
            return;
        }
        s.accessed[r / 32] |= 1 << (r % 32);
        match r {
            // Chip revision, events, status, live charge current, ADC result, RTC counter: read-only.
            0x00..=0x11 | CHARGE_CURRENT | 0x49 | 0x4a | 0x64..=0x67 => return,
            _ => s.regs[r] = v,
        }
        match r {
            0x12..=0x1a => self.update(s),
            CONTROL if v & 3 != 0 && matches!(self.power(), Power::On | Power::Sleep) => {
                let request = if v & 1 != 0 { Power::Off } else { Power::Sleep };
                self.0.power.store(request as u8, Relaxed);
                self.update(s);
            }
            WATCHDOG if v & 1 != 0 && self.power() != Power::Off => {
                self.0.power.store(Power::Reset as u8, Relaxed)
            }
            ADC_CONTROL if v & 0x20 != 0 => {
                let raw = s.adc(v & 0x1f);
                s.regs[ADC_CONTROL] = v & !0x20;
                s.regs[ADC_RESULT] = (raw & 15) as u8;
                s.regs[ADC_RESULT + 1] = (raw >> 4) as u8;
                s.regs[EVENTS + 1] |= ADC_DONE;
                self.update(s);
            }
            0x5e..=0x62 => s.alarm = s.alarm_time(),
            _ => {}
        }
    }
    fn read_register(&self, s: &mut State, r: usize) -> u8 {
        if s.regs[PAGE] == 1 && r >= BANKED { return s.bank1[r] }
        s.accessed[r / 32] |= 1 << (r % 32);
        match r {
            0x01..=0x09 => {
                let v = std::mem::take(&mut s.regs[r]);
                if v != 0 { self.update(s) }
                v
            }
            CHARGE_CURRENT if s.charge == Charge::Charging => s.regs[CHARGE_LIMIT] & 0x3f,
            0x64..=0x67 => s.seconds().to_le_bytes()[r - RTC],
            _ => s.regs[r],
        }
    }
}

impl State {
    fn reset(&mut self) {
        let old = self.regs;
        self.regs = [0; 256];
        for r in (STATUS..MASKS).chain(RTC_OFFSET..RTC_OFFSET + 4).chain(RTC_OFFSET_FRACTION..RTC_OFFSET_FRACTION + 2) {
            self.regs[r] = old[r];
        }
        self.bank1 = [0; 256];
        self.alarm = None;
        self.pointer_set = false;
        self.regs[MASKS..MASKS + 9].fill(0xff);
        self.regs[INPUT_LIMIT] = 3;
        // The driver takes the charge current's maximum from here and assumes 0x1f when it cannot read it.
        self.regs[CHARGE_LIMIT] = 0x1f;
        // Calibration is per device. These are the driver's default junction offset, 0x418, a non-zero
        // current slope (the driver divides by it) and the die offsets `adc` assumes.
        self.regs[0x5a..0x5e].copy_from_slice(&[0x41, 0x08, 0, 100]);
        self.regs[0x8d..0x95].fill(0x60);
        self.regs[ALARM_CONTROL] = 1;
        self.regs[WATCHDOG] = 0x0e;
    }
    fn seconds(&self) -> u32 { self.rtc_base.wrapping_add((self.now / TICKS_PER_SECOND) as u32) }
    /// Guest time of the alarm; `None` if it is disabled or already past.
    fn alarm_time(&self) -> Option<u64> {
        if self.regs[ALARM_CONTROL] & 0x40 == 0 { return None }
        let alarm = u32::from_le_bytes(std::array::from_fn(|i| self.regs[ALARM + i]));
        let wait = alarm.checked_sub(self.seconds())?;
        Some((self.now / TICKS_PER_SECOND).saturating_add(wait.into()).saturating_mul(TICKS_PER_SECOND))
    }
    /// 12-bit result of an ADC channel: the inverse of the driver's conversions at 0x810e6cf8 and 0x810e6e80.
    fn adc(&self, channel: u8) -> u32 {
        match channel {
            // System and battery voltage: 2.5 V + raw / 2048 V.
            0 | 4 => (self.millivolts.saturating_sub(2500).min(2000) * 2048 / 1000).min(4095),
            // Battery and board thermistors at 27 degrees: raw * 12.207 ohm.
            2 | 10..=14 => 764,
            // Junction: 26 degrees at the calibration value, falling 0.33 degrees per count.
            8 => 0x418,
            // USB voltage, 5 V: raw * 88 / 65536 V.
            15 if self.regs[STATUS] & EXTERNAL_POWER != 0 => 3723,
            // Regulator temperatures at 27 degrees: 100 - (raw - 16 * calibration) * 0.1736.
            18..=25 => 0x600 + 420,
            // Charge and USB currents, accessory identification and unknown channels.
            _ => 0,
        }
    }
}

fn modelled(r: usize) -> bool {
    matches!(r, 0x01..=0x1b | PAGE | 0x20..=0x23 | 0x25 | 0x26 | 0x2d..=0x38 | INPUT_LIMIT | CHARGE_LIMIT
        | CHARGE_CURRENT | 0x48..=0x4a | 0x5a..=0x62 | 0x64..=0x73 | 0x7f..=0x82 | 0x8d..=0x94 | WATCHDOG
        | 0xa5..=0xa8 | BOOT_FLAGS | 0xb6 | 0xb7)
}

impl I2cSlave for Pmu {
    fn address(&self) -> u8 { ADDRESS }
    /// The pointer survives a stop: the driver's reads send it in a transfer of its own.
    fn start(&mut self, _read: bool) -> bool { self.lock().pointer_set = false; true }
    fn write(&mut self, byte: u8) -> bool {
        let mut s = self.lock();
        if s.pointer_set {
            let r = s.pointer;
            s.pointer = r.wrapping_add(1);
            self.write_register(&mut s, r.into(), byte);
        } else {
            s.pointer = byte;
            s.pointer_set = true;
        }
        true
    }
    fn read(&mut self) -> u8 {
        let mut s = self.lock();
        let r = s.pointer;
        s.pointer = r.wrapping_add(1);
        self.read_register(&mut s, r.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{Ctx, Device, IrqLines, Ram, Size};
    use crate::dev::i2c::I2c;
    use std::sync::atomic::{AtomicBool, AtomicU32};

    /// Records the interrupt pin and counts its falling edges.
    #[derive(Default)]
    struct Pads { low: AtomicBool, falls: AtomicU32 }
    impl Pins for Pads {
        fn drive(&self, pin: u32, level: bool) {
            if pin != IRQ_PIN { return }
            if !level && !self.low.swap(!level, Relaxed) { self.falls.fetch_add(1, Relaxed); }
            self.low.store(!level, Relaxed);
        }
        fn level(&self, _: u32) -> bool { !self.low.load(Relaxed) }
    }
    /// The PMU behind the real controller, driven with the kernel's transfer sequences.
    struct Rig { bus: I2c, pmu: Pmu, pads: Arc<Pads>, ram: Ram, irq: IrqLines, now: u64 }
    impl Rig {
        fn new() -> Self {
            let pads = Arc::new(Pads::default());
            let pmu = Pmu::new(pads.clone(), 1_500_000_000);
            let mut bus = I2c::new(0, &*pads);
            bus.attach_pmu(pmu.clone());
            Self { bus, pmu, pads, ram: Ram::new(4), irq: IrqLines::default(), now: 0 }
        }
        fn w(&mut self, r: u8, data: &[u8]) {
            let ctx = Ctx { ram: &self.ram, irq: &self.irq, now: self.now };
            self.bus.write(&ctx, 0, Size::Word, 0x1e8);
            self.bus.write(&ctx, 0, Size::Word, r.into());
            for (i, &b) in data.iter().enumerate() {
                let stop = if i + 1 == data.len() { 0x200 } else { 0 };
                self.bus.write(&ctx, 0, Size::Word, u32::from(b) | stop);
            }
        }
        fn r<const N: usize>(&mut self, r: u8) -> [u8; N] {
            let ctx = Ctx { ram: &self.ram, irq: &self.irq, now: self.now };
            for v in [0x1e8, u32::from(r) | 0x200, 0x1e9, N as u32 | 0x600] {
                self.bus.write(&ctx, 0, Size::Word, v);
            }
            std::array::from_fn(|_| self.bus.read(&ctx, 4, Size::Word) as u8)
        }
        fn falls(&self) -> u32 { self.pads.falls.load(Relaxed) }
        fn low(&self) -> bool { self.pads.low.load(Relaxed) }
        /// The masks the kernel has once it runs: events 0x0d and 0x0f enabled.
        fn unmask(&mut self) { self.w(0x12, &[0xff, 0x5f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]) }
    }

    #[test]
    fn registers_auto_increment_across_transfers() {
        let mut t = Rig::new();
        t.w(0xa1, &[1, 2, 3]);
        assert_eq!(t.r(0xa0), [0, 1, 2, 3, 0]);
    }
    #[test]
    fn adc_conversion_gives_one_interrupt_and_the_result() {
        let mut t = Rig::new();
        t.unmask();
        for (channel, raw) in [(4u8, 3276u32), (2, 764), (15, 3723)] {
            let before = t.falls();
            t.w(0x48, &[channel | 0x40]);
            assert!(!t.low());
            t.w(0x48, &[channel | 0x60]);
            assert!(t.low());
            assert_eq!(t.r(0x01), [0, 0x20, 0, 0, 0, 0, 0, 0, 0]);
            assert!(!t.low());
            let [lo, hi] = t.r(0x49);
            assert_eq!(u32::from(lo & 15) | u32::from(hi) << 4, raw);
            t.w(0x48, &[channel]);
            assert_eq!(t.r(0x01), [0; 9]);
            assert_eq!(t.falls(), before + 1);
        }
    }
    #[test]
    fn events_clear_on_read_only_and_masks_gate_the_pin() {
        let mut t = Rig::new();
        t.pmu.set_button(Button::Hold, true);
        assert!(!t.low());
        t.w(0x12, &[0xfd]);
        assert!(t.low());
        t.w(0x01, &[0xff]);
        assert!(t.low());
        assert_eq!(t.r(0x0a), [EXTERNAL_POWER | 2]);
        assert_eq!(t.r(0x01), [2]);
        assert!(!t.low());
        assert_eq!(t.r(0x01), [0]);
    }
    #[test]
    fn rtc_follows_guest_time_and_the_alarm_fires_once() {
        let mut t = Rig::new();
        t.w(0x17, &[0xfe]);
        assert_eq!(u32::from_le_bytes(t.r(0x64)), 1_500_000_000);
        t.now = 10 * TICKS_PER_SECOND + 5;
        assert_eq!(u32::from_le_bytes(t.r(0x64)), 1_500_000_010);
        t.w(0x5e, &1_500_000_012u32.to_le_bytes());
        t.w(0x62, &[0x41]);
        assert_eq!(t.bus.deadline(), Some(12 * TICKS_PER_SECOND));
        for (seconds, low) in [(11, false), (12, true)] {
            let ctx = Ctx { ram: &t.ram, irq: &t.irq, now: seconds * TICKS_PER_SECOND };
            t.bus.tick(&ctx);
            assert_eq!(t.low(), low);
        }
        assert_eq!((t.bus.deadline(), t.r(0x06)), (None, [1]));
        t.w(0x5e, &5u32.to_le_bytes());
        assert_eq!(t.bus.deadline(), None);
    }
    #[test]
    fn cable_changes_raise_events_and_status() {
        let mut t = Rig::new();
        t.w(0x12, &[0xb7]);
        t.w(0x3f, &[0x5d]);
        t.pmu.set_cable(true);
        assert!(!t.low());
        t.pmu.set_cable(false);
        assert_eq!((t.r(0x01), t.r(0x0a), t.r(0x3f)), ([0x48], [0], [3]));
        t.w(0x48, &[0x2f]);
        assert_eq!(t.r(0x49), [0, 0]);
    }
    #[test]
    fn power_requests_reach_the_machine() {
        let mut t = Rig::new();
        t.w(0x12, &[0x88, 0xff, 0xff, 0xff, 0xff, 0xae, 0xff, 0xff, 0xff]);
        t.w(0x1b, &[2]);
        assert_eq!(t.pmu.power(), Power::Sleep);
        t.pmu.set_button(Button::Menu, true);
        assert_eq!((t.pmu.power(), t.r(0x01), t.r(0x1b)), (Power::On, [1], [0]));
        // An event that is already pending prevents sleep.
        t.pmu.set_button(Button::Menu, false);
        t.w(0x1b, &[2]);
        assert_eq!(t.pmu.power(), Power::On);
        t.w(0x99, &[0x0e]);
        assert_eq!(t.pmu.power(), Power::On);
        t.w(0xa5, &[1, 2, 3, 4]);
        t.w(0x99, &[0x2b]);
        assert_eq!(t.pmu.power(), Power::Reset);
        t.pmu.restart();
        assert_eq!((t.pmu.power(), t.r(0xa5), t.r(0x12)), (Power::On, [1, 2, 3, 4], [0xff]));
        t.w(0xb0, &[0x90]);
        assert!(t.pmu.halt_requested());
        t.w(0x1b, &[1]);
        assert_eq!(t.pmu.power(), Power::Off);
    }
    #[test]
    fn regulators_and_gpio_outputs_decode() {
        let mut t = Rig::new();
        assert_eq!(t.pmu.ldo(4), Some(Ldo { enabled: false, millivolts: 1800 }));
        t.w(0x30, &[24]);
        t.w(0x21, &[2]);
        assert_eq!(t.pmu.ldo(4), Some(Ldo { enabled: true, millivolts: 3000 }));
        assert_eq!((t.pmu.ldo(0), t.pmu.ldo(24)), (None, None));
        t.w(0x70, &[0x0a, 0x7b]);
        assert_eq!((t.pmu.gpio(8), t.pmu.gpio(9), t.pmu.gpio(12)), (Some(true), None, None));
        t.pmu.set_gpio(9, true);
        assert_eq!((t.r(0x0d), t.r(0x04)), ([2], [2]));
    }
    #[test]
    fn bank_one_is_separate_and_its_conversions_finish() {
        let mut t = Rig::new();
        t.w(0x62, &[0x01]);
        t.w(0x1e, &[1]);
        t.w(0x5f, &[0x85]);
        assert_eq!(t.r(0x5f), [0x05, 0, 0]);
        t.w(0x1e, &[0]);
        assert_eq!((t.r(0x5f), t.r(0x62)), ([0], [1]));
    }
}
