//! Pad controller ("gpio,s5l8950x"): 29 ports of 8 pads, and eight interrupt groups of 32 pads that
//! share one line of the interrupt controller.
//!
//! A pad's number is `port * 8 + bit`, as in the device tree's `interrupts`. The `function-*`
//! properties write the same pad as `port << 8 | bit`; [`Pins`] accepts both, since the plain
//! numbers end below 0x100.
use super::Pins;
use super::pmgr::{Registers, lane};
use crate::bus::{Ctx, Device, IrqLines, Size};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

pub const BASE: u32 = 0x3fa0_0000;
pub const SIZE: u32 = 0x1000;
pub const IRQ: usize = 0x77;
const PINS: usize = 29 * 8;
const GROUPS: usize = 8;

/// One configuration word per pad, from offset 0.
const CONFIG_END: u32 = 4 * PINS as u32;
/// One word per group each. Both mask registers read back the mask.
const MASK_SET: u32 = 0x800;
const MASK_CLEAR: u32 = 0x840;
/// Write one to clear.
const STATUS: u32 = 0x880;
const GROUP_BYTES: u32 = 4 * GROUPS as u32;
/// One bit per group.
const SUMMARY: u32 = 0xc00;

// Configuration word. Bits 5 and 6 select the pad's peripheral function, 0 is GPIO.
const DATA: u32 = 1;
const MODE: u32 = 7 << 1;
const OUTPUT: u32 = 1 << 1;
const LEVEL_HIGH: u32 = 2 << 1;
const LEVEL_LOW: u32 = 3 << 1;
const EDGE_RISING: u32 = 4 << 1;
const EDGE_FALLING: u32 = 5 << 1;
const EDGE_ANY: u32 = 6 << 1;
const FUNCTION: u32 = 3 << 5;
const PULL: u32 = 3 << 7;
const PULL_DOWN: u32 = 1 << 7;
const PULL_UP: u32 = 3 << 7;

/// Pads that idle low while no model drives them, because their signal is active high: gyroscope,
/// accelerometer and TriStar interrupts, and the ready, wake and time lines of modem and WLAN. All
/// others idle high.
const IDLE_LOW: [usize; 10] = [0x0a, 0x1e, 0x1f, 0x2b, 0x39, 0x43, 0xc8, 0xd3, 0xe1, 0xe4];

/// Inputs of /device-tree/buttons; the values are pad numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Home = 0,
    Power = 1,
    VolumeUp = 2,
    VolumeDown = 3,
    /// The ringer switch; "pressed" is silent.
    Silent = 4,
}

struct State {
    regs: Registers,
    /// Pads driven from outside, and at which level.
    driven: [u32; GROUPS],
    high: [u32; GROUPS],
    latched: [u32; GROUPS],
    masked: [u32; GROUPS],
}

impl State {
    fn config(&self, pin: usize) -> u32 { self.regs.get(4 * pin as u32) }

    fn level(&self, pin: usize) -> bool {
        let config = self.config(pin);
        let (group, bit) = (pin / 32, 1 << (pin % 32));
        if config & (MODE | FUNCTION) == OUTPUT { config & DATA != 0 }
        else if self.driven[group] & bit != 0 { self.high[group] & bit != 0 }
        else {
            match config & PULL {
                PULL_UP => true,
                PULL_DOWN => false,
                _ => !IDLE_LOW.contains(&pin),
            }
        }
    }
    /// Latches the pad's interrupt if its condition holds, `before` being the previous level.
    fn detect(&mut self, pin: usize, before: bool) {
        let now = self.level(pin);
        let fires = match self.config(pin) & MODE {
            LEVEL_HIGH => now,
            LEVEL_LOW => !now,
            EDGE_RISING => now && !before,
            EDGE_FALLING => !now && before,
            EDGE_ANY => now != before,
            _ => false,
        };
        if fires { self.latched[pin / 32] |= 1 << (pin % 32) }
    }
    fn drive(&mut self, pin: usize, level: bool) {
        let before = self.level(pin);
        let (group, bit) = (pin / 32, 1 << (pin % 32));
        self.driven[group] |= bit;
        if level { self.high[group] |= bit } else { self.high[group] &= !bit }
        self.detect(pin, before);
    }
    fn configure(&mut self, pin: usize, value: u32) {
        let (mode, before) = (self.config(pin) & MODE, self.level(pin));
        self.regs.set(4 * pin as u32, value);
        // Selecting an edge mode is not an edge.
        let before = if value & MODE == mode { before } else { self.level(pin) };
        self.detect(pin, before);
    }
    /// A level interrupt that is still asserted latches again.
    fn acknowledge(&mut self, group: usize, bits: u32) {
        self.latched[group] &= !bits;
        for bit in (0..32).filter(|bit| bits >> bit & 1 != 0) {
            let pin = group * 32 + bit;
            if pin < PINS { self.detect(pin, self.level(pin)) }
        }
    }
    fn pending(&self, group: usize) -> u32 { self.latched[group] & !self.masked[group] }
    fn summary(&self) -> u32 { (0..GROUPS).fold(0, |s, g| s | u32::from(self.pending(g) != 0) << g) }

    fn read(&mut self, offset: u32) -> u32 {
        if offset < CONFIG_END {
            let pin = offset as usize / 4;
            return self.config(pin) & !DATA | u32::from(self.level(pin));
        }
        if offset == SUMMARY { return self.summary() }
        match group(offset) {
            Some((MASK_SET | MASK_CLEAR, g)) => self.masked[g],
            Some((_, g)) => self.pending(g),
            None => { self.regs.note(offset); self.regs.get(offset) }
        }
    }
    fn write(&mut self, offset: u32, value: u32) {
        if offset < CONFIG_END { return self.configure(offset as usize / 4, value) }
        match group(offset) {
            Some((MASK_SET, g)) => self.masked[g] |= value,
            Some((MASK_CLEAR, g)) => self.masked[g] &= !value,
            Some((_, g)) => self.acknowledge(g, value),
            None if offset == SUMMARY => {}
            None => { self.regs.note(offset); self.regs.set(offset, value) }
        }
    }
}

/// Splits the offset of a per-group register into the register and the group.
fn group(offset: u32) -> Option<(u32, usize)> {
    [MASK_SET, MASK_CLEAR, STATUS].into_iter()
        .find(|base| (*base..base + GROUP_BYTES).contains(&offset))
        .map(|base| (base, (offset - base) as usize / 4))
}

/// The pads as the rest of the machine sees them. Usable from any thread.
pub struct Pads { state: Mutex<State>, irq: Arc<IrqLines> }

impl Pads {
    fn lock(&self) -> MutexGuard<'_, State> { self.state.lock().unwrap_or_else(PoisonError::into_inner) }
    /// Runs a change and brings the interrupt line up to date before anyone else gets the lock.
    fn change(&self, f: impl FnOnce(&mut State)) {
        let mut state = self.lock();
        f(&mut state);
        self.irq.set(IRQ, state.summary() != 0);
    }
    /// A pressed button, and the switch when it is silent, pulls its pad low.
    pub fn set_button(&self, button: Button, pressed: bool) {
        self.drive(button as u32, !pressed);
    }
    /// Offsets the guest accessed that are only stored, each once.
    pub fn unmodelled(&self) -> Vec<u32> { self.lock().regs.unmodelled().collect() }
}

/// Accepts `port * 8 + bit` and `port << 8 | bit`.
fn pad(pin: u32) -> Option<usize> {
    let flat = if pin < 0x100 { pin } else if pin & 0xff < 8 { (pin >> 8) * 8 + (pin & 7) } else { return None };
    ((flat as usize) < PINS).then_some(flat as usize)
}

/// Pads that do not exist ignore `drive` and read low.
impl Pins for Pads {
    fn drive(&self, pin: u32, level: bool) {
        if let Some(pin) = pad(pin) { self.change(|s| s.drive(pin, level)) }
    }
    fn level(&self, pin: u32) -> bool { pad(pin).is_some_and(|pin| self.lock().level(pin)) }
}

/// The register block. Everything else uses the shared [`Pads`].
pub struct Gpio(Arc<Pads>);

impl Gpio {
    /// All buttons are released and the ringer is on.
    pub fn new(irq: Arc<IrqLines>) -> Self {
        let state = State {
            regs: Registers::new(SIZE), driven: [0; GROUPS], high: [0; GROUPS], latched: [0; GROUPS],
            masked: [u32::MAX; GROUPS],
        };
        let pads = Pads { state: Mutex::new(state), irq };
        for b in [Button::Home, Button::Power, Button::VolumeUp, Button::VolumeDown, Button::Silent] {
            pads.set_button(b, false);
        }
        Self(Arc::new(pads))
    }
    pub fn pads(&self) -> Arc<Pads> { self.0.clone() }
}

impl Device for Gpio {
    fn read(&mut self, _ctx: &Ctx, offset: u32, size: Size) -> u32 {
        lane(self.0.lock().read(offset & !3), offset, size)
    }
    fn write(&mut self, _ctx: &Ctx, offset: u32, size: Size, value: u32) {
        self.0.change(|s| if size == Size::Word { s.write(offset, value) } else { s.regs.note(offset) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::Ram;

    const PMU: u32 = 6;
    const TOUCH: u32 = 0xc9;

    struct Rig { gpio: Gpio, pads: Arc<Pads>, irq: Arc<IrqLines>, ram: Ram }
    impl Rig {
        fn new() -> Self {
            let irq = Arc::new(IrqLines::default());
            let gpio = Gpio::new(irq.clone());
            Self { pads: gpio.pads(), gpio, irq, ram: Ram::new(4) }
        }
        fn read(&mut self, offset: u32) -> u32 {
            self.gpio.read(&Ctx { ram: &self.ram, irq: &self.irq, now: 0 }, offset, Size::Word)
        }
        fn write(&mut self, offset: u32, value: u32) {
            self.gpio.write(&Ctx { ram: &self.ram, irq: &self.irq, now: 0 }, offset, Size::Word, value)
        }
        fn line(&self) -> bool { self.irq.word(IRQ / 32) >> (IRQ % 32) & 1 != 0 }
        /// Configures and unmasks a pad the way the kernel does.
        fn enable(&mut self, pin: u32, mode: u32) {
            self.write(4 * pin, 0x200 | mode);
            let (group, bit) = (pin / 32 * 4, 1 << (pin % 32));
            if matches!(mode, LEVEL_HIGH | LEVEL_LOW) { self.write(STATUS + group, bit) }
            self.write(MASK_CLEAR + group, bit);
        }
        fn mask(&mut self, pin: u32) { self.write(MASK_SET + pin / 32 * 4, 1 << (pin % 32)) }
        /// The kernel's interrupt handler: edges are acknowledged before the driver runs, levels after
        /// it. `driver` stands for the driver's own handler. Returns the pads served.
        fn serve(&mut self, mut driver: impl FnMut(&mut Rig, u32)) -> Vec<u32> {
            let mut served = Vec::new();
            loop {
                let summary = self.read(SUMMARY);
                if summary == 0 { return served }
                let group = summary.ilog2();
                let status = self.read(STATUS + group * 4);
                if status == 0 { continue }
                let bit = status.ilog2();
                let pin = group * 32 + bit;
                let level = self.read(4 * pin) & 0xc == 4;
                if !level { self.write(STATUS + group * 4, 1 << bit) }
                driver(self, pin);
                if level { self.write(STATUS + group * 4, 1 << bit) }
                served.push(pin);
                assert!(served.len() < 100, "interrupt storm");
            }
        }
    }

    #[test]
    fn edge_modes_fire_once_per_matching_edge() {
        for (mode, on_rise, on_fall) in [(EDGE_RISING, true, false), (EDGE_FALLING, false, true), (EDGE_ANY, true, true)] {
            let mut t = Rig::new();
            t.pads.drive(TOUCH, false);
            t.enable(TOUCH, mode);
            assert!(!t.line(), "selecting mode {mode:#x} is not an edge");
            for (level, expected) in [(true, on_rise), (true, false), (false, on_fall), (false, false)] {
                t.pads.drive(TOUCH, level);
                assert_eq!(t.line(), expected, "mode {mode:#x}, level {level}");
                assert_eq!(t.serve(|_, _| {}), if expected { vec![TOUCH] } else { vec![] });
                assert!(!t.line());
            }
        }
    }
    #[test]
    fn level_modes_fire_until_the_source_is_quiet() {
        for (mode, active) in [(LEVEL_HIGH, true), (LEVEL_LOW, false)] {
            let mut t = Rig::new();
            t.pads.drive(PMU, !active);
            t.enable(PMU, mode);
            assert!(!t.line());
            t.pads.drive(PMU, active);
            assert!(t.line());
            t.write(STATUS, 1 << PMU);
            assert!(t.line(), "an acknowledge does not silence an active level");
            assert_eq!(t.serve(|t, pin| t.pads.drive(pin, !active)), [PMU]);
            assert!(!t.line());
        }
    }
    #[test]
    fn a_level_masked_by_its_handler_does_not_storm_and_returns_on_unmask() {
        let mut t = Rig::new();
        t.enable(PMU, LEVEL_LOW);
        t.pads.drive(PMU, false);
        // Another pad of the same group stays serviceable meanwhile.
        t.enable(2, EDGE_ANY);
        assert_eq!(t.serve(|t, pin| t.mask(pin)), [PMU]);
        t.pads.set_button(Button::VolumeUp, true);
        assert_eq!(t.serve(|_, _| {}), [2]);
        t.enable(PMU, LEVEL_LOW);
        assert!(t.line());
        t.mask(PMU);
        t.pads.drive(PMU, true);
        t.enable(PMU, LEVEL_LOW);
        assert!(!t.line(), "a level that went away while masked is forgotten");
    }
    #[test]
    fn an_edge_is_remembered_while_masked() {
        let mut t = Rig::new();
        t.enable(TOUCH, EDGE_FALLING);
        t.mask(TOUCH);
        t.pads.drive(TOUCH, true);
        t.pads.drive(TOUCH, false);
        assert!(!t.line());
        assert_eq!((t.read(SUMMARY), t.read(STATUS + 24)), (0, 0));
        t.write(MASK_CLEAR + 24, 1 << 9);
        assert_eq!((t.read(SUMMARY), t.read(STATUS + 24), t.line()), (1 << 6, 1 << 9, true));
    }
    #[test]
    fn mask_registers_restore_a_saved_mask() {
        let mut t = Rig::new();
        assert_eq!(t.read(MASK_SET + 4), u32::MAX);
        t.write(MASK_CLEAR + 4, 0xf0);
        let saved = t.read(MASK_SET + 4);
        t.write(MASK_SET + 4, u32::MAX);
        t.write(MASK_SET + 4, saved);
        t.write(MASK_CLEAR + 4, !saved);
        assert_eq!(t.read(MASK_SET + 4), !0xf0);
    }
    #[test]
    fn every_group_reaches_the_summary() {
        let mut t = Rig::new();
        for group in 0..GROUPS as u32 {
            let pin = group * 32 + 5;
            t.enable(pin, EDGE_ANY);
            t.pads.drive(pin, !t.pads.level(pin));
            assert_eq!(t.read(SUMMARY), 1 << group);
            assert_eq!(t.serve(|_, _| {}), [pin]);
        }
    }
    #[test]
    fn buttons_have_the_levels_and_edges_the_driver_expects() {
        let mut t = Rig::new();
        for b in [Button::Home, Button::Power, Button::VolumeUp, Button::VolumeDown, Button::Silent] {
            let pin = b as u32;
            t.enable(pin, EDGE_ANY);
            assert_eq!(t.read(4 * pin) & DATA, 1, "{b:?} released");
            t.pads.set_button(b, true);
            assert!(t.line());
            assert_eq!(t.read(4 * pin) & DATA, 0, "{b:?} pressed");
            assert_eq!(t.serve(|_, _| {}), [pin]);
            t.pads.set_button(b, true);
            assert!(!t.line(), "{b:?} held");
            t.pads.set_button(b, false);
            assert_eq!(t.read(4 * pin) & DATA, 1);
            assert_eq!(t.serve(|_, _| {}), [pin]);
        }
    }
    #[test]
    fn outputs_show_the_guest_level_and_functions_the_pad() {
        let mut t = Rig::new();
        let reset = 0x1c07;
        t.pads.drive(reset, false);
        t.write(4 * 0xe7, 0x213);
        assert!(t.pads.level(reset) && t.pads.level(0xe7), "both spellings name the same pad");
        t.write(4 * 0xe7, 0x212);
        assert!(!t.pads.level(reset));
        // The kernel leaves the output mode set when it gives a pad back to its peripheral.
        let sda = 0x3a;
        t.pads.drive(sda, true);
        t.write(4 * sda, 0x242);
        assert_eq!(t.read(4 * sda), 0x243);
    }
    #[test]
    fn undriven_pads_follow_their_pull_or_idle_level() {
        let mut t = Rig::new();
        for (config, level) in [(PULL_UP, true), (PULL_DOWN, false), (0, true)] {
            t.write(4 * 0x60, config);
            assert_eq!(t.pads.level(0x60), level);
        }
        // Without a sensor model these must not raise their active-high interrupt.
        for pin in [0xe1, 0x43, 0x1f, 0x1e, 0xe4] { t.enable(pin, LEVEL_HIGH) }
        assert!(!t.line());
    }
    #[test]
    fn stray_accesses_are_harmless_and_listed_once() {
        let mut t = Rig::new();
        t.write(0xc48, 1);
        assert_eq!(t.read(0xc48), 1);
        t.write(0xffc, u32::MAX);
        for g in 0..GROUPS as u32 { t.write(STATUS + 4 * g, u32::MAX) }
        for pin in [0xe8, 0xff, 0x708, 0x1d00, u32::MAX] {
            t.pads.drive(pin, true);
            assert!(!t.pads.level(pin));
        }
        assert_eq!(t.pads.unmodelled(), [0xc48, 0xffc]);
    }
}
