//! Watchdog ("wdt-version 1"): one 24 MHz counter with an interrupt and a reset compare.
use crate::bus::{Ctx, Device, Size};
use std::sync::{Arc, atomic::{AtomicBool, Ordering::{Acquire, Release}}};

/// Physical base and size of the register window. It lies inside the PMGR range.
pub const BASE: u32 = 0x3f10_3020;
pub const SIZE: u32 = 0x10;
pub const IRQ: usize = 4;

const COUNT: u32 = 0x0;
const RESET_AT: u32 = 0x4;
const IRQ_AT: u32 = 0x8;
const CTL: u32 = 0xc;

const CTL_IRQ: u32 = 1 << 0;
/// Interrupt status, write one to clear.
const CTL_STATUS: u32 = 1 << 1;
const CTL_RESET: u32 = 1 << 2;
const CTL_STORED: u32 = 0xd;
/// The interrupt half works only together with the reset half; `CTL` = 1 or 9 alone never fires.
const CTL_IRQ_ON: u32 = CTL_IRQ | CTL_RESET;

/// Set when the watchdog has reset the machine; the owner of the machine polls it.
#[derive(Default)]
pub struct ResetLine(AtomicBool);
impl ResetLine {
    pub fn asserted(&self) -> bool { self.0.load(Acquire) }
}

pub struct Wdt {
    /// Guest time at which the counter was zero, modulo 2^64.
    zero: u64,
    reset_at: u32,
    irq_at: u32,
    ctl: u32,
    status: bool,
    /// Guest times of the next interrupt and reset. The interrupt fires once per arming.
    bark: Option<u64>,
    bite: Option<u64>,
    reset: Arc<ResetLine>,
}

impl Default for Wdt {
    fn default() -> Self { Self::new() }
}

impl Wdt {
    pub fn new() -> Self {
        Self { zero: 0, reset_at: 0, irq_at: 0, ctl: 0, status: false, bark: None, bite: None, reset: Arc::default() }
    }
    pub fn reset_line(&self) -> Arc<ResetLine> { self.reset.clone() }

    fn count(&self, now: u64) -> u32 { now.wrapping_sub(self.zero) as u32 }
    /// Guest time at which the counter is at or above `compare`.
    fn reaches(&self, now: u64, compare: u32) -> u64 {
        now.saturating_add(compare.saturating_sub(self.count(now)).into())
    }
    fn arm_irq(&mut self, now: u64) {
        self.bark = (self.ctl & CTL_IRQ_ON == CTL_IRQ_ON).then(|| self.reaches(now, self.irq_at));
    }
    fn arm_reset(&mut self, now: u64) {
        self.bite = (self.ctl & CTL_RESET != 0).then(|| self.reaches(now, self.reset_at));
    }
    fn advance(&mut self, ctx: &Ctx) {
        if self.bark.is_some_and(|t| t <= ctx.now) {
            self.bark = None;
            self.status = true;
            ctx.irq.set(IRQ, true);
        }
        if self.bite.is_some_and(|t| t <= ctx.now) {
            self.bite = None;
            self.reset.0.store(true, Release);
        }
    }
}

impl Device for Wdt {
    fn read(&mut self, ctx: &Ctx, offset: u32, _size: Size) -> u32 {
        self.advance(ctx);
        match offset {
            COUNT => self.count(ctx.now),
            RESET_AT => self.reset_at,
            IRQ_AT => self.irq_at,
            CTL => self.ctl | if self.status { CTL_STATUS } else { 0 },
            _ => 0,
        }
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, _size: Size, value: u32) {
        self.advance(ctx);
        match offset {
            COUNT => {
                self.zero = ctx.now.wrapping_sub(value.into());
                self.arm_irq(ctx.now);
                self.arm_reset(ctx.now);
            }
            RESET_AT => { self.reset_at = value; self.arm_reset(ctx.now) }
            IRQ_AT => { self.irq_at = value; self.arm_irq(ctx.now) }
            CTL => {
                if value & CTL_STATUS != 0 {
                    self.status = false;
                    ctx.irq.set(IRQ, false);
                }
                let was_on = self.ctl & CTL_IRQ_ON == CTL_IRQ_ON;
                self.ctl = value & CTL_STORED;
                // Acknowledging must not re-arm: the driver clears the status before it restarts the count.
                if !was_on || self.ctl & CTL_IRQ_ON != CTL_IRQ_ON { self.arm_irq(ctx.now) }
                self.arm_reset(ctx.now);
            }
            _ => {}
        }
        self.advance(ctx);
    }
    fn deadline(&self) -> Option<u64> {
        match (self.bark, self.bite) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }
    fn tick(&mut self, ctx: &Ctx) { self.advance(ctx) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{IrqLines, Ram};

    struct Rig { ram: Ram, irq: IrqLines, now: u64, wdt: Wdt }
    impl Rig {
        fn new() -> Self { Self { ram: Ram::new(4), irq: IrqLines::default(), now: 1 << 33, wdt: Wdt::new() } }
        fn rd(&mut self, offset: u32) -> u32 {
            self.wdt.read(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word)
        }
        fn wr(&mut self, offset: u32, value: u32) {
            self.wdt.write(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word, value)
        }
        fn run(&mut self, ticks: u64) {
            self.now += ticks;
            self.wdt.tick(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now });
        }
        fn line(&self) -> bool { self.irq.word(0) & 1 << IRQ != 0 }
        fn reset(&self) -> bool { self.wdt.reset_line().asserted() }
        /// The register sequence of the driver's enable routine.
        fn enable(&mut self, period: u32) {
            for (offset, value) in [(COUNT, 0), (IRQ_AT, period / 2), (RESET_AT, period), (CTL, 5), (COUNT, 0)] {
                self.wr(offset, value);
            }
        }
    }

    #[test]
    fn counter_runs_while_disabled_and_is_writable() {
        let mut r = Rig::new();
        r.wr(COUNT, 0x8000_0000);
        r.run(24_000_000);
        assert_eq!(r.rd(COUNT), 0x8000_0000 + 24_000_000);
        r.wr(COUNT, u32::MAX);
        r.run(1);
        assert_eq!(r.rd(COUNT), 0);
        assert_eq!(r.wdt.deadline(), None);
        assert!(!r.reset());
    }
    #[test]
    fn interrupt_then_restart_never_resets() {
        let mut r = Rig::new();
        r.enable(1000);
        for _ in 0..3 {
            assert_eq!(r.wdt.deadline(), Some(r.now + 500));
            r.run(499);
            assert!(!r.line());
            r.run(1);
            assert!(r.line());
            let ctl = r.rd(CTL);
            assert_eq!(ctl, 7);
            r.wr(CTL, ctl | CTL_STATUS);
            assert!(!r.line());
            r.run(10);
            assert!(!r.line());
            r.wr(COUNT, 0);
        }
        assert!(!r.reset());
    }
    #[test]
    fn missed_restart_resets_at_the_compare() {
        let mut r = Rig::new();
        r.enable(1000);
        r.run(999);
        assert!(!r.reset());
        r.run(1);
        assert!(r.reset());
        assert_eq!(r.wdt.deadline(), None);
    }
    #[test]
    fn restart_request_resets_at_once() {
        let mut r = Rig::new();
        r.wr(RESET_AT, u32::MAX);
        r.wr(CTL, 4);
        assert!(!r.reset());
        r.wr(RESET_AT, 0);
        assert!(r.reset());
    }
    #[test]
    fn disabling_cancels_both_compares() {
        let mut r = Rig::new();
        r.enable(1000);
        r.wr(CTL, 0);
        r.run(5000);
        assert!(!r.line() && !r.reset());
    }
}
