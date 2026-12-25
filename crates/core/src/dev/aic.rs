//! Interrupt controller ("aic,1") with its inter-processor interrupts, per-CPU timers and time base.
//!
//! Interrupts are levels. Reading the event register returns one pending source and masks it; the
//! handler unmasks it when done, and it fires again if its level is still high.
use crate::bus::{Ctx, Device, IRQ_COUNT, IrqLines, Size};
use std::collections::BTreeMap;
use std::sync::{Arc, atomic::{AtomicU32, Ordering::{AcqRel, Acquire, Release}}};

pub const BASE: u32 = 0x3f20_0000;
pub const SIZE: u32 = 0x1_0000;
/// Register windows: the two application cores and the storage IOP.
pub const CPUS: usize = 3;
pub const IOP_CPU: usize = 2;
const WORDS: usize = IRQ_COUNT / 32;

const INFO: u32 = 0x0004;
const CONFIG: u32 = 0x0010;
const TIME_LO: u32 = 0x0020;
const TIME_HI: u32 = 0x0028;
/// Window of the CPU making the access.
const BANKED: u32 = 0x2000;
const WINDOWS: u32 = 0x5000;
const WINDOW_SIZE: u32 = 0x80;
const WINDOWS_END: u32 = WINDOWS + CPUS as u32 * WINDOW_SIZE;
const TARGET: u32 = 0x3000;
const TARGET_END: u32 = TARGET + 4 * IRQ_COUNT as u32;
const SOFT_SET: u32 = 0x4000;
const SOFT_CLEAR: u32 = 0x4080;
const MASK_SET: u32 = 0x4100;
const MASK_CLEAR: u32 = 0x4180;
const LINE_STATE: u32 = 0x4200;

const WHOAMI: u32 = 0x00;
const EVENT: u32 = 0x04;
const IPI_SET: u32 = 0x08;
const IPI_CLEAR: u32 = 0x0c;
const TIMER_CONFIG: u32 = 0x10;
const TIMER_COUNT: u32 = 0x14;
const TIMER_STATUS: u32 = 0x18;
const LOCAL_SET: u32 = 0x1c;
const LOCAL_CLEAR: u32 = 0x20;
const IPI_MASK_SET: u32 = 0x24;
const IPI_MASK_CLEAR: u32 = 0x28;

const EVENT_EXTERNAL: u32 = 1 << 16;
const EVENT_IPI_OTHER: u32 = 4 << 16 | 1;
const EVENT_IPI_SELF: u32 = 4 << 16 | 2;
const EVENT_TIMER: u32 = 7 << 16 | 1;
const EVENT_SOFT_TIMER: u32 = 7 << 16 | 4;

const CONFIG_ENABLE: u32 = 1;
/// The bits iBoot sets before it starts the kernel. The kernel never enables the controller itself.
const CONFIG_FROM_IBOOT: u32 = 0x1_0771;

const IPI_OTHER: u32 = 1;
const IPI_SELF: u32 = 1 << 31;
/// In `LOCAL_SET` and `LOCAL_CLEAR`: the software timer interrupt's state and the timer's mask.
const LOCAL_SOFT_TIMER: u32 = 1;
const LOCAL_TIMER_MASK: u32 = 2;

const TIMER_ENABLE: u32 = 1;
const TIMER_FIQ_OFF: u32 = 1 << 1;
const SOFT_TIMER_FIQ_OFF: u32 = 1 << 3;
const FIQ_SELECT: u32 = 3 << 4;
const FIQ_SELECT_TIMER: u32 = 0;
const FIQ_SELECT_SOFT_TIMER: u32 = 1 << 4;
const TIMER_CONFIG_FROM_IBOOT: u32 = 0xe;

/// Unmasked local sources in `AicLines::local`. The same bits shifted by `FIQ` assert the FIQ output.
const AT_IPI_OTHER: u32 = 1;
const AT_IPI_SELF: u32 = 2;
const AT_TIMER: u32 = 4;
const AT_SOFT_TIMER: u32 = 8;
const FIQ: u32 = 16;
const IRQ_SOURCES: u32 = (1 << FIQ) - 1;

/// Offset to use for an access by `cpu`: `bus::Device` does not carry the CPU number, so the
/// machine moves accesses to the banked window into that CPU's own window.
pub fn banked(cpu: usize, offset: u32) -> u32 {
    if cpu < CPUS && offset & !(WINDOW_SIZE - 1) == BANKED {
        WINDOWS + cpu as u32 * WINDOW_SIZE + (offset - BANKED)
    } else { offset }
}

/// The controller's outputs and software interrupts, usable from any thread without the device lock.
#[derive(Default)]
pub struct AicLines {
    soft: [AtomicU32; WORDS],
    /// IRQs that are unmasked and targeted at each CPU; zero while the controller is disabled.
    open: [[AtomicU32; WORDS]; CPUS],
    local: [AtomicU32; CPUS],
    /// One bit per CPU.
    soft_timer: AtomicU32,
}

impl AicLines {
    /// Level of a CPU's IRQ output. `cpu` must be below `CPUS`.
    pub fn irq(&self, cpu: usize, lines: &IrqLines) -> bool {
        self.local[cpu].load(Acquire) & IRQ_SOURCES != 0 || (0..WORDS).any(|i| self.pending(cpu, i, lines) != 0)
    }
    /// Level of a CPU's FIQ output, which only the timers of the controller can drive.
    pub fn fiq(&self, cpu: usize) -> bool { self.local[cpu].load(Acquire) >> FIQ != 0 }

    fn pending(&self, cpu: usize, word: usize, lines: &IrqLines) -> u32 {
        (lines.word(word) | self.soft[word].load(Acquire)) & self.open[cpu][word].load(Acquire)
    }

    /// Latches a software interrupt, as a write to the set register does.
    pub fn raise(&self, irq: usize) {
        if let Some(word) = self.soft.get(irq / 32) { word.fetch_or(1 << (irq % 32), AcqRel); }
    }
    /// Tests and clears a software interrupt, for a modelled processor that receives it.
    pub fn take_soft(&self, irq: usize) -> bool {
        let bit = 1 << (irq % 32);
        self.soft.get(irq / 32).is_some_and(|word| word.fetch_and(!bit, AcqRel) & bit != 0)
    }
    /// Tests and clears the software timer interrupt of a CPU; the kernel uses it as the IOP's NMI.
    pub fn take_soft_timer(&self, cpu: usize) -> bool {
        if cpu >= CPUS || self.soft_timer.fetch_and(!(1 << cpu), AcqRel) & 1 << cpu == 0 { return false }
        self.local[cpu].fetch_and(!(AT_SOFT_TIMER | AT_SOFT_TIMER << FIQ), AcqRel);
        true
    }
}

#[derive(Clone, Copy)]
enum Count {
    Held(u32),
    /// Counting down; zero at this guest time.
    Running(u64),
}

struct Local {
    ipi: u32,
    ipi_mask: u32,
    timer_config: u32,
    timer_masked: bool,
    timer_fired: bool,
    count: Count,
}

impl Local {
    fn new() -> Self {
        Self {
            ipi: 0,
            ipi_mask: IPI_OTHER | IPI_SELF,
            timer_config: TIMER_CONFIG_FROM_IBOOT,
            timer_masked: true,
            timer_fired: false,
            count: Count::Held(u32::MAX),
        }
    }
    fn count(&self, now: u64) -> u32 {
        match self.count { Count::Held(v) => v, Count::Running(zero_at) => zero_at.wrapping_sub(now) as u32 }
    }
    fn set_count(&mut self, now: u64, value: u32) {
        self.count = if self.timer_config & TIMER_ENABLE != 0 {
            Count::Running(now.wrapping_add(value.into()))
        } else { Count::Held(value) };
    }
    /// Latches expiry. The counter wraps and keeps running.
    fn advance(&mut self, now: u64) -> bool {
        let Count::Running(zero_at) = self.count else { return false };
        if now < zero_at { return false }
        self.count = Count::Running(zero_at + (((now - zero_at) >> 32) + 1 << 32));
        self.timer_fired = true;
        true
    }
    /// Sources that assert an output, in the layout of `AicLines::local`.
    fn sources(&self, soft_timer: bool) -> u32 {
        let ipi = self.ipi & !self.ipi_mask;
        let mut out = 0;
        if ipi & IPI_OTHER != 0 { out |= AT_IPI_OTHER }
        if ipi & IPI_SELF != 0 { out |= AT_IPI_SELF }
        if self.timer_fired && !self.timer_masked {
            out |= self.route(AT_TIMER, TIMER_FIQ_OFF, FIQ_SELECT_TIMER);
        }
        if soft_timer { out |= self.route(AT_SOFT_TIMER, SOFT_TIMER_FIQ_OFF, FIQ_SELECT_SOFT_TIMER) }
        out
    }
    fn route(&self, source: u32, fiq_off: u32, select: u32) -> u32 {
        if self.timer_config & (fiq_off | FIQ_SELECT) == select { source << FIQ } else { source }
    }
}

pub struct Aic {
    lines: Arc<AicLines>,
    config: u32,
    mask: [u32; WORDS],
    targets: [[u32; WORDS]; CPUS],
    cpus: [Local; CPUS],
    /// Offsets without a model, with the last value written.
    unmodelled: BTreeMap<u32, u32>,
}

impl Default for Aic {
    fn default() -> Self { Self::new() }
}

impl Aic {
    /// The state iBoot hands to the kernel: enabled, with every source masked.
    pub fn new() -> Self {
        Self {
            lines: Arc::default(),
            config: CONFIG_FROM_IBOOT,
            mask: [u32::MAX; WORDS],
            targets: [[0; WORDS]; CPUS],
            cpus: std::array::from_fn(|_| Local::new()),
            unmodelled: BTreeMap::new(),
        }
    }
    pub fn lines(&self) -> Arc<AicLines> { self.lines.clone() }
    /// Registers the guest touched that have no model, with the last value written to each.
    pub fn unmodelled(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.unmodelled.iter().map(|(&offset, &value)| (offset, value))
    }

    fn enabled(&self) -> bool { self.config & CONFIG_ENABLE != 0 }
    fn publish_word(&self, word: usize) {
        for (open, targets) in self.lines.open.iter().zip(&self.targets) {
            let value = if self.enabled() { targets[word] & !self.mask[word] } else { 0 };
            open[word].store(value, Release);
        }
    }
    fn publish_local(&self, cpu: usize) {
        let soft_timer = self.lines.soft_timer.load(Acquire) & 1 << cpu != 0;
        let value = if self.enabled() { self.cpus[cpu].sources(soft_timer) } else { 0 };
        self.lines.local[cpu].store(value, Release);
    }
    fn advance(&mut self, now: u64) {
        for cpu in 0..CPUS {
            if self.cpus[cpu].advance(now) { self.publish_local(cpu) }
        }
    }

    /// Returns the next event of a CPU and masks its source; 0 if there is none.
    fn acknowledge(&mut self, cpu: usize, lines: &IrqLines) -> u32 {
        let sources = self.lines.local[cpu].load(Acquire);
        let local = &mut self.cpus[cpu];
        let event = if sources & AT_IPI_OTHER != 0 {
            local.ipi_mask |= IPI_OTHER;
            EVENT_IPI_OTHER
        } else if sources & AT_IPI_SELF != 0 {
            local.ipi_mask |= IPI_SELF;
            EVENT_IPI_SELF
        } else if sources & AT_TIMER != 0 {
            local.timer_masked = true;
            EVENT_TIMER
        } else if sources & AT_SOFT_TIMER != 0 {
            // It has no mask; the handler clears the state itself.
            return EVENT_SOFT_TIMER;
        } else {
            for word in 0..WORDS {
                let pending = self.lines.pending(cpu, word, lines);
                if pending != 0 {
                    let bit = pending.trailing_zeros();
                    self.mask[word] |= 1 << bit;
                    self.publish_word(word);
                    return EVENT_EXTERNAL | word as u32 * 32 + bit;
                }
            }
            return 0;
        };
        self.publish_local(cpu);
        event
    }

    fn read_window(&mut self, ctx: &Ctx, cpu: usize, offset: u32, register: u32) -> u32 {
        let local = &self.cpus[cpu];
        match register {
            WHOAMI => cpu as u32,
            EVENT => self.acknowledge(cpu, ctx.irq),
            IPI_SET | IPI_CLEAR => local.ipi,
            TIMER_CONFIG => local.timer_config,
            TIMER_COUNT => local.count(ctx.now),
            TIMER_STATUS => local.timer_fired.into(),
            LOCAL_SET | LOCAL_CLEAR => {
                let soft_timer = self.lines.soft_timer.load(Acquire) >> cpu & LOCAL_SOFT_TIMER;
                soft_timer | if local.timer_masked { LOCAL_TIMER_MASK } else { 0 }
            }
            IPI_MASK_SET | IPI_MASK_CLEAR => local.ipi_mask,
            _ => *self.unmodelled.entry(offset).or_default(),
        }
    }

    fn write_window(&mut self, ctx: &Ctx, cpu: usize, offset: u32, register: u32, value: u32) {
        let local = &mut self.cpus[cpu];
        match register {
            IPI_SET => {
                // A CPU's own bit does nothing; it interrupts itself with bit 31.
                for other in (0..CPUS).filter(|&other| other != cpu && value & 1 << other != 0) {
                    self.cpus[other].ipi |= IPI_OTHER;
                    self.publish_local(other);
                }
                self.cpus[cpu].ipi |= value & IPI_SELF;
            }
            IPI_CLEAR => local.ipi &= !value,
            TIMER_CONFIG => {
                let count = local.count(ctx.now);
                local.timer_config = value;
                local.set_count(ctx.now, count);
            }
            TIMER_COUNT => {
                local.set_count(ctx.now, value);
                local.advance(ctx.now);
            }
            TIMER_STATUS => if value & 1 != 0 { local.timer_fired = false },
            LOCAL_SET => {
                if value & LOCAL_SOFT_TIMER != 0 { self.lines.soft_timer.fetch_or(1 << cpu, AcqRel); }
                if value & LOCAL_TIMER_MASK != 0 { local.timer_masked = true }
            }
            LOCAL_CLEAR => {
                if value & LOCAL_SOFT_TIMER != 0 { self.lines.soft_timer.fetch_and(!(1 << cpu), AcqRel); }
                if value & LOCAL_TIMER_MASK != 0 { local.timer_masked = false }
            }
            IPI_MASK_SET => local.ipi_mask |= value & (IPI_OTHER | IPI_SELF),
            IPI_MASK_CLEAR => local.ipi_mask &= !value,
            WHOAMI | EVENT => return,
            _ => { self.unmodelled.insert(offset, value); return }
        }
        self.publish_local(cpu);
    }
}

/// Splits an offset inside the banked or per-CPU windows into CPU and register.
fn window(offset: u32) -> Option<(usize, u32)> {
    match offset {
        BANKED..=0x207f => Some((0, offset - BANKED)),
        WINDOWS..WINDOWS_END => Some((((offset - WINDOWS) / WINDOW_SIZE) as usize, offset % WINDOW_SIZE)),
        _ => None,
    }
}
/// Splits an offset inside the one-bit-per-IRQ register banks into bank and word.
fn bank(offset: u32) -> Option<(u32, usize)> {
    let word = (offset % 0x80 / 4) as usize;
    ((SOFT_SET..LINE_STATE + 0x80).contains(&offset) && word < WORDS).then_some((offset & !0x7f, word))
}

impl Device for Aic {
    fn read(&mut self, ctx: &Ctx, offset: u32, size: Size) -> u32 {
        // Every register is a word; a narrower access must not acknowledge anything.
        if size != Size::Word || offset % 4 != 0 { return *self.unmodelled.entry(offset).or_default() }
        self.advance(ctx.now);
        if let Some((cpu, register)) = window(offset) { return self.read_window(ctx, cpu, offset, register) }
        if let Some((bank, word)) = bank(offset) {
            return match bank {
                SOFT_SET | SOFT_CLEAR => self.lines.soft[word].load(Acquire),
                MASK_SET | MASK_CLEAR => self.mask[word],
                _ => ctx.irq.word(word),
            };
        }
        match offset {
            INFO => (CPUS as u32 - 1) << 16 | IRQ_COUNT as u32,
            CONFIG => self.config,
            TIME_LO => ctx.now as u32,
            TIME_HI => (ctx.now >> 32) as u32,
            TARGET..TARGET_END => {
                let irq = ((offset - TARGET) / 4) as usize;
                self.targets.iter().enumerate().fold(0, |v, (cpu, t)| v | (t[irq / 32] >> (irq % 32) & 1) << cpu)
            }
            _ => *self.unmodelled.entry(offset).or_default(),
        }
    }

    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        if size != Size::Word || offset % 4 != 0 { self.unmodelled.insert(offset, value); return }
        self.advance(ctx.now);
        if let Some((cpu, register)) = window(offset) {
            return self.write_window(ctx, cpu, offset, register, value);
        }
        if let Some((bank, word)) = bank(offset) {
            match bank {
                SOFT_SET => { self.lines.soft[word].fetch_or(value, AcqRel); }
                SOFT_CLEAR => { self.lines.soft[word].fetch_and(!value, AcqRel); }
                MASK_SET => { self.mask[word] |= value; self.publish_word(word) }
                MASK_CLEAR => { self.mask[word] &= !value; self.publish_word(word) }
                _ => {}
            }
            return;
        }
        match offset {
            CONFIG => {
                self.config = value;
                (0..WORDS).for_each(|word| self.publish_word(word));
                (0..CPUS).for_each(|cpu| self.publish_local(cpu));
            }
            INFO | TIME_LO | TIME_HI => {}
            TARGET..TARGET_END => {
                let irq = ((offset - TARGET) / 4) as usize;
                let bit = 1 << (irq % 32);
                for (cpu, targets) in self.targets.iter_mut().enumerate() {
                    if value & 1 << cpu != 0 { targets[irq / 32] |= bit } else { targets[irq / 32] &= !bit }
                }
                self.publish_word(irq / 32);
            }
            _ => { self.unmodelled.insert(offset, value); }
        }
    }

    fn deadline(&self) -> Option<u64> {
        self.cpus.iter().filter_map(|c| match c.count { Count::Running(at) => Some(at), Count::Held(_) => None }).min()
    }
    fn tick(&mut self, ctx: &Ctx) { self.advance(ctx.now) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::Ram;

    struct Rig { ram: Ram, irq: IrqLines, now: u64, aic: Aic, lines: Arc<AicLines> }
    impl Rig {
        /// Set up as the kernel driver does: IPIs open, nothing targeted.
        fn new() -> Self {
            let aic = Aic::new();
            let lines = aic.lines();
            let mut rig = Self { ram: Ram::new(4), irq: IrqLines::default(), now: 1 << 40, aic, lines };
            for cpu in 0..2 { rig.wr(cpu, BANKED + IPI_MASK_CLEAR, IPI_OTHER | IPI_SELF) }
            rig
        }
        fn rd(&mut self, cpu: usize, offset: u32) -> u32 {
            let ctx = Ctx { ram: &self.ram, irq: &self.irq, now: self.now };
            self.aic.read(&ctx, banked(cpu, offset), Size::Word)
        }
        fn wr(&mut self, cpu: usize, offset: u32, value: u32) {
            let ctx = Ctx { ram: &self.ram, irq: &self.irq, now: self.now };
            self.aic.write(&ctx, banked(cpu, offset), Size::Word, value)
        }
        fn open(&mut self, irq: u32, cpus: u32) {
            self.wr(0, TARGET + 4 * irq, cpus);
            self.wr(0, MASK_CLEAR + irq / 32 * 4, 1 << (irq % 32));
        }
        fn event(&mut self, cpu: usize) -> u32 { self.rd(cpu, BANKED + EVENT) }
        fn irq(&self, cpu: usize) -> bool { self.lines.irq(cpu, &self.irq) }
    }

    #[test]
    fn acknowledge_returns_each_pending_irq_once_lowest_first() {
        let mut r = Rig::new();
        for irq in [191, 5, 64] { r.open(irq, 1); r.irq.set(irq as usize, true) }
        r.wr(1, BANKED + IPI_SET, 1);
        assert_eq!([0; 5].map(|_| r.event(0)), [0x4_0001, 0x1_0005, 0x1_0040, 0x1_00bf, 0]);
        assert!(!r.irq(0));
    }
    #[test]
    fn level_fires_again_after_end_of_interrupt_only_if_still_high() {
        let mut r = Rig::new();
        r.open(0x77, 1);
        r.irq.set(0x77, true);
        assert_eq!(r.event(0), 0x1_0077);
        assert!(!r.irq(0));
        r.wr(0, MASK_CLEAR + 12, 1 << 23);
        assert!(r.irq(0));
        assert_eq!(r.event(0), 0x1_0077);
        r.irq.set(0x77, false);
        r.wr(0, MASK_CLEAR + 12, 1 << 23);
        assert!(!r.irq(0));
        assert_eq!(r.event(0), 0);
    }
    #[test]
    fn masking_a_pending_irq_withdraws_it_and_unmasking_restores_it() {
        let mut r = Rig::new();
        r.open(33, 1);
        r.irq.set(33, true);
        assert!(r.irq(0));
        r.wr(0, MASK_SET + 4, 2);
        assert!(!r.irq(0));
        assert_eq!(r.event(0), 0);
        assert_eq!((r.rd(0, MASK_CLEAR + 4) & 2, r.rd(0, LINE_STATE + 4)), (2, 2));
        r.wr(0, MASK_CLEAR + 4, 2);
        assert_eq!(r.event(0), 0x1_0021);
    }
    #[test]
    fn irq_reaches_only_its_target_cpus() {
        let mut r = Rig::new();
        r.open(0xa3, 1);
        r.open(0xa6, 2);
        r.irq.set(0xa6, true);
        assert_eq!((r.irq(0), r.irq(1)), (false, true));
        assert_eq!(r.event(0), 0);
        r.wr(0, TARGET + 4 * 0xa6, 3);
        assert_eq!(r.rd(1, TARGET + 4 * 0xa6), 3);
        assert_eq!((r.irq(0), r.irq(1)), (true, true));
        // The first CPU to acknowledge takes it from both.
        assert_eq!(r.event(0), 0x1_00a6);
        assert_eq!((r.irq(1), r.event(1)), (false, 0));
    }
    #[test]
    fn ipi_between_two_cpus() {
        let mut r = Rig::new();
        r.wr(0, BANKED + IPI_SET, 1 << 1);
        assert_eq!((r.irq(0), r.irq(1)), (false, true));
        assert_eq!(r.event(0), 0);
        assert_eq!(r.event(1), 0x4_0001);
        assert!(!r.irq(1));
        // Sent again before the first is cleared: it is one pending bit.
        r.wr(1, BANKED + IPI_CLEAR, IPI_OTHER);
        r.wr(0, BANKED + IPI_SET, 1 << 1);
        assert!(!r.irq(1));
        r.wr(1, BANKED + IPI_MASK_CLEAR, IPI_OTHER);
        assert_eq!(r.event(1), 0x4_0001);
        r.wr(1, BANKED + IPI_CLEAR, IPI_OTHER);
        r.wr(1, BANKED + IPI_MASK_CLEAR, IPI_OTHER);
        assert_eq!(r.event(1), 0);
        // The reply goes the other way through the explicit window of CPU 1.
        r.wr(0, WINDOWS + WINDOW_SIZE + IPI_SET, 1);
        assert_eq!((r.irq(0), r.irq(1)), (true, false));
    }
    #[test]
    fn self_ipi_uses_bit_31_only() {
        let mut r = Rig::new();
        r.wr(1, BANKED + IPI_SET, 1 << 1);
        assert!(!r.irq(1));
        r.wr(1, BANKED + IPI_SET, IPI_SELF);
        assert_eq!((r.irq(0), r.irq(1)), (false, true));
        assert_eq!(r.event(1), 0x4_0002);
        r.wr(1, BANKED + IPI_CLEAR, IPI_SELF);
        r.wr(1, BANKED + IPI_MASK_CLEAR, IPI_SELF);
        assert!(!r.irq(1));
    }
    #[test]
    fn whoami_is_banked() {
        let mut r = Rig::new();
        assert_eq!((r.rd(0, BANKED), r.rd(1, BANKED)), (0, 1));
    }
    #[test]
    fn software_interrupts_latch_until_cleared() {
        let mut r = Rig::new();
        r.open(2, 1);
        r.lines.raise(2);
        assert_eq!(r.event(0), 0x1_0002);
        r.wr(0, SOFT_CLEAR, 1 << 2);
        r.wr(0, MASK_CLEAR, 1 << 2);
        assert!(!r.irq(0));
        // Doorbell and NMI of the storage processor.
        r.wr(0, SOFT_SET, 1 << 3);
        assert_eq!((r.lines.take_soft(3), r.lines.take_soft(3)), (true, false));
        r.wr(0, 0x511c, 1);
        assert_eq!((r.lines.take_soft_timer(IOP_CPU), r.lines.take_soft_timer(IOP_CPU)), (true, false));
        assert!(!r.irq(IOP_CPU));
        assert!(!r.lines.take_soft(usize::MAX) && !r.lines.take_soft_timer(usize::MAX));
        r.lines.raise(usize::MAX);
    }
    /// iBoot's sequence: park the counter, enable, clear the status, write the delay.
    fn start_timer(r: &mut Rig, cpu: usize, config: u32, delay: u32) {
        for (register, value) in [
            (TIMER_CONFIG, config), (LOCAL_CLEAR, 2), (TIMER_COUNT, u32::MAX), (TIMER_CONFIG, config | 1),
            (TIMER_STATUS, 1), (TIMER_COUNT, delay),
        ] { r.wr(cpu, BANKED + register, value) }
    }
    fn run(r: &mut Rig, ticks: u64) {
        r.now += ticks;
        r.aic.tick(&Ctx { ram: &r.ram, irq: &r.irq, now: r.now });
    }
    #[test]
    fn timer_interrupts_its_own_cpu_and_stays_masked_until_reopened() {
        let mut r = Rig::new();
        start_timer(&mut r, 1, 0xe, 240);
        assert_eq!(r.aic.deadline(), Some(r.now + 240));
        run(&mut r, 239);
        assert_eq!((r.irq(1), r.rd(1, BANKED + TIMER_COUNT)), (false, 1));
        run(&mut r, 1);
        assert_eq!((r.irq(0), r.irq(1), r.lines.fiq(1)), (false, true, false));
        assert_eq!((r.event(1), r.event(1)), (0x7_0001, 0));
        r.wr(1, BANKED + LOCAL_CLEAR, 2);
        assert!(r.irq(1));
        r.wr(1, BANKED + TIMER_STATUS, 1);
        assert!(!r.irq(1));
    }
    #[test]
    fn timer_can_drive_fiq_and_a_zero_delay_fires_at_once() {
        let mut r = Rig::new();
        start_timer(&mut r, 0, 0xc, 0);
        assert_eq!((r.irq(0), r.lines.fiq(0), r.lines.fiq(1)), (false, true, false));
        r.wr(0, BANKED + TIMER_CONFIG, 0xc);
        r.wr(0, BANKED + TIMER_STATUS, 1);
        assert_eq!((r.lines.fiq(0), r.aic.deadline()), (false, None));
    }
    #[test]
    fn disabling_the_controller_holds_interrupts_back() {
        let mut r = Rig::new();
        r.open(7, 1);
        r.irq.set(7, true);
        r.wr(1, BANKED + IPI_SET, 1);
        let config = r.rd(0, CONFIG);
        r.wr(0, CONFIG, config & !1);
        assert_eq!((r.irq(0), r.event(0)), (false, 0));
        r.wr(0, CONFIG, config);
        assert_eq!((r.event(0), r.event(0)), (0x4_0001, 0x1_0007));
    }
    #[test]
    fn kernel_quiesce_and_resume_restore_the_masks() {
        let mut r = Rig::new();
        r.open(40, 1);
        let (irqs, ipis) = (r.rd(0, MASK_CLEAR + 4), r.rd(0, 0x5028));
        r.wr(0, MASK_SET + 4, u32::MAX);
        r.wr(0, 0x5024, 0x8000_0001);
        r.irq.set(40, true);
        assert_eq!(r.event(0), 0);
        r.wr(0, MASK_SET + 4, irqs);
        r.wr(0, MASK_CLEAR + 4, !irqs);
        r.wr(0, 0x5024, ipis);
        r.wr(0, 0x5028, !ipis);
        assert_eq!((r.rd(0, MASK_SET + 4), r.rd(0, 0x5024)), (irqs, ipis));
        assert_eq!(r.event(0), 0x1_0028);
    }
    #[test]
    fn time_base_info_and_unmodelled_registers() {
        let mut r = Rig::new();
        r.now = 0x1_2345_6789;
        assert_eq!((r.rd(0, TIME_LO), r.rd(0, TIME_HI)), (0x2345_6789, 1));
        assert_eq!(r.rd(0, INFO) & 0x3ff, 192);
        r.wr(1, 0x2040, 7);
        assert_eq!(r.rd(1, 0x2040), 7);
        assert_eq!(r.aic.unmodelled().collect::<Vec<_>>(), [(0x50c0, 7)]);
        // Any offset is safe, and a narrow read does not acknowledge.
        r.open(1, 1);
        r.irq.set(1, true);
        let ctx = Ctx { ram: &r.ram, irq: &r.irq, now: r.now };
        r.aic.read(&ctx, 0x5004, Size::Byte);
        assert!(r.lines.irq(0, &r.irq));
        for offset in (0..SIZE).chain([u32::MAX]) {
            r.aic.write(&ctx, offset, Size::Word, u32::MAX);
            r.aic.read(&ctx, offset, Size::Word);
        }
    }
}
