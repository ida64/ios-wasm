//! Everything of the USB complex except the EHCI controller (see `ehci`): the PHY, the wrapper,
//! the Synopsys extension window, the two OHCI controllers and the device controller.
//!
//! The device tree places the controllers relative to `usb-complex`, whose `ranges` property maps
//! child 0 to arm-io + 0x6100000. The extension window (child 0x600000) lies just past the end of
//! that range; it is placed as if the range continued.
use crate::bus::{Ctx, Device, Ram, Size};

pub const PHY_BASE: u32 = 0x3600_0000;
pub const COMPLEX_BASE: u32 = 0x3f10_8000;
pub const DEVICE_BASE: u32 = 0x3610_0000;
pub const EHCI_BASE: u32 = 0x3640_0000;
pub const OHCI_BASE: [u32; 2] = [0x3650_0000, 0x3660_0000];
pub const EHCI_EXT_BASE: u32 = 0x3670_0000;
pub const DEVICE_IRQ: usize = 0xb;
pub const EHCI_IRQ: usize = 0xc;
pub const OHCI_IRQ: [usize; 2] = [0xd, 0xe];

/// The part of a register word that an access of `size` at `offset` returns.
pub(crate) fn extract(word: u32, offset: u32, size: Size) -> u32 {
    let word = word >> (8 * (offset % 4));
    match size { Size::Byte => word & 0xff, Size::Half => word & 0xffff, Size::Word => word }
}
/// `old` with the bytes written by an access of `size` at `offset` replaced.
pub(crate) fn merge(old: u32, offset: u32, size: Size, value: u32) -> u32 {
    let mask = match size { Size::Byte => 0xff, Size::Half => 0xffff, Size::Word => return value };
    let shift = 8 * (offset % 4);
    old & !(mask << shift) | (value & mask) << shift
}

/// Read-write storage for registers, with a note of every offset that has no modelled behaviour.
pub(crate) struct Regs { words: Box<[u32]>, noted: Box<[bool]> }
impl Regs {
    pub(crate) fn new(bytes: usize) -> Self {
        Self { words: vec![0; bytes / 4].into(), noted: vec![false; bytes / 4].into() }
    }
    pub(crate) fn get(&self, offset: u32) -> u32 { self.words.get(offset as usize / 4).copied().unwrap_or(0) }
    pub(crate) fn set(&mut self, offset: u32, value: u32) {
        if let Some(w) = self.words.get_mut(offset as usize / 4) { *w = value }
    }
    pub(crate) fn note(&mut self, offset: u32) {
        if let Some(n) = self.noted.get_mut(offset as usize / 4) { *n = true }
    }
    pub(crate) fn noted(&self) -> Vec<u32> {
        (0u32..).zip(&self.noted).filter(|(_, n)| **n).map(|(i, _)| i * 4).collect()
    }
}

/// A block that only holds configuration: writes read back and nothing else happens.
pub struct UsbRegs { regs: Regs, known: &'static [u32] }
impl UsbRegs {
    /// PHY power, clock, reset and tuning registers. The driver never waits for any of them.
    pub fn phy() -> Self {
        let mut phy = Self {
            regs: Regs::new(0x1000),
            known: &[0x00, 0x04, 0x08, 0x1c, 0x40, 0x44, 0x48, 0x5c, 0x60, 0x64],
        };
        // Powered down with all resets asserted, the state the driver itself leaves it in.
        phy.regs.set(0x00, 0x19);
        phy.regs.set(0x08, 0x3f);
        phy
    }
    /// USB_CTL: port multiplexer (bit 0) and automatic clock gating.
    pub fn complex() -> Self { Self { regs: Regs::new(0x1000), known: &[0] } }
    /// Second window of the EHCI node. The 14G61 driver does not use it.
    pub fn ehci_ext() -> Self { Self { regs: Regs::new(0x1_0000), known: &[] } }
    /// Offsets the guest used whose meaning is not known.
    pub fn unmodelled(&self) -> Vec<u32> { self.regs.noted() }
    fn touch(&mut self, offset: u32) {
        if !self.known.contains(&(offset & !3)) { self.regs.note(offset) }
    }
}
impl Device for UsbRegs {
    fn read(&mut self, _: &Ctx, offset: u32, size: Size) -> u32 {
        self.touch(offset);
        extract(self.regs.get(offset), offset, size)
    }
    fn write(&mut self, _: &Ctx, offset: u32, size: Size, value: u32) {
        self.touch(offset);
        self.regs.set(offset, merge(self.regs.get(offset), offset, size, value));
    }
}

/// Guest ticks (24 MHz) in one 1 ms frame.
const FRAME: u64 = 24_000;
const OHCI_SF: u32 = 1 << 2;
const OHCI_UE: u32 = 1 << 4;
const OHCI_FNO: u32 = 1 << 5;
const OHCI_MIE: u32 = 1 << 31;
const OHCI_OPERATIONAL: u32 = 2 << 6;

/// An OHCI 1.0a controller with one root port and nothing plugged in. It resets, keeps frame time
/// and reports an empty port; transfer descriptors are not executed.
pub struct Ohci {
    irq: usize,
    regs: Regs,
    status: u32,
    enable: u32,
    /// Guest time of frame 0 while operational, and the next frame whose start is to be signalled.
    epoch: u64,
    next_frame: u64,
}
impl Ohci {
    pub fn new(irq: usize) -> Self {
        let mut hc = Self { irq, regs: Regs::new(0x1_0000), status: 0, enable: 0, epoch: 0, next_frame: 0 };
        hc.reset(0);
        // Root hub: one port with its own power switch, 2 ms power-good time.
        hc.regs.set(0x48, 0x0100_0101);
        hc
    }
    pub fn unmodelled(&self) -> Vec<u32> { self.regs.noted() }
    fn reset(&mut self, state: u32) {
        for offset in (0x04..0x48).step_by(4) { self.regs.set(offset, 0) }
        self.regs.set(0x04, state);
        self.regs.set(0x34, 0x2edf);
        self.regs.set(0x44, 0x628);
        self.status = 0;
        self.enable = 0;
    }
    fn operational(&self) -> bool { self.regs.get(4) & 0xc0 == OHCI_OPERATIONAL }
    fn reg(&self, now: u64, offset: u32) -> u32 {
        let elapsed = if self.operational() { now.saturating_sub(self.epoch) } else { 0 };
        match offset {
            0x00 => 0x10,
            0x0c => self.status,
            0x10 | 0x14 => self.enable,
            0x38 => {
                let interval = self.regs.get(0x34);
                interval & 1 << 31 | (interval & 0x3fff).saturating_sub((elapsed % FRAME / 2) as u32)
            }
            0x3c => (elapsed / FRAME) as u32 & 0xffff,
            _ => self.regs.get(offset),
        }
    }
    fn update_irq(&self, ctx: &Ctx) {
        ctx.irq.set(self.irq, self.enable & OHCI_MIE != 0 && self.status & self.enable & 0x7f != 0);
    }
}
impl Device for Ohci {
    fn read(&mut self, ctx: &Ctx, offset: u32, size: Size) -> u32 {
        if offset >= 0x58 { self.regs.note(offset) }
        extract(self.reg(ctx.now, offset & !3), offset, size)
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        let reg = offset & !3;
        // A narrow write must not repeat the set and clear bits of its neighbours.
        let old = if matches!(reg, 0x08..=0x14 | 0x50..=0x57) { 0 } else { self.regs.get(reg) };
        let v = merge(old, offset, size, value);
        match reg {
            0x00 | 0x38 | 0x3c => {}
            0x04 => {
                let was = self.operational();
                self.regs.set(4, v & 0x7ff);
                if self.operational() && !was {
                    self.epoch = ctx.now;
                    self.next_frame = 1;
                }
            }
            // Reset completes at once and leaves the controller suspended. The list-filled bits
            // have nothing to start.
            0x08 => if v & 1 != 0 { self.reset(3 << 6) },
            0x0c => self.status &= !v,
            0x10 => self.enable |= v & (OHCI_MIE | 0x4000_007f),
            0x14 => self.enable &= !v,
            0x18 => self.regs.set(0x18, v & !0xff),
            // The port count is fixed.
            0x48 => self.regs.set(0x48, v & 0xff00_1f00 | 1),
            0x50 => {
                let mut port = self.regs.get(0x54);
                if v & 1 != 0 { port &= !(1 << 8) }
                if v & 1 << 16 != 0 { port |= 1 << 8 }
                self.regs.set(0x54, port);
                let mut wake = self.regs.get(0x50) & 1 << 15;
                if v & 1 << 15 != 0 { wake = 1 << 15 }
                if v & 1 << 31 != 0 { wake = 0 }
                self.regs.set(0x50, wake);
            }
            0x54 => {
                let mut port = self.regs.get(0x54) & !(v & 0x1f_0000);
                // Enable, suspend and reset requests on an empty port only flag a connect change.
                if v & 0x16 != 0 { port |= 1 << 16 }
                if v & 1 << 8 != 0 { port |= 1 << 8 }
                if v & 1 << 9 != 0 { port &= !(1 << 8) }
                self.regs.set(0x54, port);
            }
            0x1c..=0x4c => self.regs.set(reg, v),
            _ => {
                self.regs.note(reg);
                self.regs.set(reg, v);
            }
        }
        self.update_irq(ctx);
    }
    fn deadline(&self) -> Option<u64> {
        self.operational().then(|| self.epoch + self.next_frame * FRAME)
    }
    fn tick(&mut self, ctx: &Ctx) {
        if !self.operational() { return }
        let frame = ctx.now.saturating_sub(self.epoch) / FRAME;
        if frame < self.next_frame { return }
        // FNO reports a change of bit 15 of the frame number.
        if frame >> 15 != (self.next_frame - 1) >> 15 { self.status |= OHCI_FNO }
        self.next_frame = frame + 1;
        self.status |= OHCI_SF;
        let hcca = self.regs.get(0x18);
        if hcca != 0 && !write_frame_number(ctx.ram, hcca, frame as u16) { self.status |= OHCI_UE }
        self.update_irq(ctx);
    }
}
/// HccaFrameNumber, followed by the pad that the controller clears.
fn write_frame_number(ram: &Ram, hcca: u32, frame: u16) -> bool {
    hcca.checked_add(0x80).is_some_and(|pa| ram.write_u32(pa, frame.into()))
}

const EP_IN: u32 = 0x900;
const EP_OUT: u32 = 0xb00;
const EPINT_DISABLED: u32 = 1 << 1;
const EPINT_IN_NAK: u32 = 1 << 6;
const EPCTL_DATA1: u32 = 1 << 16;
const EPCTL_NAKSTS: u32 = 1 << 17;
const EPCTL_ENABLE: u32 = 1 << 31;

/// The Synopsys DWC2 device controller with no cable plugged in. Core reset, FIFO flushes, global
/// and endpoint NAKs and endpoint disables complete at once; there is never a bus reset, so
/// enabled endpoints stay pending for ever.
pub struct UsbDevCtrl { regs: Regs }
impl Default for UsbDevCtrl { fn default() -> Self { Self::new() } }
impl UsbDevCtrl {
    pub fn new() -> Self {
        let mut c = Self { regs: Regs::new(0x1000) };
        c.reset();
        c
    }
    pub fn unmodelled(&self) -> Vec<u32> { self.regs.noted() }
    fn reset(&mut self) {
        self.regs.words.fill(0);
        // B-device side of the connector, no session.
        self.regs.set(0x000, 1 << 16);
        self.regs.set(0x00c, 0x1400);
        self.regs.set(0x024, 0x800);
        self.regs.set(0x028, 0x800);
        // Core release. The driver only tests whether it is 3.00a; the real value is not known.
        self.regs.set(0x040, 0x4f54_280a);
        // Endpoint 0 is always active.
        self.regs.set(EP_IN, 1 << 15);
        self.regs.set(EP_OUT, 1 << 15);
    }
    fn endpoint_interrupts(&self) -> u32 {
        (0..16).fold(0, |all, n| {
            let pending = |base, mask| (self.regs.get(base + n * 0x20 + 8) & self.regs.get(mask) != 0) as u32;
            all | pending(EP_IN, 0x810) << n | pending(EP_OUT, 0x814) << (n + 16)
        })
    }
    fn interrupts(&self) -> u32 {
        let dctl = self.regs.get(0x804);
        let daint = self.endpoint_interrupts() & self.regs.get(0x81c);
        (dctl >> 2 & 1) << 6 | (dctl >> 3 & 1) << 7 | ((daint & 0xffff != 0) as u32) << 18 | ((daint >> 16 != 0) as u32) << 19
    }
    fn reg(&self, offset: u32) -> u32 {
        match offset {
            // AHB master idle.
            0x010 => self.regs.get(offset) | 1 << 31,
            0x014 => self.interrupts(),
            0x818 => self.endpoint_interrupts(),
            // Free space of the endpoint's transmit FIFO, which nothing ever fills.
            0x900..=0xaff if offset & 0x1f == 0x18 => {
                let fifo = self.regs.get(offset - 0x18) >> 22 & 15;
                let size = if fifo == 0 { 0x28 } else { 0x104 + (fifo - 1) * 4 };
                self.regs.get(size) >> 16
            }
            _ => self.regs.get(offset),
        }
    }
    fn endpoint_control(&mut self, offset: u32, v: u32) {
        let old = self.regs.get(offset);
        let is_in = offset < EP_OUT;
        let mut ctl = v & 0x03fc_ffff | old & (EPCTL_DATA1 | EPCTL_NAKSTS | EPCTL_ENABLE);
        if offset == EP_IN || offset == EP_OUT { ctl |= 1 << 15 }
        if v & 1 << 28 != 0 { ctl &= !EPCTL_DATA1 }
        if v & 1 << 29 != 0 { ctl |= EPCTL_DATA1 }
        let mut event = 0;
        if v & 1 << 26 != 0 { ctl &= !EPCTL_NAKSTS }
        if v & 1 << 27 != 0 {
            ctl |= EPCTL_NAKSTS;
            if is_in { event |= EPINT_IN_NAK }
        }
        if v & 1 << 30 != 0 {
            if old & EPCTL_ENABLE != 0 { event |= EPINT_DISABLED }
            ctl &= !EPCTL_ENABLE;
        } else {
            ctl |= v & EPCTL_ENABLE;
        }
        self.regs.set(offset, ctl);
        self.regs.set(offset + 8, self.regs.get(offset + 8) | event);
    }
}
impl Device for UsbDevCtrl {
    fn read(&mut self, _: &Ctx, offset: u32, size: Size) -> u32 {
        let reg = offset & !3;
        // From 0x1000 on are the endpoint FIFO windows, always empty.
        if reg >= 0x1000 { return 0 }
        if !known(reg) { self.regs.note(reg) }
        extract(self.reg(reg), offset, size)
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        let reg = offset & !3;
        if reg >= 0x1000 { return }
        let endpoint = (EP_IN..0xd00).contains(&reg);
        let write_clear = reg == 0x014 || endpoint && reg & 0x1f == 8;
        let v = merge(if write_clear { 0 } else { self.regs.get(reg) }, offset, size, value);
        match reg {
            0x010 => {
                if v & 1 != 0 { self.reset() }
                self.regs.set(reg, v & 0x7c0);
            }
            // Read-only or computed; the core interrupts that can occur here follow other bits.
            0x014 | 0x040..=0x050 | 0x808 | 0x818 => {}
            0x804 => {
                let mut dctl = v & 0x873 | self.regs.get(reg) & 0xc;
                if v & 1 << 7 != 0 { dctl |= 1 << 2 }
                if v & 1 << 8 != 0 { dctl &= !(1 << 2) }
                if v & 1 << 9 != 0 { dctl |= 1 << 3 }
                if v & 1 << 10 != 0 { dctl &= !(1 << 3) }
                self.regs.set(reg, dctl);
            }
            _ if endpoint && reg & 0x1f == 0 => self.endpoint_control(reg, v),
            _ if write_clear => self.regs.set(reg, self.regs.get(reg) & !v),
            _ => {
                if !known(reg) { self.regs.note(reg) }
                self.regs.set(reg, v);
            }
        }
        let pending = self.interrupts() & self.regs.get(0x018);
        ctx.irq.set(DEVICE_IRQ, self.regs.get(0x008) & 1 != 0 && pending != 0);
    }
}
/// Registers whose behaviour without a host is fully described above.
fn known(reg: u32) -> bool {
    matches!(reg, 0x000..=0x028 | 0x040 | 0x104..=0x13c | 0x440 | 0x800..=0x81c | 0x900..=0xcff | 0xe00)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{DRAM_BASE, IrqLines};

    struct Bench { ram: Ram, irq: IrqLines, now: u64 }
    impl Bench {
        fn new() -> Self { Self { ram: Ram::new(0x1000), irq: IrqLines::default(), now: 1_000 } }
        fn ctx(&self) -> Ctx<'_> { Ctx { ram: &self.ram, irq: &self.irq, now: self.now } }
        fn w(&self, d: &mut dyn Device, offset: u32, v: u32) { d.write(&self.ctx(), offset, Size::Word, v) }
        fn r(&self, d: &mut dyn Device, offset: u32) -> u32 { d.read(&self.ctx(), offset, Size::Word) }
        fn line(&self, irq: usize) -> bool { self.irq.word(irq / 32) >> (irq % 32) & 1 != 0 }
    }

    #[test]
    fn config_blocks_read_back_and_list_unknown_offsets() {
        let b = Bench::new();
        let mut phy = UsbRegs::phy();
        b.w(&mut phy, 0x44, 0x6df3);
        phy.write(&b.ctx(), 0x45, Size::Byte, 0x2f);
        assert_eq!(b.r(&mut phy, 0x44), 0x2ff3);
        assert_eq!(phy.read(&b.ctx(), 0x44, Size::Half), 0x2ff3);
        assert!(phy.unmodelled().is_empty());
        b.r(&mut phy, 0x70);
        b.r(&mut phy, 0x70);
        assert_eq!(phy.unmodelled(), [0x70]);
    }

    #[test]
    fn ohci_comes_up_with_an_empty_port_and_counts_frames() {
        let mut b = Bench::new();
        let mut hc = Ohci::new(OHCI_IRQ[0]);
        b.w(&mut hc, 0x08, 1);
        assert_eq!(b.r(&mut hc, 0x08) & 1, 0);
        assert_eq!(b.r(&mut hc, 0x04), 0xc0);
        assert_eq!(b.r(&mut hc, 0x48) & 0xff, 1);
        assert_eq!(hc.deadline(), None);
        b.w(&mut hc, 0x18, DRAM_BASE + 0x100);
        b.w(&mut hc, 0x10, OHCI_MIE | OHCI_SF);
        b.w(&mut hc, 0x04, 0x80);
        b.w(&mut hc, 0x50, 1 << 16);
        assert_eq!(b.r(&mut hc, 0x54), 1 << 8);
        b.now = hc.deadline().unwrap();
        hc.tick(&b.ctx());
        assert!(b.line(0xd));
        assert_eq!(b.r(&mut hc, 0x3c), 1);
        assert_eq!(b.ram.read_u32(DRAM_BASE + 0x180), Some(1));
        b.w(&mut hc, 0x0c, OHCI_SF);
        assert!(!b.line(0xd));
        // A communication area outside DRAM is reported, not followed.
        b.w(&mut hc, 0x18, 0xffff_ff00);
        b.now = hc.deadline().unwrap();
        hc.tick(&b.ctx());
        assert_ne!(b.r(&mut hc, 0x0c) & OHCI_UE, 0);
    }

    #[test]
    fn device_core_finishes_every_wait_of_its_driver() {
        let b = Bench::new();
        let mut c = UsbDevCtrl::new();
        b.w(&mut c, 0x010, 1);
        assert_eq!(b.r(&mut c, 0x010), 1 << 31);
        b.w(&mut c, 0x010, 0x420);
        assert_eq!(b.r(&mut c, 0x010) & 0x20, 0);
        // No data line is pulled up: no cable, no charger.
        assert_eq!(b.r(&mut c, 0x440) & 0xc00, 0);
        b.w(&mut c, 0x804, 1 << 7 | 1 << 9);
        assert_eq!(b.r(&mut c, 0x014) & 0xc0, 0xc0);
        b.w(&mut c, 0x804, 1 << 8 | 1 << 10);
        assert_eq!(b.r(&mut c, 0x014) & 0xc0, 0);
        // Stop an IN endpoint that has a transfer pending.
        b.w(&mut c, 0x940, 1 << 31 | 1 << 26 | 512);
        assert_ne!(b.r(&mut c, 0x940) & 1 << 31, 0);
        let control = b.r(&mut c, 0x940);
        b.w(&mut c, 0x940, control | 0x4800_0000);
        assert_eq!(b.r(&mut c, 0x940) & (3 << 30), 0);
        assert_ne!(b.r(&mut c, 0x948) & EPINT_DISABLED, 0);
        b.w(&mut c, 0x948, !0);
        assert_eq!(b.r(&mut c, 0x948), 0);
        assert!(c.unmodelled().is_empty());
    }

    #[test]
    fn device_interrupt_line_follows_masks() {
        let b = Bench::new();
        let mut c = UsbDevCtrl::new();
        b.w(&mut c, 0x018, 1 << 18);
        b.w(&mut c, 0x810, EPINT_DISABLED);
        b.w(&mut c, 0x81c, 1 << 1);
        b.w(&mut c, 0x920, 1 << 31);
        b.w(&mut c, 0x920, 1 << 30);
        assert!(!b.line(0xb));
        b.w(&mut c, 0x008, 1);
        assert!(b.line(0xb));
        b.w(&mut c, 0x928, EPINT_DISABLED);
        assert!(!b.line(0xb));
    }
}
