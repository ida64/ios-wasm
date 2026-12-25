//! JPEG blocks at 0x38200000 (IRQ 0x76) and 0x38500000 (IRQ 0x7e), without a codec.
//!
//! Every job ends at once with the hardware's own error status, so the driver returns an error and
//! its clients decode or encode in software. Register facts from the driver's "o" (o5d03) HAL:
//! 0x00 mode: bit 3 set for decode, clear for encode
//! 0x04 read after the status, which releases the interrupt
//! 0x0c scratch, written and read back by the reset sequence
//! 0x20 status: bit 3 header parsed, bit 4 corrupt stream, bit 6 finished
//! 0x70 start (decode parses the header first), 0x74 start the decode body
//! 0x78 soft reset, reads 0 when done
//! 0x80 cycle counter, bit 31 timed out; 0x8c version; 0x9c bit 0 output buffer overflow
use crate::bus::{Ctx, Device, Size};

/// The newest version the HAL knows; `5d` also appears in the device tree's `hw-type` (o5d03).
pub const VERSION: u32 = 0x0002_005d;

const MODE: usize = 0x00;
const RELEASE: usize = 0x04;
const STATUS: usize = 0x20;
const START: usize = 0x70;
const START_BODY: usize = 0x74;
const RESET: usize = 0x78;
const ELAPSED: usize = 0x80;
const VERSION_REG: usize = 0x8c;
const OVERFLOW: usize = 0x9c;

const MODE_DECODE: u32 = 1 << 3;
const STATUS_CORRUPT: u32 = 1 << 4;

const WORDS: usize = 0x1000 / 4;

pub struct Jpeg { regs: [u32; WORDS], irq: usize, status: u32, rejected: u32, unmodelled: [u32; WORDS / 32] }

impl Jpeg {
    pub fn new(irq: usize) -> Self { Self { regs: [0; WORDS], irq, status: 0, rejected: 0, unmodelled: [0; WORDS / 32] } }
    /// Jobs refused so far, for diagnostics.
    pub fn rejected(&self) -> u32 { self.rejected }
    /// Offsets the guest touched that are only stored, for diagnostics.
    pub fn unmodelled(&self) -> impl Iterator<Item = u32> + '_ {
        (0..WORDS).filter(|&i| self.unmodelled[i / 32] >> (i % 32) & 1 != 0).map(|i| i as u32 * 4)
    }
    fn note(&mut self, offset: usize) {
        if !matches!(offset, MODE | RELEASE | 0x0c | STATUS | START | START_BODY | RESET | ELAPSED | VERSION_REG | OVERFLOW) {
            self.unmodelled[offset / 128] |= 1 << (offset / 4 % 32);
        }
    }

    /// Decode: "corrupt stream", which the driver returns as `kIOReturnBadMedia`. Encode has no
    /// such bit; a missing "finished" bit makes the driver return `kIOReturnTimeout`.
    fn reject(&mut self, ctx: &Ctx) {
        self.status = if self.regs[MODE / 4] & MODE_DECODE != 0 { STATUS_CORRUPT } else { 0 };
        self.rejected = self.rejected.saturating_add(1);
        ctx.irq.set(self.irq, true);
    }
    fn release(&mut self, ctx: &Ctx) {
        self.status = 0;
        ctx.irq.set(self.irq, false);
    }
}

impl Device for Jpeg {
    fn read(&mut self, ctx: &Ctx, offset: u32, size: Size) -> u32 {
        let word = offset as usize & 0xffc;
        self.note(word);
        let value = match word {
            RELEASE => { self.release(ctx); self.regs[word / 4] }
            STATUS => self.status,
            START | START_BODY | RESET | ELAPSED | OVERFLOW => 0,
            VERSION_REG => VERSION,
            _ => self.regs[word / 4],
        };
        let value = value >> (offset % 4 * 8);
        match size { Size::Byte => value & 0xff, Size::Half => value & 0xffff, Size::Word => value }
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        let word = offset as usize & 0xffc;
        self.note(word);
        let shift = offset % 4 * 8;
        let mask = match size { Size::Byte => 0xff, Size::Half => 0xffff, Size::Word => u32::MAX } << shift;
        let written = value << shift & mask;
        match word {
            START | START_BODY => if written & 1 != 0 { self.reject(ctx) },
            RESET => if written & 1 != 0 { self.regs = [0; WORDS]; self.release(ctx) },
            _ => self.regs[word / 4] = self.regs[word / 4] & !mask | written,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{IrqLines, Ram};

    struct Rig { ram: Ram, irq: IrqLines, jpeg: Jpeg }
    impl Rig {
        fn new() -> Self { Self { ram: Ram::new(4), irq: IrqLines::default(), jpeg: Jpeg::new(0x76) } }
        fn read(&mut self, at: usize) -> u32 { self.jpeg.read(&Ctx { ram: &self.ram, irq: &self.irq, now: 0 }, at as u32, Size::Word) }
        fn write(&mut self, at: usize, v: u32) { self.jpeg.write(&Ctx { ram: &self.ram, irq: &self.irq, now: 0 }, at as u32, Size::Word, v) }
        fn line(&self) -> bool { self.irq.word(0x76 / 32) >> (0x76 % 32) & 1 != 0 }
        /// The driver's reset routine; false is its "SW Reset failed".
        fn reset(&mut self) -> bool {
            let v = self.read(RESET);
            self.write(RESET, v | 1);
            if self.read(RESET) != 0 { return false }
            self.write(0x0c, 1);
            if self.read(0x0c) != 1 { return false }
            self.write(0x0c, 0);
            self.write(MODE, MODE_DECODE);
            true
        }
        /// The register accesses of the driver's interrupt filter: (timed out, status, overflow).
        fn filter(&mut self) -> (bool, u32, bool) {
            let timed_out = self.read(ELAPSED) >> 31 != 0;
            let status = self.read(STATUS);
            self.read(RELEASE);
            let overflow = self.read(MODE) & MODE_DECODE == 0 && self.read(OVERFLOW) & 1 != 0;
            (timed_out, status, overflow)
        }
    }

    #[test]
    fn reset_and_probe_succeed() {
        let mut rig = Rig::new();
        assert!(rig.reset());
        assert_eq!(rig.read(VERSION_REG), 0x2005d);
        rig.write(VERSION_REG, 0);
        assert_eq!(rig.read(VERSION_REG), 0x2005d);
        assert!(!rig.line());
    }

    #[test]
    fn decode_reports_a_corrupt_header_not_a_timeout() {
        let mut rig = Rig::new();
        assert!(rig.reset());
        rig.write(START, 1);
        assert!(rig.line());
        let (timed_out, status, _) = rig.filter();
        assert!(!timed_out);
        assert_eq!(status & (1 << 3 | 1 << 4 | 1 << 6), STATUS_CORRUPT);
        assert!(!rig.line());
        // The driver resets after every job, and the next one behaves the same.
        assert!(rig.reset());
        rig.write(START, 1);
        assert!(rig.line());
        assert_eq!(rig.jpeg.rejected(), 2);
    }

    #[test]
    fn encode_ends_without_the_finished_bit_or_an_overflow() {
        let mut rig = Rig::new();
        assert!(rig.reset());
        rig.write(MODE, 2);
        rig.write(START, 1);
        assert!(rig.line());
        assert_eq!(rig.filter(), (false, 0, false));
        assert!(!rig.line());
    }

    #[test]
    fn reset_drops_a_pending_interrupt() {
        let mut rig = Rig::new();
        rig.write(MODE, MODE_DECODE);
        rig.write(START, 1);
        assert!(rig.line());
        assert!(rig.reset());
        assert!(!rig.line());
        assert_eq!(rig.read(STATUS), 0);
    }

    #[test]
    fn tables_read_back() {
        let mut rig = Rig::new();
        rig.write(0x400, 0xdead_beef);
        assert_eq!(rig.read(0x400), 0xdead_beef);
        assert_eq!(rig.jpeg.read(&Ctx { ram: &rig.ram, irq: &rig.irq, now: 0 }, 0x401, Size::Byte), 0xbe);
        assert_eq!(rig.jpeg.unmodelled().collect::<Vec<_>>(), [0x400]);
    }
}
