//! DART ("dart-version 1"): I/O address translation in front of the scalers and JPEG units
//! (`dart-nrt`) and the camera (`dart-rt`).
//!
//! Each of the four streams (SID) sees 256 MiB. Address bits 27:22 select one of 64 first-level
//! entries held inside the unit, bits 21:12 one of 1024 page-table entries in memory. In both kinds
//! of entry bit 0 means valid and bits 31:12 are a physical page.
//!
//! Tables are walked on every translation, so a TLB flush has nothing to do and completes at once.
use crate::bus::{Ctx, Device, IrqLines, Size};
use std::array;
use std::sync::atomic::{AtomicU32, Ordering::{Acquire, Release}};
use std::sync::{Arc, Mutex, MutexGuard};

pub const SIZE: u32 = 0x2000;
/// Scalers and JPEG.
pub const NRT_BASE: u32 = 0x38b0_0000;
pub const NRT_IRQ: usize = 0x74;
/// Camera.
pub const RT_BASE: u32 = 0x3a40_0000;
pub const RT_IRQ: usize = 0x75;

const TLB_OP: u32 = 0x00;
const STE_DATA: u32 = 0x08;
const CONFIG: u32 = 0x0c;
const ERROR_STATUS: u32 = 0x10;
const ERROR_ADDRESS: u32 = 0x14;
/// Bits 31:12 are the page that replaces failed translations of no-fault streams.
const DIAG_CONFIG: u32 = 0x18;

const OP_WRITE: u32 = 1 << 0;
const OP_STE: u32 = 1 << 2;
/// Read-only; every operation has finished by the time the guest can look.
const OP_BUSY: u32 = 1 << 3;

/// Per-stream byte of `CONFIG`.
const STREAM_TRANSLATE: u32 = 0x80;
/// Set by the driver exactly for the streams listed in `no-fault-clients`.
const STREAM_NO_FAULT: u32 = 0x3b;

const ERR_STE_INVALID: u32 = 0x01;
const ERR_PTE_INVALID: u32 = 0x02;
const ERR_AXI_DECODE: u32 = 0x0c;
const ERR_CAUSES: u32 = 0x3f;
const ERR_WRITE: u32 = 1 << 9;
const ERR_PENDING: u32 = 1 << 31;

const STREAMS: usize = 4;
const ENTRIES: usize = 64;
const VALID: u32 = 1;
const PAGE: u32 = !0xfff;

#[derive(Default)]
struct Errors { status: u32, address: u32 }

struct Shared {
    irq: usize,
    config: AtomicU32,
    diag: AtomicU32,
    entries: [AtomicU32; STREAMS * ENTRIES],
    errors: Mutex<Errors>,
}
impl Shared {
    fn errors(&self) -> MutexGuard<'_, Errors> { self.errors.lock().unwrap_or_else(|e| e.into_inner()) }

    /// Only the first error is kept until the guest acknowledges it.
    fn fail(&self, irq: &IrqLines, stream: usize, iova: u32, write: bool, cause: u32) {
        let mut errors = self.errors();
        if errors.status == 0 {
            errors.status = ERR_PENDING | (stream as u32) << 24 | if write { ERR_WRITE } else { 0 } | cause;
            errors.address = iova;
        }
        irq.set(self.irq, true);
    }
    fn acknowledge(&self, irq: &IrqLines, causes: u32) {
        let mut errors = self.errors();
        errors.status &= !(causes & ERR_CAUSES);
        if errors.status & ERR_CAUSES == 0 {
            errors.status = 0;
            irq.set(self.irq, false);
        }
    }
    fn walk(&self, ctx: &Ctx, stream: usize, iova: u32) -> Result<u32, u32> {
        if iova >> 28 != 0 { return Err(ERR_STE_INVALID) }
        let ste = self.entries[stream * ENTRIES + (iova >> 22) as usize].load(Acquire);
        if ste & VALID == 0 { return Err(ERR_STE_INVALID) }
        let pte = ctx.ram.read_u32(ste & PAGE | iova >> 10 & 0xffc).ok_or(ERR_AXI_DECODE)?;
        if pte & VALID == 0 { return Err(ERR_PTE_INVALID) }
        Ok(pte & PAGE | iova & !PAGE)
    }
}

/// One stream of a DART, for the device behind it.
#[derive(Clone)]
pub struct DartPort { shared: Arc<Shared>, stream: usize }
impl DartPort {
    /// Physical address of `iova`, good to the end of its 4 KiB page. It comes from guest tables and
    /// may lie outside DRAM. `None` is a fault, which has been latched and signalled.
    pub fn translate(&self, ctx: &Ctx, iova: u32, write: bool) -> Option<u32> {
        let config = self.shared.config.load(Acquire) >> (8 * self.stream);
        if config & STREAM_TRANSLATE == 0 { return Some(iova) }
        match self.shared.walk(ctx, self.stream, iova) {
            Ok(pa) => Some(pa),
            Err(_) if config & STREAM_NO_FAULT == STREAM_NO_FAULT => {
                Some(self.shared.diag.load(Acquire) & PAGE | iova & !PAGE)
            }
            Err(cause) => {
                self.shared.fail(ctx.irq, self.stream, iova, write, cause);
                None
            }
        }
    }
}

pub struct Dart {
    shared: Arc<Shared>,
    regs: [u32; SIZE as usize / 4],
    noted: [u64; SIZE as usize / 256],
}
impl Dart {
    pub fn new(irq: usize) -> Self {
        let shared = Shared {
            irq,
            config: AtomicU32::new(0),
            diag: AtomicU32::new(0),
            entries: array::from_fn(|_| AtomicU32::new(0)),
            errors: Mutex::default(),
        };
        Self { shared: Arc::new(shared), regs: [0; _], noted: [0; _] }
    }
    /// `stream` is the SID in the `reg` property of the device tree's mapper nodes; 0 to 3.
    pub fn port(&self, stream: u8) -> DartPort {
        assert!(usize::from(stream) < STREAMS);
        DartPort { shared: self.shared.clone(), stream: stream.into() }
    }
    /// Offsets the guest used that are only stored. 0x1000..=0x100c are the performance counters.
    pub fn unmodelled(&self) -> Vec<u32> {
        (0..SIZE / 4).filter(|i| self.noted[*i as usize / 64] >> (i % 64) & 1 != 0).map(|i| i * 4).collect()
    }
    fn reg(&self, offset: u32) -> u32 {
        match offset {
            CONFIG => self.shared.config.load(Acquire),
            DIAG_CONFIG => self.shared.diag.load(Acquire),
            ERROR_STATUS => self.shared.errors().status,
            ERROR_ADDRESS => self.shared.errors().address,
            _ => self.regs[offset as usize / 4],
        }
    }
    fn note(&mut self, offset: u32) {
        if offset > DIAG_CONFIG || offset == 4 {
            let index = offset as usize / 4;
            self.noted[index / 64] |= 1 << (index % 64);
        }
    }
    fn operate(&mut self, op: u32) {
        self.regs[TLB_OP as usize] = op & !OP_BUSY;
        if op & OP_STE == 0 { return }
        let entry = &self.shared.entries[(op >> 8 & 3) as usize * ENTRIES + (op >> 22 & 0x3f) as usize];
        let data = &mut self.regs[STE_DATA as usize / 4];
        if op & OP_WRITE != 0 { entry.store(*data, Release) } else { *data = entry.load(Acquire) }
    }
}
impl Device for Dart {
    fn read(&mut self, _: &Ctx, offset: u32, size: Size) -> u32 {
        if offset >= SIZE { return 0 }
        self.note(offset & !3);
        let value = self.reg(offset & !3) >> (8 * (offset & 3));
        match size { Size::Byte => value & 0xff, Size::Half => value & 0xffff, Size::Word => value }
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        if offset >= SIZE { return }
        let (offset, shift) = (offset & !3, 8 * (offset & 3));
        self.note(offset);
        let mask = match size { Size::Byte => 0xff, Size::Half => 0xffff, Size::Word => u32::MAX } << shift;
        let bits = value << shift & mask;
        let merged = self.reg(offset) & !mask | bits;
        match offset {
            TLB_OP => self.operate(merged),
            CONFIG => self.shared.config.store(merged, Release),
            DIAG_CONFIG => self.shared.diag.store(merged, Release),
            ERROR_STATUS => self.shared.acknowledge(ctx.irq, bits),
            ERROR_ADDRESS => {}
            _ => self.regs[offset as usize / 4] = merged,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{DRAM_BASE, Ram};

    const TABLE: u32 = DRAM_BASE + 0x1000;
    const DATA: u32 = DRAM_BASE + 0x5000;

    struct Rig { ram: Ram, irq: IrqLines, dart: Dart }
    impl Rig {
        fn new() -> Self {
            let mut rig = Self { ram: Ram::new(0x1_0000), irq: IrqLines::default(), dart: Dart::new(NRT_IRQ) };
            // Stream 1 translates, stream 2 passes through, stream 3 is a no-fault client.
            rig.write(CONFIG, 0xbb00_8000);
            rig.write(DIAG_CONFIG, 0x3000_0000);
            rig
        }
        fn write(&mut self, offset: u32, value: u32) {
            self.dart.write(&Ctx { ram: &self.ram, irq: &self.irq, now: 0 }, offset, Size::Word, value);
        }
        fn read(&mut self, offset: u32) -> u32 {
            self.dart.read(&Ctx { ram: &self.ram, irq: &self.irq, now: 0 }, offset, Size::Word)
        }
        fn set_entry(&mut self, stream: u32, index: u32, value: u32) {
            self.write(STE_DATA, value);
            self.write(TLB_OP, stream << 8 | index << 22 | 5);
        }
        fn translate(&self, stream: u8, iova: u32, write: bool) -> Option<u32> {
            self.dart.port(stream).translate(&Ctx { ram: &self.ram, irq: &self.irq, now: 0 }, iova, write)
        }
        fn irq(&self) -> bool { self.irq.word(NRT_IRQ / 32) >> (NRT_IRQ % 32) & 1 != 0 }
    }

    #[test]
    fn translates_through_both_levels() {
        let mut rig = Rig::new();
        rig.set_entry(1, 3, TABLE | 1);
        assert!(rig.ram.write_u32(TABLE + 7 * 4, DATA | 1));
        assert_eq!(rig.translate(1, 3 << 22 | 7 << 12 | 0x123, false), Some(DATA | 0x123));
        assert_eq!(rig.translate(2, 0x8765_4321, true), Some(0x8765_4321), "translation is off");
        assert!(!rig.irq());
        // Remapping takes effect after the flush the driver issues.
        assert!(rig.ram.write_u32(TABLE + 7 * 4, DATA + 0x1000 | 1));
        rig.write(TLB_OP, 0x0fff_ff02);
        assert_eq!(rig.read(TLB_OP) & OP_BUSY, 0);
        assert_eq!(rig.translate(1, 3 << 22 | 7 << 12, true), Some(DATA + 0x1000));
    }

    #[test]
    fn first_level_entries_read_back() {
        let mut rig = Rig::new();
        rig.set_entry(2, 63, 0x8123_4001);
        rig.write(STE_DATA, 0);
        rig.write(TLB_OP, 2 << 8 | 63 << 22 | 4);
        assert_eq!(rig.read(STE_DATA), 0x8123_4001);
        rig.write(TLB_OP, 1 << 8 | 63 << 22 | 4);
        assert_eq!(rig.read(STE_DATA), 0);
    }

    #[test]
    fn faults_latch_once_and_clear() {
        let mut rig = Rig::new();
        assert_eq!(rig.translate(1, 0x0040_1000, true), None);
        assert!(rig.irq());
        assert_eq!(rig.read(ERROR_STATUS), 0x8100_0201);
        assert_eq!(rig.read(ERROR_ADDRESS), 0x0040_1000);
        rig.set_entry(1, 0, TABLE | 1);
        assert_eq!(rig.translate(1, 0x2000, false), None);
        assert_eq!(rig.read(ERROR_ADDRESS), 0x0040_1000, "the first error stays");
        rig.write(ERROR_STATUS, 0x3f);
        assert!(!rig.irq());
        assert_eq!(rig.read(ERROR_STATUS), 0);
        assert_eq!(rig.translate(1, 0x2000, false), None);
        assert_eq!(rig.read(ERROR_STATUS), 0x8100_0002);
        rig.write(ERROR_STATUS, 0x3f);
        rig.set_entry(1, 0, 0x1000_0001);
        assert_eq!(rig.translate(1, 0x2000, false), None);
        assert_eq!(rig.read(ERROR_STATUS), 0x8100_000c, "page table outside memory");
    }

    #[test]
    fn no_fault_streams_use_the_replacement_page() {
        let rig = Rig::new();
        assert_eq!(rig.translate(3, 0xffff_f456, true), Some(0x3000_0456));
        assert!(!rig.irq());
    }
}
