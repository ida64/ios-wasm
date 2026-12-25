//! Contracts shared by the CPUs, the JIT and every device model.
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::{Relaxed, SeqCst}};

pub const DRAM_BASE: u32 = 0x8000_0000;
pub const DRAM_SIZE: u32 = 0x4000_0000;
pub const IRQ_COUNT: usize = 192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Size { Byte = 1, Half = 2, Word = 4 }

/// Guest DRAM, shared by all threads. Accesses are relaxed atomics; guest barriers map to fences.
pub struct Ram {
    base: *mut u8,
    size: u32,
    /// One bit per 4 KiB page that `write` or `write_u32` changed. CPUs store in other ways.
    written: Box<[AtomicU32]>,
}

// SAFETY: the allocation lives as long as `Ram` and is only accessed through atomics.
unsafe impl Send for Ram {}
unsafe impl Sync for Ram {}

impl Ram {
    /// `size` must be a non-zero multiple of 4.
    pub fn new(size: u32) -> Self {
        assert!(size != 0 && size % 4 == 0);
        let layout = Self::layout(size);
        // SAFETY: the layout is non-zero sized.
        let base = unsafe { alloc_zeroed(layout) };
        if base.is_null() { handle_alloc_error(layout) }
        Self { base, size, written: (0..size.div_ceil(0x2_0000)).map(|_| AtomicU32::new(0)).collect() }
    }
    fn layout(size: u32) -> Layout { Layout::from_size_align(size as usize, 0x1_0000).unwrap() }
    pub fn size(&self) -> u32 { self.size }
    /// Host address of DRAM offset 0, for JIT-generated loads and stores.
    pub fn base(&self) -> *mut u8 { self.base }

    /// Translates a physical range to a DRAM offset; `None` if any byte is outside DRAM.
    pub fn offset(&self, pa: u32, len: u32) -> Option<u32> {
        let off = pa.checked_sub(DRAM_BASE)?;
        (off.checked_add(len)? <= self.size).then_some(off)
    }
    fn byte(&self, off: u32) -> &AtomicU8 {
        debug_assert!(off < self.size);
        // SAFETY: callers obtain `off` from `offset`, which bounds it.
        unsafe { AtomicU8::from_ptr(self.base.add(off as usize)) }
    }
    fn word(&self, off: u32) -> &AtomicU32 {
        debug_assert!(off % 4 == 0 && off < self.size);
        // SAFETY: bounded as in `byte`, and `off` is word aligned.
        unsafe { AtomicU32::from_ptr(self.base.add(off as usize).cast()) }
    }
    fn note_written(&self, off: u32, len: u32) {
        let Some(last) = len.checked_sub(1).map(|n| off + n) else { return };
        for page in off >> 12..=last >> 12 {
            let (word, bit) = (&self.written[page as usize / 32], 1 << (page % 32));
            // The bytes are stored first, so whoever sees the bit sees them.
            if word.load(Relaxed) & bit == 0 { word.fetch_or(bit, SeqCst); }
        }
    }
    /// Pages `32 * index..` that devices or the host changed since the last call.
    pub fn take_written(&self, index: usize) -> u32 {
        let word = &self.written[index];
        if word.load(Relaxed) == 0 { 0 } else { word.swap(0, SeqCst) }
    }
    pub fn read_u32(&self, pa: u32) -> Option<u32> {
        let off = self.offset(pa, 4)?;
        if off % 4 == 0 { return Some(u32::from_le(self.word(off).load(Relaxed))) }
        Some(u32::from_le_bytes(std::array::from_fn(|i| self.byte(off + i as u32).load(Relaxed))))
    }
    #[must_use]
    pub fn write_u32(&self, pa: u32, v: u32) -> bool {
        let Some(off) = self.offset(pa, 4) else { return false };
        if off % 4 == 0 { self.word(off).store(v.to_le(), Relaxed) }
        else { for (i, b) in v.to_le_bytes().into_iter().enumerate() { self.byte(off + i as u32).store(b, Relaxed) } }
        self.note_written(off, 4);
        true
    }
    #[must_use]
    pub fn read(&self, pa: u32, out: &mut [u8]) -> bool {
        let Some(off) = u32::try_from(out.len()).ok().and_then(|n| self.offset(pa, n)) else { return false };
        for (i, b) in out.iter_mut().enumerate() { *b = self.byte(off + i as u32).load(Relaxed) }
        true
    }
    #[must_use]
    pub fn write(&self, pa: u32, data: &[u8]) -> bool {
        let Some(off) = u32::try_from(data.len()).ok().and_then(|n| self.offset(pa, n)) else { return false };
        for (i, b) in data.iter().enumerate() { self.byte(off + i as u32).store(*b, Relaxed) }
        self.note_written(off, data.len() as u32);
        true
    }
}
impl Drop for Ram {
    // SAFETY: allocated in `new` with the same layout.
    fn drop(&mut self) { unsafe { dealloc(self.base, Self::layout(self.size)) } }
}

/// Level-triggered interrupt inputs of the AIC.
#[derive(Default)]
pub struct IrqLines([AtomicU32; IRQ_COUNT / 32]);
impl IrqLines {
    pub fn set(&self, irq: usize, level: bool) {
        let bit = 1 << (irq % 32);
        if level { self.0[irq / 32].fetch_or(bit, Relaxed); } else { self.0[irq / 32].fetch_and(!bit, Relaxed); }
    }
    pub fn word(&self, index: usize) -> u32 { self.0[index].load(Relaxed) }
}

/// What a device may touch while handling an access. `now` is guest time in 24 MHz ticks.
pub struct Ctx<'a> { pub ram: &'a Ram, pub irq: &'a IrqLines, pub now: u64 }

/// A memory-mapped device. Offsets are relative to its region and bounded by the bus.
/// Guest-supplied lengths, indexes and addresses must be checked before use; never panic on them.
pub trait Device: Send {
    fn read(&mut self, ctx: &Ctx, offset: u32, size: Size) -> u32;
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32);
    /// Next guest time at which `tick` must run.
    fn deadline(&self) -> Option<u64> { None }
    fn tick(&mut self, _ctx: &Ctx) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ram_rejects_ranges_that_leave_dram() {
        let ram = Ram::new(0x1000);
        assert!(ram.write_u32(DRAM_BASE + 0xffc, 0x1122_3344));
        assert_eq!(ram.read_u32(DRAM_BASE + 0xffc), Some(0x1122_3344));
        assert_eq!(ram.read_u32(DRAM_BASE + 0xffd), None);
        assert_eq!(ram.read_u32(DRAM_BASE - 4), None);
        assert!(!ram.write(u32::MAX, &[0; 8]));
    }
    #[test]
    fn unaligned_words_are_little_endian() {
        let ram = Ram::new(0x1000);
        assert!(ram.write_u32(DRAM_BASE + 1, 0xaabb_ccdd));
        let mut b = [0; 6];
        assert!(ram.read(DRAM_BASE, &mut b));
        assert_eq!(b, [0, 0xdd, 0xcc, 0xbb, 0xaa, 0]);
    }
}
