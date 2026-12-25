//! Where things are in physical memory, for both sides of a comparison.
use crate::case::Case;
use n42_core::bus::Ram;

/// Same physical address as the iPhone's DRAM, so both sides see identical page tables.
pub const BASE: u32 = 0x8000_0000;
pub const TTBR1: u32 = BASE + 0x4000;
const TTBR1_L2: u32 = BASE + 0x8000;
pub const HEADER: u32 = BASE + 0x10_0000;
pub const SLOT_LIST: u32 = HEADER + 0x4000;
const FIRST_SLOT: u32 = BASE + 0x20_0000;
/// Largest physical window: what the slots of one batch may span.
const WINDOW: u32 = 0x3000_0000;

/// Slot addresses for as many cases as fit in one window, and the RAM size they need.
pub fn layout(cases: &[Case]) -> (Vec<u32>, u32) {
    let mut at = FIRST_SLOT;
    let mut slots = Vec::with_capacity(cases.len());
    for case in cases {
        let start = at.next_multiple_of(case.align);
        if start + case.align - BASE > WINDOW || slots.len() == 0x3f000 { break }
        slots.push(start);
        at = start + case.align;
    }
    (slots, (at - BASE).next_multiple_of(0x10_0000))
}

/// Tables the runner itself lives in: its two pages, and privately all of RAM.
pub fn runner_tables() -> [(u32, Vec<u8>); 3] {
    let words = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let sections: Vec<u32> = (1..WINDOW >> 20).map(|i| BASE + (i << 20) | 0x1_140e | 1 << 5 | 1 << 4).collect();
    [
        (TTBR1 + (BASE >> 20) * 4, words(&[TTBR1_L2 | 1])),
        (TTBR1 + (BASE >> 20) * 4 + 4, words(&sections)),
        // Code: privileged read-only; data: privileged read-write, never executable.
        (TTBR1_L2, words(&[BASE | 0x25e, BASE + 0x1000 | 0x5f])),
    ]
}

/// Fills candidate RAM exactly as the reference sees it.
pub fn fill(ram: &Ram, cases: &[Case], slots: &[u32]) {
    for (at, bytes) in runner_tables() { assert!(ram.write(at, &bytes)) }
    for (case, slot) in cases.iter().zip(slots) { assert!(ram.write(*slot, &case.image(*slot))) }
}
