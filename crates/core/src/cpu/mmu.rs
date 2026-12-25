//! ARMv7-A short-descriptor translation and the per-CPU software TLB.
//!
//! # Structure
//! A [`Tlb`] holds [`BANKS`] banks. A bank caches exactly one translation regime (TTBR0, TTBR1,
//! TTBCR, DACR, ASID and the SCTLR bits that matter), so an address-space switch selects another
//! bank and flushes nothing. Each bank has a privileged and a user view, and each view is a
//! direct-mapped array of [`ENTRIES`] 16-byte entries:
//!
//! | offset | field |
//! |---|---|
//! | [`TAG_READ`] | tag for loads |
//! | [`TAG_WRITE`] | tag for stores |
//! | [`TAG_EXEC`] | tag for instruction fetch |
//! | [`ADDEND`] | value to add to the VA (wrapping) |
//!
//! A tag equal to the page address (bits 11:0 zero) is a fast DRAM mapping with that permission,
//! and `va + addend` is the DRAM offset. Every other tag has a bit in 11:4 set and must take the
//! slow path: [`SLOW_IO`] marks MMIO (`va + addend` is then the physical address), [`SLOW_CODE`]
//! marks a page that holds translated code, [`SLOW_ALIGN`] is set on everything while SCTLR.A is
//! set, and [`INVALID`] is an empty slot.
//!
//! # Inline probe for generated wasm
//! The TLB sits at a fixed distance from the `CpuState` pointer a block receives, because both
//! live in a [`CpuContext`]. All constants below are byte offsets for `memarg.offset`.
//!
//! ```text
//! ;; once per block. `VIEW` is VIEW_PRIVILEGED or VIEW_USER; LDRT/STRT always use VIEW_USER.
//! base  = cpu + i32.load offset=VIEW (cpu)
//! ;; per access of `size` bytes
//! entry = base + ((va >>u INDEX_SHIFT) & INDEX_MASK)
//! if i32.load offset=TAG_x (entry) != ((va + (size - 1)) & 0xfffff000)  -> slow path
//! off   = va + i32.load offset=ADDEND (entry)
//! i32.load / i32.store offset=Ram::base() (off)
//! ```
//!
//! * The compared value uses the page of the *last* byte, so an unaligned access inside one page
//!   stays fast while a page-crossing one always misses.
//! * Accesses that must be aligned even with SCTLR.A clear (LDM, STM, LDRD, STRD, VLDR, VSTR,
//!   LDREX, STREX) compare with `va & (0xfffff000 | (align - 1))` instead; a misaligned address
//!   then misses and the helper raises the alignment fault. `align` may be at most 16.
//! * `base` stays valid until a CP15 write or a call to [`Tlb::sync`]. Memory helpers do not
//!   change it. The caller must run [`Tlb::sync`] after any interpreted instruction and before
//!   entering generated code; it is one compare when nothing changed.
//! * The slow path is [`Vm`]: it refills the entry, performs the access or returns the fault.
//!
//! # Threads
//! Only the owning CPU thread fills or selects banks, and only it writes `Tlb::spaces[0]`.
//! [`Tlb::maintain`] and [`Tlb::demote_code_pages`] may be called from any thread. When they return no
//! later probe can hit a removed entry, but an access whose probe already succeeded may still
//! complete.
use super::{Access, CpuState, Fault, Maintenance, Memory, Trap, state::Cp15};
use crate::bus::{DRAM_BASE, Ram, Size};
use std::alloc::{Layout, alloc_zeroed, handle_alloc_error};
use std::mem::offset_of;
use std::sync::atomic::{
    AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering::{Relaxed, SeqCst}, fence,
};

pub const ENTRIES: usize = 1024;
pub const BANKS: usize = 8;
const PAGE: u32 = 0xffff_f000;

/// The page is not DRAM; `va + addend` is a physical address.
pub const SLOW_IO: u32 = 0x800;
/// Write tag of a DRAM page that holds translated code.
pub const SLOW_CODE: u32 = 0x400;
/// SCTLR.A is set, so every access needs an alignment check.
pub const SLOW_ALIGN: u32 = 0x200;
/// Empty slot. Bit 0 is clear in every other tag.
pub const INVALID: u32 = u32::MAX;

/// Offset of the TLB from the `CpuState` pointer.
pub const TLB_OFFSET: u32 = offset_of!(CpuContext, tlb) as u32;
/// Offsets from the `CpuState` pointer of the words that locate the active views. Each word is
/// itself an offset from the `CpuState` pointer.
pub const VIEW_PRIVILEGED: u32 = TLB_OFFSET + offset_of!(Tlb, view) as u32;
pub const VIEW_USER: u32 = VIEW_PRIVILEGED + 4;
/// Offset from the `CpuState` pointer of `Tlb::spaces`, the lower half first.
pub const SPACES: u32 = TLB_OFFSET + offset_of!(Tlb, spaces) as u32;
pub const INDEX_SHIFT: u32 = 8;
pub const INDEX_MASK: u32 = (ENTRIES as u32 - 1) << 4;
pub const TAG_READ: u32 = 0;
pub const TAG_WRITE: u32 = 4;
pub const TAG_EXEC: u32 = 8;
pub const ADDEND: u32 = 12;

/// Fault status codes, FS[4:0].
pub mod status {
    pub const ALIGNMENT: u32 = 0b00001;
    pub const ACCESS_FLAG_SECTION: u32 = 0b00011;
    pub const TRANSLATION_SECTION: u32 = 0b00101;
    pub const ACCESS_FLAG_PAGE: u32 = 0b00110;
    pub const TRANSLATION_PAGE: u32 = 0b00111;
    pub const EXTERNAL_ABORT: u32 = 0b01000;
    pub const DOMAIN_SECTION: u32 = 0b01001;
    pub const DOMAIN_PAGE: u32 = 0b01011;
    pub const WALK_ABORT_FIRST: u32 = 0b01100;
    pub const PERMISSION_SECTION: u32 = 0b01101;
    pub const WALK_ABORT_SECOND: u32 = 0b01110;
    pub const PERMISSION_PAGE: u32 = 0b01111;
}

const SCTLR_M: u32 = 1;
const SCTLR_A: u32 = 1 << 1;
const SCTLR_TRE: u32 = 1 << 28;
const SCTLR_AFE: u32 = 1 << 29;

fn fault(access: Access, fs: u32, domain: u32, far: u32) -> Fault {
    let mut fsr = (fs & 0xf) | (fs >> 4 & 1) << 10;
    // The domain field and WnR exist only in the DFSR.
    if access != Access::Fetch { fsr |= (domain & 0xf) << 4 }
    if access == Access::Write { fsr |= 1 << 11 }
    Fault { access, fsr, far }
}
pub fn alignment_fault(access: Access, va: u32) -> Fault { fault(access, status::ALIGNMENT, 0, va) }
pub fn external_abort(access: Access, va: u32) -> Fault { fault(access, status::EXTERNAL_ABORT, 0, va) }

/// DRAM offset of a physical range. The first DRAM page also appears at physical address 0.
pub fn dram_offset(ram: &Ram, pa: u32, len: u32) -> Option<u32> {
    ram.offset(if pa < 0x1000 { pa + DRAM_BASE } else { pa }, len)
}

/// Result of a table walk before permission checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapping {
    /// Physical address of the translated VA itself.
    pub pa: u32,
    /// log2 of the mapping size: 12, 16, 20 or 24.
    pub shift: u32,
    pub domain: u32,
    /// The domain is a manager domain: permissions and XN are not checked.
    pub manager: bool,
    /// AP[2:0]; with SCTLR.AFE set, AP[0] reads as 1, which gives the simplified model.
    pub ap: u32,
    pub xn: bool,
    pub pxn: bool,
    pub global: bool,
    pub shareable: bool,
    /// TEX[2:0]:C:B.
    pub attributes: u32,
}
impl Mapping {
    pub fn allows(&self, access: Access, privileged: bool) -> bool {
        if self.manager { return true }
        let readable = if privileged { !matches!(self.ap, 0 | 4) } else { matches!(self.ap, 2 | 3 | 6 | 7) };
        match access {
            Access::Read => readable,
            Access::Write => if privileged { matches!(self.ap, 1..=3) } else { self.ap == 3 },
            Access::Fetch => readable && !self.xn && !(privileged && self.pxn),
        }
    }
}

/// `(fault status, domain)`; the domain is 0 where the architecture does not report one.
type WalkFault = (u32, u32);

/// Walks the translation tables. Checks access flag and domain, but not permissions.
fn walk(ram: &Ram, cp15: &Cp15, va: u32) -> Result<Mapping, WalkFault> {
    if cp15.sctlr & SCTLR_M == 0 {
        return Ok(Mapping {
            pa: va, shift: 12, domain: 0, manager: true, ap: 3, xn: false, pxn: false,
            global: true, shareable: true, attributes: 0,
        });
    }
    let fetch = |pa: u32| ram.read_u32(DRAM_BASE.wrapping_add(dram_offset(ram, pa, 4)?));
    let n = cp15.ttbcr & 7;
    let (table, disabled) = if n == 0 || va >> (32 - n) == 0 {
        (cp15.ttbr0 & !((0x4000 >> n) - 1), cp15.ttbcr & 1 << 4 != 0)
    } else {
        (cp15.ttbr1 & !0x3fff, cp15.ttbcr & 1 << 5 != 0)
    };
    if disabled { return Err((status::TRANSLATION_SECTION, 0)) }
    let l1 = fetch(table | va >> 20 << 2).ok_or((status::WALK_ABORT_FIRST, 0))?;
    let afe = cp15.sctlr & SCTLR_AFE != 0;
    let access = |domain: u32| cp15.dacr >> (domain * 2) & 3;

    match l1 & 3 {
        0 => Err((status::TRANSLATION_SECTION, 0)),
        1 => {
            let domain = l1 >> 5 & 0xf;
            let l2 = fetch((l1 & !0x3ff) | (va >> 12 & 0xff) << 2).ok_or((status::WALK_ABORT_SECOND, domain))?;
            if l2 & 3 == 0 { return Err((status::TRANSLATION_PAGE, domain)) }
            if afe && l2 & 1 << 4 == 0 { return Err((status::ACCESS_FLAG_PAGE, domain)) }
            if access(domain) & 1 == 0 { return Err((status::DOMAIN_PAGE, domain)) }
            let large = l2 & 2 == 0;
            let shift = if large { 16 } else { 12 };
            let tex = if large { l2 >> 12 } else { l2 >> 6 } & 7;
            Ok(Mapping {
                pa: l2 >> shift << shift | va & ((1 << shift) - 1),
                shift, domain,
                manager: access(domain) == 3,
                ap: (l2 >> 4 & 3) | (l2 >> 9 & 1) << 2,
                xn: if large { l2 & 1 << 15 != 0 } else { l2 & 1 != 0 },
                pxn: l1 & 1 << 2 != 0,
                global: l2 & 1 << 11 == 0,
                shareable: l2 & 1 << 10 != 0,
                attributes: tex << 2 | l2 >> 2 & 3,
            })
        }
        _ => {
            let supersection = l1 & 1 << 18 != 0;
            // Bits 8:5 and 23:20 of a supersection are PA bits above 32, which this SoC lacks.
            let (shift, domain) = if supersection { (24, 0) } else { (20, l1 >> 5 & 0xf) };
            if afe && l1 & 1 << 10 == 0 { return Err((status::ACCESS_FLAG_SECTION, domain)) }
            if access(domain) & 1 == 0 { return Err((status::DOMAIN_SECTION, domain)) }
            Ok(Mapping {
                pa: l1 >> shift << shift | va & ((1 << shift) - 1),
                shift, domain,
                manager: access(domain) == 3,
                ap: (l1 >> 10 & 3) | (l1 >> 15 & 1) << 2,
                xn: l1 & 1 << 4 != 0,
                pxn: l1 & 1 != 0,
                global: l1 & 1 << 17 == 0,
                shareable: l1 & 1 << 16 != 0,
                attributes: (l1 >> 12 & 7) << 2 | l1 >> 2 & 3,
            })
        }
    }
}

/// Translates `va` with full checks and no side effects. The TLB is neither used nor filled.
pub fn translate(ram: &Ram, cp15: &Cp15, va: u32, access: Access, privileged: bool) -> Result<Mapping, Fault> {
    let m = walk(ram, cp15, va).map_err(|(fs, domain)| fault(access, fs, domain, va))?;
    if m.allows(access, privileged) { return Ok(m) }
    let fs = if m.shift >= 20 { status::PERMISSION_SECTION } else { status::PERMISSION_PAGE };
    Err(fault(access, fs, m.domain, va))
}

/// PAR value for an ATS1C* operation, short-descriptor format. Walk aborts are reported in PAR.
pub fn address_translate(ram: &Ram, cp15: &Cp15, va: u32, access: Access, privileged: bool) -> u32 {
    match translate(ram, cp15, va, access, privileged) {
        // FS is DFSR bits 12, 10 and 3:0.
        Err(f) => 1 | (f.fsr & 0xf) << 1 | (f.fsr >> 10 & 1) << 5 | (f.fsr >> 12 & 1) << 6,
        Ok(m) if m.shift == 24 => m.pa & 0xff00_0000 | par_attributes(cp15, &m) | 1 << 1,
        Ok(m) => m.pa & PAGE | par_attributes(cp15, &m),
    }
}

/// PAR bits 10:2: NOS, SH, inner and outer attributes.
fn par_attributes(cp15: &Cp15, m: &Mapping) -> u32 {
    const STRONGLY_ORDERED: u32 = 0b001 << 4;
    const DEVICE: u32 = 0b011 << 4;
    const SH: u32 = 1 << 7;
    // Two-bit cacheability: 0 non-cacheable, 1 WB-WA, 2 WT, 3 WB without write-allocate.
    let normal = |inner: u32, outer: u32| [0b000, 0b101, 0b110, 0b111][(inner & 3) as usize] << 4 | (outer & 3) << 2;
    let sh = |on: bool| if on { SH } else { 0 };

    if cp15.sctlr & SCTLR_M == 0 { return STRONGLY_ORDERED | SH }
    if cp15.sctlr & SCTLR_TRE != 0 {
        let n = m.attributes & 7;
        let (kind, share_bit) = match cp15.prrr >> (2 * n) & 3 {
            0 => return STRONGLY_ORDERED | SH,
            1 => (DEVICE, 16),
            _ => (normal(cp15.nmrr >> (2 * n), cp15.nmrr >> (2 * n + 16)), 18),
        };
        let shared = cp15.prrr >> (share_bit + m.shareable as u32) & 1 != 0;
        let nos = shared && cp15.prrr >> (24 + n) & 1 != 0;
        return kind | sh(shared) | (nos as u32) << 10;
    }
    match m.attributes {
        0 => STRONGLY_ORDERED | SH,
        1 => DEVICE | SH,
        2 => normal(2, 2) | sh(m.shareable),
        3 => normal(3, 3) | sh(m.shareable),
        7 => normal(1, 1) | sh(m.shareable),
        8 => DEVICE,
        a @ 16.. => normal(a, a >> 2) | sh(m.shareable),
        // 4 is non-cacheable; the rest are reserved.
        _ => normal(0, 0) | sh(m.shareable),
    }
}

#[repr(C, align(16))]
struct Entry {
    /// Indexed by `Access`.
    tag: [AtomicU32; 3],
    addend: AtomicU32,
}
impl Entry {
    fn clear(&self) { for t in &self.tag { t.store(INVALID, SeqCst) } }
    /// Whether any valid tag lies in the same `1 << shift` byte block as `va`.
    fn covers(&self, va: u32, shift: u32) -> bool {
        self.tag.iter().any(|t| { let t = t.load(SeqCst); t & 1 == 0 && (t ^ va) >> shift == 0 })
    }
}

/// Entries per bit of `View::used`.
const GROUP: usize = ENTRIES / 64;

#[repr(C)]
struct View {
    entries: [Entry; ENTRIES],
    /// One bit per entry: the mapping is global (nG clear).
    global: [AtomicU32; ENTRIES / 32],
    /// One bit per entry: some privilege level may write to the page.
    writable: [AtomicU32; ENTRIES / 32],
    /// One bit per group of entries that may hold a valid tag. A flush takes the bits before it has
    /// cleared the entries, so read them with `Tlb::used`.
    used: AtomicU64,
}
impl View {
    fn set_writable(&self, i: usize, on: bool) {
        let bit = 1 << (i % 32);
        if on { self.writable[i / 32].fetch_or(bit, SeqCst); } else { self.writable[i / 32].fetch_and(!bit, SeqCst); }
    }
    fn is_global(&self, i: usize) -> bool { self.global[i / 32].load(SeqCst) >> (i % 32) & 1 != 0 }
    fn set_global(&self, i: usize, on: bool) {
        let bit = 1 << (i % 32);
        if on { self.global[i / 32].fetch_or(bit, SeqCst); } else { self.global[i / 32].fetch_and(!bit, SeqCst); }
    }
}
/// Indexes of the entries in the groups selected by `used`.
fn groups(used: u64) -> impl Iterator<Item = usize> {
    (0..64).filter(move |g| used >> g & 1 != 0).flat_map(|g| g * GROUP..(g + 1) * GROUP)
}

/// Everything that decides what a cached entry means.
type Key = [u32; 6];
const KEY_TTBCR: usize = 3;
const KEY_ASID: usize = 5;
/// `Key[0]` of a bank that was never used; not a value `key_of` can produce.
const NO_KEY: u32 = u32::MAX;

fn key_of(cp15: &Cp15) -> Key {
    let sctlr = cp15.sctlr & (SCTLR_M | SCTLR_A | SCTLR_AFE);
    if sctlr & SCTLR_M == 0 { return [sctlr & SCTLR_A, 0, 0, 0, 0, 0] }
    [sctlr, cp15.ttbr0, cp15.ttbr1, cp15.ttbcr, cp15.dacr, cp15.contextidr & 0xff]
}

#[repr(C)]
struct Bank {
    /// Privileged, then user.
    views: [View; 2],
    key: [AtomicU32; 6],
    /// Number of fills, saturating at `ESTABLISHED`.
    fills: AtomicU32,
    last_used: AtomicU32,
    /// Identifies the bank's address space for `Tlb::spaces`.
    space: AtomicU32,
}
/// A bank with fewer fills is recycled first. The kernel writes TTBR0 and CONTEXTIDR separately,
/// and this keeps the short-lived mixed regime in between from evicting useful banks.
const ESTABLISHED: u32 = 32;

/// Per-CPU translation cache. See the module documentation for the layout and threading rules.
#[repr(C)]
pub struct Tlb {
    view: [AtomicU32; 2],
    /// Identifies the current address space, one word for each half of it. A word changes when a
    /// translation of its half may have gone, except that `maintain` leaves the removal of single
    /// 4 KiB pages to whoever caches translations by these words. The upper half has its own word
    /// because the kernel keeps its global mappings there across all processes.
    spaces: [AtomicU32; 2],
    last_space: AtomicU32,
    /// SCTLR, TTBR1, TTBCR (N reduced to zero or one) and DACR that `spaces[1]` stands for.
    upper: [AtomicU32; 4],
    active: AtomicU32,
    epoch: AtomicU32,
    clock: AtomicU32,
    /// Bumped before entries are removed or a bank gets a new regime, so that a concurrent fill
    /// and users of `removals()` can detect it.
    removals: AtomicU32,
    /// Flushes under way.
    flushing: AtomicU32,
    /// Per MiB of VA: log2 size of the largest section or large page ever cached there, or 0. Never
    /// reset: a concurrent fill might have noted its size just before, and would lose it.
    large: [AtomicU8; 4096],
    banks: [Bank; BANKS],
}

/// Architectural state and TLB of one CPU at a fixed distance, as generated code expects.
#[repr(C)]
pub struct CpuContext { pub state: CpuState, pub tlb: Tlb }
impl CpuContext {
    /// Built in place: the TLB is too large for a worker's stack.
    pub fn new(cpu_id: u32) -> Box<Self> {
        let layout = Layout::new::<Self>();
        // SAFETY: the layout is non-zero sized; `state` is written before the box exists, and
        // zero is a valid value for every field of `Tlb`, which consists of atomics.
        let ctx = unsafe {
            let p = alloc_zeroed(layout).cast::<Self>();
            if p.is_null() { handle_alloc_error(layout) }
            (&raw mut (*p).state).write(CpuState::new(cpu_id));
            Box::from_raw(p)
        };
        for bank in &ctx.tlb.banks {
            bank.key[0].store(NO_KEY, Relaxed);
            for e in bank.views.iter().flat_map(|v| &v.entries) { e.clear() }
        }
        ctx.tlb.activate(0);
        // Differs from the CPU's epoch, so the first `sync` selects a bank.
        ctx.tlb.epoch.store(!ctx.state.tlb_epoch, Relaxed);
        ctx
    }
}

/// Where an access lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Location {
    /// DRAM offset; `code` is set for a write to a page that holds translated code.
    Dram { offset: u32, code: bool },
    /// Physical address outside DRAM.
    Io(u32),
}

impl Tlb {
    fn activate(&self, bank: usize) {
        self.active.store(bank as u32, SeqCst);
        let start = offset_of!(Tlb, banks) + bank * size_of::<Bank>() + offset_of!(Bank, views);
        for (i, v) in self.view.iter().enumerate() {
            v.store(TLB_OFFSET + (start + i * size_of::<View>()) as u32, Relaxed);
        }
        self.sync_space();
    }
    /// The upper half has its own tables.
    fn split(&self, bank: usize) -> bool { self.banks[bank].key[KEY_TTBCR].load(Relaxed) & 7 != 0 }
    /// Publishes the space of the active bank. Only on the owner's thread, before it enters generated
    /// code: were another CPU to do this in `renew`, the owner could select another bank meanwhile and
    /// would then store that one's jumps under this one's space.
    pub fn sync_space(&self) {
        let bank = self.active.load(Relaxed) as usize;
        let now = self.banks[bank].space.load(SeqCst);
        let publish = |word: &AtomicU32| if word.load(Relaxed) != now { word.store(now, SeqCst) };
        publish(&self.spaces[0]);
        if !self.split(bank) { publish(&self.spaces[1]) }
    }
    fn new_space(&self) -> u32 { self.last_space.fetch_add(1, SeqCst).wrapping_add(1) }
    /// Whatever was cached for the bank's lower half, or by its global entries, is void once the owner
    /// has passed `sync_space`. Comes after the removal of the TLB entries, and bumps `removals` again
    /// first: see `maintain`.
    fn renew(&self, bank: usize) {
        self.removals.fetch_add(1, SeqCst);
        self.banks[bank].space.store(self.new_space(), SeqCst);
    }
    /// The word of `spaces` under which a jump to `va`, just looked up for `Fetch`, may be cached.
    /// `None` if the translation does not outlive a change of process as the word promises. The
    /// lookup may have hit an entry that is being removed, so the jump counts only if `removals`,
    /// read before the lookup, is still the same after this.
    pub fn jump_space(&self, va: u32, privileged: bool) -> Option<u32> {
        let (_, view, i) = self.slot(va, privileged);
        let half = (va >> 31) as usize;
        (half == 0 || !self.split(self.active.load(Relaxed) as usize) || view.is_global(i)).then(|| self.spaces[half].load(SeqCst))
    }

    /// Whether the mapping of `va`, just looked up, lets anybody write to the page.
    pub fn writable(&self, va: u32, privileged: bool) -> bool {
        let (_, view, i) = self.slot(va, privileged);
        view.writable[i / 32].load(SeqCst) >> (i % 32) & 1 != 0
    }

    /// Selects the bank for the CPU's current regime. `CpuState::tlb_epoch` must be bumped after
    /// every change to SCTLR, TTBR0, TTBR1, TTBCR, DACR or CONTEXTIDR. Removing entries is
    /// [`Tlb::maintain`]'s job; bumping the epoch alone never flushes.
    #[inline]
    pub fn sync(&self, cpu: &CpuState) {
        if cpu.tlb_epoch != self.epoch.load(Relaxed) { self.select(cpu) }
    }
    #[cold]
    fn select(&self, cpu: &CpuState) {
        self.epoch.store(cpu.tlb_epoch, Relaxed);
        let key = key_of(&cpu.cp15);
        let now = self.clock.load(Relaxed).wrapping_add(1);
        self.clock.store(now, Relaxed);
        let found = self.banks.iter().position(|b| b.key.iter().zip(key).all(|(a, k)| a.load(Relaxed) == k));
        let index = found.unwrap_or_else(|| {
            let mut victim = 0;
            let mut best = (true, u32::MAX);
            for (i, b) in self.banks.iter().enumerate() {
                let rank = (b.fills.load(Relaxed) >= ESTABLISHED, b.last_used.load(Relaxed));
                if rank < best { (victim, best) = (i, rank) }
            }
            self.removals.fetch_add(1, SeqCst);
            let bank = &self.banks[victim];
            self.flush(&bank.views);
            for (slot, k) in bank.key.iter().zip(key) { slot.store(k, SeqCst) }
            bank.fills.store(0, Relaxed);
            bank.space.store(self.new_space(), SeqCst);
            victim
        });
        // Above 0x80000000 every non-zero N means TTBR1; the kernel switches N between processes.
        let ttbcr = if key[KEY_TTBCR] & 7 != 0 { key[KEY_TTBCR] & !7 | 1 } else { key[KEY_TTBCR] };
        let upper = [key[0], key[2], ttbcr, key[4]];
        if self.upper.iter().zip(upper).any(|(a, k)| a.load(Relaxed) != k) {
            for (a, k) in self.upper.iter().zip(upper) { a.store(k, Relaxed) }
            self.spaces[1].store(self.new_space(), SeqCst);
        }
        self.banks[index].last_used.store(now, Relaxed);
        self.activate(index);
    }

    #[inline]
    fn slot(&self, va: u32, privileged: bool) -> (&Bank, &View, usize) {
        let bank = &self.banks[self.active.load(Relaxed) as usize % BANKS];
        (bank, &bank.views[!privileged as usize], (va >> 12) as usize % ENTRIES)
    }

    /// The inline probe: the DRAM offset if the whole access is on the fast path.
    #[inline]
    fn probe(&self, va: u32, len: u32, access: Access, privileged: bool) -> Option<u32> {
        let (_, view, i) = self.slot(va, privileged);
        let e = &view.entries[i];
        (e.tag[access as usize].load(Relaxed) == va.wrapping_add(len - 1) & PAGE)
            .then(|| va.wrapping_add(e.addend.load(Relaxed)))
    }

    /// Translates one address through the TLB, filling it on a miss. Must run on the owning CPU's
    /// thread. `is_code` tells whether the DRAM page at a canonical physical address (never the
    /// alias at 0) holds translated code; it is asked again on every slow write, so a page becomes
    /// fast again once its code is gone.
    pub fn lookup(
        &self, ram: &Ram, cpu: &CpuState, va: u32, access: Access, privileged: bool, is_code: impl Fn(u32) -> bool,
    ) -> Result<Location, Fault> {
        self.sync(cpu);
        let (_, view, i) = self.slot(va, privileged);
        let e = &view.entries[i];
        let slot = &e.tag[access as usize];
        let tag = slot.load(SeqCst);
        if tag & (PAGE | 1) != va & PAGE { return self.fill(ram, cpu, va, access, privileged, is_code) }
        let addr = va.wrapping_add(e.addend.load(Relaxed));
        if tag & SLOW_IO != 0 { return Ok(Location::Io(addr)) }
        let mut code = false;
        if tag & SLOW_CODE != 0 {
            let page = DRAM_BASE.wrapping_add(addr & PAGE);
            code = is_code(page);
            if !code {
                // A removal in between wins: the exchange then fails.
                let fast = tag & !SLOW_CODE;
                if slot.compare_exchange(tag, fast, SeqCst, SeqCst).is_ok() { code = Self::recheck_code(slot, fast, page, &is_code) }
            }
        }
        Ok(Location::Dram { offset: addr, code })
    }

    /// Runs after a write tag was published without `SLOW_CODE`. Either this sees a page marked
    /// meanwhile, or the marking thread's `demote_code_pages` sees the tag.
    fn recheck_code(slot: &AtomicU32, tag: u32, page: u32, is_code: impl Fn(u32) -> bool) -> bool {
        fence(SeqCst);
        let code = is_code(page);
        if code { let _ = slot.compare_exchange(tag, tag | SLOW_CODE, SeqCst, SeqCst); }
        code
    }

    #[cold]
    fn fill(
        &self, ram: &Ram, cpu: &CpuState, va: u32, access: Access, privileged: bool, is_code: impl Fn(u32) -> bool,
    ) -> Result<Location, Fault> {
        let removals = self.removals.load(SeqCst);
        let m = translate(ram, &cpu.cp15, va, access, privileged)?;
        let (bank, view, i) = self.slot(va, privileged);
        let e = &view.entries[i];
        let fills = bank.fills.load(Relaxed);
        if fills < ESTABLISHED { bank.fills.store(fills + 1, Relaxed) }
        if m.shift > 12 { self.note_large(va, m.shift as u8) }

        let page = va & PAGE;
        let dram = dram_offset(ram, m.pa & PAGE, 0x1000);
        let align = if cpu.cp15.sctlr & SCTLR_A != 0 { SLOW_ALIGN } else { 0 };
        let tag = page | align | if dram.is_some() { 0 } else { SLOW_IO };
        let tag_for = |a| if m.allows(a, privileged) { tag } else { INVALID };

        e.clear();
        view.set_global(i, m.global);
        view.set_writable(i, m.allows(Access::Write, true));
        e.addend.store(dram.unwrap_or(m.pa & PAGE).wrapping_sub(page), SeqCst);
        e.tag[Access::Read as usize].store(tag_for(Access::Read), SeqCst);
        e.tag[Access::Fetch as usize].store(tag_for(Access::Fetch), SeqCst);
        let mut code = false;
        let write = tag_for(Access::Write);
        if write != INVALID { e.tag[Access::Write as usize].store(write, SeqCst) }
        // After the tags, or a flush in between would take the bit and leave the entry; and before the
        // recheck, for `demote_code_pages`.
        view.used.fetch_or(1 << (i / GROUP), SeqCst);
        if write != INVALID && let Some(off) = dram {
            code = Self::recheck_code(&e.tag[Access::Write as usize], write, DRAM_BASE.wrapping_add(off), is_code);
        }
        // The walk may have read a descriptor that another CPU replaced and invalidated.
        if self.removals.load(SeqCst) != removals { e.clear() }

        Ok(match dram {
            Some(off) => Location::Dram { offset: off | va & !PAGE, code: code && access == Access::Write },
            None => Location::Io(m.pa),
        })
    }

    fn note_large(&self, va: u32, shift: u8) {
        let first = (va >> shift << shift >> 20) as usize;
        for slot in &self.large[first..first + (1 << shift.saturating_sub(20))] {
            if slot.load(SeqCst) < shift { slot.store(shift, SeqCst) }
        }
    }

    /// Clears whole views, from any thread.
    fn flush<'a>(&self, views: impl IntoIterator<Item = &'a View>) {
        self.flushing.fetch_add(1, SeqCst);
        for view in views {
            let used = view.used.swap(0, SeqCst);
            // Another flush may have taken bits of entries that it has not cleared yet.
            let used = if self.flushing.load(SeqCst) == 1 { used } else { u64::MAX };
            for i in groups(used) { view.entries[i].clear() }
        }
        self.flushing.fetch_sub(1, SeqCst);
    }
    /// The groups of entries that may hold a valid tag, also those that a flush is still clearing.
    fn used(&self, view: &View) -> u64 {
        let used = view.used.load(SeqCst);
        if self.flushing.load(SeqCst) == 0 { used } else { u64::MAX }
    }

    fn void_all(&self) {
        self.removals.fetch_add(1, SeqCst);
        self.spaces[1].store(self.new_space(), SeqCst);
        for i in 0..BANKS { self.renew(i) }
    }

    /// Applies TLB maintenance; instruction-cache operations do nothing here. Safe from any
    /// thread, so a broadcast operation calls this on every CPU's TLB.
    ///
    /// The order matters, because the owner may be looking up a jump target at the same time. It
    /// reads `removals`, looks up the page, reads the space, stores the jump under that space, and
    /// takes it back if `removals` has changed.
    /// 1. Bump `removals`: a lookup that began earlier does not count.
    /// 2. Clear the entries. Until this is done a lookup that began after step 1 can still hit one.
    /// 3. Bump `removals` again: the lookups of step 2 do not count either. Later ones find the
    ///    entries gone.
    /// 4. Replace the spaces: jumps stored earlier no longer match. If this came before step 3, a
    ///    lookup of step 2 could store the old target under the new space and keep it.
    ///
    /// The owner takes over the new space of a bank in `sync_space`, so the caller must make it return
    /// from generated code.
    pub fn maintain(&self, op: Maintenance) {
        let (va, asid) = match op {
            Maintenance::IcacheAll | Maintenance::IcacheMva(_) => return,
            Maintenance::TlbAll => {
                self.removals.fetch_add(1, SeqCst);
                self.flush(self.banks.iter().flat_map(|b| &b.views));
                self.void_all();
                return;
            }
            Maintenance::TlbAsid(v) => {
                self.removals.fetch_add(1, SeqCst);
                for (i, b) in self.banks.iter().enumerate().filter(|(_, b)| b.key[KEY_ASID].load(SeqCst) == v & 0xff) {
                    for view in &b.views {
                        for i in groups(self.used(view)) { if !view.is_global(i) { view.entries[i].clear() } }
                    }
                    self.renew(i);
                }
                return;
            }
            Maintenance::TlbMva(v) => (v & PAGE, Some(v & 0xff)),
            Maintenance::TlbMvaAllAsid(v) => (v & PAGE, None),
        };
        self.removals.fetch_add(1, SeqCst);
        // A larger mapping is cached as separate 4 KiB pieces; drop the whole block around `va`.
        let shift = u32::from(self.large[(va >> 20) as usize].load(SeqCst)).max(12);
        let first = (va >> shift << shift >> 12) as usize;
        let count = (1usize << (shift - 12)).min(ENTRIES);
        for b in &self.banks {
            let asid_matches = asid.is_none_or(|a| b.key[KEY_ASID].load(SeqCst) == a);
            for view in &b.views {
                for i in (first..first + count).map(|i| i % ENTRIES) {
                    let e = &view.entries[i];
                    if e.covers(va, shift) && (asid_matches || view.is_global(i)) { e.clear() }
                }
            }
        }
        // The other pages of a large mapping have jumps too; the caller drops only those of `va`.
        // After the clearing, for the reason given above.
        if shift > 12 { self.void_all() }
    }

    /// Moves every fast write entry whose DRAM page satisfies `is_code` to the slow path. Call it
    /// after marking a page and before relying on writes to it being seen. Safe from any thread.
    pub fn demote_code_pages(&self, is_code: impl Fn(u32) -> bool) {
        fence(SeqCst);
        for view in self.banks.iter().flat_map(|b| &b.views) {
            for i in groups(self.used(view)) {
                let e = &view.entries[i];
                let slot = &e.tag[Access::Write as usize];
                let tag = slot.load(SeqCst);
                if tag & (SLOW_IO | SLOW_CODE) != 0 { continue }
                let off = (tag & PAGE).wrapping_add(e.addend.load(SeqCst));
                // If the owner refilled the slot meanwhile, its own recheck covers the new entry.
                if is_code(DRAM_BASE.wrapping_add(off)) { let _ = slot.compare_exchange(tag, tag | SLOW_CODE, SeqCst, SeqCst); }
            }
        }
    }

    /// Changes whenever entries were removed, also by other CPUs, and whenever a view is reused
    /// for another regime. While it is unchanged, a `VIEW_*` word identifies one address space.
    /// Whoever caches translations outside the TLB compares this at its checkpoints.
    pub fn removals(&self) -> u32 { self.removals.load(SeqCst) }
}

/// What [`Vm`] needs from the rest of the machine.
pub trait Host {
    /// `None` is an external abort. `pa` is aligned to `size`.
    fn mmio_read(&mut self, pa: u32, size: Size) -> Option<u32>;
    /// `false` is an external abort. `pa` is aligned to `size`.
    fn mmio_write(&mut self, pa: u32, size: Size, value: u32) -> bool;
    /// Whether the DRAM page at this canonical physical address holds translated code.
    fn is_code_page(&self, pa: u32) -> bool;
    /// Guest code is about to write `len` bytes at `pa` in such a page.
    fn before_write(&mut self, _pa: u32, _len: u32) {}
    /// Guest code wrote `len` bytes at `pa` in such a page. Runs after the bytes are stored.
    fn code_written(&mut self, pa: u32, len: u32);
    /// Instruction-cache maintenance here, and all maintenance on other cores if `broadcast`.
    /// This CPU's TLB is already done.
    fn maintain(&mut self, op: Maintenance, broadcast: bool);
    fn now(&mut self) -> Result<u64, Trap>;
}

/// Virtual memory of one CPU: the slow path of generated code and the interpreter's memory.
///
/// With SCTLR.A set, accesses must be aligned to their size, 64-bit ones to a word. Unaligned
/// MMIO and page-crossing accesses that touch MMIO raise an alignment fault. The memory type is
/// not considered: unaligned accesses to DRAM mapped as Device succeed.
pub struct Vm<'a, H> { pub ram: &'a Ram, pub tlb: &'a Tlb, pub host: H }

/// Loads `len` (1, 2, 4 or 8) bytes; single-copy atomic when aligned.
#[inline]
fn dram_load(ram: &Ram, off: u32, len: u32) -> Option<u64> {
    let off = ram.offset(DRAM_BASE.checked_add(off)?, len)?;
    // SAFETY: `offset` bounds the range, and each atomic is used only when `off` is aligned for
    // it; the DRAM base is 64 KiB aligned.
    unsafe {
        let p = ram.base().add(off as usize);
        Some(match len {
            1 => AtomicU8::from_ptr(p).load(Relaxed).into(),
            2 if off % 2 == 0 => u16::from_le(AtomicU16::from_ptr(p.cast()).load(Relaxed)).into(),
            4 if off % 4 == 0 => u32::from_le(AtomicU32::from_ptr(p.cast()).load(Relaxed)).into(),
            8 if off % 8 == 0 => u64::from_le(AtomicU64::from_ptr(p.cast()).load(Relaxed)),
            8 if off % 4 == 0 => dram_load(ram, off, 4)? | dram_load(ram, off + 4, 4)? << 32,
            _ => {
                let mut v = 0;
                for i in 0..len { v |= u64::from(AtomicU8::from_ptr(p.add(i as usize)).load(Relaxed)) << (8 * i) }
                v
            }
        })
    }
}
/// Stores the low `len` (1, 2, 4 or 8) bytes of `v`.
#[inline]
fn dram_store(ram: &Ram, off: u32, len: u32, v: u64) -> Option<()> {
    let off = ram.offset(DRAM_BASE.checked_add(off)?, len)?;
    // SAFETY: as in `dram_load`.
    unsafe {
        let p = ram.base().add(off as usize);
        match len {
            1 => AtomicU8::from_ptr(p).store(v as u8, Relaxed),
            2 if off % 2 == 0 => AtomicU16::from_ptr(p.cast()).store((v as u16).to_le(), Relaxed),
            4 if off % 4 == 0 => AtomicU32::from_ptr(p.cast()).store((v as u32).to_le(), Relaxed),
            8 if off % 8 == 0 => AtomicU64::from_ptr(p.cast()).store(v.to_le(), Relaxed),
            8 if off % 4 == 0 => { dram_store(ram, off, 4, v)?; dram_store(ram, off + 4, 4, v >> 32)? }
            _ => for i in 0..len { AtomicU8::from_ptr(p.add(i as usize)).store((v >> (8 * i)) as u8, Relaxed) },
        }
    }
    Some(())
}
/// `off` must be aligned to `len`; returns `None` if it is not or if the range leaves DRAM.
fn dram_exchange(ram: &Ram, off: u32, len: u32, old: u64, new: u64) -> Option<bool> {
    let off = ram.offset(DRAM_BASE.checked_add(off)?, len)?;
    if off % len != 0 { return None }
    // SAFETY: as in `dram_load`, with the alignment checked above.
    unsafe {
        let p = ram.base().add(off as usize);
        Some(match len {
            1 => AtomicU8::from_ptr(p).compare_exchange(old as u8, new as u8, SeqCst, SeqCst).is_ok(),
            2 => AtomicU16::from_ptr(p.cast()).compare_exchange((old as u16).to_le(), (new as u16).to_le(), SeqCst, SeqCst).is_ok(),
            4 => AtomicU32::from_ptr(p.cast()).compare_exchange((old as u32).to_le(), (new as u32).to_le(), SeqCst, SeqCst).is_ok(),
            8 => AtomicU64::from_ptr(p.cast()).compare_exchange(old.to_le(), new.to_le(), SeqCst, SeqCst).is_ok(),
            _ => return None,
        })
    }
}

/// Bytes from `va` to the end of its page.
fn room(va: u32) -> u32 { 0x1000 - (va & 0xfff) }

fn check_alignment(cpu: &CpuState, va: u32, len: u32, access: Access) -> Result<(), Trap> {
    if cpu.cp15.sctlr & SCTLR_A != 0 && va % len.min(4) != 0 { return Err(Trap::Fault(alignment_fault(access, va))) }
    Ok(())
}
fn io_size(len: u32) -> Size { match len { 1 => Size::Byte, 2 => Size::Half, _ => Size::Word } }

impl<H: Host> Vm<'_, H> {
    fn lookup(&self, cpu: &CpuState, va: u32, access: Access, privileged: bool) -> Result<Location, Trap> {
        self.tlb.lookup(self.ram, cpu, va, access, privileged, |pa| self.host.is_code_page(pa)).map_err(Trap::Fault)
    }

    /// Fetches an instruction halfword or word at an address aligned to `size`.
    pub fn fetch(&mut self, cpu: &CpuState, va: u32, size: Size) -> Result<u32, Trap> {
        self.load(cpu, va, size as u32, Access::Fetch, false).map(|v| v as u32)
    }
    /// Canonical physical address of the instruction at `va`, for `BlockKey::pa`.
    pub fn fetch_address(&mut self, cpu: &CpuState, va: u32) -> Result<u32, Trap> {
        match self.lookup(cpu, va, Access::Fetch, cpu.privileged())? {
            Location::Dram { offset, .. } => Ok(DRAM_BASE.wrapping_add(offset)),
            Location::Io(_) => Err(Trap::Fault(external_abort(Access::Fetch, va))),
        }
    }

    #[inline]
    fn load(&mut self, cpu: &CpuState, va: u32, len: u32, access: Access, user: bool) -> Result<u64, Trap> {
        let privileged = !user && cpu.privileged();
        self.tlb.sync(cpu);
        if let Some(v) = self.tlb.probe(va, len, access, privileged).and_then(|off| dram_load(self.ram, off, len)) {
            return Ok(v);
        }
        self.load_slow(cpu, va, len, access, privileged)
    }
    #[cold]
    fn load_slow(&mut self, cpu: &CpuState, va: u32, len: u32, access: Access, privileged: bool) -> Result<u64, Trap> {
        check_alignment(cpu, va, len, access)?;
        let abort = Trap::Fault(external_abort(access, va));
        let room = room(va);
        let first = self.lookup(cpu, va, access, privileged)?;
        if len > room {
            let second = self.lookup(cpu, va.wrapping_add(room), access, privileged)?;
            let (Location::Dram { offset: a, .. }, Location::Dram { offset: b, .. }) = (first, second) else {
                return Err(Trap::Fault(alignment_fault(access, va)));
            };
            let mut v = 0;
            for i in 0..len {
                let off = if i < room { a + i } else { b + (i - room) };
                v |= dram_load(self.ram, off, 1).ok_or(abort)? << (8 * i);
            }
            return Ok(v);
        }
        let pa = match first {
            Location::Dram { offset, .. } => return dram_load(self.ram, offset, len).ok_or(abort),
            Location::Io(_) if access == Access::Fetch => return Err(abort),
            Location::Io(pa) => pa,
        };
        if pa % len.min(4) != 0 { return Err(Trap::Fault(alignment_fault(access, va))) }
        let low = self.host.mmio_read(pa, io_size(len)).ok_or(abort)?.into();
        if len < 8 { return Ok(low) }
        Ok(low | u64::from(self.host.mmio_read(pa + 4, Size::Word).ok_or(abort)?) << 32)
    }

    #[inline]
    fn store(&mut self, cpu: &CpuState, va: u32, len: u32, v: u64, user: bool) -> Result<(), Trap> {
        let privileged = !user && cpu.privileged();
        self.tlb.sync(cpu);
        if let Some(()) = self.tlb.probe(va, len, Access::Write, privileged).and_then(|off| dram_store(self.ram, off, len, v)) {
            return Ok(());
        }
        self.store_slow(cpu, va, len, v, privileged)
    }
    #[cold]
    fn store_slow(&mut self, cpu: &CpuState, va: u32, len: u32, v: u64, privileged: bool) -> Result<(), Trap> {
        const W: Access = Access::Write;
        check_alignment(cpu, va, len, W)?;
        let abort = Trap::Fault(external_abort(W, va));
        let room = room(va);
        let first = self.lookup(cpu, va, W, privileged)?;
        if len > room {
            // Both pages are checked before any byte is stored.
            let second = self.lookup(cpu, va.wrapping_add(room), W, privileged)?;
            let (Location::Dram { offset: a, code: a_code }, Location::Dram { offset: b, code: b_code }) = (first, second) else {
                return Err(Trap::Fault(alignment_fault(W, va)));
            };
            if a_code { self.host.before_write(DRAM_BASE.wrapping_add(a), room) }
            if b_code { self.host.before_write(DRAM_BASE.wrapping_add(b), len - room) }
            for i in 0..len {
                let off = if i < room { a + i } else { b + (i - room) };
                dram_store(self.ram, off, 1, v >> (8 * i)).ok_or(abort)?;
            }
            if a_code { self.host.code_written(DRAM_BASE.wrapping_add(a), room) }
            if b_code { self.host.code_written(DRAM_BASE.wrapping_add(b), len - room) }
            return Ok(());
        }
        let pa = match first {
            Location::Dram { offset, code } => {
                if code { self.host.before_write(DRAM_BASE.wrapping_add(offset), len) }
                dram_store(self.ram, offset, len, v).ok_or(abort)?;
                if code { self.host.code_written(DRAM_BASE.wrapping_add(offset), len) }
                return Ok(());
            }
            Location::Io(pa) => pa,
        };
        if pa % len.min(4) != 0 { return Err(Trap::Fault(alignment_fault(W, va))) }
        let done = self.host.mmio_write(pa, io_size(len), v as u32)
            && (len < 8 || self.host.mmio_write(pa + 4, Size::Word, (v >> 32) as u32));
        if done { Ok(()) } else { Err(abort) }
    }
}

impl<H: Host> Memory for Vm<'_, H> {
    fn read(&mut self, cpu: &CpuState, va: u32, size: Size, user: bool) -> Result<u32, Trap> {
        self.load(cpu, va, size as u32, Access::Read, user).map(|v| v as u32)
    }
    fn write(&mut self, cpu: &CpuState, va: u32, size: Size, value: u32, user: bool) -> Result<(), Trap> {
        self.store(cpu, va, size as u32, value.into(), user)
    }
    fn read64(&mut self, cpu: &CpuState, va: u32) -> Result<u64, Trap> { self.load(cpu, va, 8, Access::Read, false) }
    fn write64(&mut self, cpu: &CpuState, va: u32, value: u64) -> Result<(), Trap> { self.store(cpu, va, 8, value, false) }

    /// Exclusives to MMIO are not supported and raise an external abort.
    fn compare_exchange(&mut self, cpu: &CpuState, va: u32, bytes: u32, old: u64, new: u64) -> Result<bool, Trap> {
        if !matches!(bytes, 1 | 2 | 4 | 8) { return Err(Trap::Undefined) }
        if va % bytes != 0 { return Err(Trap::Fault(alignment_fault(Access::Write, va))) }
        let abort = Trap::Fault(external_abort(Access::Write, va));
        let Location::Dram { offset, code } = self.lookup(cpu, va, Access::Write, cpu.privileged())? else { return Err(abort) };
        if code { self.host.before_write(DRAM_BASE.wrapping_add(offset), bytes) }
        let stored = dram_exchange(self.ram, offset, bytes, old, new).ok_or(abort)?;
        if stored && code { self.host.code_written(DRAM_BASE.wrapping_add(offset), bytes) }
        Ok(stored)
    }
    fn maintain(&mut self, _cpu: &CpuState, op: Maintenance, broadcast: bool) {
        self.tlb.maintain(op);
        self.host.maintain(op, broadcast);
    }
    fn translate(&mut self, cpu: &CpuState, va: u32, access: Access, user: bool) -> Result<u32, Trap> {
        translate(self.ram, &cpu.cp15, va, access, !user && cpu.privileged()).map(|m| m.pa).map_err(Trap::Fault)
    }
    fn now(&mut self) -> Result<u64, Trap> { self.host.now() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::atomic::AtomicBool;
    use Access::{Fetch, Read, Write};

    const L1: u32 = DRAM_BASE + 0x4000;
    const L2: u32 = DRAM_BASE + 0x1_0000;
    /// Data pages; page `n` starts with the word `0xda7a_0000 + n`.
    const DATA: u32 = DRAM_BASE + 0x10_0000;
    const AF: u32 = 1 << 4;
    const USER: u32 = 1 << 5;
    const RO: u32 = 1 << 9;
    const NG: u32 = 1 << 11;
    const IO: u32 = 0x3fa0_0000;

    #[derive(Default)]
    struct TestHost { code: Cell<u32>, written: Vec<(u32, u32)>, io: Vec<(u32, u32, Option<u32>)> }
    impl Host for TestHost {
        fn mmio_read(&mut self, pa: u32, size: Size) -> Option<u32> {
            self.io.push((pa, size as u32, None));
            (pa >> 12 == IO >> 12).then_some(pa)
        }
        fn mmio_write(&mut self, pa: u32, size: Size, value: u32) -> bool {
            self.io.push((pa, size as u32, Some(value)));
            pa >> 12 == IO >> 12
        }
        fn is_code_page(&self, pa: u32) -> bool { pa == self.code.get() }
        fn code_written(&mut self, pa: u32, len: u32) { self.written.push((pa, len)) }
        fn maintain(&mut self, _: Maintenance, _: bool) {}
        fn now(&mut self) -> Result<u64, Trap> { Ok(7) }
    }

    fn ram() -> Ram {
        let ram = Ram::new(0x20_0000);
        for n in 0..16 { put(&ram, DATA + n * 0x1000, 0xda7a_0000 + n) }
        ram
    }
    fn put(ram: &Ram, pa: u32, v: u32) { assert!(ram.write_u32(pa, v)) }
    fn map_l1(ram: &Ram, va: u32, desc: u32) { put(ram, L1 + (va >> 20) * 4, desc) }
    /// Maps one L2 entry through the shared L2 table, in `domain`.
    fn map_l2(ram: &Ram, va: u32, domain: u32, desc: u32) {
        map_l1(ram, va, L2 | domain << 5 | 1);
        put(ram, L2 + (va >> 12 & 0xff) * 4, desc);
    }
    /// The kernel's setup: AFE and TRE on, domain 0 client.
    fn enable(cpu: &mut CpuState) {
        cpu.cp15.sctlr = SCTLR_M | SCTLR_AFE | SCTLR_TRE;
        cpu.cp15.ttbr0 = L1 | 0x6a;
        cpu.cp15.ttbr1 = L1 | 0x6a;
        cpu.cp15.dacr = 1;
        cpu.tlb_epoch += 1;
    }
    fn setup() -> (Ram, Box<CpuContext>) {
        let mut ctx = CpuContext::new(0);
        enable(&mut ctx.state);
        (ram(), ctx)
    }
    fn vm<'a>(ram: &'a Ram, tlb: &'a Tlb) -> Vm<'a, TestHost> { Vm { ram, tlb, host: TestHost::default() } }
    fn pa(ram: &Ram, cpu: &CpuState, va: u32) -> u32 { translate(ram, &cpu.cp15, va, Read, true).unwrap().pa }
    fn fsr(ram: &Ram, cpu: &CpuState, va: u32, access: Access, privileged: bool) -> u32 {
        let f = translate(ram, &cpu.cp15, va, access, privileged).unwrap_err();
        assert_eq!((f.access, f.far), (access, va));
        f.fsr
    }
    fn set_asid(cpu: &mut CpuState, asid: u32) { cpu.cp15.contextidr = asid; cpu.tlb_epoch += 1 }

    #[test]
    fn each_descriptor_type_translates() {
        let (ram, ctx) = setup();
        let cpu = &ctx.state;
        map_l1(&ram, 0x1230_0000, 0x8a50_0000 | 1 << 10 | 2);
        assert_eq!(pa(&ram, cpu, 0x123a_bcde), 0x8a5a_bcde);
        // Supersection: bits 23:20 and 8:5 are high PA bits, not base or domain.
        map_l1(&ram, 0x4560_0000, 0x8b00_0000 | 1 << 18 | 1 << 10 | 3 << 5 | 2);
        assert_eq!(pa(&ram, cpu, 0x456a_bcde), 0x8b6a_bcde);
        map_l2(&ram, 0x2001_3000, 0, 0x8a57_0000 | AF | 1);
        assert_eq!(pa(&ram, cpu, 0x2001_3abc), 0x8a57_3abc);
        map_l2(&ram, 0x2002_5000, 0, 0x8a57_9000 | AF | 2);
        assert_eq!(pa(&ram, cpu, 0x2002_5abc), 0x8a57_9abc);
        let shift = |va| translate(&ram, &cpu.cp15, va, Read, true).unwrap().shift;
        assert_eq!([0x1230_0000, 0x4560_0000, 0x2001_3000, 0x2002_5000].map(shift), [20, 24, 16, 12]);
    }

    #[test]
    fn ttbcr_splits_and_disables_walks() {
        let (ram, mut ctx) = setup();
        let cp15 = &mut ctx.state.cp15;
        // N = 2: TTBR0 covers the low 1 GiB with a 4 KiB table that needs only 4 KiB alignment.
        let low = DRAM_BASE + 0x9000;
        cp15.ttbr0 = low | 0x6a;
        cp15.ttbcr = 2;
        put(&ram, low + 0x3ff * 4, 0x8110_0000 | 1 << 10 | 2);
        put(&ram, L1 + 0x400 * 4, 0x8220_0000 | 1 << 10 | 2);
        let at = |cp15: &Cp15, va| translate(&ram, cp15, va, Read, true).map(|m| m.pa).map_err(|f| f.fsr);
        assert_eq!(at(cp15, 0x3ff0_0010), Ok(0x8110_0010));
        assert_eq!(at(cp15, 0x4000_0010), Ok(0x8220_0010));
        cp15.ttbcr = 2 | 1 << 4;
        assert_eq!(at(cp15, 0x3ff0_0010), Err(0x5));
        assert_eq!(at(cp15, 0x4000_0010), Ok(0x8220_0010));
        cp15.ttbcr = 2 | 1 << 5;
        assert_eq!(at(cp15, 0x3ff0_0010), Ok(0x8110_0010));
        assert_eq!(at(cp15, 0x4000_0010), Err(0x5));
    }

    #[test]
    fn fault_status_codes() {
        let (ram, mut ctx) = setup();
        let cpu = &mut ctx.state;
        let section = |va: u32, bits: u32| map_l1(&ram, va, 0x8010_0000 | bits | 2);
        // Domain 3 is a client, domain 4 has no access, domain 5 has the reserved value.
        cpu.cp15.dacr = 1 | 1 << 6 | 2 << 10;

        assert_eq!(fsr(&ram, cpu, 0x0010_0000, Read, true), 0x005);
        assert_eq!(fsr(&ram, cpu, 0x0010_0000, Write, true), 0x805);
        assert_eq!(fsr(&ram, cpu, 0x0010_0000, Fetch, true), 0x005);
        section(0x0020_0000, 3 << 5);
        assert_eq!(fsr(&ram, cpu, 0x0020_0000, Read, true), 0x033);
        section(0x0030_0000, 4 << 5 | 1 << 10);
        assert_eq!(fsr(&ram, cpu, 0x0030_0000, Read, true), 0x049);
        section(0x0030_0000, 5 << 5 | 1 << 10);
        assert_eq!(fsr(&ram, cpu, 0x0030_0000, Read, true), 0x059);
        section(0x0040_0000, 3 << 5 | 1 << 10 | 1 << 15);
        assert_eq!(fsr(&ram, cpu, 0x0040_0000, Write, true), 0x83d);
        assert_eq!(fsr(&ram, cpu, 0x0040_0000, Fetch, false), 0x00d);

        map_l2(&ram, 0x0100_0000, 3, 0);
        assert_eq!(fsr(&ram, cpu, 0x0100_0000, Read, true), 0x037);
        map_l2(&ram, 0x0100_1000, 3, DATA | 2);
        assert_eq!(fsr(&ram, cpu, 0x0100_1000, Read, true), 0x036);
        map_l2(&ram, 0x0100_2000, 3, DATA | AF | RO | 2);
        assert_eq!(fsr(&ram, cpu, 0x0100_2000, Write, true), 0x83f);
        // The access flag is checked before the domain, the domain before permissions.
        map_l2(&ram, 0x0100_3000, 4, DATA | RO | 2);
        assert_eq!(fsr(&ram, cpu, 0x0100_3000, Write, true), 0x846);
        map_l2(&ram, 0x0100_3000, 4, DATA | AF | RO | 2);
        assert_eq!(fsr(&ram, cpu, 0x0100_3000, Write, true), 0x84b);

        map_l1(&ram, 0x0200_0000, 0x3000_0000 | 3 << 5 | 1);
        assert_eq!(fsr(&ram, cpu, 0x0200_0000, Read, true), 0x03e);
        cpu.cp15.ttbr0 = 0x3000_0000;
        assert_eq!(fsr(&ram, cpu, 0x0010_0000, Read, true), 0x00c);
        assert_eq!(fsr(&ram, cpu, 0x0010_0000, Fetch, true), 0x00c);
    }

    #[test]
    fn permission_models() {
        let (ram, mut ctx) = setup();
        let cpu = &mut ctx.state;
        let va = 0x0100_0000;
        // For each AP[2:0]: privileged read and write, then user read and write.
        let check = |cpu: &CpuState, ap: u32, expected: [bool; 4]| {
            map_l2(&ram, va, 0, DATA | (ap & 3) << 4 | (ap >> 2) << 9 | 2);
            let got = [(Read, true), (Write, true), (Read, false), (Write, false)]
                .map(|(a, p)| translate(&ram, &cpu.cp15, va, a, p).is_ok());
            assert_eq!(got, expected, "AP {ap:03b}");
        };
        const Y: bool = true;
        const N: bool = false;
        for (ap, e) in [(1, [Y, Y, N, N]), (3, [Y, Y, Y, Y]), (5, [Y, N, N, N]), (7, [Y, N, Y, N])] { check(cpu, ap, e) }
        cpu.cp15.sctlr &= !SCTLR_AFE;
        for (ap, e) in [
            (0, [N, N, N, N]), (1, [Y, Y, N, N]), (2, [Y, Y, Y, N]), (3, [Y, Y, Y, Y]),
            (4, [N, N, N, N]), (5, [Y, N, N, N]), (6, [Y, N, Y, N]), (7, [Y, N, Y, N]),
        ] { check(cpu, ap, e) }
        // A manager domain ignores AP and XN.
        cpu.cp15.dacr = 3;
        map_l2(&ram, va, 0, DATA | 3);
        for a in [Read, Write, Fetch] { assert!(translate(&ram, &cpu.cp15, va, a, false).is_ok()) }
    }

    #[test]
    fn execute_never() {
        let (ram, ctx) = setup();
        let fetch = |va, privileged| translate(&ram, &ctx.state.cp15, va, Fetch, privileged).is_ok();
        let va = 0x0100_0000;
        for (desc, ok) in [(DATA | 2, true), (DATA | 3, false), (DATA | 1, true), (DATA | 1 << 15 | 1, false)] {
            map_l2(&ram, va, 0, desc | AF | USER);
            assert_eq!((fetch(va, true), fetch(va, false)), (ok, ok));
        }
        map_l2(&ram, va, 0, DATA | AF | USER | 2);
        map_l1(&ram, va, L2 | 1 << 2 | 1);
        assert_eq!((fetch(va, true), fetch(va, false)), (false, true));
        for (bits, privileged, user) in [(0, true, true), (1 << 4, false, false), (1, false, true)] {
            map_l1(&ram, va, 0x8010_0000 | 3 << 10 | bits | 2);
            assert_eq!((fetch(va, true), fetch(va, false)), (privileged, user));
        }
    }

    #[test]
    fn mmu_off_is_flat_and_zero_aliases_dram() {
        let ram = ram();
        let ctx = CpuContext::new(0);
        let (cpu, mut vm) = (&ctx.state, vm(&ram, &ctx.tlb));
        assert_eq!(vm.read(cpu, DATA, Size::Word, false), Ok(0xda7a_0000));
        assert_eq!(vm.write(cpu, 0x10, Size::Word, 0x1234_5678, false), Ok(()));
        assert_eq!(ram.read_u32(DRAM_BASE + 0x10), Some(0x1234_5678));
        assert_eq!(vm.fetch(cpu, 0x10, Size::Word), Ok(0x1234_5678));
        assert_eq!(vm.fetch_address(cpu, 0x10), Ok(DRAM_BASE + 0x10));
        assert_eq!(vm.translate(cpu, 0x10, Read, false), Ok(0x10));
        // Only the first page is aliased.
        assert_eq!(vm.read(cpu, 0x1000, Size::Word, false), Err(Trap::Fault(external_abort(Read, 0x1000))));
    }

    #[test]
    fn mmio_accesses_and_aborts() {
        let (ram, ctx) = setup();
        let (cpu, mut vm) = (&ctx.state, vm(&ram, &ctx.tlb));
        map_l2(&ram, 0x0100_0000, 0, IO | AF | 2);
        map_l2(&ram, 0x0100_1000, 0, IO + 0x1000 | AF | 2);
        let va = 0x0100_0000;
        for _ in 0..2 { assert_eq!(vm.read(cpu, va + 6, Size::Half, false), Ok(IO + 6)) }
        assert_eq!(vm.write(cpu, va + 1, Size::Byte, 9, false), Ok(()));
        assert_eq!(vm.read64(cpu, va + 4), Ok(u64::from(IO + 8) << 32 | u64::from(IO + 4)));
        assert_eq!(vm.host.io, [(IO + 6, 2, None), (IO + 6, 2, None), (IO + 1, 1, Some(9)), (IO + 4, 4, None), (IO + 8, 4, None)]);
        let err = |access, fsr, far| Trap::Fault(Fault { access, fsr, far });
        assert_eq!(vm.read(cpu, va + 2, Size::Word, false), Err(err(Read, 0x001, va + 2)));
        assert_eq!(vm.read(cpu, va + 0x1000, Size::Word, false), Err(err(Read, 0x008, va + 0x1000)));
        assert_eq!(vm.write(cpu, va + 0x1000, Size::Word, 0, false), Err(err(Write, 0x808, va + 0x1000)));
        assert_eq!(vm.fetch(cpu, va, Size::Word), Err(err(Fetch, 0x008, va)));
        assert_eq!(vm.compare_exchange(cpu, va, 4, 0, 0), Err(err(Write, 0x808, va)));
    }

    #[test]
    fn alignment_checking() {
        let (ram, mut ctx) = setup();
        let va = 0x0100_0000;
        map_l2(&ram, va, 0, DATA | AF | 2);
        let mut vm = vm(&ram, &ctx.tlb);
        assert_eq!(vm.write(&ctx.state, va + 1, Size::Word, 0x0102_0304, false), Ok(()));
        assert_eq!(vm.read(&ctx.state, va + 1, Size::Word, false), Ok(0x0102_0304));
        assert_eq!(vm.read(&ctx.state, va + 3, Size::Half, false), Ok(0x0102));
        ctx.state.cp15.sctlr |= SCTLR_A;
        ctx.state.tlb_epoch += 1;
        let cpu = &ctx.state;
        let err = |access, fsr, far| Trap::Fault(Fault { access, fsr, far });
        // The second round runs with the entry cached.
        for _ in 0..2 {
            assert!(vm.read(cpu, va, Size::Word, false).is_ok());
            assert!(vm.read64(cpu, va + 4).is_ok());
            assert_eq!(vm.read(cpu, va + 2, Size::Word, false), Err(err(Read, 0x001, va + 2)));
            assert_eq!(vm.write(cpu, va + 1, Size::Half, 0, false), Err(err(Write, 0x801, va + 1)));
        }
        // Alignment comes before translation.
        assert_eq!(vm.read(cpu, 0x0900_0001, Size::Word, false), Err(err(Read, 0x001, 0x0900_0001)));
        assert_eq!(vm.compare_exchange(cpu, va + 4, 8, 0, 0), Err(err(Write, 0x801, va + 4)));
    }

    #[test]
    fn page_crossing() {
        let (ram, ctx) = setup();
        let (cpu, mut vm) = (&ctx.state, vm(&ram, &ctx.tlb));
        let va = 0x0100_0000;
        // Virtually adjacent, physically reversed.
        map_l2(&ram, va, 0, DATA + 0x5000 | AF | 2);
        map_l2(&ram, va + 0x1000, 0, DATA + 0x2000 | AF | 2);
        map_l2(&ram, va + 0x2000, 0, DATA + 0x3000 | AF | RO | 2);
        assert_eq!(vm.write(cpu, va + 0xffe, Size::Word, 0x1122_3344, false), Ok(()));
        for _ in 0..2 { assert_eq!(vm.read(cpu, va + 0xffe, Size::Word, false), Ok(0x1122_3344)) }
        assert_eq!(ram.read_u32(DATA + 0x5ffc), Some(0x3344_0000));
        assert_eq!(ram.read_u32(DATA + 0x2000), Some(0xda7a_1122));
        assert_eq!(vm.write64(cpu, va + 0xffb, 0x0807_0605_0403_0201), Ok(()));
        assert_eq!(vm.read64(cpu, va + 0xffb), Ok(0x0807_0605_0403_0201));
        // A fault on the second page reports that page and stores nothing on the first.
        let before = ram.read_u32(DATA + 0x2ffc);
        let fault = Trap::Fault(Fault { access: Write, fsr: 0x80f, far: va + 0x2000 });
        assert_eq!(vm.write(cpu, va + 0x1ffe, Size::Word, !0, false), Err(fault));
        assert_eq!(ram.read_u32(DATA + 0x2ffc), before);
        let fault = Trap::Fault(Fault { access: Read, fsr: 0x007, far: va + 0x3000 });
        assert_eq!(vm.read(cpu, va + 0x2fff, Size::Half, false), Err(fault));
        // The last byte of the address space wraps instead of panicking.
        assert!(vm.read(cpu, u32::MAX, Size::Word, false).is_err());
    }

    #[test]
    fn views_keep_privileged_and_user_apart() {
        let (ram, mut ctx) = setup();
        let va = 0x0100_0000;
        map_l2(&ram, va, 0, DATA | AF | 2);
        let mut vm = vm(&ram, &ctx.tlb);
        let fault = Err(Trap::Fault(Fault { access: Read, fsr: 0x00f, far: va }));
        assert!(vm.read(&ctx.state, va, Size::Word, false).is_ok());
        assert_eq!(vm.read(&ctx.state, va, Size::Word, true), fault);
        ctx.state.cpsr = 0x10;
        assert_eq!(vm.read(&ctx.state, va, Size::Word, false), fault);
    }

    #[test]
    fn asids_are_isolated() {
        let (ram, mut ctx) = setup();
        let (va, shared) = (0x0100_0000, 0x0100_1000);
        map_l2(&ram, shared, 0, DATA + 0x9000 | AF | 2);
        let mut vm = vm(&ram, &ctx.tlb);
        for asid in [1, 2] {
            set_asid(&mut ctx.state, asid);
            map_l2(&ram, va, 0, DATA + asid * 0x1000 | AF | NG | 2);
            assert_eq!(vm.read(&ctx.state, va, Size::Word, false), Ok(0xda7a_0000 + asid));
            assert_eq!(vm.read(&ctx.state, shared, Size::Word, false), Ok(0xda7a_0009));
        }
        // Tables are gone; only cached entries remain. Each ASID still sees its own.
        put(&ram, L2, 0);
        put(&ram, L2 + 4, 0);
        let mut read = |cpu: &mut CpuState, asid, va| { set_asid(cpu, asid); vm.read(cpu, va, Size::Word, false).ok() };
        assert_eq!(read(&mut ctx.state, 1, va), Some(0xda7a_0001));
        assert_eq!(read(&mut ctx.state, 2, va), Some(0xda7a_0002));
        ctx.tlb.maintain(Maintenance::TlbAsid(1));
        assert_eq!(read(&mut ctx.state, 1, va), None);
        assert_eq!(read(&mut ctx.state, 1, shared), Some(0xda7a_0009));
        assert_eq!(read(&mut ctx.state, 2, va), Some(0xda7a_0002));
        // The wrong ASID spares a non-global entry but not a global one.
        ctx.tlb.maintain(Maintenance::TlbMva(va | 1));
        assert_eq!(read(&mut ctx.state, 2, va), Some(0xda7a_0002));
        ctx.tlb.maintain(Maintenance::TlbMva(shared | 77));
        assert_eq!(read(&mut ctx.state, 1, shared), None);
        assert_eq!(read(&mut ctx.state, 2, shared), None);
        ctx.tlb.maintain(Maintenance::TlbMvaAllAsid(va));
        assert_eq!(read(&mut ctx.state, 2, va), None);
    }

    #[test]
    fn pages_know_whether_anybody_may_write_to_them() {
        let (ram, ctx) = setup();
        let va = 0x0100_0000;
        for (n, (attr, writable)) in [(0, true), (RO, false), (USER, true), (USER | RO, false)].into_iter().enumerate() {
            let va = va + n as u32 * 0x1000;
            map_l2(&ram, va, 0, DATA | AF | attr | 2);
            for privileged in [true, attr & USER == 0] {
                ctx.tlb.lookup(&ram, &ctx.state, va, Fetch, privileged, |_| false).unwrap();
                assert_eq!(ctx.tlb.writable(va, privileged), writable, "{attr:#x} {privileged}");
            }
        }
    }

    #[test]
    fn invalidating_one_address_spares_the_rest() {
        let (ram, ctx) = setup();
        let (cpu, mut vm) = (&ctx.state, vm(&ram, &ctx.tlb));
        let va = 0x0100_0000;
        for n in 0..2 { map_l2(&ram, va + n * 0x1000, 0, DATA + n * 0x1000 | AF | 2) }
        let mut read = |va| vm.read(cpu, va, Size::Word, false).ok();
        assert!(read(va).is_some() && read(va + 0x1000).is_some());
        put(&ram, L2, 0);
        put(&ram, L2 + 4, 0);
        for op in [Maintenance::IcacheAll, Maintenance::IcacheMva(va), Maintenance::TlbMva(va + 0x40_0000)] { ctx.tlb.maintain(op) }
        assert!(read(va).is_some());
        ctx.tlb.maintain(Maintenance::TlbMva(va));
        assert!(read(va).is_none() && read(va + 0x1000).is_some());
        ctx.tlb.maintain(Maintenance::TlbAll);
        assert!(read(va + 0x1000).is_none());
    }

    #[test]
    fn large_mappings_go_as_a_whole() {
        let (ram, ctx) = setup();
        let (cpu, mut vm) = (&ctx.state, vm(&ram, &ctx.tlb));
        let mut read = |va| vm.read(cpu, va, Size::Byte, false).is_ok();
        let section = DRAM_BASE | 1 << 10 | 2;
        // Two addresses inside one mapping, a third inside it to invalidate, and how to unmap it.
        for round in 0..2 {
            map_l1(&ram, 0x0230_0000, section);
            assert!(read(0x0230_1000) && read(0x023f_f000));
            map_l1(&ram, 0x0230_0000, 0);
            ctx.tlb.maintain(Maintenance::TlbMva(0x0235_5000));
            assert!(!read(0x0230_1000) && !read(0x023f_f000), "section, round {round}");

            for i in 0..16 { map_l1(&ram, 0x0300_0000 + (i << 20), section | 1 << 18) }
            assert!(read(0x0300_1000) && read(0x0310_2000));
            for i in 0..16 { map_l1(&ram, 0x0300_0000 + (i << 20), 0) }
            ctx.tlb.maintain(Maintenance::TlbMvaAllAsid(0x03f5_5000));
            assert!(!read(0x0300_1000) && !read(0x0310_2000), "supersection, round {round}");

            for i in 0..16 { map_l2(&ram, 0x0100_0000 + (i << 12), 0, DATA | AF | 1) }
            assert!(read(0x0100_1000) && read(0x0100_f000));
            for i in 0..16 { put(&ram, L2 + i * 4, 0) }
            ctx.tlb.maintain(Maintenance::TlbMva(0x0100_7000));
            assert!(!read(0x0100_1000) && !read(0x0100_f000), "large page, round {round}");
            if round == 0 { ctx.tlb.maintain(Maintenance::TlbAll) }
        }
    }

    #[test]
    fn regime_changes_take_effect() {
        let (ram, mut ctx) = setup();
        let va = 0x0100_0000;
        map_l2(&ram, va, 0, DATA | AF | 2);
        let mut vm = vm(&ram, &ctx.tlb);
        assert!(vm.read(&ctx.state, va, Size::Word, false).is_ok());
        ctx.state.cp15.dacr = 0;
        ctx.state.tlb_epoch += 1;
        assert_eq!(vm.read(&ctx.state, va, Size::Word, false), Err(Trap::Fault(Fault { access: Read, fsr: 0x00b, far: va })));
        // More regimes than banks: recycled banks must not leak old entries.
        ctx.state.cp15.dacr = 1;
        for round in 0..3 {
            for asid in 0..2 * BANKS as u32 {
                set_asid(&mut ctx.state, asid);
                let n = (asid + round) % 16;
                map_l2(&ram, va, 0, DATA + n * 0x1000 | AF | NG | 2);
                ctx.tlb.maintain(Maintenance::TlbAsid(asid));
                assert_eq!(vm.read(&ctx.state, va, Size::Word, false), Ok(0xda7a_0000 + n));
            }
        }
    }

    #[test]
    fn short_lived_regimes_do_not_evict_established_banks() {
        let (ram, mut ctx) = setup();
        for i in 0..64 { map_l2(&ram, 0x0100_0000 + (i << 12), 0, DATA | AF | NG | 2) }
        let mut vm = vm(&ram, &ctx.tlb);
        set_asid(&mut ctx.state, 200);
        for i in 0..64 { assert!(vm.read(&ctx.state, 0x0100_0000 + (i << 12), Size::Word, false).is_ok()) }
        for asid in 0..100 {
            set_asid(&mut ctx.state, asid);
            assert!(vm.read(&ctx.state, 0x0100_0000, Size::Word, false).is_ok());
        }
        put(&ram, L2, 0);
        set_asid(&mut ctx.state, 200);
        assert!(vm.read(&ctx.state, 0x0100_0000, Size::Word, false).is_ok());
    }

    #[test]
    fn jump_spaces_follow_what_maintenance_may_have_removed() {
        let (ram, mut ctx) = setup();
        (ctx.state.cp15.ttbr1, ctx.state.cp15.ttbcr) = (ctx.state.cp15.ttbr0, 1);
        let (low, high) = (0x0100_0000, 0x8100_0000);
        // Only the first page of the upper half is global.
        for (va, page, attr) in [(low, 0, NG), (high, 1, 0), (high + 0x1000, 2, NG)] { map_l2(&ram, va, 0, DATA + page * 0x1000 | AF | attr | 2) }
        let tlb = &ctx.tlb;
        let state = &mut ctx.state;
        let mut enter = |asid| {
            set_asid(state, asid);
            let space = |va| {
                tlb.lookup(&ram, state, va, Fetch, true, |_| false).unwrap();
                tlb.jump_space(va, true)
            };
            assert_eq!(space(high + 0x1000), None);
            (space(low).unwrap(), space(high).unwrap())
        };
        let (one, two) = (enter(1), enter(2));
        assert!(one.0 != two.0 && one.1 == two.1);
        assert_eq!((enter(1), enter(2)), (one, two));
        for (op, changed) in [
            (Maintenance::TlbMva(low | 1), [false, false, false]), (Maintenance::TlbAsid(1), [true, false, false]),
            (Maintenance::TlbAll, [true, true, true]),
        ] {
            let before = (enter(1), enter(2));
            tlb.maintain(op);
            let after = (enter(1), enter(2));
            assert_eq!([before.0.0 != after.0.0, before.1.0 != after.1.0, before.1.1 != after.1.1], changed, "{op:?}");
        }
        // Another TTBCR.N is another lower half; the upper one still uses TTBR1.
        let before = enter(1);
        state.cp15.ttbcr = 2;
        set_asid(state, 1);
        for (va, old, kept) in [(low, before.0, false), (high, before.1, true)] {
            tlb.lookup(&ram, state, va, Fetch, true, |_| false).unwrap();
            assert_eq!(tlb.jump_space(va, true) == Some(old), kept, "{va:#x}");
        }
    }

    #[test]
    fn reusing_a_view_changes_removals() {
        let (_ram, mut ctx) = setup();
        let mut seen = std::collections::HashMap::new();
        for i in 0..100 {
            let asid = i * 7 % 23;
            set_asid(&mut ctx.state, asid);
            ctx.tlb.sync(&ctx.state);
            let now = ctx.tlb.removals();
            if let Some((old, then)) = seen.insert(ctx.tlb.view[0].load(SeqCst), (asid, now)) {
                assert!(old == asid || then != now);
            }
        }
        // Returning to a cached regime keeps outside caches valid.
        let before = ctx.tlb.removals();
        for asid in [99 * 7 % 23, 98 * 7 % 23] {
            set_asid(&mut ctx.state, asid);
            ctx.tlb.sync(&ctx.state);
        }
        assert_eq!(ctx.tlb.removals(), before);
    }

    #[test]
    fn code_pages_take_the_slow_path() {
        let (ram, ctx) = setup();
        let (cpu, mut vm) = (&ctx.state, vm(&ram, &ctx.tlb));
        let va = 0x0100_0000;
        for n in 0..2 { map_l2(&ram, va + n * 0x1000, 0, DATA + n * 0x1000 | AF | 2) }
        let fast = |va| ctx.tlb.probe(va, 4, Write, true).is_some();
        for n in 0..2 { assert!(vm.write(cpu, va + n * 0x1000, Size::Word, 1, false).is_ok()) }
        assert!(fast(va) && fast(va + 0x1000));

        vm.host.code.set(DATA);
        ctx.tlb.demote_code_pages(|pa| pa == DATA);
        assert!(!fast(va) && fast(va + 0x1000));
        assert!(ctx.tlb.probe(va, 4, Read, true).is_some());
        assert!(vm.write(cpu, va + 8, Size::Word, 2, false).is_ok());
        assert_eq!(vm.compare_exchange(cpu, va + 8, 4, 2, 3), Ok(true));
        assert_eq!(vm.compare_exchange(cpu, va + 8, 4, 2, 4), Ok(false));
        assert!(vm.write64(cpu, va + 0xffc, 5).is_ok());
        assert_eq!(vm.host.written, [(DATA + 8, 4), (DATA + 8, 4), (DATA + 0xffc, 4)]);
        // A fill of a marked page is slow from the start.
        ctx.tlb.maintain(Maintenance::TlbAll);
        assert!(vm.write(cpu, va, Size::Word, 1, false).is_ok());
        assert!(!fast(va));
        assert_eq!(vm.host.written.len(), 4);
        // Fast again once the code is gone.
        vm.host.code.set(0);
        assert!(vm.write(cpu, va, Size::Word, 1, false).is_ok());
        assert!(fast(va));
        assert_eq!(vm.host.written.len(), 4);
    }

    #[test]
    fn compare_exchange_sizes() {
        let (ram, ctx) = setup();
        let (cpu, mut vm) = (&ctx.state, vm(&ram, &ctx.tlb));
        let va = 0x0100_0000;
        map_l2(&ram, va, 0, DATA | AF | 2);
        for bytes in [1, 2, 4, 8] {
            let mask = u64::MAX >> (64 - 8 * bytes);
            assert!(vm.write64(cpu, va + 8, 0x8877_6655_4433_2211).is_ok());
            assert_eq!(vm.compare_exchange(cpu, va + 8, bytes, 0, 0), Ok(false));
            assert_eq!(vm.compare_exchange(cpu, va + 8, bytes, 0x8877_6655_4433_2211 & mask, 0), Ok(true));
            assert_eq!(vm.read64(cpu, va + 8), Ok(0x8877_6655_4433_2211 & !mask));
        }
        assert_eq!(vm.compare_exchange(cpu, va, 3, 0, 0), Err(Trap::Undefined));
    }

    #[test]
    fn par_values() {
        let (ram, mut ctx) = setup();
        let cp15 = &mut ctx.state.cp15;
        // The values this kernel programs.
        cp15.prrr = 0x1f08_022a;
        cp15.nmrr = 0x0121_0121;
        let va = 0x0100_0000;
        let par = |cp15: &Cp15, access, privileged| address_translate(&ram, cp15, va + 0x123, access, privileged);
        // Attribute index 0: normal, WB-WA; shareable through NS1, inner through NOS0.
        map_l2(&ram, va, 0, DATA | AF | 1 << 10 | 2);
        assert_eq!(par(cp15, Read, true), DATA | 1 << 10 | 1 << 7 | 0b101 << 4 | 0b01 << 2);
        assert_eq!(par(cp15, Read, false), 0b01111 << 1 | 1);
        map_l2(&ram, va, 0, 0);
        assert_eq!(par(cp15, Write, true), 0b00111 << 1 | 1);
        map_l1(&ram, va, 0x8200_0000 | 1 << 18 | 1 << 10 | 2);
        assert_eq!(par(cp15, Read, true) & 0xff00_0003, 0x8200_0002);
        // Without TEX remap: outer WB-WA, inner WT.
        cp15.sctlr &= !SCTLR_TRE;
        map_l2(&ram, va, 0, DATA | AF | 0b101 << 6 | 0b10 << 2 | 2);
        assert_eq!(par(cp15, Read, true), DATA | 0b110 << 4 | 0b01 << 2);
        cp15.sctlr = 0;
        assert_eq!(par(cp15, Read, true), va | 1 << 7 | 0b001 << 4);
    }

    /// Performs the documented probe on raw memory, as generated code does.
    fn raw_probe(ctx: &CpuContext, view: u32, tag: u32, va: u32, size: u32) -> Option<u32> {
        let cpu = (&raw const *ctx).cast::<u8>();
        assert_eq!(cpu, (&raw const ctx.state).cast());
        // SAFETY: every offset stays inside the `CpuContext`; the words are initialised.
        let load = |off: u32| unsafe { cpu.add(off as usize).cast::<u32>().read() };
        let entry = load(view) + ((va >> INDEX_SHIFT) & INDEX_MASK);
        (load(entry + tag) == va.wrapping_add(size - 1) & 0xffff_f000).then(|| va.wrapping_add(load(entry + ADDEND)))
    }

    #[test]
    fn documented_probe_matches_the_layout() {
        let (ram, mut ctx) = setup();
        let va = 0x4567_8000;
        map_l2(&ram, va, 0, DATA + 0x3000 | AF | RO | USER | 2);
        map_l2(&ram, va + 0x1000, 0, IO | AF | USER | 2);
        for asid in [0, 1] {
            set_asid(&mut ctx.state, asid);
            ctx.tlb.sync(&ctx.state);
            if asid == 0 { assert_eq!(raw_probe(&ctx, VIEW_PRIVILEGED, TAG_READ, va, 4), None) }
            for user in [true, false] {
                let mut vm = vm(&ram, &ctx.tlb);
                assert!(vm.read(&ctx.state, va, Size::Word, user).is_ok());
                assert!(vm.read(&ctx.state, va + 0x1000, Size::Word, user).is_ok());
                let view = if user { VIEW_USER } else { VIEW_PRIVILEGED };
                let off = DATA + 0x3000 - DRAM_BASE;
                assert_eq!(raw_probe(&ctx, view, TAG_READ, va + 0xffc, 4), Some(off + 0xffc));
                assert_eq!(raw_probe(&ctx, view, TAG_READ, va + 0x101, 4), Some(off + 0x101));
                assert_eq!(raw_probe(&ctx, view, TAG_READ, va + 0xffd, 4), None);
                assert_eq!(raw_probe(&ctx, view, TAG_EXEC, va, 4), Some(off));
                assert_eq!(raw_probe(&ctx, view, TAG_WRITE, va, 4), None);
                assert_eq!(raw_probe(&ctx, view, TAG_READ, va + 0x1000, 4), None);
            }
        }
    }

    #[test]
    fn remote_invalidation_is_never_lost() {
        let (ram, ctx) = setup();
        let CpuContext { state, tlb } = &*ctx;
        let va = 0x0100_0000;
        map_l2(&ram, va, 0, DATA | AF | 2);
        let (published, done) = (AtomicU32::new(0), AtomicBool::new(false));
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut vm = vm(&ram, tlb);
                while !done.load(SeqCst) {
                    let floor = published.load(SeqCst);
                    let page = vm.fetch_address(state, va).unwrap();
                    let ceiling = published.load(SeqCst) + 1;
                    let n = (page - DATA) >> 12;
                    // The page number is the generation modulo 16.
                    assert!((floor..=ceiling).any(|g| g % 16 == n), "stale page {n}, generation {floor}");
                }
            });
            for g in 1..20_000 {
                put(&ram, L2, DATA + g % 16 * 0x1000 | AF | 2);
                tlb.maintain(if g % 2 == 0 { Maintenance::TlbMva(va) } else { Maintenance::TlbAll });
                published.store(g, SeqCst);
            }
            done.store(true, SeqCst);
        });
    }

    #[test]
    fn remote_code_marking_is_never_lost() {
        let (ram, ctx) = setup();
        let CpuContext { state, tlb } = &*ctx;
        let va = 0x0100_0000;
        map_l2(&ram, va, 0, DATA | AF | 2);
        // `phase` is odd while the page is marked and demoted.
        let (marked, phase, done) = (AtomicBool::new(false), AtomicU32::new(0), AtomicBool::new(false));
        std::thread::scope(|s| {
            s.spawn(|| {
                while !done.load(SeqCst) {
                    let before = phase.load(SeqCst);
                    let found = tlb.lookup(&ram, state, va, Write, true, |_| marked.load(SeqCst)).unwrap();
                    let fast = tlb.probe(va, 4, Write, true).is_some();
                    if before % 2 == 1 && phase.load(SeqCst) == before {
                        assert!(!fast && matches!(found, Location::Dram { code: true, .. }));
                    }
                }
            });
            for i in 0..20_000 {
                marked.store(true, SeqCst);
                tlb.demote_code_pages(|_| marked.load(SeqCst));
                phase.fetch_add(1, SeqCst);
                for _ in 0..50 { std::hint::spin_loop() }
                phase.fetch_add(1, SeqCst);
                marked.store(false, SeqCst);
                if i % 3 == 0 { tlb.maintain(Maintenance::TlbMva(va)) }
            }
            done.store(true, SeqCst);
        });
    }

    /// 16 processes that map the 256 pages at `CROWD` to a page of their own: ASID `n` to page `n`.
    const CROWD: u32 = 0x0100_0000;
    fn crowd(ram: &Ram, state: &mut CpuState) {
        for n in 0..16 {
            // TTBCR.N = 7: 128-byte tables, which cover 32 MiB.
            put(ram, L1 + n * 128 + (CROWD >> 20) * 4, L2 + n * 0x400 | 1);
            for i in 0..256 { put(ram, L2 + n * 0x400 + i * 4, DATA + n * 0x1000 | AF | NG | 2) }
        }
        state.cp15.ttbcr = 7;
    }
    fn enter(state: &mut CpuState, n: u32) {
        state.cp15.ttbr0 = L1 + n * 128;
        set_asid(state, n);
    }

    /// More processes than banks take turns while another core flushes everything: a bank that is
    /// being cleared must not be reused with entries left in it.
    #[test]
    fn a_bank_reused_during_a_remote_flush_is_empty() {
        let (ram, mut ctx) = setup();
        let CpuContext { state, tlb } = &mut *ctx;
        crowd(&ram, state);
        let (tlb, done) = (&*tlb, AtomicBool::new(false));
        std::thread::scope(|s| {
            s.spawn(|| while !done.load(SeqCst) { tlb.maintain(Maintenance::TlbAll) });
            let mut wrong = 0;
            for round in 0..40_000u32 {
                let n = round % 16;
                enter(state, n);
                let mut vm = vm(&ram, tlb);
                for i in (0..256).rev().step_by(5) {
                    wrong += (vm.read(state, CROWD + (i << 12), Size::Word, false) != Ok(0xda7a_0000 + n)) as u32;
                }
            }
            done.store(true, SeqCst);
            assert_eq!(wrong, 0, "reads that saw another process's page");
        });
    }

    /// An entry made during one flush must not escape the next one.
    #[test]
    fn a_fill_during_a_remote_flush_is_found_by_the_next_flush() {
        let (ram, mut ctx) = setup();
        let CpuContext { state, tlb } = &mut *ctx;
        crowd(&ram, state);
        let tlb = &*tlb;
        let read = |state: &CpuState, i: u32| assert!(vm(&ram, tlb).read(state, CROWD + (i << 12), Size::Word, false).is_ok());
        let (turn, ended) = (AtomicU32::new(0), AtomicU32::new(0));
        const ROUNDS: u32 = 10_000;
        std::thread::scope(|s| {
            s.spawn(|| for round in 1..=ROUNDS {
                while turn.load(SeqCst) != round { std::hint::spin_loop() }
                tlb.maintain(Maintenance::TlbAll);
                ended.store(round, SeqCst);
            });
            let mut escaped = 0;
            for round in 1..=ROUNDS {
                // Entries in all banks make the flush long; the last bank it comes to is active.
                for n in (0..BANKS as u32).rev() {
                    enter(state, n);
                    for i in (0..256).step_by(4) { read(state, i) }
                }
                turn.store(round, SeqCst);
                let mut i = 0;
                while ended.load(SeqCst) != round {
                    // One entry in each of the first groups. Without the old one the read makes a new one.
                    i = (i + GROUP as u32) % 128;
                    tlb.maintain(Maintenance::TlbMva(CROWD + (i << 12)));
                    read(state, i);
                }
                tlb.maintain(Maintenance::TlbAll);
                escaped += (0..256).filter(|i| tlb.probe(CROWD + (i << 12), 4, Read, true).is_some()).count();
            }
            assert_eq!(escaped, 0, "entries that survived a flush");
        });
    }

    /// Jumps are cached by the word `jump_space` returns, so two processes must never share one, even
    /// if another core removes the translations of one while this core leaves it.
    #[test]
    fn a_remote_removal_during_a_process_switch_keeps_jump_spaces_apart() {
        let (ram, mut ctx) = setup();
        let CpuContext { state, tlb } = &mut *ctx;
        crowd(&ram, state);
        let (tlb, done) = (&*tlb, AtomicBool::new(false));
        std::thread::scope(|s| {
            s.spawn(|| while !done.load(SeqCst) { tlb.maintain(Maintenance::TlbAsid(1)) });
            let mut owner = std::collections::HashMap::new();
            let mut shared = 0;
            for round in 0..400_000u32 {
                let n = 1 + round % 2;
                enter(state, n);
                tlb.lookup(&ram, state, CROWD, Fetch, true, |_| false).unwrap();
                shared += (*owner.entry(tlb.jump_space(CROWD, true).unwrap()).or_insert(n) != n) as u32;
            }
            done.store(true, SeqCst);
            assert_eq!(shared, 0, "jump spaces used by both processes");
        });
    }
}
