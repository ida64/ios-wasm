//! IOSurface planes that the GPU worker uses as textures and render targets.
//!
//! A plane is recorded as the list of its physical pages, taken from the page tables of the process
//! that registered it (its owner). Rendering goes back to guest memory only through a mapping whose
//! page tables still lead to exactly those pages: the guest reuses freed pages for anything, so a
//! write through an old list would corrupt it.
use crate::bus::{DRAM_BASE, Ram};
use crate::cpu::state::Cp15;
use crate::cpu::{Access, Fault, mmu};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

const PAGE: u32 = 4096;
/// Largest plane accepted.
pub const MAX_PLANE: u32 = 64 << 20;

pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }

/// Physical address (inside DRAM) of `va` with unprivileged permissions. `Ok(None)`: not DRAM.
pub(super) fn translate(ram: &Ram, space: &Cp15, va: u32, access: Access) -> Result<Option<u32>, Fault> {
    let pa = mmu::translate(ram, space, va, access, false)?.pa;
    Ok(mmu::dram_offset(ram, pa, 1).map(|off| DRAM_BASE + off))
}

/// Copies guest memory out, a word at a time where alignment allows.
pub(super) fn copy_from_ram(ram: &Ram, pa: u32, out: &mut [u8]) -> bool {
    let Some(off) = u32::try_from(out.len()).ok().and_then(|n| ram.offset(pa, n)) else { return false };
    if off % 4 != 0 { return ram.read(pa, out) }
    let words = out.len() / 4;
    // SAFETY: `offset` bounded the range, `off` is word aligned, and other threads use atomics too.
    let src = unsafe { std::slice::from_raw_parts(ram.base().add(off as usize).cast::<AtomicU32>(), words) };
    for (d, s) in out.chunks_exact_mut(4).zip(src) { d.copy_from_slice(&s.load(Relaxed).to_ne_bytes()) }
    ram.read(pa + words as u32 * 4, &mut out[words * 4..])
}
/// The reverse of [`copy_from_ram`].
pub(super) fn copy_to_ram(ram: &Ram, pa: u32, data: &[u8]) -> bool {
    let Some(off) = u32::try_from(data.len()).ok().and_then(|n| ram.offset(pa, n)) else { return false };
    if off % 4 != 0 { return ram.write(pa, data) }
    let words = data.len() / 4;
    // SAFETY: as in `copy_from_ram`.
    let dst = unsafe { std::slice::from_raw_parts(ram.base().add(off as usize).cast::<AtomicU32>(), words) };
    for (d, s) in dst.iter().zip(data.chunks_exact(4)) { d.store(u32::from_ne_bytes([s[0], s[1], s[2], s[3]]), Relaxed) }
    ram.write(pa + words as u32 * 4, &data[words * 4..])
}

/// Id-indexed storage. Ids are nonzero and change when an entry is reused.
pub(super) struct Table<T> { items: Vec<(u32, Option<T>)> }
impl<T> Table<T> {
    const BITS: u32 = 12;
    pub fn new() -> Self { Self { items: Vec::new() } }
    pub fn index(id: u32) -> usize { (id & ((1 << Self::BITS) - 1)) as usize }
    /// `make` receives the new id. `None` when the table is full.
    pub fn insert_with(&mut self, make: impl FnOnce(u32) -> T) -> Option<u32> {
        let index = match self.items.iter().position(|e| e.1.is_none()) {
            Some(i) => i,
            None if self.items.len() < 1 << Self::BITS => { self.items.push((0, None)); self.items.len() - 1 }
            None => return None,
        };
        let entry = &mut self.items[index];
        entry.0 = if entry.0 >= u32::MAX >> Self::BITS { 1 } else { entry.0 + 1 };
        let id = entry.0 << Self::BITS | index as u32;
        entry.1 = Some(make(id));
        Some(id)
    }
    pub fn get(&self, id: u32) -> Option<&T> {
        let (generation, item) = self.items.get(Self::index(id))?;
        if *generation == id >> Self::BITS { item.as_ref() } else { None }
    }
    pub fn at(&self, index: usize) -> Option<&T> { self.items.get(index)?.1.as_ref() }
    pub fn remove(&mut self, id: u32) -> Option<T> {
        self.get(id)?;
        self.items[Self::index(id)].1.take()
    }
    pub fn iter(&self) -> impl Iterator<Item = (u32, &T)> {
        self.items.iter().enumerate()
            .filter_map(|(i, (g, item))| item.as_ref().map(|t| (g << Self::BITS | i as u32, t)))
    }
}

/// A guest process, recognised by a random value in one of its wired pages. Page-table addresses
/// alone do not identify it: they change when the address space grows and are reused after exit.
pub struct Owner { id: u32, cookie_va: u32, cookie_pa: u32, nonce: [u8; 16], space: Mutex<Cp15> }

impl Owner {
    pub(super) fn new(id: u32, cookie_va: u32, cookie_pa: u32, nonce: [u8; 16], space: &Cp15) -> Self {
        Self { id, cookie_va, cookie_pa, nonce, space: Mutex::new(space.clone()) }
    }
    pub fn id(&self) -> u32 { self.id }
    /// Whether the process still exists: its wired page has not been reused.
    pub fn alive(&self, ram: &Ram) -> bool {
        let mut now = [0; 16];
        copy_from_ram(ram, self.cookie_pa, &mut now) && now == self.nonce
    }
    /// Whether `space` is the address space of this process.
    pub(super) fn matches(&self, ram: &Ram, space: &Cp15) -> bool {
        self.alive(ram) && translate(ram, space, self.cookie_va, Access::Read) == Ok(Some(self.cookie_pa))
    }
    /// Remembers the current page tables after `matches` accepted them.
    pub(super) fn refresh(&self, space: &Cp15) {
        let mut mine = lock(&self.space);
        if mine.ttbr0 != space.ttbr0 { *mine = space.clone() }
    }
    fn space(&self) -> Cp15 { lock(&self.space).clone() }
}

/// Geometry of a plane. Width and height count blocks for compressed formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plane {
    pub io_surface: u32, pub plane: u32,
    pub width: u32, pub height: u32, pub bytes_per_row: u32,
    pub pixel_format: u32, pub bytes_per_element: u32,
}
impl Plane {
    fn row_bytes(&self) -> u32 { self.width * self.bytes_per_element }
    /// Bytes from the first to the last pixel, or `None` if the geometry is invalid or too large.
    fn extent(&self) -> Option<u32> {
        let row = self.width.checked_mul(self.bytes_per_element)?;
        if row == 0 || self.height == 0 || row > self.bytes_per_row { return None }
        let n = self.bytes_per_row.checked_mul(self.height - 1)?.checked_add(row)?;
        (n <= MAX_PLANE).then_some(n)
    }
}

/// Where and how a process mapped a plane.
#[derive(Clone, Copy, Debug)]
pub struct Place { pub va: u32, pub bytes: u32, pub read_only: bool }

#[derive(Debug, PartialEq, Eq)]
pub enum RegisterError {
    /// The guest must take this abort and retry.
    Fault(Fault),
    Invalid,
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Written {
    Done,
    /// No mapping leads to the recorded pages any more (or not for writing); the rest was not written.
    Stale,
    /// No such surface, or rows outside it.
    Unknown,
}

struct Mapping { owner: Arc<Owner>, va: u32, read_only: bool, count: u32, retired: bool }

#[derive(Default)]
struct State {
    mappings: Vec<Mapping>,
    /// Rows `[start, end)` that are newer in guest memory than in the texture.
    dirty: (u32, u32),
    seed: Option<u32>,
    /// Version of the newest rendering, and of the newest one that is in guest memory.
    version: u32, written: u32,
    /// A device has asked for the write-back of this version.
    requested: u32,
    /// The memory belongs to another surface now.
    stale: bool,
}

struct Surface {
    plane: Plane,
    /// Offset of the first pixel in `pages[0]`.
    first: u32,
    extent: u32,
    pages: Box<[u32]>,
    state: Mutex<State>,
}
impl Surface {
    /// Bytes `[start, end)` of `pages[index]` that belong to the plane.
    fn part(&self, index: usize) -> (u32, u32) {
        let at = index as u32 * PAGE;
        (self.first.saturating_sub(at), (self.first + self.extent - at).min(PAGE))
    }
    /// The plane's bytes among `[start, end)` of the physical page `page`: plane offset and count.
    fn within(&self, page: u32, start: u32, end: u32) -> Option<(u32, u32)> {
        let index = self.pages.iter().position(|p| *p == page)?;
        let (from, to) = self.part(index);
        let (from, to) = (from.max(start), to.min(end));
        (from < to).then(|| (index as u32 * PAGE + from - self.first, to - from))
    }
    /// Whether the plane begins or ends on this page. Only such pages can hold several IOSurfaces.
    fn has_edge(&self, page: u32) -> bool { self.pages.first() == Some(&page) || self.pages.last() == Some(&page) }
    /// Bytes of plane data in rows `[first, first + count)`, as a range of plane offsets.
    fn byte_range(&self, first: u32, count: u32) -> Option<(u32, u32)> {
        if count == 0 || first.checked_add(count)? > self.plane.height { return None }
        let start = first * self.plane.bytes_per_row;
        Some((start, start + (count - 1) * self.plane.bytes_per_row + self.plane.row_bytes()))
    }
    fn add_dirty(&self, state: &mut State, first: u32, end: u32) {
        let end = end.min(self.plane.height);
        if first >= end { return }
        state.dirty = if state.dirty.0 == state.dirty.1 { (first, end) }
            else { (state.dirty.0.min(first), state.dirty.1.max(end)) };
    }
}

struct Inner {
    table: Table<Arc<Surface>>,
    /// For each DRAM page, 1 + table index of a surface on it: the one registered last. IOSurfaces of
    /// memory that a process allocated itself can share the pages where they begin and end.
    by_page: Box<[u16]>,
}
impl Inner {
    fn slot(page: u32) -> usize { ((page - DRAM_BASE) / PAGE) as usize }
    /// The surfaces that may have bytes on a page.
    fn on_page(&self, page: u32) -> impl Iterator<Item = (u32, &Arc<Surface>)> {
        let io_surface = self.by_page.get(Self::slot(page)).and_then(|i| i.checked_sub(1))
            .and_then(|i| self.table.at(i as usize)).map(|s| s.plane.io_surface);
        io_surface.into_iter().flat_map(move |io| self.table.iter().filter(move |(_, s)| s.plane.io_surface == io || s.has_edge(page)))
    }
}

/// All registered planes. Shared by the vCPUs, the devices and the GPU worker.
pub struct SurfaceTable { inner: Mutex<Inner> }

impl SurfaceTable {
    pub fn new(ram: &Ram) -> Self {
        let pages = ram.size().div_ceil(PAGE) as usize;
        Self { inner: Mutex::new(Inner { table: Table::new(), by_page: vec![0; pages].into() }) }
    }
    fn get(&self, id: u32) -> Option<Arc<Surface>> { lock(&self.inner).table.get(id).cloned() }

    /// Records a plane mapped by `owner`, whose current page tables are `space`. Returns its id and
    /// whether it is new; a known plane only gains a mapping.
    pub fn register(&self, ram: &Ram, owner: &Arc<Owner>, space: &Cp15, plane: Plane, place: Place) -> Result<(u32, bool), RegisterError> {
        let extent = plane.extent().filter(|n| *n <= place.bytes).ok_or(RegisterError::Invalid)?;
        let last = place.va.checked_add(extent - 1).ok_or(RegisterError::Invalid)?;
        let access = if place.read_only { Access::Read } else { Access::Write };
        let base = place.va & !(PAGE - 1);
        let mut pages = Vec::with_capacity(((last - base) / PAGE + 1) as usize);
        for i in 0..=(last - base) / PAGE {
            let pa = translate(ram, space, base + i * PAGE, access).map_err(RegisterError::Fault)?;
            pages.push(pa.filter(|pa| ram.offset(*pa, PAGE).is_some()).ok_or(RegisterError::Invalid)?);
        }
        let mapping = Mapping { owner: owner.clone(), va: place.va, read_only: place.read_only, count: 1, retired: false };

        let inner = &mut *lock(&self.inner);
        let first = place.va - base;
        let known = inner.table.iter().find(|(_, s)| {
            s.plane == plane && s.first == first && *s.pages == *pages && !lock(&s.state).stale
        });
        if let Some((id, surface)) = known {
            let mappings = &mut lock(&surface.state).mappings;
            let same = |m: &&mut Mapping| Arc::ptr_eq(&m.owner, owner) && m.va == place.va && m.read_only == place.read_only && !m.retired;
            match mappings.iter_mut().find(same) {
                Some(m) => m.count = m.count.checked_add(1).ok_or(RegisterError::Full)?,
                None => mappings.push(mapping),
            }
            return Ok((id, false));
        }
        let state = State { mappings: vec![mapping], dirty: (0, plane.height), ..State::default() };
        let surface = Arc::new(Surface { plane, first, extent, pages: pages.into(), state: Mutex::new(state) });
        // Whatever else is registered on the same bytes has lost them, unless it is another plane of the
        // same IOSurface.
        for (i, page) in surface.pages.iter().enumerate() {
            let (start, end) = surface.part(i);
            let lost = |s: &Surface| {
                (s.plane.io_surface != plane.io_surface || s.plane.plane == plane.plane)
                    && !lock(&s.state).stale && s.within(*page, start, end).is_some()
            };
            while let Some(io_surface) = inner.on_page(*page).find(|(_, s)| lost(s)).map(|(_, s)| s.plane.io_surface) {
                for (_, s) in inner.table.iter().filter(|(_, s)| s.plane.io_surface == io_surface) { lock(&s.state).stale = true }
            }
        }
        let id = inner.table.insert_with(|_| surface.clone()).ok_or(RegisterError::Full)?;
        for page in &surface.pages { inner.by_page[Inner::slot(*page)] = Table::<Arc<Surface>>::index(id) as u16 + 1 }
        Ok((id, true))
    }

    /// Whether `owner` has registered this surface.
    pub fn mapped_by(&self, id: u32, owner: u32) -> bool {
        self.get(id).is_some_and(|s| lock(&s.state).mappings.iter().any(|m| m.owner.id == owner && !m.retired))
    }
    /// Removes one registration by `owner`. Returns true if it was the last one of the surface, which
    /// is then forgotten. Waits for a write-back in progress.
    pub fn detach(&self, id: u32, owner: u32) -> bool {
        let inner = &mut *lock(&self.inner);
        let Some(surface) = inner.table.get(id).cloned() else { return false };
        let mut state = lock(&surface.state);
        let Some(i) = state.mappings.iter().position(|m| m.owner.id == owner) else { return false };
        state.mappings[i].count -= 1;
        if state.mappings[i].count == 0 { state.mappings.swap_remove(i); }
        if !state.mappings.is_empty() { return false }
        let mark = |id| Table::<Arc<Surface>>::index(id) as u16 + 1;
        inner.table.remove(id);
        for page in &surface.pages {
            if inner.by_page[Inner::slot(*page)] != mark(id) { continue }
            let other = surface.has_edge(*page).then(|| inner.table.iter().find(|(_, s)| s.has_edge(*page) && !lock(&s.state).stale)).flatten();
            inner.by_page[Inner::slot(*page)] = other.map_or(0, |(id, _)| mark(id));
        }
        true
    }
    /// For a process that is gone: picks one of its mappings, which a single `detach` then removes.
    pub(super) fn retire(&self, owner: u32) -> Option<u32> {
        lock(&self.inner).table.iter().find_map(|(id, s)| {
            let mut state = lock(&s.state);
            let m = state.mappings.iter_mut().find(|m| m.owner.id == owner && !m.retired)?;
            (m.count, m.retired) = (1, true);
            Some(id)
        })
    }

    /// The CPU changed `count` rows; `seed` is the IOSurface seed after the change.
    pub fn invalidate(&self, id: u32, seed: u32, first: u32, count: u32) {
        let Some(surface) = self.get(id) else { return };
        let mut state = lock(&surface.state);
        if state.seed.replace(seed) != Some(seed) { surface.add_dirty(&mut state, first, first.saturating_add(count)) }
    }
    /// The surface that contains physical address `pa`, and the byte offset in its plane.
    pub fn find(&self, pa: u32) -> Option<(u32, u32)> {
        let (page, at) = (pa & !(PAGE - 1), pa % PAGE);
        if page < DRAM_BASE { return None }
        lock(&self.inner).on_page(page).find_map(|(id, s)| {
            let (off, _) = s.within(page, at, at + 1)?;
            (!lock(&s.state).stale).then_some((id, off))
        })
    }
    /// Calls `f` for every page-sized or smaller piece of a surface in a physical range, with its
    /// plane offset and length.
    fn for_range(&self, pa: u32, len: u32, mut f: impl FnMut(u32, &Surface, u32, u32)) {
        let end = (pa as u64 + len as u64).min(DRAM_BASE as u64 + lock(&self.inner).by_page.len() as u64 * PAGE as u64);
        let mut at = pa.max(DRAM_BASE) as u64;
        while at < end {
            let (page, start) = (at as u32 & !(PAGE - 1), at as u32 % PAGE);
            let n = ((PAGE - start) as u64).min(end - at);
            // `f` may lock the table.
            let pieces: Vec<_> = lock(&self.inner).on_page(page).filter_map(|(id, s)| {
                let (off, n) = s.within(page, start, start + n as u32)?;
                (!lock(&s.state).stale).then(|| (id, s.clone(), off, n))
            }).collect();
            for (id, s, off, n) in pieces { f(id, &s, off, n) }
            at += n;
        }
    }
    /// A device wrote guest memory: affected rows must be uploaded again.
    pub fn device_wrote(&self, pa: u32, len: u32) {
        self.for_range(pa, len, |_, s, off, n| {
            s.add_dirty(&mut lock(&s.state), off / s.plane.bytes_per_row, (off + n - 1) / s.plane.bytes_per_row + 1);
        });
    }
    /// A device is about to read guest memory. `request` is called once per surface and version whose
    /// rendering is not there yet. Returns true when nothing is outstanding.
    pub(super) fn device_reads(&self, pa: u32, len: u32, mut request: impl FnMut(u32) -> bool) -> bool {
        let mut ready = true;
        self.for_range(pa, len, |id, s, _, _| {
            let mut state = lock(&s.state);
            if state.stale || state.version == state.written { return }
            ready = false;
            if state.requested != state.version && request(id) { state.requested = state.version }
        });
        ready
    }

    pub fn plane(&self, id: u32) -> Option<Plane> { self.get(id).map(|s| s.plane) }
    /// Rows `(first, count)` to upload before the texture is used; they count as uploaded afterwards.
    pub fn take_dirty(&self, id: u32) -> Option<(u32, u32)> {
        let surface = self.get(id)?;
        let (start, end) = std::mem::take(&mut lock(&surface.state).dirty);
        (end > start).then_some((start, end - start))
    }
    /// Copies whole rows, `bytes_per_row` apart, into `out`, whose length selects how many. The
    /// padding after the last pixel of the last row is left alone.
    pub fn read_rows(&self, ram: &Ram, id: u32, first: u32, out: &mut [u8]) -> bool {
        let Some(surface) = self.get(id) else { return false };
        let Some((start, end)) = rows(&surface, first, out.len()) else { return false };
        if lock(&surface.state).stale { return false }
        let mut at = start;
        while at < end {
            let pos = surface.first + at;
            let n = (PAGE - pos % PAGE).min(end - at);
            let piece = &mut out[(at - start) as usize..(at - start + n) as usize];
            if !copy_from_ram(ram, surface.pages[(pos / PAGE) as usize] + pos % PAGE, piece) { return false }
            at += n;
        }
        true
    }
    /// The GPU has drawn on the texture. Returns the version of the image, never 0.
    pub fn mark_rendered(&self, id: u32) -> u32 {
        let Some(surface) = self.get(id) else { return 0 };
        let mut state = lock(&surface.state);
        state.version = state.version.checked_add(1).unwrap_or(1);
        state.version
    }
    /// Whether the texture is newer than guest memory.
    pub fn rendered(&self, id: u32) -> bool {
        self.get(id).is_some_and(|s| { let state = lock(&s.state); state.version != state.written })
    }
    /// Writes rows (laid out as by `read_rows`) to guest memory, if they still belong to an owner.
    /// `version` is the version of the image with the last part of it and 0 with earlier parts.
    pub fn write_rows(&self, ram: &Ram, id: u32, first: u32, data: &[u8], version: u32) -> Written {
        let Some(surface) = self.get(id) else { return Written::Unknown };
        let Some((start, end)) = rows(&surface, first, data.len()) else { return Written::Unknown };
        // Held throughout, so that `detach` cannot finish while pages are being written.
        let mut state = lock(&surface.state);
        if state.stale { return Written::Stale }
        let page_of = |at: u32| (surface.first + at) / PAGE;
        let pages = page_of(start)..=page_of(end - 1);
        let Some((mapping, space)) = state.mappings.iter().filter(|m| !m.read_only && !m.retired).find_map(|m| {
            let space = m.owner.space();
            let owned = m.owner.matches(ram, &space) && pages.clone().all(|p| page_is_mapped(ram, &space, m, &surface, p));
            owned.then_some((m, space))
        }) else { return Written::Stale };
        let (row, stride) = (surface.plane.row_bytes(), surface.plane.bytes_per_row);
        let (mut at, mut checked) = (start, u32::MAX);
        while at < end {
            if at % stride >= row { at += stride - at % stride; continue }
            let pos = surface.first + at;
            // Another vCPU can change the mapping at any time, so check each page just before use.
            if checked != pos / PAGE {
                checked = pos / PAGE;
                if !page_is_mapped(ram, &space, mapping, &surface, checked) { return Written::Stale }
            }
            let left_in_row = if row == stride { end - at } else { row - at % stride };
            let n = (PAGE - pos % PAGE).min(left_in_row);
            let piece = &data[(at - start) as usize..(at - start + n) as usize];
            if !copy_to_ram(ram, surface.pages[checked as usize] + pos % PAGE, piece) { return Written::Stale }
            at += n;
        }
        if version != 0 { state.written = version }
        Written::Done
    }
}

/// Plane byte range of `len` bytes of rows starting at row `first`.
fn rows(surface: &Surface, first: u32, len: usize) -> Option<(u32, u32)> {
    let stride = surface.plane.bytes_per_row;
    let len = u32::try_from(len).ok()?;
    if len % stride != 0 { return None }
    surface.byte_range(first, len / stride)
}
/// Whether page `index` of the plane is still where it was recorded, with user write permission.
fn page_is_mapped(ram: &Ram, space: &Cp15, m: &Mapping, surface: &Surface, index: u32) -> bool {
    let va = (m.va & !(PAGE - 1)) + index * PAGE;
    translate(ram, space, va, Access::Write) == Ok(Some(surface.pages[index as usize]))
}

/// A guest with two-level page tables, for the tests here and in `protocol`.
#[cfg(test)]
pub(super) mod testing {
    use super::*;
    /// Page tables occupy DRAM from offset 0; pages for `map` should be taken from 1 MiB up.
    pub const L1: u32 = DRAM_BASE;
    pub const L1_B: u32 = DRAM_BASE + 0x4000;
    pub fn space(ttbr0: u32) -> Cp15 { Cp15 { sctlr: 1, ttbr0, dacr: 1, ..Cp15::default() } }
    /// Maps one small page, user read/write or read-only. All address spaces have their level 2
    /// tables at a distance of 64 KiB from each other, one table per MiB for VA below 16 MiB.
    pub fn map(ram: &Ram, ttbr0: u32, va: u32, pa: u32, writable: bool) {
        assert!(va < 16 << 20);
        let l2 = DRAM_BASE + 0x1_0000 + (ttbr0 - L1) / 0x4000 * 0x1_0000 + (va >> 20) * 0x400;
        assert!(ram.write_u32(ttbr0 + (va >> 20) * 4, l2 | 1));
        assert!(ram.write_u32(l2 + (va >> 12 & 0xff) * 4, pa | if writable { 0x32 } else { 0x22 }));
    }
    pub fn unmap(ram: &Ram, ttbr0: u32, va: u32) {
        let l2 = DRAM_BASE + 0x1_0000 + (ttbr0 - L1) / 0x4000 * 0x1_0000 + (va >> 20) * 0x400;
        assert!(ram.write_u32(l2 + (va >> 12 & 0xff) * 4, 0));
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;

    const COOKIE: u32 = 0x50_0000;
    fn page(n: u32) -> u32 { DRAM_BASE + 0x10_0000 + n * PAGE }
    fn owner(ram: &Ram, id: u32, ttbr0: u32) -> Arc<Owner> {
        let pa = page(200 + id);
        map(ram, ttbr0, COOKIE, pa, true);
        assert!(ram.write(pa, &[id as u8; 16]));
        Arc::new(Owner::new(id, COOKIE, pa, [id as u8; 16], &space(ttbr0)))
    }
    fn plane(io_surface: u32) -> Plane {
        Plane { io_surface, plane: 0, width: 500, height: 4, bytes_per_row: 2048, pixel_format: 0x4247_5241, bytes_per_element: 4 }
    }
    const PLACE: Place = Place { va: 0x20_0000, bytes: 8192, read_only: false };
    /// Two physically scattered pages at `PLACE`, registered by owner 1.
    fn setup() -> (Ram, SurfaceTable, Arc<Owner>, u32) {
        let ram = Ram::new(4 << 20);
        let own = owner(&ram, 1, L1);
        map(&ram, L1, 0x20_0000, page(9), true);
        map(&ram, L1, 0x20_1000, page(3), true);
        let table = SurfaceTable::new(&ram);
        let (id, new) = table.register(&ram, &own, &space(L1), plane(7), PLACE).unwrap();
        assert!(new);
        (ram, table, own, id)
    }

    #[test]
    fn rows_are_gathered_and_scattered_over_physical_pages() {
        let (ram, table, _own, id) = setup();
        assert!(ram.write(page(9) + 2048, &[1; 2048]) && ram.write(page(3), &[2; 2048]));
        let mut out = vec![0; 4096];
        assert!(table.read_rows(&ram, id, 1, &mut out));
        assert_eq!((out[0], out[2047], out[2048], out[4095]), (1, 1, 2, 0));
        let version = table.mark_rendered(id);
        assert!(table.rendered(id));
        assert_eq!(table.write_rows(&ram, id, 1, &[5; 4096], version), Written::Done);
        assert!(!table.rendered(id));
        // Only pixels are written, not the padding between rows.
        let mut row = [0; 2048];
        assert!(ram.read(page(3), &mut row));
        assert_eq!((row[1999], row[2000], row[2047]), (5, 2, 2));
    }
    #[test]
    fn pages_that_changed_owner_are_never_written() {
        let (ram, table, _own, id) = setup();
        let version = table.mark_rendered(id);
        // The process unmapped the second page and the kernel gave it to someone else.
        map(&ram, L1, 0x20_1000, page(50), true);
        assert!(ram.write(page(3), &[0xee; 4096]));
        assert_eq!(table.write_rows(&ram, id, 0, &[5; 8192], version), Written::Stale);
        let mut now = [0; 4096];
        for pa in [page(3), page(50), page(9)] {
            assert!(ram.read(pa, &mut now));
            assert_eq!(now, if pa == page(3) { [0xee; 4096] } else { [0; 4096] });
        }
        assert!(table.rendered(id));
        unmap(&ram, L1, 0x20_1000);
        assert_eq!(table.write_rows(&ram, id, 0, &[5; 8192], version), Written::Stale);
        map(&ram, L1, 0x20_1000, page(3), false);
        assert_eq!(table.write_rows(&ram, id, 0, &[5; 8192], version), Written::Stale);
        map(&ram, L1, 0x20_1000, page(3), true);
        assert_eq!(table.write_rows(&ram, id, 0, &[5; 8192], version), Written::Done);
    }
    #[test]
    fn a_reused_page_table_does_not_stand_in_for_a_dead_process() {
        let (ram, table, own, id) = setup();
        // Same page tables and even the same mapping, but the cookie page was reused.
        assert!(ram.write(page(201), &[0; 16]));
        assert!(!own.alive(&ram));
        assert_eq!(table.write_rows(&ram, id, 0, &[5; 8192], 1), Written::Stale);
    }
    #[test]
    fn two_processes_share_one_surface_until_both_leave() {
        let (ram, table, _own, id) = setup();
        let other = owner(&ram, 2, L1_B);
        map(&ram, L1_B, 0x30_0000, page(9), true);
        map(&ram, L1_B, 0x30_1000, page(3), true);
        let place = Place { va: 0x30_0000, ..PLACE };
        assert_eq!(table.register(&ram, &other, &space(L1_B), plane(7), place), Ok((id, false)));
        unmap(&ram, L1, 0x20_0000);
        assert_eq!(table.write_rows(&ram, id, 0, &[5; 8192], 1), Written::Done);
        assert!(!table.detach(id, 1) && !table.mapped_by(id, 1) && table.mapped_by(id, 2));
        assert_eq!(table.find(page(3)), Some((id, 4096)));
        assert!(table.detach(id, 2) && !table.detach(id, 2));
        assert_eq!(table.find(page(3)), None);
        assert_eq!(table.write_rows(&ram, id, 0, &[5; 8192], 1), Written::Unknown);
    }
    #[test]
    fn a_new_surface_on_the_same_pages_replaces_the_old_one() {
        let (ram, table, own, id) = setup();
        let second = Place { va: 0x20_1000, bytes: 4096, ..PLACE };
        let (new, _) = table.register(&ram, &own, &space(L1), Plane { height: 2, ..plane(8) }, second).unwrap();
        assert_eq!(table.write_rows(&ram, id, 0, &[5; 8192], 1), Written::Stale);
        assert!(!table.read_rows(&ram, id, 0, &mut [0; 2048]));
        assert_eq!(table.find(page(3)), Some((new, 0)));
        // Another plane of the same IOSurface does not.
        let (_, _) = table.register(&ram, &own, &space(L1), Plane { plane: 1, height: 1, ..plane(8) }, second).unwrap();
        assert_eq!(table.write_rows(&ram, new, 0, &[5; 4096], 1), Written::Done);
    }
    /// Two images of one and a half pages each, one after the other, so that both own half of the middle page.
    fn neighbours() -> (Ram, SurfaceTable, Arc<Owner>, [u32; 2]) {
        let ram = Ram::new(4 << 20);
        let own = owner(&ram, 1, L1);
        for i in 0..3 { map(&ram, L1, 0x20_0000 + i * PAGE, page(9 - i), true) }
        let table = SurfaceTable::new(&ram);
        let ids = [(1, 0x20_0000), (2, 0x20_1800)].map(|(io, va)| {
            table.register(&ram, &own, &space(L1), Plane { width: 512, height: 3, ..plane(io) }, Place { va, bytes: 3 * 2048, read_only: false }).unwrap().0
        });
        (ram, table, own, ids)
    }
    #[test]
    fn images_that_share_a_page_but_no_bytes_leave_each_other_alone() {
        let (ram, table, _own, [left, right]) = neighbours();
        assert!(ram.write(page(8), &[1; 2048]) && ram.write(page(8) + 2048, &[2; 2048]));
        let mut row = [0; 2048];
        assert!(table.read_rows(&ram, left, 2, &mut row) && row == [1; 2048]);
        assert!(table.read_rows(&ram, right, 0, &mut row) && row == [2; 2048]);
        assert_eq!([0, 2047, 2048].map(|at| table.find(page(8) + at)), [Some((left, 4096)), Some((left, 6143)), Some((right, 0))]);
        for id in [left, right] { assert_eq!(table.take_dirty(id), Some((0, 3))) }
        table.device_wrote(page(8), PAGE);
        assert_eq!((table.take_dirty(left), table.take_dirty(right)), (Some((2, 1)), Some((0, 1))));
        // The page still leads to the one that stays.
        assert!(table.detach(right, 1));
        assert_eq!([0, 2048].map(|at| table.find(page(8) + at)), [Some((left, 4096)), None]);
    }
    #[test]
    fn only_the_image_whose_bytes_are_reused_is_lost() {
        let (ram, table, own, [left, right]) = neighbours();
        let place = Place { va: 0x20_1000, bytes: 2048, read_only: false };
        let (new, _) = table.register(&ram, &own, &space(L1), Plane { height: 1, ..plane(3) }, place).unwrap();
        let mut row = [0; 2048];
        assert_eq!([left, right, new].map(|id| table.read_rows(&ram, id, 0, &mut row)), [false, true, true]);
    }
    #[test]
    fn dirty_rows_come_from_seeds_and_device_writes() {
        let (ram, table, _own, id) = setup();
        assert_eq!(table.take_dirty(id), Some((0, 4)));
        assert_eq!(table.take_dirty(id), None);
        table.invalidate(id, 1, 1, u32::MAX);
        assert_eq!(table.take_dirty(id), Some((1, 3)));
        table.invalidate(id, 1, 0, u32::MAX);
        assert_eq!(table.take_dirty(id), None);
        table.device_wrote(page(3) + 2040, 16);
        assert_eq!(table.take_dirty(id), Some((2, 2)));
        table.device_wrote(u32::MAX - 4, u32::MAX);
        table.device_wrote(0, u32::MAX);
        assert_eq!(table.take_dirty(id), Some((0, 4)));
        table.mark_rendered(id);
        let mut asked = 0;
        for _ in 0..3 { assert!(!table.device_reads(page(9), 4096, |_| { asked += 1; true })) }
        assert_eq!(asked, 1);
        assert_eq!(table.write_rows(&ram, id, 0, &[5; 8192], 1), Written::Done);
        assert!(table.device_reads(page(9), 4096, |_| true));
    }
    #[test]
    fn hostile_geometry_is_refused() {
        let (ram, table, own, _) = setup();
        let bad = [
            Plane { width: u32::MAX, ..plane(1) }, Plane { height: 0, ..plane(1) }, Plane { height: u32::MAX, ..plane(1) },
            Plane { bytes_per_row: 1, ..plane(1) }, Plane { bytes_per_row: 0, ..plane(1) }, Plane { bytes_per_element: 0, ..plane(1) },
            Plane { height: 5, ..plane(1) },
        ];
        for plane in bad { assert_eq!(table.register(&ram, &own, &space(L1), plane, PLACE), Err(RegisterError::Invalid)) }
        let high = Place { va: 0xffff_f000, ..PLACE };
        assert_eq!(table.register(&ram, &own, &space(L1), plane(1), high), Err(RegisterError::Invalid));
        let unmapped = Place { va: 0x20_1000, ..PLACE };
        assert!(matches!(table.register(&ram, &own, &space(L1), plane(1), unmapped),
            Err(RegisterError::Fault(f)) if f.far == 0x20_2000 && f.access == Access::Write));
    }
}
