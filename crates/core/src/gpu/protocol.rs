//! Guest side of the GL ES bridge: decodes hypercalls and queues them for the GPU worker.
//! The protocol is specified in docs/gles-protocol.md; section numbers below refer to it.
//!
//! Locking: `Gl::inner` makes the vCPUs one producer. It is taken before any lock of the surface
//! table and is never held while waiting for the GPU worker.
use super::surface::{Owner, Place, Plane, RegisterError, SurfaceTable, Table, copy_from_ram, copy_to_ram, lock, translate};
use crate::bus::Ram;
use crate::cpu::state::Cp15;
use crate::cpu::{Access, CpuState, Fault};
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::sync::atomic::{AtomicU32, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex};

/// Statuses returned in r0 (section 2).
pub mod status {
    pub const DONE: u32 = 0;
    pub const AGAIN: u32 = 1;
    pub const BAD_OP: u32 = 0xffff_ffff;
    pub const BAD_ARGS: u32 = 0xffff_fffe;
    pub const BAD_CONTEXT: u32 = 0xffff_fffd;
    pub const TOO_LARGE: u32 = 0xffff_fffc;
    pub const BAD_SURFACE: u32 = 0xffff_fffb;
    pub const LOST: u32 = 0xffff_fffa;
    pub const NO_RESOURCES: u32 = 0xffff_fff9;
}
use status::*;

/// Input or output bytes of one call.
pub const MAX_PAYLOAD: u32 = 8 << 20;
/// Ring size for a real machine; it must hold two of the largest records.
pub const RING_WORDS: u32 = 1 << 23;
/// Length word that marks an offset into a buffer object.
pub const BUFFER_OFFSET: u32 = u32::MAX;
/// Operation number of padding records.
pub const PADDING: u32 = 0xffff;

const MAGIC: u32 = 0x4732_344e;
const VERSION: u32 = 1;
const CALL_HEADER: u32 = 3;
const MAX_CALL_WORDS: u32 = 1 << 16;
const MAX_ARGS: usize = 16;
const RECORD_HEADER: u32 = 6;
/// A batch is interrupted after this much payload, to bound the time without interrupts.
const BATCH_BYTES: u32 = 1 << 20;
const WAIT_NS: u64 = 1_000_000;
/// Failed attempts to get a reply slot (one per `WAIT_NS`) before an uncollected answer is dropped.
const STARVED: u32 = 1000;

/// How a vCPU thread sleeps on a word that the GPU worker changes, and wakes the worker.
pub trait Park: Send + Sync {
    /// Returns when `word` no longer holds `expected`, after `max_ns`, or spuriously.
    fn wait(&self, word: &AtomicU32, expected: u32, max_ns: u64);
    fn wake(&self, word: &AtomicU32);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode { Async, Sync, Host, Batch, Local }

/// Operations the host treats specially; everything else is only copied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Plain, Attach, SharegroupCreate, SharegroupDestroy, ContextCreate, ContextDestroy,
    SurfaceCreate, SurfaceDestroy, SurfaceInvalidate, SurfaceUse, SurfaceFlush, TexImageSurface, Log,
}

/// One line of guest/gles/ops.txt.
#[derive(Clone, Copy, Debug)]
pub struct Op { pub name: &'static str, pub args: &'static str, pub mode: Mode, words: u32, kind: Kind }

/// The operation list, indexed by operation number.
pub fn operations() -> Vec<Op> {
    include_str!("../../../../guest/gles/ops.txt").lines().map(|line| {
        let mut fields = line.split(' ');
        let mut next = || fields.next().unwrap_or("");
        let (name, args, mode) = (next(), next().trim_matches('-'), next());
        let mode = match mode {
            "async" => Mode::Async, "sync" => Mode::Sync, "host" => Mode::Host, "batch" => Mode::Batch,
            "local" => Mode::Local, _ => panic!("ops.txt: bad line {line:?}"),
        };
        let kind = match name {
            "n42Attach" => Kind::Attach,
            "n42SharegroupCreate" => Kind::SharegroupCreate,
            "n42SharegroupDestroy" => Kind::SharegroupDestroy,
            "n42ContextCreate" => Kind::ContextCreate,
            "n42ContextDestroy" => Kind::ContextDestroy,
            "n42SurfaceCreate" => Kind::SurfaceCreate,
            "n42SurfaceDestroy" => Kind::SurfaceDestroy,
            "n42SurfaceInvalidate" => Kind::SurfaceInvalidate,
            "n42SurfaceFlush" => Kind::SurfaceFlush,
            "n42SurfaceSync" | "n42Present" => Kind::SurfaceUse,
            "n42TexImageSurface" => Kind::TexImageSurface,
            "n42Log" => Kind::Log,
            _ => Kind::Plain,
        };
        let words = args.bytes().map(|c| if c == b'u' || c == b'f' { 1 } else { 2 }).sum();
        Op { name, args, mode, words, kind }
    }).collect()
}

const SLOTS: u32 = 64;
const SLOT_BASE: u32 = 4096;
const SLOT_STRIDE: u32 = 4096;
const SLOT_DATA: u32 = 64;
const BULK_BASE: u32 = SLOT_BASE + SLOTS * SLOT_STRIDE;
const RING_BASE: u32 = BULK_BASE + MAX_PAYLOAD;
const GPU_STATE: u32 = 0x1c;
const HEAD: u32 = 0x40;
const TAIL: u32 = 0x80;
const GPU_FAILED: u32 = 2;
/// Reply slot states.
const WAITING: u32 = 1;
const SUCCEEDED: u32 = 2;

/// The memory shared with the GPU worker (section 8).
pub struct Arena { base: *mut u8, layout: Layout, ring_words: u32 }
// SAFETY: control words are only accessed as atomics; payload ranges belong to one side at a time,
// which HEAD, TAIL and the slot states hand over with release/acquire ordering.
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    fn new(ring_words: u32) -> Self {
        assert!(ring_words.is_power_of_two() && (64..=1 << 26).contains(&ring_words));
        let layout = Layout::from_size_align(RING_BASE as usize + ring_words as usize * 4, 4096).unwrap();
        // SAFETY: the layout is not zero sized.
        let base = unsafe { alloc_zeroed(layout) };
        if base.is_null() { handle_alloc_error(layout) }
        let arena = Self { base, layout, ring_words };
        for (i, v) in [MAGIC, VERSION, ring_words, RING_BASE, SLOTS, SLOT_BASE, SLOT_STRIDE].into_iter().enumerate() {
            arena.word(i as u32 * 4).store(v, Relaxed);
        }
        arena
    }
    /// Host address of offset 0, for the GPU worker.
    pub fn base(&self) -> *mut u8 { self.base }
    fn word(&self, offset: u32) -> &AtomicU32 {
        assert!(offset % 4 == 0 && (offset as usize) < self.layout.size());
        // SAFETY: aligned and inside the allocation, which lives as long as `self`.
        unsafe { AtomicU32::from_ptr(self.base.add(offset as usize).cast()) }
    }
    /// # Safety
    /// The range must currently belong to the caller, and to nobody else.
    #[allow(clippy::mut_from_ref)]
    unsafe fn bytes(&self, offset: u32, len: u32) -> &mut [u8] {
        assert!(offset as usize + len as usize <= self.layout.size());
        // SAFETY: inside the allocation; exclusivity is the caller's promise.
        unsafe { std::slice::from_raw_parts_mut(self.base.add(offset as usize), len as usize) }
    }
    fn slot(index: usize) -> u32 { SLOT_BASE + index as u32 * SLOT_STRIDE }
}
impl Drop for Arena {
    // SAFETY: allocated in `new` with this layout.
    fn drop(&mut self) { unsafe { dealloc(self.base, self.layout) } }
}

/// Guest memory as the calling process sees it. Remembers the last page read.
struct Guest<'a> { ram: &'a Ram, space: &'a Cp15, page: Option<(u32, u32)> }

/// Why a call stops early.
enum Stop { Fault(Fault), Status(u32) }
impl From<Fault> for Stop { fn from(f: Fault) -> Self { Stop::Fault(f) } }

impl Guest<'_> {
    fn pa(&self, va: u32, access: Access) -> Result<u32, Stop> {
        translate(self.ram, self.space, va, access)?.ok_or(Stop::Status(BAD_ARGS))
    }
    /// Reads the aligned word at `va`.
    fn word(&mut self, va: u32) -> Result<u32, Stop> {
        let base = match self.page {
            Some((page, base)) if page == va >> 12 => base,
            _ => {
                let base = self.pa(va, Access::Read)? & !0xfff;
                self.page = Some((va >> 12, base));
                base
            }
        };
        self.ram.read_u32(base + va % 4096).ok_or(Stop::Status(BAD_ARGS))
    }
    /// Writes the aligned word at `va`. Always translates: while the host waits or works, another
    /// vCPU may have taken the page away.
    fn store(&self, va: u32, value: u32) -> Result<(), Stop> {
        if self.ram.write_u32(self.pa(va, Access::Write)?, value) { Ok(()) } else { Err(Stop::Status(BAD_ARGS)) }
    }
    /// Calls `f(pa, start, end)` for the part of `[va, va + len)` in each page. The caller has
    /// checked that the range does not wrap.
    fn pages(&self, va: u32, len: u32, access: Access, mut f: impl FnMut(u32, usize, usize) -> bool) -> Result<(), Stop> {
        let mut done = 0;
        while done < len {
            let at = va + done;
            let n = (4096 - at % 4096).min(len - done);
            if !f(self.pa(at, access)?, done as usize, (done + n) as usize) { return Err(Stop::Status(BAD_ARGS)) }
            done += n;
        }
        Ok(())
    }
}

struct Context { owner: Arc<Owner> }
struct Sharegroup { owner: Arc<Owner> }

/// An output pointer of a call that is waiting for its answer.
#[derive(Clone, Copy, Default)]
struct Out { va: u32, len: u32, offset: u32 }
#[derive(Default)]
struct Slot {
    /// `None`: free.
    owner: Option<Arc<Owner>>,
    generation: u32,
    op: u32,
    /// Issue order, to find the oldest.
    seq: u32,
    outs: [Out; 4],
}

struct Inner {
    head: u32,
    seq: u32,
    nonces: u32,
    owners: Table<Arc<Owner>>,
    sharegroups: Table<Sharegroup>,
    contexts: Table<Context>,
    slots: [Slot; SLOTS as usize],
    /// Slot that uses the bulk output area.
    bulk: Option<usize>,
    starved: u32,
}

/// Everything that goes into a record.
struct Call<'a> { op: u32, letters: &'a str, args: &'a [u32], context: u32, reply: u32, outs: &'a [Out] }

/// What remains to be done once the lock is released.
enum Next { Return(u32), Collect { ticket: u32 } }

pub struct Gl { ops: Vec<Op>, arena: Arena, park: Box<dyn Park>, inner: Mutex<Inner>, surfaces: SurfaceTable }

impl Gl {
    /// `ring_words` is a power of two; use [`RING_WORDS`] for a real machine.
    pub fn new(ram: &Ram, ring_words: u32, park: Box<dyn Park>) -> Self {
        let inner = Inner {
            head: 0, seq: 0, nonces: 0, owners: Table::new(), sharegroups: Table::new(), contexts: Table::new(),
            slots: std::array::from_fn(|_| Slot::default()), bulk: None, starved: 0,
        };
        Self { ops: operations(), arena: Arena::new(ring_words), park, inner: Mutex::new(inner), surfaces: SurfaceTable::new(ram) }
    }
    pub fn arena(&self) -> &Arena { &self.arena }
    pub fn surfaces(&self) -> &SurfaceTable { &self.surfaces }

    /// Executes `HVC #HVC_GLES`: `op`, `va` and `words` are r0, r1 and r2; the result goes to r0.
    /// On a fault the caller takes a data abort at the HVC instruction, which later runs again.
    /// May sleep for about a millisecond.
    pub fn call(&self, cpu: &CpuState, ram: &Ram, op: u32, va: u32, words: u32) -> Result<u32, Fault> {
        match self.dispatch(&cpu.cp15, ram, op, va, words) {
            Ok(status) | Err(Stop::Status(status)) => Ok(status),
            Err(Stop::Fault(fault)) => Err(fault),
        }
    }

    /// For a device that is about to read guest memory. Returns true when no rendering is missing
    /// there; otherwise write-backs were requested and the device must ask again later.
    pub fn flush_for_device(&self, pa: u32, len: u32) -> bool {
        let inner = &mut *lock(&self.inner);
        let ready = self.surfaces.device_reads(pa, len, |id| self.send(inner, Kind::SurfaceFlush, 0, &[id, 1]).is_ok());
        self.publish(inner);
        ready
    }

    fn dispatch(&self, space: &Cp15, ram: &Ram, number: u32, va: u32, words: u32) -> Result<u32, Stop> {
        let op = *self.ops.get(number as usize).filter(|op| op.mode != Mode::Local).ok_or(Stop::Status(BAD_OP))?;
        if va % 4 != 0 || !(CALL_HEADER..=MAX_CALL_WORDS).contains(&words) || va.checked_add(words * 4).is_none() {
            return Err(Stop::Status(BAD_ARGS));
        }
        let mut guest = Guest { ram, space, page: None };
        let block = Block { ticket: va + 4, result: va + 8, args: va + CALL_HEADER * 4, words: words - CALL_HEADER };
        // Take the likely faults before doing any work.
        guest.pa(block.ticket, Access::Write)?;
        guest.pa(block.result, Access::Write)?;
        // Observed before looking for ring space, so that no progress of the GPU worker is missed.
        let tail = self.arena.word(TAIL).load(Acquire);
        let next = {
            let inner = &mut *lock(&self.inner);
            let next = self.start(inner, &mut guest, number, op, va, &block);
            self.publish(inner);
            next
        };
        match next {
            Ok(Next::Return(status)) => Ok(status),
            Ok(Next::Collect { ticket }) => {
                let state = self.arena.word(Arena::slot(slot_index(ticket)));
                if state.load(Acquire) == WAITING { self.park.wait(state, WAITING, WAIT_NS) }
                self.collect(&mut lock(&self.inner), &guest, number, ticket, &block)
            }
            Err(Stop::Status(AGAIN)) => {
                self.park.wait(self.arena.word(TAIL), tail, WAIT_NS);
                Ok(AGAIN)
            }
            Err(other) => Err(other),
        }
    }

    /// Everything up to the point where a call may have to wait. `Err(AGAIN)` asks to wait for the
    /// GPU worker to consume something.
    fn start(&self, inner: &mut Inner, guest: &mut Guest, number: u32, op: Op, va: u32, block: &Block) -> Result<Next, Stop> {
        let context = guest.word(va)?;
        let before = (inner.head, inner.seq);
        if op.mode == Mode::Batch {
            let owner = self.owner(inner, guest, context)?;
            let mut progress = guest.word(block.result)?;
            let result = self.records(inner, guest, &owner, context, block, &mut progress);
            // Also after a fault or an error: what was queued must not be queued again. If the
            // progress cannot be recorded, nothing is queued.
            if let Err(stop) = guest.store(block.result, progress) {
                (inner.head, inner.seq) = before;
                return Err(stop);
            }
            return result.map(Next::Return);
        }
        if block.words != op.words { return Err(Stop::Status(BAD_ARGS)) }
        let mut args = [0; MAX_ARGS];
        let args = &mut args[..op.words as usize];
        for (i, a) in args.iter_mut().enumerate() { *a = guest.word(block.args + i as u32 * 4)? }

        if op.kind == Kind::Attach {
            let id = self.attach(inner, guest, args[0], args[1])?;
            return guest.store(block.result, id).map(|()| Next::Return(DONE));
        }
        let owner = self.owner(inner, guest, context)?;
        if context == 0 && op.needs_context() { return Err(Stop::Status(BAD_CONTEXT)) }
        match op.mode {
            Mode::Host => {
                let value = self.host(inner, guest, &owner, op.kind, context, args)?;
                // Operations without a value leave the guest's zero in place.
                if value != 0 && let Err(stop) = guest.store(block.result, value) {
                    // The guest never learns the id, and creates again after the fault.
                    match op.kind {
                        Kind::SharegroupCreate => { inner.sharegroups.remove(value); }
                        Kind::ContextCreate => { inner.contexts.remove(value); }
                        _ => { self.surfaces.detach(value, owner.id()); }
                    }
                    (inner.head, inner.seq) = before;
                    return Err(stop);
                }
            }
            Mode::Sync => {
                // Zero before the first issue; afterwards the call is already queued.
                let mut ticket = guest.word(block.ticket)?;
                if ticket == 0 {
                    ticket = self.issue(inner, guest, &owner, number, op, context, args)?;
                    if let Err(stop) = guest.store(block.ticket, ticket) {
                        release(inner, slot_index(ticket));
                        (inner.head, inner.seq) = before;
                        return Err(stop);
                    }
                }
                return Ok(Next::Collect { ticket });
            }
            _ => { self.queue(inner, guest, &owner, number, op, context, args)?; }
        }
        Ok(Next::Return(DONE))
    }

    /// The calling process. Its identity is checked on every call, because context ids are guest input.
    fn owner(&self, inner: &Inner, guest: &Guest, context: u32) -> Result<Arc<Owner>, Stop> {
        let owner = if context != 0 { inner.contexts.get(context).map(|c| &c.owner).filter(|o| o.matches(guest.ram, guest.space)) }
            else { inner.owners.iter().map(|(_, o)| o).find(|o| o.matches(guest.ram, guest.space)) };
        let owner = owner.ok_or(Stop::Status(BAD_CONTEXT))?;
        owner.refresh(guest.space);
        Ok(owner.clone())
    }

    fn records(&self, inner: &mut Inner, guest: &mut Guest, owner: &Owner, context: u32, block: &Block, progress: &mut u32) -> Result<u32, Stop> {
        if *progress > block.words { return Err(Stop::Status(BAD_ARGS)) }
        let mut copied = 0;
        while *progress < block.words {
            if copied >= BATCH_BYTES { return Ok(AGAIN) }
            let at = block.args + *progress * 4;
            let header = guest.word(at)?;
            let (number, len) = (header & 0xffff, header >> 16);
            let op = *self.ops.get(number as usize).filter(|op| op.mode == Mode::Async).ok_or(Stop::Status(BAD_OP))?;
            if len != 1 + op.words || len > block.words - *progress { return Err(Stop::Status(BAD_ARGS)) }
            if context == 0 && op.needs_context() { return Err(Stop::Status(BAD_CONTEXT)) }
            let mut args = [0; MAX_ARGS];
            let args = &mut args[..op.words as usize];
            for (i, a) in args.iter_mut().enumerate() { *a = guest.word(at + 4 + i as u32 * 4)? }
            let bytes = self.queue(inner, guest, owner, number, op, context, args)?;
            // Copying took a while; look the page of the records up again.
            if bytes > 4096 { guest.page = None }
            copied += bytes;
            *progress += len;
        }
        Ok(DONE)
    }

    /// Queues an asynchronous operation. Returns the payload size.
    fn queue(&self, inner: &mut Inner, guest: &Guest, owner: &Owner, number: u32, op: Op, context: u32, args: &[u32]) -> Result<u32, Stop> {
        self.check_surface(owner, op.kind, args)?;
        if op.kind == Kind::SurfaceInvalidate {
            self.surfaces.invalidate(args[0], args[1], args[2], args[3]);
            return Ok(0);
        }
        self.enqueue(inner, Some(guest), &Call { op: number, letters: op.args, args, context, reply: 0, outs: &[] })
    }
    fn check_surface(&self, owner: &Owner, kind: Kind, args: &[u32]) -> Result<(), Stop> {
        let uses = matches!(kind, Kind::SurfaceDestroy | Kind::SurfaceInvalidate | Kind::SurfaceUse | Kind::SurfaceFlush | Kind::TexImageSurface);
        if uses && !self.surfaces.mapped_by(args[0], owner.id()) { return Err(Stop::Status(BAD_SURFACE)) }
        Ok(())
    }

    fn attach(&self, inner: &mut Inner, guest: &Guest, cookie: u32, known_ops: u32) -> Result<u32, Stop> {
        if cookie == 0 || cookie % 16 != 0 || known_ops as usize > self.ops.len() { return Err(Stop::Status(BAD_ARGS)) }
        self.sweep(inner, guest.ram);
        if let Some((id, owner)) = inner.owners.iter().find(|(_, o)| o.matches(guest.ram, guest.space)) {
            owner.refresh(guest.space);
            return Ok(id);
        }
        let pa = guest.pa(cookie, Access::Write)?;
        inner.nonces = inner.nonces.wrapping_add(1);
        let nonce = nonce(inner.nonces);
        if !guest.ram.write(pa, &nonce) { return Err(Stop::Status(BAD_ARGS)) }
        inner.owners.insert_with(|id| Arc::new(Owner::new(id, cookie, pa, nonce, guest.space))).ok_or(Stop::Status(NO_RESOURCES))
    }

    fn host(&self, inner: &mut Inner, guest: &Guest, owner: &Arc<Owner>, kind: Kind, context: u32, args: &[u32]) -> Result<u32, Stop> {
        let bad = Stop::Status(BAD_ARGS);
        let full = || Stop::Status(NO_RESOURCES);
        // With room guaranteed, sending cannot fail after the tables have changed.
        self.room(inner, SMALL_RECORD)?;
        match kind {
            Kind::SharegroupCreate => {
                let id = inner.sharegroups.insert_with(|_| Sharegroup { owner: owner.clone() }).ok_or_else(full)?;
                self.send(inner, kind, 0, &[id])?;
                Ok(id)
            }
            Kind::SharegroupDestroy => {
                inner.sharegroups.get(args[0]).filter(|g| Arc::ptr_eq(&g.owner, owner)).ok_or(bad)?;
                inner.sharegroups.remove(args[0]);
                self.send(inner, kind, 0, args)?;
                Ok(0)
            }
            Kind::ContextCreate => {
                let known = inner.sharegroups.get(args[1]).is_some_and(|g| Arc::ptr_eq(&g.owner, owner));
                if !known || !(1..=3).contains(&args[0]) || args[2] != 0 { return Err(bad) }
                let id = inner.contexts.insert_with(|_| Context { owner: owner.clone() }).ok_or_else(full)?;
                self.send(inner, kind, id, args)?;
                Ok(id)
            }
            Kind::ContextDestroy => {
                inner.contexts.remove(context);
                self.send(inner, kind, context, &[])?;
                Ok(0)
            }
            Kind::SurfaceCreate => {
                let [io_surface, plane, va, bytes, width, height, bytes_per_row, pixel_format, bytes_per_element, flags] = *args else { return Err(bad) };
                if flags > 1 { return Err(bad) }
                let plane = Plane { io_surface, plane, width, height, bytes_per_row, pixel_format, bytes_per_element };
                let place = Place { va, bytes, read_only: flags == 1 };
                let (id, new) = self.surfaces.register(guest.ram, owner, guest.space, plane, place).map_err(|e| match e {
                    RegisterError::Fault(f) => Stop::Fault(f),
                    RegisterError::Invalid => Stop::Status(BAD_ARGS),
                    RegisterError::Full => Stop::Status(NO_RESOURCES),
                })?;
                if new { self.send(inner, kind, 0, &[id, io_surface, plane.plane, width, height, bytes_per_row, pixel_format, bytes_per_element])? }
                Ok(id)
            }
            _ => Err(Stop::Status(BAD_OP)),
        }
    }

    /// Destroys what processes that no longer exist have left behind, as far as the ring has room.
    fn sweep(&self, inner: &mut Inner, ram: &Ram) {
        loop {
            let dead = inner.owners.iter().map(|(_, o)| o).find(|o| !o.alive(ram)).cloned();
            let Some(owner) = dead else { return };
            if self.room(inner, SMALL_RECORD).is_err() { return }
            let context = inner.contexts.iter().find(|(_, c)| Arc::ptr_eq(&c.owner, &owner)).map(|(id, _)| id);
            let sharegroup = inner.sharegroups.iter().find(|(_, g)| Arc::ptr_eq(&g.owner, &owner)).map(|(id, _)| id);
            let sent = if let Some(id) = context {
                inner.contexts.remove(id);
                self.send(inner, Kind::ContextDestroy, id, &[])
            } else if let Some(id) = sharegroup {
                inner.sharegroups.remove(id);
                self.send(inner, Kind::SharegroupDestroy, 0, &[id])
            } else if let Some(id) = self.surfaces.retire(owner.id()) {
                self.send(inner, Kind::SurfaceDestroy, 0, &[id, owner.id()])
            } else {
                inner.owners.remove(owner.id());
                Ok(())
            };
            if sent.is_err() { return }
        }
    }

    /// Queues a synchronous call and returns its ticket.
    fn issue(&self, inner: &mut Inner, guest: &Guest, owner: &Arc<Owner>, number: u32, op: Op, context: u32, args: &[u32]) -> Result<u32, Stop> {
        self.check_surface(owner, op.kind, args)?;
        let mut outs = [Out::default(); 4];
        let (mut count, mut size) = (0, 0u32);
        for (letter, i) in letters(op.args) {
            if letter != b'>' { continue }
            let (va, len) = pointer(args[i], args[i + 1])?.unwrap_or((0, 0));
            outs[count] = Out { va, len, offset: size };
            count += 1;
            size += len.next_multiple_of(8);
            if size > MAX_PAYLOAD { return Err(Stop::Status(TOO_LARGE)) }
        }
        let bulk = size > SLOT_STRIDE - SLOT_DATA;
        let index = self.free_slot(inner, guest.ram, bulk).ok_or(Stop::Status(AGAIN))?;
        let slot = Arena::slot(index);
        let data = if bulk { BULK_BASE } else { slot + SLOT_DATA };
        for out in &mut outs[..count] { out.offset += data }
        // SAFETY: a free slot, and the bulk area while no slot holds it, belong to the vCPUs.
        unsafe { self.arena.bytes(data, size) }.fill(0);
        self.arena.word(slot).store(WAITING, Relaxed);
        self.arena.word(slot + 4).store(0, Relaxed);
        let mut call = Call { op: number, letters: op.args, args, context, reply: slot, outs: &outs[..count] };
        let destroy = [args.first().copied().unwrap_or(0), owner.id()];
        if op.kind == Kind::SurfaceDestroy { (call.letters, call.args) = ("uu", &destroy) }
        self.enqueue(inner, Some(guest), &call)?;
        if bulk { inner.bulk = Some(index) }
        let entry = &mut inner.slots[index];
        entry.generation = (entry.generation + 1) & 0xff_ffff;
        if entry.generation == 0 { entry.generation = 1 }
        (entry.owner, entry.op, entry.seq, entry.outs) = (Some(owner.clone()), number, inner.seq, outs);
        Ok(entry.generation << 8 | index as u32)
    }
    fn free_slot(&self, inner: &mut Inner, ram: &Ram, bulk: bool) -> Option<usize> {
        let find = |inner: &Inner| if bulk && inner.bulk.is_some() { None } else { inner.slots.iter().position(|s| s.owner.is_none()) };
        let mut found = find(inner);
        if found.is_none() {
            // Answers that nobody will collect: of dead processes, and in the long run of dead threads.
            let answered = |i: usize| self.arena.word(Arena::slot(i)).load(Acquire) != WAITING;
            for i in 0..inner.slots.len() {
                if inner.slots[i].owner.as_ref().is_some_and(|o| !o.alive(ram)) && answered(i) { release(inner, i) }
            }
            found = find(inner);
            inner.starved += 1;
            if found.is_none() && inner.starved >= STARVED {
                let now = inner.seq;
                let oldest = match inner.bulk.filter(|_| bulk) {
                    Some(i) => Some(i).filter(|i| answered(*i)),
                    None => (0..inner.slots.len()).filter(|i| answered(*i)).max_by_key(|i| now.wrapping_sub(inner.slots[*i].seq)),
                };
                if let Some(i) = oldest { release(inner, i) }
                found = find(inner);
            }
        }
        if found.is_some() { inner.starved = 0 }
        found
    }

    /// Delivers the answer of a synchronous call if it is there.
    fn collect(&self, inner: &mut Inner, guest: &Guest, number: u32, ticket: u32, block: &Block) -> Result<u32, Stop> {
        let index = slot_index(ticket);
        let slot = &inner.slots[index];
        let owned = slot.owner.as_ref().is_some_and(|o| o.matches(guest.ram, guest.space));
        if !owned || slot.generation != ticket >> 8 || slot.op != number { return Err(Stop::Status(LOST)) }
        let state = self.arena.word(Arena::slot(index)).load(Acquire);
        if state == WAITING {
            if !self.gpu_failed() { return Ok(AGAIN) }
            release(inner, index);
            return Err(Stop::Status(LOST));
        }
        let mut result = Ok(());
        if state == SUCCEEDED {
            for out in slot.outs {
                // SAFETY: the slot is answered, so its output area belongs to the vCPUs again.
                let data = unsafe { self.arena.bytes(out.offset, out.len) };
                result = guest.pages(out.va, out.len, Access::Write, |pa, start, end| copy_to_ram(guest.ram, pa, &data[start..end]));
                if result.is_err() { break }
            }
        }
        // The guest kernel resolves a fault and the call comes back for the answer.
        if let Err(Stop::Fault(f)) = result { return Err(Stop::Fault(f)) }
        guest.store(block.result, self.arena.word(Arena::slot(index) + 4).load(Relaxed))?;
        release(inner, index);
        result.map(|()| DONE)
    }

    fn gpu_failed(&self) -> bool { self.arena.word(GPU_STATE).load(Relaxed) == GPU_FAILED }

    /// Sends a record without pointers that the host itself makes.
    fn send(&self, inner: &mut Inner, kind: Kind, context: u32, args: &[u32]) -> Result<(), Stop> {
        let op = self.ops.iter().position(|op| op.kind == kind).ok_or(Stop::Status(BAD_OP))? as u32;
        self.enqueue(inner, None, &Call { op, letters: "", args, context, reply: 0, outs: &[] }).map(|_| ())
    }

    /// Padding needed before a record of `size` words, or an error if there is no space now.
    fn room(&self, inner: &Inner, size: u32) -> Result<u32, Stop> {
        let capacity = self.arena.ring_words;
        let used = inner.head.wrapping_sub(self.arena.word(TAIL).load(Acquire));
        let to_end = capacity - (inner.head & (capacity - 1));
        let padding = if size > to_end { to_end } else { 0 };
        if used <= capacity && padding + size <= capacity - used { return Ok(padding) }
        Err(Stop::Status(if self.gpu_failed() { LOST } else { AGAIN }))
    }

    /// Copies a call and its input data into the ring. Nothing is visible to the GPU worker before
    /// `publish`, and nothing changes if this fails. Returns the payload size.
    fn enqueue(&self, inner: &mut Inner, guest: Option<&Guest>, call: &Call) -> Result<u32, Stop> {
        let mut payload = 0;
        for (letter, i) in letters(call.letters) {
            if letter != b'<' { continue }
            let Some((_, len)) = pointer(call.args[i], call.args[i + 1])? else { continue };
            payload += len.next_multiple_of(8);
            if payload > MAX_PAYLOAD { return Err(Stop::Status(TOO_LARGE)) }
        }
        let header = (RECORD_HEADER + call.args.len() as u32).next_multiple_of(2);
        let size = header + payload / 4;
        if size > self.arena.ring_words / 2 { return Err(Stop::Status(TOO_LARGE)) }
        let padding = self.room(inner, size)?;
        let position = |head: u32| RING_BASE + (head & (self.arena.ring_words - 1)) * 4;
        let base = position(inner.head.wrapping_add(padding));
        // SAFETY: `room` found this part of the ring unused by the GPU worker, and the lock makes
        // this the only producer.
        let record = unsafe { self.arena.bytes(base, size * 4) };
        let mut data = header * 4;
        let mut outs = call.outs.iter();
        let put = |record: &mut [u8], word: u32, value: u32| {
            let at = word as usize * 4;
            record[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        for (i, arg) in call.args.iter().enumerate() { put(record, RECORD_HEADER + i as u32, *arg) }
        for (letter, i) in letters(call.letters) {
            if letter != b'<' && letter != b'>' { continue }
            let out = if letter == b'>' { outs.next() } else { None };
            if call.args[i + 1] == BUFFER_OFFSET { continue }
            let (mut offset, mut len) = (0, 0);
            if let Some(out) = out {
                if out.va != 0 { (offset, len) = (out.offset, out.len) }
            } else if let (Some((va, n)), Some(guest)) = (pointer(call.args[i], call.args[i + 1])?, guest) {
                let target = &mut record[data as usize..(data + n) as usize];
                guest.pages(va, n, Access::Read, |pa, start, end| copy_from_ram(guest.ram, pa, &mut target[start..end]))?;
                (offset, len) = (base + data, n);
                data += n.next_multiple_of(8);
            }
            put(record, RECORD_HEADER + i as u32, offset);
            put(record, RECORD_HEADER + i as u32 + 1, len);
        }
        for (i, v) in [size, call.op, call.context, inner.seq, call.reply, call.args.len() as u32].into_iter().enumerate() {
            put(record, i as u32, v);
        }
        if padding != 0 {
            let at = position(inner.head);
            self.arena.word(at).store(padding.to_le(), Relaxed);
            self.arena.word(at + 4).store(PADDING.to_le(), Relaxed);
        }
        inner.head = inner.head.wrapping_add(padding + size);
        inner.seq = inner.seq.wrapping_add(1);
        Ok(payload)
    }
    fn publish(&self, inner: &Inner) {
        let head = self.arena.word(HEAD);
        if head.load(Relaxed) == inner.head { return }
        head.store(inner.head, Release);
        self.park.wake(head);
    }
}

/// Room for any record the host makes itself.
const SMALL_RECORD: u32 = 16;

/// Virtual addresses of the parts of a call block, and the number of argument words.
struct Block { ticket: u32, result: u32, args: u32, words: u32 }

impl Op {
    fn needs_context(&self) -> bool { matches!(self.kind, Kind::Plain | Kind::ContextDestroy | Kind::TexImageSurface) }
}

fn slot_index(ticket: u32) -> usize { (ticket & 0xff) as usize % SLOTS as usize }
fn release(inner: &mut Inner, index: usize) {
    inner.slots[index].owner = None;
    if inner.bulk == Some(index) { inner.bulk = None }
}

/// Argument letters with the index of their first word.
fn letters(args: &str) -> impl Iterator<Item = (u8, usize)> {
    args.bytes().scan(0, |at, letter| {
        let i = *at;
        *at += if letter == b'u' || letter == b'f' { 1 } else { 2 };
        Some((letter, i))
    })
}
/// A pointer argument: `None` if no memory is accessed (NULL or a buffer offset).
fn pointer(va: u32, len: u32) -> Result<Option<(u32, u32)>, Stop> {
    if len == BUFFER_OFFSET || va == 0 { return Ok(None) }
    if len > MAX_PAYLOAD { return Err(Stop::Status(TOO_LARGE)) }
    if va.checked_add(len).is_none() { return Err(Stop::Status(BAD_ARGS)) }
    Ok(Some((va, len)))
}
/// A value that guest memory does not contain by accident.
fn nonce(count: u32) -> [u8; 16] {
    use std::hash::{BuildHasher, RandomState};
    let state = RandomState::new();
    let mut out = [0; 16];
    out[..8].copy_from_slice(&state.hash_one((count, 1)).to_le_bytes());
    out[8..].copy_from_slice(&(state.hash_one((count, 2)) | 1).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::super::surface::{Written, testing::*};
    use super::*;
    use crate::bus::DRAM_BASE;

    struct Yield;
    impl Park for Yield {
        fn wait(&self, _: &AtomicU32, _: u32, _: u64) { std::thread::yield_now() }
        fn wake(&self, _: &AtomicU32) {}
    }

    const COOKIE: u32 = 0x50_0000;
    const BLOCK: u32 = 0x10_0000;
    const DATA: u32 = 0x20_0000;
    fn page(n: u32) -> u32 { DRAM_BASE + 0x10_0000 + n * 4096 }

    struct Host { ram: Arc<Ram>, gl: Gl }
    /// A guest process with two pages for call blocks and four for data, all physically scattered.
    struct Process { cpu: CpuState, base: u32, block: u32, op: u32, words: u32 }
    /// A record as the GPU worker sees it, with its input data.
    #[derive(Debug)]
    struct Record { op: u32, context: u32, reply: u32, args: Vec<u32>, data: Vec<Vec<u8>> }

    impl Host {
        fn new(ring_words: u32) -> Self { Self::with(ring_words, |_| Box::new(Yield)) }
        fn with(ring_words: u32, park: impl FnOnce(&Arc<Ram>) -> Box<dyn Park>) -> Self {
            let ram = Arc::new(Ram::new(4 << 20));
            let gl = Gl::new(&ram, ring_words, park(&ram));
            Self { ram, gl }
        }
        fn number(&self, name: &str) -> u32 { self.gl.ops.iter().position(|op| op.name == name).unwrap() as u32 }
        fn process(&self, ttbr0: u32, base: u32) -> Process {
            map(&self.ram, ttbr0, COOKIE, page(base), true);
            for (i, at) in [7, 3].into_iter().enumerate() { map(&self.ram, ttbr0, BLOCK + i as u32 * 4096, page(base + at), true) }
            for (i, at) in [9, 2, 8, 5].into_iter().enumerate() { map(&self.ram, ttbr0, DATA + i as u32 * 4096, page(base + at), true) }
            let mut cpu = CpuState::new(0);
            cpu.cp15 = space(ttbr0);
            Process { cpu, base, block: BLOCK, op: 0, words: 0 }
        }
        /// A process with one context.
        fn attached(&self, ttbr0: u32, base: u32) -> (Process, u32) {
            let mut p = self.process(ttbr0, base);
            assert_eq!(p.call(self, "n42Attach", 0, &[COOKIE, self.gl.ops.len() as u32]), Ok(DONE));
            assert_eq!(p.call(self, "n42SharegroupCreate", 0, &[]), Ok(DONE));
            let group = p.value(self);
            assert_eq!(p.call(self, "n42ContextCreate", 0, &[2, group, 0]), Ok(DONE));
            let context = p.value(self);
            (p, context)
        }
        fn take(&self) -> Option<Record> {
            let arena = &self.gl.arena;
            let read = |offset: u32| u32::from_le(arena.word(offset).load(Relaxed));
            loop {
                let tail = arena.word(TAIL).load(Relaxed);
                if tail == arena.word(HEAD).load(Acquire) { return None }
                let base = RING_BASE + (tail & (arena.ring_words - 1)) * 4;
                let size = read(base);
                let record = (read(base + 4) != PADDING).then(|| {
                    let op = read(base + 4);
                    let args: Vec<u32> = (0..read(base + 20)).map(|i| read(base + 24 + i * 4)).collect();
                    let data = letters(self.gl.ops[op as usize].args).filter(|(l, i)| *l == b'<' && args[i + 1] != BUFFER_OFFSET)
                        // SAFETY: the record belongs to the consumer until TAIL moves.
                        .map(|(_, i)| unsafe { arena.bytes(args[i], args[i + 1]) }.to_vec()).collect();
                    Record { op, context: read(base + 8), reply: read(base + 16), args, data }
                });
                arena.word(TAIL).store(tail.wrapping_add(size), Release);
                if record.is_some() { return record }
            }
        }
        fn drain(&self) -> Vec<Record> { std::iter::from_fn(|| self.take()).collect() }
        fn answer(&self, record: &Record, state: u32, value: u32) {
            self.gl.arena.word(record.reply + 4).store(value, Relaxed);
            self.gl.arena.word(record.reply).store(state, Release);
        }
    }
    impl Process {
        fn space(&self) -> &Cp15 { &self.cpu.cp15 }
        fn poke(&self, h: &Host, va: u32, data: &[u8]) {
            for (i, b) in data.iter().enumerate() {
                let pa = translate(&h.ram, self.space(), va + i as u32, Access::Write).unwrap().unwrap();
                assert!(h.ram.write(pa, &[*b]));
            }
        }
        fn peek(&self, h: &Host, va: u32) -> u32 {
            h.ram.read_u32(translate(&h.ram, self.space(), va, Access::Read).unwrap().unwrap()).unwrap()
        }
        fn call(&mut self, h: &Host, name: &str, context: u32, args: &[u32]) -> Result<u32, Fault> {
            let words: Vec<u8> = [context, 0, 0].iter().chain(args).flat_map(|w| w.to_le_bytes()).collect();
            self.poke(h, self.block, &words);
            (self.op, self.words) = (h.number(name), 3 + args.len() as u32);
            self.again(h)
        }
        fn again(&self, h: &Host) -> Result<u32, Fault> { h.gl.call(&self.cpu, &h.ram, self.op, self.block, self.words) }
        fn value(&self, h: &Host) -> u32 { self.peek(h, self.block + 8) }
    }

    #[test]
    fn operation_list_fits_the_fixed_size_buffers() {
        let ops = operations();
        assert!(ops.len() < PADDING as usize);
        let mut names: Vec<_> = ops.iter().map(|op| op.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), ops.len());
        for op in &ops {
            assert!(op.words as usize <= MAX_ARGS && op.args.bytes().all(|c| b"ufh<>".contains(&c)), "{}", op.name);
            let outs = op.args.matches('>').count();
            assert!(outs <= 4 && (outs == 0 || op.mode != Mode::Async), "{}", op.name);
        }
    }

    #[test]
    fn arguments_and_data_may_cross_pages() {
        let h = Host::new(1 << 12);
        let (mut p, context) = h.attached(L1, 0);
        h.drain();
        // The ticket is the last word of a page; result and arguments are on the next one.
        p.block = BLOCK + 4096 - 8;
        let text: Vec<u8> = (0..5000u32).map(|i| (i * 7) as u8).collect();
        p.poke(&h, DATA + 4095, &text);
        assert_eq!(p.call(&h, "glShaderSource", context, &[77, DATA + 4095, 5000]), Ok(DONE));
        let r = h.take().unwrap();
        assert_eq!((r.op, r.context, r.args[0], r.args[2]), (h.number("glShaderSource"), context, 77, 5000));
        assert_eq!(r.args[1] % 8, 0);
        assert_eq!(r.data, [text]);
        // NULL and buffer offsets touch no memory.
        assert_eq!(p.call(&h, "glDrawElements", context, &[4, 6, 0x1403, 0, 12]), Ok(DONE));
        assert_eq!(h.take().unwrap().args, [4, 6, 0x1403, 0, 0]);
        assert_eq!(p.call(&h, "glDrawElements", context, &[4, 6, 0x1403, 0xffff_fff0, BUFFER_OFFSET]), Ok(DONE));
        assert_eq!(h.take().unwrap().args, [4, 6, 0x1403, 0xffff_fff0, BUFFER_OFFSET]);
    }

    #[test]
    fn hostile_calls_are_refused() {
        let h = Host::new(1 << 12);
        let (mut p, context) = h.attached(L1, 0);
        h.drain();
        assert_eq!(p.call(&h, "glShaderSource", context, &[1, DATA, MAX_PAYLOAD + 1]), Ok(TOO_LARGE));
        assert_eq!(p.call(&h, "glShaderSource", context, &[1, DATA, u32::MAX - 1]), Ok(TOO_LARGE));
        // Larger than this ring can ever hold: refused instead of retried for ever.
        assert_eq!(p.call(&h, "glShaderSource", context, &[1, DATA, 12000]), Ok(TOO_LARGE));
        assert_eq!(p.call(&h, "glShaderSource", context, &[1, 0xffff_ff00, 0x1000]), Ok(BAD_ARGS));
        assert_eq!(p.call(&h, "glGetIntegerv", context, &[1, 0xffff_ff00, 0x1000]), Ok(BAD_ARGS));
        assert_eq!(p.call(&h, "glGetActiveUniform", context, &[1, 0, 0, DATA, 4, DATA, 4, DATA, 4, DATA, MAX_PAYLOAD]), Ok(TOO_LARGE));
        assert_eq!(p.call(&h, "glClear", context, &[]), Ok(BAD_ARGS));
        assert_eq!(p.call(&h, "glClear", 0, &[1]), Ok(BAD_CONTEXT));
        assert_eq!(p.call(&h, "glClear", context + 1, &[1]), Ok(BAD_CONTEXT));
        assert_eq!(p.call(&h, "glMapBufferOES", context, &[1, 2]), Ok(BAD_OP));
        assert_eq!(p.call(&h, "n42Present", context, &[0x1000, 0, 0]), Ok(BAD_SURFACE));
        let clear = h.number("glClear");
        for (op, va, words) in [(u32::MAX, BLOCK, 4), (clear, BLOCK + 2, 4), (clear, BLOCK, 2), (clear, BLOCK, u32::MAX), (clear, 0xffff_fffc, 4)] {
            assert!(matches!(h.gl.call(&p.cpu, &h.ram, op, va, words), Ok(BAD_OP | BAD_ARGS)), "{op} {va:#x} {words}");
        }
        for header in [clear, clear | 3 << 16, clear | 0xffff << 16, 0xffff | 2 << 16, h.number("glFinish") | 1 << 16, 2 << 16] {
            assert!(matches!(p.call(&h, "n42Batch", context, &[header, 0]), Ok(BAD_OP | BAD_ARGS)), "{header:#x}");
            assert_eq!(p.value(&h), 0);
        }
        // A progress word the guest made up.
        p.poke(&h, BLOCK + 8, &[0xff; 4]);
        assert_eq!(p.again(&h), Ok(BAD_ARGS));
        assert!(h.take().is_none());
        // Memory that is not there is a page fault at the first missing byte.
        let fault = p.call(&h, "glShaderSource", context, &[1, DATA + 0x3ff0, 100]).unwrap_err();
        assert_eq!((fault.far, fault.access), (DATA + 0x4000, Access::Read));
        assert!(h.take().is_none());
    }

    #[test]
    fn a_full_ring_holds_back_the_producer_and_wraps_without_loss() {
        let h = Host::new(64);
        let (mut p, context) = h.attached(L1, 0);
        h.drain();
        let (mut sent, mut seen, mut waited) = (0u32, 0u32, 0);
        while seen < 500 {
            // Different lengths, so that records end everywhere in the ring.
            let len = sent * 4 % 68;
            p.poke(&h, DATA, &[sent as u8; 68]);
            let status = p.call(&h, "glUniform4fv", context, &[sent, 1, DATA, len]).unwrap();
            if status == DONE { sent += 1; continue }
            assert_eq!(status, AGAIN);
            waited += 1;
            let arena = &h.gl.arena;
            assert!(arena.word(HEAD).load(Relaxed).wrapping_sub(arena.word(TAIL).load(Relaxed)) <= 64);
            let r = h.take().unwrap();
            assert_eq!((r.args[0], r.args[3]), (seen, seen * 4 % 68));
            assert_eq!(r.data, [vec![seen as u8; r.args[3] as usize]]);
            seen += 1;
        }
        assert!(waited >= 500);
    }

    #[test]
    fn a_batch_continues_after_back_pressure_and_page_faults() {
        let h = Host::new(64);
        let (mut p, context) = h.attached(L1, 0);
        h.drain();
        let (uniform, clear) = (h.number("glUniform1fv"), h.number("glClear"));
        let missing = DATA + 0x4000;
        let mut words = Vec::new();
        for i in 0..40 {
            words.extend([uniform | 5 << 16, i, 1, if i == 25 { missing } else { DATA }, 4, clear | 2 << 16, i]);
        }
        let mut status = p.call(&h, "n42Batch", context, &words);
        let (mut seen, mut faults) = (Vec::new(), 0);
        loop {
            seen.extend(h.drain().into_iter().map(|r| (r.op, r.args[0])));
            match status {
                Ok(DONE) => break,
                Ok(AGAIN) => {}
                Err(f) => {
                    assert_eq!(f.far, missing);
                    faults += 1;
                    map(&h.ram, L1, missing, page(30), true);
                }
                other => panic!("{other:?}"),
            }
            status = p.again(&h);
        }
        assert_eq!(faults, 1);
        assert_eq!(p.value(&h), words.len() as u32);
        let expected: Vec<_> = (0..40).flat_map(|i| [(uniform, i), (clear, i)]).collect();
        assert_eq!(seen, expected);
    }

    #[test]
    fn answers_reach_only_the_caller_and_survive_page_faults() {
        let h = Host::new(1 << 12);
        let (mut p, context) = h.attached(L1, 0);
        let (mut other, other_context) = h.attached(L1_B, 40);
        h.drain();
        // The output crosses into a page that is not mapped yet.
        assert_eq!(p.call(&h, "glGetIntegerv", context, &[0x0ba2, DATA + 0x3ff8, 16]), Ok(AGAIN));
        assert_eq!(p.again(&h), Ok(AGAIN));
        let r = h.take().unwrap();
        assert!(h.take().is_none());
        // SAFETY: the output area belongs to the GPU worker until it answers.
        let out = unsafe { h.gl.arena.bytes(r.args[1], r.args[2]) };
        assert_eq!(out, [0; 16]);
        for (i, b) in out.iter_mut().enumerate() { *b = i as u8 + 1 }
        h.answer(&r, SUCCEEDED, 9);
        // Another process presents the same ticket.
        let ticket = p.peek(&h, BLOCK + 4);
        other.poke(&h, BLOCK, &[other_context, ticket, 0, 0x0ba2, DATA, 16].iter().flat_map(|w: &u32| w.to_le_bytes()).collect::<Vec<_>>());
        (other.op, other.words) = (p.op, p.words);
        assert_eq!(other.again(&h), Ok(LOST));
        let fault = p.again(&h).unwrap_err();
        assert_eq!((fault.far, fault.access), (DATA + 0x4000, Access::Write));
        map(&h.ram, L1, DATA + 0x4000, page(30), true);
        assert_eq!(p.again(&h), Ok(DONE));
        assert_eq!((p.value(&h), p.peek(&h, DATA + 0x3ff8), p.peek(&h, DATA + 0x4004)), (9, 0x0403_0201, 0x100f_0e0d));
        assert_eq!(p.again(&h), Ok(LOST));
        // A failed query leaves the application's variable alone.
        p.poke(&h, DATA, &[0xaa; 4]);
        assert_eq!(p.call(&h, "glGetIntegerv", context, &[1, DATA, 4]), Ok(AGAIN));
        h.answer(&h.take().unwrap(), 3, 0);
        assert_eq!((p.again(&h), p.peek(&h, DATA)), (Ok(DONE), 0xaaaa_aaaa));
        // No answer can come from a GPU worker that has failed.
        assert_eq!(p.call(&h, "glFinish", context, &[]), Ok(AGAIN));
        h.gl.arena.word(GPU_STATE).store(GPU_FAILED, Relaxed);
        assert_eq!(p.again(&h), Ok(LOST));
    }

    /// While the caller waits, answers the call and moves its first block page elsewhere.
    struct Mover(Arc<Ram>);
    impl Park for Mover {
        fn wait(&self, word: &AtomicU32, _: u32, _: u64) {
            let mut content = [0; 4096];
            assert!(self.0.read(page(7), &mut content) && self.0.write(page(33), &content));
            map(&self.0, L1, BLOCK, page(33), true);
            assert!(self.0.write(page(7), &[0x77; 4096]));
            word.store(SUCCEEDED, Release);
        }
        fn wake(&self, _: &AtomicU32) {}
    }
    #[test]
    fn a_page_that_moves_during_the_wait_is_not_written() {
        let h = Host::with(1 << 12, |ram| Box::new(Mover(ram.clone())));
        let (mut p, context) = h.attached(L1, 0);
        assert_eq!(p.call(&h, "glIsBuffer", context, &[1]), Ok(DONE));
        let mut old = [0; 4096];
        assert!(h.ram.read(page(7), &mut old));
        assert_eq!(old, [0x77; 4096]);
        assert_ne!(p.peek(&h, BLOCK + 4), 0);
    }

    #[test]
    fn large_outputs_take_turns_and_abandoned_answers_are_dropped() {
        let h = Host::new(1 << 12);
        let (mut p, context) = h.attached(L1, 0);
        h.drain();
        let read = [0, 0, 32, 32, 0x1908, 0x1401, DATA, 8192];
        assert_eq!(p.call(&h, "glReadPixels", context, &read), Ok(AGAIN));
        let first = h.take().unwrap();
        // The thread that issued this never comes back.
        assert_eq!(p.call(&h, "glReadPixels", context, &read), Ok(AGAIN));
        assert!(h.take().is_none());
        h.answer(&first, SUCCEEDED, 0);
        let mut tries = 0;
        let second = loop {
            assert_eq!(p.again(&h), Ok(AGAIN));
            if let Some(r) = h.take() { break r }
            tries += 1;
            assert!(tries <= STARVED);
        };
        h.answer(&second, SUCCEEDED, 5);
        assert_eq!((p.again(&h), p.value(&h)), (Ok(DONE), 5));
    }

    #[test]
    fn processes_are_recognised_by_their_cookie() {
        let h = Host::new(1 << 12);
        let (mut p, context) = h.attached(L1, 0);
        let (mut other, _) = h.attached(L1_B, 40);
        assert_eq!(other.call(&h, "glClear", context, &[1]), Ok(BAD_CONTEXT));
        // The kernel moves the first process to a larger table: still the same process.
        for i in 0..16 {
            let entry = h.ram.read_u32(L1 + i * 4).unwrap();
            assert!(h.ram.write_u32(DRAM_BASE + 0x8000 + i * 4, entry) && h.ram.write_u32(L1 + i * 4, 0));
        }
        p.cpu.cp15.ttbr0 = DRAM_BASE + 0x8000;
        assert_eq!(p.call(&h, "glClear", context, &[1]), Ok(DONE));
        assert_eq!(p.call(&h, "n42Attach", 0, &[COOKIE, 1]), Ok(DONE));
        h.drain();
        // It exits; its cookie page is reused. The next process to attach triggers the cleanup.
        assert!(h.ram.write(page(p.base), &[0; 4096]));
        assert_eq!(p.call(&h, "glClear", context, &[1]), Ok(BAD_CONTEXT));
        let mut third = h.process(L1, 80);
        assert_eq!(third.call(&h, "n42Attach", 0, &[COOKIE, 1]), Ok(DONE));
        let names: Vec<_> = h.drain().iter().map(|r| (h.gl.ops[r.op as usize].name, r.context)).collect();
        assert_eq!(names, [("n42ContextDestroy", context), ("n42SharegroupDestroy", 0)]);
    }

    #[test]
    fn a_surface_that_changes_owner_after_binding_is_not_written() {
        let h = Host::new(1 << 12);
        let (mut p, context) = h.attached(L1, 0);
        h.drain();
        let create = [5, 0, DATA, 8192, 512, 4, 2048, 0x4247_5241, 4, 0];
        assert_eq!(p.call(&h, "n42SurfaceCreate", 0, &create), Ok(DONE));
        let id = p.value(&h);
        assert_eq!(p.call(&h, "n42TexImageSurface", context, &[id, 0x8d41, 0x8058, 512, 4, 0x80e1, 0x8367, 1]), Ok(DONE));
        let records = h.drain();
        assert_eq!(records[0].args, [id, 5, 0, 512, 4, 2048, 0x4247_5241, 4]);
        assert_eq!(records[1].args[0], id);
        let surfaces = h.gl.surfaces();
        let version = surfaces.mark_rendered(id);
        assert!(!h.gl.flush_for_device(page(9), 64));
        assert_eq!(h.take().unwrap().args, [id, 1]);
        // Between binding and write-back the kernel gives the second page to someone else.
        map(&h.ram, L1, DATA + 4096, page(31), true);
        assert!(h.ram.write(page(2), &[0x77; 4096]));
        assert_eq!(surfaces.write_rows(&h.ram, id, 0, &[1; 8192], version), Written::Stale);
        assert_eq!((h.ram.read_u32(page(2)), h.ram.read_u32(page(31)), h.ram.read_u32(page(9))), (Some(0x7777_7777), Some(0), Some(0)));
        map(&h.ram, L1, DATA + 4096, page(2), true);
        assert_eq!(surfaces.write_rows(&h.ram, id, 0, &[1; 8192], version), Written::Done);
        assert!(h.gl.flush_for_device(page(9), 64));
        // Once destroying has returned, the pages are out of reach even while still mapped.
        assert_eq!(p.call(&h, "n42SurfaceDestroy", 0, &[id]), Ok(AGAIN));
        let r = h.take().unwrap();
        assert!(surfaces.detach(r.args[0], r.args[1]));
        h.answer(&r, SUCCEEDED, 0);
        assert_eq!(p.again(&h), Ok(DONE));
        assert_eq!(surfaces.write_rows(&h.ram, id, 0, &[2; 8192], version), Written::Unknown);
        assert_eq!(p.call(&h, "n42SurfaceDestroy", 0, &[id]), Ok(BAD_SURFACE));
    }

    #[test]
    fn two_cores_and_a_gpu_thread() {
        const CALLS: u32 = 3000;
        let h = Host::new(256);
        let mut processes = [h.attached(L1, 0), h.attached(L1_B, 40)];
        h.drain();
        let contexts = [processes[0].1, processes[1].1];
        std::thread::scope(|s| {
            for (p, context) in &mut processes {
                let h = &h;
                s.spawn(move || {
                    for i in 0..CALLS {
                        p.poke(h, DATA, &i.to_le_bytes());
                        let sync = i % 64 == 0;
                        let mut status = if sync { p.call(h, "glIsBuffer", *context, &[i]) }
                            else { p.call(h, "glUniform1fv", *context, &[i, 1, DATA, 4]) };
                        while status == Ok(AGAIN) { status = p.again(h) }
                        assert_eq!(status, Ok(DONE));
                        if sync { assert_eq!(p.value(h), i + 1) }
                    }
                });
            }
            let mut next = [0; 2];
            while next != [CALLS; 2] {
                let Some(r) = h.take() else { std::thread::yield_now(); continue };
                let who = contexts.iter().position(|c| *c == r.context).unwrap();
                assert_eq!(r.args[0], next[who]);
                if r.reply != 0 { h.answer(&r, SUCCEEDED, r.args[0] + 1) } else { assert_eq!(r.data, [next[who].to_le_bytes()]) }
                next[who] += 1;
            }
        });
    }
}
