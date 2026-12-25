//! The writable root disk: a generated GPT around the user's read-only system partition, with every
//! change kept in an append-only log.
//!
//! Log format, little-endian, in 4 KiB blocks. Block 0 identifies the log. After it come records: a
//! header block (see `encode_record`) and then up to 63 data blocks. Headers and data blocks carry a
//! CRC-32. A header also stores how much of the log was known to be durable when it was written, so
//! opening a log only has to check the data after that point and can tell a torn tail, which is
//! dropped, from damage to flushed data, which is an error.
use super::gpt::{TYPE_APPLE_HFS, check_range};
use super::zip::crc32;
use super::{IoError, ReadAt, WriteAt};
use std::collections::VecDeque;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Logical sector size the generated GPT is written for.
pub const SECTOR: u64 = 512;
/// Disk size without `SYSTEM_ROOM`: the 16 GB model.
pub const DISK_BYTES: u64 = 16_000_000_000;
/// Added to the system partition. Apple's volume is nearly full, and Cydia installs into it.
pub const SYSTEM_ROOM: u64 = 512 << 20;
/// Largest single `LogHost::append`.
pub const SEGMENT_BYTES: usize = SEGMENT_BLOCKS * BLOCK;

const BLOCK: usize = 4096;
const BLOCK64: u64 = BLOCK as u64;
const SEGMENT_BLOCKS: usize = 64;
const SEGMENT_DATA: usize = SEGMENT_BLOCKS - 1;
/// Full segments that may wait for a slow host before writes report `Pending`.
const MAX_QUEUED: usize = 8;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> { m.lock().unwrap_or_else(PoisonError::into_inner) }
fn host(message: &str) -> IoError { IoError::Host(message.into()) }
fn put32(b: &mut [u8], at: usize, v: u32) { b[at..at + 4].copy_from_slice(&v.to_le_bytes()) }
fn put64(b: &mut [u8], at: usize, v: u64) { b[at..at + 8].copy_from_slice(&v.to_le_bytes()) }
fn get32(b: &[u8], at: usize) -> u32 { u32::from_le_bytes(std::array::from_fn(|i| b[at + i])) }
fn get64(b: &[u8], at: usize) -> u64 { u64::from_le_bytes(std::array::from_fn(|i| b[at + i])) }

/// A disk of zeros, the base for stores that start blank.
pub struct Zero(pub u64);
impl ReadAt for Zero {
    fn len(&self) -> u64 { self.0 }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        check_range(self.0, offset, out.len())?;
        out.fill(0);
        Ok(())
    }
}

/// Byte ranges of the two partitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout { pub system_start: u64, pub system_len: u64, pub data_start: u64, pub data_len: u64 }

/// Blocks that were inserted into a disk after logs of it already existed. The disk has them where they
/// belong; in a log they have the numbers after the old end, so that all others keep theirs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Room { at: u32, blocks: u32, old_end: u32 }
impl Room {
    fn to_log(self, block: u32) -> u32 {
        if block < self.at { block } else if block - self.at < self.blocks { self.old_end + (block - self.at) } else { block - self.blocks }
    }
    fn from_log(self, block: u32) -> u32 {
        if block < self.at { block } else if block < self.old_end || self.blocks == 0 { block + self.blocks } else { block - self.old_end + self.at }
    }
}

const GPT_ENTRIES: usize = 128 * 128;
const GPT_HEAD: usize = 34 * 512;
const GPT_TAIL: usize = 33 * 512;
const ALIGN: u64 = 1 << 20;

/// The read-only base: partition 1 is the user's system volume, partition 2 is all zeros.
pub struct CompositeDisk {
    system: Arc<dyn ReadAt>, total: u64, layout: Layout, id: u64, room: Room,
    head: Box<[u8]>, tail: Box<[u8]>,
}
impl CompositeDisk {
    /// `system` starts at the first byte of the HFSX volume. Reads its volume header, so the call can
    /// return `Pending`; call again. `total` is the size without `room` bytes at the end of partition 1.
    pub fn new(system: Arc<dyn ReadAt>, total: u64, room: u64) -> Result<Self, IoError> {
        let system_len = system.len().checked_next_multiple_of(BLOCK64).ok_or(IoError::OutOfRange)?;
        let data_start = ALIGN.checked_add(system_len).and_then(|e| e.checked_next_multiple_of(ALIGN)).ok_or(IoError::OutOfRange)?;
        let data_end = total.saturating_sub(GPT_TAIL as u64) / BLOCK64 * BLOCK64;
        if total % BLOCK64 != 0 || data_end < data_start.saturating_add(ALIGN) {
            return Err(host("the disk size must be a multiple of 4096 and leave room for a data partition"));
        }
        let mut volume = [0; 512];
        system.read_at(1024, &mut volume)?;
        let block = |at: u64| u32::try_from(at / BLOCK64).map_err(|_| IoError::OutOfRange);
        if room % ALIGN != 0 { return Err(host("the room for the system must be whole megabytes")) }
        let inserted = Room { at: block(data_start)?, blocks: block(room)?, old_end: block(total)? };
        block(total + room)?;

        let mut seed = Vec::with_capacity(volume.len() + 24);
        seed.extend_from_slice(&volume);
        for v in [system.len(), total, 0] { seed.extend_from_slice(&v.to_le_bytes()) }
        // Identifiers follow from the content, so the same image and size always give the same disk.
        let mut hash = |salt: u32| { let at = seed.len() - 8; put32(&mut seed, at, salt); crc32(0, &seed) };
        let id = u64::from(hash(0)) << 32 | u64::from(hash(1));
        let mut guid = |n: u32| {
            let mut g = [0; 16];
            for i in 0..4 { put32(&mut g, i * 4, hash(n * 4 + i as u32)) }
            g[7] = g[7] & 0x0f | 0x40;
            g[8] = g[8] & 0x3f | 0x80;
            g
        };
        // The identifiers above do not depend on the room, because logs made without it stay valid.
        let system_len = if room == 0 { system_len } else { data_start - ALIGN + room };
        let (data_start, data_end, total) = (data_start + room, data_end + room, total + room);
        let layout = Layout { system_start: ALIGN, system_len, data_start, data_len: data_end - data_start };

        let mut entries = vec![0; GPT_ENTRIES];
        for (i, (name, start, len)) in [("System", ALIGN, system_len), ("Data", data_start, layout.data_len)].into_iter().enumerate() {
            let e = &mut entries[i * 128..][..128];
            e[..16].copy_from_slice(&TYPE_APPLE_HFS);
            e[16..32].copy_from_slice(&guid(i as u32 + 2));
            put64(e, 32, start / SECTOR);
            put64(e, 40, (start + len) / SECTOR - 1);
            for (j, c) in name.encode_utf16().enumerate() { e[56 + j * 2..][..2].copy_from_slice(&c.to_le_bytes()) }
        }
        let last = total / SECTOR - 1;
        let disk_guid = guid(1);
        let entries_crc = crc32(0, &entries);
        let header = |own: u64, other: u64, table: u64| {
            let mut h = [0; 512];
            h[..8].copy_from_slice(b"EFI PART");
            put32(&mut h, 8, 0x1_0000);
            put32(&mut h, 12, 92);
            for (at, v) in [(24, own), (32, other), (40, 34), (48, last - 33), (72, table)] { put64(&mut h, at, v) }
            h[56..72].copy_from_slice(&disk_guid);
            for (at, v) in [(80, 128), (84, 128), (88, entries_crc)] { put32(&mut h, at, v) }
            let crc = crc32(0, &h[..92]);
            put32(&mut h, 16, crc);
            h
        };
        let mut head = vec![0; GPT_HEAD];
        head[446..462].copy_from_slice(&[0, 0, 2, 0, 0xee, 0xff, 0xff, 0xff, 1, 0, 0, 0, 0, 0, 0, 0]);
        put32(&mut head, 458, u32::try_from(last).unwrap_or(u32::MAX));
        head[510..512].copy_from_slice(&[0x55, 0xaa]);
        head[512..1024].copy_from_slice(&header(1, last, 2));
        head[1024..].copy_from_slice(&entries);
        let mut tail = entries;
        tail.extend_from_slice(&header(last, 1, last - 32));
        Ok(Self { system, total, layout, id, room: inserted, head: head.into(), tail: tail.into() })
    }
    pub fn layout(&self) -> Layout { self.layout }
    /// Identifies the system volume and the disk size; an overlay only opens on the base it was made for.
    pub fn id(&self) -> u64 { self.id }
    pub fn room(&self) -> Room { self.room }
}
impl ReadAt for CompositeDisk {
    fn len(&self) -> u64 { self.total }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        check_range(self.total, offset, out.len())?;
        let (mut at, mut out) = (offset, out);
        let system_end = self.layout.system_start + self.system.len();
        let tail_start = self.total - self.tail.len() as u64;
        while !out.is_empty() {
            let bound = [self.head.len() as u64, self.layout.system_start, system_end, tail_start, self.total]
                .into_iter().find(|b| at < *b).unwrap_or(self.total);
            let n = (out.len() as u64).min(bound - at) as usize;
            let (now, rest) = out.split_at_mut(n);
            if at < self.head.len() as u64 { now.copy_from_slice(&self.head[at as usize..][..n]) }
            else if at >= tail_start { now.copy_from_slice(&self.tail[(at - tail_start) as usize..][..n]) }
            else if at >= self.layout.system_start && at < system_end { self.system.read_at(at - self.layout.system_start, now)? }
            else { now.fill(0) }
            at += n as u64;
            out = rest;
        }
        Ok(())
    }
}

/// Where the log is kept. Calls never block for long: `Pending` means nothing was done, try again.
pub trait LogHost: Send + Sync {
    /// Length including appends that are accepted but not yet durable.
    fn len(&self) -> u64;
    /// Must see every accepted append. Reads of up to `SEGMENT_BYTES` must succeed when repeated after `Pending`.
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError>;
    /// Adds all of `data` (at most `SEGMENT_BYTES`) at the end, or nothing.
    fn append(&self, data: &[u8]) -> Result<(), IoError>;
    fn truncate(&self, len: u64) -> Result<(), IoError>;
    /// `Ok` once everything accepted so far survives a crash.
    fn flush(&self) -> Result<(), IoError>;
}

const LOG_MAGIC: u32 = u32::from_le_bytes(*b"N42L");
const RECORD_MAGIC: u32 = u32::from_le_bytes(*b"N42R");
const VERSION: u32 = 1;
const ENTRIES_AT: usize = 32;

fn seal_block(b: &mut [u8], magic: u32) {
    put32(b, 0, magic);
    let crc = crc32(0, &b[8..BLOCK]);
    put32(b, 4, crc);
}
fn block_ok(b: &[u8], magic: u32) -> bool { get32(b, 0) == magic && get32(b, 4) == crc32(0, &b[8..BLOCK]) }

struct Record { at: u32, seq: u64, durable: u32, entries: Vec<(u32, u32)> }

/// Fills the header block at the start of `buf`; block numbers are already at `ENTRIES_AT + 8 * i`.
fn encode_record(buf: &mut [u8], count: usize, id: u64, seq: u64, durable: u32) {
    let (head, data) = buf.split_at_mut(BLOCK);
    put64(head, 8, id);
    put64(head, 16, seq);
    put32(head, 24, durable);
    put32(head, 28, count as u32);
    for i in 0..count { put32(head, ENTRIES_AT + 8 * i + 4, crc32(0, &data[i * BLOCK..][..BLOCK])) }
    head[ENTRIES_AT + 8 * count..].fill(0);
    seal_block(head, RECORD_MAGIC);
}
fn decode_record(b: &[u8], id: u64, at: u32, disk_blocks: u64) -> Option<Record> {
    let count = get32(b, 28) as usize;
    if !block_ok(b, RECORD_MAGIC) || get64(b, 8) != id || !(1..=SEGMENT_DATA).contains(&count) { return None }
    let entries: Vec<_> = (0..count).map(|i| (get32(b, ENTRIES_AT + 8 * i), get32(b, ENTRIES_AT + 8 * i + 4))).collect();
    let record = Record { at, seq: get64(b, 16), durable: get32(b, 24), entries };
    (record.durable <= at && record.entries.iter().all(|e| u64::from(e.0) < disk_blocks)).then_some(record)
}

const LEAF: usize = 1024;
/// Log block that holds each changed disk block, 0 if unchanged. A leaf covers 4 MiB of disk and is
/// only allocated once something in it is written.
#[derive(Default)]
struct Index { leaves: Vec<Option<Box<[u32; LEAF]>>>, changed: u64 }
impl Index {
    fn new(blocks: u64) -> Self { Self { leaves: vec![None; blocks.div_ceil(LEAF as u64) as usize], changed: 0 } }
    fn get(&self, block: u64) -> u32 {
        match self.leaves.get((block / LEAF as u64) as usize) { Some(Some(leaf)) => leaf[(block % LEAF as u64) as usize], _ => 0 }
    }
    /// `block` is below the count given to `new`.
    fn set(&mut self, block: u64, at: u32) {
        let leaf = self.leaves[(block / LEAF as u64) as usize].get_or_insert_with(|| Box::new([0; LEAF]));
        let entry = &mut leaf[(block % LEAF as u64) as usize];
        self.changed += u64::from(*entry == 0);
        *entry = at;
    }
    fn apply(&mut self, r: &Record) {
        for (i, e) in r.entries.iter().enumerate() { self.set(e.0.into(), r.at + 1 + i as u32) }
    }
}

enum Stage { Start, Create, Walk, Verify, Scan(u32), Trim, Sync, Done }
/// Opens or creates an overlay in steps, so that a host which answers `Pending` never blocks the caller.
pub struct Opening {
    base: Arc<dyn ReadAt>, base_id: u64, host: Arc<dyn LogHost>, room: Room, stage: Stage, index: Index,
    /// End of the accepted part of the log, in blocks, and the number of records in it.
    end: u32, seq: u64,
    /// Records whose data must be checked before they count.
    unproven: VecDeque<Record>, buf: Vec<u8>,
}
impl Opening {
    /// `base_id` ties the log to its base, see `CompositeDisk::id`.
    pub fn new(base: Arc<dyn ReadAt>, base_id: u64, host: Arc<dyn LogHost>) -> Self {
        Self { base, base_id, host, room: Room::default(), stage: Stage::Start, index: Index::default(), end: 1, seq: 0, unproven: VecDeque::new(), buf: vec![0; SEGMENT_BYTES] }
    }
    /// See `CompositeDisk::room`.
    pub fn with_room(self, room: Room) -> Self { Self { room, ..self } }
    /// Runs to completion, for callers that may block.
    pub fn run(mut self) -> Result<Overlay, IoError> {
        loop {
            match self.poll() { Err(IoError::Pending) => std::thread::yield_now(), done => return done }
        }
    }
    fn file_header(&self) -> [u8; BLOCK] {
        let mut h = [0; BLOCK];
        put64(&mut h, 8, self.base_id);
        put64(&mut h, 16, self.base.len() - u64::from(self.room.blocks) * BLOCK64);
        put32(&mut h, 24, VERSION);
        seal_block(&mut h, LOG_MAGIC);
        h
    }
    /// Call until the result is not `Pending`.
    pub fn poll(&mut self) -> Result<Overlay, IoError> {
        let blocks = self.base.len() / BLOCK64;
        loop {
            // Stable while opening: nothing is appended before `Create` or cut before `Trim`.
            let log_blocks = u32::try_from(self.host.len() / BLOCK64).map_err(|_| host("the overlay log is too large"))?;
            match self.stage {
                Stage::Start => {
                    if blocks == 0 || self.base.len() % BLOCK64 != 0 || blocks > u32::MAX.into() {
                        return Err(host("unsupported disk size"));
                    }
                    self.index = Index::new(blocks);
                    self.stage = Stage::Create;
                    if log_blocks > 0 {
                        let header = self.file_header();
                        let head = &mut self.buf[..BLOCK];
                        if let Err(e) = self.host.read_at(0, head) { self.stage = Stage::Start; return Err(e) }
                        if block_ok(head, LOG_MAGIC) {
                            if head[..] != header { return Err(IoError::Corrupt("the overlay belongs to a different disk image")) }
                            self.stage = Stage::Walk;
                        } else if log_blocks > 1 {
                            // The first block is flushed before any record is added, so this is not a torn write.
                            return Err(IoError::Corrupt("the file is not an overlay log"));
                        }
                    }
                }
                Stage::Create => {
                    if self.host.len() > 0 { self.host.truncate(0)? }
                    self.host.append(&self.file_header())?;
                    self.stage = Stage::Sync;
                }
                Stage::Walk => {
                    self.stage = Stage::Verify;
                    if self.end >= log_blocks { continue }
                    let head = &mut self.buf[..BLOCK];
                    if let Err(e) = self.host.read_at(u64::from(self.end) * BLOCK64, head) { self.stage = Stage::Walk; return Err(e) }
                    let Some(mut r) = decode_record(head, self.base_id, self.end, blocks) else { continue };
                    for e in &mut r.entries { e.0 = self.room.from_log(e.0) }
                    let len = 1 + r.entries.len() as u32;
                    if r.seq != self.seq || len > log_blocks - self.end { continue }
                    while let Some(old) = self.unproven.pop_front_if(|old| old.at < r.durable) { self.index.apply(&old) }
                    self.end += len;
                    self.seq += 1;
                    self.unproven.push_back(r);
                    self.stage = Stage::Walk;
                }
                Stage::Verify => {
                    let Some(r) = self.unproven.front() else { self.stage = Stage::Scan(self.end); continue };
                    let data = &mut self.buf[..r.entries.len() * BLOCK];
                    self.host.read_at(u64::from(r.at + 1) * BLOCK64, data)?;
                    if data.chunks_exact(BLOCK).zip(&r.entries).all(|(d, e)| crc32(0, d) == e.1) {
                        self.index.apply(r);
                        self.unproven.pop_front();
                    } else {
                        (self.end, self.seq) = (r.at, r.seq);
                        self.unproven.clear();
                    }
                }
                // Anything after the end should be the remains of a crash. A record there that knew the log
                // to be durable past the end proves that flushed data went bad instead.
                Stage::Scan(at) => {
                    if at >= log_blocks { self.stage = Stage::Trim; continue }
                    let b = &mut self.buf[..BLOCK];
                    self.host.read_at(u64::from(at) * BLOCK64, b)?;
                    if decode_record(b, self.base_id, at, blocks).is_some_and(|r| r.seq > self.seq && r.durable > self.end) {
                        return Err(IoError::Corrupt("the overlay log is damaged"));
                    }
                    self.stage = Stage::Scan(at + 1);
                }
                Stage::Trim => {
                    let len = u64::from(self.end) * BLOCK64;
                    if self.host.len() > len { self.host.truncate(len)? }
                    self.stage = Stage::Sync;
                }
                Stage::Sync => {
                    self.host.flush()?;
                    self.stage = Stage::Done;
                    return Ok(Overlay {
                        base: self.base.clone(), base_id: self.base_id, host: self.host.clone(), writer: Mutex::new(()),
                        state: Mutex::new(State {
                            index: std::mem::take(&mut self.index), room: self.room, queue: VecDeque::new(), spare: Vec::new(),
                            next: self.end, durable: self.end, seq: self.seq, partials: Vec::new(), writes: 0,
                        }),
                    });
                }
                Stage::Done => return Err(host("the overlay is already open")),
            }
        }
    }
}

/// The finished part of a read that ran into `Pending`. Without it a read of many scattered blocks could
/// need more of the host's cache than there is, and start over for ever.
struct Partial { offset: u64, done: usize, buf: Vec<u8> }
const MAX_PARTIALS: usize = 4;

/// Blocks collected in memory in their final log layout: header, then data.
struct Segment { at: u32, count: usize, sealed: bool, buf: Box<[u8]> }

struct State {
    room: Room, index: Index,
    /// Segments the host has not accepted yet; only the last can be unsealed.
    queue: VecDeque<Segment>,
    spare: Vec<Box<[u8]>>,
    /// Log block of the next segment, valid while no segment is unsealed.
    next: u32,
    durable: u32,
    seq: u64,
    /// Oldest first. A write drops those it overlaps, and `writes` tells a running read about it.
    partials: Vec<Partial>,
    writes: u64,
}
impl State {
    /// The buffer that will hold `block`, whose previous content is not kept.
    fn slot(&mut self, block: u64, id: u64) -> &mut [u8] {
        let at = self.index.get(block);
        let open = self.queue.back().is_some_and(|s| !s.sealed);
        if open && self.queue.back().is_some_and(|s| at > s.at) {
            let s = self.queue.back_mut().unwrap();
            return &mut s.buf[(at - s.at) as usize * BLOCK..][..BLOCK];
        }
        if !open || self.queue.back().is_some_and(|s| s.count == SEGMENT_DATA) {
            self.seal(id);
            let buf = self.spare.pop().unwrap_or_else(|| vec![0; SEGMENT_BYTES].into());
            self.queue.push_back(Segment { at: self.next, count: 0, sealed: false, buf });
        }
        let s = self.queue.back_mut().unwrap();
        put32(&mut s.buf, ENTRIES_AT + 8 * s.count, self.room.to_log(block as u32));
        s.count += 1;
        self.index.set(block, s.at + s.count as u32);
        &mut s.buf[s.count * BLOCK..][..BLOCK]
    }
    fn seal(&mut self, id: u64) {
        let Some(s) = self.queue.back_mut().filter(|s| !s.sealed) else { return };
        encode_record(&mut s.buf, s.count, id, self.seq, self.durable);
        s.sealed = true;
        self.seq += 1;
        self.next = s.at + 1 + s.count as u32;
    }
    /// Hands sealed segments to the host until it is busy.
    fn drain(&mut self, host: &dyn LogHost) -> Result<(), IoError> {
        while let Some(s) = self.queue.front().filter(|s| s.sealed) {
            match host.append(&s.buf[..(1 + s.count) * BLOCK]) {
                Ok(()) => {}
                Err(IoError::Pending) => break,
                Err(e) => return Err(e),
            }
            if let Some(s) = self.queue.pop_front() && self.spare.len() <= MAX_QUEUED { self.spare.push(s.buf) }
        }
        Ok(())
    }
}

/// Copy-on-write disk. Writes collect in memory like a drive's write cache and reach the log when a
/// segment fills up or on `flush`; a crash leaves the disk as it was at some point after the last flush.
pub struct Overlay {
    base: Arc<dyn ReadAt>, base_id: u64, host: Arc<dyn LogHost>,
    /// Held for a whole write, so that two partial writes to one block cannot lose each other.
    writer: Mutex<()>,
    state: Mutex<State>,
}
impl Overlay {
    /// `Opening` run to completion, for callers that may block.
    pub fn open(base: Arc<dyn ReadAt>, base_id: u64, host: Arc<dyn LogHost>) -> Result<Self, IoError> { Opening::new(base, base_id, host).run() }
    /// Bytes of the disk that differ from the base, and the length the log needs to hold them so far.
    pub fn usage(&self) -> (u64, u64) {
        let st = lock(&self.state);
        let end = st.queue.back().map_or(st.next, |s| s.at + 1 + s.count as u32);
        (st.index.changed * BLOCK64, u64::from(end) * BLOCK64)
    }
    /// Fills `out` from `done` on, one run of blocks with a common source at a time.
    fn read_from(&self, offset: u64, out: &mut [u8], done: &mut usize) -> Result<(), IoError> {
        while *done < out.len() {
            let (at, out) = (offset + *done as u64, &mut out[*done..]);
            let (first, within) = (at / BLOCK64, (at % BLOCK64) as usize);
            let mut n = BLOCK - within;
            let st = lock(&self.state);
            let place = st.index.get(first);
            if let Some(s) = st.queue.iter().rev().find(|s| place > s.at) {
                n = n.min(out.len());
                out[..n].copy_from_slice(&s.buf[(place - s.at) as usize * BLOCK + within..][..n]);
            } else {
                let mut k = 1;
                while n < out.len() && k < SEGMENT_DATA as u32
                    && st.index.get(first + u64::from(k)) == if place == 0 { 0 } else { place + k } { n += BLOCK; k += 1 }
                n = n.min(out.len());
                // Neither the base nor accepted log blocks ever change, so the lock is not needed for the I/O.
                drop(st);
                if place == 0 { self.base.read_at(at, &mut out[..n])? }
                else { self.host.read_at(u64::from(place) * BLOCK64 + within as u64, &mut out[..n])? }
            }
            *done += n;
        }
        Ok(())
    }
}
impl ReadAt for Overlay {
    fn len(&self) -> u64 { self.base.len() }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        check_range(self.len(), offset, out.len())?;
        let (partial, writes) = {
            let mut st = lock(&self.state);
            let found = st.partials.iter().position(|p| p.offset == offset && p.buf.len() == out.len());
            (found.map(|i| st.partials.remove(i)), st.writes)
        };
        let mut partial = match partial {
            Some(p) => p,
            None => {
                let mut done = 0;
                match self.read_from(offset, out, &mut done) {
                    Err(IoError::Pending) if done > 0 => Partial { offset, done, buf: out.to_vec() },
                    r => return r,
                }
            }
        };
        let result = self.read_from(offset, &mut partial.buf, &mut partial.done);
        match result {
            Ok(()) => out.copy_from_slice(&partial.buf),
            Err(IoError::Pending) => {
                let mut st = lock(&self.state);
                if st.writes == writes {
                    if st.partials.len() == MAX_PARTIALS { st.partials.remove(0); }
                    st.partials.push(partial);
                }
            }
            Err(_) => {}
        }
        result
    }
}
impl WriteAt for Overlay {
    /// All or nothing: on an error, including `Pending`, no byte of the disk has changed.
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<(), IoError> {
        check_range(self.len(), offset, data.len())?;
        if data.is_empty() { return Ok(()) }
        let _writer = lock(&self.writer);
        let end = offset + data.len() as u64;
        let (first, last) = (offset / BLOCK64, (end - 1) / BLOCK64);
        {
            let mut st = lock(&self.state);
            st.drain(&*self.host)?;
            if st.queue.len() > MAX_QUEUED { return Err(IoError::Pending) }
            // Upper bound of the headers and data that could be added.
            if u64::from(st.next) + 2 * (last - first) + 4 * SEGMENT_BLOCKS as u64 > u32::MAX.into() {
                return Err(host("the overlay log is full"));
            }
        }
        // Partly written blocks need their old content, which may have to be fetched first.
        let (mut head, mut tail) = ([0; BLOCK], [0; BLOCK]);
        let whole = |b: u64| b * BLOCK64 >= offset && (b + 1) * BLOCK64 <= end;
        if !whole(first) { self.read_at(first * BLOCK64, &mut head)? }
        if last != first && !whole(last) { self.read_at(last * BLOCK64, &mut tail)? }

        let mut st = lock(&self.state);
        st.writes += 1;
        st.partials.retain(|p| p.offset >= end || p.offset + p.buf.len() as u64 <= offset);
        for block in first..=last {
            let slot = st.slot(block, self.base_id);
            if !whole(block) { slot.copy_from_slice(if block == first { &head } else { &tail }) }
            let start = block * BLOCK64;
            let (from, to) = (offset.max(start), end.min(start + BLOCK64));
            slot[(from - start) as usize..(to - start) as usize].copy_from_slice(&data[(from - offset) as usize..(to - offset) as usize]);
        }
        Ok(())
    }
    fn flush(&self) -> Result<(), IoError> {
        let _writer = lock(&self.writer);
        let end = {
            let mut st = lock(&self.state);
            if st.queue.is_empty() && st.durable == st.next { return Ok(()) }
            st.seal(self.base_id);
            st.drain(&*self.host)?;
            if !st.queue.is_empty() { return Err(IoError::Pending) }
            st.next
        };
        self.host.flush()?;
        lock(&self.state).durable = end;
        Ok(())
    }
}

/// A log in an ordinary file, for native builds.
#[cfg(unix)]
pub struct FileLog { file: std::fs::File, len: std::sync::atomic::AtomicU64 }
#[cfg(unix)]
impl FileLog {
    pub fn open(path: &std::path::Path) -> std::io::Result<Self> {
        let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)?;
        let len = file.metadata()?.len().into();
        Ok(Self { file, len })
    }
}
#[cfg(unix)]
impl LogHost for FileLog {
    fn len(&self) -> u64 { self.len.load(Ordering::Acquire) }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        check_range(self.len(), offset, out.len())?;
        std::os::unix::fs::FileExt::read_exact_at(&self.file, out, offset).map_err(|e| host(&e.to_string()))
    }
    fn append(&self, data: &[u8]) -> Result<(), IoError> {
        // After a failed write the length stays, so the next attempt overwrites the partial one.
        let len = self.len();
        std::os::unix::fs::FileExt::write_all_at(&self.file, data, len).map_err(|e| host(&e.to_string()))?;
        self.len.store(len + data.len() as u64, Ordering::Release);
        Ok(())
    }
    fn truncate(&self, len: u64) -> Result<(), IoError> {
        self.file.set_len(len).map_err(|e| host(&e.to_string()))?;
        self.len.store(len, Ordering::Release);
        Ok(())
    }
    fn flush(&self) -> Result<(), IoError> { self.file.sync_data().map_err(|e| host(&e.to_string())) }
}

// Shared-memory layout used with web/storage.js, in 32-bit words. Keep both sides in step.
const MAIL_MAGIC: u32 = u32::from_le_bytes(*b"N42M");
const POSTED: usize = 4;
const COMPLETED: usize = 5;
const FILES_AT: usize = 16;
const FILE_WORDS: usize = 4;
const FILES: usize = 8;
const RING_AT: usize = FILES_AT + FILES * FILE_WORDS;
const SLOT_WORDS: usize = 8;
const QUEUED: u32 = 1;
const DONE: u32 = 2;
const FAILED: u32 = 3;
const OP_READ: u32 = 1;
const OP_WRITE: u32 = 2;
const OP_TRUNCATE: u32 = 3;
const OP_FLUSH: u32 = 4;
const OP_CLOSE: u32 = 5;

fn worker_error(code: u32) -> IoError {
    host(match code {
        1 => "reading the file failed; it may have been moved or changed",
        2 => "writing to browser storage failed",
        3 => "browser storage is full",
        4 => "browser storage is in use by another tab",
        5 => "this browser has no synchronous file storage",
        6 => "storage is closed",
        _ => "the storage worker failed",
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Use { Free, Read, FailedRead(u32), Write, Flush(u64), Close }
#[derive(Clone, Copy)]
struct SlotInfo { used_for: Use, busy: bool, stale: bool, file: usize, offset: u64, len: usize, touched: u64 }
#[derive(Clone, Copy, Default)]
struct FileInfo { len: u64, open: bool, changes: u64, synced: u64, flushing: bool, error: Option<u32> }
struct Track { slots: Vec<SlotInfo>, files: [FileInfo; FILES], clock: u64, closing: bool, closed: bool }

/// Requests to the storage worker (web/storage.js) in shared memory. The worker serves them strictly
/// in order; finished reads stay in their slots as a cache.
pub struct Mailbox {
    words: ManuallyDrop<Box<[AtomicU32]>>,
    slots: usize, slot_bytes: usize, data_at: usize,
    notify: fn(&AtomicU32),
    track: Mutex<Track>,
}
impl Mailbox {
    /// `slots` is a power of two of at least 32, `slot_bytes` a power of two of at least `SEGMENT_BYTES`.
    /// `notify` must wake every thread waiting on the word (`memory.atomic.notify`).
    pub fn new(slots: usize, slot_bytes: usize, notify: fn(&AtomicU32)) -> Arc<Self> {
        assert!(slots >= 32 && slots.is_power_of_two() && slot_bytes >= SEGMENT_BYTES && slot_bytes.is_power_of_two());
        let data_at = (RING_AT + slots + slots * SLOT_WORDS).next_multiple_of(BLOCK / 4);
        let words: Vec<_> = (0..data_at + slots * (slot_bytes / 4)).map(|_| AtomicU32::new(0)).collect();
        for (at, v) in [(1, slots), (2, slot_bytes), (3, FILES), (6, data_at * 4)] { words[at].store(v as u32, Ordering::Relaxed) }
        words[0].store(MAIL_MAGIC, Ordering::Release);
        let free = SlotInfo { used_for: Use::Free, busy: false, stale: false, file: 0, offset: 0, len: 0, touched: 0 };
        let track = Track { slots: vec![free; slots], files: Default::default(), clock: 0, closing: false, closed: false };
        Arc::new(Self { words: ManuallyDrop::new(words.into()), slots, slot_bytes, data_at, notify, track: Mutex::new(track) })
    }
    /// Address to pass to the storage worker.
    pub fn address(&self) -> usize { self.words.as_ptr() as usize }
    /// Counts served requests; the worker notifies it, so a thread can sleep until a `Pending` may be over.
    pub fn completed(&self) -> &AtomicU32 { &self.words[COMPLETED] }
    /// Asks the worker to flush and close every file. `Ok` once it has; other calls then fail.
    pub fn close(&self) -> Result<(), IoError> {
        let mut t = lock(&self.track);
        self.reap(&mut t);
        if t.closed { return Ok(()) }
        if !t.closing {
            let i = acquire(&mut t).ok_or(IoError::Pending)?;
            self.post(&mut t, i, Use::Close, OP_CLOSE, 0, 0, 0);
            t.closing = true;
        }
        Err(IoError::Pending)
    }

    fn slot_word(&self, slot: usize, word: usize) -> &AtomicU32 { &self.words[RING_AT + self.slots + slot * SLOT_WORDS + word] }
    /// Only valid for access while the worker does not own the slot.
    fn data(&self, slot: usize) -> *mut u8 {
        debug_assert!(slot < self.slots);
        // SAFETY: `slot` is below `slots`, so the result stays inside `words`.
        unsafe { self.words.as_ptr().cast_mut().cast::<u8>().add(self.data_at * 4 + slot * self.slot_bytes) }
    }
    fn post(&self, t: &mut Track, i: usize, used_for: Use, op: u32, file: usize, offset: u64, len: usize) {
        t.slots[i] = SlotInfo { used_for, busy: true, stale: false, file, offset, len, touched: t.clock };
        for (w, v) in [(1, op), (2, file as u32), (3, offset as u32), (4, (offset >> 32) as u32), (5, len as u32), (6, 0), (0, QUEUED)] {
            self.slot_word(i, w).store(v, Ordering::Relaxed);
        }
        let posted = self.words[POSTED].load(Ordering::Relaxed);
        self.words[RING_AT + posted as usize % self.slots].store(i as u32, Ordering::Relaxed);
        self.words[POSTED].store(posted.wrapping_add(1), Ordering::Release);
        (self.notify)(&self.words[POSTED]);
    }
    /// Takes back the slots the worker has finished.
    fn reap(&self, t: &mut Track) {
        for i in 0..self.slots {
            if !t.slots[i].busy { continue }
            let state = self.slot_word(i, 0).load(Ordering::Acquire);
            if state != DONE && state != FAILED { continue }
            let failed = (state == FAILED).then(|| self.slot_word(i, 6).load(Ordering::Relaxed));
            // The count is the last thing the worker ever writes, so after this the memory may be freed.
            if t.slots[i].used_for == Use::Close && self.words[COMPLETED].load(Ordering::Acquire) != self.words[POSTED].load(Ordering::Relaxed) { continue }
            let s = &mut t.slots[i];
            let f = &mut t.files[s.file];
            s.busy = false;
            s.used_for = match (s.used_for, failed) {
                (Use::Read, None) if !s.stale => Use::Read,
                (Use::Read, Some(code)) if !s.stale => Use::FailedRead(code),
                (Use::Write, Some(code)) => { f.error = Some(code); Use::Free }
                (Use::Flush(changes), _) => {
                    f.flushing = false;
                    match failed { None => f.synced = changes, code => f.error = code }
                    Use::Free
                }
                (Use::Close, _) => { t.closed = true; Use::Free }
                _ => Use::Free,
            };
        }
    }
}
impl Drop for Mailbox {
    fn drop(&mut self) {
        // Until the worker has closed it may still write here, so the memory has to stay.
        if self.track.get_mut().unwrap_or_else(PoisonError::into_inner).closed {
            // SAFETY: dropped once, here, and the worker is done with it.
            unsafe { ManuallyDrop::drop(&mut self.words) }
        }
    }
}
/// A free slot, or the least recently used finished read that the current call does not need.
fn acquire(t: &mut Track) -> Option<usize> {
    let clock = t.clock;
    let old = |s: &SlotInfo| if s.used_for == Use::Free { 0 } else { s.touched };
    (0..t.slots.len()).filter(|i| { let s = &t.slots[*i]; !s.busy && (s.used_for == Use::Free || s.touched != clock) })
        .min_by_key(|i| old(&t.slots[*i]))
}

/// One of the storage worker's files. The user's IPSW is used through `ReadAt`, a log through `LogHost`.
pub struct SharedFile { mail: Arc<Mailbox>, file: usize, chunk: usize }
impl SharedFile {
    /// `file` is the position in the worker's file list. `Pending` until the worker has opened it.
    /// `chunk` is the unit of reading and caching, a power of two from 64 KiB to a slot: large for the
    /// IPSW, small for logs. One read may cover up to a quarter of the slots, so 256 KiB always fit.
    pub fn open(mail: Arc<Mailbox>, file: usize, chunk: usize) -> Result<Self, IoError> {
        if file >= FILES || !chunk.is_power_of_two() || chunk < SEGMENT_BYTES / 4 || chunk > mail.slot_bytes { return Err(IoError::OutOfRange) }
        let word = |i: usize| mail.words[FILES_AT + file * FILE_WORDS + i].load(Ordering::Acquire);
        match word(0) {
            0 => return Err(IoError::Pending),
            1 => {}
            code => return Err(worker_error(code - 1)),
        }
        let len = u64::from(word(2)) << 32 | u64::from(word(1));
        let mut t = lock(&mail.track);
        if !t.files[file].open { t.files[file] = FileInfo { len, open: true, ..Default::default() } }
        drop(t);
        Ok(Self { mail, file, chunk })
    }
    /// The mailbox state, with finished requests taken back and `clock` advanced for this call.
    fn enter(&self) -> Result<MutexGuard<'_, Track>, IoError> {
        let mut t = lock(&self.mail.track);
        self.mail.reap(&mut t);
        t.clock += 1;
        if t.closing { return Err(worker_error(6)) }
        Ok(t)
    }
    /// Like `enter`, and fails for good once a write was lost: what follows it would leave a hole.
    fn enter_write(&self) -> Result<MutexGuard<'_, Track>, IoError> {
        let t = self.enter()?;
        match t.files[self.file].error { Some(code) => Err(worker_error(code)), None => Ok(t) }
    }
    /// The slot holding the chunk at `offset`; asks for it if there is none.
    fn chunk_slot(&self, t: &mut Track, offset: u64, need: usize) -> Result<usize, IoError> {
        let found = t.slots.iter().position(|s| s.file == self.file && s.offset == offset && !s.stale
            && matches!(s.used_for, Use::Read | Use::FailedRead(_)));
        if let Some(i) = found {
            let s = &mut t.slots[i];
            s.touched = t.clock;
            if s.busy { return Err(IoError::Pending) }
            if let Use::FailedRead(code) = s.used_for { s.used_for = Use::Free; return Err(worker_error(code)) }
            if s.len >= need { return Ok(i) }
            // Read before the log grew.
            s.used_for = Use::Free;
        }
        if let Some(i) = acquire(t) {
            let len = (t.files[self.file].len - offset).min(self.chunk as u64) as usize;
            self.mail.post(t, i, Use::Read, OP_READ, self.file, offset, len);
        }
        Err(IoError::Pending)
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        let mut t = self.enter()?;
        let file_len = t.files[self.file].len;
        check_range(file_len, offset, out.len())?;
        if out.is_empty() { return Ok(()) }
        let chunk = self.chunk as u64;
        let (first, end) = (offset / chunk, offset + out.len() as u64);
        let last = (end - 1) / chunk;
        // More could push out its own chunks for ever when several threads read.
        if last - first >= self.mail.slots as u64 / 4 { return Err(host("read too large for the storage mailbox")) }
        let mut ready = Ok(());
        for c in first..=last {
            let start = c * chunk;
            match self.chunk_slot(&mut t, start, (end.min(start + chunk) - start) as usize) {
                Ok(i) if ready.is_ok() => {
                    let from = offset.max(start);
                    let n = (end.min(start + chunk) - from) as usize;
                    let to = &mut out[(from - offset) as usize..][..n];
                    // SAFETY: the slot is not busy, so the worker does not touch it, `track` is locked, and
                    // the range lies inside the chunk, which is at most a slot long.
                    unsafe { std::ptr::copy_nonoverlapping(self.mail.data(i).add((from - start) as usize), to.as_mut_ptr(), n) }
                }
                Ok(_) => {}
                Err(IoError::Pending) => ready = Err(IoError::Pending),
                Err(e) => return Err(e),
            }
        }
        // Sequential readers get the next chunk early.
        let next = (last + 1) * chunk;
        let before = first.wrapping_sub(1).wrapping_mul(chunk);
        if next < file_len && t.slots.iter().any(|s| s.used_for == Use::Read && s.file == self.file && s.offset == before)
            && !t.slots.iter().any(|s| matches!(s.used_for, Use::Read | Use::FailedRead(_)) && s.file == self.file && s.offset == next) {
            let _ = self.chunk_slot(&mut t, next, 0);
        }
        ready
    }
}
impl ReadAt for SharedFile {
    fn len(&self) -> u64 { lock(&self.mail.track).files[self.file].len }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> { self.read(offset, out) }
}
impl LogHost for SharedFile {
    fn len(&self) -> u64 { ReadAt::len(self) }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> { self.read(offset, out) }
    fn append(&self, data: &[u8]) -> Result<(), IoError> {
        if data.len() > self.mail.slot_bytes { return Err(IoError::OutOfRange) }
        let mut t = self.enter_write()?;
        let i = acquire(&mut t).ok_or(IoError::Pending)?;
        // SAFETY: `acquire` returns slots the worker does not own, and the length was checked.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.mail.data(i), data.len()) }
        let offset = t.files[self.file].len;
        self.mail.post(&mut t, i, Use::Write, OP_WRITE, self.file, offset, data.len());
        t.files[self.file].len += data.len() as u64;
        t.files[self.file].changes += 1;
        Ok(())
    }
    fn truncate(&self, len: u64) -> Result<(), IoError> {
        let mut t = self.enter_write()?;
        if len > t.files[self.file].len { return Err(IoError::OutOfRange) }
        let i = acquire(&mut t).ok_or(IoError::Pending)?;
        for s in t.slots.iter_mut().filter(|s| s.file == self.file && matches!(s.used_for, Use::Read | Use::FailedRead(_))) {
            if s.busy { s.stale = true } else { s.used_for = Use::Free }
        }
        self.mail.post(&mut t, i, Use::Write, OP_TRUNCATE, self.file, len, 0);
        t.files[self.file].len = len;
        t.files[self.file].changes += 1;
        Ok(())
    }
    fn flush(&self) -> Result<(), IoError> {
        let mut t = self.enter_write()?;
        let f = t.files[self.file];
        if f.synced == f.changes { return Ok(()) }
        if !f.flushing && let Some(i) = acquire(&mut t) {
            self.mail.post(&mut t, i, Use::Flush(f.changes), OP_FLUSH, self.file, 0, 0);
            t.files[self.file].flushing = true;
        }
        Err(IoError::Pending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::gpt::{Gpt, SubRange};
    use std::collections::HashSet;
    use std::sync::atomic::AtomicBool;

    /// A log in memory that can refuse work and remembers what a crash would keep.
    #[derive(Default)]
    struct MemLog { bytes: Mutex<Vec<u8>>, durable: Mutex<Vec<u8>>, flaky: bool, turn: AtomicU32, stuck: AtomicBool, fetched: Mutex<HashSet<u64>> }
    impl MemLog {
        fn with(bytes: Vec<u8>) -> Arc<Self> { Arc::new(Self { bytes: Mutex::new(bytes), ..Default::default() }) }
        fn busy(&self) -> Result<(), IoError> {
            let refuse = self.stuck.load(Ordering::Relaxed) || self.flaky && self.turn.fetch_add(1, Ordering::Relaxed) % 3 != 0;
            if refuse { Err(IoError::Pending) } else { Ok(()) }
        }
        fn bytes(&self) -> Vec<u8> { lock(&self.bytes).clone() }
    }
    impl LogHost for MemLog {
        fn len(&self) -> u64 { lock(&self.bytes).len() as u64 }
        fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
            // Like a cache: the first read of an offset has to wait, later ones do not.
            if self.flaky && lock(&self.fetched).insert(offset) { return Err(IoError::Pending) }
            check_range(self.len(), offset, out.len())?;
            out.copy_from_slice(&lock(&self.bytes)[offset as usize..][..out.len()]);
            Ok(())
        }
        fn append(&self, data: &[u8]) -> Result<(), IoError> {
            assert!(data.len() <= SEGMENT_BYTES);
            self.busy()?;
            lock(&self.bytes).extend_from_slice(data);
            Ok(())
        }
        fn truncate(&self, len: u64) -> Result<(), IoError> { self.busy()?; lock(&self.bytes).truncate(len as usize); Ok(()) }
        fn flush(&self) -> Result<(), IoError> { self.busy()?; *lock(&self.durable) = self.bytes(); Ok(()) }
    }
    struct Mem(Vec<u8>);
    impl ReadAt for Mem {
        fn len(&self) -> u64 { self.0.len() as u64 }
        fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
            check_range(self.len(), offset, out.len())?;
            out.copy_from_slice(&self.0[offset as usize..][..out.len()]);
            Ok(())
        }
    }
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
        fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
        fn bytes(&mut self, n: usize) -> Vec<u8> { (0..n).map(|_| self.next() as u8).collect() }
    }
    fn retry<T>(mut f: impl FnMut() -> Result<T, IoError>) -> T {
        for _ in 0..1_000_000 {
            match f() { Err(IoError::Pending) => std::thread::yield_now(), r => return r.unwrap() }
        }
        panic!("still pending")
    }
    fn read(d: &dyn ReadAt, offset: u64, n: usize) -> Vec<u8> {
        let mut out = vec![0xa5; n];
        retry(|| d.read_at(offset, &mut out));
        out
    }
    const ID: u64 = 0x1122_3344_5566_7788;

    #[test]
    fn random_overlapping_writes_match_a_plain_buffer_across_reopen() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut model = rng.bytes(150 * BLOCK);
        let base = Arc::new(Mem(model.clone()));
        let log = Arc::new(MemLog { flaky: true, ..Default::default() });
        let mut disk = Overlay::open(base.clone(), ID, log.clone()).unwrap();
        for round in 0..1500 {
            let at = rng.below(model.len());
            let max = if round % 10 == 0 { 100 * BLOCK } else { 9000 };
            let n = rng.below(max.min(model.len() - at) + 1);
            if round % 3 == 0 {
                assert_eq!(read(&disk, at as u64, n), &model[at..at + n], "round {round}");
            } else {
                let data = rng.bytes(n);
                retry(|| disk.write_at(at as u64, &data));
                model[at..at + n].copy_from_slice(&data);
            }
            if round % 100 == 99 {
                retry(|| disk.flush());
                disk = Overlay::open(base.clone(), ID, MemLog::with(lock(&log.durable).clone())).unwrap();
                assert_eq!(read(&disk, 0, model.len()), model);
                disk = Overlay::open(base.clone(), ID, log.clone()).unwrap();
            }
        }
        assert_eq!(read(&disk, 0, model.len()), model);
    }

    #[test]
    fn a_log_cut_at_any_byte_of_the_last_record_keeps_the_earlier_records() {
        let base = Arc::new(Zero(64 * BLOCK64));
        let log = MemLog::with(Vec::new());
        let disk = Overlay::open(base.clone(), ID, log.clone()).unwrap();
        disk.write_at(100, &[1; 5000]).unwrap();
        disk.flush().unwrap();
        let before = read(&disk, 0, 64 * BLOCK);
        let start = log.bytes().len();
        disk.write_at(4000, &[2; 5000]).unwrap();
        disk.flush().unwrap();
        let after = read(&disk, 0, 64 * BLOCK);
        let full = log.bytes();
        assert_eq!(full.len(), start + 4 * BLOCK);
        let mut out = vec![0; 64 * BLOCK];
        for cut in start..=full.len() {
            let log = MemLog::with(full[..cut].to_vec());
            let disk = Overlay::open(base.clone(), ID, log.clone()).unwrap();
            disk.read_at(0, &mut out).unwrap();
            assert!(out == if cut == full.len() { &after[..] } else { &before[..] }, "cut at {cut}");
            // The log goes on from the last good record.
            if cut % 512 == 1 {
                disk.write_at(9 * BLOCK64, &[3; 10]).unwrap();
                disk.flush().unwrap();
                let disk = Overlay::open(base.clone(), ID, MemLog::with(log.bytes())).unwrap();
                assert_eq!(read(&disk, 9 * BLOCK64, 11), [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0]);
                assert_eq!(read(&disk, 0, 9 * BLOCK), &before[..9 * BLOCK]);
            }
        }
    }

    #[test]
    fn a_torn_file_header_starts_over() {
        let base = Arc::new(Zero(BLOCK64));
        let log = MemLog::with(Vec::new());
        Overlay::open(base.clone(), ID, log.clone()).unwrap();
        let full = log.bytes();
        for cut in 0..=full.len() {
            let mut bytes = full[..cut].to_vec();
            if cut == full.len() { bytes[30] ^= 1 }
            let log = MemLog::with(bytes);
            Overlay::open(base.clone(), ID, log.clone()).unwrap();
            assert!(log.bytes() == full);
        }
    }

    #[test]
    fn damaged_data_ends_an_unflushed_log_but_is_an_error_below_the_durable_mark() {
        let base = Arc::new(Zero(16 * BLOCK64));
        let log = MemLog::with(Vec::new());
        let disk = Overlay::open(base.clone(), ID, log.clone()).unwrap();
        for i in 0..3u8 { disk.write_at(u64::from(i) * BLOCK64, &[i + 1; BLOCK]).unwrap(); disk.flush().unwrap() }
        let good = log.bytes();
        // Records are at blocks 1, 3 and 5; the last knows that the log up to block 5 is durable.
        let open = |at: usize| { let mut b = good.clone(); b[at] ^= 0x40; Overlay::open(base.clone(), ID, MemLog::with(b)) };
        let disk = open(6 * BLOCK + 9).unwrap();
        assert_eq!(read(&disk, 0, 3 * BLOCK), [vec![1; BLOCK], vec![2; BLOCK], vec![0; BLOCK]].concat());
        assert!(matches!(open(3 * BLOCK + 40), Err(IoError::Corrupt(_))));
        assert!(matches!(open(9), Err(IoError::Corrupt(_))));
        assert!(matches!(Overlay::open(base.clone(), ID + 1, MemLog::with(good.clone())), Err(IoError::Corrupt(_))));
        assert!(matches!(Overlay::open(Arc::new(Zero(17 * BLOCK64)), ID, MemLog::with(good)), Err(IoError::Corrupt(_))));
    }

    #[test]
    fn unflushed_segments_survive_only_as_a_prefix() {
        let base = Arc::new(Zero(400 * BLOCK64));
        let log = MemLog::with(Vec::new());
        let disk = Overlay::open(base.clone(), ID, log.clone()).unwrap();
        for i in 0..200u64 { disk.write_at(i * BLOCK64, &[7; BLOCK]).unwrap() }
        // No flush: three full segments reached the host, the rest is lost with the process.
        drop(disk);
        let mut bytes = log.bytes();
        assert_eq!(bytes.len(), BLOCK + 3 * SEGMENT_BYTES);
        let disk = Overlay::open(base.clone(), ID, MemLog::with(bytes.clone())).unwrap();
        assert_eq!(read(&disk, 0, 200 * BLOCK), [vec![7; 189 * BLOCK], vec![0; 11 * BLOCK]].concat());
        // The second one reached the disk badly, so the third must not be used either.
        bytes[BLOCK + SEGMENT_BYTES + 5 * BLOCK] ^= 1;
        let disk = Overlay::open(base, ID, MemLog::with(bytes)).unwrap();
        assert_eq!(read(&disk, 0, 200 * BLOCK), [vec![7; 63 * BLOCK], vec![0; 137 * BLOCK]].concat());
    }

    #[test]
    fn a_log_from_before_the_system_partition_grew_keeps_everything() {
        let system: Arc<dyn ReadAt> = Arc::new(Mem(Rng(6).bytes(3 << 20)));
        let log = MemLog::with(Vec::new());
        let open = |room| {
            let base = CompositeDisk::new(system.clone(), 64 << 20, room).unwrap();
            let (id, l, inserted) = (base.id(), base.layout(), base.room());
            (Opening::new(Arc::new(base), id, log.clone()).with_room(inserted).run().unwrap(), l)
        };
        let (old, l) = open(0);
        for (at, v) in [(l.system_start + 5000, 1), (l.data_start, 2), (l.data_start + l.data_len - 4096, 3)] { old.write_at(at, &[v; 4096]).unwrap() }
        old.flush().unwrap();
        drop(old);
        let room = 8 << 20;
        for _ in 0..2 {
            let (disk, n) = open(room);
            assert_eq!((n.data_start, n.data_len, disk.len()), (l.data_start + room, l.data_len, (64 << 20) + room));
            assert_eq!(n.system_start + n.system_len, n.data_start);
            for (at, v) in [(n.system_start + 5000, 1), (n.data_start, 2), (n.data_start + n.data_len - 4096, 3)] { assert_eq!(read(&disk, at, 4096), [v; 4096]) }
            assert_eq!(Gpt::read(&disk).unwrap().partitions[1].start, n.data_start);
            // Across the end of the new part, which the second round finds again.
            let at = n.data_start - 8192;
            if read(&disk, at, 1) == [0] { disk.write_at(at, &[7; 8192]).unwrap() } else { assert_eq!(read(&disk, at, 8193), [vec![7; 8192], vec![2]].concat()) }
            disk.flush().unwrap();
        }
    }
    #[test]
    fn a_stuck_host_stops_writes_without_changing_the_disk() {
        let log = MemLog::with(Vec::new());
        let disk = Overlay::open(Arc::new(Zero(4096 * BLOCK64)), ID, log.clone()).unwrap();
        log.stuck.store(true, Ordering::Relaxed);
        // One write larger than the whole queue is still taken.
        disk.write_at(1, &vec![1; 1000 * BLOCK]).unwrap();
        assert_eq!(disk.write_at(0, &[2; 100]), Err(IoError::Pending));
        assert_eq!(disk.flush(), Err(IoError::Pending));
        assert_eq!(read(&disk, 0, 3), [0, 1, 1]);
        log.stuck.store(false, Ordering::Relaxed);
        disk.write_at(0, &[2; 100]).unwrap();
        assert_eq!(read(&disk, 98, 4), [2, 2, 1, 1]);
        assert_eq!(disk.write_at(4096 * BLOCK64 - 1, &[0; 2]), Err(IoError::OutOfRange));
        assert_eq!(disk.read_at(u64::MAX, &mut [0; 2]), Err(IoError::OutOfRange));
    }

    #[test]
    fn composite_disk_has_a_valid_gpt_and_zero_data_partition() {
        let system = Rng(5).bytes(3 * (1 << 20) + 512);
        let total = 64 << 20;
        let base = Arc::new(CompositeDisk::new(Arc::new(Mem(system.clone())), total, 0).unwrap());
        let l = base.layout();
        let last = total / SECTOR - 1;
        for (own, other, table) in [(1, last, 2), (last, 1, last - 32)] {
            let mut h = read(&*base, own * SECTOR, 512);
            assert_eq!(&h[..8], b"EFI PART");
            let crc = get32(&h, 16);
            put32(&mut h, 16, 0);
            assert_eq!(crc, crc32(0, &h[..92]));
            assert_eq!((get64(&h, 24), get64(&h, 32), get64(&h, 72)), (own, other, table));
            let entries = read(&*base, table * SECTOR, GPT_ENTRIES);
            assert_eq!(get32(&h, 88), crc32(0, &entries));
            for (i, (start, len)) in [(l.system_start, l.system_len), (l.data_start, l.data_len)].into_iter().enumerate() {
                assert_eq!(get64(&entries, i * 128 + 32) * SECTOR, start);
                assert_eq!((get64(&entries, i * 128 + 40) + 1) * SECTOR, start + len);
                assert!(start % BLOCK64 == 0 && len % BLOCK64 == 0 && get64(&entries, i * 128 + 40) <= get64(&h, 48));
            }
        }
        let parsed: Vec<_> = Gpt::read(&*base).unwrap().partitions.into_iter().map(|p| (p.start, p.len, p.name)).collect();
        assert_eq!(parsed, [(l.system_start, l.system_len, "System".into()), (l.data_start, l.data_len, "Data".into())]);
        let disk: Arc<dyn WriteAt> = Arc::new(Overlay::open(base.clone(), base.id(), MemLog::with(Vec::new())).unwrap());
        // From before the system partition to after it, with a change across its start.
        disk.write_at(l.system_start - 10, &[9; 20]).unwrap();
        let mut want = vec![0; ALIGN as usize];
        want.extend_from_slice(&system);
        want.resize(l.data_start as usize + 100, 0);
        want[..GPT_HEAD].copy_from_slice(&base.head);
        want[l.system_start as usize - 10..][..20].fill(9);
        assert!(read(&*disk, 0, want.len()) == want);

        let data = SubRange::new(disk.clone(), l.data_start, l.data_len).unwrap();
        assert!(read(&data, 0, 1 << 20).iter().all(|b| *b == 0));
        data.write_at(l.data_len - 2, &[4, 5]).unwrap();
        assert_eq!(data.write_at(l.data_len - 1, &[4, 5]), Err(IoError::OutOfRange));
        assert_eq!(read(&*disk, l.data_start + l.data_len - 4, 4), [0, 0, 4, 5]);
        assert!(CompositeDisk::new(Arc::new(Mem(system)), 4 << 20, 0).is_err());
    }

    /// Forgets a range as soon as another one is asked for, the worst cache that can still make progress.
    struct Forgetful { bytes: Vec<u8>, last: Mutex<u64> }
    impl ReadAt for Forgetful {
        fn len(&self) -> u64 { self.bytes.len() as u64 }
        fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
            if std::mem::replace(&mut *lock(&self.last), offset) != offset { return Err(IoError::Pending) }
            assert!(out.len() <= SEGMENT_BYTES);
            out.copy_from_slice(&self.bytes[offset as usize..][..out.len()]);
            Ok(())
        }
    }
    #[test]
    fn scattered_reads_finish_whatever_the_cache_and_see_writes_in_between() {
        let mut model = Rng(11).bytes(300 * BLOCK);
        let base = Forgetful { bytes: model.clone(), last: Mutex::new(u64::MAX) };
        let disk = Overlay::open(Arc::new(base), ID, MemLog::with(Vec::new())).unwrap();
        for i in (0..300).step_by(2) {
            disk.write_at(i * BLOCK64, &[i as u8; BLOCK]).unwrap();
            model[i as usize * BLOCK..][..BLOCK].fill(i as u8);
        }
        let mut out = vec![0; 299 * BLOCK];
        for _ in 0..100 { assert_eq!(disk.read_at(5, &mut out), Err(IoError::Pending)) }
        disk.write_at(0, &[0xee; BLOCK]).unwrap();
        model[..BLOCK].fill(0xee);
        assert!(read(&disk, 5, 299 * BLOCK) == model[5..][..299 * BLOCK]);
    }

    /// The worker's side of the mailbox, on a vector of files.
    fn serve(mail: &Mailbox, mut files: Vec<Vec<u8>>, fail_write: Option<u32>) -> Vec<Vec<u8>> {
        for (i, f) in files.iter().enumerate() {
            mail.words[FILES_AT + i * FILE_WORDS + 1].store(f.len() as u32, Ordering::Relaxed);
            mail.words[FILES_AT + i * FILE_WORDS].store(1, Ordering::Release);
        }
        let (mut done, mut writes) = (0u32, 0);
        loop {
            if mail.words[POSTED].load(Ordering::Acquire) == done { std::thread::yield_now(); continue }
            let i = mail.words[RING_AT + done as usize % mail.slots].load(Ordering::Relaxed) as usize;
            let w = |n| mail.slot_word(i, n).load(Ordering::Relaxed);
            let (op, offset, len) = (w(1), w(3) as usize | (w(4) as usize) << 32, w(5) as usize);
            let f = &mut files[w(2) as usize];
            // SAFETY: the slot is queued, so this thread owns its data.
            let data = unsafe { std::slice::from_raw_parts_mut(mail.data(i), len) };
            let mut state = DONE;
            match op {
                OP_READ if offset + len > f.len() => { mail.slot_word(i, 6).store(1, Ordering::Relaxed); state = FAILED }
                OP_READ => data.copy_from_slice(&f[offset..offset + len]),
                OP_WRITE if fail_write == Some(writes) => { mail.slot_word(i, 6).store(3, Ordering::Relaxed); state = FAILED }
                OP_WRITE => { assert_eq!(f.len(), offset); f.extend_from_slice(data); writes += 1 }
                OP_TRUNCATE => f.truncate(offset),
                _ => {}
            }
            mail.slot_word(i, 0).store(state, Ordering::Release);
            done = done.wrapping_add(1);
            mail.words[COMPLETED].store(done, Ordering::Release);
            if op == OP_CLOSE { return files }
        }
    }

    #[test]
    fn mailbox_streams_a_file_and_keeps_a_log() {
        let mail = Mailbox::new(32, SEGMENT_BYTES, |_| {});
        assert!(matches!(SharedFile::open(mail.clone(), 0, SEGMENT_BYTES), Err(IoError::Pending)));
        let image = Rng(77).bytes(1_234_567 / BLOCK * BLOCK);
        let files = vec![image.clone(), Vec::new()];
        let shared = mail.clone();
        let worker = std::thread::spawn(move || serve(&shared, files, None));
        let base = Arc::new(retry(|| SharedFile::open(mail.clone(), 0, SEGMENT_BYTES)));
        let log = Arc::new(retry(|| SharedFile::open(mail.clone(), 1, 65536)));
        let disk = Overlay::open(base.clone(), ID, log.clone()).unwrap();
        let (mut rng, mut model) = (Rng(3), image);
        for round in 0..3000 {
            let at = rng.below(model.len());
            let n = rng.below(20000.min(model.len() - at) + 1);
            if round % 2 == 0 {
                let data = rng.bytes(n);
                retry(|| disk.write_at(at as u64, &data));
                model[at..at + n].copy_from_slice(&data);
            } else {
                assert!(read(&disk, at as u64, n) == model[at..at + n], "round {round}");
            }
            if round % 500 == 0 { retry(|| disk.flush()) }
        }
        retry(|| disk.flush());
        // The worker already has the whole file open, so a second overlay reads it back through the mailbox.
        let again = Overlay::open(base, ID, log.clone()).unwrap();
        for at in (0..model.len()).step_by(100_000) {
            let n = 100_000.min(model.len() - at);
            assert!(read(&again, at as u64, n) == model[at..at + n]);
        }
        assert!(matches!(LogHost::read_at(&*log, 0, &mut vec![0; 9 * 65536]), Err(IoError::Host(_))));
        retry(|| mail.close());
        assert!(matches!(log.append(&[0]), Err(IoError::Host(_))));
        let files = worker.join().unwrap();
        assert_eq!(files[1].len() as u64, LogHost::len(&*log));
    }

    #[test]
    fn a_lost_write_fails_every_later_write() {
        let mail = Mailbox::new(32, SEGMENT_BYTES, |_| {});
        let shared = mail.clone();
        let worker = std::thread::spawn(move || serve(&shared, vec![Vec::new()], Some(1)));
        let log = Arc::new(retry(|| SharedFile::open(mail.clone(), 0, 65536)));
        let disk = Overlay::open(Arc::new(Zero(BLOCK64)), ID, log.clone()).unwrap();
        disk.write_at(0, &[1; 9]).unwrap();
        let flush = || loop { match disk.flush() { Err(IoError::Pending) => std::thread::yield_now(), r => return r } };
        assert!(matches!(flush(), Err(IoError::Host(_))));
        assert!(matches!(flush(), Err(IoError::Host(_))));
        assert!(matches!(log.append(&[0]), Err(IoError::Host(_))));
        retry(|| mail.close());
        worker.join().unwrap();
    }
}
