//! ZIP and ZIP64 archives with random access to stored and deflated members.
//!
//! The root image of an IPSW is a 1.9 GB deflated member. One pass over it records a restart point
//! every `SPAN` output bytes, holding only the earlier bytes that later matches refer to. After that,
//! any byte is at most one span of decoding away. The restart points can be saved and reloaded.
use super::gpt::{SubRange, check_range};
use super::{IoError, ReadAt};
use inflate::{Inflater, MIN_INPUT, Status, Track, WINDOW};
use std::sync::{Arc, Mutex, MutexGuard};

const MAX_DIRECTORY: u64 = 64 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Stored,
    Deflated,
    Other(u16),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub method: Method,
    pub encrypted: bool,
    pub crc32: u32,
    /// Size after decompression.
    pub len: u64,
    pub packed_len: u64,
    header_offset: u64,
}

pub struct Zip {
    src: Arc<dyn ReadAt>,
    entries: Vec<Entry>,
}

fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}
fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn le64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
const fn corrupt<T>(why: &'static str) -> Result<T, IoError> {
    Err(IoError::Corrupt(why))
}

impl Zip {
    /// Reads the central directory. After `Pending`, call again.
    pub fn open(src: Arc<dyn ReadAt>) -> Result<Self, IoError> {
        let (count, at, size) = find_directory(&*src)?;
        if size > MAX_DIRECTORY || count > size / 46 {
            return corrupt("ZIP directory size");
        }
        let mut dir = vec![0u8; size as usize];
        src.read_at(at, &mut dir)?;
        let mut entries = Vec::with_capacity(count as usize);
        let mut rest = &dir[..];
        for _ in 0..count {
            let (entry, used) = parse_entry(rest)?;
            entries.push(entry);
            rest = &rest[used..];
        }
        Ok(Self { src, entries })
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn find(&self, name: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Opens one member of this archive. Cheap: no member data is read yet.
    pub fn open_entry(&self, entry: &Entry) -> Result<Member, IoError> {
        if entry.encrypted {
            return corrupt("ZIP member is encrypted");
        }
        let mut local = [0u8; 30];
        if entry.header_offset.checked_add(30).is_none_or(|end| end > self.src.len()) {
            return corrupt("ZIP local header offset");
        }
        self.src.read_at(entry.header_offset, &mut local)?;
        if &local[..4] != b"PK\x03\x04" {
            return corrupt("ZIP local header signature");
        }
        let start = entry.header_offset + 30 + le16(&local, 26) as u64 + le16(&local, 28) as u64;
        let packed = SubRange::new(self.src.clone(), start, entry.packed_len)
            .map_err(|_| IoError::Corrupt("ZIP member extends past the archive"))?;
        match entry.method {
            Method::Stored if entry.len != entry.packed_len => corrupt("ZIP stored member size"),
            Method::Stored => Ok(Member::Stored { data: packed, crc32: entry.crc32 }),
            Method::Deflated => Ok(Member::Deflated(Deflated::new(packed, entry.len, entry.crc32))),
            Method::Other(_) => corrupt("ZIP compression method not supported"),
        }
    }
}

/// Entry count, offset and size of the central directory.
fn find_directory(src: &dyn ReadAt) -> Result<(u64, u64, u64), IoError> {
    const EOCD: usize = 22;
    const LOCATOR: usize = 20;
    let total = src.len();
    let mut tail = vec![0u8; total.min((EOCD + 0xffff + LOCATOR) as u64) as usize];
    let tail_at = total - tail.len() as u64;
    src.read_at(tail_at, &mut tail)?;
    // The comment has to end exactly at the end of the file, so a signature inside it is skipped.
    let Some(at) = (0..(tail.len() + 1).saturating_sub(EOCD)).rev().find(|&i| {
        &tail[i..i + 4] == b"PK\x05\x06" && i + EOCD + le16(&tail, i + 20) as usize == tail.len()
    }) else {
        return corrupt("not a ZIP archive");
    };
    let end = &tail[at..];
    let (mut count, mut size, mut offset) = (le16(end, 10) as u64, le32(end, 12) as u64, le32(end, 16) as u64);
    let mut limit = tail_at + at as u64;
    let is_zip64 = count == 0xffff || size == 0xffff_ffff || offset == 0xffff_ffff;
    if is_zip64 && at >= LOCATOR && &tail[at - LOCATOR..at - LOCATOR + 4] == b"PK\x06\x07" {
        let record_at = le64(&tail, at - LOCATOR + 8);
        let mut record = [0u8; 56];
        if record_at.checked_add(56).is_none_or(|e| e > limit) {
            return corrupt("ZIP64 directory record offset");
        }
        src.read_at(record_at, &mut record)?;
        if &record[..4] != b"PK\x06\x06" {
            return corrupt("ZIP64 directory record signature");
        }
        (count, size, offset) = (le64(&record, 32), le64(&record, 40), le64(&record, 48));
        limit = record_at;
    }
    if offset.checked_add(size).is_none_or(|e| e > limit) {
        return corrupt("ZIP directory bounds");
    }
    Ok((count, offset, size))
}

fn parse_entry(d: &[u8]) -> Result<(Entry, usize), IoError> {
    const FIXED: usize = 46;
    if d.len() < FIXED || &d[..4] != b"PK\x01\x02" {
        return corrupt("ZIP directory entry");
    }
    let name_end = FIXED + le16(d, 28) as usize;
    let extra_end = name_end + le16(d, 30) as usize;
    let used = extra_end + le16(d, 32) as usize;
    if used > d.len() {
        return corrupt("ZIP directory entry");
    }
    let (mut packed_len, mut len, mut header_offset) = (le32(d, 20) as u64, le32(d, 24) as u64, le32(d, 42) as u64);
    let mut extra = &d[name_end..extra_end];
    while extra.len() >= 4 {
        let size = le16(extra, 2) as usize;
        let Some(mut body) = extra.get(4..4 + size) else { break };
        if le16(extra, 0) == 1 {
            // ZIP64 sizes: present only for the fields that are saturated, in this order.
            for field in [&mut len, &mut packed_len, &mut header_offset] {
                if *field == 0xffff_ffff {
                    if body.len() < 8 {
                        return corrupt("ZIP64 extra field");
                    }
                    *field = le64(body, 0);
                    body = &body[8..];
                }
            }
            break;
        }
        extra = &extra[4 + size..];
    }
    let entry = Entry {
        name: String::from_utf8_lossy(&d[FIXED..name_end]).into_owned(),
        method: match le16(d, 10) {
            0 => Method::Stored,
            8 => Method::Deflated,
            m => Method::Other(m),
        },
        encrypted: le16(d, 8) & 1 != 0,
        crc32: le32(d, 16),
        len,
        packed_len,
        header_offset,
    };
    Ok((entry, used))
}

/// The uncompressed contents of one archive member.
pub enum Member {
    Stored { data: SubRange, crc32: u32 },
    Deflated(Deflated),
}

impl Member {
    /// Reads and checks a whole member of at most `limit` bytes. After `Pending`, call again.
    pub fn read_all(&self, limit: usize) -> Result<Vec<u8>, IoError> {
        if self.len() > limit as u64 {
            return Err(IoError::OutOfRange);
        }
        if let Member::Deflated(d) = self {
            while !d.build_index(u64::MAX)? {}
        }
        let mut out = vec![0u8; self.len() as usize];
        self.read_at(0, &mut out)?;
        match self {
            Member::Stored { crc32: want, .. } if crc32(0, &out) != *want => corrupt("ZIP member checksum"),
            _ => Ok(out),
        }
    }
}

impl ReadAt for Member {
    fn len(&self) -> u64 {
        match self {
            Member::Stored { data, .. } => data.len(),
            Member::Deflated(d) => d.len(),
        }
    }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        match self {
            Member::Stored { data, .. } => data.read_at(offset, out),
            Member::Deflated(d) => d.read_at(offset, out),
        }
    }
}

/// Output bytes between restart points; doubled whenever the index would outgrow `MAX_INDEX`.
const SPAN: u64 = 256 << 10;
const MAX_INDEX: usize = 64 << 20;
/// Largest stretch served from one decode; its bytes stay buffered until the read succeeds.
const PIECE: usize = 256 << 10;
const SCAN_STEP: u64 = 128 << 10;
const INDEX_MAGIC: &[u8; 8] = b"n42dfl\0\x01";
const INDEX_HEADER: usize = 56;
const CHECKPOINT_BYTES: usize = 24;

/// Random access to a raw DEFLATE stream of known length and CRC-32.
///
/// A read past the indexed part first indexes up to there, so call `build_index` beforehand to do
/// that work in slices. After `Pending`, repeat the same call: reads of up to 256 KiB continue where
/// they stopped, longer ones may decode again. One lock is held while decoding, so concurrent readers
/// take turns.
pub struct Deflated {
    packed: SubRange,
    len: u64,
    crc32: u32,
    state: Mutex<State>,
}

struct State {
    index: Index,
    /// Present until the whole member has been indexed and its checksum has matched.
    scan: Option<Box<Scan>>,
    reader: Cursor,
    failed: Option<&'static str>,
}

/// Decoder position for one multiple of the span.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Checkpoint {
    /// Next bit to decode, and where the block containing it starts.
    bit: u64,
    block: u64,
    /// A match cut in two by the restart point.
    pending_len: u16,
    pending_dist: u16,
    /// Start of this point's bytes in `Index::history`; they end where the next point's start.
    history: u32,
}

struct Index {
    span: u64,
    points: Vec<Checkpoint>,
    /// Runs of `start: u16, len: u16, bytes`, `start` counting from 32 KiB before the point.
    history: Vec<u8>,
}

struct Scan {
    cursor: Cursor,
    /// Output bytes checked and indexed so far.
    done: u64,
    crc: u32,
    track: Track,
}

impl Index {
    fn new() -> Self {
        Self { span: SPAN, points: Vec::new(), history: Vec::new() }
    }
    fn history(&self, i: usize) -> &[u8] {
        let end = self.points.get(i + 1).map_or(self.history.len(), |p| p.history as usize);
        &self.history[self.points[i].history as usize..end]
    }
    /// Drops every second point.
    fn thin(&mut self) {
        let (mut kept, mut bytes) = (0, 0);
        for i in (0..self.points.len()).step_by(2) {
            let from = self.points[i].history as usize;
            let n = self.history(i).len();
            self.history.copy_within(from..from + n, bytes);
            self.points[kept] = Checkpoint { history: bytes as u32, ..self.points[i] };
            kept += 1;
            bytes += n;
        }
        self.points.truncate(kept);
        self.history.truncate(bytes);
        self.span *= 2;
    }
}

impl Scan {
    fn new() -> Self {
        Self {
            cursor: Cursor::new(1 << 20, WINDOW + 2 * SCAN_STEP as usize),
            done: 0,
            crc: 0,
            track: Track::default(),
        }
    }

    /// Indexes the next stretch. Returns true once the stream has ended and its checksum matched.
    fn step(&mut self, src: &SubRange, len: u64, crc: u32, index: &mut Index) -> Result<bool, IoError> {
        if self.done < len {
            let next_point = index.points.len() as u64 * index.span;
            if self.done == next_point {
                let inf = &self.cursor.inflater;
                index.points.push(Checkpoint {
                    bit: inf.bit,
                    block: inf.block,
                    pending_len: inf.pending_len,
                    pending_dist: inf.pending_dist,
                    history: index.history.len() as u32,
                });
                self.track.clear();
            }
            let point = (index.points.len() as u64 - 1) * index.span;
            let track_end = (point + WINDOW as u64).min(len);
            let tracking = self.done < track_end;
            let target =
                if tracking { track_end } else { (self.done + SCAN_STEP).min(point + index.span).min(len) };
            // Saving the history needs the bytes before the point as well.
            let keep = if tracking { point.saturating_sub(WINDOW as u64) } else { self.done };
            let track = tracking.then_some((&mut self.track, point));
            self.cursor.advance(src, keep, target, track)?;
            self.crc = crc32(self.crc, self.cursor.bytes(self.done, target));
            self.done = target;
            if tracking {
                self.save_history(point, index);
                if index.history.len() + index.points.len() * size_of::<Checkpoint>() > MAX_INDEX {
                    index.thin();
                }
            }
            if self.done < len {
                return Ok(false);
            }
        }
        self.cursor.finish(src)?;
        if self.crc != crc {
            return corrupt("ZIP member checksum");
        }
        Ok(true)
    }

    fn save_history(&self, point: u64, index: &mut Index) {
        if point == 0 {
            return;
        }
        let mut at = 0;
        while let Some(start) = self.track.next(at, true) {
            let mut end = self.track.next(start, false).unwrap_or(WINDOW);
            // A gap shorter than a run header is cheaper to store.
            while let Some(more) = self.track.next(end, true).filter(|&m| m - end <= 4) {
                end = self.track.next(more, false).unwrap_or(WINDOW);
            }
            let from = point - WINDOW as u64;
            index.history.extend_from_slice(&(start as u16).to_le_bytes());
            index.history.extend_from_slice(&((end - start) as u16).to_le_bytes());
            index.history.extend_from_slice(self.cursor.bytes(from + start as u64, from + end as u64));
            at = end;
        }
    }
}

/// A decoder with buffered input and output.
struct Cursor {
    inflater: Inflater,
    /// Set while the decoder state is usable.
    valid: bool,
    input: Vec<u8>,
    input_at: u64,
    input_len: usize,
    output: Vec<u8>,
    output_at: u64,
    output_len: usize,
    /// Earliest offset whose bytes are real; anything before is sparse history.
    real_from: u64,
}

impl Cursor {
    fn new(input: usize, output: usize) -> Self {
        Self {
            inflater: Inflater::new(),
            valid: true,
            input: vec![0; input],
            input_at: 0,
            input_len: 0,
            output: vec![0; output],
            output_at: 0,
            output_len: 0,
            real_from: 0,
        }
    }
    fn end(&self) -> u64 {
        self.output_at + self.output_len as u64
    }
    fn bytes(&self, from: u64, to: u64) -> &[u8] {
        &self.output[(from - self.output_at) as usize..(to - self.output_at) as usize]
    }

    /// Makes the input buffer hold what the decoder needs next. Returns whether it reaches the end.
    fn fill(&mut self, src: &SubRange) -> Result<bool, IoError> {
        let at = self.inflater.bit / 8;
        let input_end = self.input_at + self.input_len as u64;
        if at < self.input_at || at > input_end {
            (self.input_at, self.input_len) = (at.min(src.len()), 0);
        } else if input_end - at < MIN_INPUT as u64 && input_end < src.len() {
            self.input.copy_within((at - self.input_at) as usize..self.input_len, 0);
            (self.input_at, self.input_len) = (at, (input_end - at) as usize);
        } else {
            return Ok(input_end == src.len());
        }
        let from = self.input_at + self.input_len as u64;
        let n = (src.len() - from).min((self.input.len() - self.input_len) as u64) as usize;
        src.read_at(from, &mut self.input[self.input_len..self.input_len + n])?;
        self.input_len += n;
        Ok(from + n as u64 == src.len())
    }

    /// Decodes up to `target`, keeping everything from `keep` on in the output buffer.
    fn advance(
        &mut self,
        src: &SubRange,
        keep: u64,
        target: u64,
        mut track: Option<(&mut Track, u64)>,
    ) -> Result<(), IoError> {
        while self.end() < target {
            let eof = self.fill(src)?;
            if self.output_len == self.output.len() {
                let from = keep.min(self.end() - WINDOW as u64);
                let shift = (from - self.output_at) as usize;
                self.output.copy_within(shift.., 0);
                self.output_at = from;
                self.output_len -= shift;
                self.real_from = self.real_from.max(from);
            }
            let limit = ((target - self.output_at).min(self.output.len() as u64)) as usize;
            let track = track.as_mut().map(|(t, point)| (&mut **t, (*point - self.output_at) as usize));
            let input = &self.input[..self.input_len];
            let status =
                self.inflater.run(input, self.input_at, eof, &mut self.output[..limit], &mut self.output_len, track);
            if status.map_err(IoError::Corrupt)? == Status::Done && self.end() < target {
                return corrupt("DEFLATE stream is shorter than declared");
            }
        }
        Ok(())
    }

    /// Consumes the end of the stream, which must follow the current position with no more output.
    fn finish(&mut self, src: &SubRange) -> Result<(), IoError> {
        loop {
            let eof = self.fill(src)?;
            let input = &self.input[..self.input_len];
            let (output, mut len) = (&mut self.output[..self.output_len], self.output_len);
            match self.inflater.run(input, self.input_at, eof, output, &mut len, None).map_err(IoError::Corrupt)? {
                Status::NeedInput => {}
                Status::Full => return corrupt("DEFLATE stream is longer than declared"),
                Status::Done if self.inflater.bit.div_ceil(8) != src.len() => {
                    return corrupt("data after the DEFLATE stream");
                }
                Status::Done => return Ok(()),
            }
        }
    }

    fn restore(&mut self, src: &SubRange, point: u64, p: Checkpoint, history: &[u8]) -> Result<(), IoError> {
        self.valid = false;
        self.inflater.seek(p.block);
        if p.bit != p.block {
            // Re-read the block's header, then jump into its body.
            let eof = self.fill(src)?;
            self.inflater.enter_block(&self.input[..self.input_len], self.input_at, eof, p.bit).map_err(IoError::Corrupt)?;
        }
        (self.inflater.pending_len, self.inflater.pending_dist) = (p.pending_len, p.pending_dist);
        self.output_len = point.min(WINDOW as u64) as usize;
        self.output_at = point - self.output_len as u64;
        self.real_from = point;
        let mut rest = history;
        while !rest.is_empty() {
            let (start, len) = (le16(rest, 0) as usize, le16(rest, 2) as usize);
            self.output[start..start + len].copy_from_slice(&rest[4..4 + len]);
            rest = &rest[4 + len..];
        }
        self.valid = true;
        Ok(())
    }
}

impl Deflated {
    pub fn new(packed: SubRange, len: u64, crc32: u32) -> Self {
        let mut reader = Cursor::new(128 << 10, WINDOW + PIECE + (64 << 10));
        reader.valid = false;
        let state = State { index: Index::new(), scan: Some(Box::new(Scan::new())), reader, failed: None };
        Self { packed, len, crc32, state: Mutex::new(state) }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Bytes indexed so far.
    pub fn indexed(&self) -> u64 {
        self.lock().scan.as_ref().map_or(self.len, |s| s.done)
    }

    /// Indexes about `budget` more output bytes. Returns true once the whole member is indexed and
    /// its checksum has matched.
    pub fn build_index(&self, budget: u64) -> Result<bool, IoError> {
        let mut s = self.lock();
        let stop = s.scan.as_ref().map_or(0, |scan| scan.done.saturating_add(budget));
        while s.scan.as_ref().is_some_and(|scan| scan.done < stop || scan.done == self.len) {
            self.step(&mut s)?;
        }
        Ok(s.scan.is_none())
    }

    fn step(&self, s: &mut State) -> Result<(), IoError> {
        if let Some(why) = s.failed {
            return corrupt(why);
        }
        let Some(scan) = &mut s.scan else { return Ok(()) };
        match scan.step(&self.packed, self.len, self.crc32, &mut s.index) {
            Ok(true) => s.scan = None,
            Ok(false) => {}
            Err(e) => {
                if let IoError::Corrupt(why) = e {
                    s.failed = Some(why);
                }
                return Err(e);
            }
        }
        Ok(())
    }

    fn read_piece(&self, s: &mut State, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        loop {
            // A point is usable once the 32 KiB after it have been scanned for matches reaching back.
            let point = offset / s.index.span * s.index.span;
            match &s.scan {
                Some(scan) if scan.done < point.saturating_add(WINDOW as u64) => self.step(s)?,
                _ => break,
            }
        }
        let i = (offset / s.index.span) as usize;
        let point = i as u64 * s.index.span;
        let r = &mut s.reader;
        if !r.valid || offset < r.real_from || r.end() < point {
            let p = *s.index.points.get(i).ok_or(IoError::OutOfRange)?;
            r.restore(&self.packed, point, p, s.index.history(i))?;
        }
        let end = offset + out.len() as u64;
        if let Err(e) = r.advance(&self.packed, offset, end, None) {
            r.valid = e == IoError::Pending;
            return Err(e);
        }
        out.copy_from_slice(r.bytes(offset, end));
        Ok(())
    }

    /// The finished index, for storing next to the image; `None` while incomplete.
    pub fn save_index(&self) -> Option<Vec<u8>> {
        let s = self.lock();
        if s.scan.is_some() {
            return None;
        }
        let x = &s.index;
        let mut out = Vec::with_capacity(INDEX_HEADER + x.points.len() * CHECKPOINT_BYTES + x.history.len());
        out.extend_from_slice(INDEX_MAGIC);
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&self.crc32.to_le_bytes());
        for v in [self.len, self.packed.len(), x.span, x.points.len() as u64, x.history.len() as u64] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for p in &x.points {
            out.extend_from_slice(&p.bit.to_le_bytes());
            out.extend_from_slice(&p.block.to_le_bytes());
            out.extend_from_slice(&p.pending_len.to_le_bytes());
            out.extend_from_slice(&p.pending_dist.to_le_bytes());
            out.extend_from_slice(&p.history.to_le_bytes());
        }
        out.extend_from_slice(&x.history);
        let sum = crc32(0, &out[12..]);
        out[8..12].copy_from_slice(&sum.to_le_bytes());
        Some(out)
    }

    /// Installs an index written by `save_index` for the same member, skipping the first pass.
    pub fn load_index(&self, saved: &[u8]) -> Result<(), IoError> {
        let index = self.parse_index(saved).ok_or(IoError::Corrupt("saved DEFLATE index does not fit this member"))?;
        let mut s = self.lock();
        s.index = index;
        s.scan = None;
        s.failed = None;
        s.reader.valid = false;
        Ok(())
    }

    fn parse_index(&self, d: &[u8]) -> Option<Index> {
        if d.len() < INDEX_HEADER || &d[..8] != INDEX_MAGIC || crc32(0, &d[12..]) != le32(d, 8) {
            return None;
        }
        let (span, count, bytes) = (le64(d, 32), le64(d, 40), le64(d, 48));
        if le32(d, 12) != self.crc32
            || le64(d, 16) != self.len
            || le64(d, 24) != self.packed.len()
            || span < SPAN
            || !span.is_power_of_two()
            || count != self.len.div_ceil(span)
            || bytes > u32::MAX as u64
        {
            return None;
        }
        let table = usize::try_from(count).ok()?.checked_mul(CHECKPOINT_BYTES)?;
        let body = &d[INDEX_HEADER..];
        if table.checked_add(bytes as usize)? != body.len() {
            return None;
        }
        let (table, history) = body.split_at(table);
        let points: Vec<_> = table
            .chunks_exact(CHECKPOINT_BYTES)
            .map(|c| Checkpoint {
                bit: le64(c, 0),
                block: le64(c, 8),
                pending_len: le16(c, 16),
                pending_dist: le16(c, 18),
                history: le32(c, 20),
            })
            .collect();
        for (i, p) in points.iter().enumerate() {
            let end = points.get(i + 1).map_or(history.len(), |n| n.history as usize);
            let reach = if i == 0 { 0 } else { WINDOW };
            if p.block > p.bit
                || p.bit > self.packed.len() * 8
                || p.pending_len > 258
                || p.pending_dist as usize > reach
                || (p.pending_len > 0 && p.pending_dist == 0)
            {
                return None;
            }
            let mut runs = history.get(p.history as usize..end)?;
            while !runs.is_empty() {
                if runs.len() < 4 {
                    return None;
                }
                let (start, len) = (le16(runs, 0) as usize, le16(runs, 2) as usize);
                if start + len > reach {
                    return None;
                }
                runs = runs.get(4 + len..)?;
            }
        }
        Some(Index { span, points, history: history.to_vec() })
    }
}

impl ReadAt for Deflated {
    fn len(&self) -> u64 {
        self.len
    }
    fn read_at(&self, mut offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        check_range(self.len, offset, out.len())?;
        let mut s = self.lock();
        for piece in out.chunks_mut(PIECE) {
            self.read_piece(&mut s, offset, piece)?;
            offset += piece.len() as u64;
        }
        Ok(())
    }
}

static CRC_TABLES: [[u32; 256]; 16] = {
    let mut t = [[0u32; 256]; 16];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = (c >> 1) ^ (0xedb8_8320 & (c & 1).wrapping_neg());
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut n = 1;
    while n < 16 {
        let mut i = 0;
        while i < 256 {
            let c = t[n - 1][i];
            t[n][i] = (c >> 8) ^ t[0][(c & 0xff) as usize];
            i += 1;
        }
        n += 1;
    }
    t
};

/// CRC-32 as used by ZIP, GPT and UDIF. Start with 0; pass the previous result to continue.
pub fn crc32(crc: u32, data: &[u8]) -> u32 {
    let t = &CRC_TABLES;
    let mut c = !crc;
    let (blocks, rest) = data.as_chunks::<16>();
    for b in blocks {
        let x = (u128::from_le_bytes(*b) ^ c as u128).to_le_bytes();
        c = t[15][x[0] as usize]
            ^ t[14][x[1] as usize]
            ^ t[13][x[2] as usize]
            ^ t[12][x[3] as usize]
            ^ t[11][x[4] as usize]
            ^ t[10][x[5] as usize]
            ^ t[9][x[6] as usize]
            ^ t[8][x[7] as usize]
            ^ t[7][x[8] as usize]
            ^ t[6][x[9] as usize]
            ^ t[5][x[10] as usize]
            ^ t[4][x[11] as usize]
            ^ t[3][x[12] as usize]
            ^ t[2][x[13] as usize]
            ^ t[1][x[14] as usize]
            ^ t[0][x[15] as usize];
    }
    for &b in rest {
        c = (c >> 8) ^ t[0][((c ^ b as u32) & 0xff) as usize];
    }
    !c
}

/// DEFLATE (RFC 1951) and zlib (RFC 1950) decoding.
pub mod inflate {
    pub const WINDOW: usize = 32768;
    /// `run` needs at least this many input bytes, or the end of the stream: a whole dynamic block
    /// header (3 + 14 + 19 * 3 + 316 * 14 bits) fits.
    pub const MIN_INPUT: usize = 600;

    const LL_BITS: u32 = 11;
    const DIST_BITS: u32 = 8;
    const CL_BITS: u32 = 7;

    // Table entry: bits 0-7 code length, 8-11 extra bits (or subtable index bits), 16-30 value.
    const LITERAL: u32 = 1 << 31;
    const SPECIAL: u32 = 1 << 15;
    const SUBTABLE: u32 = 1 << 14;
    const END: u32 = 1 << 13;

    const fn bases<const N: usize>(first: usize, start: u32, group: usize) -> [u32; N] {
        let mut t = [SPECIAL; N];
        let (mut i, mut base) = (first, start);
        while i < N {
            // `group` codes share each extra-bit count, starting with two groups of zero.
            let k = i - first;
            let extra = if k < 2 * group { 0 } else { (k / group - 1) as u32 };
            t[i] = base << 16 | extra << 8;
            base += 1 << extra;
            i += 1;
        }
        t
    }
    const LL_VALUES: [u32; 288] = {
        let mut t = bases::<288>(257, 3, 4);
        let mut i = 0;
        while i < 256 {
            t[i] = LITERAL | (i as u32) << 16;
            i += 1;
        }
        t[256] = SPECIAL | END;
        t[285] = 258 << 16;
        t[286] = SPECIAL;
        t[287] = SPECIAL;
        t
    };
    const DIST_VALUES: [u32; 32] = {
        let mut t = [SPECIAL; 32];
        let known = bases::<30>(0, 1, 2);
        let mut i = 0;
        while i < 30 {
            t[i] = known[i];
            i += 1;
        }
        t
    };
    const CL_VALUES: [u32; 19] = {
        let mut t = [0; 19];
        let mut i = 0;
        while i < 19 {
            t[i] = (i as u32) << 16;
            i += 1;
        }
        t
    };

    /// Fills a decoding table: `1 << root` direct entries, then subtables for longer codes.
    fn build(table: &mut [u32], root: u32, lens: &[u8], values: &[u32], allow_single: bool) -> Result<(), &'static str> {
        let mut count = [0u16; 16];
        for &l in lens {
            count[l as usize] += 1;
        }
        let used = lens.len() - count[0] as usize;
        count[0] = 0;
        let mut left = 1i32;
        for &c in &count[1..] {
            left = left * 2 - c as i32;
            if left < 0 {
                return Err("DEFLATE code is over-subscribed");
            }
        }
        let size = 1usize << root;
        if left > 0 {
            // The only incomplete codes in use are "none" and one 1-bit code.
            if !allow_single || used > 1 || count[1] as usize != used {
                return Err("DEFLATE code is incomplete");
            }
            table[..size].fill(SPECIAL);
        }
        let mut next = [0u16; 16];
        for l in 1..16 {
            next[l] = next[l - 1] + count[l - 1];
        }
        let mut sorted = [0u16; 320];
        for (sym, &l) in lens.iter().enumerate() {
            if l != 0 {
                sorted[next[l as usize] as usize] = sym as u16;
                next[l as usize] += 1;
            }
        }

        let (mut code, mut at) = (0u32, 0);
        let (mut free, mut prefix, mut sub, mut sub_bits) = (size, usize::MAX, 0, 0);
        for l in 1..16u32 {
            code <<= 1;
            for n in (1..=count[l as usize]).rev() {
                let value = values[sorted[at] as usize] | l;
                at += 1;
                // Codes arrive most significant bit first.
                let bits = (code.reverse_bits() >> (32 - l)) as usize;
                code += 1;
                if l <= root {
                    for e in table[bits..size].iter_mut().step_by(1 << l) {
                        *e = value;
                    }
                    continue;
                }
                if bits & (size - 1) != prefix {
                    prefix = bits & (size - 1);
                    // Codes with this prefix are consecutive: widen until they fill the subtable.
                    sub_bits = l - root;
                    let mut room = (1i32 << sub_bits) - n as i32;
                    while room > 0 && sub_bits + root < 15 {
                        sub_bits += 1;
                        room = room * 2 - count[(sub_bits + root) as usize] as i32;
                    }
                    sub = free;
                    free += 1 << sub_bits;
                    if free > table.len() {
                        return Err("DEFLATE code table overflow");
                    }
                    table[prefix] = SPECIAL | SUBTABLE | (sub as u32) << 16 | sub_bits << 8 | root;
                }
                for e in table[sub + (bits >> root)..sub + (1 << sub_bits)].iter_mut().step_by(1 << (l - root)) {
                    *e = value;
                }
            }
        }
        Ok(())
    }

    struct Bits<'a> {
        input: &'a [u8],
        at: usize,
    }
    impl Bits<'_> {
        /// Up to 16 bits without consuming them; zeros past the end.
        fn peek(&self, n: u32) -> u32 {
            let byte = |i| self.input.get(self.at / 8 + i).copied().unwrap_or(0) as u32;
            (byte(0) | byte(1) << 8 | byte(2) << 16) >> (self.at % 8) & ((1 << n) - 1)
        }
        fn take(&mut self, n: u32) -> u32 {
            let v = self.peek(n);
            self.at += n as usize;
            v
        }
    }

    /// Which of the `WINDOW` bytes before a restart point are read by matches after it.
    pub struct Track([u64; WINDOW / 64]);
    impl Default for Track {
        fn default() -> Self {
            Self([0; WINDOW / 64])
        }
    }
    impl Track {
        pub fn clear(&mut self) {
            self.0.fill(0);
        }
        fn mark(&mut self, from: usize, to: usize) {
            for i in from..to {
                self.0[i / 64] |= 1 << (i % 64);
            }
        }
        /// The first byte at or after `at` that is (`true`) or is not (`false`) used.
        pub fn next(&self, at: usize, used: bool) -> Option<usize> {
            let flip = if used { 0 } else { u64::MAX };
            let mut mask = u64::MAX << (at % 64);
            for (i, &word) in self.0.iter().enumerate().skip(at / 64) {
                let hits = (word ^ flip) & mask;
                if hits != 0 {
                    return Some(i * 64 + hits.trailing_zeros() as usize);
                }
                mask = u64::MAX;
            }
            None
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Status {
        /// Call again with more input, starting at byte `bit / 8`.
        NeedInput,
        /// The output is full and the stream has more to give.
        Full,
        Done,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Phase {
        Header,
        Stored(u32),
        Codes,
        Done,
    }

    /// Resumable decoder. All positions are absolute bit offsets into the compressed stream.
    pub struct Inflater {
        pub bit: u64,
        /// Start of the current block's header.
        pub block: u64,
        /// Rest of a match that did not fit in the output.
        pub pending_len: u16,
        pub pending_dist: u16,
        phase: Phase,
        last: bool,
        // Sizes cover the worst case for 288 (32) symbols of at most 15 bits.
        ll: [u32; 2400],
        dist: [u32; 512],
    }

    impl Default for Inflater {
        fn default() -> Self {
            Self::new()
        }
    }

    #[inline(always)]
    fn lookup(table: &[u32], root: u32, bits: u64) -> u32 {
        let e = table[bits as usize & ((1 << root) - 1)];
        if e & SUBTABLE == 0 {
            return e;
        }
        let i = (bits >> root) as usize & ((1 << (e >> 8 & 15)) - 1);
        table[(e >> 16) as usize + i]
    }

    #[inline(always)]
    fn copy_exact(out: &mut [u8], pos: usize, dist: usize, len: usize) {
        if dist >= len {
            out.copy_within(pos - dist..pos - dist + len, pos);
        } else {
            for i in pos..pos + len {
                out[i] = out[i - dist];
            }
        }
    }

    impl Inflater {
        pub fn new() -> Self {
            Self {
                bit: 0,
                block: 0,
                pending_len: 0,
                pending_dist: 0,
                phase: Phase::Header,
                last: false,
                ll: [SPECIAL; 2400],
                dist: [SPECIAL; 512],
            }
        }

        /// Restarts at the block header at `bit`.
        pub fn seek(&mut self, bit: u64) {
            self.bit = bit;
            self.block = bit;
            self.pending_len = 0;
            self.phase = Phase::Header;
            self.last = false;
        }

        /// Reads the header at the current position, then continues from `bit` inside that block.
        pub fn enter_block(&mut self, input: &[u8], base: u64, eof: bool, bit: u64) -> Result<(), &'static str> {
            const BAD: &str = "DEFLATE restart point";
            if !self.header(input, base, eof)? {
                return Err(BAD);
            }
            let skip = bit.checked_sub(self.bit).ok_or(BAD)?;
            match &mut self.phase {
                Phase::Stored(left) if skip % 8 == 0 && skip / 8 <= *left as u64 => *left -= (skip / 8) as u32,
                Phase::Codes => {}
                _ => return Err(BAD),
            }
            self.bit = bit;
            Ok(())
        }

        /// Decodes from `input`, whose first byte is byte `base` of the stream, into `out[*pos..]`.
        /// `out[..*pos]` is the history matches may refer to. `input` must include byte `bit / 8`
        /// and hold `MIN_INPUT` bytes from there on unless it reaches the end (`eof`). `track`
        /// records references to before the given index of `out`.
        pub fn run(
            &mut self,
            input: &[u8],
            base: u64,
            eof: bool,
            out: &mut [u8],
            pos: &mut usize,
            mut track: Option<(&mut Track, usize)>,
        ) -> Result<Status, &'static str> {
            if self.pending_len > 0 {
                let (len, dist) = (self.pending_len as usize, self.pending_dist as usize);
                let n = len.min(out.len() - *pos);
                if dist == 0 || dist > *pos {
                    return Err("DEFLATE distance too far back");
                }
                if let Some((t, start)) = &mut track {
                    note(t, *start, *pos, dist, n);
                }
                copy_exact(out, *pos, dist, n);
                *pos += n;
                self.pending_len -= n as u16;
                if self.pending_len > 0 {
                    return Ok(Status::Full);
                }
            }
            loop {
                match self.phase {
                    Phase::Done => return Ok(Status::Done),
                    Phase::Header => {
                        if !self.header(input, base, eof)? {
                            return Ok(Status::NeedInput);
                        }
                        continue;
                    }
                    Phase::Stored(left) => {
                        let at = (self.bit / 8 - base) as usize;
                        let have = input.len().saturating_sub(at);
                        let n = (left as usize).min(have).min(out.len() - *pos);
                        out[*pos..*pos + n].copy_from_slice(&input[at..at + n]);
                        *pos += n;
                        self.bit += n as u64 * 8;
                        let left = left - n as u32;
                        self.phase = Phase::Stored(left);
                        if left > 0 {
                            return match (*pos == out.len(), eof) {
                                (true, _) => Ok(Status::Full),
                                (_, false) => Ok(Status::NeedInput),
                                _ => Err(TRUNCATED),
                            };
                        }
                    }
                    Phase::Codes => {
                        let track = track.as_mut().map(|(t, start)| (&mut **t, *start));
                        let stop = match track {
                            Some(_) => self.codes::<true>(input, base, eof, out, pos, track)?,
                            None => self.codes::<false>(input, base, eof, out, pos, None)?,
                        };
                        if let Some(status) = stop {
                            return Ok(status);
                        }
                    }
                }
                // The block has ended.
                self.block = self.bit;
                self.phase = if self.last { Phase::Done } else { Phase::Header };
            }
        }

        /// Parses a block header; returns false if more input is needed.
        fn header(&mut self, input: &[u8], base: u64, eof: bool) -> Result<bool, &'static str> {
            let mut r = Bits { input, at: (self.bit - base * 8) as usize };
            if !eof && input.len() * 8 < r.at + (MIN_INPUT - 1) * 8 {
                return Ok(false);
            }
            let last = r.take(1) == 1;
            let phase = match r.take(2) {
                0 => {
                    r.at = r.at.next_multiple_of(8);
                    let len = r.take(16);
                    if r.take(16) != len ^ 0xffff && r.at <= input.len() * 8 {
                        return Err("DEFLATE stored block length");
                    }
                    Phase::Stored(len)
                }
                1 => {
                    let mut lens = [8u8; 288];
                    lens[144..256].fill(9);
                    lens[256..280].fill(7);
                    build(&mut self.ll, LL_BITS, &lens, &LL_VALUES, false)?;
                    build(&mut self.dist, DIST_BITS, &[5; 32], &DIST_VALUES, false)?;
                    Phase::Codes
                }
                2 => {
                    self.dynamic_header(&mut r)?;
                    Phase::Codes
                }
                _ => return Err("DEFLATE block type"),
            };
            if r.at > input.len() * 8 {
                return Err(TRUNCATED);
            }
            self.block = self.bit;
            self.bit = base * 8 + r.at as u64;
            self.last = last;
            self.phase = phase;
            Ok(true)
        }

        fn dynamic_header(&mut self, r: &mut Bits) -> Result<(), &'static str> {
            const ORDER: [u8; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
            let ll_count = r.take(5) as usize + 257;
            let dist_count = r.take(5) as usize + 1;
            let cl_count = r.take(4) as usize + 4;
            if ll_count > 286 || dist_count > 30 {
                return Err("DEFLATE code count");
            }
            let mut cl_lens = [0u8; 19];
            for &sym in &ORDER[..cl_count] {
                cl_lens[sym as usize] = r.take(3) as u8;
            }
            let mut cl = [0u32; 1 << CL_BITS];
            build(&mut cl, CL_BITS, &cl_lens, &CL_VALUES, false)?;

            let mut lens = [0u8; 286 + 30];
            let lens = &mut lens[..ll_count + dist_count];
            let mut i = 0;
            while i < lens.len() {
                let e = cl[r.peek(CL_BITS) as usize];
                r.take(e & 0xff);
                let (value, repeat) = match e >> 16 {
                    16 if i == 0 => return Err("DEFLATE repeat with no previous length"),
                    16 => (lens[i - 1], 3 + r.take(2)),
                    17 => (0, 3 + r.take(3)),
                    18 => (0, 11 + r.take(7)),
                    l => (l as u8, 1),
                };
                lens.get_mut(i..i + repeat as usize).ok_or("DEFLATE repeat past the last code")?.fill(value);
                i += repeat as usize;
            }
            let (ll_lens, dist_lens) = lens.split_at(ll_count);
            if ll_lens[256] == 0 {
                return Err("DEFLATE block has no end code");
            }
            build(&mut self.ll, LL_BITS, ll_lens, &LL_VALUES, true)?;
            build(&mut self.dist, DIST_BITS, dist_lens, &DIST_VALUES, true)
        }

        /// Decodes symbols. `None` means the block ended.
        fn codes<const TRACK: bool>(
            &mut self,
            input: &[u8],
            base: u64,
            eof: bool,
            out: &mut [u8],
            pos: &mut usize,
            mut track: Option<(&mut Track, usize)>,
        ) -> Result<Option<Status>, &'static str> {
            let mut ip = (self.bit / 8 - base) as usize;
            let mut p = *pos;
            // `bits` holds `n` valid bits. In the fast loop there may be valid bits above those too.
            let (mut bits, mut n) = (0u64, 0u32);
            let skip = self.bit as u32 % 8;
            if skip != 0 {
                bits = (input[ip] >> skip) as u64;
                n = 8 - skip;
                ip += 1;
            }
            let (ll, dt) = (&self.ll, &self.dist);

            macro_rules! refill {
                () => {
                    let word: [u8; 8] = input[ip..ip + 8].try_into().unwrap();
                    bits |= u64::from_le_bytes(word) << n;
                    ip += (63 - n as usize) >> 3;
                    n |= 56;
                };
            }
            macro_rules! consume {
                ($count:expr) => {
                    let c = $count;
                    bits >>= c;
                    n -= c;
                };
            }
            macro_rules! leave {
                ($result:expr) => {{
                    self.bit = (base + ip as u64) * 8 - n as u64;
                    *pos = p;
                    return Ok($result);
                }};
            }
            /// Adds a base value and its extra bits, which follow the code.
            fn value(e: u32, bits: u64) -> (usize, u32) {
                let (code, extra) = (e & 0xff, e >> 8 & 15);
                let v = (e >> 16 & 0x7fff) + ((bits >> code) as u32 & ((1 << extra) - 1));
                (v as usize, code + extra)
            }

            // A pass uses at most 15 input bytes and writes at most 3 + 258 + 15 output bytes.
            while ip + 16 <= input.len() && p + 280 <= out.len() {
                refill!();
                let mut e = ll[bits as usize & ((1 << LL_BITS) - 1)];
                if e & LITERAL != 0 {
                    // Literals found directly take at most 11 bits, so four fit in one refill.
                    let w: &mut [u8; 4] = (&mut out[p..p + 4]).try_into().unwrap();
                    let mut k = 0;
                    loop {
                        w[k] = (e >> 16) as u8;
                        k += 1;
                        consume!(e & 0xff);
                        if k == 4 {
                            break;
                        }
                        e = ll[bits as usize & ((1 << LL_BITS) - 1)];
                        if e & LITERAL == 0 {
                            break;
                        }
                    }
                    p += k;
                    if k == 4 {
                        continue;
                    }
                    refill!();
                }
                if e & SPECIAL != 0 {
                    if e & SUBTABLE != 0 {
                        e = lookup(ll, LL_BITS, bits);
                    }
                    if e & LITERAL != 0 {
                        out[p] = (e >> 16) as u8;
                        p += 1;
                        consume!(e & 0xff);
                        continue;
                    }
                    if e & SPECIAL != 0 {
                        if e & END == 0 {
                            return Err(BAD_CODE);
                        }
                        n -= e & 0xff;
                        leave!(None);
                    }
                }
                let (len, used) = value(e, bits);
                consume!(used);
                let e = lookup(dt, DIST_BITS, bits);
                if e & SPECIAL != 0 {
                    return Err(BAD_CODE);
                }
                let (dist, used) = value(e, bits);
                consume!(used);
                if dist > p {
                    return Err("DEFLATE distance too far back");
                }
                if TRACK && let Some((t, start)) = &mut track {
                    note(t, *start, p, dist, len);
                }
                let from = p - dist;
                if dist >= 16 {
                    // May write up to 15 bytes too many; later output replaces them.
                    let mut i = 0;
                    while i < len {
                        let chunk: [u8; 16] = out[from + i..from + i + 16].try_into().unwrap();
                        out[p + i..p + i + 16].copy_from_slice(&chunk);
                        i += 16;
                    }
                } else if dist == 1 {
                    let b = out[from];
                    out[p..p + len].fill(b);
                } else {
                    for i in p..p + len {
                        out[i] = out[i - dist];
                    }
                }
                p += len;
            }

            // Near either end: one symbol at a time, consumed only if it is complete.
            bits &= (1 << n) - 1;
            loop {
                while n < 56 && ip < input.len() {
                    bits |= (input[ip] as u64) << n;
                    n += 8;
                    ip += 1;
                }
                if n < 48 && !eof {
                    leave!(Some(Status::NeedInput));
                }
                let e = lookup(ll, LL_BITS, bits);
                let code = e & 0xff;
                if code > n {
                    return Err(TRUNCATED);
                }
                if e & LITERAL != 0 {
                    if p == out.len() {
                        leave!(Some(Status::Full));
                    }
                    out[p] = (e >> 16) as u8;
                    p += 1;
                    consume!(code);
                } else if e & END != 0 {
                    n -= code;
                    leave!(None);
                } else if e & SPECIAL != 0 {
                    return Err(BAD_CODE);
                } else {
                    let (len, used) = value(e, bits);
                    let e = lookup(dt, DIST_BITS, bits >> used);
                    let (dist, more) = value(e, bits >> used);
                    if used + more > n {
                        return Err(TRUNCATED);
                    }
                    if e & SPECIAL != 0 {
                        return Err(BAD_CODE);
                    }
                    if p == out.len() {
                        leave!(Some(Status::Full));
                    }
                    if dist > p {
                        return Err("DEFLATE distance too far back");
                    }
                    let now = len.min(out.len() - p);
                    if TRACK && let Some((t, start)) = &mut track {
                        note(t, *start, p, dist, now);
                    }
                    copy_exact(out, p, dist, now);
                    p += now;
                    consume!(used + more);
                    if now < len {
                        (self.pending_len, self.pending_dist) = ((len - now) as u16, dist as u16);
                        leave!(Some(Status::Full));
                    }
                }
            }
        }
    }

    const TRUNCATED: &str = "DEFLATE stream is truncated";
    const BAD_CODE: &str = "DEFLATE code is invalid";

    /// Marks the part of a match that lies before output index `start`.
    fn note(track: &mut Track, start: usize, pos: usize, dist: usize, len: usize) {
        let from = pos - dist;
        if from < start {
            // Distances never exceed the window and `pos >= start`, so this cannot underflow.
            let bias = WINDOW - (start - from);
            track.mark(bias, bias + len.min(start - from));
        }
    }

    /// Decodes a zlib stream that must produce exactly `out.len()` bytes.
    pub fn zlib(inflater: &mut Inflater, input: &[u8], out: &mut [u8]) -> Result<(), &'static str> {
        let &[cmf, flags, ref body @ ..] = input else { return Err("zlib header") };
        if cmf & 0x8f != 8 || (cmf as u32 * 256 + flags as u32) % 31 != 0 || flags & 0x20 != 0 {
            return Err("zlib header");
        }
        inflater.seek(0);
        let mut pos = 0;
        match inflater.run(body, 0, true, out, &mut pos, None)? {
            Status::Done if pos == out.len() => {}
            Status::Full => return Err("zlib stream is longer than declared"),
            _ => return Err("zlib stream is shorter than declared"),
        }
        let at = inflater.bit.div_ceil(8) as usize;
        let sum = body.get(at..at + 4).ok_or("zlib checksum is missing")?;
        if adler32(out) != u32::from_be_bytes(sum.try_into().unwrap()) {
            return Err("zlib checksum");
        }
        Ok(())
    }

    pub fn adler32(data: &[u8]) -> u32 {
        const MOD: u32 = 65521;
        let (mut a, mut b) = (1u32, 0u32);
        // 5552 is the most bytes that cannot overflow `b`.
        for block in data.chunks(5552) {
            let (groups, rest) = block.as_chunks::<16>();
            for g in groups {
                let (mut sum, mut weighted) = (0u32, 0u32);
                for (i, &x) in g.iter().enumerate() {
                    sum += x as u32;
                    weighted += (16 - i as u32) * x as u32;
                }
                b += a * 16 + weighted;
                a += sum;
            }
            for &x in rest {
                a += x as u32;
                b += a;
            }
            a %= MOD;
            b %= MOD;
        }
        b << 16 | a
    }
}

#[cfg(test)]
pub(super) mod testutil {
    use super::*;

    pub struct Mem(pub Vec<u8>);
    impl ReadAt for Mem {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
            check_range(self.len(), offset, out.len())?;
            out.copy_from_slice(&self.0[offset as usize..offset as usize + out.len()]);
            Ok(())
        }
    }

    /// Answers `Pending` first. With `forgetful`, only the latest request is ready the next time.
    pub struct Slow {
        pub data: Mem,
        pub forgetful: bool,
        pub ready: Mutex<Vec<(u64, usize)>>,
    }
    impl Slow {
        pub fn new(data: Vec<u8>, forgetful: bool) -> Self {
            Self { data: Mem(data), forgetful, ready: Mutex::default() }
        }
    }
    impl ReadAt for Slow {
        fn len(&self) -> u64 {
            self.data.len()
        }
        fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
            let mut ready = self.ready.lock().unwrap();
            let request = (offset, out.len());
            let hit = ready.contains(&request);
            if self.forgetful {
                ready.clear();
            }
            if !hit {
                ready.push(request);
                return Err(IoError::Pending);
            }
            self.data.read_at(offset, out)
        }
    }
    /// Repeats a call while it is pending; fails if it never finishes.
    pub fn retry<T>(mut f: impl FnMut() -> Result<T, IoError>) -> Result<T, IoError> {
        for _ in 0..10_000 {
            match f() {
                Err(IoError::Pending) => {}
                done => return done,
            }
        }
        panic!("no progress");
    }

    pub struct Rng(pub u64);
    impl Rng {
        pub fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    /// Noise, text, runs and copies from up to a full window back.
    pub fn sample(len: usize, seed: u64) -> Vec<u8> {
        let mut r = Rng(seed);
        let mut d: Vec<u8> = Vec::with_capacity(len + 5000);
        while d.len() < len {
            let n = 1 + r.below(5000);
            match r.below(5) {
                0 | 1 => d.extend((0..n).map(|_| r.below(256) as u8)),
                2 => d.extend((0..n).map(|_| b"etaoin shrdlu"[r.below(13)])),
                3 => d.resize(d.len() + n, r.below(256) as u8),
                _ if d.len() > WINDOW => {
                    let from = d.len() - if r.below(2) == 0 { WINDOW } else { 1 + r.below(WINDOW) };
                    (from..from + n).for_each(|i| d.push(d[i]));
                }
                _ => {}
            }
        }
        d.truncate(len);
        d
    }

    #[derive(Default)]
    struct BitWriter {
        out: Vec<u8>,
        acc: u64,
        n: u32,
    }
    impl BitWriter {
        fn put(&mut self, v: u32, n: u32) {
            self.acc |= (v as u64) << self.n;
            self.n += n;
            while self.n >= 8 {
                self.out.push(self.acc as u8);
                self.acc >>= 8;
                self.n -= 8;
            }
        }
        fn align(&mut self) {
            if self.n > 0 {
                self.put(0, 8 - self.n);
            }
        }
        fn code(&mut self, codes: &[(u32, u32)], sym: usize) {
            let (v, n) = codes[sym];
            assert!(n > 0);
            self.put(v, n);
        }
    }
    /// Canonical codes, already bit-reversed for writing.
    fn codes(lens: &[u8]) -> Vec<(u32, u32)> {
        let mut out = vec![(0, 0); lens.len()];
        let mut code = 0u32;
        for l in 1..16u32 {
            code <<= 1;
            for (i, _) in lens.iter().enumerate().filter(|(_, x)| **x as u32 == l) {
                out[i] = (code.reverse_bits() >> (32 - l), l);
                code += 1;
            }
        }
        out
    }
    /// Lengths of a random complete code with `n` symbols of at most 15 bits.
    fn random_lens(n: usize, r: &mut Rng) -> Vec<u8> {
        let mut leaves = vec![0u8];
        while leaves.len() < n {
            // Splitting recent leaves more often gives deep codes.
            let i = if r.below(3) == 0 { leaves.len() - 1 } else { r.below(leaves.len()) };
            if leaves[i] < 15 {
                leaves[i] += 1;
                leaves.push(leaves[i]);
            }
        }
        for i in (1..n).rev() {
            leaves.swap(i, r.below(i + 1));
        }
        leaves
    }

    /// Raw DEFLATE with stored, fixed and dynamic blocks and random codes. Not a good compressor.
    pub fn deflate(data: &[u8], seed: u64) -> Vec<u8> {
        const LEN: [(u32, u32); 29] = {
            let mut t = [(0, 0); 29];
            let (mut i, mut base) = (0, 3);
            while i < 28 {
                let extra = if i < 8 { 0 } else { i as u32 / 4 - 1 };
                t[i] = (base, extra);
                base += 1 << extra;
                i += 1;
            }
            t[28] = (258, 0);
            t
        };
        let mut r = Rng(seed);
        let mut w = BitWriter::default();
        let mut last_seen = std::collections::HashMap::new();
        let mut at = 0;
        loop {
            let end = data.len().min(at + 1 + r.below(60_000));
            w.put((end == data.len()) as u32, 1);
            let kind = r.below(3) as u32;
            w.put(kind, 2);
            let (ll, dist) = match kind {
                0 => {
                    w.align();
                    w.put((end - at) as u32, 16);
                    w.put((end - at) as u32 ^ 0xffff, 16);
                    w.out.extend_from_slice(&data[at..end]);
                    at = end;
                    if end == data.len() {
                        break;
                    }
                    continue;
                }
                1 => {
                    let lens: Vec<u8> = (0..288).map(|i| [8, 9, 7, 8][(i > 143) as usize + (i > 255) as usize + (i > 279) as usize]).collect();
                    (codes(&lens), codes(&[5; 32]))
                }
                _ => {
                    let (ll, dist) = (random_lens(286, &mut r), random_lens(30, &mut r));
                    w.put(29, 5);
                    w.put(29, 5);
                    w.put(15, 4);
                    // 13 four-bit and 6 five-bit codes are complete.
                    let cl: Vec<u8> = (0..19).map(|i| 4 + (i > 12) as u8).collect();
                    for i in [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15] {
                        w.put(cl[i] as u32, 3);
                    }
                    let cl = codes(&cl);
                    let all = [&ll[..], &dist].concat();
                    let mut i = 0;
                    while i < all.len() {
                        let run = all[i..].iter().skip(1).take(6).take_while(|&&l| l == all[i]).count();
                        w.code(&cl, all[i] as usize);
                        i += 1;
                        if run >= 3 {
                            w.code(&cl, 16);
                            w.put(run as u32 - 3, 2);
                            i += run;
                        }
                    }
                    (codes(&ll), codes(&dist))
                }
            };
            while at < end {
                let key = data.get(at..at + 4).map(|k| <[u8; 4]>::try_from(k).unwrap());
                let seen: Option<usize> = key.and_then(|k| last_seen.insert(k, at));
                let from = seen.filter(|&s| at - s <= WINDOW).unwrap_or(at);
                let n = if from == at { 0 } else { (0..258.min(end - at)).take_while(|&i| data[from + i] == data[at + i]).count() };
                if n < 3 {
                    w.code(&ll, data[at] as usize);
                    at += 1;
                    continue;
                }
                let sym = LEN.iter().rposition(|&(base, _)| base as usize <= n).unwrap();
                w.code(&ll, 257 + sym);
                w.put(n as u32 - LEN[sym].0, LEN[sym].1);
                let (d, mut sym, mut base, mut extra) = ((at - from) as u32, 0, 1, 0);
                while base + (1 << extra) <= d {
                    base += 1 << extra;
                    sym += 1;
                    extra = if sym < 4 { 0 } else { sym as u32 / 2 - 1 };
                }
                w.code(&dist, sym);
                w.put(d - base, extra);
                at += n;
            }
            w.code(&ll, 256);
            if end == data.len() {
                break;
            }
        }
        w.align();
        w.out
    }

    pub fn zlib(data: &[u8], seed: u64) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        out.extend(deflate(data, seed));
        out.extend(inflate::adler32(data).to_be_bytes());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::*;
    use super::*;

    /// Output of zlib 1.2 at level 9: the cubes of 0..70, each followed by a comma.
    const ZLIB: &[u8] = b"\x78\xda\x25\x90\xb9\x01\x04\x31\x08\x03\x1b\x52\xc0\x2b\xa0\xff\xc6\x4e\xbe\x8d\x1c\x58\xe8\x19\
          \x83\x63\x11\x03\x16\x3c\x1a\xe1\x44\x56\xa2\x3d\x30\x71\x70\x33\x83\x67\x3a\x7c\x42\x42\xbf\x91\
          \xba\x0a\x99\xd3\x28\x3b\xa2\xce\xa5\xdf\x0c\x70\xfb\xb0\xef\xe2\x82\xba\x30\xd6\xca\xd5\x39\xb2\
          \xd8\x50\x42\x53\x19\x3e\x3d\x84\x1f\x37\x9f\x61\x07\xa2\x72\x4f\xbe\xef\x34\x6e\xce\x91\x31\x5c\
          \x64\x5f\x0e\xf2\xd2\x0a\x15\xfb\x12\xc9\x26\xda\xd8\xca\xac\x9d\x80\x24\x7e\xaa\xff\x6e\xb9\x17\
          \x8e\x29\xdb\xc5\x5c\xdb\x60\xdb\xb7\x70\xfe\xb6\xdd\x64\x2a\xd7\x54\x25\xe1\x6e\x7d\xa1\x67\x58\
          \xf7\xa6\x7f\x43\x83\xad\xe2\x65\x34\x35\xaf\xdd\x51\xf5\x9e\x7a\x74\xc8\x37\x59\xe5\x29\x46\x2e\
          \xe3\x93\xcb\xb5\xac\x11\xd6\x39\xf7\xe0\xfd\x17\x04\x6f\x1d\x91\x62\x22\x64\x72\x2e\x41\x63\xb8\
          \xb0\x89\xdd\x43\xa0\x2d\x25\x74\x69\x36\x4c\xa4\x7e\x84\x4f\xea\xb6\xc3\x0f\xcc\xce\x4f\xc8";

    #[test]
    fn checksums() {
        assert_eq!(crc32(0, b"123456789"), 0xcbf4_3926);
        assert_eq!(inflate::adler32(b"Wikipedia"), 0x11e6_0398);
        let d = sample(100_000, 3);
        for cut in [0, 1, 15, 16, 17, 50_001] {
            assert_eq!(crc32(crc32(0, &d[..cut]), &d[cut..]), crc32(0, &d));
        }
        let (a, b) = [0xff; 100_000].iter().fold((1u32, 0u32), |(a, b), &x| {
            let a = (a + x as u32) % 65521;
            (a, (b + a) % 65521)
        });
        assert_eq!(inflate::adler32(&[0xff; 100_000]), b << 16 | a);
    }

    #[test]
    fn decodes_real_zlib_output() {
        let want: String = (0..70u32).map(|i| format!("{},", i * i * i)).collect();
        let mut out = vec![0; want.len()];
        let mut inf = Inflater::new();
        inflate::zlib(&mut inf, ZLIB, &mut out).unwrap();
        assert_eq!(out, want.as_bytes());
        for (input, len) in [(ZLIB, want.len() - 1), (ZLIB, want.len() + 1), (&ZLIB[..ZLIB.len() - 1], want.len())] {
            assert!(inflate::zlib(&mut inf, input, &mut vec![0; len]).is_err());
        }
        let mut bad = ZLIB.to_vec();
        *bad.last_mut().unwrap() ^= 1;
        assert_eq!(inflate::zlib(&mut inf, &bad, &mut out), Err("zlib checksum"));
    }

    /// Decodes in slices of the given sizes, moving the input window each time.
    fn sliced(packed: &[u8], out: &mut [u8], input: usize, output: usize) -> Result<(), &'static str> {
        let mut inf = Inflater::new();
        let mut pos = 0;
        loop {
            let from = (inf.bit / 8) as usize;
            let to = packed.len().min(from + input);
            let limit = out.len().min(pos + output);
            match inf.run(&packed[from..to], from as u64, to == packed.len(), &mut out[..limit], &mut pos, None)? {
                Status::Done => return if pos == out.len() { Ok(()) } else { Err("short") },
                Status::Full if pos == out.len() => return Err("long"),
                _ => {}
            }
        }
    }

    #[test]
    fn decodes_any_slicing() {
        for seed in 1..60 {
            let d = sample(200_000, seed);
            let packed = deflate(&d, seed + 100);
            let mut out = vec![0; d.len()];
            let mut r = Rng(seed);
            sliced(&packed, &mut out, usize::MAX / 2, usize::MAX / 2).unwrap();
            assert!(out == d);
            out.fill(0);
            sliced(&packed, &mut out, MIN_INPUT + r.below(1000), 1 + r.below(2000)).unwrap();
            assert!(out == d);
        }
        for d in [vec![], vec![9]] {
            for seed in 1..10 {
                let mut out = vec![0; d.len()];
                sliced(&deflate(&d, seed), &mut out, 600, 600).unwrap();
                assert_eq!(out, d);
            }
        }
    }

    #[test]
    fn damaged_streams_fail_cleanly() {
        let mut r = Rng(77);
        for seed in 1..400 {
            let d = sample(3000, seed);
            let packed = deflate(&d, seed);
            let mut out = vec![0; d.len()];
            let cut = r.below(packed.len());
            assert!(sliced(&packed[..cut], &mut out, 700, 5000).is_err());
            let mut bad = packed.clone();
            for _ in 0..1 + r.below(4) {
                bad[r.below(packed.len())] ^= 1 << r.below(8);
            }
            let whole = sliced(&bad, &mut out, usize::MAX / 2, usize::MAX / 2);
            let first = out.clone();
            assert_eq!(whole.is_ok(), sliced(&bad, &mut out, 611, 97).is_ok());
            assert!(whole.is_err() || first == out);
        }
        for bad in [&[7u8][..], &[1, 1, 0, 0, 0], &[], &[5, 0xff, 0xff]] {
            assert!(sliced(bad, &mut [0; 8], 600, 600).is_err());
        }
    }

    struct Item<'a> {
        name: &'a str,
        method: u16,
        flags: u16,
        crc: u32,
        packed: &'a [u8],
        len: u64,
    }
    fn archive(items: &[Item], zip64: bool, comment: &[u8]) -> Vec<u8> {
        let (mut out, mut dir) = (Vec::new(), Vec::new());
        for i in items {
            let at = out.len() as u64;
            let small = |v: u64| if zip64 { u32::MAX } else { v as u32 }.to_le_bytes();
            let common = |extra: u16| {
                let mut h = Vec::new();
                h.extend([45, 0]);
                h.extend(i.flags.to_le_bytes());
                h.extend(i.method.to_le_bytes());
                h.extend([0; 4]);
                h.extend(i.crc.to_le_bytes());
                h.extend(small(i.packed.len() as u64));
                h.extend(small(i.len));
                h.extend((i.name.len() as u16).to_le_bytes());
                h.extend(extra.to_le_bytes());
                h
            };
            out.extend(b"PK\x03\x04");
            out.extend(common(5));
            out.extend(i.name.as_bytes());
            out.extend([9, 9, 1, 0, 0]);
            out.extend(i.packed);
            let mut extra = vec![7, 7, 1, 0, 0];
            if zip64 {
                extra.extend([1, 0, 24, 0]);
                for v in [i.len, i.packed.len() as u64, at] {
                    extra.extend(v.to_le_bytes());
                }
            }
            dir.extend(b"PK\x01\x02\x2d\0");
            dir.extend(common(extra.len() as u16));
            dir.extend([0; 10]);
            dir.extend(small(at));
            dir.extend(i.name.as_bytes());
            dir.extend(extra);
        }
        let (at, count) = (out.len() as u64, items.len() as u64);
        out.extend(&dir);
        if zip64 {
            let record = out.len() as u64;
            out.extend(b"PK\x06\x06");
            out.extend(44u64.to_le_bytes());
            out.extend([45, 0, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            for v in [count, count, dir.len() as u64, at] {
                out.extend(v.to_le_bytes());
            }
            out.extend(b"PK\x06\x07\0\0\0\0");
            out.extend(record.to_le_bytes());
            out.extend(1u32.to_le_bytes());
        }
        out.extend(b"PK\x05\x06\0\0\0\0");
        let count = if zip64 { 0xffff } else { count as u16 };
        out.extend(count.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend(if zip64 { u32::MAX } else { dir.len() as u32 }.to_le_bytes());
        out.extend(if zip64 { u32::MAX } else { at as u32 }.to_le_bytes());
        out.extend((comment.len() as u16).to_le_bytes());
        out.extend(comment);
        out
    }
    fn two_members(d: &[u8], packed: &[u8], zip64: bool) -> Vec<u8> {
        let crc = crc32(0, d);
        let items = [
            Item { name: "dir/stored", method: 0, flags: 0, crc, packed: d, len: d.len() as u64 },
            Item { name: "packed", method: 8, flags: 0, crc, packed, len: d.len() as u64 },
        ];
        // A signature inside the comment must not be taken for the real record.
        archive(&items, zip64, b"PK\x05\x06 is only a comment, long enough to be parsed as one")
    }

    #[test]
    fn opens_stored_and_deflated_members() {
        let d = sample(300_000, 5);
        let packed = deflate(&d, 5);
        for zip64 in [false, true] {
            let file = two_members(&d, &packed, zip64);
            for src in [Arc::new(Mem(file.clone())) as Arc<dyn ReadAt>, Arc::new(Slow::new(file.clone(), false))] {
                let zip = retry(|| Zip::open(src.clone())).unwrap();
                assert_eq!(zip.entries().len(), 2);
                assert!(zip.find("missing").is_none());
                for name in ["dir/stored", "packed"] {
                    let e = zip.find(name).unwrap();
                    assert_eq!(e.len, d.len() as u64);
                    let m = retry(|| zip.open_entry(e)).unwrap();
                    assert!(retry(|| m.read_all(d.len())).unwrap() == d);
                    assert_eq!(m.read_all(d.len() - 1), Err(IoError::OutOfRange));
                }
            }
        }
    }

    #[test]
    fn hostile_archives_are_rejected() {
        let d = sample(2000, 6);
        let packed = deflate(&d, 6);
        let good = two_members(&d, &packed, true);
        for cut in 0..good.len() {
            assert!(Zip::open(Arc::new(Mem(good[..cut].to_vec()))).is_err());
        }
        // Damage anywhere may only cause errors; damage to member data must be noticed.
        let mut r = Rng(9);
        for _ in 0..3000 {
            let mut bad = good.clone();
            let at = r.below(bad.len());
            bad[at] = [0, 0xff, bad[at] ^ 1][r.below(3)];
            let Ok(zip) = Zip::open(Arc::new(Mem(bad))) else { continue };
            for e in zip.entries() {
                if let Ok(out) = zip.open_entry(e).and_then(|m| m.read_all(100_000)) {
                    assert!(out == d || e.crc32 != crc32(0, &d));
                }
            }
        }
        let item = |method, flags, len| Item { name: "x", method, flags, crc: 0, packed: &packed, len };
        for i in [item(12, 0, 5), item(8, 1, 5), item(0, 0, 5)] {
            let zip = Zip::open(Arc::new(Mem(archive(&[i], false, b"")))).unwrap();
            assert!(matches!(zip.open_entry(&zip.entries()[0]), Err(IoError::Corrupt(_))));
        }
    }

    fn deflated(src: Arc<dyn ReadAt>, d: &[u8]) -> Deflated {
        let len = src.len();
        Deflated::new(SubRange::new(src, 0, len).unwrap(), d.len() as u64, crc32(0, d))
    }
    fn random_reads(m: &Deflated, d: &[u8], count: usize, r: &mut Rng) {
        for i in 0..count {
            let n = r.below(if i % 8 == 0 { 700_000 } else { 9000 }).min(d.len());
            let at = r.below(d.len() - n + 1);
            let mut out = vec![0; n];
            retry(|| m.read_at(at as u64, &mut out)).unwrap();
            assert!(out == d[at..at + n], "{at}+{n}");
        }
    }

    #[test]
    fn random_access_to_a_deflated_member() {
        let d = sample(5_000_000, 11);
        let packed = deflate(&d, 11);
        let mut r = Rng(4);
        let m = deflated(Arc::new(Mem(packed.clone())), &d);
        // Reads index only as far as they need.
        let mut one = [0];
        m.read_at(600_000, &mut one).unwrap();
        assert!(one[0] == d[600_000] && m.indexed() < 900_000 && m.save_index().is_none());
        random_reads(&m, &d, 300, &mut r);
        assert_eq!(m.read_at(d.len() as u64, &mut one), Err(IoError::OutOfRange));
        assert!(m.build_index(0).is_ok());

        while !m.build_index(1 << 20).unwrap() {}
        let saved = m.save_index().unwrap();
        let again = deflated(Arc::new(Mem(packed.clone())), &d);
        again.load_index(&saved).unwrap();
        random_reads(&again, &d, 100, &mut r);
        assert_eq!(again.save_index().unwrap(), saved);

        // Thinning keeps every remaining point usable.
        for _ in 0..3 {
            again.lock().index.thin();
            again.lock().reader.valid = false;
            random_reads(&again, &d, 60, &mut r);
        }
        let fresh = deflated(Arc::new(Mem(packed)), &d);
        fresh.load_index(&again.save_index().unwrap()).unwrap();
        random_reads(&fresh, &d, 30, &mut r);
    }

    #[test]
    fn one_long_block_can_be_entered_in_the_middle() {
        // A single fixed block of 2 MB: "A", then matches of length 258 at distance 1.
        let d = vec![b'A'; 1 + 258 * 8000];
        let (mut packed, mut acc, mut n) = (Vec::new(), 0u64, 0);
        let mut put = |v: u64, bits: u32| {
            acc |= v << n;
            n += bits;
            while n >= 8 {
                packed.push(acc as u8);
                acc >>= 8;
                n -= 8;
            }
        };
        put(0b011, 3);
        put(0x8e, 8); // 'A' = 0x71, reversed
        for _ in 0..8000 {
            put(0b1010_0011, 8); // 285 = 0xc5, reversed
            put(0, 5);
        }
        put(0, 7 + 7);
        // Drop the spare byte the padding may have produced.
        packed.truncate((3 + 8 + 13 * 8000 + 7usize).div_ceil(8));
        let m = deflated(Arc::new(Mem(packed)), &d);
        while !m.build_index(1 << 20).unwrap() {}
        random_reads(&m, &d, 100, &mut Rng(8));
    }

    #[test]
    fn pending_loses_no_progress() {
        let d = sample(3_000_000, 12);
        let src = Arc::new(Slow::new(deflate(&d, 12), true));
        let m = deflated(src, &d);
        let mut r = Rng(21);
        for _ in 0..60 {
            let n = 1 + r.below(PIECE);
            let at = r.below(d.len() - n);
            let mut out = vec![0; n];
            retry(|| m.read_at(at as u64, &mut out)).unwrap();
            assert!(out == d[at..at + n]);
        }
        assert!(retry(|| m.build_index(u64::MAX)).unwrap());
    }

    #[test]
    fn wrong_size_or_checksum_is_reported() {
        let d = sample(700_000, 13);
        let packed = deflate(&d, 13);
        let open = |packed: Vec<u8>, len, crc| {
            let n = packed.len() as u64;
            Deflated::new(SubRange::new(Arc::new(Mem(packed)) as Arc<dyn ReadAt>, 0, n).unwrap(), len, crc)
        };
        let (len, crc) = (d.len() as u64, crc32(0, &d));
        assert_eq!(open(packed.clone(), len, crc).build_index(u64::MAX), Ok(true));
        let mut longer = packed.clone();
        longer.push(0);
        let shorter = packed[..packed.len() - 1].to_vec();
        for m in [
            open(packed.clone(), len, !crc),
            open(packed.clone(), len - 1, crc),
            open(packed.clone(), len + 1, crc),
            open(longer, len, crc),
            open(shorter, len, crc),
            open(Vec::new(), len, crc),
        ] {
            let first = m.build_index(u64::MAX);
            assert!(matches!(first, Err(IoError::Corrupt(_))), "{first:?}");
            assert_eq!(m.build_index(u64::MAX), first);
        }
    }

    #[test]
    fn damaged_saved_index_is_rejected_or_harmless() {
        let d = sample(900_000, 14);
        let packed = deflate(&d, 14);
        let m = deflated(Arc::new(Mem(packed)), &d);
        m.build_index(u64::MAX).unwrap();
        let saved = m.save_index().unwrap();
        let mut r = Rng(15);
        for i in 0..2000 {
            let mut bad = saved.clone();
            // Favour the header and table over the history bytes.
            let at = 12 + r.below(if i % 2 == 0 { 140 } else { bad.len() - 12 });
            bad[at] ^= 1 << r.below(8);
            assert!(m.load_index(&bad).is_err());
            // With a matching checksum it may load, but must not panic.
            let sum = crc32(0, &bad[12..]);
            bad[8..12].copy_from_slice(&sum.to_le_bytes());
            if m.load_index(&bad).is_ok() {
                let mut out = [0; 5000];
                let _ = m.read_at(r.below(d.len() - 5000) as u64, &mut out);
            }
        }
        for cut in [0, 11, INDEX_HEADER, saved.len() - 1] {
            assert!(m.load_index(&saved[..cut]).is_err());
        }
        m.load_index(&saved).unwrap();
        random_reads(&m, &d, 20, &mut r);
    }
}
