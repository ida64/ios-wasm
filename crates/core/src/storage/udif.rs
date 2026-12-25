//! Apple disk images (UDIF): `koly` trailer, `blkx` tables, and raw, zero and zlib chunks.
use super::gpt::check_range;
use super::zip::inflate::{self, Inflater};
use super::{IoError, ReadAt};
use std::sync::{Arc, Mutex};

const SECTOR: u64 = 512;
const TRAILER: u64 = 512;
const MAX_PLIST: u64 = 32 << 20;
const MAX_CHUNK: u64 = 16 << 20;
/// Compressed bytes are fetched in pieces of this size, so `Pending` loses at most one.
const FETCH: usize = 256 << 10;
const DEFAULT_CACHE: usize = 32 << 20;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Zero,
    Raw,
    Zlib,
}

/// A run of image bytes; it ends where the next one starts.
#[derive(Clone, Copy, Debug)]
struct Chunk {
    start: u64,
    /// Position and size of the data in the source.
    at: u64,
    packed: u64,
    kind: Kind,
}

/// One `blkx` table, usually one partition. Offsets are in bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    pub name: String,
    pub start: u64,
    pub len: u64,
    /// CRC-32 of the table's uncompressed bytes. Ranges marked "ignore" are not covered.
    pub crc32: Option<u32>,
    /// Ranges with stored or compressed contents, or explicit zeros.
    pub covered: Vec<(u64, u64)>,
}

/// The uncompressed image. One lock is held while a chunk is decompressed.
pub struct Udif {
    src: Arc<dyn ReadAt>,
    len: u64,
    chunks: Vec<Chunk>,
    tables: Vec<Table>,
    cache: Mutex<Cache>,
}

struct Slot {
    chunk: u32,
    used: u64,
    data: Vec<u8>,
}

struct Cache {
    slots: Vec<Slot>,
    max_slots: usize,
    /// Slot holding each chunk, or `NONE`.
    slot_of: Vec<u32>,
    clock: u64,
    inflater: Box<Inflater>,
    packed: Vec<u8>,
    /// Chunk being fetched into `packed`, and how much of it has arrived.
    fetching: (u32, usize),
}

fn be32(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(b[at..at + 4].try_into().unwrap())
}
fn be64(b: &[u8], at: usize) -> u64 {
    u64::from_be_bytes(b[at..at + 8].try_into().unwrap())
}
const fn corrupt<T>(why: &'static str) -> Result<T, IoError> {
    Err(IoError::Corrupt(why))
}

impl Udif {
    /// Reads the trailer and chunk tables. After `Pending`, call again.
    pub fn open(src: Arc<dyn ReadAt>) -> Result<Self, IoError> {
        Self::with_cache(src, DEFAULT_CACHE)
    }

    /// `cache_bytes` bounds the decompressed chunks kept; at least one is always kept.
    pub fn with_cache(src: Arc<dyn ReadAt>, cache_bytes: usize) -> Result<Self, IoError> {
        let Some(trailer_at) = src.len().checked_sub(TRAILER) else { return corrupt("not a UDIF image") };
        let mut koly = [0u8; TRAILER as usize];
        src.read_at(trailer_at, &mut koly)?;
        if &koly[..4] != b"koly" || be32(&koly, 4) != 4 || be32(&koly, 8) != TRAILER as u32 {
            return corrupt("not a UDIF image");
        }
        if be32(&koly, 60) > 1 {
            return corrupt("segmented UDIF images are not supported");
        }
        let data = (be64(&koly, 24), be64(&koly, 32));
        let (plist_at, plist_len) = (be64(&koly, 216), be64(&koly, 224));
        let len = be64(&koly, 492).checked_mul(SECTOR).ok_or(IoError::Corrupt("UDIF image size"))?;
        let inside = |(at, n): (u64, u64)| at.checked_add(n).is_some_and(|end| end <= trailer_at);
        if !inside(data) || !inside((plist_at, plist_len)) {
            return corrupt("UDIF trailer bounds");
        }
        if plist_len == 0 || plist_len > MAX_PLIST {
            return corrupt("UDIF property list size");
        }
        let mut plist = vec![0u8; plist_len as usize];
        src.read_at(plist_at, &mut plist)?;

        let (mut chunks, mut tables) = (Vec::new(), Vec::new());
        for (name, table) in blkx_tables(&plist)? {
            tables.push(parse_table(name, &table, data, len, &mut chunks)?);
        }
        chunks.sort_unstable_by_key(|c: &(Chunk, u64)| c.0.start);
        let mut at = 0;
        for (c, n) in &chunks {
            if c.start != at {
                return corrupt("UDIF chunks overlap or leave a gap");
            }
            at += n;
        }
        if at != len {
            return corrupt("UDIF chunks do not cover the image");
        }
        if chunks.len() >= NONE as usize {
            return corrupt("UDIF chunk count");
        }
        let zlib = || chunks.iter().filter(|(c, _)| c.kind == Kind::Zlib);
        let largest = zlib().map(|&(_, n)| n).max().unwrap_or(1) as usize;
        let packed = zlib().map(|(c, _)| c.packed).max().unwrap_or(0) as usize;
        let cache = Cache {
            slots: Vec::new(),
            max_slots: (cache_bytes / largest).max(1),
            slot_of: vec![NONE; chunks.len()],
            clock: 0,
            inflater: Box::default(),
            packed: vec![0; packed],
            fetching: (NONE, 0),
        };
        let chunks = chunks.into_iter().map(|(c, _)| c).collect();
        Ok(Self { src, len, chunks, tables, cache: Mutex::new(cache) })
    }

    pub fn tables(&self) -> &[Table] {
        &self.tables
    }

    fn end_of(&self, i: usize) -> u64 {
        self.chunks.get(i + 1).map_or(self.len, |c| c.start)
    }

    /// Returns the slot with chunk `i`, decompressing it if needed.
    fn load(&self, cache: &mut Cache, i: usize) -> Result<usize, IoError> {
        cache.clock += 1;
        let slot = cache.slot_of[i] as usize;
        if slot != NONE as usize {
            cache.slots[slot].used = cache.clock;
            return Ok(slot);
        }
        let chunk = self.chunks[i];
        let packed = chunk.packed as usize;
        if cache.fetching.0 != i as u32 {
            cache.fetching = (i as u32, 0);
        }
        while cache.fetching.1 < packed {
            let from = cache.fetching.1;
            let to = packed.min(from + FETCH);
            self.src.read_at(chunk.at + from as u64, &mut cache.packed[from..to])?;
            cache.fetching.1 = to;
        }
        cache.fetching = (NONE, 0);

        let slot = if cache.slots.len() < cache.max_slots {
            cache.slots.push(Slot { chunk: NONE, used: 0, data: Vec::new() });
            cache.slots.len() - 1
        } else {
            (0..cache.slots.len()).min_by_key(|&s| cache.slots[s].used).unwrap_or(0)
        };
        let s = &mut cache.slots[slot];
        if s.chunk != NONE {
            cache.slot_of[s.chunk as usize] = NONE;
            s.chunk = NONE;
        }
        s.used = 0;
        s.data.resize((self.end_of(i) - chunk.start) as usize, 0);
        inflate::zlib(&mut cache.inflater, &cache.packed[..packed], &mut s.data).map_err(IoError::Corrupt)?;
        s.chunk = i as u32;
        s.used = cache.clock;
        cache.slot_of[i] = slot as u32;
        Ok(slot)
    }
}

impl ReadAt for Udif {
    fn len(&self) -> u64 {
        self.len
    }
    fn read_at(&self, mut offset: u64, mut out: &mut [u8]) -> Result<(), IoError> {
        check_range(self.len, offset, out.len())?;
        // Chunks start at 0 and leave no gaps, so the one before the partition point holds `offset`.
        let mut i = self.chunks.partition_point(|c| c.start <= offset).wrapping_sub(1);
        while !out.is_empty() {
            let chunk = self.chunks[i];
            let skip = offset - chunk.start;
            let n = (self.end_of(i) - offset).min(out.len() as u64) as usize;
            let (now, rest) = out.split_at_mut(n);
            match chunk.kind {
                Kind::Zero => now.fill(0),
                Kind::Raw => self.src.read_at(chunk.at + skip, now)?,
                Kind::Zlib => {
                    let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                    let slot = self.load(&mut cache, i)?;
                    now.copy_from_slice(&cache.slots[slot].data[skip as usize..skip as usize + n]);
                }
            }
            offset += n as u64;
            out = rest;
            i += 1;
        }
        Ok(())
    }
}

/// Parses a `mish` block, appending its chunks and their lengths.
fn parse_table(
    name: String,
    d: &[u8],
    data: (u64, u64),
    image: u64,
    chunks: &mut Vec<(Chunk, u64)>,
) -> Result<Table, IoError> {
    const HEADER: usize = 204;
    const ENTRY: usize = 40;
    if d.len() < HEADER || &d[..4] != b"mish" {
        return corrupt("UDIF chunk table");
    }
    let bytes = |sectors: u64| sectors.checked_mul(SECTOR).ok_or(IoError::Corrupt("UDIF chunk bounds"));
    let (start, len, base) = (bytes(be64(d, 8))?, bytes(be64(d, 16))?, be64(d, 24));
    if start.checked_add(len).is_none_or(|end| end > image) {
        return corrupt("UDIF chunk table bounds");
    }
    let count = be32(d, 200) as usize;
    if count > (d.len() - HEADER) / ENTRY {
        return corrupt("UDIF chunk table size");
    }
    let crc32 = (be32(d, 64) == 2 && be32(d, 68) == 32).then(|| be32(d, 72));
    let mut table = Table { name, start, len, crc32, covered: Vec::new() };
    for e in d[HEADER..].chunks_exact(ENTRY).take(count) {
        let kind = match be32(e, 0) {
            0 | 2 => Kind::Zero,
            1 => Kind::Raw,
            0x8000_0005 => Kind::Zlib,
            0x7fff_fffe => continue, // comment
            0xffff_ffff => break,    // end of table
            0x8000_0004 | 0x8000_0006..=0x8000_0008 => {
                return corrupt("UDIF compression not supported (only zlib is)");
            }
            _ => return corrupt("UDIF chunk type"),
        };
        let (from, n) = (bytes(be64(e, 8))?, bytes(be64(e, 16))?);
        if from.checked_add(n).is_none_or(|end| end > len) {
            return corrupt("UDIF chunk bounds");
        }
        if n == 0 {
            continue;
        }
        let (mut at, mut packed) = (0, 0);
        if kind != Kind::Zero {
            packed = be64(e, 32);
            at = match base.checked_add(be64(e, 24)).filter(|a| a.checked_add(packed).is_some_and(|end| end <= data.1)) {
                Some(a) => data.0 + a,
                None => return corrupt("UDIF chunk data bounds"),
            };
            let size_ok = match kind {
                Kind::Raw => packed == n,
                _ => n <= MAX_CHUNK && packed <= 2 * n + (64 << 10),
            };
            if !size_ok {
                return corrupt("UDIF chunk size");
            }
        }
        if be32(e, 0) != 2 {
            table.covered.push((start + from, n));
        }
        chunks.push((Chunk { start: start + from, at, packed, kind }, n));
    }
    Ok(table)
}

fn find(d: &[u8], what: &[u8]) -> Option<usize> {
    d.windows(what.len()).position(|w| w == what)
}
/// Text between `open` and `close`, and what follows.
fn between<'a>(d: &'a [u8], open: &[u8], close: &[u8]) -> Option<(&'a [u8], &'a [u8])> {
    let d = &d[find(d, open)? + open.len()..];
    let end = find(d, close)?;
    Some((&d[..end], &d[end + close.len()..]))
}

/// Name and decoded data of every entry in the property list's `blkx` array.
fn blkx_tables(plist: &[u8]) -> Result<Vec<(String, Vec<u8>)>, IoError> {
    let Some((mut array, _)) = between(plist, b"<key>blkx</key>", b"</array>") else {
        return corrupt("UDIF property list has no chunk tables");
    };
    let mut out = Vec::new();
    while let Some((dict, rest)) = between(array, b"<dict>", b"</dict>") {
        array = rest;
        let value = |key: &[u8], open: &[u8], close: &[u8]| {
            between(&dict[find(dict, key)? + key.len()..], open, close).map(|(v, _)| v)
        };
        let name = value(b"<key>Name</key>", b"<string>", b"</string>").unwrap_or_default();
        let data = value(b"<key>Data</key>", b"<data>", b"</data>").and_then(base64);
        let Some(data) = data else { return corrupt("UDIF chunk table encoding") };
        out.push((String::from_utf8_lossy(name).into_owned(), data));
    }
    Ok(out)
}

fn base64(text: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut acc, mut digits) = (0u32, 0);
    let mut text = text.iter().filter(|c| !c.is_ascii_whitespace());
    for &c in text.by_ref() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => return None,
        };
        acc = acc << 6 | v as u32;
        digits += 1;
        if digits == 4 {
            out.extend_from_slice(&acc.to_be_bytes()[1..]);
            (acc, digits) = (0, 0);
        }
    }
    if !text.all(|&c| c == b'=') {
        return None;
    }
    match digits {
        0 => {}
        2 => out.push((acc >> 4) as u8),
        3 => out.extend_from_slice(&((acc >> 2) as u16).to_be_bytes()),
        _ => return None,
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::super::zip::testutil::{Mem, Rng, Slow, retry, sample, zlib};
    use super::super::zip::{Member, Zip, crc32};
    use super::super::gpt::Gpt;
    use super::*;

    const CHUNK: usize = 64 * 512;

    fn to_base64(d: &[u8]) -> String {
        const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut s = String::new();
        for (i, c) in d.chunks(3).enumerate() {
            let v = c.iter().fold(0u32, |v, &b| v << 8 | b as u32) << (8 * (3 - c.len()));
            for k in 0..4 {
                s.push(if k <= c.len() { DIGITS[(v >> (18 - 6 * k) & 63) as usize] as char } else { '=' });
            }
            if i % 13 == 12 {
                s.push_str("\n\t\t");
            }
        }
        s
    }
    /// Chunk entries as `(type, sector, sectors, offset, size)`.
    fn table(first: u64, sectors: u64, crc: u32, entries: &[(u32, u64, u64, u64, u64)]) -> Vec<u8> {
        let mut t = vec![0; 204];
        t[..8].copy_from_slice(b"mish\0\0\0\x01");
        t[8..16].copy_from_slice(&first.to_be_bytes());
        t[16..24].copy_from_slice(&sectors.to_be_bytes());
        t[64..76].copy_from_slice(&[[0, 0, 0, 2], [0, 0, 0, 32], crc.to_be_bytes()].concat());
        t[200..204].copy_from_slice(&(entries.len() as u32).to_be_bytes());
        for &(kind, a, b, c, d) in entries {
            t.extend(kind.to_be_bytes());
            t.extend([0; 4]);
            [a, b, c, d].iter().for_each(|v| t.extend(v.to_be_bytes()));
        }
        t
    }
    fn image(mut data: Vec<u8>, sectors: u64, tables: &[Vec<u8>]) -> Vec<u8> {
        let mut plist = String::from("<plist><dict><key>resource-fork</key><dict><key>blkx</key><array>");
        for t in tables {
            plist += &format!("<dict><key>Data</key><data>{}</data><key>Name</key><string>t</string></dict>", to_base64(t));
        }
        plist += "</array><key>plst</key><array><dict><key>Data</key><data>AAAA</data></dict></array></dict></dict></plist>";
        let at = data.len() as u64;
        data.extend(plist.as_bytes());
        let mut koly = [0u8; 512];
        koly[..12].copy_from_slice(b"koly\0\0\0\x04\0\0\x02\0");
        koly[32..40].copy_from_slice(&at.to_be_bytes());
        koly[216..224].copy_from_slice(&at.to_be_bytes());
        koly[224..232].copy_from_slice(&(plist.len() as u64).to_be_bytes());
        koly[492..500].copy_from_slice(&sectors.to_be_bytes());
        data.extend(koly);
        data
    }
    /// A two-table image using every supported chunk type, and its contents.
    fn mixed() -> (Vec<u8>, Vec<u8>) {
        let mut want = sample(40 * CHUNK, 31);
        let mut data = Vec::new();
        let mut tables = Vec::new();
        for half in [0..20usize, 20..40] {
            let (mut entries, mut crc) = (Vec::new(), 0);
            for i in half.clone() {
                let d = &mut want[i * CHUNK..][..CHUNK];
                let (kind, packed) = match i % 5 {
                    0 => (1, d.to_vec()),
                    1 if i % 2 == 0 => (0, vec![]),
                    1 => (2, vec![]),
                    _ => (0x8000_0005, zlib(d, i as u64 + 1)),
                };
                if packed.is_empty() {
                    d.fill(0);
                }
                if kind != 2 {
                    crc = crc32(crc, d);
                }
                entries.push((kind, (i - half.start) as u64 * 64, 64, data.len() as u64, packed.len() as u64));
                entries.push((0x7fff_fffe, 0, 0, 0, 0));
                data.extend(packed);
            }
            entries.push((0xffff_ffff, 20 * 64, 0, data.len() as u64, 0));
            tables.push(table(half.start as u64 * 64, 20 * 64, crc, &entries));
        }
        // Tables may come in any order.
        tables.reverse();
        (image(data, 40 * 64, &tables), want)
    }

    #[test]
    fn reads_every_chunk_type() {
        let (file, want) = mixed();
        let mut r = Rng(6);
        for (cache, slow) in [(0, false), (3 * CHUNK, true), (1 << 30, false)] {
            let src: Arc<dyn ReadAt> =
                if slow { Arc::new(Slow::new(file.clone(), false)) } else { Arc::new(Mem(file.clone())) };
            let image = retry(|| Udif::with_cache(src.clone(), cache)).unwrap();
            assert_eq!((image.len(), image.tables().len()), (want.len() as u64, 2));
            for t in image.tables() {
                let mut crc = 0;
                for &(at, n) in &t.covered {
                    let mut b = vec![0; n as usize];
                    retry(|| image.read_at(at, &mut b)).unwrap();
                    crc = crc32(crc, &b);
                }
                assert_eq!(t.crc32, Some(crc));
            }
            for _ in 0..300 {
                let n = r.below(3 * CHUNK);
                let at = r.below(want.len() - n + 1);
                let mut b = vec![0; n];
                retry(|| image.read_at(at as u64, &mut b)).unwrap();
                assert!(b == want[at..at + n], "{at}+{n}");
            }
            let limit = (cache / CHUNK).max(1);
            assert!(image.cache.lock().unwrap().slots.len() <= limit);
            assert_eq!(image.read_at(want.len() as u64 - 1, &mut [0; 2]), Err(IoError::OutOfRange));
        }
    }

    #[test]
    fn pending_resumes_a_large_chunk() {
        // One incompressible 4 MB chunk needs many fetches; only the latest is ever available.
        let mut r = Rng(3);
        let want: Vec<u8> = (0..4 << 20).map(|_| r.below(256) as u8).collect();
        let packed = zlib(&want, 3);
        let sectors = want.len() as u64 / 512;
        let t = table(0, sectors, 0, &[(0x8000_0005, 0, sectors, 0, packed.len() as u64)]);
        let src = Arc::new(Slow::new(image(packed, sectors, &[t]), false));
        let image = retry(|| Udif::open(src.clone())).unwrap();
        let forgetful = Arc::new(Slow::new(src.data.0.clone(), true));
        let image = Udif { src: forgetful, ..image };
        let mut b = [0; 1000];
        retry(|| image.read_at(3_000_000, &mut b)).unwrap();
        assert!(b == want[3_000_000..3_001_000]);
    }

    #[test]
    fn hostile_images_are_rejected() {
        let ok = (1, 0, 8, 0, 4096);
        let open = |sectors, tables: &[Vec<u8>]| Udif::open(Arc::new(Mem(image(vec![1; 8192], sectors, tables))));
        assert!(open(8, &[table(0, 8, 0, &[ok])]).is_ok());
        for entries in [
            vec![],
            vec![(1, 0, 7, 0, 3584)],                  // gap at the end
            vec![(1, 1, 7, 0, 3584)],                  // gap at the start
            vec![ok, (1, 4, 1, 0, 512)],               // overlap
            vec![(1, 0, 9, 0, 4608)],                  // past the table
            vec![(1, u64::MAX, 8, 0, 4096)],
            vec![(1, 0, u64::MAX, 0, 4096)],
            vec![(1, 0, 8, 4097, 4096)],               // past the data fork
            vec![(1, 0, 8, u64::MAX, 4096)],
            vec![(1, 0, 8, 0, 4095)],                  // raw size mismatch
            vec![(0x8000_0005, 0, 8, 0, u64::MAX)],
            vec![(0x8000_0006, 0, 8, 0, 100)],         // bzip2
            vec![(77, 0, 8, 0, 100)],
        ] {
            let r = open(8, &[table(0, 8, 0, &entries)]).err();
            assert!(matches!(r, Some(IoError::Corrupt(_))), "{entries:?}: {r:?}");
        }
        assert!(open(1 << 40, &[table(0, 1 << 40, 0, &[(0x8000_0005, 0, 1 << 40, 0, 100)])]).is_err());
        assert!(open(u64::MAX, &[table(0, 8, 0, &[ok])]).is_err());
        assert!(open(8, &[table(u64::MAX, 8, 0, &[ok])]).is_err());
        assert!(open(8, &[table(0, 8, 0, &[ok])[..230].to_vec()]).is_err());
        assert!(open(0, &[]).unwrap().read_at(0, &mut []).is_ok());

        let (file, want) = mixed();
        let mut r = Rng(41);
        for i in 0..400 {
            assert!(Udif::open(Arc::new(Mem(file[..r.below(file.len())].to_vec()))).is_err());
            let mut bad = file.clone();
            let tail = bad.len() - 6000;
            let at = if i % 2 == 0 { tail + r.below(6000) } else { r.below(tail) };
            bad[at] ^= 1 << r.below(8);
            if let Ok(image) = Udif::open(Arc::new(Mem(bad))) {
                let mut b = vec![0; CHUNK];
                for k in 0..image.len() / CHUNK as u64 {
                    let _ = image.read_at(k * CHUNK as u64, &mut b);
                }
            }
        }
        // A damaged zlib chunk is an error every time, and its neighbours still work.
        let mut bad = file.clone();
        let at = Udif::open(Arc::new(Mem(file))).unwrap().chunks[2].at as usize;
        bad[at + 500] ^= 0x10;
        let image = Udif::open(Arc::new(Mem(bad))).unwrap();
        let mut b = vec![0; CHUNK];
        for _ in 0..2 {
            assert!(matches!(image.read_at(2 * CHUNK as u64, &mut b), Err(IoError::Corrupt(_))));
            image.read_at(3 * CHUNK as u64, &mut b).unwrap();
            assert!(b == want[3 * CHUNK..4 * CHUNK]);
        }
    }

    #[test]
    fn base64_forms() {
        for (text, want) in [("", &b""[..]), ("Zg==", b"f"), ("Zm8=", b"fo"), ("Zm9v\n YmFy", b"foobar"), ("Zm8", b"fo")] {
            assert_eq!(base64(text.as_bytes()).as_deref(), Some(want), "{text}");
        }
        for bad in ["Z", "Zg=a", "Z*==", "Zm9vY"] {
            assert_eq!(base64(bad.as_bytes()), None, "{bad}");
        }
    }

    /// N42_IPSW=/path/to.ipsw cargo test --release -p n42-core udif -- --ignored
    #[test]
    #[ignore = "needs the user's IPSW in N42_IPSW"]
    fn root_image_of_a_real_ipsw() {
        struct Host(std::fs::File);
        impl ReadAt for Host {
            fn len(&self) -> u64 {
                self.0.metadata().unwrap().len()
            }
            fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
                std::os::unix::fs::FileExt::read_exact_at(&self.0, out, offset).map_err(|e| IoError::Host(e.to_string()))
            }
        }
        let path = std::env::var("N42_IPSW").expect("N42_IPSW");
        let zip = Zip::open(Arc::new(Host(std::fs::File::open(path).unwrap()))).unwrap();
        let root = zip.entries().iter().max_by_key(|e| e.len).unwrap();
        let member = zip.open_entry(root).unwrap();
        if let Member::Deflated(d) = &member {
            assert!(d.build_index(u64::MAX).unwrap());
        }
        let image = Udif::open(Arc::new(member)).unwrap();
        let gpt = Gpt::read(&image).unwrap();
        gpt.find_hfsx(&image).unwrap();
        let mut b = vec![0; 1 << 20];
        for t in image.tables() {
            let mut crc = 0;
            for &(mut at, mut n) in &t.covered {
                while n > 0 {
                    let now = &mut b[..n.min(1 << 20) as usize];
                    image.read_at(at, now).unwrap();
                    crc = crc32(crc, now);
                    at += now.len() as u64;
                    n -= now.len() as u64;
                }
            }
            assert_eq!(t.crc32, Some(crc), "{}", t.name);
        }
    }
}
