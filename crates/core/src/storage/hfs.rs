//! HFS+ and HFSX volumes (Apple TN1150): reading, creating and replacing files, and formatting.
//!
//! Every change stays in memory until `commit`, so a volume over a read-only image can be edited as a
//! dry run. While `commit` writes, the volume header carries the "inconsistent" flag; a volume left
//! half written is recognised and refused.
use super::zip::inflate;
use super::{IoError, ReadAt, WriteAt};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

type Result<T, E = IoError> = std::result::Result<T, E>;

const HEADER_AT: u64 = 1024;
const HEADER: usize = 512;
const ROOT_PARENT: u32 = 1;
const ROOT: u32 = 2;
const CATALOG_ID: u32 = 4;
const ALLOCATION_ID: u32 = 6;
const ATTRIBUTES_ID: u32 = 8;
const FIRST_ID: u32 = 16;
const DATA_FORK: u8 = 0;
const RESOURCE_FORK: u8 = 0xff;
/// Seconds between the HFS (1904) and Unix (1970) epochs.
const EPOCH: u32 = 2_082_844_800;

const VOL_UNMOUNTED: u32 = 1 << 8;
const VOL_INCONSISTENT: u32 = 1 << 11;
const VOL_JOURNALED: u32 = 1 << 13;
const VOL_PROTECTED: u32 = 1 << 30;
const VOL_ZEROED_NODES: u32 = 1 << 31;

const FOLDER: u16 = 1;
const FILE: u16 = 2;
const REC_THREAD: u16 = 0x0002;
const REC_ATTRIBUTES: u16 = 0x0004;
const REC_FOLDER_COUNT: u16 = 0x0010;
const UF_COMPRESSED: u8 = 0x20;

const LEAF: u8 = 0xff;
const INDEX: u8 = 0;
const HEADER_NODE: u8 = 1;
const MAP_NODE: u8 = 2;
const DESC: usize = 14;
const MAX_DEPTH: u16 = 16;
/// Unmodified B-tree nodes kept in memory.
const MAX_CLEAN_NODES: usize = 2048;
const COMPRESSED_CHUNK: usize = 0x1_0000;
const DECMPFS: &str = "com.apple.decmpfs";

fn bad(what: &'static str) -> IoError { IoError::Corrupt(what) }
fn refuse(what: impl Into<String>) -> IoError { IoError::Host(what.into()) }

// Big-endian getters. Reading past the end yields 0, so malformed records cannot panic.
fn g16(b: &[u8], at: usize) -> u16 { b.get(at..at + 2).map_or(0, |s| u16::from_be_bytes([s[0], s[1]])) }
fn g32(b: &[u8], at: usize) -> u32 { (g16(b, at) as u32) << 16 | g16(b, at + 2) as u32 }
fn g64(b: &[u8], at: usize) -> u64 { (g32(b, at) as u64) << 32 | g32(b, at + 4) as u64 }
fn l32(b: &[u8], at: usize) -> u32 { g32(b, at).swap_bytes() }
fn p16(b: &mut [u8], at: usize, v: u16) { b[at..at + 2].copy_from_slice(&v.to_be_bytes()) }
fn p32(b: &mut [u8], at: usize, v: u32) { b[at..at + 4].copy_from_slice(&v.to_be_bytes()) }
fn p64(b: &mut [u8], at: usize, v: u64) { b[at..at + 8].copy_from_slice(&v.to_be_bytes()) }

/// Unix permissions of a new or changed file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attr { pub mode: u16, pub uid: u32, pub gid: u32 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Directory, File, Symlink, Other }

/// A catalog entry. Hard links are resolved to the file they stand for.
#[derive(Clone, Debug)]
pub struct Entry {
    pub id: u32,
    pub parent: u32,
    pub name: String,
    pub kind: Kind,
    /// Permission bits without the file type.
    pub attr: Attr,
    /// Length of the data fork. A compressed file has none; see `Volume::len`.
    pub fork_len: u64,
    pub compressed: bool,
    /// Unix time.
    pub created: u32,
    key: Vec<u8>,
    rec: Vec<u8>,
}
impl Entry {
    fn parse(key: &[u8], rec: &[u8]) -> Option<Entry> {
        let folder = match (g16(rec, 0), rec.len()) { (FOLDER, 88..) => true, (FILE, 248..) => false, _ => return None };
        let mode = g16(rec, 42);
        let kind = match mode >> 12 {
            _ if folder => Kind::Directory,
            0xa => Kind::Symlink,
            0 | 8 => Kind::File,
            _ => Kind::Other,
        };
        let units: Vec<u16> = name_at(key, 6).map(|c| if c == b'/' as u16 { b':' as u16 } else { c }).collect();
        Some(Entry {
            id: g32(rec, 8), parent: g32(key, 2), name: String::from_utf16_lossy(&units), kind,
            attr: Attr { mode: mode & 0xfff, uid: g32(rec, 32), gid: g32(rec, 36) },
            fork_len: if folder { 0 } else { g64(rec, 88) },
            compressed: !folder && rec[41] & UF_COMPRESSED != 0,
            created: g32(rec, 12).wrapping_sub(EPOCH),
            key: key.to_vec(), rec: rec.to_vec(),
        })
    }
    fn is_link(&self) -> bool { self.kind != Kind::Directory && &self.rec[48..56] == b"hlnkhfs+" }
}

#[derive(Clone, Default, Debug)]
struct Fork { size: u64, clump: u32, blocks: u32, extents: Vec<(u32, u32)> }
impl Fork {
    fn parse(b: &[u8]) -> Fork {
        Fork { size: g64(b, 0), clump: g32(b, 8), blocks: g32(b, 12), extents: extents(b.get(16..80).unwrap_or(&[])) }
    }
    /// Writes the 80-byte form; extents after the eighth live in the overflow tree.
    fn store(&self, b: &mut [u8]) {
        b[..80].fill(0);
        p64(b, 0, self.size);
        p32(b, 8, self.clump);
        p32(b, 12, self.blocks);
        store_extents(&self.extents, &mut b[16..80]);
    }
    fn mapped(&self) -> u64 { self.extents.iter().map(|e| e.1 as u64).sum() }
    /// Volume block of a fork block, and how many blocks follow contiguously from there.
    fn locate(&self, mut at: u64) -> Option<(u64, u64)> {
        for &(start, count) in &self.extents {
            if at < count as u64 { return Some((start as u64 + at, count as u64 - at)) }
            at -= count as u64;
        }
        None
    }
    fn push(&mut self, extent: (u32, u32)) {
        self.blocks += extent.1;
        match self.extents.last_mut() {
            Some(last) if last.0 as u64 + last.1 as u64 == extent.0 as u64 => last.1 += extent.1,
            _ => self.extents.push(extent),
        }
    }
    /// Calls `f` with the volume offset and the matching part of `0..len`, piece by piece.
    fn pieces(&self, block: u32, offset: u64, len: usize, mut f: impl FnMut(u64, std::ops::Range<usize>) -> Result<()>) -> Result<()> {
        let bs = block as u64;
        let end = offset.checked_add(len as u64).ok_or(IoError::OutOfRange)?;
        let mut at = offset;
        while at < end {
            let (first, run) = self.locate(at / bs).ok_or(bad("file extends past its extents"))?;
            let n = (run * bs - at % bs).min(end - at);
            let done = (at - offset) as usize;
            f(first * bs + at % bs, done..done + n as usize)?;
            at += n;
        }
        Ok(())
    }
    fn read(&self, dev: &(impl ReadAt + ?Sized), block: u32, offset: u64, out: &mut [u8]) -> Result<()> {
        self.pieces(block, offset, out.len(), |at, r| dev.read_at(at, &mut out[r]))
    }
}
fn extents(b: &[u8]) -> Vec<(u32, u32)> { b.chunks_exact(8).map(|e| (g32(e, 0), g32(e, 4))).take_while(|e| e.1 != 0).collect() }
fn store_extents(list: &[(u32, u32)], b: &mut [u8]) {
    b.fill(0);
    for (e, slot) in list.iter().zip(b.chunks_exact_mut(8)) { p32(slot, 0, e.0); p32(slot, 4, e.1) }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Order { Extents, Binary, Folded, Attributes }

/// Case folding of HFS+ names; `None` for characters that are ignored.
fn fold(c: u16) -> Option<u16> {
    match c {
        0 => Some(0xffff),
        0x200c..=0x200f | 0x202a..=0x202e | 0x206a..=0x206f | 0xfeff => None,
        0x41..=0x5a | 0xc6 | 0xd0 | 0xd8 | 0xde | 0x100..=0x24f | 0x386..=0x3ab | 0x3e2..=0x3ee | 0x402..=0x42f
        | 0x460..=0x4cb | 0x531..=0x556 | 0x10a0..=0x10c5 | 0x2160..=0x216f | 0xff21..=0xff3a => Some(fold_letter(c)),
        _ => Some(c),
    }
}
/// The table in TN1150 predates many later case pairs; only its own entries may be folded.
fn fold_letter(c: u16) -> u16 {
    const PAIRS: [(u16, u16); 25] = [
        (0x181, 0x253), (0x186, 0x254), (0x189, 0x256), (0x18a, 0x257), (0x18e, 0x1dd), (0x18f, 0x259), (0x190, 0x25b),
        (0x193, 0x260), (0x194, 0x263), (0x196, 0x269), (0x197, 0x268), (0x19c, 0x26f), (0x19d, 0x272), (0x19f, 0x275),
        (0x1a9, 0x283), (0x1ae, 0x288), (0x1b1, 0x28a), (0x1b2, 0x28b), (0x1b7, 0x292), (0x1c4, 0x1c6), (0x1c5, 0x1c6),
        (0x1c7, 0x1c9), (0x1c8, 0x1c9), (0x1ca, 0x1cc), (0x1cb, 0x1cc),
    ];
    const EVEN: [u16; 10] = [0x110, 0x126, 0x132, 0x14a, 0x152, 0x166, 0x182, 0x184, 0x198, 0x1a0];
    const MORE_EVEN: [u16; 7] = [0x1a2, 0x1a4, 0x1ac, 0x1b8, 0x1bc, 0x1e4, 0x1f2];
    const ODD: [u16; 9] = [0x13f, 0x141, 0x187, 0x18b, 0x191, 0x1a7, 0x1b3, 0x1b5, 0x1f1];
    match c {
        0x41..=0x5a | 0xc6 | 0xd0 | 0xd8 | 0xde => c + 0x20,
        0x391..=0x3a1 | 0x3a3..=0x3a9 => c + 0x20,
        0x3e2..=0x3ee if c % 2 == 0 => c + 1,
        0x402 | 0x404..=0x406 | 0x408..=0x40b | 0x40f => c + 0x50,
        0x410..=0x42f if c != 0x419 => c + 0x20,
        0x460..=0x474 | 0x478..=0x480 | 0x490..=0x4be if c % 2 == 0 => c + 1,
        0x4c3 | 0x4c7 | 0x4cb => c + 1,
        0x531..=0x556 | 0x10a0..=0x10c5 => c + 0x30,
        0x2160..=0x216f => c + 0x10,
        0xff21..=0xff3a => c + 0x20,
        0x1f1 => 0x1f3,
        _ if EVEN.contains(&c) || MORE_EVEN.contains(&c) || ODD.contains(&c) => c + 1,
        _ => PAIRS.iter().find(|p| p.0 == c).map_or(c, |p| p.1),
    }
}
/// The name in a catalog (at 6) or attribute (at 12) key, without trusting its length field.
fn name_at(key: &[u8], at: usize) -> impl Iterator<Item = u16> + '_ {
    key.get(at + 2..).unwrap_or(&[]).chunks_exact(2).take(g16(key, at) as usize).map(|c| u16::from_be_bytes([c[0], c[1]]))
}
impl Order {
    /// Compares two keys, both with their length prefix.
    fn cmp(self, a: &[u8], b: &[u8]) -> Ordering {
        let id = |at| g32(a, at).cmp(&g32(b, at));
        match self {
            Order::Extents => id(4).then_with(|| a.get(2).cmp(&b.get(2))).then_with(|| id(8)),
            Order::Binary => id(2).then_with(|| name_at(a, 6).cmp(name_at(b, 6))),
            Order::Folded => id(2).then_with(|| name_at(a, 6).filter_map(fold).cmp(name_at(b, 6).filter_map(fold))),
            Order::Attributes => id(4).then_with(|| name_at(a, 12).cmp(name_at(b, 12))).then_with(|| id(8)),
        }
    }
    fn min_key(self) -> usize { match self { Order::Extents => 10, Order::Binary | Order::Folded => 6, Order::Attributes => 12 } }
}

fn count(node: &[u8]) -> usize { g16(node, 10) as usize }
fn record(node: &[u8], i: usize) -> &[u8] {
    let at = |i: usize| g16(node, node.len() - 2 * (i + 1)) as usize;
    node.get(at(i)..at(i + 1)).unwrap_or(&[])
}
/// Splits a leaf or index record into its key (with length prefix) and its data.
fn split(rec: &[u8]) -> (&[u8], &[u8]) {
    let key = 2 + g16(rec, 0) as usize;
    (rec.get(..key).unwrap_or(rec), rec.get(key.next_multiple_of(2)..).unwrap_or(&[]))
}
fn join(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut rec = Vec::with_capacity(key.len() + data.len() + 2);
    rec.extend_from_slice(key);
    rec.resize(rec.len().next_multiple_of(2), 0);
    rec.extend_from_slice(data);
    rec.resize(rec.len().next_multiple_of(2), 0);
    rec
}

type Path = Vec<(u32, usize)>;
struct Tree {
    fork: Fork, node_size: usize, order: Order,
    depth: u16, root: u32, records: u32, first: u32, last: u32, total: u32, free: u32,
    /// Node allocation bits, gathered from the header node and the map nodes.
    map: Vec<u8>, map_nodes: Vec<(u32, usize, usize)>,
    nodes: HashMap<u32, Box<[u8]>>, dirty: BTreeSet<u32>, changed: bool,
}
impl Tree {
    fn open(dev: &(impl ReadAt + ?Sized), block: u32, fork: Fork, order: Order) -> Result<Tree> {
        let mut h = [0; 512];
        fork.read(dev, block, 0, &mut h)?;
        let node_size = g16(&h, 32) as usize;
        let mut t = Tree {
            node_size, order, depth: g16(&h, 14), root: g32(&h, 16), records: g32(&h, 20), first: g32(&h, 24), last: g32(&h, 28),
            total: g32(&h, 36), free: g32(&h, 40), map: Vec::new(), map_nodes: Vec::new(),
            nodes: HashMap::new(), dirty: BTreeSet::new(), changed: false, fork,
        };
        if h[8] != HEADER_NODE || !node_size.is_power_of_two() || !(512..=32768).contains(&node_size) { return Err(bad("B-tree header")) }
        if t.total as u64 * node_size as u64 > t.fork.size || t.root >= t.total || t.depth > MAX_DEPTH || (t.depth == 0) != (t.root == 0) {
            return Err(bad("B-tree header"));
        }
        let (mut n, mut slot) = (0, 2);
        while t.map.len() * 8 < t.total as usize {
            let node = t.node(dev, block, n)?;
            let (rec, next, at) = (record(node, slot).to_vec(), g32(node, 0), g16(node, node.len() - 2 * (slot + 1)) as usize);
            if rec.is_empty() { return Err(bad("B-tree node map")) }
            t.map_nodes.push((n, at, rec.len()));
            t.map.extend(rec);
            if next == 0 { break }
            (n, slot) = (next, 0);
        }
        if t.map.len() * 8 < t.total as usize { return Err(bad("B-tree node map")) }
        Ok(t)
    }
    fn empty(fork: Fork, node_size: usize, order: Order) -> Tree {
        let total = (fork.size / node_size as u64) as u32;
        let mut node = vec![0; node_size].into_boxed_slice();
        node[8] = HEADER_NODE;
        p16(&mut node, 10, 3);
        p16(&mut node, 32, node_size as u16);
        p16(&mut node, 34, match order { Order::Extents => 10, Order::Attributes => 266, _ => 516 });
        p32(&mut node, 46, fork.clump);
        if order == Order::Binary { node[51] = 0xbc }
        // Keys have 16-bit lengths; index keys vary in length except in the extents tree.
        p32(&mut node, 52, if order == Order::Extents { 2 } else { 6 });
        for (i, at) in [DESC, 120, 248, node_size - 8].into_iter().enumerate() { p16(&mut node, node_size - 2 * (i + 1), at as u16) }
        let mut map = vec![0; node_size - 256];
        map[0] = 0x80;
        Tree {
            node_size, order, depth: 0, root: 0, records: 0, first: 0, last: 0, total, free: total - 1,
            map_nodes: vec![(0, 248, map.len())], map, nodes: HashMap::from([(0, node)]), dirty: BTreeSet::from([0]), changed: true, fork,
        }
    }
    fn used(&self, n: u32) -> bool { self.map.get(n as usize / 8).is_some_and(|b| b & 0x80 >> (n % 8) != 0) }

    /// After this, `record` and `split` stay inside the node for every record.
    fn check(&self, node: &[u8]) -> Result<()> {
        let n = count(node);
        let table = self.node_size.checked_sub(2 * (n + 1)).filter(|t| *t >= DESC).ok_or(bad("B-tree node"))?;
        let mut end = DESC;
        for i in 0..=n {
            let at = g16(node, self.node_size - 2 * (i + 1)) as usize;
            if at < end || at > table || at % 2 != 0 || (i == 0 && at != DESC) { return Err(bad("B-tree record offsets")) }
            end = at;
        }
        if node[8] == LEAF || node[8] == INDEX {
            for i in 0..n {
                let rec = record(node, i);
                let key = g16(rec, 0) as usize;
                if key < self.order.min_key() || (key + 2).next_multiple_of(2) + 4 > rec.len() { return Err(bad("B-tree key")) }
            }
        }
        Ok(())
    }
    fn node(&mut self, dev: &(impl ReadAt + ?Sized), block: u32, n: u32) -> Result<&[u8]> {
        if !self.nodes.contains_key(&n) {
            if n >= self.total { return Err(bad("B-tree node number")) }
            if self.nodes.len() > MAX_CLEAN_NODES + self.dirty.len() { let dirty = &self.dirty; self.nodes.retain(|k, _| dirty.contains(k)) }
            let mut node = vec![0; self.node_size].into_boxed_slice();
            self.fork.read(dev, block, n as u64 * self.node_size as u64, &mut node)?;
            self.check(&node)?;
            self.nodes.insert(n, node);
        }
        Ok(&self.nodes[&n])
    }
    fn edit(&mut self, dev: &(impl ReadAt + ?Sized), block: u32, n: u32) -> Result<&mut [u8]> {
        self.node(dev, block, n)?;
        self.dirty.insert(n);
        self.changed = true;
        Ok(self.nodes.get_mut(&n).unwrap())
    }

    /// Where `key` is, or where it belongs: the chain of (node, record index) from the root to the leaf.
    fn find(&mut self, dev: &(impl ReadAt + ?Sized), block: u32, key: &[u8]) -> Result<(Path, bool)> {
        let (mut path, mut n, order) = (Path::new(), self.root, self.order);
        for level in (1..=self.depth).rev() {
            let node = self.node(dev, block, n)?;
            if node[9] as u16 != level || node[8] != if level == 1 { LEAF } else { INDEX } { return Err(bad("B-tree node level")) }
            let (mut lo, mut hi) = (0, count(node));
            while lo < hi {
                let mid = (lo + hi) / 2;
                if order.cmp(split(record(node, mid)).0, key).is_lt() { lo = mid + 1 } else { hi = mid }
            }
            let exact = lo < count(node) && order.cmp(split(record(node, lo)).0, key).is_eq();
            if level == 1 { path.push((n, lo)); return Ok((path, exact)) }
            if count(node) == 0 { return Err(bad("empty B-tree index node")) }
            let i = if exact { lo } else { lo.saturating_sub(1) };
            path.push((n, i));
            n = g32(split(record(node, i)).1, 0);
        }
        Ok((path, false))
    }
    fn get(&mut self, dev: &(impl ReadAt + ?Sized), block: u32, key: &[u8]) -> Result<Option<Vec<u8>>> {
        let (path, exact) = self.find(dev, block, key)?;
        match path.last() {
            Some(&(n, i)) if exact => Ok(Some(split(record(self.node(dev, block, n)?, i)).1.to_vec())),
            _ => Ok(None),
        }
    }
    /// Visits records in order from `key` on until `f` returns false.
    fn walk(&mut self, dev: &(impl ReadAt + ?Sized), block: u32, key: &[u8], mut f: impl FnMut(&[u8], &[u8]) -> bool) -> Result<()> {
        let Some((mut n, mut i)) = self.find(dev, block, key)?.0.pop() else { return Ok(()) };
        for _ in 0..self.total {
            let node = self.node(dev, block, n)?;
            if node[8] != LEAF { return Err(bad("B-tree leaf chain")) }
            for i in i..count(node) {
                let (k, d) = split(record(node, i));
                if !f(k, d) { return Ok(()) }
            }
            (n, i) = (g32(node, 0), 0);
            if n == 0 { return Ok(()) }
        }
        Err(bad("B-tree leaf chain"))
    }
    /// Inserts or replaces. The caller has reserved enough free nodes.
    fn put(&mut self, dev: &(impl ReadAt + ?Sized), block: u32, key: &[u8], data: &[u8]) -> Result<()> {
        let rec = join(key, data);
        let (path, exact) = self.find(dev, block, key)?;
        if path.is_empty() {
            let n = self.take_node()?;
            self.store(n, LEAF, 1, 0, 0, &[rec]);
            (self.root, self.first, self.last, self.depth, self.records) = (n, n, n, 1, 1);
            return Ok(());
        }
        self.splice(dev, block, &path, exact as usize, vec![rec])
    }
    fn delete(&mut self, dev: &(impl ReadAt + ?Sized), block: u32, key: &[u8]) -> Result<bool> {
        let (path, exact) = self.find(dev, block, key)?;
        if exact { self.splice(dev, block, &path, 1, Vec::new())? }
        Ok(exact)
    }

    fn take_node(&mut self) -> Result<u32> {
        let n = (0..self.total).find(|n| !self.used(*n)).ok_or(refuse("B-tree file is full"))?;
        self.map[n as usize / 8] |= 0x80 >> (n % 8);
        self.free = self.free.saturating_sub(1);
        self.changed = true;
        Ok(n)
    }
    fn release_node(&mut self, n: u32) {
        self.map[n as usize / 8] &= !(0x80 >> (n % 8));
        self.free = self.free.wrapping_add(1);
        self.nodes.insert(n, vec![0; self.node_size].into());
        self.dirty.insert(n);
    }
    fn store(&mut self, n: u32, kind: u8, height: u8, next: u32, prev: u32, recs: &[Vec<u8>]) {
        let mut node = vec![0; self.node_size].into_boxed_slice();
        p32(&mut node, 0, next);
        p32(&mut node, 4, prev);
        node[8] = kind;
        node[9] = height;
        p16(&mut node, 10, recs.len() as u16);
        let mut at = DESC;
        for (i, r) in recs.iter().enumerate() {
            p16(&mut node, self.node_size - 2 * (i + 1), at as u16);
            node[at..at + r.len()].copy_from_slice(r);
            at += r.len();
        }
        p16(&mut node, self.node_size - 2 * (recs.len() + 1), at as u16);
        self.nodes.insert(n, node);
        self.dirty.insert(n);
        self.changed = true;
    }
    /// Replaces `remove` records at the end of `path` with `add`, splitting or freeing nodes and
    /// updating the index above as needed.
    fn splice(&mut self, dev: &(impl ReadAt + ?Sized), block: u32, path: &[(u32, usize)], remove: usize, add: Vec<Vec<u8>>) -> Result<()> {
        let Some((&(n, i), parents)) = path.split_last() else { return Err(bad("B-tree path")) };
        let node = self.node(dev, block, n)?;
        let (next, prev, kind, height) = (g32(node, 0), g32(node, 4), node[8], node[9]);
        let mut recs: Vec<Vec<u8>> = (0..count(node)).map(|i| record(node, i).to_vec()).collect();
        let old_first = recs.first().map(|r| split(r).0.to_vec()).unwrap_or_default();
        if kind == LEAF { self.records = self.records.wrapping_add(add.len() as u32).wrapping_sub(remove as u32) }
        recs.splice(i..i + remove, add);

        if recs.is_empty() {
            if prev != 0 { p32(self.edit(dev, block, prev)?, 0, next) }
            if next != 0 { p32(self.edit(dev, block, next)?, 4, prev) }
            if kind == LEAF {
                if self.first == n { self.first = next }
                if self.last == n { self.last = prev }
            }
            self.release_node(n);
            if parents.is_empty() { (self.root, self.depth) = (0, 0); return Ok(()) }
            return self.splice(dev, block, parents, 1, Vec::new());
        }

        let room = self.node_size - DESC - 2;
        let size = |r: &Vec<u8>| r.len() + 2;
        let total: usize = recs.iter().map(size).sum();
        let largest = recs.iter().map(size).max().unwrap_or(0);
        if largest > room { return Err(refuse("B-tree record is too large")) }
        let limit = if total <= room { room } else { (total / 2 + largest).min(room) };
        let (mut groups, mut fill) = (vec![Vec::new()], 0);
        for r in recs {
            if fill + size(&r) > limit { groups.push(Vec::new()); fill = 0 }
            fill += size(&r);
            groups.last_mut().unwrap().push(r);
        }

        let mut ids = vec![n];
        for _ in 1..groups.len() { ids.push(self.take_node()?) }
        for (k, g) in groups.iter().enumerate() {
            let after = ids.get(k + 1).copied().unwrap_or(next);
            let before = if k == 0 { prev } else { ids[k - 1] };
            self.store(ids[k], kind, height, after, before, g);
        }
        let tail = *ids.last().unwrap();
        if tail != n {
            if next != 0 { p32(self.edit(dev, block, next)?, 4, tail) }
            else if kind == LEAF { self.last = tail }
        }
        let up = |k: usize| join(split(&groups[k][0]).0, &ids[k].to_be_bytes());
        if !parents.is_empty() {
            if ids.len() == 1 && split(&groups[0][0]).0 == old_first { return Ok(()) }
            return self.splice(dev, block, parents, 1, (0..ids.len()).map(up).collect());
        }
        if ids.len() > 1 {
            if self.depth >= MAX_DEPTH { return Err(bad("B-tree depth")) }
            let root = self.take_node()?;
            let recs: Vec<_> = (0..ids.len()).map(up).collect();
            self.depth += 1;
            self.store(root, INDEX, self.depth as u8, 0, 0, &recs);
            self.root = root;
            return Ok(());
        }
        // An index root with one child is not needed.
        while self.depth > 1 {
            let root = self.root;
            let node = self.node(dev, block, root)?;
            if count(node) != 1 { break }
            let child = g32(split(record(node, 0)).1, 0);
            self.release_node(root);
            (self.root, self.depth) = (child, self.depth - 1);
        }
        Ok(())
    }
    /// Puts the header fields and the node map back into their nodes.
    fn seal(&mut self, dev: &(impl ReadAt + ?Sized), block: u32) -> Result<()> {
        if !self.changed { return Ok(()) }
        let mut map = std::mem::take(&mut self.map);
        let mut at = 0;
        for (n, offset, len) in self.map_nodes.clone() {
            let part = &map[at..at + len];
            if &self.node(dev, block, n)?[offset..offset + len] != part { self.edit(dev, block, n)?[offset..offset + len].copy_from_slice(part) }
            at += len;
        }
        std::mem::swap(&mut self.map, &mut map);
        let (depth, words) = (self.depth, [(16, self.root), (20, self.records), (24, self.first), (28, self.last), (36, self.total), (40, self.free)]);
        let h = self.edit(dev, block, 0)?;
        p16(h, 14, depth);
        for (at, v) in words { p32(h, at, v) }
        Ok(())
    }
}

fn catalog_key(parent: u32, name: &[u16]) -> Vec<u8> {
    let mut k = vec![0; 8];
    p16(&mut k, 0, 6 + 2 * name.len() as u16);
    p32(&mut k, 2, parent);
    p16(&mut k, 6, name.len() as u16);
    k.extend(name.iter().flat_map(|c| c.to_be_bytes()));
    k
}
fn extent_key(kind: u8, id: u32, start: u32) -> Vec<u8> {
    let mut k = vec![0, 10, kind, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    p32(&mut k, 4, id);
    p32(&mut k, 8, start);
    k
}
fn attribute_key(id: u32, name: &str, start: u32) -> Vec<u8> {
    let units: Vec<u16> = name.encode_utf16().collect();
    let mut k = vec![0; 14];
    p16(&mut k, 0, 12 + 2 * units.len() as u16);
    p32(&mut k, 4, id);
    p32(&mut k, 8, start);
    p16(&mut k, 12, units.len() as u16);
    k.extend(units.iter().flat_map(|c| c.to_be_bytes()));
    k
}
/// Path components as stored on disk, where ':' and '/' trade places.
fn components(path: &str) -> Result<Vec<Vec<u16>>> {
    path.split('/').filter(|c| !c.is_empty()).map(|c| {
        let units: Vec<u16> = c.encode_utf16().map(|u| if u == b':' as u16 { b'/' as u16 } else { u }).collect();
        if units.len() > 255 || c == "." || c == ".." { return Err(refuse(format!("unusable path component {c:?}"))) }
        Ok(units)
    }).collect()
}
fn thread_record(folder: bool, parent: u32, name: &[u16]) -> Vec<u8> {
    let mut t = vec![0; 10];
    p16(&mut t, 0, if folder { 3 } else { 4 });
    p32(&mut t, 4, parent);
    p16(&mut t, 8, name.len() as u16);
    t.extend(name.iter().flat_map(|c| c.to_be_bytes()));
    t
}

/// Parameters of a new volume.
#[derive(Clone, Debug)]
pub struct Format<'a> {
    pub name: &'a str,
    pub uuid: [u8; 8],
    pub journal: bool,
    /// Marks the volume for per-file content protection.
    pub protected: bool,
    pub root: Attr,
}

enum Op { Write(u64, Vec<u8>), Zero(u64, u64), Flush }
#[derive(Clone, Copy, PartialEq, Eq)]
enum Which { Extents, Catalog, Attributes }

/// A mounted volume. `now` (Unix time) is used for every date it writes.
pub struct Volume<D: ?Sized> {
    header: [u8; HEADER], block: u32, total: u32, free: u32, next_alloc: u32, next_id: u32, files: u32, folders: u32, flags: u32,
    bitmap: Vec<u8>, bitmap_dirty: BTreeSet<usize>, allocation: Fork,
    extents: Tree, catalog: Tree, attributes: Option<Tree>,
    freed: Vec<(u32, u32)>, data: Vec<(u64, Vec<u8>)>, zero: Vec<(u64, u64)>, queue: VecDeque<Op>,
    changed: bool,
    /// Set while an edit is half done; if it failed, the volume must not be committed.
    broken: bool,
    now: u32,
    dev: Arc<D>,
}

impl<D: ReadAt + ?Sized> Volume<D> {
    /// `dev` starts at the first byte of the volume.
    pub fn open(dev: Arc<D>, now: u32) -> Result<Self> {
        let mut h = [0; HEADER];
        dev.read_at(HEADER_AT, &mut h)?;
        let (hfsx, block, total, flags) = (&h[..2] == b"HX", g32(&h, 40), g32(&h, 44), g32(&h, 4));
        if !hfsx && &h[..2] != b"H+" { return Err(bad("not an HFS+ volume")) }
        let size = total as u64 * block as u64;
        if !block.is_power_of_two() || !(512..=1 << 20).contains(&block) || size < 4096 || size > dev.len() { return Err(bad("HFS+ volume header")) }
        if flags & VOL_INCONSISTENT != 0 { return Err(bad("the volume was left half written; discard it and start over")) }
        let mut extents = Tree::open(&*dev, block, Fork::parse(&h[192..272]), Order::Extents)?;
        let mut special = |at: usize, id| {
            let mut f = Fork::parse(&h[at..at + 80]);
            if f.blocks > total { return Err(bad("HFS+ volume header")) }
            complete(&mut extents, &*dev, block, id, DATA_FORK, &mut f).map(|_| f)
        };
        let (allocation, catalog, attributes) = (special(112, ALLOCATION_ID)?, special(272, CATALOG_ID)?, special(352, ATTRIBUTES_ID)?);
        let mut kind = [0; 64];
        catalog.read(&*dev, block, 0, &mut kind)?;
        let order = if hfsx && kind[51] == 0xbc { Order::Binary } else { Order::Folded };
        Ok(Volume {
            block, total, free: g32(&h, 48), next_alloc: g32(&h, 52), next_id: g32(&h, 64), files: g32(&h, 32), folders: g32(&h, 36), flags,
            bitmap: Vec::new(), bitmap_dirty: BTreeSet::new(), allocation,
            catalog: Tree::open(&*dev, block, catalog, order)?,
            attributes: if attributes.size == 0 { None } else { Some(Tree::open(&*dev, block, attributes, Order::Attributes)?) },
            extents, freed: Vec::new(), data: Vec::new(), zero: Vec::new(), queue: VecDeque::new(),
            changed: false, broken: false, now: now.wrapping_add(EPOCH), header: h, dev,
        })
    }

    /// Lays out an empty case-sensitive volume filling `dev`. Nothing is written until `commit`.
    pub fn format(dev: Arc<D>, now: u32, f: &Format) -> Result<Self> {
        const BLOCK: u32 = 4096;
        const JOURNAL: u32 = 8 << 20;
        let total = u32::try_from(dev.len() / BLOCK as u64).map_err(|_| refuse("the volume is too large"))?;
        // Sizes in the range newfs_hfs picks: the catalog and attribute trees grow with the volume.
        let clump = ((total / 1024).next_multiple_of(256)).clamp(128, 4096) * BLOCK;
        let extents_clump = (clump / 2).max(128 * BLOCK);
        let map_blocks = total.div_ceil(BLOCK * 8);
        if (total as u64) < 2 * (2 * clump as u64 + extents_clump as u64 + JOURNAL as u64) / BLOCK as u64 + map_blocks as u64 { return Err(refuse("the volume is too small")) }
        let now = now.wrapping_add(EPOCH);
        let mut h = [0; HEADER];
        h[..2].copy_from_slice(b"HX");
        p16(&mut h, 2, 5);
        h[8..12].copy_from_slice(b"10.0");
        for at in [16, 20, 28] { p32(&mut h, at, now) }
        p32(&mut h, 40, BLOCK);
        p32(&mut h, 44, total);
        p32(&mut h, 56, 0x1_0000);
        p32(&mut h, 60, 0x1_0000);
        p64(&mut h, 72, 1);
        h[104..112].copy_from_slice(&f.uuid);
        let mut next = 1;
        let mut place = |bytes: u32, clump: u32| {
            let blocks = bytes / BLOCK;
            next += blocks;
            Fork { size: bytes as u64, clump, blocks, extents: vec![(next - blocks, blocks)] }
        };
        let allocation = place(map_blocks * BLOCK, map_blocks * BLOCK);
        let info = f.journal.then(|| (place(BLOCK, 0), place(JOURNAL, 0)));
        let extents = place(extents_clump, extents_clump);
        let attributes = place(clump, clump);
        let catalog = place(clump, clump);
        let zero = [&extents, &attributes, &catalog].map(|t| (t.extents[0].0 as u64 * BLOCK as u64, t.size)).to_vec();
        let mut bitmap = vec![0; (map_blocks * BLOCK) as usize];
        let end = total - 1;
        let mut free = total;
        for b in (0..next).chain([end]) { bitmap[b as usize / 8] |= 0x80 >> (b % 8); free -= 1 }
        let mut flags = VOL_UNMOUNTED | VOL_ZEROED_NODES;
        if f.protected { flags |= VOL_PROTECTED }
        if f.journal { flags |= VOL_JOURNALED; h[8..12].copy_from_slice(b"HFSJ") }
        let mut v = Volume {
            header: h, block: BLOCK, total, free, next_alloc: next, next_id: FIRST_ID, files: 0, folders: 0, flags,
            bitmap_dirty: (0..map_blocks as usize).collect(), bitmap, allocation,
            extents: Tree::empty(extents, 4096, Order::Extents),
            catalog: Tree::empty(catalog, 8192, Order::Binary),
            attributes: Some(Tree::empty(attributes, 8192, Order::Attributes)),
            freed: Vec::new(), data: Vec::new(), zero, queue: VecDeque::new(), changed: true, broken: false, now, dev,
        };
        let name: Vec<u16> = f.name.encode_utf16().map(|u| if u == b':' as u16 { b'/' as u16 } else { u }).collect();
        if name.is_empty() || name.len() > 255 { return Err(refuse("unusable volume name")) }
        let root = v.new_record(true, ROOT, f.root, 0o4);
        v.catalog.put(&*v.dev, BLOCK, &catalog_key(ROOT_PARENT, &name), &root)?;
        v.catalog.put(&*v.dev, BLOCK, &catalog_key(ROOT, &[]), &thread_record(true, ROOT_PARENT, &name))?;
        if let Some((info, journal)) = info {
            // The kernel creates the journal header itself on the first mount (flag 4).
            let mut b = vec![0; 180];
            p32(&mut b, 0, 1 | 4);
            p64(&mut b, 36, journal.extents[0].0 as u64 * BLOCK as u64);
            p64(&mut b, 44, journal.size);
            p32(&mut v.header, 12, info.extents[0].0);
            v.data.push((info.extents[0].0 as u64 * BLOCK as u64, b));
            for (name, fork) in [(".journal", journal), (".journal_info_block", info)] {
                let id = v.take_id()?;
                let mut rec = v.new_record(false, id, Attr { mode: 0, uid: 0, gid: 0 }, 0o10);
                rec[48..56].copy_from_slice(b"jrnlhfs+");
                p16(&mut rec, 56, 0x5000);
                fork.store(&mut rec[88..168]);
                v.link(ROOT, &name.encode_utf16().collect::<Vec<_>>(), id, &rec)?;
            }
        }
        Ok(v)
    }

    #[cfg(test)]
    pub(super) fn device(&self) -> &Arc<D> { &self.dev }
    pub fn free_bytes(&self) -> u64 { self.free as u64 * self.block as u64 }

    fn read_catalog(&mut self, key: &[u8]) -> Result<Option<Entry>> {
        let rec = self.catalog.get(&*self.dev, self.block, key)?;
        Ok(rec.and_then(|r| Entry::parse(key, &r)))
    }
    fn by_id(&mut self, id: u32) -> Result<Option<Entry>> {
        let Some(t) = self.catalog.get(&*self.dev, self.block, &catalog_key(id, &[]))? else { return Ok(None) };
        if !matches!(g16(&t, 0), 3 | 4) { return Ok(None) }
        let name: Vec<u16> = name_at(&t, 8).collect();
        self.read_catalog(&catalog_key(g32(&t, 4), &name))
    }
    fn resolve(&mut self, e: Entry) -> Result<Entry> {
        if !e.is_link() { return Ok(e) }
        let private: Vec<u16> = [0u16; 4].into_iter().chain("HFS+ Private Data".encode_utf16()).collect();
        let dir = self.read_catalog(&catalog_key(ROOT, &private))?.ok_or(bad("hard link without its directory"))?;
        let name: Vec<u16> = format!("iNode{}", g32(&e.rec, 44)).encode_utf16().collect();
        self.read_catalog(&catalog_key(dir.id, &name))?.filter(|t| !t.is_link()).ok_or(bad("hard link without a target"))
    }
    /// Looks a path up from the volume's root. Symbolic links are not followed.
    pub fn stat(&mut self, path: &str) -> Result<Option<Entry>> {
        let mut e = self.by_id(ROOT)?.ok_or(bad("volume without a root folder"))?;
        for name in components(path)? {
            if e.kind != Kind::Directory { return Ok(None) }
            match self.read_catalog(&catalog_key(e.id, &name))? { Some(next) => e = self.resolve(next)?, None => return Ok(None) }
        }
        Ok(Some(e))
    }
    fn need(&mut self, path: &str) -> Result<Entry> { self.stat(path)?.ok_or_else(|| refuse(format!("{path}: no such file or directory"))) }

    /// Entries of a directory, in catalog order. A hard link keeps its own name and parent.
    pub fn list(&mut self, dir: &Entry) -> Result<Vec<Entry>> {
        let (id, mut out) = (dir.id, Vec::new());
        self.catalog.walk(&*self.dev, self.block, &catalog_key(id, &[]), |k, d| {
            if g32(k, 2) != id { return false }
            out.extend(Entry::parse(k, d));
            true
        })?;
        for e in &mut out {
            if e.is_link() {
                let target = self.resolve(e.clone())?;
                *e = Entry { name: std::mem::take(&mut e.name), parent: e.parent, ..target };
            }
        }
        Ok(out)
    }
    /// Reads the catalog front to back and returns the entries `keep` accepts. Hard-linked files appear once.
    pub fn scan(&mut self, mut keep: impl FnMut(&Entry) -> bool) -> Result<Vec<Entry>> {
        const CHUNK: usize = 1 << 20;
        let (t, mut out) = (&self.catalog, Vec::new());
        let per = CHUNK / t.node_size;
        let mut buf = vec![0; CHUNK];
        for first in (0..t.total as usize).step_by(per) {
            let n = per.min(t.total as usize - first);
            if !(first..first + n).any(|i| t.used(i as u32)) { continue }
            let part = &mut buf[..n * t.node_size];
            t.fork.read(&*self.dev, self.block, first as u64 * t.node_size as u64, part)?;
            for (i, node) in part.chunks_exact(t.node_size).enumerate() {
                let id = (first + i) as u32;
                let node = t.nodes.get(&id).map_or(node, |n| n);
                if !t.used(id) || node[8] != LEAF { continue }
                t.check(node)?;
                for r in 0..count(node) {
                    let (k, d) = split(record(node, r));
                    out.extend(Entry::parse(k, d).filter(|e| !e.is_link() && keep(e)));
                }
            }
        }
        Ok(out)
    }
    /// Absolute path of an entry, for messages.
    pub fn path_of(&mut self, e: &Entry) -> Result<String> {
        let (mut path, mut parent) = (format!("/{}", e.name), e.parent);
        for _ in 0..256 {
            if parent <= ROOT { return Ok(path) }
            let dir = self.by_id(parent)?.ok_or(bad("folder without a parent"))?;
            path.insert_str(0, &format!("/{}", dir.name));
            parent = dir.parent;
        }
        Err(bad("folder loop"))
    }

    fn fork(&mut self, e: &Entry, kind: u8) -> Result<Fork> {
        let mut f = Fork::parse(if kind == DATA_FORK { &e.rec[88..168] } else { &e.rec[168..248] });
        complete(&mut self.extents, &*self.dev, self.block, e.id, kind, &mut f)?;
        Ok(f)
    }
    /// An extended attribute's value, up to `limit` bytes.
    pub fn xattr(&mut self, e: &Entry, name: &str, limit: usize) -> Result<Option<Vec<u8>>> {
        let Some(tree) = &mut self.attributes else { return Ok(None) };
        let Some(rec) = tree.get(&*self.dev, self.block, &attribute_key(e.id, name, 0))? else { return Ok(None) };
        let inline = g32(&rec, 12) as usize;
        match g32(&rec, 0) {
            0x10 => rec.get(16..16 + inline.min(rec.len())).map(|d| Some(d.to_vec())).ok_or(bad("extended attribute")),
            0x20 => {
                let mut f = Fork::parse(rec.get(8..88).ok_or(bad("extended attribute"))?);
                while f.mapped() < f.blocks as u64 {
                    let more = tree.get(&*self.dev, self.block, &attribute_key(e.id, name, f.mapped() as u32))?;
                    let more = more.filter(|r| g32(r, 0) == 0x30).map(|r| extents(r.get(8..72).unwrap_or(&[]))).unwrap_or_default();
                    if more.is_empty() { return Err(bad("extended attribute extents")) }
                    f.extents.extend(more);
                }
                if f.size > limit as u64 { return Err(refuse("extended attribute is too large")) }
                let mut out = vec![0; f.size as usize];
                f.read(&*self.dev, self.block, 0, &mut out)?;
                Ok(Some(out))
            }
            _ => Err(bad("extended attribute type")),
        }
    }
    /// Length of a file's contents.
    pub fn len(&mut self, e: &Entry) -> Result<u64> {
        if !e.compressed { return Ok(e.fork_len) }
        let a = self.xattr(e, DECMPFS, 1 << 20)?.ok_or(bad("compressed file without its header"))?;
        Ok(l32(&a, 8) as u64 | (l32(&a, 12) as u64) << 32)
    }
    /// Reads part of an uncompressed file.
    pub fn read_at(&mut self, e: &Entry, offset: u64, out: &mut [u8]) -> Result<()> {
        if e.compressed { return Err(refuse("the file is compressed")) }
        if offset.checked_add(out.len() as u64).is_none_or(|end| end > e.fork_len) { return Err(IoError::OutOfRange) }
        let f = self.fork(e, DATA_FORK)?;
        f.read(&*self.dev, self.block, offset, out)?;
        // Contents not yet committed are still in memory.
        f.pieces(self.block, offset, out.len(), |at, r| {
            for (start, d) in &self.data {
                let (from, to) = (at.max(*start), (at + r.len() as u64).min(start + d.len() as u64));
                if from < to { out[r.start + (from - at) as usize..][..(to - from) as usize].copy_from_slice(&d[(from - start) as usize..(to - start) as usize]) }
            }
            Ok(())
        })
    }
    /// Reads a whole file or link target, decompressing it if needed. Fails if it is longer than `limit`.
    pub fn read(&mut self, e: &Entry, limit: usize) -> Result<Vec<u8>> {
        if matches!(e.kind, Kind::Directory | Kind::Other) { return Err(refuse("not a file")) }
        let len = usize::try_from(self.len(e)?).ok().filter(|n| *n <= limit).ok_or_else(|| refuse(format!("{} is larger than {limit} bytes", e.name)))?;
        let mut out = vec![0; len];
        if !e.compressed { self.read_at(e, 0, &mut out)?; return Ok(out) }
        let a = self.xattr(e, DECMPFS, 1 << 20)?.ok_or(bad("compressed file without its header"))?;
        if a.len() < 16 || &a[..4] != b"fpmc" { return Err(bad("compressed file header")) }
        let mut inflater = inflate::Inflater::new();
        match l32(&a, 4) {
            1 => out.copy_from_slice(a.get(16..16 + len).ok_or(bad("compressed file data"))?),
            3 => expand(&mut inflater, &a[16..], &mut out)?,
            4 => {
                let f = self.fork(e, RESOURCE_FORK)?;
                let mut head = [0; 4];
                f.read(&*self.dev, self.block, 0, &mut head)?;
                let base = g32(&head, 0) as u64 + 4;
                f.read(&*self.dev, self.block, base, &mut head)?;
                let chunks = u32::from_le_bytes(head) as usize;
                if chunks != len.div_ceil(COMPRESSED_CHUNK) { return Err(bad("compressed file chunk count")) }
                let mut table = vec![0; chunks * 8];
                f.read(&*self.dev, self.block, base + 4, &mut table)?;
                let mut packed = Vec::new();
                for (entry, part) in table.chunks_exact(8).zip(out.chunks_mut(COMPRESSED_CHUNK)) {
                    let (at, n) = (l32(entry, 0) as u64, l32(entry, 4) as usize);
                    if n > 2 * COMPRESSED_CHUNK { return Err(bad("compressed file chunk")) }
                    packed.resize(n, 0);
                    f.read(&*self.dev, self.block, base + at, &mut packed)?;
                    expand(&mut inflater, &packed, part)?;
                }
            }
            _ => return Err(bad("unsupported file compression")),
        }
        Ok(out)
    }

    // ---- changes ----

    /// Checks once that the volume can be edited, and loads the allocation bitmap.
    fn begin(&mut self) -> Result<()> {
        if self.broken { return Err(refuse("an earlier change to this volume failed")) }
        if !self.queue.is_empty() { return Err(refuse("the volume is being committed")) }
        if !self.bitmap.is_empty() { return Ok(()) }
        if self.catalog.order != Order::Binary { return Err(refuse("case-insensitive volumes are read-only here")) }
        if self.flags & VOL_JOURNALED != 0 && !self.journal_clean()? { return Err(refuse("the volume's journal has changes to replay")) }
        let need = self.total.div_ceil(8) as usize;
        if self.allocation.size < need as u64 { return Err(bad("allocation file is too short")) }
        let mut bitmap = vec![0; need.next_multiple_of(4096).min(self.allocation.size as usize)];
        self.allocation.read(&*self.dev, self.block, 0, &mut bitmap)?;
        self.bitmap = bitmap;
        Ok(())
    }
    /// True if what is on disk is complete: the journal is empty or, without one, the volume was
    /// unmounted properly.
    pub fn is_clean(&self) -> Result<bool> { if self.flags & VOL_JOURNALED != 0 { self.journal_clean() } else { Ok(self.flags & VOL_UNMOUNTED != 0) } }
    /// True if there is no journal or everything in it has reached the volume.
    fn journal_clean(&self) -> Result<bool> {
        if self.flags & VOL_JOURNALED == 0 { return Ok(true) }
        let mut info = [0; 52];
        self.dev.read_at(g32(&self.header, 12) as u64 * self.block as u64, &mut info)?;
        let flags = g32(&info, 0);
        if flags & 4 != 0 { return Ok(true) }
        if flags & 1 == 0 { return Err(refuse("the journal is on another device")) }
        let mut j = [0; 24];
        self.dev.read_at(g64(&info, 36), &mut j)?;
        // Written in the byte order of the machine that created it.
        if !matches!(&j[..4], b"xLNJ" | b"JNLx") { return Err(bad("journal header")) }
        Ok(j[8..16] == j[16..24])
    }
    fn take_id(&mut self) -> Result<u32> {
        let id = self.next_id;
        self.next_id = id.checked_add(1).filter(|n| *n != u32::MAX).ok_or(refuse("the volume has no file numbers left"))?;
        Ok(id)
    }
    fn mark(&mut self, start: u32, blocks: u32, used: bool) -> Result<()> {
        if start.checked_add(blocks).is_none_or(|end| end > self.total) { return Err(bad("extent outside the volume")) }
        for b in start..start + blocks {
            let (at, bit) = (b as usize / 8, 0x80 >> (b % 8));
            if (self.bitmap[at] & bit != 0) == used { return Err(bad("allocation bitmap disagrees with the extents")) }
            self.bitmap[at] ^= bit;
            self.bitmap_dirty.insert(at / 4096);
        }
        Ok(())
    }
    /// Allocates blocks, in one piece if any free run is long enough.
    fn allocate(&mut self, blocks: u32) -> Result<Vec<(u32, u32)>> {
        if blocks == 0 { return Ok(Vec::new()) }
        if blocks > self.free { return Err(refuse(format!("the volume is full ({} more blocks needed, {} free)", blocks, self.free))) }
        let from = if self.next_alloc < self.total { self.next_alloc } else { 0 };
        let (mut runs, mut have) = (Vec::new(), 0u32);
        for (lo, hi) in [(from, self.total), (0, from)] {
            let mut b = lo;
            while b < hi {
                if b % 8 == 0 && self.bitmap[b as usize / 8] == 0xff { b += 8; continue }
                if self.bitmap[b as usize / 8] & 0x80 >> (b % 8) != 0 { b += 1; continue }
                let start = b;
                while b < hi && b - start < blocks && self.bitmap[b as usize / 8] & 0x80 >> (b % 8) == 0 { b += 1 }
                if b - start == blocks { runs = vec![(start, blocks)]; have = blocks; break }
                if have < blocks { let n = (b - start).min(blocks - have); runs.push((start, n)); have += n }
            }
            if runs.len() == 1 && have == blocks { break }
        }
        if have < blocks { return Err(bad("free block count is wrong")) }
        for &(s, n) in &runs { self.mark(s, n, true)? }
        self.free -= blocks;
        self.next_alloc = runs.last().map_or(from, |r| r.0 + r.1) % self.total;
        Ok(runs)
    }
    /// Makes the volume as large as its partition. Nothing that is on it moves.
    pub fn grow(&mut self) -> Result<bool> {
        let (block, old) = (self.block, self.total);
        let total = u32::try_from(self.dev.len() / block as u64).map_err(|_| refuse("the partition is too large"))?;
        if total <= old { return Ok(false) }
        if block < 2048 { return Err(refuse("volumes with small blocks cannot grow")) }
        self.begin()?;
        (self.broken, self.changed) = (true, true);
        self.total = total;
        self.free += total - old;
        // The last block holds the copy of the header.
        self.mark(old - 1, 1, false)?;
        // The bitmap's file can have room already; otherwise it goes on in the new part.
        let need = total.div_ceil(8) as u64;
        let more = need.saturating_sub(self.allocation.size).div_ceil(block as u64) as u32;
        if more != 0 {
            self.allocation.push((old, more));
            if self.allocation.extents.len() > 8 || old + more >= total { return Err(refuse("the volume's bitmap cannot grow")) }
            self.allocation.size += more as u64 * block as u64;
        }
        let len = (need as usize).next_multiple_of(4096).min(self.allocation.size as usize);
        self.bitmap_dirty.extend(self.bitmap.len() / 4096..len.div_ceil(4096));
        self.bitmap.resize(len, 0);
        self.mark(old, more, true)?;
        self.free -= more;
        self.mark(total - 1, 1, true)?;
        p32(&mut self.header, 44, total);
        self.broken = false;
        Ok(true)
    }
    fn tree(&mut self, which: Which) -> Option<&mut Tree> {
        match which { Which::Extents => Some(&mut self.extents), Which::Catalog => Some(&mut self.catalog), Which::Attributes => self.attributes.as_mut() }
    }
    /// Makes sure a tree can take a few more records, extending its file if needed.
    fn reserve(&mut self, which: Which, records: u32) -> Result<()> {
        let block = self.block;
        let Some(t) = self.tree(which) else { return Ok(()) };
        // One record can split a node on every level and add a root.
        let need = records * (t.depth as u32 + 2);
        if t.free >= need { return Ok(()) }
        let node = t.node_size as u32;
        let bytes = t.fork.clump.max((need + 2) * node).max(16 * node) as u64;
        let blocks = (bytes.next_multiple_of(node.max(block) as u64) / block as u64) as u32;
        if which != Which::Extents { self.reserve(Which::Extents, 8)? }
        self.broken = true;
        self.changed = true;
        let runs = self.allocate(blocks)?;
        self.zero.extend(runs.iter().map(|r| (r.0 as u64 * block as u64, r.1 as u64 * block as u64)));
        let dev = self.dev.clone();
        let t = self.tree(which).ok_or(bad("missing B-tree"))?;
        for r in runs { t.fork.push(r) }
        t.fork.size += blocks as u64 * block as u64;
        let old = t.total;
        t.total = (t.fork.size / t.node_size as u64) as u32;
        t.free = t.free.wrapping_add(t.total - old);
        t.changed = true;
        for n in old..t.total { t.nodes.insert(n, vec![0; t.node_size].into()); }
        while t.map.len() * 8 < t.total as usize {
            let len = t.node_size - 20;
            t.map.resize(t.map.len() + len, 0);
            let n = t.take_node()?;
            let mut map = vec![0; t.node_size].into_boxed_slice();
            map[8] = MAP_NODE;
            p16(&mut map, 10, 1);
            p16(&mut map, t.node_size - 2, DESC as u16);
            p16(&mut map, t.node_size - 4, (DESC + len) as u16);
            t.nodes.insert(n, map);
            t.dirty.insert(n);
            let last = t.map_nodes.last().ok_or(bad("B-tree node map"))?.0;
            p32(t.edit(&*dev, block, last)?, 0, n);
            t.map_nodes.push((n, DESC, len));
        }
        let fork = t.fork.clone();
        match which {
            Which::Extents if fork.extents.len() > 8 => return Err(refuse("the extents file is too fragmented")),
            Which::Extents => {}
            Which::Catalog => self.store_overflow(CATALOG_ID, DATA_FORK, &fork)?,
            Which::Attributes => self.store_overflow(ATTRIBUTES_ID, DATA_FORK, &fork)?,
        }
        self.broken = false;
        Ok(())
    }
    fn store_overflow(&mut self, id: u32, kind: u8, fork: &Fork) -> Result<()> {
        self.drop_overflow(id, kind)?;
        let mut start: u32 = fork.extents.iter().take(8).map(|e| e.1).sum();
        for part in fork.extents.get(8..).unwrap_or(&[]).chunks(8) {
            self.reserve(Which::Extents, 1)?;
            self.broken = true;
            let mut rec = [0; 64];
            store_extents(part, &mut rec);
            self.extents.put(&*self.dev, self.block, &extent_key(kind, id, start), &rec)?;
            start += part.iter().map(|e| e.1).sum::<u32>();
        }
        Ok(())
    }
    fn drop_overflow(&mut self, id: u32, kind: u8) -> Result<()> {
        let mut keys = Vec::new();
        self.extents.walk(&*self.dev, self.block, &extent_key(kind, id, 0), |k, _| {
            let mine = g32(k, 4) == id && k[2] == kind;
            if mine { keys.push(k.to_vec()) }
            mine
        })?;
        for k in keys { self.extents.delete(&*self.dev, self.block, &k)?; }
        Ok(())
    }
    /// Frees a fork. The blocks are only reused after the commit, so an interrupted one loses nothing.
    fn release(&mut self, id: u32, kind: u8, fork: Fork) -> Result<()> {
        self.freed.extend(fork.extents);
        self.drop_overflow(id, kind)
    }

    fn new_record(&self, folder: bool, id: u32, attr: Attr, kind: u16) -> Vec<u8> {
        let mut r = vec![0; if folder { 88 } else { 248 }];
        p16(&mut r, 0, if folder { FOLDER } else { FILE });
        p16(&mut r, 2, if folder { REC_FOLDER_COUNT } else { REC_THREAD });
        p32(&mut r, 8, id);
        for at in [12, 16, 20, 24] { p32(&mut r, at, self.now) }
        p32(&mut r, 32, attr.uid);
        p32(&mut r, 36, attr.gid);
        p16(&mut r, 42, kind << 12 | attr.mode & 0xfff);
        if !folder { p32(&mut r, 44, 1) }
        r
    }
    /// Adds a new file or folder to its parent and to the volume's counts.
    fn link(&mut self, parent: u32, name: &[u16], id: u32, rec: &[u8]) -> Result<()> {
        let folder = g16(rec, 0) == FOLDER;
        self.catalog.put(&*self.dev, self.block, &catalog_key(parent, name), rec)?;
        self.catalog.put(&*self.dev, self.block, &catalog_key(id, &[]), &thread_record(folder, parent, name))?;
        let mut dir = self.by_id(parent)?.filter(|p| p.kind == Kind::Directory).ok_or(bad("file without a parent"))?;
        let valence = g32(&dir.rec, 4).wrapping_add(1);
        p32(&mut dir.rec, 4, valence);
        p32(&mut dir.rec, 16, self.now);
        p32(&mut dir.rec, 20, self.now);
        if folder && g16(&dir.rec, 2) & REC_FOLDER_COUNT != 0 { let n = g32(&dir.rec, 84).wrapping_add(1); p32(&mut dir.rec, 84, n) }
        self.catalog.put(&*self.dev, self.block, &dir.key, &dir.rec)?;
        let counter = if folder { &mut self.folders } else { &mut self.files };
        *counter = counter.wrapping_add(1);
        Ok(())
    }
    /// The parent directory and the on-disk name for a path about to be created.
    fn target(&mut self, path: &str) -> Result<(Entry, Vec<u16>)> {
        let name = components(path)?.pop().ok_or(refuse("the root folder cannot be created"))?;
        if name.iter().any(|c| *c > 0x7e || *c < 0x20) { return Err(refuse(format!("{path}: only ASCII names can be created"))) }
        let dir = path.trim_end_matches('/').rsplit_once('/').map_or("", |p| p.0);
        let parent = self.need(dir)?;
        if parent.kind != Kind::Directory { return Err(refuse(format!("{dir}: not a directory"))) }
        Ok((parent, name))
    }

    /// Creates a directory. Its parent must exist.
    pub fn mkdir(&mut self, path: &str, attr: Attr) -> Result<()> {
        self.begin()?;
        if self.stat(path)?.is_some() { return Err(refuse(format!("{path}: already exists"))) }
        let (parent, name) = self.target(path)?;
        self.reserve(Which::Catalog, 4)?;
        let id = self.take_id()?;
        let rec = self.new_record(true, id, attr, 0o4);
        (self.broken, self.changed) = (true, true);
        self.link(parent.id, &name, id, &rec)?;
        self.broken = false;
        Ok(())
    }
    /// Creates a file, or replaces the contents, owner and mode of an existing one.
    pub fn write_file(&mut self, path: &str, data: &[u8], attr: Attr) -> Result<()> { self.store_file(path, data, attr, 0o10) }
    /// Creates a symbolic link, or points an existing one elsewhere.
    pub fn symlink(&mut self, path: &str, target: &str, attr: Attr) -> Result<()> { self.store_file(path, target.as_bytes(), attr, 0o12) }

    fn store_file(&mut self, path: &str, data: &[u8], attr: Attr, kind: u16) -> Result<()> {
        self.begin()?;
        let old = self.stat(path)?;
        let wanted = if kind == 0o12 { Kind::Symlink } else { Kind::File };
        if old.as_ref().is_some_and(|e| e.kind != wanted) { return Err(refuse(format!("{path}: exists and is not a {wanted:?}"))) }
        let place = if old.is_none() { Some(self.target(path)?) } else { None };
        let blocks = u32::try_from((data.len() as u64).div_ceil(self.block as u64)).map_err(|_| refuse("the file is too large"))?;
        self.reserve(Which::Catalog, 4)?;
        self.reserve(Which::Extents, 2)?;
        self.reserve(Which::Attributes, 2)?;

        (self.broken, self.changed) = (true, true);
        let mut fork = Fork { size: data.len() as u64, ..Fork::default() };
        for run in self.allocate(blocks)? { fork.push(run) }
        let mut at = 0;
        for &(start, n) in &fork.extents {
            let end = (at + n as usize * self.block as usize).min(data.len());
            let mut part = data[at..end].to_vec();
            part.resize(n as usize * self.block as usize, 0);
            self.data.push((start as u64 * self.block as u64, part));
            at = end;
        }
        match (old, place) {
            (Some(mut e), _) => {
                for kind in [DATA_FORK, RESOURCE_FORK] { let f = self.fork(&e, kind)?; self.release(e.id, kind, f)? }
                self.uncompress(&mut e)?;
                self.set_owner(&mut e.rec, attr);
                p32(&mut e.rec, 16, self.now);
                e.rec[168..248].fill(0);
                fork.store(&mut e.rec[88..168]);
                self.catalog.put(&*self.dev, self.block, &e.key, &e.rec)?;
                self.store_overflow(e.id, DATA_FORK, &fork)?;
            }
            (None, Some((parent, name))) => {
                let id = self.take_id()?;
                let mut rec = self.new_record(false, id, attr, kind);
                if kind == 0o12 { rec[48..56].copy_from_slice(b"slnkrhap") }
                fork.store(&mut rec[88..168]);
                self.link(parent.id, &name, id, &rec)?;
                self.store_overflow(id, DATA_FORK, &fork)?;
            }
            (None, None) => return Err(refuse("no place for the file")),
        }
        self.broken = false;
        Ok(())
    }
    /// Deletes a file or symbolic link, given as `stat` or `list` returned it. Hard links are refused.
    pub fn remove(&mut self, e: &Entry) -> Result<()> {
        self.begin()?;
        if !matches!(e.kind, Kind::File | Kind::Symlink) { return Err(refuse(format!("{}: only files can be deleted", e.name))) }
        // `list` gives a hard link its own name and parent, but the key of the file it stands for.
        if g32(&e.key, 2) != e.parent || g32(&e.rec, 44) > 1 { return Err(refuse(format!("{}: hard links cannot be deleted", e.name))) }
        let e = self.read_catalog(&e.key)?.filter(|now| now.id == e.id).ok_or_else(|| refuse(format!("{}: no longer there", e.name)))?;
        let mut dir = self.by_id(e.parent)?.filter(|p| p.kind == Kind::Directory).ok_or(bad("file without a parent"))?;
        let forks = [(DATA_FORK, self.fork(&e, DATA_FORK)?), (RESOURCE_FORK, self.fork(&e, RESOURCE_FORK)?)];
        let mut attributes = Vec::new();
        if let Some(tree) = &mut self.attributes {
            tree.walk(&*self.dev, self.block, &attribute_key(e.id, "", 0), |k, d| {
                let mine = g32(k, 4) == e.id;
                if mine { attributes.push((k.to_vec(), d.to_vec())) }
                mine
            })?;
        }
        self.reserve(Which::Catalog, 1)?;

        (self.broken, self.changed) = (true, true);
        for (kind, fork) in forks { self.release(e.id, kind, fork)? }
        for (key, data) in attributes {
            let list = match g32(&data, 0) { 0x20 => data.get(24..88), 0x30 => data.get(8..72), _ => None };
            self.freed.extend(list.map(extents).unwrap_or_default());
            if let Some(tree) = &mut self.attributes { tree.delete(&*self.dev, self.block, &key)?; }
        }
        self.catalog.delete(&*self.dev, self.block, &e.key)?;
        self.catalog.delete(&*self.dev, self.block, &catalog_key(e.id, &[]))?;
        let valence = g32(&dir.rec, 4).saturating_sub(1);
        p32(&mut dir.rec, 4, valence);
        p32(&mut dir.rec, 16, self.now);
        p32(&mut dir.rec, 20, self.now);
        self.catalog.put(&*self.dev, self.block, &dir.key, &dir.rec)?;
        self.files = self.files.saturating_sub(1);
        self.broken = false;
        Ok(())
    }
    /// Lets the guest read a file, or files that it will create in a directory, before the user has entered
    /// the passcode after a restart (protection class D). Returns whether that was not so. Only for volumes
    /// with content protection.
    ///
    /// The contents are not encrypted on this disk, so for a file only the kernel's note about it goes; the
    /// kernel makes a new one of class D (cp_entry_init). Without a note a directory would get no class,
    /// and its new files the one that is locked.
    pub fn allow_before_unlock(&mut self, e: &Entry) -> Result<bool> {
        const NOTE: &str = "com.apple.system.cprotect";
        const CLASS_D: u32 = 4;
        if self.flags & VOL_PROTECTED == 0 { return Ok(false) }
        let old = self.xattr(e, NOTE, 4096)?;
        let class = match &old { Some(v) => Some(*v.get(8).ok_or(bad("content protection"))? & 0x1f), None => None };
        let folder = e.kind == Kind::Directory;
        if class == Some(CLASS_D as u8) || class.is_none() && !folder { return Ok(false) }
        self.begin()?;
        self.reserve(Which::Catalog, 1)?;
        self.reserve(Which::Attributes, 1)?;
        let mut e = self.read_catalog(&e.key)?.filter(|now| now.id == e.id).ok_or_else(|| refuse(format!("{}: no longer there", e.name)))?;
        (self.broken, self.changed) = (true, true);
        if folder {
            // As the kernel writes it: version 5, no flags, class, version of the system, revision 1, no key.
            let mut note = vec![0; 16];
            p32(&mut note, 0, 0x10);
            p32(&mut note, 12, 20);
            for word in [5, 0, CLASS_D, 0x0e47_003d, 1] { note.extend(word.to_le_bytes()) }
            let tree = self.attributes.as_mut().ok_or(bad("missing B-tree"))?;
            tree.put(&*self.dev, self.block, &attribute_key(e.id, NOTE, 0), &note)?;
            let flags = g16(&e.rec, 2) | REC_ATTRIBUTES;
            p16(&mut e.rec, 2, flags);
        } else {
            self.drop_attribute(&mut e, NOTE)?;
        }
        self.catalog.put(&*self.dev, self.block, &e.key, &e.rec)?;
        self.broken = false;
        Ok(true)
    }
    /// Deletes an attribute without extents of its own. The caller stores the file's record.
    fn drop_attribute(&mut self, e: &mut Entry, name: &str) -> Result<()> {
        let Some(tree) = &mut self.attributes else { return Ok(()) };
        tree.delete(&*self.dev, self.block, &attribute_key(e.id, name, 0))?;
        let mut left = false;
        tree.walk(&*self.dev, self.block, &attribute_key(e.id, "", 0), |k, _| { left = g32(k, 4) == e.id; false })?;
        if !left { let flags = g16(&e.rec, 2) & !REC_ATTRIBUTES; p16(&mut e.rec, 2, flags) }
        Ok(())
    }
    /// Turns a compressed file record into a plain one.
    fn uncompress(&mut self, e: &mut Entry) -> Result<()> {
        if !e.compressed { return Ok(()) }
        e.rec[41] &= !UF_COMPRESSED;
        self.drop_attribute(e, DECMPFS)
    }
    fn set_owner(&self, rec: &mut [u8], attr: Attr) {
        p32(rec, 32, attr.uid);
        p32(rec, 36, attr.gid);
        let mode = g16(rec, 42) & 0xf000 | attr.mode & 0xfff;
        p16(rec, 42, mode);
        p32(rec, 20, self.now);
    }
    pub fn set_attr(&mut self, path: &str, attr: Attr) -> Result<()> {
        self.begin()?;
        let mut e = self.need(path)?;
        self.reserve(Which::Catalog, 1)?;
        (self.broken, self.changed) = (true, true);
        self.set_owner(&mut e.rec, attr);
        self.catalog.put(&*self.dev, self.block, &e.key, &e.rec)?;
        self.broken = false;
        Ok(())
    }
    /// Overwrites bytes of an uncompressed file where they are. Nothing else about the file changes.
    pub fn patch(&mut self, e: &Entry, offset: u64, data: &[u8]) -> Result<()> {
        self.begin()?;
        if e.compressed || e.kind != Kind::File { return Err(refuse("only plain files can be changed in place")) }
        if offset.checked_add(data.len() as u64).is_none_or(|end| end > e.fork_len) { return Err(IoError::OutOfRange) }
        let mut parts = Vec::new();
        self.fork(e, DATA_FORK)?.pieces(self.block, offset, data.len(), |at, r| { parts.push((at, data[r].to_vec())); Ok(()) })?;
        self.data.extend(parts);
        self.changed = true;
        Ok(())
    }

    /// Collects everything `commit` has to write.
    fn plan(&mut self) -> Result<()> {
        let (dev, block) = (self.dev.clone(), self.block);
        // The only step that may read, so `Pending` cannot leave the rest half done.
        for t in [Some(&mut self.extents), Some(&mut self.catalog), self.attributes.as_mut()].into_iter().flatten() { t.seal(&*dev, block)? }
        self.broken = true;
        for (start, blocks) in std::mem::take(&mut self.freed) {
            self.mark(start, blocks, false)?;
            self.free = self.free.wrapping_add(blocks);
        }
        let mut nodes = Vec::new();
        let count = u32::from_be_bytes(self.header[68..72].try_into().unwrap()).wrapping_add(1);
        for (tree, at) in [(Some(&mut self.extents), 192), (Some(&mut self.catalog), 272), (self.attributes.as_mut(), 352)] {
            let Some(t) = tree else { continue };
            for n in std::mem::take(&mut t.dirty) {
                let node = &t.nodes[&n];
                t.fork.pieces(block, n as u64 * t.node_size as u64, t.node_size, |at, r| { nodes.push(Op::Write(at, node[r].to_vec())); Ok(()) })?;
            }
            t.changed = false;
            t.fork.store(&mut self.header[at..at + 80]);
        }
        for page in std::mem::take(&mut self.bitmap_dirty) {
            let part = self.bitmap.get(page * 4096..).unwrap_or(&[]);
            let part = &part[..part.len().min(4096)];
            self.allocation.pieces(block, page as u64 * 4096, part.len(), |at, r| { nodes.push(Op::Write(at, part[r].to_vec())); Ok(()) })?;
        }
        self.allocation.store(&mut self.header[112..192]);
        let h = &mut self.header;
        for (at, v) in [(20, self.now), (32, self.files), (36, self.folders), (48, self.free), (52, self.next_alloc), (64, self.next_id), (68, count)] { p32(h, at, v) }
        p32(h, 4, self.flags & !VOL_UNMOUNTED | VOL_INCONSISTENT);
        let unfinished = h.to_vec();
        p32(h, 4, self.flags);
        let done = h.to_vec();
        self.queue.push_back(Op::Write(HEADER_AT, unfinished));
        self.queue.push_back(Op::Flush);
        self.queue.extend(std::mem::take(&mut self.zero).into_iter().map(|z| Op::Zero(z.0, z.1)));
        self.queue.extend(std::mem::take(&mut self.data).into_iter().map(|d| Op::Write(d.0, d.1)));
        self.queue.extend(nodes);
        self.queue.push_back(Op::Flush);
        self.queue.push_back(Op::Write(self.total as u64 * block as u64 - 1024, done.clone()));
        self.queue.push_back(Op::Write(HEADER_AT, done));
        self.queue.push_back(Op::Flush);
        self.broken = false;
        Ok(())
    }
}

impl<D: WriteAt + ?Sized> Volume<D> {
    /// Writes all changes. After an error, including `Pending`, calling it again continues.
    pub fn commit(&mut self) -> Result<()> {
        if self.queue.is_empty() {
            if self.broken { return Err(refuse("an earlier change to this volume failed")) }
            if !self.changed { return Ok(()) }
            self.plan()?;
        }
        while let Some(op) = self.queue.front_mut() {
            match op {
                Op::Write(at, data) => self.dev.write_at(*at, data)?,
                Op::Flush => self.dev.flush()?,
                Op::Zero(at, left) => {
                    const CHUNK: u64 = 1 << 16;
                    let mut buf = [0; CHUNK as usize];
                    while *left != 0 {
                        let n = CHUNK.min(*left) as usize;
                        self.dev.read_at(*at, &mut buf[..n])?;
                        if buf[..n].iter().any(|b| *b != 0) { buf.fill(0); self.dev.write_at(*at, &buf[..n])? }
                        (*at, *left) = (*at + n as u64, *left - n as u64);
                    }
                }
            }
            self.queue.pop_front();
        }
        self.changed = false;
        Ok(())
    }
}

/// Sectors that replace those of the disk, by number.
type Sectors = BTreeMap<u64, [u8; SECTOR]>;
const SECTOR: usize = 512;
const JOURNAL_HEADER: usize = 44;

/// A volume as it is once its journal has been replayed. Nothing is written before the first
/// `write_at`, which puts the replayed sectors in place and empties the journal first.
pub struct Recovered<D: ?Sized> {
    /// Why the journal could not be replayed. The volume then shows its state on disk and must not be changed.
    pub problem: Option<IoError>,
    /// The sectors to put in place, and the sector of the journal header with its new contents.
    replay: Mutex<Option<(Sectors, u64)>>,
    dev: Arc<D>,
}
impl<D: ReadAt + ?Sized> Recovered<D> {
    pub fn open(dev: Arc<D>) -> Result<Self> {
        match replay(&*dev) {
            Ok(r) => Ok(Recovered { problem: None, replay: Mutex::new(r), dev }),
            Err(IoError::Pending) => Err(IoError::Pending),
            Err(e) => Ok(Recovered { problem: Some(e), replay: Mutex::new(None), dev }),
        }
    }
    fn state(&self) -> MutexGuard<'_, Option<(Sectors, u64)>> { self.replay.lock().unwrap_or_else(PoisonError::into_inner) }
}
impl<D: ReadAt + ?Sized> ReadAt for Recovered<D> {
    fn len(&self) -> u64 { self.dev.len() }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.dev.read_at(offset, out)?;
        let end = offset + out.len() as u64;
        if let Some((sectors, _)) = &*self.state() {
            for (n, s) in sectors.range(offset / SECTOR as u64..end.div_ceil(SECTOR as u64)) {
                let start = n * SECTOR as u64;
                let (from, to) = (offset.max(start), end.min(start + SECTOR as u64));
                out[(from - offset) as usize..(to - offset) as usize].copy_from_slice(&s[(from - start) as usize..(to - start) as usize]);
            }
        }
        Ok(())
    }
}
impl<D: WriteAt + ?Sized> WriteAt for Recovered<D> {
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<()> {
        if self.problem.is_some() { return Err(refuse("the volume's journal could not be replayed")) }
        let mut state = self.state();
        if let Some((sectors, header)) = &*state {
            // Interrupted before the header is written, the journal is still there to be replayed again.
            for (n, s) in sectors.iter().filter(|s| s.0 != header) { self.dev.write_at(n * SECTOR as u64, s)? }
            self.dev.flush()?;
            self.dev.write_at(header * SECTOR as u64, &sectors[header])?;
            self.dev.flush()?;
            *state = None;
        }
        drop(state);
        self.dev.write_at(offset, data)
    }
    fn flush(&self) -> Result<()> { self.dev.flush() }
}
/// The journal's checksum: every byte is added to and mixed into the shifted sum.
fn journal_sum(data: &[u8]) -> u32 { !data.iter().fold(0u32, |c, b| c << 8 ^ c.wrapping_add(*b as u32)) }
fn l16(b: &[u8], at: usize) -> usize { g16(b, at).swap_bytes() as usize }
fn l64(b: &[u8], at: usize) -> u64 { g64(b, at).swap_bytes() }

/// Collects what the journal holds. `None` if there is nothing to replay.
///
/// Only what checks out completely is accepted. Everything is little-endian, as this machine writes it.
fn replay(dev: &(impl ReadAt + ?Sized)) -> Result<Option<(Sectors, u64)>> {
    let mut h = [0; HEADER];
    dev.read_at(HEADER_AT, &mut h)?;
    if !matches!(&h[..2], b"HX" | b"H+") || g32(&h, 4) & VOL_JOURNALED == 0 { return Ok(None) }
    let mut info = [0; 52];
    dev.read_at(g32(&h, 12) as u64 * g32(&h, 40) as u64, &mut info)?;
    if g32(&info, 0) & 4 != 0 { return Ok(None) }
    let (base, size) = (g64(&info, 36), g64(&info, 44));
    let mut head = [0; SECTOR];
    if g32(&info, 0) & 1 == 0 || base % SECTOR as u64 != 0 { return Err(refuse("the journal is not on this volume")) }
    dev.read_at(base, &mut head)?;
    let (start, end, block, first) = (l64(&head, 8), l64(&head, 16), l32(&head, 32) as u64, l32(&head, 40) as u64);
    let mut sum = head;
    sum[36..40].fill(0);
    if &head[..8] != b"xLNJ\x78\x56\x34\x12" || first != SECTOR as u64 || l64(&head, 24) != size || size > 1 << 30 { return Err(bad("journal header")) }
    if journal_sum(&sum[..JOURNAL_HEADER]) != l32(&head, 36) { return Err(bad("journal header checksum")) }
    let inside = |at: u64| at >= first && at < size && at % first == 0;
    if !inside(start) || !inside(end) || block % first != 0 || !(first..=1 << 20).contains(&block) || size < first + block { return Err(bad("journal header")) }

    // The space after the header is a ring.
    let read = |at: u64, out: &mut [u8]| {
        let n = ((size - at) as usize).min(out.len());
        let (a, b) = out.split_at_mut(n);
        dev.read_at(base + at, a)?;
        dev.read_at(base + first, b)
    };
    let after = |at: u64, n: u64| if at + n >= size { at + n - size + first } else { at + n };
    // Length and sequence number of the transaction at `at`.
    let transaction = |at: u64, sectors: &mut Sectors| -> Result<(u64, u32)> {
        let mut list = vec![0; block as usize];
        read(at, &mut list)?;
        let (n, used, sum, flags) = (l16(&list, 2), l32(&list, 4) as u64, l32(&list, 8), l32(&list, 12));
        let (last, sequence) = (l32(&list, 24) == 0, l32(&list, 28));
        list[8..12].fill(0);
        if n < 2 || 16 + 16 * n > list.len() || used < block || used > size - first || journal_sum(&list[..32]) != sum { return Err(bad("journal transaction")) }
        if flags & 3 != 3 || !last { return Err(refuse("the journal holds a transaction of an unknown form")) }
        let mut from = block;
        for i in 1..n {
            let (to, len, sum) = (l64(&list, 16 + 16 * i), l32(&list, 24 + 16 * i) as u64, l32(&list, 28 + 16 * i));
            if len % first != 0 || len > used - from { return Err(bad("journal transaction")) }
            // Blocks freed again before the transaction ended are marked and skipped.
            if to != u64::MAX {
                let mut data = vec![0; len as usize];
                read(after(at, from), &mut data)?;
                if journal_sum(&data) != sum { return Err(bad("journal block checksum")) }
                if to.checked_mul(first).and_then(|o| o.checked_add(len)).is_none_or(|end| end > dev.len()) { return Err(bad("journal block address")) }
                for (k, s) in data.as_chunks::<SECTOR>().0.iter().enumerate() { sectors.insert(to + k as u64, *s); }
            }
            from += len;
        }
        if from != used { return Err(bad("journal transaction")) }
        Ok((used, sequence))
    };

    let (mut sectors, mut at, mut total, mut sequence) = (Sectors::new(), start, 0, l32(&head, 44));
    while at != end {
        let (used, s) = transaction(at, &mut sectors)?;
        total += used;
        if total > size - first { return Err(bad("journal transactions overlap")) }
        (at, sequence) = (after(at, used), s);
    }
    // The header is written after the transactions, so complete ones may follow the end it names. What
    // comes after those is torn or older: a checksum or the sequence number does not fit.
    loop {
        let mut more = Sectors::new();
        match transaction(at, &mut more) {
            Ok((used, s)) if s == sequence.wrapping_add(1) && total + used <= size - first => {
                total += used;
                (at, sequence) = (after(at, used), s);
                sectors.append(&mut more);
            }
            Err(e @ (IoError::Pending | IoError::Host(_))) => return Err(e),
            _ => break,
        }
    }
    if sectors.is_empty() { return Ok(None) }
    for r in [8..16, 16..24] { head[r].copy_from_slice(&at.to_le_bytes()) }
    head[44..48].copy_from_slice(&sequence.to_le_bytes());
    head[36..40].fill(0);
    let sum = journal_sum(&head[..JOURNAL_HEADER]);
    head[36..40].copy_from_slice(&sum.to_le_bytes());
    let header = base / SECTOR as u64;
    sectors.insert(header, head);
    Ok(Some((sectors, header)))
}

/// Appends the extents a fork keeps in the overflow tree.
fn complete(tree: &mut Tree, dev: &(impl ReadAt + ?Sized), block: u32, id: u32, kind: u8, f: &mut Fork) -> Result<()> {
    while f.mapped() < f.blocks as u64 {
        let rec = tree.get(dev, block, &extent_key(kind, id, f.mapped() as u32))?.ok_or(bad("missing file extents"))?;
        let more = extents(rec.get(..64).unwrap_or(&[]));
        if more.is_empty() { return Err(bad("missing file extents")) }
        f.extents.extend(more);
    }
    if f.mapped() != f.blocks as u64 || f.size > f.blocks as u64 * block as u64 { return Err(bad("file extents")) }
    Ok(())
}
/// One compressed chunk: a zlib stream, or raw bytes after a marker.
fn expand(inflater: &mut inflate::Inflater, packed: &[u8], out: &mut [u8]) -> Result<()> {
    match packed.split_first() {
        Some((m, raw)) if m & 0xf == 0xf => out.copy_from_slice(raw.get(..out.len()).ok_or(bad("compressed file data"))?),
        _ => inflate::zlib(inflater, packed, out).map_err(IoError::Corrupt)?,
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    pub const NOW: u32 = 1_700_000_000;
    pub const DIR: Attr = Attr { mode: 0o755, uid: 0, gid: 0 };
    pub const PLAIN: Attr = Attr { mode: 0o644, uid: 501, gid: 20 };

    /// A disk in memory that can fail from the n-th write on, or answer every other write with `Pending`.
    pub struct Mem { bytes: Mutex<Vec<u8>>, pub writes: AtomicU32, pub fail_at: AtomicU32, pub stutter: bool }
    impl Mem {
        pub fn new(bytes: Vec<u8>) -> Arc<Mem> {
            Arc::new(Mem { bytes: Mutex::new(bytes), writes: AtomicU32::new(0), fail_at: AtomicU32::new(u32::MAX), stutter: false })
        }
        pub fn bytes(&self) -> Vec<u8> { self.bytes.lock().unwrap().clone() }
    }
    impl ReadAt for Mem {
        fn len(&self) -> u64 { self.bytes.lock().unwrap().len() as u64 }
        fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<()> {
            let b = self.bytes.lock().unwrap();
            let end = offset.checked_add(out.len() as u64).filter(|e| *e <= b.len() as u64).ok_or(IoError::OutOfRange)?;
            out.copy_from_slice(&b[offset as usize..end as usize]);
            Ok(())
        }
    }
    impl WriteAt for Mem {
        fn write_at(&self, offset: u64, data: &[u8]) -> Result<()> {
            let n = self.writes.fetch_add(1, Relaxed);
            if n >= self.fail_at.load(Relaxed) { return Err(refuse("power cut")) }
            if self.stutter && n % 2 == 0 { return Err(IoError::Pending) }
            let mut b = self.bytes.lock().unwrap();
            let end = offset.checked_add(data.len() as u64).filter(|e| *e <= b.len() as u64).ok_or(IoError::OutOfRange)?;
            b[offset as usize..end as usize].copy_from_slice(data);
            Ok(())
        }
        fn flush(&self) -> Result<()> { Ok(()) }
    }

    pub fn format(size: usize) -> Volume<Mem> {
        let f = Format { name: "Data", uuid: *b"12345678", journal: true, protected: false, root: DIR };
        Volume::format(Mem::new(vec![0; size]), NOW, &f).unwrap()
    }
    /// Runs Apple's checker on the volume. It only works on devices, so the image is attached first; set
    /// `N42_FSCK=1` on a Mac to include this.
    pub fn fsck(v: &Volume<Mem>) { fsck_bytes(&v.dev.bytes()) }
    pub fn fsck_bytes(bytes: &[u8]) {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        if std::env::var_os("N42_FSCK").is_none() { return }
        let path = std::env::temp_dir().join(format!("n42-hfs-{}-{}.img", std::process::id(), NEXT.fetch_add(1, Relaxed)));
        std::fs::write(&path, bytes).unwrap();
        let run = |tool: &str, args: &[&str]| {
            let out = std::process::Command::new(tool).args(args).output().unwrap();
            (out.status.success(), String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr))
        };
        let (ok, text) = run("/usr/bin/hdiutil", &["attach", "-nomount", "-readonly", "-imagekey", "diskimage-class=CRawDiskImage", path.to_str().unwrap()]);
        let disk = text.split_whitespace().find(|w| w.starts_with("/dev/disk")).map(str::to_owned);
        let Some(disk) = disk.filter(|_| ok) else { panic!("cannot attach the image: {text}") };
        let (ok, text) = run("/sbin/fsck_hfs", &["-f", "-n", &disk.replace("/dev/", "/dev/r")]);
        run("/usr/bin/hdiutil", &["detach", &disk]);
        std::fs::remove_file(&path).unwrap();
        assert!(ok && text.contains("appears to be OK") && !text.contains("needs to be repaired"), "{text}");
    }
    fn pattern(seed: usize, len: usize) -> Vec<u8> { (0..len).map(|i| (i * 7 + i / 251 + seed * 13) as u8).collect() }
    fn read(v: &mut Volume<Mem>, path: &str) -> Vec<u8> { let e = v.need(path).unwrap(); v.read(&e, 1 << 26).unwrap() }

    #[test]
    fn a_volume_grows_with_its_partition() {
        // The bitmap of the small volume is one block, that of the large one two.
        let mut v = format(100 << 20);
        v.write_file("/a", &pattern(1, 3_000_001), PLAIN).unwrap();
        v.commit().unwrap();
        let free = v.free_bytes();
        assert!(!v.grow().unwrap(), "it fills its partition already");
        let mut bytes = v.dev.bytes();
        bytes.resize(200 << 20, 0);
        let mut v = Volume::open(Mem::new(bytes), NOW).unwrap();
        assert!(v.grow().unwrap());
        assert_eq!(v.free_bytes(), free + (100 << 20) - 4096);
        v.write_file("/b", &pattern(2, 120 << 20), PLAIN).unwrap();
        v.commit().unwrap();
        fsck(&v);
        let mut v = Volume::open(v.dev.clone(), NOW).unwrap();
        assert!(read(&mut v, "/a") == pattern(1, 3_000_001));
        let b = v.need("/b").unwrap();
        assert!(v.read(&b, 1 << 28).unwrap() == pattern(2, 120 << 20));
        assert!(!v.grow().unwrap());
    }
    #[test]
    fn a_fresh_volume_is_valid_and_keeps_what_is_put_in_it() {
        let mut v = format(48 << 20);
        v.commit().unwrap();
        fsck(&v);
        v.mkdir("/db", Attr { mode: 0o1777, uid: 25, gid: 26 }).unwrap();
        v.write_file("/db/a:b", b"colon", PLAIN).unwrap();
        v.write_file("/db/empty", b"", PLAIN).unwrap();
        v.write_file("/big", &pattern(1, 3_000_001), PLAIN).unwrap();
        v.symlink("/tmp", "private/var/tmp", DIR).unwrap();
        assert_eq!(read(&mut v, "/big"), pattern(1, 3_000_001), "readable before the commit");
        v.commit().unwrap();
        fsck(&v);

        let mut v = Volume::open(v.dev.clone(), NOW).unwrap();
        let db = v.need("/db").unwrap();
        assert_eq!((db.kind, db.attr), (Kind::Directory, Attr { mode: 0o1777, uid: 25, gid: 26 }));
        assert_eq!(v.list(&db).unwrap().iter().map(|e| e.name.as_str()).collect::<Vec<_>>(), ["a:b", "empty"]);
        assert_eq!((read(&mut v, "/db/a:b"), read(&mut v, "/db/empty")), (b"colon".to_vec(), vec![]));
        assert_eq!(read(&mut v, "/big"), pattern(1, 3_000_001));
        assert_eq!((v.need("/tmp").unwrap().kind, read(&mut v, "/tmp")), (Kind::Symlink, b"private/var/tmp".to_vec()));
        assert_eq!(v.need("/big").unwrap().created, NOW);
        assert!(v.stat("/DB").unwrap().is_none(), "names are case-sensitive");
        assert!(v.stat("/big/x").unwrap().is_none());
    }

    #[test]
    fn trees_split_and_grow() {
        let mut v = format(64 << 20);
        let nodes = v.catalog.total;
        // A fixed permutation, so that inserts hit the front, middle and end of the tree.
        let name = |i: u32| format!("/d{}/file-with-a-rather-long-name-to-fill-nodes-{:05}", i % 7, i.wrapping_mul(2_654_435_761) % 100_000 * 1000 + i);
        for d in 0..7 { v.mkdir(&format!("/d{d}"), DIR).unwrap() }
        let mut names: Vec<String> = (0..4000).map(name).collect();
        for n in &names { v.write_file(n, n.as_bytes(), PLAIN).unwrap() }
        assert!(v.catalog.total > nodes, "the catalog file had to grow");
        assert!(v.catalog.depth >= 3);
        v.commit().unwrap();
        fsck(&v);
        let mut v = Volume::open(v.dev.clone(), NOW).unwrap();
        for n in &names { assert_eq!(read(&mut v, n), n.as_bytes()) }
        names.sort();
        names.dedup();
        let mut found = v.scan(|e| e.name.starts_with("file-")).unwrap();
        found.sort_by(|a, b| (a.parent, &a.name).cmp(&(b.parent, &b.name)));
        assert_eq!(found.len(), names.len());
        assert_eq!(v.path_of(&found[0]).unwrap(), names[0]);
    }

    #[test]
    fn replaced_files_free_their_blocks_and_fragments_go_to_the_overflow_tree() {
        let mut v = format(40 << 20);
        for i in 0..200 { v.write_file(&format!("/f{i:03}"), &pattern(i, 4096), PLAIN).unwrap() }
        let filler = v.free_bytes() as usize - 10 * 4096;
        v.write_file("/filler", &vec![1; filler], PLAIN).unwrap();
        v.commit().unwrap();
        for i in (0..200).step_by(2) { v.write_file(&format!("/f{i:03}"), b"", Attr { mode: 0o600, uid: 1, gid: 2 }).unwrap() }
        assert_eq!(v.free_bytes(), 10 * 4096, "blocks are only reusable after the commit");
        v.commit().unwrap();
        assert_eq!(v.free_bytes(), 110 * 4096);
        v.write_file("/scattered", &pattern(9, 100 * 4096 - 5), PLAIN).unwrap();
        v.commit().unwrap();
        fsck(&v);
        let e = v.need("/scattered").unwrap();
        assert!(v.fork(&e, DATA_FORK).unwrap().extents.len() > 16);

        let mut v = Volume::open(v.dev.clone(), NOW).unwrap();
        assert_eq!(read(&mut v, "/scattered"), pattern(9, 100 * 4096 - 5));
        assert_eq!(v.need("/f000").unwrap().attr, Attr { mode: 0o600, uid: 1, gid: 2 });
        assert_eq!(read(&mut v, "/f001"), pattern(1, 4096));
        // Replacing it empties the overflow tree again.
        v.write_file("/scattered", b"small", PLAIN).unwrap();
        v.commit().unwrap();
        assert_eq!((v.extents.records, v.extents.depth, v.extents.root), (0, 0, 0));
        fsck(&v);
        assert!(matches!(v.write_file("/huge", &vec![0; 64 << 20], PLAIN), Err(IoError::Host(_))));
    }

    #[test]
    fn deleted_files_leave_nothing_behind() {
        let mut v = format(40 << 20);
        v.mkdir("/dir", DIR).unwrap();
        v.write_file("/dir/keep", b"keep", PLAIN).unwrap();
        v.commit().unwrap();
        let (files, free) = (v.files, v.free_bytes());
        for i in 0..200 { v.write_file(&format!("/f{i:03}"), &pattern(i, 4096), PLAIN).unwrap() }
        let filler = v.free_bytes() as usize - 10 * 4096;
        v.write_file("/filler", &vec![1; filler], PLAIN).unwrap();
        v.commit().unwrap();
        for i in (0..200).step_by(2) { let e = v.need(&format!("/f{i:03}")).unwrap(); v.remove(&e).unwrap() }
        v.commit().unwrap();
        v.write_file("/dir/scattered", &pattern(9, 100 * 4096 - 5), PLAIN).unwrap();
        v.symlink("/dir/link", "keep", DIR).unwrap();
        let e = v.need("/dir/scattered").unwrap();
        assert!(v.fork(&e, DATA_FORK).unwrap().extents.len() > 16);
        let mut value = vec![0; 16 + 4];
        p32(&mut value, 0, 0x10);
        p32(&mut value, 12, 4);
        for name in ["one", "two"] { v.attributes.as_mut().unwrap().put(&*v.dev, v.block, &attribute_key(e.id, name, 0), &value).unwrap() }
        let mut marked = e.clone();
        p16(&mut marked.rec, 2, REC_THREAD | REC_ATTRIBUTES);
        v.catalog.put(&*v.dev, v.block, &marked.key, &marked.rec).unwrap();
        v.commit().unwrap();
        fsck(&v);

        let mut v = Volume::open(v.dev.clone(), NOW).unwrap();
        let dir = v.need("/dir").unwrap();
        assert!(v.remove(&dir).is_err(), "folders stay");
        for e in v.list(&dir).unwrap() { if e.name != "keep" { v.remove(&e).unwrap(); assert!(v.remove(&e).is_err(), "only once") } }
        for e in v.scan(|e| e.name.starts_with('f') && e.kind == Kind::File).unwrap() { v.remove(&e).unwrap() }
        v.commit().unwrap();
        fsck(&v);
        let mut v = Volume::open(v.dev.clone(), NOW).unwrap();
        assert_eq!((v.files, v.free_bytes()), (files, free));
        assert_eq!((v.extents.records, v.attributes.as_ref().unwrap().records), (0, 0));
        assert_eq!(v.list(&dir).unwrap().iter().map(|e| e.name.as_str()).collect::<Vec<_>>(), ["keep"]);
        assert_eq!(read(&mut v, "/dir/keep"), b"keep");
    }

    #[test]
    fn files_and_folders_become_readable_before_the_passcode() {
        let f = Format { name: "Data", uuid: *b"12345678", journal: true, protected: true, root: DIR };
        let mut v = Volume::format(Mem::new(vec![0; 40 << 20]), NOW, &f).unwrap();
        v.mkdir("/dir", DIR).unwrap();
        v.write_file("/dir/f", &pattern(1, 9000), PLAIN).unwrap();
        v.write_file("/dir/new", b"no note yet", PLAIN).unwrap();
        const NOTE: &str = "com.apple.system.cprotect";
        // What the kernel notes for a file of class C, here with an empty key.
        let mut e = v.need("/dir/f").unwrap();
        let mut note = vec![0; 16 + 60];
        p32(&mut note, 0, 0x10);
        p32(&mut note, 12, 60);
        (note[16], note[24]) = (5, 3);
        v.attributes.as_mut().unwrap().put(&*v.dev, v.block, &attribute_key(e.id, NOTE, 0), &note).unwrap();
        p16(&mut e.rec, 2, REC_THREAD | REC_ATTRIBUTES);
        v.catalog.put(&*v.dev, v.block, &e.key, &e.rec).unwrap();
        v.commit().unwrap();
        for (path, changes) in [("/dir", true), ("/dir/f", true), ("/dir/new", false)] {
            for want in [changes, false] { let e = v.need(path).unwrap(); assert_eq!(v.allow_before_unlock(&e).unwrap(), want, "{path}") }
        }
        v.commit().unwrap();
        fsck(&v);
        let mut v = Volume::open(v.dev.clone(), NOW).unwrap();
        let (dir, file) = (v.need("/dir").unwrap(), v.need("/dir/f").unwrap());
        assert_eq!(v.xattr(&dir, NOTE, 100).unwrap().unwrap(), [5, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0x3d, 0, 0x47, 0x0e, 1, 0, 0, 0]);
        assert_eq!((v.xattr(&file, NOTE, 100).unwrap(), g16(&file.rec, 2) & REC_ATTRIBUTES), (None, 0));
        assert_eq!(read(&mut v, "/dir/f"), pattern(1, 9000));
    }
    #[test]
    fn attributes_and_owners_change_in_place_and_patches_touch_only_their_bytes() {
        let mut v = format(40 << 20);
        v.write_file("/f", &pattern(3, 10_000), PLAIN).unwrap();
        v.commit().unwrap();
        let before = v.dev.bytes();
        let e = v.need("/f").unwrap();
        v.patch(&e, 4090, b"0123456789").unwrap();
        v.commit().unwrap();
        fsck(&v);
        let after = v.dev.bytes();
        let changed: BTreeSet<usize> = (0..before.len()).filter(|i| before[*i] != after[*i]).map(|i| i / 4096).collect();
        assert_eq!(changed.len(), 4, "two data blocks and the two volume headers, not {changed:?}");
        let now = v.need("/f").unwrap();
        assert_eq!(now.rec, e.rec);
        let mut want = pattern(3, 10_000);
        want[4090..4100].copy_from_slice(b"0123456789");
        assert_eq!(read(&mut v, "/f"), want);
        assert_eq!(v.patch(&e, 9_995, b"0123456789"), Err(IoError::OutOfRange));
        v.set_attr("/f", Attr { mode: 0o4711, uid: 7, gid: 8 }).unwrap();
        v.commit().unwrap();
        fsck(&v);
        assert_eq!(v.need("/f").unwrap().attr, Attr { mode: 0o4711, uid: 7, gid: 8 });
    }

    /// A zlib stream of stored blocks.
    fn stored(data: &[u8]) -> Vec<u8> {
        let mut z = vec![0x78, 0x01];
        let n = data.len().div_ceil(65535);
        for (i, c) in data.chunks(65535).enumerate() {
            z.push((i + 1 == n) as u8);
            z.extend((c.len() as u16).to_le_bytes());
            z.extend((!(c.len() as u16)).to_le_bytes());
            z.extend(c);
        }
        z.extend(inflate::adler32(data).to_be_bytes());
        z
    }
    fn compress(v: &mut Volume<Mem>, path: &str, kind: u32, len: usize, inline: &[u8], resource: &[u8]) {
        let mut e = v.need(path).unwrap();
        let mut a = b"fpmc".to_vec();
        a.extend(kind.to_le_bytes());
        a.extend((len as u64).to_le_bytes());
        a.extend(inline);
        let mut rec = vec![0; 16];
        p32(&mut rec, 0, 0x10);
        p32(&mut rec, 12, a.len() as u32);
        rec.extend(a);
        v.attributes.as_mut().unwrap().put(&*v.dev, v.block, &attribute_key(e.id, DECMPFS, 0), &rec).unwrap();
        // The test file was written with the resource data as its data fork; move it over.
        assert_eq!(e.fork_len, resource.len() as u64);
        e.rec.copy_within(88..168, 168);
        e.rec[88..168].fill(0);
        e.rec[41] |= UF_COMPRESSED;
        p16(&mut e.rec, 2, REC_THREAD | REC_ATTRIBUTES);
        v.catalog.put(&*v.dev, v.block, &e.key, &e.rec).unwrap();
    }
    #[test]
    fn compressed_files_are_decoded_and_can_be_replaced() {
        let mut v = format(40 << 20);
        let text = pattern(5, 150_000);
        for (path, raw) in [("/zlib", false), ("/raw", true)] {
            let data = &text[..900];
            v.write_file(path, b"", PLAIN).unwrap();
            let inline = if raw { [&[0xff], data].concat() } else { stored(data) };
            compress(&mut v, path, 3, 900, &inline, b"");
        }
        let chunks: Vec<Vec<u8>> = text.chunks(COMPRESSED_CHUNK).enumerate().map(|(i, c)| if i == 1 { [&[0xff], c].concat() } else { stored(c) }).collect();
        let mut res = vec![0; 256];
        let body: usize = chunks.iter().map(Vec::len).sum::<usize>() + 4 + 8 * chunks.len();
        for (at, n) in [(0, 256), (4, 260 + body), (8, body), (12, 50)] { p32(&mut res, at, n as u32) }
        res.extend((body as u32).to_be_bytes());
        res.extend((chunks.len() as u32).to_le_bytes());
        let mut at = 4 + 8 * chunks.len();
        for c in &chunks { res.extend((at as u32).to_le_bytes()); res.extend((c.len() as u32).to_le_bytes()); at += c.len() }
        res.extend(chunks.concat());
        res.resize(260 + body + 50, 0);
        v.write_file("/fork", &res, PLAIN).unwrap();
        compress(&mut v, "/fork", 4, text.len(), b"", &res);
        v.commit().unwrap();

        let mut v = Volume::open(v.dev.clone(), NOW).unwrap();
        assert_eq!(read(&mut v, "/zlib"), text[..900]);
        assert_eq!(read(&mut v, "/raw"), text[..900]);
        assert_eq!(read(&mut v, "/fork"), text);
        let e = v.need("/fork").unwrap();
        assert_eq!(v.len(&e).unwrap(), 150_000);
        assert!(v.read(&e, 149_999).is_err() && v.patch(&e, 0, b"x").is_err());

        let free = v.free_bytes();
        for p in ["/fork", "/zlib", "/raw"] { v.write_file(p, b"plain", PLAIN).unwrap() }
        v.commit().unwrap();
        fsck(&v);
        assert!(v.free_bytes() > free);
        assert_eq!(read(&mut v, "/fork"), b"plain");
        assert!(!v.need("/fork").unwrap().compressed);
        assert_eq!(v.attributes.as_ref().unwrap().records, 0);
    }

    #[test]
    #[should_panic(expected = "Invalid")]
    fn the_checker_notices_damage() {
        if std::env::var_os("N42_FSCK").is_none() { panic!("Invalid: not checked") }
        let mut v = format(40 << 20);
        v.free -= 1;
        v.commit().unwrap();
        fsck(&v);
    }

    #[test]
    fn an_interrupted_commit_is_old_or_new_or_refused() {
        let mut v = format(40 << 20);
        v.write_file("/f", b"old", PLAIN).unwrap();
        v.commit().unwrap();
        let base = v.dev.bytes();
        let mut refused = 0;
        for cut in 0.. {
            let dev = Mem::new(base.clone());
            dev.fail_at.store(cut, Relaxed);
            let mut v = Volume::open(dev.clone(), NOW).unwrap();
            v.write_file("/f", b"new!", PLAIN).unwrap();
            let done = v.commit().is_ok();
            match Volume::open(dev, NOW) {
                Ok(mut v) => { let now = read(&mut v, "/f"); assert!(if done { now == b"new!" } else { now == b"old" }) }
                Err(e) => { assert!(!done && matches!(e, IoError::Corrupt(_))); refused += 1 }
            }
            if done { break }
        }
        assert!(refused > 3);
    }

    #[test]
    fn a_commit_resumes_after_pending() {
        let mut dev = Mem::new(vec![0; 40 << 20]);
        Arc::get_mut(&mut dev).unwrap().stutter = true;
        let mut v = Volume::format(dev, NOW, &Format { name: "Data", uuid: [0; 8], journal: false, protected: true, root: DIR }).unwrap();
        v.write_file("/f", &pattern(1, 9000), PLAIN).unwrap();
        while let Err(e) = v.commit() { assert_eq!(e, IoError::Pending) }
        fsck(&v);
        assert_eq!(read(&mut v, "/f"), pattern(1, 9000));
    }

    /// Puts `new`'s changes to `old` into the journal of a copy of `old`, one transaction per part, as
    /// the kernel does. The header names only the first `named` transactions.
    fn journaled(old: &[u8], new: &[u8], parts: u32, named: u32, start: usize) -> Vec<u8> {
        const LIST: usize = 4096;
        let mut b = old.to_vec();
        let info = g32(old, 1024 + 12) as usize * 4096;
        p32(&mut b, info, 1);
        let (base, size) = (g64(old, info + 36) as usize, g64(old, info + 44) as usize);
        let ring = |at: usize| base + if at >= size { at - size + SECTOR } else { at };
        let changed: Vec<usize> = (0..old.len() / SECTOR).filter(|n| old[n * SECTOR..][..SECTOR] != new[n * SECTOR..][..SECTOR]).collect();
        let (mut at, mut end) = (start, start);
        for (i, part) in changed.chunks(changed.len().div_ceil(parts as usize)).enumerate() {
            let mut list = vec![0; LIST];
            let used = LIST + part.len() * SECTOR;
            let le = |list: &mut [u8], at: usize, v: u32| list[at..at + 4].copy_from_slice(&v.to_le_bytes());
            le(&mut list, 0, (part.len() as u32 + 1) << 16 | 255);
            le(&mut list, 4, used as u32);
            le(&mut list, 12, 3);
            le(&mut list, 28, 100 + i as u32);
            let mut body: Vec<u8> = Vec::new();
            for (k, n) in part.iter().enumerate() {
                let data = &new[n * SECTOR..][..SECTOR];
                for (o, v) in [(16, *n as u32), (24, 512), (28, journal_sum(data))] { le(&mut list, 16 * (k + 1) + o, v) }
                body.extend(data);
            }
            let sum = journal_sum(&list[..32]);
            le(&mut list, 8, sum);
            list.extend(body);
            for (k, s) in list.chunks(SECTOR).enumerate() { let to = ring(at + k * SECTOR); b[to..to + SECTOR].copy_from_slice(s) }
            at = ring(at + used) - base;
            if i as u32 + 1 == named { end = at }
        }
        let mut head = vec![0; SECTOR];
        head[..8].copy_from_slice(b"xLNJ\x78\x56\x34\x12");
        for (o, v) in [(8, start), (16, end), (24, size)] { head[o..o + 8].copy_from_slice(&(v as u64).to_le_bytes()) }
        for (o, v) in [(32, LIST as u32), (40, 512), (44, 99 + named)] { head[o..o + 4].copy_from_slice(&v.to_le_bytes()) }
        let sum = journal_sum(&head[..44]);
        head[36..40].copy_from_slice(&sum.to_le_bytes());
        b[base..base + SECTOR].copy_from_slice(&head);
        b
    }
    #[test]
    fn the_journal_is_replayed_before_the_first_write() {
        let mut v = format(40 << 20);
        v.write_file("/a", b"old", PLAIN).unwrap();
        v.commit().unwrap();
        let old = v.dev.bytes();
        v.mkdir("/d", DIR).unwrap();
        for i in 0..30 { v.write_file(&format!("/d/{i}"), &pattern(i, 700), PLAIN).unwrap() }
        v.write_file("/a", b"new", PLAIN).unwrap();
        v.commit().unwrap();
        let new = v.dev.bytes();
        // Also with the ring wrapping around, and with the header lagging behind.
        for (named, start) in [(3, 512), (3, (8 << 20) - 20 * 512), (1, 512), (0, 512)] {
            let dev = Mem::new(journaled(&old, &new, 3, named, start));
            let before = dev.bytes();
            let r = Arc::new(Recovered::open(dev.clone()).unwrap());
            assert_eq!(r.problem, None);
            let mut v = Volume::open(r, NOW).unwrap();
            assert!(v.is_clean().unwrap());
            let e = v.need("/a").unwrap();
            assert_eq!(v.read(&e, 10).unwrap(), b"new");
            v.write_file("/d/more", b"more", PLAIN).unwrap();
            assert!(dev.bytes() == before, "nothing is written before the commit");
            // Cut short at any point, the journal or the finished volume is still there.
            v.commit().unwrap();
            let done = dev.bytes();
            fsck_bytes(&done);
            let again = Recovered::open(dev).unwrap();
            assert!(again.problem.is_none() && again.state().is_none(), "the journal is empty now");
            let mut v = Volume::open(Mem::new(done), NOW).unwrap();
            assert!(v.is_clean().unwrap());
            for i in 0..30 { assert_eq!(read(&mut v, &format!("/d/{i}")), pattern(i, 700)) }
            assert_eq!(read(&mut v, "/d/more"), b"more");
        }
    }
    #[test]
    fn an_interrupted_replay_can_be_repeated() {
        let mut v = format(40 << 20);
        v.commit().unwrap();
        let old = v.dev.bytes();
        for i in 0..8 { v.write_file(&format!("/{i}"), &pattern(i, 100), PLAIN).unwrap() }
        v.commit().unwrap();
        let dirty = journaled(&old, &v.dev.bytes(), 2, 2, 512);
        let sectors = Recovered::open(Mem::new(dirty.clone())).unwrap().state().as_ref().unwrap().0.len() as u32;
        for cut in 0..sectors {
            let dev = Mem::new(dirty.clone());
            dev.fail_at.store(cut, Relaxed);
            assert!(Recovered::open(dev.clone()).unwrap().write_at(1 << 20, b"x").is_err());
            let mut v = Volume::open(Arc::new(Recovered::open(dev).unwrap()), NOW).unwrap();
            let e = v.need("/7").unwrap();
            assert_eq!(v.read(&e, 100).unwrap(), pattern(7, 100));
        }
    }
    #[test]
    fn a_damaged_journal_is_left_alone() {
        let mut v = format(40 << 20);
        v.commit().unwrap();
        let old = v.dev.bytes();
        v.write_file("/f", b"f", PLAIN).unwrap();
        v.commit().unwrap();
        let good = journaled(&old, &v.dev.bytes(), 2, 2, 512);
        let base = g64(&good, g32(&good, 1024 + 12) as usize * 4096 + 36) as usize;
        for at in [0, 9, 17, 33, 512, 514, 516, 520, 524, 512 + 40, 512 + 44, 512 + 4096 + 3] {
            let mut b = good.clone();
            b[base + at] ^= 0x40;
            let dev = Mem::new(b.clone());
            let r = Recovered::open(dev.clone()).unwrap();
            assert!(r.problem.is_some(), "byte {at}");
            assert!(r.write_at(0, b"x").is_err() && dev.bytes() == b);
        }
        // A torn transaction after the end is not part of the volume's state.
        let mut torn = journaled(&old, &v.dev.bytes(), 2, 1, 512);
        let end = l64(&torn, base + 16) as usize;
        torn[base + end + 4096 + 5] ^= 1;
        let r = Recovered::open(Mem::new(torn)).unwrap();
        assert!(r.problem.is_none());
        let state = r.state();
        assert_eq!(l64(&state.as_ref().unwrap().0[&(base as u64 / 512)], 16), end as u64);
    }

    #[test]
    fn damaged_volumes_are_errors_not_panics() {
        let mut v = format(24 << 20);
        v.mkdir("/d", DIR).unwrap();
        for i in 0..60 { v.write_file(&format!("/d/{i}"), &pattern(i, 5000), PLAIN).unwrap() }
        v.commit().unwrap();
        let good = v.dev.bytes();
        let interesting: Vec<usize> = (0..good.len()).filter(|i| good[*i] != 0 && (*i < 4096 || v.catalog.fork.extents[0].0 as usize * 4096 <= *i)).collect();
        let mut seed = 1u32;
        for _ in 0..120 {
            let mut b = good.clone();
            for _ in 0..3 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                b[interesting[seed as usize / 7 % interesting.len()]] = (seed >> 24) as u8;
            }
            let Ok(mut v) = Volume::open(Mem::new(b), NOW) else { continue };
            let _ = v.scan(|_| true);
            for i in 0..60 { if let Ok(Some(e)) = v.stat(&format!("/d/{i}")) { let _ = v.read(&e, 1 << 20); let _ = v.path_of(&e); } }
            let _ = v.write_file("/d/new", &[1; 9000], PLAIN);
            let _ = v.write_file("/d/7", &[1; 9000], PLAIN);
            let _ = v.commit();
        }
        for len in [0, 1024, 1535, 5000, 1 << 20] { assert!(Volume::open(Mem::new(good[..len].to_vec()), NOW).is_err()) }
    }
}
