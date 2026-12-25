//! Makes a bootable disk from the user's image by editing the overlay on top of it.
//!
//! `prepare` only reads; it returns the edited volumes and a list of every change, and `commit` writes
//! them. The one Apple file it edits is the shared cache, where one header field lets dyld prefer our
//! libraries. Files this module signs, and the edited cache, are made known to the kernel by a
//! `TrustPlan`, which is applied to the copy of the kernel in memory before each boot.
use super::hfs::{Attr, Entry, Format, Kind, Recovered, Volume};
use super::{IoError, ReadAt, WriteAt};
use crate::firmware::{be32, cstr, le32};
use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

type Result<T, E = IoError> = std::result::Result<T, E>;
/// The first 20 bytes of a code directory's own hash, which is how the kernel names signed code.
pub type CdHash = [u8; 20];

const FSTAB: &str = "/private/etc/fstab";
const CACHE: &str = "/System/Library/Caches/com.apple.dyld/dyld_shared_cache_armv7s";
/// Relative to the data volume, which is mounted at /private/var.
const DISABLED_PLIST: &str = "/db/com.apple.xpc.launchd/disabled.plist";
const DATA_SEED: &str = "/private/var";
const ROOT_FILE: Attr = Attr { mode: 0o644, uid: 0, gid: 0 };
const ROOT_DIR: Attr = Attr { mode: 0o755, uid: 0, gid: 0 };
const MAX_FILE: usize = 256 << 20;
const MAX_SIGNATURE: u64 = 64 << 20;
const PAGE: usize = 4096;

/// launchd jobs that wait for hardware this machine does not have.
pub const DISABLED: [&str; 3] = [
    // Needs the baseband. Without one it crashes in a loop while SpringBoard waits for its answers.
    "com.apple.CommCenter",
    // Mounts external USB media. The only USB disk is the one the system runs from, and offering it
    // here puts a "cannot read the storage media" alert on the screen.
    "com.apple.mobile.storage_mounter",
    // Finds no Bluetooth in the device tree and exits, and is started again every few seconds.
    "com.apple.BTServer",
];

fn bad(what: &'static str) -> IoError { IoError::Corrupt(what) }
fn refuse(what: impl Into<String>) -> IoError { IoError::Host(what.into()) }
fn cut(b: &[u8], at: usize, len: usize) -> Result<&[u8]> { at.checked_add(len).and_then(|end| b.get(at..end)).ok_or(bad("truncated file")) }
fn le(b: &[u8], at: usize) -> Result<u32> { le32(b, at).map_err(|e| bad(e.0)) }
fn be(b: &[u8], at: usize) -> Result<u32> { be32(b, at).map_err(|e| bad(e.0)) }
fn hex(h: &[u8]) -> String { h.iter().map(|b| format!("{b:02x}")).collect() }

/// Waits out `IoError::Pending`, for a thread that is allowed to block.
pub struct Blocking<D: ?Sized> { pub wait: fn(), pub disk: Arc<D> }
impl<D: ?Sized> Blocking<D> {
    fn run(&self, mut f: impl FnMut() -> Result<()>) -> Result<()> {
        loop { match f() { Err(IoError::Pending) => (self.wait)(), done => return done } }
    }
}
impl<D: ReadAt + ?Sized> ReadAt for Blocking<D> {
    fn len(&self) -> u64 { self.disk.len() }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<()> { self.run(|| self.disk.read_at(offset, out)) }
}
impl<D: WriteAt + ?Sized> WriteAt for Blocking<D> {
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<()> { self.run(|| self.disk.write_at(offset, data)) }
    fn flush(&self) -> Result<()> { self.run(|| self.disk.flush()) }
}

// ---- hashes ----

/// Feeds `data` with the padding both SHA-1 and SHA-256 use.
fn blocks(data: &[u8], mut f: impl FnMut(&[u8; 64])) {
    let (whole, rest) = data.as_chunks::<64>();
    whole.iter().for_each(&mut f);
    let mut tail = [0; 128];
    tail[..rest.len()].copy_from_slice(rest);
    tail[rest.len()] = 0x80;
    let end = if rest.len() < 56 { 64 } else { 128 };
    tail[end - 8..end].copy_from_slice(&(data.len() as u64 * 8).to_be_bytes());
    tail[..end].as_chunks::<64>().0.iter().for_each(f);
}
fn words<const N: usize>(b: &[u8; 64]) -> [u32; N] {
    let mut w = [0; N];
    for (w, c) in w.iter_mut().zip(b.as_chunks::<4>().0) { *w = u32::from_be_bytes(*c) }
    w
}
pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476, 0xc3d2_e1f0];
    blocks(data, |b| {
        let mut w: [u32; 80] = words(b);
        for i in 16..80 { w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1) }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, w) in w.iter().enumerate() {
            let (f, k) = match i / 20 {
                0 => (b & c | !b & d, 0x5a82_7999),
                1 => (b ^ c ^ d, 0x6ed9_eba1),
                2 => (b & c | b & d | c & d, 0x8f1b_bcdc),
                _ => (b ^ c ^ d, 0xca62_c1d6u32),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*w);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, t);
        }
        for (h, v) in h.iter_mut().zip([a, b, c, d, e]) { *h = h.wrapping_add(v) }
    });
    let mut out = [0; 20];
    for (o, h) in out.as_chunks_mut::<4>().0.iter_mut().zip(h) { *o = h.to_be_bytes() }
    out
}
/// The first 32 bits of the fractional part of the `root`-th root of the first primes.
const fn prime_roots<const N: usize>(root: u32) -> [u32; N] {
    let (mut out, mut n, mut p) = ([0; N], 0, 2u128);
    while n < N {
        let (mut d, mut prime) = (2, true);
        while d * d <= p { if p % d == 0 { prime = false } d += 1 }
        if prime {
            // Largest x with x^root <= p * 2^(32 * root); its low 32 bits are the fraction.
            let (mut x, mut bit) = (0u128, 1u128 << 36);
            while bit != 0 {
                let y = x | bit;
                let fits = if root == 2 { y * y <= p << 64 } else { y * y <= (p << 96) / y };
                if fits { x = y }
                bit >>= 1;
            }
            out[n] = x as u32;
            n += 1;
        }
        p += 1;
    }
    out
}
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = prime_roots(3);
    const START: [u32; 8] = prime_roots(2);
    let mut h = START;
    blocks(data, |b| {
        let mut w: [u32; 64] = words(b);
        for i in 16..64 {
            let (x, y) = (w[i - 15], w[i - 2]);
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ x >> 3;
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ y >> 10;
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let [a, b, c, d, e, f, g, last] = v;
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let t1 = last.wrapping_add(s1).wrapping_add(e & f ^ !e & g).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t2 = s0.wrapping_add(a & b ^ a & c ^ b & c);
            v = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
        }
        for (h, v) in h.iter_mut().zip(v) { *h = h.wrapping_add(v) }
    });
    let mut out = [0; 32];
    for (o, h) in out.as_chunks_mut::<4>().0.iter_mut().zip(h) { *o = h.to_be_bytes() }
    out
}

// ---- code signatures ----

const SUPERBLOB: u32 = 0xfade_0cc0;
const DIRECTORY: u32 = 0xfade_0c02;
const REQUIREMENTS: u32 = 0xfade_0c01;
const ENTITLEMENTS: u32 = 0xfade_7171;
const CMS: u32 = 0xfade_0b01;

/// Position of the directory the kernel identifies the code by: it ranks SHA-1 above every other hash
/// (0x802aa5c0 in this build), so newer directories next to it do not count.
fn kernel_choice(all: &[Directory]) -> usize { all.iter().position(|d| d.blob[37] == 1).unwrap_or(0) }

struct Identity { hash: CdHash, name: String }

/// A code directory inside a signature.
struct Directory<'a> { slot: u32, at: usize, blob: &'a [u8] }
impl<'a> Directory<'a> {
    /// Every code directory of a signature: slot 0, and the alternates from 0x1000 on.
    fn all(signature: &'a [u8]) -> Result<Vec<Directory<'a>>> {
        if be(signature, 0)? != SUPERBLOB { return Err(bad("code signature")) }
        let mut out = Vec::new();
        for i in 0..(be(signature, 8)? as usize).min(64) {
            let (slot, at) = (be(signature, 12 + 8 * i)?, be(signature, 16 + 8 * i)? as usize);
            if slot != 0 && !(0x1000..0x1005).contains(&slot) { continue }
            let blob = cut(signature, at, be(signature, at.saturating_add(4))? as usize)?;
            if be(blob, 0)? != DIRECTORY || blob.len() < 44 { return Err(bad("code directory")) }
            out.push(Directory { slot, at, blob });
        }
        if out.is_empty() { return Err(bad("signature without a code directory")) }
        Ok(out)
    }
    /// Hashes `data` the way this directory hashes its pages.
    fn digest(&self, data: &[u8]) -> Result<Vec<u8>> {
        let full = match self.blob[37] { 1 => sha1(data).to_vec(), 2 | 3 => sha256(data).to_vec(), _ => return Err(bad("unsupported code directory hash")) };
        full.get(..self.blob[36] as usize).map(<[u8]>::to_vec).ok_or(bad("code directory hash size"))
    }
    /// What the kernel and we know the code by.
    fn identity(&self) -> Result<Identity> {
        let hash = match self.blob[37] { 1 => sha1(self.blob), 2 | 3 => *sha256(self.blob).first_chunk().unwrap(), _ => return Err(bad("unsupported code directory hash")) };
        let name = self.blob.get(be(self.blob, 20)? as usize..).unwrap_or(&[]);
        Ok(Identity { hash, name: cstr(name) })
    }
    /// Offset in the directory of the hash of code page 0, and the bytes that page covers.
    fn first_page(&self) -> Result<(usize, usize)> {
        let (slot, pages, limit) = (be(self.blob, 16)? as usize, be(self.blob, 28)?, be(self.blob, 32)? as usize);
        let shift = self.blob[39] as u32;
        if be(self.blob, 8)? >= 0x2_0100 && be(self.blob, 44)? != 0 {
            // The hashes cover only some page ranges, given as (count, first page) in the same order.
            let first = cut(self.blob, be(self.blob, 44)? as usize, 8)?;
            if be(first, 0)? == 0 || be(first, 4)? != 0 { return Err(bad("the code directory does not cover the first page")) }
        }
        if pages == 0 || !(12..=16).contains(&shift) || limit == 0 { return Err(bad("code directory pages")) }
        cut(self.blob, slot, self.blob[36] as usize)?;
        Ok((slot, limit.min(1 << shift)))
    }
}

/// Offsets of the Mach-O images in a file, given its first page; empty if it is not one.
fn slices(head: &[u8]) -> Result<Vec<u64>> {
    match head.get(..4) {
        Some([0xce | 0xcf, 0xfa, 0xed, 0xfe]) => Ok(vec![0]),
        // Java classes share this magic, but their next word is a version of at least 45.
        Some([0xca, 0xfe, 0xba, 0xbe]) if be(head, 4)? < 32 => (0..be(head, 4)? as usize).map(|i| Ok(be(head, 16 + 20 * i)? as u64)).collect(),
        _ => Ok(Vec::new()),
    }
}
/// File range of a Mach-O's embedded signature, relative to the image.
fn signature_range(load_commands: &[u8]) -> Result<Option<(u64, u64)>> {
    let mut at = if load_commands[0] == 0xcf { 32 } else { 28 };
    for _ in 0..le(load_commands, 16)? {
        let (cmd, size) = (le(load_commands, at)?, le(load_commands, at + 4)? as usize);
        if cmd == 0x1d { return Ok(Some((le(load_commands, at + 8)? as u64, le(load_commands, at + 12)? as u64))) }
        if size < 8 { return Err(bad("Mach-O load command")) }
        at += size;
    }
    Ok(None)
}
/// The identities of the signed code in a file. Other files have none.
fn code_identities(len: u64, mut read: impl FnMut(u64, usize) -> Result<Vec<u8>>) -> Result<Vec<Identity>> {
    let part = |at: u64, n: u64| n.min(len.saturating_sub(at)) as usize;
    let head = read(0, part(0, PAGE as u64))?;
    let mut ranges = Vec::new();
    if head.starts_with(b"dyld_v1 ") {
        let word = |at| Ok(le(&head, at)? as u64 | (le(&head, at + 4)? as u64) << 32);
        ranges.push((word(0x28)?, word(0x30)?));
    }
    for at in slices(&head)? {
        let start = read(at, part(at, 32))?;
        if start.len() < 28 || !matches!(start[..4], [0xce | 0xcf, 0xfa, 0xed, 0xfe]) { continue }
        let commands = read(at, part(at, 32 + (le(&start, 20)? as u64).min(1 << 20)))?;
        if let Some((off, size)) = signature_range(&commands)? { ranges.push((at + off, size)) }
    }
    let mut out = Vec::new();
    for (at, size) in ranges {
        if size > MAX_SIGNATURE || at.checked_add(size).is_none_or(|end| end > len) { return Err(bad("code signature range")) }
        for d in Directory::all(&read(at, size as usize)?)? { out.push(d.identity()?) }
    }
    Ok(out)
}

/// How to sign a library or tool of our own.
#[derive(Clone, Copy, Debug)]
pub struct Signing<'a> { pub identifier: &'a str, pub entitlements: Option<&'a str> }

fn blob(magic: u32, body: &[u8]) -> Vec<u8> { [&magic.to_be_bytes()[..], &(8 + body.len() as u32).to_be_bytes(), body].concat() }

/// Signs a 32-bit Mach-O, or every image of a universal file, ad hoc with a SHA-1 code directory, the
/// form this system's own files have. Returns the new file and its code directory hashes.
pub fn sign(file: &[u8], s: &Signing) -> Result<(Vec<u8>, Vec<CdHash>)> {
    if file.get(..4) != Some(&[0xca, 0xfe, 0xba, 0xbe]) { return sign_image(file, s).map(|(f, h)| (f, vec![h])) }
    let n = be(file, 4)? as usize;
    if n == 0 || n > 16 { return Err(bad("universal file")) }
    let (mut out, mut hashes) = (cut(file, 0, 8 + 20 * n)?.to_vec(), Vec::new());
    for i in 0..n {
        let at = 8 + 20 * i;
        let align = be(file, at + 16)?;
        if align > 15 { return Err(bad("universal file alignment")) }
        let (image, hash) = sign_image(cut(file, be(file, at + 8)? as usize, be(file, at + 12)? as usize)?, s)?;
        out.resize(out.len().next_multiple_of(1 << align), 0);
        let start = out.len() as u32;
        out[at + 8..at + 12].copy_from_slice(&start.to_be_bytes());
        out[at + 12..at + 16].copy_from_slice(&(image.len() as u32).to_be_bytes());
        out.extend(image);
        hashes.push(hash);
    }
    Ok((out, hashes))
}
fn sign_image(image: &[u8], s: &Signing) -> Result<(Vec<u8>, CdHash)> {
    if le(image, 0)? != 0xfeed_face { return Err(refuse("only 32-bit Mach-O files can be signed")) }
    if s.identifier.is_empty() || s.identifier.contains('\0') { return Err(refuse("unusable signing identifier")) }
    let (count, commands) = (le(image, 16)?, le(image, 20)? as usize);
    cut(image, 28, commands)?;
    let (mut at, mut link_edit, mut old, mut first_section) = (28, None, None, image.len());
    for _ in 0..count {
        let (cmd, size) = (le(image, at)?, le(image, at + 4)? as usize);
        if size < 8 || at + size > 28 + commands { return Err(bad("Mach-O load command")) }
        if cmd == 0x1d { old = Some(at) }
        if cmd == 1 {
            if cut(image, at + 8, 16)?.starts_with(b"__LINKEDIT\0") { link_edit = Some(at) }
            for i in 0..le(image, at + 48)? as usize {
                let section = cut(image, at + 56 + 68 * i, 68)?;
                // Zero-filled sections have no place in the file.
                if le(section, 56)? & 0xff != 1 && le(section, 40)? != 0 { first_section = first_section.min(le(section, 40)? as usize) }
            }
        }
        at += size;
    }
    let link_edit = link_edit.ok_or(refuse("the Mach-O has no __LINKEDIT segment"))?;
    let end = match old { Some(at) => le(image, at + 8)? as usize, None => image.len() };
    let mut out = cut(image, 0, end)?.to_vec();
    out.resize(end.next_multiple_of(16), 0);
    let code_end = out.len();
    let command = match old {
        Some(at) => at,
        None => {
            let at = 28 + commands;
            if at + 16 > first_section || cut(image, at, 16)?.iter().any(|b| *b != 0) { return Err(refuse("the Mach-O header has no room for a signature command")) }
            out[16..20].copy_from_slice(&(count + 1).to_le_bytes());
            out[20..24].copy_from_slice(&(commands as u32 + 16).to_le_bytes());
            at
        }
    };

    let requirements = blob(REQUIREMENTS, &[0; 4]);
    let entitlements = s.entitlements.map(|e| blob(ENTITLEMENTS, e.as_bytes()));
    // Special slots count down from the code: 5 is the entitlements, 2 the requirements.
    let specials = if entitlements.is_some() { 5 } else { 2 };
    let pages = code_end.div_ceil(PAGE);
    let hash_at = 48 + s.identifier.len() + 1 + 20 * specials;
    let directory_len = hash_at + 20 * pages;
    let parts = 3 + entitlements.is_some() as usize;
    let size = (12 + 8 * parts + directory_len + requirements.len() + entitlements.as_ref().map_or(0, Vec::len) + 8).next_multiple_of(16);

    let put = |out: &mut [u8], at: usize, v: usize| -> Result<()> {
        let v = u32::try_from(v).map_err(|_| refuse("the Mach-O is too large"))?;
        out[at..at + 4].copy_from_slice(&v.to_le_bytes());
        Ok(())
    };
    for (i, v) in [0x1d, 16, code_end, size].into_iter().enumerate() { put(&mut out, command + 4 * i, v)? }
    let start = le(image, link_edit + 32)? as usize;
    let length = (code_end + size).checked_sub(start).ok_or(bad("__LINKEDIT is not at the end of the Mach-O"))?;
    put(&mut out, link_edit + 28, length.next_multiple_of(PAGE))?;
    put(&mut out, link_edit + 36, length)?;

    let mut d = Vec::with_capacity(directory_len);
    for v in [DIRECTORY, directory_len as u32, 0x2_0100, 2, hash_at as u32, 48, specials as u32, pages as u32, code_end as u32, 0x1401_000c, 0, 0] { d.extend(v.to_be_bytes()) }
    d.extend(s.identifier.as_bytes());
    d.push(0);
    if let Some(e) = &entitlements { d.extend(sha1(e)); d.extend([0; 40]) }
    d.extend(sha1(&requirements));
    d.extend([0; 20]);
    for page in out.chunks(PAGE) { d.extend(sha1(page)) }

    let mut blobs = vec![(0, d), (2, requirements)];
    blobs.extend(entitlements.map(|e| (5, e)));
    blobs.push((0x1_0000, blob(CMS, &[])));
    let hash = sha1(&blobs[0].1);
    let total = 12 + 8 * parts + blobs.iter().map(|b| b.1.len()).sum::<usize>();
    for v in [SUPERBLOB, total as u32, parts as u32] { out.extend(v.to_be_bytes()) }
    let mut at = 12 + 8 * parts;
    for (slot, b) in &blobs { out.extend((*slot as u32).to_be_bytes()); out.extend((at as u32).to_be_bytes()); at += b.len() }
    for (_, b) in blobs { out.extend(b) }
    out.resize(code_end + size, 0);
    Ok((out, hash))
}

// ---- the kernel's static trust cache ----

/// Where the table is in the kernel. It starts with 256 (count, start) pairs of 16-bit numbers, one per
/// first byte of the hash; the remaining 19 bytes of each hash follow, sorted.
struct TrustCache { at: usize, entries: usize }
impl TrustCache {
    const INDEX: usize = 1024;
    const REST: usize = 19;
    /// Finds the table by its shape: the only place where the index adds up and every bucket is sorted.
    fn find(kernel: &[u8]) -> Result<TrustCache> {
        let half = |at: usize| u16::from_le_bytes([kernel[at], kernel[at + 1]]) as usize;
        let mut found = None;
        for at in (0..kernel.len().saturating_sub(Self::INDEX)).step_by(2) {
            let entries = half(at + 1020) + half(at + 1022);
            if half(at + 2) != 0 || half(at + 6) != half(at) || entries < 256 { continue }
            let mut next = 0;
            let adds_up = (0..256).all(|b| { let ok = half(at + 4 * b + 2) == next; next += half(at + 4 * b); ok });
            let Some(table) = kernel.get(at + Self::INDEX..at + Self::INDEX + entries * Self::REST).filter(|_| adds_up) else { continue };
            let sorted = (0..256).all(|b| {
                let (n, start) = (half(at + 4 * b), half(at + 4 * b + 2));
                table[start * Self::REST..(start + n) * Self::REST].chunks_exact(Self::REST).is_sorted_by(|a, b| a < b)
            });
            if !sorted { continue }
            if found.is_some() { return Err(bad("more than one table in the kernel looks like the trust cache")) }
            found = Some(TrustCache { at, entries });
        }
        found.ok_or(bad("the kernel has no static trust cache that this code recognises"))
    }
    /// All hashes, in table order.
    fn hashes(&self, kernel: &[u8]) -> Vec<CdHash> {
        let table = &kernel[self.at + Self::INDEX..];
        let mut out = Vec::with_capacity(self.entries);
        for b in 0..256 {
            for _ in 0..u16::from_le_bytes([kernel[self.at + 4 * b], kernel[self.at + 4 * b + 1]]) {
                let mut h = [b as u8; 20];
                h[1..].copy_from_slice(&table[out.len() * Self::REST..][..Self::REST]);
                out.push(h);
            }
        }
        out
    }
    fn store(&self, kernel: &mut [u8], hashes: &BTreeSet<CdHash>) {
        let (mut index, mut table) = (Vec::with_capacity(Self::INDEX), Vec::with_capacity(self.entries * Self::REST));
        for b in 0..=255u8 {
            let start = table.len() / Self::REST;
            for h in hashes.iter().filter(|h| h[0] == b) { table.extend_from_slice(&h[1..]) }
            for v in [table.len() / Self::REST - start, start] { index.extend((v as u16).to_le_bytes()) }
        }
        kernel[self.at..][..Self::INDEX].copy_from_slice(&index);
        kernel[self.at + Self::INDEX..][..table.len()].copy_from_slice(&table);
    }
}

#[cfg(test)]
pub(super) fn clear_trust_cache(kernel: &mut [u8]) {
    let c = TrustCache::find(kernel).unwrap();
    kernel[c.at..][..TrustCache::INDEX + c.entries * TrustCache::REST].fill(0);
}

/// Which hashes to add to the kernel's trust cache, and which unused ones make room for them. The table
/// has no free space, so there are as many of one as of the other.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrustPlan { pub add: Vec<CdHash>, pub retire: Vec<CdHash> }
impl TrustPlan {
    const MAGIC: &[u8; 8] = b"n42trust";
    /// Edits a decompressed kernel image in memory. Doing it twice changes nothing more.
    pub fn apply(&self, kernel: &mut [u8]) -> Result<()> {
        let cache = TrustCache::find(kernel)?;
        let mut hashes: BTreeSet<CdHash> = cache.hashes(kernel).into_iter().collect();
        if self.add.iter().all(|h| hashes.contains(h)) && !self.retire.iter().any(|h| hashes.contains(h)) { return Ok(()) }
        for h in &self.retire { if !hashes.remove(h) { return Err(refuse("the trust plan was made for another kernel")) } }
        hashes.extend(&self.add);
        if hashes.len() != cache.entries { return Err(refuse("the trust plan was made for another kernel")) }
        cache.store(kernel, &hashes);
        Ok(())
    }
    /// A form the host can keep next to the overlay.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Self::MAGIC.to_vec();
        out.extend((self.add.len() as u32).to_le_bytes());
        out.extend(self.add.iter().chain(&self.retire).flatten());
        out
    }
    pub fn from_bytes(b: &[u8]) -> Result<TrustPlan> {
        let (hashes, rest) = b.get(12..).unwrap_or(&[]).as_chunks::<20>();
        if !b.starts_with(Self::MAGIC) || !rest.is_empty() || le(b, 8)? as usize * 2 != hashes.len() { return Err(bad("trust plan")) }
        let (add, retire) = hashes.split_at(hashes.len() / 2);
        Ok(TrustPlan { add: add.to_vec(), retire: retire.to_vec() })
    }
}

// ---- text files ----

/// Points the root and data entries at partitions 1 and 2 of `disk`. The root is mounted `rw` if it is to
/// be `writable` and goes back to `ro` if not; all other options stay.
fn retarget_fstab(text: &str, disk: u32, writable: bool) -> Result<String> {
    let (mut out, mut seen) = (String::new(), [0; 2]);
    for line in text.split_inclusive('\n') {
        let mut fields = line.split_whitespace();
        let (device, place) = (fields.next().unwrap_or(""), fields.next());
        let part = match place { Some("/") => 0, Some("/private/var") => 1, _ => 2 };
        if part == 2 || device.starts_with('#') { out += line; continue }
        seen[part] += 1;
        let mut line = line.replacen(device, &format!("/dev/disk{disk}s{}", part + 1), 1);
        if part == 0 {
            let mut at = 0;
            for field in 0..4 {
                while line.as_bytes().get(at).is_some_and(u8::is_ascii_whitespace) { at += 1 }
                if field == 3 {
                    let end = at + line.as_bytes()[at..].iter().position(|b| b.is_ascii_whitespace()).unwrap_or(line.len() - at);
                    let options = &line[at..end];
                    match (options, writable) {
                        ("ro", true) => line.replace_range(at..end, "rw"),
                        ("rw", false) => line.replace_range(at..end, "ro"),
                        ("rw", true) | (_, false) => {}
                        _ => return Err(refuse(format!("unknown root mount options {options:?}"))),
                    }
                    break;
                }
                at += line.as_bytes()[at..].iter().position(|b| b.is_ascii_whitespace()).ok_or(bad("fstab"))?;
            }
        }
        out += &line;
    }
    if seen != [1, 1] { return Err(refuse("fstab does not have exactly one entry each for / and /private/var")) }
    Ok(out)
}

/// Whether the system volume is set to be mounted for writing.
pub(super) fn root_is_writable<D: ReadAt>(system: Arc<D>, now: u32) -> Result<bool> {
    let mut v = Volume::open(Arc::new(Recovered::open(system)?), now)?;
    let Some(e) = v.stat(FSTAB)? else { return Ok(false) };
    let text = String::from_utf8(v.read(&e, 64 << 10)?).map_err(|_| refuse("fstab is not text"))?;
    Ok(text.lines().map(|l| l.split_whitespace().collect::<Vec<_>>()).any(|f| f.get(1) == Some(&"/") && f.get(3) == Some(&"rw")))
}

/// Adds jobs to launchd's list. `None` if they are all there already.
fn disable_jobs(old: Option<&str>, labels: &[&str]) -> Result<Option<String>> {
    if let Some(l) = labels.iter().find(|l| l.is_empty() || !l.bytes().all(|b| b.is_ascii_alphanumeric() || b".-_".contains(&b))) {
        return Err(refuse(format!("unusable launchd label {l:?}")));
    }
    const EMPTY: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \
        \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\">\n<dict>\n</dict>\n</plist>\n";
    let mut text = old.unwrap_or(EMPTY).replacen("<dict/>", "<dict>\n</dict>", 1);
    let mut changed = false;
    for l in labels {
        let key = format!("<key>{l}</key>");
        if let Some(at) = text.find(&key) {
            let at = at + key.len();
            let value = at + text[at..].len() - text[at..].trim_start().len();
            if text[value..].starts_with("<true/>") { continue }
            if !text[value..].starts_with("<false/>") { return Err(refuse("launchd's disabled list has an unknown form")) }
            text.replace_range(value..value + 8, "<true/>");
        } else {
            let end = text.rfind("</dict>").ok_or(refuse("launchd's disabled list has an unknown form"))?;
            text.insert_str(end, &format!("\t{key}\n\t<true/>\n"));
        }
        changed = true;
    }
    Ok(changed.then_some(text))
}

// ---- preparation ----

/// A file of our own to install on the system volume.
#[derive(Clone, Copy, Debug)]
pub struct GuestFile<'a> { pub path: &'a str, pub data: &'a [u8], pub attr: Attr, pub sign: Option<Signing<'a>> }
impl<'a> GuestFile<'a> {
    const PROGRAM: Attr = Attr { mode: 0o755, uid: 0, gid: 0 };
    /// The library built from guest/gles.
    pub fn opengles(data: &'a [u8]) -> Self {
        let sign = Some(Signing { identifier: "com.apple.opengles", entitlements: None });
        GuestFile { path: "/System/Library/Frameworks/OpenGLES.framework/OpenGLES", data, attr: Self::PROGRAM, sign }
    }
    /// The bridge's self-test, for development. It is only installed if the host asks for it; nothing in
    /// the system starts it.
    pub fn development_selftest(data: &'a [u8]) -> Self {
        let sign = Some(Signing { identifier: "n42-selftest", entitlements: None });
        GuestFile { path: "/usr/local/bin/n42-selftest", data, attr: Self::PROGRAM, sign }
    }
    /// The program built from guest/firstboot, which creates the system keybag and publishes what the
    /// missing NVRAM driver would have. launchd has a boot task for this path, between checking and mounting
    /// the volumes, and requires this identifier; the image itself has no such file.
    pub fn first_boot(data: &'a [u8]) -> Self {
        const ENTITLEMENTS: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \
            \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\">\n<dict>\n\
            \t<key>com.apple.keystore.device</key>\n\t<true/>\n</dict>\n</plist>\n";
        let sign = Some(Signing { identifier: "com.apple.HorizonSetup", entitlements: Some(ENTITLEMENTS) });
        GuestFile { path: "/usr/libexec/HorizonSetup", data, attr: Self::PROGRAM, sign }
    }
}

#[derive(Clone, Debug)]
pub struct Options<'a> {
    /// The number the guest gives the USB disk: 1 if the NAND driver publishes a disk first, else 0.
    pub disk: u32,
    pub files: &'a [GuestFile<'a>],
    /// launchd labels to disable, normally `DISABLED`.
    pub disabled: &'a [&'a str],
    /// Random identifier of a new data volume.
    pub uuid: [u8; 8],
    /// Unix time.
    pub now: u32,
    /// Give a new data volume per-file content protection, as on a restored device.
    pub protected: bool,
    /// Let the emulated phone count as activated, so that Setup can finish without a server. See
    /// `answer_activation`.
    pub activated: bool,
    /// The host's time zone, such as "Europe/Berlin", for a phone that still has the image's.
    pub timezone: Option<&'a str>,
    /// Uncompressed ustar archive of packages from Saurik's repository.
    pub cydia: Option<&'a [u8]>,
    /// Mount the system volume for writing. Only a patched kernel allows that; with any other launchd
    /// switches the phone off.
    pub writable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Place { System, Data, KernelMemory }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change { pub place: Place, pub path: String, pub what: String }
impl fmt::Display for Change {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let place = match self.place { Place::System => "system", Place::Data => "data", Place::KernelMemory => "kernel memory" };
        write!(f, "{place} {}: {}", self.path, self.what)
    }
}

/// The edited volumes, still only in memory, and what is different about them.
pub struct Prepared<S: ?Sized, D: ?Sized> {
    system: Volume<Recovered<S>>,
    /// `None` if the volume has to stay as it is.
    data: Option<Volume<Recovered<D>>>,
    pub changes: Vec<Change>,
    /// Things left as they are that may need attention.
    pub notes: Vec<String>,
    /// To be applied to the kernel in memory at every boot, also when nothing on disk changed.
    pub trust: TrustPlan,
}
impl<S: WriteAt + ?Sized, D: WriteAt + ?Sized> Prepared<S, D> {
    /// Writes the changes. After `Pending`, call it again. If it is interrupted for good, the volume
    /// being written is refused from then on and the overlay has to be started afresh.
    pub fn commit(&mut self) -> Result<()> { self.system.commit()?; self.data.as_mut().map_or(Ok(()), Volume::commit) }
}

/// Works out everything that has to change. Reads only.
///
/// `system` and `data` are the two partitions, `kernel` is the decompressed kernel as shipped, and
/// `ramdisks` are the restore ramdisks' volumes, whose programs must stay trusted too. Disks that can
/// return `IoError::Pending` need a `Blocking` around them.
pub fn prepare<S: ReadAt + ?Sized, D: ReadAt + ?Sized>(
    system: Arc<S>, data: Arc<D>, kernel: &[u8], ramdisks: &[Arc<dyn ReadAt>], o: &Options,
) -> Result<Prepared<S, D>> {
    let cache = TrustCache::find(kernel)?;
    let table = cache.hashes(kernel);
    let trusted: BTreeSet<CdHash> = table.iter().copied().collect();
    let system = Arc::new(Recovered::open(system)?);
    if let Some(e) = &system.problem { return Err(refuse(format!("the system volume cannot be updated: its journal cannot be replayed ({e:?})"))) }
    let mut system = Volume::open(system, o.now)?;
    if !system.is_clean()? { return Err(refuse("the system volume cannot be updated because it was not shut down cleanly")) }
    let (mut changes, mut notes, mut add) = (Vec::new(), Vec::new(), Vec::new());

    // Collected before anything is edited: every hash a program of Apple's needs.
    let mut in_use = signed_code(&mut system)?;
    let known = in_use.iter().filter(|h| trusted.contains(*h)).count();
    // On a prepared disk our own files are unknown to the kernel as shipped.
    if known * 2 < in_use.len() || known == 0 { return Err(bad("the kernel's trust cache does not match the system volume")) }
    for r in ramdisks { in_use.extend(signed_code(&mut Volume::open(r.clone(), o.now)?)?) }

    if system.grow()? { changes.push(Change { place: Place::System, path: "/".into(), what: format!("the volume fills its partition now, {} MB are free", system.free_bytes() >> 20) }) }

    let entry = system.stat(FSTAB)?.ok_or_else(|| refuse(format!("{FSTAB} is missing")))?;
    let old = String::from_utf8(system.read(&entry, 1 << 16)?).map_err(|_| bad("fstab is not text"))?;
    let new = retarget_fstab(&old, o.disk, o.writable)?;
    if new != old {
        system.write_file(FSTAB, new.as_bytes(), entry.attr)?;
        changes.push(Change { place: Place::System, path: FSTAB.into(), what: format!("root is disk{0}s1, data is disk{0}s2", o.disk) });
    }

    for f in o.files { add.extend(install(&mut system, f, &trusted, &mut changes)?) }
    add.push(prefer_disk_libraries(&mut system, &mut changes)?);

    let mut editable = true;
    let mut head = [0; 2];
    data.read_at(1024, &mut head)?;
    let data = Arc::new(Recovered::open(data)?);
    let mut data = if head == [0; 2] {
        let mut v = new_data_volume(&mut system, data, o, &mut changes, &mut notes)?;
        set_timezone(&mut system, &mut v, o, &mut changes)?;
        Some(v)
    } else if let Some(e) = &data.problem {
        editable = false;
        notes.push(format!("the data volume's journal cannot be replayed ({e:?}); the volume was left as it is"));
        None
    } else {
        // After a crash or a killed machine the latest changes were only in the journal; `Recovered`
        // has added them.
        let mut v = Volume::open(data, o.now)?;
        let clean = v.is_clean()?;
        if !clean && o.cydia.is_some() { return Err(refuse("the data volume cannot be updated because it was not shut down cleanly")) }
        if clean {
            edit_data(&mut v, o, &mut changes, &mut notes)?;
            set_timezone(&mut system, &mut v, o, &mut changes)?;
        } else {
            editable = false;
            notes.push("the data volume was not shut down cleanly; it was left as it is".into());
        }
        Some(v)
    };
    if let Some(archive) = o.cydia {
        let data = data.as_mut().ok_or_else(|| refuse("Cydia cannot be installed while the data volume cannot be changed"))?;
        let first = system.stat(CYDIA)?.is_none();
        add.extend(install_cydia(&mut system, data, archive, first, &trusted, &mut changes)?);
        if first { drop_launch_services(data, &mut changes)?; }
        allow_slow_launch(data, &mut changes)?;
        disable(data, &[CYDIA_STARTUP], &mut changes)?;
        finish_substrate(&mut system, &mut changes)?;
    }
    // Last, so that it covers every folder that was made above.
    if let Some(v) = data.as_mut().filter(|_| editable) { allow_before_unlock(v, &mut changes)? }
    // Phones with Cydia keep trusting every program that is really installed, also when this start did
    // not carry the bundle.
    if system.stat(CYDIA)?.is_some() { add.extend(signed_code(&mut system)?.into_iter().filter(|h| !trusted.contains(h))) }

    add.sort();
    add.dedup();
    add.retain(|h| !trusted.contains(h));
    if !add.is_empty() && ramdisks.is_empty() { return Err(refuse("the restore ramdisk is needed to tell which trust cache entries are unused")) }
    let retire: Vec<CdHash> = table.iter().rev().filter(|h| !in_use.contains(*h)).take(add.len()).copied().collect();
    if retire.len() < add.len() { return Err(refuse("the trust cache has too few unused entries")) }
    if !add.is_empty() {
        let spare = table.iter().filter(|h| !in_use.contains(*h)).count();
        changes.push(Change {
            place: Place::KernelMemory, path: format!("trust cache at file offset {:#x}", cache.at),
            what: format!("{} of {spare} unused entries (of {}) replaced by {}", add.len(), cache.entries, add.iter().map(|h| hex(h)).collect::<Vec<_>>().join(", ")),
        });
    }
    Ok(Prepared { system, data, changes, notes, trust: TrustPlan { add, retire } })
}

/// Code directory hashes of all signed code on a volume.
fn signed_code<D: ReadAt + ?Sized>(v: &mut Volume<D>) -> Result<BTreeSet<CdHash>> {
    // Reading the start of every file would touch most of the image. All but one of the programs are
    // marked executable, and that one has no extension.
    let candidates = v.scan(|e| {
        e.kind == Kind::File && (e.compressed || e.fork_len >= PAGE as u64)
            && (e.attr.mode & 0o111 != 0 || !e.name.contains('.') || e.name.ends_with(".dylib") || e.name.starts_with("dyld_shared_cache_"))
    })?;
    let mut out = BTreeSet::new();
    for e in candidates { out.extend(identities_of(v, &e)?.into_iter().map(|i| i.hash)) }
    Ok(out)
}
fn identities_of<D: ReadAt + ?Sized>(v: &mut Volume<D>, e: &Entry) -> Result<Vec<Identity>> {
    if e.compressed {
        let whole = v.read(e, MAX_FILE)?;
        return code_identities(whole.len() as u64, |at, n| Ok(cut(&whole, at as usize, n)?.to_vec()));
    }
    code_identities(e.fork_len, |at, n| { let mut b = vec![0; n]; v.read_at(e, at, &mut b)?; Ok(b) })
}

fn install<D: ReadAt + ?Sized>(v: &mut Volume<D>, f: &GuestFile, apple: &BTreeSet<CdHash>, changes: &mut Vec<Change>) -> Result<Vec<CdHash>> {
    let (data, hashes) = match &f.sign { Some(s) => sign(f.data, s)?, None => (f.data.to_vec(), Vec::new()) };
    let old = v.stat(f.path)?;
    if let Some(e) = &old {
        if e.kind == Kind::File && e.attr == f.attr && v.len(e)? == data.len() as u64 && v.read(e, MAX_FILE)? == data { return Ok(hashes) }
        // Only an earlier version of our own signed file may be replaced. The trust cache knows every
        // program that came with the image.
        let theirs = if e.kind == Kind::File { identities_of(v, e)? } else { Vec::new() };
        let ours = |i: &Identity| !apple.contains(&i.hash) && f.sign.is_some_and(|s| s.identifier == i.name);
        if theirs.is_empty() || !theirs.iter().all(ours) {
            return Err(refuse(format!("{} is part of the system and will not be replaced", f.path)));
        }
    }
    for (i, _) in f.path.match_indices('/').skip(1) {
        let dir = &f.path[..i];
        if v.stat(dir)?.is_none() {
            v.mkdir(dir, ROOT_DIR)?;
            changes.push(Change { place: Place::System, path: dir.into(), what: "new directory".into() });
        }
    }
    v.write_file(f.path, &data, f.attr)?;
    let signed = hashes.iter().map(|h| format!(", cdhash {}", hex(h))).collect::<String>();
    changes.push(Change {
        place: Place::System, path: f.path.into(),
        what: format!("{} file, {} bytes, mode {:o}, owner {}:{}{signed}", if old.is_some() { "updated" } else { "new" }, data.len(), f.attr.mode, f.attr.uid, f.attr.gid),
    });
    Ok(hashes)
}

const CYDIA: &str = "/Applications/Cydia.app/Cydia";
/// The 32-bit image of Cydia, signed again with its own entitlements so the kernel's platform profile
/// does not confine it to an application container.
fn unconfined_cydia(file: &[u8]) -> Result<Vec<u8>> {
    if be(file, 0)? != 0xcafe_babe || be(file, 8)? != 12 { return Err(refuse("Cydia has no 32-bit ARM image first")) }
    let image = cut(file, be(file, 16)? as usize, be(file, 20)? as usize)?;
    let (at, size) = signature_range(image)?.ok_or(bad("Cydia is not signed"))?;
    let signature = cut(image, at as usize, size as usize)?;
    for i in 0..(be(signature, 8)? as usize).min(64) {
        if be(signature, 12 + 8 * i)? != 5 { continue }
        let at = be(signature, 16 + 8 * i)? as usize;
        let blob = cut(signature, at, be(signature, at + 4)? as usize)?;
        let mut text = String::from_utf8(blob.get(8..).unwrap_or(&[]).to_vec()).map_err(|_| bad("entitlements"))?;
        let end = text.rfind("</dict>").ok_or(bad("entitlements"))?;
        text.insert_str(end, "<key>com.apple.private.security.no-container</key>\n<true/>\n");
        return Ok(sign(image, &Signing { identifier: "MobileCydia", entitlements: Some(&text) })?.0);
    }
    Err(bad("Cydia has no entitlements"))
}

/// Cydia's own job, which writes the list of installed packages anew at every start. That takes minutes here, and
/// a package that is installed in the meantime would be missing from the list. The archive already has what it adds.
const CYDIA_STARTUP: &str = "com.saurik.Cydia.Startup";

/// Substrate's program for the start, and the link to it that its install script makes.
const SUBSTRATE: [&str; 2] = ["/usr/libexec/substrate", "/private/etc/rc.d/substrate"];

/// Makes that link if it is missing. Earlier versions of the archive held the package's files only, and dpkg
/// takes it for installed, so nothing would ever run the script.
fn finish_substrate<D: ReadAt + ?Sized>(v: &mut Volume<D>, changes: &mut Vec<Change>) -> Result<()> {
    let [program, link] = SUBSTRATE;
    if v.stat(program)?.is_none() || v.stat(link)?.is_some() { return Ok(()) }
    cydia_parents(v, Place::System, link, changes)?;
    v.symlink(link, program, Attr { mode: 0o755, uid: 0, gid: 0 })?;
    changes.push(Change { place: Place::System, path: link.into(), what: "Substrate runs at every start".into() });
    Ok(())
}

/// The program built from guest/boothooks, which runs packages' boot hooks. launchd has a boot task for this
/// path, after mounting the volumes, and requires this identifier; the image itself has no such file. The
/// program has to ask other processes for their connection to launchd.
const BOOT_HOOKS: &str = "/usr/libexec/rtbuddyd";
fn signed_boot_hooks(file: &[u8]) -> Result<Vec<u8>> {
    let entitlements = format!("{PLIST_HEAD}\t<key>task_for_pid-allow</key>\n\t<true/>\n</dict>\n</plist>\n");
    Ok(sign(file, &Signing { identifier: "com.apple.rtbuddyd", entitlements: Some(&entitlements) })?.0)
}

struct TarEntry<'a> {
    place: Place,
    path: String,
    kind: Kind,
    data: &'a [u8],
    target: Option<String>,
    attr: Attr,
}

fn tar_number(header: &[u8], at: usize, len: usize) -> Result<u64> {
    let field = &header[at..at + len];
    let end = field.iter().position(|b| *b == 0).unwrap_or(len);
    let text = std::str::from_utf8(&field[..end]).map_err(|_| bad("ustar number"))?.trim();
    if text.is_empty() { return Ok(0) }
    text.bytes().try_fold(0u64, |n, b| {
        if !(b'0'..=b'7').contains(&b) { return Err(bad("ustar number")) }
        n.checked_mul(8).and_then(|n| n.checked_add((b - b'0') as u64)).ok_or(bad("ustar number"))
    })
}

/// Where a path in a package goes. `None` is the root folder.
fn cydia_place(name: &str) -> Result<Option<(Place, String)>> {
    let mut components = Vec::new();
    for part in name.split('/') {
        match part { "" | "." => {}, ".." => return Err(refuse(format!("unsafe Cydia package path {name:?}"))), _ => components.push(part) }
    }
    let relative = components.join("/");
    Ok(if relative.is_empty() {
        None
    } else if relative == "var" {
        Some((Place::Data, "/".to_string()))
    } else if let Some(rest) = relative.strip_prefix("var/") {
        Some((Place::Data, format!("/{rest}")))
    } else if relative == "etc" || relative.starts_with("etc/") {
        Some((Place::System, format!("/private/{relative}")))
    } else {
        Some((Place::System, format!("/{relative}")))
    })
}

/// Reads the uncompressed ustar form written by scripts/cydia-bundle.mjs, including prefix fields for
/// long names. GNU extensions, hard links, devices and other entry types are deliberately not accepted.
fn read_ustar<'a>(archive: &'a [u8], mut entry: impl FnMut(TarEntry<'a>) -> Result<()>) -> Result<()> {
    let mut at = 0usize;
    while at < archive.len() {
        let header = cut(archive, at, 512)?;
        if header.iter().all(|b| *b == 0) {
            if archive[at..].iter().any(|b| *b != 0) { return Err(bad("ustar entries after its end marker")) }
            return Ok(())
        }
        if &header[257..262] != b"ustar" { return Err(bad("ustar header")) }
        let sum: u64 = header.iter().enumerate().map(|(i, b)| if (148..156).contains(&i) { 0x20 } else { *b as u64 }).sum();
        if tar_number(header, 148, 8)? != sum { return Err(bad("ustar checksum")) }
        let text = |from, len| -> Result<&str> {
            let field = &header[from..from + len];
            let end = field.iter().position(|b| *b == 0).unwrap_or(len);
            std::str::from_utf8(&field[..end]).map_err(|_| bad("ustar name"))
        };
        let (name, prefix) = (text(0, 100)?, text(345, 155)?);
        let name = if prefix.is_empty() { name.to_string() } else { format!("{prefix}/{name}") };
        let size = tar_number(header, 124, 12)? as usize;
        let data = cut(archive, at + 512, size)?;
        let kind = match header[156] { 0 | b'0' => Kind::File, b'5' => Kind::Directory, b'2' => Kind::Symlink, _ => return Err(bad("unsupported ustar entry type")) };
        let target = if kind == Kind::Symlink { Some(text(157, 100)?.to_string()) } else { None };
        if let Some((place, path)) = cydia_place(&name)? {
            let attr = Attr {
                mode: u16::try_from(tar_number(header, 100, 8)? & 0o7777).map_err(|_| bad("ustar mode"))?,
                uid: u32::try_from(tar_number(header, 108, 8)?).map_err(|_| bad("ustar owner"))?,
                gid: u32::try_from(tar_number(header, 116, 8)?).map_err(|_| bad("ustar owner"))?,
            };
            entry(TarEntry { place, path, kind, data, target, attr })?;
        } else if kind != Kind::Directory {
            return Err(refuse("the Cydia package root is not a directory"));
        }
        at = at.checked_add(512 + size.next_multiple_of(512)).ok_or(bad("ustar size"))?;
    }
    Err(bad("ustar has no end marker"))
}

fn cydia_hashes(path: &str, data: &[u8]) -> Result<Vec<CdHash>> {
    let identities = code_identities(data.len() as u64, |at, n| Ok(cut(data, at as usize, n)?.to_vec()))?;
    let macho = matches!(data.get(..4), Some([0xce | 0xcf, 0xfa, 0xed, 0xfe] | [0xca, 0xfe, 0xba, 0xbe]));
    if macho && identities.is_empty() { return Err(refuse(format!("Cydia Mach-O {path} has no code directory hash"))) }
    Ok(identities.into_iter().map(|i| i.hash).collect())
}

fn cydia_parents<D: ReadAt + ?Sized>(v: &mut Volume<D>, place: Place, path: &str, changes: &mut Vec<Change>) -> Result<()> {
    for (i, _) in path.match_indices('/').skip(1) {
        let dir = &path[..i];
        if v.stat(dir)?.is_none() {
            v.mkdir(dir, ROOT_DIR)?;
            changes.push(Change { place, path: dir.into(), what: "new directory for Cydia".into() });
        }
    }
    Ok(())
}

/// Leaves only what belongs to no package. After the first installation the packages are dpkg's: the user may
/// have removed one or installed another version, and the files here would undo that without dpkg's knowledge.
fn drop_packages(entries: &mut Vec<TarEntry>) -> Result<()> {
    let mut packaged = BTreeSet::new();
    for e in entries.iter().filter(|e| e.place == Place::Data && e.path.starts_with("/lib/dpkg/info/") && e.path.ends_with(".list")) {
        for line in std::str::from_utf8(e.data).map_err(|_| bad("package file list"))?.lines() { packaged.extend(cydia_place(line)?) }
    }
    entries.retain(|e| !(e.place == Place::Data && e.path.starts_with("/lib/dpkg/")) && !packaged.contains(&(e.place, e.path.clone())));
    Ok(())
}

/// `first`: the phone has no Cydia yet.
fn install_cydia<S: ReadAt + ?Sized, D: ReadAt + ?Sized>(
    system: &mut Volume<S>, data: &mut Volume<D>, archive: &[u8], first: bool, apple: &BTreeSet<CdHash>, changes: &mut Vec<Change>,
) -> Result<Vec<CdHash>> {
    let mut entries = Vec::new();
    read_ustar(archive, |entry| { entries.push(entry); Ok(()) })?;
    if !first { drop_packages(&mut entries)? }
    // Only for a clear message, so it counts just the files that are certainly new: running out of space later
    // also ends the preparation before anything is written.
    let mut needed = [0u64; 2];
    for e in entries.iter().filter(|e| e.kind != Kind::Directory) {
        let old = if e.place == Place::System { system.stat(&e.path)? } else { data.stat(&e.path)? };
        if old.is_none() { needed[usize::from(e.place != Place::System)] += e.target.as_ref().map_or(e.data.len(), String::len) as u64 }
    }
    for (needed, place, free) in [(needed[0], Place::System, system.free_bytes()), (needed[1], Place::Data, data.free_bytes())] {
        if needed > free { return Err(refuse(format!("Cydia needs {needed} more bytes on the {place:?} volume, but only {free} bytes are free"))) }
    }

    let mut hashes = Vec::new();
    let mut conflicts: Vec<(Place, String)> = Vec::new();
    for entry in entries {
        let TarEntry { place, path, kind, data: bytes, target, attr } = entry;
        let system_volume = place == Place::System;
        let signed;
        let bytes = match path.as_str() {
            CYDIA if system_volume => { signed = unconfined_cydia(bytes)?; &signed[..] }
            BOOT_HOOKS if system_volume => { signed = signed_boot_hooks(bytes)?; &signed[..] }
            _ => bytes,
        };
        if conflicts.iter().any(|(p, dir)| *p == place && (path == *dir || path.starts_with(&format!("{dir}/")))) { continue }
        macro_rules! install {
            ($v:expr) => {{
                let v = &mut *$v;
                let mut bad_parent = None;
                for (i, _) in path.match_indices('/').skip(1) {
                    let parent = &path[..i];
                    if v.stat(parent)?.is_some_and(|e| e.kind != Kind::Directory) { bad_parent = Some(parent.to_string()); break }
                }
                if let Some(parent) = bad_parent {
                    changes.push(Change { place, path: path.clone(), what: format!("Cydia conflict: {parent} is not a directory; left unchanged") });
                    conflicts.push((place, parent));
                    continue;
                }
                let old = v.stat(&path)?;
                if kind == Kind::Directory {
                    if old.as_ref().is_some_and(|e| e.kind != Kind::Directory) {
                        changes.push(Change { place, path: path.clone(), what: "Cydia conflict: directory exists as a file or link; left unchanged".into() });
                        conflicts.push((place, path.clone()));
                        continue;
                    }
                    if old.is_none() {
                        cydia_parents(v, place, &path, changes)?;
                        v.mkdir(&path, attr)?;
                        changes.push(Change { place, path: path.clone(), what: format!("new Cydia directory, mode {:o}, owner {}:{}", attr.mode, attr.uid, attr.gid) });
                    }
                    continue;
                }
                let same = match &old {
                    Some(e) if e.kind == kind && e.attr == attr => {
                        let content = v.read(e, MAX_FILE)?;
                        if kind == Kind::Symlink { content == target.as_deref().unwrap_or("").as_bytes() } else { content == bytes }
                    }
                    _ => false,
                };
                if old.as_ref().is_some_and(|e| e.kind != kind) {
                    changes.push(Change { place, path: path.clone(), what: "Cydia conflict: another entry type; left unchanged".into() });
                    continue;
                }
                if system_volume && old.is_some() {
                    if same { hashes.extend(cydia_hashes(&path, bytes)?); continue; }
                    let identities = identities_of(v, old.as_ref().unwrap())?;
                    let ours = kind == Kind::File && !identities.is_empty() && identities.iter().all(|i| !apple.contains(&i.hash));
                    if !ours {
                        changes.push(Change { place, path: path.clone(), what: "Cydia conflict: existing system file; left unchanged".into() });
                        continue;
                    }
                }
                if !system_volume && old.is_some() {
                    if same { hashes.extend(cydia_hashes(&path, bytes)?); }
                    else { changes.push(Change { place, path: path.clone(), what: "Cydia conflict: existing data file; left unchanged".into() }); }
                    continue;
                }
                if same { hashes.extend(cydia_hashes(&path, bytes)?); continue; }
                cydia_parents(v, place, &path, changes)?;
                if kind == Kind::Symlink {
                    v.symlink(&path, target.as_deref().unwrap_or(""), attr)?;
                } else {
                    hashes.extend(cydia_hashes(&path, bytes)?);
                    v.write_file(&path, bytes, attr)?;
                }
                changes.push(Change {
                    place, path: path.clone(),
                    what: format!("{} Cydia {:?}, mode {:o}, owner {}:{}", if old.is_some() { "updated" } else { "new" }, kind, attr.mode, attr.uid, attr.gid),
                });
            }};
        }
        if system_volume { install!(system) } else { install!(data) }
    }
    Ok(hashes)
}

/// Removes the system container's cached application list when Cydia is first installed. iOS rebuilds
/// it with the newly installed bundle instead of keeping SpringBoard's old list.
fn drop_launch_services<D: ReadAt + ?Sized>(v: &mut Volume<D>, changes: &mut Vec<Change>) -> Result<()> {
    let Some(root) = v.stat("/containers/Data/System")? else { return Ok(()) };
    let mut queue = vec![(root, "/containers/Data/System".to_string())];
    while let Some((dir, path)) = queue.pop() {
        for e in v.list(&dir)? {
            let path = format!("{path}/{}", e.name);
            match e.kind {
                Kind::Directory => queue.push((e, path)),
                Kind::File if e.name.starts_with("com.apple.LaunchServices-") && e.name.ends_with(".csstore") => {
                    v.remove(&e)?;
                    changes.push(Change { place: Place::Data, path, what: "removed stale LaunchServices application cache".into() });
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Offset of the 64-bit cache type in the shared cache header: 1 is production, 0 is development. With a
/// development cache, dyld loads a library from its path on disk in preference to the cached copy.
const CACHE_TYPE: u64 = 0x68;

/// Marks the shared cache as a development cache, in place, and repairs its signature. Returns the hash
/// the kernel will look up for it.
fn prefer_disk_libraries<D: ReadAt + ?Sized>(v: &mut Volume<D>, changes: &mut Vec<Change>) -> Result<CdHash> {
    let entry = v.stat(CACHE)?.ok_or_else(|| refuse(format!("{CACHE} is missing")))?;
    let mut head = vec![0; 0x70];
    v.read_at(&entry, 0, &mut head)?;
    let word = |at| Ok::<_, IoError>(le(&head, at)? as u64 | (le(&head, at + 4)? as u64) << 32);
    if &head[..16] != b"dyld_v1  armv7s\0" { return Err(refuse(format!("the shared cache starts with {:?}, not \"dyld_v1  armv7s\"", String::from_utf8_lossy(&head[..16])))) }
    // The mappings follow the header, so their offset is the header's length.
    if le(&head, 0x10)? < 0x70 { return Err(refuse("the shared cache header has no cache type field")) }
    let old = word(CACHE_TYPE as usize)?;
    if old > 1 { return Err(refuse(format!("the shared cache type is {old}, expected 1 (production) or 0 (development)"))) }
    let (start, size) = (word(0x28)?, word(0x30)?);
    if size > MAX_SIGNATURE || start.checked_add(size).is_none_or(|end| end > entry.fork_len) { return Err(bad("shared cache signature range")) }
    let mut signature = vec![0; size as usize];
    v.read_at(&entry, start, &mut signature)?;

    let mut patches = Vec::new();
    let directories = Directory::all(&signature)?;
    let choice = kernel_choice(&directories);
    let before = directories[choice].identity()?.hash;
    for d in &directories {
        let (slot, covered) = d.first_page()?;
        if covered as u64 > start { return Err(bad("shared cache code directory")) }
        let mut page = vec![0; covered];
        v.read_at(&entry, 0, &mut page)?;
        let hash = d.digest(&page)?;
        if d.blob[slot..slot + hash.len()] != hash { return Err(refuse(format!("the shared cache's first page does not match its hash in code directory {:#x}", d.slot))) }
        page[CACHE_TYPE as usize..][..8].fill(0);
        patches.push((d.at + slot, d.digest(&page)?));
    }
    if old == 0 { return Ok(before) }
    for (at, hash) in &patches { signature[*at..*at + hash.len()].copy_from_slice(hash) }
    let after = Directory::all(&signature)?[choice].identity()?.hash;

    v.patch(&entry, CACHE_TYPE, &[0; 8])?;
    for (at, hash) in &patches { v.patch(&entry, start + *at as u64, hash)? }
    let slots: Vec<_> = patches.iter().map(|(at, h)| format!("{:#x} = {}", start + *at as u64, hex(h))).collect();
    changes.push(Change {
        place: Place::System, path: CACHE.into(),
        what: format!("cache type at {CACHE_TYPE:#x} 1 -> 0, in place; hash of page 0 at {}; cdhash {} -> {}", slots.join(", "), hex(&before), hex(&after)),
    });
    Ok(after)
}

/// Creates the data volume with what a restore puts there: the contents of the system's /private/var.
fn new_data_volume<S: ReadAt + ?Sized, D: ReadAt + ?Sized>(system: &mut Volume<S>, disk: Arc<D>, o: &Options, changes: &mut Vec<Change>, notes: &mut Vec<String>) -> Result<Volume<D>> {
    let seed = system.stat(DATA_SEED)?.filter(|e| e.kind == Kind::Directory).ok_or_else(|| refuse(format!("{DATA_SEED} is missing")))?;
    let size = disk.len();
    let mut v = Volume::format(disk, o.now, &Format { name: "Data", uuid: o.uuid, journal: true, protected: o.protected, root: seed.attr })?;
    let (mut queue, mut count) = (vec![(seed, String::new())], [0; 3]);
    while let Some((dir, path)) = queue.pop() {
        for e in system.list(&dir)? {
            let to = format!("{path}/{}", e.name);
            match e.kind {
                Kind::Directory => { v.mkdir(&to, e.attr)?; count[0] += 1; queue.push((e, to)) }
                Kind::File => { v.write_file(&to, &system.read(&e, MAX_FILE)?, e.attr)?; count[1] += 1 }
                Kind::Symlink => {
                    let target = String::from_utf8(system.read(&e, 1024)?).map_err(|_| bad("link target is not text"))?;
                    v.symlink(&to, &target, e.attr)?;
                    count[2] += 1;
                }
                Kind::Other => return Err(refuse(format!("{DATA_SEED}{to} is not a file, directory or link"))),
            }
        }
    }
    let kind = if o.protected { "with content protection" } else { "without content protection" };
    changes.push(Change {
        place: Place::Data, path: "/".into(),
        what: format!("new journaled HFSX volume of {size} bytes {kind}, holding a copy of the system's {DATA_SEED}: {} directories, {} files, {} links", count[0], count[1], count[2]),
    });
    edit_data(&mut v, o, changes, notes)?;
    Ok(v)
}
/// The changes that new and existing data volumes get alike.
fn edit_data<D: ReadAt + ?Sized>(v: &mut Volume<D>, o: &Options, changes: &mut Vec<Change>, notes: &mut Vec<String>) -> Result<()> {
    disable(v, o.disabled, changes)?;
    // States made by a run without a GPU were handed out with them.
    let n = remove_drawings(v)?;
    if n != 0 { changes.push(Change { place: Place::Data, path: "/mobile/Library".into(), what: format!("{n} stored drawings deleted, so that iOS draws them again") }) }
    if o.activated && let Err(e) = answer_activation(v, changes) {
        if e == IoError::Pending { return Err(e) }
        notes.push(format!("the emulated phone was not marked as activated: {e:?}"));
    }
    Ok(())
}

/// Folders of system files that iOS reads before the user has entered the passcode.
const EARLY: [&str; 4] = ["/containers/Shared/SystemGroup/systemgroup.com.apple.mobilegestaltcache", "/preferences", "/mobile/Library/Preferences", "/db"];

/// Makes the files in `EARLY` readable from the start, as on a phone whose folders were set up by a restore.
/// What the first boot wrote there got the class that is locked until the passcode is entered. With a
/// passcode, mobileactivationd then could not read MobileGestalt's answers and took the phone for a new one.
fn allow_before_unlock<D: ReadAt + ?Sized>(v: &mut Volume<D>, changes: &mut Vec<Change>) -> Result<()> {
    let mut n = 0;
    for path in EARLY {
        let mut queue: Vec<Entry> = v.stat(path)?.into_iter().collect();
        while let Some(e) = queue.pop() {
            if e.kind == Kind::Directory { queue.extend(v.list(&e)?) }
            if matches!(e.kind, Kind::Directory | Kind::File) && v.allow_before_unlock(&e)? { n += 1 }
        }
    }
    if n != 0 { changes.push(Change { place: Place::Data, path: "/".into(), what: format!("{n} system files and folders are readable before the passcode is entered") }) }
    Ok(())
}

/// The link that says which time zone is set, and what it is in the restore image.
const TIMEZONE: &str = "/db/timezone/localtime";
const IMAGE_ZONE: &str = "/var/db/timezone/zoneinfo/US/Pacific";
const ZONES: &str = "/usr/share/zoneinfo.default";

/// Sets the time zone, which a phone learns from the cell network or its location. One that the user has
/// chosen stays, and so does the image's if this iOS does not know the host's.
fn set_timezone<S: ReadAt + ?Sized, D: ReadAt + ?Sized>(system: &mut Volume<S>, v: &mut Volume<D>, o: &Options, changes: &mut Vec<Change>) -> Result<()> {
    let Some(zone) = o.timezone else { return Ok(()) };
    if zone.split('/').any(|part| part.is_empty() || part.starts_with('.')) { return Ok(()) }
    if system.stat(&format!("{ZONES}/{zone}"))?.is_none_or(|e| e.kind != Kind::File) { return Ok(()) }
    let Some(link) = v.stat(TIMEZONE)?.filter(|e| e.kind == Kind::Symlink) else { return Ok(()) };
    let target = IMAGE_ZONE.replace("US/Pacific", zone);
    if v.read(&link, 1024)? != IMAGE_ZONE.as_bytes() || target == IMAGE_ZONE { return Ok(()) }
    v.symlink(TIMEZONE, &target, link.attr)?;
    changes.push(Change { place: Place::Data, path: TIMEZONE.into(), what: format!("time zone {zone}") });
    Ok(())
}

/// SpringBoard's settings for all users, which it looks at after those of the user.
const SPRINGBOARD: &str = "/preferences/com.apple.springboard.plist";

/// SpringBoard ends an app that has not launched after 20 seconds. Cydia runs three programs one after the
/// other first, which takes about that long while the system is still starting. FrontBoard adds the seconds
/// listed here to the limit of single apps (0x29124006).
fn allow_slow_launch<D: ReadAt + ?Sized>(v: &mut Volume<D>, changes: &mut Vec<Change>) -> Result<()> {
    if v.stat(SPRINGBOARD)?.is_some() { return Ok(()) }
    let parent = SPRINGBOARD.rsplit_once('/').unwrap().0;
    if v.stat(parent)?.is_none() { v.mkdir(parent, ROOT_DIR)? }
    let text = format!("{PLIST_HEAD}\t<key>FBLaunchWatchdogExceptions</key>\n\t<dict>\n\t\t<key>com.saurik.Cydia</key>\n\t\t<integer>60</integer>\n\t</dict>\n</dict>\n</plist>\n");
    v.write_file(SPRINGBOARD, text.as_bytes(), ROOT_FILE)?;
    changes.push(Change { place: Place::Data, path: SPRINGBOARD.into(), what: "Cydia may take 60 seconds longer to launch".into() });
    Ok(())
}

/// Images that iOS draws once with the GPU and then keeps: copies of the wallpaper and the pictures that
/// apps show while they start. It draws missing ones again.
const DRAWN: [&str; 2] = ["/mobile/Library/Caches/MappedImageCache/Wallpaper", "/mobile/Library/Caches/Snapshots"];
const THUMBNAIL: &str = "/mobile/Library/SpringBoard/LockBackgroundThumbnail.jpg";

/// For after a run whose GPU drew nothing: deletes the images the guest had it draw and would
/// otherwise go on using, black as they are. `data` is the data partition, and the guest must not be
/// running. Returns the number of files.
pub fn drop_drawings<D: WriteAt + ?Sized>(data: Arc<D>, now: u32) -> Result<usize> {
    let mut head = [0; 2];
    data.read_at(1024, &mut head)?;
    if head == [0; 2] { return Ok(0) }
    let data = Arc::new(Recovered::open(data)?);
    if let Some(e) = &data.problem { return Err(e.clone()) }
    let mut v = Volume::open(data, now)?;
    let n = remove_drawings(&mut v)?;
    if n != 0 { v.commit()? }
    Ok(n)
}
fn remove_drawings<D: ReadAt + ?Sized>(v: &mut Volume<D>) -> Result<usize> {
    let mut files: Vec<Entry> = v.stat(THUMBNAIL)?.into_iter().collect();
    let mut folders = Vec::new();
    for path in DRAWN { folders.extend(v.stat(path)?.filter(|e| e.kind == Kind::Directory)) }
    while let Some(folder) = folders.pop() {
        for e in v.list(&folder)? { match e.kind { Kind::Directory => folders.push(e), Kind::File => files.push(e), _ => {} } }
    }
    for e in &files { v.remove(e)? }
    Ok(files.len())
}

/// MobileGestalt keeps the answers to questions about the device in this file. It holds one 8-byte slot
/// per question and then one byte per slot that says whether the slot is filled.
const ANSWERS: &str = "/containers/Shared/SystemGroup/systemgroup.com.apple.mobilegestaltcache/Library/Caches/com.apple.MobileGestalt.plist";
const SLOTS: usize = 0x16e;
/// The library only accepts a file made for the same build of itself and of the system.
const ANSWERS_UUID: &str = "9439C3A9-549B-4D57-83B0-A5C38195D345";
const ANSWERS_BUILD: &str = "14G61";
/// Slot of the question `ShouldHactivate`: does this device count as activated without a server?
const SHOULD_HACTIVATE: usize = 314;

/// Answers one question in MobileGestalt's cache with yes. mobileactivationd asks it at every start and
/// then reports the phone as activated by itself; no activation record or ticket is involved, and there
/// is none. The emulated phone has a made-up identity that no server could activate.
fn answer_activation<D: ReadAt + ?Sized>(v: &mut Volume<D>, changes: &mut Vec<Change>) -> Result<()> {
    let what = "MobileGestalt answers ShouldHactivate with yes, so the emulated phone counts as activated";
    let Some(e) = v.stat(ANSWERS)? else { return new_answers(v, changes, what) };
    let file = v.read(&e, 1 << 20)?;
    if file == first_answers().as_bytes() { return Ok(()) }
    let at = answers_at(&file)?;
    let (slot, filled) = (at + 8 * SHOULD_HACTIVATE, at + 8 * SLOTS + SHOULD_HACTIVATE);
    if file[slot] == 1 && file[filled] == 1 { return Ok(()) }
    v.patch(&e, slot as u64, &[1])?;
    v.patch(&e, filled as u64, &[1])?;
    changes.push(Change { place: Place::Data, path: ANSWERS.into(), what: format!("{what}; one answer changed in place") });
    Ok(())
}
const PLIST_HEAD: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \
    \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\">\n<dict>\n";
/// Creates the cache in a new data volume, with this one answer filled in. MobileGestalt works out the
/// others itself, and adds them when the first boot writes the file anew.
fn new_answers<D: ReadAt + ?Sized>(v: &mut Volume<D>, changes: &mut Vec<Change>, what: &str) -> Result<()> {
    let (group, _) = ANSWERS.split_once("/Library/").ok_or(bad("cache path"))?;
    let name = group.rsplit('/').next().unwrap_or_default();
    if v.stat(group)?.is_some() { return Err(refuse(format!("{group} exists but holds no answers yet; start the phone once more first"))) }
    let mobile = Attr { mode: 0o755, uid: 501, gid: 501 };
    for (i, _) in ANSWERS.match_indices('/').skip(1) {
        let dir = &ANSWERS[..i];
        if v.stat(dir)?.is_none() { v.mkdir(dir, if dir.len() > group.len() { mobile } else { ROOT_DIR })? }
    }
    // The container manager recognises a container by this file. Class 13 is a system group.
    let id = sha1(name.as_bytes());
    let id = format!("{}-{}-4{}-8{}-{}", hex(&id[..4]), hex(&id[4..6]), &hex(&id[6..8])[1..], &hex(&id[8..10])[1..], hex(&id[10..16])).to_uppercase();
    let about = format!("{PLIST_HEAD}\t<key>MCMMetadataContentClass</key>\n\t<integer>13</integer>\n\t<key>MCMMetadataIdentifier</key>\n\t<string>{name}</string>\n\
        \t<key>MCMMetadataPersona</key>\n\t<integer>499</integer>\n\t<key>MCMMetadataUUID</key>\n\t<string>{id}</string>\n</dict>\n</plist>\n");
    v.write_file(&format!("{group}/.com.apple.mobile_container_manager.metadata.plist"), about.as_bytes(), ROOT_FILE)?;
    v.write_file(ANSWERS, first_answers().as_bytes(), Attr { mode: 0o644, uid: 501, gid: 501 })?;
    changes.push(Change { place: Place::Data, path: ANSWERS.into(), what: format!("{what}; new file with this answer only") });
    Ok(())
}
fn first_answers() -> String {
    let mut answers = vec![0; 9 * SLOTS];
    answers[8 * SHOULD_HACTIVATE] = 1;
    answers[8 * SLOTS + SHOULD_HACTIVATE] = 1;
    format!("{PLIST_HEAD}\t<key>CacheData</key>\n\t<data>{}</data>\n\t<key>CacheExtra</key>\n\t<dict/>\n\t<key>CacheUUID</key>\n\
        \t<string>{ANSWERS_UUID}</string>\n\t<key>CacheVersion</key>\n\t<string>{ANSWERS_BUILD}</string>\n</dict>\n</plist>\n", base64(&answers))
}
fn base64(data: &[u8]) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let v = c.iter().fold(0u32, |v, b| v << 8 | *b as u32) << (8 * (3 - c.len()));
        for i in 0..4 { out.push(if i <= c.len() { DIGITS[(v >> (18 - 6 * i)) as usize & 63] as char } else { '=' }) }
    }
    out
}
/// Offset of `CacheData` in a cache file written by this build of the guest's library.
fn answers_at(file: &[u8]) -> Result<usize> {
    let plist = BinaryPlist::open(file)?;
    let text = |key| plist.value(key).and_then(|at| plist.bytes(at, 5));
    if text("CacheVersion")? != ANSWERS_BUILD.as_bytes() || text("CacheUUID")? != ANSWERS_UUID.as_bytes() {
        return Err(refuse("MobileGestalt's cache belongs to another build of the system"));
    }
    let data = plist.bytes(plist.value("CacheData")?, 4)?;
    if data.len() != 9 * SLOTS { return Err(refuse("MobileGestalt's cache has an unknown layout")) }
    Ok(data.as_ptr() as usize - file.as_ptr() as usize)
}
/// Just enough of the binary property list format to look things up in its top dictionary.
struct BinaryPlist<'a> { file: &'a [u8], offset_size: usize, ref_size: usize, table: usize, top: usize }
impl<'a> BinaryPlist<'a> {
    fn number(b: &[u8]) -> usize { b.iter().fold(0, |v, b| v << 8 | *b as usize) }
    fn open(file: &'a [u8]) -> Result<Self> {
        let end = file.len().checked_sub(32).filter(|_| file.starts_with(b"bplist00")).ok_or(bad("not a binary property list"))?;
        let word = |at: usize| usize::try_from(u64::from_be_bytes(std::array::from_fn(|i| file[end + at + i]))).map_err(|_| bad("property list"));
        let (offset_size, ref_size) = (file[end + 6] as usize, file[end + 7] as usize);
        if !(1..=4).contains(&offset_size) || !(1..=4).contains(&ref_size) { return Err(bad("property list")) }
        Ok(Self { file, offset_size, ref_size, top: word(16)?, table: word(24)? })
    }
    /// Kind, length and contents' offset of an object.
    fn object(&self, n: usize) -> Result<(u8, usize, usize)> {
        let at = n.checked_mul(self.offset_size).and_then(|o| o.checked_add(self.table)).ok_or(bad("property list"))?;
        let at = Self::number(cut(self.file, at, self.offset_size)?);
        let mark = cut(self.file, at, 1)?[0];
        if mark & 15 != 15 { return Ok((mark >> 4, mark as usize & 15, at + 1)) }
        let size = cut(self.file, at + 1, 1)?[0];
        if size >> 4 != 1 || size & 15 > 2 { return Err(bad("property list")) }
        let n = 1 << (size & 15);
        Ok((mark >> 4, Self::number(cut(self.file, at + 2, n)?), at + 2 + n))
    }
    fn bytes(&self, n: usize, kind: u8) -> Result<&'a [u8]> {
        match self.object(n)? { (k, len, at) if k == kind => cut(self.file, at, len), _ => Err(bad("property list")) }
    }
    fn value(&self, key: &str) -> Result<usize> {
        let (kind, count, at) = self.object(self.top)?;
        let refs = count.checked_mul(2 * self.ref_size).filter(|_| kind == 13).ok_or(bad("property list"))?;
        let refs = cut(self.file, at, refs)?;
        let r = |i: usize| Self::number(&refs[i * self.ref_size..][..self.ref_size]);
        (0..count).find(|i| self.bytes(r(*i), 5).is_ok_and(|k| k == key.as_bytes())).map(|i| r(count + i)).ok_or(bad("property list key is missing"))
    }
}
fn disable<D: ReadAt + ?Sized>(v: &mut Volume<D>, labels: &[&str], changes: &mut Vec<Change>) -> Result<()> {
    let old = match v.stat(DISABLED_PLIST)? { Some(e) => Some(String::from_utf8(v.read(&e, 1 << 20)?).map_err(|_| refuse("launchd's disabled list is not XML"))?), None => None };
    let Some(new) = disable_jobs(old.as_deref(), labels)? else { return Ok(()) };
    for (i, _) in DISABLED_PLIST.match_indices('/').skip(1) { if v.stat(&DISABLED_PLIST[..i])?.is_none() { v.mkdir(&DISABLED_PLIST[..i], ROOT_DIR)? } }
    v.write_file(DISABLED_PLIST, new.as_bytes(), ROOT_FILE)?;
    changes.push(Change { place: Place::Data, path: DISABLED_PLIST.into(), what: format!("launchd jobs disabled: {}", labels.join(", ")) });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::hfs::tests::{DIR, Mem, NOW, PLAIN, fsck_bytes};
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    const PROGRAM: Attr = GuestFile::PROGRAM;

    #[test]
    fn hashes_match_the_published_vectors() {
        let long: Vec<u8> = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".to_vec();
        assert_eq!(hex(&sha1(b"abc")), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(hex(&sha1(&long)), "84983e441c3bd26ebaae4aa1f95129e5e54670f1");
        assert_eq!(hex(&sha1(b"")), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(hex(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(hex(&sha256(&long)), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    }

    /// A small 32-bit Mach-O: one code section and a __LINKEDIT segment at the end.
    fn image(tag: u8) -> Vec<u8> {
        let mut m = vec![0; 0x2100];
        let mut put = |at: usize, v: u32| m[at..at + 4].copy_from_slice(&v.to_le_bytes());
        for (i, v) in [0xfeed_face, 12, 11, 6, 2, 124 + 56, 0].into_iter().enumerate() { put(4 * i, v) }
        for (at, v) in [(28, 1), (32, 124), (56, 0x2000), (64, 0x2000), (76, 1), (28 + 56 + 36, 16), (28 + 56 + 40, 0x1000)] { put(at, v) }
        for (at, v) in [(152, 1), (156, 56), (176, 0x2000), (180, 0x1000), (184, 0x2000), (188, 0x100)] { put(at, v) }
        m[160..170].copy_from_slice(b"__LINKEDIT");
        m[0x1000..0x1010].fill(tag);
        m[0x2000..].fill(0x55);
        m
    }
    fn signed(tag: u8, name: &str) -> (Vec<u8>, CdHash) {
        let (f, h) = sign(&image(tag), &Signing { identifier: name, entitlements: None }).unwrap();
        (f, h[0])
    }
    fn identities(f: &[u8]) -> Vec<Identity> { code_identities(f.len() as u64, |at, n| Ok(cut(f, at as usize, n)?.to_vec())).unwrap() }

    #[test]
    fn signatures_cover_every_page_and_can_be_renewed() {
        let s = Signing { identifier: "org.example.lib", entitlements: Some("<plist/>") };
        let (file, hashes) = sign(&image(1), &s).unwrap();
        let (start, size) = signature_range(&file).unwrap().unwrap();
        assert_eq!((start, start + size, start % 16), (0x2100, file.len() as u64, 0));
        assert_eq!((le(&file, 188).unwrap() as u64, le(&file, 180).unwrap()), (0x100 + size, 0x1000), "__LINKEDIT covers it");
        let all = Directory::all(&file[start as usize..]).unwrap();
        let d = all[0].blob;
        let at = be(d, 16).unwrap() as usize;
        for (i, page) in file[..start as usize].chunks(PAGE).enumerate() { assert_eq!(d[at + 20 * i..][..20], sha1(page)) }
        assert_eq!(at + 20 * 3, d.len());
        assert_eq!(d[at - 100..at - 80], sha1(&blob(ENTITLEMENTS, b"<plist/>")));
        let id = &identities(&file)[0];
        assert_eq!((id.hash, id.name.as_str()), (hashes[0], "org.example.lib"));
        assert_eq!(sign(&file, &s).unwrap(), (file.clone(), hashes), "signing a signed file replaces the signature");

        let mut full = image(1);
        full[28 + 56 + 40..][..4].copy_from_slice(&212u32.to_le_bytes());
        assert!(sign(&full, &s).is_err(), "no room after the load commands");
        for n in [0, 3, 27, 100, 200] { assert!(sign(&file[..n], &s).is_err()) }
    }
    #[test]
    fn universal_files_are_signed_slice_by_slice() {
        let mut fat = [0xcafe_babeu32, 2].iter().flat_map(|v| v.to_be_bytes()).collect::<Vec<_>>();
        for (sub, at) in [(9u32, 0x4000u32), (11, 0x8000)] { for v in [12, sub, at, 0x2100, 14] { fat.extend(v.to_be_bytes()) } }
        for tag in [1, 2] { fat.resize(0x4000 * tag as usize, 0); fat.extend(image(tag)) }
        let (file, hashes) = sign(&fat, &Signing { identifier: "x", entitlements: None }).unwrap();
        assert_eq!(hashes, [signed(1, "x").1, signed(2, "x").1]);
        assert_eq!(identities(&file).iter().map(|i| i.hash).collect::<Vec<_>>(), hashes);
    }

    /// A kernel with a trust cache holding `known` and enough others.
    fn kernel(known: &[CdHash]) -> Vec<u8> {
        let mut all: BTreeSet<CdHash> = (0..600u32).map(|i| sha1(&i.to_le_bytes())).collect();
        all.extend(known);
        let cache = TrustCache { at: 0x3002, entries: all.len() };
        let mut k = vec![0; 0x3002 + 1024 + 19 * all.len()];
        cache.store(&mut k, &all);
        k.extend(b"the certificate that follows");
        k.extend([0; 5000]);
        k
    }
    /// The kernel's lookup: walk the bucket until an entry is larger.
    fn trusted(k: &[u8], h: &CdHash) -> bool {
        let half = |at: usize| u16::from_le_bytes([k[at], k[at + 1]]) as usize;
        let (n, start) = (half(0x3002 + 4 * h[0] as usize), half(0x3004 + 4 * h[0] as usize));
        let table = &k[0x3002 + 1024 + 19 * start..];
        table.chunks(19).take(n).take_while(|e| *e <= &h[1..]).any(|e| e == &h[1..])
    }
    #[test]
    fn trust_plans_swap_entries_and_leave_the_rest_alone() {
        let mut k = kernel(&[]);
        let old = k.clone();
        let hashes = TrustCache::find(&k).unwrap().hashes(&k);
        let plan = TrustPlan { add: vec![[0; 20], [0xff; 20], sha1(b"new")], retire: vec![hashes[0], hashes[300], hashes[599]] };
        plan.apply(&mut k).unwrap();
        for h in &hashes { assert_eq!(trusted(&k, h), !plan.retire.contains(h)) }
        for h in &plan.add { assert!(trusted(&k, h) && !trusted(&old, h)) }
        let end = 0x3002 + 1024 + 19 * 600;
        assert_eq!((k.len(), &k[..0x3002], &k[end..]), (old.len(), &old[..0x3002], &old[end..]));
        let once = k.clone();
        plan.apply(&mut k).unwrap();
        assert_eq!(k, once);
        assert_eq!(TrustPlan::from_bytes(&plan.to_bytes()).unwrap(), plan);
        assert!(TrustPlan::from_bytes(&plan.to_bytes()[..50]).is_err());
        assert!(TrustPlan { add: vec![sha1(b"more")], retire: vec![sha1(b"unknown")] }.apply(&mut k).is_err());

        let mut unsorted = old.clone();
        unsorted[0x3002 + 1024] ^= 0xff;
        assert!(TrustCache::find(&unsorted).is_err());
        assert!(TrustCache::find(&[old.clone(), old].concat()).is_err(), "two candidates");
        assert!(TrustCache::find(&[0; 5000]).is_err() && TrustCache::find(&[]).is_err());
    }

    #[test]
    fn text_files_keep_what_they_had() {
        let stock = "# comment /\n/dev/disk0s1 / hfs ro 0 1\n/dev/disk0s2 /private/var hfs rw,nosuid,nodev 0 2\n";
        let new = retarget_fstab(stock, 1, false).unwrap();
        assert_eq!(new, "# comment /\n/dev/disk1s1 / hfs ro 0 1\n/dev/disk1s2 /private/var hfs rw,nosuid,nodev 0 2\n");
        assert_eq!(retarget_fstab(&new, 1, false).unwrap(), new);
        let writable = retarget_fstab(stock, 1, true).unwrap();
        assert_eq!(writable, "# comment /\n/dev/disk1s1 / hfs rw 0 1\n/dev/disk1s2 /private/var hfs rw,nosuid,nodev 0 2\n");
        assert_eq!(retarget_fstab(&writable, 1, true).unwrap(), writable);
        assert_eq!(retarget_fstab(&writable, 1, false).unwrap(), new, "back to read-only");
        assert!(retarget_fstab("/dev/disk0s1 / hfs ro 0 1\n", 1, false).is_err());

        let list = disable_jobs(None, &["a.b", "c"]).unwrap().unwrap();
        assert!(list.contains("<dict>\n\t<key>a.b</key>\n\t<true/>\n\t<key>c</key>\n\t<true/>\n</dict>"));
        assert_eq!(disable_jobs(Some(&list), &["c", "a.b"]).unwrap(), None);
        let merged = disable_jobs(Some("<plist><dict>\n<key>x</key>\n<false/>\n<key>y</key><false/>\n</dict></plist>"), &["y"]).unwrap().unwrap();
        assert_eq!(merged, "<plist><dict>\n<key>x</key>\n<false/>\n<key>y</key><true/>\n</dict></plist>");
        assert!(disable_jobs(Some("<plist><dict/></plist>"), &["z"]).unwrap().unwrap().contains("<key>z</key>"));
        assert!(disable_jobs(Some("bplist00"), &["z"]).is_err() && disable_jobs(None, &["<x>"]).is_err());
    }

    /// A shared cache of three pages with one code directory per hash type in `kinds`.
    fn cache(field: u64, kinds: &[u8]) -> Vec<u8> {
        let mut c = vec![7; 3 * PAGE];
        c[..0x98].fill(0);
        c[..16].copy_from_slice(b"dyld_v1  armv7s\0");
        c[0x10..0x14].copy_from_slice(&0x98u32.to_le_bytes());
        c[0x28..0x30].copy_from_slice(&(3 * PAGE as u64).to_le_bytes());
        c[0x68..0x70].copy_from_slice(&field.to_le_bytes());
        let size = |k: u8| if k == 2 { 32 } else { 20 };
        let head = 12 + 8 * kinds.len();
        let total = head + kinds.iter().map(|k| 104 + 3 * size(*k)).sum::<usize>();
        c[0x30..0x38].copy_from_slice(&(total as u64).to_le_bytes());
        let mut sig: Vec<u8> = [SUPERBLOB, total as u32, kinds.len() as u32].iter().flat_map(|v| v.to_be_bytes()).collect();
        let mut at = head;
        for (i, k) in kinds.iter().enumerate() {
            let slot = if i == 0 { 0 } else { 0x1000 + i as u32 - 1 };
            sig.extend([slot, at as u32].iter().flat_map(|v| v.to_be_bytes()));
            at += 104 + 3 * size(*k);
        }
        for k in kinds {
            let n = 3 * size(*k);
            let kind = u32::from_be_bytes([size(*k) as u8, *k, 0, 12]);
            // One scatter entry for all three pages, then the end marker, then the identifier.
            let head = [DIRECTORY, 104 + n as u32, 0x2_0100, 2, 104, 96, 0, 3, 3 * PAGE as u32, kind, 0, 48, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x6361_6368, 0x6500_0000];
            sig.extend(head.iter().flat_map(|v: &u32| v.to_be_bytes()));
            for page in c.chunks(PAGE) { if *k == 1 { sig.extend(sha1(page)) } else { sig.extend(sha256(page)) } }
        }
        c.extend(sig);
        c
    }
    fn volume(files: &[(&str, &[u8])]) -> Volume<Mem> {
        let mut v = Volume::format(Mem::new(vec![0; 40 << 20]), NOW - 1000, &Format { name: "System", uuid: [1; 8], journal: true, protected: false, root: DIR }).unwrap();
        for (path, data) in files {
            for (i, _) in path.match_indices('/').skip(1) { if v.stat(&path[..i]).unwrap().is_none() { v.mkdir(&path[..i], DIR).unwrap() } }
            v.write_file(path, data, PROGRAM).unwrap();
        }
        v
    }
    #[test]
    fn the_cache_type_changes_in_place_and_the_signature_follows() {
        for kinds in [&[1][..], &[1, 2], &[2, 1]] {
            let old = cache(1, kinds);
            let mut v = volume(&[(CACHE, &old)]);
            let mut changes = Vec::new();
            let hash = prefer_disk_libraries(&mut v, &mut changes).unwrap();
            let e = v.stat(CACHE).unwrap().unwrap();
            let new = v.read(&e, MAX_FILE).unwrap();
            assert_eq!((new.len(), changes.len(), e.attr), (old.len(), 1, PROGRAM));
            // Built independently with the field at 0, the file is the same.
            assert!(new == cache(0, kinds));
            let i = kinds.iter().position(|k| *k == 1).unwrap();
            assert_eq!(hash, identities(&new)[i].hash, "the SHA-1 directory counts, wherever it is");
            let differ = (0..old.len()).filter(|i| old[*i] != new[*i]).collect::<Vec<_>>();
            assert!(differ[0] == 0x68 && differ[1] > 3 * PAGE && differ.len() <= 1 + kinds.len() * 32);
            assert_eq!(prefer_disk_libraries(&mut v, &mut changes).unwrap(), hash);
            assert_eq!(changes.len(), 1, "nothing to do the second time");
        }
    }
    #[test]
    fn unexpected_caches_are_refused() {
        let run = |c: &[u8]| prefer_disk_libraries(&mut volume(&[(CACHE, c)]), &mut Vec::new());
        let error = |c: &[u8]| match run(c) { Err(IoError::Host(m)) => m, other => panic!("{other:?}") };
        assert!(error(&cache(2, &[1])).contains("type is 2"));
        assert!(error(&cache(1 << 32, &[1])).contains("type is 4294967296"));
        let mut c = cache(1, &[1]);
        c[14] = b'k';
        assert!(error(&c).contains("dyld_v1  armv7k"));
        let mut c = cache(1, &[1]);
        c[0x200] ^= 1;
        assert!(error(&c).contains("does not match its hash"));
        let mut c = cache(1, &[1]);
        c[0x30] = 0xff;
        c[0x31] = 0xff;
        assert!(run(&c).is_err());
        assert!(run(&cache(1, &[1])[..0x60]).is_err());
    }

    const FSTAB_TEXT: &[u8] = b"/dev/disk0s1 / hfs ro 0 1\n/dev/disk0s2 /private/var hfs rw,nosuid,nodev 0 2\n";
    struct Setup { system: Arc<Mem>, data: Arc<Mem>, kernel: Vec<u8>, ramdisk: Arc<dyn ReadAt>, spare: Vec<CdHash> }
    fn setup() -> Setup {
        let (tool, a) = signed(1, "com.apple.tool");
        let (hidden, b) = signed(2, "com.apple.hidden");
        let (restore, c) = signed(3, "com.apple.restore");
        let cache = cache(1, &[1]);
        let more: Vec<_> = (20..26).map(|i| (format!("/bin/{i}"), signed(i, "com.apple.more"))).collect();
        let mut files: Vec<(&str, &[u8])> = more.iter().map(|(p, f)| (p.as_str(), &f.0[..])).collect();
        files.extend([(FSTAB, FSTAB_TEXT), ("/usr/libexec/tool", &tool), ("/usr/lib/hidden", &hidden), (CACHE, &cache)]);
        let mut v = volume(&files);
        v.set_attr("/usr/lib/hidden", PLAIN).unwrap();
        for d in ["/private/var", "/private/var/db", "/private/var/db/com.apple.xpc.launchd"] { v.mkdir(d, DIR).unwrap() }
        v.mkdir("/private/var/mobile", Attr { mode: 0o711, uid: 501, gid: 501 }).unwrap();
        v.write_file("/private/var/mobile/.forward", b"/dev/null\n", Attr { mode: 0o444, uid: 501, gid: 501 }).unwrap();
        v.symlink("/private/var/link", "db", DIR).unwrap();
        v.commit().unwrap();
        let mut r = volume(&[("/bin/restore", &restore)]);
        r.commit().unwrap();
        let known: Vec<CdHash> = more.iter().map(|m| m.1.1).chain([a, b, c, identities(&cache)[0].hash]).collect();
        let kernel = kernel(&known);
        let spare = TrustCache::find(&kernel).unwrap().hashes(&kernel).into_iter().filter(|h| !known.contains(h)).collect();
        Setup { system: Mem::new(v.device().bytes()), data: Mem::new(vec![0; 40 << 20]), kernel, ramdisk: Mem::new(r.device().bytes()), spare }
    }
    fn options<'a>(files: &'a [GuestFile<'a>]) -> Options<'a> { Options { disk: 1, files, disabled: &DISABLED, uuid: *b"abcdefgh", now: NOW, protected: true, activated: false, timezone: None, cydia: None, writable: false } }
    #[test]
    fn the_root_is_writable_only_as_long_as_it_is_asked_for() {
        let s = setup();
        let go = |writable| {
            let mut p = prepare(s.system.clone(), s.data.clone(), &s.kernel, &[s.ramdisk.clone()], &Options { writable, ..options(&[]) }).unwrap();
            p.commit().unwrap();
            fsck_bytes(&s.system.bytes());
            let mut v = Volume::open(s.system.clone(), NOW).unwrap();
            let e = v.stat(FSTAB).unwrap().unwrap();
            (p.changes.iter().any(|c| c.path == FSTAB), String::from_utf8(v.read(&e, 1000).unwrap()).unwrap())
        };
        let text = |mode| format!("/dev/disk1s1 / hfs {mode} 0 1\n/dev/disk1s2 /private/var hfs rw,nosuid,nodev 0 2\n");
        for (writable, changed, mode) in [(true, true, "rw"), (true, false, "rw"), (false, true, "ro"), (false, false, "ro")] {
            assert_eq!(go(writable), (changed, text(mode)));
            assert_eq!(root_is_writable(s.system.clone(), NOW).unwrap(), writable);
        }
    }
    fn places(changes: &[Change]) -> Vec<(Place, &str)> { changes.iter().map(|c| (c.place, c.path.as_str())).collect() }

    #[test]
    fn preparing_edits_only_what_it_lists_and_only_on_commit() {
        let s = setup();
        let lib = image(9);
        let files = [GuestFile::opengles(&lib), GuestFile::first_boot(&lib)];
        let ramdisks = [s.ramdisk.clone()];
        let before = (s.system.bytes(), s.data.bytes());
        let mut p = prepare(s.system.clone(), s.data.clone(), &s.kernel, &ramdisks, &options(&files)).unwrap();
        assert!(before == (s.system.bytes(), s.data.bytes()), "a dry run writes nothing");
        let gl = "/System/Library/Frameworks/OpenGLES.framework";
        assert_eq!(places(&p.changes), [
            (Place::System, FSTAB), (Place::System, "/System/Library/Frameworks"), (Place::System, gl), (Place::System, files[0].path),
            (Place::System, files[1].path), (Place::System, CACHE), (Place::Data, "/"), (Place::Data, DISABLED_PLIST), (Place::Data, "/"), (Place::KernelMemory, "trust cache at file offset 0x3002"),
        ]);
        assert_eq!((p.trust.add.len(), p.trust.retire.len()), (3, 3));
        assert!(p.trust.retire.iter().all(|h| s.spare.contains(h)), "only entries nothing uses are given up");
        p.commit().unwrap();
        fsck_bytes(&s.system.bytes());
        fsck_bytes(&s.data.bytes());

        let mut data = Volume::open(s.data.clone(), NOW).unwrap();
        let e = data.stat("/mobile/.forward").unwrap().unwrap();
        assert_eq!((data.read(&e, 100).unwrap(), e.attr), (b"/dev/null\n".to_vec(), Attr { mode: 0o444, uid: 501, gid: 501 }));
        assert_eq!(data.stat("/mobile").unwrap().unwrap().attr, Attr { mode: 0o711, uid: 501, gid: 501 });
        assert_eq!(data.stat("/link").unwrap().unwrap().kind, Kind::Symlink);
        assert_eq!(data.stat(DISABLED_PLIST).unwrap().unwrap().attr, ROOT_FILE);
        let mut system = Volume::open(s.system.clone(), NOW).unwrap();
        let mut kernel = s.kernel.clone();
        p.trust.apply(&mut kernel).unwrap();
        for path in ["/usr/libexec/tool", "/usr/lib/hidden", files[0].path, files[1].path, CACHE] {
            let e = system.stat(path).unwrap().unwrap();
            for i in identities_of(&mut system, &e).unwrap() { assert!(trusted(&kernel, &i.hash), "{path}") }
        }

        let again = prepare(s.system.clone(), s.data.clone(), &s.kernel, &ramdisks, &options(&files)).unwrap();
        assert_eq!(places(&again.changes), [(Place::KernelMemory, "trust cache at file offset 0x3002")]);
        assert_eq!(again.trust, p.trust);

        // A newer build of our own file may replace the old one.
        let newer = image(10);
        let again = prepare(s.system.clone(), s.data.clone(), &s.kernel, &ramdisks, &options(&[GuestFile::first_boot(&newer)])).unwrap();
        assert_eq!(places(&again.changes)[0], (Place::System, "/usr/libexec/HorizonSetup"));
    }
    #[test]
    fn files_of_the_image_are_never_replaced() {
        let s = setup();
        let lib = image(9);
        let run = |f: GuestFile| prepare(s.system.clone(), s.data.clone(), &s.kernel, &[s.ramdisk.clone()], &options(&[f])).map(|_| ());
        let refused = |r: Result<()>| matches!(r, Err(IoError::Host(m)) if m.contains("will not be replaced"));
        let as_tool = Some(Signing { identifier: "com.apple.tool", entitlements: None });
        for path in ["/usr/libexec/tool", FSTAB, "/usr/libexec"] { assert!(refused(run(GuestFile { path, data: &lib, attr: PROGRAM, sign: as_tool }))) }
        assert!(refused(run(GuestFile { path: "/usr/libexec/tool", data: b"text", attr: PROGRAM, sign: None })));
        // The helper's path being taken by someone else is an error too, whatever the file is.
        let mut v = Volume::open(s.system.clone(), NOW).unwrap();
        v.write_file("/usr/libexec/HorizonSetup", &signed(4, "other").0, PROGRAM).unwrap();
        v.commit().unwrap();
        assert!(refused(run(GuestFile::first_boot(&lib))));
    }
    /// A binary property list as the guest writes it: one dictionary of strings, data and a dictionary.
    fn guest_answers(build: &str, slots: usize, answer: Option<u8>) -> Vec<u8> {
        let mut data = vec![7; 8 * slots];
        data.extend(vec![1; slots]);
        if slots > SHOULD_HACTIVATE {
            data[8 * SHOULD_HACTIVATE..][..8].fill(0);
            data[8 * SHOULD_HACTIVATE] = answer.unwrap_or(0);
            data[8 * slots + SHOULD_HACTIVATE] = answer.is_some() as u8;
        }
        let object = |mark: u8, b: &[u8]| if b.len() < 15 { [&[mark | b.len() as u8], b].concat() } else { [&[mark | 15, 0x11], &(b.len() as u16).to_be_bytes()[..], b].concat() };
        let text = |t: &str| object(0x50, t.as_bytes());
        let objects = [
            vec![0xd4, 1, 2, 3, 4, 5, 6, 7, 8], text("CacheUUID"), text("CacheExtra"), text("CacheVersion"), text("CacheData"),
            text(ANSWERS_UUID), vec![0xd0], text(build), object(0x40, &data),
        ];
        let (mut file, mut table) = (b"bplist00".to_vec(), Vec::new());
        for o in objects { table.extend((file.len() as u16).to_be_bytes()); file.extend(o) }
        let at = file.len() as u64;
        file.extend(table);
        file.extend([0, 0, 0, 0, 0, 0, 2, 1]);
        for v in [9, 0, at] { file.extend(v.to_be_bytes()) }
        file
    }
    fn tar_entry(out: &mut Vec<u8>, path: &str, kind: Kind, data: &[u8], attr: Attr, target: Option<&str>) {
        let (prefix, name) = if path.len() > 100 {
            let at = path[..path.len().min(156)].rfind('/').unwrap();
            (&path[..at], &path[at + 1..])
        } else { ("", path) };
        let mut h = [0u8; 512];
        let put = |h: &mut [u8; 512], at, bytes: &[u8]| h[at..at + bytes.len()].copy_from_slice(bytes);
        let number = |h: &mut [u8; 512], at, len: usize, n: u64| put(h, at, format!("{:0width$o}\0", n, width = len - 1).as_bytes());
        put(&mut h, 0, name.as_bytes());
        number(&mut h, 100, 8, attr.mode as u64);
        number(&mut h, 108, 8, attr.uid as u64);
        number(&mut h, 116, 8, attr.gid as u64);
        number(&mut h, 124, 12, data.len() as u64);
        number(&mut h, 136, 12, 0);
        h[148..156].fill(b' ');
        h[156] = match kind { Kind::File => b'0', Kind::Directory => b'5', Kind::Symlink => b'2', Kind::Other => panic!() };
        put(&mut h, 157, target.unwrap_or("").as_bytes());
        put(&mut h, 257, b"ustar\00000");
        put(&mut h, 265, b"root");
        put(&mut h, 297, b"wheel");
        put(&mut h, 345, prefix.as_bytes());
        let sum: u64 = h.iter().map(|b| *b as u64).sum();
        put(&mut h, 148, format!("{sum:06o}\0 ").as_bytes());
        out.extend(h);
        out.extend(data);
        out.resize(out.len().next_multiple_of(512), 0);
    }

    /// A copy of hfs's journal fixture: `new`'s changes to `old` exist only in the journal.
    fn journaled(old: &[u8], new: &[u8], parts: u32) -> Vec<u8> {
        const SECTOR: usize = 512;
        const LIST: usize = 4096;
        let g32 = |b: &[u8], at| u32::from_be_bytes(b[at..at + 4].try_into().unwrap()) as usize;
        let g64 = |b: &[u8], at| u64::from_be_bytes(b[at..at + 8].try_into().unwrap()) as usize;
        let sum = |data: &[u8]| !data.iter().fold(0u32, |c, b| c << 8 ^ c.wrapping_add(*b as u32));
        let mut b = old.to_vec();
        let info = g32(old, 1024 + 12) * 4096;
        b[info..info + 4].copy_from_slice(&1u32.to_be_bytes());
        let (base, size) = (g64(old, info + 36), g64(old, info + 44));
        let ring = |at: usize| base + if at >= size { at - size + SECTOR } else { at };
        let changed: Vec<usize> = (0..old.len() / SECTOR).filter(|n| old[n * SECTOR..][..SECTOR] != new[n * SECTOR..][..SECTOR]).collect();
        let (mut at, mut end) = (SECTOR, SECTOR);
        for (i, part) in changed.chunks(changed.len().div_ceil(parts as usize)).enumerate() {
            let mut list = vec![0; LIST];
            let used = LIST + part.len() * SECTOR;
            let put = |list: &mut [u8], at, v: u32| list[at..at + 4].copy_from_slice(&v.to_le_bytes());
            put(&mut list, 0, (part.len() as u32 + 1) << 16 | 255);
            put(&mut list, 4, used as u32);
            put(&mut list, 12, 3);
            put(&mut list, 28, 100 + i as u32);
            let mut body: Vec<u8> = Vec::new();
            for (k, n) in part.iter().enumerate() {
                let data = &new[n * SECTOR..][..SECTOR];
                for (o, v) in [(16, *n as u32), (24, 512), (28, sum(data))] { put(&mut list, 16 * (k + 1) + o, v) }
                body.extend(data);
            }
            let checksum = sum(&list[..32]);
            put(&mut list, 8, checksum);
            list.extend(body);
            for (k, s) in list.chunks(SECTOR).enumerate() { let to = ring(at + k * SECTOR); b[to..to + SECTOR].copy_from_slice(s) }
            at = ring(at + used) - base;
            end = at;
        }
        let mut head = vec![0; SECTOR];
        head[..8].copy_from_slice(b"xLNJ\x78\x56\x34\x12");
        for (o, v) in [(8, SECTOR), (16, end), (24, size)] { head[o..o + 8].copy_from_slice(&(v as u64).to_le_bytes()) }
        for (o, v) in [(32, LIST as u32), (40, SECTOR as u32), (44, 99 + parts)] { head[o..o + 4].copy_from_slice(&v.to_le_bytes()) }
        let checksum = sum(&head[..44]);
        head[36..40].copy_from_slice(&checksum.to_le_bytes());
        b[base..base + SECTOR].copy_from_slice(&head);
        b
    }

    #[test]
    fn system_journal_is_recovered_or_refused_without_writes() {
        let s = setup();
        let old = s.system.bytes();
        let mut v = Volume::open(s.system.clone(), NOW).unwrap();
        v.write_file("/usr/lib/journal-kept", b"from journal", PLAIN).unwrap();
        v.commit().unwrap();
        let dirty = journaled(&old, &v.device().bytes(), 2);
        let dev = Mem::new(dirty.clone());
        let mut p = prepare(dev.clone(), s.data.clone(), &s.kernel, &[s.ramdisk.clone()], &options(&[])).unwrap();
        p.commit().unwrap();
        let mut v = Volume::open(dev.clone(), NOW).unwrap();
        let kept = v.stat("/usr/lib/journal-kept").unwrap().unwrap();
        assert_eq!(v.read(&kept, 100).unwrap(), b"from journal");
        fsck_bytes(&dev.bytes());

        let info = u32::from_be_bytes(dirty[1024 + 12..1024 + 16].try_into().unwrap()) as usize * 4096;
        let base = u64::from_be_bytes(dirty[info + 36..info + 44].try_into().unwrap()) as usize;
        let mut damaged = dirty;
        damaged[base] ^= 0x40;
        let dev = Mem::new(damaged.clone());
        let result = prepare(dev.clone(), s.data.clone(), &s.kernel, &[s.ramdisk.clone()], &options(&[]));
        assert!(matches!(result, Err(IoError::Host(m)) if m.contains("system volume cannot be updated")));
        assert_eq!(dev.bytes(), damaged, "a damaged journal is left byte for byte unchanged");
    }

    #[test]
    fn substrate_from_an_older_archive_is_finished_once() {
        let mut v = volume(&[(SUBSTRATE[0], b"#!/bin/bash\n")]);
        let mut changes = Vec::new();
        for _ in 0..2 { finish_substrate(&mut v, &mut changes).unwrap() }
        let link = v.stat(SUBSTRATE[1]).unwrap().unwrap();
        assert_eq!((link.kind, v.read(&link, 100).unwrap()), (Kind::Symlink, SUBSTRATE[0].as_bytes().to_vec()));
        assert_eq!(changes.iter().filter(|c| c.path == SUBSTRATE[1]).count(), 1);
    }
    #[test]
    fn an_update_adds_our_files_and_leaves_the_packages_to_dpkg() {
        let s = setup();
        let ramdisks = [s.ramdisk.clone()];
        let programs = |tag| signed(tag, "tool");
        let link = Attr { mode: 0o777, uid: 0, gid: 0 };
        // The archive before there were boot hooks: with Substrate, and without them.
        let archive = |new: bool| {
            let (app, _) = sign(&image(31), &Signing { identifier: "MobileCydia", entitlements: Some("<plist><dict><key>a</key><true/></dict></plist>") }).unwrap();
            let mut fat = Vec::new();
            for value in [0xcafe_babe, 1, 12, 6, 28, app.len() as u32, 0] { fat.extend(value.to_be_bytes()) }
            fat.extend(app);
            let mut out = Vec::new();
            let mut add = |path: &str, kind, data: &[u8], attr, target| tar_entry(&mut out, path, kind, data, attr, target);
            add(&CYDIA[1..], Kind::File, &fat, PROGRAM, None);
            for name in ["removed", "upgraded"] {
                add(&format!("./usr/bin/{name}"), Kind::File, &programs(40).0, PROGRAM, None);
                add(&format!("./etc/{name}.conf"), Kind::File, b"settings", PLAIN, None);
                add(&format!("var/lib/dpkg/info/{name}.list"), Kind::File, format!("/.\n/usr/\n/usr/bin/{name}\n/etc/{name}.conf\n").as_bytes(), PLAIN, None);
            }
            if new {
                add("usr/libexec/rtbuddyd", Kind::File, &image(32), PROGRAM, None);
                add("bin/launchctl", Kind::Symlink, b"", link, Some(BOOT_HOOKS));
                add("etc/rc.d/", Kind::Directory, b"", ROOT_DIR, None);
            } else {
                add("./usr/libexec/substrate", Kind::File, b"#!/bin/bash\n", PROGRAM, None);
                add("./usr/lib/libsubstrate.dylib", Kind::File, &programs(41).0, PROGRAM, None);
                add("var/lib/dpkg/info/mobilesubstrate.list", Kind::File, b"/usr/libexec/substrate\n/usr/lib/libsubstrate.dylib\n", PLAIN, None);
            }
            add("var/lib/dpkg/status", Kind::File, if new { b"new" } else { b"old" }, PLAIN, None);
            out.resize(out.len() + 1024, 0);
            out
        };
        let start = |archive: &[u8]| {
            let mut p = prepare(s.system.clone(), s.data.clone(), &s.kernel, &ramdisks, &Options { cydia: Some(archive), ..options(&[]) }).unwrap();
            p.commit().unwrap();
            fsck_bytes(&s.system.bytes());
            fsck_bytes(&s.data.bytes());
            p
        };
        let old = start(&archive(false));
        assert!(old.trust.add.contains(&programs(40).1) && !old.changes.iter().any(|c| c.path == BOOT_HOOKS));

        // What dpkg does when the user removes the one package and upgrades the other.
        let (mut system, mut data) = (Volume::open(s.system.clone(), NOW).unwrap(), Volume::open(s.data.clone(), NOW).unwrap());
        for path in ["/usr/bin/removed", "/private/etc/removed.conf"] { let e = system.stat(path).unwrap().unwrap(); system.remove(&e).unwrap() }
        let e = data.stat("/lib/dpkg/info/removed.list").unwrap().unwrap();
        data.remove(&e).unwrap();
        system.write_file("/usr/bin/upgraded", &programs(42).0, PROGRAM).unwrap();
        system.write_file("/usr/lib/tweak.dylib", &programs(43).0, PROGRAM).unwrap();
        data.write_file("/lib/dpkg/info/upgraded.list", b"/usr/bin/upgraded\n", PLAIN).unwrap();
        data.write_file("/lib/dpkg/status", b"of the user", PLAIN).unwrap();
        system.commit().unwrap();
        data.commit().unwrap();

        let p = start(&archive(true));
        let (mut system, mut data) = (Volume::open(s.system.clone(), NOW).unwrap(), Volume::open(s.data.clone(), NOW).unwrap());
        let mut read = |path: &str| { let e = system.stat(path).unwrap()?; Some(if e.kind == Kind::Directory { Vec::new() } else { system.read(&e, MAX_FILE).unwrap() }) };
        assert_eq!((read("/usr/bin/removed"), read("/private/etc/removed.conf")), (None, None), "a removed package stays removed");
        assert_eq!(read("/usr/bin/upgraded").unwrap(), programs(42).0, "an upgraded package is not taken back");
        assert_eq!(read("/usr/lib/libsubstrate.dylib").unwrap(), programs(41).0, "Substrate stays, although the archive has none now");
        assert_eq!(read(SUBSTRATE[1]).unwrap(), SUBSTRATE[0].as_bytes());
        assert_eq!(read("/bin/launchctl").unwrap(), BOOT_HOOKS.as_bytes());
        assert!(read(BOOT_HOOKS).is_some() && read("/private/etc/rc.d").is_some());
        for tag in [41, 42, 43] { assert!(p.trust.add.contains(&programs(tag).1), "installed programs stay trusted") }
        let mut read = |path: &str| { let e = data.stat(path).unwrap()?; Some(data.read(&e, MAX_FILE).unwrap()) };
        assert_eq!(read("/lib/dpkg/status").unwrap(), b"of the user");
        assert_eq!(read("/lib/dpkg/info/upgraded.list").unwrap(), b"/usr/bin/upgraded\n");
        assert!(read("/lib/dpkg/info/removed.list").is_none() && read("/lib/dpkg/info/mobilesubstrate.list").is_some());
    }
    #[test]
    fn cydia_is_opt_in_and_preserves_package_metadata() {
        let s = setup();
        let ramdisks = [s.ramdisk.clone()];
        let (cydo, hash) = signed(30, "org.saurik.cydo");
        let (armv6, _) = sign(&image(31), &Signing { identifier: "MobileCydia", entitlements: Some("<plist><dict><key>original</key><true/></dict></plist>") }).unwrap();
        let mut cydia_file = Vec::new();
        for value in [0xcafe_babe, 1, 12, 6, 28, armv6.len() as u32, 0] { cydia_file.extend(value.to_be_bytes()) }
        cydia_file.extend(armv6);
        let setuid = Attr { mode: 0o6755, uid: 0, gid: 0 };
        let long = format!("var/lib/dpkg/info/{}.list", "x".repeat(90));
        let mut archive = Vec::new();
        tar_entry(&mut archive, CYDIA, Kind::File, &cydia_file, PROGRAM, None);
        tar_entry(&mut archive, "./usr/libexec/cydia/cydo", Kind::File, &cydo, setuid, None);
        tar_entry(&mut archive, "./usr/lib/cydia-link", Kind::Symlink, b"", Attr { mode: 0o777, uid: 0, gid: 0 }, Some("../libexec/cydia/cydo"));
        tar_entry(&mut archive, "var/mobile/from-cydia", Kind::File, b"data", Attr { mode: 0o640, uid: 501, gid: 501 }, None);
        tar_entry(&mut archive, "var/lib/dpkg/status", Kind::File, b"original status", PLAIN, None);
        tar_entry(&mut archive, &long, Kind::File, b"/usr/libexec/cydia/cydo\n", PLAIN, None);
        tar_entry(&mut archive, "etc/cydia.conf", Kind::File, b"configuration", PLAIN, None);
        tar_entry(&mut archive, "usr/libexec/rtbuddyd", Kind::File, &image(32), PROGRAM, None);
        tar_entry(&mut archive, "usr/libexec/tool", Kind::File, b"replacement", PROGRAM, None);
        archive.resize(archive.len() + 1024, 0);

        let mut p = prepare(s.system.clone(), s.data.clone(), &s.kernel, &ramdisks, &Options { cydia: Some(&archive), ..options(&[]) }).unwrap();
        assert!(p.trust.add.contains(&hash));
        assert!(p.changes.iter().any(|c| c.path == "/usr/libexec/tool" && c.what.contains("left unchanged")));
        p.commit().unwrap();
        fsck_bytes(&s.system.bytes());
        fsck_bytes(&s.data.bytes());

        let mut system = Volume::open(s.system.clone(), NOW).unwrap();
        let app = system.stat(CYDIA).unwrap().unwrap();
        let app_bytes = system.read(&app, MAX_FILE).unwrap();
        assert!(app_bytes.windows(b"com.apple.private.security.no-container".len()).any(|w| w == b"com.apple.private.security.no-container"));
        let app_hash = identities(&app_bytes)[0].hash;
        assert!(p.trust.add.contains(&app_hash));
        let installed = system.stat("/usr/libexec/cydia/cydo").unwrap().unwrap();
        assert_eq!(installed.attr, setuid);
        assert_eq!(system.read(&installed, MAX_FILE).unwrap(), cydo);
        let link = system.stat("/usr/lib/cydia-link").unwrap().unwrap();
        assert_eq!((link.kind, system.read(&link, 100).unwrap()), (Kind::Symlink, b"../libexec/cydia/cydo".to_vec()));
        let hooks = system.stat(BOOT_HOOKS).unwrap().unwrap();
        let hooks = system.read(&hooks, MAX_FILE).unwrap();
        let id = &identities(&hooks)[0];
        assert_eq!(id.name, "com.apple.rtbuddyd", "launchd shuts the phone down if a boot task has another name");
        assert!(p.trust.add.contains(&id.hash) && hooks.windows(19).any(|w| w == b"task_for_pid-allow<"));
        assert!(system.stat(SUBSTRATE[1]).unwrap().is_none(), "there is no Substrate");
        let old = system.stat("/usr/libexec/tool").unwrap().unwrap();
        assert_ne!(system.read(&old, MAX_FILE).unwrap(), b"replacement");
        assert_eq!(system.stat("/private/etc/cydia.conf").unwrap().unwrap().attr, PLAIN);
        let mut data = Volume::open(s.data.clone(), NOW).unwrap();
        let mobile = data.stat("/mobile/from-cydia").unwrap().unwrap();
        assert_eq!((mobile.attr, data.read(&mobile, 100).unwrap()), (Attr { mode: 0o640, uid: 501, gid: 501 }, b"data".to_vec()));
        assert!(data.stat(&long.replacen("var/", "/", 1)).unwrap().is_some(), "ustar prefix field");
        let settings = data.stat(SPRINGBOARD).unwrap().unwrap();
        assert!(String::from_utf8(data.read(&settings, 4096).unwrap()).unwrap().contains("com.saurik.Cydia"));
        let disabled = data.stat(DISABLED_PLIST).unwrap().unwrap();
        assert!(String::from_utf8(data.read(&disabled, 4096).unwrap()).unwrap().contains("<key>com.saurik.Cydia.Startup</key>\n\t<true/>"));
        data.write_file("/lib/dpkg/status", b"changed by Cydia", PLAIN).unwrap();
        data.commit().unwrap();

        let before = (s.system.bytes(), s.data.bytes());
        let mut again = prepare(s.system.clone(), s.data.clone(), &s.kernel, &ramdisks, &Options { cydia: Some(&archive), ..options(&[]) }).unwrap();
        assert!(!again.changes.iter().any(|c| c.path.contains("cydo") || c.path.contains("from-cydia") || c.path.contains("cydia.conf")));
        assert!(again.notes.is_empty(), "expected conflicts do not force another preparation");
        again.commit().unwrap();
        assert_eq!(before, (s.system.bytes(), s.data.bytes()), "a second installation changes nothing");
        let mut data = Volume::open(s.data.clone(), NOW).unwrap();
        let status = data.stat("/lib/dpkg/status").unwrap().unwrap();
        assert_eq!(data.read(&status, 100).unwrap(), b"changed by Cydia");
        let without_bundle = prepare(s.system.clone(), s.data.clone(), &s.kernel, &ramdisks, &options(&[])).unwrap();
        assert!(without_bundle.trust.add.contains(&app_hash), "the installed app stays trusted without the bundle");

        let plain = setup();
        let mut without = prepare(plain.system.clone(), plain.data.clone(), &plain.kernel, &[plain.ramdisk.clone()], &options(&[])).unwrap();
        without.commit().unwrap();
        let mut system = Volume::open(plain.system.clone(), NOW).unwrap();
        assert!(!without.changes.iter().any(|c| c.path.contains("Cydia") || c.path.contains("cydo")));
        assert!(system.stat("/usr/libexec/cydia/cydo").unwrap().is_none() && system.stat(BOOT_HOOKS).unwrap().is_none());
    }

    #[test]
    fn only_the_time_zone_of_the_image_is_replaced() {
        let s = setup();
        let mut v = Volume::open(s.system.clone(), NOW).unwrap();
        for (path, zones) in [("/private/var/db/timezone", false), (ZONES, true)] {
            for (i, _) in path.match_indices('/').skip(1) { if v.stat(&path[..i]).unwrap().is_none() { v.mkdir(&path[..i], DIR).unwrap() } }
            v.mkdir(path, DIR).unwrap();
            if zones { v.mkdir(&format!("{path}/Europe"), DIR).unwrap(); v.write_file(&format!("{path}/Europe/Berlin"), b"TZif", PLAIN).unwrap() }
        }
        v.symlink("/private/var/db/timezone/localtime", IMAGE_ZONE, PLAIN).unwrap();
        v.commit().unwrap();
        let system = Mem::new(v.device().bytes());
        let go = |zone| {
            let mut p = prepare(system.clone(), s.data.clone(), &s.kernel, &[s.ramdisk.clone()], &Options { timezone: Some(zone), ..options(&[]) }).unwrap();
            p.commit().unwrap();
            let mut v = p.data.unwrap();
            let e = v.stat(TIMEZONE).unwrap().unwrap();
            String::from_utf8(v.read(&e, 1024).unwrap()).unwrap()
        };
        for unknown in ["Mars/Base", "", "../Europe/Berlin", "Europe"] { assert_eq!(go(unknown), IMAGE_ZONE, "{unknown:?}") }
        assert_eq!(go("Europe/Berlin"), "/var/db/timezone/zoneinfo/Europe/Berlin");
        assert_eq!(go("US/Pacific"), "/var/db/timezone/zoneinfo/Europe/Berlin", "a zone that is set stays");
        fsck_bytes(&s.data.bytes());
    }
    #[test]
    fn activation_is_one_answer_and_only_on_request() {
        let s = setup();
        let ramdisks = [s.ramdisk.clone()];
        let go = |data: Arc<Mem>, activated| prepare(s.system.clone(), data, &s.kernel, &ramdisks, &Options { activated, ..options(&[]) }).unwrap();
        let listed = |p: &Prepared<Mem, Mem>| p.changes.iter().filter(|c| c.path == ANSWERS).count();
        let disk = |file: Option<&[u8]>| {
            let mut p = go(Mem::new(vec![0; 40 << 20]), false);
            assert_eq!(listed(&p), 0, "off unless asked for");
            if let (Some(file), Some(v)) = (file, &mut p.data) {
                for (i, _) in ANSWERS.match_indices('/').skip(1) { v.mkdir(&ANSWERS[..i], DIR).unwrap() }
                v.write_file(ANSWERS, file, PLAIN).unwrap();
            }
            p.commit().unwrap();
            p.data.unwrap().device().clone()
        };
        let read = |d: &Arc<Recovered<Mem>>| { let mut v = Volume::open(d.clone(), NOW).unwrap(); let e = v.stat(ANSWERS).unwrap().unwrap(); (v.read(&e, 1 << 20).unwrap(), e.attr) };
        let raw = |d: &Arc<Recovered<Mem>>| { let mut b = vec![0; d.len() as usize]; d.read_at(0, &mut b).unwrap(); Mem::new(b) };

        for old in [Some(0), None, Some(1)] {
            let d = disk(Some(&guest_answers(ANSWERS_BUILD, SLOTS, old)));
            let mut p = go(raw(&d), true);
            assert_eq!(listed(&p), (old != Some(1)) as usize);
            p.commit().unwrap();
            let after = p.data.unwrap().device().clone();
            assert!(read(&after) == (guest_answers(ANSWERS_BUILD, SLOTS, Some(1)), PLAIN), "nothing else in the file changes");
            assert_eq!(listed(&go(raw(&after), true)), 0, "nothing to do the second time");
            fsck_bytes(&raw(&after).bytes());
        }
        // A volume that has not booted yet gets a file of its own.
        let mut p = go(Mem::new(vec![0; 40 << 20]), true);
        assert_eq!(listed(&p), 1);
        p.commit().unwrap();
        let fresh = p.data.unwrap().device().clone();
        assert_eq!(read(&fresh), (first_answers().into_bytes(), Attr { mode: 0o644, uid: 501, gid: 501 }));
        fsck_bytes(&raw(&fresh).bytes());
        assert_eq!(listed(&go(raw(&fresh), true)), 0);

        let good = guest_answers(ANSWERS_BUILD, SLOTS, Some(0));
        for bad in [guest_answers("14G60", SLOTS, Some(0)), guest_answers(ANSWERS_BUILD, SLOTS - 1, Some(0)), good[..good.len() - 1].to_vec(), b"text".to_vec()] {
            let d = disk(Some(&bad));
            let p = go(raw(&d), true);
            assert_eq!((listed(&p), p.notes.len()), (0, 1), "an unknown file is left alone");
        }
        // Opened by a host that does not ask for it, a marked volume stays as it is.
        let d = disk(Some(&guest_answers(ANSWERS_BUILD, SLOTS, Some(1))));
        let mut p = go(raw(&d), false);
        // Only the folders that this test has just made are not readable early yet.
        assert_eq!(p.changes.iter().filter(|c| c.place == Place::Data).map(|c| c.path.as_str()).collect::<Vec<_>>(), ["/"]);
        p.commit().unwrap();
        assert!(read(p.data.unwrap().device()).0 == guest_answers(ANSWERS_BUILD, SLOTS, Some(1)));
        for i in 0..good.len() { let mut b = good.clone(); b[i] ^= 0x91; let _ = answers_at(&b); }
    }
    #[test]
    fn only_drawings_are_dropped() {
        assert_eq!(drop_drawings(Mem::new(vec![0; 1 << 20]), NOW), Ok(0), "no volume yet");
        let drawn = [format!("{}/shared-(-2:0).cpbitmap", DRAWN[0]), format!("{}/com.apple.Preferences/a/b.png", DRAWN[1]), THUMBNAIL.to_string()];
        let source = "/mobile/Library/SpringBoard/LockBackground.cpbitmap";
        let mut v = crate::storage::hfs::tests::format(40 << 20);
        assert_eq!(drop_drawings(v.device().clone(), NOW), Ok(0), "no folder yet");
        for path in drawn.iter().map(String::as_str).chain([source]) {
            for (i, _) in path.match_indices('/').skip(1) { if v.stat(&path[..i]).unwrap().is_none() { v.mkdir(&path[..i], DIR).unwrap() } }
            v.write_file(path, &[1; 5000], PLAIN).unwrap();
        }
        v.commit().unwrap();
        assert_eq!(drop_drawings(v.device().clone(), NOW), Ok(3));
        assert_eq!(drop_drawings(v.device().clone(), NOW), Ok(0));
        let mut v = Volume::open(v.device().clone(), NOW).unwrap();
        assert!(drawn.iter().all(|p| v.stat(p).unwrap().is_none()));
        assert!([DRAWN[0], source].iter().all(|p| v.stat(p).unwrap().is_some()));
    }

    #[test]
    fn base64_is_padded() {
        assert_eq!(["", "f", "fo", "foo", "foob"].map(|t| base64(t.as_bytes())), ["", "Zg==", "Zm8=", "Zm9v", "Zm9vYg=="]);
    }
    #[test]
    fn preparation_stops_when_something_does_not_fit() {
        let s = setup();
        let go = |kernel: &[u8], ramdisks: &[Arc<dyn ReadAt>], data: Arc<Mem>| prepare(s.system.clone(), data, kernel, ramdisks, &options(&[]));
        assert!(go(&s.kernel, &[], s.data.clone()).is_err(), "no ramdisk, so unused entries are unknown");
        assert!(go(&kernel(&[]), &[s.ramdisk.clone()], s.data.clone()).is_err(), "a kernel that does not know the programs");
        let mut other = vec![0; 40 << 20];
        other[1024] = b'?';
        assert!(go(&s.kernel, &[s.ramdisk.clone()], Mem::new(other)).is_err(), "unknown data is not formatted over");

        // A volume with an unusable journal keeps its state; only a note is made.
        let mut p = go(&s.kernel, &[s.ramdisk.clone()], s.data.clone()).unwrap();
        p.commit().unwrap();
        let mut used = s.data.bytes();
        let journal = u32::from_be_bytes(*used[1024 + 12..].first_chunk().unwrap()) as usize * PAGE;
        used[journal + 3] = 1;
        let used = Mem::new(used);
        let p = go(&s.kernel, &[s.ramdisk.clone()], used).unwrap();
        assert_eq!((p.notes.len(), places(&p.changes).iter().filter(|c| c.0 == Place::Data).count()), (1, 0));

        // Interrupted while writing: refused afterwards, never half-used.
        let s = setup();
        s.system.fail_at.store(2, Relaxed);
        let mut p = prepare(s.system.clone(), s.data.clone(), &s.kernel, &[s.ramdisk.clone()], &options(&[])).unwrap();
        assert!(p.commit().is_err());
        assert!(matches!(prepare(s.system.clone(), s.data.clone(), &s.kernel, &[s.ramdisk.clone()], &options(&[])), Err(IoError::Corrupt(m)) if m.contains("half written")));
    }

    /// Lists every change for a real image without writing anything:
    /// `N42_IPSW=... cargo test --release -p n42-core dry_run -- --ignored --nocapture`
    #[test]
    #[ignore = "needs the user's restore image in N42_IPSW"]
    fn dry_run_on_the_users_image() {
        use super::super::{gpt, overlay::Zero, udif::Udif, zip::Zip};
        use crate::firmware::{img3, lzss};
        struct Host(std::sync::Mutex<std::fs::File>, u64);
        impl ReadAt for Host {
            fn len(&self) -> u64 { self.1 }
            fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<()> {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = self.0.lock().unwrap();
                f.seek(SeekFrom::Start(offset)).and_then(|_| f.read_exact(out)).map_err(|e| refuse(e.to_string()))
            }
        }
        let file = std::fs::File::open(std::env::var("N42_IPSW").expect("N42_IPSW")).unwrap();
        let len = file.metadata().unwrap().len();
        let zip = Zip::open(Arc::new(Host(file.into(), len))).unwrap();
        let member = |name: &str| zip.open_entry(zip.find(name).unwrap()).unwrap();
        let payload = |name: &str| { let b = member(name).read_all(64 << 20).unwrap(); img3::data(&b).unwrap().to_vec() };
        let kernel = lzss::decompress(&payload("kernelcache.release.iphone5")).unwrap();
        let ramdisks = ["058-75249-065.dmg", "058-75393-065.dmg"].map(|n| Mem::new(payload(n)) as Arc<dyn ReadAt>);
        let image = Arc::new(Udif::open(Arc::new(member("058-74968-065.dmg"))).unwrap());
        let table = gpt::Gpt::read(&*image).unwrap();
        let part = table.find_hfsx(&*image).unwrap();
        let system = Arc::new(gpt::SubRange::new(image.clone(), part.start, part.len).unwrap());
        let p = prepare(system, Arc::new(Zero(12 << 30)), &kernel, &ramdisks, &options(&[])).unwrap();
        for c in &p.changes { println!("{c}") }
        for n in &p.notes { println!("note: {n}") }
        assert_eq!(p.trust.add.len(), 1);
        assert_eq!(hex(&p.trust.add[0]), "b2485177f81e3999ea968bbc1c29803286708155");
    }
}
