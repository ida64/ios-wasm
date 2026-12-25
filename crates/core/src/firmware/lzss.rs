use super::{Error, Result, be32, bytes};
const HEADER: usize = 0x180;
const RING: usize = 4096;
const MAX_MATCH: usize = 18;
const MAX_OUTPUT: usize = 64 << 20;

/// Decompresses a `complzss` container and verifies its Adler-32.
pub fn decompress(d: &[u8]) -> Result<Vec<u8>> {
    if bytes(d, 0, 8)? != b"complzss" { return Err(Error("not a complzss container")) }
    let (sum, size) = (be32(d, 8)?, be32(d, 12)? as usize);
    if size > MAX_OUTPUT { return Err(Error("LZSS output too large")) }
    let src = bytes(d, HEADER, be32(d, 16)? as usize)?;
    let mut out = Vec::with_capacity(size);
    let mut ring = [b' '; RING];
    let (mut r, mut flags, mut it) = (RING - MAX_MATCH, 0u32, src.iter().copied());
    'outer: while out.len() < size {
        flags >>= 1;
        if flags & 0x100 == 0 { let Some(f) = it.next() else { break }; flags = f as u32 | 0xff00; }
        let Some(a) = it.next() else { break };
        if flags & 1 != 0 { out.push(a); ring[r] = a; r = (r + 1) % RING; continue }
        let Some(b) = it.next() else { break };
        let from = a as usize | (b as usize & 0xf0) << 4;
        for k in 0..(b as usize & 0xf) + 3 {
            if out.len() == size { break 'outer }
            let c = ring[(from + k) % RING];
            out.push(c); ring[r] = c; r = (r + 1) % RING;
        }
    }
    if out.len() != size { return Err(Error("truncated LZSS stream")) }
    if adler32(&out) != sum { return Err(Error("LZSS checksum mismatch")) }
    Ok(out)
}
fn adler32(d: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in d.chunks(5552) {
        for x in chunk { a += *x as u32; b += a }
        a %= 65521; b %= 65521;
    }
    b << 16 | a
}
