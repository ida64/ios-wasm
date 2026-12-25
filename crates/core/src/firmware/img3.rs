use super::{Error, Result, bytes, le32};
const HEADER: usize = 20;
const TAG_HEADER: usize = 12;

/// Returns the payload of the first tag named `tag` (as written in documentation, e.g. `b"DATA"`).
pub fn tag<'a>(img: &'a [u8], tag: &[u8; 4]) -> Result<Option<&'a [u8]>> {
    if bytes(img, 0, 4)? != b"3gmI" { return Err(Error("not an IMG3 file")) }
    let want = u32::from_be_bytes(*tag);
    let end = le32(img, 4)? as usize;
    let mut at = HEADER;
    while at < end {
        let total = le32(img, at + 4)? as usize;
        let len = le32(img, at + 8)? as usize;
        if total < TAG_HEADER || len > total - TAG_HEADER { return Err(Error("bad IMG3 tag length")) }
        if le32(img, at)? == want { return bytes(img, at + TAG_HEADER, len).map(Some) }
        at += total;
    }
    Ok(None)
}
pub fn data(img: &[u8]) -> Result<&[u8]> { tag(img, b"DATA")?.ok_or(Error("IMG3 has no DATA tag")) }
