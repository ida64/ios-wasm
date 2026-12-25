//! Parsers for the user's restore image. All input is untrusted.
pub mod devicetree;
pub mod img3;
pub mod lzss;
pub mod macho;
pub mod patches;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub &'static str);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str(self.0) }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn bytes(d: &[u8], at: usize, len: usize) -> Result<&[u8]> {
    at.checked_add(len).and_then(|end| d.get(at..end)).ok_or(Error("truncated input"))
}
pub(crate) fn le32(d: &[u8], at: usize) -> Result<u32> { Ok(u32::from_le_bytes(bytes(d, at, 4)?.try_into().unwrap())) }
pub(crate) fn be32(d: &[u8], at: usize) -> Result<u32> { Ok(u32::from_be_bytes(bytes(d, at, 4)?.try_into().unwrap())) }
pub(crate) fn cstr(d: &[u8]) -> String {
    String::from_utf8_lossy(&d[..d.iter().position(|b| *b == 0).unwrap_or(d.len())]).into_owned()
}
