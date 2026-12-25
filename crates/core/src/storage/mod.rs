//! Disk images: a read-only base streamed from the user's IPSW plus a writable overlay.
pub mod gpt;
pub mod hfs;
pub mod overlay;
pub mod prepare;
pub mod setup;
pub mod udif;
pub mod zip;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IoError {
    /// The bytes are being fetched; retry later.
    Pending,
    OutOfRange,
    Corrupt(&'static str),
    Host(String),
}
/// Random-access bytes. Implementations must be cheap to share between threads.
pub trait ReadAt: Send + Sync {
    fn len(&self) -> u64;
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError>;
}
pub trait WriteAt: ReadAt {
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<(), IoError>;
    fn flush(&self) -> Result<(), IoError>;
}
