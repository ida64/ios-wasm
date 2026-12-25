//! GUID partition tables, and byte-range views used for partitions and archive members.
use super::zip::crc32;
use super::{IoError, ReadAt, WriteAt};
use std::sync::Arc;

/// A window onto part of another image. Writable when the underlying image is.
pub struct SubRange<T: ?Sized = dyn ReadAt> {
    src: Arc<T>,
    start: u64,
    len: u64,
}

impl<T: ReadAt + ?Sized> SubRange<T> {
    pub fn new(src: Arc<T>, start: u64, len: u64) -> Result<Self, IoError> {
        match start.checked_add(len) {
            Some(end) if end <= src.len() => Ok(Self { src, start, len }),
            _ => Err(IoError::OutOfRange),
        }
    }
    fn locate(&self, offset: u64, len: usize) -> Result<u64, IoError> {
        check_range(self.len, offset, len)?;
        Ok(self.start + offset)
    }
}

impl<T: ReadAt + ?Sized> ReadAt for SubRange<T> {
    fn len(&self) -> u64 {
        self.len
    }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        self.src.read_at(self.locate(offset, out.len())?, out)
    }
}

impl<T: WriteAt + ?Sized> WriteAt for SubRange<T> {
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<(), IoError> {
        self.src.write_at(self.locate(offset, data.len())?, data)
    }
    fn flush(&self) -> Result<(), IoError> {
        self.src.flush()
    }
}

pub(super) fn check_range(total: u64, offset: u64, len: usize) -> Result<(), IoError> {
    match offset.checked_add(len as u64) {
        Some(end) if end <= total => Ok(()),
        _ => Err(IoError::OutOfRange),
    }
}

/// Apple_HFS (48465300-0000-11AA-AA11-00306543ECAC) in on-disk byte order. HFSX uses it too.
pub const TYPE_APPLE_HFS: [u8; 16] =
    [0x00, 0x53, 0x46, 0x48, 0, 0, 0xaa, 0x11, 0xaa, 0x11, 0x00, 0x30, 0x65, 0x43, 0xec, 0xac];

const MAX_TABLE_BYTES: u64 = 1 << 20;

/// One used entry; offsets and lengths are in bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Partition {
    pub type_guid: [u8; 16],
    pub unique_guid: [u8; 16],
    pub start: u64,
    pub len: u64,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gpt {
    pub sector_size: u32,
    pub partitions: Vec<Partition>,
}

impl Gpt {
    /// Reads the primary table, or the backup when the primary is damaged. Accepts 512 and
    /// 4096-byte sectors.
    pub fn read(disk: &dyn ReadAt) -> Result<Self, IoError> {
        let mut first_error = None;
        for sector in [512u64, 4096] {
            let Some(last) = (disk.len() / sector).checked_sub(1).filter(|&l| l >= 1) else { continue };
            for lba in [1, last] {
                match read_table(disk, sector, lba) {
                    Err(IoError::Corrupt(why)) => {
                        // "No signature here" says less than a specific fault found elsewhere.
                        if first_error.is_none_or(|e| e == NO_SIGNATURE) {
                            first_error = Some(why);
                        }
                    }
                    other => return other,
                }
            }
        }
        Err(IoError::Corrupt(first_error.unwrap_or(NO_SIGNATURE)))
    }

    /// The first partition whose contents are an HFSX volume.
    pub fn find_hfsx(&self, disk: &dyn ReadAt) -> Result<&Partition, IoError> {
        for p in self.partitions.iter().filter(|p| p.type_guid == TYPE_APPLE_HFS && p.len >= 1536) {
            let mut header = [0u8; 4];
            disk.read_at(p.start + 1024, &mut header)?;
            // Signature 'HX', version 5.
            if header == [b'H', b'X', 0, 5] {
                return Ok(p);
            }
        }
        Err(IoError::Corrupt("no HFSX partition"))
    }
}

const NO_SIGNATURE: &str = "GPT signature missing";

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn le64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn read_table(disk: &dyn ReadAt, sector: u64, lba: u64) -> Result<Gpt, IoError> {
    let mut header = [0u8; 512];
    disk.read_at(lba * sector, &mut header)?;
    if &header[..8] != b"EFI PART" {
        return Err(IoError::Corrupt(NO_SIGNATURE));
    }
    let header_len = le32(&header, 12) as usize;
    if !(92..=512).contains(&header_len) {
        return Err(IoError::Corrupt("GPT header size"));
    }
    let stored = le32(&header, 16);
    header[16..20].fill(0);
    if crc32(0, &header[..header_len]) != stored {
        return Err(IoError::Corrupt("GPT header checksum"));
    }
    if le64(&header, 24) != lba {
        return Err(IoError::Corrupt("GPT header is for another sector"));
    }
    let (first, last) = (le64(&header, 40), le64(&header, 48));
    let (count, size) = (le32(&header, 80) as u64, le32(&header, 84) as u64);
    let bytes = count * size;
    if size < 128 || size % 8 != 0 || bytes > MAX_TABLE_BYTES {
        return Err(IoError::Corrupt("GPT entry table size"));
    }
    let at = le64(&header, 72).checked_mul(sector).ok_or(IoError::Corrupt("GPT entry table offset"))?;
    check_range(disk.len(), at, bytes as usize).map_err(|_| IoError::Corrupt("GPT entry table offset"))?;
    let mut table = vec![0u8; bytes as usize];
    disk.read_at(at, &mut table)?;
    if crc32(0, &table) != le32(&header, 88) {
        return Err(IoError::Corrupt("GPT entry table checksum"));
    }

    let sectors = disk.len() / sector;
    let mut partitions = Vec::new();
    for e in table.chunks_exact(size as usize) {
        let type_guid: [u8; 16] = e[..16].try_into().unwrap();
        if type_guid == [0; 16] {
            continue;
        }
        let (start, end) = (le64(e, 32), le64(e, 40));
        if start > end || start < first || end > last || end >= sectors {
            return Err(IoError::Corrupt("GPT partition bounds"));
        }
        let name = e[56..128].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).take_while(|&c| c != 0);
        partitions.push(Partition {
            type_guid,
            unique_guid: e[16..32].try_into().unwrap(),
            start: start * sector,
            len: (end - start + 1) * sector,
            name: char::decode_utf16(name).map(|c| c.unwrap_or('\u{fffd}')).collect(),
        });
    }
    Ok(Gpt { sector_size: sector as u32, partitions })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::zip::testutil::Mem;

    fn put(d: &mut [u8], at: usize, b: &[u8]) {
        d[at..at + b.len()].copy_from_slice(b);
    }
    fn seal(d: &mut [u8], h: usize) {
        put(d, h + 16, &[0; 4]);
        let c = crc32(0, &d[h..h + 92]);
        put(d, h + 16, &c.to_le_bytes());
    }
    /// 100 sectors with one HFSX partition at sectors 40..=79.
    fn disk(sector: usize) -> Vec<u8> {
        let mut d = vec![0u8; 100 * sector];
        let mut table = vec![0u8; 4 * 128];
        // The first entry stays unused.
        put(&mut table, 128, &TYPE_APPLE_HFS);
        put(&mut table, 144, &[7; 16]);
        put(&mut table, 160, &40u64.to_le_bytes());
        put(&mut table, 168, &79u64.to_le_bytes());
        for (i, c) in "Sýs".encode_utf16().enumerate() {
            put(&mut table, 184 + 2 * i, &c.to_le_bytes());
        }
        for (lba, entries) in [(1usize, 2usize), (99, 98)] {
            let h = lba * sector;
            put(&mut d, h, b"EFI PART\0\0\x01\0\x5c\0\0\0");
            put(&mut d, h + 24, &(lba as u64).to_le_bytes());
            put(&mut d, h + 32, &(100 - lba as u64).to_le_bytes());
            put(&mut d, h + 40, &6u64.to_le_bytes());
            put(&mut d, h + 48, &90u64.to_le_bytes());
            put(&mut d, h + 72, &(entries as u64).to_le_bytes());
            put(&mut d, h + 80, &4u32.to_le_bytes());
            put(&mut d, h + 84, &128u32.to_le_bytes());
            put(&mut d, h + 88, &crc32(0, &table).to_le_bytes());
            seal(&mut d, h);
            put(&mut d, entries * sector, &table);
        }
        put(&mut d, 40 * sector + 1024, b"HX\0\x05");
        d
    }
    fn check(d: Vec<u8>, sector: u64) {
        let gpt = Gpt::read(&Mem(d.clone())).unwrap();
        assert_eq!(gpt.sector_size as u64, sector);
        assert_eq!(gpt.partitions.len(), 1);
        let p = gpt.find_hfsx(&Mem(d.clone())).unwrap();
        assert_eq!((p.start, p.len, p.name.as_str()), (40 * sector, 40 * sector, "Sýs"));
        let view = SubRange::new(Arc::new(Mem(d)), p.start, p.len).unwrap();
        let mut b = [0u8; 2];
        view.read_at(1024, &mut b).unwrap();
        assert_eq!(&b, b"HX");
        assert_eq!(view.read_at(p.len - 1, &mut b), Err(IoError::OutOfRange));
        assert_eq!(view.read_at(u64::MAX, &mut b), Err(IoError::OutOfRange));
    }

    #[test]
    fn finds_hfsx_with_either_sector_size() {
        check(disk(512), 512);
        check(disk(4096), 4096);
    }
    #[test]
    fn damaged_primary_uses_backup() {
        for at in [512, 512 + 40, 1024 + 160] {
            let mut d = disk(512);
            d[at] ^= 1;
            check(d, 512);
        }
    }
    #[test]
    fn hostile_tables_are_rejected() {
        let both = |f: &dyn Fn(&mut [u8], usize)| {
            let mut d = disk(512);
            for h in [512, 99 * 512] {
                f(&mut d, h);
                seal(&mut d, h);
            }
            Gpt::read(&Mem(d))
        };
        assert!(both(&|_, _| ()).is_ok());
        for (at, bytes) in [(80, [0xff; 4]), (84, [0xff; 4]), (84, [0; 4]), (76, [0xff; 4]), (12, [0xff; 4]), (48, [50, 0, 0, 0])] {
            let r = both(&|d, h| put(d, h + at, &bytes));
            assert!(matches!(r, Err(IoError::Corrupt(_))), "{at}: {r:?}");
        }
        for len in [0, 511, 512, 1024, 1536] {
            assert!(matches!(Gpt::read(&Mem(disk(512)[..len].to_vec())), Err(IoError::Corrupt(_))));
        }
        assert_eq!(Gpt::read(&Mem(vec![0; 51200])), Err(IoError::Corrupt(NO_SIGNATURE)));
    }
}
