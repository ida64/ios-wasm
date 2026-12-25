use super::{Error, Result, bytes, cstr, le32};
const HEADER: usize = 28;

#[derive(Debug, Clone)]
pub struct Segment { pub name: String, pub vmaddr: u32, pub vmsize: u32, pub fileoff: u32, pub filesize: u32 }
#[derive(Debug, Clone)]
pub struct MachO { pub segments: Vec<Segment>, pub entry: u32 }

pub fn parse(d: &[u8]) -> Result<MachO> {
    if le32(d, 0)? != 0xfeed_face { return Err(Error("not a 32-bit Mach-O")) }
    let (mut at, mut segments, mut entry) = (HEADER, Vec::new(), None);
    for _ in 0..le32(d, 16)? {
        let (cmd, size) = (le32(d, at)?, le32(d, at + 4)? as usize);
        if size < 8 { return Err(Error("bad load command size")) }
        match cmd {
            1 => {
                let s = Segment { name: cstr(bytes(d, at + 8, 16)?), vmaddr: le32(d, at + 24)?, vmsize: le32(d, at + 28)?,
                    fileoff: le32(d, at + 32)?, filesize: le32(d, at + 36)? };
                if s.filesize > s.vmsize { return Err(Error("segment file size exceeds memory size")) }
                bytes(d, s.fileoff as usize, s.filesize as usize)?;
                segments.push(s);
            }
            5 => entry = Some(le32(d, at + 16 + 15 * 4)?),
            _ => {}
        }
        at += size;
    }
    Ok(MachO { segments, entry: entry.ok_or(Error("no entry point"))? })
}
