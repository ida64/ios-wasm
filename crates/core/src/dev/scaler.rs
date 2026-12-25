//! Scaler and colour converter blocks at 0x38300000 (IRQ 9) and 0x38400000 (IRQ 10).
//!
//! Register facts come from the build's own driver (the HAL selected by `hardware-version = 0`):
//! 0x004 control: bit 0 start, bit 1 reset (self clearing), bit 8 colour matrix on, bit 9 add 16 to
//!       destination luma, bit 10 subtract 16 from source luma
//! 0x008 interrupt enable, 0x00c interrupt status (write 1 to clear), bit 0 is "job done"
//! 0x010 source / 0x030 destination format: [3:0] code, bit 9 4:2:0 chroma co-sited vertically,
//!       bit 10 tiled
//! 0x014/0x018 and 0x034/0x038 luma or RGB / chroma I/O addresses
//! 0x01c/0x03c strides: [15:0] luma in pixels (bytes when tiled), [31:16] chroma in bytes
//! 0x020/0x028 source luma / chroma origin: y [15:0], x [31:16], both in quarter samples; the two
//!       fraction bits are the start phase of the destination axis, not of the source axis
//! 0x024 source size, 0x040 destination size, 0x044 destination origin: x or width in [31:16]
//! 0x050/0x054 source step per destination pixel along x / y, 3.16 fixed point
//! 0x058 transform: [1:0] quarter turns counter-clockwise, applied after bit 2 (mirror source x)
//!       and bit 3 (mirror source y)
//! 0x060, 0x140 8-tap horizontal and 0x0f0, 0x1d0 4-tap vertical filters for luma, chroma:
//!       9 phases of 1/16 sample, signed 2.7 taps packed two per word, highest tap first
//! 0x220..0x240 3x3 matrix, signed 3.9; 0x250 dither depth codes; 0x260 version
use super::dart::DartPort;
use crate::bus::{Ctx, Device, Ram, Size};

/// Newest entry of the driver's capability table for this HAL.
pub const VERSION: u32 = 0x0005_000a;

const CONTROL: usize = 0x004;
const IRQ_ENABLE: usize = 0x008;
const IRQ_STATUS: usize = 0x00c;
const SRC_FORMAT: usize = 0x010;
const SRC_BASE: usize = 0x014;
const SRC_STRIDE: usize = 0x01c;
const SRC_LUMA_ORIGIN: usize = 0x020;
const SRC_SIZE: usize = 0x024;
const SRC_CHROMA_ORIGIN: usize = 0x028;
const DST_FORMAT: usize = 0x030;
const DST_BASE: usize = 0x034;
const DST_STRIDE: usize = 0x03c;
const DST_SIZE: usize = 0x040;
const DST_ORIGIN: usize = 0x044;
const STEP_X: usize = 0x050;
const STEP_Y: usize = 0x054;
const TRANSFORM: usize = 0x058;
const FILTER_X: [usize; 2] = [0x060, 0x140];
const FILTER_Y: [usize; 2] = [0x0f0, 0x1d0];
const MATRIX: usize = 0x220;
const DITHER: usize = 0x250;
const VERSION_REG: usize = 0x260;

const START: u32 = 1;
const RESET: u32 = 1 << 1;
const MATRIX_ON: u32 = 1 << 8;
const DST_FOOTROOM: u32 = 1 << 9;
const SRC_FOOTROOM: u32 = 1 << 10;
const COSITED: u32 = 1 << 9;
const TILED: u32 = 1 << 10;

const WORDS: usize = 0x1000 / 4;
const PAGE: u32 = 0x1000;
const TLB: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format { Yuv420, Yuv422, Yuv444, Yuyv, Rgb565, Argb1555, Bgra8888, Rgba8888 }

impl Format {
    fn decode(control: u32) -> Result<Self, Fault> {
        Ok(match control & 0xf {
            0x0 => Self::Yuv420,
            0x2 => Self::Yuv422,
            0x3 => Self::Yuv444,
            0x4 => Self::Rgb565,
            0x5 => Self::Argb1555,
            0x6 => Self::Bgra8888,
            0xa => Self::Yuyv,
            0xe => Self::Rgba8888,
            _ => return Err(Fault::Format(control)),
        })
    }
    pub fn is_yuv(self) -> bool { matches!(self, Self::Yuv420 | Self::Yuv422 | Self::Yuv444 | Self::Yuyv) }
    /// Luma pixels per chroma sample, horizontally and vertically.
    pub fn subsampling(self) -> (u32, u32) {
        match self {
            Self::Yuv420 => (2, 2),
            Self::Yuv422 | Self::Yuyv => (2, 1),
            _ => (1, 1),
        }
    }
    /// Bytes per pixel of the first plane.
    pub fn bytes(self) -> u32 {
        match self {
            Self::Yuv420 | Self::Yuv422 | Self::Yuv444 => 1,
            Self::Yuyv | Self::Rgb565 | Self::Argb1555 => 2,
            Self::Bgra8888 | Self::Rgba8888 => 4,
        }
    }
    fn biplanar(self) -> bool { matches!(self, Self::Yuv420 | Self::Yuv422 | Self::Yuv444) }
}

/// One plane in I/O address space. Tiles are 256 bytes by 16 rows, 4 KiB each, in raster order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plane { pub base: u32, pub stride: u32, pub tiled: bool }

impl Plane {
    /// Address of a byte, and how many of the following bytes of the row are contiguous with it.
    fn locate(&self, x: u32, y: u32) -> Result<(u32, u32), Fault> {
        let (x64, y64, stride) = (x as u64, y as u64, self.stride as u64);
        let (offset, run) = if self.tiled {
            ((y64 & !15) * stride + (x64 >> 8) * 4096 + (y64 & 15) * 256 + (x64 & 255), 256 - (x & 255))
        } else {
            (y64 * stride + x64, u32::MAX)
        };
        match u32::try_from(self.base as u64 + offset) {
            Ok(address) => Ok((address, run)),
            Err(_) => Err(Fault::Address(self.base)),
        }
    }
}

/// A rectangle of a surface. `planes[1]` and `origin[1]` describe chroma, in chroma samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub format: Format,
    pub planes: [Plane; 2],
    pub origin: [(u32, u32); 2],
    pub width: u32,
    pub height: u32,
    /// 4:2:0 chroma lies on the even luma rows rather than between two rows.
    pub cosited: bool,
}

/// How one destination axis walks the source axis it maps to, in 16.16 source samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Axis {
    pub step: u32,
    /// Start position for luma or RGB, and for chroma.
    pub phase: [u32; 2],
    /// The walk starts at the far edge of the source rectangle.
    pub reverse: bool,
}

/// Taps for sixteen phases, ordered from the lowest source sample to the highest; 128 is 1.0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Filters {
    /// Samples -3..=4 around the position; index 0 is luma and RGB, 1 is chroma.
    pub x: [[[i16; 8]; 16]; 2],
    /// Samples -1..=2 around the position.
    pub y: [[[i16; 4]; 16]; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Color {
    /// Rows are output components (R, G, B or Y, Cb, Cr), columns input components; 512 is 1.0.
    pub matrix: [[i16; 3]; 3],
    /// Source luma is video range: subtract 16 first.
    pub src_footroom: bool,
    /// Destination luma is video range: add 16 last.
    pub dst_footroom: bool,
}

/// One complete operation, independent of the registers it came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    pub src: Image,
    pub dst: Image,
    /// Destination x walks source y.
    pub swap: bool,
    pub x: Axis,
    pub y: Axis,
    pub filters: Filters,
    pub color: Option<Color>,
    /// Dither red, green and blue when the destination is narrower than eight bits.
    pub dither: [bool; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Unknown format code; holds the format register.
    Format(u32),
    /// A source or destination dimension is zero.
    Empty,
    /// An I/O address that is unmapped, outside DRAM, or overflows.
    Address(u32),
}

fn sign_extend(v: u32, bits: u32) -> i16 { ((v << (32 - bits)) as i32 >> (32 - bits)) as i16 }

/// Expands nine stored phases to sixteen. Phase `p` above 8 is phase `16 - p` mirrored.
fn expand<const N: usize>(regs: &[u32], base: usize) -> [[i16; N]; 16] {
    let tap = |phase: usize, t: usize| {
        let word = regs[base / 4 + phase * N / 2 + (N - 1 - t) / 2];
        sign_extend(word >> (16 * (t & 1)), 9)
    };
    std::array::from_fn(|p| std::array::from_fn(|i| if p <= 8 { tap(p, N - 1 - i) } else { tap(16 - p, i) }))
}

impl Job {
    /// `regs` is the register file as 32-bit words, at least up to the version register.
    pub fn decode(regs: &[u32]) -> Result<Self, Fault> {
        let reg = |offset: usize| regs[offset / 4];
        let planes = |format: Format, control: u32, base: usize, stride: u32| {
            let tiled = control & TILED != 0;
            let luma = (stride & 0xffff) * if tiled { 1 } else { format.bytes() };
            [Plane { base: reg(base), stride: luma, tiled }, Plane { base: reg(base + 4), stride: stride >> 16, tiled }]
        };

        let (control, size) = (reg(SRC_FORMAT), reg(SRC_SIZE));
        let (luma, chroma) = (reg(SRC_LUMA_ORIGIN), reg(SRC_CHROMA_ORIGIN));
        let format = Format::decode(control)?;
        let src = Image {
            format,
            planes: planes(format, control, SRC_BASE, reg(SRC_STRIDE)),
            origin: [(luma >> 18, (luma & 0xffff) >> 2), (chroma >> 18, (chroma & 0xffff) >> 2)],
            width: size >> 16 & 0x7fff,
            height: size & 0x7fff,
            cosited: control & COSITED != 0,
        };

        let (control, size, origin) = (reg(DST_FORMAT), reg(DST_SIZE), reg(DST_ORIGIN));
        let format = Format::decode(control)?;
        let (sub_x, sub_y) = format.subsampling();
        let (x, y) = (origin >> 16 & 0xfff, origin & 0xfff);
        let dst = Image {
            format,
            planes: planes(format, control, DST_BASE, reg(DST_STRIDE)),
            origin: [(x, y), (x / sub_x, y / sub_y)],
            width: size >> 16 & 0x1fff,
            height: size & 0x1fff,
            cosited: control & COSITED != 0,
        };
        if src.width == 0 || src.height == 0 || dst.width == 0 || dst.height == 0 { return Err(Fault::Empty) }

        let transform = reg(TRANSFORM);
        let turns = transform & 3;
        let mirror_x = matches!(turns, 1 | 2) ^ (transform & 4 != 0);
        let mirror_y = matches!(turns, 2 | 3) ^ (transform & 8 != 0);
        let swap = turns & 1 != 0;
        let axis = |step: usize, shift: u32, reverse| Axis {
            step: reg(step) & 0x7_ffff,
            phase: [(luma >> shift & 3) << 14, (chroma >> shift & 3) << 14],
            reverse,
        };
        let control = reg(CONTROL);
        Ok(Self {
            src,
            dst,
            swap,
            x: axis(STEP_X, 16, if swap { mirror_y } else { mirror_x }),
            y: axis(STEP_Y, 0, if swap { mirror_x } else { mirror_y }),
            filters: Filters { x: FILTER_X.map(|base| expand(regs, base)), y: FILTER_Y.map(|base| expand(regs, base)) },
            color: (control & MATRIX_ON != 0).then(|| Color {
                matrix: std::array::from_fn(|r| std::array::from_fn(|c| sign_extend(reg(MATRIX + (r * 3 + c) * 4), 12))),
                src_footroom: control & SRC_FOOTROOM != 0,
                dst_footroom: control & DST_FOOTROOM != 0,
            }),
            // Codes 2, 3 and 4 are 6, 5 and 4 bit components; red is the top field.
            dither: [6, 3, 0].map(|shift| reg(DITHER) >> shift & 7 >= 2),
        })
    }

    /// Runs the job in software. `map` translates an I/O address, valid to the end of its 4 KiB
    /// page; the second argument is true for writes. Destination rows before a fault are written.
    pub fn run(&self, ram: &Ram, map: &mut dyn FnMut(u32, bool) -> Option<u32>, engine: &mut Engine) -> Result<(), Fault> {
        let Engine { tlb, layers, pixels, bytes } = engine;
        for side in tlb.iter_mut() { side.clear(); side.resize(TLB, (u32::MAX, 0)); }
        let mut memory = Memory { ram, map, tlb };

        let same_space = self.src.format.is_yuv() == self.dst.format.is_yuv();
        let color = self.color.filter(|c| !(same_space && c.is_identity()));
        let format = self.dst.format;
        let (sub_x, sub_y) = format.subsampling();
        let chroma_width = self.dst.width.div_ceil(sub_x);
        // Destination rows of 4:2:0 chroma sit between two luma rows unless co-sited.
        let between = u32::from(sub_y == 2 && !self.dst.cosited);

        // The first grid is every destination pixel, the second every destination chroma sample.
        let luma_rows = if format.is_yuv() { 0..1 } else { 0..3 };
        let (fine_layers, coarse_layers) = layers.split_at_mut(2);
        let mut full = Grid::new(self, fine_layers, color.as_ref(), luma_rows, self.dst.width, 1);
        let mut coarse = Grid::new(self, coarse_layers, color.as_ref(), 1..3, chroma_width, sub_x);

        let line = (self.dst.width * format.bytes()) as usize;
        for y in 0..self.dst.height {
            bytes.clear();
            bytes.resize(line, 0);
            full.row(self, &mut memory, color.as_ref(), y * 2, pixels)?;
            pack(format, pixels, bytes, self.dither, y);
            let chroma = format.is_yuv() && y % sub_y == 0;
            if format == Format::Yuyv {
                coarse.row(self, &mut memory, color.as_ref(), y * 2, pixels)?;
                for (pair, p) in bytes.chunks_exact_mut(4).zip(&*pixels) { pair[1] = p[1]; pair[3] = p[2]; }
            }
            let (x0, y0) = self.dst.origin[0];
            memory.write(&self.dst.planes[0], x0 * format.bytes(), y0 + y, bytes)?;
            if chroma && format.biplanar() {
                coarse.row(self, &mut memory, color.as_ref(), y * 2 + between, pixels)?;
                bytes.clear();
                bytes.extend(pixels.iter().flat_map(|p| [p[1], p[2]]));
                let (x0, y0) = self.dst.origin[1];
                memory.write(&self.dst.planes[1], x0 * 2, y0 + y / sub_y, bytes)?;
            }
        }
        Ok(())
    }
}

impl Color {
    fn is_identity(&self) -> bool {
        self.matrix == [[512, 0, 0], [0, 512, 0], [0, 0, 512]] && !self.src_footroom && !self.dst_footroom
    }
    fn apply(&self, src_yuv: bool, dst_yuv: bool, pixels: &mut [[u8; 4]]) {
        let center = |yuv: bool| if yuv { 128 } else { 0 };
        let input = [if self.src_footroom { 16 } else { 0 }, center(src_yuv), center(src_yuv)];
        let output = [if self.dst_footroom { 16 } else { 0 }, center(dst_yuv), center(dst_yuv)];
        // Folds the input offsets, the output offsets and rounding into one constant per row.
        let bias: [i32; 3] = std::array::from_fn(|r| {
            (output[r] << 9) + 256 - (0..3).map(|c| self.matrix[r][c] as i32 * input[c]).sum::<i32>()
        });
        for p in pixels {
            let v = [p[0] as i32, p[1] as i32, p[2] as i32];
            for r in 0..3 {
                let m = &self.matrix[r];
                let sum = m[0] as i32 * v[0] + m[1] as i32 * v[1] + m[2] as i32 * v[2] + bias[r];
                p[r] = (sum >> 9).clamp(0, 255) as u8;
            }
        }
    }
}

const BAYER: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

/// Stores RGB pixels, or the luma of YUV pixels, in the first plane's layout.
fn pack(format: Format, pixels: &[[u8; 4]], out: &mut [u8], dither: [bool; 3], y: u32) {
    let narrow = |p: &[u8; 4], c: usize, bits: u32, x: usize| {
        let threshold = if dither[c] { BAYER[y as usize & 3][x & 3] << (8 - bits) >> 4 } else { 0 };
        (p[c].saturating_add(threshold) >> (8 - bits)) as u16
    };
    match format {
        Format::Bgra8888 => for (o, p) in out.chunks_exact_mut(4).zip(pixels) { o.copy_from_slice(&[p[2], p[1], p[0], p[3]]) },
        Format::Rgba8888 => for (o, p) in out.chunks_exact_mut(4).zip(pixels) { o.copy_from_slice(p) },
        Format::Rgb565 => for (x, (o, p)) in out.chunks_exact_mut(2).zip(pixels).enumerate() {
            let v = narrow(p, 0, 5, x) << 11 | narrow(p, 1, 6, x) << 5 | narrow(p, 2, 5, x);
            o.copy_from_slice(&v.to_le_bytes());
        },
        Format::Argb1555 => for (x, (o, p)) in out.chunks_exact_mut(2).zip(pixels).enumerate() {
            let v = (p[3] as u16 >> 7) << 15 | narrow(p, 0, 5, x) << 10 | narrow(p, 1, 5, x) << 5 | narrow(p, 2, 5, x);
            o.copy_from_slice(&v.to_le_bytes());
        },
        Format::Yuyv => for (o, p) in out.chunks_exact_mut(2).zip(pixels) { o[0] = p[0] },
        Format::Yuv420 | Format::Yuv422 | Format::Yuv444 => for (o, p) in out.iter_mut().zip(pixels) { *o = p[0] },
    }
}

/// Buffers kept between jobs so that a job does not allocate once they have grown.
#[derive(Default)]
pub struct Engine {
    /// Direct-mapped (I/O page, physical page) pairs for reads and writes.
    tlb: [Vec<(u32, u32)>; 2],
    /// Luma and chroma for the full grid, then for the chroma grid.
    layers: [Resampler; 4],
    pixels: Vec<[u8; 4]>,
    bytes: Vec<u8>,
}

struct Memory<'a> {
    ram: &'a Ram,
    map: &'a mut dyn FnMut(u32, bool) -> Option<u32>,
    tlb: &'a mut [Vec<(u32, u32)>; 2],
}

impl Memory<'_> {
    fn resolve(&mut self, address: u32, write: bool) -> Result<u32, Fault> {
        let page = address / PAGE;
        let entry = &mut self.tlb[usize::from(write)][page as usize % TLB];
        if entry.0 != page {
            let physical = (self.map)(address & !(PAGE - 1), write).ok_or(Fault::Address(address))?;
            *entry = (page, physical);
        }
        entry.1.checked_add(address % PAGE).ok_or(Fault::Address(address))
    }
    /// Splits a row of `len` bytes into physically contiguous pieces.
    fn pieces(&mut self, plane: &Plane, x: u32, y: u32, len: usize, write: bool,
              mut each: impl FnMut(&Ram, u32, std::ops::Range<usize>) -> bool) -> Result<(), Fault> {
        let mut done = 0;
        while done < len {
            let (address, run) = plane.locate(x + done as u32, y)?;
            let count = (len - done).min(run as usize).min((PAGE - address % PAGE) as usize);
            let physical = self.resolve(address, write)?;
            if !each(self.ram, physical, done..done + count) { return Err(Fault::Address(address)) }
            done += count;
        }
        Ok(())
    }
    fn read(&mut self, plane: &Plane, x: u32, y: u32, out: &mut [u8]) -> Result<(), Fault> {
        self.pieces(plane, x, y, out.len(), false, |ram, pa, range| ram.read(pa, &mut out[range]))
    }
    fn write(&mut self, plane: &Plane, x: u32, y: u32, data: &[u8]) -> Result<(), Fault> {
        self.pieces(plane, x, y, data.len(), true, |ram, pa, range| ram.write(pa, &data[range]))
    }
}

/// The part of a source image that is filtered together.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part { Rgb, Luma, Chroma }

struct Source<'a> { image: &'a Image, part: Part, plane: Plane, origin: (u32, u32), width: u32, height: u32 }

impl<'a> Source<'a> {
    fn new(image: &'a Image, part: Part) -> Self {
        let (sub_x, sub_y) = if part == Part::Chroma { image.format.subsampling() } else { (1, 1) };
        let index = usize::from(part == Part::Chroma);
        Self {
            image, part,
            plane: image.planes[if image.format.biplanar() { index } else { 0 }],
            origin: image.origin[index],
            width: image.width.div_ceil(sub_x),
            height: image.height.div_ceil(sub_y),
        }
    }
    fn channels(&self) -> usize { match self.part { Part::Rgb => 4, Part::Luma => 1, Part::Chroma => 2 } }
    fn bytes(&self) -> u32 {
        match self.part {
            Part::Rgb | Part::Luma => self.image.format.bytes(),
            Part::Chroma => if self.image.format == Format::Yuyv { 4 } else { 2 },
        }
    }
    fn unpack(&self, raw: &[u8], out: &mut [u8]) {
        let wide = |v: u16, bits: u32| { let v = v & ((1 << bits) - 1); (v << (8 - bits) | v >> (2 * bits - 8)) as u8 };
        let half = |r: &[u8]| u16::from_le_bytes([r[0], r[1]]);
        match (self.part, self.image.format) {
            (Part::Rgb, Format::Bgra8888) => for (o, r) in out.chunks_exact_mut(4).zip(raw.chunks_exact(4)) {
                o.copy_from_slice(&[r[2], r[1], r[0], r[3]]);
            },
            (Part::Rgb, Format::Rgb565) => for (o, r) in out.chunks_exact_mut(4).zip(raw.chunks_exact(2)) {
                let v = half(r);
                o.copy_from_slice(&[wide(v >> 11, 5), wide(v >> 5, 6), wide(v, 5), 255]);
            },
            (Part::Rgb, Format::Argb1555) => for (o, r) in out.chunks_exact_mut(4).zip(raw.chunks_exact(2)) {
                let v = half(r);
                o.copy_from_slice(&[wide(v >> 10, 5), wide(v >> 5, 5), wide(v, 5), if v >> 15 != 0 { 255 } else { 0 }]);
            },
            (Part::Luma, Format::Yuyv) => for (o, r) in out.iter_mut().zip(raw.chunks_exact(2)) { *o = r[0] },
            (Part::Chroma, Format::Yuyv) => for (o, r) in out.chunks_exact_mut(2).zip(raw.chunks_exact(4)) {
                o.copy_from_slice(&[r[1], r[3]]);
            },
            _ => out.copy_from_slice(raw),
        }
    }
    /// Reads one line of the source as the destination sees it: rotated and mirrored.
    fn line(&self, job: &Job, memory: &mut Memory, index: u32, raw: &mut Vec<u8>, out: &mut [u8]) -> Result<(), Fault> {
        let (size, channels) = (self.bytes(), self.channels());
        let across = if job.swap { self.width } else { self.height };
        let index = if job.y.reverse { across - 1 - index } else { index };
        if job.swap {
            let mut one = [0; 4];
            let one = &mut one[..size as usize];
            for (i, o) in out.chunks_exact_mut(channels).enumerate() {
                let y = if job.x.reverse { self.height - 1 - i as u32 } else { i as u32 };
                memory.read(&self.plane, (self.origin.0 + index) * size, self.origin.1 + y, one)?;
                self.unpack(one, o);
            }
            return Ok(())
        }
        raw.clear();
        raw.resize((self.width * size) as usize, 0);
        memory.read(&self.plane, self.origin.0 * size, self.origin.1 + index, raw)?;
        self.unpack(raw, out);
        if job.x.reverse {
            out.reverse();
            for pixel in out.chunks_exact_mut(channels) { pixel.reverse(); }
        }
        Ok(())
    }
}

/// Horizontally filtered source lines, indexed by line number modulo 4.
#[derive(Default)]
struct Resampler {
    /// Source sample and filter phase of every output column.
    columns: Vec<(u32, u8)>,
    lines: [Vec<i32>; 4],
    tags: [Option<u32>; 4],
    /// One source line with the edge samples repeated 3 times before and 4 times after it.
    samples: Vec<u8>,
    raw: Vec<u8>,
    out: Vec<u8>,
}

/// Source sample and phase for a destination position given in half pixels.
fn position(axis: &Axis, chroma: bool, sub: u32, between: bool, half: u32, len: u32) -> (u32, u8) {
    let walked = half as i64 * axis.step as i64 / (2 * sub as i64);
    let at = axis.phase[usize::from(chroma)] as i64 + walked - if between { 0x4000 } else { 0 };
    let at = at.clamp(0, (len as i64 - 1) << 16) + 0x800;
    ((at >> 16) as u32, (at >> 12 & 15) as u8)
}

fn filter_columns<const C: usize>(columns: &[(u32, u8)], taps: &[[i16; 8]; 16], samples: &[u8], out: &mut [i32]) {
    const UNIT: [i16; 8] = [0, 0, 0, 128, 0, 0, 0, 0];
    for (o, &(at, phase)) in out.chunks_exact_mut(C).zip(columns) {
        let (taps, start) = (&taps[phase as usize], at as usize * C);
        let near = &samples[start..start + 8 * C];
        for (c, o) in o.iter_mut().enumerate() {
            *o = if *taps == UNIT { near[3 * C + c] as i32 * 128 }
                else { (0..8).map(|t| taps[t] as i32 * near[t * C + c] as i32).sum() };
        }
    }
}

impl Resampler {
    fn prepare(&mut self, job: &Job, source: &Source, width: u32, spacing: u32) {
        self.tags = [None; 4];
        let chroma = source.part == Part::Chroma;
        let (sub_x, sub_y) = if chroma { job.src.format.subsampling() } else { (1, 1) };
        let (sub, len) = if job.swap { (sub_y, source.height) } else { (sub_x, source.width) };
        let between = job.swap && sub_y == 2 && !job.src.cosited;
        self.columns.clear();
        self.columns.extend((0..width).map(|x| position(&job.x, chroma, sub, between, 2 * x * spacing, len)));
    }

    /// Filters one output row at `half`, a destination row in half pixels, into `self.out`.
    fn row(&mut self, job: &Job, source: &Source, memory: &mut Memory, half: u32) -> Result<(), Fault> {
        const UNIT: [i16; 4] = [0, 128, 0, 0];
        let chroma = source.part == Part::Chroma;
        let set = usize::from(chroma);
        let (sub_x, sub_y) = if chroma { job.src.format.subsampling() } else { (1, 1) };
        let (sub, len) = if job.swap { (sub_x, source.width) } else { (sub_y, source.height) };
        let between = !job.swap && sub_y == 2 && !job.src.cosited;
        let (at, phase) = position(&job.y, chroma, sub, between, half, len);
        let taps = &job.filters.y[set][phase as usize];
        let count = self.columns.len() * source.channels();
        self.out.clear();
        if *taps == UNIT {
            self.fetch(job, source, memory, at)?;
            self.out.extend(self.lines[at as usize & 3][..count].iter().map(|&v| (v + 64 >> 7).clamp(0, 255) as u8));
            return Ok(())
        }
        let near: [u32; 4] = std::array::from_fn(|t| (at + t as u32).saturating_sub(1).min(len - 1));
        for line in near { self.fetch(job, source, memory, line)?; }
        let [a, b, c, d] = near.map(|line| &self.lines[line as usize & 3][..count]);
        let taps = taps.map(i32::from);
        self.out.extend((0..count).map(|i| {
            let sum = taps[0] * a[i] + taps[1] * b[i] + taps[2] * c[i] + taps[3] * d[i];
            (sum + (1 << 13) >> 14).clamp(0, 255) as u8
        }));
        Ok(())
    }

    fn fetch(&mut self, job: &Job, source: &Source, memory: &mut Memory, line: u32) -> Result<(), Fault> {
        let slot = line as usize & 3;
        if self.tags[slot] == Some(line) { return Ok(()) }
        self.tags[slot] = None;
        let channels = source.channels();
        let len = if job.swap { source.height } else { source.width } as usize * channels;
        let (first, last) = (3 * channels, 3 * channels + len);
        self.samples.resize(last + 4 * channels, 0);
        source.line(job, memory, line, &mut self.raw, &mut self.samples[first..last])?;
        for i in 0..3 { self.samples.copy_within(first..first + channels, i * channels); }
        for i in 0..4 { self.samples.copy_within(last - channels..last, last + i * channels); }
        let out = &mut self.lines[slot];
        out.resize(self.columns.len() * channels, 0);
        let taps = &job.filters.x[usize::from(source.part == Part::Chroma)];
        match source.part {
            Part::Rgb => filter_columns::<4>(&self.columns, taps, &self.samples, out),
            Part::Luma => filter_columns::<1>(&self.columns, taps, &self.samples, out),
            Part::Chroma => filter_columns::<2>(&self.columns, taps, &self.samples, out),
        }
        self.tags[slot] = Some(line);
        Ok(())
    }
}

/// One set of destination positions with the source parts its components depend on.
struct Grid<'a> { parts: [Option<(Source<'a>, &'a mut Resampler)>; 2], width: usize }

impl<'a> Grid<'a> {
    /// `rows` are the output components this grid provides, `spacing` its pitch in pixels.
    fn new(job: &'a Job, resamplers: &'a mut [Resampler], color: Option<&Color>, rows: std::ops::Range<usize>,
           width: u32, spacing: u32) -> Self {
        let uses = |input: usize| rows.clone().any(|r| color.map_or(r == input, |c| c.matrix[r][input] != 0));
        let wanted = if job.src.format.is_yuv() {
            [uses(0).then_some(Part::Luma), (uses(1) || uses(2)).then_some(Part::Chroma)]
        } else {
            [Some(Part::Rgb), None]
        };
        let mut resamplers = resamplers.iter_mut();
        let parts = wanted.map(|part| {
            let resampler = resamplers.next()?;
            let source = Source::new(&job.src, part?);
            resampler.prepare(job, &source, width, spacing);
            Some((source, resampler))
        });
        Self { parts, width: width as usize }
    }

    /// Filters and colour-converts one row. Components the grid does not provide are unspecified.
    fn row(&mut self, job: &Job, memory: &mut Memory, color: Option<&Color>, half: u32, pixels: &mut Vec<[u8; 4]>) -> Result<(), Fault> {
        pixels.clear();
        pixels.resize(self.width, [0, 0, 0, 255]);
        for (source, resampler) in self.parts.iter_mut().flatten() {
            resampler.row(job, source, memory, half)?;
            let row = &resampler.out;
            match source.part {
                Part::Rgb => for (p, v) in pixels.iter_mut().zip(row.chunks_exact(4)) { p.copy_from_slice(v) },
                Part::Luma => for (p, v) in pixels.iter_mut().zip(row) { p[0] = *v },
                Part::Chroma => for (p, v) in pixels.iter_mut().zip(row.chunks_exact(2)) { p[1] = v[0]; p[2] = v[1] },
            }
        }
        if let Some(color) = color { color.apply(job.src.format.is_yuv(), job.dst.format.is_yuv(), pixels); }
        Ok(())
    }
}

/// One scaler block. A job that faults never completes, as on a bus error: the driver's 500 ms
/// watchdog then resets the block and fails the request with `kIOReturnTimeout`.
pub struct Scaler {
    regs: [u32; WORDS],
    irq: usize,
    read: DartPort,
    write: DartPort,
    busy: bool,
    job: Option<Job>,
    started: u64,
    engine: Engine,
    fault: Option<Fault>,
    unmodelled: [u32; WORDS / 32],
}

impl Scaler {
    /// `read` and `write` are the DART ports used for the source and the destination. The driver
    /// programs streams 2 and 3 with one table for both blocks; which is which is not known.
    pub fn new(irq: usize, read: DartPort, write: DartPort) -> Self {
        Self {
            regs: [0; WORDS], irq, read, write, busy: false, job: None, started: 0,
            engine: Engine::default(), fault: None, unmodelled: [0; WORDS / 32],
        }
    }
    /// The job waiting for `tick`. Another renderer may run it instead and call `finish`.
    pub fn job(&self) -> Option<&Job> { self.job.as_ref() }
    /// Ends the waiting job; success raises the completion interrupt.
    pub fn finish(&mut self, ctx: &Ctx, result: Result<(), Fault>) {
        if self.job.take().is_none() { return }
        match result {
            Ok(()) => {
                self.busy = false;
                self.regs[IRQ_STATUS / 4] |= 1;
                self.update_irq(ctx);
            }
            Err(fault) => self.fault = Some(fault),
        }
    }
    /// Why the most recent failed job failed.
    pub fn last_fault(&self) -> Option<Fault> { self.fault }
    /// Offsets the guest touched that have no modelled meaning.
    pub fn unmodelled(&self) -> impl Iterator<Item = u32> + '_ {
        (0..WORDS).filter(|&i| self.unmodelled[i / 32] >> (i % 32) & 1 != 0).map(|i| i as u32 * 4)
    }

    fn update_irq(&self, ctx: &Ctx) {
        ctx.irq.set(self.irq, self.regs[IRQ_STATUS / 4] & self.regs[IRQ_ENABLE / 4] & 1 != 0);
    }
    fn note(&mut self, offset: usize) {
        let modelled = matches!(offset, CONTROL..=SRC_CHROMA_ORIGIN | DST_FORMAT..=DST_ORIGIN | STEP_X..=TRANSFORM
            | 0x060..0x138 | 0x140..0x218 | MATRIX..=0x240 | DITHER | VERSION_REG);
        if !modelled { self.unmodelled[offset / 128] |= 1 << (offset / 4 % 32); }
    }
    fn control(&mut self, ctx: &Ctx, value: u32) {
        if value & RESET != 0 {
            // The watchdog path resets without enabling the interrupt again, so that survives.
            let enable = self.regs[IRQ_ENABLE / 4];
            self.regs = [0; WORDS];
            self.regs[IRQ_ENABLE / 4] = enable;
            self.busy = false;
            self.job = None;
            self.update_irq(ctx);
            return
        }
        self.regs[CONTROL / 4] = value & !START;
        if value & START == 0 || self.busy { return }
        self.busy = true;
        self.started = ctx.now;
        match Job::decode(&self.regs) {
            Ok(job) => self.job = Some(job),
            Err(fault) => self.fault = Some(fault),
        }
    }
}

impl Device for Scaler {
    fn read(&mut self, _ctx: &Ctx, offset: u32, size: Size) -> u32 {
        let word = offset as usize & 0xffc;
        self.note(word);
        let value = match word {
            CONTROL => self.regs[CONTROL / 4] | if self.busy { START } else { 0 },
            VERSION_REG => VERSION,
            _ => self.regs[word / 4],
        };
        let value = value >> (offset % 4 * 8);
        match size { Size::Byte => value & 0xff, Size::Half => value & 0xffff, Size::Word => value }
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        let word = offset as usize & 0xffc;
        self.note(word);
        let shift = offset % 4 * 8;
        let mask = match size { Size::Byte => 0xff, Size::Half => 0xffff, Size::Word => u32::MAX } << shift;
        let written = value << shift & mask;
        let merged = self.regs[word / 4] & !mask | written;
        match word {
            CONTROL => self.control(ctx, merged),
            IRQ_STATUS => { self.regs[word / 4] &= !written; self.update_irq(ctx); }
            IRQ_ENABLE => { self.regs[word / 4] = merged; self.update_irq(ctx); }
            VERSION_REG => {}
            _ => self.regs[word / 4] = merged,
        }
    }
    fn deadline(&self) -> Option<u64> { self.job.is_some().then_some(self.started) }
    fn tick(&mut self, ctx: &Ctx) {
        let Some(job) = &self.job else { return };
        let (read, write) = (&self.read, &self.write);
        let mut map = |address, writing| if writing { write.translate(ctx, address, true) } else { read.translate(ctx, address, false) };
        let result = job.run(ctx.ram, &mut map, &mut self.engine);
        self.finish(ctx, result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{DRAM_BASE, IrqLines};
    use crate::dev::dart::Dart;

    const SRC: [u32; 2] = [DRAM_BASE + 0x10_0000, DRAM_BASE + 0x18_0000];
    const DST: [u32; 2] = [DRAM_BASE + 0x20_0000, DRAM_BASE + 0x28_0000];
    const ALL: [Format; 8] = [Format::Yuv420, Format::Yuv422, Format::Yuv444, Format::Yuyv,
        Format::Rgb565, Format::Argb1555, Format::Bgra8888, Format::Rgba8888];

    /// The nine-phase tables the driver loads, computed here as triangle filters.
    fn taps<const N: usize>(phase: usize) -> [i32; N] {
        let mut taps = [0; N];
        taps[N / 2] = 128 - 8 * phase as i32;
        taps[N / 2 - 1] = 8 * phase as i32;
        taps
    }
    fn load_filters(regs: &mut [u32], nearest: bool) {
        for phase in 0..9 {
            let source = if nearest { 0 } else { phase };
            for base in FILTER_X {
                let t = taps::<8>(source);
                for w in 0..4 { regs[base / 4 + phase * 4 + w] = t[6 - 2 * w] as u32 & 0x1ff | (t[7 - 2 * w] as u32 & 0x1ff) << 16; }
            }
            for base in FILTER_Y {
                let t = taps::<4>(source);
                for w in 0..2 { regs[base / 4 + phase * 2 + w] = t[2 - 2 * w] as u32 & 0x1ff | (t[3 - 2 * w] as u32 & 0x1ff) << 16; }
            }
        }
    }
    fn code(format: Format) -> u32 {
        match format {
            Format::Yuv420 => 0, Format::Yuv422 => 2, Format::Yuv444 => 3, Format::Rgb565 => 4,
            Format::Argb1555 => 5, Format::Bgra8888 => 6, Format::Yuyv => 0xa, Format::Rgba8888 => 0x4e,
        }
    }
    // Matrices as the driver loads them (video range).
    const TO_YUV: [u32; 9] = [0x84, 0x102, 0x32, 0xfb4, 0xf6b, 0xe1, 0xe1, 0xf44, 0xfdc];
    const TO_RGB: [u32; 9] = [0x254, 0, 0x331, 0x254, 0xf38, 0xe60, 0x254, 0x409, 0];
    const SAME: [u32; 9] = [0x200, 0, 0, 0, 0x200, 0, 0, 0, 0x200];

    #[derive(Clone, Copy)]
    struct Setup { src: Format, dst: Format, sw: u32, sh: u32, dw: u32, dh: u32, transform: u32 }
    impl Setup {
        fn new(src: Format, dst: Format, sw: u32, sh: u32) -> Self { Self { src, dst, sw, sh, dw: sw, dh: sh, transform: 0 } }
        /// Linear surfaces with a 256-pixel stride.
        fn regs(&self) -> Vec<u32> {
            let mut r = vec![0; WORDS];
            r[SRC_FORMAT / 4] = code(self.src) | COSITED;
            r[DST_FORMAT / 4] = code(self.dst) | COSITED;
            for i in 0..2 { r[SRC_BASE / 4 + i] = SRC[i]; r[DST_BASE / 4 + i] = DST[i]; }
            r[SRC_STRIDE / 4] = 256 | 512 << 16;
            r[DST_STRIDE / 4] = 256 | 512 << 16;
            r[SRC_SIZE / 4] = self.sw << 16 | self.sh;
            r[DST_SIZE / 4] = self.dw << 16 | self.dh;
            r[TRANSFORM / 4] = self.transform;
            let (along_x, along_y) = if self.transform & 1 != 0 { (self.sh, self.sw) } else { (self.sw, self.sh) };
            r[STEP_X / 4] = (along_x << 16) / self.dw;
            r[STEP_Y / 4] = (along_y << 16) / self.dh;
            let (matrix, flags) = match (self.src.is_yuv(), self.dst.is_yuv()) {
                (false, true) => (TO_YUV, DST_FOOTROOM),
                (true, false) => (TO_RGB, SRC_FOOTROOM),
                _ => (SAME, 0),
            };
            r[CONTROL / 4] = MATRIX_ON | flags;
            r[MATRIX / 4..MATRIX / 4 + 9].copy_from_slice(&matrix);
            load_filters(&mut r, false);
            r
        }
    }
    fn run(ram: &Ram, regs: &[u32]) -> Result<(), Fault> {
        Job::decode(regs)?.run(ram, &mut |a, _| Some(a), &mut Engine::default())
    }
    fn ram() -> Ram { Ram::new(0x40_0000) }
    fn bytes(ram: &Ram, at: u32, len: usize) -> Vec<u8> { let mut b = vec![0; len]; assert!(ram.read(at, &mut b)); b }

    /// Writes (component triple, alpha) at a pixel, in RGB or YCbCr order. Chroma of a shared
    /// sample is written by its first pixel only.
    fn poke(ram: &Ram, f: Format, base: [u32; 2], x: u32, y: u32, c: [u8; 4]) {
        let at = base[0] + (y * 256 + x) * f.bytes();
        let (sx, sy) = f.subsampling();
        let shared = x % sx != 0 || y % sy != 0;
        assert!(match f {
            Format::Bgra8888 => ram.write(at, &[c[2], c[1], c[0], c[3]]),
            Format::Rgba8888 => ram.write(at, &c),
            Format::Rgb565 => ram.write(at, &((c[0] as u16 >> 3) << 11 | (c[1] as u16 >> 2) << 5 | c[2] as u16 >> 3).to_le_bytes()),
            Format::Argb1555 => ram.write(at, &((c[3] as u16 >> 7) << 15 | (c[0] as u16 >> 3) << 10 | (c[1] as u16 >> 3) << 5 | c[2] as u16 >> 3).to_le_bytes()),
            Format::Yuyv => ram.write(at, &[c[0]]) && (shared || ram.write(at + 1, &[c[1]]) && ram.write(at + 3, &[c[2]])),
            _ => ram.write(at, &[c[0]]) && (shared || ram.write(base[1] + y / sy * 512 + x / sx * 2, &[c[1], c[2]])),
        });
    }
    fn peek(ram: &Ram, f: Format, base: [u32; 2], x: u32, y: u32) -> [u8; 4] {
        let b = bytes(ram, base[0] + (y * 256 + x) * f.bytes(), f.bytes() as usize);
        let (sx, sy) = f.subsampling();
        let five = |v: u16| ((v & 31) << 3 | (v & 31) >> 2) as u8;
        match f {
            Format::Bgra8888 => [b[2], b[1], b[0], b[3]],
            Format::Rgba8888 => [b[0], b[1], b[2], b[3]],
            Format::Rgb565 => { let v = u16::from_le_bytes([b[0], b[1]]); [five(v >> 11), ((v >> 5 & 63) << 2 | (v >> 5 & 63) >> 4) as u8, five(v), 255] }
            Format::Argb1555 => { let v = u16::from_le_bytes([b[0], b[1]]); [five(v >> 10), five(v >> 5), five(v), if v >> 15 != 0 { 255 } else { 0 }] }
            Format::Yuyv => { let p = bytes(ram, base[0] + (y * 256 + x / 2 * 2) * 2, 4); [b[0], p[1], p[3], 255] }
            _ => { let c = bytes(ram, base[1] + y / sy * 512 + x / sx * 2, 2); [b[0], c[0], c[1], 255] }
        }
    }
    fn to_yuv(c: [u8; 4]) -> [f64; 3] {
        let [r, g, b] = [c[0] as f64, c[1] as f64, c[2] as f64];
        [16. + 0.257 * r + 0.504 * g + 0.098 * b, 128. - 0.148 * r - 0.291 * g + 0.439 * b, 128. + 0.439 * r - 0.368 * g - 0.071 * b]
    }
    fn to_rgb(c: [u8; 4]) -> [f64; 3] {
        let [y, u, v] = [1.164 * (c[0] as f64 - 16.), c[1] as f64 - 128., c[2] as f64 - 128.];
        [y + 1.596 * v, y - 0.391 * u - 0.813 * v, y + 2.018 * u]
    }

    #[test]
    fn every_format_pair_converts() {
        for src in ALL { for dst in ALL {
            let ram = ram();
            // Flat 2x2 blocks, so that subsampled chroma is exact at both ends.
            let color = |x: u32, y: u32| {
                let (i, j) = ((x / 2) as u8, (y / 2) as u8);
                if src.is_yuv() { [60 + 20 * i, 100 + 12 * j, 150 - 9 * i, 255] } else { [40 + 24 * i, 200 - 16 * j, 90 + 8 * i, 255] }
            };
            for y in 0..8 { for x in 0..8 { poke(&ram, src, SRC, x, y, color(x, y)); } }
            run(&ram, &Setup::new(src, dst, 8, 8).regs()).unwrap();
            for y in 0..8 { for x in 0..8 {
                let input = peek(&ram, src, SRC, x, y);
                let want = match (src.is_yuv(), dst.is_yuv()) {
                    (true, false) => to_rgb(input),
                    (false, true) => to_yuv(input),
                    _ => [input[0] as f64, input[1] as f64, input[2] as f64],
                };
                let got = peek(&ram, dst, DST, x, y);
                let slack = if matches!(dst, Format::Rgb565 | Format::Argb1555) { 8.5 } else if src.is_yuv() == dst.is_yuv() { 0. } else { 1.6 };
                // Bilinear chroma upsampling blends odd columns and rows of subsampled sources.
                let (sx, sy) = src.subsampling();
                if x % sx != 0 || y % sy != 0 {
                    if src.is_yuv() && dst.is_yuv() { assert_eq!(got[0], input[0], "{src:?}->{dst:?}"); }
                    continue
                }
                for c in 0..3 {
                    assert!((got[c] as f64 - want[c].clamp(0., 255.)).abs() <= slack, "{src:?}->{dst:?} ({x},{y}) {got:?} want {want:?}");
                }
                if !dst.is_yuv() { assert_eq!(got[3], 255); }
            } }
        } }
    }

    #[test]
    fn alpha_and_byte_order_survive_an_rgb_copy() {
        let ram = ram();
        assert!(ram.write(SRC[0], &[1, 2, 3, 4, 5, 6, 7, 200]));
        run(&ram, &Setup::new(Format::Bgra8888, Format::Rgba8888, 2, 1).regs()).unwrap();
        assert_eq!(bytes(&ram, DST[0], 8), [3, 2, 1, 4, 7, 6, 5, 200]);
    }

    /// Direct evaluation of the documented position and filter equations.
    fn reference(get: &dyn Fn(i64, i64) -> f64, w: i64, h: i64, x: f64, y: f64) -> f64 {
        // Positions are rounded to sixteenths, taps are linear interpolation.
        let split = |v: f64, len: i64| { let v = ((v.clamp(0., (len - 1) as f64)) * 16. + 0.5).floor() / 16.; (v.floor() as i64, v.fract()) };
        let ((xi, xf), (yi, yf)) = (split(x, w), split(y, h));
        let at = |x: i64, y: i64| get(x.min(w - 1), y.min(h - 1));
        (at(xi, yi) * (1. - xf) + at(xi + 1, yi) * xf) * (1. - yf) + (at(xi, yi + 1) * (1. - xf) + at(xi + 1, yi + 1) * xf) * yf
    }
    fn texel(x: u32, y: u32) -> u8 { (x * 37 + y * 101 + x * y * 7) as u8 }
    fn fill(ram: &Ram, f: Format, w: u32, h: u32) {
        for y in 0..h { for x in 0..w { poke(ram, f, SRC, x, y, [texel(x, y), texel(x + 5, y), texel(x, y + 9), texel(y, x)]); } }
    }

    #[test]
    fn scaling_matches_the_reference() {
        for (dw, dh) in [(37, 41), (9, 7), (16, 40), (60, 12)] {
            let ram = ram();
            fill(&ram, Format::Bgra8888, 16, 12);
            let setup = Setup { dw, dh, ..Setup::new(Format::Bgra8888, Format::Bgra8888, 16, 12) };
            let mut regs = setup.regs();
            regs[SRC_LUMA_ORIGIN / 4] = 1 << 16 | 2; // phases 0.25 along x and 0.5 along y
            run(&ram, &regs).unwrap();
            let (sx, sy) = (regs[STEP_X / 4] as f64 / 65536., regs[STEP_Y / 4] as f64 / 65536.);
            for y in 0..dh { for x in 0..dw {
                let got = peek(&ram, Format::Bgra8888, DST, x, y);
                for c in 0..4 {
                    let get = |x: i64, y: i64| peek(&ram, Format::Bgra8888, SRC, x as u32, y as u32)[c] as f64;
                    let want = reference(&get, 16, 12, 0.25 + x as f64 * sx, 0.5 + y as f64 * sy);
                    assert!((got[c] as f64 - want).abs() <= 0.51, "{dw}x{dh} ({x},{y}) {} want {want}", got[c]);
                }
            } }
        }
    }

    #[test]
    fn nearest_tables_pick_the_closest_sample() {
        let ram = ram();
        for x in 0..4 { poke(&ram, Format::Bgra8888, SRC, x, 0, [x as u8 * 50; 4]); }
        let mut regs = Setup { dw: 16, ..Setup::new(Format::Bgra8888, Format::Bgra8888, 4, 1) }.regs();
        load_filters(&mut regs, true);
        run(&ram, &regs).unwrap();
        let got: Vec<u8> = (0..16).map(|x| peek(&ram, Format::Bgra8888, DST, x, 0)[0] / 50).collect();
        assert_eq!(got, [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3]);
    }

    #[test]
    fn filter_words_expand_in_tap_order() {
        let mut regs = vec![0; WORDS];
        // Phase 1 taps 0..=7 are 0..=7, phase 1 vertical taps 0..=3 are -1..=-4.
        for (w, v) in [0x0007_0006, 0x0005_0004, 0x0003_0002, 0x0001_0000].into_iter().enumerate() { regs[(0x60 + 16) / 4 + w] = v; }
        regs[(0xf0 + 8) / 4] = 0x01fc_01fd;
        regs[(0xf0 + 8) / 4 + 1] = 0x01fe_01ff;
        assert_eq!(expand::<8>(&regs, 0x60)[1], [7, 6, 5, 4, 3, 2, 1, 0]);
        assert_eq!(expand::<8>(&regs, 0x60)[15], [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(expand::<4>(&regs, 0xf0)[1], [-4, -3, -2, -1]);
    }

    #[test]
    fn all_transforms_place_every_pixel() {
        // (register value, source pixel of destination (x, y) for a w x h source)
        type Map = fn(u32, u32, u32, u32) -> (u32, u32);
        let cases: [(u32, Map); 8] = [
            (0, |x, y, _, _| (x, y)),
            (4, |x, y, w, _| (w - 1 - x, y)),
            (8, |x, y, _, h| (x, h - 1 - y)),
            (2, |x, y, w, h| (w - 1 - x, h - 1 - y)),
            (3, |x, y, _, h| (y, h - 1 - x)),
            (1, |x, y, w, _| (w - 1 - y, x)),
            (0xb, |x, y, _, _| (y, x)),
            (7, |x, y, w, h| (w - 1 - y, h - 1 - x)),
        ];
        for format in [Format::Bgra8888, Format::Rgb565, Format::Yuv444] {
            for (transform, map) in cases {
                let ram = ram();
                let (w, h) = (13, 6);
                fill(&ram, format, w, h);
                let (dw, dh) = if transform & 1 != 0 { (h, w) } else { (w, h) };
                run(&ram, &Setup { dw, dh, transform, ..Setup::new(format, format, w, h) }.regs()).unwrap();
                for y in 0..dh { for x in 0..dw {
                    let (sx, sy) = map(x, y, w, h);
                    assert_eq!(peek(&ram, format, DST, x, y), peek(&ram, format, SRC, sx, sy), "{format:?} {transform:#x} ({x},{y})");
                } }
            }
        }
    }

    #[test]
    fn rotated_420_rotates_both_planes() {
        let ram = ram();
        fill(&ram, Format::Yuv420, 12, 8);
        run(&ram, &Setup { dw: 8, dh: 12, transform: 3, ..Setup::new(Format::Yuv420, Format::Yuv420, 12, 8) }.regs()).unwrap();
        for y in 0..12 { for x in 0..8 {
            assert_eq!(bytes(&ram, DST[0] + y * 256 + x, 1), bytes(&ram, SRC[0] + (7 - x) * 256 + y, 1));
        } }
        for y in 0..6 { for x in 0..4 {
            assert_eq!(bytes(&ram, DST[1] + y * 512 + x * 2, 2), bytes(&ram, SRC[1] + (3 - x) * 512 + y * 2, 2));
        } }
    }

    #[test]
    fn interstitial_420_copy_is_exact_and_averages_when_subsampling() {
        let ram = ram();
        fill(&ram, Format::Yuv420, 8, 8);
        let mut regs = Setup::new(Format::Yuv420, Format::Yuv420, 8, 8).regs();
        regs[SRC_FORMAT / 4] &= !COSITED;
        regs[DST_FORMAT / 4] &= !COSITED;
        run(&ram, &regs).unwrap();
        for y in 0..4 { assert_eq!(bytes(&ram, DST[1] + y * 512, 8), bytes(&ram, SRC[1] + y * 512, 8)); }

        for y in 0..2 { poke(&ram, Format::Yuv444, SRC, 0, y, [50, 100 + 40 * y as u8, 60, 255]); }
        let mut regs = Setup::new(Format::Yuv444, Format::Yuv420, 1, 2).regs();
        regs[DST_FORMAT / 4] &= !COSITED;
        run(&ram, &regs).unwrap();
        assert_eq!(bytes(&ram, DST[1], 2), [120, 60]);
    }

    #[test]
    fn crop_and_destination_origin_stay_inside_their_rectangles() {
        for format in [Format::Bgra8888, Format::Yuv420, Format::Yuyv] {
            let ram = ram();
            fill(&ram, format, 32, 32);
            let mut regs = Setup::new(format, format, 8, 8).regs();
            let (sx, sy) = format.subsampling();
            regs[SRC_LUMA_ORIGIN / 4] = 6 << 18 | 4 << 2;
            regs[SRC_CHROMA_ORIGIN / 4] = (6 / sx) << 18 | (4 / sy) << 2;
            regs[DST_ORIGIN / 4] = 10 << 16 | 2;
            run(&ram, &regs).unwrap();
            for y in 0..14 { for x in 0..24 {
                let inside = (10..18).contains(&x) && (2..10).contains(&y);
                let got = peek(&ram, format, DST, x, y);
                if inside { assert_eq!(got, peek(&ram, format, SRC, x - 4, y + 2), "{format:?} ({x},{y})"); }
                else { assert_eq!(got[0], 0, "{format:?} wrote outside at ({x},{y})"); }
            } }
        }
    }

    #[test]
    fn enlarging_a_crop_does_not_bleed_in_neighbours() {
        let ram = ram();
        for y in 0..12 { for x in 0..12 { poke(&ram, Format::Bgra8888, SRC, x, y, [255; 4]); } }
        for y in 4..8 { for x in 4..8 { poke(&ram, Format::Bgra8888, SRC, x, y, [10; 4]); } }
        let mut regs = Setup { dw: 33, dh: 33, ..Setup::new(Format::Bgra8888, Format::Bgra8888, 4, 4) }.regs();
        regs[SRC_LUMA_ORIGIN / 4] = 4 << 18 | 4 << 2;
        // Box filters, so that every tap counts.
        regs[FILTER_X[0] / 4..][..36].fill(16 << 16 | 16);
        regs[FILTER_Y[0] / 4..][..18].fill(32 << 16 | 32);
        run(&ram, &regs).unwrap();
        for y in 0..33 { for x in 0..33 { assert_eq!(peek(&ram, Format::Bgra8888, DST, x, y), [10; 4]); } }
    }

    #[test]
    fn tiled_surfaces_are_4k_tiles_of_256_bytes_by_16_rows() {
        let ram = ram();
        // Two tiles per row, so a 512-byte pitch: 128 BGRA pixels.
        for y in 0..40 { for x in 0..128 {
            let at = SRC[0] + y / 16 * 0x2000 + x * 4 / 256 * 0x1000 + y % 16 * 256 + x * 4 % 256;
            assert!(ram.write(at, &[texel(x, y), 1, 2, 3]));
        } }
        let mut regs = Setup::new(Format::Bgra8888, Format::Bgra8888, 100, 30).regs();
        regs[SRC_FORMAT / 4] |= TILED;
        regs[SRC_STRIDE / 4] = 512;
        regs[SRC_LUMA_ORIGIN / 4] = 20 << 18 | 9 << 2;
        run(&ram, &regs).unwrap();
        for y in 0..30 { for x in 0..100 {
            assert_eq!(bytes(&ram, DST[0] + (y * 256 + x) * 4, 4), [texel(x + 20, y + 9), 1, 2, 3], "({x},{y})");
        } }
        // And back into tiles.
        let mut regs = Setup::new(Format::Bgra8888, Format::Bgra8888, 100, 30).regs();
        regs[SRC_BASE / 4] = DST[0];
        regs[DST_BASE / 4] = SRC[1];
        regs[DST_FORMAT / 4] |= TILED;
        regs[DST_STRIDE / 4] = 512;
        run(&ram, &regs).unwrap();
        assert_eq!(bytes(&ram, SRC[1] + 0x2000 + 0x1000 + 256 * 3 + 4 * 5, 1), [texel(64 + 5 + 20, 19 + 9)]);
    }

    #[test]
    fn every_plane_is_bounded() {
        let end = DRAM_BASE + 0x40_0000;
        for format in [Format::Yuv420, Format::Yuv422, Format::Yuv444, Format::Yuyv, Format::Bgra8888] {
            let planes = if format.biplanar() { 2 } else { 1 };
            for register in [SRC_BASE, DST_BASE] { for plane in 0..planes {
                for transform in [0, 3] { for bad in [end - 16, DRAM_BASE - 64, u32::MAX - 8, 0] {
                    let mut regs = Setup { transform, ..Setup::new(format, format, 16, 16) }.regs();
                    regs[register / 4 + plane] = bad;
                    let result = run(&ram(), &regs);
                    assert!(matches!(result, Err(Fault::Address(_))), "{format:?} {register:#x}+{plane} at {bad:#x}: {result:?}");
                } }
            } }
        }
        // The last legal byte works; one row more does not.
        let mut regs = Setup::new(Format::Bgra8888, Format::Bgra8888, 256, 4).regs();
        regs[DST_BASE / 4] = end - 4096;
        assert_eq!(run(&ram(), &regs), Ok(()));
        regs[DST_SIZE / 4] = 256 << 16 | 5;
        assert_eq!(run(&ram(), &regs), Err(Fault::Address(end)));
    }

    #[test]
    fn hostile_registers_never_panic() {
        let ram = ram();
        let mut engine = Engine::default();
        let mut seed = 0x1234_5678u32;
        let mut next = || { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed };
        for _ in 0..400 {
            let mut regs: Vec<u32> = (0..WORDS).map(|_| next()).collect();
            regs[SRC_SIZE / 4] &= 0x7fff_003f;
            regs[DST_SIZE / 4] &= 0x003f_003f;
            if let Ok(job) = Job::decode(&regs) {
                // Fold all addresses into DRAM so that the whole pipeline runs.
                let _ = job.run(&ram, &mut |a, _| Some(DRAM_BASE + a % 0x40_0000 / PAGE * PAGE), &mut engine);
            }
        }
        for reserved in [1, 7, 8, 9, 0xb, 0xc, 0xd, 0xf] {
            let mut regs = Setup::new(Format::Bgra8888, Format::Bgra8888, 4, 4).regs();
            regs[SRC_FORMAT / 4] = reserved;
            assert_eq!(Job::decode(&regs), Err(Fault::Format(reserved)));
        }
        let mut regs = Setup::new(Format::Bgra8888, Format::Bgra8888, 4, 4).regs();
        regs[DST_SIZE / 4] = 4;
        assert_eq!(Job::decode(&regs), Err(Fault::Empty));
    }

    #[test]
    fn scattered_pages_are_translated_one_by_one() {
        let ram = ram();
        fill(&ram, Format::Bgra8888, 256, 8);
        let job = Job::decode(&Setup::new(Format::Bgra8888, Format::Bgra8888, 256, 8).regs()).unwrap();
        // Swap neighbouring pages of the destination only.
        let mut writes = 0;
        job.run(&ram, &mut |a, w| { writes += u32::from(w); Some(if w { a ^ PAGE } else { a }) }, &mut Engine::default()).unwrap();
        assert_eq!(writes, 2);
        assert_eq!(bytes(&ram, DST[0] + PAGE, 4096), bytes(&ram, SRC[0], 4096));
        assert_eq!(bytes(&ram, DST[0], 4096), bytes(&ram, SRC[0] + PAGE, 4096));
        let fault = job.run(&ram, &mut |a, w| (!w || a < DST[0] + PAGE).then_some(a), &mut Engine::default());
        assert_eq!(fault, Err(Fault::Address(DST[0] + PAGE)));
    }

    #[test]
    fn dither_keeps_the_mean_of_a_flat_area() {
        let ram = ram();
        for y in 0..4 { for x in 0..4 { poke(&ram, Format::Bgra8888, SRC, x, y, [100, 100, 100, 255]); } }
        let mut regs = Setup::new(Format::Bgra8888, Format::Rgb565, 4, 4).regs();
        regs[DITHER / 4] = 3 << 6 | 2 << 3 | 3;
        run(&ram, &regs).unwrap();
        let sum: u32 = (0..16).map(|i| u16::from_le_bytes(bytes(&ram, DST[0] + (i / 4 * 256 + i % 4) * 2, 2).try_into().unwrap()) as u32 >> 11).sum();
        assert_eq!(sum, 200); // 16 * 100 / 8
    }

    struct Rig { ram: Ram, irq: IrqLines, scaler: Scaler }
    impl Rig {
        fn new() -> Self {
            let dart = Dart::new(0x74);
            Self { ram: ram(), irq: IrqLines::default(), scaler: Scaler::new(9, dart.port(2), dart.port(3)) }
        }
        fn write(&mut self, at: usize, v: u32) { self.scaler.write(&Ctx { ram: &self.ram, irq: &self.irq, now: 77 }, at as u32, Size::Word, v) }
        fn read(&mut self, at: usize) -> u32 { self.scaler.read(&Ctx { ram: &self.ram, irq: &self.irq, now: 77 }, at as u32, Size::Word) }
        fn tick(&mut self) { self.scaler.tick(&Ctx { ram: &self.ram, irq: &self.irq, now: 78 }) }
        fn line(&self) -> bool { self.irq.word(0) >> 9 & 1 != 0 }
        fn load(&mut self, regs: &[u32]) {
            for (i, &v) in regs.iter().enumerate().take(VERSION_REG / 4).skip(SRC_FORMAT / 4) { self.write(i * 4, v); }
            self.write(CONTROL, regs[CONTROL / 4]);
        }
        fn or(&mut self, at: usize, v: u32) { let old = self.read(at); self.write(at, old | v); }
    }

    #[test]
    fn driver_start_sequence_completes_with_one_interrupt() {
        let mut rig = Rig::new();
        assert_eq!(rig.read(VERSION_REG), VERSION);
        // Reset as the driver does it: each step is polled.
        rig.or(CONTROL, RESET);
        assert_eq!(rig.read(CONTROL) & RESET, 0);
        rig.or(SRC_FORMAT, 1);
        assert_eq!(rig.read(SRC_FORMAT) & 1, 1);
        rig.or(IRQ_STATUS, 1);
        rig.or(IRQ_ENABLE, 1);

        fill(&rig.ram, Format::Bgra8888, 8, 8);
        rig.load(&Setup::new(Format::Bgra8888, Format::Bgra8888, 8, 8).regs());
        assert_eq!(rig.scaler.deadline(), None);
        rig.or(CONTROL, START);
        assert_eq!(rig.scaler.deadline(), Some(77));
        assert_eq!(rig.read(CONTROL) & START, START);
        assert!(!rig.line());
        rig.tick();
        assert!(rig.line());
        assert_eq!((rig.read(IRQ_STATUS) & 1, rig.read(CONTROL) & START, rig.scaler.deadline()), (1, 0, None));
        assert_eq!(peek(&rig.ram, Format::Bgra8888, DST, 7, 7), peek(&rig.ram, Format::Bgra8888, SRC, 7, 7));
        rig.or(IRQ_STATUS, 1);
        assert!(!rig.line());
        // Preparing the next job with read-modify-write must not restart the block.
        rig.or(CONTROL, MATRIX_ON);
        assert_eq!(rig.scaler.deadline(), None);
    }

    #[test]
    fn masked_completion_is_delivered_when_enabled() {
        let mut rig = Rig::new();
        rig.load(&Setup::new(Format::Bgra8888, Format::Bgra8888, 2, 2).regs());
        rig.or(CONTROL, START);
        rig.tick();
        assert!(!rig.line());
        rig.write(IRQ_ENABLE, 1);
        assert!(rig.line());
        rig.write(IRQ_ENABLE, 0);
        assert!(!rig.line());
    }

    #[test]
    fn a_faulting_job_hangs_until_reset_and_the_block_recovers() {
        let mut rig = Rig::new();
        rig.write(IRQ_ENABLE, 1);
        let mut regs = Setup::new(Format::Bgra8888, Format::Bgra8888, 2, 2).regs();
        regs[SRC_BASE / 4] = 0x1000;
        rig.load(&regs);
        rig.or(CONTROL, START);
        rig.tick();
        assert!(!rig.line());
        assert_eq!(rig.read(CONTROL) & START, START);
        assert_eq!(rig.scaler.last_fault(), Some(Fault::Address(0x1000)));
        rig.or(CONTROL, RESET);
        assert_eq!(rig.read(CONTROL) & (START | RESET), 0);
        rig.load(&Setup::new(Format::Bgra8888, Format::Bgra8888, 2, 2).regs());
        rig.or(CONTROL, START);
        rig.tick();
        assert!(rig.line());
    }

    #[test]
    fn unknown_registers_read_back_and_are_listed() {
        let mut rig = Rig::new();
        rig.write(0x05c, 0x1234_5678);
        assert_eq!(rig.read(0x05c), 0x1234_5678);
        assert_eq!(rig.scaler.read(&Ctx { ram: &rig.ram, irq: &rig.irq, now: 0 }, 0x05e, Size::Half), 0x1234);
        assert_eq!(rig.scaler.unmodelled().collect::<Vec<_>>(), [0x05c]);
    }
}
