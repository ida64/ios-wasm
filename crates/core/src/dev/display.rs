//! H5P display pipe with its CLCD timing generator and dither block, and the MIPI DSI host with the
//! panel behind it.
//!
//! The driver changes layers through a parameter FIFO: packets of register writes tagged with the
//! number of the frame that must pick them up. All layer registers take effect at vertical sync, when
//! they are latched into a [`Frame`]. The panel is already running when the kernel starts.
use crate::bus::{Ctx, Device, IrqLines, Ram, Size};
use std::array;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Release}};
use std::sync::{Arc, Mutex, MutexGuard};

/// Physical address, length and device offset of each register block of [`Display`].
pub const WINDOWS: [(u32, u32, u32); 3] =
    [(0x3a10_0000, 0x7000, 0), (0x3920_0000, 0x2000, CLCD), (0x3930_0000, 0x1000, DITHER)];
pub const PIPE_IRQ: usize = 0x2b;
pub const CLCD_IRQ: usize = 0x2a;
pub const DSI_BASE: u32 = 0x3950_0000;
pub const DSI_SIZE: u32 = 0x1000;
pub const DSI_IRQ: usize = 0x29;

pub const PANEL_WIDTH: u32 = 640;
pub const PANEL_HEIGHT: u32 = 1136;
/// 60 Hz in 24 MHz ticks.
pub const FRAME_TICKS: u64 = 400_000;

// ---- What is on screen ----

/// Named by byte order in memory; 16-bit formats by bit order from the top of the halfword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    Bgra8888,
    Rgba8888,
    Argb4444,
    Argb1555,
    Rgb565,
    /// Luma plane and interleaved CbCr plane; the chroma rectangle gives the subsampling.
    YCbCrBiPlanar,
    /// Y0 Cb Y1 Cr.
    Yuyv,
}
impl PixelFormat {
    fn ui_code(self) -> Option<u32> {
        Some(match self {
            Self::Bgra8888 => 0,
            Self::Rgba8888 => 1,
            Self::Argb4444 => 2,
            Self::Argb1555 => 3,
            Self::Rgb565 => 4,
            Self::YCbCrBiPlanar | Self::Yuyv => return None,
        })
    }
    fn from_ui_code(code: u32) -> Self {
        match code {
            0 => Self::Bgra8888,
            1 => Self::Rgba8888,
            2 => Self::Argb4444,
            3 => Self::Argb1555,
            _ => Self::Rgb565,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect { pub x: u32, pub y: u32, pub w: u32, pub h: u32 }
impl Rect {
    fn new((x, y): (u32, u32), (w, h): (u32, u32)) -> Self { Self { x, y, w, h } }
    fn contains(&self, x: u32, y: u32) -> bool {
        x >= self.x && x - self.x < self.w && y >= self.y && y - self.y < self.h
    }
}

/// How a plane's bytes are found in physical memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pages {
    /// `Plane::base` is a physical address.
    Direct,
    /// Physical addresses of page tables, 1024 entries each. Entry 0 of the first table maps the page
    /// that holds the first byte of the plane; only the low 12 bits of `Plane::base` matter.
    Tables([u32; 64]),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plane { pub base: u32, pub stride: u32, pub pages: Pages }
impl Plane {
    /// Physical address of the byte `offset` into the plane, good to the end of its 4 KiB page.
    /// Guest-controlled; it may lie outside DRAM.
    pub fn locate(&self, ram: &Ram, offset: u32) -> Option<u32> {
        let Pages::Tables(tables) = &self.pages else { return self.base.checked_add(offset) };
        let address = (self.base & 0xfff).checked_add(offset)?;
        let table = *tables.get((address >> 22) as usize)?;
        let entry = ram.read_u32(table & !0xfff | address >> 10 & 0xffc)?;
        (entry & 1 != 0).then_some(entry & !0xfff | address & 0xfff)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind { Ui0, Ui1, Video }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    /// Pixel alpha is ignored.
    Opaque,
    /// Source over, colour already multiplied by alpha.
    Premultiplied,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub kind: LayerKind,
    pub format: PixelFormat,
    /// Only `YCbCrBiPlanar` uses the second plane.
    pub planes: [Plane; 2],
    /// Source rectangle in pixels of each plane.
    pub source: [Rect; 2],
    pub dest: Rect,
    /// Parts of the source, in scan order, that are shown.
    pub regions: [Option<Rect>; 4],
    pub blend: Blend,
    /// Applies to the whole layer, on top of pixel alpha.
    pub alpha: u8,
    pub flip_y: bool,
    /// The layout of tiled surfaces is not known; `compose` skips such layers.
    pub tiled: bool,
    /// Conversion to RGB, for the video layer.
    pub csc: Option<Csc>,
}

/// Colour matrix on 10-bit components: `coef * (in + pre) / 4096 + post`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Csc { pub pre: [i16; 3], pub coef: [i16; 9], pub post: [i16; 3] }
impl Csc {
    pub const IDENTITY: Self = Self { pre: [0; 3], coef: [4096, 0, 0, 0, 4096, 0, 0, 0, 4096], post: [0; 3] };
    pub fn apply(&self, input: [i32; 3]) -> [i32; 3] {
        array::from_fn(|row| {
            let sum: i32 = (0..3).map(|i| i32::from(self.coef[row * 3 + i]) * (input[i] + i32::from(self.pre[i]))).sum();
            ((sum + 2048 >> 12) + i32::from(self.post[row])).clamp(0, 1023)
        })
    }
}

/// Red, green and blue curves: 256 segments each, 10-bit start value in bits 19:10, end value in 9:0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gamma(pub [[u32; 256]; 3]);
impl Gamma {
    /// `value` is a 10-bit component.
    pub fn apply(&self, channel: usize, value: u32) -> u32 {
        let entry = self.0[channel][(value >> 2 & 0xff) as usize];
        let (start, end) = (entry >> 10 & 0x3ff, entry & 0x3ff);
        (start * (4 - (value & 3)) + end * (value & 3) + 2) / 4
    }
}

/// Everything needed to produce one picture. Pixels stay in guest memory.
#[derive(Clone, Debug)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// 0xRRGGBB.
    pub background: u32,
    /// Bottom to top.
    pub layers: [Option<Layer>; 3],
    /// Applied to the blended picture, before gamma.
    pub csc: Csc,
    pub gamma: Option<Arc<Gamma>>,
    /// Changes whenever the description does. The guest may also draw into a surface that is on
    /// screen, so an unchanged number does not mean unchanged pixels.
    pub sequence: u64,
}

/// Picture source for the presenter, usable from any thread.
#[derive(Default)]
pub struct Output { frame: Mutex<Option<Frame>>, panel_on: AtomicBool, vsyncs: AtomicU64 }
impl Output {
    fn frame(&self) -> MutexGuard<'_, Option<Frame>> { self.frame.lock().unwrap_or_else(|e| e.into_inner()) }
    /// `None` while the scan-out or the panel is off.
    pub fn scanout(&self) -> Option<Frame> {
        if !self.panel_on.load(Acquire) { return None }
        self.frame().clone()
    }
    /// Vertical syncs so far; present once per change.
    pub fn vsyncs(&self) -> u64 { self.vsyncs.load(Acquire) }
}

// ---- Software composition ----

/// Remembers the last page of a plane to avoid a table walk per pixel.
struct Cursor<'a> { plane: &'a Plane, ram: &'a Ram, page: Option<(u32, Option<u32>)> }
impl<'a> Cursor<'a> {
    fn new(plane: &'a Plane, ram: &'a Ram) -> Self { Self { plane, ram, page: None } }
    fn pixel<const N: usize>(&mut self, x: u32, y: u32) -> Option<[u8; N]> {
        let offset = y.checked_mul(self.plane.stride)?.checked_add(x.checked_mul(N as u32)?)?;
        let address = (self.plane.base & 0xfff).checked_add(offset)?;
        let page = match self.page {
            Some((number, page)) if number == address >> 12 => page,
            _ => {
                let page = self.plane.locate(self.ram, offset).map(|pa| pa & !0xfff);
                self.page = Some((address >> 12, page));
                page
            }
        }?;
        let mut bytes = [0; N];
        self.ram.read(page | address & 0xfff, &mut bytes).then_some(bytes)
    }
}

fn mul255(a: u32, b: u32) -> u32 { (a * b + 127) / 255 }
/// Widens the `bits`-wide field at `shift` to 8 bits.
fn widen(value: u16, shift: u32, bits: u32) -> u8 {
    let v = u32::from(value) >> shift & (1 << bits) - 1;
    (v * 255 / ((1 << bits) - 1)) as u8
}

impl Layer {
    /// Red, green, blue, alpha.
    fn sample(&self, cursors: &mut [Cursor; 2], x: u32, y: u32) -> Option<[u8; 4]> {
        let [first, second] = cursors;
        let ycbcr = |y: u8, cb: u8, cr: u8| {
            let rgb = self.csc.unwrap_or(Csc::IDENTITY).apply([y, cb, cr].map(|c| i32::from(c) << 2));
            [(rgb[0] >> 2) as u8, (rgb[1] >> 2) as u8, (rgb[2] >> 2) as u8, 255]
        };
        Some(match self.format {
            PixelFormat::Bgra8888 => {
                let [b, g, r, a] = first.pixel(x, y)?;
                [r, g, b, a]
            }
            PixelFormat::Rgba8888 => first.pixel(x, y)?,
            PixelFormat::Argb4444 => {
                let v = u16::from_le_bytes(first.pixel(x, y)?);
                [widen(v, 8, 4), widen(v, 4, 4), widen(v, 0, 4), widen(v, 12, 4)]
            }
            PixelFormat::Argb1555 => {
                let v = u16::from_le_bytes(first.pixel(x, y)?);
                [widen(v, 10, 5), widen(v, 5, 5), widen(v, 0, 5), widen(v, 15, 1)]
            }
            PixelFormat::Rgb565 => {
                let v = u16::from_le_bytes(first.pixel(x, y)?);
                [widen(v, 11, 5), widen(v, 5, 6), widen(v, 0, 5), 255]
            }
            PixelFormat::YCbCrBiPlanar => {
                let [luma] = first.pixel(x, y)?;
                let [l, c] = &self.source;
                let cx = c.x + ((x - l.x) * c.w / l.w).min(c.w.saturating_sub(1));
                let cy = c.y + ((y - l.y) * c.h / l.h).min(c.h.saturating_sub(1));
                let [cb, cr] = second.pixel(cx, cy)?;
                ycbcr(luma, cb, cr)
            }
            PixelFormat::Yuyv => {
                let [y0, cb, y1, cr] = first.pixel(x / 2, y)?;
                ycbcr(if x & 1 == 0 { y0 } else { y1 }, cb, cr)
            }
        })
    }

    fn draw(&self, ram: &Ram, width: u32, height: u32, out: &mut [u8]) {
        let (source, dest) = (self.source[0], self.dest);
        if self.tiled || source.w == 0 || source.h == 0 { return }
        let mut cursors = [Cursor::new(&self.planes[0], ram), Cursor::new(&self.planes[1], ram)];
        for y in dest.y..(dest.y + dest.h).min(height) {
            let row = (2 * (y - dest.y) + 1) * source.h / (2 * dest.h);
            let line = source.y + if self.flip_y { source.h - 1 - row } else { row };
            for x in dest.x..(dest.x + dest.w).min(width) {
                let column = source.x + (2 * (x - dest.x) + 1) * source.w / (2 * dest.w);
                if !self.regions.iter().flatten().any(|r| r.contains(column, source.y + row)) { continue }
                let Some(pixel) = self.sample(&mut cursors, column, line) else { continue };
                let layer_alpha = u32::from(self.alpha);
                let keep = 255 - match self.blend {
                    Blend::Opaque => layer_alpha,
                    Blend::Premultiplied => mul255(pixel[3].into(), layer_alpha),
                };
                let at = (y as usize * width as usize + x as usize) * 4;
                for (old, new) in out[at..at + 3].iter_mut().zip(pixel) {
                    *old = (mul255(new.into(), layer_alpha) + mul255((*old).into(), keep)).min(255) as u8;
                }
            }
        }
    }
}

/// Renders `frame` into `out` as `width * height` pixels of R, G, B, 255. Scaling picks the nearest
/// pixel; unmapped pixels are transparent. Returns `false` if `out` has the wrong length.
pub fn compose(frame: &Frame, ram: &Ram, out: &mut [u8]) -> bool {
    if out.len() as u64 != u64::from(frame.width) * u64::from(frame.height) * 4 { return false }
    let [_, r, g, b] = frame.background.to_be_bytes();
    for pixel in out.chunks_exact_mut(4) { pixel.copy_from_slice(&[r, g, b, 255]) }
    for layer in frame.layers.iter().flatten() { layer.draw(ram, frame.width, frame.height, out) }
    if frame.csc == Csc::IDENTITY && frame.gamma.is_none() { return true }
    for pixel in out.chunks_exact_mut(4) {
        let wide = array::from_fn(|i| i32::from(pixel[i]) << 2 | i32::from(pixel[i]) >> 6);
        for (channel, value) in frame.csc.apply(wide).into_iter().enumerate() {
            let value = value as u32;
            pixel[channel] = (frame.gamma.as_ref().map_or(value, |g| g.apply(channel, value)) >> 2) as u8;
        }
    }
    true
}

// ---- Registers ----

const CLCD: u32 = 0x8000;
const DITHER: u32 = 0xa000;
const SPAN: u32 = 0xb000;

const INT_ENABLE: u32 = 0x1028;
const INT_STATUS: u32 = 0x102c;
const SCREEN_SIZE: u32 = 0x1030;
const FRAME_COUNT: u32 = 0x1034;
const ENABLE: u32 = 0x1038;
const FIFO_DATA: u32 = 0x103c;
/// Packets waiting in the FIFO.
const FIFO_LEVEL: u32 = 0x1044;
/// Frame number of the last packet applied.
const FIFO_DONE: u32 = 0x1048;
const FIFO_FLUSH: u32 = 0x1050;
const BACKGROUND: u32 = 0x203c;
/// Three stages, bottom to top.
const BLEND: u32 = 0x2040;
const POST_COEF: u32 = 0x2068;
const POST_OFFSET: u32 = 0x208c;

const VIDEO_PRE: u32 = 0x3020;
const VIDEO_COEF: u32 = 0x302c;
const VIDEO_FORMAT: u32 = 0x3070;
const VIDEO_SOURCE: u32 = 0x3074;
const VIDEO_BASE: u32 = 0x307c;
const VIDEO_STRIDE: u32 = 0x3088;
const VIDEO_SIZE: u32 = 0x3094;
const VIDEO_DEST_SIZE: u32 = 0x309c;
const VIDEO_DEST: u32 = 0x30a0;
const VIDEO_MMU: u32 = 0x3d58;
const VIDEO_TABLES: [(u32, usize); 2] = [(0x3d70, 32), (0x3df0, 16)];

/// First UI layer; the second is 0x1000 further.
const UI: u32 = 0x4000;
const UI_FORMAT: u32 = 0x40;
const UI_BASE: u32 = 0x44;
const UI_STRIDE: u32 = 0x48;
const UI_SOURCE: u32 = 0x4c;
const UI_SIZE: u32 = 0x50;
const UI_DEST: u32 = 0x54;
const UI_DEST_SIZE: u32 = 0x58;
const UI_REGIONS: u32 = 0x5c;
const UI_REGION_START: u32 = 0x60;
const UI_REGION_END: u32 = 0x70;
const UI_MMU: u32 = 0x90;
const UI_TABLES: u32 = 0x98;

const FORMAT_LINEAR: u32 = 1 << 0;
const FORMAT_FLIP_Y: u32 = 1 << 1;

const INT_VSYNC: u32 = 1 << 0;
const INT_FIFO_ALIGN: u32 = 1 << 6;
/// A packet that asked for it was applied. The driver polls this bit without enabling it.
const INT_PACKET: u32 = 1 << 8;
const INT_FIFO_OVERFLOW: u32 = 1 << 9;

const PACKET_START: u32 = 1 << 31;
const PACKET_REPORT: u32 = 1 << 29;
/// The driver never has more than this many words outstanding.
const FIFO_WORDS: usize = 0x800;

const CLCD_CONTROL: u32 = CLCD;
const CLCD_SOFT_RESET: u32 = 1 << 8;
const CLCD_INT_MASTER: u32 = CLCD + 0x08;
const CLCD_INT_ACK: u32 = CLCD + 0x0c;
const CLCD_VERSION: u32 = CLCD + 0x10;
const GAMMA_CONTROL: u32 = CLCD + 0x2c;
const GAMMA_ENABLE: u32 = 1 << 0;
/// The driver waits for this bit to clear, without a timeout, before it touches the tables.
const GAMMA_LOAD: u32 = 1 << 6;
/// Bit 0 set means the tables are in use; also polled without a timeout.
const GAMMA_BUSY: u32 = CLCD + 0x30;
const TABLE_INDEX: u32 = CLCD + 0x34;
const TABLE_INCREMENT: u32 = 1 << 16;
const TABLE_WRITE: u32 = CLCD + 0x38;
const TABLE_READ: u32 = CLCD + 0x3c;
const OTF_CONTROL: u32 = CLCD + 0x50;
const OTF_ENABLE: u32 = 1 << 0;
const OTF_STOPPED: u32 = 1 << 1;
const OTF_STATE: u32 = CLCD + 0x54;
const OTF_STATE_MASK: u32 = 7 << 6;
const OTF_ACTIVE: u32 = 3 << 6;
const OTF_FRONT_PORCH: u32 = 4 << 6;
const OTF_VERTICAL: u32 = CLCD + 0x58;
const OTF_HORIZONTAL: u32 = CLCD + 0x5c;
const OTF_SIZE: u32 = CLCD + 0x60;
const OTF_INT_ENABLE: u32 = CLCD + 0x64;
const OTF_INT_STATUS: u32 = CLCD + 0x68;
/// Both interrupts the driver knows are once-per-frame events.
const OTF_INTS: u32 = 1 << 0 | 1 << 2;
const PICTURE_LEVEL: u32 = CLCD + 0x70;
/// The driver's starting value, and the last one for which it leaves the backlight at full power.
const PICTURE_LEVEL_NEUTRAL: u32 = 0x889;

/// Selector of the red gamma table in `TABLE_INDEX` bits 15:12; green and blue follow.
const GAMMA_TABLES: usize = 4;

fn pair(value: u32, mask: u32) -> (u32, u32) { (value >> 16 & mask, value & mask) }
fn sign11(value: u32) -> i16 { ((value << 21) as i32 >> 21) as i16 }

fn modelled(offset: u32) -> bool {
    match offset {
        INT_ENABLE..=FIFO_DATA | FIFO_LEVEL | FIFO_DONE | FIFO_FLUSH | BACKGROUND..=0x2048 => true,
        POST_COEF..=0x2094 | VIDEO_PRE..=0x304c | VIDEO_FORMAT..=0x3080 | VIDEO_STRIDE..=0x308c => true,
        VIDEO_SIZE..=VIDEO_DEST | VIDEO_MMU..=0x3d5c | 0x3d70..=0x3e2c => true,
        0x4000..=0x5fff => matches!(offset & 0xfff, UI_FORMAT..=0x7c | UI_MMU | UI_TABLES..=0x194),
        CLCD_CONTROL | CLCD_INT_MASTER | CLCD_INT_ACK | GAMMA_CONTROL..=TABLE_READ => true,
        OTF_CONTROL | OTF_STATE | OTF_INT_ENABLE | OTF_INT_STATUS | PICTURE_LEVEL => true,
        _ => false,
    }
}

/// What the boot loader left on screen: `PANEL_WIDTH` x `PANEL_HEIGHT` pixels at a physical address.
#[derive(Clone, Copy, Debug)]
pub struct BootFramebuffer {
    pub base: u32,
    /// Bytes per line, a multiple of 128.
    pub stride: u32,
    /// Any RGB format. The kernel recognises `Bgra8888`, `Rgba8888` and `Rgb565`.
    pub format: PixelFormat,
}

struct Packet { frame: u16, report: bool, words: usize }
/// A packet whose words are still arriving.
struct Incoming { packet: Packet, left: usize, dropped: bool }

pub struct Display {
    regs: Box<[u32]>,
    noted: Box<[u64]>,
    tables: Box<[[u32; 256]; 8]>,
    gamma: Arc<Gamma>,
    fifo: VecDeque<u32>,
    packets: VecDeque<Packet>,
    incoming: Option<Incoming>,
    /// Layer state changed since the last latch.
    dirty: bool,
    sequence: u64,
    /// `None` while the timing generator is off.
    next_vsync: Option<u64>,
    output: Arc<Output>,
}

impl Display {
    /// Starts with `boot` on screen and the first vertical sync one frame after time 0.
    pub fn new(boot: BootFramebuffer) -> Self {
        assert!(boot.stride % 128 == 0, "unaligned framebuffer stride");
        let mut tables = Box::new([[0; 256]; 8]);
        for table in &mut tables[GAMMA_TABLES..GAMMA_TABLES + 3] {
            for (i, entry) in (0u32..).zip(table) { *entry = 4 * i << 10 | (4 * i + 4).min(1023) }
        }
        let mut display = Self {
            regs: vec![0; SPAN as usize / 4].into(),
            noted: vec![0; SPAN as usize / 256].into(),
            gamma: Arc::new(Gamma(array::from_fn(|i| tables[GAMMA_TABLES + i]))),
            tables,
            fifo: VecDeque::with_capacity(FIFO_WORDS),
            packets: VecDeque::with_capacity(FIFO_WORDS),
            incoming: None,
            dirty: true,
            sequence: 0,
            next_vsync: Some(FRAME_TICKS),
            output: Arc::new(Output { panel_on: AtomicBool::new(true), ..Default::default() }),
        };
        let code = boot.format.ui_code().expect("the boot framebuffer must be RGB");
        let size = PANEL_WIDTH << 16 | PANEL_HEIGHT;
        let identity = [0, 4, 8].map(|i| (POST_COEF + 4 * i, 0x1000));
        for (offset, value) in identity.into_iter().chain([
            (SCREEN_SIZE, size),
            (ENABLE, 0x101),
            (BLEND, 0xff_0202),
            (UI + UI_FORMAT, 0x1000 | code << 8 | FORMAT_LINEAR),
            (UI + UI_BASE, boot.base),
            (UI + UI_STRIDE, boot.stride | 3),
            (UI + UI_SIZE, size),
            (UI + UI_DEST_SIZE, size),
            (UI + UI_REGIONS, 1),
            (UI + UI_REGION_END, size),
            (OTF_CONTROL, OTF_ENABLE),
            // Porches and sync widths minus one, ten bits each. The driver only saves and restores them.
            (OTF_VERTICAL, 7 << 20 | 7 << 10 | 7),
            (OTF_HORIZONTAL, 31 << 20 | 31 << 10 | 31),
            (OTF_SIZE, size),
            // From 0x3000a on the driver tells user space that tiled surfaces are welcome.
            (CLCD_VERSION, 0x3_0009),
            (PICTURE_LEVEL, PICTURE_LEVEL_NEUTRAL),
        ]) {
            display.regs[offset as usize / 4] = value;
        }
        display.latch();
        display
    }
    /// The picture as of the last vertical sync.
    pub fn scanout(&self) -> Option<Frame> { self.output.scanout() }
    /// The same for other threads, and for [`Dsi::new`], whose panel can blank it.
    pub fn output(&self) -> Arc<Output> { self.output.clone() }
    /// Device offsets (see [`WINDOWS`]) the guest used that are only stored.
    pub fn unmodelled(&self) -> Vec<u32> { noted(&self.noted) }

    fn reg(&self, offset: u32) -> u32 { self.regs[offset as usize / 4] }
    fn set(&mut self, offset: u32, value: u32) { self.regs[offset as usize / 4] = value }

    fn update_irqs(&self, irq: &IrqLines) {
        irq.set(PIPE_IRQ, self.reg(INT_STATUS) & self.reg(INT_ENABLE) != 0);
        let clcd = self.reg(OTF_INT_STATUS) & self.reg(OTF_INT_ENABLE) != 0;
        irq.set(CLCD_IRQ, clcd && self.reg(CLCD_INT_MASTER) & 1 != 0);
    }

    // -- Parameter FIFO --

    fn fifo_used(&self) -> usize {
        let incoming = self.incoming.as_ref().map_or(0, |i| if i.dropped { 0 } else { i.left + 1 });
        self.fifo.len() + self.packets.len() + incoming
    }
    fn fifo_write(&mut self, value: u32) {
        let Some(incoming) = &mut self.incoming else {
            if value & PACKET_START == 0 {
                self.regs[INT_STATUS as usize / 4] |= INT_FIFO_ALIGN;
                return;
            }
            let words = (value >> 16 & 0x7ff) as usize;
            let dropped = self.fifo_used() + words + 1 > FIFO_WORDS;
            if dropped { self.regs[INT_STATUS as usize / 4] |= INT_FIFO_OVERFLOW }
            let packet = Packet { frame: value as u16, report: value & PACKET_REPORT != 0, words };
            self.incoming = Some(Incoming { packet, left: words, dropped });
            return self.fifo_close();
        };
        if !incoming.dropped { self.fifo.push_back(value) }
        incoming.left -= 1;
        self.fifo_close();
    }
    fn fifo_close(&mut self) {
        if let Some(done) = self.incoming.take_if(|i| i.left == 0) && !done.dropped {
            self.packets.push_back(done.packet);
        }
    }
    fn fifo_flush(&mut self) {
        self.fifo.clear();
        self.packets.clear();
        self.incoming = None;
    }
    /// Applies every packet due at `frame`. One that is late still counts: later packets rely on it.
    fn fifo_apply(&mut self, frame: u16) {
        while let Some(packet) = self.packets.pop_front_if(|p| p.frame.wrapping_sub(frame) as i16 <= 0) {
            let mut left = packet.words;
            while left != 0 {
                left -= 1;
                let command = self.fifo.pop_front().unwrap_or(0);
                let count = (command >> 16 & 0x1ff) as usize;
                if count > left { self.regs[INT_STATUS as usize / 4] |= INT_FIFO_ALIGN }
                for i in 0..count.min(left) as u32 {
                    let value = self.fifo.pop_front().unwrap_or(0);
                    self.packet_store((command & 0xfffc) + 4 * i, value);
                }
                left -= count.min(left);
            }
            self.set(FIFO_DONE, packet.frame.into());
            if packet.report { self.regs[INT_STATUS as usize / 4] |= INT_PACKET }
        }
    }
    fn packet_store(&mut self, offset: u32, value: u32) {
        match offset {
            INT_ENABLE | INT_STATUS | FRAME_COUNT | FIFO_DATA..=FIFO_FLUSH => self.note(offset),
            0x1000..0x7000 => {
                if !modelled(offset) { self.note(offset) }
                self.set(offset, value);
                self.dirty = true;
            }
            _ => {}
        }
    }

    // -- Vertical sync --

    fn vsync(&mut self) {
        let frame = self.reg(FRAME_COUNT).wrapping_add(1) & 0xffff;
        self.set(FRAME_COUNT, frame);
        self.fifo_apply(frame as u16);
        if self.dirty { self.latch() }
        self.regs[INT_STATUS as usize / 4] |= INT_VSYNC;
        self.regs[OTF_INT_STATUS as usize / 4] |= OTF_INTS;
        self.output.vsyncs.fetch_add(1, Release);
    }
    fn latch(&mut self) {
        self.dirty = false;
        self.sequence += 1;
        let (width, height) = pair(self.reg(SCREEN_SIZE), 0x7ff);
        let frame = Frame {
            width,
            height,
            background: self.reg(BACKGROUND) & 0xff_ffff,
            layers: array::from_fn(|i| self.layer(self.reg(BLEND + 4 * i as u32))),
            csc: Csc {
                pre: [0; 3],
                coef: array::from_fn(|i| self.reg(POST_COEF + 4 * i as u32) as i16),
                post: array::from_fn(|i| sign11(self.reg(POST_OFFSET + 4 * i as u32))),
            },
            gamma: (self.reg(GAMMA_CONTROL) & GAMMA_ENABLE != 0).then(|| self.gamma.clone()),
            sequence: self.sequence,
        };
        *self.output.frame() = Some(frame);
    }
    /// The layer a blend stage shows: source in bits 1:0, mode in 9:8, layer alpha in 23:16.
    fn layer(&self, stage: u32) -> Option<Layer> {
        let blend = match stage >> 8 & 3 {
            0 => return None,
            1 => Blend::Opaque,
            _ => Blend::Premultiplied,
        };
        let alpha = (stage >> 16) as u8;
        let enabled = |bit: u32| self.reg(ENABLE) >> bit & 1 != 0;
        let layer = match stage & 3 {
            1 if enabled(10) => self.video_layer(blend, alpha),
            2 if enabled(8) => self.ui_layer(LayerKind::Ui0, UI, blend, alpha),
            3 if enabled(9) => self.ui_layer(LayerKind::Ui1, UI + 0x1000, blend, alpha),
            _ => return None,
        };
        let visible = |r: &Rect| r.w != 0 && r.h != 0;
        (visible(&layer.source[0]) && visible(&layer.dest)).then_some(layer)
    }
    fn plane(&self, base: u32, stride: u32, mmu: u32, tables: (u32, usize)) -> Plane {
        let (first, count) = tables;
        let pages = if self.reg(mmu) & 1 == 0 { Pages::Direct } else {
            Pages::Tables(array::from_fn(|i| if i < count { self.reg(first + 4 * i as u32) } else { 0 }))
        };
        Plane { base: self.reg(base), stride: self.reg(stride) & !0x7f, pages }
    }
    fn ui_layer(&self, kind: LayerKind, at: u32, blend: Blend, alpha: u8) -> Layer {
        let format = self.reg(at + UI_FORMAT);
        let plane = self.plane(at + UI_BASE, at + UI_STRIDE, at + UI_MMU, (at + UI_TABLES, 64));
        let source = Rect::new(pair(self.reg(at + UI_SOURCE), 0x1fff), pair(self.reg(at + UI_SIZE), 0x7ff));
        Layer {
            kind,
            format: PixelFormat::from_ui_code(format >> 8 & 7),
            planes: [plane; 2],
            source: [source; 2],
            dest: Rect::new(pair(self.reg(at + UI_DEST), 0x7ff), pair(self.reg(at + UI_DEST_SIZE), 0x7ff)),
            regions: array::from_fn(|i| {
                let start = pair(self.reg(at + UI_REGION_START + 4 * i as u32), 0x3fff);
                let end = pair(self.reg(at + UI_REGION_END + 4 * i as u32), 0x3fff);
                (self.reg(at + UI_REGIONS) >> i & 1 != 0)
                    .then(|| Rect::new(start, (end.0.saturating_sub(start.0), end.1.saturating_sub(start.1))))
            }),
            blend,
            alpha,
            flip_y: format & FORMAT_FLIP_Y != 0,
            tiled: format & FORMAT_LINEAR == 0,
            csc: None,
        }
    }
    fn video_layer(&self, blend: Blend, alpha: u8) -> Layer {
        let format = self.reg(VIDEO_FORMAT);
        let source = array::from_fn(|i| {
            let i = 4 * i as u32;
            Rect::new(pair(self.reg(VIDEO_SOURCE + i), 0x1fff), pair(self.reg(VIDEO_SIZE + i), 0x7ff))
        });
        Layer {
            kind: LayerKind::Video,
            format: if format >> 8 & 7 == 2 { PixelFormat::Yuyv } else { PixelFormat::YCbCrBiPlanar },
            planes: array::from_fn(|i| {
                let at = 4 * i as u32;
                self.plane(VIDEO_BASE + at, VIDEO_STRIDE + at, VIDEO_MMU + at, VIDEO_TABLES[i])
            }),
            source,
            dest: Rect::new(pair(self.reg(VIDEO_DEST), 0x7ff), pair(self.reg(VIDEO_DEST_SIZE), 0x7ff)),
            regions: [Some(source[0]), None, None, None],
            blend,
            alpha,
            flip_y: false,
            tiled: format & FORMAT_LINEAR == 0,
            csc: Some(Csc {
                pre: array::from_fn(|i| sign11(self.reg(VIDEO_PRE + 4 * i as u32))),
                coef: array::from_fn(|i| self.reg(VIDEO_COEF + 4 * i as u32) as i16),
                post: [0; 3],
            }),
        }
    }

    // -- Register access --

    fn note(&mut self, offset: u32) { note(&mut self.noted, offset) }

    fn load(&self, now: u64, offset: u32) -> u32 {
        match offset {
            FIFO_DATA | FIFO_FLUSH | GAMMA_BUSY | CLCD_INT_ACK => 0,
            FIFO_LEVEL => self.packets.len() as u32,
            OTF_CONTROL => self.reg(offset) & !OTF_STOPPED | if self.next_vsync.is_none() { OTF_STOPPED } else { 0 },
            OTF_STATE => {
                let state = match self.next_vsync {
                    None => 0,
                    // The sync interrupt marks the end of the picture; blanking takes 2% of a frame.
                    Some(next) if next.saturating_sub(now) > FRAME_TICKS / 50 * 49 => OTF_FRONT_PORCH,
                    Some(_) => OTF_ACTIVE,
                };
                self.reg(offset) & !OTF_STATE_MASK | state
            }
            TABLE_READ => {
                let index = self.reg(TABLE_INDEX);
                self.tables.get((index >> 12 & 0xf) as usize).map_or(0, |t| t[index as usize & 0xff])
            }
            _ => self.reg(offset),
        }
    }
    /// `bits` holds the written bytes in place, `value` the whole new word.
    fn store(&mut self, now: u64, offset: u32, bits: u32, value: u32) {
        match offset {
            INT_STATUS | OTF_INT_STATUS => self.regs[offset as usize / 4] &= !bits,
            FRAME_COUNT => self.set(offset, value & 0xffff),
            FIFO_DATA => self.fifo_write(value),
            FIFO_FLUSH => if value & 1 != 0 { self.fifo_flush() },
            FIFO_LEVEL | FIFO_DONE | CLCD_INT_ACK | CLCD_VERSION | GAMMA_BUSY | TABLE_READ | PICTURE_LEVEL => {}
            CLCD_CONTROL => {
                if value & CLCD_SOFT_RESET != 0 {
                    self.set(OTF_INT_STATUS, 0);
                    self.set(OTF_INT_ENABLE, 0);
                    self.set(CLCD_INT_MASTER, 0);
                    self.set_running(now, false);
                }
                self.set(offset, value & !CLCD_SOFT_RESET);
            }
            GAMMA_CONTROL => {
                if value & GAMMA_LOAD != 0 {
                    self.gamma = Arc::new(Gamma(array::from_fn(|i| self.tables[GAMMA_TABLES + i])));
                }
                self.set(offset, value & !GAMMA_LOAD);
                self.dirty = true;
            }
            TABLE_WRITE => {
                let index = self.reg(TABLE_INDEX);
                if let Some(table) = self.tables.get_mut((index >> 12 & 0xf) as usize) {
                    table[index as usize & 0xff] = value & 0xff_ffff;
                }
                if index & TABLE_INCREMENT != 0 { self.set(TABLE_INDEX, index & !0xff | index.wrapping_add(1) & 0xff) }
            }
            OTF_CONTROL => {
                self.set(offset, value);
                self.set_running(now, value & OTF_ENABLE != 0);
            }
            _ => {
                self.set(offset, value);
                self.dirty |= offset < CLCD;
            }
        }
    }
    fn set_running(&mut self, now: u64, running: bool) {
        if running == self.next_vsync.is_some() { return }
        self.next_vsync = running.then(|| now.saturating_add(FRAME_TICKS));
        if !running {
            self.regs[OTF_CONTROL as usize / 4] &= !OTF_ENABLE;
            *self.output.frame() = None;
        }
        // The first frame after a restart must be published again.
        self.dirty = true;
    }
}

impl Device for Display {
    fn read(&mut self, ctx: &Ctx, offset: u32, size: Size) -> u32 {
        if offset >= SPAN { return 0 }
        if !modelled(offset & !3) { self.note(offset & !3) }
        extract(self.load(ctx.now, offset & !3), offset, size)
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        if offset >= SPAN { return }
        let (bits, mask) = place(offset, size, value);
        let offset = offset & !3;
        if !modelled(offset) { self.note(offset) }
        let merged = if mask == u32::MAX { bits } else { self.load(ctx.now, offset) & !mask | bits };
        self.store(ctx.now, offset, bits, merged);
        self.update_irqs(ctx.irq);
    }
    fn deadline(&self) -> Option<u64> { self.next_vsync }
    fn tick(&mut self, ctx: &Ctx) {
        let Some(due) = self.next_vsync.filter(|&t| t <= ctx.now) else { return };
        // Frames nobody was there to see are skipped; the phase is kept.
        let periods = (ctx.now - due) / FRAME_TICKS + 1;
        self.next_vsync = Some(due.saturating_add(periods * FRAME_TICKS));
        self.vsync();
        self.update_irqs(ctx.irq);
    }
}

fn extract(word: u32, offset: u32, size: Size) -> u32 {
    let value = word >> (8 * (offset & 3));
    match size { Size::Byte => value & 0xff, Size::Half => value & 0xffff, Size::Word => value }
}
/// The written bytes at their place in the word, and the mask that covers them.
fn place(offset: u32, size: Size, value: u32) -> (u32, u32) {
    let shift = 8 * (offset & 3);
    let mask = match size { Size::Byte => 0xff, Size::Half => 0xffff, Size::Word => u32::MAX } << shift;
    (value << shift & mask, mask)
}
fn note(bits: &mut [u64], offset: u32) { bits[offset as usize / 256] |= 1 << (offset / 4 % 64) }
fn noted(bits: &[u64]) -> Vec<u32> {
    (0..bits.len() as u32 * 64).filter(|i| bits[*i as usize / 64] >> (i % 64) & 1 != 0).map(|i| i * 4).collect()
}

// ---- MIPI DSI ----

const DSI_STATUS: u32 = 0x00;
const DSI_RESET: u32 = 0x04;
const DSI_CLOCK: u32 = 0x08;
const DSI_CONFIG: u32 = 0x10;
const DSI_ESCAPE: u32 = 0x14;
const DSI_RESOLUTION: u32 = 0x18;
const DSI_INT_STATUS: u32 = 0x2c;
/// A set bit blocks the interrupt.
const DSI_INT_MASK: u32 = 0x30;
const DSI_HEADER: u32 = 0x34;
const DSI_PAYLOAD: u32 = 0x38;
const DSI_RECEIVE: u32 = 0x3c;
const DSI_FIFO: u32 = 0x44;
const DSI_PLL: u32 = 0x4c;

const STATUS_STOP_CLOCK: u32 = 1 << 8;
const STATUS_ULPS_CLOCK: u32 = 1 << 9;
const STATUS_HS_READY: u32 = 1 << 10;
const STATUS_RESET_DONE: u32 = 1 << 20;
const STATUS_PLL_STABLE: u32 = 1 << 31;
const CLOCK_HS_REQUEST: u32 = 1 << 31;
const PLL_ENABLE: u32 = 1 << 23;
const FIFO_RECEIVE_EMPTY: u32 = 1 << 24;

const DSI_INT_ACK_ERROR: u32 = 1 << 16;
const DSI_INT_RECEIVED: u32 = 1 << 18;
const DSI_INT_TURNAROUND: u32 = 1 << 25;
const DSI_INT_RESET_DONE: u32 = 1 << 30;

const PAYLOAD_WORDS: usize = 512;

/// Ultra-low-power state of the clock lane or of the data lanes.
#[derive(Default)]
struct Ulps { requested: bool, active: bool, leaving: bool }
impl Ulps {
    fn update(&mut self, request: bool, exit: bool) {
        self.active = !exit && request && (self.active || !self.requested);
        self.requested = request;
        self.leaving = exit;
    }
    fn stopped(&self) -> bool { !self.active && !self.leaving }
}

struct Panel { id: u32, awake: bool, on: bool, max_return: usize }
impl Panel {
    /// `false` if the command is not known.
    fn command(&mut self, command: u8) -> bool {
        match command {
            0x00 => {}
            0x01 => (self.awake, self.on) = (false, false),
            0x10 => self.awake = false,
            0x11 => self.awake = true,
            0x28 => self.on = false,
            0x29 => self.on = true,
            _ => return false,
        }
        true
    }
    /// The standard identification and status reads of MIPI DCS.
    fn read(&self, command: u8) -> Option<([u8; 4], usize)> {
        let id = self.id.to_le_bytes();
        Some(match command {
            0x04 => ([id[0], id[1], id[2], 0], 3),
            0x0a => ([8 | u8::from(self.awake) << 4 | u8::from(self.on) << 2, 0, 0, 0], 1),
            0x0c => ([0x77, 0, 0, 0], 1),
            0xa1 => (id, 4),
            0xda..=0xdc => ([id[usize::from(command - 0xda)], 0, 0, 0], 1),
            _ => return None,
        })
    }
}

/// The DSI host controller and the panel. Register state at power-on is that of a running link.
pub struct Dsi {
    regs: [u32; DSI_SIZE as usize / 4],
    noted: [u64; DSI_SIZE as usize / 256],
    clock: Ulps,
    data: Ulps,
    payload: VecDeque<u32>,
    received: VecDeque<u32>,
    panel: Panel,
    /// Bit n of word n / 64: DCS or generic command n was sent and is not modelled.
    commands: [u64; 4],
    output: Arc<Output>,
}
impl Dsi {
    /// `panel_id` must equal the device tree's `lcd-panel-id`. The kernel's panel driver does not
    /// start if that is 0.
    pub fn new(output: Arc<Output>, panel_id: u32) -> Self {
        let mut regs = [0; DSI_SIZE as usize / 4];
        for (offset, value) in [
            // Four lanes, video mode, 24 bits per pixel.
            (DSI_CLOCK, CLOCK_HS_REQUEST | 1 << 28 | 1 << 24 | 0x1f << 19 | 4),
            (DSI_CONFIG, 1 << 25 | 7 << 12 | 3 << 5 | 0x1f),
            (DSI_RESOLUTION, 1 << 31 | PANEL_HEIGHT << 16 | PANEL_WIDTH),
            (DSI_INT_MASK, u32::MAX),
            (DSI_PLL, 0xf << 24 | PLL_ENABLE),
        ] {
            regs[offset as usize / 4] = value;
        }
        output.panel_on.store(true, Release);
        Self {
            regs,
            noted: [0; _],
            clock: Ulps::default(),
            data: Ulps::default(),
            payload: VecDeque::with_capacity(PAYLOAD_WORDS),
            received: VecDeque::with_capacity(2),
            panel: Panel { id: panel_id, awake: true, on: true, max_return: 1 },
            commands: [0; 4],
            output,
        }
    }
    /// Register offsets the guest used that are only stored.
    pub fn unmodelled(&self) -> Vec<u32> { noted(&self.noted) }
    /// Panel commands the guest sent that had no effect.
    pub fn unknown_commands(&self) -> Vec<u8> {
        (0..=255).filter(|c| self.commands[usize::from(c / 64)] >> (c % 64) & 1 != 0).collect()
    }

    fn reg(&self, offset: u32) -> u32 { self.regs[offset as usize / 4] }
    fn raise(&mut self, bits: u32) { self.regs[DSI_INT_STATUS as usize / 4] |= bits }

    fn status(&self) -> u32 {
        let lanes = self.reg(DSI_CONFIG) >> 1 & 0xf;
        let hs = self.reg(DSI_CLOCK) & CLOCK_HS_REQUEST != 0;
        let mut status = STATUS_RESET_DONE;
        if self.data.stopped() { status |= lanes }
        if self.data.active { status |= lanes << 4 }
        if self.clock.active { status |= STATUS_ULPS_CLOCK }
        if hs { status |= STATUS_HS_READY } else if self.clock.stopped() { status |= STATUS_STOP_CLOCK }
        if self.reg(DSI_PLL) & PLL_ENABLE != 0 { status |= STATUS_PLL_STABLE }
        status
    }
    fn send(&mut self, header: u32) {
        let [kind, low, high, _] = header.to_le_bytes();
        match kind & 0x3f {
            0x05 | 0x15 => self.command(low),
            0x06 => self.reply(low),
            0x37 => self.panel.max_return = u16::from_le_bytes([low, high]).max(1).into(),
            // Generic reads: the panel's private commands are not known.
            0x04 | 0x14 | 0x24 => {
                self.unknown(low);
                self.raise(DSI_INT_ACK_ERROR);
            }
            0x03 | 0x13 | 0x23 => self.unknown(low),
            // Long packets take their bytes from the payload FIFO.
            0x09 | 0x19 | 0x29 | 0x39 => {
                let words = usize::from(u16::from_le_bytes([low, high])).div_ceil(4);
                let first = self.payload.front().map(|w| *w as u8);
                self.payload.drain(..words.min(self.payload.len()));
                match first.filter(|_| words != 0) {
                    Some(command) if kind & 0x3f == 0x39 => self.command(command),
                    Some(command) if kind & 0x3f == 0x29 => self.unknown(command),
                    _ => {}
                }
            }
            _ => {}
        }
    }
    fn unknown(&mut self, command: u8) { self.commands[usize::from(command / 64)] |= 1 << (command % 64) }
    fn command(&mut self, command: u8) {
        if !self.panel.command(command) { self.unknown(command) }
        self.output.panel_on.store(self.panel.awake && self.panel.on, Release);
    }
    fn reply(&mut self, command: u8) {
        let Some((data, len)) = self.panel.read(command) else {
            self.unknown(command);
            return self.raise(DSI_INT_ACK_ERROR);
        };
        self.received.clear();
        let short = u32::from(data[0]) << 8 | u32::from(data[1]) << 16;
        match len.min(self.panel.max_return) {
            1 => self.received.push_back(0x21 | short & 0xff00),
            2 => self.received.push_back(0x22 | short),
            len => {
                self.received.push_back(0x1c | (len as u32) << 8);
                let kept = array::from_fn(|i| if i < len { data[i] } else { 0 });
                self.received.push_back(u32::from_le_bytes(kept));
            }
        }
        self.raise(DSI_INT_RECEIVED | DSI_INT_TURNAROUND);
    }
}
impl Device for Dsi {
    fn read(&mut self, _: &Ctx, offset: u32, size: Size) -> u32 {
        if offset >= DSI_SIZE { return 0 }
        let word = match offset & !3 {
            DSI_STATUS => self.status(),
            DSI_RECEIVE => self.received.pop_front().unwrap_or(0),
            DSI_FIFO => if self.received.is_empty() { FIFO_RECEIVE_EMPTY } else { 0 },
            DSI_RESET | DSI_HEADER | DSI_PAYLOAD => 0,
            other => self.reg(other),
        };
        extract(word, offset, size)
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        if offset >= DSI_SIZE { return }
        let (bits, mask) = place(offset, size, value);
        let offset = offset & !3;
        let value = self.reg(offset) & !mask | bits;
        match offset {
            DSI_STATUS | DSI_RECEIVE => {}
            DSI_RESET => if bits & 1 != 0 {
                self.regs[DSI_CLOCK as usize / 4] = 0;
                self.regs[DSI_ESCAPE as usize / 4] = 0;
                self.regs[DSI_INT_STATUS as usize / 4] = DSI_INT_RESET_DONE;
                (self.clock, self.data) = Default::default();
                self.payload.clear();
                self.received.clear();
            },
            DSI_INT_STATUS => self.regs[offset as usize / 4] &= !bits,
            DSI_HEADER => self.send(bits),
            DSI_PAYLOAD => if self.payload.len() < PAYLOAD_WORDS { self.payload.push_back(bits) },
            DSI_FIFO => {
                self.payload.clear();
                self.received.clear();
            }
            DSI_ESCAPE => {
                self.regs[offset as usize / 4] = value;
                self.clock.update(value & 1 << 1 != 0, value & 1 << 0 != 0);
                self.data.update(value & 1 << 3 != 0, value & 1 << 2 != 0);
            }
            _ => {
                if !matches!(offset, DSI_CLOCK | DSI_CONFIG | DSI_INT_MASK | DSI_PLL) { note(&mut self.noted, offset) }
                self.regs[offset as usize / 4] = value;
            }
        }
        ctx.irq.set(DSI_IRQ, self.reg(DSI_INT_STATUS) & !self.reg(DSI_INT_MASK) != 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::DRAM_BASE;

    const FB: u32 = DRAM_BASE + 0x10_0000;
    const BOOT: BootFramebuffer = BootFramebuffer { base: FB, stride: 2560, format: PixelFormat::Bgra8888 };

    struct Rig { ram: Ram, irq: IrqLines, now: u64, display: Display, dsi: Dsi }
    impl Rig {
        fn new() -> Self {
            let display = Display::new(BOOT);
            let dsi = Dsi::new(display.output(), 0x0403_0201);
            Self { ram: Ram::new(0x80_0000), irq: IrqLines::default(), now: 0, display, dsi }
        }
        fn write(&mut self, offset: u32, value: u32) {
            self.display.write(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word, value);
        }
        fn read(&mut self, offset: u32) -> u32 {
            self.display.read(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word)
        }
        fn dsi_write(&mut self, offset: u32, value: u32) {
            self.dsi.write(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word, value);
        }
        fn dsi_read(&mut self, offset: u32) -> u32 {
            self.dsi.read(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word)
        }
        fn tick_at(&mut self, now: u64) {
            self.now = now;
            self.display.tick(&Ctx { ram: &self.ram, irq: &self.irq, now });
        }
        fn vsync(&mut self) { self.tick_at(self.display.deadline().unwrap()) }
        fn irq(&self, irq: usize) -> bool { self.irq.word(irq / 32) >> (irq % 32) & 1 != 0 }
        /// Sends one packet the way the driver does and returns its frame number.
        fn swap(&mut self, writes: &[(u32, u32)]) -> u32 {
            let frame = self.read(FRAME_COUNT) + 9 & 0xffff;
            self.write(FIFO_DATA, 0xa000_0000 | (writes.len() as u32 * 2) << 16 | frame);
            for &(offset, value) in writes {
                self.write(FIFO_DATA, 1 << 16 | offset);
                self.write(FIFO_DATA, value);
            }
            self.write(FRAME_COUNT, frame - 1 & 0xffff);
            frame
        }
        /// Composes the current frame up to `x`, `y` and returns that pixel.
        fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
            let mut frame = self.display.scanout().unwrap();
            (frame.width, frame.height) = (x + 1, y + 1);
            let mut out = vec![0; (frame.width * frame.height * 4) as usize];
            assert!(compose(&frame, &self.ram, &mut out));
            let at = ((y * frame.width + x) * 4) as usize;
            out[at..at + 3].try_into().unwrap()
        }
        fn put(&self, pa: u32, bytes: &[u8]) { assert!(self.ram.write(pa, bytes)) }
    }

    #[test]
    fn boots_with_a_running_panel() {
        let mut rig = Rig::new();
        rig.put(FB + 5 * 2560 + 3 * 4, &[10, 20, 30, 0]);
        let frame = rig.display.scanout().unwrap();
        assert_eq!((frame.width, frame.height), (640, 1136));
        assert_eq!(rig.pixel(3, 5), [30, 20, 10]);
        // What the driver checks before it takes over.
        assert_eq!(rig.read(OTF_CONTROL) & 3, 1);
        let size = rig.read(OTF_SIZE);
        assert!(size & 0x7ff != 0 && size & 0x7ff_0000 != 0);
        assert_eq!(rig.dsi_read(DSI_STATUS) & STATUS_STOP_CLOCK, 0);
    }

    #[test]
    fn vsync_runs_at_60_hz_of_guest_time() {
        let mut rig = Rig::new();
        rig.write(INT_ENABLE, 0x1_fa43);
        for frame in 1..=60 {
            rig.tick_at(frame * FRAME_TICKS - 1);
            assert!(!rig.irq(PIPE_IRQ));
            rig.tick_at(frame * FRAME_TICKS);
            assert!(rig.irq(PIPE_IRQ));
            assert_eq!(rig.read(INT_STATUS), INT_VSYNC);
            rig.write(INT_STATUS, INT_VSYNC);
            assert!(!rig.irq(PIPE_IRQ));
        }
        assert_eq!(rig.now, 24_000_000);
        // A late tick yields one interrupt and keeps the phase.
        rig.tick_at(rig.now + 3 * FRAME_TICKS + 5);
        assert_eq!(rig.display.output().vsyncs(), 61);
        assert_eq!(rig.display.deadline(), Some(24_000_000 + 4 * FRAME_TICKS));
    }

    #[test]
    fn clcd_interrupt_follows_its_enables() {
        let mut rig = Rig::new();
        rig.vsync();
        assert!(!rig.irq(CLCD_IRQ));
        rig.write(CLCD_INT_MASTER, 1);
        rig.write(OTF_INT_ENABLE, 4);
        assert!(rig.irq(CLCD_IRQ));
        rig.write(CLCD_INT_ACK, 1);
        rig.write(OTF_INT_STATUS, 4);
        assert!(!rig.irq(CLCD_IRQ));
    }

    #[test]
    fn swaps_are_latched_at_vsync() {
        let mut rig = Rig::new();
        rig.write(INT_ENABLE, 0x1_fa43);
        let before = rig.display.scanout().unwrap();
        let frame = rig.swap(&[(UI + UI_BASE, FB + 0x1000), (UI + UI_STRIDE, 0x1003)]);
        assert_eq!(rig.read(FIFO_LEVEL), 1);
        assert_eq!(rig.display.scanout().unwrap().sequence, before.sequence);
        assert_eq!(rig.read(UI + UI_BASE), FB);
        rig.vsync();
        assert_eq!(rig.read(FIFO_LEVEL), 0);
        assert_eq!(rig.read(FIFO_DONE), frame);
        assert_eq!(rig.read(INT_STATUS), INT_VSYNC | INT_PACKET);
        let plane = rig.display.scanout().unwrap().layers[0].unwrap().planes[0];
        assert_eq!((plane.base, plane.stride), (FB + 0x1000, 0x1000));
        // Direct writes wait for the next frame, too.
        rig.write(UI + UI_BASE, FB);
        assert_eq!(rig.display.scanout().unwrap().layers[0].unwrap().planes[0], plane);
        rig.vsync();
        assert_eq!(rig.display.scanout().unwrap().layers[0].unwrap().planes[0].base, FB);
    }

    #[test]
    fn packets_wait_for_their_frame_and_survive_the_counter_wrap() {
        let mut rig = Rig::new();
        rig.write(FRAME_COUNT, 0xfffd);
        rig.write(FIFO_DATA, 0x8000_0000 | 2 << 16);
        rig.write(FIFO_DATA, 1 << 16 | BACKGROUND);
        rig.write(FIFO_DATA, 0x12_3456);
        rig.vsync();
        rig.vsync();
        assert_eq!(rig.display.scanout().unwrap().background, 0);
        rig.vsync();
        assert_eq!(rig.display.scanout().unwrap().background, 0x12_3456);
        assert_eq!(rig.read(INT_STATUS) & INT_PACKET, 0, "no report was asked for");
    }

    #[test]
    fn fifo_reports_bad_input_and_flushes() {
        let mut rig = Rig::new();
        rig.write(FIFO_DATA, 0x1234);
        assert_eq!(rig.read(INT_STATUS), INT_FIFO_ALIGN);
        rig.write(INT_STATUS, u32::MAX);
        for _ in 0..2 {
            rig.write(FIFO_DATA, 0x8000_0000 | 0x7ff << 16 | 0x7000);
            for _ in 0..0x7ff { rig.write(FIFO_DATA, 0xffff_ffff) }
        }
        assert_eq!(rig.read(FIFO_LEVEL), 1);
        assert_eq!(rig.read(INT_STATUS), INT_FIFO_OVERFLOW);
        // A command that promises more words than the packet has.
        rig.write(FRAME_COUNT, 0x6fff);
        rig.vsync();
        assert_ne!(rig.read(INT_STATUS) & INT_FIFO_ALIGN, 0);
        rig.swap(&[(BACKGROUND, 1)]);
        rig.write(FIFO_FLUSH, 1);
        assert_eq!(rig.read(FIFO_LEVEL), 0);
    }

    #[test]
    fn gamma_load_completes_and_shows_at_vsync() {
        let mut rig = Rig::new();
        rig.put(FB, &[255, 0, 128, 255]);
        for (table, value) in [(0x1_4000, 0), (0x1_5000, 0x3ff), (0x1_6000, 0x200)] {
            rig.write(TABLE_INDEX, table);
            for _ in 0..256 { rig.write(TABLE_WRITE, 0x8000_0000 | value << 10 | value) }
        }
        rig.write(TABLE_INDEX, 0x50ff);
        assert_eq!(rig.read(TABLE_READ), 0x3ff << 10 | 0x3ff);
        rig.write(GAMMA_CONTROL, GAMMA_LOAD);
        assert_eq!(rig.read(GAMMA_CONTROL) & GAMMA_LOAD, 0);
        assert_eq!(rig.read(GAMMA_BUSY) & 1, 0);
        rig.vsync();
        assert_eq!(rig.pixel(0, 0), [128, 0, 255], "loaded but not enabled");
        rig.write(GAMMA_CONTROL, GAMMA_ENABLE | 8);
        assert_eq!(rig.pixel(0, 0), [128, 0, 255], "waits for the frame");
        rig.vsync();
        assert_eq!(rig.pixel(0, 0), [0, 255, 128]);
    }

    #[test]
    fn default_gamma_is_linear() {
        let gamma = Display::new(BOOT).gamma;
        for value in 0..1020 { assert_eq!(gamma.apply(1, value), value) }
        assert_eq!(gamma.apply(0, 1023), 1022);
    }

    #[test]
    fn ui_pixel_formats() {
        for (format, bytes, expected) in [
            (PixelFormat::Bgra8888, &[1, 2, 3, 255][..], [3, 2, 1]),
            (PixelFormat::Rgba8888, &[1, 2, 3, 255], [1, 2, 3]),
            (PixelFormat::Argb4444, &0xf48c_u16.to_le_bytes(), [0x44, 0x88, 0xcc]),
            (PixelFormat::Argb1555, &0xfc10_u16.to_le_bytes(), [255, 0, 131]),
            (PixelFormat::Rgb565, &0xf81f_u16.to_le_bytes(), [255, 0, 255]),
        ] {
            let mut rig = Rig::new();
            rig.put(FB + 2560 * 2 + 7 * bytes.len() as u32, bytes);
            rig.write(UI + UI_FORMAT, 0x1001 | format.ui_code().unwrap() << 8);
            rig.vsync();
            assert_eq!(rig.display.scanout().unwrap().layers[0].unwrap().format, format);
            assert_eq!(rig.pixel(7, 2), expected, "{format:?}");
        }
    }

    /// Video-range BT.601 to RGB, as the kernel programs it.
    const CSC_601_VIDEO: [(u32, u32); 12] = [
        (0x3020, 1984), (0x3024, 1536), (0x3028, 1536), (0x302c, 4769), (0x3030, 0), (0x3034, 6537),
        (0x3038, 4769), (0x303c, 0xf9bb), (0x3040, 0xf2fe), (0x3044, 4769), (0x3048, 8263), (0x304c, 0),
    ];

    #[test]
    fn video_pixel_formats() {
        let mut rig = Rig::new();
        for (offset, value) in CSC_601_VIDEO.into_iter().chain([
            (VIDEO_SIZE, 4 << 16 | 4),
            (VIDEO_SIZE + 4, 2 << 16 | 2),
            (VIDEO_BASE, FB + 0x1000),
            (VIDEO_BASE + 4, FB + 0x2000),
            (VIDEO_STRIDE, 0x80),
            (VIDEO_STRIDE + 4, 0x80),
            (VIDEO_DEST, 10 << 16 | 20),
            (VIDEO_DEST_SIZE, 4 << 16 | 4),
            (VIDEO_FORMAT, 0x101),
            (BLEND + 4, 0xff_0101),
            (ENABLE, 0x501),
        ]) {
            rig.write(offset, value);
        }
        // Pixel (3, 2) uses chroma sample (1, 1): pure red.
        rig.put(FB + 0x1000 + 2 * 0x80 + 3, &[81]);
        rig.put(FB + 0x2000 + 0x80 + 2, &[90, 240]);
        rig.vsync();
        let [r, g, b] = rig.pixel(13, 22);
        assert!(r >= 253 && g <= 2 && b <= 2, "{r} {g} {b}");

        rig.write(VIDEO_FORMAT, 0x201);
        rig.put(FB + 0x1000 + 4, &[16, 128, 235, 128]);
        rig.vsync();
        assert_eq!(rig.pixel(12, 20), [0; 3]);
        assert!(rig.pixel(13, 20).iter().all(|c| *c >= 254));
    }

    #[test]
    fn surfaces_are_found_through_page_tables() {
        let mut rig = Rig::new();
        let (table, page) = (DRAM_BASE + 0x3000, DRAM_BASE + 0x7000);
        // The plane starts 0x80 bytes into its first page; its second page is mapped elsewhere.
        assert!(rig.ram.write_u32(table + 4, page | 1));
        rig.write(UI + UI_BASE, 0x5080);
        rig.write(UI + UI_MMU, 1);
        rig.write(UI + UI_TABLES, table);
        rig.vsync();
        let plane = rig.display.scanout().unwrap().layers[0].unwrap().planes[0];
        assert_eq!(plane.locate(&rig.ram, 0xf80), Some(page));
        assert_eq!(plane.locate(&rig.ram, 0), None, "invalid entry");
        assert_eq!(plane.locate(&rig.ram, 0x40_0000), None, "no table");
        assert_eq!(plane.locate(&rig.ram, u32::MAX), None);
        rig.put(page + 2560 + 353 * 4 - 0xf80, &[7, 8, 9, 255]);
        assert_eq!(rig.pixel(353, 1), [9, 8, 7]);
    }

    #[test]
    fn layers_blend_scale_and_convert() {
        let mut rig = Rig::new();
        rig.put(FB, &[200, 100, 0, 255].repeat(16));
        let top = FB + 0x4000;
        rig.put(top, &[0, 0, 128, 128, 50, 50, 50, 255]);
        let ui1 = UI + 0x1000;
        for (offset, value) in [
            (ui1 + UI_FORMAT, 0x1001),
            (ui1 + UI_BASE, top),
            (ui1 + UI_STRIDE, 0x80),
            (ui1 + UI_SIZE, 2 << 16 | 1),
            (ui1 + UI_DEST, 4 << 16),
            (ui1 + UI_DEST_SIZE, 4 << 16 | 1),
            (ui1 + UI_REGIONS, 1),
            (ui1 + UI_REGION_END, 2 << 16 | 1),
            (BLEND + 8, 0xff_0203),
            (ENABLE, 0x301),
        ] {
            rig.write(offset, value);
        }
        rig.vsync();
        assert_eq!(rig.pixel(3, 0), [0, 100, 200]);
        assert_eq!(rig.pixel(5, 0), [128, 50, 100], "half transparent");
        assert_eq!(rig.pixel(6, 0), [50, 50, 50], "second source pixel");
        // The colour inversion matrix.
        for i in 0..3 {
            rig.write(POST_COEF + 16 * i, 0xf000);
            rig.write(POST_OFFSET + 4 * i, 0x3ff);
        }
        rig.vsync();
        assert_eq!(rig.pixel(3, 0), [255, 155, 55]);
    }

    #[test]
    fn regions_and_garbage_registers_are_harmless() {
        let mut rig = Rig::new();
        rig.put(FB, &[255; 64]);
        rig.write(UI + UI_REGION_START, 2 << 16);
        rig.vsync();
        assert_eq!(rig.pixel(1, 0), [0; 3]);
        assert_eq!(rig.pixel(2, 0), [255; 3]);
        for offset in (0x2000..0x6000).step_by(4) { rig.write(offset, u32::MAX) }
        rig.write(ENABLE, u32::MAX);
        rig.write(SCREEN_SIZE, 64 << 16 | 64);
        rig.vsync();
        rig.pixel(0, 0);
    }

    #[test]
    fn display_powers_down_and_up() {
        let mut rig = Rig::new();
        rig.write(OTF_CONTROL, 0);
        assert_eq!(rig.read(OTF_CONTROL), OTF_STOPPED);
        assert!(rig.display.scanout().is_none());
        assert_eq!(rig.display.deadline(), None);
        rig.write(CLCD_CONTROL, 0x300);
        assert_eq!(rig.read(CLCD_CONTROL), 0x200);
        rig.now = 1_000_000;
        rig.write(OTF_CONTROL, 1);
        assert_eq!(rig.display.deadline(), Some(1_000_000 + FRAME_TICKS));
        rig.vsync();
        assert!(rig.display.scanout().is_some());
    }

    #[test]
    fn panel_identifies_itself() {
        let mut rig = Rig::new();
        rig.dsi_write(DSI_INT_STATUS, u32::MAX);
        rig.dsi_write(DSI_HEADER, 0x06 | 0xdb << 8);
        assert_eq!(rig.dsi_read(DSI_INT_STATUS) & 0x25_0000, DSI_INT_RECEIVED);
        assert_eq!(rig.dsi_read(DSI_FIFO) & FIFO_RECEIVE_EMPTY, 0);
        assert_eq!(rig.dsi_read(DSI_RECEIVE), 0x21 | 2 << 8);
        assert_ne!(rig.dsi_read(DSI_FIFO) & FIFO_RECEIVE_EMPTY, 0);
        rig.dsi_write(DSI_HEADER, 0x37 | 4 << 8);
        rig.dsi_write(DSI_HEADER, 0x06 | 0xa1 << 8);
        assert_eq!(rig.dsi_read(DSI_RECEIVE), 0x1c | 4 << 8);
        assert_eq!(rig.dsi_read(DSI_RECEIVE), 0x0403_0201);
        rig.dsi_write(DSI_INT_STATUS, u32::MAX);
        rig.dsi_write(DSI_INT_MASK, !DSI_INT_ACK_ERROR);
        rig.dsi_write(DSI_HEADER, 0x06 | 0xb7 << 8);
        assert!(rig.irq(DSI_IRQ), "unknown reads end in an error");
        assert_eq!(rig.dsi.unknown_commands(), [0xb7]);
    }

    #[test]
    fn panel_commands_blank_the_picture() {
        let mut rig = Rig::new();
        rig.dsi_write(DSI_HEADER, 0x05 | 0x28 << 8);
        assert!(rig.display.scanout().is_none());
        rig.dsi_write(DSI_HEADER, 0x05 | 0x10 << 8);
        rig.dsi_write(DSI_PAYLOAD, 0x29);
        rig.dsi_write(DSI_HEADER, 0x39 | 1 << 8);
        assert!(rig.display.scanout().is_none(), "still asleep");
        rig.dsi_write(DSI_HEADER, 0x05 | 0x11 << 8);
        assert!(rig.display.scanout().is_some());
    }

    #[test]
    fn dsi_lanes_follow_the_drivers_power_up_sequence() {
        let mut rig = Rig::new();
        rig.dsi_write(DSI_RESET, 1);
        assert_ne!(rig.dsi_read(DSI_STATUS) & STATUS_RESET_DONE, 0);
        for (escape, mask, expected) in
            [(0x80, 0x10f, 0x10f), (0x8a, 0x2f0, 0x2f0), (0x8f, 0x2f0, 0), (0x8a, 0, 0), (0x80, 0x10f, 0x10f)]
        {
            rig.dsi_write(DSI_ESCAPE, escape);
            assert_eq!(rig.dsi_read(DSI_STATUS) & mask, expected, "{escape:#x}");
        }
        rig.dsi_write(DSI_CLOCK, CLOCK_HS_REQUEST);
        assert_eq!(rig.dsi_read(DSI_STATUS) & 0x500, STATUS_HS_READY);
    }
}
