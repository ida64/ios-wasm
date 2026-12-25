//! Pixel formats of guest textures and IOSurfaces, and their conversion to what WebGL2 accepts.
//!
//! `Layout` names the guest's memory layout. `Layout::host` says how to upload it and `upload`
//! converts rows for that; when both layouts are identical `Layout::is_direct` is true and guest
//! memory can be passed on as it is. `readback` converts pixels read from a render target back.
//!
//! For a surface the FourCC decides the layout, not the GL format and type the guest passes along:
//! the stock EAGL binds 'L555' surfaces as GL_RGBA / GL_UNSIGNED_SHORT_5_5_5_1.

pub mod gl {
    pub const UNSIGNED_BYTE: u32 = 0x1401;
    pub const UNSIGNED_SHORT: u32 = 0x1403;
    pub const UNSIGNED_INT: u32 = 0x1405;
    pub const FLOAT: u32 = 0x1406;
    pub const HALF_FLOAT: u32 = 0x140b;
    pub const DEPTH_COMPONENT: u32 = 0x1902;
    pub const RED: u32 = 0x1903;
    pub const ALPHA: u32 = 0x1906;
    pub const RGB: u32 = 0x1907;
    pub const RGBA: u32 = 0x1908;
    pub const LUMINANCE: u32 = 0x1909;
    pub const LUMINANCE_ALPHA: u32 = 0x190a;
    pub const UNSIGNED_SHORT_4_4_4_4: u32 = 0x8033;
    pub const UNSIGNED_SHORT_5_5_5_1: u32 = 0x8034;
    pub const RGB8: u32 = 0x8051;
    pub const RGBA4: u32 = 0x8056;
    pub const RGB5_A1: u32 = 0x8057;
    pub const RGBA8: u32 = 0x8058;
    pub const RGB10_A2: u32 = 0x8059;
    pub const BGRA: u32 = 0x80e1;
    pub const DEPTH_COMPONENT16: u32 = 0x81a5;
    pub const DEPTH_COMPONENT24: u32 = 0x81a6;
    pub const RG: u32 = 0x8227;
    pub const R8: u32 = 0x8229;
    pub const RG8: u32 = 0x822b;
    pub const R16F: u32 = 0x822d;
    pub const R32F: u32 = 0x822e;
    pub const RG16F: u32 = 0x822f;
    pub const RG32F: u32 = 0x8230;
    pub const UNSIGNED_SHORT_5_6_5: u32 = 0x8363;
    pub const UNSIGNED_SHORT_4_4_4_4_REV: u32 = 0x8365;
    pub const UNSIGNED_SHORT_1_5_5_5_REV: u32 = 0x8366;
    pub const UNSIGNED_INT_8_8_8_8_REV: u32 = 0x8367;
    pub const UNSIGNED_INT_2_10_10_10_REV: u32 = 0x8368;
    pub const DEPTH_STENCIL: u32 = 0x84f9;
    pub const UNSIGNED_INT_24_8: u32 = 0x84fa;
    pub const UNSIGNED_SHORT_8_8: u32 = 0x85ba;
    pub const UNSIGNED_SHORT_8_8_REV: u32 = 0x85bb;
    pub const RGBA32F: u32 = 0x8814;
    pub const RGB32F: u32 = 0x8815;
    pub const RGBA16F: u32 = 0x881a;
    pub const RGB16F: u32 = 0x881b;
    pub const DEPTH24_STENCIL8: u32 = 0x88f0;
    pub const RGB_422: u32 = 0x8a1f;
    pub const SRGB: u32 = 0x8c40;
    pub const SRGB8: u32 = 0x8c41;
    pub const SRGB_ALPHA: u32 = 0x8c42;
    pub const SRGB8_ALPHA8: u32 = 0x8c43;
    pub const RGB565: u32 = 0x8d62;
    pub const HALF_FLOAT_OES: u32 = 0x8d61;
}

/// Memory layout of one plane. Letters name the channels from the lowest address for byte formats
/// and from the most significant bit for packed 16-bit formats; X is an ignored channel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layout {
    Bgra8,
    Bgrx8,
    Rgba8,
    Rgbx8,
    Argb8,
    Abgr8,
    Rgb8,
    Rgb565,
    Rgba5551,
    Bgra5551,
    Argb1555,
    Xrgb1555,
    Rgba4444,
    Bgra4444,
    Argb4444,
    A8,
    L8,
    La8,
    R8,
    Rg8,
    /// 16-bit unsigned normalized; WebGL2 has no such textures, so these become half floats.
    Rg16,
    Rgba16,
    A16F,
    L16F,
    La16F,
    R16F,
    Rg16F,
    Rgb16F,
    Rgba16F,
    Rgbx16F,
    A32F,
    L32F,
    La32F,
    R32F,
    Rg32F,
    Rgb32F,
    Rgba32F,
    /// Red in the lowest ten bits.
    Rgb10A2,
    /// Blue in the lowest ten bits.
    Bgr10A2,
    /// Cb Y0 Cr Y1. GL_APPLE_rgb_422 samples it as (Cr, Y, Cb, 1).
    Uyvy,
    /// Y0 Cb Y1 Cr
    Yuyv,
    Depth16,
    Depth32,
    Depth24Stencil8,
}

/// Arguments for texImage2D on the host.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostFormat {
    pub internal: u32,
    pub format: u32,
    pub ty: u32,
    pub bytes_per_pixel: usize,
    /// `internal` is a sized format that texStorage2D and renderbufferStorage accept.
    pub sized: bool,
}

const fn host(internal: u32, format: u32, ty: u32, bytes_per_pixel: usize) -> HostFormat {
    HostFormat { internal, format, ty, bytes_per_pixel, sized: internal != format }
}

const HOST_RGBA8: HostFormat = host(gl::RGBA8, gl::RGBA, gl::UNSIGNED_BYTE, 4);
const HOST_RGBA16F: HostFormat = host(gl::RGBA16F, gl::RGBA, gl::HALF_FLOAT, 8);
const HOST_RGBA32F: HostFormat = host(gl::RGBA32F, gl::RGBA, gl::FLOAT, 16);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FormatError {
    /// The size, stride or buffer length does not fit.
    Bounds,
    /// No conversion in this direction.
    Unsupported,
}

impl Layout {
    pub fn bytes_per_pixel(self) -> usize {
        use Layout::*;
        match self {
            A8 | L8 | R8 => 1,
            Rgb8 => 3,
            Rgb565 | Rgba5551 | Bgra5551 | Argb1555 | Xrgb1555 | Rgba4444 | Bgra4444 | Argb4444 | La8 | Rg8 | A16F
            | L16F | R16F | Uyvy | Yuyv | Depth16 => 2,
            Bgra8 | Bgrx8 | Rgba8 | Rgbx8 | Argb8 | Abgr8 | Rg16 | La16F | Rg16F | A32F | L32F | R32F | Rgb10A2
            | Bgr10A2 | Depth32 | Depth24Stencil8 => 4,
            Rgb16F => 6,
            Rgba16 | Rgba16F | Rgbx16F | La32F | Rg32F => 8,
            Rgb32F => 12,
            Rgba32F => 16,
        }
    }

    /// Bytes in a row of `width` pixels; 4:2:2 rows hold whole pixel pairs.
    pub fn row_bytes(self, width: usize) -> Option<usize> {
        let width = if matches!(self, Layout::Uyvy | Layout::Yuyv) { width.checked_add(width & 1)? } else { width };
        width.checked_mul(self.bytes_per_pixel())
    }

    pub fn host(self) -> HostFormat {
        use Layout::*;
        match self {
            Bgra8 | Bgrx8 | Rgba8 | Rgbx8 | Argb8 | Abgr8 | Uyvy | Yuyv => HOST_RGBA8,
            Rgb8 => host(gl::RGB8, gl::RGB, gl::UNSIGNED_BYTE, 3),
            Rgb565 => host(gl::RGB565, gl::RGB, gl::UNSIGNED_SHORT_5_6_5, 2),
            Rgba5551 | Bgra5551 | Argb1555 | Xrgb1555 => host(gl::RGB5_A1, gl::RGBA, gl::UNSIGNED_SHORT_5_5_5_1, 2),
            Rgba4444 | Bgra4444 | Argb4444 => host(gl::RGBA4, gl::RGBA, gl::UNSIGNED_SHORT_4_4_4_4, 2),
            A8 => host(gl::ALPHA, gl::ALPHA, gl::UNSIGNED_BYTE, 1),
            L8 => host(gl::LUMINANCE, gl::LUMINANCE, gl::UNSIGNED_BYTE, 1),
            La8 => host(gl::LUMINANCE_ALPHA, gl::LUMINANCE_ALPHA, gl::UNSIGNED_BYTE, 2),
            R8 => host(gl::R8, gl::RED, gl::UNSIGNED_BYTE, 1),
            Rg8 => host(gl::RG8, gl::RG, gl::UNSIGNED_BYTE, 2),
            Rg16 | Rg16F => host(gl::RG16F, gl::RG, gl::HALF_FLOAT, 4),
            Rgba16 | A16F | L16F | La16F | Rgba16F | Rgbx16F => HOST_RGBA16F,
            R16F => host(gl::R16F, gl::RED, gl::HALF_FLOAT, 2),
            Rgb16F => host(gl::RGB16F, gl::RGB, gl::HALF_FLOAT, 6),
            A32F | L32F | La32F | Rgba32F => HOST_RGBA32F,
            R32F => host(gl::R32F, gl::RED, gl::FLOAT, 4),
            Rg32F => host(gl::RG32F, gl::RG, gl::FLOAT, 8),
            Rgb32F => host(gl::RGB32F, gl::RGB, gl::FLOAT, 12),
            Rgb10A2 | Bgr10A2 => host(gl::RGB10_A2, gl::RGBA, gl::UNSIGNED_INT_2_10_10_10_REV, 4),
            Depth16 => host(gl::DEPTH_COMPONENT16, gl::DEPTH_COMPONENT, gl::UNSIGNED_SHORT, 2),
            Depth32 => host(gl::DEPTH_COMPONENT24, gl::DEPTH_COMPONENT, gl::UNSIGNED_INT, 4),
            Depth24Stencil8 => host(gl::DEPTH24_STENCIL8, gl::DEPTH_STENCIL, gl::UNSIGNED_INT_24_8, 4),
        }
    }

    /// Host format for sRGB-encoded texels, if this layout can hold them.
    pub fn host_srgb(self) -> Option<HostFormat> {
        match self.host() {
            h if h.internal == gl::RGBA8 => Some(HostFormat { internal: gl::SRGB8_ALPHA8, ..h }),
            h if h.internal == gl::RGB8 => Some(HostFormat { internal: gl::SRGB8, ..h }),
            _ => None,
        }
    }

    /// The host reads this layout as it is.
    pub fn is_direct(self) -> bool {
        use Layout::*;
        matches!(
            self,
            Rgba8 | Rgb8 | Rgb565 | Rgba5551 | Rgba4444 | A8 | L8 | La8 | R8 | Rg8 | R16F | Rg16F | Rgb16F | Rgba16F
                | R32F | Rg32F | Rgb32F | Rgba32F | Rgb10A2 | Depth16 | Depth32 | Depth24Stencil8
        )
    }

    /// Format to pass to readPixels before `readback`.
    pub fn readback_format(self) -> Option<HostFormat> {
        use Layout::*;
        match self {
            Uyvy | Yuyv | Depth16 | Depth32 | Depth24Stencil8 | A32F | L32F | La32F | R32F | Rg32F | Rgb32F
            | Rgba32F | Rgb10A2 | Bgr10A2 => None,
            Rg16 | Rgba16 | A16F | L16F | La16F | R16F | Rg16F | Rgb16F | Rgba16F | Rgbx16F => Some(HOST_RGBA16F),
            _ => Some(HOST_RGBA8),
        }
    }
}

/// Layout and sRGB flag of a glTexImage2D / glTexSubImage2D call.
pub fn from_gl(internal: u32, format: u32, ty: u32) -> Option<(Layout, bool)> {
    use Layout::*;
    let srgb = matches!(internal, gl::SRGB | gl::SRGB8 | gl::SRGB_ALPHA | gl::SRGB8_ALPHA8)
        || matches!(format, gl::SRGB | gl::SRGB_ALPHA);
    let format = match format {
        gl::SRGB => gl::RGB,
        gl::SRGB_ALPHA => gl::RGBA,
        f => f,
    };
    let ty = if ty == gl::HALF_FLOAT_OES { gl::HALF_FLOAT } else { ty };
    let layout = match (format, ty) {
        (gl::RGBA, gl::UNSIGNED_BYTE | gl::UNSIGNED_INT_8_8_8_8_REV) => Rgba8,
        (gl::BGRA, gl::UNSIGNED_BYTE | gl::UNSIGNED_INT_8_8_8_8_REV) => Bgra8,
        (gl::RGB, gl::UNSIGNED_BYTE) => Rgb8,
        (gl::RGB, gl::UNSIGNED_SHORT_5_6_5) => Rgb565,
        (gl::RGBA, gl::UNSIGNED_SHORT_5_5_5_1) => Rgba5551,
        (gl::BGRA, gl::UNSIGNED_SHORT_5_5_5_1) => Bgra5551,
        (gl::BGRA, gl::UNSIGNED_SHORT_1_5_5_5_REV) => Argb1555,
        (gl::RGBA, gl::UNSIGNED_SHORT_4_4_4_4) => Rgba4444,
        (gl::BGRA, gl::UNSIGNED_SHORT_4_4_4_4) => Bgra4444,
        (gl::BGRA, gl::UNSIGNED_SHORT_4_4_4_4_REV) => Argb4444,
        (gl::ALPHA, gl::UNSIGNED_BYTE) => A8,
        (gl::LUMINANCE, gl::UNSIGNED_BYTE) => L8,
        (gl::LUMINANCE_ALPHA, gl::UNSIGNED_BYTE) => La8,
        (gl::RED, gl::UNSIGNED_BYTE) => R8,
        (gl::RG, gl::UNSIGNED_BYTE) => Rg8,
        (gl::ALPHA, gl::HALF_FLOAT) => A16F,
        (gl::LUMINANCE, gl::HALF_FLOAT) => L16F,
        (gl::LUMINANCE_ALPHA, gl::HALF_FLOAT) => La16F,
        (gl::RED, gl::HALF_FLOAT) => R16F,
        (gl::RG, gl::HALF_FLOAT) => Rg16F,
        (gl::RGB, gl::HALF_FLOAT) => Rgb16F,
        (gl::RGBA, gl::HALF_FLOAT) => Rgba16F,
        (gl::ALPHA, gl::FLOAT) => A32F,
        (gl::LUMINANCE, gl::FLOAT) => L32F,
        (gl::LUMINANCE_ALPHA, gl::FLOAT) => La32F,
        (gl::RED, gl::FLOAT) => R32F,
        (gl::RG, gl::FLOAT) => Rg32F,
        (gl::RGB, gl::FLOAT) => Rgb32F,
        (gl::RGBA, gl::FLOAT) => Rgba32F,
        (gl::RGBA, gl::UNSIGNED_INT_2_10_10_10_REV) => Rgb10A2,
        (gl::BGRA, gl::UNSIGNED_INT_2_10_10_10_REV) => Bgr10A2,
        (gl::RGB_422, gl::UNSIGNED_SHORT_8_8) => Uyvy,
        (gl::RGB_422, gl::UNSIGNED_SHORT_8_8_REV) => Yuyv,
        (gl::DEPTH_COMPONENT, gl::UNSIGNED_SHORT) => Depth16,
        (gl::DEPTH_COMPONENT, gl::UNSIGNED_INT) => Depth32,
        (gl::DEPTH_STENCIL, gl::UNSIGNED_INT_24_8) => Depth24Stencil8,
        _ => return None,
    };
    (!srgb || layout.host_srgb().is_some()).then_some((layout, srgb))
}

/// Layout and sRGB flag of a sized format (glTexStorage2DEXT, glRenderbufferStorage).
pub fn from_sized(internal: u32) -> Option<(Layout, bool)> {
    use Layout::*;
    Some((
        match internal {
            gl::SRGB8_ALPHA8 => return Some((Rgba8, true)),
            gl::RGBA8 => Rgba8,
            0x93a1 => Bgra8,
            gl::RGB8 => Rgb8,
            gl::RGB565 => Rgb565,
            gl::RGB5_A1 => Rgba5551,
            gl::RGBA4 => Rgba4444,
            gl::RGB10_A2 => Rgb10A2,
            0x803c => A8,
            0x8040 => L8,
            0x8045 => La8,
            gl::R8 => R8,
            gl::RG8 => Rg8,
            0x881c => A16F,
            0x881e => L16F,
            0x881f => La16F,
            gl::R16F => R16F,
            gl::RG16F => Rg16F,
            gl::RGB16F => Rgb16F,
            gl::RGBA16F => Rgba16F,
            0x8816 => A32F,
            0x8818 => L32F,
            0x8819 => La32F,
            gl::R32F => R32F,
            gl::RG32F => Rg32F,
            gl::RGB32F => Rgb32F,
            gl::RGBA32F => Rgba32F,
            gl::DEPTH_COMPONENT16 => Depth16,
            gl::DEPTH_COMPONENT24 | 0x81a7 => Depth32,
            gl::DEPTH24_STENCIL8 => Depth24Stencil8,
            _ => return None,
        },
        false,
    ))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Plane {
    pub layout: Layout,
    /// The plane's size is the surface's divided by `1 << shift`, rounded up.
    pub shift_x: u8,
    pub shift_y: u8,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SurfaceFormat {
    pub fourcc: u32,
    pub planes: &'static [Plane],
    /// For YCbCr surfaces: luma uses 0..=255 instead of 16..=235.
    pub full_range: bool,
}

const fn cc(s: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*s)
}

macro_rules! planes {
    ($($layout:ident >> ($x:literal, $y:literal)),+) => {
        &[$(Plane { layout: Layout::$layout, shift_x: $x, shift_y: $y }),+]
    };
}

const fn surface(fourcc: u32, planes: &'static [Plane]) -> SurfaceFormat {
    SurfaceFormat { fourcc, planes, full_range: true }
}

const fn video(fourcc: &[u8; 4], planes: &'static [Plane], full_range: bool) -> SurfaceFormat {
    SurfaceFormat { fourcc: cc(fourcc), planes, full_range }
}

const YUV420: &[Plane] = planes!(L8 >> (0, 0), La8 >> (1, 1));
const YUV422: &[Plane] = planes!(L8 >> (0, 0), La8 >> (1, 0));
const YUV444: &[Plane] = planes!(L8 >> (0, 0), La8 >> (0, 0));

pub const SURFACE_FORMATS: &[SurfaceFormat] = &[
    surface(cc(b"BGRA"), planes!(Bgra8 >> (0, 0))),
    surface(cc(b"RGBA"), planes!(Rgba8 >> (0, 0))),
    surface(cc(b"ABGR"), planes!(Abgr8 >> (0, 0))),
    surface(0x20, planes!(Argb8 >> (0, 0))),
    surface(cc(b"L565"), planes!(Rgb565 >> (0, 0))),
    surface(cc(b"L555"), planes!(Xrgb1555 >> (0, 0))),
    surface(cc(b"1555"), planes!(Argb1555 >> (0, 0))),
    surface(cc(b"5551"), planes!(Rgba5551 >> (0, 0))),
    surface(cc(b"4444"), planes!(Bgra4444 >> (0, 0))),
    surface(cc(b"A008"), planes!(A8 >> (0, 0))),
    surface(cc(b"L008"), planes!(L8 >> (0, 0))),
    // Text drawn by CoreAnimation: two bytes per pixel, luminance then alpha.
    surface(cc(b"LA08"), planes!(La8 >> (0, 0))),
    surface(cc(b"LA88"), planes!(La8 >> (0, 0))),
    surface(cc(b"2C08"), planes!(Rg8 >> (0, 0))),
    surface(cc(b"2C16"), planes!(Rg16 >> (0, 0))),
    surface(cc(b"l64r"), planes!(Rgba16 >> (0, 0))),
    surface(cc(b"L00h"), planes!(R16F >> (0, 0))),
    surface(cc(b"L00f"), planes!(R32F >> (0, 0))),
    surface(cc(b"2C0h"), planes!(Rg16F >> (0, 0))),
    surface(cc(b"2C0f"), planes!(Rg32F >> (0, 0))),
    surface(cc(b"RGhA"), planes!(Rgba16F >> (0, 0))),
    surface(cc(b"RGfA"), planes!(Rgba32F >> (0, 0))),
    surface(cc(b"l10r"), planes!(Bgr10A2 >> (0, 0))),
    video(b"2vuy", planes!(Uyvy >> (0, 0)), false),
    video(b"yuvs", planes!(Yuyv >> (0, 0)), false),
    video(b"yuvf", planes!(Yuyv >> (0, 0)), true),
    video(b"420v", YUV420, false),
    video(b"420f", YUV420, true),
    video(b"422v", YUV422, false),
    video(b"422f", YUV422, true),
    video(b"444v", YUV444, false),
    video(b"444f", YUV444, true),
];

pub fn surface_format(fourcc: u32) -> Option<&'static SurfaceFormat> {
    SURFACE_FORMATS.iter().find(|f| f.fourcc == fourcc)
}

// ---------------------------------------------------------------------------------------------
// Row conversion

/// Converts every whole pixel both slices hold.
#[inline(always)]
fn map<const S: usize, const D: usize>(src: &[u8], dst: &mut [u8], f: impl Fn([u8; S]) -> [u8; D]) {
    for (s, d) in src.chunks_exact(S).zip(dst.chunks_exact_mut(D)) {
        let mut p = [0; S];
        p.copy_from_slice(s);
        d.copy_from_slice(&f(p));
    }
}

/// Same for pixels handled as little-endian words, which vectorizes better.
#[inline(always)]
fn map32(src: &[u8], dst: &mut [u8], f: impl Fn(u32) -> u32) {
    map::<4, 4>(src, dst, |p| f(u32::from_le_bytes(p)).to_le_bytes());
}

#[inline(always)]
fn map16(src: &[u8], dst: &mut [u8], f: impl Fn(u16) -> u16) {
    map::<2, 2>(src, dst, |p| f(u16::from_le_bytes(p)).to_le_bytes());
}

fn swap_red_blue(p: u32) -> u32 {
    p & 0xff00_ff00 | (p & 0xff) << 16 | p >> 16 & 0xff
}

fn swap_4444(p: u16) -> u16 {
    p & 0x0f0f | (p & 0x00f0) << 8 | p >> 8 & 0x00f0
}

const HALF_ONE: [u8; 2] = 0x3c00u16.to_le_bytes();

/// Half float nearest to `v / 65535`.
fn unorm16_to_half(v: u16) -> [u8; 2] {
    f32_to_half(v as f32 / 65535.0).to_le_bytes()
}

fn half_to_unorm16(h: [u8; 2]) -> [u8; 2] {
    ((half_to_f32(u16::from_le_bytes(h)).clamp(0.0, 1.0) * 65535.0 + 0.5) as u16).to_le_bytes()
}

pub fn f32_to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    let exp = (bits >> 23 & 0xff) as i32 - 112;
    let frac = bits & 0x7f_ffff;
    if exp >= 31 {
        let nan = exp == 143 && frac != 0;
        return sign | 0x7c00 | (nan as u16) << 9;
    }
    // Shift the significand into place and round to even; a carry moves into the exponent.
    let (m, shift) = if exp > 0 { ((exp as u32) << 23 | frac, 13) } else { (frac | 0x80_0000, 14 - exp) };
    if shift > 24 {
        return sign;
    }
    let (kept, rest, half) = (m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1));
    sign | (kept + (rest > half || rest == half && kept & 1 == 1) as u32) as u16
}

pub fn half_to_f32(h: u16) -> f32 {
    let sign = (h as u32 & 0x8000) << 16;
    let (exp, frac) = (h as u32 >> 10 & 31, h as u32 & 0x3ff);
    let magnitude = match exp {
        0 => return f32::from_bits(sign | (frac as f32 / 16_777_216.0).to_bits()),
        31 => 0x7f80_0000 | frac << 13,
        _ => (exp + 112) << 23 | frac << 13,
    };
    f32::from_bits(sign | magnitude)
}

/// Converts one row for upload with `layout.host()`. Extra bytes in either slice are ignored.
pub fn upload_row(layout: Layout, src: &[u8], dst: &mut [u8]) {
    use Layout::*;
    match layout {
        Bgra8 => map32(src, dst, swap_red_blue),
        Bgrx8 => map32(src, dst, |p| swap_red_blue(p) | 0xff00_0000),
        Rgbx8 => map32(src, dst, |p| p | 0xff00_0000),
        Argb8 => map32(src, dst, |p| p.rotate_right(8)),
        Abgr8 => map32(src, dst, u32::swap_bytes),
        Bgra5551 => map16(src, dst, |p| p & 0x07c1 | p << 10 & 0xf800 | p >> 10 & 0x003e),
        Argb1555 => map16(src, dst, |p| p.rotate_left(1)),
        Xrgb1555 => map16(src, dst, |p| p << 1 | 1),
        Bgra4444 => map16(src, dst, swap_4444),
        Argb4444 => map16(src, dst, |p| p.rotate_left(4)),
        Rg16 => map::<4, 4>(src, dst, |[a, b, c, d]| {
            let (r, g) = (unorm16_to_half(u16::from_le_bytes([a, b])), unorm16_to_half(u16::from_le_bytes([c, d])));
            [r[0], r[1], g[0], g[1]]
        }),
        Rgba16 => map::<2, 2>(src, dst, |p| unorm16_to_half(u16::from_le_bytes(p))),
        A16F => map::<2, 8>(src, dst, |[a, b]| [0, 0, 0, 0, 0, 0, a, b]),
        L16F => map::<2, 8>(src, dst, |[a, b]| [a, b, a, b, a, b, HALF_ONE[0], HALF_ONE[1]]),
        La16F => map::<4, 8>(src, dst, |[a, b, c, d]| [a, b, a, b, a, b, c, d]),
        Rgbx16F => map::<8, 8>(src, dst, |[a, b, c, d, e, f, _, _]| [a, b, c, d, e, f, HALF_ONE[0], HALF_ONE[1]]),
        A32F => map::<4, 16>(src, dst, |a| pack4([[0; 4], [0; 4], [0; 4], a])),
        L32F => map::<4, 16>(src, dst, |l| pack4([l, l, l, 1f32.to_le_bytes()])),
        La32F => map::<8, 16>(src, dst, |[a, b, c, d, e, f, g, h]| {
            let l = [a, b, c, d];
            pack4([l, l, l, [e, f, g, h]])
        }),
        Bgr10A2 => map32(src, dst, |p| p & 0xc00f_fc00 | p >> 20 & 0x3ff | (p & 0x3ff) << 20),
        Uyvy | Yuyv => {
            let uyvy = layout == Uyvy;
            for (s, d) in src.chunks_exact(4).zip(dst.chunks_mut(8)) {
                let [cb, y0, cr, y1] = if uyvy { [s[0], s[1], s[2], s[3]] } else { [s[1], s[0], s[3], s[2]] };
                map::<1, 4>(&[y0, y1], d, |[y]| [cr, y, cb, 255]);
            }
        }
        _ => {
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
        }
    }
}

fn pack4(c: [[u8; 4]; 4]) -> [u8; 16] {
    let mut out = [0; 16];
    for (o, c) in out.chunks_exact_mut(4).zip(c) {
        o.copy_from_slice(&c);
    }
    out
}

/// `v * max / 255`, rounded.
fn narrow(v: u8, max: u16) -> u16 {
    (v as u16 * max + 127) / 255
}

/// Converts one row of `layout.readback_format()` pixels to guest memory. Ignored guest channels are
/// written as opaque. Returns false if the layout has no readback format.
fn readback_row(layout: Layout, src: &[u8], dst: &mut [u8]) -> bool {
    use Layout::*;
    match layout {
        Rgba8 | Rgba16F => {
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
        }
        Bgra8 => map32(src, dst, swap_red_blue),
        Bgrx8 => map32(src, dst, |p| swap_red_blue(p) | 0xff00_0000),
        Rgbx8 => map32(src, dst, |p| p | 0xff00_0000),
        Argb8 => map32(src, dst, |p| p.rotate_left(8)),
        Abgr8 => map32(src, dst, u32::swap_bytes),
        Rgb8 => map::<4, 3>(src, dst, |[r, g, b, _]| [r, g, b]),
        A8 => map::<4, 1>(src, dst, |[_, _, _, a]| [a]),
        L8 | R8 => map::<4, 1>(src, dst, |[r, _, _, _]| [r]),
        La8 => map::<4, 2>(src, dst, |[r, _, _, a]| [r, a]),
        Rg8 => map::<4, 2>(src, dst, |[r, g, _, _]| [r, g]),
        Rgb565 => map::<4, 2>(src, dst, |[r, g, b, _]| {
            (narrow(r, 31) << 11 | narrow(g, 63) << 5 | narrow(b, 31)).to_le_bytes()
        }),
        Rgba5551 | Bgra5551 | Argb1555 | Xrgb1555 => map::<4, 2>(src, dst, |[r, g, b, a]| {
            let (r, g, b, a) = (narrow(r, 31), narrow(g, 31), narrow(b, 31), narrow(a, 1));
            match layout {
                Rgba5551 => r << 11 | g << 6 | b << 1 | a,
                Bgra5551 => b << 11 | g << 6 | r << 1 | a,
                Argb1555 => a << 15 | r << 10 | g << 5 | b,
                _ => 0x8000 | r << 10 | g << 5 | b,
            }
            .to_le_bytes()
        }),
        Rgba4444 | Bgra4444 | Argb4444 => map::<4, 2>(src, dst, |[r, g, b, a]| {
            let (r, g, b, a) = (narrow(r, 15), narrow(g, 15), narrow(b, 15), narrow(a, 15));
            match layout {
                Rgba4444 => r << 12 | g << 8 | b << 4 | a,
                Bgra4444 => b << 12 | g << 8 | r << 4 | a,
                _ => a << 12 | r << 8 | g << 4 | b,
            }
            .to_le_bytes()
        }),
        Rgba16 => map::<2, 2>(src, dst, half_to_unorm16),
        Rg16 => map::<8, 4>(src, dst, |[a, b, c, d, ..]| {
            let (r, g) = (half_to_unorm16([a, b]), half_to_unorm16([c, d]));
            [r[0], r[1], g[0], g[1]]
        }),
        A16F => map::<8, 2>(src, dst, |[.., a, b]| [a, b]),
        L16F | R16F => map::<8, 2>(src, dst, |[a, b, ..]| [a, b]),
        La16F => map::<8, 4>(src, dst, |[a, b, _, _, _, _, c, d]| [a, b, c, d]),
        Rg16F => map::<8, 4>(src, dst, |[a, b, c, d, ..]| [a, b, c, d]),
        Rgb16F => map::<8, 6>(src, dst, |[a, b, c, d, e, f, ..]| [a, b, c, d, e, f]),
        Rgbx16F => map::<8, 8>(src, dst, |[a, b, c, d, e, f, ..]| [a, b, c, d, e, f, HALF_ONE[0], HALF_ONE[1]]),
        A32F | L32F | La32F | R32F | Rg32F | Rgb32F | Rgba32F | Rgb10A2 | Bgr10A2 | Uyvy | Yuyv | Depth16
        | Depth32 | Depth24Stencil8 => return false,
    }
    true
}

/// Checks that `height` rows of `row` bytes, `stride` bytes apart, fit in `len` bytes.
pub fn check_rows(len: usize, stride: usize, row: usize, height: usize) -> Result<(), FormatError> {
    let Some(last) = height.checked_sub(1) else { return Ok(()) };
    let end = last.checked_mul(stride).and_then(|n| n.checked_add(row));
    if row > stride && last > 0 || end.is_none_or(|e| e > len) {
        return Err(FormatError::Bounds);
    }
    Ok(())
}

/// Converts a rectangle whose first pixel is at the start of both slices.
fn convert(
    src: &[u8],
    (src_stride, src_row): (usize, Option<usize>),
    dst: &mut [u8],
    (dst_stride, dst_row): (usize, Option<usize>),
    height: usize,
    mut f: impl FnMut(&[u8], &mut [u8]),
) -> Result<(), FormatError> {
    let (Some(src_row), Some(dst_row)) = (src_row, dst_row) else { return Err(FormatError::Bounds) };
    check_rows(src.len(), src_stride, src_row, height)?;
    check_rows(dst.len(), dst_stride, dst_row, height)?;
    for y in 0..height {
        f(&src[y * src_stride..][..src_row], &mut dst[y * dst_stride..][..dst_row]);
    }
    Ok(())
}

/// Converts guest pixels to `layout.host()` pixels.
pub fn upload(
    layout: Layout,
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
) -> Result<(), FormatError> {
    let to = width.checked_mul(layout.host().bytes_per_pixel);
    convert(src, (src_stride, layout.row_bytes(width)), dst, (dst_stride, to), height, |s, d| upload_row(layout, s, d))
}

/// Converts `layout.readback_format()` pixels to guest memory.
pub fn readback(
    layout: Layout,
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
) -> Result<(), FormatError> {
    let from = layout.readback_format().ok_or(FormatError::Unsupported)?;
    let row = width.checked_mul(from.bytes_per_pixel);
    convert(src, (src_stride, row), dst, (dst_stride, layout.row_bytes(width)), height, |s, d| {
        readback_row(layout, s, d);
    })
}

// ---------------------------------------------------------------------------------------------
// YCbCr

/// Conversion coefficients scaled by 65536: luma, Cr to red, Cb and Cr to green, Cb to blue.
#[derive(Clone, Copy, Debug)]
pub struct Ycbcr {
    luma_offset: i32,
    luma: i32,
    cr_r: i32,
    cb_g: i32,
    cr_g: i32,
    cb_b: i32,
}

impl Ycbcr {
    pub fn new(bt709: bool, full_range: bool) -> Self {
        let (cr_r, cb_g, cr_g, cb_b) = match (bt709, full_range) {
            (false, true) => (91881, 22553, 46802, 116130),
            (false, false) => (104597, 25675, 53279, 132201),
            (true, true) => (103206, 12276, 30679, 121609),
            (true, false) => (117489, 13975, 34925, 138438),
        };
        let (luma_offset, luma) = if full_range { (0, 65536) } else { (16, 76309) };
        Ycbcr { luma_offset, luma, cr_r, cb_g, cr_g, cb_b }
    }

    #[inline(always)]
    pub fn rgba(&self, y: u8, cb: u8, cr: u8) -> [u8; 4] {
        let y = (y as i32 - self.luma_offset) * self.luma + 32768;
        let (cb, cr) = (cb as i32 - 128, cr as i32 - 128);
        let c = |v: i32| (v >> 16).clamp(0, 255) as u8;
        [c(y + cr * self.cr_r), c(y - cb * self.cb_g - cr * self.cr_g), c(y + cb * self.cb_b), 255]
    }

    /// One row of a biplanar surface; `chroma` holds Cb, Cr pairs for two pixels each if `halved`.
    pub fn biplanar_row(&self, luma: &[u8], chroma: &[u8], halved: bool, dst: &mut [u8]) {
        let step = 1 + halved as usize;
        for ((y, c), d) in luma.chunks(step).zip(chroma.chunks_exact(2)).zip(dst.chunks_mut(4 * step)) {
            map::<1, 4>(y, d, |[y]| self.rgba(y, c[0], c[1]));
        }
    }
}

/// A plane's bytes and stride.
pub type PlaneData<'a> = (&'a [u8], usize);

/// Converts a biplanar surface such as '420v' to RGBA. Chroma is not interpolated.
#[allow(clippy::too_many_arguments)]
pub fn biplanar_to_rgba(
    format: &SurfaceFormat,
    bt709: bool,
    (luma, luma_stride): PlaneData,
    (chroma, chroma_stride): PlaneData,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
) -> Result<(), FormatError> {
    let [_, plane] = format.planes else { return Err(FormatError::Unsupported) };
    let row = width.checked_mul(4).ok_or(FormatError::Bounds)?;
    let chroma_row = width.div_ceil(1 << plane.shift_x) * 2;
    check_rows(luma.len(), luma_stride, width, height)?;
    check_rows(chroma.len(), chroma_stride, chroma_row, height.div_ceil(1 << plane.shift_y))?;
    check_rows(dst.len(), dst_stride, row, height)?;
    let matrix = Ycbcr::new(bt709, format.full_range);
    for y in 0..height {
        matrix.biplanar_row(
            &luma[y * luma_stride..][..width],
            &chroma[(y >> plane.shift_y) * chroma_stride..][..chroma_row],
            plane.shift_x == 1,
            &mut dst[y * dst_stride..][..row],
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// PVRTC

const PVRTC_MAX_SIZE: usize = 4096;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Pvrtc {
    /// 2 bits per pixel in blocks of 8x4 instead of 4 bits per pixel in blocks of 4x4.
    pub two_bits: bool,
    pub alpha: bool,
    pub srgb: bool,
}

/// What modulation says about one pixel: a weight from 0 to 8, or how to derive it.
const PUNCH_THROUGH: u8 = 0x10;
const AVERAGE_ALL: u8 = 0x20;
const AVERAGE_X: u8 = 0x21;
const AVERAGE_Y: u8 = 0x22;

impl Pvrtc {
    pub fn from_gl(internal: u32) -> Option<Self> {
        let (two_bits, alpha, srgb) = match internal {
            0x8c00 => (false, false, false),
            0x8c01 => (true, false, false),
            0x8c02 => (false, true, false),
            0x8c03 => (true, true, false),
            0x8a54 => (true, false, true),
            0x8a55 => (false, false, true),
            0x8a56 => (true, true, true),
            0x8a57 => (false, true, true),
            _ => return None,
        };
        Some(Pvrtc { two_bits, alpha, srgb })
    }

    fn block_width(self) -> usize {
        if self.two_bits { 8 } else { 4 }
    }

    /// Blocks that hold pixels in each direction.
    fn blocks(self, width: usize, height: usize) -> Option<(usize, usize)> {
        let valid = |n: usize| n.is_power_of_two() && n <= PVRTC_MAX_SIZE;
        (valid(width) && valid(height)).then(|| ((width / self.block_width()).max(1), (height / 4).max(1)))
    }

    /// Bytes the guest passes for one mipmap level (never less than 2x2 blocks), or None if the size
    /// is not a power of two up to 4096.
    pub fn data_size(self, width: usize, height: usize) -> Option<usize> {
        self.blocks(width, height).map(|(x, y)| x.max(2) * y.max(2) * 8)
    }

    /// Decodes one mipmap level to tightly packed RGBA. sRGB levels stay sRGB-encoded.
    pub fn decode(self, data: &[u8], width: usize, height: usize, out: &mut [u8]) -> Result<(), FormatError> {
        let (bw, bh) = self.blocks(width, height).ok_or(FormatError::Bounds)?;
        let data = data.get(..bw * bh * 8).ok_or(FormatError::Bounds)?;
        let out = out.get_mut(..width * height * 4).ok_or(FormatError::Bounds)?;
        let size_x = self.block_width();
        let stride = bw * size_x;

        // Both colours of every block, and the weight of every pixel, in reading order.
        let mut colors = vec![[0i32; 8]; bw * bh];
        let mut weights = vec![0u8; stride * bh * 4];
        for by in 0..bh {
            for bx in 0..bw {
                let mut word = [0; 8];
                word.copy_from_slice(&data[block_index(bx, by, bw, bh) * 8..][..8]);
                let word = u64::from_le_bytes(word);
                let (bits, color) = (word as u32, (word >> 32) as u32);
                colors[by * bw + bx] = endpoint_colors(color);
                let block = &mut weights[by * 4 * stride + bx * size_x..];
                if self.two_bits {
                    modulation_2bpp(bits, color & 1 != 0, block, stride);
                } else {
                    let table = if color & 1 == 0 { [0, 3, 5, 8] } else { [0, 4, 4 | PUNCH_THROUGH, 8] };
                    for i in 0..16 {
                        block[i / 4 * stride + i % 4] = table[(bits >> (2 * i) & 3) as usize];
                    }
                }
            }
        }
        if self.two_bits {
            fill_averages(&mut weights, stride);
        }

        // Colours are exact at block centres. Interpolate down the columns first, then step across.
        let shift = self.two_bits as i32;
        for (y, row) in out.chunks_exact_mut(width * 4).enumerate() {
            let above = (y + bh * 4 - 2) % (bh * 4);
            let (r0, fy) = (above / 4, (above % 4) as i32);
            let r1 = (r0 + 1) % bh;
            let column = |bx: usize| -> [i32; 8] {
                let (a, b) = (&colors[r0 * bw + bx], &colors[r1 * bw + bx]);
                std::array::from_fn(|i| a[i] * (4 - fy) + b[i] * fy)
            };
            let mut left = column(0);
            for bx in 0..bw {
                let right = column((bx + 1) % bw);
                let mut c: [i32; 8] = std::array::from_fn(|i| left[i] * size_x as i32);
                let step: [i32; 8] = std::array::from_fn(|i| right[i] - left[i]);
                for fx in 0..size_x {
                    let x = (bx * size_x + size_x / 2 + fx) % stride;
                    if x < width {
                        let m = weights[y * stride + x];
                        let w = (m & 15) as i32;
                        let mix = |i: usize, up: i32, down: i32| {
                            // Widen 5-bit (4-bit for alpha) interpolated values to 8 bits.
                            let wide = |v: i32| (v >> (up + shift)) + (v >> (down + shift));
                            ((wide(c[i]) * (8 - w) + wide(c[i + 4]) * w) >> 3) as u8
                        };
                        let alpha = match m & PUNCH_THROUGH {
                            _ if !self.alpha => 255,
                            0 => mix(3, 0, 4),
                            _ => 0,
                        };
                        row[x * 4..x * 4 + 4].copy_from_slice(&[mix(0, 1, 6), mix(1, 1, 6), mix(2, 1, 6), alpha]);
                    }
                    c.iter_mut().zip(&step).for_each(|(c, s)| *c += s);
                }
                left = right;
            }
        }
        Ok(())
    }
}

/// Blocks are stored in Morton order with Y in the lowest bit; the longer side's extra bits follow.
fn block_index(x: usize, y: usize, bw: usize, bh: usize) -> usize {
    let bits = bw.min(bh).trailing_zeros();
    let interleaved = (0..bits).fold(0, |n, i| n | (y >> i & 1) << (2 * i) | (x >> i & 1) << (2 * i + 1));
    interleaved | (x >> bits | y >> bits) << (2 * bits)
}

/// Colours A and B as five bits each for red, green and blue and four for alpha.
fn endpoint_colors(word: u32) -> [i32; 8] {
    let field = |low: u32, bits: u32| (word >> low & ((1 << bits) - 1)) as i32;
    let from4 = |v: i32| v << 1 | v >> 3;
    let from3 = |v: i32| v << 2 | v >> 1;
    let a = if field(15, 1) != 0 {
        [field(10, 5), field(5, 5), from4(field(1, 4)), 15]
    } else {
        [from4(field(8, 4)), from4(field(4, 4)), from3(field(1, 3)), field(12, 3) << 1]
    };
    let b = if field(31, 1) != 0 {
        [field(26, 5), field(21, 5), field(16, 5), 15]
    } else {
        [from4(field(24, 4)), from4(field(20, 4)), from4(field(16, 4)), field(28, 3) << 1]
    };
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

fn modulation_2bpp(bits: u32, interpolated: bool, block: &mut [u8], stride: usize) {
    if !interpolated {
        for i in 0..32 {
            block[i / 8 * stride + i % 8] = (bits >> i & 1) as u8 * 8;
        }
        return;
    }
    // Every second pixel is stored with two bits. The low bits of the first and the centre one
    // choose the interpolation direction instead, and those two pixels repeat their high bit.
    let mode = match (bits & 1, bits >> 20 & 1) {
        (0, _) => AVERAGE_ALL,
        (_, 0) => AVERAGE_X,
        _ => AVERAGE_Y,
    };
    let mut bits = bits & !1 | bits >> 1 & 1;
    if mode != AVERAGE_ALL {
        bits = bits & !(1 << 20) | (bits >> 21 & 1) << 20;
    }
    for y in 0..4 {
        for x in 0..8 {
            block[y * stride + x] = if (x ^ y) & 1 == 0 {
                let w = [0, 3, 5, 8][(bits & 3) as usize];
                bits >>= 2;
                w
            } else {
                mode
            };
        }
    }
}

/// Computes the pixels that 2bpp modulation leaves out from their stored neighbours.
fn fill_averages(weights: &mut [u8], stride: usize) {
    let rows = weights.len() / stride;
    for y in 0..rows {
        for x in 0..stride {
            let mode = weights[y * stride + x];
            if mode < AVERAGE_ALL {
                continue;
            }
            // Neighbours always have the other checkerboard colour, so they are never derived ones.
            let at = |x: usize, y: usize| weights[y % rows * stride + x % stride] as u32;
            let across = at(x + stride - 1, y) + at(x + 1, y);
            let down = at(x, y + rows - 1) + at(x, y + 1);
            weights[y * stride + x] = match mode {
                AVERAGE_X => (across + 1) / 2,
                AVERAGE_Y => (down + 1) / 2,
                _ => (across + down + 2) / 4,
            } as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Layout::*;
    use super::*;

    const ALL: &[Layout] = &[
        Bgra8, Bgrx8, Rgba8, Rgbx8, Argb8, Abgr8, Rgb8, Rgb565, Rgba5551, Bgra5551, Argb1555, Xrgb1555, Rgba4444,
        Bgra4444, Argb4444, A8, L8, La8, R8, Rg8, Rg16, Rgba16, A16F, L16F, La16F, R16F, Rg16F, Rgb16F, Rgba16F,
        Rgbx16F, A32F, L32F, La32F, R32F, Rg32F, Rgb32F, Rgba32F, Rgb10A2, Bgr10A2, Uyvy, Yuyv, Depth16, Depth32,
        Depth24Stencil8,
    ];

    fn up(layout: Layout, src: &[u8]) -> Vec<u8> {
        let width = src.len() / layout.bytes_per_pixel();
        let mut out = vec![0; width * layout.host().bytes_per_pixel];
        upload(layout, src, src.len(), &mut out, usize::MAX, width, 1).unwrap();
        out
    }

    /// What readPixels returns for a texture holding host pixels.
    fn read_pixels(layout: Layout, host: &[u8]) -> Vec<u8> {
        let wide = |v: u16, max: u16| (v as u32 * 255 / max as u32) as u8;
        let words = || host.chunks(2).map(|p| u16::from_le_bytes([p[0], p[1]]));
        let one = HALF_ONE;
        match (layout.host().format, layout.host().ty) {
            (gl::RGBA, gl::UNSIGNED_BYTE | gl::HALF_FLOAT) => host.to_vec(),
            (gl::RGB, gl::UNSIGNED_BYTE) => host.chunks(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
            (gl::ALPHA, _) => host.iter().flat_map(|&a| [0, 0, 0, a]).collect(),
            (gl::LUMINANCE, _) => host.iter().flat_map(|&l| [l, l, l, 255]).collect(),
            (gl::LUMINANCE_ALPHA, _) => host.chunks(2).flat_map(|p| [p[0], p[0], p[0], p[1]]).collect(),
            (gl::RED, gl::UNSIGNED_BYTE) => host.iter().flat_map(|&r| [r, 0, 0, 255]).collect(),
            (gl::RG, gl::UNSIGNED_BYTE) => host.chunks(2).flat_map(|p| [p[0], p[1], 0, 255]).collect(),
            (gl::RED, _) => host.chunks(2).flat_map(|p| [p[0], p[1], 0, 0, 0, 0, one[0], one[1]]).collect(),
            (gl::RG, _) => host.chunks(4).flat_map(|p| [p[0], p[1], p[2], p[3], 0, 0, one[0], one[1]]).collect(),
            (gl::RGB, gl::HALF_FLOAT) => {
                host.chunks(6).flat_map(|p| [p[0], p[1], p[2], p[3], p[4], p[5], one[0], one[1]]).collect()
            }
            (_, gl::UNSIGNED_SHORT_5_6_5) => {
                words().flat_map(|p| [wide(p >> 11, 31), wide(p >> 5 & 63, 63), wide(p & 31, 31), 255]).collect()
            }
            (_, gl::UNSIGNED_SHORT_5_5_5_1) => words()
                .flat_map(|p| [wide(p >> 11, 31), wide(p >> 6 & 31, 31), wide(p >> 1 & 31, 31), wide(p & 1, 1)])
                .collect(),
            (_, gl::UNSIGNED_SHORT_4_4_4_4) => words()
                .flat_map(|p| [wide(p >> 12, 15), wide(p >> 8 & 15, 15), wide(p >> 4 & 15, 15), wide(p & 15, 15)])
                .collect(),
            other => panic!("{other:x?}"),
        }
    }

    #[test]
    fn channels_end_up_in_the_right_place() {
        assert_eq!(up(Bgra8, &[1, 2, 3, 4]), [3, 2, 1, 4]);
        assert_eq!(up(Bgrx8, &[1, 2, 3, 4]), [3, 2, 1, 255]);
        assert_eq!(up(Argb8, &[1, 2, 3, 4]), [2, 3, 4, 1]);
        assert_eq!(up(Abgr8, &[1, 2, 3, 4]), [4, 3, 2, 1]);
        // One saturated channel at a time, as the RGBA word the host expects.
        let word = |l, v: u16| {
            let b = up(l, &v.to_le_bytes());
            u16::from_le_bytes([b[0], b[1]])
        };
        let (r5, g5, b5) = (0xf800, 0x07c0, 0x003e);
        assert_eq!([0x7c00, 0x03e0, 0x001f, 0x8000].map(|v| word(Argb1555, v)), [r5, g5, b5, 1]);
        assert_eq!(word(Xrgb1555, 0x7c00), r5 | 1);
        assert_eq!([0x003e, 0x07c0, 0xf800, 1].map(|v| word(Bgra5551, v)), [r5, g5, b5, 1]);
        assert_eq!(word(Argb4444, 0xf123), 0x123f);
        assert_eq!(word(Bgra4444, 0x3214), 0x1234);
        let ten = up(Bgr10A2, &(1u32 << 30 | 2 << 20 | 3 << 10 | 4).to_le_bytes());
        assert_eq!(ten, (1u32 << 30 | 4 << 20 | 3 << 10 | 2).to_le_bytes());
        assert_eq!(up(Uyvy, &[10, 20, 30, 40]), [30, 20, 10, 255, 30, 40, 10, 255]);
        assert_eq!(up(Yuyv, &[20, 10, 40, 30]), [30, 20, 10, 255, 30, 40, 10, 255]);
        assert_eq!(up(A16F, &[1, 2]), [0, 0, 0, 0, 0, 0, 1, 2]);
        assert_eq!(up(La16F, &[1, 2, 3, 4]), [1, 2, 1, 2, 1, 2, 3, 4]);
        assert_eq!(up(Rgba16, &[0xff, 0xff, 0, 0, 0, 0, 0xff, 0xff]), [0, 0x3c, 0, 0, 0, 0, 0, 0x3c]);
    }

    #[test]
    fn a_422_row_may_end_in_half_a_pair() {
        assert_eq!(Uyvy.row_bytes(3), Some(8));
        let mut out = [0; 12];
        upload(Uyvy, &[1, 2, 3, 4, 5, 6, 7, 8], 8, &mut out, 12, 3, 1).unwrap();
        assert_eq!(out, [3, 2, 1, 255, 3, 4, 1, 255, 7, 6, 5, 255]);
    }

    #[test]
    fn guest_pixels_survive_upload_and_readback() {
        let mut seed = 1u32;
        let noise: Vec<u8> = std::iter::repeat_with(|| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        })
        .take(4800)
        .collect();
        for &l in ALL {
            let Some(rb) = l.readback_format() else { continue };
            let mut src = noise.clone();
            match l {
                Bgrx8 | Rgbx8 => src.chunks_mut(4).for_each(|p| p[3] = 255),
                Xrgb1555 => src.chunks_mut(2).for_each(|p| p[1] |= 0x80),
                Rgbx16F => src.chunks_mut(8).for_each(|p| p[6..].copy_from_slice(&HALF_ONE)),
                _ => {}
            }
            let width = src.len() / l.bytes_per_pixel();
            let read = read_pixels(l, &up(l, &src));
            assert_eq!(read.len(), width * rb.bytes_per_pixel, "{l:?}");
            let mut back = vec![0; src.len()];
            readback(l, &read, read.len(), &mut back, src.len(), width, 1).unwrap();
            if matches!(l, Rgba16 | Rg16) {
                // Half floats keep 11 significant bits.
                for (a, b) in src.chunks(2).zip(back.chunks(2)) {
                    let (a, b) = (u16::from_le_bytes([a[0], a[1]]), u16::from_le_bytes([b[0], b[1]]));
                    assert!(a.abs_diff(b) <= 17, "{a} {b}");
                }
            } else {
                assert_eq!(back, src, "{l:?}");
            }
        }
    }

    #[test]
    fn direct_layouts_are_copied() {
        let src: Vec<u8> = (0..96u8).map(|i| i.wrapping_mul(37)).collect();
        for &l in ALL {
            let direct = l.host().bytes_per_pixel == l.bytes_per_pixel() && up(l, &src) == src;
            assert_eq!(direct, l.is_direct(), "{l:?}");
        }
    }

    #[test]
    fn rectangles_are_checked() {
        let src = [0u8; 64];
        let mut dst = [0u8; 64];
        assert_eq!(upload(Bgra8, &src, 16, &mut dst, 16, 4, 4), Ok(()));
        assert_eq!(upload(Bgra8, &src, 16, &mut dst, 16, 4, 5), Err(FormatError::Bounds));
        assert_eq!(upload(Bgra8, &src, 12, &mut dst, 16, 4, 2), Err(FormatError::Bounds));
        assert_eq!(upload(Bgra8, &src, 16, &mut dst[..60], 16, 4, 4), Err(FormatError::Bounds));
        assert_eq!(upload(Bgra8, &src, usize::MAX, &mut dst, 16, 1, 3), Err(FormatError::Bounds));
        assert_eq!(upload(Bgra8, &src, 16, &mut dst, 16, usize::MAX, 1), Err(FormatError::Bounds));
        assert_eq!(upload(Bgra8, &src, 0, &mut dst, 0, 4, 0), Ok(()));
        assert_eq!(readback(Uyvy, &src, 16, &mut dst, 16, 4, 1), Err(FormatError::Unsupported));
        // The last row may be shorter than the stride.
        assert_eq!(upload(Bgra8, &src[..56], 16, &mut dst[..56], 16, 2, 4), Ok(()));
    }

    #[test]
    fn half_floats_round_to_even() {
        for h in 0..=u16::MAX {
            let f = half_to_f32(h);
            assert!(f.is_nan() || f32_to_half(f) == h, "{h:x}");
        }
        assert_eq!(f32_to_half(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(f32_to_half(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f32_to_half(65520.0), 0x7c00);
        assert_eq!(f32_to_half(f32::MIN_POSITIVE), 0);
        assert!(half_to_f32(f32_to_half(f32::NAN)).is_nan());
    }

    #[test]
    fn gl_triples() {
        assert_eq!(from_gl(gl::RGBA, gl::BGRA, gl::UNSIGNED_BYTE), Some((Bgra8, false)));
        assert_eq!(from_gl(gl::RGBA, gl::RGBA, gl::HALF_FLOAT_OES), Some((Rgba16F, false)));
        assert_eq!(from_gl(gl::SRGB_ALPHA, gl::SRGB_ALPHA, gl::UNSIGNED_BYTE), Some((Rgba8, true)));
        assert_eq!(from_gl(gl::SRGB8_ALPHA8, gl::BGRA, gl::UNSIGNED_BYTE), Some((Bgra8, true)));
        assert_eq!(from_gl(gl::SRGB8_ALPHA8, gl::RGBA, gl::UNSIGNED_SHORT_4_4_4_4), None);
        assert_eq!(from_gl(gl::RGBA, gl::RGBA, 0), None);
        assert_eq!(Bgra8.host_srgb().unwrap().internal, gl::SRGB8_ALPHA8);
        assert!(!A8.host().sized && Bgra8.host().sized);
        assert_eq!(from_sized(0x93a1), Some((Bgra8, false)));
    }

    #[test]
    fn text_and_video_surfaces() {
        let text = surface_format(u32::from_be_bytes(*b"LA08")).unwrap();
        assert_eq!((text.planes.len(), text.planes[0].layout.bytes_per_pixel()), (1, 2));
        let format = surface_format(u32::from_be_bytes(*b"420v")).unwrap();
        // 3x3: white, black and red in the first row; chroma is 2x2.
        let luma = [235, 16, 81, 235, 16, 81, 16, 16, 16];
        let chroma = [128, 128, 90, 240, 128, 128, 128, 128];
        let mut out = [0; 36];
        biplanar_to_rgba(format, false, (&luma, 3), (&chroma, 4), &mut out, 12, 3, 3).unwrap();
        assert_eq!(out[..12], [255, 255, 255, 255, 0, 0, 0, 255, 254, 0, 0, 255]);
        assert_eq!(out[12..24], out[..12]);
        assert_eq!(out[24..], [0, 0, 0, 255].repeat(3));
        let short = biplanar_to_rgba(format, false, (&luma, 3), (&chroma[..6], 4), &mut out, 12, 3, 3);
        assert_eq!(short, Err(FormatError::Bounds));
        let grey = Ycbcr::new(true, true);
        assert!((0..=255).all(|y| grey.rgba(y, 128, 128) == [y, y, y, 255]));
    }

    const OPAQUE_RED: u32 = 0x7c00;
    const OPAQUE_BLUE: u32 = 0x001f;

    /// A block with colour A in the low half and B in the high half of the upper word.
    fn block(modulation: u32, a: u32, b: u32, mode: u32) -> [u8; 8] {
        ((((b | 0x8000) << 16 | a | 0x8000) as u64 & !1 | mode as u64) << 32 | modulation as u64).to_le_bytes()
    }

    fn decode(two_bits: bool, blocks: &[[u8; 8]], width: usize, height: usize) -> Vec<[u8; 4]> {
        let mut out = vec![0; width * height * 4];
        let p = Pvrtc { two_bits, alpha: true, srgb: false };
        p.decode(&blocks.concat(), width, height, &mut out).unwrap();
        out.chunks(4).map(|p| [p[0], p[1], p[2], p[3]]).collect()
    }

    #[test]
    fn pvrtc_4bpp_weights() {
        // Pixels 0 to 3 of each block use the four modulation values.
        let px = decode(false, &[block(0b11_10_01_00, OPAQUE_RED, OPAQUE_BLUE, 0); 4], 8, 8);
        let row = [[255, 0, 0, 255], [159, 0, 95, 255], [95, 0, 159, 255], [0, 0, 255, 255]];
        assert_eq!(px[..4], row);
        assert_eq!(px[4..8], row);
        assert_eq!(px[8], [255, 0, 0, 255]);
        let px = decode(false, &[block(0b11_10_01_00, OPAQUE_RED, OPAQUE_BLUE, 1); 4], 8, 8);
        assert_eq!(px[..4], [[255, 0, 0, 255], [127, 0, 127, 255], [127, 0, 127, 0], [0, 0, 255, 255]]);
    }

    #[test]
    fn pvrtc_colors_interpolate_between_blocks_in_morton_order() {
        // Second in storage is the block below, third the one to the right.
        let (red, black) = (block(0, OPAQUE_RED, 0, 0), block(0, 0, 0, 0));
        let px = decode(false, &[red, red, black, black], 8, 8);
        let ramp: Vec<u8> = px[..8].iter().map(|p| p[0]).collect();
        assert_eq!(ramp, [127, 191, 255, 191, 127, 63, 0, 63]);
        assert!((0..8).all(|y| px[y * 8..][..8] == px[..8]));
        let px = decode(false, &[red, black, red, black], 8, 8);
        assert_eq!((0..8).map(|y| px[y * 8][0]).collect::<Vec<_>>(), ramp);
    }

    #[test]
    fn pvrtc_translucent_colors() {
        // A: alpha 3 of 7, red 15 of 15. The remaining channels are 0.
        let word = (3u64 << 12 | 15 << 8) << 32;
        let px = decode(false, &[word.to_le_bytes(); 4], 8, 8);
        assert!(px.iter().all(|p| *p == [255, 0, 0, 102]));
        let p = Pvrtc { two_bits: false, alpha: false, srgb: false };
        let mut out = [0; 256];
        p.decode(&word.to_le_bytes().repeat(4), 8, 8, &mut out).unwrap();
        assert_eq!(out[..4], [255, 0, 0, 255]);
    }

    #[test]
    fn pvrtc_2bpp_modes() {
        let blue = |px: &[[u8; 4]]| px.iter().map(|p| p[2]).collect::<Vec<_>>();
        // One bit per pixel: the second row of the block is colour B.
        let px = decode(true, &[block(0xff00, OPAQUE_RED, OPAQUE_BLUE, 0); 4], 16, 8);
        assert_eq!(blue(&px[..48]), [[0u8; 16], [255; 16], [0; 16]].concat());
        // Checkerboard with rows 0 and 2 stored as B and rows 1 and 3 as A.
        let rows = 0x00ff_00ffu32;
        // Average of four: two B and two A neighbours.
        let px = decode(true, &[block(rows & !1, OPAQUE_RED, OPAQUE_BLUE, 1); 4], 16, 8);
        assert_eq!(blue(&px[..4]), [255, 127, 255, 127]);
        // Across: neighbours in the same row.
        let px = decode(true, &[block(rows & !(1 << 20), OPAQUE_RED, OPAQUE_BLUE, 1); 4], 16, 8);
        assert_eq!(blue(&px[..4]), [255, 255, 255, 255]);
        assert_eq!(blue(&px[16..20]), [0, 0, 0, 0]);
        // Down: neighbours in the rows above and below.
        let px = decode(true, &[block(rows | 1 << 20, OPAQUE_RED, OPAQUE_BLUE, 1); 4], 16, 8);
        assert_eq!(blue(&px[..4]), [255, 0, 255, 0]);
    }

    #[test]
    fn pvrtc_sizes() {
        let p = Pvrtc::from_gl(0x8c02).unwrap();
        assert_eq!((p.data_size(1, 1), p.data_size(64, 64), p.data_size(24, 24)), (Some(32), Some(2048), None));
        let two = Pvrtc::from_gl(0x8a56).unwrap();
        assert!(two.two_bits && two.alpha && two.srgb);
        assert_eq!((two.data_size(8, 8), two.data_size(64, 64)), (Some(32), Some(1024)));
        let mut out = vec![0; 64 * 64 * 4];
        assert_eq!(p.decode(&[0; 2047], 64, 64, &mut out), Err(FormatError::Bounds));
        assert_eq!(p.decode(&[0; 2048], 64, 64, &mut out[1..]), Err(FormatError::Bounds));
        assert_eq!(p.decode(&[0; 32], 1, 1, &mut out), Ok(()));
        assert_eq!(p.decode(&[], 0, 0, &mut out), Err(FormatError::Bounds));
    }
}
