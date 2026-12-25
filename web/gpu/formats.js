// Maps guest pixel formats to what WebGL2 can store, with converters for layouts WebGL2 lacks.
// A converter reads rows of `src` that are `stride` bytes apart and fills a tightly packed array.

const UB = 0x1401, US = 0x1403, UI = 0x1405, FLOAT = 0x1406, HALF = 0x140b, HALF_OES = 0x8d61;
const RGB = 0x1907, RGBA = 0x1908, ALPHA = 0x1906, LUM = 0x1909, LA = 0x190a, BGRA = 0x80e1;
const RED = 0x1903, RG = 0x8227, DEPTH = 0x1902, DEPTH_STENCIL = 0x84f9;
const RGB_422 = 0x8a1f, REV_4444 = 0x8365, REV_1555 = 0x8366, YUV_88 = 0x85ba, YUV_88_REV = 0x85bb;

let scratch = new Uint8Array(1 << 20);
/** Reusable conversion buffer; valid until the next call. */
export function scratchBytes(size) {
  if (scratch.length < size) scratch = new Uint8Array(Math.max(size, scratch.length * 2));
  return scratch.subarray(0, size);
}

function words(bytes, length) {
  return bytes.byteOffset % 4 ? null : new Uint32Array(bytes.buffer, bytes.byteOffset, length);
}

/** Swaps the red and blue bytes of 32-bit pixels, in either direction. */
export function swapRedBlue(src, stride, w, h, out) {
  if (stride % 4 === 0 && words(src, 0) && words(out, 0)) {
    const s = new Uint32Array(src.buffer, src.byteOffset, src.byteLength >> 2), d = words(out, w * h);
    const step = stride / 4;
    for (let y = 0, o = 0; y < h; y++) {
      for (let i = y * step, end = i + w; i < end; i++) {
        const v = s[i];
        d[o++] = (v & 0xff00ff00) | ((v >>> 16) & 0xff) | ((v & 0xff) << 16);
      }
    }
    return;
  }
  for (let y = 0, o = 0; y < h; y++) {
    for (let i = y * stride, end = i + w * 4; i < end; i += 4, o += 4) {
      out[o] = src[i + 2]; out[o + 1] = src[i + 1]; out[o + 2] = src[i]; out[o + 3] = src[i + 3];
    }
  }
}

// One-pixel converters: `put(src, i, out, o)`.
const perPixel = (bpp, outBpp, put) => (src, stride, w, h, out) => {
  for (let y = 0, o = 0; y < h; y++) {
    for (let i = y * stride, end = i + w * bpp; i < end; i += bpp, o += outBpp) put(src, i, out, o);
  }
};
const argb4444 = perPixel(2, 4, (s, i, d, o) => {
  const v = s[i] | (s[i + 1] << 8);
  d[o] = ((v >> 8) & 15) * 17; d[o + 1] = ((v >> 4) & 15) * 17; d[o + 2] = (v & 15) * 17; d[o + 3] = (v >> 12) * 17;
});
const bgra4444 = perPixel(2, 4, (s, i, d, o) => {
  const v = s[i] | (s[i + 1] << 8);
  d[o] = ((v >> 4) & 15) * 17; d[o + 1] = ((v >> 8) & 15) * 17; d[o + 2] = (v >> 12) * 17; d[o + 3] = (v & 15) * 17;
});
const argb1555 = perPixel(2, 4, (s, i, d, o) => {
  const v = s[i] | (s[i + 1] << 8), r = (v >> 10) & 31, g = (v >> 5) & 31, b = v & 31;
  d[o] = (r << 3) | (r >> 2); d[o + 1] = (g << 3) | (g >> 2); d[o + 2] = (b << 3) | (b >> 2); d[o + 3] = v >> 15 ? 255 : 0;
});
const alpha8 = perPixel(1, 4, (s, i, d, o) => { d[o] = d[o + 1] = d[o + 2] = 0; d[o + 3] = s[i]; });
const rgb8 = perPixel(3, 4, (s, i, d, o) => { d[o] = s[i]; d[o + 1] = s[i + 1]; d[o + 2] = s[i + 2]; d[o + 3] = 255; });

// 16-bit and 32-bit float luminance and alpha become RGBA of the same component type.
const HALF_ONE = [0, 0x3c], FLOAT_ONE = [0, 0, 0x80, 0x3f];
function wideToRgba(size, pattern, one) {
  // pattern: for each RGBA output, the source component, -1 for zero, -2 for one.
  const bpp = size * (Math.max(...pattern) + 1);
  return perPixel(bpp, size * 4, (s, i, d, o) => {
    for (let c = 0; c < 4; c++) {
      const p = pattern[c];
      for (let b = 0; b < size; b++) d[o + c * size + b] = p >= 0 ? s[i + p * size + b] : p === -2 ? one[b] : 0;
    }
  });
}

// APPLE_rgb_422: two pixels share Cb and Cr; sampling yields (Cr, Y, Cb).
const yuv422 = (chroma) => (src, stride, w, h, out) => {
  const luma = 1 - chroma;
  for (let y = 0, o = 0; y < h; y++) {
    for (let x = 0; x < w; x++, o += 3) {
      const pair = y * stride + (x & ~1) * 2;
      out[o] = src[pair + 2 + chroma]; out[o + 1] = src[y * stride + x * 2 + luma]; out[o + 2] = src[pair + chroma];
    }
  }
};

/**
 * internal/format/type: arguments for texImage2D. bpp: guest bytes per pixel. outBpp: bytes after `convert`.
 * base: guest-visible base format. wide: description to migrate to when used as a render target.
 */
const make = (internal, format, type, bpp, base, extra) =>
  ({ internal, format, type, bpp, base, convert: null, outBpp: bpp, wide: null, depth: false, stencil: false, float: false, ...extra });

const WIDE_ALPHA = make(0x8058, RGBA, UB, 1, ALPHA, { convert: alpha8, outBpp: 4 });
const WIDE_SRGB = make(0x8c43, RGBA, UB, 3, RGB, { convert: rgb8, outBpp: 4 });
const HALF_RGB = make(0x881a, RGBA, HALF, 6, RGB, { convert: wideToRgba(2, [0, 1, 2, -2], HALF_ONE), outBpp: 8, float: true });
const FLOAT_RGB = make(0x8814, RGBA, FLOAT, 12, RGB, { convert: wideToRgba(4, [0, 1, 2, -2], FLOAT_ONE), outBpp: 16, float: true });

const table = new Map();
const add = (format, type, entry) => table.set(format * 0x10000 + type, entry);
add(RGBA, UB, make(0x8058, RGBA, UB, 4, RGBA));
add(BGRA, UB, make(0x8058, RGBA, UB, 4, RGBA, { convert: swapRedBlue }));
add(RGBA, 0x8367, table.get(RGBA * 0x10000 + UB));
add(BGRA, 0x8367, table.get(BGRA * 0x10000 + UB));
add(BGRA, 0x8033, make(0x8058, RGBA, UB, 2, RGBA, { convert: bgra4444, outBpp: 4 }));
add(BGRA, REV_4444, make(0x8058, RGBA, UB, 2, RGBA, { convert: argb4444, outBpp: 4 }));
add(BGRA, REV_1555, make(0x8058, RGBA, UB, 2, RGBA, { convert: argb1555, outBpp: 4 }));
add(RGBA, 0x8033, make(0x8056, RGBA, 0x8033, 2, RGBA));
add(RGBA, 0x8034, make(0x8057, RGBA, 0x8034, 2, RGBA));
add(RGB, UB, make(0x8051, RGB, UB, 3, RGB));
add(RGB, 0x8363, make(0x8d62, RGB, 0x8363, 2, RGB));
add(ALPHA, UB, make(ALPHA, ALPHA, UB, 1, ALPHA, { wide: WIDE_ALPHA }));
add(LUM, UB, make(LUM, LUM, UB, 1, LUM));
add(LA, UB, make(LA, LA, UB, 2, LA));
add(RED, UB, make(0x8229, RED, UB, 1, RED));
add(RG, UB, make(0x822b, RG, UB, 2, RG));
add(RGB_422, YUV_88, make(0x8051, RGB, UB, 2, RGB, { convert: yuv422(0), outBpp: 3 }));
add(RGB_422, YUV_88_REV, make(0x8051, RGB, UB, 2, RGB, { convert: yuv422(1), outBpp: 3 }));
add(DEPTH, US, make(0x81a5, DEPTH, US, 2, DEPTH, { depth: true }));
add(DEPTH, UI, make(0x81a6, DEPTH, UI, 4, DEPTH, { depth: true }));
add(DEPTH_STENCIL, 0x84fa, make(0x88f0, DEPTH_STENCIL, 0x84fa, 4, DEPTH_STENCIL, { depth: true, stencil: true }));
for (const [guest, type, size, one, base] of [[HALF_OES, HALF, 2, HALF_ONE, 0], [HALF, HALF, 2, HALF_ONE, 0], [FLOAT, FLOAT, 4, FLOAT_ONE, 1]]) {
  const f = { float: true };
  const wide = (bpp, kind, pattern) =>
    make([0x881a, 0x8814][base], RGBA, type, bpp, kind, { ...f, convert: wideToRgba(size, pattern, one), outBpp: size * 4 });
  add(RGBA, guest, make([0x881a, 0x8814][base], RGBA, type, size * 4, RGBA, f));
  add(RGB, guest, make([0x881b, 0x8815][base], RGB, type, size * 3, RGB, { ...f, wide: base ? FLOAT_RGB : HALF_RGB }));
  add(RED, guest, make([0x822d, 0x822e][base], RED, type, size, RED, f));
  add(RG, guest, make([0x822f, 0x8230][base], RG, type, size * 2, RG, f));
  add(ALPHA, guest, wide(size, ALPHA, [-1, -1, -1, 0]));
  add(LUM, guest, wide(size, LUM, [0, 0, 0, -2]));
  add(LA, guest, wide(size * 2, LA, [0, 0, 0, 1]));
}
const SRGB = new Map([
  [0x8c40, make(0x8c41, RGB, UB, 3, RGB, { wide: WIDE_SRGB })],
  [0x8c42, make(0x8c43, RGBA, UB, 4, RGBA)],
]);
const SRGB_BGRA = make(0x8c43, RGBA, UB, 4, RGBA, { convert: swapRedBlue });

// Sized names (EXT_texture_storage and ES 3) to the format and type that describe their guest layout.
const SIZED = new Map([
  [0x8058, [RGBA, UB]], [0x93a1, [BGRA, UB]], [0x8051, [RGB, UB]], [0x8d62, [RGB, 0x8363]], [0x8056, [RGBA, 0x8033]],
  [0x8057, [RGBA, 0x8034]], [0x803c, [ALPHA, UB]], [0x8040, [LUM, UB]], [0x8045, [LA, UB]], [0x8229, [RED, UB]],
  [0x822b, [RG, UB]], [0x881a, [RGBA, HALF]], [0x881b, [RGB, HALF]], [0x8814, [RGBA, FLOAT]], [0x8815, [RGB, FLOAT]],
  [0x822d, [RED, HALF]], [0x822e, [RED, FLOAT]], [0x822f, [RG, HALF]], [0x8230, [RG, FLOAT]], [0x881c, [ALPHA, HALF]],
  [0x881e, [LUM, HALF]], [0x881f, [LA, HALF]], [0x8816, [ALPHA, FLOAT]], [0x8818, [LUM, FLOAT]], [0x8819, [LA, FLOAT]],
  [0x81a5, [DEPTH, US]], [0x81a6, [DEPTH, UI]], [0x88f0, [DEPTH_STENCIL, 0x84fa]], [0x8c41, [0x8c40, UB]], [0x8c43, [0x8c42, UB]],
]);

/** Description for a texImage2D-style triple, or null if the guest combination is not supported. */
export function textureFormat(internal, format, type) {
  if (internal === 0x8c42 || internal === 0x8c43) {
    if (type === UB && format === BGRA) return SRGB_BGRA;
    if (type === UB && (format === RGBA || format === 0x8c42)) return SRGB.get(0x8c42);
    return null;
  }
  if ((internal === 0x8c40 || internal === 0x8c41) && type === UB) return SRGB.get(0x8c40);
  if (type === UB && SRGB.has(format)) return SRGB.get(format);
  return table.get(format * 0x10000 + type) ?? null;
}

/** Description for a sized internal format (texture storage). */
export function sizedFormat(internal) {
  const pair = SIZED.get(internal);
  return pair ? textureFormat(internal, pair[0], pair[1]) : null;
}

// Renderbuffer storage: guest name to { internal, color, depth, stencil, base }.
const rb = (internal, base, depth = false, stencil = false) => ({ internal, base, color: !depth && !stencil, depth, stencil });
const RENDERBUFFER = new Map([
  [0x8058, rb(0x8058, RGBA)], [0x93a1, rb(0x8058, RGBA)], [0x8051, rb(0x8051, RGB)], [0x8d62, rb(0x8d62, RGB)],
  [0x8056, rb(0x8056, RGBA)], [0x8057, rb(0x8057, RGBA)], [0x8229, rb(0x8229, RED)], [0x822b, rb(0x822b, RG)],
  [0x881a, rb(0x881a, RGBA)], [0x822d, rb(0x822d, RED)], [0x822f, rb(0x822f, RG)], [0x8c43, rb(0x8c43, RGBA)],
  [0x81a5, rb(0x81a5, DEPTH, true)], [0x81a6, rb(0x81a6, DEPTH, true)], [0x8cac, rb(0x8cac, DEPTH, true)],
  [0x8d48, rb(0x8d48, 0x1901, false, true)], [0x88f0, rb(0x88f0, DEPTH_STENCIL, true, true)],
]);
export const renderbufferFormat = (internal) => RENDERBUFFER.get(internal) ?? null;

/** Copies rows into a tight array, for strides WebGL2 cannot express. */
export function packRows(src, stride, rowBytes, h, out) {
  for (let y = 0; y < h; y++) out.set(src.subarray(y * stride, y * stride + rowBytes), y * rowBytes);
}

/**
 * Writes RGBA8 pixels back in a surface's own layout: `entry` is its texture format, `out` has rows `stride` apart.
 * Returns false for layouts that cannot be rendered to.
 */
export function packPixels(rgba, w, h, entry, format, type, out, stride) {
  if (entry.bpp === 4 && entry.type === UB) {
    if (format === BGRA && stride === w * 4) { swapRedBlue(rgba, stride, w, h, out); return true; }
    for (let y = 0; y < h; y++) {
      const row = rgba.subarray(y * w * 4, (y + 1) * w * 4), to = out.subarray(y * stride, y * stride + w * 4);
      if (format === BGRA) swapRedBlue(row, w * 4, w, 1, to); else to.set(row);
    }
    return true;
  }
  const put = PACK.get(format * 0x10000 + type);
  if (!put) return false;
  for (let y = 0, i = 0; y < h; y++) for (let x = 0, o = y * stride; x < w; x++, i += 4, o += entry.bpp) put(rgba, i, out, o);
  return true;
}
const number = new Float32Array(1), bitsOf = new Uint32Array(number.buffer);
/** Nearest half float, as its 16 bits. */
export function toHalf(v) {
  number[0] = v;
  const x = bitsOf[0], sign = x >>> 16 & 0x8000, exponent = (x >>> 23 & 255) - 112, mantissa = x & 0x7fffff;
  if (exponent >= 31) return sign | ((x >>> 23 & 255) === 255 && mantissa ? 0x7e00 : 0x7c00);
  if (exponent <= 0) return sign | Math.round(Math.abs(v) * 2 ** 24); // subnormal
  // Rounding up may carry into the exponent, which is right.
  const rest = mantissa & 0x1fff, half = exponent << 10 | mantissa >> 13;
  return sign | half + (rest > 0x1000 || (rest === 0x1000 && half & 1) ? 1 : 0);
}
/** `packPixels` for float layouts: `rgba` has four 32-bit floats per pixel. */
export function packFloats(rgba, w, h, entry, out, stride) {
  const half = entry.type === HALF, size = half ? 2 : 4, count = entry.bpp / size, view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  // Guest components in memory order, as components of `rgba`.
  const from = entry.base === ALPHA ? [3] : entry.base === LA ? [0, 3] : [0, 1, 2, 3];
  for (let y = 0, i = 0; y < h; y++) for (let x = 0, o = y * stride; x < w; x++, i += 4) for (let c = 0; c < count; c++, o += size) {
    if (half) view.setUint16(o, toHalf(rgba[i + from[c]]), true); else view.setFloat32(o, rgba[i + from[c]], true);
  }
}
const q = (v, max) => Math.round(v * max / 255);
const pack16 = (f) => (s, i, d, o) => { const v = f(s[i], s[i + 1], s[i + 2], s[i + 3]); d[o] = v; d[o + 1] = v >> 8; };
const PACK = new Map([
  [RGB * 0x10000 + 0x8363, pack16((r, g, b) => (q(r, 31) << 11) | (q(g, 63) << 5) | q(b, 31))],
  [RGBA * 0x10000 + 0x8034, pack16((r, g, b, a) => (q(r, 31) << 11) | (q(g, 31) << 6) | (q(b, 31) << 1) | (a >> 7))],
  [RGBA * 0x10000 + 0x8033, pack16((r, g, b, a) => (q(r, 15) << 12) | (q(g, 15) << 8) | (q(b, 15) << 4) | q(a, 15))],
  [BGRA * 0x10000 + 0x8033, pack16((r, g, b, a) => (q(b, 15) << 12) | (q(g, 15) << 8) | (q(r, 15) << 4) | q(a, 15))],
  [BGRA * 0x10000 + REV_4444, pack16((r, g, b, a) => (q(a, 15) << 12) | (q(r, 15) << 8) | (q(g, 15) << 4) | q(b, 15))],
  [BGRA * 0x10000 + REV_1555, pack16((r, g, b, a) => ((a >> 7) << 15) | (q(r, 31) << 10) | (q(g, 31) << 5) | q(b, 31))],
  [ALPHA * 0x10000 + UB, (s, i, d, o) => { d[o] = s[i + 3]; }],
  [LUM * 0x10000 + UB, (s, i, d, o) => { d[o] = s[i]; }],
  [LA * 0x10000 + UB, (s, i, d, o) => { d[o] = s[i]; d[o + 1] = s[i + 3]; }],
  [RED * 0x10000 + UB, (s, i, d, o) => { d[o] = s[i]; }],
  [RG * 0x10000 + UB, (s, i, d, o) => { d[o] = s[i]; d[o + 1] = s[i + 1]; }],
]);
