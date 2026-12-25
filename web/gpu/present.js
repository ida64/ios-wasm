// Shows the display pipe's layers on the canvas. Layers that a GL surface owns never leave the GPU.
import { Image } from './objects.js';
import { textureFormat } from './formats.js';

const fourcc = (s) => (s.charCodeAt(0) << 24 | s.charCodeAt(1) << 16 | s.charCodeAt(2) << 8 | s.charCodeAt(3)) >>> 0;
/** Layouts of scan-out memory: [internal, format, type, opaque, bytes per pixel]. */
const LAYOUT = new Map([
  ['BGRA', [0x1908, 0x80e1, 0x1401]], ['RGBA', [0x1908, 0x1908, 0x1401]], ['4444', [0x1908, 0x80e1, 0x8365]],
  ['L555', [0x1908, 0x80e1, 0x8366]], ['L565', [0x1907, 0x1907, 0x8363]],
].map(([k, v]) => [fourcc(k), v]));
const BIPLANAR = fourcc('420f'), YUYV = fourcc('yuvs');
const BLEND = 1, PREMULTIPLIED = 2, FLIP = 4, TILED = 16;

export class Presenter {
  constructor(r, host) {
    this.r = r; this.host = host;
    this.copies = []; // per plane of layers without a surface: { image, bytes }
    this.direct = 0; this.missed = 0;
    this.sequence = -1; this.shown = []; this.revisions = []; // what the last call showed
    this.fresh = false; // a layer read from guest memory differs from its texture
    this.colour = null; // the display's colour matrix and curves, or null when they change nothing
    this.picture = null; this.curves = null; // blended picture and curve table, only with `colour`
  }
  /** `words`: colour matrix (pre, coefficients, post), whether there is gamma, and its three tables. */
  setColour(words) {
    this.colour = words && { matrix: words.slice(0, 15) };
    if (!words) return;
    const r = this.r, table = new Uint8Array(1024 * 4);
    for (let channel = 0; channel < 3; channel++) for (let v = 0; v < 1024; v++) {
      const entry = words[16 + channel * 256 + (v >> 2)], start = entry >> 10 & 1023, end = entry & 1023, part = v & 3;
      table[v * 4 + channel] = (words[15] ? start * (4 - part) + end * part + 2 >> 2 : v) >> 2;
    }
    if (!this.curves) {
      const entry = textureFormat(0x1908, 0x1908, 0x1401);
      this.curves = new Image(r, 0x0de1); this.curves.allocate(r, entry, 1024, 1, 1);
      this.picture = new Image(r, 0x0de1); this.picture.allocate(r, entry, r.gl.drawingBufferWidth, r.gl.drawingBufferHeight, 1);
      this.target = r.gl.createFramebuffer();
      r.cache.bindDraw(this.target); r.gl.framebufferTexture2D(0x8ca9, 0x8ce0, 0x0de1, this.picture.gl, 0);
    }
    this.curves.upload(r, 0x0de1, 0, 0, 0, 1024, 1, this.curves.fmt, table, 4096, false);
    r.disturbed();
  }
  /**
   * Draws `frame` to the canvas. Everything is redrawn: the guest may have changed the pixels in place.
   * Returns whether the guest shows something, and it is not the picture of the last call.
   */
  show(frame) {
    const r = this.r, gl = r.gl, c = r.cache, W = gl.drawingBufferWidth, H = gl.drawingBufferHeight;
    const layers = [];
    let changed = frame.sequence !== this.sequence;
    if (changed) this.setColour(this.host.displayColour());
    this.sequence = frame.sequence;
    for (let k = 0; k < frame.count; k++) {
      const w = frame.words.subarray(k * 16, k * 16 + 16), id = this.host.surfaceFind(w[0]), s = id ? r.surfaces.get(id) : null;
      if (s && !(w[11] & TILED)) {
        s.refresh(r, false); layers.push({ w, image: s.image, chroma: null }); this.direct++;
        if (this.shown[k] !== s || this.revisions[k] !== s.revision) { changed = true; this.shown[k] = s; this.revisions[k] = s.revision; }
      }
      else {
        this.fresh = false;
        const copy = this.load(k, w);
        if (copy) layers.push({ w, ...copy });
        changed ||= this.fresh; this.shown[k] = null; this.missed++;
      }
    }
    r.passes.begin(this.colour ? this.target : null, W, H);
    const s = c.s, b = frame.background;
    s.clearR = (b >>> 16 & 255) / 255; s.clearG = (b >>> 8 & 255) / 255; s.clearB = (b & 255) / 255; s.clearA = 1;
    gl.clearColor(s.clearR, s.clearG, s.clearB, 1);
    gl.clear(0x4000);
    const p = r.passes.layerProgram;
    c.useProgram(p.gl);
    for (const { w, image, chroma } of layers) {
      const flags = w[11], [sx, sy, sw, sh] = [w[3], w[4], w[5], w[6]], [dx, dy, dw, dh] = [w[7] | 0, w[8] | 0, w[9], w[10]];
      if (!image.width || !sw || !sh || !dw || !dh) continue;
      const scaled = sw !== dw || sh !== dh, opaque = !(flags & BLEND) || image.fmt.base === 0x1907;
      c.bindTexture(c.scratchUnit, 0x0de1, image.gl); c.bindSampler(c.scratchUnit, scaled ? r.passes.linear : r.passes.nearest);
      c.bindTexture(c.uploadUnit, 0x0de1, chroma ? chroma.gl : image.gl); c.bindSampler(c.uploadUnit, r.passes.linear);
      c.enable('blend', 0x0be2, !!(flags & BLEND) || w[12] < 255);
      this.blend();
      let y0 = sy / image.height, y1 = (sy + sh) / image.height;
      if (flags & FLIP) [y0, y1] = [y1, y0];
      gl.uniform4f(p.u_src, sx / image.width, y0, (sx + sw) / image.width, y1);
      gl.uniform4f(p.u_dst, 2 * dx / W - 1, 1 - 2 * dy / H, 2 * (dx + dw) / W - 1, 1 - 2 * (dy + dh) / H);
      gl.uniform4f(p.u_mode, w[12] / 255, opaque ? 1 : 0, !opaque && !(flags & PREMULTIPLIED) ? 1 : 0, chroma ? 1 : 0);
      gl.drawArrays(5, 0, 4);
    }
    if (this.colour) this.applyColour(W, H);
    c.bindSampler(c.uploadUnit, null);
    r.disturbed();
    return changed && layers.length > 0;
  }
  applyColour(W, H) {
    const r = this.r, gl = r.gl, c = r.cache, p = r.passes.colourProgram, m = this.colour.matrix;
    r.passes.begin(null, W, H);
    gl.uniform3iv(p.u_pre, m, 0, 3); gl.uniform3iv(p.u_coef, m, 3, 9); gl.uniform3iv(p.u_post, m, 12, 3);
    c.bindTexture(c.scratchUnit, 0x0de1, this.picture.gl); c.bindSampler(c.scratchUnit, r.passes.nearest);
    c.bindTexture(c.uploadUnit, 0x0de1, this.curves.gl); c.bindSampler(c.uploadUnit, r.passes.nearest);
    gl.drawArrays(5, 0, 4);
  }
  blend() {
    const s = this.r.cache.s, gl = this.r.gl;
    if (s.blendSrcRgb !== 1 || s.blendDstRgb !== 0x0303 || s.blendSrcA !== 1 || s.blendDstA !== 0x0303) {
      s.blendSrcRgb = s.blendSrcA = 1; s.blendDstRgb = s.blendDstA = 0x0303; gl.blendFuncSeparate(1, 0x0303, 1, 0x0303);
    }
    if (s.blendEqRgb !== 0x8006 || s.blendEqA !== 0x8006) { s.blendEqRgb = s.blendEqA = 0x8006; gl.blendEquationSeparate(0x8006, 0x8006); }
  }
  /** Uploads a layer from guest memory. */
  load(k, w) {
    const r = this.r, code = w[1], stride = w[2], width = w[3] + w[5], height = w[4] + w[6];
    if (w[11] & TILED) { r.report('a tiled display layer cannot be shown'); return null; }
    if (!width || !height || width > 4096 || height > 4096 || !stride || stride > 1 << 16) return null;
    if (code === BIPLANAR) {
      const luma = this.plane(k, 0, width, height, stride, textureFormat(0x1903, 0x1903, 0x1401));
      const chroma = luma && this.plane(k, 1, (width + 1) >> 1, (height + 1) >> 1, w[14], textureFormat(0x8227, 0x8227, 0x1401));
      return chroma ? { image: luma, chroma } : null;
    }
    const layout = LAYOUT.get(code);
    if (!layout) { r.report(`display format ${code === YUYV ? 'yuvs' : code.toString(16)} cannot be shown`); return null; }
    const image = this.plane(k, 0, width, height, stride, textureFormat(...layout));
    return image && { image, chroma: null };
  }
  plane(k, n, width, height, stride, entry) {
    const r = this.r, slot = k * 2 + n, row = width * entry.bpp;
    if (stride < row) return null;
    const data = this.host.layerRead(k, n, 0, stride * (height - 1) + row);
    if (!data) return null;
    let copy = this.copies[slot];
    if (!copy || copy.image.width !== width || copy.image.height !== height || copy.image.fmt !== entry || copy.bytes.length !== data.length) {
      copy?.image.release(r);
      copy = this.copies[slot] = { image: new Image(r, 0x0de1), bytes: new Uint8Array(data.length) };
      copy.image.allocate(r, entry, width, height, 1);
    } else if (equal(data, copy.bytes)) return copy.image;
    copy.bytes.set(data); this.fresh = true;
    return copy.image.upload(r, 0x0de1, 0, 0, 0, width, height, entry, copy.bytes, stride, false) ? copy.image : null;
  }
}
function equal(a, b) {
  const n = a.length >> 2, x = new Uint32Array(a.buffer, a.byteOffset, n), y = new Uint32Array(b.buffer, b.byteOffset, n);
  for (let i = 0; i < n; i++) if (x[i] !== y[i]) return false;
  for (let i = n * 4; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}
