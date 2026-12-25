// IOSurface planes as textures shared by every context.
import { Counted, Image } from './objects.js';
import { packFloats, packPixels, textureFormat } from './formats.js';

const code = (s) => (s.charCodeAt(0) << 24 | s.charCodeAt(1) << 16 | s.charCodeAt(2) << 8 | s.charCodeAt(3)) >>> 0;
// FourCC to the [internal, format, type] the guest's EAGL uses for it.
const FOURCC = new Map([
  ['BGRA', [0x1908, 0x80e1, 0x1401]], ['S3bb', [0x1908, 0x80e1, 0x1401]], ['RGBA', [0x1908, 0x1908, 0x1401]],
  ['L565', [0x1907, 0x1907, 0x8363]], ['L555', [0x1908, 0x80e1, 0x8366]], ['S555', [0x1908, 0x80e1, 0x8366]],
  ['5551', [0x1908, 0x1908, 0x8034]], ['s551', [0x1908, 0x1908, 0x8034]], ['4444', [0x1908, 0x80e1, 0x8033]],
  ['1555', [0x1908, 0x80e1, 0x8366]], ['A008', [0x1906, 0x1906, 0x1401]], ['L008', [0x1909, 0x1909, 0x1401]],
  ['LA08', [0x190a, 0x190a, 0x1401]], ['LA88', [0x190a, 0x190a, 0x1401]], ['2C08', [0x8227, 0x8227, 0x1401]],
  ['RGhA', [0x1908, 0x1908, 0x140b]], ['RGfA', [0x1908, 0x1908, 0x1406]],
].map(([k, v]) => [code(k), v]));

/** Which copy is out of date when a surface has a separate upside-down render target. */
const CURRENT = 0, IMAGE_STALE = 1, FLIP_STALE = 2;

export class Surface extends Counted {
  constructor(id, width, height, stride, fourcc, bytes) {
    super();
    this.id = id; this.width = width; this.height = height; this.stride = stride; this.bytes = bytes;
    this.fourcc = fourcc; this.known = FOURCC.has(fourcc); this.unwritable = false;
    this.layout = FOURCC.get(fourcc) ?? (bytes === 1 ? [0x1909, 0x1909, 0x1401] : bytes === 2 ? [0x190a, 0x190a, 0x1401] : [0x1908, 0x80e1, 0x1401]);
    this.image = null; // rows in memory order
    this.flip = null; // render target of inverted attachments: GL rows, bottom first
    this.stale = CURRENT;
    this.revision = 0; // counts changes of the picture
    this.rendered = 0; // version of the rendering that guest memory does not have yet
  }
  destroy(r) {
    this.image?.release(r); this.flip?.release(r);
    this.image = this.flip = null;
  }
  /** Packed video registers one element for two pixels; as a texture it has twice the width. */
  adopt(width, entry) {
    if (!entry || entry.bpp === this.bytes || width * entry.bpp !== this.width * this.bytes) return;
    this.width = width; this.bytes = entry.bpp; this.known = false;
  }
  /** Chooses the pixel layout; a different one than before reloads the plane. */
  use(r, internal, format, type) {
    // Stock EAGL passes 5551 for 'L555' memory; for 16-bit colour the FourCC knows better.
    if (this.known && this.bytes === 2 && this.layout[0] === internal) return this.useDefault(r);
    const entry = textureFormat(internal, format, type);
    if (!entry || entry.bpp !== this.bytes) return false;
    if (this.image && this.image.fmt !== entry && this.image.fmt !== entry.wide) {
      if (this.rendered) r.writeBack(this);
      this.destroy(r); this.stale = CURRENT;
    }
    if (!this.image) { this.layout = [internal, format, type]; this.create(r, entry); }
    return true;
  }
  /** The layout its pixel format implies, for renderbuffers and the display. */
  useDefault(r) { if (!this.image) this.create(r); return true; }
  create(r, entry = textureFormat(...this.layout)) {
    this.image = new Image(r, 0x0de1);
    this.image.surface = this;
    this.image.allocate(r, entry, this.width, this.height, 1);
    this.upload(r, 0, this.height);
  }
  /** Image to attach for inverted rendering. */
  inverted(r) {
    if (!this.flip) {
      if (!this.image) this.create(r);
      if (this.image.fmt.wide) this.image.widen(r);
      this.flip = new Image(r, 0x0de1);
      this.flip.surface = this;
      this.flip.allocate(r, this.image.fmt, this.width, this.height, 1);
      this.stale = FLIP_STALE;
    }
    return this.flip;
  }
  upload(r, first, count) {
    first = Math.min(first, this.height); count = Math.min(count, this.height - first);
    if (!count) return;
    this.revision++;
    const data = r.hooks.surfaceRead(this.id, first, count, this.stride);
    if (!data) return r.report(`${this.description}: the memory of a surface belongs to another one now, so it was not uploaded`);
    const entry = textureFormat(...this.layout);
    if (this.stale === IMAGE_STALE) this.resolve(r);
    if (!this.image.upload(r, 0x0de1, 0, 0, first, this.width, count, entry, data, this.stride, false)) r.report(`surface ${this.id}: short data`);
    if (this.flip) this.stale = FLIP_STALE;
  }
  /** Brings the needed copy up to date with guest memory and with the other copy. */
  refresh(r, flipped) {
    if (!this.image) this.create(r);
    const rows = r.hooks.surfaceDirty(this.id);
    if (rows) this.upload(r, rows[0], rows[1]);
    if (flipped ? this.stale === FLIP_STALE : this.stale === IMAGE_STALE) this.resolve(r);
  }
  resolve(r) {
    if (this.stale === IMAGE_STALE) r.passes.flip(this.flip.gl, this.image.gl, this.width, this.height);
    else if (this.stale === FLIP_STALE) r.passes.flip(this.image.gl, this.flip.gl, this.width, this.height);
    this.stale = CURRENT;
  }
  drawn(r, image) {
    this.revision++;
    this.stale = image === this.flip ? IMAGE_STALE : this.flip ? FLIP_STALE : CURRENT;
    this.rendered ||= r.hooks.surfaceRendered(this.id) || 1;
  }
  /** For diagnosis: 640x1136 BGRA as 1908/80e1/1401. */
  get description() {
    const name = [24, 16, 8, 0].map((n) => this.fourcc >>> n & 255).map((b) => (b > 32 && b < 127 ? String.fromCharCode(b) : `\\${b}`)).join('');
    return `${this.width}x${this.height} ${name}, ${this.bytes} bytes per pixel, as ${this.layout.map((n) => n.toString(16)).join('/')}`;
  }
  /** Current pixels in the plane's own layout, or null if the layout cannot be produced. */
  pixels(r) {
    if (this.stale === IMAGE_STALE) this.resolve(r);
    if (this.image.fmt.wide) this.image.widen(r);
    const { width: w, height: h, stride } = this, [, format, type] = this.layout, entry = textureFormat(...this.layout), out = r.staging2(stride * h);
    if (entry.float) {
      const bytes = r.staging(w * h * 16), rgba = new Float32Array(bytes.buffer, bytes.byteOffset, w * h * 4);
      r.passes.read(this.image.gl, 0, 0, 0, w, h, rgba);
      packFloats(rgba, w, h, entry, out, stride);
      return out;
    }
    const rgba = r.staging(w * h * 4);
    r.passes.read(this.image.gl, 0, 0, 0, w, h, rgba);
    return packPixels(rgba, w, h, entry, format, type === 0x8367 ? 0x1401 : type, out, stride) ? out : null;
  }
}
