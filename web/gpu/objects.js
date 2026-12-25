// Guest-visible GL objects and their WebGL2 storage. Objects are reference counted: one reference for the
// name and one per binding or attachment, because GL keeps deleted objects alive while they are in use.
import { packRows, scratchBytes, textureFormat } from './formats.js';

const TEX_2D = 0x0de1, CUBE = 0x8513, CUBE_FACE = 0x8515;

export class Counted {
  refs = 1;
  retain() { this.refs++; return this; }
  release(r) { if (--this.refs === 0) this.destroy(r); }
}

/** Texture memory. A guest texture, a renderbuffer and an IOSurface plane may all share one image. */
export class Image extends Counted {
  constructor(r, target) {
    super();
    this.gl = r.gl.createTexture();
    this.target = target;
    this.fmt = null;
    this.width = this.height = 0;
    this.levels = []; // [level] = { w, h }, per face 0 of cube maps
    this.maxLevel = 1000;
    this.immutable = false;
    this.surface = null;
  }
  destroy(r) { r.cache.deleteTexture(this.gl); r.imageBytes -= this.bytes(); }
  bytes() {
    let n = 0;
    if (this.fmt) for (const l of this.levels) if (l) n += l.w * l.h * this.fmt.outBpp;
    return this.target === CUBE ? n * 6 : n;
  }
  bind(r) { r.cache.bindTexture(r.cache.uploadUnit, this.target, this.gl); r.cache.active(r.cache.uploadUnit); }
  setLevel(r, level, w, h) {
    r.imageBytes -= this.bytes();
    this.levels[level] = { w, h };
    if (level === 0) { this.width = w; this.height = h; }
    r.imageBytes += this.bytes();
  }
  allocate(r, fmt, w, h, levels) {
    this.fmt = fmt; this.immutable = true;
    this.bind(r);
    if (fmt.internal !== fmt.format) r.gl.texStorage2D(this.target, levels, fmt.internal, w, h);
    for (let l = 0; l < levels; l++) {
      const lw = Math.max(1, w >> l), lh = Math.max(1, h >> l);
      this.setLevel(r, l, lw, lh);
      if (fmt.internal !== fmt.format) continue;
      for (let f = 0; f < (this.target === CUBE ? 6 : 1); f++)
        r.gl.texImage2D(this.target === CUBE ? CUBE_FACE + f : TEX_2D, l, fmt.internal, lw, lh, 0, fmt.format, fmt.type, null);
    }
    this.setMaxLevel(r, levels - 1);
  }
  setMaxLevel(r, level) {
    if (this.maxLevel === level) return;
    this.maxLevel = level; this.bind(r); r.gl.texParameteri(this.target, 0x813d, level);
  }
  /** Uploads rows that are `stride` bytes apart. `whole` redefines the level. */
  upload(r, face, level, x, y, w, h, entry, data, stride, whole) {
    const gl = r.gl, wide = entry.wide && this.fmt === entry.wide ? entry.wide : entry;
    this.bind(r);
    if (data && w && h) {
      const row = w * entry.bpp;
      if (stride * (h - 1) + row > data.byteLength) return false;
      r.stats.uploads++; r.stats.uploadBytes += row * h;
      if (wide.convert) {
        const out = scratchBytes(w * h * wide.outBpp);
        wide.convert(data, stride, w, h, out);
        data = typed(out, wide.type);
        r.cache.unpack(0, 1);
      } else if (stride % entry.bpp === 0) {
        data = typed(data, wide.type);
        r.cache.unpack(stride === row ? 0 : stride / entry.bpp, 1);
      } else {
        const out = scratchBytes(row * h);
        packRows(data, stride, row, h, out);
        data = typed(out, wide.type);
        r.cache.unpack(0, 1);
      }
    }
    if (whole) gl.texImage2D(face, level, wide.internal, w, h, 0, wide.format, wide.type, data);
    else if (data && w && h) gl.texSubImage2D(face, level, x, y, w, h, wide.format, wide.type, data);
    return true;
  }
  /** Moves the contents to a format WebGL2 can render to. */
  widen(r) {
    const wide = this.fmt?.wide;
    if (!wide || this.target !== TEX_2D) return;
    const old = this.gl;
    this.gl = r.gl.createTexture();
    this.bind(r);
    const levels = this.levels.length;
    for (let l = 0; l < levels; l++) {
      const s = this.levels[l];
      if (s) r.gl.texImage2D(TEX_2D, l, wide.internal, s.w, s.h, 0, wide.format, wide.type, null);
    }
    if (this.maxLevel !== 1000) r.gl.texParameteri(TEX_2D, 0x813d, this.maxLevel);
    for (let l = 0; l < levels; l++) {
      const s = this.levels[l];
      if (s) r.passes.copy(old, l, this.gl, l, s.w, s.h);
    }
    r.cache.deleteTexture(old);
    r.imageBytes -= this.bytes();
    this.fmt = wide;
    r.imageBytes += this.bytes();
  }
}

/** The typed array class WebGL2 demands for a component type; copies only when misaligned. */
export function typed(bytes, type) {
  const size = type === 0x1401 ? 1 : type === 0x1405 || type === 0x1406 || type === 0x84fa ? 4 : 2;
  if (size === 1) return bytes;
  if (bytes.byteOffset % size) bytes = new Uint8Array(bytes);
  const n = Math.floor(bytes.byteLength / size);
  if (size === 2) return new Uint16Array(bytes.buffer, bytes.byteOffset, n);
  return type === 0x1406 ? new Float32Array(bytes.buffer, bytes.byteOffset, n) : new Uint32Array(bytes.buffer, bytes.byteOffset, n);
}

export class Texture extends Counted {
  constructor(target) {
    super();
    this.target = target;
    this.image = null;
    this.min = 0x2702; this.mag = 0x2601; this.wrapS = this.wrapT = 0x2901;
    this.anisotropy = 1; this.compareMode = 0; this.compareFunc = 0x0203; this.maxLevel = 1000;
    this.autoMipmap = false;
    this.sampler = null; // resolved from the parameters on first use
    this.crop = [0, 0, 0, 0];
    this.surface = null; this.inverted = false; // an IOSurface plane that provides the image
  }
  destroy(r) { this.image?.release(r); this.surface?.release(r); this.image = this.surface = null; }
  /** Whether GL would sample it; incomplete textures switch their ES 1.1 unit off. */
  get complete() {
    const image = this.image;
    return !!image?.width && (this.min < 0x2700 || image.maxLevel === 0 || image.levels.length > 1 || (image.width === 1 && image.height === 1));
  }
  setHold(r, surface) { surface?.retain(); this.surface?.release(r); this.surface = surface; }
  setImage(r, image) {
    if (image === this.image) return;
    this.image?.release(r);
    this.image = image; this.sampler = null;
  }
  /** Image this texture may redefine freely. */
  own(r) {
    if (!this.image || this.image.immutable || this.image.surface || this.image.refs > 1) {
      this.setImage(r, new Image(r, this.target));
      this.setHold(r, null); this.inverted = false;
      if (this.maxLevel !== 1000) this.image.setMaxLevel(r, this.maxLevel);
    }
    return this.image;
  }
  texImage(r, face, level, internal, w, h, format, type, data, stride) {
    const entry = textureFormat(internal, format, type);
    if (!entry) return 0x0500;
    if (w > r.maxTexture || h > r.maxTexture || level > 14) return 0x0501;
    const image = this.own(r), old = image.levels[level];
    const same = old && old.w === w && old.h === h && (image.fmt === entry || (entry.wide && image.fmt === entry.wide));
    if (level === 0 && image.fmt !== entry && !same) { image.fmt = entry; this.sampler = null; }
    if (!same) image.setLevel(r, level, w, h);
    // Redefining a level with the same size is an update, which keeps the allocation. `levels` does not say which
    // faces of a cube map exist, so those are always defined.
    if (!image.upload(r, face, level, 0, 0, w, h, entry, data, stride, !same || this.target === CUBE)) return 0x0502;
    if (level === 0 && this.autoMipmap) this.generate(r);
    return 0;
  }
  texSubImage(r, face, level, x, y, w, h, format, type, data, stride) {
    const image = this.image, l = image?.levels[level];
    const entry = textureFormat(image?.fmt?.internal === 0x8c43 ? 0x8c43 : 0, format, type);
    if (!entry) return 0x0500;
    if (!l || !data || x < 0 || y < 0 || w < 0 || h < 0 || x + w > l.w || y + h > l.h) return 0x0501;
    if (!image.upload(r, face, level, x, y, w, h, entry, data, stride, false)) return 0x0502;
    if (level === 0 && this.autoMipmap) this.generate(r);
    return 0;
  }
  generate(r) {
    const image = this.image;
    if (!image?.width) return 0x0502;
    if (image.fmt.wide && image.fmt.base !== 0x1906) image.widen(r);
    image.bind(r);
    r.gl.generateMipmap(this.target);
    for (let l = 1, w = image.width, h = image.height; w > 1 || h > 1; l++) {
      w = Math.max(1, w >> 1); h = Math.max(1, h >> 1);
      image.setLevel(r, l, w, h);
    }
    return 0;
  }
}

/** Renderbuffer storage: a texture when it can be sampled or presented, otherwise a WebGL renderbuffer. */
export class Renderbuffer extends Counted {
  constructor() {
    super();
    this.native = null; this.image = null;
    this.fmt = null; this.internal = 0x8056;
    this.width = this.height = this.samples = 0;
    this.surface = null;
  }
  destroy(r) { this.clear(r); }
  clear(r) {
    if (this.native) r.gl.deleteRenderbuffer(this.native);
    this.image?.release(r); this.surface?.release(r);
    this.native = this.image = this.surface = null;
    this.width = this.height = this.samples = 0;
  }
  /** Storage on an IOSurface plane; `invert` puts GL's bottom row at the end of its memory. */
  useSurface(r, surface, internal, invert) {
    surface.retain(); this.clear(r);
    this.surface = surface; this.image = (invert ? surface.inverted(r) : surface.image).retain();
    this.fmt = surface.image.fmt; this.internal = internal; this.width = surface.width; this.height = surface.height;
  }
  storage(r, fmt, internal, w, h, samples) {
    this.clear(r);
    this.native = r.gl.createRenderbuffer();
    r.gl.bindRenderbuffer(0x8d41, this.native);
    r.gl.renderbufferStorageMultisample(0x8d41, Math.min(samples, r.maxSamples), fmt.internal, w, h);
    this.fmt = fmt; this.internal = internal; this.width = w; this.height = h; this.samples = samples;
  }
}

export class Buffer extends Counted {
  constructor() {
    super();
    this.data = new Uint8Array(0); // authoritative copy: index conversion, maps and repacking read it
    this.usage = 0x88e4;
    this.serial = 0;
    // WebGL2 forbids using one buffer for both vertices and indices, so each role has its own storage.
    this.vertex = { gl: null, size: -1, lo: 0, hi: 0 };
    this.index = { gl: null, size: -1, lo: 0, hi: 0 };
    this.restartSerial = -1; this.restart = false;
  }
  destroy(r) {
    if (this.vertex.gl) r.cache.deleteBuffer(this.vertex.gl);
    if (this.index.gl) r.cache.deleteBuffer(this.index.gl);
    this.vertex.gl = this.index.gl = null;
  }
  touch(lo, hi) {
    this.serial++;
    this.mark(this.vertex, lo, hi); this.mark(this.index, lo, hi);
  }
  mark(role, lo, hi) {
    if (role.lo === role.hi) { role.lo = lo; role.hi = hi; } else { role.lo = Math.min(role.lo, lo); role.hi = Math.max(role.hi, hi); }
  }
  set(size, bytes, usage) {
    if (this.data.length !== size) this.data = new Uint8Array(size);
    else if (!bytes) this.data.fill(0);
    if (bytes) this.data.set(bytes.length > size ? bytes.subarray(0, size) : bytes);
    this.usage = usage === 0x88e0 || usage === 0x88e8 || usage === 0x88e4 ? usage : 0x88e8;
    this.touch(0, size);
    this.vertex.size = this.index.size = -1;
  }
  sub(offset, bytes) {
    if (offset < 0 || offset + bytes.length > this.data.length) return false;
    this.data.set(bytes, offset);
    if (bytes.length) this.touch(offset, offset + bytes.length);
    return true;
  }
  /** Uploads pending changes for one role and returns its WebGL buffer. */
  sync(r, target) {
    const role = target === 0x8892 ? this.vertex : this.index, gl = r.gl;
    if (role.gl && role.lo === role.hi && role.size === this.data.length) return role.gl;
    if (!role.gl) role.gl = gl.createBuffer();
    if (target === 0x8892) r.cache.bindArray(role.gl); else r.cache.bindElement(role.gl);
    if (role.size !== this.data.length || (role.lo === 0 && role.hi === this.data.length)) {
      gl.bufferData(target, this.data, this.usage); role.size = this.data.length;
    } else gl.bufferSubData(target, role.lo, this.data, role.lo, role.hi - role.lo);
    r.stats.uploadBytes += role.hi - role.lo;
    role.lo = role.hi = 0;
    return role.gl;
  }
  /** Whether 0xffff occurs as a 16-bit index: WebGL2 always treats it as primitive restart. */
  hasRestart() {
    if (this.restartSerial !== this.serial) {
      this.restartSerial = this.serial;
      this.restart = new Uint16Array(this.data.buffer, 0, this.data.length >> 1).includes(0xffff);
    }
    return this.restart;
  }
}

export const ATTRIBS = 16;
export class VertexArray extends Counted {
  constructor(r) {
    super();
    this.gl = r.gl.createVertexArray();
    this.attribs = Array.from({ length: ATTRIBS }, () => ({
      enabled: false, size: 4, type: 0x1406, norm: false, stride: 0, offset: 0, divisor: 0, buffer: null,
    }));
    this.element = null;
    // What the WebGL vertex array currently holds.
    this.enabled = 0;
    this.applied = Array.from({ length: ATTRIBS }, () => ({ gl: null, size: 0, type: 0, norm: false, stride: 0, offset: 0, divisor: 0 }));
  }
  destroy(r) {
    for (const a of this.attribs) { a.buffer?.release(r); a.buffer = null; }
    this.element?.release(r); this.element = null;
    r.cache.deleteVao(this.gl);
  }
  setAttribBuffer(r, i, buffer) {
    const a = this.attribs[i];
    if (a.buffer === buffer) return;
    buffer?.retain(); a.buffer?.release(r); a.buffer = buffer;
  }
  setElement(r, buffer) {
    if (this.element === buffer) return;
    buffer?.retain(); this.element?.release(r); this.element = buffer;
  }
}

const NONE = Object.freeze({ object: null, renderbuffer: false, face: 0, level: 0 });
export class Framebuffer extends Counted {
  constructor(r) {
    super();
    this.gl = r.gl.createFramebuffer();
    this.color = NONE; this.depth = NONE; this.stencil = NONE;
    this.applied = { color: null, colorLevel: 0, colorFace: 0, depth: null, stencil: null };
    this.packed = null; // private storage when depth and stencil come from different objects
    this.packedW = this.packedH = 0;
    this.parameters = null;
  }
  destroy(r) {
    for (const a of [this.color, this.depth, this.stencil]) a.object?.release(r);
    this.color = this.depth = this.stencil = NONE;
    if (this.packed) r.gl.deleteRenderbuffer(this.packed);
    r.cache.deleteFramebuffer(this.gl);
  }
  attach(r, point, object, renderbuffer, face, level) {
    object?.retain();
    const next = object ? { object, renderbuffer, face, level } : NONE;
    const set = (name) => { this[name].object?.release(r); this[name] = next; };
    if (point === 0x821a) { object?.retain(); set('depth'); set('stencil'); }
    else set(point === 0x8d00 ? 'depth' : point === 0x8d20 ? 'stencil' : 'color');
  }
  detach(r, object) {
    for (const [name, point] of [['color', 0x8ce0], ['depth', 0x8d00], ['stencil', 0x8d20]])
      if (this[name].object === object) this.attach(r, point, null);
  }
  static size(a) {
    if (!a.object) return null;
    if (a.renderbuffer) return a.object.width ? { w: a.object.width, h: a.object.height } : null;
    return a.object.image?.levels[a.level] ?? null;
  }
  get width() { return (Framebuffer.size(this.color) ?? Framebuffer.size(this.depth) ?? Framebuffer.size(this.stencil))?.w ?? 0; }
  get height() { return (Framebuffer.size(this.color) ?? Framebuffer.size(this.depth) ?? Framebuffer.size(this.stencil))?.h ?? 0; }
  get samples() { return this.color.renderbuffer ? this.color.object.samples : 0; }
  /** Image behind the colour attachment, or null for a multisample or missing one. */
  get colorImage() { return this.color.object?.image ?? null; }
  /** Colour channels that exist in the guest's format: bits R, G, B, A. */
  get mask() {
    const image = this.colorImage;
    if (!image || image.fmt.outBpp === image.fmt.bpp) return 15;
    return image.fmt.base === 0x1906 ? 8 : image.fmt.base === 0x1907 ? 7 : 15;
  }
  status() {
    let size = null;
    for (const a of [this.color, this.depth, this.stencil]) {
      if (!a.object) continue;
      const s = Framebuffer.size(a);
      if (!s || !s.w || !s.h) return 0x8cd6;
      if (size && (size.w !== s.w || size.h !== s.h)) return 0x8cd9;
      size = s;
      const fmt = a.renderbuffer ? a.object.fmt : a.object.image.fmt;
      if (a === this.color ? fmt.depth || fmt.stencil : a === this.depth ? !fmt.depth : !fmt.stencil) return 0x8cd6;
      if (a === this.color && !a.renderbuffer && (fmt.format === 0x1909 || fmt.format === 0x190a)) return 0x8cd6;
    }
    return size ? 0x8cd5 : 0x8cd7;
  }
  /** Binds for drawing or reading and brings the WebGL attachments up to date. */
  bind(r, read) {
    const gl = r.gl, target = read ? 0x8ca8 : 0x8ca9, done = this.applied;
    if (read) r.cache.bindRead(this.gl); else r.cache.bindDraw(this.gl);
    const c = this.color, image = this.colorImage;
    if (image?.fmt?.wide) image.widen(r);
    if (read ? r.cache.readFb !== this.gl : r.cache.drawFb !== this.gl) {
      if (read) r.cache.bindRead(this.gl); else r.cache.bindDraw(this.gl);
    }
    const color = c.object ? image?.gl ?? c.object.native ?? null : null;
    const face = c.face || TEX_2D;
    if (done.color !== color || done.colorLevel !== c.level || done.colorFace !== face) {
      if (c.renderbuffer && !image) gl.framebufferRenderbuffer(target, 0x8ce0, 0x8d41, color);
      else gl.framebufferTexture2D(target, 0x8ce0, face, color, c.level);
      done.color = color; done.colorLevel = c.level; done.colorFace = face;
    }
    const native = (a) => a.object ? a.object.image?.gl ?? a.object.native ?? null : null;
    const depth = native(this.depth), stencil = native(this.stencil);
    const current = done.depth === depth && done.stencil === stencil && !(depth && stencil && depth !== stencil && (this.packedW !== this.width || this.packedH !== this.height));
    if (current) return;
    done.depth = depth; done.stencil = stencil;
    gl.framebufferRenderbuffer(target, 0x821a, 0x8d41, null);
    if (depth && stencil && depth !== stencil) {
      this.packed ??= gl.createRenderbuffer();
      this.packedW = this.width; this.packedH = this.height;
      gl.bindRenderbuffer(0x8d41, this.packed);
      gl.renderbufferStorageMultisample(0x8d41, Math.min(this.samples, r.maxSamples), 0x88f0, this.width, this.height);
      gl.framebufferRenderbuffer(target, 0x821a, 0x8d41, this.packed);
      return;
    }
    const a = depth ? this.depth : this.stencil, point = depth && stencil ? 0x821a : depth ? 0x8d00 : 0x8d20, obj = depth ?? stencil;
    if (!obj) return;
    if (a.renderbuffer && !a.object.image) gl.framebufferRenderbuffer(target, point, 0x8d41, obj);
    else gl.framebufferTexture2D(target, point, a.face || TEX_2D, obj, a.level);
  }
}

/** An occlusion query. Other contexts may draw while it is active, so it is a sum of WebGL queries. */
export class Query extends Counted {
  constructor(context) { super(); this.context = context; this.target = 0; this.parts = []; this.value = 0; this.active = false; }
  destroy(r) { if (r.runningQuery === this) this.pause(r); for (const p of this.parts) r.gl.deleteQuery(p); this.parts = []; }
  begin(r, target) {
    for (const p of this.parts) r.gl.deleteQuery(p);
    this.parts = []; this.value = 0; this.target = target; this.active = true;
    if (r.last === this.context) this.resume(r); // otherwise the next draw starts it
  }
  resume(r) {
    const q = r.gl.createQuery();
    this.parts.push(q); r.gl.beginQuery(this.target, q); r.runningQuery = this;
  }
  pause(r) { r.gl.endQuery(this.target); r.runningQuery = null; }
  end(r) { if (r.runningQuery === this) this.pause(r); this.active = false; }
  /** Collects finished parts. WebGL only reports results after the worker has returned to its event loop. */
  poll(r) {
    if (this.active) return false;
    while (this.parts.length) {
      const q = this.parts[0];
      if (!r.gl.getQueryParameter(q, 0x8867)) return false;
      if (r.gl.getQueryParameter(q, 0x8866)) this.value = 1;
      r.gl.deleteQuery(q); this.parts.shift();
    }
    return true;
  }
}
