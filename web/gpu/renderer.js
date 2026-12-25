// Executes several guest GL ES contexts on one WebGL2 context. commands.js decodes operations into calls here.
import { StateCache, RenderState, DIRTY_ALL, DIRTY_DEPTH, DIRTY_MASK, DIRTY_STENCIL, DIRTY_VIEW } from './state.js';
import { ATTRIBS, Texture, VertexArray } from './objects.js';
import { PipelineCache } from './programs.js';
import { FixedFunction, FixedPrograms, SLOT_COLOR, SLOT_NORMAL, SLOT_POINT, SLOT_TEXTURE, MAX_TEXTURES } from './fixed.js';
import { Passes } from './passes.js';
import { IndexBuffer, Stream } from './stream.js';
import { swapRedBlue } from './formats.js';

const TEX_2D = 0x0de1, CUBE = 0x8513;
const COMPONENT_BYTES = new Map([[0x1400, 1], [0x1401, 1], [0x1402, 2], [0x1403, 2], [0x1404, 4], [0x1405, 4], [0x1406, 4], [0x140b, 2], [0x8d61, 2], [0x140c, 4]]);
export const GUEST_UNITS = 8;

/** Objects shared by the contexts of one EAGLSharegroup. */
export class Sharegroup {
  constructor(id) {
    this.id = id; this.contexts = 0; this.doomed = false;
    this.textures = new Map(); this.buffers = new Map(); this.renderbuffers = new Map();
    this.programs = new Map(); // shaders and programs share names
    this.queries = new Map(); this.syncs = new Set();
  }
  destroy(r) {
    for (const m of [this.textures, this.buffers, this.renderbuffers, this.programs, this.queries]) {
      for (const o of m.values()) o.release(r);
      m.clear();
    }
  }
}

export class Context {
  constructor(r, id, api, share) {
    this.id = id; this.api = api; this.share = share; share.contexts++;
    this.state = new RenderState(); this.dirty = DIRTY_ALL; this.mask = 15;
    this.error = 0;
    this.activeUnit = 0;
    this.unit2d = new Array(GUEST_UNITS).fill(null); this.unitCube = new Array(GUEST_UNITS).fill(null);
    this.zero2d = Array.from({ length: GUEST_UNITS }, () => null); this.zeroCube = null; // objects behind texture name 0
    this.arrayBuffer = null;
    this.framebuffers = new Map(); this.drawFb = null; this.readFb = null; this.drawName = this.readName = 0;
    this.renderbuffer = null; this.renderbufferName = 0;
    this.vaos = new Map(); this.vao = this.defaultVao = new VertexArray(r); this.vaoName = 0;
    this.program = null; this.programName = 0;
    this.pipelines = new Map(); this.pipeline = null; this.pipelineName = 0;
    this.generic = new Float32Array(ATTRIBS * 4);
    for (let i = 0; i < ATTRIBS; i++) this.generic[i * 4 + 3] = 1;
    this.fixed = api === 1 ? new FixedFunction() : null;
    // glPixelStorei; the guest library sends whole ranges of client memory, skipped parts included.
    this.pack = { align: 4, rowLength: 0, skipPixels: 0, skipRows: 0 }; this.unpack = { ...this.pack };
    this.clipMask = 0; // enabled GL_CLIP_DISTANCEi of ES 2 contexts
    // Client memory for the next draw only.
    this.blocks = Array.from({ length: 16 }, () => ({ gl: null, mirror: null, at: 0, length: 0, stride: 0, first: 0 }));
    this.client = Array.from({ length: ATTRIBS }, () => ({ active: false, size: 4, type: 0x1406, norm: false, block: null, offset: 0 }));
    this.clientUsed = false;
    this.query = null;
    this.presents = []; // WebGL syncs of frames the GPU has not finished
  }
  destroy(r) {
    for (const u of [this.unit2d, this.unitCube, this.zero2d]) for (const t of u) t?.release(r);
    this.zeroCube?.release(r); this.arrayBuffer?.release(r); this.renderbuffer?.release(r);
    this.drawFb?.release(r); this.readFb?.release(r);
    for (const f of this.framebuffers.values()) f.release(r);
    if (this.vao !== this.defaultVao) this.vao.release(r);
    this.defaultVao.release(r);
    for (const v of this.vaos.values()) v.release(r);
    this.program?.release(r); this.pipeline?.release(r);
    for (const p of this.pipelines.values()) p.release(r);
    this.query?.release(r);
    for (const s of this.presents) r.gl.deleteSync(s);
    if (--this.share.contexts === 0 && this.share.doomed) this.share.destroy(r);
  }
  fail(code) { if (code && !this.error) this.error = code; }
}

/** Host services; the worker wires them to the wasm module, tests supply their own. */
const NO_HOOKS = {
  // Shader translation; the default takes ESSL 3.00 as it is.
  compileShader: (type, source) => ({ ok: true, version: 300, text: new TextDecoder().decode(source.slice()), log: '' }),
  linkShaders: (vertex, fragment) => ({ ok: true, log: '', vertex: vertex.text, fragment: fragment.text }),
  hostName: (name) => name, guestName: (name) => (name.startsWith('_gi_') ? null : name),
  decodeTexture: () => null, // (internal, w, h, bytes) => RGBA8
  surfaceDirty: () => null, // (id) => [first, count]
  surfaceRead: () => null, // (id, first, count, stride) => bytes
  surfaceRendered: () => 0, // (id) => version of the rendering
  surfaceWrite: () => 0, // (id, bytes, version) => 0 written, 1 stale
  surfaceDetach: () => true, surfaceFind: () => 0,
  log: () => {},
};

export class Renderer {
  constructor(gl, hooks = {}) {
    this.gl = gl;
    this.hooks = { ...NO_HOOKS, ...hooks };
    this.stats = { draws: 0, uploads: 0, uploadBytes: 0, readbacks: 0, readbackBytes: 0, snapshots: 0, skipped: 0, presents: 0 };
    this.imageBytes = 0;
    this.messages = new Map(); // diagnostics already reported
    this.extensions = {
      floatTarget: !!gl.getExtension('EXT_color_buffer_float') || !!gl.getExtension('EXT_color_buffer_half_float'),
      floatLinear: !!gl.getExtension('OES_texture_float_linear'),
      anisotropy: gl.getExtension('EXT_texture_filter_anisotropic'),
    };
    this.maxTexture = Math.min(4096, gl.getParameter(0x0d33));
    this.maxSamples = Math.min(4, gl.getParameter(0x8d57));
    this.guestUnits = GUEST_UNITS;
    this.cache = new StateCache(gl);
    this.passes = new Passes(this);
    this.contexts = new Map(); this.shares = new Map(); this.surfaces = new Map();
    this.pipelines = new PipelineCache(); this.fixedPrograms = new FixedPrograms();
    this.samplers = new Map();
    this.vertices = new Stream(this, 0x8892, 1 << 16); this.indices = new IndexBuffer(this);
    this.constants = new Float32Array(ATTRIBS * 4);
    for (let i = 0; i < ATTRIBS; i++) this.constants[i * 4 + 3] = 1;
    this.last = null; // context whose state the cache holds
    this.runningQuery = null;
    this.stage = this.stage2 = new Uint8Array(0);
    this.converted = { gl: null, offset: 0, type: 0 };
    this.vertexRange = new VertexRange();
  }
  /** An internal pass changed WebGL state: the next draw applies its context's state again. */
  disturbed() { this.last = null; if (this.runningQuery) this.pauseQuery(); }
  report(message) {
    const n = this.messages.get(message) ?? 0;
    if (this.messages.size < 1000 || n) this.messages.set(message, n + 1);
    if (n === 0) this.hooks.log(message);
  }
  staging(size) { if (this.stage.length < size) this.stage = new Uint8Array(size); return this.stage.subarray(0, size); }
  staging2(size) { if (this.stage2.length < size) this.stage2 = new Uint8Array(size); return this.stage2.subarray(0, size); }

  createShare(id) { const s = new Sharegroup(id); this.shares.set(id, s); return s; }
  destroyShare(id) {
    const s = this.shares.get(id);
    if (!s) return;
    this.shares.delete(id); s.doomed = true;
    if (!s.contexts) s.destroy(this);
  }
  createContext(id, api, shareId) {
    this.destroyContext(id);
    const c = new Context(this, id, api, this.shares.get(shareId) ?? this.createShare(shareId));
    this.contexts.set(id, c); return c;
  }
  destroyContext(id) {
    const c = this.contexts.get(id);
    if (!c) return;
    if (this.runningQuery?.context === c) this.pauseQuery();
    this.contexts.delete(id); c.destroy(this);
    if (this.last === c) this.last = null;
  }

  // ---- textures ----
  bound(c, target, unit = c.activeUnit) {
    const cube = target !== TEX_2D, list = cube ? c.unitCube : c.unit2d;
    if (list[unit]) return list[unit];
    if (cube) return c.zeroCube ??= new Texture(CUBE);
    return c.zero2d[unit] ??= new Texture(TEX_2D);
  }
  samplerFor(t) {
    let min = t.min, mag = t.mag;
    const fmt = t.image.fmt;
    if ((fmt.depth && !t.compareMode) || (fmt.type === 0x1406 && !this.extensions.floatLinear)) { min = min < 0x2700 ? 0x2600 : 0x2700; mag = 0x2600; }
    const key = `${min},${mag},${t.wrapS},${t.wrapT},${t.anisotropy},${t.compareMode},${t.compareFunc}`;
    let s = this.samplers.get(key);
    if (!s) {
      const gl = this.gl;
      s = gl.createSampler();
      gl.samplerParameteri(s, 0x2801, min); gl.samplerParameteri(s, 0x2800, mag);
      gl.samplerParameteri(s, 0x2802, t.wrapS); gl.samplerParameteri(s, 0x2803, t.wrapT);
      if (t.anisotropy > 1 && this.extensions.anisotropy) gl.samplerParameterf(s, 0x84fe, t.anisotropy);
      if (t.compareMode) { gl.samplerParameteri(s, 0x884c, t.compareMode); gl.samplerParameteri(s, 0x884d, t.compareFunc); }
      this.samplers.set(key, s);
    }
    return s;
  }

  // ---- drawing ----
  /** Selects program, target, textures and fixed state. Returns the program record or null to skip the draw. */
  prepare(c, mode) {
    const fb = c.drawFb;
    if (!fb || !fb.width) { c.fail(fb ? 0x0506 : 0); this.stats.skipped++; return null; }
    let p;
    if (c.fixed) p = this.fixedPrograms.prepare(this, c, mode);
    else if (c.program) p = c.program.linked;
    else p = c.pipeline ? this.pipelines.resolve(this, c.pipeline) : null;
    if (!p) { this.stats.skipped++; return null; }
    this.refreshTarget(fb);
    // Uploads and flips run internal passes, so they come before any state of this draw is set.
    for (const s of p.samplers) for (let i = 0; i < s.units.length; i++) {
      const image = (s.target === TEX_2D ? c.unit2d : c.unitCube)[s.units[i]]?.image;
      if (image?.surface) image.surface.refresh(this, image === image.surface.flip);
    }
    fb.bind(this, false);
    if (this.last !== c) this.switchTo(c);
    const target = fb.colorImage, cache = this.cache;
    let snapshot = null;
    if (p.fetchLoc) snapshot = this.snapshot(c, fb);
    for (const s of p.samplers) {
      const list = s.target === TEX_2D ? c.unit2d : c.unitCube;
      for (let i = 0; i < s.units.length; i++) {
        const unit = s.units[i], t = list[unit];
        if (!t || !t.image) { cache.bindTexture(unit, s.target, null); continue; }
        let gl = t.image.gl;
        // WebGL2 forbids sampling the render target; give the shader a copy instead.
        if (t.image === target) gl = snapshot ??= this.snapshot(c, fb);
        cache.bindTexture(unit, s.target, gl);
        cache.bindSampler(unit, t.sampler ??= this.samplerFor(t));
      }
    }
    cache.useProgram(p.gl);
    if (p.clipLoc && p.clipMask !== c.clipMask) this.gl.uniform1i(p.clipLoc, p.clipMask = c.clipMask);
    this.applyState(c, fb, DIRTY_ALL);
    return p;
  }
  refreshTarget(fb) {
    const image = fb.colorImage;
    if (image?.surface) image.surface.refresh(this, image === image.surface.flip);
  }
  switchTo(c) {
    if (this.runningQuery && this.runningQuery !== c.query) this.pauseQuery();
    if (c.query?.active && !this.runningQuery) c.query.resume(this);
    c.dirty = DIRTY_ALL; this.last = c;
  }
  pauseQuery() { this.runningQuery.pause(this); }
  applyState(c, fb, groups) {
    const mask = fb.mask;
    if (mask !== c.mask) { c.mask = mask; c.dirty |= DIRTY_MASK; }
    const now = c.dirty & groups;
    if (now) { this.cache.apply(c.state, now, mask); c.dirty &= ~now; }
  }
  snapshot(c, fb) {
    if (fb.samples > 1) this.report('framebuffer fetch from a multisample target is not supported');
    const s = c.state;
    let x = s.viewX, y = s.viewY, w = s.viewW, h = s.viewH;
    if (s.scissorTest) {
      const x1 = Math.min(x + w, s.scissorX + s.scissorW), y1 = Math.min(y + h, s.scissorY + s.scissorH);
      x = Math.max(x, s.scissorX); y = Math.max(y, s.scissorY); w = x1 - x; h = y1 - y;
    }
    return this.passes.takeSnapshot(fb, x, y, w, h);
  }

  /** Points the vertex array at the data of the draw that `vertexRange` describes. */
  attributes(c, slots) {
    const gl = this.gl, cache = this.cache, va = c.vao;
    cache.bindVao(va.gl);
    let want = 0;
    for (let k = 0; k < slots.length; k++) {
      const slot = slots[k], a = va.attribs[slot], cl = c.client[slot];
      const client = cl.active && cl.block.gl;
      if (!a.enabled || !(client || a.buffer)) { this.constant(c, slot); continue; }
      const src = client ? cl : a;
      let size = src.size, type = src.type === 0x8d61 ? 0x140b : src.type, norm = src.norm;
      const bytes = COMPONENT_BYTES.get(type) ?? 4;
      let stride = (client ? cl.block.stride : a.stride) || (size === 0x80e1 ? 4 : size) * bytes;
      let buffer, offset;
      if (type === 0x140c || size === 0x80e1 || stride > 255 || (stride | src.offset) & (bytes - 1)) {
        if (!this.repack(client ? cl.block.mirror : a.buffer.data, client ? cl.block.at + cl.offset - cl.block.first * stride : a.offset, client ? cl.block.at + cl.block.length : a.buffer.data.length,
          stride, size, type, norm)) { this.constant(c, slot); continue; }
        buffer = this.converted.gl; offset = this.converted.offset; size = size === 0x80e1 ? 4 : size;
        stride = size * 4; type = 0x1406; norm = false;
      } else if (client) { buffer = cl.block.gl; offset = cl.block.at + cl.offset - cl.block.first * stride; }
      else { buffer = a.buffer.sync(this, 0x8892); offset = a.offset; }
      want |= 1 << slot;
      const p = va.applied[slot];
      if (p.gl !== buffer || p.offset !== offset || p.stride !== stride || p.size !== size || p.type !== type || p.norm !== norm) {
        p.gl = buffer; p.offset = offset; p.stride = stride; p.size = size; p.type = type; p.norm = norm;
        cache.bindArray(buffer);
        gl.vertexAttribPointer(slot, size, type, norm, stride, offset);
      }
      if (p.divisor !== a.divisor) gl.vertexAttribDivisor(slot, p.divisor = a.divisor);
    }
    for (let diff = va.enabled ^ want, slot = 0; diff; diff >>>= 1, slot++) {
      if (!(diff & 1)) continue;
      if (want >> slot & 1) gl.enableVertexAttribArray(slot); else gl.disableVertexAttribArray(slot);
    }
    va.enabled = want;
    this.vertices.flush();
  }
  /** Converts an array WebGL2 cannot read (16.16 fixed, BGRA, odd strides) to floats in the stream buffer. */
  repack(bytes, base, end, stride, size, type, norm) {
    const { lo, hi } = this.vertexRange.resolve(), n = size === 0x80e1 ? 4 : size, width = COMPONENT_BYTES.get(type) ?? 4;
    const count = Math.min(hi, Math.floor((end - base - width * n) / stride)) - lo + 1;
    if (count <= 0) return false;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), out = new Float32Array(count * n);
    for (let v = 0, o = 0; v < count; v++) for (let k = 0; k < n; k++, o++) {
      const at = base + (lo + v) * stride + k * width;
      let x;
      switch (type) {
        case 0x1400: x = view.getInt8(at); if (norm) x = Math.max(-1, x / 127); break;
        case 0x1401: x = view.getUint8(at); if (norm) x /= 255; break;
        case 0x1402: x = view.getInt16(at, true); if (norm) x = Math.max(-1, x / 32767); break;
        case 0x1403: x = view.getUint16(at, true); if (norm) x /= 65535; break;
        case 0x140c: x = view.getInt32(at, true) / 65536; break;
        case 0x140b: { const h = view.getUint16(at, true), e = h >> 10 & 31, m = h & 1023; x = (e ? e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15) : m / 1024 * 2 ** -14) * (h >> 15 ? -1 : 1); break; }
        default: x = view.getFloat32(at, true);
      }
      out[size === 0x80e1 && k !== 3 ? o + 2 - 2 * k : o] = x;
    }
    const least = lo * n * 4, at = this.vertices.reserve(out.byteLength, least);
    this.vertices.mirror.set(new Uint8Array(out.buffer), at);
    this.converted.gl = this.vertices.gl; this.converted.offset = at - least;
    return true;
  }
  constant(c, slot) {
    let v = c.generic, o = slot * 4;
    const ff = c.fixed;
    if (ff) {
      o = 0;
      if (slot === SLOT_COLOR) v = ff.color;
      else if (slot === SLOT_NORMAL) v = ff.normal;
      else if (slot === SLOT_POINT) { v = pointSize; v[0] = ff.pointSize; }
      else if (slot >= SLOT_TEXTURE && slot < SLOT_TEXTURE + MAX_TEXTURES) v = ff.env[slot - SLOT_TEXTURE].coord;
      else v = pointSize;
    }
    const s = this.constants, i = slot * 4;
    if (s[i] === v[o] && s[i + 1] === v[o + 1] && s[i + 2] === v[o + 2] && s[i + 3] === v[o + 3]) return;
    s[i] = v[o]; s[i + 1] = v[o + 1]; s[i + 2] = v[o + 2]; s[i + 3] = v[o + 3];
    this.gl.vertexAttrib4f(slot, s[i], s[i + 1], s[i + 2], s[i + 3]);
  }

  drawArrays(c, mode, first, count, instances) {
    if (mode > 6) return this.endDraw(c, 0x0500);
    if (first < 0 || count < 0 || instances < 0) return this.endDraw(c, 0x0501);
    const p = count && instances ? this.prepare(c, mode) : null;
    if (!p) return this.endDraw(c, 0);
    this.vertexRange.set(first, first + count - 1);
    this.attributes(c, p.slots);
    if (instances === 1) this.gl.drawArrays(mode, first, count); else this.gl.drawArraysInstanced(mode, first, count, instances);
    this.stats.draws++;
    this.drawn(c); this.endDraw(c, 0);
  }
  /** Indices are `bytes`, or start at `offset` of the bound element buffer when `bytes` is null. */
  drawElements(c, mode, count, type, bytes, offset, instances) {
    if (mode > 6 || (type !== 0x1401 && type !== 0x1403 && type !== 0x1405)) return this.endDraw(c, 0x0500);
    if (count < 0 || instances < 0) return this.endDraw(c, 0x0501);
    const size = COMPONENT_BYTES.get(type), element = c.vao.element;
    if (!bytes) {
      if (!element || offset + count * size > element.data.length) return this.endDraw(c, 0x0502);
    } else if (count * size > bytes.length) return this.endDraw(c, 0x0502);
    const p = count && instances ? this.prepare(c, mode) : null;
    if (!p) return this.endDraw(c, 0);
    this.vertexRange.setIndices(bytes ?? element.data, bytes ? 0 : offset, type, count);
    this.attributes(c, p.slots);
    let buffer;
    // Bytes are widened, and so are shorts that contain 0xffff: WebGL2 would restart the primitive there.
    const plain = !bytes && size > 1 && offset % size === 0 && !(size === 2 && element.hasRestart());
    if (plain) buffer = element.sync(this, 0x8893);
    else {
      const from = bytes ?? element.data.subarray(offset, offset + count * size);
      type = this.streamIndices(from, type, count);
      buffer = this.indices.gl; offset = 0;
    }
    this.cache.bindElement(buffer);
    if (instances === 1) this.gl.drawElements(mode, count, type, offset); else this.gl.drawElementsInstanced(mode, count, type, offset, instances);
    this.stats.draws++;
    this.drawn(c); this.endDraw(c, 0);
  }
  /** Puts indices from memory into the index buffer. Returns their type there. */
  streamIndices(from, type, count) {
    const s = this.indices;
    if (type === 0x1405) { s.reserve(count * 4); s.mirror.set(from.subarray(0, count * 4)); }
    else if (type === 0x1401) {
      s.reserve(count * 2);
      const m = s.mirror;
      for (let i = 0, o = 0; i < count; i++, o += 2) { m[o] = from[i]; m[o + 1] = 0; }
      type = 0x1403;
    } else {
      let restart = false;
      for (let i = 0; i < count * 2; i += 2) if ((from[i] & from[i + 1]) === 255) { restart = true; break; }
      if (restart) {
        s.reserve(count * 4);
        const m = s.mirror;
        for (let i = 0, o = 0; i < count * 2; i += 2, o += 4) { m[o] = from[i]; m[o + 1] = from[i + 1]; m[o + 2] = m[o + 3] = 0; }
        type = 0x1405;
      } else { s.reserve(count * 2); s.mirror.set(from.subarray(0, count * 2)); }
    }
    s.flush();
    return type;
  }
  drawn(c) {
    const image = c.drawFb.colorImage;
    if (image?.surface) image.surface.drawn(this, image);
  }
  endDraw(c, error) {
    if (error) c.fail(error);
    if (c.clientUsed) { for (const a of c.client) a.active = false; c.clientUsed = false; }
  }
  clear(c, mask) {
    if (mask & ~0x4500) return c.fail(0x0501);
    const fb = c.drawFb, s = c.state, r = this.cache.s, gl = this.gl;
    if (!fb?.width) { if (fb) c.fail(0x0506); return; }
    this.refreshTarget(fb);
    fb.bind(this, false);
    if (this.last !== c) this.switchTo(c);
    this.applyState(c, fb, DIRTY_VIEW | DIRTY_MASK | DIRTY_DEPTH | DIRTY_STENCIL);
    if (mask & 0x4000 && (r.clearR !== s.clearR || r.clearG !== s.clearG || r.clearB !== s.clearB || r.clearA !== s.clearA)) {
      r.clearR = s.clearR; r.clearG = s.clearG; r.clearB = s.clearB; r.clearA = s.clearA;
      gl.clearColor(s.clearR, s.clearG, s.clearB, s.clearA);
    }
    if (mask & 0x100 && r.clearDepth !== s.clearDepth) gl.clearDepth(r.clearDepth = s.clearDepth);
    if (mask & 0x400 && r.clearStencil !== s.clearStencil) gl.clearStencil(r.clearStencil = s.clearStencil);
    gl.clear(mask);
    if (mask & 0x4000) this.drawn(c);
  }
  /** glResolveMultisampleFramebufferAPPLE and same-size blits. */
  blit(c, sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter) {
    const from = c.readFb, to = c.drawFb;
    if (!from?.width || !to?.width) return c.fail(0x0506);
    this.refreshTarget(from); this.refreshTarget(to);
    from.bind(this, true); to.bind(this, false);
    if (this.cache.readFb !== from.gl) from.bind(this, true);
    if (this.last !== c) this.switchTo(c);
    this.applyState(c, to, DIRTY_VIEW);
    this.gl.blitFramebuffer(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter);
    if (mask & 0x4000) this.drawn(c);
  }
  /** Binds the read framebuffer for copies and reads; false when it is unusable. */
  bindReadTarget(c) {
    const fb = c.readFb;
    if (!fb?.width || fb.samples > 1) { c.fail(fb ? 0x0502 : 0x0506); return false; }
    this.refreshTarget(fb);
    fb.bind(this, true);
    return true;
  }
  readPixels(c, x, y, w, h, format, type, out) {
    const bgra = format === 0x80e1;
    if (w < 0 || h < 0) return 0x0501;
    if (!((format === 0x1908 || bgra) && (type === 0x1401 || type === 0x8367)) && !(bgra && (type === 0x8365 || type === 0x8366))) return 0x0500;
    const half = type === 0x8365 || type === 0x8366, bpp = half ? 2 : 4, row = w * bpp, stride = rowStride(c.pack, w, bpp), skip = c.pack.skipRows * stride + c.pack.skipPixels * bpp;
    if (!w || !h) return 0;
    if (skip + stride * (h - 1) + row > out.length) return 0x0502;
    if (skip) out = out.subarray(skip);
    if (!this.bindReadTarget(c)) return 0x0506;
    const gl = this.gl, rgba = this.staging(w * h * 4);
    gl.pixelStorei(0x0d05, 1);
    const fmt = c.readFb.colorImage?.fmt ?? c.readFb.color.object?.fmt;
    if (fmt?.float) return 0x0502;
    gl.readPixels(x, y, w, h, 0x1908, 0x1401, rgba);
    this.stats.readbacks++; this.stats.readbackBytes += w * h * 4;
    if (!half) {
      for (let j = 0; j < h; j++) {
        const from = rgba.subarray(j * row, (j + 1) * row), to = out.subarray(j * stride, j * stride + row);
        if (bgra) swapRedBlue(from, row, w, 1, to); else to.set(from);
      }
      return 0;
    }
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const s = (j * w + i) * 4, r = rgba[s], g = rgba[s + 1], b = rgba[s + 2], a = rgba[s + 3], o = j * stride + i * 2;
      const v = type === 0x8365 ? (a >> 4) << 12 | (r >> 4) << 8 | (g >> 4) << 4 | b >> 4 : (a >> 7) << 15 | (r >> 3) << 10 | (g >> 3) << 5 | b >> 3;
      out[o] = v; out[o + 1] = v >> 8;
    }
    return 0;
  }

  // ---- surfaces ----
  /** Writes GPU rendering to guest memory. Returns 0 when memory is current, 1 when the pages are gone. */
  writeBack(surface) {
    if (!surface.rendered) return 0;
    const bytes = surface.unwritable ? null : surface.pixels(this);
    if (!bytes) {
      if (!surface.unwritable) this.report(`cannot write back a surface: ${surface.description}`);
      surface.unwritable = true; return 1;
    }
    const stale = this.hooks.surfaceWrite(surface.id, bytes, surface.rendered);
    surface.rendered = 0;
    return stale ? 1 : 0;
  }
  /** A frame is complete: remembers a fence so that the guest cannot run far ahead of the GPU. */
  presented(c) {
    this.stats.presents++;
    if (!c) return;
    c.presents.push(this.gl.fenceSync(0x9117, 0));
    this.gl.flush();
    if (c.presents.length > 8) this.gl.deleteSync(c.presents.shift());
  }
  framesInFlight(c) {
    while (c.presents.length && this.gl.getSyncParameter(c.presents[0], 0x9114) === 0x9119) this.gl.deleteSync(c.presents.shift());
    return c.presents.length;
  }
  /** Between commands: frees what only the last draws needed. */
  idle() { this.vertices.trim(); }
}
/** Bytes between rows of client memory that holds images `w` pixels wide. */
export const rowStride = (store, w, bpp) => Math.ceil((store.rowLength || w) * bpp / store.align) * store.align;
const pointSize = new Float32Array([1, 0, 0, 1]);

/** Smallest and largest vertex of a draw; indices are only scanned if something asks. */
class VertexRange {
  lo = 0; hi = 0; bytes = null; at = 0; type = 0; count = 0;
  set(lo, hi) { this.lo = lo; this.hi = hi; this.bytes = null; }
  setIndices(bytes, at, type, count) { this.bytes = bytes; this.at = at; this.type = type; this.count = count; }
  resolve() {
    const b = this.bytes, step = COMPONENT_BYTES.get(this.type);
    if (!b) return this;
    let lo = 0xffffffff, hi = 0;
    for (let i = 0, o = this.at; i < this.count; i++, o += step) {
      const v = step === 1 ? b[o] : step === 2 ? b[o] | b[o + 1] << 8 : (b[o] | b[o + 1] << 8 | b[o + 2] << 16 | b[o + 3] << 24) >>> 0;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    this.set(lo, hi);
    return this;
  }
}
