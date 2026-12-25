// Shaders, programs, separable pipelines and uniforms.
import { Counted } from './objects.js';

const VERTEX = 0x8b31;
const SAMPLER_TARGET = new Map([[0x8b5e, 0x0de1], [0x8b62, 0x0de1], [0x8b60, 0x8513], [0x8b5d, 0x0de1]]);
// Uniform setter by [kind][components]; kind 0 float, 1 int, 2 unsigned.
const VECTOR = [
  [null, 'uniform1fv', 'uniform2fv', 'uniform3fv', 'uniform4fv'],
  [null, 'uniform1iv', 'uniform2iv', 'uniform3iv', 'uniform4iv'],
  [null, 'uniform1uiv', 'uniform2uiv', 'uniform3uiv', 'uniform4uiv'],
];

/** Prefix of names that the translator added, and the names this file uses. */
const FETCH = '_gi_fb0', CLIP_MASK = '_gi_clip_mask';

export class Shader extends Counted {
  constructor(type) {
    super();
    this.type = type; this.source = new Uint8Array(0);
    this.version = 100; this.text = ''; this.log = '';
    this.gl = null; this.checked = false; this.translated = false;
    this.deleted = false;
  }
  destroy(r) { this.reset(r); }
  reset(r) {
    if (this.gl) r.gl.deleteShader(this.gl);
    this.gl = null;
  }
  compile(r) {
    this.reset(r);
    const t = r.hooks.compileShader(this.type, this.source);
    this.translated = t.ok; this.log = t.log; this.checked = false;
    if (!t.ok) { r.report(`shader translation failed: ${t.log.slice(0, 400)}`); return; }
    this.version = t.version; this.text = t.text;
    this.gl = hostShader(r, this.type, t.text);
  }
  /** Compile status. Waits for the browser's compiler, so only ask when the guest does or linking failed. */
  ok(r) {
    if (!this.translated) return false;
    if (!this.checked) {
      this.checked = true;
      if (!r.gl.getShaderParameter(this.gl, 0x8b81)) {
        this.log += r.gl.getShaderInfoLog(this.gl) ?? '';
        r.report(`shader compile failed: ${this.log.slice(0, 400)}`);
        this.translated = false;
      }
    }
    return this.translated;
  }
}
function hostShader(r, type, text) {
  const s = r.gl.createShader(type);
  r.gl.shaderSource(s, text); r.gl.compileShader(s);
  return s;
}

/** Source of the smallest other stage that links with `shader`. */
function partner(shader) {
  if (shader.type === VERTEX) return '#version 300 es\nprecision mediump float;\nout vec4 o;\nvoid main(){o=vec4(0);}';
  const inputs = shader.text.matchAll(/(?<=^|[;\n])\s*((?:flat\s+|centroid\s+|smooth\s+)*)in\s+((?:highp|mediump|lowp)\s+)?(\w+)\s+([^;]+);/g);
  const outputs = [...inputs].map((m) => `${m[1]}out ${m[2] ?? 'highp '}${m[3]} ${m[4]};`);
  return `#version 300 es\n${outputs.join('\n')}\nvoid main(){gl_Position=vec4(0);}`;
}

/** A linked WebGL program with the tables needed to draw with it. */
class Linked {
  /** `shaders`: a vertex and a fragment shader, or one of them when only half of a separable program exists. */
  constructor(r, shaders, bindings) {
    const gl = r.gl;
    this.gl = gl.createProgram();
    this.ok = false; this.log = '';
    this.uniforms = []; // guest location -> { loc, name, type, sampler, element }
    this.byName = new Map();
    this.active = []; // what glGetActiveUniform enumerates
    this.attributes = []; // { name, type, size, location }
    this.slots = []; // attribute locations the vertex shader reads
    this.samplers = []; // { target, units }
    this.fetchLoc = null; this.clipLoc = null; this.clipMask = -1;
    if (shaders.some((s) => !s.translated)) { this.log = 'An attached shader is not compiled.\n'; return; }
    const vertex = shaders.find((s) => s.type === VERTEX), fragment = shaders.find((s) => s.type !== VERTEX);
    const attached = [], temporary = [];
    if (vertex && fragment) {
      const t = r.hooks.linkShaders(vertex, fragment);
      if (!t.ok) { this.log = t.log; return; }
      // Pairing changes the text only for clip distances; otherwise the compiled shaders are used as they are.
      for (const [s, linked] of [[vertex, t.vertex], [fragment, t.fragment]]) {
        if (linked === s.text) attached.push(s.gl); else temporary.push(hostShader(r, s.type, linked));
      }
    } else {
      // WebGL2 links only complete programs, so a lone separable stage gets a minimal partner.
      const s = vertex ?? fragment;
      attached.push(s.gl); temporary.push(hostShader(r, vertex ? 0x8b30 : VERTEX, partner(s)));
    }
    const version = (vertex ?? fragment).version;
    for (const s of [...attached, ...temporary]) gl.attachShader(this.gl, s);
    for (const [name, index] of bindings) gl.bindAttribLocation(this.gl, index, r.hooks.hostName(name, version));
    gl.linkProgram(this.gl);
    this.ok = gl.getProgramParameter(this.gl, 0x8b82);
    for (const s of [...attached, ...temporary]) gl.detachShader(this.gl, s);
    for (const s of temporary) gl.deleteShader(s);
    if (!this.ok) {
      this.log = gl.getProgramInfoLog(this.gl) ?? '';
      for (const s of shaders) if (!s.ok(r)) this.log += s.log;
      r.report(`program link failed: ${this.log.slice(0, 400)}`);
      return;
    }
    for (let i = 0, n = gl.getProgramParameter(this.gl, 0x8b86); i < n; i++) {
      const info = gl.getActiveUniform(this.gl, i), name = r.hooks.guestName(info.name);
      if (info.name === FETCH) this.fetchLoc = gl.getUniformLocation(this.gl, FETCH);
      else if (info.name === CLIP_MASK) this.clipLoc = gl.getUniformLocation(this.gl, CLIP_MASK);
      else if (name !== null) this.addUniform(r, info, name);
    }
    for (let i = 0, n = gl.getProgramParameter(this.gl, 0x8b89); i < n; i++) {
      const info = gl.getActiveAttrib(this.gl, i), location = gl.getAttribLocation(this.gl, info.name);
      if (location < 0) continue; // gl_VertexID and the like
      this.attributes.push({ name: r.hooks.guestName(info.name) ?? info.name, type: info.type, size: info.size, location });
      const columns = info.type === 0x8b5a ? 2 : info.type === 0x8b5b ? 3 : info.type === 0x8b5c ? 4 : 1;
      for (let k = 0; k < columns * info.size; k++) this.slots.push(location + k);
    }
    if (this.fetchLoc) { r.cache.useProgram(this.gl); gl.uniform1i(this.fetchLoc, r.cache.scratchUnit); }
  }
  addUniform(r, info, name) {
    const gl = r.gl, array = info.name.endsWith('[0]');
    this.active.push({ name, type: info.type, size: info.size });
    const target = SAMPLER_TARGET.get(info.type);
    const sampler = target ? { target, units: new Int32Array(info.size) } : null;
    if (sampler) this.samplers.push(sampler);
    const base = this.uniforms.length;
    for (let e = 0; e < info.size; e++) {
      const suffix = array ? `[${e}]` : '', host = array ? info.name.slice(0, -3) : info.name, guest = array ? name.slice(0, -3) : name;
      const loc = gl.getUniformLocation(this.gl, host + suffix);
      this.uniforms.push({ loc, name: guest + suffix, type: info.type, sampler, element: e, size: info.size });
      this.byName.set(guest + suffix, base + e);
    }
    if (array) this.byName.set(name.slice(0, -3), base);
  }
  destroy(r) { r.cache.deleteProgram(this.gl); }
}

export class Program extends Counted {
  constructor() {
    super();
    this.shaders = []; this.bindings = new Map();
    this.linked = null; this.log = ''; this.separable = false; this.deleted = false;
    this.values = new Map(); // separable programs: location -> { call, count, transpose, data, serial }
    this.serial = 0;
    this.stageShaders = [];
  }
  destroy(r) {
    this.linked?.destroy(r);
    for (const s of this.shaders) s.release(r);
    for (const s of this.stageShaders) s.release(r);
    this.shaders = []; this.stageShaders = [];
  }
  link(r) {
    this.linked?.destroy(r);
    this.linked = null; this.values.clear();
    for (const s of this.stageShaders) s.release(r);
    this.stageShaders = this.shaders.map((s) => s.retain());
    if (!this.shaders.length || (!this.separable && this.shaders.length < 2)) { this.log = 'A vertex and a fragment shader must be attached.\n'; return; }
    const linked = new Linked(r, this.shaders, this.bindings);
    this.log = linked.log;
    if (linked.ok) this.linked = linked; else linked.destroy(r);
  }
  /** glUniform*: `length` values starting at view[offset]. */
  uniform(r, location, kind, components, view, offset, length) {
    const u = this.target(r, location);
    if (!u) return location === -1 ? 0 : 0x0502;
    if (length < components || length % components || (u.size === 1 && length > components)) return 0x0502;
    if (u.sampler) {
      const n = Math.min(length, u.sampler.units.length - u.element);
      for (let i = 0; i < n; i++) {
        if (view[offset + i] < 0 || view[offset + i] >= r.guestUnits) return 0x0501;
        u.sampler.units[u.element + i] = view[offset + i];
      }
    }
    const name = VECTOR[u.sampler ? 1 : kind][components];
    r.gl[name](u.loc, view, offset, length);
    if (this.separable) this.remember(location, name, false, false, view.slice(offset, offset + length));
    return 0;
  }
  matrix(r, location, name, transpose, view, offset, length) {
    const u = this.target(r, location);
    if (!u) return location === -1 ? 0 : 0x0502;
    r.gl[name](u.loc, transpose, view, offset, length);
    if (this.separable) this.remember(location, name, true, transpose, view.slice(offset, offset + length));
    return 0;
  }
  target(r, location) {
    const u = this.linked?.uniforms[location];
    if (u) r.cache.useProgram(this.linked.gl);
    return u;
  }
  remember(location, call, matrix, transpose, data) {
    this.values.set(location, { call, matrix, transpose, data, serial: ++this.serial });
  }
}

/** glUseProgramStagesEXT state; the pair actually drawn with is linked on demand and kept. */
export class Pipeline extends Counted {
  constructor() { super(); this.vertex = null; this.fragment = null; this.active = null; }
  destroy(r) { for (const p of [this.vertex, this.fragment, this.active]) p?.release(r); this.vertex = this.fragment = this.active = null; }
  set(r, field, program) { program?.retain(); this[field]?.release(r); this[field] = program; }
}

export class PipelineCache {
  pairs = new Map(); // "vertex linked, fragment linked" identity -> { linked, seen }
  ids = new WeakMap(); next = 1;
  id(linked) { let n = this.ids.get(linked); if (!n) this.ids.set(linked, n = this.next++); return n; }
  resolve(r, pipeline) {
    const v = pipeline.vertex, f = pipeline.fragment;
    if (!v?.linked || !f?.linked) return null;
    if (v === f) return v.linked;
    const key = this.id(v.linked) * 0x100000 + this.id(f.linked);
    let pair = this.pairs.get(key);
    if (!pair) {
      if (this.pairs.size >= 256) { for (const p of this.pairs.values()) p.linked.destroy(r); this.pairs.clear(); }
      const pick = (p, type) => p.stageShaders.find((s) => (s.type === VERTEX) === type);
      const stages = [pick(v, true), pick(f, false)];
      if (!stages[0] || !stages[1]) return null;
      pair = { linked: new Linked(r, stages, v.bindings), seen: [new Map(), new Map()] };
      this.pairs.set(key, pair);
    }
    if (!pair.linked.ok) return null;
    r.cache.useProgram(pair.linked.gl);
    this.sync(r, pair, v, 0); this.sync(r, pair, f, 1);
    return pair.linked;
  }
  sync(r, pair, program, stage) {
    const seen = pair.seen[stage];
    if (seen.serial === program.serial) return;
    seen.serial = program.serial;
    for (const [location, value] of program.values) {
      if (seen.get(location) === value.serial) continue;
      seen.set(location, value.serial);
      const u = pair.linked.uniforms[pair.linked.byName.get(program.linked.uniforms[location].name)];
      if (!u) continue;
      if (value.matrix) r.gl[value.call](u.loc, value.transpose, value.data);
      else r.gl[value.call](u.loc, value.data);
      if (u.sampler) u.sampler.units.set(value.data.subarray(0, u.sampler.units.length - u.element), u.element);
    }
  }
}
