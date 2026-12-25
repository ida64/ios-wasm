// Decodes ring records (docs/gles-protocol.md) into renderer calls. A handler gets (r, c, a, n): renderer, context,
// index of the first argument word, number of words. Its return value is the answer; FAIL answers "failed" and LATER
// means that the handler queued the answer in `pending`.
import { ATTRIBS, Buffer, Framebuffer, Image, Query, Renderbuffer, Texture, VertexArray } from './objects.js';
import { Pipeline, Program, Shader } from './programs.js';
import { RenderState, DIRTY_BLEND, DIRTY_DEPTH, DIRTY_MASK, DIRTY_RASTER, DIRTY_STENCIL, DIRTY_VIEW } from './state.js';
import { GUEST_UNITS, rowStride } from './renderer.js';
import { Surface } from './surface.js';
import { renderbufferFormat, sizedFormat, textureFormat } from './formats.js';
import { MAX_CLIP, MAX_LIGHTS, MAX_PALETTE, MAX_TEXTURES, SLOT_COLOR, SLOT_MATRIX, SLOT_NORMAL, SLOT_POINT, SLOT_POSITION, SLOT_TEXTURE, SLOT_WEIGHT } from './fixed.js';
import { getString, limits, nameOf } from './limits.js';

const FAIL = Symbol('fail'), LATER = Symbol('later');
const ENUM = 0x0500, VALUE = 0x0501, OPERATION = 0x0502;
const BUFFER_OFFSET = 0xffffffff;
const NULL_BYTES = new Uint8Array(0);

// Views of the arena; offsets in records are bytes from its base.
let u, i, f, heap;
const FIXED = 1 / 65536;

/** Longest name or message that is read from the guest; labels are for people and need less. */
const MAX_NAME = 1024, MAX_LABEL = 256;

// Which argument words of the current operation belong to pointers, from ops.txt, and the index of the first word.
// Null without argument letters.
let shape = null, first = 0;
/** Byte offset of the pointer argument at word `a`. Taking any other word for a pointer is a bug here, not in the guest. */
function at(a) {
  if (shape && shape[a - first] !== 1) throw new Error(`argument word ${a - first} is not a pointer`);
  return u[a];
}
/** Its length in bytes; BUFFER_OFFSET when `at` is an offset in a buffer object. */
const size = (a) => { at(a); return u[a + 1]; };
const pointer = (a) => { const n = size(a); return n && n !== BUFFER_OFFSET ? heap.subarray(at(a), at(a) + n) : null; };
const text = (a, most = MAX_NAME) => new TextDecoder().decode((pointer(a) ?? NULL_BYTES).slice(0, most));
/** Error result of an operation, recorded in the context. */
const error = (c, code) => { if (code) { c.fail(code); return FAIL; } return undefined; };
/** Object names: a count at `a`, then their pointer. */
const names = (a) => { const from = at(a + 1) >>> 2; return u.subarray(from, from + Math.min(u[a], size(a + 1) >>> 2)); };
/** First element of a pointer argument, as `view` sees it. */
const element = (a, view) => (size(a) >= 4 ? view[at(a) >>> 2] : 0);
const integers = (a, most) => Array.from(i.subarray(at(a) >>> 2, (at(a) >>> 2) + Math.min(most, size(a) >>> 2)));
/** `count` floats for a v-call: raw floats, or 16.16 when `fixed`. */
const vector = (a, count, fixed) => {
  const from = at(a) >>> 2, n = Math.min(count, size(a) >>> 2), out = new Float32Array(count);
  for (let k = 0; k < n; k++) out[k] = fixed ? i[from + k] * FIXED : f[from + k];
  return out;
};
function putInts(a, values) {
  const to = at(a) >>> 2, n = Math.min(values.length, size(a) >>> 2);
  for (let k = 0; k < n; k++) i[to + k] = values[k];
}
function putFloats(a, values, fixed) {
  const to = at(a) >>> 2, n = Math.min(values.length, size(a) >>> 2);
  for (let k = 0; k < n; k++) if (fixed) i[to + k] = Math.round(values[k] * 65536); else f[to + k] = values[k];
}
/** Writes a NUL-terminated string and its length, as glGet*InfoLog does. */
function putString(value, lengthAt, a) {
  const bytes = new TextEncoder().encode(value), to = at(a), room = size(a), n = Math.max(0, Math.min(bytes.length, room - 1));
  if (room) { heap.set(bytes.subarray(0, n), to); heap[to + n] = 0; }
  if (lengthAt !== null) putInts(lengthAt, [n]);
  return n;
}

// ---- object lookup and binding ----
const make = (map, name, create) => { let o = map.get(name); if (!o) map.set(name, o = create()); return o; };
const swap = (r, holder, key, next) => { if (holder[key] !== next) { next?.retain(); holder[key]?.release(r); holder[key] = next; } };
const isCube = (target) => target === 0x8513 || (target >= 0x8515 && target <= 0x851a);
const shaderOf = (c, name) => { const s = c.share.programs.get(name); return s instanceof Shader ? s : null; };
const programOf = (c, name) => { const p = c.share.programs.get(name); return p instanceof Program ? p : null; };
const current = (c) => c.program ?? c.pipeline?.active ?? null;
const bufferAt = (c, target) => target === 0x8892 ? c.arrayBuffer : target === 0x8893 ? c.vao.element : null;
const frameAt = (c, target) => target === 0x8ca8 ? c.readFb : c.drawFb;

function bindFramebuffer(r, c, target, name) {
  if (target !== 0x8d40 && target !== 0x8ca8 && target !== 0x8ca9) return error(c, ENUM);
  const fb = name ? make(c.framebuffers, name, () => new Framebuffer(r)) : null;
  if (target !== 0x8ca8) { swap(r, c, 'drawFb', fb); c.drawName = name; }
  if (target !== 0x8ca9) { swap(r, c, 'readFb', fb); c.readName = name; }
}
function deleteEach(r, map, a, unbind) {
  for (const name of names(a)) {
    const o = map.get(name);
    if (!o) continue;
    unbind(o, name); map.delete(name); o.release(r);
  }
}
function attach(r, c, target, point, object, renderbuffer, face, level) {
  const fb = frameAt(c, target);
  if (!fb) return error(c, OPERATION);
  if (point !== 0x8ce0 && point !== 0x8d00 && point !== 0x8d20 && point !== 0x821a) return error(c, ENUM);
  if (object?.inverted && point === 0x8ce0) {
    const rb = new Renderbuffer();
    rb.useSurface(r, object.surface, 0x8058, true); fb.attach(r, point, rb, true, 0, 0); rb.release(r);
  } else fb.attach(r, point, object, renderbuffer, face, level);
}

/** Image data of an upload with GL_UNPACK_SKIP_* applied; null stays null. */
function image(c, a, w, bpp) {
  const data = pointer(a), p = c.unpack, skip = p.skipRows * rowStride(p, w, bpp) + p.skipPixels * bpp;
  return data && skip ? data.subarray(Math.min(skip, data.length)) : data;
}
function texImage(r, c, a) {
  const [target, level, internal, w, h, , format, type] = i.subarray(a, a + 8);
  if (w < 0 || h < 0 || level < 0) return error(c, VALUE);
  const entry = textureFormat(internal, format, type);
  if (!entry) { r.report(`texture format ${internal.toString(16)}/${format.toString(16)}/${type.toString(16)} is not supported`); return error(c, ENUM); }
  return error(c, r.bound(c, target).texImage(r, target, level, internal, w, h, format, type, image(c, a + 8, w, entry.bpp), rowStride(c.unpack, w, entry.bpp)));
}
function texSubImage(r, c, a) {
  const [target, level, x, y, w, h, format, type] = i.subarray(a, a + 8), t = r.bound(c, target);
  const entry = textureFormat(0, format, type);
  if (!entry) return error(c, ENUM);
  if (!w || !h) return undefined;
  if (t.image?.surface) t.image.surface.refresh(r, false);
  const code = t.texSubImage(r, target, level, x, y, w, h, format, type, image(c, a + 8, w, entry.bpp), rowStride(c.unpack, w, entry.bpp));
  if (!code && t.image.surface) t.image.surface.drawn(r, t.image);
  return error(c, code);
}
function compressed(r, c, target, level, internal, x, y, w, h, bytes, whole) {
  const data = bytes && r.hooks.decodeTexture(internal, w, h, bytes);
  if (!data) { r.report(`compressed format ${internal.toString(16)} cannot be decoded`); return error(c, bytes ? ENUM : VALUE); }
  const t = r.bound(c, target), srgb = internal >= 0x8a54 && internal <= 0x8a57;
  return error(c, whole ? t.texImage(r, target, level, srgb ? 0x8c42 : 0x1908, w, h, 0x1908, 0x1401, data, w * 4)
    : t.texSubImage(r, target, level, x, y, w, h, 0x1908, 0x1401, data, w * 4));
}
function texParameter(r, c, target, name, value) {
  const t = r.bound(c, target);
  switch (name) {
    case 0x2801: t.min = value; break;
    case 0x2800: t.mag = value; break;
    case 0x2802: t.wrapS = value; break;
    case 0x2803: t.wrapT = value; break;
    case 0x84fe: if (value < 1) return error(c, VALUE); t.anisotropy = Math.min(16, value); break;
    case 0x884c: t.compareMode = value; break;
    case 0x884d: t.compareFunc = value; break;
    case 0x8191: t.autoMipmap = !!value; return undefined;
    case 0x813d: t.maxLevel = value; if (t.image && !t.image.surface) t.image.setMaxLevel(r, value); return undefined;
    default: return error(c, ENUM);
  }
  t.sampler = null;
}
function getTexParameter(r, c, a, put) {
  const t = r.bound(c, u[a]);
  const fields = { 0x2801: t.min, 0x2800: t.mag, 0x2802: t.wrapS, 0x2803: t.wrapT, 0x84fe: t.anisotropy, 0x884c: t.compareMode, 0x884d: t.compareFunc,
    0x8191: +t.autoMipmap, 0x813d: t.maxLevel, 0x912f: +!!t.image?.immutable, 0x8b9d: t.crop };
  const v = fields[u[a + 1]];
  if (v === undefined) return error(c, ENUM);
  put(a + 2, Array.isArray(v) ? v : [v]);
}
function copyTex(r, c, target, level, internal, dx, dy, x, y, w, h, whole) {
  if (!r.bindReadTarget(c)) return FAIL;
  const t = r.bound(c, target), gl = r.gl;
  if (whole) {
    const base = sizedFormat(internal) ?? textureFormat(internal, internal, 0x1401);
    if (!base || w < 0 || h < 0 || w > r.maxTexture || h > r.maxTexture) return error(c, base ? VALUE : ENUM);
    const code = t.texImage(r, target, level, base.base, w, h, base.base, 0x1401, null, 0);
    if (code) return error(c, code);
  }
  if (!t.image?.levels[level]) return error(c, OPERATION);
  if (t.image.surface) t.image.surface.refresh(r, false);
  if (!r.bindReadTarget(c)) return FAIL;
  t.image.bind(r);
  gl.copyTexSubImage2D(target, level, dx, dy, x, y, w, h);
  if (t.image.surface) t.image.surface.drawn(r, t.image);
  if (level === 0 && t.autoMipmap) t.generate(r);
}

// ---- state ----
const capability = (r, c, cap, on) => {
  const name = RenderState.capability(cap);
  if (name) { if (c.state[name] !== on) { c.state[name] = on; c.dirty |= RenderState.group(name); } return undefined; }
  const ff = c.fixed;
  if (cap >= 0x3000 && cap < 0x3000 + (ff ? MAX_CLIP : 8)) {
    const n = cap - 0x3000;
    if (ff) { ff.clip[n].on = on; ff.serial++; } else c.clipMask = on ? c.clipMask | 1 << n : c.clipMask & ~(1 << n);
    return undefined;
  }
  if (!ff) return error(c, ENUM);
  if (cap >= 0x4000 && cap < 0x4000 + MAX_LIGHTS) ff.lights[cap - 0x4000].on = on;
  else switch (cap) {
    case 0x0de1: ff.env[ff.unit].on2d = on; break;
    case 0x8513: ff.env[ff.unit].onCube = on; break;
    case 0x0b50: ff.lighting = on; break;
    case 0x0b57: if (!on && ff.colorMaterial) { ff.ambient.set(ff.color); ff.diffuse.set(ff.color); } ff.colorMaterial = on; break;
    case 0x0ba1: ff.normalize = on; break;
    case 0x803a: ff.rescale = on; break;
    case 0x0b60: ff.fog = on; break;
    case 0x0bc0: ff.alphaTest = on; break;
    case 0x8861: ff.pointSprite = on; break;
    case 0x0b10: ff.pointSmooth = on; break;
    case 0x0b20: ff.lineSmooth = on; break;
    case 0x8840: ff.matrixPalette = on; break;
    case 0x0bf2: ff.logicOpOn = on; if (on) r.report('GL_COLOR_LOGIC_OP is not supported by WebGL2 and is ignored'); break;
    case 0x809d: ff.multisample = on; break;
    case 0x809f: break;
    default: return error(c, ENUM);
  }
  ff.serial++;
};
const isEnabled = (c, cap) => {
  const name = RenderState.capability(cap), ff = c.fixed;
  if (name) return +c.state[name];
  if (cap >= 0x3000 && cap < 0x3008) return ff ? +!!ff.clip[cap - 0x3000]?.on : c.clipMask >> (cap - 0x3000) & 1;
  if (!ff) return 0;
  if (cap >= 0x4000 && cap < 0x4008) return +ff.lights[cap - 0x4000].on;
  const array = clientSlot(ff, cap);
  if (array >= 0) return +c.vao.attribs[array].enabled;
  return +!!{ 0x0de1: ff.env[ff.unit].on2d, 0x8513: ff.env[ff.unit].onCube, 0x0b50: ff.lighting, 0x0b57: ff.colorMaterial, 0x0ba1: ff.normalize, 0x803a: ff.rescale,
    0x0b60: ff.fog, 0x0bc0: ff.alphaTest, 0x8861: ff.pointSprite, 0x0b10: ff.pointSmooth, 0x0b20: ff.lineSmooth, 0x8840: ff.matrixPalette, 0x0bf2: ff.logicOpOn, 0x809d: ff.multisample }[cap];
};
const set = (c, group, values) => { Object.assign(c.state, values); c.dirty |= group; };
const stencilFaces = (c, face, values) => {
  if (face !== 0x0405) Object.assign(c.state.stencil[0], values);
  if (face !== 0x0404) Object.assign(c.state.stencil[1], values);
  c.dirty |= DIRTY_STENCIL;
};
/** State queries: value list, or null for an unknown name. */
function query(r, c, name) {
  let v = limits.get(name);
  if (typeof v === 'function') v = v(r, c);
  if (v === undefined) {
    if (RenderState.capability(name) || (name >= 0x3000 && name < 0x3008) || (c.fixed && (clientSlot(c.fixed, name) >= 0 || (name >= 0x4000 && name < 0x4008)
      || [0x0de1, 0x8513, 0x0b50, 0x0b57, 0x0ba1, 0x803a, 0x0b60, 0x0bc0, 0x8861, 0x0b10, 0x0b20, 0x8840, 0x0bf2, 0x809d].includes(name)))) return [isEnabled(c, name)];
    r.report(`glGet of ${name.toString(16)} is not supported`); return null;
  }
  return typeof v === 'object' ? v : [+v];
}
const getter = (put) => (r, c, a) => { const v = query(r, c, u[a]); return v ? put(a + 1, v) : error(c, ENUM); };

// ---- ES 1.1 helpers ----
function clientSlot(ff, array, index = ff?.clientUnit ?? 0) {
  switch (array) {
    case 0x8074: return SLOT_POSITION; case 0x8075: return SLOT_NORMAL; case 0x8076: return SLOT_COLOR; case 0x8b9c: return SLOT_POINT;
    case 0x8078: return index < MAX_TEXTURES ? SLOT_TEXTURE + index : -1; case 0x8844: return SLOT_MATRIX; case 0x86ad: return SLOT_WEIGHT; default: return -1;
  }
}
/** Whether an ES 1.1 array of this type holds normalised values. */
const fixedNorm = (slot, type) => (slot === SLOT_COLOR || slot === SLOT_NORMAL) && type !== 0x1406 && type !== 0x140c && type !== 0x8d61;
function arrayPointer(r, c, slot, components, type, norm, stride, a) {
  if (slot < 0 || slot >= ATTRIBS || stride < 0 || !(components >= 1 && components <= 4 || components === 0x80e1)) return error(c, VALUE);
  if (size(a) !== BUFFER_OFFSET && at(a)) return error(c, OPERATION); // client memory arrives as n42ClientData
  const v = c.vao.attribs[slot];
  v.size = components; v.type = type; v.norm = norm; v.stride = stride; v.offset = at(a);
  c.vao.setAttribBuffer(r, slot, c.arrayBuffer);
}
const pointer1 = (slot) => (r, c, a) => arrayPointer(r, c, slot, i[a], u[a + 1], fixedNorm(slot, u[a + 1]), i[a + 2], a + 3);
function clientState(r, c, array, on) {
  const slot = clientSlot(c.fixed, array);
  if (slot < 0) return error(c, ENUM);
  c.vao.attribs[slot].enabled = on;
}
const es1 = (fn) => (r, c, a, n) => (c.fixed ? fn(c.fixed, a, c, r, n) : error(c, OPERATION));
const lit = (fn) => es1((ff, a, c, r, n) => { ff.serial++; return fn(ff, a, c, r, n); });
function light(ff, c, id, name, v) {
  const l = ff.lights[id - 0x4000];
  if (!l) return error(c, ENUM);
  switch (name) {
    case 0x1200: l.ambient.set(v); break; case 0x1201: l.diffuse.set(v); break; case 0x1202: l.specular.set(v); break;
    case 0x1203: ff.setLightPosition(l, v); break; case 0x1204: ff.setSpotDirection(l, v); break;
    case 0x1205: l.spot[3] = v[0]; break; case 0x1206: l.attenuation[3] = v[0]; break;
    case 0x1207: case 0x1208: case 0x1209: l.attenuation[name - 0x1207] = v[0]; break;
    default: return error(c, ENUM);
  }
}
function material(ff, c, name, v) {
  switch (name) {
    case 0x1200: ff.ambient.set(v); break; case 0x1201: ff.diffuse.set(v); break; case 0x1602: ff.ambient.set(v); ff.diffuse.set(v); break;
    case 0x1202: ff.specular.set(v); break; case 0x1600: ff.emission.set(v); break; case 0x1601: ff.shininess = v[0]; break;
    default: return error(c, ENUM);
  }
}
function lightField(l, name) {
  switch (name) {
    case 0x1200: return l.ambient; case 0x1201: return l.diffuse; case 0x1202: return l.specular; case 0x1203: return l.position;
    case 0x1204: return l.spot.subarray(0, 3); case 0x1205: return [l.spot[3]]; case 0x1206: return [l.attenuation[3]];
    case 0x1207: case 0x1208: case 0x1209: return [l.attenuation[name - 0x1207]]; default: return null;
  }
}
const materialField = (ff, name) => ({ 0x1200: ff.ambient, 0x1201: ff.diffuse, 0x1202: ff.specular, 0x1600: ff.emission, 0x1601: [ff.shininess] })[name] ?? null;
const lightModel = (ff, c, name, v) => { if (name === 0x0b52) ff.twoSide = !!v[0]; else if (name === 0x0b53) ff.sceneAmbient.set(v); else return error(c, ENUM); };
function fog(ff, c, name, v) {
  if (name === 0x0b65) ff.fogMode = v[0]; else if (name === 0x0b66) ff.fogColor.set(v);
  else if (name >= 0x0b62 && name <= 0x0b64) ff.fogParams[name - 0x0b62] = v[0]; else return error(c, ENUM);
}
function pointParameter(ff, c, name, v) {
  if (name === 0x8126) ff.pointMin = v[0]; else if (name === 0x8127) ff.pointMax = v[0]; else if (name === 0x8128) ff.pointFade = v[0];
  else if (name === 0x8129) ff.pointAttenuation.set(v.subarray(0, 3)); else return error(c, ENUM);
}
function texEnv(ff, c, target, name, v) {
  const e = ff.env[ff.unit];
  if (target === 0x8861 && name === 0x8862) { e.coordReplace = !!v[0]; return undefined; }
  if (target === 0x8500 && name === 0x8501) { e.lodBias = v[0]; return undefined; }
  if (target !== 0x2300) return error(c, ENUM);
  switch (name) {
    case 0x2200: e.mode = v[0]; break; case 0x2201: e.color.set(v); break;
    case 0x8571: e.combineRgb = v[0]; break; case 0x8572: e.combineA = v[0]; break;
    case 0x8573: e.scaleRgb = v[0]; break; case 0x0d1c: e.scaleA = v[0]; break;
    case 0x8580: case 0x8581: case 0x8582: e.src[name - 0x8580] = v[0]; break;
    case 0x8588: case 0x8589: case 0x858a: e.src[3 + name - 0x8588] = v[0]; break;
    case 0x8590: case 0x8591: case 0x8592: e.operand[name - 0x8590] = v[0]; break;
    case 0x8598: case 0x8599: case 0x859a: e.operand[3 + name - 0x8598] = v[0]; break;
    default: return error(c, ENUM);
  }
}
function texEnvField(ff, target, name) {
  const e = ff.env[ff.unit];
  if (target === 0x8861) return [+e.coordReplace];
  if (target === 0x8500) return [e.lodBias];
  if (name >= 0x8580 && name <= 0x8582) return [e.src[name - 0x8580]];
  if (name >= 0x8588 && name <= 0x858a) return [e.src[3 + name - 0x8588]];
  if (name >= 0x8590 && name <= 0x8592) return [e.operand[name - 0x8590]];
  if (name >= 0x8598 && name <= 0x859a) return [e.operand[3 + name - 0x8598]];
  return { 0x2200: [e.mode], 0x2201: e.color, 0x8571: [e.combineRgb], 0x8572: [e.combineA], 0x8573: [e.scaleRgb], 0x0d1c: [e.scaleA] }[name] ?? null;
}
/** Parameters that are enums or booleans are never scaled in the fixed-point calls. */
const ENUMS = new Set([0x0b65, 0x2200, 0x8571, 0x8572, 0x8580, 0x8581, 0x8582, 0x8588, 0x8589, 0x858a, 0x8590, 0x8591, 0x8592, 0x8598, 0x8599, 0x859a, 0x8862, 0x0b52,
  0x2800, 0x2801, 0x2802, 0x2803, 0x8191, 0x813d, 0x884c, 0x884d]);
const fixedScalar = (name, a) => ENUMS.has(name) ? i[a] : i[a] * FIXED;
const fixedVector = (name, a, n) => ENUMS.has(name) ? integers(a, 1) : vector(a, n, true);
const putFixed = (name) => (a, v) => (ENUMS.has(name) ? putInts(a, v) : putFloats(a, v, true));
const four = (x) => new Float32Array([x, 0, 0, 0]);
function drawTex(r, c, x, y, z, w, h) {
  const ff = c.fixed, s = c.state;
  if (!ff) return error(c, OPERATION);
  if (!(w > 0 && h > 0)) return error(c, VALUE);
  // Window coordinates become clip coordinates under identity matrices; texture coordinates come from the crop rectangles.
  const saved = { mv: ff.modelview, pr: ff.projection, tex: ff.texture, vao: c.vao, lighting: ff.lighting, clip: ff.clip, normalize: ff.normalize };
  const stack = () => ({ top: IDENTITY, serial: -1, items: [IDENTITY] });
  const x0 = 2 * (x - s.viewX) / s.viewW - 1, y0 = 2 * (y - s.viewY) / s.viewH - 1, x1 = x0 + 2 * w / s.viewW, y1 = y0 + 2 * h / s.viewH, d = 2 * Math.min(1, Math.max(0, z)) - 1;
  const va = drawTex.vao ??= new VertexArray(r), corners = [[0, 0], [1, 0], [0, 1], [1, 1]];
  for (const v of va.attribs) v.enabled = false;
  ff.modelview = stack(); ff.projection = stack(); ff.texture = saved.tex.map(stack); ff.lighting = false; ff.clip = NO_CLIP; c.vao = va; ff.serial++;
  const put = (slot, size, value) => {
    const at = r.vertices.reserve(size * 16), out = new Float32Array(corners.flatMap(value));
    r.vertices.mirror.set(new Uint8Array(out.buffer), at);
    Object.assign(c.client[slot], { active: true, size, type: 0x1406, norm: false, offset: 0, block: { gl: r.vertices.gl, mirror: r.vertices.mirror, at, length: size * 16, stride: size * 4, first: 0 } });
    va.attribs[slot].enabled = true; va.attribs[slot].size = size; c.clientUsed = true;
  };
  put(SLOT_POSITION, 3, ([px, py]) => [px ? x1 : x0, py ? y1 : y0, d]);
  for (let k = 0; k < MAX_TEXTURES; k++) {
    const t = ff.env[k].on2d && c.unit2d[k];
    if (t?.image) put(SLOT_TEXTURE + k, 2, ([px, py]) => [(t.crop[0] + px * t.crop[2]) / t.image.width, (t.crop[1] + py * t.crop[3]) / t.image.height]);
  }
  r.drawArrays(c, 5, 0, 4, 1);
  ff.modelview = saved.mv; ff.projection = saved.pr; ff.texture = saved.tex; ff.lighting = saved.lighting; ff.clip = saved.clip; c.vao = saved.vao; ff.serial++;
}
const IDENTITY = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const NO_CLIP = Array.from({ length: MAX_CLIP }, () => ({ on: false, plane: new Float32Array(4) }));

// ---- answers that come later ----
/** Calls that cannot be answered yet: { ready: (r) => value or undefined, slot }. */
const pending = [];

// ---- operations ----
const on = {
  n42SharegroupCreate: (r, c, a) => { if (!r.shares.has(u[a])) r.createShare(u[a]); },
  n42SharegroupDestroy: (r, c, a) => r.destroyShare(u[a]),
  n42ContextParameter: () => {},
  n42SurfaceCreate(r, c, a) {
    const id = u[a];
    r.surfaces.get(id)?.release(r);
    r.surfaces.set(id, new Surface(id, u[a + 3], u[a + 4], u[a + 5], u[a + 6], u[a + 7]));
  },
  n42SurfaceDestroy(r, c, a) {
    const s = r.surfaces.get(u[a]);
    if (s?.rendered) r.writeBack(s); // the IOSurface may outlive its last GL user
    if (r.hooks.surfaceDetach(u[a], u[a + 1])) { r.surfaces.delete(u[a]); s?.release(r); }
  },
  n42SurfaceInvalidate: () => {}, // the vCPU has marked the rows; they are uploaded when the surface is used
  n42SurfaceFlush(r, c, a) {
    const s = r.surfaces.get(u[a]);
    if (!s?.image) return;
    s.refresh(r, false);
    if (u[a + 1]) r.writeBack(s);
  },
  n42SurfaceSync(r, c, a) { const s = r.surfaces.get(u[a]); return s ? r.writeBack(s) : 1; },
  n42TexImageSurface(r, c, a) {
    const [id, target, internal, w, h, format, type, invert] = u.subarray(a, a + 8), s = r.surfaces.get(id);
    if (!s) return error(c, VALUE);
    if (target !== 0x8d41) s.adopt(w, textureFormat(internal, format, type));
    if (w !== s.width || h !== s.height) r.report(`surface ${s.width}x${s.height} is bound as ${w}x${h}`);
    // Renderbuffers name a sized format; the memory layout is the surface's own.
    if (target === 0x8d41 ? !s.useDefault(r) : !s.use(r, internal, format, type)) {
      r.report(`surface ${s.description} cannot be used as ${internal.toString(16)}/${format.toString(16)}/${type.toString(16)}`);
      return error(c, ENUM);
    }
    if (target === 0x8d41) {
      if (!c.renderbuffer) return error(c, OPERATION);
      c.renderbuffer.useSurface(r, s, internal, !!invert);
      return undefined;
    }
    const t = r.bound(c, target);
    t.setImage(r, s.image.retain()); t.setHold(r, s); t.inverted = !!invert;
  },
  n42Present(r, c, a) {
    const s = r.surfaces.get(u[a]);
    if (s?.image) s.refresh(r, false);
    r.presented(c);
  },
  n42FrameSync(r, c, a) {
    const n = u[a];
    if (!c) return 0;
    return later(() => (r.framesInFlight(c) <= n ? 0 : undefined));
  },
  n42ClientData(r, c, a) {
    const b = c.blocks[u[a]], data = pointer(a + 3);
    if (!b || !data) return error(c, VALUE);
    const step = u[a + 1], first = u[a + 2];
    if (first * step > 1 << 28) return error(c, VALUE);
    b.at = r.vertices.reserve(data.length, first * step);
    b.gl = r.vertices.gl; b.mirror = r.vertices.mirror; b.length = data.length; b.stride = step; b.first = first;
    b.mirror.set(data, b.at);
  },
  n42ClientArray(r, c, a) {
    const slot = u[a] === 0 ? (c.fixed ? -1 : u[a + 1]) : clientSlot(c.fixed, u[a], u[a + 1]), v = c.client[slot], block = c.blocks[u[a + 5]], components = u[a + 2];
    if (!v || !block || !(components >= 1 && components <= 4 || components === 0x80e1)) return error(c, VALUE);
    v.active = true; c.clientUsed = true;
    v.size = components; v.type = u[a + 3]; v.block = block; v.offset = u[a + 6];
    v.norm = c.fixed ? fixedNorm(slot, v.type) : !!u[a + 4];
    if (c.fixed) { const w = c.vao.attribs[slot]; w.size = components; w.type = v.type; }
  },
  n42ReadBuffer(r, c, a) {
    const b = bufferAt(c, u[a]), out = pointer(a + 2);
    if (!b || !out || u[a + 1] + out.length > b.data.length) return error(c, OPERATION);
    out.set(b.data.subarray(u[a + 1], u[a + 1] + out.length));
  },
  n42Log: (r, c, a) => r.hooks.log(`guest: ${text(a + 1)}`),

  // Buffers and vertex arrays
  glBindBuffer(r, c, a) {
    const b = u[a + 1] ? make(c.share.buffers, u[a + 1], () => new Buffer()) : null;
    if (u[a] === 0x8892) swap(r, c, 'arrayBuffer', b); else if (u[a] === 0x8893) c.vao.setElement(r, b); else return error(c, ENUM);
  },
  glDeleteBuffers: (r, c, a) => deleteEach(r, c.share.buffers, a, (b) => {
    if (c.arrayBuffer === b) swap(r, c, 'arrayBuffer', null);
    if (c.vao.element === b) c.vao.setElement(r, null);
    for (let k = 0; k < ATTRIBS; k++) if (c.vao.attribs[k].buffer === b) c.vao.setAttribBuffer(r, k, null);
  }),
  glBufferData(r, c, a) {
    const b = bufferAt(c, u[a]);
    if (!b) return error(c, OPERATION);
    if (i[a + 1] < 0 || u[a + 1] > 1 << 28) return error(c, i[a + 1] < 0 ? VALUE : 0x0505);
    b.set(u[a + 1], pointer(a + 2), u[a + 4]);
  },
  glBufferSubData(r, c, a) {
    const b = bufferAt(c, u[a]);
    return error(c, !b ? OPERATION : b.sub(i[a + 1], pointer(a + 3) ?? NULL_BYTES) ? 0 : VALUE);
  },
  glGetBufferParameteriv(r, c, a) {
    const b = bufferAt(c, u[a]), v = b && { 0x8764: b.data.length, 0x8765: b.usage, 0x88bb: 0x88b9, 0x88bc: 0 }[u[a + 1]];
    return b && v !== undefined ? putInts(a + 2, [v]) : error(c, b ? ENUM : OPERATION);
  },
  glBindVertexArray(r, c, a) {
    const name = u[a], v = name ? make(c.vaos, name, () => new VertexArray(r)) : c.defaultVao;
    if (v === c.vao) return;
    if (v !== c.defaultVao) v.retain();
    if (c.vao !== c.defaultVao) c.vao.release(r);
    c.vao = v; c.vaoName = name;
  },
  glDeleteVertexArrays: (r, c, a) => deleteEach(r, c.vaos, a, (v) => { if (c.vao === v) { c.vao = c.defaultVao; c.vaoName = 0; v.release(r); } }),
  glVertexAttribPointer: (r, c, a) => arrayPointer(r, c, u[a], u[a + 1], u[a + 2], !!u[a + 3], i[a + 4], a + 5),
  glEnableVertexAttribArray: (r, c, a) => { const v = c.vao.attribs[u[a]]; if (!v) return error(c, VALUE); v.enabled = true; },
  glDisableVertexAttribArray: (r, c, a) => { const v = c.vao.attribs[u[a]]; if (!v) return error(c, VALUE); v.enabled = false; },
  glVertexAttribDivisor: (r, c, a) => { const v = c.vao.attribs[u[a]]; if (!v) return error(c, VALUE); v.divisor = u[a + 1]; },
  glGetVertexAttribfv: (r, c, a) => getAttrib(c, a, putFloats),
  glGetVertexAttribiv: (r, c, a) => getAttrib(c, a, putInts),
  glDrawArrays: (r, c, a) => r.drawArrays(c, u[a], i[a + 1], i[a + 2], 1),
  glDrawArraysInstanced: (r, c, a) => r.drawArrays(c, u[a], i[a + 1], i[a + 2], i[a + 3]),
  glDrawElements: (r, c, a) => r.drawElements(c, u[a], i[a + 1], u[a + 2], pointer(a + 3), at(a + 3), 1),
  glDrawElementsInstanced: (r, c, a) => r.drawElements(c, u[a], i[a + 1], u[a + 2], pointer(a + 3), at(a + 3), i[a + 5]),
  glDrawRangeElements: (r, c, a) => r.drawElements(c, u[a], i[a + 3], u[a + 4], pointer(a + 5), at(a + 5), 1),

  // Textures
  glActiveTexture: (r, c, a) => {
    const n = u[a] - 0x84c0;
    if (n < 0 || n >= GUEST_UNITS) return error(c, ENUM);
    c.activeUnit = n; if (c.fixed) c.fixed.unit = n;
  },
  glBindTexture(r, c, a) {
    const target = u[a], name = u[a + 1];
    if (target !== 0x0de1 && target !== 0x8513) return error(c, ENUM);
    const t = name ? make(c.share.textures, name, () => new Texture(target)) : null;
    if (t && t.target !== target) return error(c, OPERATION);
    swap(r, target === 0x0de1 ? c.unit2d : c.unitCube, c.activeUnit, t);
  },
  glDeleteTextures: (r, c, a) => deleteEach(r, c.share.textures, a, (t) => {
    for (let k = 0; k < GUEST_UNITS; k++) { if (c.unit2d[k] === t) swap(r, c.unit2d, k, null); if (c.unitCube[k] === t) swap(r, c.unitCube, k, null); }
    c.drawFb?.detach(r, t); c.readFb?.detach(r, t);
  }),
  glTexImage2D: texImage,
  glTexSubImage2D: texSubImage,
  glCompressedTexImage2D: (r, c, a) => compressed(r, c, u[a], i[a + 1], u[a + 2], 0, 0, i[a + 3], i[a + 4], pointer(a + 7), true),
  glCompressedTexSubImage2D: (r, c, a) => compressed(r, c, u[a], i[a + 1], u[a + 6], i[a + 2], i[a + 3], i[a + 4], i[a + 5], pointer(a + 8), false),
  glTexStorage2D(r, c, a) {
    const [target, levels, internal, w, h] = u.subarray(a, a + 5), t = r.bound(c, target), fmt = sizedFormat(internal);
    if (!fmt) { r.report(`texture storage format ${internal.toString(16)} is not supported`); return error(c, ENUM); }
    if (!w || !h || w > r.maxTexture || h > r.maxTexture || !levels || levels > 1 + Math.floor(Math.log2(Math.max(w, h)))) return error(c, VALUE);
    if (t.image?.immutable && !t.image.surface) return error(c, OPERATION);
    const image = new Image(r, t.target);
    image.allocate(r, fmt, w, h, levels); t.setImage(r, image);
  },
  glCopyTexImage2D: (r, c, a) => copyTex(r, c, u[a], i[a + 1], u[a + 2], 0, 0, i[a + 3], i[a + 4], i[a + 5], i[a + 6], true),
  glCopyTexSubImage2D: (r, c, a) => copyTex(r, c, u[a], i[a + 1], 0, i[a + 2], i[a + 3], i[a + 4], i[a + 5], i[a + 6], i[a + 7], false),
  glCopyTextureLevelsAPPLE(r, c, a) {
    const to = c.share.textures.get(u[a])?.image, from = c.share.textures.get(u[a + 1])?.image, base = u[a + 2], count = u[a + 3];
    if (!to || !from || to.target !== 0x0de1 || from.target !== 0x0de1) return error(c, OPERATION);
    for (let l = 0; l < count; l++) if (!from.levels[base + l] || from.levels[base + l].w !== to.levels[l]?.w || from.levels[base + l].h !== to.levels[l].h) return error(c, OPERATION);
    if (to.fmt.wide) to.widen(r);
    for (let l = 0; l < count; l++) r.passes.copy(from.gl, base + l, to.gl, l, to.levels[l].w, to.levels[l].h);
  },
  glGenerateMipmap: (r, c, a) => error(c, r.bound(c, u[a]).generate(r)),
  glTexParameteri: (r, c, a) => texParameter(r, c, u[a], u[a + 1], i[a + 2]),
  glTexParameterf: (r, c, a) => texParameter(r, c, u[a], u[a + 1], f[a + 2]),
  glTexParameterx: (r, c, a) => texParameter(r, c, u[a], u[a + 1], fixedScalar(u[a + 1], a + 2)),
  glTexParameteriv: (r, c, a) => (u[a + 1] === 0x8b9d ? void (r.bound(c, u[a]).crop = integers(a + 2, 4)) : texParameter(r, c, u[a], u[a + 1], element(a + 2, i))),
  glTexParameterfv: (r, c, a) => (u[a + 1] === 0x8b9d ? void (r.bound(c, u[a]).crop = Array.from(vector(a + 2, 4))) : texParameter(r, c, u[a], u[a + 1], element(a + 2, f))),
  glTexParameterxv: (r, c, a) => (u[a + 1] === 0x8b9d ? void (r.bound(c, u[a]).crop = Array.from(vector(a + 2, 4, true))) : texParameter(r, c, u[a], u[a + 1], fixedVector(u[a + 1], a + 2, 1)[0])),
  glGetTexParameteriv: (r, c, a) => getTexParameter(r, c, a, putInts),
  glGetTexParameterfv: (r, c, a) => getTexParameter(r, c, a, putFloats),
  glGetTexParameterxv: (r, c, a) => getTexParameter(r, c, a, putFixed(u[a + 1])),
  glGetTexLevelParameteriv(r, c, a) {
    const image = r.bound(c, u[a]).image, l = image?.levels[i[a + 1]];
    const v = { 0x1000: l?.w ?? 0, 0x1001: l?.h ?? 0, 0x1003: image?.fmt?.internal ?? 1 }[u[a + 2]];
    return v === undefined ? error(c, ENUM) : putInts(a + 3, [v]);
  },
  glGetTexLevelParameterfv(r, c, a) {
    const l = r.bound(c, u[a]).image?.levels[i[a + 1]], v = { 0x1000: l?.w ?? 0, 0x1001: l?.h ?? 0 }[u[a + 2]];
    return v === undefined ? error(c, ENUM) : putFloats(a + 3, [v]);
  },
  glPixelStorei(r, c, a) {
    const v = i[a + 1], store = u[a] >= 0x0d00 ? c.pack : c.unpack;
    const field = { 0x0cf5: 'align', 0x0d05: 'align', 0x0cf2: 'rowLength', 0x0d02: 'rowLength', 0x0cf4: 'skipPixels', 0x0d04: 'skipPixels', 0x0cf3: 'skipRows', 0x0d03: 'skipRows' }[u[a]];
    if (!field) return error(c, ENUM);
    if (field === 'align' ? ![1, 2, 4, 8].includes(v) : v < 0) return error(c, VALUE);
    store[field] = v;
  },

  // Framebuffers
  glBindFramebuffer: (r, c, a) => bindFramebuffer(r, c, u[a], u[a + 1]),
  glDeleteFramebuffers: (r, c, a) => deleteEach(r, c.framebuffers, a, (fb) => { if (c.drawFb === fb) { swap(r, c, 'drawFb', null); c.drawName = 0; } if (c.readFb === fb) { swap(r, c, 'readFb', null); c.readName = 0; } }),
  glBindRenderbuffer: (r, c, a) => { swap(r, c, 'renderbuffer', u[a + 1] ? make(c.share.renderbuffers, u[a + 1], () => new Renderbuffer()) : null); c.renderbufferName = u[a + 1]; },
  glDeleteRenderbuffers: (r, c, a) => deleteEach(r, c.share.renderbuffers, a, (rb) => {
    if (c.renderbuffer === rb) { swap(r, c, 'renderbuffer', null); c.renderbufferName = 0; }
    c.drawFb?.detach(r, rb); c.readFb?.detach(r, rb);
  }),
  glRenderbufferStorage: (r, c, a) => storage(r, c, 0, u[a + 1], i[a + 2], i[a + 3]),
  glRenderbufferStorageMultisample: (r, c, a) => storage(r, c, i[a + 1], u[a + 2], i[a + 3], i[a + 4]),
  glFramebufferRenderbuffer: (r, c, a) => attach(r, c, u[a], u[a + 1], c.share.renderbuffers.get(u[a + 3]) ?? null, true, 0, 0),
  glFramebufferTexture2D: (r, c, a) => attach(r, c, u[a], u[a + 1], c.share.textures.get(u[a + 3]) ?? null, false, u[a + 2], i[a + 4]),
  glCheckFramebufferStatus(r, c, a) {
    const fb = frameAt(c, u[a]);
    const status = fb ? fb.status() : 0x8219;
    if (status !== 0x8cd5) r.report(`framebuffer incomplete: ${status.toString(16)}`);
    return status;
  },
  glGetFramebufferAttachmentParameteriv(r, c, a) {
    const fb = frameAt(c, u[a]), at = fb && { 0x8ce0: fb.color, 0x8d00: fb.depth, 0x8d20: fb.stencil }[u[a + 1]];
    if (!at) return error(c, fb ? ENUM : OPERATION);
    const o = at.object, map = at.renderbuffer ? c.share.renderbuffers : c.share.textures;
    const v = { 0x8cd0: o ? (at.renderbuffer ? 0x8d41 : 0x1702) : 0, 0x8cd1: nameOf(map, o), 0x8cd2: at.level, 0x8cd3: at.face >= 0x8515 ? at.face : 0,
      0x8210: (o?.image?.fmt ?? o?.fmt)?.internal === 0x8c43 ? 0x8c40 : 0x2601, 0x8211: (o?.image?.fmt ?? o?.fmt)?.float ? 0x1406 : 0x8c17 }[u[a + 2]];
    return v === undefined ? error(c, ENUM) : putInts(a + 3, [v]);
  },
  // Kept for the reader; no effect on rendering is known.
  glFramebufferParameteriAPPLE(r, c, a) { const fb = frameAt(c, u[a]); if (!fb) return error(c, OPERATION); (fb.parameters ??= {})[u[a + 1]] = i[a + 2]; },
  glGetFramebufferParameteriAPPLE(r, c, a) { const fb = frameAt(c, u[a]); return fb ? putInts(a + 2, [fb.parameters?.[u[a + 1]] ?? 0]) : error(c, OPERATION); },
  glGetRenderbufferParameteriv(r, c, a) {
    const rb = c.renderbuffer;
    if (!rb) return error(c, OPERATION);
    const b = rb.fmt?.internal === 0x8d62 ? [5, 6, 5, 0] : rb.fmt?.internal === 0x8056 ? [4, 4, 4, 4] : rb.fmt?.internal === 0x8057 ? [5, 5, 5, 1] : rb.fmt && !rb.fmt.depth && !rb.fmt.stencil ? [8, 8, 8, rb.fmt.base === 0x1908 ? 8 : 0] : [0, 0, 0, 0];
    const v = { 0x8d42: rb.width, 0x8d43: rb.height, 0x8d44: rb.internal, 0x8d50: b[0], 0x8d51: b[1], 0x8d52: b[2], 0x8d53: b[3],
      0x8d54: rb.fmt?.depth ? (rb.fmt.internal === 0x81a5 ? 16 : 24) : 0, 0x8d55: rb.fmt?.stencil ? 8 : 0, 0x8cab: rb.samples }[u[a + 1]];
    return v === undefined ? error(c, ENUM) : putInts(a + 2, [v]);
  },
  glDiscardFramebufferEXT(r, c, a) {
    const fb = frameAt(c, u[a]);
    if (!fb?.width) return error(c, fb ? 0x0506 : 0);
    const list = [...names(a + 1)].map((n) => ({ 0x1800: 0x8ce0, 0x1801: 0x8d00, 0x1802: 0x8d20 })[n] ?? n);
    const read = u[a] === 0x8ca8;
    fb.bind(r, read);
    r.gl.invalidateFramebuffer(read ? 0x8ca8 : 0x8ca9, list);
  },
  glBlitFramebuffer: (r, c, a) => r.blit(c, i[a], i[a + 1], i[a + 2], i[a + 3], i[a + 4], i[a + 5], i[a + 6], i[a + 7], u[a + 8], u[a + 9]),
  glResolveMultisampleFramebufferAPPLE(r, c) {
    const from = c.readFb, to = c.drawFb;
    if (!from?.width || !to?.width) return error(c, 0x0506);
    if (from.samples < 2 || to.samples > 1 || from.width !== to.width || from.height !== to.height) return error(c, OPERATION);
    r.blit(c, 0, 0, from.width, from.height, 0, 0, to.width, to.height, 0x4000, 0x2600);
  },
  glReadPixels: (r, c, a) => error(c, r.readPixels(c, i[a], i[a + 1], i[a + 2], i[a + 3], u[a + 4], u[a + 5], pointer(a + 6) ?? NULL_BYTES)),
  glClear: (r, c, a) => r.clear(c, u[a]),

  // Render state
  glEnable: (r, c, a) => capability(r, c, u[a], true),
  glDisable: (r, c, a) => capability(r, c, u[a], false),
  glIsEnabled: (r, c, a) => isEnabled(c, u[a]),
  glViewport: (r, c, a) => { if (i[a + 2] < 0 || i[a + 3] < 0) return error(c, VALUE); const s = c.state; s.viewX = i[a]; s.viewY = i[a + 1]; s.viewW = i[a + 2]; s.viewH = i[a + 3]; c.dirty |= DIRTY_VIEW; },
  glScissor: (r, c, a) => { if (i[a + 2] < 0 || i[a + 3] < 0) return error(c, VALUE); const s = c.state; s.scissorX = i[a]; s.scissorY = i[a + 1]; s.scissorW = i[a + 2]; s.scissorH = i[a + 3]; c.dirty |= DIRTY_VIEW; },
  glBlendFunc: (r, c, a) => { const s = c.state; s.blendSrcRgb = s.blendSrcA = u[a]; s.blendDstRgb = s.blendDstA = u[a + 1]; c.dirty |= DIRTY_BLEND; },
  glBlendFuncSeparate: (r, c, a) => { const s = c.state; s.blendSrcRgb = u[a]; s.blendDstRgb = u[a + 1]; s.blendSrcA = u[a + 2]; s.blendDstA = u[a + 3]; c.dirty |= DIRTY_BLEND; },
  glBlendEquation: (r, c, a) => { c.state.blendEqRgb = c.state.blendEqA = u[a]; c.dirty |= DIRTY_BLEND; },
  glBlendEquationSeparate: (r, c, a) => { c.state.blendEqRgb = u[a]; c.state.blendEqA = u[a + 1]; c.dirty |= DIRTY_BLEND; },
  glBlendColor: (r, c, a) => set(c, DIRTY_BLEND, { blendR: f[a], blendG: f[a + 1], blendB: f[a + 2], blendA: f[a + 3] }),
  glColorMask: (r, c, a) => set(c, DIRTY_MASK, { maskR: !!u[a], maskG: !!u[a + 1], maskB: !!u[a + 2], maskA: !!u[a + 3] }),
  glClearColor: (r, c, a) => { const s = c.state; s.clearR = f[a]; s.clearG = f[a + 1]; s.clearB = f[a + 2]; s.clearA = f[a + 3]; },
  glClearColorx: (r, c, a) => { const s = c.state; s.clearR = i[a] * FIXED; s.clearG = i[a + 1] * FIXED; s.clearB = i[a + 2] * FIXED; s.clearA = i[a + 3] * FIXED; },
  glClearDepthf: (r, c, a) => { c.state.clearDepth = f[a]; }, glClearDepthx: (r, c, a) => { c.state.clearDepth = i[a] * FIXED; },
  glClearStencil: (r, c, a) => { c.state.clearStencil = i[a]; },
  glDepthFunc: (r, c, a) => set(c, DIRTY_DEPTH, { depthFunc: u[a] }), glDepthMask: (r, c, a) => set(c, DIRTY_DEPTH, { depthMask: !!u[a] }),
  glDepthRangef: (r, c, a) => depthRange(r, c, f[a], f[a + 1]), glDepthRangex: (r, c, a) => depthRange(r, c, i[a] * FIXED, i[a + 1] * FIXED),
  glStencilFunc: (r, c, a) => stencilFaces(c, 0, { func: u[a], ref: i[a + 1], valueMask: u[a + 2] }),
  glStencilFuncSeparate: (r, c, a) => stencilFaces(c, u[a], { func: u[a + 1], ref: i[a + 2], valueMask: u[a + 3] }),
  glStencilMask: (r, c, a) => stencilFaces(c, 0, { writeMask: u[a] }), glStencilMaskSeparate: (r, c, a) => stencilFaces(c, u[a], { writeMask: u[a + 1] }),
  glStencilOp: (r, c, a) => stencilFaces(c, 0, { fail: u[a], zfail: u[a + 1], zpass: u[a + 2] }),
  glStencilOpSeparate: (r, c, a) => stencilFaces(c, u[a], { fail: u[a + 1], zfail: u[a + 2], zpass: u[a + 3] }),
  glCullFace: (r, c, a) => set(c, DIRTY_RASTER, { cullFace: u[a] }), glFrontFace: (r, c, a) => set(c, DIRTY_RASTER, { frontFace: u[a] }),
  glLineWidth: (r, c, a) => set(c, DIRTY_RASTER, { lineWidth: f[a] }), glLineWidthx: (r, c, a) => set(c, DIRTY_RASTER, { lineWidth: i[a] * FIXED }),
  glPolygonOffset: (r, c, a) => set(c, DIRTY_RASTER, { offsetFactor: f[a], offsetUnits: f[a + 1] }), glPolygonOffsetx: (r, c, a) => set(c, DIRTY_RASTER, { offsetFactor: i[a] * FIXED, offsetUnits: i[a + 1] * FIXED }),
  glSampleCoverage: (r, c, a) => set(c, DIRTY_RASTER, { coverage: f[a], coverageInvert: !!u[a + 1] }), glSampleCoveragex: (r, c, a) => set(c, DIRTY_RASTER, { coverage: i[a] * FIXED, coverageInvert: !!u[a + 1] }),
  glHint: () => {},

  // Shaders and programs
  glCreateShader(r, c, a) { if (u[a + 1] !== 0x8b31 && u[a + 1] !== 0x8b30) return error(c, ENUM); make(c.share.programs, u[a], () => new Shader(u[a + 1])); },
  glCreateProgram: (r, c, a) => void make(c.share.programs, u[a], () => new Program()),
  glShaderSource: (r, c, a) => { const s = shaderOf(c, u[a]); if (!s) return error(c, VALUE); s.source = (pointer(a + 1) ?? NULL_BYTES).slice(); },
  glCompileShader: (r, c, a) => { const s = shaderOf(c, u[a]); if (!s) return error(c, VALUE); s.compile(r); },
  glDeleteShader: (r, c, a) => { const s = shaderOf(c, u[a]); if (s && !s.deleted) { s.deleted = true; c.share.programs.delete(u[a]); s.release(r); } },
  glDeleteProgram: (r, c, a) => { const p = programOf(c, u[a]); if (p && !p.deleted) { p.deleted = true; c.share.programs.delete(u[a]); p.release(r); } },
  glAttachShader(r, c, a) {
    const p = programOf(c, u[a]), s = shaderOf(c, u[a + 1]);
    if (!p || !s) return error(c, VALUE);
    if (p.shaders.some((o) => o.type === s.type)) return error(c, OPERATION);
    p.shaders.push(s.retain());
  },
  glDetachShader(r, c, a) {
    const p = programOf(c, u[a]), s = shaderOf(c, u[a + 1]), at = p ? p.shaders.indexOf(s) : -1;
    if (at < 0) return error(c, p ? OPERATION : VALUE);
    p.shaders.splice(at, 1); s.release(r);
  },
  glBindAttribLocation: (r, c, a) => { const p = programOf(c, u[a]); if (!p || u[a + 1] >= ATTRIBS) return error(c, VALUE); p.bindings.set(text(a + 2), u[a + 1]); },
  glLinkProgram: (r, c, a) => { const p = programOf(c, u[a]); if (!p) return error(c, VALUE); p.link(r); },
  glUseProgram(r, c, a) {
    const p = u[a] ? programOf(c, u[a]) : null;
    if (u[a] && !p) return error(c, VALUE);
    if (p && !p.linked) return error(c, OPERATION);
    swap(r, c, 'program', p); c.programName = u[a];
  },
  glValidateProgram: () => {},
  glProgramParameteriEXT: (r, c, a) => { const p = programOf(c, u[a]); if (!p) return error(c, VALUE); if (u[a + 1] === 0x8258) p.separable = !!u[a + 2]; },
  glCreateShaderProgramvEXT(r, c, a) {
    const p = make(c.share.programs, u[a], () => new Program()), s = new Shader(u[a + 1]);
    s.source = (pointer(a + 2) ?? NULL_BYTES).slice(); s.compile(r);
    p.separable = true; p.shaders.push(s); p.link(r);
    if (!p.linked) p.log = s.log + p.log;
    p.shaders = []; s.release(r);
  },
  glBindProgramPipelineEXT: (r, c, a) => { swap(r, c, 'pipeline', u[a] ? make(c.pipelines, u[a], () => new Pipeline()) : null); c.pipelineName = u[a]; },
  glDeleteProgramPipelinesEXT: (r, c, a) => deleteEach(r, c.pipelines, a, (p) => { if (c.pipeline === p) { swap(r, c, 'pipeline', null); c.pipelineName = 0; } }),
  glUseProgramStagesEXT(r, c, a) {
    const pipe = make(c.pipelines, u[a], () => new Pipeline()), p = u[a + 2] ? programOf(c, u[a + 2]) : null;
    if (u[a + 2] && !p?.linked) return error(c, OPERATION);
    if (u[a + 1] & 1) pipe.set(r, 'vertex', p);
    if (u[a + 1] & 2) pipe.set(r, 'fragment', p);
  },
  glActiveShaderProgramEXT: (r, c, a) => make(c.pipelines, u[a], () => new Pipeline()).set(r, 'active', programOf(c, u[a + 1])),
  glValidateProgramPipelineEXT: () => {},
  glGetProgramPipelineivEXT(r, c, a) {
    const p = c.pipelines.get(u[a]);
    if (!p) return error(c, OPERATION);
    putInts(a + 2, [{ 0x8259: nameOf(c.share.programs, p.active), 0x8b31: nameOf(c.share.programs, p.vertex), 0x8b30: nameOf(c.share.programs, p.fragment), 0x8b83: 1 }[u[a + 1]] ?? 0]);
  },
  glGetProgramPipelineInfoLogEXT: (r, c, a) => void putString('', a + 2, a + 4),
  glGetShaderiv(r, c, a) {
    const s = shaderOf(c, u[a]);
    if (!s) return error(c, VALUE);
    const v = { 0x8b4f: s.type, 0x8b80: +s.deleted, 0x8b84: s.log.length && s.log.length + 1, 0x8b88: s.source.length && s.source.length + 1 }[u[a + 1]] ?? (u[a + 1] === 0x8b81 ? +s.ok(r) : undefined);
    return v === undefined ? error(c, ENUM) : putInts(a + 2, [v]);
  },
  glGetShaderInfoLog: (r, c, a) => { const s = shaderOf(c, u[a]); if (!s) return error(c, VALUE); s.ok(r); putString(s.log, a + 2, a + 4); },
  glGetShaderSource: (r, c, a) => { const s = shaderOf(c, u[a]); if (!s) return error(c, VALUE); putString(new TextDecoder().decode(s.source), a + 2, a + 4); },
  glGetShaderPrecisionFormat(r, c, a) {
    const float = u[a + 1] <= 0x8df2;
    putInts(a + 2, float ? [127, 127] : [31, 30]); putInts(a + 4, [float ? 23 : 0]);
  },
  glGetProgramiv(r, c, a) {
    const p = programOf(c, u[a]);
    if (!p) return error(c, VALUE);
    const l = p.linked, longest = (list) => list.reduce((m, x) => Math.max(m, x.name.length + 1), 0);
    const v = { 0x8b82: +!!l, 0x8b83: +!!l, 0x8b80: +p.deleted, 0x8b84: p.log.length && p.log.length + 1, 0x8b85: p.shaders.length, 0x8258: +p.separable,
      0x8b86: l?.active.length ?? 0, 0x8b87: longest(l?.active ?? []), 0x8b89: l?.attributes.length ?? 0, 0x8b8a: longest(l?.attributes ?? []) }[u[a + 1]];
    return v === undefined ? error(c, ENUM) : putInts(a + 2, [v]);
  },
  glGetProgramInfoLog: (r, c, a) => { const p = programOf(c, u[a]); if (!p) return error(c, VALUE); putString(p.log, a + 2, a + 4); },
  glGetAttachedShaders: (r, c, a) => { const p = programOf(c, u[a]); if (!p) return error(c, VALUE); putInts(a + 2, [p.shaders.length]); putInts(a + 4, p.shaders.map((s) => nameOf(c.share.programs, s))); },
  glGetActiveAttrib: (r, c, a) => active(c, a, programOf(c, u[a])?.linked?.attributes),
  glGetActiveUniform: (r, c, a) => active(c, a, programOf(c, u[a])?.linked?.active),
  glGetAttribLocation: (r, c, a) => { const p = programOf(c, u[a]); if (!p?.linked) { error(c, p ? OPERATION : VALUE); return -1; } const name = text(a + 1); return p.linked.attributes.find((x) => x.name === name)?.location ?? -1; },
  glGetUniformLocation: (r, c, a) => { const p = programOf(c, u[a]); if (!p?.linked) { error(c, p ? OPERATION : VALUE); return -1; } return p.linked.byName.get(text(a + 1)) ?? -1; },
  glGetUniformfv: (r, c, a) => getUniform(r, c, a, putFloats), glGetUniformiv: (r, c, a) => getUniform(r, c, a, putInts),

  // Synchronisation, queries and state queries
  glFlush: (r) => r.gl.flush(), glFinish: (r) => r.gl.flush(),
  glFenceSync: (r, c, a) => void c.share.syncs.add(u[a]), glDeleteSync: (r, c, a) => void c.share.syncs.delete(u[a]),
  // Commands run in order on one GPU queue and the CPU sees results only through explicit reads, so a fence that
  // has been executed here is signalled as far as the guest can observe.
  glClientWaitSync: (r, c, a) => (c.share.syncs.has(u[a]) ? 0x911a : (error(c, VALUE), 0x911d)), glWaitSync: () => {},
  glGetSynciv: (r, c, a) => { putInts(a + 3, [1]); putInts(a + 5, [{ 0x9112: 0x9116, 0x9113: 0x9117, 0x9114: 0x9119, 0x9115: 0 }[u[a + 1]] ?? 0]); },
  glSetFenceAPPLE: (r, c, a) => void c.share.syncs.add(u[a]), glTestFenceAPPLE: () => 1, glFinishFenceAPPLE: () => 0, glTestObjectAPPLE: () => 1, glFinishObjectAPPLE: () => 0,
  glDeleteFencesAPPLE: (r, c, a) => { for (const n of names(a)) c.share.syncs.delete(n); },
  glBeginQuery(r, c, a) {
    if (c.query || (u[a] !== 0x8c2f && u[a] !== 0x8d6a)) return error(c, c.query ? OPERATION : ENUM);
    const q = make(c.share.queries, u[a + 1], () => new Query(c));
    q.context = c; swap(r, c, 'query', q); q.begin(r, u[a]);
  },
  glEndQuery: (r, c) => { if (!c.query) return error(c, OPERATION); c.query.end(r); swap(r, c, 'query', null); r.gl.flush(); },
  glDeleteQueries: (r, c, a) => deleteEach(r, c.share.queries, a, (q) => { if (c.query === q) { q.end(r); swap(r, c, 'query', null); } }),
  glGetQueryiv: (r, c, a) => putInts(a + 2, [u[a + 1] === 0x8865 ? nameOf(c.share.queries, c.query) : 0]),
  glGetQueryObjectuiv(r, c, a) {
    const q = c.share.queries.get(u[a]), to = at(a + 2) >>> 2, room = size(a + 2);
    if (!q || q.active) return error(c, OPERATION);
    if (u[a + 1] === 0x8867) return putInts(a + 2, [+q.poll(r)]);
    // The record may be gone when the answer arrives, but the output buffer stays until then.
    return later((r2) => { if (!q.poll(r2)) return undefined; if (room >= 4) u[to] = q.value; return 0; });
  },
  glGetError: (r, c) => { const code = c.error; c.error = 0; return code; },
  glGetIntegerv: getter((a, v) => putInts(a, Array.from(v, Math.round))), glGetFloatv: getter(putFloats), glGetFixedv: getter((a, v) => putFloats(a, v, true)),
  glGetBooleanv: getter((a, v) => { const out = pointer(a) ?? NULL_BYTES; for (let k = 0; k < Math.min(v.length, out.length); k++) out[k] = +!!v[k]; }),
  glGetInteger64v: getter((a, v) => { const out = []; for (const x of v) out.push(Math.round(x), x < 0 ? -1 : 0); putInts(a, out); }),
  glGetString: (r, c, a) => { const s = getString(r, c, u[a]); return s === null ? error(c, ENUM) : putString(s, null, a + 1); },
  glInsertEventMarkerEXT: () => {}, glPushGroupMarkerEXT: () => {}, glPopGroupMarkerEXT: () => {}, glReleaseShaderCompiler: () => {},
  // Labels are kept only for debugging, short, and with their object, so that they die with it.
  glLabelObjectEXT(r, c, a) { const o = r.hooks.keepLabels ? labelled(c, u[a], u[a + 1]) : null; if (o) o.label = text(a + 3, MAX_LABEL); },
  glGetObjectLabelEXT: (r, c, a) => { putString(labelled(c, u[a], u[a + 1])?.label ?? '', a + 3, a + 5); },

  // ES 1.1
  glMatrixMode: es1((ff, a, c) => { if ((u[a] < 0x1700 || u[a] > 0x1702) && u[a] !== 0x8840) return error(c, ENUM); ff.mode = u[a]; }),
  glLoadIdentity: es1((ff) => ff.load(IDENTITY)),
  glLoadMatrixf: es1((ff, a) => ff.load(vector(a, 16))), glLoadMatrixx: es1((ff, a) => ff.load(vector(a, 16, true))),
  glMultMatrixf: es1((ff, a) => ff.mult(vector(a, 16))), glMultMatrixx: es1((ff, a) => ff.mult(vector(a, 16, true))),
  glPushMatrix: es1((ff, a, c) => error(c, ff.push())), glPopMatrix: es1((ff, a, c) => error(c, ff.pop())),
  glRotatef: es1((ff, a) => ff.rotate(f[a], f[a + 1], f[a + 2], f[a + 3])), glRotatex: es1((ff, a) => ff.rotate(i[a] * FIXED, i[a + 1] * FIXED, i[a + 2] * FIXED, i[a + 3] * FIXED)),
  glTranslatef: es1((ff, a) => ff.translate(f[a], f[a + 1], f[a + 2])), glTranslatex: es1((ff, a) => ff.translate(i[a] * FIXED, i[a + 1] * FIXED, i[a + 2] * FIXED)),
  glScalef: es1((ff, a) => ff.scale(f[a], f[a + 1], f[a + 2])), glScalex: es1((ff, a) => ff.scale(i[a] * FIXED, i[a + 1] * FIXED, i[a + 2] * FIXED)),
  glOrthof: es1((ff, a, c) => error(c, ff.ortho(...f.subarray(a, a + 6)))), glOrthox: es1((ff, a, c) => error(c, ff.ortho(...Array.from(i.subarray(a, a + 6), (x) => x * FIXED)))),
  glFrustumf: es1((ff, a, c) => error(c, ff.frustum(...f.subarray(a, a + 6)))), glFrustumx: es1((ff, a, c) => error(c, ff.frustum(...Array.from(i.subarray(a, a + 6), (x) => x * FIXED)))),
  glCurrentPaletteMatrixOES: es1((ff, a, c) => { if (u[a] >= MAX_PALETTE) return error(c, VALUE); ff.palette = u[a]; }),
  glLoadPaletteFromModelViewMatrixOES: es1((ff) => { ff.paletteMatrices[ff.palette].set(ff.modelview.top); ff.paletteSerial++; }),
  glColor4f: es1((ff, a) => ff.color.set(f.subarray(a, a + 4))), glColor4ub: es1((ff, a) => { for (let k = 0; k < 4; k++) ff.color[k] = (u[a + k] & 255) / 255; }),
  glColor4x: es1((ff, a) => { for (let k = 0; k < 4; k++) ff.color[k] = i[a + k] * FIXED; }),
  glNormal3f: es1((ff, a) => ff.normal.set(f.subarray(a, a + 3))), glNormal3x: es1((ff, a) => { for (let k = 0; k < 3; k++) ff.normal[k] = i[a + k] * FIXED; }),
  glMultiTexCoord4f: es1((ff, a, c) => { const e = ff.env[u[a] - 0x84c0]; if (!e) return error(c, ENUM); e.coord.set(f.subarray(a + 1, a + 5)); }),
  glMultiTexCoord4x: es1((ff, a, c) => { const e = ff.env[u[a] - 0x84c0]; if (!e) return error(c, ENUM); for (let k = 0; k < 4; k++) e.coord[k] = i[a + 1 + k] * FIXED; }),
  glClientActiveTexture: es1((ff, a, c) => { const n = u[a] - 0x84c0; if (n < 0 || n >= MAX_TEXTURES) return error(c, ENUM); ff.clientUnit = n; }),
  glEnableClientState: (r, c, a) => clientState(r, c, u[a], true), glDisableClientState: (r, c, a) => clientState(r, c, u[a], false),
  glVertexPointer: pointer1(SLOT_POSITION), glColorPointer: pointer1(SLOT_COLOR), glMatrixIndexPointerOES: pointer1(SLOT_MATRIX), glWeightPointerOES: pointer1(SLOT_WEIGHT),
  glTexCoordPointer: es1((ff, a, c, r) => pointer1(SLOT_TEXTURE + ff.clientUnit)(r, c, a)),
  glNormalPointer: (r, c, a) => arrayPointer(r, c, SLOT_NORMAL, 3, u[a], fixedNorm(SLOT_NORMAL, u[a]), i[a + 1], a + 2),
  glPointSizePointerOES: (r, c, a) => arrayPointer(r, c, SLOT_POINT, 1, u[a], false, i[a + 1], a + 2),
  glShadeModel: lit((ff, a) => { ff.flat = u[a] === 0x1d00; }), glLogicOp: es1((ff, a) => { ff.logicOp = u[a]; }),
  glAlphaFunc: lit((ff, a) => { ff.alphaFunc = u[a]; ff.alphaRef = Math.min(1, Math.max(0, f[a + 1])); }), glAlphaFuncx: lit((ff, a) => { ff.alphaFunc = u[a]; ff.alphaRef = Math.min(1, Math.max(0, i[a + 1] * FIXED)); }),
  glLightf: lit((ff, a, c) => light(ff, c, u[a], u[a + 1], four(f[a + 2]))), glLightx: lit((ff, a, c) => light(ff, c, u[a], u[a + 1], four(i[a + 2] * FIXED))),
  glLightfv: lit((ff, a, c) => light(ff, c, u[a], u[a + 1], vector(a + 2, 4))), glLightxv: lit((ff, a, c) => light(ff, c, u[a], u[a + 1], vector(a + 2, 4, true))),
  glMaterialf: lit((ff, a, c) => material(ff, c, u[a + 1], four(f[a + 2]))), glMaterialx: lit((ff, a, c) => material(ff, c, u[a + 1], four(i[a + 2] * FIXED))),
  glMaterialfv: lit((ff, a, c) => material(ff, c, u[a + 1], vector(a + 2, 4))), glMaterialxv: lit((ff, a, c) => material(ff, c, u[a + 1], vector(a + 2, 4, true))),
  glLightModelf: lit((ff, a, c) => lightModel(ff, c, u[a], four(f[a + 1]))), glLightModelx: lit((ff, a, c) => lightModel(ff, c, u[a], four(i[a + 1]))),
  glLightModelfv: lit((ff, a, c) => lightModel(ff, c, u[a], vector(a + 1, 4))), glLightModelxv: lit((ff, a, c) => lightModel(ff, c, u[a], vector(a + 1, 4, true))),
  glFogf: lit((ff, a, c) => fog(ff, c, u[a], [f[a + 1]])), glFogx: lit((ff, a, c) => fog(ff, c, u[a], [fixedScalar(u[a], a + 1)])),
  glFogfv: lit((ff, a, c) => fog(ff, c, u[a], vector(a + 1, 4))), glFogxv: lit((ff, a, c) => fog(ff, c, u[a], fixedVector(u[a], a + 1, 4))),
  glPointSize: es1((ff, a) => { ff.pointSize = f[a]; }), glPointSizex: es1((ff, a) => { ff.pointSize = i[a] * FIXED; }),
  glPointParameterf: lit((ff, a, c) => pointParameter(ff, c, u[a], four(f[a + 1]))), glPointParameterx: lit((ff, a, c) => pointParameter(ff, c, u[a], four(i[a + 1] * FIXED))),
  glPointParameterfv: lit((ff, a, c) => pointParameter(ff, c, u[a], vector(a + 1, 4))), glPointParameterxv: lit((ff, a, c) => pointParameter(ff, c, u[a], vector(a + 1, 4, true))),
  glTexEnvf: lit((ff, a, c) => texEnv(ff, c, u[a], u[a + 1], [f[a + 2]])), glTexEnvi: lit((ff, a, c) => texEnv(ff, c, u[a], u[a + 1], [i[a + 2]])),
  glTexEnvx: lit((ff, a, c) => texEnv(ff, c, u[a], u[a + 1], [fixedScalar(u[a + 1], a + 2)])),
  glTexEnvfv: lit((ff, a, c) => texEnv(ff, c, u[a], u[a + 1], vector(a + 2, 4))), glTexEnvxv: lit((ff, a, c) => texEnv(ff, c, u[a], u[a + 1], fixedVector(u[a + 1], a + 2, 4))),
  glTexEnviv: lit((ff, a, c) => { const v = integers(a + 2, 4); return texEnv(ff, c, u[a], u[a + 1], u[a + 1] === 0x2201 ? v.map((x) => x / 0x7fffffff) : v); }),
  glClipPlanef: lit((ff, a, c) => clipPlane(ff, c, u[a], vector(a + 1, 4))), glClipPlanex: lit((ff, a, c) => clipPlane(ff, c, u[a], vector(a + 1, 4, true))),
  glGetClipPlanef: es1((ff, a, c) => { const p = ff.clip[u[a] - 0x3000]; return p ? putFloats(a + 1, p.plane) : error(c, ENUM); }),
  glGetClipPlanex: es1((ff, a, c) => { const p = ff.clip[u[a] - 0x3000]; return p ? putFloats(a + 1, p.plane, true) : error(c, ENUM); }),
  glGetLightfv: es1((ff, a, c) => { const l = ff.lights[u[a] - 0x4000], v = l && lightField(l, u[a + 1]); return v ? putFloats(a + 2, v) : error(c, ENUM); }),
  glGetLightxv: es1((ff, a, c) => { const l = ff.lights[u[a] - 0x4000], v = l && lightField(l, u[a + 1]); return v ? putFloats(a + 2, v, true) : error(c, ENUM); }),
  glGetMaterialfv: es1((ff, a, c) => { const v = materialField(ff, u[a + 1]); return v ? putFloats(a + 2, v) : error(c, ENUM); }),
  glGetMaterialxv: es1((ff, a, c) => { const v = materialField(ff, u[a + 1]); return v ? putFloats(a + 2, v, true) : error(c, ENUM); }),
  glGetTexEnvfv: es1((ff, a, c) => { const v = texEnvField(ff, u[a], u[a + 1]); return v ? putFloats(a + 2, v) : error(c, ENUM); }),
  glGetTexEnviv: es1((ff, a, c) => { const v = texEnvField(ff, u[a], u[a + 1]); return v ? putInts(a + 2, u[a + 1] === 0x2201 ? Array.from(v, (x) => x * 0x7fffffff) : v) : error(c, ENUM); }),
  glGetTexEnvxv: es1((ff, a, c) => { const v = texEnvField(ff, u[a], u[a + 1]); return v ? putFixed(u[a + 1])(a + 2, v) : error(c, ENUM); }),
  glDrawTexfOES: (r, c, a) => drawTex(r, c, f[a], f[a + 1], f[a + 2], f[a + 3], f[a + 4]), glDrawTexfvOES: (r, c, a) => drawTex(r, c, ...vector(a, 5)),
  glDrawTexiOES: (r, c, a) => drawTex(r, c, i[a], i[a + 1], i[a + 2], i[a + 3], i[a + 4]), glDrawTexivOES: (r, c, a) => drawTex(r, c, ...integers(a, 5)),
  glDrawTexsOES: (r, c, a) => drawTex(r, c, i[a], i[a + 1], i[a + 2], i[a + 3], i[a + 4]), glDrawTexsvOES: (r, c, a) => { const p = pointer(a); if (!p || p.length < 10) return error(c, VALUE); const v = new DataView(p.buffer, p.byteOffset, 10); return drawTex(r, c, ...[0, 2, 4, 6, 8].map((o) => v.getInt16(o, true))); },
  glDrawTexxOES: (r, c, a) => drawTex(r, c, ...Array.from(i.subarray(a, a + 5), (x) => x * FIXED)), glDrawTexxvOES: (r, c, a) => drawTex(r, c, ...vector(a, 5, true)),
};

// Uniform and attribute families
const KINDS = [['f', 0], ['i', 1], ['ui', 2]];
const view = (kind) => (kind === 0 ? f : kind === 1 ? i : u);
for (let n = 1; n <= 4; n++) {
  for (const [letter, kind] of KINDS) {
    const one = (p, r, c, a) => (p ? error(c, p.uniform(r, i[a], kind, n, view(kind), a + 1, n)) : error(c, OPERATION));
    // count, pointer, length: never read more than the payload holds.
    const many = (p, r, c, a) => (p ? error(c, p.uniform(r, i[a], kind, n, view(kind), at(a + 2) >>> 2, Math.min(u[a + 1] * n, size(a + 2) >>> 2))) : error(c, OPERATION));
    on[`glUniform${n}${letter}`] = (r, c, a) => one(current(c), r, c, a);
    on[`glUniform${n}${letter}v`] = (r, c, a) => many(current(c), r, c, a);
    on[`glProgramUniform${n}${letter}EXT`] = (r, c, a) => one(programOf(c, u[a]), r, c, a + 1);
    on[`glProgramUniform${n}${letter}vEXT`] = (r, c, a) => many(programOf(c, u[a]), r, c, a + 1);
  }
  on[`glVertexAttrib${n}f`] = (r, c, a) => attribValue(c, u[a], f, a + 1, n);
  on[`glVertexAttrib${n}fv`] = (r, c, a) => (size(a + 1) >= n * 4 ? attribValue(c, u[a], f, at(a + 1) >>> 2, n) : error(c, VALUE));
}
for (const [name, count] of [['2', 4], ['3', 9], ['4', 16], ['2x3', 6], ['2x4', 8], ['3x2', 6], ['3x4', 12], ['4x2', 8], ['4x3', 12]]) {
  const call = `uniformMatrix${name}fv`;
  const apply = (p, r, c, a) => (p ? error(c, p.matrix(r, i[a], call, !!u[a + 2], f, at(a + 3) >>> 2, Math.min(u[a + 1] * count, size(a + 3) >>> 2))) : error(c, OPERATION));
  on[`glUniformMatrix${name}fv`] = (r, c, a) => apply(current(c), r, c, a);
  on[`glProgramUniformMatrix${name}fvEXT`] = (r, c, a) => apply(programOf(c, u[a]), r, c, a + 1);
}
for (const [kind, map] of [['Buffer', 'buffers'], ['Texture', 'textures'], ['Renderbuffer', 'renderbuffers'], ['Query', 'queries']]) on[`glIs${kind}`] = (r, c, a) => +c.share[map].has(u[a]);
for (const [kind, map] of [['Framebuffer', 'framebuffers'], ['VertexArray', 'vaos'], ['ProgramPipeline', 'pipelines']]) on[`glIs${kind}`] = (r, c, a) => +c[map].has(u[a]);
on.glGetQueryObjectivEXT = on.glGetQueryObjectuiv;
on.glIsShader = (r, c, a) => +!!shaderOf(c, u[a]); on.glIsProgram = (r, c, a) => +!!programOf(c, u[a]);
on.glIsSync = on.glIsFenceAPPLE = (r, c, a) => +c.share.syncs.has(u[a]);
// The guest library chooses names; objects come into being when they are first bound.
for (const kind of ['Buffers', 'Textures', 'Renderbuffers', 'Framebuffers', 'VertexArrays', 'Queries', 'ProgramPipelinesEXT', 'FencesAPPLE']) on[`glGen${kind}`] = () => {};

function labelled(c, type, name) {
  switch (type) {
    case 0x1702: return c.share.textures.get(name); case 0x9151: return c.share.buffers.get(name); case 0x8d41: return c.share.renderbuffers.get(name);
    case 0x8b48: return shaderOf(c, name); case 0x8b40: return programOf(c, name); case 0x9153: return c.share.queries.get(name);
    case 0x8d40: return c.framebuffers.get(name); case 0x9154: return c.vaos.get(name); case 0x8a4f: return c.pipelines.get(name); default: return null;
  }
}
function attribValue(c, index, from, at, n) {
  if (index >= ATTRIBS) return error(c, VALUE);
  const g = c.generic, o = index * 4;
  g[o] = from[at]; g[o + 1] = n > 1 ? from[at + 1] : 0; g[o + 2] = n > 2 ? from[at + 2] : 0; g[o + 3] = n > 3 ? from[at + 3] : 1;
}
function getAttrib(c, a, put) {
  const v = c.vao.attribs[u[a]];
  if (!v) return error(c, VALUE);
  const o = u[a] * 4, x = { 0x8622: +v.enabled, 0x8623: v.size, 0x8624: v.stride, 0x8625: v.type, 0x886a: +v.norm, 0x889f: nameOf(c.share.buffers, v.buffer), 0x88fe: v.divisor }[u[a + 1]];
  if (u[a + 1] === 0x8626) return put(a + 2, c.generic.subarray(o, o + 4));
  return x === undefined ? error(c, ENUM) : put(a + 2, [x]);
}
function active(c, a, list) {
  const x = list?.[u[a + 1]];
  if (!x) return error(c, VALUE);
  putString(x.name, a + 3, a + 9); putInts(a + 5, [x.size]); putInts(a + 7, [x.type]);
}
function getUniform(r, c, a, put) {
  const l = programOf(c, u[a])?.linked, x = l?.uniforms[i[a + 1]];
  if (!x) return error(c, OPERATION);
  const v = r.gl.getUniform(l.gl, x.loc);
  put(a + 2, typeof v === 'object' ? Array.from(v, Number) : [Number(v)]);
}
function depthRange(r, c, near, far) {
  if (near > far) { r.report('a reversed depth range is not supported by WebGL2'); return; }
  set(c, DIRTY_DEPTH, { depthNear: near, depthFar: far });
}
function clipPlane(ff, c, id, v) { const p = ff.clip[id - 0x3000]; if (!p) return error(c, ENUM); ff.setClipPlane(p, v); }
function storage(r, c, samples, internal, w, h) {
  const rb = c.renderbuffer, fmt = renderbufferFormat(internal);
  if (!fmt) { r.report(`renderbuffer format ${internal.toString(16)} is not supported`); return error(c, ENUM); }
  if (!rb) return error(c, OPERATION);
  if (w < 0 || h < 0 || samples < 0 || w > r.maxTexture || h > r.maxTexture) return error(c, VALUE);
  rb.storage(r, fmt, internal, w, h, samples);
}
function later(ready) { pending.push({ ready, slot: 0 }); return LATER; }

/** Handler for an operation name; ES 3 names share the handler of the extension they came from. */
export function handlerFor(name) {
  if (on[name]) return on[name];
  const base = name.replace(/(OES|EXT|APPLE)$/, '');
  return on[base] ?? on[`${base}OES`] ?? on[`${base}EXT`] ?? on[`${base}APPLE`] ?? null;
}

const STATE = 0x1c, HEAD = 0x40, TAIL = 0x80, PADDING = 0xffff, HEADER = 6;
const SUCCEEDED = 2, FAILED = 3;

/** For every operation, 1 for each argument word that is the first of a pointer and 2 for its length; null for a line that is only a name. */
export function argumentShapes(opsText) {
  return opsText.split('\n').filter(Boolean).map((line) => {
    const letters = line.split(' ')[1];
    return letters === undefined ? null : Uint8Array.from([...letters.replace('-', '')].flatMap((l) => (l === '<' || l === '>' ? [1, 2] : l === 'h' ? [0, 0] : [0])));
  });
}
/** Points the handlers at a ring's memory and at one record. */
export function bind(views, words, start) { [u, i, f, heap] = views; shape = words; first = start; }

/** Consumer side of the command ring. */
export class Commands {
  /** `opsText` is guest/gles/ops.txt; `base` the arena's address in `buffer`. */
  constructor(renderer, opsText, buffer, base) {
    this.r = renderer;
    this.names = opsText.split('\n').filter(Boolean).map((l) => l.split(' ')[0]);
    this.handlers = this.names.map(handlerFor);
    this.shapes = argumentShapes(opsText);
    this.base = base; this.buffer = buffer;
    const head = new Uint32Array(buffer, base, 16);
    if (head[0] !== 0x4732344e || head[1] !== 1) throw new Error('The GL command ring has an unknown layout.');
    const capacity = head[2], ring = head[3];
    if (!capacity || capacity & (capacity - 1) || ring % 4) throw new Error('The GL command ring is damaged.');
    this.mask = capacity - 1; this.ring = ring / 4;
    this.length = ring + capacity * 4;
    this.words = new Int32Array(buffer, base, this.length / 4);
    this.unsigned = new Uint32Array(buffer, base, this.length / 4);
    this.floats = new Float32Array(buffer, base, this.length / 4);
    this.heap = new Uint8Array(buffer, base, this.length);
    this.tail = Atomics.load(this.words, TAIL / 4) >>> 0;
    this.counts = new Uint32Array(this.names.length); this.refused = new Uint32Array(this.names.length); this.total = 0;
    Atomics.store(this.words, STATE / 4, 1);
  }
  empty() { return (Atomics.load(this.words, HEAD / 4) >>> 0) === this.tail; }
  /** Sleeps until there is a command or `ms` have passed. */
  wait(ms) { Atomics.wait(this.words, HEAD / 4, this.tail | 0, ms); }
  /** Promise version for browsers with Atomics.waitAsync; null otherwise. */
  waitAsync(ms) {
    if (!Atomics.waitAsync) return null;
    const w = Atomics.waitAsync(this.words, HEAD / 4, this.tail | 0, ms);
    return w.async ? w.value : Promise.resolve();
  }
  get hasPending() { return pending.length > 0; }
  /** Executes queued records for at most about `budget` milliseconds. Returns true if records remain. */
  run(budget) {
    u = this.unsigned; i = this.words; f = this.floats; heap = this.heap;
    const until = performance.now() + budget, r = this.r;
    let count = 0, head = Atomics.load(this.words, HEAD / 4) >>> 0;
    while (this.tail !== head) {
      const at = this.ring + (this.tail & this.mask), size = u[at];
      if (size < 2 || size & 1 || (this.tail & this.mask) + size > this.mask + 1 || size > ((head - this.tail) >>> 0)) throw new Error('The GL command ring is damaged.');
      if (u[at + 1] !== PADDING) this.execute(at);
      this.tail = (this.tail + size) >>> 0;
      if ((++count & 15) === 0) {
        this.publish();
        if (performance.now() > until) break;
      }
      if (this.tail === head) head = Atomics.load(this.words, HEAD / 4) >>> 0;
    }
    this.publish();
    this.settle();
    r.idle();
    return this.tail !== head;
  }
  publish() {
    if (this.published === this.tail) return;
    this.published = this.tail;
    Atomics.store(this.words, TAIL / 4, this.tail | 0); Atomics.notify(this.words, TAIL / 4);
  }
  execute(at) {
    const r = this.r, op = u[at + 1], id = u[at + 2], slot = u[at + 4], n = u[at + 5], a = at + HEADER, name = this.names[op];
    let result;
    this.total++;
    if (op < this.counts.length) this.counts[op]++;
    if (name === 'n42ContextCreate') { r.createContext(id, u[a], u[a + 1]); this.answer(slot, 0); return; }
    if (name === 'n42ContextDestroy') { r.destroyContext(id); this.answer(slot, 0); return; }
    const handler = this.handlers[op], c = r.contexts.get(id) ?? null;
    if (!handler || (!c && !name.startsWith('n42'))) {
      r.report(handler ? `${name} without a context` : `${name ?? op} is not supported`);
      if (!handler) c?.fail(OPERATION);
      result = FAIL;
    } else {
      shape = this.shapes[op]; first = a;
      try { result = handler(r, c, a, n); } catch (e) { r.report(`${name}: ${e.message}`); result = FAIL; }
    }
    if (result === FAIL && op < this.refused.length) this.refused[op]++;
    if (!slot) { if (result === LATER) pending.pop(); return; }
    if (result === LATER) pending[pending.length - 1].slot = slot;
    else this.answer(slot, result);
  }
  /** What the guest has asked for so far, for diagnosis: calls by name, those refused, unanswered calls, messages. */
  report() {
    const list = (counts) => Object.fromEntries(this.names.map((n, k) => [n, counts[k]]).filter(([, n]) => n).sort((a, b) => b[1] - a[1]));
    return { total: this.total, unanswered: pending.length, ops: list(this.counts), refused: list(this.refused), messages: [...this.r.messages].map(([text, n]) => (n > 1 ? `${text} (${n} times)` : text)) };
  }
  answer(slot, result) {
    if (!slot) return;
    this.words[slot / 4 + 1] = typeof result === 'number' ? result : 0;
    Atomics.store(this.words, slot / 4, result === FAIL ? FAILED : SUCCEEDED); Atomics.notify(this.words, slot / 4);
  }
  /** Answers calls whose results have arrived. */
  settle() {
    for (let k = 0; k < pending.length;) {
      const value = pending[k].ready(this.r);
      if (value === undefined) { k++; continue; }
      this.answer(pending[k].slot, value); pending.splice(k, 1);
    }
  }
  /** Tells the vCPUs that no more answers will come. */
  fail() {
    Atomics.store(this.words, STATE / 4, 2);
    const count = this.unsigned[4], first = this.unsigned[5], step = this.unsigned[6];
    for (let k = 0; k < count; k++) Atomics.notify(this.words, (first + k * step) / 4);
    pending.length = 0;
  }
}
