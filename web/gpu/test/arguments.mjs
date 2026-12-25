// Checks every handler of commands.js against the argument letters in guest/gles/ops.txt, without a browser.
// Each operation runs many times on a stand-in WebGL with traced argument words. Failures: a pointer word that is read
// as a number, a number that is used as a pointer (the handler throws), and a pointer that no run ever looked at.
// Usage: node web/gpu/test/arguments.mjs [--unread]     --unread also lists numbers that are never read.
import { readFileSync } from 'node:fs';
import { argumentShapes, bind, handlerFor } from '../commands.js';
import { Renderer } from '../renderer.js';

const ops = readFileSync(new URL('../../../guest/gles/ops.txt', import.meta.url), 'utf8').trim();
const RUNS = 1500, FIRST = 64, DATA = 256, WORDS = 4096;
/** Operations that ignore their pointer on purpose: markers, and names that the guest library chose itself. */
const IGNORED = /^gl(InsertEventMarker|PushGroupMarker|Gen(?!erate))/;
/** Valid arguments for operations that random ones rarely satisfy; pointers are filled in. */
const EXAMPLES = {
  glTexImage2D: [0x0de1, 0, 0x1908, 1, 1, 0, 0x1908, 0x1401], glTexSubImage2D: [0x0de1, 0, 0, 0, 1, 1, 0x1908, 0x1401], glGetBufferParameteriv: [0x8892, 0x8764], glGetLightfv: [0x4000, 0x1200], glGetLightxv: [0x4000, 0x1200],
  glGetFramebufferAttachmentParameteriv: [0x8d40, 0x8ce0, 0x8cd0], glGetFramebufferAttachmentParameterivOES: [0x8d40, 0x8ce0, 0x8cd0], glGetProgramPipelineivEXT: [1, 0x8259],
};

let seed = 1;
const random = (n) => (seed = Math.imul(seed, 1103515245) + 12345 >>> 0) / 2 ** 32 * n | 0;
// Values that make handlers take their branches: every number that the source compares with, and small ones.
const source = readFileSync(new URL('../commands.js', import.meta.url), 'utf8') + readFileSync(new URL('../limits.js', import.meta.url), 'utf8');
const pool = [...new Set(source.match(/0x[0-9a-f]+/g).map(Number))];
const value = () => (random(3) ? random(4) : pool[random(pool.length)]);

const info = { name: 'x', type: 0x8b52, size: 1 };
const gl = new Proxy({ drawingBufferWidth: 8, drawingBufferHeight: 8, getParameter: () => 32, getError: () => 0, getShaderInfoLog: () => '', getProgramInfoLog: () => '',
  getActiveUniform: () => info, getActiveAttrib: () => info, getAttribLocation: () => 0, getProgramParameter: () => 1, getShaderParameter: () => true, getUniform: () => new Float32Array(4) },
{ get: (t, k) => t[k] ?? (() => ({})) });

const lines = ops.split('\n').map((l) => l.split(' ')), shapes = argumentShapes(ops), problems = [], unread = [];
const buffer = new ArrayBuffer(WORDS * 4), u = new Uint32Array(buffer), i = new Int32Array(buffer), f = new Float32Array(buffer), heap = new Uint8Array(buffer);
lines.forEach(([name, , mode], op) => {
  const handler = handlerFor(name), shape = shapes[op], read = new Uint8Array(shape.length);
  if (!handler || mode === 'local') return;
  const complain = (text) => { const p = `${name}: ${text}`; if (!problems.includes(p)) problems.push(p); };
  const note = (k) => {
    if (!(k >= 0 && k < shape.length)) return;
    read[k] = 1;
    // `at` and `size` in commands.js are the only places that may read a pointer's words.
    if (shape[k] && !/^\s*at (?:at|size) /m.test(new Error().stack.split('\n').slice(3, 5).join('\n'))) complain(`word ${k} belongs to a pointer but is read as a number`);
  };
  const traced = (view) => new Proxy(view, { get(t, k) {
    if (typeof k === 'string' && k >= '0' && k <= ':') { note(k - FIRST); return t[k]; }
    if (k === 'subarray') return (from, to) => { for (let w = from; w < to && from >= FIRST && from < FIRST + shape.length; w++) note(w - FIRST); return t.subarray(from, to); };
    const v = t[k]; return typeof v === 'function' ? v.bind(t) : v;
  }, set(t, k, v) { t[k] = v; return true; } });
  const views = [traced(u), traced(i), traced(f), heap];
  for (const api of [1, 2]) {
    const r = new Renderer(gl, { keepLabels: true, decodeTexture: (_, w, h) => new Uint8Array(Math.max(0, w * h * 4)) });
    const c = r.createContext(1, api, 1);
    const call = (which, words, on, letters) => { u.set(words, FIRST); bind(on, letters, FIRST); return handlerFor(which)(r, c, FIRST, words.length); };
    // Something bound under small names, so that handlers get past their first lookup.
    const plain = [u, i, f, heap], setup = (which, ...words) => call(which, words, plain, shapes[lines.findIndex((l) => l[0] === which)]);
    const prepare = () => {
      u.fill(1, DATA, DATA + 64);
      setup('glBindTexture', 0x0de1, 1); setup('glBindBuffer', 0x8892, 1); setup('glBindBuffer', 0x8893, 2); setup('glBufferData', 0x8892, 256, 0, 0, 0x88e4); setup('glBufferData', 0x8893, 256, 0, 0, 0x88e4);
      setup('glCreateShader', 1, 0x8b31); setup('glCreateShader', 2, 0x8b30); setup('glCreateProgram', 3); for (const s of [1, 2]) { setup('glCompileShader', s); setup('glAttachShader', 3, s); } setup('glLinkProgram', 3); setup('glUseProgram', 3);
      setup('glTexImage2D', 0x0de1, 0, 0x1908, 1, 1, 0, 0x1908, 0x1401, 0, 0); setup('glBindRenderbuffer', 0x8d41, 1); setup('glRenderbufferStorage', 0x8d41, 0x8058, 1, 1); setup('glBindFramebuffer', 0x8d40, 1); setup('glFramebufferTexture2D', 0x8d40, 0x8ce0, 0x0de1, 1, 0);
      setup('glBindProgramPipelineEXT', 1); setup('glBeginQuery', 0x8c2f, 1); setup('glEndQuery', 0x8c2f);
    };
    for (let k = 0; k < RUNS; k++) {
      if (k % 200 === 0) prepare();
      const words = [...shape].map((s) => (s === 1 ? DATA * 4 : s === 2 ? 64 : value()));
      if (k === 0) EXAMPLES[name]?.forEach((v, n) => { words[n] = v; });
      u.fill(value(), DATA, DATA + 16);
      try { call(name, words, views, shape); } catch (e) { if (/is not a pointer/.test(e.message)) complain(e.message); }
    }
  }
  shape.forEach((s, k) => {
    if (read[k]) return;
    if (s !== 1) { if (!s) unread.push(`${name} ${k}`); } else if (!IGNORED.test(name)) complain(`pointer at word ${k} is never read`);
  });
});
if (process.argv.includes('--unread')) console.log(`numbers never read: ${unread.join(', ')}`);
console.log(problems.length ? problems.join('\n') : `every pointer of ${lines.filter(([n, , m]) => m !== 'local' && handlerFor(n)).length} operations is read where ops.txt puts it`);
process.exit(problems.length ? 1 : 0);
