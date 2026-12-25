// Plays the part of the vCPUs: encodes calls into a command ring as docs/gles-protocol.md describes.
import { Commands } from '../commands.js';
import { Renderer } from '../renderer.js';

/** Operations whose ring record differs from the guest's call. */
const IN_RING = { n42SharegroupCreate: 'u', n42SurfaceCreate: 'uuuuuuuu', n42SurfaceDestroy: 'uu' };
const SLOTS = 16, SLOT = 4096, STRIDE = 64, OUT = 8192, OUT_BYTES = 8 << 20, RING = OUT + OUT_BYTES;

export class Guest {
  constructor(gl, opsText, { ringWords = 1 << 22, hooks = {} } = {}) {
    this.buffer = new SharedArrayBuffer(RING + ringWords * 4);
    this.u = new Uint32Array(this.buffer); this.f = new Float32Array(this.buffer); this.b = new Uint8Array(this.buffer);
    [0x4732344e, 1, ringWords, RING, SLOTS, SLOT, STRIDE].forEach((v, i) => { this.u[i] = v; });
    this.ops = new Map(opsText.split('\n').filter(Boolean).map((l, i) => { const [name, args, mode] = l.split(' '); return [name, { op: i, args: IN_RING[name] ?? (args === '-' ? '' : args), mode }]; }));
    this.head = 0; this.capacity = ringWords; this.seq = 0;
    this.logs = [];
    this.renderer = new Renderer(gl, { log: (m) => this.logs.push(m), ...hooks });
    this.commands = new Commands(this.renderer, opsText, this.buffer, 0);
  }
  /** Writes one record. Pointer arguments: null, { offset }, a string, or a typed array; `>` takes a byte count. */
  put(context, name, args, slot = 0) {
    const { op, args: letters } = this.ops.get(name);
    if (letters.length !== args.length) throw new Error(`${name} takes ${letters.length} arguments, not ${args.length}`);
    const payloads = args.map((a, i) => letters[i] !== '<' || a === null || a.offset !== undefined ? null
      : typeof a === 'string' ? new TextEncoder().encode(a) : new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    const argWords = [...letters].reduce((n, l) => n + (l === 'u' || l === 'f' ? 1 : 2), 0);
    let size = 6 + argWords + 1 & ~1;
    for (const p of payloads) if (p) size += Math.ceil(p.length / 8) * 2;
    let at = this.head & this.capacity - 1;
    const room = at + size > this.capacity ? this.capacity - at + size : size;
    const used = this.head - this.u[0x80 / 4] >>> 0;
    if (used + room > this.capacity) this.run();
    if (at + size > this.capacity) {
      const pad = this.capacity - at;
      this.u[RING / 4 + at] = pad; this.u[RING / 4 + at + 1] = 0xffff;
      this.head = this.head + pad >>> 0; at = 0;
    }
    const w = RING / 4 + at;
    this.u.set([size, op, context, ++this.seq, slot, argWords], w);
    let a = w + 6, data = w + (6 + argWords + 1 & ~1), out = OUT;
    this.outs = [];
    args.forEach((x, i) => {
      const l = letters[i];
      if (l === 'u') this.u[a++] = x;
      else if (l === 'f') this.f[a++] = x;
      else if (l === 'h') { this.u[a++] = x; this.u[a++] = 0; }
      else if (l === '>') { this.b.fill(0, out, out + x); this.u[a++] = out; this.u[a++] = x; this.outs.push([out, x]); out += Math.ceil(x / 8) * 8; }
      else if (x === null) { this.u[a++] = 0; this.u[a++] = 0; }
      else if (!payloads[i]) { this.u[a++] = x.offset; this.u[a++] = 0xffffffff; }
      else { this.u[a++] = data * 4; this.u[a++] = payloads[i].length; this.b.set(payloads[i], data * 4); data += Math.ceil(payloads[i].length / 8) * 2; }
    });
    this.head = this.head + size >>> 0;
    Atomics.store(this.u, 0x40 / 4, this.head);
  }
  run() { while (this.commands.run(1e9)); }
  /** Issues a call and waits for its answer: { ok, value, out: [bytes...] }. */
  async sync(context, name, ...args) {
    Atomics.store(this.u, SLOT / 4, 1);
    this.put(context, name, args, SLOT);
    const outs = this.outs;
    this.run();
    for (let n = 0; Atomics.load(this.u, SLOT / 4) === 1; n++) {
      if (n > 2000) throw new Error(`${name} was never answered`);
      await new Promise((done) => setTimeout(done, 1)); this.commands.settle();
    }
    return { ok: this.u[SLOT / 4] === 2, value: this.u[SLOT / 4 + 1] | 0, out: outs.map(([at, n]) => this.b.slice(at, at + n)) };
  }
  /** A context whose GL calls are methods: `gl.glClear(mask)`, `await gl.get('glGetError')`. */
  context(id, api, share) {
    this.put(id, 'n42ContextCreate', [api, share, 0]);
    const guest = this, target = { id, guest, get: (name, ...args) => guest.sync(id, name, ...args) };
    return new Proxy(target, { get: (t, name) => name in t ? t[name] : typeof name === 'string' && guest.ops.has(name) ? (...args) => guest.put(id, name, args) : undefined });
  }
}
