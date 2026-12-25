// The whole path with nothing of guest.js: call blocks in guest RAM, HVC on an emulated core, gpu/protocol.rs, the ring,
// the real GPU worker, and answers and surfaces read back from guest RAM. Encoded from docs/gles-protocol.md alone.
import { RUN, STATE } from '../../runtime.js';
import { Session, pause } from './session.js';

// Physical layout.
const RAM = 0x80000000, L1 = 0x80100000, L2 = 0x80104000, CODE = 0x80110000, MAIL = 0x80120000, FRAME = 0x90000000, SCATTER = 0x88000000;
// User virtual layout; every page is mapped through the second-level tables at L2, which cover 4 MiB from VA.
const VA = 0x00400000, PAGES = 1024, FRAME_VA = VA + 0x100000, W = 640, H = 1136, ROW = W * 4;

// Turns the MMU on, drops to user mode and executes the calls that the page leaves in the mailbox at MAIL:
// +0 request number, +4 operation, +8 block, +12 words, +16 status, +20 last request done, +24 faults, +28 last fault address.
// The abort handler plays the kernel's pager: it makes the page present and returns to the HVC.
const PROGRAM = [
  0xea000006, // b start
  0x00000000,
  0x00000000,
  0x00000000,
  0xea000023, // b abort
  0x00000000,
  0x00000000,
  0x00000000,
  0xe59f00c4, // start: ldr r0, =0x80100000
  0xee020f10, // mcr p15,0,r0,c2,c0,0
  0xe3a01000, // mov r1, #0
  0xee021f50, // mcr p15,0,r1,c2,c0,2
  0xe3a01001, // mov r1, #1
  0xee031f10, // mcr p15,0,r1,c3,c0,0
  0xe59f00b0, // ldr r0, =0x80110000
  0xee0c0f10, // mcr p15,0,r0,c12,c0,0
  0xee110f10, // mrc p15,0,r0,c1,c0,0
  0xe3800001, // orr r0, r0, #1
  0xe3c00a02, // bic r0, r0, #0x2000
  0xee010f10, // mcr p15,0,r0,c1,c0,0
  0xf57ff06f, // isb
  0xf1020017, // cps #0x17
  0xe59fd094, // ldr sp, =0x80121000
  0xf1020010, // cps #0x10
  0xe59f4090, // ldr r4, =0x80120000
  0xe5945000, // wait: ldr r5, [r4]
  0xe5946014, // ldr r6, [r4, #20]
  0xe1550006, // cmp r5, r6
  0x0afffffb, // beq wait
  0xf57ff05f, // dmb
  0xe5947004, // ldr r7, [r4, #4]
  0xe5941008, // ldr r1, [r4, #8]
  0xe594200c, // ldr r2, [r4, #12]
  0xe1a00007, // again: mov r0, r7
  0xe144e472, // hvc #0x4e42
  0xe3500001, // cmp r0, #1
  0x0afffffb, // beq again
  0xe5840010, // str r0, [r4, #16]
  0xf57ff05f, // dmb
  0xe5845014, // str r5, [r4, #20]
  0xeaffffef, // b wait
  0xe92d000f, // abort: push {r0-r3}
  0xee160f10, // mrc p15,0,r0,c6,c0,0
  0xe59f1044, // ldr r1, =0x80120000
  0xe581001c, // str r0, [r1, #28]
  0xe5912018, // ldr r2, [r1, #24]
  0xe2822001, // add r2, r2, #1
  0xe5812018, // str r2, [r1, #24]
  0xe59f1034, // ldr r1, =0x80104000
  0xe7e92650, // ubfx r2, r0, #12, #10
  0xe7913102, // ldr r3, [r1, r2, lsl #2]
  0xe3833032, // orr r3, r3, #0x32
  0xe7813102, // str r3, [r1, r2, lsl #2]
  0xf57ff04f, // dsb
  0xee080f37, // mcr p15,0,r0,c8,c7,1
  0xf57ff04f, // dsb
  0xf57ff06f, // isb
  0xe8bd000f, // pop {r0-r3}
  0xe25ef008, // subs pc, lr, #8
  0x80100000, // literal
  0x80110000, // literal
  0x80121000, // literal
  0x80120000, // literal
  0x80104000, // literal
];

class RealGuest {
  constructor(session, ram, ops) {
    this.s = session; this.ram = ram;
    this.u = new Uint32Array(session.memory.buffer); this.b = new Uint8Array(session.memory.buffer);
    this.ops = ops.trim().split('\n').map((l) => l.split(' ')); this.request = 0; this.next = VA + 0x1000; this.pa = new Map();
    // Consecutive user pages are far apart in physical memory, in descending order.
    for (let k = 0; k < PAGES; k++) this.map(VA + k * 4096, k * 4096 + VA >= FRAME_VA && k * 4096 + VA < FRAME_VA + ROW * H ? FRAME + k * 4096 + VA - FRAME_VA : SCATTER + (PAGES - k) * 0x3000, true);
    for (let k = 0; k < 4; k++) this.write32(L1 + ((VA >>> 20) + k) * 4, L2 + k * 1024 | 1);
    this.write32(L1 + (CODE >>> 20) * 4, (CODE & 0xfff00000 | 0xc02) >>> 0);
    PROGRAM.forEach((w, k) => this.write32(CODE + k * 4, w));
  }
  host(pa) { return this.ram + (pa - RAM); }
  write32(pa, v) { this.u[this.host(pa) >>> 2] = v; }
  read32(pa) { return Atomics.load(this.u, this.host(pa) >>> 2); }
  map(va, pa, present) { this.pa.set(va >>> 12, pa); this.write32(L2 + (va - VA >>> 12) * 4, (pa | (present ? 0x32 : 0x30)) >>> 0); }
  /** Copies between the page and user memory, page by page. */
  poke(va, bytes) { for (let k = 0; k < bytes.length;) { const n = Math.min(4096 - (va + k) % 4096, bytes.length - k); this.b.set(bytes.subarray(k, k + n), this.host(this.pa.get(va + k >>> 12)) + (va + k) % 4096); k += n; } }
  peek(va, length) { const out = new Uint8Array(length); for (let k = 0; k < length;) { const n = Math.min(4096 - (va + k) % 4096, length - k), at = this.host(this.pa.get(va + k >>> 12)) + (va + k) % 4096; out.set(this.b.subarray(at, at + n), k); k += n; } return out; }
  peek32(va) { return new Uint32Array(this.peek(va, 4).buffer)[0]; }
  /** Reserves user memory; `at` is the wanted offset in a page, to place data across page boundaries. */
  alloc(length, at = -1) {
    if (at >= 0) this.next = (this.next + 4095 & ~4095) + at;
    const va = this.next;
    this.next = this.next + length + 15 & ~15;
    if (this.next > FRAME_VA) throw new Error('out of test memory');
    return va;
  }
  data(value, at) {
    const bytes = typeof value === 'string' ? new TextEncoder().encode(value) : new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
    const va = this.alloc(Math.max(1, bytes.length), at); this.poke(va, bytes); return [va, bytes.length];
  }
  op(name) { const k = this.ops.findIndex((o) => o[0] === name); if (k < 0) throw new Error(name); return k; }
  /** Argument words as section 1 of the document lays them out; pointers are given as [address, length]. */
  words(name, args) {
    const letters = this.ops[this.op(name)][1].replace('-', ''), out = [];
    if (letters.length !== args.length) throw new Error(`${name} takes ${letters.length} arguments`);
    [...letters].forEach((l, k) => {
      if (l === 'u') out.push(args[k] >>> 0); else if (l === 'f') out.push(new Uint32Array(new Float32Array([args[k]]).buffer)[0]);
      else if (l === 'h') out.push(args[k] >>> 0, 0); else out.push(...(args[k] ?? [0, 0]));
    });
    return out;
  }
  async issue(op, block, count) {
    const m = (k, v) => this.write32(MAIL + k, v);
    m(4, op); m(8, block); m(12, count);
    Atomics.store(this.u, this.host(MAIL) >>> 2, ++this.request);
    for (let k = 0; this.read32(MAIL + 20) !== this.request; k++) {
      if (this.s.error) throw new Error(this.s.error);
      if (k > 2500) throw new Error(`operation ${this.ops[op]?.[0]} did not finish; log: ${this.s.logs.join('; ')}`);
      await pause(k < 5 ? 0 : 2);
    }
    return { status: this.read32(MAIL + 16), value: this.peek32(block + 8) };
  }
  /** One call: { status, value }. The block itself crosses a page boundary. */
  async raw(context, name, words) {
    const block = this.alloc(12 + words.length * 4, 4096 - 16);
    this.poke(block, new Uint8Array(new Uint32Array([context, 0, 0, ...words]).buffer));
    return this.issue(this.op(name), block, 3 + words.length);
  }
  async call(context, name, ...args) {
    const r = await this.raw(context, name, this.words(name, args));
    if (r.status !== 0) throw new Error(`${name}: status ${r.status.toString(16)}`);
    return r.value | 0;
  }
  /** Many asynchronous records in one HVC. */
  async batch(context, records) {
    const words = [];
    for (const [name, ...args] of records) { const w = this.words(name, args); words.push((this.op(name) | w.length + 1 << 16) >>> 0, ...w); }
    const r = await this.raw(context, 'n42Batch', words);
    if (r.status !== 0 || r.value !== words.length) throw new Error(`batch: status ${r.status.toString(16)} after ${r.value} of ${words.length} words`);
  }
}

const same = (got, want, what) => { if (got !== want) throw new Error(`${what}: got ${got}, expected ${want}`); };
const VERTEX = `attribute vec2 position; attribute vec2 coordinate; attribute vec4 tint; varying vec2 uv; varying vec4 colour; uniform vec4 area;
void main(){ uv=coordinate; colour=tint; gl_Position=vec4(position*area.zw+area.xy,0.0,1.0); }`;
const FRAGMENT = 'precision mediump float; varying vec2 uv; varying vec4 colour; uniform sampler2D texture; void main(){ gl_FragColor=texture2D(texture,uv)*colour; }';
const TEXTURE = 0x0de1, UB = 0x1401;

export async function endToEnd(module, ops) {
  const s = new Session(module);
  try {
    const device = await s.startDevice('device.js');
    const base = new Promise((r) => device.addEventListener('message', ({ data }) => data.type === 'ram' && r(data.base)));
    device.postMessage({ type: 'machine', framebuffer: FRAME });
    const g = new RealGuest(s, await base, ops);
    await s.start('../../cpu-worker.js', { role: 'cpu0', ...s.threads.cpu0 });
    await s.startGpu();
    s.signal(RUN.GO); device.postMessage({ type: 'run', entry: CODE + 0x20 });
    const result = await calls(g, s);
    s.signal(RUN.STOP);
    if (!await s.stopped('gpu', STATE.STOPPED)) throw new Error('the GPU worker did not stop');
    return result;
  } finally { s.end(); }
}

async function calls(g, s) {
  // Attach, contexts.
  const cookie = g.alloc(16, 0), owner = await g.call(0, 'n42Attach', cookie, g.ops.length);
  if (!owner) throw new Error('no owner id');
  same(await g.call(0, 'n42Attach', cookie, g.ops.length), owner, 'second attach');
  same((await g.raw(7, 'glGetError', [])).status, 0xfffffffd, 'a context that does not exist');
  const share = await g.call(0, 'n42SharegroupCreate'), c = await g.call(0, 'n42ContextCreate', 2, share, 0);

  // Shaders: one that fails with a log, then a pair that works.
  const status = g.alloc(16), log = g.alloc(256), length = g.alloc(16), iv = async (name, ...a) => { await g.call(c, name, ...a, [status, 4]); return g.peek32(status); };
  await g.batch(c, [['glCreateShader', 9, 0x8b30], ['glShaderSource', 9, g.data('void main(){ gl_FragColor=undeclared_thing; }')], ['glCompileShader', 9]]);
  same(await iv('glGetShaderiv', 9, 0x8b81), 0, 'status of the broken shader');
  await g.call(c, 'glGetShaderInfoLog', 9, 256, [length, 4], [log, 256]);
  const n = g.peek32(length), words = new TextDecoder().decode(g.peek(log, n));
  if (!words.includes('undeclared_thing') || g.peek(log + n, 1)[0] !== 0) throw new Error(`info log "${words}"`);
  await g.batch(c, [
    ['glCreateShader', 1, 0x8b31], ['glShaderSource', 1, g.data(VERTEX, 4096 - 50)], ['glCompileShader', 1], ['glCreateShader', 2, 0x8b30], ['glShaderSource', 2, g.data(FRAGMENT)], ['glCompileShader', 2],
    ['glCreateProgram', 3], ['glAttachShader', 3, 1], ['glAttachShader', 3, 2], ['glBindAttribLocation', 3, 0, g.data('position')], ['glBindAttribLocation', 3, 1, g.data('coordinate')], ['glBindAttribLocation', 3, 2, g.data('tint')], ['glLinkProgram', 3],
  ]);
  same(await iv('glGetProgramiv', 3, 0x8b82), 1, 'link status');
  const area = await g.call(c, 'glGetUniformLocation', 3, g.data('area')), sampler = await g.call(c, 'glGetUniformLocation', 3, g.data('texture'));
  if (area < 0 || sampler < 0) throw new Error('uniform locations');

  // The frame buffer of the display as an inverted IOSurface renderbuffer. The CPU has left grey in it.
  g.b.fill(0x80, g.host(FRAME), g.host(FRAME) + ROW * H);
  const surface = await g.call(0, 'n42SurfaceCreate', 0x51, 0, FRAME_VA, ROW * H, W, H, ROW, 0x42475241, 4, 0);
  // A 32x16 BGRA texture, blue left and red right, whose data starts 10 bytes before a page boundary. The second page is not present.
  const pixels = new Uint8Array(32 * 16 * 4); for (let k = 0; k < 512; k++) pixels.set(k % 32 < 16 ? [255, 0, 0, 255] : [0, 0, 255, 255], k * 4);
  const image = g.data(pixels, 4096 - 10), second = (image[0] >>> 12) + 1; g.map(second * 4096, g.pa.get(second), false);
  const faults = g.read32(MAIL + 24);
  const quad = new ArrayBuffer(4 * 20), d = new DataView(quad); // position and coordinate as floats, tint as bytes
  [[-1, -1, 0, 0], [1, -1, 1, 0], [-1, 1, 0, 1], [1, 1, 1, 1]].forEach((v, k) => { v.forEach((x, j) => d.setFloat32(k * 20 + j * 4, x, true)); d.setUint32(k * 20 + 16, 0xffffffff, true); });
  const vertices = g.data(new Uint8Array(quad), 4096 - 30);
  const arrays = [['n42ClientData', 2, 20, 5, vertices], ['n42ClientArray', 0, 0, 2, 0x1406, 0, 2, 0], ['n42ClientArray', 0, 1, 2, 0x1406, 0, 2, 8], ['n42ClientArray', 0, 2, 4, UB, 1, 2, 16]];
  await g.batch(c, [
    ['glGenRenderbuffers', 1, g.data(new Uint32Array([1]))], ['glBindRenderbuffer', 0x8d41, 1], ['n42TexImageSurface', surface, 0x8d41, 0x8058, W, H, 0x80e1, 0x8367, 1],
    ['glBindFramebuffer', 0x8d40, 1], ['glFramebufferRenderbuffer', 0x8d40, 0x8ce0, 0x8d41, 1], ['glViewport', 0, 0, W, H],
    ['glGenTextures', 1, g.data(new Uint32Array([5]))], ['glBindTexture', TEXTURE, 5], ['glTexParameteri', TEXTURE, 0x2801, 0x2600], ['glTexParameteri', TEXTURE, 0x2800, 0x2600],
    ['glTexImage2D', TEXTURE, 0, 0x1908, 32, 16, 0, 0x80e1, UB, image],
    ['glUseProgram', 3], ['glUniform1i', sampler, 0], ['glClearColor', 0, 1, 0, 1], ['glClear', 0x4000],
    // The lower half of the window: vertices 5 to 8 from client memory.
    ['glUniform4f', area, 0, -0.5, 1, 0.5], ['glEnableVertexAttribArray', 0], ['glEnableVertexAttribArray', 1], ['glEnableVertexAttribArray', 2], ...arrays, ['glDrawArrays', 5, 5, 4],
    ['n42Present', surface, 1, 0],
  ]);
  same(g.read32(MAIL + 24) - faults, 1, 'page faults during the upload'); same(g.read32(MAIL + 28) >>> 12, second, 'faulting page');
  same(await g.call(c, 'glCheckFramebufferStatus', 0x8d40), 0x8cd5, 'framebuffer status'); same(await g.call(c, 'n42FrameSync', 0), 0, 'frame sync'); same(await g.call(c, 'glGetError'), 0, 'glGetError');

  // Object labels: type, object, length, text. Long ones are cut.
  const label = async (t) => {
    await g.batch(c, [['glLabelObjectEXT', 0x1702, 5, t.length, g.data(t, 4096 - 3)]]);
    await g.call(c, 'glGetObjectLabelEXT', 0x1702, 5, 1024, [length, 4], [g.long ??= g.alloc(1024), 1024]);
    return new TextDecoder().decode(g.peek(g.long, g.peek32(length)));
  };
  same(await label('icon atlas'), 'icon atlas', 'label'); same(await label('x'.repeat(900)), 'x'.repeat(256), 'long label'); same(await g.call(c, 'glGetError'), 0, 'error after labels');

  // Answers in guest memory: glReadPixels counts rows from the bottom.
  const out = g.alloc(12, 4096 - 5);
  await g.call(c, 'glReadPixels', 0, 0, 1, 3, 0x1908, UB, [out, 12]); same([...g.peek(out, 12)].join(), '0,0,255,255,0,0,255,255,0,0,255,255', 'glReadPixels across a page boundary');
  await g.call(c, 'glReadPixels', W - 1, H - 1, 1, 1, 0x1908, UB, [out, 4]); same([...g.peek(out, 4)].join(), '0,255,0,255', 'upper half');

  // The display shows the texture; guest memory still has the old picture.
  const memory = (x, y) => [...g.peek(FRAME_VA + y * ROW + x * 4, 4)].join();
  same(memory(5, 5), '128,128,128,128', 'memory before the write-back');
  const copy = Object.assign(new OffscreenCanvas(W, H)).getContext('2d', { willReadFrequently: true });
  const shown = async (x, y, want, what) => {
    let got; for (let k = 0; k < 60; k++) { await pause(16); copy.drawImage(s.canvas, 0, 0); got = [...copy.getImageData(x, y, 1, 1).data].join(); if (got === want) return; }
    throw new Error(`${what}: the display shows ${got}, expected ${want}`);
  };
  await shown(5, 5, '0,255,0,255', 'top of the screen'); await shown(5, H - 5, '0,0,255,255', 'bottom left'); await shown(W - 5, H - 5, '255,0,0,255', 'bottom right');
  const frames = s.frames; if (frames < 1) throw new Error('the picture was not counted'); await pause(150); same(s.frames, frames, 'frames counted for a still picture');

  // Write-back: BGRA rows from the top.
  same(await g.call(0, 'n42SurfaceSync', surface), 0, 'n42SurfaceSync'); same(memory(5, 5), '0,255,0,255', 'top row in memory'); same(memory(5, H - 5), '255,0,0,255', 'bottom left in memory'); same(memory(W - 5, H - 5), '0,0,255,255', 'bottom right in memory');
  // The CPU paints two rows; only those are uploaded again.
  g.poke(FRAME_VA + 10 * ROW, new Uint8Array(ROW * 2).fill(255)); await g.batch(0, [['n42SurfaceInvalidate', surface, 77, 10, 2]]);
  await shown(300, 11, '255,255,255,255', 'rows painted by the CPU'); await shown(300, 12, '0,255,0,255', 'the row below');

  // Errors of GL and refusals of the decoder.
  await g.batch(c, [['glEnable', 0xdead]]); same(await g.call(c, 'glGetError'), 0x0500, 'GL_INVALID_ENUM'); same(await g.call(c, 'glGetError'), 0, 'the error is cleared');
  const refused = async (what, context, name, args, status) => same((await g.raw(context, name, g.words(name, args))).status, status, what);
  await refused('upload of 8 MiB and a byte', c, 'glBufferSubData', [0x8892, 0, 0, [VA + 0x1000, (8 << 20) + 1]], 0xfffffffc);
  await refused('length that wraps the address space', c, 'glTexImage2D', [TEXTURE, 0, 0x1908, 32, 16, 0, 0x1908, UB, [0xfffff000, 0x2000]], 0xfffffffe);
  await refused('length 0xfffffffe', c, 'glShaderSource', [2, [VA + 0x1000, 0xfffffffe]], 0xfffffffc);
  await refused('surface that does not exist', c, 'n42Present', [0x7777, 0, 0], 0xfffffffb);
  await refused('surface larger than its mapping', 0, 'n42SurfaceCreate', [0x52, 0, FRAME_VA, 4096, W, H, ROW, 0x42475241, 4, 0], 0xfffffffe);
  const bad = await g.raw(c, 'n42Batch', [g.op('glFlush') | 1 << 16, (g.op('glClear') | 0xffff << 16) >>> 0, 0]); same(bad.status, 0xfffffffe, 'batch record longer than the batch'); same(bad.value, 1, 'offset of the bad record');
  // A decoder-clean but wrong size is GL's business, and the renderer goes on.
  await g.batch(c, [['glTexImage2D', TEXTURE, 0, 0x1908, 1024, 1024, 0, 0x1908, UB, image]]); same(await g.call(c, 'glGetError'), 0x0502, 'image data shorter than the image');
  await g.batch(c, [['glClearColor', 1, 0, 1, 1], ['glClear', 0x4000], ['n42Present', surface, 1, 0]]); await shown(5, 5, '255,0,255,255', 'next frame');

  // Before the surface was registered the boot picture came from memory; from then on every layer must be shown directly.
  const seen = s.stats.length; for (let k = 0; k < 100 && s.stats.length < seen + 2; k++) await pause(50);
  const last = s.stats[s.stats.length - 1];
  if (s.stats.length < seen + 2 || !last.scanoutDirect || last.scanoutMissed) throw new Error(`layers per second shown directly ${last?.scanoutDirect}, from memory ${last?.scanoutMissed}`);
  same(await g.call(0, 'n42SurfaceDestroy', surface), 0, 'surface destroyed');
  await g.call(c, 'n42ContextDestroy'); await g.call(0, 'n42SharegroupDestroy', share);
  const odd = s.logs.filter((l) => !l.startsWith('shader')); if (odd.length) throw new Error(`log: ${odd.join('; ')}`);
  return { calls: g.request, frames: s.frames, scanoutDirect: last.scanoutDirect, scanoutMissed: last.scanoutMissed };
}
