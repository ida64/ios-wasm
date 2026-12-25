// Scenes that need the emulator's own wasm (shader translation, texture decoding) or the display path.
import { Presenter } from '../present.js';
import { newFrame } from '../host.js';
import { Guest } from './guest.js';
import { memory } from './scenes.js';

export const hostScenes = {
  async 'display layers'(gl, ops) {
    const mem = memory(), guest = new Guest(gl, ops, { hooks: mem.hooks }), g = guest.context(1, 2, 1), W = 640, H = 1136, at = 0x90000000;
    guest.put(0, 'n42SurfaceCreate', [5, 1, 0, W, H, W * 4, 0x42475241, 4]); mem.add(5, W, H, W * 4, (b) => { for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) b.set(y < 100 ? [0, 0, 255, 255] : [255, 0, 0, 255], (y * W + x) * 4); });
    const bar = new Uint8Array(64 * 32 * 2 * 4).fill(0); for (let i = 0; i < 64 * 32; i++) bar.set([0, 128, 0, 128], i * 4);
    let colour = null;
    const present = new Presenter(guest.renderer, { surfaceFind: (pa) => pa === at ? 5 : 0, layerRead: (k, n, offset, size) => bar.subarray(offset, offset + size), displayColour: () => colour });
    guest.run();
    const frame = newFrame(); frame.count = 2; frame.background = 0xff000000;
    frame.words.set([at, 0x42475241, W * 4, 0, 0, W, H, 0, 0, W, H, 0, 255, 0, 0, 0], 0); frame.words.set([0x91000000, 0x42475241, 256, 0, 0, 64, 32, 100, 200, 64, 32, 3, 255, 0, 0, 0], 16);
    const read = (x, y) => { const p = new Uint8Array(4); gl.bindFramebuffer(0x8ca8, null); guest.renderer.cache.readFb = null; gl.readPixels(x, H - 1 - y, 1, 1, 0x1908, 0x1401, p); return [...p].join(); };
    const check = (x, y, want, what) => { const got = read(x, y); if (got !== want) throw new Error(`${what}: got ${got}, expected ${want}`); };
    if (!present.show(frame)) throw new Error('the first picture must count');
    if (present.show(frame)) throw new Error('a repeated picture must not count');
    bar[3] = 129; if (!present.show(frame)) throw new Error('changed memory must count');
    present.direct = present.missed = 1;
    check(320, 10, '255,0,0,255', 'top of the surface'); check(320, 600, '0,0,255,255', 'rest of the surface'); check(110, 210, '0,128,127,255', 'blended layer from memory');
    if (present.direct !== 1 || present.missed !== 1) throw new Error('counters');
    frame.words[11] = 4; frame.sequence += 2; if (!present.show(frame)) throw new Error('a new description must count'); check(320, 1130, '255,0,0,255', 'flipped layer');
    // Swap red and blue, add 40 of 1023 to green, then curves: red inverted, green unchanged, blue halved.
    colour = new Int32Array(784); colour.set([0, 0, 0, 0, 0, 4096, 0, 4096, 0, 4096, 0, 0, 0, 40, 0, 1]);
    for (let k = 0; k < 256; k++) { const a = k * 4, b = Math.min(1023, a + 4); colour[16 + k] = 1023 - a << 10 | 1023 - b; colour[272 + k] = a << 10 | b; colour[528 + k] = a >> 1 << 10 | b >> 1; }
    frame.sequence += 2; present.show(frame);
    check(320, 1130, '255,10,127,255', 'red through the colour matrix and curves'); check(320, 300, '0,10,0,255', 'blue through the colour matrix and curves');
    colour = null; frame.sequence += 2; present.show(frame); check(320, 1130, '255,0,0,255', 'colour controls off again');
    frame.count = 0; frame.sequence += 2; if (present.show(frame)) throw new Error('an empty display must not count'); check(320, 10, '0,0,0,255', 'no layers');
    void g;
  },
  async 'shader translation and PVRTC through the emulator'(gl, ops, module) {
    if (!module) return 'skipped: web/pkg/n42.wasm is missing or lacks the exports';
    const { startHost } = await import('./wasm.js');
    return startHost(gl, ops, module);
  },
};
