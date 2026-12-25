// A synthetic load shaped like a home screen: wallpaper, blurred panels, about 150 icon and text layers, 640x1136.
// All images are generated here.
import { Guest } from './guest.js';
import { VS, fresh, memory, program, target, texture } from './scenes.js';

const W = 640, H = 1136, BGRA = 0x42475241;
const BLUR = `#version 300 es
precision highp float; in vec2 v_uv; uniform sampler2D u_tex; uniform vec2 u_step; out vec4 o;
void main(){ vec4 c=texture(u_tex,v_uv)*0.196; c+=(texture(u_tex,v_uv+u_step*1.41)+texture(u_tex,v_uv-u_step*1.41))*0.297; c+=(texture(u_tex,v_uv+u_step*3.29)+texture(u_tex,v_uv-u_step*3.29))*0.094; c+=(texture(u_tex,v_uv+u_step*5.18)+texture(u_tex,v_uv-u_step*5.18))*0.010; o=c; }`;

function icon(n, size) {
  const p = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const dx = Math.abs(x - size / 2) / (size / 2), dy = Math.abs(y - size / 2) / (size / 2), a = dx ** 5 + dy ** 5 < 1 ? 255 : 0, r = Math.hypot(dx, dy);
    p.set([(n * 53 + x * 2) % 256 * a / 255, (n * 97 + y) % 256 * a / 255, (r < 0.5 ? 230 : n * 31 % 200) * a / 255, a], (y * size + x) * 4);
  }
  return p;
}
function label(n, w, h) {
  const p = new Uint8Array(w * h);
  for (let x = 0; x < w; x++) for (let y = 4; y < h - 4; y++) p[y * w + x] = (x * (n + 3) >> 2) % 7 < 4 && (x >> 3) % 5 !== n % 5 ? 255 - (y * 9 & 63) : 0;
  return p;
}
export async function bench(gl, ops, frames = 240) {
  // Like iOS: indices from memory for every draw, and an error check per frame.
  const quad = new Uint16Array([0, 1, 2, 2, 1, 3]);
  const mem = memory(), guest = new Guest(gl, ops, { hooks: mem.hooks }), g = guest.context(1, 2, 1);
  guest.put(0, 'n42SurfaceCreate', [1, 1, 0, W, H, W * 4, BGRA, 4]); mem.add(1, W, H, W * 4);
  const draw = await program(g), blur = await program(g, VS, BLUR), step = await blur.u('u_step');
  const screenTex = fresh(), screen = fresh(); g.glBindTexture(0x0de1, screenTex); g.n42TexImageSurface(1, 0x0de1, 0x1908, W, H, 0x80e1, 0x8367, 0); g.glTexParameteri(0x0de1, 0x2801, 0x2601);
  g.glBindFramebuffer(0x8d40, screen); g.glFramebufferTexture2D(0x8d40, 0x8ce0, 0x0de1, screenTex, 0);
  const wall = new Uint8Array(W * H * 4); for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i += 4) { wall[i] = 120 + 100 * Math.sin(x / 70 + y / 210); wall[i + 1] = y * 200 / H; wall[i + 2] = 90 + (x ^ y) % 40; wall[i + 3] = 255; }
  const LINEAR = 0x2601, wallpaper = texture(g, W, H, wall, 0x80e1, 0x1401, fresh(), 0x1908, LINEAR);
  const icons = Array.from({ length: 28 }, (_, n) => texture(g, 120, 120, icon(n, 120), 0x80e1, 0x1401, fresh(), 0x1908, LINEAR)), labels = Array.from({ length: 40 }, (_, n) => texture(g, 148, 30, label(n, 148, 30), 0x1906, 0x1401, fresh(), 0x1906, LINEAR));
  const passes = [target(g, W / 2, 128), target(g, W / 2, 128)]; for (const p of passes) { g.glBindTexture(0x0de1, p.t); g.glTexParameteri(0x0de1, 0x2801, LINEAR); g.glTexParameteri(0x0de1, 0x2800, LINEAR); }
  g.glEnable(0x0be2); g.glBlendFunc(1, 0x0303);
  const vb = fresh(), v = new Float32Array(16), layer = (tex, x, y, w, h) => {
    const x0 = x / W * 2 - 1, x1 = (x + w) / W * 2 - 1, y0 = y / H * 2 - 1, y1 = (y + h) / H * 2 - 1;
    v.set([x0, y0, 0, 0, x1, y0, 1, 0, x0, y1, 0, 1, x1, y1, 1, 1]); g.glBindTexture(0x0de1, tex); g.n42ClientData(0, 16, 0, v); g.n42ClientArray(0, 0, 2, 0x1406, 0, 0, 0); g.n42ClientArray(0, 1, 2, 0x1406, 0, 0, 8); g.glDrawElements(4, 6, 0x1403, quad); void vb;
  };
  g.glEnableVertexAttribArray(0); g.glEnableVertexAttribArray(1);
  const text = label(3, 148, 30), times = [], cpu = [], draws = [];
  const pixel = new Uint8Array(4);
  gl.finish(); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
  // Frames are paced by the GPU: a new one starts when at most one is unfinished, as n42FrameSync(1) does.
  const start = performance.now(); let last = start;
  for (let frame = 0; frame < frames; frame++) {
    const s = guest.renderer.stats.draws, t0 = performance.now(), slide = frame % 120 * 2;
    g.glBindFramebuffer(0x8d40, screen); g.glViewport(0, 0, W, H); g.glUseProgram(draw.p); g.glUniform4f(draw.rect, 0, 0, 1, 1); g.glUniform1f(draw.mix, 1);
    layer(wallpaper, -slide / 8, 0, W + 40, H);
    for (const [y, h] of [[0, 40], [H - 192, 192]]) { // status bar and dock: downsample, blur twice each way
      g.glBindFramebuffer(0x8d40, passes[0].f); g.glViewport(0, 0, W / 2, 128); layer(screenTex, 0, -y * H / h, W, H * H / h);
      g.glUseProgram(blur.p); g.glUniform4f(blur.rect, 0, 0, 1, 1);
      for (let k = 0; k < 4; k++) { g.glBindFramebuffer(0x8d40, passes[1 - k % 2].f); g.glUniform2f(step, k % 2 ? 0 : 2 / W, k % 2 ? 1 / 128 : 0); layer(passes[k % 2].t, 0, 0, W, H); }
      g.glUseProgram(draw.p); g.glBindFramebuffer(0x8d40, screen); g.glViewport(0, 0, W, H); layer(passes[0].t, 0, y, W, h);
    }
    for (let page = 0; page < 2; page++) for (let k = 0; k < 24; k++) { const x = 32 + k % 4 * 152 + page * W - slide, y = 60 + (k >> 2) * 176; layer(icons[k], x, y, 120, 120); layer(labels[k + page * 8], x - 14, y + 124, 148, 30); }
    for (let k = 0; k < 4; k++) { layer(icons[24 + k], 32 + k * 152, H - 180, 120, 120); layer(labels[32 + k], 18 + k * 152, H - 52, 148, 30); }
    for (let k = 0; k < 40; k++) layer(labels[k], k * 97 % 500, k % 2 ? 4 : H - 230, 74, 15);
    g.glBindTexture(0x0de1, labels[0]); text[frame % 4440] ^= 255; g.glTexSubImage2D(0x0de1, 0, 0, 0, 148, 30, 0x1906, 0x1401, text); // the clock changes
    g.n42Present(1, 0, 0);
    guest.run(); await g.get('glGetError'); cpu.push(performance.now() - t0); draws.push(guest.renderer.stats.draws - s);
    await g.get('n42FrameSync', 1);
    const now = performance.now(); times.push(now - last); last = now;
  }
  gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
  const total = performance.now() - start;
  // What a missed GPU path costs: a full-screen write-back to memory and a full-screen upload from it.
  const cost = async (f) => { const t = performance.now(); for (let k = 0; k < 10; k++) { f(); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel); } return +((performance.now() - t) / 10).toFixed(2); };
  const s = guest.renderer.surfaces.get(1), inMemory = guest.renderer.stats.readbacks;
  const writeBackMs = await cost(() => { s.drawn(guest.renderer, s.image); guest.renderer.writeBack(s); }), surfaceUploadMs = await cost(() => { mem.planes.get(1).dirty = [0, H]; s.refresh(guest.renderer, false); });
  const sort = (a) => a.slice().sort((x, y) => x - y), at = (a, q) => +sort(a)[Math.floor(a.length * q)].toFixed(2);
  if (guest.logs.length) throw new Error(guest.logs.join('; '));
  return { frames, draws: draws[1], meanMs: +(total / frames).toFixed(2), medianMs: at(times, 0.5), p95Ms: at(times, 0.95), workerCpuMedianMs: at(cpu, 0.5), workerCpuP95Ms: at(cpu, 0.95), uploadsPerFrame: guest.renderer.stats.uploads / frames, readbacks: inMemory, writeBackMs, surfaceUploadMs };
}
