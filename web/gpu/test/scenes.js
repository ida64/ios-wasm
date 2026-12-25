// Original scenes, each checked pixel by pixel. Every scene gets a fresh guest with ES 2 context `g`.
export const VS = `#version 300 es
in vec4 a_pos; in vec2 a_uv; in vec4 a_col; out vec2 v_uv; out vec4 v_col; uniform vec4 u_rect;
void main(){ v_uv=a_uv; v_col=a_col; gl_Position=vec4(a_pos.xy*u_rect.zw+u_rect.xy,a_pos.zw); }`;
export const FS = `#version 300 es
precision highp float; in vec2 v_uv; in vec4 v_col; uniform sampler2D u_tex; uniform float u_mix; out vec4 o;
void main(){ o=mix(v_col,texture(u_tex,v_uv),u_mix); }`;
export const QUAD = new Float32Array([-1, -1, 0, 0, 1, -1, 1, 0, -1, 1, 0, 1, 1, 1, 1, 1]);
const RED = [255, 0, 0, 255], GREEN = [0, 255, 0, 255], BLUE = [0, 0, 255, 255], BLACK = [0, 0, 0, 0], WHITE = [255, 255, 255, 255];

let next = 100;
export const fresh = () => next++;
export const list = (...n) => [n.length, new Uint32Array(n)];

/** Links a program with a_pos, a_uv, a_col at 0, 1, 2 and returns its uniform locations. */
export async function program(g, vs = VS, fs = FS) {
  const [v, f, p] = [fresh(), fresh(), fresh()];
  g.glCreateShader(v, 0x8b31); g.glShaderSource(v, vs); g.glCompileShader(v);
  g.glCreateShader(f, 0x8b30); g.glShaderSource(f, fs); g.glCompileShader(f);
  g.glCreateProgram(p); g.glAttachShader(p, v); g.glAttachShader(p, f);
  ['a_pos', 'a_uv', 'a_col'].forEach((n, i) => g.glBindAttribLocation(p, i, n));
  g.glLinkProgram(p);
  const status = new Int32Array((await g.get('glGetProgramiv', p, 0x8b82, 4)).out[0].buffer)[0];
  if (status !== 1) throw new Error(`link failed: ${new TextDecoder().decode((await g.get('glGetProgramInfoLog', p, 512, 4, 512)).out[1])}`);
  g.glUseProgram(p);
  const u = async (n) => (await g.get('glGetUniformLocation', p, n)).value;
  const r = { p, rect: await u('u_rect'), tex: await u('u_tex'), mix: await u('u_mix'), u };
  if (r.rect >= 0) g.glUniform4f(r.rect, 0, 0, 1, 1);
  return r;
}
/** RGBA texture framebuffer, bound, with the viewport covering it. */
export function target(g, w, h, format = 0x1908, type = 0x1401) {
  const t = fresh(), f = fresh();
  texture(g, w, h, null, format, type, t);
  g.glBindFramebuffer(0x8d40, f); g.glFramebufferTexture2D(0x8d40, 0x8ce0, 0x0de1, t, 0);
  g.glViewport(0, 0, w, h);
  return { t, f };
}
export function texture(g, w, h, data, format = 0x1908, type = 0x1401, name = fresh(), internal = format, filter = 0x2600) {
  g.glBindTexture(0x0de1, name);
  g.glTexImage2D(0x0de1, 0, internal, w, h, 0, format, type, data);
  for (const [k, v] of [[0x2801, filter], [0x2800, filter], [0x2802, 0x812f], [0x2803, 0x812f]]) g.glTexParameteri(0x0de1, k, v);
  return name;
}
/** Draws a client-memory quad with position and texture coordinates. */
export function quad(g) {
  g.n42ClientData(0, 16, 0, QUAD);
  g.n42ClientArray(0, 0, 2, 0x1406, 0, 0, 0); g.n42ClientArray(0, 1, 2, 0x1406, 0, 0, 8);
  g.glEnableVertexAttribArray(0); g.glEnableVertexAttribArray(1);
  g.glDrawArrays(5, 0, 4);
}
const colour = (g, c) => g.glVertexAttrib4f(2, ...c.map((x) => x / 255));
export async function pixels(g, x, y, w = 1, h = 1) { return (await g.get('glReadPixels', x, y, w, h, 0x1908, 0x1401, w * h * 4)).out[0]; }
export async function expect(g, x, y, want, what, slack = 1) {
  const got = await pixels(g, x, y);
  if (want.some((v, i) => Math.abs(v - got[i]) > slack)) throw new Error(`${what} at ${x},${y}: got ${[...got]}, expected ${want}`);
}
function same(got, want, what) { if (got !== want) throw new Error(`${what}: got ${got}, expected ${want}`); }
const int = async (g, name, ...args) => new Int32Array((await g.get(name, ...args, 4)).out[0].buffer)[0];
const u8 = (...v) => new Uint8Array(v), u16 = (...v) => new Uint16Array(v), f32 = (...v) => new Float32Array(v);

/** IOSurface memory for the renderer's hooks. */
export function memory() {
  const planes = new Map();
  return {
    planes,
    add(id, w, h, stride, fill) { const p = { bytes: new Uint8Array(stride * h), stride, dirty: [0, h], version: 0, written: 0, writes: 0 }; if (fill) fill(p.bytes); planes.set(id, p); return p; },
    hooks: {
      surfaceDirty: (id) => { const p = planes.get(id), d = p?.dirty ?? null; if (p) p.dirty = null; return d; },
      surfaceRead: (id, first, n, stride) => planes.get(id).bytes.subarray(first * stride, (first + n) * stride),
      surfaceRendered: (id) => ++planes.get(id).version,
      surfaceWrite: (id, bytes, version) => { const p = planes.get(id); p.bytes.set(bytes); p.written = version; p.writes++; return 0; },
      surfaceDetach: (id) => planes.delete(id),
    },
  };
}
const BGRA = 0x42475241;

export const scenes = {
  async 'clear, scissor and colour mask'(g) {
    target(g, 16, 16);
    g.glClearColor(1, 0, 0, 1); g.glClear(0x4000);
    g.glEnable(0x0c11); g.glScissor(4, 4, 4, 4); g.glClearColor(0, 1, 0, 1); g.glClear(0x4000);
    g.glDisable(0x0c11); g.glColorMask(0, 0, 1, 0); g.glClearColor(1, 1, 1, 0); g.glClear(0x4000);
    await expect(g, 1, 1, [255, 0, 255, 255], 'outside'); await expect(g, 5, 5, [0, 255, 255, 255], 'inside'); await expect(g, 8, 8, [255, 0, 255, 255], 'edge');
  },
  async 'texture formats'(g) {
    const p = await program(g); target(g, 4, 4); g.glUniform1f(p.mix, 1); colour(g, BLACK);
    const cases = [
      ['RGBA', 0x1908, 0x1401, u8(10, 20, 30, 40), [10, 20, 30, 40]], ['BGRA', 0x80e1, 0x1401, u8(30, 20, 10, 40), [10, 20, 30, 40], 0x1908],
      ['BGRA 8888_REV', 0x80e1, 0x8367, u8(30, 20, 10, 40), [10, 20, 30, 40], 0x1908], ['RGB', 0x1907, 0x1401, u8(10, 20, 30, 0), [10, 20, 30, 255]],
      ['565', 0x1907, 0x8363, u16(0xf800, 0), RED], ['4444', 0x1908, 0x8033, u16(0x0f0f, 0), GREEN], ['5551', 0x1908, 0x8034, u16(0x003f, 0), BLUE],
      ['BGRA 1555', 0x80e1, 0x8366, u16(0xfc00, 0), RED, 0x1908], ['BGRA 4444_REV', 0x80e1, 0x8365, u16(0xff00, 0), RED, 0x1908], ['BGRA 4444', 0x80e1, 0x8033, u16(0x00ff, 0), RED, 0x1908],
      ['alpha', 0x1906, 0x1401, u8(77, 0, 0, 0), [0, 0, 0, 77]], ['luminance', 0x1909, 0x1401, u8(50, 0, 0, 0), [50, 50, 50, 255]], ['LA', 0x190a, 0x1401, u8(50, 60, 0, 0), [50, 50, 50, 60]],
      ['R8', 0x1903, 0x1401, u8(9, 0, 0, 0), [9, 0, 0, 255]], ['RG8', 0x8227, 0x1401, u8(9, 8, 0, 0), [9, 8, 0, 255]],
      ['half RGBA', 0x1908, 0x8d61, u16(0x3c00, 0, 0x3800, 0x3c00), [255, 0, 128, 255]], ['half RGB', 0x1907, 0x8d61, u16(0x3c00, 0x3800, 0, 0), [255, 128, 0, 255]],
      ['half luminance', 0x1909, 0x8d61, u16(0x3800, 0), [128, 128, 128, 255]], ['half alpha', 0x1906, 0x8d61, u16(0x3800, 0), [0, 0, 0, 128]], ['float RGBA', 0x1908, 0x1406, f32(1, 0.5, 0, 1), [255, 128, 0, 255]],
      ['sRGB', 0x8c42, 0x1401, u8(188, 0, 255, 128), [128, 0, 255, 128]],
    ];
    for (const [name, format, type, data, want, internal] of cases) {
      texture(g, 1, 1, data, format, type, fresh(), internal); quad(g);
      await expect(g, 1, 1, want, name, 2); same((await g.get('glGetError')).value, 0, `${name} error`);
    }
    // 4:2:2 video: chroma is shared by two pixels; sampling gives (Cr, Y, Cb).
    texture(g, 2, 1, u8(10, 100, 20, 200), 0x8a1f, 0x85ba, fresh(), 0x1907); quad(g);
    await expect(g, 0, 0, [20, 100, 10, 255], '2vuy left'); await expect(g, 3, 0, [20, 200, 10, 255], '2vuy right');
  },
  async 'row alignment, sub-images and odd strides'(g) {
    const p = await program(g); target(g, 3, 2); g.glUniform1f(p.mix, 1);
    texture(g, 3, 2, u8(255, 0, 0, 0, 255, 0, 0, 0, 255, 99, 99, 99, 0, 0, 255, 0, 255, 0, 255, 0, 0), 0x1907); quad(g);
    await expect(g, 1, 0, GREEN, 'row 0'); await expect(g, 0, 1, BLUE, 'row 1 starts after padding');
    texture(g, 3, 2, new Uint8Array(24), 0x1908); g.glPixelStorei(0x0cf5, 1);
    g.glTexSubImage2D(0x0de1, 0, 1, 1, 2, 1, 0x80e1, 0x1401, u8(0, 0, 255, 255, 0, 255, 0, 255)); quad(g);
    await expect(g, 0, 1, BLACK, 'untouched'); await expect(g, 1, 1, RED, 'BGRA sub-image'); await expect(g, 2, 1, GREEN, 'BGRA sub-image');
    g.glTexSubImage2D(0x0de1, 0, 2, 1, 2, 1, 0x1908, 0x1401, new Uint8Array(8));
    same((await g.get('glGetError')).value, 0x0501, 'sub-image outside the level');
  },
  async 'pixel store: row length and skips'(g) {
    const p = await program(g); target(g, 2, 2); g.glUniform1f(p.mix, 1);
    // A 2x2 part at (1, 1) of a 4x3 image.
    const all = new Uint8Array(48); [[1, 1, RED], [2, 1, GREEN], [1, 2, BLUE], [2, 2, WHITE]].forEach(([x, y, c]) => all.set(c, (y * 4 + x) * 4));
    g.glPixelStorei(0x0cf2, 4); g.glPixelStorei(0x0cf4, 1); g.glPixelStorei(0x0cf3, 1); texture(g, 2, 2, all.subarray(0, 44)); quad(g);
    for (const n of [0x0cf2, 0x0cf4, 0x0cf3]) g.glPixelStorei(n, 0);
    await expect(g, 0, 0, RED, 'first'); await expect(g, 1, 0, GREEN, 'second'); await expect(g, 1, 1, WHITE, 'last');
    g.glPixelStorei(0x0d02, 3); g.glPixelStorei(0x0d04, 1); const out = (await g.get('glReadPixels', 0, 0, 2, 2, 0x1908, 0x1401, 24)).out[0]; same([...out].join(), [0, 0, 0, 0, ...RED, ...GREEN, 0, 0, 0, 0, ...BLUE, ...WHITE].join(), 'packed rows');
  },
  async 'packed video surface'(g, { guest, mem }) {
    guest.put(0, 'n42SurfaceCreate', [60, 1, 0, 1, 2, 16, 0x32767579, 4]); mem.add(60, 1, 2, 16, (b) => b.set([10, 100, 20, 200], 16));
    const p = await program(g); target(g, 2, 2); g.glUniform1f(p.mix, 1); texture(g, 1, 1, null); g.n42TexImageSurface(60, 0x0de1, 0x1907, 2, 2, 0x8a1f, 0x85ba, 0); quad(g);
    await expect(g, 0, 1, [20, 100, 10, 255], 'left'); await expect(g, 1, 1, [20, 200, 10, 255], 'right'); g.glBindTexture(0x0de1, 0); await guest.sync(0, 'n42SurfaceDestroy', 60, 1);
  },
  async 'mipmaps, maximum level and storage'(g) {
    const p = await program(g); target(g, 2, 2); g.glUniform1f(p.mix, 1);
    const data = new Uint8Array(8 * 8 * 4); for (let i = 0; i < 64; i++) data.set((i & 1) ^ (i >> 3 & 1) ? WHITE : [0, 0, 0, 255], i * 4);
    texture(g, 8, 8, data); g.glGenerateMipmap(0x0de1); g.glTexParameteri(0x0de1, 0x2801, 0x2700); quad(g);
    await expect(g, 0, 0, [128, 128, 128, 255], 'averaged level', 2);
    const t = fresh(); g.glBindTexture(0x0de1, t); g.glTexStorage2DEXT(0x0de1, 4, 0x93a1, 8, 8); g.glTexParameteri(0x0de1, 0x2801, 0x2700); g.glTexParameteri(0x0de1, 0x2800, 0x2600);
    g.glTexSubImage2D(0x0de1, 2, 0, 0, 2, 2, 0x80e1, 0x1401, u8(...RED, ...RED, ...RED, ...RED)); quad(g);
    await expect(g, 0, 0, BLUE, 'BGRA storage level 2');
    const small = fresh(); g.glBindTexture(0x0de1, small); g.glTexStorage2DEXT(0x0de1, 1, 0x8058, 2, 2); g.glCopyTextureLevelsAPPLE(small, t, 2, 1); g.glTexParameteri(0x0de1, 0x2801, 0x2600); quad(g);
    await expect(g, 1, 1, BLUE, 'copied level');
  },
  async 'cube maps'(g) {
    const fs = `#version 300 es
precision highp float; in vec2 v_uv; uniform samplerCube u_tex; uniform vec3 u_dir; out vec4 o; void main(){ o=texture(u_tex,u_dir+vec3(v_uv*0.0,0.0)); }`;
    const p = await program(g, VS, fs), dir = await p.u('u_dir'); target(g, 2, 2);
    const t = fresh(); g.glBindTexture(0x8513, t);
    for (let k = 0; k < 6; k++) g.glTexImage2D(0x8515 + k, 0, 0x1908, 1, 1, 0, 0x1908, 0x1401, u8(k * 40, 255 - k * 40, 0, 255));
    g.glTexParameteri(0x8513, 0x2801, 0x2600);
    for (const [k, d] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]].entries()) { g.glUniform3f(dir, ...d); quad(g); await expect(g, 0, 0, [k * 40, 255 - k * 40, 0, 255], `face ${k}`); }
  },
  async 'buffers, vertex arrays and index types'(g) {
    const p = await program(g); target(g, 8, 8); g.glUniform1f(p.mix, 0);
    // 256 vertices: the last quad uses index 255, which WebGL2 would take for a primitive restart.
    const v = new Float32Array(260 * 2), at = (i, x, y) => v.set([x, y], i * 2);
    at(252, -1, -1); at(253, 1, -1); at(254, -1, 1); at(255, 1, 1);
    const vb = fresh(), ib = fresh(), va = fresh();
    g.glBindVertexArrayOES(va); g.glBindBuffer(0x8892, vb); g.glBufferData(0x8892, v.byteLength, v, 0x88e4);
    g.glVertexAttribPointer(0, 2, 0x1406, 0, 0, { offset: 0 }); g.glEnableVertexAttribArray(0);
    g.glBindBuffer(0x8893, ib); g.glBufferData(0x8893, 6, u8(252, 253, 254, 254, 253, 255), 0x88e4);
    const check = async (draw, what) => { g.glClearColor(0, 0, 0, 0); g.glClear(0x4000); colour(g, GREEN); draw(); await expect(g, 1, 1, GREEN, `${what} lower`); await expect(g, 6, 6, GREEN, `${what} upper`); };
    await check(() => g.glDrawElements(4, 6, 0x1401, { offset: 0 }), 'byte indices in a buffer');
    await check(() => g.glDrawElements(4, 6, 0x1403, u16(252, 253, 254, 254, 253, 255)), 'short client indices');
    await check(() => g.glDrawElements(4, 6, 0x1405, new Uint32Array([252, 253, 254, 254, 253, 255])), 'int client indices');
    g.glBufferData(0x8893, 16, null, 0x88e4); g.glBufferSubData(0x8893, 3, 12, u8(252, 0, 253, 0, 254, 0, 254, 0, 253, 0, 255, 0));
    await check(() => g.glDrawElements(4, 6, 0x1403, { offset: 3 }), 'misaligned index offset');
    g.glBindVertexArrayOES(0); g.glBindBuffer(0x8892, 0); g.glDisableVertexAttribArray(0);
    g.glClear(0x4000); g.glBindVertexArrayOES(va);
    await check(() => g.glDrawArrays(5, 252, 4), 'vertex array keeps its bindings');
    g.glBindBuffer(0x8892, vb); g.glBufferSubData(0x8892, 252 * 8, 32, f32(0, 0, 0, 0, 0, 0, 0, 0)); g.glClear(0x4000); g.glDrawArrays(5, 252, 4);
    await expect(g, 4, 4, BLACK, 'changed buffer');
    const read = (await g.get('n42ReadBuffer', 0x8892, 256 * 8 - 8, 8)).out[0]; same(new Float32Array(read.buffer)[0], 0, 'buffer read');
    same((await g.get('n42ReadBuffer', 0x8892, 5000, 8)).ok, false, 'read past the end');
  },
  async 'large vertex numbers next to 0xffff'(g) {
    const p = await program(g); target(g, 4, 4); g.glUniform1f(p.mix, 0); colour(g, RED);
    const v = new Float32Array(65536 * 2); v.set([-1, -1, 1, -1, -1, 1, 1, 1], 65532 * 2);
    const vb = fresh(), ib = fresh();
    g.glBindBuffer(0x8892, vb); g.glBufferData(0x8892, v.byteLength, v, 0x88e4); g.glVertexAttribPointer(0, 2, 0x1406, 0, 0, { offset: 0 }); g.glEnableVertexAttribArray(0);
    g.glBindBuffer(0x8893, ib); g.glBufferData(0x8893, 8, u16(65532, 65533, 65534, 65535), 0x88e4);
    g.glDrawElements(5, 4, 0x1403, { offset: 0 }); await expect(g, 3, 3, RED, 'index 65535 in a buffer');
    g.glClear(0x4000); g.glBindBuffer(0x8893, 0); g.glDrawElements(5, 4, 0x1403, u16(65532, 65533, 65534, 65535)); await expect(g, 3, 3, RED, 'index 65535 from memory');
  },
  async 'client arrays: first vertex, mixing, fixed point, wide strides, BGRA colours'(g) {
    const p = await program(g); target(g, 4, 4); g.glUniform1f(p.mix, 0);
    const clear = () => g.glClear(0x4000), xy = [-1, -1, 1, -1, -1, 1, 1, 1];
    g.glEnableVertexAttribArray(0); g.glEnableVertexAttribArray(2);
    // Positions from a buffer, colours from memory, first vertex 6.
    const vb = fresh(), v = new Float32Array(20); v.set(xy, 12);
    g.glBindBuffer(0x8892, vb); g.glBufferData(0x8892, 80, v, 0x88e4); g.glVertexAttribPointer(0, 2, 0x1406, 0, 0, { offset: 0 });
    const colours = u8(...BLUE, ...BLUE, ...BLUE, ...BLUE);
    g.n42ClientData(3, 4, 6, colours); g.n42ClientArray(0, 2, 4, 0x1401, 1, 3, 0); g.glDrawArrays(5, 6, 4); await expect(g, 2, 2, BLUE, 'mixed sources');
    clear(); g.glDrawArrays(5, 6, 4); await expect(g, 2, 2, [0, 0, 0, 255], 'client arrays last for one draw', 255);
    clear(); g.n42ClientData(3, 4, 6, colours); g.n42ClientArray(0, 2, 0x80e1, 0x1401, 1, 3, 0); g.glDrawArrays(5, 6, 4); await expect(g, 2, 2, RED, 'BGRA colours');
    clear(); g.n42ClientData(0, 8, 0, new Int32Array(xy.map((x) => x * 65536))); g.n42ClientArray(0, 0, 2, 0x140c, 0, 0, 0);
    g.n42ClientData(1, 4, 0, u8(...GREEN, ...GREEN, ...GREEN, ...GREEN)); g.n42ClientArray(0, 2, 4, 0x1401, 1, 1, 0); g.glDrawArrays(5, 0, 4); await expect(g, 0, 0, GREEN, '16.16 positions');
    const wide = new Uint8Array(300 * 3 + 12), d = new DataView(wide.buffer); for (let k = 0; k < 4; k++) { d.setFloat32(k * 300, xy[k * 2], true); d.setFloat32(k * 300 + 4, xy[k * 2 + 1], true); wide.set(RED, k * 300 + 8); }
    clear(); g.n42ClientData(0, 300, 0, wide); g.n42ClientArray(0, 0, 2, 0x1406, 0, 0, 0); g.n42ClientArray(0, 2, 4, 0x1401, 1, 0, 8); g.glDrawArrays(5, 0, 4); await expect(g, 3, 3, RED, 'stride 300');
    clear(); g.glDisableVertexAttribArray(2); colour(g, GREEN); g.glVertexAttribPointer(0, 2, 0x1406, 0, 0, { offset: 48 }); g.glDrawElements(5, 4, 0x1401, u8(0, 1, 2, 3)); await expect(g, 1, 1, GREEN, 'constant colour');
    same((await g.get('glGetError')).value, 0, 'error');
  },
  async 'instancing'(g) {
    const vs = `#version 300 es
in vec4 a_pos; in vec4 a_col; out vec4 v_col; out vec2 v_uv; void main(){ v_uv=vec2(0); v_col=a_col; gl_Position=vec4(a_pos.xy*0.5+vec2(float(gl_InstanceID)-0.5,0.0),0,1); }`;
    const p = await program(g, vs); g.glUniform1f(p.mix, 0); target(g, 8, 8);
    g.glEnableVertexAttribArray(0); g.glEnableVertexAttribArray(2); g.glVertexAttribDivisorEXT(2, 1);
    g.n42ClientData(0, 8, 0, f32(-1, -2, 1, -2, -1, 2, 1, 2)); g.n42ClientArray(0, 0, 2, 0x1406, 0, 0, 0); g.n42ClientData(1, 4, 0, u8(...RED, ...BLUE)); g.n42ClientArray(0, 2, 4, 0x1401, 1, 1, 0);
    g.glDrawArraysInstancedEXT(5, 0, 4, 2); await expect(g, 1, 4, RED, 'instance 0'); await expect(g, 6, 4, BLUE, 'instance 1');
  },
  async 'depth, stencil and separate attachments'(g) {
    const p = await program(g); target(g, 8, 8); g.glUniform1f(p.mix, 0);
    const d = fresh(), s = fresh();
    g.glBindRenderbuffer(0x8d41, d); g.glRenderbufferStorage(0x8d41, 0x81a5, 8, 8); g.glFramebufferRenderbuffer(0x8d40, 0x8d00, 0x8d41, d);
    g.glBindRenderbuffer(0x8d41, s); g.glRenderbufferStorage(0x8d41, 0x8d48, 8, 8); g.glFramebufferRenderbuffer(0x8d40, 0x8d20, 0x8d41, s);
    same((await g.get('glCheckFramebufferStatus', 0x8d40)).value, 0x8cd5, 'status');
    g.glClearColor(0, 0, 0, 1); g.glClear(0x4500);
    g.glEnable(0x0b90); g.glStencilFunc(0x0207, 1, 0xff); g.glStencilOp(0x1e00, 0x1e00, 0x1e01); g.glUniform4f(p.rect, -0.5, 0, 0.5, 1); colour(g, RED); quad(g);
    g.glStencilFunc(0x0205, 1, 0xff); g.glUniform4f(p.rect, 0, 0, 1, 1); colour(g, GREEN); quad(g);
    await expect(g, 1, 4, RED, 'stencil keeps'); await expect(g, 6, 4, GREEN, 'stencil fills'); g.glDisable(0x0b90);
    g.glEnable(0x0b71); g.glDepthFunc(0x0201); colour(g, BLUE); quad(g); await expect(g, 4, 4, BLUE, 'nearer than the cleared depth');
    colour(g, WHITE); quad(g); await expect(g, 4, 4, BLUE, 'equal depth is rejected');
    g.glDiscardFramebufferEXT(0x8d40, ...list(0x8d00, 0x8d20)); await expect(g, 4, 4, BLUE, 'colour survives a depth discard'); same((await g.get('glGetError')).value, 0, 'error');
    const ds = fresh(); g.glBindRenderbuffer(0x8d41, ds); g.glRenderbufferStorage(0x8d41, 0x88f0, 8, 8); for (const at of [0x8d00, 0x8d20]) g.glFramebufferRenderbuffer(0x8d40, at, 0x8d41, ds);
    g.glClear(0x500); colour(g, GREEN); quad(g); await expect(g, 4, 4, GREEN, 'packed depth and stencil');
  },
  async 'render to texture, alpha targets and feedback'(g) {
    const p = await program(g); const a = target(g, 4, 4); g.glClearColor(1, 0, 0, 1); g.glClear(0x4000);
    const b = target(g, 4, 4); g.glBindTexture(0x0de1, a.t); g.glUniform1f(p.mix, 1); quad(g); await expect(g, 2, 2, RED, 'sampled target');
    const m = fresh(); texture(g, 4, 4, new Uint8Array(16).fill(50), 0x1906, 0x1401, m); const f = fresh(); g.glBindFramebuffer(0x8d40, f); g.glFramebufferTexture2D(0x8d40, 0x8ce0, 0x0de1, m, 0);
    await expect(g, 0, 0, [0, 0, 0, 50], 'alpha contents survive'); g.glUniform1f(p.mix, 0); colour(g, [9, 9, 9, 200]); g.glUniform4f(p.rect, -0.5, 0, 0.5, 1); quad(g);
    g.glBindFramebuffer(0x8d40, b.f); g.glBindTexture(0x0de1, m); g.glUniform4f(p.rect, 0, 0, 1, 1); g.glUniform1f(p.mix, 1); quad(g); await expect(g, 0, 0, [0, 0, 0, 200], 'rendered alpha'); await expect(g, 3, 0, [0, 0, 0, 50], 'old alpha');
    g.glTexSubImage2D(0x0de1, 0, 3, 0, 1, 1, 0x1906, 0x1401, u8(7)); quad(g); await expect(g, 3, 0, [0, 0, 0, 7], 'upload to a migrated texture');
    // Sampling the target itself reads what was there before the draw.
    g.glBindFramebuffer(0x8d40, a.f); g.glBindTexture(0x0de1, a.t); g.glEnable(0x0be2); g.glBlendFunc(1, 1); g.glClearColor(0.2, 0, 0, 0.2); g.glClear(0x4000); quad(g); await expect(g, 1, 1, [102, 0, 0, 102], 'feedback');
  },
  async 'multisample resolve'(g) {
    const p = await program(g); g.glUniform1f(p.mix, 0);
    const dst = target(g, 16, 16), ms = fresh(), rb = fresh(); g.glBindFramebuffer(0x8d40, ms); g.glBindRenderbuffer(0x8d41, rb); g.glRenderbufferStorageMultisampleAPPLE(0x8d41, 4, 0x8058, 16, 16); g.glFramebufferRenderbuffer(0x8d40, 0x8ce0, 0x8d41, rb);
    g.glClearColor(0, 0, 0, 1); g.glClear(0x4000); colour(g, WHITE); g.n42ClientData(0, 8, 0, f32(-1, -1, 1, -1, -1, 1)); g.n42ClientArray(0, 0, 2, 0x1406, 0, 0, 0); g.glEnableVertexAttribArray(0); g.glDrawArrays(4, 0, 3);
    g.glBindFramebuffer(0x8ca8, ms); g.glBindFramebuffer(0x8ca9, dst.f); g.glResolveMultisampleFramebufferAPPLE(); g.glDiscardFramebufferEXT(0x8ca8, ...list(0x8ce0));
    g.glBindFramebuffer(0x8d40, dst.f); await expect(g, 2, 2, WHITE, 'inside'); await expect(g, 14, 14, [0, 0, 0, 255], 'outside');
    const e = (await pixels(g, 8, 7))[0]; if (e < 30 || e > 225) throw new Error(`the diagonal is not smooth: ${e}`);
  },
  // What the system's compositor sends for a layer turned in space, as home screen effects do: a matrix whose w depends on
  // the position, no depth buffer and no culling, neighbours in back-to-front order, and smooth edges from derivatives.
  async 'layers turned in perspective'(g) {
    const S = 64, EYE = 88, turned = (degrees, half) => {
      const a = degrees * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), H = S / 2; // about the vertical axis; z = -x sin a, w = 1 - z / EYE
      return { m: f32(half * c / H, 0, 0, half * s / EYE, 0, half / H, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1), screen: (u) => u * half * c / (1 + u * half * s / EYE), from: (x) => x / (c - x * s / EYE) / half, w: (u) => 1 + u * half * s / EYE };
    };
    const vs = (d = '') => `#version 300 es
in highp vec4 a_pos; in highp vec2 a_uv; in lowp vec4 a_col; uniform highp mat4 u_m; out highp vec2 v_uv; out lowp vec4 v_col;
void main(){ gl_Position=u_m*a_pos; v_uv=a_uv; v_col=a_col; ${d}}`;
    const draw = (colours = null) => {
      g.n42ClientData(0, 16, 0, QUAD); g.n42ClientArray(0, 0, 2, 0x1406, 0, 0, 0); g.n42ClientArray(0, 1, 2, 0x1406, 0, 0, 8); g.glEnableVertexAttribArray(0); g.glEnableVertexAttribArray(1);
      if (colours) { g.n42ClientData(1, 4, 0, colours); g.n42ClientArray(0, 2, 4, 0x1401, 1, 1, 0); g.glEnableVertexAttribArray(2); } else g.glDisableVertexAttribArray(2);
      g.glDrawElements(4, 6, 0x1403, u16(0, 1, 2, 2, 1, 3));
    };
    const clear = () => { g.glClearColor(0, 0, 0, 0); g.glClear(0x4000); }, centre = (x) => x + 0.5 - S / 2;
    const p = await program(g, vs()), m = await p.u('u_m'), page = turned(60, 28); target(g, S, S);
    // The middle of the picture stays on the axis although the near half covers more of the screen.
    texture(g, 2, 1, u8(...RED, ...GREEN)); g.glUniform1f(p.mix, 1); g.glUniformMatrix4fv(m, 1, 0, page.m); clear(); draw();
    const [left, right] = [page.screen(-1), page.screen(1)]; if (-left < right * 1.5) throw new Error('the test needs a strong perspective');
    const inside = (x) => S / 2 + x | 0;
    await expect(g, inside(left) + 1, 32, RED, 'near edge'); await expect(g, inside(left) - 2, 32, BLACK, 'left of the near edge'); await expect(g, 30, 32, RED, 'before the axis'); await expect(g, 33, 32, GREEN, 'after the axis');
    await expect(g, inside(right) - 1, 32, GREEN, 'far edge'); await expect(g, inside(right) + 2, 32, BLACK, 'right of the far edge');
    // The far edge is shorter than the near one.
    const near = 28 / page.w(-1), far = 28 / page.w(1);
    await expect(g, inside(right) - 1, inside(far) + 3, BLACK, 'above the far edge'); await expect(g, inside(left) + 1, Math.min(S - 1, inside(near) - 3), RED, 'near corner');
    // Colours at the vertices, which carry soft edges, follow the perspective as well.
    g.glUniform1f(p.mix, 0); clear(); draw(u8(...BLACK, ...WHITE, ...BLACK, ...WHITE));
    for (const x of [20, 32, 40]) { const v = Math.round(255 * (page.from(centre(x)) + 1) / 2); await expect(g, x, 32, [v, v, v, v], 'vertex colour', 3); }
    // Turned away, the back is visible and mirrored; what is drawn later covers what is nearer.
    g.glUniform1f(p.mix, 1); g.glUniformMatrix4fv(m, 1, 0, turned(180, 28).m); clear(); draw(); await expect(g, 10, 32, GREEN, 'mirrored back'); await expect(g, 54, 32, RED, 'mirrored back');
    g.glUniform1f(p.mix, 0); g.glUniformMatrix4fv(m, 1, 0, page.m); clear(); colour(g, RED); draw(); g.glUniformMatrix4fv(m, 1, 0, turned(-60, 28).m); colour(g, BLUE); draw();
    await expect(g, 28, 32, BLUE, 'drawn last, though farther away here'); await expect(g, inside(left) + 1, 32, RED, 'only the first layer');
    // A layer that reaches behind the eye is cut there and does not come back from the other side.
    const big = turned(80, 140); if (big.w(-1) >= 0) throw new Error('the test needs a corner behind the eye');
    g.glUniformMatrix4fv(m, 1, 0, big.m); clear(); colour(g, GREEN); draw(); await expect(g, 0, 32, GREEN, 'towards the eye'); await expect(g, inside(big.screen(1)) - 1, 32, GREEN, 'far edge'); await expect(g, inside(big.screen(1)) + 2, 32, BLACK, 'nothing beyond the far edge'); await expect(g, 63, 32, BLACK, 'nothing from behind');
    // Coverage from the size of a pixel in the layer's own coordinates, on a slightly larger layer: the pixel on the edge is covered as far as the edge reaches into it.
    const e = await program(g, vs('v_uv=a_pos.xy*1.2; gl_Position=u_m*vec4(v_uv,a_pos.zw); '), `#version 300 es
precision mediump float; in highp vec2 v_uv; in lowp vec4 v_col; out vec4 o; void main(){ vec2 c=clamp((1.0-abs(v_uv))/max(fwidth(v_uv),vec2(1e-4))+0.5,0.0,1.0); o=v_col*c.x*c.y; }`);
    g.glUniformMatrix4fv(await e.u('u_m'), 1, 0, turned(60, 24).m); clear(); colour(g, WHITE); g.glEnable(0x0be2); g.glBlendFunc(1, 0x0303); draw(); g.glDisable(0x0be2);
    const all = await pixels(g, 0, 0, S, S), slope = turned(60, 24), value = (x, y) => all[(y * S + x) * 4]; let soft = 0;
    for (let x = inside(slope.screen(-1)) + 3; x < inside(slope.screen(1)) - 2; x++) {
      const edge = S / 2 + 24 / slope.w(slope.from(centre(x))), y = Math.floor(edge), v = value(x, y) / 255;
      if (value(x, y - 3) !== 255 || value(x, y + 2) !== 0) throw new Error(`the slanted edge is not at ${x},${y}: ${value(x, y - 3)} inside, ${value(x, y + 2)} outside`);
      if (Math.abs(v - (edge - y)) > 0.2) throw new Error(`coverage ${v} instead of ${edge - y} at ${x},${y}`);
      soft += v > 0.1 && v < 0.9;
    }
    if (soft < 5) throw new Error(`the slanted edge is not smooth: ${soft} columns`);
    same((await g.get('glGetError')).value, 0, 'error');
  },
  async 'framebuffer fetch'(g) {
    const fs = `#version 300 es
precision highp float; uniform highp sampler2D _gi_fb0; in vec4 v_col; out vec4 o; void main(){ vec4 d=texelFetch(_gi_fb0,ivec2(gl_FragCoord.xy),0); o=vec4(1.0-d.rgb,1.0)*v_col; }`;
    await program(g, VS, fs); target(g, 8, 8); g.glClearColor(0.2, 0.4, 1, 1); g.glClear(0x4000); colour(g, WHITE); g.glEnable(0x0c11); g.glScissor(0, 0, 4, 8); quad(g); quad(g); quad(g);
    await expect(g, 1, 1, [204, 153, 0, 255], 'inverted three times'); await expect(g, 6, 1, [51, 102, 255, 255], 'outside the scissor');
  },
  async 'separable programs'(g) {
    const make = async (type, source) => { const n = fresh(); g.glCreateShaderProgramvEXT(n, type, source); if (await int(g, 'glGetProgramiv', n, 0x8b82) !== 1) throw new Error('separable link'); return n; };
    const vs = await make(0x8b31, VS.replace('in vec4 a_pos; in vec2 a_uv; in vec4 a_col;', 'layout(location=0) in vec4 a_pos; layout(location=1) in vec2 a_uv; layout(location=2) in vec4 a_col;'));
    const f1 = await make(0x8b30, FS), f2 = await make(0x8b30, `#version 300 es\nprecision highp float; in vec4 v_col; uniform vec4 u_add; out vec4 o; void main(){ o=v_col+u_add; }`);
    target(g, 4, 4); const pipe = fresh(); g.glUseProgramStagesEXT(pipe, 1, vs); g.glUseProgramStagesEXT(pipe, 2, f1); g.glBindProgramPipelineEXT(pipe); g.glUseProgram(0);
    const loc = async (p, n) => (await g.get('glGetUniformLocation', p, n)).value;
    g.glProgramUniform4fEXT(vs, await loc(vs, 'u_rect'), 0, 0, 1, 1); g.glProgramUniform1fEXT(f1, await loc(f1, 'u_mix'), 0); colour(g, RED); quad(g); await expect(g, 1, 1, RED, 'first pair');
    g.glUseProgramStagesEXT(pipe, 2, f2); g.glProgramUniform4fvEXT(f2, await loc(f2, 'u_add'), 1, f32(0, 0, 1, 0)); quad(g); await expect(g, 1, 1, [255, 0, 255, 255], 'second pair');
    g.glProgramUniform4fEXT(vs, await loc(vs, 'u_rect'), -0.5, 0, 0.5, 1); g.glClearColor(0, 0, 0, 0); g.glClear(0x4000); quad(g); await expect(g, 3, 1, BLACK, 'changed vertex uniform'); await expect(g, 0, 1, [255, 0, 255, 255], 'changed vertex uniform');
  },
  async 'state of several contexts'(g, { guest }) {
    const p = await program(g); g.glUniform1f(p.mix, 0); const a = target(g, 4, 4); g.glEnable(0x0be2); g.glBlendFunc(1, 1); g.glClearColor(0.2, 0, 0, 1);
    const h = guest.context(9, 2, 7), q = await program(h); h.glUniform1f(q.mix, 0); const b = target(h, 2, 2); h.glClearColor(0, 0, 1, 1); h.glColorMask(1, 1, 0, 1);
    for (let k = 0; k < 3; k++) { g.glClear(0x4000); colour(g, [0, 51, 0, 0]); quad(g); quad(g); h.glClear(0x4000); colour(h, GREEN); quad(h); }
    await expect(g, 3, 3, [51, 102, 0, 255], 'first context'); await expect(h, 1, 1, [0, 255, 0, 255], 'second context');
    // The same names mean different objects in another sharegroup, and the same objects in the same one.
    same((await h.get('glIsTexture', a.t)).value, 0, 'texture of another sharegroup');
    const s = guest.context(10, 2, 1); same((await s.get('glIsTexture', a.t)).value, 1, 'texture of the same sharegroup'); same((await s.get('glIsFramebuffer', a.f)).value, 0, 'framebuffers are not shared');
    guest.put(9, 'n42ContextDestroy', []); g.glClear(0x4000); await expect(g, 0, 0, [51, 0, 0, 255], 'after the other context is gone'); void b;
  },
  async 'deleted objects live while they are used'(g) {
    const p = await program(g); g.glUniform1f(p.mix, 1); const a = target(g, 4, 4), t = texture(g, 1, 1, u8(...GREEN)), f = fresh();
    g.glBindFramebuffer(0x8d40, f); g.glFramebufferTexture2D(0x8d40, 0x8ce0, 0x0de1, t, 0); g.glBindFramebuffer(0x8d40, a.f); g.glDeleteTextures(...list(t));
    same((await g.get('glIsTexture', t)).value, 0, 'name is free'); quad(g); await expect(g, 0, 0, [0, 0, 0, 255], 'the binding is gone');
    g.glBindFramebuffer(0x8d40, f); await expect(g, 0, 0, GREEN, 'the attachment remains'); g.glDeleteProgram(p.p); g.glBindFramebuffer(0x8d40, a.f); g.glClearColor(1, 1, 1, 1); g.glClear(0x4000); quad(g); await expect(g, 0, 0, [0, 0, 0, 255], 'the program in use still draws');
  },
  async 'surfaces shared between contexts'(g, { guest, mem }) {
    // An application renders upside down into a surface, the compositor samples it, the CPU reads it back.
    guest.put(0, 'n42SurfaceCreate', [50, 1, 0, 4, 4, 32, BGRA, 4]);
    const plane = mem.add(50, 4, 4, 32); const p = await program(g); g.glUniform1f(p.mix, 0);
    const rb = fresh(), f = fresh(); g.glBindRenderbuffer(0x8d41, rb); g.n42TexImageSurface(50, 0x8d41, 0x8058, 4, 4, 0x80e1, 0x8367, 1); g.glBindFramebuffer(0x8d40, f); g.glFramebufferRenderbuffer(0x8d40, 0x8ce0, 0x8d41, rb); g.glViewport(0, 0, 4, 4);
    same(await int(g, 'glGetRenderbufferParameteriv', 0x8d41, 0x8d42), 4, 'renderbuffer width');
    g.glClearColor(0, 0, 1, 1); g.glClear(0x4000); colour(g, RED); g.glUniform4f(p.rect, 0, -0.5, 1, 0.5); quad(g); g.n42Present(50, rb, 0);
    const h = guest.context(9, 2, 7), q = await program(h); h.glUniform1f(q.mix, 1); target(h, 4, 4); const t = texture(h, 1, 1, null); h.n42TexImageSurface(50, 0x0de1, 0x1908, 4, 4, 0x80e1, 0x8367, 0); quad(h);
    await expect(h, 0, 0, BLUE, 'top memory row is the top of the window'); await expect(h, 0, 3, RED, 'bottom memory row');
    same(plane.writes, 0, 'composition needs no write-back');
    same((await guest.sync(0, 'n42SurfaceSync', 50)).value, 0, 'sync'); same(plane.writes, 1, 'one write-back'); same([...plane.bytes.subarray(0, 4)].join(), '255,0,0,255', 'BGRA memory, top row'); same([...plane.bytes.subarray(96, 100)].join(), '0,0,255,255', 'BGRA memory, bottom row');
    await guest.sync(0, 'n42SurfaceSync', 50); same(plane.writes, 1, 'nothing new to write');
    // The CPU changes one row; both users see it.
    plane.bytes.set([0, 255, 0, 255], 32); plane.dirty = [1, 1]; guest.put(0, 'n42SurfaceInvalidate', [50, 2, 1, 1]); quad(h); await expect(h, 0, 1, GREEN, 'CPU row in the compositor'); await expect(h, 0, 0, BLUE, 'other rows stay');
    await expect(g, 0, 2, GREEN, 'CPU row in the inverted target');
    h.glDeleteTextures(...list(t)); await guest.sync(0, 'n42SurfaceDestroy', 50, 1); same(guest.renderer.surfaces.size, 0, 'surface is gone');
  },
  async 'write-back of half-float surfaces'(g, { guest, mem }) {
    // iOS renders into 'b32a' planes: two half floats per pixel.
    guest.put(0, 'n42SurfaceCreate', [70, 1, 0, 2, 2, 16, 0x62333261, 4]); const plane = mem.add(70, 2, 2, 16);
    const p = await program(g, VS, `#version 300 es\nprecision highp float; uniform vec4 u_value; out vec4 o; void main(){ o=u_value; }`), value = await p.u('u_value');
    const t = texture(g, 1, 1, null), f = fresh(); g.n42TexImageSurface(70, 0x0de1, 0x8227, 2, 2, 0x8227, 0x8d61, 0); g.glBindFramebuffer(0x8d40, f); g.glFramebufferTexture2D(0x8d40, 0x8ce0, 0x0de1, t, 0); g.glViewport(0, 0, 2, 2);
    const half = () => [...new Uint16Array(plane.bytes.buffer, 16, 4)].map((x) => x.toString(16)).join();
    for (const [v, want] of [[[-2.5, 1000], 'c100,63d0'], [[1 / 3, 0.5], '3555,3800'], [[6.103515625e-5, 65504], '400,7bff'], [[0, 1], '0,3c00']]) {
      g.glUniform4f(value, v[0], v[1], 0, 0); quad(g); same((await guest.sync(0, 'n42SurfaceSync', 70)).value, 0, 'sync'); same(half(), `${want},${want}`, `halves of ${v}`);
    }
    same(plane.bytes[8], 0, 'padding'); g.glDeleteFramebuffers(...list(f)); g.glDeleteTextures(...list(t)); await guest.sync(0, 'n42SurfaceDestroy', 70, 1);
  },
  async 'queries, fences and frame pacing'(g, { guest }) {
    const p = await program(g); g.glUniform1f(p.mix, 0); target(g, 4, 4); const [a, b] = [fresh(), fresh()];
    g.glBeginQueryEXT(0x8c2f, a); quad(g); g.glEndQueryEXT(0x8c2f); g.glEnable(0x0c11); g.glScissor(0, 0, 0, 0); g.glBeginQueryEXT(0x8c2f, b); quad(g); g.glEndQueryEXT(0x8c2f);
    same(await int(g, 'glGetQueryObjectuivEXT', a, 0x8866), 1, 'visible'); same(await int(g, 'glGetQueryObjectuivEXT', b, 0x8866), 0, 'hidden');
    g.glFenceSyncAPPLE(77, 0x9117, 0); same((await g.get('glClientWaitSyncAPPLE', 77, 1, 0)).value, 0x911a, 'fence');
    for (let k = 0; k < 4; k++) g.n42Present(0, 0, 0); same((await g.get('n42FrameSync', 0)).value, 0, 'frame sync'); same(guest.renderer.framesInFlight(guest.renderer.contexts.get(1)), 0, 'no frame in flight');
  },
  async 'copies and pixel reads'(g) {
    const p = await program(g); g.glUniform1f(p.mix, 1); target(g, 4, 4); g.glClearColor(1, 0, 0, 0.5); g.glClear(0x4000);
    const t = fresh(); g.glBindTexture(0x0de1, t); g.glCopyTexImage2D(0x0de1, 0, 0x1906, 0, 0, 2, 2, 0); g.glTexParameteri(0x0de1, 0x2801, 0x2600); quad(g); await expect(g, 1, 1, [0, 0, 0, 128], 'alpha copy');
    const bgra = (await g.get('glReadPixels', 0, 0, 1, 1, 0x80e1, 0x1401, 4)).out[0]; same([...bgra].join(), '0,0,0,128', 'BGRA read'); g.glClearColor(1, 0.5, 0, 1); g.glClear(0x4000);
    same(new Uint16Array((await g.get('glReadPixels', 0, 0, 1, 1, 0x80e1, 0x8366, 4)).out[0].buffer)[0], 0xfe00, '1555 read');
    const outside = await pixels(g, 3, 3, 2, 1); same([...outside.subarray(0, 4)].join(), '255,128,0,255', 'partly outside');
  },
  async 'hostile arguments'(g, { guest }) {
    const p = await program(g); target(g, 4, 4); g.glUniform1f(p.mix, 0);
    const bad = [
      () => g.glTexImage2D(0x0de1, 0, 0x1908, 64, 64, 0, 0x1908, 0x1401, u8(1, 2, 3)), () => g.glTexImage2D(0x0de1, 0, 0x1908, -1, 4, 0, 0x1908, 0x1401, null), () => g.glTexImage2D(0x0de1, 99, 0x1908, 1, 1, 0, 0x1908, 0x1401, null),
      () => g.glDrawElements(4, 1 << 30, 0x1403, u16(0)), () => g.glDrawElements(4, 6, 0x1403, { offset: 0xfffffff0 }), () => g.glDrawArrays(99, 0, 3), () => g.glDrawArrays(4, -5, 3), () => g.glVertexAttribPointer(99, 4, 0x1406, 0, 0, { offset: 0 }),
      () => g.glBufferData(0x8892, 0x7fffffff, null, 0x88e4), () => g.glUniform4fv(0, 1000, f32(1)), () => g.glUniform1i(12345, 1), () => g.glActiveTexture(0xffffffff), () => g.n42ClientData(77, 4, 0, u8(1)), () => g.n42ClientData(0, 0xffffffff, 0xffffffff, u8(1)),
      () => g.n42ClientArray(0, 0, 4, 0x1406, 0, 99, 0), () => g.n42TexImageSurface(1234, 0x0de1, 0, 1, 1, 0, 0, 0), () => g.glCompressedTexImage2D(0x0de1, 0, 0x8c00, 8, 8, 0, 32, u8(1)), () => g.glDeleteTextures(0xffffffff, new Uint32Array([1, 2])), () => g.glFramebufferTexture2D(0x8d40, 0x1234, 0x0de1, 1, 0),
      () => g.glRenderbufferStorage(0x8d41, 0x8058, 1 << 30, 1), () => g.glLinkProgram(4242), () => g.glClear(0xffffffff), () => g.glCopyTexSubImage2D(0x0de1, 5, 0, 0, 0, 0, 9, 9), () => g.glBlitFramebuffer(0, 0, 1, 1, 0, 0, 1, 1, 0xffff, 1), () => g.glDrawBuffers(...list(1)),
    ];
    for (const f of bad) f();
    guest.run();
    for (let k = 0; k < 8; k++) await g.get('glGetError');
    // Vertices far outside the buffer: whatever the GPU does, the next frame must be right.
    const vb = fresh(); g.glBindBuffer(0x8892, vb); g.glBufferData(0x8892, 16, f32(0, 0, 0, 0), 0x88e4); g.glVertexAttribPointer(0, 4, 0x1406, 0, 0, { offset: 0x7ffffff0 }); g.glEnableVertexAttribArray(0); g.glDrawArrays(4, 0, 300000); g.glVertexAttribPointer(0, 2, 0x140c, 0, 0, { offset: 8 }); g.glDrawArrays(4, 0, 300000);
    g.glBindBuffer(0x8892, 0); colour(g, GREEN); quad(g); await expect(g, 1, 1, GREEN, 'still draws');
    same((await g.get('glGetIntegerv', 0x7777, 4)).ok, false, 'unknown query'); same((await guest.sync(555, 'glGetError')).ok, false, 'unknown context');
  },
  async 'queries of state and strings'(g) {
    g.glEnable(0x0be2); g.glBlendFuncSeparate(1, 0x0303, 1, 1); g.glViewport(1, 2, 3, 4);
    same(await int(g, 'glGetIntegerv', 0x80c8), 0x0303, 'blend destination'); same([...new Int32Array((await g.get('glGetIntegerv', 0x0ba2, 16)).out[0].buffer)].join(), '1,2,3,4', 'viewport'); same(await int(g, 'glGetIntegerv', 0x0d33), 4096, 'texture size');
    const s = await g.get('glGetString', 0x1f03, 4096), t = new TextDecoder().decode(s.out[0].subarray(0, s.value)); if (!t.includes('GL_APPLE_texture_format_BGRA8888')) throw new Error(t);
    // Labels are not kept unless debugging asks for them.
    const t0 = texture(g, 1, 1, null); g.glLabelObjectEXT(0x1702, t0, 4, 'name'); same(new Uint32Array((await g.get('glGetObjectLabelEXT', 0x1702, t0, 16, 4, 16)).out[0].buffer)[0], 0, 'label length');
    const p = await program(g); same((await g.get('glGetAttribLocation', p.p, 'a_col')).value, 2, 'attribute'); const n = await int(g, 'glGetProgramiv', p.p, 0x8b86); same(n, 3, 'active uniforms');
    const v = (await g.get('glGetUniformfv', p.p, p.rect, 16)).out[0]; same([...new Float32Array(v.buffer)].join(), '0,0,1,1', 'uniform value');
  },
};

// ---- ES 1.1 ----
const flat = (e, c) => e.glColor4f(...c.map((x) => x / 255));
function quad1(e, z = 0) {
  e.n42ClientData(0, 24, 0, f32(-1, -1, z, 0, 0, 0, 1, -1, z, 1, 0, 0, -1, 1, z, 0, 1, 0, 1, 1, z, 1, 1, 0));
  e.n42ClientArray(0x8074, 0, 3, 0x1406, 0, 0, 0); e.n42ClientArray(0x8078, 0, 2, 0x1406, 0, 0, 12); e.glEnableClientState(0x8074); e.glEnableClientState(0x8078); e.glDrawArrays(5, 0, 4);
}
/** Every scene gets a fresh guest with ES 1.1 context `e` and an 8x8 target. */
export const scenes1 = {
  async 'ES 1.1 colour, matrices and stacks'(e) {
    flat(e, RED); e.glMatrixMode(0x1701); e.glLoadIdentity(); e.glOrthof(0, 8, 0, 8, -1, 1); e.glMatrixMode(0x1700); e.glLoadIdentity(); e.glPushMatrix(); e.glTranslatef(2, 2, 0); e.glScalef(2, 2, 1); quad1(e); e.glPopMatrix();
    await expect(e, 1, 1, RED, 'translated'); await expect(e, 5, 5, BLACK, 'outside'); flat(e, GREEN); e.glTranslatex(6 << 16, 6 << 16, 0); e.glRotatef(90, 0, 0, 1); e.glScalef(2, 1, 1); quad1(e); await expect(e, 6, 7, GREEN, 'rotated'); await expect(e, 4, 6, BLACK, 'rotated, outside');
    e.glPopMatrix(); same((await e.get('glGetError')).value, 0x0504, 'stack underflow'); same(await int(e, 'glGetIntegerv', 0x0ba3), 1, 'stack depth');
  },
  async 'ES 1.1 texture environments'(e) {
    e.glEnable(0x0de1); flat(e, [128, 255, 0, 128]); const run = async (mode, format, data, want, what) => { texture(e, 1, 1, data, format); e.glTexEnvi(0x2300, 0x2200, mode); quad1(e); await expect(e, 3, 3, want, what, 2); };
    const T = u8(255, 128, 64, 128);
    await run(0x2100, 0x1908, T, [128, 128, 0, 64], 'modulate'); await run(0x1e01, 0x1908, T, [255, 128, 64, 128], 'replace'); await run(0x2101, 0x1908, T, [192, 191, 32, 128], 'decal'); await run(0x0104, 0x1908, u8(64, 0, 64, 255), [192, 255, 64, 128], 'add');
    await run(0x2100, 0x1906, u8(128, 0, 0, 0), [128, 255, 0, 64], 'modulate alpha texture'); await run(0x1e01, 0x1906, u8(99, 0, 0, 0), [128, 255, 0, 99], 'replace alpha texture'); await run(0x1e01, 0x1907, u8(1, 2, 3, 0), [1, 2, 3, 128], 'replace RGB texture');
    e.glTexEnvfv(0x2300, 0x2201, f32(0, 0, 1, 1)); await run(0x0be2, 0x1908, u8(255, 0, 255, 255), [0, 255, 255, 128], 'blend');
    for (const [k, v] of [[0x8571, 0x8575], [0x8580, 0x1702], [0x8581, 0x8577], [0x8582, 0x8576], [0x8592, 0x0300], [0x8572, 0x1e01], [0x8588, 0x8576]]) e.glTexEnvi(0x2300, k, v);
    e.glTexEnvfv(0x2300, 0x2201, f32(1, 0, 0.5, 1)); await run(0x8570, 0x1908, u8(10, 20, 30, 40), [10, 255, 15, 255], 'combine: interpolate');
    e.glDisable(0x0de1); quad1(e); await expect(e, 3, 3, [128, 255, 0, 128], 'disabled unit');
  },
  async 'ES 1.1 two units and texture matrix'(e) {
    const a = u8(...RED, ...GREEN); e.glEnable(0x0de1); texture(e, 2, 1, a); e.glActiveTexture(0x84c1); e.glEnable(0x0de1); texture(e, 1, 1, u8(255, 128, 0, 255)); e.glActiveTexture(0x84c0);
    flat(e, WHITE); e.glMatrixMode(0x1702); e.glTranslatef(0.5, 0, 0); e.glScalef(0.5, 1, 1); quad1(e); await expect(e, 0, 0, [0, 128, 0, 255], 'second texel times unit 1'); await expect(e, 7, 7, [0, 128, 0, 255], 'second texel times unit 1');
  },
  async 'ES 1.1 lighting'(e) {
    e.glEnable(0x0b50); e.glEnable(0x4000); e.glNormal3f(0, 0, 1); for (const [k, v] of [[0x1201, [1, 0.5, 0, 1]], [0x1200, [0, 0, 0, 1]], [0x1203, [0, 0, 1, 0]]]) e.glLightfv(0x4000, k, f32(...v));
    e.glLightModelfv(0x0b53, f32(0, 0, 0, 1)); e.glMaterialfv(0x0408, 0x1201, f32(1, 1, 1, 0.5)); quad1(e); await expect(e, 3, 3, [255, 128, 0, 128], 'facing light'); e.glNormal3f(0, 0.8660254, 0.5); quad1(e); await expect(e, 3, 3, [128, 64, 0, 128], '60 degrees', 2);
    e.glNormal3f(0, 0, 1); e.glEnable(0x0b57); flat(e, [0, 255, 255, 255]); quad1(e); await expect(e, 3, 3, [0, 128, 0, 255], 'colour material', 2);
    e.glLightfv(0x4000, 0x1203, f32(0, 0, 2, 1)); e.glLightf(0x4000, 0x1207, 0); e.glLightf(0x4000, 0x1208, 0.5); flat(e, WHITE); quad1(e);
    // Lit per vertex: every corner is sqrt(6) away, so 1 / (0.5 sqrt 6) for distance times 2 / sqrt 6 for the angle.
    await expect(e, 4, 4, [170, 85, 0, 255], 'positional light with attenuation', 2);
  },
  async 'ES 1.1 fog, alpha test and clip planes'(e) {
    e.glEnable(0x0b60); e.glFogx(0x0b65, 0x2601); e.glFogf(0x0b63, 0); e.glFogf(0x0b64, 1); e.glFogfv(0x0b66, f32(0, 0, 1, 1)); flat(e, RED); quad1(e, -0.5); await expect(e, 3, 3, [128, 0, 128, 255], 'half fog', 2); e.glDisable(0x0b60);
    e.glClearColor(0, 0, 0, 0); e.glClear(0x4000); e.glEnable(0x0bc0); e.glAlphaFunc(0x0204, 0.5); flat(e, [255, 0, 0, 100]); quad1(e); await expect(e, 3, 3, BLACK, 'alpha test rejects'); flat(e, [255, 0, 0, 200]); quad1(e); await expect(e, 3, 3, [255, 0, 0, 200], 'alpha test passes'); e.glDisable(0x0bc0);
    e.glClear(0x4000); e.glClipPlanef(0x3000, f32(1, 0, 0, 0)); e.glEnable(0x3000); quad1(e); await expect(e, 1, 1, BLACK, 'clipped'); await expect(e, 6, 6, [255, 0, 0, 200], 'kept');
  },
  async 'ES 1.1 points, sprites, buffers and fixed arrays'(e) {
    e.glClearColor(0, 0, 0, 0); e.glClear(0x4000); e.glEnableClientState(0x8074); e.glPointSize(4); flat(e, GREEN); e.n42ClientData(0, 8, 0, new Int32Array([0, 0])); e.n42ClientArray(0x8074, 0, 2, 0x140c, 0, 0, 0); e.glDrawArrays(0, 0, 1); await expect(e, 3, 3, GREEN, 'point'); await expect(e, 0, 0, BLACK, 'around the point');
    e.glEnable(0x0de1); e.glEnable(0x8861); e.glTexEnvi(0x8861, 0x8862, 1); texture(e, 2, 1, u8(...RED, ...BLUE)); flat(e, WHITE); e.n42ClientData(0, 8, 0, f32(0, 0)); e.n42ClientArray(0x8074, 0, 2, 0x1406, 0, 0, 0); e.glDrawArrays(0, 0, 1); await expect(e, 2, 3, RED, 'sprite left'); await expect(e, 5, 3, BLUE, 'sprite right'); e.glDisable(0x0de1);
    const vb = fresh(), d = new Uint8Array(4 * 12), v = new DataView(d.buffer); [[-1, -1], [1, -1], [-1, 1], [1, 1]].forEach(([x, y], k) => { v.setInt16(k * 12, x, true); v.setInt16(k * 12 + 2, y, true); d.set([0, 0, 255, 255], k * 12 + 8); });
    e.glBindBuffer(0x8892, vb); e.glBufferData(0x8892, 48, d, 0x88e4); e.glVertexPointer(2, 0x1402, 12, { offset: 0 }); e.glEnableClientState(0x8076); e.glColorPointer(4, 0x1401, 12, { offset: 8 }); e.glDrawArrays(5, 0, 4); await expect(e, 0, 7, BLUE, 'interleaved buffer');
  },
  async 'ES 1.1 draw texture and matrix palette'(e) {
    e.glClearColor(0, 0, 0, 0); e.glClear(0x4000); e.glEnable(0x0de1); texture(e, 2, 2, u8(...RED, ...GREEN, ...BLUE, ...WHITE)); e.glTexParameteriv(0x0de1, 0x8b9d, new Int32Array([1, 0, 1, 2])); flat(e, WHITE); e.glDrawTexiOES(2, 2, 0, 4, 4);
    await expect(e, 3, 3, GREEN, 'lower half'); await expect(e, 5, 5, WHITE, 'upper half'); await expect(e, 1, 1, BLACK, 'outside'); e.glDisable(0x0de1);
    e.glClear(0x4000); e.glEnable(0x8840); e.glMatrixMode(0x8840); e.glCurrentPaletteMatrixOES(1); e.glLoadMatrixf(f32(0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 1, 0, 0.5, 0.5, 0, 1)); e.glEnableClientState(0x8844); e.glEnableClientState(0x86ad); flat(e, RED);
    e.n42ClientData(1, 8, 0, new Uint8Array(new Uint32Array([1, 0x3f800000, 1, 0x3f800000, 1, 0x3f800000, 1, 0x3f800000]).buffer)); e.n42ClientArray(0x8844, 0, 1, 0x1401, 0, 1, 0); e.n42ClientArray(0x86ad, 0, 1, 0x1406, 0, 1, 4); quad1(e); await expect(e, 6, 6, RED, 'moved by palette matrix 1'); await expect(e, 1, 1, BLACK, 'elsewhere');
  },
};
