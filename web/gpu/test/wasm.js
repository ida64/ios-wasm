// Shader translation and texture decoding by the emulator's wasm module, run on this worker.
import { Host } from '../host.js';
import { Guest } from './guest.js';
import { expect, fresh, program, quad, target, texture } from './scenes.js';
import { MEMORY_PAGES } from '../../runtime.js';

const VS = `attribute vec4 a_pos; attribute vec2 a_uv; attribute vec4 a_col; varying vec2 v_uv; varying vec4 v_col; uniform vec4 u_rect;
void main(){ v_uv=a_uv; v_col=a_col; gl_Position=vec4(a_pos.xy*u_rect.zw+u_rect.xy,a_pos.zw); }`;

export async function startHost(gl, ops, module) {
  const memory = new WebAssembly.Memory({ ...MEMORY_PAGES, shared: true }), nothing = () => 0, imports = { env: { memory } };
  for (const i of WebAssembly.Module.imports(module)) if (i.kind === 'function') (imports[i.module] ??= {})[i.name] = nothing;
  const instance = await WebAssembly.instantiate(module, imports);
  instance.exports.control_address();
  const host = new Host({ exports: instance.exports, memory }, () => {});
  if (host.operations() !== ops.trim().split('\n').map((l) => l.split(' ').slice(0, 2).join(' ')).join('\n')) throw new Error('the module was built from another ops.txt');
  const hooks = { canDecodeTextures: true };
  for (const n of ['compileShader', 'linkShaders', 'hostName', 'guestName', 'decodeTexture']) hooks[n] = host[n].bind(host);
  const guest = new Guest(gl, ops, { hooks }), g = guest.context(1, 2, 1);
  target(g, 8, 8);
  // `sample` and `texture` are keywords in ESSL 3.00.
  const p = await program(g, VS, `precision mediump float; varying vec2 v_uv; varying vec4 v_col; uniform sampler2D texture; uniform float sample[2]; void main(){ gl_FragColor=mix(v_col,texture2D(texture,v_uv),sample[1]); }`);
  const location = await p.u('sample[1]');
  if (location < 0 || (await p.u('texture')) < 0) throw new Error('renamed uniforms are not found');
  texture(g, 1, 1, new Uint8Array([10, 20, 30, 40])); g.glUniform1f(location, 1); quad(g); await expect(g, 1, 1, [10, 20, 30, 40], 'translated shader');
  const fetch = await program(g, VS, `#extension GL_EXT_shader_framebuffer_fetch : require
precision mediump float; varying vec4 v_col; void main(){ gl_FragColor=vec4(vec3(1.0)-gl_LastFragData[0].rgb,1.0); }`);
  g.glClearColor(1, 0, 0.2, 1); g.glClear(0x4000); quad(g); await expect(g, 3, 3, [0, 255, 204, 255], 'framebuffer fetch'); void fetch;
  // Smooth edges of turned layers: derivatives come from an extension, and what lies behind is read with a projected coordinate.
  const edge = await program(g, `attribute highp vec4 a_pos; uniform highp mat4 u_m; varying highp vec2 v_uv; varying highp vec3 v_behind;
void main(){ gl_Position=u_m*a_pos; v_uv=a_pos.xy*2.0; v_behind=vec3(gl_Position.xy*0.5+0.5*gl_Position.w,gl_Position.w); }`, `#extension GL_OES_standard_derivatives : require
varying highp vec2 v_uv; varying highp vec3 v_behind; uniform lowp sampler2D u_tex;
void main(){ mediump vec2 c=clamp((1.-abs(v_uv))/max(fwidth(v_uv),vec2(1e-4))+.5,0.,1.); gl_FragColor=texture2DProj(u_tex,v_behind)*c.x*c.y; }`);
  // w is 1 + x / 2, so the edges at x = -0.5 and 0.5 appear at -2/3 and 2/5: pixels 1.33 and 5.6 of 8.
  g.glUniformMatrix4fv(await edge.u('u_m'), 1, 0, new Float32Array([1, 0, 0, 0.5, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])); texture(g, 2, 1, new Uint8Array([255, 0, 0, 255, 0, 0, 255, 255])); g.glClearColor(0, 0, 0, 0); g.glClear(0x4000); quad(g);
  await expect(g, 0, 4, [0, 0, 0, 0], 'outside the turned layer'); await expect(g, 3, 4, [255, 0, 0, 255], 'behind the near half'); await expect(g, 4, 4, [0, 0, 255, 255], 'behind the far half'); await expect(g, 5, 4, [0, 0, 153, 153], 'far edge', 30); await expect(g, 7, 4, [0, 0, 0, 0], 'beyond the far edge');
  // Both colours of every 4x4 block are opaque pure red, so the modulation bits do not matter.
  const block = new Uint8Array(32); for (let k = 0; k < 4; k++) block.set([0x55, 0x55, 0x55, 0x55, 0x00, 0xfc, 0x00, 0xfc], k * 8);
  g.glUseProgram(p.p); const t = fresh(); g.glBindTexture(0x0de1, t); g.glTexParameteri(0x0de1, 0x2801, 0x2600); g.glCompressedTexImage2D(0x0de1, 0, 0x8c02, 8, 8, 0, 32, block); quad(g); await expect(g, 4, 4, [255, 0, 0, 255], 'PVRTC', 4);
  // Clip distances are emulated in the paired fragment shader.
  await program(g, `#extension GL_APPLE_clip_distance : require
${VS.replace('void main(){', 'void main(){ gl_ClipDistance[0]=a_pos.x;')}`, 'precision mediump float; varying vec4 v_col; void main(){ gl_FragColor=v_col; }');
  g.glVertexAttrib4f(2, 0, 1, 0, 1); g.glClearColor(0, 0, 0, 0); g.glClear(0x4000); g.glEnable(0x3000); quad(g); await expect(g, 6, 4, [0, 255, 0, 255], 'clip distance keeps'); await expect(g, 1, 4, [0, 0, 0, 0], 'clip distance discards');
  g.glDisable(0x3000); quad(g); await expect(g, 1, 4, [0, 255, 0, 255], 'clip distance disabled');
  // A wrong shader reports the guest's own names.
  const bad = fresh(); g.glCreateShader(bad, 0x8b30); g.glShaderSource(bad, 'void main(){ gl_FragColor=missing; }'); g.glCompileShader(bad);
  const status = (await g.get('glGetShaderiv', bad, 0x8b81, 4)).out[0][0], log = new TextDecoder().decode((await g.get('glGetShaderInfoLog', bad, 256, 4, 256)).out[1]);
  if (status !== 0 || !log.includes('missing')) throw new Error(`bad shader: status ${status}, log ${log}`);
  if (guest.logs.some((l) => !l.startsWith('shader'))) throw new Error(guest.logs.join('; '));
  return 'translated and decoded by n42.wasm';
}
