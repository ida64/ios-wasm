// Runs the scenes and the benchmark in a worker on an OffscreenCanvas, as the emulator does.
import { createContext } from '../worker.js';
import { Guest } from './guest.js';
import { memory, scenes, scenes1, target } from './scenes.js';
import { bench } from './bench.js';
import { hostScenes } from './hosted.js';

self.addEventListener('message', async ({ data }) => {
  if (data.type !== 'test') return;
  const { ops, only } = data, results = [];
  let gl = createContext(data.canvas);
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  const about = { gpu: info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER), agent: navigator.userAgent, isolated: self.crossOriginIsolated };
  const run = async (name, f) => {
    if (only && !name.includes(only)) return;
    // Every scene has its own WebGL context: the renderer relies on GL's initial state.
    gl = createContext(new OffscreenCanvas(640, 1136));
    const start = performance.now();
    try { const extra = await f(); results.push({ name, ok: true, ms: performance.now() - start, extra }); } catch (e) { results.push({ name, ok: false, error: `${e.message}\n${e.stack?.split('\n').slice(1, 4).join('\n')}` }); }
    gl.getExtension('WEBGL_lose_context').loseContext();
  };
  const one = (api, scene) => async () => {
    const mem = memory(), guest = new Guest(gl, ops, { hooks: mem.hooks }), g = guest.context(1, api, 1);
    if (api === 1) target(g, 8, 8);
    try { await scene(g, { guest, mem }); } catch (e) { e.message += guest.logs.length ? ` [log: ${guest.logs.join('; ')}]` : ''; throw e; }
    const error = gl.getError();
    if (error && !scene.name.startsWith('hostile')) throw new Error(`WebGL error ${error.toString(16)} left behind [log: ${guest.logs.join('; ')}]`);
    for (const id of [...guest.renderer.contexts.keys()]) guest.renderer.destroyContext(id);
    for (const id of [...guest.renderer.shares.keys()]) guest.renderer.destroyShare(id);
    if (guest.renderer.imageBytes) throw new Error(`${guest.renderer.imageBytes} bytes of textures leaked`);
  };
  for (const [name, scene] of Object.entries(scenes)) await run(name, one(2, scene));
  for (const [name, scene] of Object.entries(scenes1)) await run(name, one(1, scene));
  for (const [name, scene] of Object.entries(hostScenes)) await run(name, () => scene(gl, ops, data.module));
  await run('home screen load', () => bench(gl, ops));
  self.postMessage({ about, results });
});
