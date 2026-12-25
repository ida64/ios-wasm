// The GPU worker: executes the guest's GL commands on WebGL2 and shows the display at every vertical sync.
import { CONTROL, RUN, STATE, reportError, setState, startThread } from '../runtime.js';
import { Commands } from './commands.js';
import { Host, newFrame } from './host.js';
import { Presenter } from './present.js';
import { Renderer } from './renderer.js';

/** Longest time spent on commands before the event loop can present a frame. */
const SLICE_MS = 6;
/** Blocking wait for the next command: short enough not to delay a frame, long enough to catch call sequences. */
const SPIN_MS = 0.5;
const REPORT_MS = 5000;

export function createContext(canvas) {
  return canvas.getContext('webgl2', {
    alpha: false, antialias: false, depth: false, stencil: false, desynchronized: true, powerPreference: 'high-performance', preserveDrawingBuffer: false,
  });
}

/** Lets the event loop run once, without the clamping of setTimeout. */
const channel = new MessageChannel();
let resume = null;
channel.port1.onmessage = () => { const f = resume; resume = null; f?.(); };
const yieldNow = () => new Promise((done) => { resume = done; channel.port2.postMessage(0); });

class GpuWorker {
  /** `debug` keeps the names that the guest gives its GL objects. */
  constructor(thread, canvas, debug) {
    this.thread = thread;
    this.gl = createContext(canvas);
    if (!this.gl) throw new Error('This browser does not offer WebGL 2, which the emulator needs for graphics.');
    this.log = (message) => self.postMessage({ type: 'log', message });
    this.host = new Host(thread, this.log);
    this.renderer = new Renderer(this.gl, { ...bindAll(this.host), keepLabels: !!debug });
    this.presenter = new Presenter(this.renderer, this.host);
    this.commands = null;
    this.frame = newFrame();
    this.stopped = false;
    this.lastFrame = 0;
    this.reported = 0; this.nextReport = 0;
    this.frames = 0; this.vsyncs = 0; this.busy = 0; this.worst = 0; this.since = performance.now();
    canvas.addEventListener('webglcontextlost', (event) => { event.preventDefault(); this.fail(new Error('The browser lost the graphics context. Press Start to begin again.')); });
  }
  get running() { return !this.stopped && Atomics.load(this.thread.words, this.thread.control / 4 + CONTROL.RUN) !== RUN.STOP; }
  fail(error) {
    if (this.stopped) return;
    this.reportCommands(); this.stopped = true; this.commands?.fail(); reportError(this.thread, error);
  }
  /** Connects to the ring once the machine exists. */
  connect() {
    const base = this.thread.exports.gpu_ring() >>> 0;
    if (base) this.commands = new Commands(this.renderer, this.host.operations(), this.thread.memory.buffer, base);
  }
  async pump() {
    while (this.running) {
      if (!this.commands) {
        this.connect();
        if (!this.commands) { await new Promise((done) => setTimeout(done, 20)); continue; }
      }
      const c = this.commands;
      if (!c.empty()) {
        const start = performance.now();
        const more = c.run(SLICE_MS);
        this.busy += performance.now() - start;
        if (more) { await yieldNow(); continue; }
      }
      c.wait(SPIN_MS);
      if (!c.empty()) continue;
      // Fences and queries only make progress while the event loop runs.
      if (c.hasPending) { await yieldNow(); c.settle(); continue; }
      await (c.waitAsync(50) ?? yieldNow());
    }
  }
  vsync = (time) => {
    if (!this.running) return;
    requestAnimationFrame(this.vsync);
    try {
      // Without a display description the screen is black.
      if (!this.host.scanout(this.frame)) return;
      // Only new guest pictures count as frames; repeating the last one at 60 Hz is not speed.
      if (this.presenter.show(this.frame)) {
        Atomics.add(this.thread.words, this.thread.control / 4 + CONTROL.FRAMES, 1);
        if (this.lastFrame) this.worst = Math.max(this.worst, time - this.lastFrame);
        this.lastFrame = time; this.frames++;
      }
    } catch (error) { this.fail(error); return; }
    this.vsyncs++;
    if (time - this.since >= 1000) this.publish(time);
  };
  /** Sends the operation counts when there were new commands. */
  reportCommands() {
    const c = this.commands;
    if (!c || c.total === this.reported) return;
    this.reported = c.total; self.postMessage({ type: 'gpu-report', ...c.report() });
  }
  publish(time) {
    if (time >= this.nextReport) { this.nextReport = time + REPORT_MS; this.reportCommands(); }
    const s = this.renderer.stats, p = this.presenter, seconds = (time - this.since) / 1000, per = (n) => Math.round(n / seconds);
    self.postMessage({
      type: 'gpu-stats', fps: this.frames / seconds, frameMs: this.frames ? 1000 * seconds / this.frames : 0, frameMsMax: this.worst,
      cpuMs: this.busy / Math.max(1, this.frames), vsyncs: per(this.vsyncs),
      guestFps: s.presents / seconds, draws: per(s.draws), uploads: per(s.uploads), uploadBytes: per(s.uploadBytes), readbacks: per(s.readbacks), readbackBytes: per(s.readbackBytes),
      snapshots: per(s.snapshots), skipped: per(s.skipped), contexts: this.renderer.contexts.size, textureBytes: this.renderer.imageBytes,
      scanoutDirect: per(p.direct), scanoutMissed: per(p.missed),
    });
    for (const key in s) s[key] = 0;
    p.direct = p.missed = 0; this.frames = this.vsyncs = 0; this.busy = 0; this.worst = 0; this.since = time;
  }
  async run() {
    requestAnimationFrame(this.vsync);
    try { await this.pump(); } catch (error) { this.fail(error); }
    if (this.stopped) return;
    this.reportCommands(); this.commands?.fail(); this.stopped = true;
    setState(this.thread, STATE.STOPPED);
  }
}
/** The renderer calls its hooks as plain functions. */
function bindAll(host) {
  const hooks = { canDecodeTextures: host.canDecodeTextures, log: host.log };
  for (const name of Object.getOwnPropertyNames(Host.prototype)) if (name !== 'constructor') hooks[name] = host[name].bind(host);
  return hooks;
}

self.onmessage = async ({ data }) => {
  if (data.type !== 'start') return;
  let thread = null;
  try {
    thread = await startThread(data);
    await new GpuWorker(thread, data.canvas, data.debug).run();
  } catch (error) { reportError(thread, error); }
};
