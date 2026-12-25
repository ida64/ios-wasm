// Starts the emulator's real workers from the test page and collects what they post.
import { CONTROL, MEMORY_PAGES, ROLES, RUN } from '../../runtime.js';

export class Session {
  constructor(module) {
    this.module = module; this.memory = new WebAssembly.Memory({ ...MEMORY_PAGES, shared: true });
    this.workers = []; this.error = null; this.logs = []; this.stats = [];
  }
  /** Starts a worker and resolves with its "ready" message. */
  start(url, message, transfer = []) {
    return new Promise((ready, fail) => {
      const w = new Worker(url, { type: 'module' });
      this.workers.push(w);
      w.addEventListener('message', ({ data }) => {
        if (data.type === 'ready') ready(data);
        else if (data.type === 'error') { this.error = data.message; fail(new Error(data.message)); }
        else if (data.type === 'log') this.logs.push(data.message);
        else if (data.type === 'gpu-stats') this.stats.push(data);
      });
      w.onerror = (e) => fail(new Error(`${url}: ${e.message}`));
      w.postMessage({ type: 'start', module: this.module, memory: this.memory, control: this.control, ...message }, transfer);
    });
  }
  async startDevice(url) {
    const { control, threads } = await this.start(url, { role: 'device' });
    this.control = control; this.threads = threads;
    this.words = new Int32Array(this.memory.buffer); this.at = control / 4;
    return this.workers[this.workers.length - 1];
  }
  async startGpu() {
    this.canvas = Object.assign(document.createElement('canvas'), { width: 640, height: 1136 });
    const canvas = this.canvas.transferControlToOffscreen();
    await this.start('../worker.js', { role: 'gpu', canvas, debug: true, ...this.threads.gpu }, [canvas]);
  }
  get frames() { return Atomics.load(this.words, this.at + CONTROL.FRAMES); }
  state(role) { return Atomics.load(this.words, this.at + CONTROL.STATES + ROLES.indexOf(role)); }
  signal(run) { Atomics.store(this.words, this.at + CONTROL.RUN, run); Atomics.notify(this.words, this.at + CONTROL.RUN); }
  async stopped(role, value) { for (let k = 0; k < 100 && this.state(role) !== value; k++) await pause(20); return this.state(role) === value; }
  end() { this.signal(RUN.STOP); for (const w of this.workers) w.terminate(); }
}
export const pause = (ms) => new Promise((r) => setTimeout(r, ms));
