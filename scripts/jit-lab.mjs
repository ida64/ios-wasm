// Boots the kernel, or runs a small program, with the JIT in node and saves the logs.
// Build first: scripts/build-jitlab.sh, which also makes target/jit-*.bin from scripts/jit-*.S. All
// modes must print the same results for jit-programs; the others say which results are right. Usage:
//   node scripts/jit-lab.mjs --ipsw FILE [--mode interpreter|jit|shadow] [--threads] [--cores 1]
//        [--hot N] [--megabytes N] [--no-translator] [--slots N] [--fallbacks] [--limit MILLIONS] [--until TEXT] [--process NAME]
//        [--seconds N] [--quiet] [--out NAME]
//   node scripts/jit-lab.mjs --program FILE.bin --mode ... [--words N]
import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { createJitImports } from "../web/jit.js";

const root = path.join(import.meta.dirname, "..");

function instantiate(module, memory, files, onWrite) {
  const handles = files.map((f) => (f && fs.existsSync(f) ? fs.openSync(f, "r") : -1));
  const bytes = (at, length) => new Uint8Array(memory.buffer, at >>> 0, length >>> 0);
  const lab = {
    size: (file) => (handles[file] >= 0 ? fs.fstatSync(handles[file]).size : -1),
    read: (file, offset, at, length) => +(fs.readSync(handles[file], bytes(at, length), 0, length >>> 0, offset) === length >>> 0),
    now: () => performance.timeOrigin + performance.now(),
    write: (stream, at, length) => onWrite(stream, Buffer.from(bytes(at, length))),
  };
  const jit = { memory, instance: null };
  jit.instance = new WebAssembly.Instance(module, { env: { memory }, lab, jit: createJitImports(jit) });
  return jit.instance.exports;
}

if (isMainThread) {
  const options = { mode: "jit", hot: "120", limit: "3000", slice: "20000", megabytes: "1100", slots: "131072" };
  const args = process.argv.slice(2);
  while (args.length) {
    const name = args.shift().replace(/^--/, "");
    options[name] = args.length && !args[0].startsWith("--") ? args.shift() : "";
  }
  const module = new WebAssembly.Module(fs.readFileSync(options.wasm ?? path.join(root, "target/jitlab.wasm")));
  const memory = new WebAssembly.Memory({ initial: 512, maximum: 32768, shared: true });
  const files = [options.ipsw, path.join(root, "target/guest/HorizonSetup"), options.program];
  let serial = "";
  let started_processes = "";
  let save = () => {};
  let flush = () => {};
  let flushed = 0;
  if (options.out) {
    const base = path.resolve(root, "test-runs/jit", options.out);
    fs.mkdirSync(path.dirname(base), { recursive: true });
    fs.writeFileSync(`${base}.txt`, `node scripts/jit-lab.mjs ${process.argv.slice(2).join(" ")}\n`);
    fs.writeFileSync(`${base}.log`, "");
    // Each write can take 100 ms here, so the machine does not wait for more than one in ten seconds.
    const waiting = [[], []];
    save = (stream, data) => waiting[stream].push(Buffer.from(data));
    flush = () =>
      waiting.forEach((parts, stream) => {
        if (parts.length) fs.appendFileSync(base + (stream ? ".log" : ".txt"), Buffer.concat(parts.splice(0)));
      });
  }
  const write = (stream, data) => {
    if (stream) serial += data.toString("latin1");
    else if (data.subarray(0, 6).toString() === "[proc]") started_processes += data + "\n";
    if (stream || !options.quiet) process[stream ? "stdout" : "stderr"].write(stream ? data : `[host] ${data}\n`);
    save(stream, stream ? data : `${data}\n`);
  };
  const say = (text) => write(0, Buffer.from(text));
  const lab = instantiate(module, memory, files, write);
  lab.set(0, ["interpreter", "jit", "shadow"].indexOf(options.mode));
  lab.set(1, Number(options.hot));
  lab.set(2, "threads" in options ? 1 : 0);
  lab.set(3, Number(options.cores ?? 2));
  lab.set(4, Number(options.megabytes));
  lab.set(6, Number(options.slots));
  lab.set(7, "threads" in options && !("no-translator" in options) && options.mode === "jit" ? 1 : 0);
  lab.set(5, "fallbacks" in options ? 1 : 0);
  let started = performance.now();
  if (!(options.program ? lab.load_program() : lab.boot_kernel())) process.exit(2);
  say(`machine ready after ${((performance.now() - started) / 1000).toFixed(1)} s`);
  started = performance.now();
  // Other work on this computer changes the wall time, but hardly the thread's own.
  const cpu = process.threadCpuUsage();
  const total = () => lab.instructions(0) + lab.instructions(1);
  const done = () =>
    (options.until && serial.includes(options.until) && "text printed") ||
    (options.process && started_processes.includes(` ${options.process}\n`) && "process started") ||
    (options.program && lab.word(0x8030003c) === 0xd0e && "program finished") ||
    (total() >= options.limit * 1e6 && "limit") ||
    (options.seconds && performance.now() - started > options.seconds * 1000 && "time");
  let why;
  let last = [started, 0];
  let listed = started;
  const progress = () => {
    if (performance.now() - flushed > 10_000) {
      flush();
      flushed = performance.now();
    }
    if (!options.program && performance.now() - listed > 250) {
      lab.processes();
      listed = performance.now();
    }
    const [at, count] = [performance.now(), total()];
    if (at - last[0] < 5000) return;
    lab.cache_stats();
    say(`${((at - started) / 1000).toFixed(0)} s: ${(count / 1e6).toFixed(0)} M instructions, ${((count - last[1]) / (at - last[0]) / 1000).toFixed(1)} M/s, ${(process.memoryUsage.rss() / 2 ** 20).toFixed(0)} MB`);
    last = [at, count];
  };
  const exits = ["budget", "idle", "stopped", "reset"];
  if ("threads" in options) {
    const translate = options.mode === "jit" && !("no-translator" in options);
    const workers = (translate ? [0, 1, 2] : [0, 1]).map((id) => {
      const [stack, tls] = [lab.host_alloc(4 << 20, 16), lab.host_alloc(Math.max(lab.__tls_size.value, 4), Math.max(lab.__tls_align.value, 4))];
      return new Worker(new URL(import.meta.url), { workerData: { module, memory, id, stackTop: stack + (4 << 20), tls } });
    });
    const ended = workers.map((w) => new Promise((resolve) => {
      w.on("message", ([stream, data]) => write(stream, Buffer.from(data)));
      w.on("error", (e) => (say(`worker failed: ${e.stack}`), (why = "worker failed"), resolve()));
      w.on("exit", resolve);
    }));
    while (!why) {
      const exit = lab.devices(100);
      if (exit > 1) why = exits[exit];
      why ??= done() || undefined;
      progress();
      await new Promise(setImmediate);
    }
    lab.stop();
    for (const worker of workers) worker.postMessage("end");
    await Promise.race([Promise.all(ended), new Promise((r) => setTimeout(r, 5000).unref())]);
  } else {
    while (!why) {
      const exit = lab.lockstep(Number(options.slice), 50);
      if (exit) why = exits[exit];
      why ??= done() || undefined;
      progress();
    }
  }
  const seconds = (performance.now() - started) / 1000;
  say(`ended: ${why}; ${(total() / 1e6).toFixed(1)} M instructions in ${seconds.toFixed(1)} s = ${(total() / seconds / 1e6).toFixed(1)} M/s`);
  const used = process.threadCpuUsage(cpu);
  say(`this thread used ${((used.user + used.system) / 1e6).toFixed(1)} s (${(used.system / 1e6).toFixed(1)} s in the kernel), ${(total() / (used.user + used.system)).toFixed(1)} M/s`);
  lab.report();
  if (options.program) {
    const words = Array.from({ length: Number(options.words ?? 16) }, (_, i) => (lab.word(0x80300000 + 4 * i) >>> 0).toString(16));
    say(`results ${words.join(" ")}`);
  }
  flush();
  process.exit(0);
} else {
  const { module, memory, id, stackTop, tls } = workerData;
  const lab = instantiate(module, memory, [], (stream, data) => parentPort.postMessage([stream, data]));
  lab.__stack_pointer.value = stackTop;
  lab.__wasm_init_tls(tls);
  // V8 frees unused modules only between calls, so return to the event loop often.
  const turn = () => new Promise(setImmediate);
  let ended = false;
  parentPort.on("message", () => (ended = true));
  if (id === 2) while (!ended) { lab.translate(50); await turn(); }
  else while (lab.core(id, 5_000_000) < 2) await turn();
  if (id < 2) lab.report();
  parentPort.unref();
}
