// Runs a small program of scripts/jit-lab.mjs on two cores in Chrome's worker threads, whose memory
// ordering and code sharing may differ from node's.
// Usage: node scripts/jit-lab-browser.mjs --program FILE.bin [--wasm FILE] [--hot N] [--slots N]
//        [--words N] [--seconds N] [--no-translator] [--browser PATH]
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";

const root = path.join(import.meta.dirname, "..");
const options = { hot: "120", slots: "131072", words: "16", seconds: "100", wasm: path.join(root, "target/jitlab.wasm"),
  browser: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" };
const args = process.argv.slice(2);
while (args.length) {
  const name = args.shift().replace(/^--/, "");
  options[name] = args.length && !args[0].startsWith("--") ? args.shift() : "";
}

/** The page: one worker owns the machine and its devices, the others are the cores and the translator. */
async function page(options) {
  const get = async (url) => (await fetch(url)).arrayBuffer();
  const module = await WebAssembly.compile(await get("/lab.wasm"));
  const memory = new WebAssembly.Memory({ initial: 512, maximum: 32768, shared: true });
  const log = [];
  const finish = (result) => fetch("/result", { method: "POST", body: JSON.stringify({ result, log, agent: navigator.userAgent }) });
  const workers = [];
  const start = (data) => {
    const worker = new Worker("/worker.js", { type: "module" });
    workers.push(worker);
    worker.onerror = (e) => finish(`worker failed: ${e.message}`);
    worker.onmessage = ({ data }) => {
      if (data.log) log.push(data.log);
      if (data.threads) for (const thread of data.threads) start({ ...thread, module, memory, options });
      if (data.result) setTimeout(() => finish(data.result), 500);
    };
    worker.postMessage(data);
  };
  start({ id: -1, module, memory, options, program: await get("/program.bin") });
}

/** Every worker. The first one creates the machine and the other workers' stacks. */
function worker(createJitImports) {
  const turn = () => new Promise((resolve) => {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = resolve;
    port2.postMessage(null);
  });
  self.onmessage = async ({ data: { id, module, memory, options, program, stackTop, tls } }) => {
    const bytes = (at, length) => new Uint8Array(memory.buffer, at >>> 0, length >>> 0);
    const lab = {
      size: (file) => (file === 2 && program ? program.byteLength : -1),
      read: (file, offset, at, length) => (bytes(at, length).set(new Uint8Array(program, offset, length)), 1),
      now: () => performance.timeOrigin + performance.now(),
      write: (stream, at, length) => self.postMessage({ log: new TextDecoder().decode(bytes(at, length).slice()) }),
    };
    const jit = { memory, instance: null };
    jit.instance = new WebAssembly.Instance(module, { env: { memory }, lab, jit: createJitImports(jit) });
    const x = jit.instance.exports;
    if (id >= 0) {
      x.__stack_pointer.value = stackTop;
      x.__wasm_init_tls(tls);
      if (id === 2) for (;;) { x.translate(50); await turn(); }
      while (x.core(id, 5_000_000) < 2) await turn();
      x.report();
      return;
    }
    const translate = !("no-translator" in options);
    [1, Number(options.hot), 1, 2, 1100, 0, Number(options.slots), translate ? 1 : 0].forEach((value, i) => x.set(i, value));
    if (!x.load_program()) return self.postMessage({ result: "the program could not be loaded" });
    const threads = (translate ? [0, 1, 2] : [0, 1]).map((id) => ({
      id,
      stackTop: x.host_alloc(4 << 20, 16) + (4 << 20),
      tls: x.host_alloc(Math.max(x.__tls_size.value, 4), Math.max(x.__tls_align.value, 4)),
    }));
    self.postMessage({ threads });
    const started = performance.now();
    const word = (i) => x.word(0x80300000 + 4 * i) >>> 0;
    let why = "time";
    while (performance.now() - started < options.seconds * 1000) {
      if (x.devices(50) > 1) { why = "the machine stopped"; break; }
      if (word(15) === 0xd0e) { why = "program finished"; break; }
      await turn();
    }
    x.stop();
    x.cache_stats();
    const words = Array.from({ length: Number(options.words) }, (_, i) => word(i).toString(16));
    self.postMessage({ result: `${why} after ${((performance.now() - started) / 1000).toFixed(1)} s; results ${words.join(" ")}` });
  };
}

const text = {
  "/": ["text/html", `<!doctype html><title>JIT lab</title><script type="module">(${page})(${JSON.stringify(options)})</script>`],
  "/worker.js": ["text/javascript", `import { createJitImports } from "/jit.js"; (${worker})(createJitImports);`],
  "/jit.js": ["text/javascript", fs.readFileSync(path.join(root, "web/jit.js"))],
  "/lab.wasm": ["application/wasm", fs.readFileSync(options.wasm)],
  "/program.bin": ["application/octet-stream", fs.readFileSync(options.program)],
};
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "jit-lab-"));
let chrome;
function end(message, code) {
  console.log(message);
  chrome?.once("exit", () => {
    fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
    process.exit(code);
  });
  chrome?.kill();
}
const server = http.createServer(async (request, response) => {
  const headers = { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" };
  if (request.method === "POST") {
    let body = "";
    for await (const part of request) body += part;
    response.writeHead(204, headers).end();
    const { result, log, agent } = JSON.parse(body);
    for (const line of new Set(log)) if (/Stats|PANIC|failed/.test(line)) console.log(line.slice(0, 300));
    return end(`${agent.match(/Chrome\/\S+/)}: ${result}`, 0);
  }
  const file = text[request.url];
  if (!file) return void response.writeHead(404, headers).end();
  response.writeHead(200, { ...headers, "Content-Type": file[0] }).end(file[1]);
});
server.listen(0, "127.0.0.1", () => {
  chrome = spawn(options.browser, ["--headless=new", `--user-data-dir=${profile}`, "--no-first-run", `http://127.0.0.1:${server.address().port}/`], { stdio: "ignore" });
  setTimeout(() => end("no result from the browser", 1), (Number(options.seconds) + 20) * 1000).unref();
});
