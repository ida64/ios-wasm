// Measures what generated modules cost per block at batch sizes 1, 16 and 64: compilation,
// instantiation (which fills the function table) and the first call, in the worker that compiles
// first and in a second worker that runs the same module.
// Usage: node scripts/bench-jit.mjs [blocks per measurement, default 2048]
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";

const leb = (n) => {
  const out = [];
  for (; n > 127; n >>>= 7) out.push((n & 127) | 128);
  return [...out, n];
};
const sleb = (n) => {
  const out = [];
  for (; n > 63 || n < -64; n >>= 7) out.push((n & 127) | 128);
  return [...out, n & 127];
};
const text = (s) => [...leb(s.length), ...Buffer.from(s)];
const section = (id, body) => [id, ...leb(body.length), ...body];
const I32 = 0x7f;
const get = (local) => [0x20, local];
const constant = (n) => [0x41, ...sleb(n)];

/** Changes with every block, so that no two modules are equal and hit V8's cache by accident. */
let salt = 0;

/**
 * A block shaped like translated integer code: eight guest registers in locals, and for every four
 * guest instructions three ALU operations and one load with an inline TLB probe.
 */
function blockBody(instructions) {
  const code = [];
  for (let r = 0; r < 8; r++) code.push(...get(0), 0x28, 2, ...leb(r * 4), 0x21, r + 1);
  for (let i = 0; i < instructions; i++) {
    const a = 1 + (i % 8);
    const b = 1 + ((i * 3 + 1) % 8);
    if (i % 4 !== 3) {
      code.push(...get(a), ...get(b), 0x6a, ...constant(++salt), 0x73, 0x21, a);
      continue;
    }
    // tag = tlb[(address >> 12) & 1023]; on a mismatch store the address and leave.
    code.push(...get(b), ...constant(12), 0x76, ...constant(1023), 0x71, ...constant(4), 0x74, ...get(0), 0x6a);
    code.push(0x28, 2, ...leb(1024), ...get(b), ...constant(-4096), 0x71, 0x73);
    code.push(0x04, 0x40, ...get(0), ...get(b), 0x36, 2, 64, ...constant(1), 0x0f, 0x0b);
    code.push(...get(b), ...constant(0xfffc), 0x71, 0x28, 2, 0, 0x21, a);
  }
  for (let r = 0; r < 8; r++) code.push(...get(0), ...get(r + 1), 0x36, 2, ...leb(r * 4));
  const body = [1, 8, I32, ...code, ...constant(0), 0x0b];
  return [...leb(body.length), ...body];
}

function batchModule(blocks, instructions) {
  const each = (f) => Array.from({ length: blocks }, (_, i) => f(i)).flat();
  return new Uint8Array([
    0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...section(1, [1, 0x60, 1, I32, 1, I32]),
    ...section(2, [
      3,
      ...text("env"), ...text("memory"), 2, 3, 1, ...leb(MEMORY.maximum),
      ...text("env"), ...text("table"), 1, 0x70, 0, 1,
      ...text("env"), ...text("base"), 3, I32, 0,
    ]),
    ...section(3, [...leb(blocks), ...each(() => 0)]),
    ...section(7, [...leb(blocks), ...each((i) => [...text(i ? `run${i}` : "run"), 0, ...leb(i)])]),
    ...section(9, [1, 0, 0x23, 0, 0x0b, ...leb(blocks), ...each(leb)]),
    ...section(10, [...leb(blocks), ...each(() => blockBody(instructions))]),
  ]);
}

const MEMORY = { initial: 2, maximum: 1024, shared: true };
const now = () => performance.now();
const median = (values) => values.sort((a, b) => a - b)[values.length >> 1];

/** Times one module in milliseconds. `source` is the bytes, or an already compiled module. */
function install(env, source, blocks) {
  const start = now();
  const module = source instanceof WebAssembly.Module ? source : new WebAssembly.Module(source);
  const compiled = now();
  new WebAssembly.Instance(module, { env });
  const instantiated = now();
  for (let i = 0; i < blocks; i++) env.table.get(env.base + i)(0);
  return { module, compile: compiled - start, instantiate: instantiated - compiled, firstCall: now() - instantiated };
}

if (isMainThread) {
  const total = Number(process.argv[2] ?? 2048);
  if (!Number.isInteger(total) || total < 64) throw new Error("the block count must be an integer of at least 64");
  const memory = new WebAssembly.Memory(MEMORY);
  const peer = new Worker(new URL(import.meta.url), { workerData: { memory, total } });
  const answer = () => new Promise((resolve, reject) => peer.once("message", resolve).once("error", reject));
  const ask = async (message) => {
    const reply = answer();
    peer.postMessage(message);
    const result = await reply;
    peer.removeAllListeners("error");
    return result;
  };
  await answer();
  const table = new WebAssembly.Table({ initial: total + 65, element: "anyfunc" });
  // Warm up the JavaScript in both workers.
  for (let i = 0; i < 50; i++) {
    const { module } = install({ memory, table, base: 1 }, batchModule(1, 8), 1);
    await ask({ source: module, base: 1, blocks: 1 });
  }

  console.log(`node ${process.version}, V8 ${process.versions.v8}. Median microseconds per block, ${total} blocks each.`);
  const rows = [];
  for (const instructions of [8, 32]) {
    for (const blocks of [1, 16, 64]) {
      const first = { compile: [], instantiate: [], firstCall: [] };
      const second = { compile: [], instantiate: [], firstCall: [] };
      const posted = { transit: [], instantiate: [] };
      let size = 0;
      for (let n = 0; n < Math.floor(total / blocks); n++) {
        const bytes = batchModule(blocks, instructions);
        size = bytes.length;
        const base = 1 + n * blocks;
        const mine = install({ memory, table, base }, bytes, blocks);
        for (const key in first) first[key].push(mine[key]);
        const viaBytes = await ask({ source: bytes, base, blocks });
        for (const key in second) second[key].push(viaBytes[key]);
        const viaPost = await ask({ source: mine.module, base, blocks, sent: performance.timeOrigin + now() });
        for (const key in posted) posted[key].push(viaPost[key]);
      }
      const us = (values) => Number(((median(values) * 1000) / blocks).toFixed(2));
      rows.push({
        "guest insns": instructions,
        batch: blocks,
        "bytes/block": Math.round(size / blocks),
        compile: us(first.compile),
        instantiate: us(first.instantiate),
        "first call": us(first.firstCall),
        "2nd: compile same bytes": us(second.compile),
        "2nd: instantiate": us(second.instantiate),
        "2nd: first call": us(second.firstCall),
        "posted Module: transit": us(posted.transit),
        "posted: instantiate": us(posted.instantiate),
      });
    }
  }
  console.table(rows);
  await peer.terminate();
} else {
  const { memory, total } = workerData;
  const table = new WebAssembly.Table({ initial: total + 65, element: "anyfunc" });
  parentPort.on("message", ({ source, base, blocks, sent }) => {
    const transit = performance.timeOrigin + now() - sent;
    const { module, ...times } = install({ memory, table, base }, source, blocks);
    parentPort.postMessage({ ...times, transit });
  });
  parentPort.postMessage("ready");
}
