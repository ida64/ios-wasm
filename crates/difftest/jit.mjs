// Runs the cases of n42-difftest as generated WebAssembly and compares them with the interpreter.
// Usage: node crates/difftest/jit.mjs [--class A,B] [--count N] [--seed N] [--only N] [--show N] [--fold] [--insns N] [--nested] [--sabotage] [--no-build]
// --fold turns literal loads into constants; --insns limits the region size, so that small regions
// have to be linked; --nested links by nested calls instead of tail calls;
// --sabotage translates ADD as SUB, to prove that wrong code is noticed.
import fs from "node:fs";
import { execFileSync, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../..", import.meta.url));
const options = { class: "", count: 4000, seed: 1, only: -1, show: 5, insns: 64, nested: false, sabotage: false, fold: false, build: true };
const args = process.argv.slice(2);
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--fold") options.fold = true;
  else if (args[i] === "--nested") options.nested = true;
  else if (args[i] === "--sabotage") options.sabotage = true;
  else if (args[i] === "--no-build") options.build = false;
  else if (args[i].slice(2) in options && i + 1 < args.length) { const k = args[i].slice(2); options[k] = k === "class" ? args[++i] : Number(args[++i]); }
  else { console.error(`unknown option ${args[i]}`); process.exit(2); }
}
const cargo = (toolchain, ...rest) => execFileSync("cargo", [...toolchain, ...rest], { cwd: root, stdio: ["ignore", "pipe", "inherit"], maxBuffer: 1 << 26 });
const target = process.env.CARGO_TARGET_DIR ?? `${root}/target`;
if (options.build) {
  // Shared memory needs a standard library built with atomics; see scripts/build-web.sh.
  const toolchain = process.env.N42_TOOLCHAIN ?? "nightly-2026-12-20";
  cargo([`+${toolchain}`], "build", "--release", "--lib", "-p", "n42-difftest", "--target", "wasm32-unknown-unknown", "-Zbuild-std=std,panic_abort");
}

let memory;
const bytes = (at, length) => new Uint8Array(memory.buffer, at >>> 0, length >>> 0);
const text = (at, length) => new TextDecoder().decode(bytes(at, length).slice());
let generated, table;
const llvm = ["/opt/homebrew/opt/llvm/bin/llvm-mc", "llvm-mc"].find((p) => p === "llvm-mc" || fs.existsSync(p));
const imports = {
  js_log: (at, length) => console.log(text(at, length)),
  js_grow: (slots) => table.grow(slots),
  js_install(at, length, base) {
    const module = bytes(at, length).slice();
    try {
      generated.base = base;
      new WebAssembly.Instance(new WebAssembly.Module(module), { env: generated });
      return 1;
    } catch (error) {
      console.log(String(error));
      return 0;
    }
  },
  js_disassemble(word, isa, out, capacity) {
    // Isa: 0 = A32, 1 = T16, 2 = T32 with the first halfword on top.
    const b = [word, word >>> 8, word >>> 16, word >>> 24].map((x) => x & 255);
    const order = isa === 0 ? b : isa === 1 ? [b[0], b[1]] : [b[2], b[3], b[0], b[1]];
    const run = spawnSync(llvm, ["--disassemble", isa === 0 ? "-triple=armv7a" : "-triple=thumbv7a", "-mattr=+neon,+vfp4,+hwdiv,+hwdiv-arm"], { input: order.map((x) => `0x${x.toString(16)} `).join("") });
    const line = (run.stdout?.toString() ?? "").split("\n").map((l) => l.trim()).find((l) => l && !l.startsWith(".")) ?? "";
    const encoded = new TextEncoder().encode(line.replaceAll("\t", " ")).subarray(0, capacity);
    bytes(out, capacity).set(encoded);
    return encoded.length;
  },
};
const wasm = fs.readFileSync(`${target}/wasm32-unknown-unknown/release/n42_difftest.wasm`);
const module = new WebAssembly.Module(wasm);
const hand = cargo([], "run", "-q", "-p", "n42-difftest", "--", "--hand-code").toString();
let ex;
const pass = (string) => {
  const data = new TextEncoder().encode(string);
  const at = ex.difftest_alloc(data.length);
  bytes(at, data.length).set(data);
  return [at, data.length];
};
/** A new instance with its own memory; also used after a panic, which leaves the old one unusable. */
function start() {
  memory = new WebAssembly.Memory({ initial: 512, maximum: 32768, shared: true });
  ex = new WebAssembly.Instance(module, { env: { ...imports, memory } }).exports;
  table = ex.__indirect_function_table;
  generated = { ...ex, memory, table };
  ex.difftest_hand(...pass(hand));
  ex.difftest_options(options.fold ? 1 : 0, options.insns, options.nested ? 0 : 1, options.sabotage ? 1 : 0);
}
start();
/** Runs cases, one at a time after a crash, so that a crash costs and names only its own case. */
function run(index, first, count, show) {
  try {
    const r = ex.difftest_run(index, options.seed, first, count, show);
    return [r & 0xffff, r >>> 16];
  } catch (error) {
    counts[0] += ex.difftest_count(0);
    counts[1] += ex.difftest_count(1);
    start();
    if (count > 1) {
      const total = [0, 0];
      for (let i = 0; i < count; i++) run(index, first + i, 1, show).forEach((n, k) => (total[k] += n));
      return total;
    }
    console.log(`-- index ${first} crashed: ${error.message}`);
    return [1, 0];
  }
}
let counts = [0, 0];
const executed = () => [0, 1].map((k) => counts[k] + ex.difftest_count(k));

const all = ["a32-int", "a32-mem", "a32-branch", "a32-seq", "t16", "t32-int", "t32-mem", "t-branch", "t-it", "t-seq", "a32-exclusive", "t32-exclusive",
  "vfp-arith", "vfp-convert", "vfp-move", "vfp-mem", "neon-3same", "neon-3diff", "neon-scalar", "neon-shift", "neon-2misc", "neon-any", "neon-mem",
  "fp-disabled", "mmu", "exception", "cp15", "undefined", "fp-seq", "loop", "page-end", "hand"];
const CHUNK = 250;
let failed = 0;
const lines = [];
for (const name of options.class ? options.class.split(",") : all) {
  const index = ex.difftest_class(...pass(name));
  if (index < 0) { console.error(`unknown class ${name}`); process.exit(2); }
  const count = options.only >= 0 ? 1 : name === "hand" ? hand.trim().split("\n").length : options.count;
  const start = performance.now(), before = executed();
  let different = 0, skipped = 0;
  for (let i = 0; i < count; i += CHUNK) {
    const r = run(index, options.only >= 0 ? options.only : i, Math.min(CHUNK, count - i), Math.max(0, options.show - different));
    different += r[0];
    skipped += r[1];
  }
  failed += different;
  const [native, interpreted] = executed().map((n, k) => n - before[k]);
  const share = ((100 * native) / Math.max(1, native + interpreted)).toFixed(0);
  lines.push([name.padEnd(14), ...[count, count - different - skipped, different, skipped, `${share}%`].map((x) => String(x).padStart(8)), `${((performance.now() - start) / 1000).toFixed(1)}s`].join(" "));
  console.log(lines.at(-1));
}
console.log(`\n${"class".padEnd(14)} ${["cases", "passed", "failed", "skipped", "as wasm"].map((x) => x.padStart(8)).join(" ")}`);
console.log(lines.join("\n"));
process.exitCode = failed ? 1 : 0;
