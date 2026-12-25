// The JavaScript half of crates/web/src/jit_host.rs: installs generated modules in this worker's
// function table.
//
// Tables cannot be shared, so each CPU worker installs every module it runs, at the same indices.
// The workers share the module as bytes in the emulator's memory, not as a posted
// WebAssembly.Module: a CPU worker sits in one long wasm call and would only receive a message after
// leaving it. Compiling the same bytes again is cheap because V8 finds the finished code in its
// process-wide module cache (measured by scripts/bench-jit.mjs).

const OK = 0;
const INVALID = 1;
const OUT_OF_MEMORY = 2;

/** `() => 0` as a block: returns `BlockExit::Next`, so the dispatcher installs or interprets. */
const STUB = new Uint8Array([
  0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
  1, 6, 1, 0x60, 1, 0x7f, 1, 0x7f, // type (i32) -> i32
  3, 2, 1, 0,
  7, 7, 1, 3, 0x72, 0x75, 0x6e, 0, 0, // export "run"
  10, 6, 1, 4, 0, 0x41, 0, 0x0b, // i32.const 0
]);

/** `go(first, count, cpu)` calls the blocks at `first..first + count` of its table. */
const CALLER = new Uint8Array([
  0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
  1, 12, 2, 0x60, 1, 0x7f, 1, 0x7f, 0x60, 3, 0x7f, 0x7f, 0x7f, 0,
  2, 15, 1, 3, 0x65, 0x6e, 0x76, 5, 0x74, 0x61, 0x62, 0x6c, 0x65, 1, 0x70, 0, 0, // env.table
  3, 2, 1, 1,
  7, 6, 1, 2, 0x67, 0x6f, 0, 0, // export "go"
  // loop { drop(table[first + count - 1](cpu)); if (--count) continue }
  10, 27, 1, 25, 0, 3, 0x40, 0x20, 2, 0x20, 0, 0x20, 1, 0x41, 1, 0x6b, 0x22, 1, 0x6a, 0x11, 0, 0, 0x1a, 0x20, 1, 0x0d, 0, 0x0b, 0x0b,
]);
/** Modules kept by the translating worker until the CPU workers have surely picked them up. */
const KEPT = 128;

/**
 * Functions for the import module "jit". `ctx.memory` is the shared memory; `ctx.instance` must be
 * set to this worker's emulator instance before the first call. Generated modules import from "env":
 * `memory`, `table`, `base` (the table index of their first block) and any export of the emulator.
 * Each has an active element segment that writes its blocks to `table` from `base`.
 */
export function createJitImports(ctx) {
  const stub = new WebAssembly.Instance(new WebAssembly.Module(STUB)).exports.run;
  let table;
  let env;
  let lastError = "";
  /** The translating worker's own table, and the modules it compiled last. */
  let warming;

  function install(at, length, base) {
    try {
      // Module bytes may not be a view of shared memory.
      const bytes = new Uint8Array(ctx.memory.buffer, at >>> 0, length >>> 0).slice();
      env.base = base;
      new WebAssembly.Instance(new WebAssembly.Module(bytes), { env });
      return OK;
    } catch (error) {
      lastError = String(error);
      return error instanceof RangeError ? OUT_OF_MEMORY : INVALID;
    }
  }

  return {
    /** Appends `slots` stubs to the table. Returns the index of the first, or 0 without memory. */
    grow(slots) {
      table ??= ctx.instance.exports.__indirect_function_table;
      env ??= { ...ctx.instance.exports, memory: ctx.memory, table, base: 0 };
      try {
        return table.grow(slots, stub);
      } catch (error) {
        lastError = String(error);
        return 0;
      }
    },
    install,
    release(base, count) {
      for (let i = 0; i < count; i++) table.set(base + i, stub);
    },
    /**
     * Compiles a module and runs its blocks once with a context that makes them return at once. V8
     * compiles a function when it is first called and shares the result between workers that hold
     * the same module, so the CPU workers do not have to wait for it.
     */
    warm(at, length, count, cpu) {
      if (!warming) {
        const table = new WebAssembly.Table({ initial: 1024, element: "anyfunc" });
        const caller = new WebAssembly.Instance(new WebAssembly.Module(CALLER), { env: { table } }).exports;
        warming = { table, caller, env: { ...ctx.instance.exports, memory: ctx.memory, table, base: 0 }, kept: [], next: 0 };
      }
      try {
        const module = new WebAssembly.Module(new Uint8Array(ctx.memory.buffer, at >>> 0, length >>> 0).slice());
        new WebAssembly.Instance(module, { env: warming.env });
        warming.caller.go(0, count, cpu);
        warming.kept[warming.next] = module;
        warming.next = (warming.next + 1) % KEPT;
      } catch (error) {
        // The CPU workers will meet the same error and report it.
        lastError = String(error);
      }
    },
    /** Copies the text of the last failure to `at`; returns its length in bytes. */
    error(at, capacity) {
      const text = new TextEncoder().encode(lastError).subarray(0, capacity);
      new Uint8Array(ctx.memory.buffer, at >>> 0, capacity).set(text);
      return text.length;
    },
  };
}
