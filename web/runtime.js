// The JavaScript half of crates/web/src/lib.rs, shared by the page and every worker.
import { createJitImports } from "./jit.js";

/** Initial and maximum size of the shared memory; keep in step with .cargo/config.toml. */
export const MEMORY_PAGES = { initial: 512, maximum: 32768 };

/** Word offsets in the shared control block (`Control` in lib.rs). */
export const CONTROL = {
  RUN: 0,
  STAGE: 1,
  PROGRESS: 2,
  FRAMES: 3,
  SERIAL_HEAD: 8,
  INPUT_HEAD: 9,
  INPUT_TAIL: 10,
  GUEST_TICKS: 12, // u64
  INSTRUCTIONS: 14, // two u64
  AUDIO: 18,
  OPTIONS: 19,
  STATES: 20,
  INPUT: 32, // 64 entries of 4 words
  SERIAL: 288, // 64 KiB of bytes
};
export const INPUT_SLOTS = 64;
export const SERIAL_BYTES = 65536;
export const RUN = { WAIT: 0, GO: 1, STOP: 2, SHUT_DOWN: 3 };
/** Bits of CONTROL.OPTIONS. */
export const OPTION = { JIT: 1, JIT_STATS: 2 };
export const STAGE = { NONE: 0, READING: 1, INDEXING: 2, PREPARING: 3, RUNNING: 4 };
export const STATE = { NONE: 0, READY: 1, STOPPED: 2, FAILED: 3 };
/** Index of each worker's state word, and the order in which workers start. */
export const ROLES = ["device", "cpu0", "cpu1", "gpu", "jit", "net"];
/** Whether this page's own server has the proxy. Otherwise it runs by itself on the visitor's computer. */
export const OWN_PROXY = /^(localhost|127\.0\.0\.1)$/.test(location.hostname);
/** The port is the one in scripts/proxy.mjs. */
export const PROXY_URL = OWN_PROXY ? `ws://${location.host}/net` : "ws://127.0.0.1:8042/net";

export function setState(thread, state) {
  Atomics.store(thread.words, thread.control / 4 + CONTROL.STATES + ROLES.indexOf(thread.role), state);
}

/** Reports a fatal error to the page, which then stops the session. */
export function reportError(thread, error, erase = false) {
  if (thread) setState(thread, STATE.FAILED);
  self.postMessage({ type: "error", message: error instanceof Error ? error.message : String(error), erase });
}

/**
 * Instantiates the emulator on this worker and tells the page that it is ready.
 * The first worker (role "device") initialises memory and has no `control`, `stackTop` or `tlsBase`
 * in its start message; it creates them for the others.
 */
export async function startThread(message) {
  const { role, module, memory } = message;
  const thread = { role, memory, control: message.control, words: new Int32Array(memory.buffer), exports: null, send: null };
  const text = (at, length) => new TextDecoder().decode(new Uint8Array(memory.buffer, at >>> 0, length >>> 0).slice());
  // Memory grows after the start, and a view keeps its first length.
  const wordsTo = (at) => (at >>> 2 < thread.words.length ? thread.words : (thread.words = new Int32Array(memory.buffer)));
  const host = {
    now: () => performance.timeOrigin + performance.now(),
    random(at, length) {
      // Random bytes cannot be written to shared memory directly.
      const bytes = crypto.getRandomValues(new Uint8Array(length >>> 0));
      new Uint8Array(memory.buffer, at >>> 0, length >>> 0).set(bytes);
    },
    log: (at, length) => self.postMessage({ type: "log", message: text(at, length) }),
    fail: (at, length, erase) => reportError(thread, text(at, length), erase !== 0),
    ended: (restart) => self.postMessage({ type: "ended", restart: restart !== 0 }),
    wait: (at, expected, timeout) => void Atomics.wait(wordsTo(at), at >>> 2, expected, timeout),
    notify: (at) => void Atomics.notify(wordsTo(at), at >>> 2),
    // Only the network worker sends; shared memory has to be copied for it.
    net_send: (at, length) => thread.send?.(new Uint8Array(memory.buffer, at >>> 0, length >>> 0).slice()),
  };
  const jit = { memory, instance: null };
  jit.instance = await WebAssembly.instantiate(module, { env: { memory }, n42: host, jit: createJitImports(jit) });
  const exports = (thread.exports = jit.instance.exports);
  const ready = { type: "ready" };
  if (role === ROLES[0]) {
    thread.control = exports.control_address();
    ready.control = thread.control;
    ready.mailbox = exports.mailbox_address();
    ready.threads = Object.fromEntries(ROLES.slice(1).map((name) => [name, allocateThread(exports)]));
  } else {
    exports.__stack_pointer.value = message.stackTop;
    exports.__wasm_init_tls(message.tlsBase);
  }
  setState(thread, STATE.READY);
  self.postMessage(ready);
  return thread;
}

function allocateThread(exports) {
  const stackBytes = 4 << 20;
  const stack = exports.host_alloc(stackBytes, 16);
  const tlsBase = exports.host_alloc(Math.max(exports.__tls_size.value, 4), Math.max(exports.__tls_align.value, 4));
  if (!stack || !tlsBase) throw new Error("The browser has no memory left for the emulator's threads.");
  return { stackTop: stack + stackBytes, tlsBase };
}
