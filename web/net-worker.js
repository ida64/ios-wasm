// Connects the emulated network cable to the proxy (scripts/proxy.mjs). The router in between is
// crates/net, which runs here.
import { CONTROL, PROXY_URL, RUN, STATE, reportError, setState, startThread } from "./runtime.js";

/** Longest sleep, which bounds the time to notice a stop. */
const IDLE_MS = 50;
/** Sleep where the browser cannot wake a worker without blocking it. */
const POLL_MS = 4;
const RECONNECT_MS = 5000;

const log = (message) => self.postMessage({ type: "log", message });

function connectProxy(thread) {
  const { exports, memory } = thread;
  let known = null;
  const report = (online) => {
    if (online !== known) log(online ? "the phone is connected to the internet" : `no network: there is no proxy at ${PROXY_URL}, or the browser blocks it`);
    known = online;
  };
  const connect = () => {
    let socket;
    try {
      socket = new WebSocket(PROXY_URL);
    } catch (error) {
      // Some browsers let no secure page connect to this computer.
      log(`no network: ${error.message}`);
      return;
    }
    socket.binaryType = "arraybuffer";
    socket.onopen = () => {
      thread.send = (message) => socket.send(message);
      exports.net_online(1);
      report(true);
    };
    socket.onmessage = ({ data }) => {
      const at = exports.host_alloc(data.byteLength, 1);
      if (!at) return socket.close();
      new Uint8Array(memory.buffer, at >>> 0, data.byteLength).set(new Uint8Array(data));
      exports.net_message(at, data.byteLength);
      exports.net_poll();
    };
    socket.onclose = () => {
      thread.send = null;
      exports.net_online(0);
      report(false);
      setTimeout(connect, RECONNECT_MS);
    };
  };
  connect();
}

self.onmessage = async ({ data }) => {
  if (data.type !== "start") return;
  let thread;
  try {
    thread = await startThread(data);
    connectProxy(thread);
    const sent = thread.exports.net_sent_address() >>> 2;
    // Only now: the call above can grow the memory, and a view keeps its first length.
    const words = new Int32Array(thread.memory.buffer);
    const run = thread.control / 4 + CONTROL.RUN;
    while (Atomics.load(words, run) !== RUN.STOP) {
      const seen = Atomics.load(words, sent);
      const delay = Math.min(thread.exports.net_poll(), IDLE_MS);
      if (Atomics.waitAsync) {
        const wait = Atomics.waitAsync(words, sent, seen, delay);
        // Also lets the proxy's messages in when there is always something to send.
        await (wait.async ? wait.value : new Promise((done) => setTimeout(done)));
      } else await new Promise((done) => setTimeout(done, Math.min(delay, POLL_MS)));
    }
    setState(thread, STATE.STOPPED);
  } catch (error) {
    reportError(thread, error);
  }
};
