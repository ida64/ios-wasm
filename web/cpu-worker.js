// Runs one emulated CPU core, or translates guest code for both (role "jit").
import { STATE, reportError, setState, startThread } from "./runtime.js";

const channel = new MessageChannel();
/** Lets queued messages in without the delay that nested timers have. */
const yieldToMessages = () =>
  new Promise((resolve) => {
    channel.port1.onmessage = resolve;
    channel.port2.postMessage(null);
  });

self.onmessage = async ({ data }) => {
  if (data.type !== "start") return;
  let thread;
  try {
    thread = await startThread(data);
    const { cpu_run, jit_run } = thread.exports;
    const run = { cpu0: () => cpu_run(0), cpu1: () => cpu_run(1), jit: jit_run }[data.role];
    while (run()) await yieldToMessages();
    setState(thread, STATE.STOPPED);
  } catch (error) {
    reportError(thread, error);
  }
};
