// Runs the emulated devices. This worker starts first.
import { STATE, reportError, setState, startThread } from "./runtime.js";

/** Programs for the guest that are built from guest/, in the order lib.rs numbers them. */
const GUEST_FILES = ["HorizonSetup", "OpenGLES", "Cydia.tar"];

/** Copies bytes into the emulator's memory for good and returns their address. */
function keep({ exports, memory }, data) {
  const at = exports.host_alloc(data.length, 16);
  if (!at) throw new Error("The browser has no memory left for the emulator.");
  new Uint8Array(memory.buffer, at, data.length).set(data);
  return at;
}

/** `cydia`: the archive as a Blob, true for the one on the server, or false. */
async function loadGuestFiles(thread, cydia) {
  for (const [which, name] of GUEST_FILES.entries()) {
    const optional = name === "Cydia.tar";
    if (optional && !cydia) continue;
    const response = optional && cydia instanceof Blob ? new Response(cydia) : await fetch(new URL(`pkg/guest/${name}`, import.meta.url));
    if (response.status === 404) continue;
    if (!response.ok) throw new Error(`${name} could not be loaded (status ${response.status}).`);
    const data = new Uint8Array(await response.arrayBuffer());
    thread.exports.set_guest_file(which, keep(thread, data), data.length);
  }
  const zone = new TextEncoder().encode(Intl.DateTimeFormat().resolvedOptions().timeZone ?? "");
  if (zone.length) thread.exports.set_timezone(keep(thread, zone), zone.length);
}

self.onmessage = async ({ data }) => {
  if (data.type !== "start") return;
  let thread;
  try {
    thread = await startThread(data);
    await loadGuestFiles(thread, data.cydia);
    thread.exports.device_run();
    setState(thread, STATE.STOPPED);
  } catch (error) {
    reportError(thread, error);
  }
};
