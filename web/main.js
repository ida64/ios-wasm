// The page: checks the browser, starts and stops the workers, and connects the controls.
import { CONTROL, INPUT_SLOTS, MEMORY_PAGES, OPTION, OWN_PROXY, ROLES, RUN, SERIAL_BYTES, STAGE, STATE } from "./runtime.js";
import { startStorage } from "./storage.js";
import { GuestAudio } from "./audio.js";

const WIDTH = 640;
const HEIGHT = 1136;
const TICKS_PER_SECOND = 24e6;
/** Characters shown in the log, and guest bytes kept for saving. */
const LOG_LIMIT = 400_000;
const GUEST_LOG_LIMIT = 64 << 20;
const WORKERS = { device: "device-worker.js", cpu0: "cpu-worker.js", cpu1: "cpu-worker.js", gpu: "gpu/worker.js", jit: "cpu-worker.js", net: "net-worker.js" };
/** Saved files, in the order in which lib.rs numbers them after the restore image. */
const LOGS = ["disk", "nand", "index", "plan"];
const STAGE_TEXT = {
  [STAGE.NONE]: "Starting…",
  [STAGE.READING]: "Reading IPSW…",
  [STAGE.PREPARING]: "Preparing disk…",
  [STAGE.INDEXING]: "Indexing disk image…",
  [STAGE.RUNNING]: "Running",
};
const $ = (id) => document.getElementById(id);

// ---- Browser and file checks -------------------------------------------------------------------

/** Translated code continues from block to block with `return_call_indirect`. */
function hasTailCalls() {
  const module = [0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 4, 4, 1, 112, 0, 1, 10, 9, 1, 7, 0, 65, 0, 19, 0, 0, 11];
  return WebAssembly.validate(new Uint8Array(module));
}
/** The JIT is new, so it is only used when the address says `?jit=1`; `&stats=1` logs its counters. */
function chosenOptions() {
  const query = new URLSearchParams(location.search);
  if (query.get("jit") !== "1") return 0;
  if (hasTailCalls()) return OPTION.JIT | (query.get("stats") === "1" ? OPTION.JIT_STATS : 0);
  log("page", "this browser has no WebAssembly tail calls, so the JIT stays off");
  return 0;
}

/** Reloads the page through isolation-worker.js if the host did not send the COOP and COEP headers. */
async function ensureIsolation() {
  // A page that the worker already controls would only reload forever.
  if (window.crossOriginIsolated || !navigator.serviceWorker || navigator.serviceWorker.controller) return;
  try {
    await navigator.serviceWorker.register("isolation-worker.js");
    await navigator.serviceWorker.ready;
  } catch (error) {
    log("page", `the isolation worker did not start: ${error.message}`);
    return;
  }
  location.reload();
  await new Promise(() => {});
}

/** Returns a sentence for every required feature this browser lacks. */
function missingFeatures() {
  const missing = [];
  if (!window.isSecureContext) {
    missing.push("The page must be opened over HTTPS or from localhost.");
  } else if (!window.crossOriginIsolated) {
    missing.push(
      "The page is not cross-origin isolated, so memory cannot be shared between threads. " +
        "Start it with “node scripts/serve.mjs”, or send the COOP and COEP headers from your own server.",
    );
  }
  // A function using i8x16.splat and i8x16.popcnt.
  const simd = [0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11];
  if (!WebAssembly.validate(new Uint8Array(simd))) missing.push("WebAssembly SIMD is not supported.");
  if (!("OffscreenCanvas" in window) || !HTMLCanvasElement.prototype.transferControlToOffscreen) {
    missing.push("Drawing from a worker (OffscreenCanvas) is not supported.");
  } else if (!new OffscreenCanvas(1, 1).getContext("webgl2")) {
    missing.push("WebGL 2 is not available. Check that hardware acceleration is turned on.");
  }
  if (!navigator.storage?.getDirectory) missing.push("Private file storage (OPFS) is not available. Private windows may block it.");
  return missing;
}

/**
 * Checks that `file` is a restore image for this device from its ZIP directory.
 * Returns a name for the saved data that depends on the content, not on the file name.
 */
async function identifyImage(file) {
  const wrong = (reason) => new Error(`${file.name} cannot be used: ${reason}`);
  const END = 22;
  const start = Math.max(0, file.size - 65535 - END);
  const tail = new DataView(await file.slice(start).arrayBuffer());
  let end = tail.byteLength - END;
  while (end >= 0 && tail.getUint32(end, true) !== 0x06054b50) end--;
  if (end < 0) throw wrong("it is not an IPSW file, or the download is incomplete.");
  const size = tail.getUint32(end + 12, true);
  const at = tail.getUint32(end + 16, true);
  if (at + size > file.size || size > 16 << 20) throw wrong("its file list is damaged.");
  const directory = await file.slice(at, at + size).arrayBuffer();
  const names = new TextDecoder("latin1").decode(directory);
  if (!names.includes("BuildManifest.plist")) throw wrong("it is a ZIP file but not a restore image.");
  if (!names.includes("DeviceTree.n42ap.img3")) throw wrong("it is for another device.");
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", directory));
  return `image-${Array.from(digest.subarray(0, 8), (b) => b.toString(16).padStart(2, "0")).join("")}`;
}

// ---- Ready-made saved data ----

/**
 * With `?state=1`, replaces the saved data in `folder` once with the files that this page's own server
 * has under /state/, so that iOS does not have to set itself up first. What the guest changes later is
 * kept. `report` gets the bytes that are done and the total, and returns false to give up.
 */
async function importReadyState(folder, report) {
  if (new URLSearchParams(location.search).get("state") !== "1") return;
  const MARK = "imported";
  const responses = await Promise.all(LOGS.map((name) => fetch(`state/${name}.log`)));
  try {
    const missing = responses.findIndex((response) => !response.ok);
    if (missing >= 0) throw new Error(`This server has no state/${LOGS[missing]}.log. Open the page without “state=1”.`);
    // Says which state this is, so that a newer one on the server is taken, but the same one only once.
    const id = responses.map((r) => `${r.headers.get("content-length")} ${r.headers.get("last-modified")}`).join("\n");
    const root = await navigator.storage.getDirectory();
    const present = await root
      .getDirectoryHandle(folder)
      .then((directory) => directory.getFileHandle(MARK))
      .then((file) => file.getFile())
      .then((file) => file.text())
      .catch(() => null);
    if (present === id) return;
    await root.removeEntry(folder, { recursive: true }).catch((error) => {
      if (error.name !== "NotFoundError") throw new Error("The saved data is in use. Close other tabs that are running this image, then start again.");
    });
    const directory = await root.getDirectoryHandle(folder, { create: true });
    const total = responses.reduce((sum, r) => sum + Number(r.headers.get("content-length")), 0);
    let done = 0;
    for (const [i, name] of LOGS.entries()) {
      const count = new TransformStream({
        transform(chunk, controller) {
          done += chunk.length;
          if (!report(done, total)) throw new Error("Stopped while starting.");
          controller.enqueue(chunk);
        },
      });
      const target = await (await directory.getFileHandle(name, { create: true })).createWritable();
      await responses[i].body.pipeThrough(count).pipeTo(target);
    }
    // Written last: an import that was cut short starts over.
    const mark = await (await directory.getFileHandle(MARK, { create: true })).createWritable();
    await mark.write(id);
    await mark.close();
    log("page", `loaded a finished first-boot state, ${(total / 1e6).toFixed(0)} MB`);
  } finally {
    for (const response of responses) if (!response.bodyUsed) response.body?.cancel();
  }
}

// ---- Session -----------------------------------------------------------------------------------

let compiled = null;
function compileEmulator() {
  compiled ??= (async () => {
    const response = await fetch("pkg/n42.wasm");
    if (!response.ok) throw new Error("The emulator is not built. Run scripts/build-web.sh and reload.");
    return WebAssembly.compileStreaming(response);
  })().catch((error) => {
    compiled = null;
    throw error;
  });
  return compiled;
}

/** One run of the emulator: a shared memory, the workers and storage. Never reused after `stop`. */
class Session {
  #workers = new Map();
  #waiting = new Map();
  #storage = null;
  #stopped = null;

  /** `onEnd` is called when the guest ends by itself, with whether it wants to start again. */
  constructor(onError, onEnd) {
    this.onError = onError;
    this.onEnd = onEnd;
    this.shuttingDown = false;
    this.words = null;
    this.memory = null;
    // Browsers only allow sound that begins with the user's click, so this must not wait.
    this.audio = new GuestAudio();
    this.audible = false;
  }

  /** Lets iOS end its programs and switch itself off. `onEnd` is called then, or if it cannot. */
  shutDown() {
    this.shuttingDown = true;
    this.#signal(RUN.SHUT_DOWN);
  }

  /** `cydia`: the archive to install, true for the one on the server, or false. */
  async start(file, directory, cydia, canvas) {
    const module = await compileEmulator();
    this.#check();
    let memory;
    try {
      memory = new WebAssembly.Memory({ ...MEMORY_PAGES, shared: true });
    } catch {
      throw new Error("The browser could not reserve 2 GiB of memory. Close other tabs, or use a 64-bit browser.");
    }
    this.memory = memory;
    // The device worker initialises memory and creates the stacks of the others.
    const { control, mailbox, threads } = await this.#spawn("device", { module, memory, cydia });
    this.words = new Int32Array(memory.buffer, control, CONTROL.SERIAL + SERIAL_BYTES / 4);
    const onError = (error) => this.#stopped || this.onError(error instanceof Error ? error : new Error(String(error)));
    this.#storage = await startStorage({ memory, mailbox, file, directory, logs: LOGS, onError });
    if (this.#stopped) this.#storage.terminate();
    const shared = { module, memory, control };
    await Promise.all([
      this.#spawn("cpu0", { ...shared, ...threads.cpu0 }),
      this.#spawn("cpu1", { ...shared, ...threads.cpu1 }),
    ]);
    // Without the display the guest still runs, and its serial log is useful.
    await this.#spawn("gpu", { ...shared, ...threads.gpu, canvas }, [canvas]).catch((error) => {
      this.#check();
      this.#workers.get("gpu")?.terminate();
      this.#workers.delete("gpu");
      showError("The display does not work", error.message);
    });
    await this.#spawn("net", { ...shared, ...threads.net });
    const options = chosenOptions();
    if (options & OPTION.JIT) await this.#spawn("jit", { ...shared, ...threads.jit });
    Atomics.store(this.words, CONTROL.OPTIONS, options);
    this.#signal(RUN.GO);
  }

  #check() {
    if (this.#stopped) throw new Error("Stopped while starting.");
  }

  #signal(value) {
    Atomics.store(this.words, CONTROL.RUN, value);
    Atomics.notify(this.words, CONTROL.RUN);
  }

  /** Starts a worker and resolves with its "ready" message. */
  #spawn(role, message, transfer = []) {
    this.#check();
    return new Promise((resolve, reject) => {
      this.#waiting.set(role, reject);
      const worker = new Worker(WORKERS[role], { type: "module", name: role });
      this.#workers.set(role, worker);
      const fail = (text, erase = false) => {
        const error = Object.assign(new Error(text), { erase });
        if (this.#waiting.delete(role)) reject(error);
        else if (!this.#stopped) this.onError(error);
      };
      worker.onmessage = ({ data }) => {
        if (data.type === "ready") {
          this.#waiting.delete(role);
          log(role, "ready");
          resolve(data);
        } else if (data.type === "error") fail(data.message, data.erase);
        else if (data.type === "ended") this.#stopped || this.onEnd(data.restart);
        else if (data.type === "log") log(role, data.message);
        else if (data.type === "gpu-stats") gpu.stats = data;
        else if (data.type === "gpu-report") gpu.reports.push(data);
      };
      worker.onerror = (event) => fail(event.message ? `${role}: ${event.message}` : `${WORKERS[role]} could not be loaded.`);
      worker.onmessageerror = () => fail(`${role}: a message could not be delivered.`);
      worker.postMessage({ type: "start", role, ...message }, transfer);
    });
  }

  /** Connects the sound, once the machine runs. */
  attachAudio() {
    if (this.audible) return;
    this.audible = true;
    const ring = Atomics.load(this.words, CONTROL.AUDIO) >>> 0;
    this.audio.attach(this.memory, ring).catch((error) => log("page", `there is no sound: ${error.message}`));
  }

  /** Asks every worker to finish so that saved data is flushed, then ends them. */
  stop() {
    this.#stopped ??= (async () => {
      for (const reject of this.#waiting.values()) reject(new Error("Stopped while starting."));
      this.#waiting.clear();
      if (this.words) {
        this.#signal(RUN.STOP);
        const state = (role) => Atomics.load(this.words, CONTROL.STATES + ROLES.indexOf(role));
        const deadline = performance.now() + 10_000;
        const busy = () => [...this.#workers.keys()].filter((role) => state(role) === STATE.READY);
        while (busy().length && performance.now() < deadline) await new Promise((done) => setTimeout(done, 20));
        const late = busy();
        if (late.length) log("page", `ended without a clean stop: ${late.join(", ")}`);
      }
      for (const worker of this.#workers.values()) worker.terminate();
      this.#workers.clear();
      this.#storage?.terminate();
      this.audio.close();
      this.words = null;
      this.memory = null;
    })();
    return this.#stopped;
  }
}

let session = null;
/** The GPU worker's last statistics, and what it executed and refused, for the current or last session. */
let gpu = { stats: null, reports: [] };
let image = null;

/** Folder of the chosen image's saved data in the browser's private storage, and the files in it. */
export const savedData = () => ({ folder: image?.directory, files: LOGS });
/** Frames presented since the session started. */
export function frameCount() {
  return session?.words ? Atomics.load(session.words, CONTROL.FRAMES) >>> 0 : 0;
}
/** The browser's GPU and the last statistics of the GPU worker. */
export function gpuReport() {
  const gl = new OffscreenCanvas(1, 1).getContext("webgl2");
  const info = gl?.getExtension("WEBGL_debug_renderer_info");
  return { renderer: info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : "unknown", ...gpu };
}
/** Instructions executed by each core, and guest time in seconds. */
export function guestProgress() {
  const words = session?.words;
  if (!words) return null;
  return {
    instructions: [0, 1].map((core) => readU64(words, CONTROL.INSTRUCTIONS + core * 2)),
    seconds: readU64(words, CONTROL.GUEST_TICKS) / TICKS_PER_SECOND,
  };
}
export function isRunning() {
  return Boolean(session?.words) && Atomics.load(session.words, CONTROL.STAGE) === STAGE.RUNNING;
}

// ---- Input -------------------------------------------------------------------------------------

/** Queues one event for the guest. False if there is no room yet. */
function sendInput(words, kind, code, x, y) {
  const head = Atomics.load(words, CONTROL.INPUT_HEAD);
  if ((head - Atomics.load(words, CONTROL.INPUT_TAIL)) >>> 0 >= INPUT_SLOTS) return false;
  const slot = CONTROL.INPUT + (head >>> 0) % INPUT_SLOTS * 4;
  [kind, code, x, y].forEach((value, i) => Atomics.store(words, slot + i, value));
  Atomics.store(words, CONTROL.INPUT_HEAD, (head + 1) | 0);
  return true;
}

/** Guest seconds a contact stays down, and up again, at the least. iOS does not see shorter ones. */
const HOLD = { down: 0.1, up: 0.05 };
/** Events of each button and finger that still have to be sent, and when it last changed. */
const contacts = new Map();
function sendContact(key, phase, ...event) {
  if (!session?.words) return;
  let contact = contacts.get(key);
  if (contact?.session !== session) contacts.set(key, (contact = { session, phase: "up", since: -Infinity, queue: [], timer: 0 }));
  // Only the newest of several waiting moves matters.
  if (phase === "move" && contact.queue.at(-1)?.phase === "move") contact.queue.pop();
  contact.queue.push({ phase, event });
  if (!contact.timer) flushContact(contact);
}
function flushContact(contact) {
  contact.timer = 0;
  while (contact.queue.length && contact.session.words) {
    const { words } = contact.session;
    const now = readU64(words, CONTROL.GUEST_TICKS) / TICKS_PER_SECOND;
    const { phase, event } = contact.queue[0];
    const early = phase !== "move" && phase !== contact.phase && now - contact.since < HOLD[contact.phase];
    if (early || !sendInput(words, ...event)) {
      contact.timer = setTimeout(flushContact, 10, contact);
      return;
    }
    contact.queue.shift();
    if (phase !== "move" && phase !== contact.phase) Object.assign(contact, { phase, since: now });
  }
}
const PHASE = { down: 0, move: 1, up: 2 };
/** Sends a touch at display pixel (x, y). `phase` is "down", "move" or "up"; `finger` is 0 to 9. */
export function sendTouch(finger, phase, x, y) {
  const limit = (value, size) => Math.min(size - 1, Math.max(0, Math.round(value)));
  sendContact(`finger ${finger}`, phase, 1, finger | (PHASE[phase] << 8), limit(x, WIDTH), limit(y, HEIGHT));
}
/** 0 home, 1 power, 2 volume up, 3 volume down, 4 mute switch. */
export function sendButton(button, down) {
  sendContact(`button ${button}`, down ? "down" : "up", 2, button | (down ? 256 : 0), 0, 0);
}

function connectTouch(screen) {
  /** Pointer id to finger numbers; an Alt drag owns two. */
  const pointers = new Map();
  const freeFinger = () => {
    const used = new Set([...pointers.values()].flatMap((p) => p.fingers));
    for (let finger = 0; finger < 10; finger++) if (!used.has(finger)) return finger;
    return -1;
  };
  const send = (pointer, event, phase) => {
    const box = screen.getBoundingClientRect();
    const x = ((event.clientX - box.left) / box.width) * WIDTH;
    const y = ((event.clientY - box.top) / box.height) * HEIGHT;
    sendTouch(pointer.fingers[0], phase, x, y);
    if (pointer.fingers.length > 1) sendTouch(pointer.fingers[1], phase, WIDTH - x, HEIGHT - y);
  };
  screen.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || pointers.has(event.pointerId)) return;
    event.preventDefault();
    const pointer = { fingers: [] };
    pointers.set(event.pointerId, pointer);
    for (let i = event.altKey ? 2 : 1; i > 0; i--) {
      const finger = freeFinger();
      if (finger >= 0) pointer.fingers.push(finger);
    }
    if (!pointer.fingers.length) return void pointers.delete(event.pointerId);
    screen.setPointerCapture(event.pointerId);
    send(pointer, event, "down");
  });
  screen.addEventListener("pointermove", (event) => {
    const pointer = pointers.get(event.pointerId);
    if (pointer) send(pointer, event, "move");
  });
  const release = (event) => {
    const pointer = pointers.get(event.pointerId);
    if (!pointer) return;
    send(pointer, event, "up");
    pointers.delete(event.pointerId);
  };
  screen.addEventListener("pointerup", release);
  screen.addEventListener("pointercancel", release);
}

/** Connects the controls on the phone's body. A held one has the class "held". */
function connectButtons(phone) {
  // Holding a finger on a control must not open a menu.
  phone.addEventListener("contextmenu", (event) => event.preventDefault());
  for (const element of phone.querySelectorAll("button")) {
    const button = Number(element.dataset.button);
    if (element.hasAttribute("aria-pressed")) {
      element.addEventListener("click", () => {
        const on = element.getAttribute("aria-pressed") !== "true";
        element.setAttribute("aria-pressed", on);
        sendButton(button, on);
      });
      continue;
    }
    let held = false;
    const set = (down) => {
      if (held === down) return;
      held = down;
      element.classList.toggle("held", down);
      sendButton(button, down);
    };
    const isKey = (event) => event.key === " " || event.key === "Enter";
    element.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      element.setPointerCapture(event.pointerId);
      set(true);
    });
    for (const type of ["pointerup", "pointercancel", "blur"]) element.addEventListener(type, () => set(false));
    element.addEventListener("keydown", (event) => isKey(event) && set(true));
    element.addEventListener("keyup", (event) => isKey(event) && set(false));
  }
}

// ---- Display -----------------------------------------------------------------------------------

/** Millimetres: the body, and the width of its display. */
const BODY = { width: 58.6, height: 123.8 };
const DISPLAY_WIDTH = 49.86;
const stacked = window.matchMedia("(max-width: 800px)");

/**
 * Makes the phone as large as the window allows, with its display on whole device pixels. When enlarging,
 * a whole scale is sharper and is used unless it wastes more than a quarter of the size.
 */
function layoutPhone() {
  const [main, phone, screen] = [$("main"), $("phone"), $("screen")];
  const ratio = window.devicePixelRatio || 1;
  const gap = parseFloat(getComputedStyle(main).rowGap);
  const width = main.clientWidth - 2 * gap;
  const height = document.documentElement.clientHeight;
  const [roomX, roomY] = stacked.matches ? [width, height * 0.72] : [width * 0.55, height - 3 * gap - $("controls").offsetHeight];
  const mm = Math.min(roomX / BODY.width, roomY / BODY.height);
  const fit = Math.max((mm * DISPLAY_WIDTH * ratio) / WIDTH, 0.1);
  const whole = Math.floor(fit);
  const exact = whole / fit >= 0.75;
  const scale = exact ? whole : fit;
  const size = [WIDTH, HEIGHT].map((pixels) => Math.floor(pixels * scale) / ratio);
  phone.style.setProperty("--mm", `${size[0] / DISPLAY_WIDTH}px`);
  const box = phone.getBoundingClientRect();
  const snap = (start, space) => Math.round((start + space / 2) * ratio) / ratio - start;
  Object.assign(screen.style, {
    width: `${size[0]}px`,
    height: `${size[1]}px`,
    left: `${snap(box.left, box.width - size[0])}px`,
    top: `${snap(box.top, box.height - size[1])}px`,
  });
  screen.classList.toggle("exact", exact);
}

/** Shows a new, black canvas. One can be handed to a worker only once, so every session needs its own. */
function newCanvas() {
  const canvas = Object.assign(document.createElement("canvas"), { width: WIDTH, height: HEIGHT });
  $("screen").replaceChildren(canvas);
  return canvas;
}

// ---- Log, status and speed ---------------------------------------------------------------------

/** What the guest wrote to its console, byte for byte, up to `GUEST_LOG_LIMIT`. */
let guestLog = [];
let guestLogBytes = 0;
/** Nodes that are waiting to be shown, and the length of the text that is. */
let logQueue = [];
let logLength = 0;
/** Whether the log stays at its end: until the user scrolls away from it. */
let logFollows = true;
let logSize = "";
const sizeOf = (view) => `${view.clientWidth}x${view.clientHeight}`;
function followLog() {
  if (logFollows) $("log").scrollTop = $("log").scrollHeight;
}

/** Adds a line from the emulator itself. It is shown between the guest's output but not saved with it. */
function log(source, message) {
  const line = document.createElement("span");
  line.className = "host";
  line.textContent = `${source}: ${message}`;
  logQueue.push(line);
}
function logGuest(bytes) {
  if (guestLogBytes < GUEST_LOG_LIMIT) guestLog.push(bytes);
  guestLogBytes += bytes.length;
  logQueue.push(document.createTextNode(serialDecoder.decode(bytes, { stream: true }).replaceAll("\r", "")));
}
function showLog() {
  if (!logQueue.length) return;
  const view = $("log");
  for (const node of logQueue) logLength += node.textContent.length;
  view.append(...logQueue);
  logQueue = [];
  while (logLength > LOG_LIMIT && view.childNodes.length > 1) {
    logLength -= view.firstChild.textContent.length;
    view.firstChild.remove();
  }
  followLog();
}
function clearLog() {
  guestLog = [];
  guestLogBytes = 0;
  logQueue = [];
  logLength = 0;
  logFollows = true;
  $("log").replaceChildren();
}
/** The guest's console output since the log was cleared, from piece `first` on, and the number of pieces. */
export async function guestOutput(first = 0) {
  return { text: await new Blob(guestLog.slice(first)).text(), pieces: guestLog.length };
}
let serialTail = 0;
let serialDecoder = new TextDecoder();
function readSerial(words) {
  const head = Atomics.load(words, CONTROL.SERIAL_HEAD);
  let count = (head - serialTail) >>> 0;
  if (!count) return;
  if (count > SERIAL_BYTES) {
    log("page", `${count - SERIAL_BYTES} bytes of serial output were lost here`);
    count = SERIAL_BYTES;
  }
  const ring = new Uint8Array(words.buffer, words.byteOffset + CONTROL.SERIAL * 4, SERIAL_BYTES);
  const from = ((head - count) >>> 0) % SERIAL_BYTES;
  const bytes = new Uint8Array(count);
  const first = Math.min(count, SERIAL_BYTES - from);
  bytes.set(ring.subarray(from, from + first));
  bytes.set(ring.subarray(0, count - first), first);
  serialTail = head;
  logGuest(bytes);
}

const readU64 = (words, at) => (Atomics.load(words, at) >>> 0) + (Atomics.load(words, at + 1) >>> 0) * 2 ** 32;
let sample = null;
function updateStats(words) {
  const now = performance.now();
  if (sample && now - sample.now < 500) return;
  const next = {
    now,
    frames: Atomics.load(words, CONTROL.FRAMES) >>> 0,
    ticks: readU64(words, CONTROL.GUEST_TICKS),
    instructions: [0, 1].map((core) => readU64(words, CONTROL.INSTRUCTIONS + core * 2)),
  };
  if (sample) {
    const seconds = (now - sample.now) / 1000;
    const speed = (next.ticks - sample.ticks) / TICKS_PER_SECOND / seconds;
    const mips = next.instructions.map((n, core) => ((n - sample.instructions[core]) / seconds / 1e6).toFixed(0));
    // Only pictures the guest drew count; the display itself may refresh without any.
    const fps = next.frames ? `${(((next.frames - sample.frames) >>> 0) / seconds).toFixed(1)} FPS` : "no frames";
    const missed = gpu.stats?.scanoutMissed;
    const parts = [fps, `guest time ${(speed * 100).toFixed(0)}%`, `${mips.join(" + ")} MIPS`];
    if (missed) parts.push(`${missed.toFixed(0)} layers/s copied`);
    $("stats").replaceChildren(
      ...parts.map((part, i) => Object.assign(document.createElement("span"), { textContent: i ? `\n${part}` : part })),
    );
  }
  sample = next;
}

function refresh() {
  requestAnimationFrame(refresh);
  const words = session?.words;
  if (words) {
    readSerial(words);
    updateStats(words);
    const stage = Atomics.load(words, CONTROL.STAGE);
    if (stage === STAGE.RUNNING) session.attachAudio();
    if (!stopping) setStatus(session.shuttingDown ? "Shutting down iOS…" : STAGE_TEXT[stage]);
    showProgress(stage === STAGE.RUNNING ? 0 : Atomics.load(words, CONTROL.PROGRESS));
  }
  $("stats").hidden = !words || !$("show-stats").checked;
  showLog();
}

function setStatus(text) {
  if ($("stage").textContent !== text) $("stage").textContent = text;
}
/** `thousandths`: 0 when there is nothing to show. */
function showProgress(thousandths) {
  const text = thousandths ? `${(thousandths / 10).toFixed(1)}%` : "";
  if ($("progress").textContent !== text) $("progress").textContent = text;
}
/** `erase`: offer to erase the saved data next to the message. */
function showError(title, details, erase = false) {
  const heading = document.createElement("strong");
  heading.textContent = title;
  $("error").replaceChildren(heading, `\n${details}`);
  if (erase) {
    const button = Object.assign(document.createElement("button"), { textContent: "Erase saved data" });
    button.addEventListener("click", eraseSavedData);
    $("error").append(document.createElement("br"), button);
  }
  $("error").hidden = false;
}

// ---- Page state --------------------------------------------------------------------------------

let usable = false;
let stopping = false;
function updateControls() {
  $("image").disabled = $("cydia").disabled = !usable || Boolean(session);
  $("start").disabled = !usable || !image || Boolean(session);
  $("stop").disabled = !session || stopping;
  $("erase").disabled = !usable || Boolean(session);
}

async function chooseImage(file) {
  $("error").hidden = true;
  image = null;
  $("image-name").textContent = $("image-name").title = file.name;
  updateControls();
  try {
    image = { file, directory: await identifyImage(file) };
    setStatus("Ready to start.");
  } catch (error) {
    setStatus("No image");
    showError("Wrong file", `${error.message}\nChoose the iOS 10.3.4 IPSW for iPhone5,2.`);
  }
  updateControls();
}

/** The user's Cydia archive. The kernel is only patched for Cydia at starts that have it, so it stays chosen. */
let cydia = null;
async function chooseCydia(file) {
  $("error").hidden = true;
  const magic = new TextDecoder("latin1").decode(await file.slice(257, 262).arrayBuffer());
  cydia = magic === "ustar" ? file : null;
  $("cydia-name").textContent = $("cydia-name").title = cydia ? file.name : "Choose Cydia.tar…";
  if (!cydia) showError("Wrong file", `${file.name} is not an uncompressed tar archive.\nChoose the Cydia.tar that scripts/cydia-bundle.mjs makes.`);
}

async function startSession() {
  if (session || !image) return;
  $("error").hidden = true;
  serialTail = 0;
  serialDecoder = new TextDecoder();
  gpu = { stats: null, reports: [] };
  sample = null;
  $("stats").textContent = "";
  const current = (session = new Session(
    (error) => endSession(current, error),
    async (restart) => {
      await endSession(current, null);
      if (current.shuttingDown) return;
      if (restart) startSession();
      else setStatus("Powered off.");
    },
  ));
  setStatus(STAGE_TEXT[STAGE.NONE]);
  updateControls();
  // Otherwise the browser may delete the phone when the disk fills up.
  navigator.storage.persist().then((kept) => kept || log("page", "The browser may delete the saved data when the disk is nearly full."), () => {});
  try {
    await importReadyState(image.directory, (done, total) => {
      if (current !== session || stopping) return false;
      setStatus("Loading first-boot state…");
      showProgress((done * 1000) / total);
      return true;
    });
    if (current !== session || stopping) return;
    setStatus(STAGE_TEXT[STAGE.NONE]);
    showProgress(0);
    const archive = cydia ?? new URLSearchParams(location.search).get("cydia") === "1";
    await current.start(image.file, image.directory, archive, newCanvas().transferControlToOffscreen());
    if ($("phone").querySelector("[aria-pressed=true]")) sendButton(4, true);
  } catch (error) {
    await endSession(current, error);
  }
}

async function endSession(ended, error) {
  if (ended !== session || stopping) return;
  stopping = true;
  setStatus("Stopping…");
  updateControls();
  if (ended.words) readSerial(ended.words);
  await ended.stop();
  session = null;
  stopping = false;
  newCanvas();
  showProgress(0);
  setStatus(error ? "Stopped by an error." : "Stopped.");
  log("page", error ? error.message : "stopped");
  if (error) showError("The emulator stopped", error.message, error.erase);
  updateControls();
}

/** iOS gets the time to shut down, unless it does not run yet. A second click stops it at once. */
function pressStop() {
  if (isRunning() && !session.shuttingDown) session.shutDown();
  else endSession(session, null);
}

async function eraseSavedData() {
  if (!window.confirm("Erase everything saved for all images, including the guest's files and settings?")) return;
  const root = await navigator.storage.getDirectory();
  const names = [];
  for await (const name of root.keys()) if (name.startsWith("image-")) names.push(name);
  try {
    for (const name of names) await root.removeEntry(name, { recursive: true });
    $("error").hidden = true;
    setStatus("Saved data erased.");
  } catch (error) {
    showError("Saved data was not erased", `Close other tabs that are running the emulator and try again. (${error.message})`);
  }
}

function saveLog() {
  const url = URL.createObjectURL(new Blob(guestLog, { type: "text/plain" }));
  Object.assign(document.createElement("a"), { href: url, download: "n42-serial.txt" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Shows how to run the proxy that this page's server does not have. */
function showProxyCommand() {
  $("proxy-command").textContent = `curl -fsSO ${new URL("proxy.mjs", location.href)} && node proxy.mjs ${location.origin}`;
  $("copy-proxy").addEventListener("click", () => navigator.clipboard.writeText($("proxy-command").textContent));
  $("proxy").hidden = false;
}

$("image").addEventListener("change", ({ target }) => target.files[0] && chooseImage(target.files[0]));
$("cydia").addEventListener("change", ({ target }) => target.files[0] && chooseCydia(target.files[0]));
$("start").addEventListener("click", startSession);
$("stop").addEventListener("click", pressStop);
$("erase").addEventListener("click", eraseSavedData);
$("save-log").addEventListener("click", saveLog);
$("clear-log").addEventListener("click", clearLog);
// A new size also scrolls the log. That is not the user, and the observer then goes back to the end.
$("log").addEventListener("scroll", ({ target }) => {
  if (sizeOf(target) === logSize) logFollows = target.scrollHeight - target.scrollTop - target.clientHeight < 40;
});
new ResizeObserver(([{ target }]) => {
  logSize = sizeOf(target);
  followLog();
}).observe($("log"));
connectTouch($("screen"));
connectButtons($("phone"));
new ResizeObserver(layoutPhone).observe($("controls"));
window.addEventListener("resize", layoutPhone);
window.addEventListener("pagehide", () => session?.stop());

if (!OWN_PROXY) showProxyCommand();
await ensureIsolation();
const missing = missingFeatures();
usable = missing.length === 0;
if (!usable) {
  setStatus("Unsupported browser");
  showError("Something the emulator needs is missing", missing.join("\n"));
}
updateControls();
refresh();
