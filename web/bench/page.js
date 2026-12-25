// Runs inside the emulator page; run.mjs calls it.
import { frameCount, gpuReport, guestOutput, guestProgress, isRunning, savedData, sendButton, sendTouch } from "../main.js";
import { summarize, transition } from "./stats.js";

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

/** `seen`: how much of the guest's output, the emulator's lines and the GPU reports the caller has. */
export async function status(seen = { output: 0, lines: 0, reports: 0 }) {
  const error = document.getElementById("error");
  const running = isRunning();
  const output = await guestOutput(seen.output);
  const lines = hostLines();
  const gpu = gpuReport();
  return {
    now: performance.now(),
    frames: frameCount(),
    running,
    progress: running ? guestProgress() : null,
    error: error.hidden ? null : error.innerText,
    stage: document.getElementById("stage").innerText,
    output: output.text,
    lines: lines.slice(seen.lines),
    gpu: { renderer: gpu.renderer, stats: gpu.stats },
    reports: gpu.reports.slice(seen.reports),
    seen: { output: output.pieces, lines: lines.length, reports: gpu.reports.length },
  };
}

/** The emulator's own lines in the log. */
const hostLines = () => [...document.querySelectorAll("#log .host")].map((line) => line.textContent);

/** Wakes the display and leaves the lock screen, if there is one. */
export async function pressHome(times) {
  for (let i = 0; i < times; i++) {
    sendButton(0, true);
    await sleep(120);
    sendButton(0, false);
    await sleep(1500);
  }
}

/** Swipes between home screen pages, back and forth, until `done()`. */
async function swipePages(done) {
  for (let left = true; !done(); left = !left) {
    const [from, to] = left ? [540, 100] : [100, 540];
    const start = performance.now();
    sendTouch(0, "down", from, 560);
    for (let t = 0; t < 1; ) {
      await new Promise(requestAnimationFrame);
      t = Math.min(1, (performance.now() - start) / 350);
      sendTouch(0, "move", from + (to - from) * t, 560);
    }
    sendTouch(0, "up", to, 560);
    await sleep(250);
  }
}

/** Records when frames are presented until `end`. */
async function record(end) {
  const times = [];
  let seen = frameCount();
  // Nested timers run every 4 ms, which bounds the error of each time.
  for (let now = performance.now(); now < end; now = performance.now()) {
    const frames = frameCount();
    for (; seen !== frames; seen = (seen + 1) >>> 0) times.push(now);
    await sleep(0);
  }
  return times;
}

/** Measures the frame rate for `seconds` while swiping. */
export async function measure(seconds) {
  const start = performance.now();
  const end = start + seconds * 1000;
  const [times] = await Promise.all([record(end), swipePages(() => performance.now() >= end)]);
  return { ...summarize(times, start, end), error: (await status()).error };
}

/** Opens the app whose icon is at display pixel (x, y) and closes it with Home, for `seconds`. */
export async function measureApp(seconds, x, y) {
  const start = performance.now();
  const end = start + seconds * 1000;
  const actions = [];
  const act = async () => {
    for (let open = true; performance.now() < end - 2000; open = !open) {
      actions.push({ open, at: performance.now() });
      if (open) sendTouch(0, "down", x, y);
      else sendButton(0, true);
      await sleep(80);
      if (open) sendTouch(0, "up", x, y);
      else sendButton(0, false);
      await sleep(1920);
    }
  };
  const [times] = await Promise.all([record(end), act()]);
  return { transitions: actions.map(({ open, at }, i) => ({ open, ...transition(times, at, actions[i + 1]?.at ?? end) })), error: (await status()).error };
}

/** A file input that is not part of the page, for `importState`. */
export function stateInput() {
  return Object.assign(document.createElement("input"), { type: "file", multiple: true });
}
/**
 * Replaces the chosen image's saved data with a state directory of the command line, whose files have
 * the same contents and are called disk.log, nand.log and so on. Returns the sizes.
 */
export async function importState(input) {
  const { folder, files } = savedData();
  const root = await navigator.storage.getDirectory();
  await root.removeEntry(folder, { recursive: true }).catch((error) => {
    if (error.name !== "NotFoundError") throw error;
  });
  const directory = await root.getDirectoryHandle(folder, { create: true });
  const sizes = {};
  for (const name of files) {
    const file = [...input.files].find((f) => f.name === `${name}.log`);
    if (!file) throw new Error(`the state directory has no ${name}.log`);
    const target = await (await directory.getFileHandle(name, { create: true })).createWritable();
    await file.stream().pipeTo(target);
    sizes[name] = file.size;
  }
  return sizes;
}
