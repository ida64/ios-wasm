// Boots the emulator in Chrome and measures the frame rate of the home screen while swiping pages.
// With --boot it only boots for some seconds. Every run is saved in test-runs/browser/.
// Exit status: 0 the target was met, 1 it was not, 2 nothing could be measured. With --boot: 0 the
// guest was still running at the end, 2 it was not.
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const TARGET = 30;
/** Frame times are known to 4 ms, which is this much at 30 FPS over one second. */
const RESOLUTION = 0.15;
const USAGE = `usage: node web/bench/run.mjs --image restore.ipsw [options]
  --import DIR  first replace the saved data with a state directory of n42-cli boot --state;
                no process may be using it
  --query TEXT  open the page with this query, for example state=1&jit=1
  --jit         translate guest code to WebAssembly
  --crash       with --boot: end the browser without pressing Stop
  --boot S      boot for S seconds, save the run and measure no frame rate
  --settle S    seconds from the first frame until the home screen is expected (default 90)
  --timeout S   seconds to wait for the first frame (default 600)
  --seconds S   length of the measurement (default 30)
  --app X,Y     then also open and close the app whose icon is at this display pixel
  --profile DIR keep the browser profile, and with it the guest's saved data, in DIR; serves the page
                on port 8123, because browsers keep data apart by port
  --browser P   Chrome or Chromium executable
  --out DIR     where to save the run (default test-runs/browser)
  --url URL     use a page that is already being served
  --window      open a visible window instead of running headless`;

const BROWSERS = [
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/Applications/Chromium.app/Contents/MacOS/Chromium",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
];
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

/** Resolves with the first match of `pattern` in the lines of a child's output. */
function firstMatch(child, stream, pattern, what) {
  return new Promise((found, fail) => {
    child.on("error", fail);
    child.on("exit", (code) => fail(new Error(`${what} ended with status ${code}`)));
    createInterface({ input: stream }).on("line", (line) => {
      const match = pattern.exec(line);
      if (match) found(match[0]);
    });
  });
}

/** A minimal DevTools protocol client for one page. */
async function openPage(endpoint, url) {
  const socket = new WebSocket(endpoint);
  await new Promise((open, fail) => {
    socket.onopen = open;
    socket.onerror = () => fail(new Error("could not connect to the browser"));
  });
  const calls = new Map();
  let id = 0;
  let gone = "";
  const closed = (why) => {
    gone ||= why;
    for (const { fail } of calls.values()) fail(new Error(gone));
    calls.clear();
  };
  socket.onclose = () => closed("the browser closed");
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    // This one carries the cause; the other can come first, or alone.
    if (message.method === "Target.targetCrashed") return closed(`the page crashed: ${message.params.status}, code ${message.params.errorCode}`);
    if (message.method === "Inspector.targetCrashed") return void setTimeout(closed, 500, "the page crashed");
    const call = calls.get(message.id);
    if (!call) return;
    calls.delete(message.id);
    if (message.error) call.fail(new Error(message.error.message));
    else call.done(message.result);
  };
  let sessionId;
  const send = (method, params = {}) =>
    new Promise((done, fail) => {
      if (gone) return fail(new Error(gone));
      calls.set(++id, { done, fail });
      socket.send(JSON.stringify({ id, method, params, sessionId }));
    });
  await send("Target.setDiscoverTargets", { discover: true });
  const { targetId } = await send("Target.createTarget", { url });
  ({ sessionId } = await send("Target.attachToTarget", { targetId, flatten: true }));
  await send("Inspector.enable");
  const evaluate = async (expression) => {
    const { result, exceptionDetails } = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  };
  return { send, evaluate, close: () => socket.close() };
}

async function until(seconds, what, check) {
  for (const end = Date.now() + seconds * 1000; Date.now() < end; await sleep(250)) {
    const value = await check();
    if (value) return value;
  }
  throw new Error(`timed out after ${seconds} s waiting for ${what}`);
}

/** Collects what is saved about a run: pictures, the guest's console output and a description. */
async function startCapture(page, url, folder) {
  await mkdir(folder, { recursive: true });
  const pad = (n) => String(n).padStart(2, "0");
  const t = new Date();
  const stamp = `${t.getFullYear()}-${pad(t.getMonth() + 1)}-${pad(t.getDate())}_${pad(t.getHours())}${pad(t.getMinutes())}${pad(t.getSeconds())}`;
  const name = join(folder, stamp);
  const { product } = await page.send("Browser.getVersion");
  const view = await page.evaluate("document.visibilityState + ', view ' + [innerWidth, innerHeight, devicePixelRatio].join(' x ')");
  const wasm = Buffer.from(await (await fetch(new URL("pkg/n42.wasm", url))).arrayBuffer());
  const modified = (await fetch(new URL("pkg/n42.wasm", url), { method: "HEAD" })).headers.get("last-modified");
  const samples = [];
  const end = { output: "", lines: [], reports: [], gpu: { renderer: "unknown", stats: null }, error: null };
  let seen;
  const pictures = new Set();
  let lastPicture = 0;
  const write = (suffix, data) => writeFile(`${name}-${suffix}`, data);
  const picture = async (label) => {
    pictures.add(label);
    if (label === "page") lastPicture = Date.now();
    const shot = await page.send("Page.captureScreenshot", { format: "png" });
    await write(`${label}.png`, Buffer.from(shot.data, "base64"));
  };
  return {
    name, write, picture,
    /** Copies what is new, so that a crash of the page loses little. */
    async sample() {
      const value = await page.evaluate(`import("/bench/page.js").then((bench) => bench.status(${JSON.stringify(seen)}))`);
      seen = value.seen;
      end.output += value.output;
      end.lines.push(...value.lines);
      end.reports.push(...value.reports);
      end.error = value.error;
      end.gpu = { renderer: value.gpu.renderer, stats: value.gpu.stats ?? end.gpu.stats };
      if (value.progress) samples.push({ now: value.now, ...value.progress });
      // A crash takes the picture with it, so keep a recent one, and the first that the GPU drew.
      if (!pictures.has("first-gpu-frame") && end.gpu.stats?.scanoutDirect) await picture("first-gpu-frame");
      if (value.running && Date.now() - lastPicture > 10_000) await picture("page");
      return value;
    },
    async save(reason, stopped) {
      // A page that crashed or closed cannot add anything to what was sampled.
      const value = await this.sample().catch(() => null);
      if (value && !stopped) await picture("page").catch(() => {});
      await write("serial.log", end.output);
      if (end.reports.length) await write("gpu.log", end.reports.map(({ type, ...report }) => JSON.stringify(report, null, 1)).join("\n"));
      await write("info.txt", describe({ stamp, product, view, url, wasm, modified, samples, reason, end }));
      console.log(`saved ${name}-*`);
    },
  };
}

function describe({ stamp, product, view, url, wasm, modified, samples, reason, end }) {
  const sum = (s) => s.instructions[0] + s.instructions[1];
  const lines = samples.slice(1).map((s, i) => {
    const before = samples[i];
    const seconds = (s.now - before.now) / 1000;
    return { at: (s.now - samples[0].now) / 1000, mips: (sum(s) - sum(before)) / seconds / 1e6, guest: s.seconds, frames: s.frames };
  });
  const rates = lines.map((l) => l.mips);
  const last = samples.at(-1);
  return [
    `Browser run ${stamp}`,
    "",
    `Browser      ${product}, page ${view}`,
    `URL          ${url}`,
    `Build        n42.wasm sha256 ${createHash("sha256").update(wasm).digest("hex").slice(0, 16)}, ${wasm.length} bytes, built ${modified ?? "unknown"}`,
    `Stop reason  ${reason || end.error || "none given"}`,
    `Guest        ${last ? `${last.seconds.toFixed(1)} s of guest time, ${(sum(last) / 1e6).toFixed(0)} million instructions` : "did not run"}`,
    `Speed        ${rates.length ? `${Math.max(...rates).toFixed(0)} million instructions per second at most, both cores together` : "not measured"}`,
    `GPU          ${end.gpu.renderer}`,
    `GPU worker   ${end.gpu.stats ? JSON.stringify(end.gpu.stats) : "sent no statistics"}`,
    `Serial log   ${end.output.length} characters, only what the guest wrote`,
    "",
    "Messages from the emulator:",
    ...end.lines.map((line) => `  ${line}`),
    "",
    "Seconds since the machine started, million instructions per second, guest time:",
    ...lines.map((l) => `  ${l.at.toFixed(1).padStart(6)} ${l.mips.toFixed(0).padStart(6)} ${l.guest.toFixed(1).padStart(8)}`),
    "",
  ].join("\n");
}

async function run(options, cleanup) {
  const image = resolve(options.image);
  if (!existsSync(image)) throw new Error(`${image} does not exist`);
  const browser = options.browser ?? BROWSERS.find(existsSync);
  if (!browser) throw new Error("no Chrome or Chromium found; pass --browser");
  const [settle, timeout, seconds, boot] = [options.settle, options.timeout, options.seconds, options.boot ?? 0].map(Number);
  const icon = options.app?.split(",").map(Number);
  if (icon && (icon.length !== 2 || icon.some((v) => !(v >= 0)))) throw new Error("--app needs X,Y");
  if (![settle, timeout, seconds, boot].every((n) => n >= 0) || seconds < 1) throw new Error("times must be positive numbers");

  let url = options.url;
  if (!url) {
    const server = spawn(process.execPath, [fileURLToPath(new URL("../../scripts/serve.mjs", import.meta.url)), options.profile ? "8123" : "0"], {
      stdio: ["ignore", "pipe", "inherit"],
    });
    cleanup.push(() => server.kill());
    url = await firstMatch(server, server.stdout, /http:\S+/, "the server");
  }

  if (options.query) url = new URL(`?${options.query}`, url).href;
  else if (options.jit) url = new URL("?jit=1&stats=1", url).href;

  let profile = options.profile && resolve(options.profile);
  if (!profile) {
    profile = await mkdtemp(join(tmpdir(), "n42-bench-"));
    cleanup.push(() => rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }));
  }
  const chrome = spawn(
    browser,
    [
      `--user-data-dir=${profile}`,
      "--remote-debugging-port=0",
      "--no-first-run",
      "--no-default-browser-check",
      // Keep full speed when the window is covered.
      "--disable-backgrounding-occluded-windows",
      "--disable-renderer-backgrounding",
      "--disable-background-timer-throttling",
      "--window-size=1200,1300",
      ...(options.window ? [] : ["--headless=new", "--use-angle=metal"].slice(0, process.platform === "darwin" ? 2 : 1)),
      "about:blank",
    ],
    { stdio: ["ignore", "ignore", "pipe"] },
  );
  const exited = new Promise((done) => chrome.on("exit", done));
  cleanup.push(async () => {
    chrome.kill();
    await exited;
  });
  const page = await openPage(await firstMatch(chrome, chrome.stderr, /ws:\S+/, "the browser"), url);
  cleanup.push(() => page.close());

  // Evaluating fails while the page is being replaced.
  await until(30, "the page", () => page.evaluate("document.readyState === 'complete' && document.getElementById('error') !== null").catch(() => false));
  const capture = await startCapture(page, url, resolve(options.out));
  const status = async () => {
    const value = await capture.sample();
    if (value.error) throw new Error(value.error);
    return value;
  };
  let reason = "";
  /** Set once the page was asked to stop: its picture was taken before that. */
  let stopped = false;
  try {
    return await drive();
  } catch (error) {
    reason = error.message;
    throw error;
  } finally {
    await capture.save(reason, stopped).catch((error) => console.error(`the run could not be saved: ${error.message}`));
  }

  async function drive() {
  await status();
  const { root } = await page.send("DOM.getDocument");
  const { nodeId } = await page.send("DOM.querySelector", { nodeId: root.nodeId, selector: "#image" });
  await page.send("DOM.setFileInputFiles", { nodeId, files: [image] });
  await until(30, "the image to be accepted", async () => {
    await status();
    return page.evaluate("!document.getElementById('start').disabled");
  });
  if (options.import) {
    const folder = resolve(options.import);
    const files = ["disk", "nand", "index", "plan"].map((name) => join(folder, `${name}.log`));
    const missing = files.find((file) => !existsSync(file));
    if (missing) throw new Error(`${missing} does not exist`);
    const input = await page.send("Runtime.evaluate", {
      expression: "import('/bench/page.js').then((bench) => (globalThis.benchInput = bench.stateInput()))",
      awaitPromise: true,
    });
    await page.send("DOM.setFileInputFiles", { objectId: input.result.objectId, files });
    const sizes = await page.evaluate("import('/bench/page.js').then((bench) => bench.importState(globalThis.benchInput))");
    console.log(`imported ${folder}: ${JSON.stringify(sizes)}`);
  }
  await page.evaluate("document.getElementById('start').click()");
  if (boot) {
    for (const end = Date.now() + boot * 1000; Date.now() < end; await sleep(500)) await status();
    reason = `time limit of ${boot} s, then ${options.crash ? "the browser was ended" : "Stop was pressed"}`;
    await capture.picture("page");
    stopped = true;
    if (!options.crash) {
      await page.evaluate("document.getElementById('stop').click()");
      await until(30, "the session to stop", () => page.evaluate("!document.getElementById('start').disabled"));
    }
    return 0;
  }
  console.log("starting; waiting for the first frame");
  await until(timeout, "the first frame", async () => {
    const { running, frames } = await status();
    return running && frames > 0;
  });
  console.log(`first frame; measuring in ${settle} s`);
  for (const end = Date.now() + settle * 1000; Date.now() < end; await sleep(250)) await status();
  await page.evaluate("import('/bench/page.js').then((bench) => bench.pressHome(2))");

  await capture.picture("home");
  const result = await page.evaluate(`import('/bench/page.js').then((bench) => bench.measure(${seconds}))`);
  if (result.error) throw new Error(result.error);
  const passed = result.minimum >= TARGET - RESOLUTION;
  const app = icon && (await page.evaluate(`import('/bench/page.js').then((bench) => bench.measureApp(${seconds}, ${icon[0]}, ${icon[1]}))`));
  if (app?.error) throw new Error(app.error);
  await capture.write("result.json", JSON.stringify({ target: TARGET, passed, ...result, transitions: app?.transitions }, null, 2));

  const show = (value) => value.toFixed(1).padStart(6);
  console.log(`frames per second over ${result.seconds.toFixed(0)} s (${result.frames} frames, 1 s windows)`);
  console.log(`  median         ${show(result.median)}`);
  console.log(`  5th percentile ${show(result.p5)}`);
  console.log(`  minimum        ${show(result.minimum)}`);
  console.log(`  longest gap    ${show(result.longestGapMs)} ms`);
  for (const t of app?.transitions ?? []) {
    console.log(`  ${t.open ? "open " : "close"} ${t.frames} frames at ${show(t.rate)}, first after ${t.waitMs?.toFixed(0) ?? "-"} ms, longest gap ${t.longestGapMs.toFixed(0)} ms`);
  }
  console.log(`check that ${capture.name}-home.png shows the home screen; the script cannot tell`);
  console.log(passed ? `passed: never below ${TARGET}` : `FAILED: below ${TARGET}`);
  reason = "end of the measurement";
  return passed ? 0 : 1;
  }
}

let options;
try {
  ({ values: options } = parseArgs({
    options: {
      image: { type: "string" },
      settle: { type: "string", default: "90" },
      timeout: { type: "string", default: "600" },
      app: { type: "string" },
      seconds: { type: "string", default: "30" },
      profile: { type: "string" },
      browser: { type: "string" },
      boot: { type: "string" },
      url: { type: "string" },
      out: { type: "string", default: fileURLToPath(new URL("../../test-runs/browser", import.meta.url)) },
      crash: { type: "boolean", default: false },
      import: { type: "string" },
      query: { type: "string" },
      jit: { type: "boolean", default: false },
      window: { type: "boolean", default: false },
    },
  }));
  if (!options.image) throw new Error("--image is required");
} catch (error) {
  console.error(`${error.message}\n${USAGE}`);
  process.exit(2);
}
const cleanup = [];
for (const signal of ["SIGINT", "SIGTERM"]) {
  process.on(signal, async () => {
    for (const step of cleanup.splice(0).reverse()) await step();
    process.exit(2);
  });
}
process.exitCode = await run(options, cleanup).catch((error) => {
  console.error(`error: ${error.message}`);
  return 2;
});
for (const step of cleanup.reverse()) await step();
process.exit();
