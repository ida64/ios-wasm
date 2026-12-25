// Browser side of `Mailbox` in crates/core/src/storage/overlay.rs: a worker that reads the user's IPSW
// and keeps the saved data in the origin private file system. Nothing leaves the browser.
// The page or another worker calls startStorage(); the same file is also the worker's script.

// Shared-memory layout in 32-bit words, and codes. Keep in step with overlay.rs.
const MAGIC = 0x4d32344e; // "N42M"
const HEADER = { MAGIC: 0, SLOTS: 1, SLOT_BYTES: 2, FILES: 3, POSTED: 4, COMPLETED: 5, DATA: 6 };
const FILES_AT = 16;
const FILE = { WORDS: 4, STATUS: 0, LENGTH_LOW: 1, LENGTH_HIGH: 2 };
const SLOT = { WORDS: 8, STATE: 0, OP: 1, FILE: 2, OFFSET_LOW: 3, OFFSET_HIGH: 4, LENGTH: 5, ERROR: 6 };
const STATE = { DONE: 2, FAILED: 3 };
const OP = { READ: 1, WRITE: 2, TRUNCATE: 3, FLUSH: 4, CLOSE: 5 };
const ERROR = { READ: 1, WRITE: 2, FULL: 3, IN_USE: 4, UNSUPPORTED: 5, OTHER: 7 };
const OPENED = 1; // File status; a failed open is 1 + error code.

const WORKER_NAME = "n42-storage";
const LOCK_WAIT_MS = 5000;

/**
 * Starts the storage worker and resolves with it once every file is open.
 * `mailbox` is `Mailbox::address()` in `memory`. `file` becomes file 0; `logs` are names inside the
 * private folder `directory` and become files 1, 2, ... `onError(message)` reports later I/O errors.
 * To stop, call `Mailbox::close` until it succeeds; the worker then ends by itself.
 */
export function startStorage({ memory, mailbox, file, directory, logs, onError = console.error }) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(import.meta.url, { type: "module", name: WORKER_NAME });
    const fail = (message) => {
      worker.terminate();
      reject(new Error(message));
    };
    worker.onerror = (event) => fail(event.message || "The storage worker could not be loaded.");
    worker.onmessage = ({ data }) => {
      if (data.type === "failed") return fail(data.message);
      if (data.type === "error") return onError(data.message);
      worker.onerror = (event) => onError(event.message);
      resolve(worker);
    };
    worker.postMessage({ memory, mailbox, file, directory, logs });
  });
}

/** The user's file. Slices are read on demand, so its size does not matter. */
class ImageFile {
  #file;
  #reader = new FileReaderSync();
  constructor(file) {
    this.#file = file;
  }
  size() {
    return this.#file.size;
  }
  read(target, offset) {
    const data = this.#reader.readAsArrayBuffer(this.#file.slice(offset, offset + target.length));
    if (data.byteLength !== target.length) throw new Error(`${this.#file.name} is shorter than before`);
    target.set(new Uint8Array(data));
  }
  close() {}
}

/** An append-only log in the origin private file system. */
class LogFile {
  #handle;
  #copy;
  constructor(handle, slotBytes) {
    this.#handle = handle;
    // File system calls do not accept shared memory in every browser.
    this.#copy = new Uint8Array(slotBytes);
  }
  size() {
    return this.#handle.getSize();
  }
  read(target, offset) {
    const data = this.#copy.subarray(0, target.length);
    if (this.#handle.read(data, { at: offset }) !== data.length) throw new Error("saved data is shorter than expected");
    target.set(data);
  }
  write(source, offset) {
    const data = this.#copy.subarray(0, source.length);
    data.set(source);
    // Browsers may report a full disk as a short write.
    if (this.#handle.write(data, { at: offset }) !== data.length) {
      throw new DOMException("The browser's storage is full.", "QuotaExceededError");
    }
  }
  truncate(length) {
    this.#handle.truncate(length);
  }
  flush() {
    this.#handle.flush();
  }
  close() {
    this.#handle.close();
  }
}

function errorCode(error, op) {
  if (error.name === "QuotaExceededError") return ERROR.FULL;
  if (op === OP.READ) return ERROR.READ;
  return op === undefined ? ERROR.OTHER : ERROR.WRITE;
}

/** A terminated worker can keep its files locked for some seconds, so a restart has to wait for them. */
async function openHandle(entry) {
  const giveUp = performance.now() + LOCK_WAIT_MS;
  for (;;) {
    try {
      return await entry.createSyncAccessHandle();
    } catch (error) {
      if (error.name !== "NoModificationAllowedError" || performance.now() > giveUp) throw error;
    }
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
}

async function openLogs(directory, names, slotBytes) {
  const root = await navigator.storage.getDirectory();
  const folder = await root.getDirectoryHandle(directory, { create: true });
  const files = [];
  try {
    for (const name of names) {
      const entry = await folder.getFileHandle(name, { create: true });
      files.push(new LogFile(await openHandle(entry), slotBytes));
    }
    return files;
  } catch (error) {
    for (const file of files) file.close();
    throw error;
  }
}

function openMessage(error) {
  if (error.name === "NoModificationAllowedError") {
    return [ERROR.IN_USE, "The saved data is in use. Close other tabs that are running this image, then start again."];
  }
  if (!globalThis.FileSystemSyncAccessHandle) return [ERROR.UNSUPPORTED, "This browser has no synchronous private file storage."];
  return [errorCode(error), `The browser did not open its private storage: ${error.message}`];
}

/** Serves requests in the order they were posted until the emulator closes the mailbox. */
function serve(words, base, buffer, files) {
  const at = base / 4;
  const slots = words[at + HEADER.SLOTS];
  const slotBytes = words[at + HEADER.SLOT_BYTES];
  const ring = at + FILES_AT + words[at + HEADER.FILES] * FILE.WORDS;
  const table = ring + slots;
  const data = base + words[at + HEADER.DATA];
  const lost = new Set();
  // Requests may have been posted since the first file was announced, so counting starts at zero.
  for (let done = 0; ; ) {
    if (Atomics.load(words, at + HEADER.POSTED) === done) {
      Atomics.wait(words, at + HEADER.POSTED, done);
      continue;
    }
    const slot = words[ring + ((done >>> 0) % slots)];
    const entry = table + slot * SLOT.WORDS;
    const op = words[entry + SLOT.OP];
    const index = words[entry + SLOT.FILE];
    const file = files[index];
    const offset = (words[entry + SLOT.OFFSET_HIGH] >>> 0) * 2 ** 32 + (words[entry + SLOT.OFFSET_LOW] >>> 0);
    let state = STATE.DONE;
    try {
      const bytes = new Uint8Array(buffer, data + slot * slotBytes, words[entry + SLOT.LENGTH]);
      if (op === OP.READ) file.read(bytes, offset);
      else if (op === OP.CLOSE) closeAll(files);
      // Writing on after a lost write would leave a hole in the log.
      else if (lost.has(index)) throw new Error("an earlier write failed");
      else if (op === OP.WRITE) file.write(bytes, offset);
      else if (op === OP.TRUNCATE) file.truncate(offset);
      else if (op === OP.FLUSH) file.flush();
    } catch (error) {
      state = STATE.FAILED;
      words[entry + SLOT.ERROR] = errorCode(error, op);
      if (!lost.has(index)) self.postMessage({ type: "error", message: `Storage: ${error.message}` });
      if (op !== OP.READ) lost.add(index);
    }
    Atomics.store(words, entry + SLOT.STATE, state);
    done = (done + 1) | 0;
    // After a close the emulator may reuse this memory as soon as it sees the count.
    Atomics.store(words, at + HEADER.COMPLETED, done);
    Atomics.notify(words, at + HEADER.COMPLETED);
    if (op === OP.CLOSE) return;
  }
}

function closeAll(files) {
  let failure;
  for (const file of files) {
    try {
      file.flush?.();
    } catch (error) {
      failure = error;
    }
    file.close();
  }
  if (failure) throw failure;
}

async function run({ memory, mailbox, file, directory, logs }) {
  const base = mailbox >>> 0;
  const buffer = memory.buffer;
  const words = new Int32Array(buffer);
  const at = base / 4;
  if (Atomics.load(words, at) !== MAGIC) {
    self.postMessage({ type: "failed", message: "The storage worker does not match this build of the emulator." });
    return;
  }
  const status = (index, value) => {
    Atomics.store(words, at + FILES_AT + index * FILE.WORDS + FILE.STATUS, value);
    Atomics.notify(words, at + HEADER.COMPLETED);
  };
  let files;
  try {
    if (logs.length + 1 > words[at + HEADER.FILES]) throw new Error("too many files");
    files = [new ImageFile(file), ...(await openLogs(directory, logs, words[at + HEADER.SLOT_BYTES]))];
  } catch (error) {
    const [code, message] = openMessage(error);
    for (let i = 0; i <= logs.length; i++) status(i, OPENED + code);
    self.postMessage({ type: "failed", message });
    return;
  }
  files.forEach((entry, i) => {
    const size = entry.size();
    words[at + FILES_AT + i * FILE.WORDS + FILE.LENGTH_LOW] = size | 0;
    words[at + FILES_AT + i * FILE.WORDS + FILE.LENGTH_HIGH] = Math.floor(size / 2 ** 32);
    status(i, OPENED);
  });
  self.postMessage({ type: "ready" });
  serve(words, base, buffer, files);
  self.close();
}

if (globalThis.WorkerGlobalScope && self.name === WORKER_NAME) self.onmessage = ({ data }) => run(data);
