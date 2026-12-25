// Plays the guest's sound. This file is loaded twice: as a module of the page, which uses
// `GuestAudio`, and as the AudioWorklet module, where `RingPlayer` runs on the audio thread.

/** Layout of the rings; the same as in crates/core/src/dev/audio.rs. Offsets are in words. */
export const RING = { HEAD: 0, TAIL: 1, RATE: 2, RUNNING: 3, LOST: 5, STARVED: 6, HEADER: 16, FRAMES: 1 << 14, MARGIN: 2048 };
export const RING_WORDS = RING.HEADER + RING.FRAMES;
/** The codec's outputs and the speaker amplifier; both are heard. */
export const STREAMS = 2;

/** Sound kept in reserve, in seconds. The device thread delivers in bursts of a few milliseconds. */
const RESERVE = 0.06;
/** Largest change of speed that keeps the reserve level while the two clocks differ. */
const MAX_TRIM = 0.005;
/** Samples over which sound fades in, and out when the data ends early. */
const FADE = 256;

/** Reads one ring, converts it to the output rate and adds it to the output. */
export class RingPlayer {
  #words;
  #base;
  #outputRate;
  #tail;
  /** Position between the frames `#tail` and `#tail + 1`. */
  #phase = 0;
  #playing = false;
  #reserve = 0;
  #volume = 0;
  #left = 0;
  #right = 0;

  /** `words` is an Int32Array on the shared memory, `base` the index of the ring's first word. */
  constructor(words, base, outputRate) {
    this.#words = words;
    this.#base = base;
    this.#outputRate = outputRate;
    // What was played before anyone listened is not worth hearing.
    this.#tail = Atomics.load(words, base + RING.HEAD);
    Atomics.store(words, base + RING.TAIL, this.#tail);
  }

  render(left, right) {
    const words = this.#words;
    const base = this.#base;
    const head = Atomics.load(words, base + RING.HEAD);
    const running = Atomics.load(words, base + RING.RUNNING) !== 0;
    const rate = Atomics.load(words, base + RING.RATE);
    let queued = (head - this.#tail) >>> 0;
    if (!this.#playing && this.#volume === 0 && queued === 0) return;
    const target = Math.max(8, Math.round(rate * RESERVE));

    if (queued > RING.FRAMES - RING.MARGIN) {
      // The writer has overtaken this reader, for example while the page was suspended.
      const skipped = queued - target;
      Atomics.add(words, base + RING.LOST, skipped);
      this.#tail = (this.#tail + skipped) | 0;
      queued = target;
      this.#reserve = target;
    }
    if (!this.#playing && (running ? queued >= target : queued > 0)) {
      this.#playing = true;
      this.#reserve = queued;
      this.#phase = 0;
    }
    this.#reserve += (queued - this.#reserve) * 0.02;
    const trim = running ? Math.max(-MAX_TRIM, Math.min(MAX_TRIM, ((this.#reserve - target) / target) * 0.02)) : 0;
    const step = (rate / this.#outputRate) * (1 + trim);
    const ring = base + RING.HEADER;
    const mask = RING.FRAMES - 1;

    let tail = this.#tail;
    let phase = this.#phase;
    for (let i = 0; i < left.length; i++) {
      // Interpolation looks two frames ahead. After the last frame of all, silence follows.
      if (this.#playing && queued < (running ? 3 : 1)) {
        this.#playing = false;
        if (running) Atomics.add(words, base + RING.STARVED, 1);
      }
      if (this.#playing) {
        const b = words[ring + (tail & mask)];
        const a = words[ring + ((tail - 1) & mask)];
        const c = queued > 1 ? words[ring + ((tail + 1) & mask)] : 0;
        const d = queued > 2 ? words[ring + ((tail + 2) & mask)] : 0;
        this.#left = cubic((a << 16) >> 16, (b << 16) >> 16, (c << 16) >> 16, (d << 16) >> 16, phase);
        this.#right = cubic(a >> 16, b >> 16, c >> 16, d >> 16, phase);
        phase += step;
        const whole = Math.min(Math.floor(phase), queued);
        phase -= Math.floor(phase);
        tail = (tail + whole) | 0;
        queued -= whole;
        this.#volume = Math.min(1, this.#volume + 1 / FADE);
      } else {
        // Holds the last value while it fades.
        this.#volume = Math.max(0, this.#volume - 1 / FADE);
      }
      left[i] += (this.#left * this.#volume) / 32768;
      right[i] += (this.#right * this.#volume) / 32768;
    }
    this.#tail = tail;
    this.#phase = phase;
    Atomics.store(words, base + RING.TAIL, tail);
  }
}

/** Catmull-Rom interpolation between `b` and `c`. */
function cubic(a, b, c, d, t) {
  return b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
}

const PROCESSOR = "guest-audio";
if (typeof registerProcessor === "function") {
  registerProcessor(
    PROCESSOR,
    class extends AudioWorkletProcessor {
      #players = [];

      constructor() {
        super();
        this.port.onmessage = ({ data }) => {
          this.#players = [];
          if (!data.buffer) return;
          const words = new Int32Array(data.buffer);
          for (let i = 0; i < STREAMS; i++) {
            this.#players.push(new RingPlayer(words, data.address / 4 + i * RING_WORDS, sampleRate));
          }
        };
      }

      // Outputs arrive filled with silence.
      process(_inputs, [[left, right]]) {
        for (const player of this.#players) player.render(left, right);
        return true;
      }
    },
  );
}

/**
 * The page's end. Create it while handling a click or key press: browsers only let sound start then.
 * If the browser refuses anyway, sound starts with the next click or key press.
 */
export class GuestAudio {
  #context = new AudioContext({ latencyHint: "interactive" });
  #node;
  #unlock = () => {
    if (this.#context.state === "closed") return;
    this.#context.resume().catch(() => {});
  };

  constructor() {
    this.#node = this.#load();
    // `attach` reports a failure; without it nobody has to handle one.
    this.#node.catch(() => {});
    for (const type of ["pointerdown", "keydown"]) window.addEventListener(type, this.#unlock, { capture: true, passive: true });
    this.#unlock();
  }

  async #load() {
    await this.#context.audioWorklet.addModule(import.meta.url);
    const node = new AudioWorkletNode(this.#context, PROCESSOR, { numberOfInputs: 0, outputChannelCount: [2] });
    node.connect(this.#context.destination);
    return node;
  }

  /** "running" once sound can be heard, "suspended" while the browser waits for a user gesture. */
  get state() {
    return this.#context.state;
  }

  /** Starts to play the rings at byte `address` of the emulator's shared memory. */
  async attach(memory, address) {
    const node = await this.#node;
    node.port.postMessage({ buffer: memory.buffer, address });
  }

  /** Ends the sound and releases the shared memory. */
  async close() {
    for (const type of ["pointerdown", "keydown"]) window.removeEventListener(type, this.#unlock, { capture: true });
    await this.#node.then((node) => {
      node.port.postMessage({});
      node.disconnect();
    }, () => {});
    if (this.#context.state !== "closed") await this.#context.close();
  }
}
