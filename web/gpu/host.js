// The renderer's host services, backed by the emulator's wasm instance (crates/web/src/gpu_host.rs).

const SCRATCH = 64;

export class Host {
  constructor(thread, log) {
    this.x = thread.exports; this.memory = thread.memory; this.log = log;
    this.canDecodeTextures = true;
    this.out = this.x.gpu_alloc(SCRATCH);
    this.input = { at: 0, size: 0 }; this.output = { at: 0, size: 0 };
    if (!this.out) throw new Error('The emulator has no memory left for the GPU worker.');
    this.refresh();
  }
  /** Views keep the length the shared memory had when they were made. */
  refresh() { this.heap = new Uint8Array(this.memory.buffer); this.words = new Uint32Array(this.memory.buffer); }
  /** Address of a buffer with room for `size` bytes; valid until it is asked for again. */
  room(buffer, size) {
    if (buffer.size < size) {
      if (buffer.at) this.x.gpu_free(buffer.at, buffer.size);
      buffer.size = Math.max(size, 65536);
      buffer.at = this.x.gpu_alloc(buffer.size) >>> 0;
      if (!buffer.at) { buffer.size = 0; throw new Error('The emulator has no memory left for textures.'); }
    }
    if (this.heap.length < buffer.at + buffer.size) this.refresh();
    return buffer.at;
  }
  put(bytes) { const at = this.room(this.input, bytes.length || 1); this.heap.set(bytes, at); return at; }
  /** String number `n` that the last call returned. */
  text(n) {
    const at = this.words[(this.out >>> 2) + 2 * n], length = this.words[(this.out >>> 2) + 2 * n + 1];
    if (!length) return '';
    if (at + length > this.heap.length) this.refresh();
    return new TextDecoder().decode(this.heap.slice(at, at + length));
  }
  operations() { this.x.gpu_operations(this.out); return this.text(0); }

  compileShader(type, source) {
    const ok = this.x.gpu_translate_shader(type, this.put(source), source.length, this.out) !== 0;
    return { ok, text: this.text(0), log: this.text(1), version: isVersion300(source) ? 300 : 100 };
  }
  linkShaders(vertex, fragment) {
    const vs = this.put(vertex.source), fs = this.room(this.output, fragment.source.length || 1);
    this.heap.set(fragment.source, fs);
    const ok = this.x.gpu_link_shaders(vs, vertex.source.length, fs, fragment.source.length, this.out) !== 0;
    return { ok, vertex: this.text(0), fragment: this.text(1), log: this.text(2) };
  }
  hostName(name, version) {
    const bytes = new TextEncoder().encode(name);
    this.x.gpu_host_name(this.put(bytes), bytes.length, version, this.out);
    return this.text(0);
  }
  /** Null for a name that the translator added. */
  guestName(name) {
    const bytes = new TextEncoder().encode(name);
    return this.x.gpu_guest_name(this.put(bytes), bytes.length, this.out) ? this.text(0) : null;
  }
  decodeTexture(internal, w, h, bytes) {
    if (w <= 0 || h <= 0 || w > 4096 || h > 4096) return null;
    const at = this.put(bytes), out = this.room(this.output, w * h * 4);
    return this.x.gpu_decode_texture(internal, w, h, at, bytes.length, out, w * h * 4) ? this.heap.subarray(out, out + w * h * 4) : null;
  }

  surfaceDirty(id) {
    if (!this.x.gpu_surface_dirty(id, this.out)) return null;
    return [this.words[this.out >>> 2], this.words[(this.out >>> 2) + 1]];
  }
  surfaceRead(id, first, count, stride) {
    const size = count * stride, at = this.room(this.output, size);
    return this.x.gpu_surface_read(id, first, at, size) ? this.heap.subarray(at, at + size) : null;
  }
  surfaceRendered(id) { return this.x.gpu_surface_rendered(id); }
  surfaceWrite(id, bytes, version) { return this.x.gpu_surface_write(id, 0, this.put(bytes), bytes.length, version); }
  surfaceDetach(id, owner) { return this.x.gpu_surface_detach(id, owner) !== 0; }
  surfaceFind(pa) { return this.x.gpu_surface_find(pa) >>> 0; }

  /** What the display shows, or null when it has never been described. */
  scanout(frame) {
    const base = this.x.gpu_scanout() >>> 2, w = this.words;
    for (let tries = 0; tries < 100; tries++) {
      const sequence = Atomics.load(w, base);
      if (sequence & 1) continue;
      frame.count = Math.min(4, w[base + 1]); frame.background = w[base + 2];
      frame.words.set(w.subarray(base + 4, base + 4 + frame.count * 16));
      if (Atomics.load(w, base) === sequence) { frame.sequence = sequence; return true; }
    }
    return false;
  }
  /** Colour matrix and gamma of the published frame (15 + 1 + 768 words), or null when they change nothing. */
  displayColour() {
    if (!this.x.gpu_display_colour) return null;
    const size = 784 * 4, at = this.room(this.output, size);
    return this.x.gpu_display_colour(at) ? new Int32Array(this.memory.buffer, at, 784).slice() : null;
  }
  layerRead(layer, plane, offset, size) {
    const at = this.room(this.output, size);
    return this.x.gpu_layer_read(layer, plane, offset, at, size) ? this.heap.subarray(at, at + size) : null;
  }
}
/** A reusable description of one frame: 16 words per layer, as in `Scanout` of crates/web/src/lib.rs. */
export const newFrame = () => ({ count: 0, background: 0, sequence: 0, words: new Uint32Array(64) });
/** `#version 300 es` counts only as the first thing after white space and comments. */
const isVersion300 = (source) => /^(?:\s|\/\/.*|\/\*[^]*?\*\/)*#\s*version\s+300\b/.test(new TextDecoder().decode(source));
