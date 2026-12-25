// Buffers for vertices and indices that live for one draw.

const COUNT = 8; // used in turn, so that the driver never has to copy a buffer the GPU still reads

export class Stream {
  constructor(r, target, size) {
    this.r = r; this.target = target; this.size = size;
    this.buffers = []; this.next = 0; this.retired = [];
    this.gl = null; this.mirror = null; // the buffer being filled and its CPU copy
    this.cursor = this.sent = size; // "full": the first reservation creates a buffer
  }
  /** Reserves `length` bytes at an offset of at least `least`, aligned to 4. Read `gl` and `mirror` afterwards. */
  reserve(length, least = 0) {
    let at = Math.max(this.cursor, least) + 3 & ~3;
    if (at + length > this.size) {
      this.flush();
      if (least + length + 4 > this.size) {
        this.retired.push(...this.buffers); this.buffers = []; this.next = 0;
        while (this.size < least + length + 4) this.size *= 2;
      }
      this.rotate();
      at = least + 3 & ~3;
    }
    if (this.sent === this.cursor) this.sent = at;
    this.cursor = at + length;
    return at;
  }
  bind() { if (this.target === 0x8892) this.r.cache.bindArray(this.gl); else this.r.cache.bindElement(this.gl); }
  rotate() {
    if (this.buffers.length < COUNT) this.buffers.push({ gl: this.r.gl.createBuffer(), mirror: new Uint8Array(this.size) });
    const b = this.buffers[this.next % this.buffers.length];
    this.next = (this.next + 1) % COUNT;
    this.gl = b.gl; this.mirror = b.mirror;
    this.bind(); this.r.gl.bufferData(this.target, this.size, 0x88e8);
    this.cursor = this.sent = 0;
  }
  /** Sends reserved bytes to the GPU; call before the draw that reads them. */
  flush() {
    if (this.sent === this.cursor) return;
    this.bind();
    this.r.gl.bufferSubData(this.target, this.sent, this.mirror, this.sent, this.cursor - this.sent);
    this.r.stats.uploadBytes += this.cursor - this.sent;
    this.sent = this.cursor;
  }
  /** Frees buffers that were outgrown; only between draws. */
  trim() {
    for (const b of this.retired) this.r.cache.deleteBuffer(b.gl);
    this.retired.length = 0;
  }
}

/**
 * The indices of one draw. Every draw replaces the whole buffer: after a partial update of a buffer that
 * the GPU still reads, ANGLE on Metal copies it on the GPU, and then waits for that copy because it has to
 * look at the indices itself, which costs a full GPU round trip per draw.
 */
export class IndexBuffer {
  constructor(r) { this.r = r; this.gl = null; this.mirror = new Uint8Array(1 << 12); this.length = 0; }
  /** Makes room for `length` bytes in `mirror`. */
  reserve(length) {
    if (length > this.mirror.length) this.mirror = new Uint8Array(sizeFor(length));
    this.length = length;
  }
  flush() {
    this.gl ??= this.r.gl.createBuffer();
    this.r.cache.bindElement(this.gl);
    // Few different sizes, so that the driver can reuse its memory.
    this.r.gl.bufferData(0x8893, this.mirror, 0x88e0, 0, sizeFor(this.length));
    this.r.stats.uploadBytes += this.length;
  }
}
const sizeFor = (length) => Math.max(64, 2 ** Math.ceil(Math.log2(length)));
