// Cached state of the one real WebGL2 context, and the per-guest-context state that is applied to it.

export const DIRTY_BLEND = 1, DIRTY_DEPTH = 2, DIRTY_STENCIL = 4, DIRTY_RASTER = 8, DIRTY_VIEW = 16, DIRTY_MASK = 32;
export const DIRTY_ALL = 63;

const CAP_BIT = new Map([
  [0x0be2, 'blend'], [0x0b71, 'depthTest'], [0x0b90, 'stencilTest'], [0x0c11, 'scissorTest'], [0x0b44, 'cull'],
  [0x8037, 'polygonOffset'], [0x0bd0, 'dither'], [0x809e, 'alphaToCoverage'], [0x80a0, 'sampleCoverage'],
]);
const CAP_GROUP = {
  blend: DIRTY_BLEND, depthTest: DIRTY_DEPTH, stencilTest: DIRTY_STENCIL, scissorTest: DIRTY_VIEW, cull: DIRTY_RASTER,
  polygonOffset: DIRTY_RASTER, dither: DIRTY_RASTER, alphaToCoverage: DIRTY_RASTER, sampleCoverage: DIRTY_RASTER,
};

/** Fixed-function render state that ES 1.1 and ES 2.0 share. Initial values are the GL defaults. */
export class RenderState {
  constructor(width = 0, height = 0) {
    this.blend = this.depthTest = this.stencilTest = this.scissorTest = this.cull = false;
    this.polygonOffset = this.alphaToCoverage = this.sampleCoverage = false;
    this.dither = true;
    this.blendSrcRgb = this.blendSrcA = 1; this.blendDstRgb = this.blendDstA = 0;
    this.blendEqRgb = this.blendEqA = 0x8006;
    this.blendR = this.blendG = this.blendB = this.blendA = 0;
    this.depthFunc = 0x0201; this.depthMask = true; this.depthNear = 0; this.depthFar = 1;
    this.stencil = [newStencilFace(), newStencilFace()];
    this.cullFace = 0x0405; this.frontFace = 0x0901;
    this.offsetFactor = this.offsetUnits = 0; this.lineWidth = 1;
    this.coverage = 1; this.coverageInvert = false;
    this.viewX = this.viewY = 0; this.viewW = width; this.viewH = height;
    this.scissorX = this.scissorY = 0; this.scissorW = width; this.scissorH = height;
    this.maskR = this.maskG = this.maskB = this.maskA = true;
    this.clearR = this.clearG = this.clearB = this.clearA = 0; this.clearDepth = 1; this.clearStencil = 0;
  }
  static capability(cap) { return CAP_BIT.get(cap); }
  static group(name) { return CAP_GROUP[name]; }
}
function newStencilFace() {
  return { func: 0x0207, ref: 0, valueMask: 0xffffffff, writeMask: 0xffffffff, fail: 0x1e00, zfail: 0x1e00, zpass: 0x1e00 };
}

/** Shadows WebGL2 bindings so that redundant calls never reach the browser's GPU process. */
export class StateCache {
  constructor(gl) {
    this.gl = gl;
    this.s = new RenderState(gl.drawingBufferWidth, gl.drawingBufferHeight);
    this.units = gl.getParameter(0x8b4d);
    this.uploadUnit = this.units - 1; // never used by guest programs
    this.scratchUnit = this.units - 2; // framebuffer snapshots and internal passes
    this.activeUnit = 0;
    this.tex2d = new Array(this.units).fill(null);
    this.cube = new Array(this.units).fill(null);
    this.samplers = new Array(this.units).fill(null);
    this.program = null; this.vao = null; this.array = null; this.drawFb = null; this.readFb = null;
    this.elements = new Map();
    this.rowLength = 0; this.alignment = 4;
    gl.pixelStorei(0x9241, 0); // UNPACK_PREMULTIPLY_ALPHA_WEBGL
    gl.pixelStorei(0x9243, 0); // UNPACK_COLORSPACE_CONVERSION_WEBGL
  }
  useProgram(p) { if (this.program !== p) { this.program = p; this.gl.useProgram(p); } }
  bindVao(v) { if (this.vao !== v) { this.vao = v; this.gl.bindVertexArray(v); } }
  bindArray(b) { if (this.array !== b) { this.array = b; this.gl.bindBuffer(0x8892, b); } }
  /** The index buffer binding belongs to the bound vertex array. */
  bindElement(b) {
    if (this.elements.get(this.vao) === b) return;
    this.elements.set(this.vao, b); this.gl.bindBuffer(0x8893, b);
  }
  bindDraw(f) { if (this.drawFb !== f) { this.drawFb = f; this.gl.bindFramebuffer(0x8ca9, f); } }
  bindRead(f) { if (this.readFb !== f) { this.readFb = f; this.gl.bindFramebuffer(0x8ca8, f); } }
  active(unit) { if (this.activeUnit !== unit) { this.activeUnit = unit; this.gl.activeTexture(0x84c0 + unit); } }
  bindTexture(unit, target, tex) {
    const bound = target === 0x0de1 ? this.tex2d : this.cube;
    if (bound[unit] === tex) return;
    this.active(unit); bound[unit] = tex; this.gl.bindTexture(target, tex);
  }
  bindSampler(unit, s) { if (this.samplers[unit] !== s) { this.samplers[unit] = s; this.gl.bindSampler(unit, s); } }
  unpack(rowLength, alignment) {
    if (this.rowLength !== rowLength) { this.rowLength = rowLength; this.gl.pixelStorei(0x0cf2, rowLength); }
    if (this.alignment !== alignment) { this.alignment = alignment; this.gl.pixelStorei(0x0cf5, alignment); }
  }
  enable(name, cap, on) {
    if (this.s[name] === on) return;
    this.s[name] = on;
    if (on) this.gl.enable(cap); else this.gl.disable(cap);
  }

  // Deleting an object unbinds it in WebGL; the cache must agree or a later bind is wrongly skipped.
  deleteTexture(tex) {
    for (let i = 0; i < this.units; i++) {
      if (this.tex2d[i] === tex) this.tex2d[i] = null;
      if (this.cube[i] === tex) this.cube[i] = null;
    }
    this.gl.deleteTexture(tex);
  }
  deleteBuffer(b) {
    if (this.array === b) this.array = null;
    if (this.elements.get(this.vao) === b) this.elements.delete(this.vao);
    this.gl.deleteBuffer(b);
  }
  deleteFramebuffer(f) {
    if (this.drawFb === f) this.drawFb = null;
    if (this.readFb === f) this.readFb = null;
    this.gl.deleteFramebuffer(f);
  }
  deleteVao(v) { if (this.vao === v) this.vao = null; this.elements.delete(v); this.gl.deleteVertexArray(v); }
  deleteProgram(p) { if (this.program === p) this.useProgram(null); this.gl.deleteProgram(p); }

  /** Applies the groups in `dirty` from `want`; `mask` is the colour channels the target can store. */
  apply(want, dirty, mask) {
    const gl = this.gl, s = this.s;
    if (dirty & DIRTY_BLEND) {
      this.enable('blend', 0x0be2, want.blend);
      if (want.blend) {
        if (s.blendSrcRgb !== want.blendSrcRgb || s.blendDstRgb !== want.blendDstRgb || s.blendSrcA !== want.blendSrcA || s.blendDstA !== want.blendDstA) {
          s.blendSrcRgb = want.blendSrcRgb; s.blendDstRgb = want.blendDstRgb; s.blendSrcA = want.blendSrcA; s.blendDstA = want.blendDstA;
          gl.blendFuncSeparate(s.blendSrcRgb, s.blendDstRgb, s.blendSrcA, s.blendDstA);
        }
        if (s.blendEqRgb !== want.blendEqRgb || s.blendEqA !== want.blendEqA) {
          s.blendEqRgb = want.blendEqRgb; s.blendEqA = want.blendEqA;
          gl.blendEquationSeparate(s.blendEqRgb, s.blendEqA);
        }
        if (s.blendR !== want.blendR || s.blendG !== want.blendG || s.blendB !== want.blendB || s.blendA !== want.blendA) {
          s.blendR = want.blendR; s.blendG = want.blendG; s.blendB = want.blendB; s.blendA = want.blendA;
          gl.blendColor(s.blendR, s.blendG, s.blendB, s.blendA);
        }
      }
    }
    if (dirty & DIRTY_DEPTH) {
      this.enable('depthTest', 0x0b71, want.depthTest);
      if (s.depthFunc !== want.depthFunc) gl.depthFunc(s.depthFunc = want.depthFunc);
      if (s.depthMask !== want.depthMask) gl.depthMask(s.depthMask = want.depthMask);
      if (s.depthNear !== want.depthNear || s.depthFar !== want.depthFar) {
        s.depthNear = want.depthNear; s.depthFar = want.depthFar; gl.depthRange(s.depthNear, s.depthFar);
      }
    }
    if (dirty & DIRTY_STENCIL) {
      this.enable('stencilTest', 0x0b90, want.stencilTest);
      for (let i = 0; i < 2; i++) {
        const a = s.stencil[i], b = want.stencil[i], face = i ? 0x0405 : 0x0404;
        if (a.func !== b.func || a.ref !== b.ref || a.valueMask !== b.valueMask) {
          a.func = b.func; a.ref = b.ref; a.valueMask = b.valueMask; gl.stencilFuncSeparate(face, a.func, a.ref, a.valueMask);
        }
        if (a.writeMask !== b.writeMask) { a.writeMask = b.writeMask; gl.stencilMaskSeparate(face, a.writeMask); }
        if (a.fail !== b.fail || a.zfail !== b.zfail || a.zpass !== b.zpass) {
          a.fail = b.fail; a.zfail = b.zfail; a.zpass = b.zpass; gl.stencilOpSeparate(face, a.fail, a.zfail, a.zpass);
        }
      }
    }
    if (dirty & DIRTY_RASTER) {
      this.enable('cull', 0x0b44, want.cull);
      this.enable('polygonOffset', 0x8037, want.polygonOffset);
      this.enable('dither', 0x0bd0, want.dither);
      this.enable('alphaToCoverage', 0x809e, want.alphaToCoverage);
      this.enable('sampleCoverage', 0x80a0, want.sampleCoverage);
      if (s.cullFace !== want.cullFace) gl.cullFace(s.cullFace = want.cullFace);
      if (s.frontFace !== want.frontFace) gl.frontFace(s.frontFace = want.frontFace);
      if (s.offsetFactor !== want.offsetFactor || s.offsetUnits !== want.offsetUnits) {
        s.offsetFactor = want.offsetFactor; s.offsetUnits = want.offsetUnits; gl.polygonOffset(s.offsetFactor, s.offsetUnits);
      }
      if (s.lineWidth !== want.lineWidth) gl.lineWidth(s.lineWidth = want.lineWidth);
      if (s.coverage !== want.coverage || s.coverageInvert !== want.coverageInvert) {
        s.coverage = want.coverage; s.coverageInvert = want.coverageInvert; gl.sampleCoverage(s.coverage, s.coverageInvert);
      }
    }
    if (dirty & DIRTY_VIEW) {
      this.viewport(want.viewX, want.viewY, want.viewW, want.viewH);
      this.enable('scissorTest', 0x0c11, want.scissorTest);
      if (want.scissorTest) this.scissor(want.scissorX, want.scissorY, want.scissorW, want.scissorH);
    }
    if (dirty & DIRTY_MASK) this.colorMask(want.maskR && !!(mask & 1), want.maskG && !!(mask & 2), want.maskB && !!(mask & 4), want.maskA && !!(mask & 8));
  }
  viewport(x, y, w, h) {
    const s = this.s;
    if (s.viewX === x && s.viewY === y && s.viewW === w && s.viewH === h) return;
    s.viewX = x; s.viewY = y; s.viewW = w; s.viewH = h; this.gl.viewport(x, y, w, h);
  }
  scissor(x, y, w, h) {
    const s = this.s;
    if (s.scissorX === x && s.scissorY === y && s.scissorW === w && s.scissorH === h) return;
    s.scissorX = x; s.scissorY = y; s.scissorW = w; s.scissorH = h; this.gl.scissor(x, y, w, h);
  }
  colorMask(r, g, b, a) {
    const s = this.s;
    if (s.maskR === r && s.maskG === g && s.maskB === b && s.maskA === a) return;
    s.maskR = r; s.maskG = g; s.maskB = b; s.maskA = a; this.gl.colorMask(r, g, b, a);
  }
  /** Turns off everything that could disturb an internal full-target pass. */
  plain() {
    this.enable('blend', 0x0be2, false); this.enable('depthTest', 0x0b71, false); this.enable('stencilTest', 0x0b90, false);
    this.enable('scissorTest', 0x0c11, false); this.enable('cull', 0x0b44, false);
    this.enable('alphaToCoverage', 0x809e, false); this.enable('sampleCoverage', 0x80a0, false);
    this.colorMask(true, true, true, true);
  }
}
