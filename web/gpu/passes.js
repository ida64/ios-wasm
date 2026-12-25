// Internal GPU passes: copies between formats, flips and framebuffer snapshots.

const QUAD = `#version 300 es
precision highp float;
uniform vec4 u_dst, u_src;
out vec2 v_uv;
void main() {
  vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  v_uv = mix(u_src.xy, u_src.zw, p);
  gl_Position = vec4(mix(u_dst.xy, u_dst.zw, p), 0.0, 1.0);
}`;
const COPY = `#version 300 es
precision highp float;
uniform highp sampler2D u_tex;
uniform float u_level;
in vec2 v_uv;
out vec4 o_color;
void main() { o_color = textureLod(u_tex, v_uv, u_level); }`;
const LAYER = `#version 300 es
precision highp float;
uniform highp sampler2D u_tex, u_chroma;
uniform vec4 u_mode; // plane alpha, opaque source, premultiply, biplanar
in vec2 v_uv;
out vec4 o_color;
void main() {
  vec4 c = texture(u_tex, v_uv);
  if (u_mode.w > 0.5) {
    vec3 yuv = vec3(c.r - 16.0 / 255.0, texture(u_chroma, v_uv).rg - 128.0 / 255.0);
    c = vec4(clamp(mat3(1.164, 1.164, 1.164, 0.0, -0.392, 2.017, 1.596, -0.813, 0.0) * yuv, 0.0, 1.0), 1.0);
  }
  if (u_mode.y > 0.5) c.a = 1.0;
  if (u_mode.z > 0.5) c.rgb *= c.a;
  o_color = c * u_mode.x;
}`;

// The display's colour matrix on 10-bit components, then its gamma curves, as `compose` in dev/display.rs does it.
const COLOUR = `#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D u_tex, u_chroma; // picture; the curves for 1024 inputs
uniform ivec3 u_pre, u_post, u_coef[3];
in vec2 v_uv;
out vec4 o_color;
void main() {
  ivec3 c = ivec3(texelFetch(u_tex, ivec2(gl_FragCoord.xy), 0).rgb * 255.0 + 0.5);
  c = (c << 2 | c >> 6) + u_pre;
  ivec3 v;
  for (int i = 0; i < 3; i++) v[i] = clamp((u_coef[i].x * c.x + u_coef[i].y * c.y + u_coef[i].z * c.z + 2048 >> 12) + u_post[i], 0, 1023);
  o_color = vec4(texelFetch(u_chroma, ivec2(v.r, 0), 0).r, texelFetch(u_chroma, ivec2(v.g, 0), 0).g, texelFetch(u_chroma, ivec2(v.b, 0), 0).b, 1.0);
}`;

export class Passes {
  constructor(r) {
    this.r = r;
    const gl = r.gl;
    this.vao = gl.createVertexArray();
    this.dst = gl.createFramebuffer(); this.src = gl.createFramebuffer();
    this.copyProgram = this.build(QUAD, COPY); this.layerProgram = this.build(QUAD, LAYER);
    this.nearest = gl.createSampler(); this.level = gl.createSampler(); this.linear = gl.createSampler();
    for (const [s, f, min] of [[this.nearest, 0x2600, 0x2600], [this.level, 0x2600, 0x2700], [this.linear, 0x2601, 0x2601]]) {
      gl.samplerParameteri(s, 0x2801, min); gl.samplerParameteri(s, 0x2800, f);
      gl.samplerParameteri(s, 0x2802, 0x812f); gl.samplerParameteri(s, 0x2803, 0x812f);
    }
    r.cache.useProgram(this.layerProgram.gl);
    gl.uniform1i(this.layerProgram.u_tex, r.cache.scratchUnit); gl.uniform1i(this.layerProgram.u_chroma, r.cache.uploadUnit);
    r.cache.useProgram(this.copyProgram.gl);
    gl.uniform1i(this.copyProgram.u_tex, r.cache.scratchUnit);
    this.snapshot = null; this.snapshotW = this.snapshotH = this.snapshotFormat = 0;
  }
  /** Built on first use: most sessions never set the display's colour controls. */
  get colourProgram() {
    const p = this.colour ??= this.build(QUAD, COLOUR), gl = this.r.gl;
    this.r.cache.useProgram(p.gl);
    if (!p.u_pre) {
      for (const n of ['u_pre', 'u_post', 'u_coef']) p[n] = gl.getUniformLocation(p.gl, n);
      gl.uniform1i(p.u_tex, this.r.cache.scratchUnit); gl.uniform1i(p.u_chroma, this.r.cache.uploadUnit);
      gl.uniform4f(p.u_dst, -1, -1, 1, 1); gl.uniform4f(p.u_src, 0, 0, 1, 1);
    }
    return p;
  }
  build(vs, fs) {
    const gl = this.r.gl, p = this.program(vs, fs);
    if (!p) throw new Error('an internal shader failed to build');
    const out = { gl: p };
    for (const n of ['u_dst', 'u_src', 'u_tex', 'u_chroma', 'u_level', 'u_mode']) out[n] = gl.getUniformLocation(p, n);
    return out;
  }
  /** Compiles and links generated ESSL 3.00 source; null on failure. */
  program(vs, fs) {
    const gl = this.r.gl, p = gl.createProgram(), shaders = [];
    for (const [type, source] of [[0x8b31, vs], [0x8b30, fs]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, source); gl.compileShader(s); gl.attachShader(p, s); shaders.push(s);
    }
    gl.linkProgram(p);
    const ok = gl.getProgramParameter(p, 0x8b82);
    if (!ok) this.r.report(`generated shader failed: ${shaders.map((s) => gl.getShaderInfoLog(s)).join(' ')} ${gl.getProgramInfoLog(p)}`);
    for (const s of shaders) { gl.detachShader(p, s); gl.deleteShader(s); }
    if (ok) return p;
    gl.deleteProgram(p); return null;
  }
  begin(target, w, h) {
    const c = this.r.cache;
    c.bindDraw(target); c.plain(); c.viewport(0, 0, w, h); c.bindVao(this.vao);
    this.r.disturbed();
  }
  /** Copies one level between textures of possibly different formats. */
  copy(from, fromLevel, to, toLevel, w, h) {
    const gl = this.r.gl, c = this.r.cache, p = this.copyProgram;
    this.begin(this.dst, w, h);
    gl.framebufferTexture2D(0x8ca9, 0x8ce0, 0x0de1, to, toLevel);
    c.useProgram(p.gl);
    c.bindTexture(c.scratchUnit, 0x0de1, from);
    // A texture without mipmaps is incomplete, and black, for a filter that uses them.
    c.bindSampler(c.scratchUnit, fromLevel ? this.level : this.nearest);
    gl.uniform4f(p.u_dst, -1, -1, 1, 1); gl.uniform4f(p.u_src, 0, 0, 1, 1); gl.uniform1f(p.u_level, fromLevel);
    gl.drawArrays(5, 0, 4);
    gl.framebufferTexture2D(0x8ca9, 0x8ce0, 0x0de1, null, 0);
  }
  /** Copies `from` to `to` upside down (same format and size). */
  flip(from, to, w, h) {
    const gl = this.r.gl, c = this.r.cache;
    c.bindRead(this.src); c.bindDraw(this.dst); c.enable('scissorTest', 0x0c11, false);
    gl.framebufferTexture2D(0x8ca8, 0x8ce0, 0x0de1, from, 0);
    gl.framebufferTexture2D(0x8ca9, 0x8ce0, 0x0de1, to, 0);
    gl.blitFramebuffer(0, 0, w, h, 0, h, w, 0, 0x4000, 0x2600);
    gl.framebufferTexture2D(0x8ca8, 0x8ce0, 0x0de1, null, 0);
    gl.framebufferTexture2D(0x8ca9, 0x8ce0, 0x0de1, null, 0);
    this.r.disturbed();
  }
  /** Reads RGBA pixels of a texture level synchronously: bytes, or floats if `out` is a Float32Array. */
  read(tex, level, x, y, w, h, out) {
    const gl = this.r.gl;
    this.r.cache.bindRead(this.src);
    gl.framebufferTexture2D(0x8ca8, 0x8ce0, 0x0de1, tex, level);
    gl.pixelStorei(0x0d05, 1);
    gl.readPixels(x, y, w, h, 0x1908, out instanceof Float32Array ? 0x1406 : 0x1401, out);
    gl.framebufferTexture2D(0x8ca8, 0x8ce0, 0x0de1, null, 0);
    this.r.stats.readbacks++; this.r.stats.readbackBytes += out.byteLength;
  }
  /** Copies part of the bound draw framebuffer's colour into a texture on the scratch unit. */
  takeSnapshot(fb, x, y, w, h) {
    const gl = this.r.gl, c = this.r.cache, internal = fb.color.object.image?.fmt.internal ?? fb.color.object.fmt.internal;
    if (fb.width !== this.snapshotW || fb.height !== this.snapshotH || internal !== this.snapshotFormat) {
      if (this.snapshot) c.deleteTexture(this.snapshot);
      this.snapshot = gl.createTexture();
      this.snapshotW = fb.width; this.snapshotH = fb.height; this.snapshotFormat = internal;
      c.bindTexture(c.scratchUnit, 0x0de1, this.snapshot); c.active(c.scratchUnit);
      gl.texStorage2D(0x0de1, 1, internal, fb.width, fb.height);
    }
    const x0 = Math.max(0, x), y0 = Math.max(0, y), x1 = Math.min(fb.width, x + w), y1 = Math.min(fb.height, y + h);
    c.bindRead(fb.gl);
    c.bindTexture(c.scratchUnit, 0x0de1, this.snapshot); c.bindSampler(c.scratchUnit, this.nearest); c.active(c.scratchUnit);
    if (x1 > x0 && y1 > y0) gl.copyTexSubImage2D(0x0de1, 0, x0, y0, x0, y0, x1 - x0, y1 - y0);
    this.r.stats.snapshots++;
    return this.snapshot;
  }
}
