// The ES 1.1 fixed-function pipeline: matrices, lighting, fog and texture environments as generated shaders.

export const MAX_TEXTURES = 8, MAX_LIGHTS = 8, MAX_CLIP = 6, MAX_PALETTE = 11;
// Vertex attribute slots used by generated shaders and by the ES 1.1 client arrays.
export const SLOT_POSITION = 0, SLOT_NORMAL = 1, SLOT_COLOR = 2, SLOT_POINT = 3, SLOT_TEXTURE = 4, SLOT_MATRIX = 12, SLOT_WEIGHT = 13;

const identity = () => new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const product = new Float32Array(16);
export function multiply(out, a, b) {
  for (let c = 0; c < 16; c += 4) {
    const x = b[c], y = b[c + 1], z = b[c + 2], w = b[c + 3];
    for (let i = 0; i < 4; i++) product[c + i] = a[i] * x + a[i + 4] * y + a[i + 8] * z + a[i + 12] * w;
  }
  out.set(product);
}
/** Inverse transpose of the upper 3x3, for normals. */
function normalMatrix(m, out) {
  const [a, b, c, , d, e, f, , g, h, i] = m;
  const A = e * i - f * h, B = f * g - d * i, C = d * h - e * g;
  let det = a * A + b * B + c * C;
  det = det ? 1 / det : 0;
  out[0] = A * det; out[1] = B * det; out[2] = C * det;
  out[3] = (c * h - b * i) * det; out[4] = (a * i - c * g) * det; out[5] = (b * g - a * h) * det;
  out[6] = (b * f - c * e) * det; out[7] = (c * d - a * f) * det; out[8] = (a * e - b * d) * det;
}
function inverse(m) {
  const o = new Float64Array(16), a = Float64Array.from(m);
  for (let i = 0; i < 4; i++) o[i * 5] = 1;
  for (let c = 0; c < 4; c++) {
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(a[c * 4 + r]) > Math.abs(a[c * 4 + p])) p = r;
    const v = a[c * 4 + p];
    if (!v) return identity();
    for (let k = 0; k < 4; k++) {
      let t = a[k * 4 + c]; a[k * 4 + c] = a[k * 4 + p] / v; a[k * 4 + p] = p === c ? a[k * 4 + p] : t;
      t = o[k * 4 + c]; o[k * 4 + c] = o[k * 4 + p] / v; o[k * 4 + p] = p === c ? o[k * 4 + p] : t;
    }
    for (let r = 0; r < 4; r++) {
      if (r === c) continue;
      const f = a[c * 4 + r];
      if (f) for (let k = 0; k < 4; k++) { a[k * 4 + r] -= f * a[k * 4 + c]; o[k * 4 + r] -= f * o[k * 4 + c]; }
    }
  }
  return o;
}

class MatrixStack {
  constructor(depth) { this.items = [identity()]; this.depth = depth; this.serial = 1; }
  get top() { return this.items[this.items.length - 1]; }
}

const vec4 = (x, y, z, w) => new Float32Array([x, y, z, w]);
class Light {
  constructor(first) {
    this.on = false;
    this.ambient = vec4(0, 0, 0, 1);
    this.diffuse = first ? vec4(1, 1, 1, 1) : vec4(0, 0, 0, 1);
    this.specular = first ? vec4(1, 1, 1, 1) : vec4(0, 0, 0, 1);
    this.position = vec4(0, 0, 1, 0);
    this.spot = vec4(0, 0, -1, 0); // direction, exponent
    this.attenuation = vec4(1, 0, 0, 180); // constant, linear, quadratic, cutoff in degrees
  }
}
class TexEnv {
  constructor() {
    this.on2d = false; this.onCube = false;
    this.mode = 0x2100; this.color = vec4(0, 0, 0, 0);
    this.combineRgb = 0x2100; this.combineA = 0x2100;
    this.src = [0x1702, 0x8578, 0x8576, 0x1702, 0x8578, 0x8576]; // RGB sources then alpha sources
    this.operand = [0x0300, 0x0300, 0x0302, 0x0302, 0x0302, 0x0302];
    this.scaleRgb = 1; this.scaleA = 1; this.coordReplace = false; this.lodBias = 0;
    this.coord = vec4(0, 0, 0, 1);
  }
}

const COMPARE = { 0x0200: 'false', 0x0201: 'a<u_ref', 0x0202: 'a==u_ref', 0x0203: 'a<=u_ref', 0x0204: 'a>u_ref', 0x0205: 'a!=u_ref', 0x0206: 'a>=u_ref', 0x0207: 'true' };

export class FixedFunction {
  constructor() {
    this.mode = 0x1700; this.unit = 0; this.clientUnit = 0; this.palette = 0;
    this.modelview = new MatrixStack(32); this.projection = new MatrixStack(8);
    this.texture = Array.from({ length: MAX_TEXTURES }, () => new MatrixStack(8));
    this.paletteMatrices = Array.from({ length: MAX_PALETTE }, identity);
    this.matrixPalette = false; this.paletteSerial = 1;
    this.color = vec4(1, 1, 1, 1); this.normal = vec4(0, 0, 1, 0);
    this.lighting = false; this.colorMaterial = false; this.normalize = false; this.rescale = false;
    this.lights = Array.from({ length: MAX_LIGHTS }, (_, i) => new Light(i === 0));
    this.sceneAmbient = vec4(0.2, 0.2, 0.2, 1); this.twoSide = false;
    this.ambient = vec4(0.2, 0.2, 0.2, 1); this.diffuse = vec4(0.8, 0.8, 0.8, 1);
    this.specular = vec4(0, 0, 0, 1); this.emission = vec4(0, 0, 0, 1); this.shininess = 0;
    this.flat = false;
    this.fog = false; this.fogMode = 0x0800; this.fogColor = vec4(0, 0, 0, 0); this.fogParams = vec4(1, 0, 1, 0); // density, start, end
    this.alphaTest = false; this.alphaFunc = 0x0207; this.alphaRef = 0;
    this.clip = Array.from({ length: MAX_CLIP }, () => ({ on: false, plane: vec4(0, 0, 0, 0) }));
    this.env = Array.from({ length: MAX_TEXTURES }, () => new TexEnv());
    this.pointSize = 1; this.pointMin = 0; this.pointMax = 1024; this.pointAttenuation = vec4(1, 0, 0, 0);
    this.pointFade = 1; this.pointSprite = false; this.pointSmooth = false; this.lineSmooth = false;
    this.logicOp = 0x1503; this.logicOpOn = false; this.multisample = true;
    this.serial = 1; // bumped by any change that is not a matrix, a colour or a texture binding
  }
  stack() {
    if (this.mode === 0x1700) return this.modelview;
    if (this.mode === 0x1701) return this.projection;
    return this.mode === 0x1702 ? this.texture[this.unit] : null;
  }
  get matrix() { return this.mode === 0x8840 ? this.paletteMatrices[this.palette] : this.stack().top; }
  changed() { if (this.mode === 0x8840) this.paletteSerial++; else this.stack().serial++; }
  load(m) { this.matrix.set(m); this.changed(); }
  mult(m) { const t = this.matrix; multiply(t, t, m); this.changed(); }
  push() {
    const s = this.stack();
    if (!s || s.items.length >= s.depth) return 0x0503;
    s.items.push(s.top.slice()); return 0;
  }
  pop() {
    const s = this.stack();
    if (!s || s.items.length === 1) return 0x0504;
    s.items.pop(); s.serial++; return 0;
  }
  rotate(degrees, x, y, z) {
    const n = Math.hypot(x, y, z);
    if (!n) return;
    x /= n; y /= n; z /= n;
    const a = degrees * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), d = 1 - c;
    this.mult([x * x * d + c, y * x * d + z * s, x * z * d - y * s, 0, x * y * d - z * s, y * y * d + c, y * z * d + x * s, 0,
      x * z * d + y * s, y * z * d - x * s, z * z * d + c, 0, 0, 0, 0, 1]);
  }
  translate(x, y, z) { this.mult([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]); }
  scale(x, y, z) { this.mult([x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0, 0, 0, 0, 1]); }
  ortho(l, r, b, t, n, f) {
    if (l === r || b === t || n === f) return 0x0501;
    this.mult([2 / (r - l), 0, 0, 0, 0, 2 / (t - b), 0, 0, 0, 0, -2 / (f - n), 0, -(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n), 1]);
    return 0;
  }
  frustum(l, r, b, t, n, f) {
    if (l === r || b === t || n === f || n <= 0 || f <= 0) return 0x0501;
    this.mult([2 * n / (r - l), 0, 0, 0, 0, 2 * n / (t - b), 0, 0, (r + l) / (r - l), (t + b) / (t - b), -(f + n) / (f - n), -1, 0, 0, -2 * f * n / (f - n), 0]);
    return 0;
  }
  setLightPosition(light, v) {
    const m = this.modelview.top;
    for (let i = 0; i < 4; i++) light.position[i] = m[i] * v[0] + m[i + 4] * v[1] + m[i + 8] * v[2] + m[i + 12] * v[3];
  }
  setSpotDirection(light, v) {
    const m = this.modelview.top;
    for (let i = 0; i < 3; i++) light.spot[i] = m[i] * v[0] + m[i + 4] * v[1] + m[i + 8] * v[2];
  }
  setClipPlane(clip, p) {
    const inv = inverse(this.modelview.top); // eye plane = plane * inverse(modelview)
    for (let i = 0; i < 4; i++) clip.plane[i] = p[0] * inv[i * 4] + p[1] * inv[i * 4 + 1] + p[2] * inv[i * 4 + 2] + p[3] * inv[i * 4 + 3];
  }
}

const letter = (base) => base === 0x1906 ? 'A' : base === 0x1909 ? 'L' : base === 0x190a ? 'I' : base === 0x1907 || base === 0x1902 || base === 0x1903 ? 'R' : 'F';
const affine = (m) => m[3] === 0 && m[7] === 0 && m[11] === 0 && m[15] === 1;

/** Generated programs, shared by all ES 1.1 contexts. */
export class FixedPrograms {
  constructor() { this.programs = new Map(); }
  /**
   * Chooses or builds the program for the context's state and updates its uniforms.
   * Returns { gl, slots, samplers }, or null if generation failed.
   */
  prepare(r, c, mode) {
    const ff = c.fixed, va = c.vao, units = [];
    let key = '';
    for (let i = 0; i < MAX_TEXTURES; i++) {
      const env = ff.env[i];
      if (!env.on2d && !env.onCube) continue;
      const cube = env.onCube, tex = cube ? c.unitCube[i] : c.unit2d[i];
      if (!tex?.complete) continue;
      const base = letter(tex.image.fmt.base);
      const array = va.attribs[SLOT_TEXTURE + i];
      const sprite = mode === 0 && ff.pointSprite && env.coordReplace;
      const flat2 = !cube && affine(ff.texture[i].top) && (array.enabled ? array.size < 4 : env.coord[3] === 1);
      units.push({ i, env, cube, base, sprite, flat2 });
      key += `${i}${cube ? 'c' : ''}${base}${sprite ? 's' : ''}${flat2 ? '2' : ''}${env.lodBias ? 'b' : ''}${env.mode.toString(36)}`;
      if (env.mode === 0x8570) key += `(${env.combineRgb},${env.combineA},${env.src},${env.operand},${env.scaleRgb},${env.scaleA})`;
      key += ';';
    }
    const lights = [], kinds = [];
    if (ff.lighting) {
      for (let i = 0; i < MAX_LIGHTS; i++) {
        const l = ff.lights[i];
        if (l.on) { lights.push(i); kinds[i] = { positional: l.position[3] !== 0, spot: l.attenuation[3] !== 180 }; key += `L${i}${l.position[3] !== 0 ? 'p' : 'd'}${l.attenuation[3] !== 180 ? 's' : ''}`; }
      }
      key += `|${ff.colorMaterial ? 'm' : ''}${ff.twoSide ? 't' : ''}${ff.normalize ? 'n' : ff.rescale ? 'r' : ''}|`;
    }
    const clips = [];
    for (let i = 0; i < MAX_CLIP; i++) if (ff.clip[i].on) { clips.push(i); key += `C${i}`; }
    const skin = ff.matrixPalette && va.attribs[SLOT_MATRIX].enabled ? va.attribs[SLOT_MATRIX].size : 0;
    const opt = {
      units, lights, kinds, clips, skin, flat: ff.flat, points: mode === 0, twoSide: ff.twoSide && ff.lighting,
      normalize: ff.normalize, rescale: ff.rescale, material: ff.colorMaterial, lit: ff.lighting,
      fog: ff.fog ? ff.fogMode : 0, alpha: ff.alphaTest && ff.alphaFunc !== 0x0207 ? ff.alphaFunc : 0,
      smooth: mode === 0 && ff.pointSmooth && !ff.pointSprite,
    };
    key += `${opt.flat ? 'F' : ''}${opt.points ? 'P' : ''}${opt.fog}a${opt.alpha}k${skin}${opt.smooth ? 'o' : ''}${opt.lit ? 'l' : ''}`;
    let p = this.programs.get(key);
    if (p === undefined) {
      if (this.programs.size >= 512) { for (const old of this.programs.values()) if (old) r.cache.deleteProgram(old.gl); this.programs.clear(); }
      p = build(r, opt); this.programs.set(key, p);
    }
    if (!p) return null;
    r.cache.useProgram(p.gl);
    this.update(r, c, p, opt);
    return p;
  }
  update(r, c, p, opt) {
    const gl = r.gl, ff = c.fixed, u = p.uniforms, id = p.context !== c;
    p.context = c;
    const mv = ff.modelview, pr = ff.projection;
    if (id || p.mv !== mv.serial || p.mvTop !== mv.top || p.pr !== pr.serial || p.prTop !== pr.top) {
      p.mv = mv.serial; p.pr = pr.serial; p.mvTop = mv.top; p.prTop = pr.top;
      if (opt.skin) gl.uniformMatrix4fv(u.u_proj, false, pr.top);
      else { multiply(work, pr.top, mv.top); gl.uniformMatrix4fv(u.u_mvp, false, work); }
      if (u.u_mv) gl.uniformMatrix4fv(u.u_mv, false, mv.top);
      if (u.u_nm) {
        normalMatrix(mv.top, normal); gl.uniformMatrix3fv(u.u_nm, false, normal);
        if (u.u_rescale) gl.uniform1f(u.u_rescale, 1 / Math.max(1e-12, Math.hypot(normal[2], normal[5], normal[8])));
      }
    }
    if (opt.skin && (id || p.palette !== ff.paletteSerial)) {
      p.palette = ff.paletteSerial;
      const all = new Float32Array(16 * MAX_PALETTE);
      ff.paletteMatrices.forEach((m, i) => all.set(m, i * 16));
      gl.uniformMatrix4fv(u.u_palette, false, all);
    }
    for (const t of opt.units) {
      const s = ff.texture[t.i], k = t.i;
      if (u['u_tm' + k] && (id || p.tm[k] !== s.serial || p.tmTop[k] !== s.top)) {
        p.tm[k] = s.serial; p.tmTop[k] = s.top; gl.uniformMatrix4fv(u['u_tm' + k], false, s.top);
      }
    }
    if (!id && p.serial === ff.serial) return;
    p.serial = ff.serial;
    for (const t of opt.units) {
      if (u['u_env' + t.i]) gl.uniform4fv(u['u_env' + t.i], t.env.color);
      if (u['u_bias' + t.i]) gl.uniform1f(u['u_bias' + t.i], t.env.lodBias);
    }
    if (opt.lit) {
      gl.uniform4fv(u.u_scene, ff.sceneAmbient);
      gl.uniform4fv(u.u_emission, ff.emission);
      if (u.u_matAmbient) gl.uniform4fv(u.u_matAmbient, ff.ambient);
      if (u.u_matDiffuse) gl.uniform4fv(u.u_matDiffuse, ff.diffuse);
      if (u.u_matSpecular) gl.uniform4fv(u.u_matSpecular, ff.specular);
      if (u.u_shininess) gl.uniform1f(u.u_shininess, ff.shininess);
      for (const i of opt.lights) {
        const l = ff.lights[i];
        gl.uniform4fv(u['u_la' + i], l.ambient); gl.uniform4fv(u['u_ld' + i], l.diffuse); gl.uniform4fv(u['u_ls' + i], l.specular);
        gl.uniform4fv(u['u_lp' + i], l.position);
        if (u['u_lk' + i]) gl.uniform4f(u['u_lk' + i], l.attenuation[0], l.attenuation[1], l.attenuation[2], Math.cos(l.attenuation[3] * Math.PI / 180));
        if (u['u_lr' + i]) gl.uniform4fv(u['u_lr' + i], l.spot);
      }
    }
    if (u.u_fogColor) { gl.uniform4fv(u.u_fogColor, ff.fogColor); gl.uniform4fv(u.u_fog, ff.fogParams); }
    if (u.u_ref) gl.uniform1f(u.u_ref, ff.alphaRef);
    for (const i of opt.clips) gl.uniform4fv(u['u_clip' + i], ff.clip[i].plane);
    if (opt.points) {
      gl.uniform4f(u.u_point, ff.pointMin, ff.pointMax, ff.pointFade, 0);
      gl.uniform4fv(u.u_pointAtt, ff.pointAttenuation);
    }
  }
}
const work = new Float32Array(16), normal = new Float32Array(9);

function build(r, o) {
  const v = ['#version 300 es', 'precision highp float;', 'layout(location=0) in vec4 a_position;', 'layout(location=2) in vec4 a_color;'];
  const f = ['#version 300 es', 'precision highp float;', 'out vec4 o_color;'];
  const body = [], main = [];
  const color = o.flat ? 'flat ' : '';
  const eye = o.lit || o.fog || o.clips.length || o.points || o.skin;
  if (o.skin) {
    v.push(`uniform mat4 u_proj, u_palette[${MAX_PALETTE}];`, 'layout(location=12) in vec4 a_matrix;', 'layout(location=13) in vec4 a_weight;');
    body.push('vec4 eye=vec4(0);', 'mat4 blend=mat4(0);');
    for (let i = 0; i < o.skin; i++) body.push(`blend+=a_weight[${i}]*u_palette[clamp(int(a_matrix[${i}]),0,${MAX_PALETTE - 1})];`);
    body.push('eye=blend*a_position;', 'gl_Position=u_proj*eye;');
  } else {
    v.push('uniform mat4 u_mvp;');
    body.push('gl_Position=u_mvp*a_position;');
    if (eye) { v.push('uniform mat4 u_mv;'); body.push('vec4 eye=u_mv*a_position;'); }
  }
  v.push(`${color}out vec4 v_color;`); f.push(`${color}in vec4 v_color;`);
  if (o.twoSide) { v.push(`${color}out vec4 v_back;`); f.push(`${color}in vec4 v_back;`); }
  if (o.lit) {
    v.push('layout(location=1) in vec3 a_normal;', 'uniform vec4 u_scene, u_emission, u_matSpecular;', 'uniform float u_shininess;');
    if (!o.material) v.push('uniform vec4 u_matAmbient, u_matDiffuse;');
    if (o.skin) body.push('vec3 n=mat3(blend)*a_normal;');
    else { v.push('uniform mat3 u_nm;'); body.push('vec3 n=u_nm*a_normal;'); }
    if (o.normalize) body.push('n=normalize(n);');
    else if (o.rescale && !o.skin) { v.push('uniform float u_rescale;'); body.push('n*=u_rescale;'); }
    const ambient = o.material ? 'a_color' : 'u_matAmbient', diffuse = o.material ? 'a_color' : 'u_matDiffuse';
    v.push('vec3 shade(vec3 n, vec3 e, vec4 ma, vec4 md) {', 'vec3 c=u_emission.rgb+ma.rgb*u_scene.rgb; vec3 l, h; float k, d, q;');
    const decl = [];
    for (const i of o.lights) {
      const l = o.kinds[i];
      decl.push(`uniform vec4 u_la${i}, u_ld${i}, u_ls${i}, u_lp${i}, u_lk${i}, u_lr${i};`);
      if (l.positional) v.push(`l=u_lp${i}.xyz/u_lp${i}.w-e; d=length(l); l/=max(d,1e-12); k=1.0/(u_lk${i}.x+u_lk${i}.y*d+u_lk${i}.z*d*d);`);
      else v.push(`l=normalize(u_lp${i}.xyz); k=1.0;`);
      if (l.spot) v.push(`q=dot(-l,normalize(u_lr${i}.xyz)); k*=q<u_lk${i}.w?0.0:u_lr${i}.w==0.0?1.0:pow(max(q,0.0),u_lr${i}.w);`);
      v.push(`d=max(dot(n,l),0.0); c+=k*(ma.rgb*u_la${i}.rgb+md.rgb*u_ld${i}.rgb*d);`,
        `if(d>0.0){h=normalize(l+vec3(0,0,1)); q=max(dot(n,h),0.0); c+=k*u_matSpecular.rgb*u_ls${i}.rgb*(u_shininess==0.0?1.0:pow(q,u_shininess));}`);
    }
    v.push('return clamp(c,0.0,1.0);}');
    v.splice(v.findIndex((s) => s.startsWith('vec3 shade')), 0, ...decl);
    body.push(`v_color=vec4(shade(n,eye.xyz/eye.w,${ambient},${diffuse}),clamp(${diffuse}.a,0.0,1.0));`);
    if (o.twoSide) body.push(`v_back=vec4(shade(-n,eye.xyz/eye.w,${ambient},${diffuse}),clamp(${diffuse}.a,0.0,1.0));`);
  } else body.push('v_color=clamp(a_color,0.0,1.0);');
  main.push(o.twoSide ? 'vec4 c=gl_FrontFacing?v_color:v_back;' : 'vec4 c=v_color;');
  if (o.points) {
    v.push('layout(location=3) in float a_size;', 'uniform vec4 u_point, u_pointAtt;');
    body.push('float dist=length(eye.xyz/eye.w);',
      'float ps=a_size*inversesqrt(max(u_pointAtt.x+u_pointAtt.y*dist+u_pointAtt.z*dist*dist,1e-12));',
      'gl_PointSize=max(clamp(ps,u_point.x,u_point.y),1.0);');
    if (o.smooth) main.push('c.a*=clamp((0.5-length(gl_PointCoord-0.5))/max(fwidth(gl_PointCoord.x),1e-6)+0.5,0.0,1.0);');
  }
  for (const i of o.clips) {
    v.push(`uniform vec4 u_clip${i};`, `out float v_clip${i};`); body.push(`v_clip${i}=dot(u_clip${i},eye);`);
    f.push(`in float v_clip${i};`); main.unshift(`if(v_clip${i}<0.0) discard;`);
  }
  if (o.units.length) main.push('vec4 primary=c;');
  for (const t of o.units) {
    const i = t.i, type = t.cube ? 'samplerCube' : 'sampler2D';
    f.push(`uniform highp ${type} u_t${i};`);
    const bias = t.env.lodBias ? `,u_bias${i}` : '';
    if (bias) f.push(`uniform float u_bias${i};`);
    let coord;
    if (t.sprite) coord = 'gl_PointCoord';
    else {
      const size = t.flat2 ? 'vec2' : t.cube ? 'vec3' : 'vec4', swz = t.flat2 ? '.xy' : t.cube ? '.xyz' : '';
      v.push(`layout(location=${SLOT_TEXTURE + i}) in vec4 a_t${i};`, `uniform mat4 u_tm${i};`, `out ${size} v_t${i};`);
      body.push(`v_t${i}=(u_tm${i}*a_t${i})${swz};`); f.push(`in ${size} v_t${i};`); coord = `v_t${i}`;
    }
    const fetch = !t.sprite && !t.flat2 && !t.cube ? 'textureProj' : 'texture';
    main.push(`vec4 t${i}=${fetch}(u_t${i},${coord}${bias});`);
  }
  for (const t of o.units) combine(t, f, main);
  if (o.alpha) { f.push('uniform float u_ref;'); main.push(`{float a=c.a; if(!(${COMPARE[o.alpha] ?? 'true'})) discard;}`); }
  if (o.fog) {
    v.push('out float v_fog;'); body.push('v_fog=abs(eye.z/eye.w);');
    f.push('in float v_fog;', 'uniform vec4 u_fogColor, u_fog;');
    const amount = o.fog === 0x2601 ? '(u_fog.z-v_fog)/(u_fog.z-u_fog.y)' : o.fog === 0x0801 ? 'exp(-u_fog.x*u_fog.x*v_fog*v_fog)' : 'exp(-u_fog.x*v_fog)';
    main.push(`c.rgb=mix(u_fogColor.rgb,c.rgb,clamp(${amount},0.0,1.0));`);
  }
  const vs = `${v.join('\n')}\nvoid main(){\n${body.join('\n')}\n}`, fs = `${f.join('\n')}\nvoid main(){\n${main.join('\n')}\no_color=c;\n}`;
  const gl = r.gl, program = r.passes.program(vs, fs);
  if (!program) return null;
  const uniforms = {};
  for (let i = 0, n = gl.getProgramParameter(program, 0x8b86); i < n; i++) {
    const name = gl.getActiveUniform(program, i).name.replace('[0]', '');
    uniforms[name] = gl.getUniformLocation(program, name);
  }
  const slots = [];
  for (let i = 0, n = gl.getProgramParameter(program, 0x8b89); i < n; i++) slots.push(gl.getAttribLocation(program, gl.getActiveAttrib(program, i).name));
  const samplers = o.units.filter((t) => uniforms['u_t' + t.i]).map((t) => ({ target: t.cube ? 0x8513 : 0x0de1, units: Int32Array.of(t.i) }));
  r.cache.useProgram(program);
  for (const s of samplers) gl.uniform1i(uniforms['u_t' + s.units[0]], s.units[0]);
  return { gl: program, uniforms, slots: slots.filter((s) => s >= 0), samplers, fetchLoc: null, tm: [], tmTop: [], context: null, serial: 0, mv: 0, pr: 0, mvTop: null, prTop: null, palette: 0 };
}

/** Appends one texture unit's environment: `c` is the previous colour, `t<i>` the texel. */
function combine(t, f, main) {
  const { env, i, base } = t, tex = `t${i}`, constant = `u_env${i}`;
  const needsConstant = env.mode === 0x0be2 || (env.mode === 0x8570 && env.src.includes(0x8576));
  if (needsConstant) f.push(`uniform vec4 ${constant};`);
  const rgb = base !== 'A', alpha = base === 'A' || base === 'I' || base === 'F';
  if (env.mode === 0x8570) {
    const source = (s) => s === 0x1702 ? tex : s === 0x8576 ? constant : s === 0x8577 ? 'primary' : s >= 0x84c0 && s < 0x84c0 + MAX_TEXTURES ? (s - 0x84c0 === i ? tex : 'vec4(0)') : 'c';
    const arg = (n, width) => {
      const s = source(env.src[n]), op = env.operand[n], v = op === 0x0302 || op === 0x0303 ? `${s}.a` : `${s}.rgb`;
      const e = op === 0x0301 || op === 0x0303 ? `(1.0-${v})` : v;
      return width === 3 && v.endsWith('.a') ? `vec3(${e})` : e;
    };
    const evaluate = (fn, o, w) => {
      const a = arg(o, w), b = arg(o + 1, w), x = arg(o + 2, w);
      switch (fn) {
        case 0x1e01: return a;
        case 0x0104: return `${a}+${b}`;
        case 0x8574: return `${a}+${b}-0.5`;
        case 0x8575: return `${a}*${x}+${b}*(1.0-${x})`;
        case 0x84e7: return `${a}-${b}`;
        case 0x86ae: case 0x86af: return w === 3 ? `vec3(4.0*dot(${a}-0.5,${b}-0.5))` : `${a}*${b}`;
        default: return `${a}*${b}`;
      }
    };
    const dotAll = env.combineRgb === 0x86af;
    main.push(`{vec3 q=clamp((${evaluate(env.combineRgb, 0, 3)})*${env.scaleRgb.toFixed(1)},0.0,1.0);`,
      `float s=${dotAll ? 'q.r' : `clamp((${evaluate(env.combineA, 3, 1)})*${env.scaleA.toFixed(1)},0.0,1.0)`}; c=vec4(q,s);}`);
    return;
  }
  switch (env.mode) {
    case 0x1e01: // REPLACE
      if (rgb) main.push(`c.rgb=${tex}.rgb;`);
      if (alpha) main.push(`c.a=${tex}.a;`);
      break;
    case 0x2101: // DECAL
      if (base === 'F') main.push(`c.rgb=mix(c.rgb,${tex}.rgb,${tex}.a);`); else if (rgb) main.push(`c.rgb=${tex}.rgb;`);
      break;
    case 0x0be2: // BLEND
      if (rgb) main.push(`c.rgb=mix(c.rgb,${constant}.rgb,${tex}.rgb);`);
      if (alpha) main.push(`c.a*=${tex}.a;`);
      break;
    case 0x0104: // ADD
      if (rgb) main.push(`c.rgb=min(c.rgb+${tex}.rgb,1.0);`);
      if (alpha) main.push(`c.a*=${tex}.a;`);
      break;
    default: // MODULATE
      if (rgb) main.push(`c.rgb*=${tex}.rgb;`);
      if (alpha) main.push(`c.a*=${tex}.a;`);
  }
}
