// What glGet* reports: the limits of the guest's GPU as far as this renderer can honour them.
import { MAX_CLIP, MAX_LIGHTS, MAX_PALETTE, MAX_TEXTURES } from './fixed.js';

const COMMON = ['GL_OES_depth24', 'GL_OES_element_index_uint', 'GL_OES_fbo_render_mipmap', 'GL_OES_mapbuffer', 'GL_OES_packed_depth_stencil',
  'GL_OES_rgb8_rgba8', 'GL_OES_vertex_array_object', 'GL_EXT_blend_minmax', 'GL_EXT_debug_label', 'GL_EXT_debug_marker', 'GL_EXT_discard_framebuffer',
  'GL_EXT_map_buffer_range', 'GL_EXT_read_format_bgra', 'GL_EXT_sRGB', 'GL_EXT_texture_filter_anisotropic', 'GL_EXT_texture_storage',
  'GL_APPLE_copy_texture_levels', 'GL_APPLE_framebuffer_multisample', 'GL_APPLE_rgb_422', 'GL_APPLE_sync', 'GL_APPLE_texture_format_BGRA8888',
  'GL_APPLE_texture_max_level', 'GL_IMG_read_format'];
const PVRTC = ['GL_IMG_texture_compression_pvrtc'];
const ES1 = ['GL_OES_blend_equation_separate', 'GL_OES_blend_func_separate', 'GL_OES_blend_subtract', 'GL_OES_compressed_paletted_texture', 'GL_OES_draw_texture',
  'GL_OES_framebuffer_object', 'GL_OES_matrix_palette', 'GL_OES_point_size_array', 'GL_OES_point_sprite', 'GL_OES_read_format', 'GL_OES_stencil8',
  'GL_OES_stencil_wrap', 'GL_OES_texture_mirrored_repeat', 'GL_EXT_texture_lod_bias', 'GL_APPLE_texture_2D_limited_npot'];
const ES2 = ['GL_OES_depth_texture', 'GL_OES_standard_derivatives', 'GL_OES_texture_float', 'GL_OES_texture_half_float', 'GL_OES_texture_half_float_linear',
  'GL_EXT_color_buffer_half_float', 'GL_EXT_draw_instanced', 'GL_EXT_instanced_arrays', 'GL_EXT_occlusion_query_boolean', 'GL_EXT_separate_shader_objects',
  'GL_EXT_shader_framebuffer_fetch', 'GL_EXT_shader_texture_lod', 'GL_EXT_shadow_samplers', 'GL_EXT_texture_rg', 'GL_APPLE_clip_distance'];

/** The names that the driver for this GPU in the user's image contains; frameworks choose work-arounds by them. */
export function getString(r, c, name) {
  switch (name) {
    case 0x1f00: return 'Imagination Technologies';
    case 0x1f01: return 'PowerVR SGX 543';
    case 0x1f02: return c.api === 1 ? 'OpenGL ES-CM 1.1 IMGSGX543-129' : 'OpenGL ES 2.0 IMGSGX543-129';
    case 0x8b8c: return c.api === 1 ? null : 'OpenGL ES GLSL ES 1.00';
    case 0x1f03: {
      const list = [...COMMON, ...(c.api === 1 ? ES1.filter((e) => e !== 'GL_OES_compressed_paletted_texture') : ES2.filter((e) => e !== 'GL_EXT_color_buffer_half_float' || r.extensions.floatTarget))];
      if (r.hooks.canDecodeTextures) list.push(...PVRTC, ...(c.api === 1 ? [] : ['GL_EXT_pvrtc_sRGB']));
      return list.join(' ') + ' ';
    }
    default: return null;
  }
}

// pname to a constant, a list, or a function (r, c) => value or list.
const S = (f) => (r, c) => f(c.state, c), F = (f) => (r, c) => (c.fixed ? f(c.fixed, c) : undefined);
const bits = (f) => (r, c) => {
  const fmt = c.drawFb?.colorImage?.fmt ?? c.drawFb?.color.object?.fmt;
  return fmt ? f(fmt.internal === 0x8d62 ? [5, 6, 5, 0] : fmt.internal === 0x8056 ? [4, 4, 4, 4] : fmt.internal === 0x8057 ? [5, 5, 5, 1] : fmt.float ? [16, 16, 16, 16]
    : fmt.base === 0x1907 ? [8, 8, 8, 0] : fmt.base === 0x1906 ? [0, 0, 0, 8] : [8, 8, 8, 8]) : 0;
};
const depthBits = (which) => (r, c) => {
  const a = c.drawFb?.[which], fmt = a?.object ? (a.renderbuffer ? a.object.fmt : a.object.image?.fmt) : null;
  return !fmt?.[which] ? 0 : which === 'stencil' ? 8 : fmt.internal === 0x81a5 ? 16 : 24;
};
export const limits = new Map([
  [0x0d33, (r) => r.maxTexture], [0x851c, (r) => r.maxTexture], [0x84e8, (r) => r.maxTexture], [0x0d3a, (r) => [r.maxTexture, r.maxTexture]],
  [0x8872, (r) => r.guestUnits], [0x8b4c, (r) => r.guestUnits], [0x8b4d, (r) => r.guestUnits], [0x8869, 16], [0x8dfb, 128], [0x8b4a, 512],
  [0x8dfd, 64], [0x8b49, 256], [0x8dfc, 8], [0x8b4b, 32], [0x8dfa, 1], [0x8df9, 0], [0x8df8, []], [0x87fe, 0], [0x87ff, []], [0x0d50, 4], [0x8d57, (r) => r.maxSamples],
  [0x8cdf, 1], [0x8824, 1], [0x84ff, (r) => (r.extensions.anisotropy ? 16 : 1)], [0x846d, [1, 511]], [0x846e, [1, 1]], [0x0b12, [1, 511]], [0x0b22, [1, 1]],
  [0x86a2, (r) => (r.hooks.canDecodeTextures ? 4 : 0)], [0x86a3, (r) => (r.hooks.canDecodeTextures ? [0x8c00, 0x8c02, 0x8c01, 0x8c03] : [])],
  [0x8b9a, 0x1401], [0x8b9b, 0x80e1], [0x8d6b, 0xffffffff], [0x0d32, MAX_CLIP],
  [0x0d31, MAX_LIGHTS], [0x84e2, MAX_TEXTURES], [0x0d36, 32], [0x0d38, 8], [0x0d39, 8], [0x8842, MAX_PALETTE], [0x86a4, 4], [0x84fd, 2],
  [0x0d52, bits((b) => b[0])], [0x0d53, bits((b) => b[1])], [0x0d54, bits((b) => b[2])], [0x0d55, bits((b) => b[3])],
  [0x0d56, depthBits('depth')], [0x0d57, depthBits('stencil')], [0x80a8, (r, c) => (c.drawFb?.samples > 1 ? 1 : 0)], [0x80a9, (r, c) => (c.drawFb?.samples > 1 ? c.drawFb.samples : 0)],
  // Bindings
  [0x8069, (r, c) => nameOf(c.share.textures, c.unit2d[c.activeUnit])], [0x8514, (r, c) => nameOf(c.share.textures, c.unitCube[c.activeUnit])],
  [0x8894, (r, c) => nameOf(c.share.buffers, c.arrayBuffer)], [0x8895, (r, c) => nameOf(c.share.buffers, c.vao.element)],
  [0x8ca6, (r, c) => c.drawName], [0x8caa, (r, c) => c.readName], [0x8ca7, (r, c) => c.renderbufferName], [0x85b5, (r, c) => c.vaoName],
  [0x8b8d, (r, c) => c.programName], [0x8259, (r, c) => (c.program ? c.programName : 0)], [0x825a, (r, c) => c.pipelineName],
  [0x84e0, (r, c) => 0x84c0 + c.activeUnit], [0x0cf5, (r, c) => c.unpack.align], [0x0d05, (r, c) => c.pack.align],
  // Render state
  [0x0ba2, S((s) => [s.viewX, s.viewY, s.viewW, s.viewH])], [0x0c10, S((s) => [s.scissorX, s.scissorY, s.scissorW, s.scissorH])],
  [0x0c22, S((s) => [s.clearR, s.clearG, s.clearB, s.clearA])], [0x0b73, S((s) => s.clearDepth)], [0x0b91, S((s) => s.clearStencil)],
  [0x0c23, S((s) => [s.maskR, s.maskG, s.maskB, s.maskA])], [0x0b72, S((s) => s.depthMask)], [0x0b74, S((s) => s.depthFunc)], [0x0b70, S((s) => [s.depthNear, s.depthFar])],
  [0x80c9, S((s) => s.blendSrcRgb)], [0x80c8, S((s) => s.blendDstRgb)], [0x80cb, S((s) => s.blendSrcA)], [0x80ca, S((s) => s.blendDstA)],
  [0x0be1, S((s) => s.blendSrcRgb)], [0x0be0, S((s) => s.blendDstRgb)], [0x8009, S((s) => s.blendEqRgb)], [0x883d, S((s) => s.blendEqA)],
  [0x8005, S((s) => [s.blendR, s.blendG, s.blendB, s.blendA])], [0x0b45, S((s) => s.cullFace)], [0x0b46, S((s) => s.frontFace)], [0x0b21, S((s) => s.lineWidth)],
  [0x8038, S((s) => s.offsetFactor)], [0x2a00, S((s) => s.offsetUnits)], [0x80aa, S((s) => s.coverage)], [0x80ab, S((s) => s.coverageInvert)],
  [0x0b92, S((s) => s.stencil[0].func)], [0x0b97, S((s) => s.stencil[0].ref)], [0x0b93, S((s) => s.stencil[0].valueMask)], [0x0b98, S((s) => s.stencil[0].writeMask)],
  [0x0b94, S((s) => s.stencil[0].fail)], [0x0b95, S((s) => s.stencil[0].zfail)], [0x0b96, S((s) => s.stencil[0].zpass)],
  [0x8800, S((s) => s.stencil[1].func)], [0x8ca3, S((s) => s.stencil[1].ref)], [0x8ca4, S((s) => s.stencil[1].valueMask)], [0x8ca5, S((s) => s.stencil[1].writeMask)],
  [0x8801, S((s) => s.stencil[1].fail)], [0x8802, S((s) => s.stencil[1].zfail)], [0x8803, S((s) => s.stencil[1].zpass)],
  // ES 1.1
  [0x0ba0, F((f) => f.mode)], [0x0ba6, F((f) => f.modelview.top)], [0x0ba7, F((f) => f.projection.top)], [0x0ba8, F((f) => f.texture[f.unit].top)],
  [0x0ba3, F((f) => f.modelview.items.length)], [0x0ba4, F((f) => f.projection.items.length)], [0x0ba5, F((f) => f.texture[f.unit].items.length)],
  [0x898d, F((f) => new Int32Array(f.modelview.top.buffer))], [0x898e, F((f) => new Int32Array(f.projection.top.buffer))], [0x898f, F((f) => new Int32Array(f.texture[f.unit].top.buffer))],
  [0x0b00, F((f) => f.color)], [0x0b02, F((f) => f.normal.subarray(0, 3))], [0x0b03, F((f) => f.env[f.unit].coord)], [0x0b11, F((f) => f.pointSize)],
  [0x0b54, F((f) => (f.flat ? 0x1d00 : 0x1d01))], [0x0bc1, F((f) => f.alphaFunc)], [0x0bc2, F((f) => f.alphaRef)], [0x0b52, F((f) => f.twoSide)], [0x0b53, F((f) => f.sceneAmbient)],
  [0x0b62, F((f) => f.fogParams[0])], [0x0b63, F((f) => f.fogParams[1])], [0x0b64, F((f) => f.fogParams[2])], [0x0b65, F((f) => f.fogMode)], [0x0b66, F((f) => f.fogColor)],
  [0x8126, F((f) => f.pointMin)], [0x8127, F((f) => f.pointMax)], [0x8128, F((f) => f.pointFade)], [0x8129, F((f) => f.pointAttenuation.subarray(0, 3))],
  [0x84e1, F((f) => 0x84c0 + f.clientUnit)], [0x0bf0, F((f) => f.logicOp)], [0x8843, F((f) => f.palette)],
]);
/** Enums and exact integers; glGetFixedv scales everything else by 65536. */
export function nameOf(map, object) {
  if (object) for (const [name, o] of map) if (o === object) return name;
  return 0;
}
