// Contexts, sharegroups, object names, bindings and buffer objects.
#include "n42.h"

// ---- objects with guest-side state; callers hold g->lock ----
struct obj *obj_find(struct group *g, enum kind k, uint32_t name) {
    struct obj *o = g->objs[(name + k * 17) % OBJ_BUCKETS];
    while (o && (o->name != name || o->kind != k)) o = o->next;
    return o;
}
struct obj *obj_make(struct group *g, enum kind k, uint32_t name) {
    struct obj *o = obj_find(g, k, name);
    if (o || !(o = calloc(1, sizeof *o))) return o;
    struct obj **b = &g->objs[(name + k * 17) % OBJ_BUCKETS];
    o->name = name;
    o->kind = (uint8_t)k;
    o->next = *b;
    *b = o;
    if (k == K_BUF) g->nbuf++;
    return o;
}
static struct obj *obj_unlink(struct group *g, enum kind k, uint32_t name) {
    struct obj **p = &g->objs[(name + k * 17) % OBJ_BUCKETS];
    while (*p && ((*p)->name != name || (*p)->kind != k)) p = &(*p)->next;
    struct obj *o = *p;
    if (!o) return 0;
    *p = o->next;
    if (o->surf) g->nsurf--;
    if (k == K_BUF) g->nbuf--;
    if (o->mapped) g->nmapped--;
    return o;
}
// Releasing storage talks to the host and to QuartzCore, so it happens without the lock.
void obj_free(struct group *g, enum kind k, uint32_t name) {
    os_unfair_lock_lock(&g->lock);
    struct obj *o = obj_unlink(g, k, name);
    os_unfair_lock_unlock(&g->lock);
    if (!o) return;
    surf_put(o->surf);
    window_free(o->win);
    free(o->copy);
    free(o);
}

// ---- names ----
static uint32_t *next_name(struct ctx *c, enum kind k) {
    return k < K_GROUP_KINDS ? &c->g->next[k] : &c->next[k - K_GROUP_KINDS];
}
uint32_t name_new(struct ctx *c, enum kind k) { return __sync_add_and_fetch(next_name(c, k), 1); }

// ES 1 and 2 may bind names that were never generated; glGen* must not return them later.
void name_seen(struct ctx *c, enum kind k, uint32_t name) {
    uint32_t *n = next_name(c, k), old = *n;
    while (name > old && name < 0x80000000u && !__sync_bool_compare_and_swap(n, old, name)) old = *n;
}

static R gen(struct ctx *x, enum kind k, uint32_t op, uint32_t n, uint32_t *names) {
    uint32_t len = count(x, n, 4);
    if (len == BAD_LEN || !names || !n) return 0;
    for (uint32_t i = 0; i < n; i++) names[i] = name_new(x, k);
    uint32_t *w = rec_data(x, op, 3, len);
    w[0] = n;
    put(x, w + 1, names, len);
    fin(x);
    return 0;
}
#define GEN(fn, kind) R i_##fn(struct ctx *x, uint32_t n, void *names) { return gen(x, kind, OP_##fn, n, names); }
GEN(glGenBuffers, K_BUF)
GEN(glGenFencesAPPLE, K_FENCE)
GEN(glGenFramebuffers, K_FBO)
GEN(glGenProgramPipelinesEXT, K_PIPE)
GEN(glGenQueries, K_QUERY)
GEN(glGenRenderbuffers, K_RB)
GEN(glGenSamplers, K_SAMPLER)
GEN(glGenTextures, K_TEX)
GEN(glGenTransformFeedbacks, K_TF)
GEN(glGenVertexArrays, K_VAO)

static int del(struct ctx *x, uint32_t op, uint32_t n, const void *names) {
    uint32_t len = count(x, n, 4);
    if (len == BAD_LEN || !names || !n) return 0;
    uint32_t *w = rec_data(x, op, 3, len);
    w[0] = n;
    put(x, w + 1, names, len);
    fin(x);
    return 1;
}
#define DEL(fn) R i_##fn(struct ctx *x, uint32_t n, const void *names) { del(x, OP_##fn, n, names); return 0; }
DEL(glDeleteFencesAPPLE)
DEL(glDeleteQueries)
DEL(glDeleteSamplers)

R i_glDeleteTransformFeedbacks(struct ctx *x, uint32_t n, const void *names) {
    if (del(x, OP_glDeleteTransformFeedbacks, n, names))
        for (uint32_t i = 0; i < n; i++)
            if (((const uint32_t *)names)[i] == x->tf) x->tf = 0;
    return 0;
}
R i_glDeleteProgramPipelinesEXT(struct ctx *x, uint32_t n, const void *names) {
    if (del(x, OP_glDeleteProgramPipelinesEXT, n, names))
        for (uint32_t i = 0; i < n; i++)
            if (((const uint32_t *)names)[i] == x->pipeline) x->pipeline = 0;
    return 0;
}

R i_glDeleteTextures(struct ctx *x, uint32_t n, const void *names) {
    const uint32_t *t = names;
    if (!del(x, OP_glDeleteTextures, n, names)) return 0;
    for (uint32_t i = 0; i < n; i++) {
        if (!t[i]) continue;
        for (uint32_t u = 0; u < UNITS; u++)
            if (x->tex2d[u] == t[i]) x->tex2d[u] = 0, x->surf_units &= ~(1u << u);
        if (x->draw_fbo->att_kind == K_TEX && x->draw_fbo->att_name == t[i]) x->draw_fbo->att_name = 0;
        if (x->read_fbo->att_kind == K_TEX && x->read_fbo->att_name == t[i]) x->read_fbo->att_name = 0;
        target_drop(x);
        if (!x->g->nsurf) continue;
        submit(x);
        obj_free(x->g, K_TEX, t[i]);
    }
    return 0;
}

R i_glDeleteRenderbuffers(struct ctx *x, uint32_t n, const void *names) {
    const uint32_t *r = names;
    if (!del(x, OP_glDeleteRenderbuffers, n, names)) return 0;
    for (uint32_t i = 0; i < n; i++) {
        if (!r[i]) continue;
        if (x->rb == r[i]) x->rb = 0;
        if (x->draw_fbo->att_kind == K_RB && x->draw_fbo->att_name == r[i]) x->draw_fbo->att_name = 0;
        if (x->read_fbo->att_kind == K_RB && x->read_fbo->att_name == r[i]) x->read_fbo->att_name = 0;
        target_drop(x);
        if (!x->g->nsurf) continue;
        submit(x);
        obj_free(x->g, K_RB, r[i]);
    }
    return 0;
}

R i_glDeleteBuffers(struct ctx *x, uint32_t n, const void *names) {
    const uint32_t *b = names;
    if (!del(x, OP_glDeleteBuffers, n, names)) return 0;
    uint32_t *bound[] = {&x->array_buffer, &x->copy_read, &x->copy_write, &x->uniform_buffer, &x->tf_buffer,
                         &x->pack.buffer, &x->unpack.buffer, &x->vao->elements};
    for (uint32_t i = 0; i < n; i++) {
        if (!b[i]) continue;
        for (unsigned k = 0; k < sizeof bound / sizeof *bound; k++)
            if (*bound[k] == b[i]) *bound[k] = 0;
        for (unsigned k = 0; k < A_COUNT; k++)
            if (x->vao->a[k].buffer == b[i]) x->vao->a[k].buffer = 0, x->vao->a[k].ptr = 0;
        if (x->g->nbuf) obj_free(x->g, K_BUF, b[i]);
    }
    return 0;
}

// Shaders have even names, programs odd ones: both deletions share one dispatch slot.
static uint32_t shader_name(struct ctx *x, uint32_t odd) { return name_new(x, K_PROG) * 2 + odd; }

R i_glCreateShader(struct ctx *x, uint32_t type) {
    if (type != 0x8b30 && type != 0x8b31) {
        fail(x, GL_INVALID_ENUM);
        return 0;
    }
    uint32_t *w = rec(x, OP_glCreateShader, 2);
    w[1] = type;
    return w[0] = shader_name(x, 0);
}
R i_glCreateProgram(struct ctx *x) { return rec(x, OP_glCreateProgram, 1)[0] = shader_name(x, 1); }
R i_glDeleteShader(struct ctx *x, uint32_t name) {
    if (name) rec(x, name & 1 ? OP_glDeleteProgram : OP_glDeleteShader, 1)[0] = name;
    return 0;
}

static char *join(uint32_t n, const char *const *s, const int32_t *len, int nul, uint32_t *total) {
    uint64_t sum = 0;
    for (uint32_t i = 0; i < n; i++)
        sum += (s[i] ? (len && len[i] >= 0 ? (uint32_t)len[i] : strlen(s[i])) : 0) + (nul != 0);
    char *t = sum <= MAX_CALL ? malloc((size_t)sum + 1) : 0, *p = t;
    if (!t) return 0;
    for (uint32_t i = 0; i < n; i++) {
        size_t l = s[i] ? (len && len[i] >= 0 ? (uint32_t)len[i] : strlen(s[i])) : 0;
        if (l) memcpy(p, s[i], l);
        p += l;
        if (nul) *p++ = 0;
    }
    *total = (uint32_t)sum;
    return t;
}
// A payload from temporary memory that is freed on return.
static void put_temp(struct ctx *x, uint32_t *w, char *t, uint32_t len) {
    put(x, w, t, len);
    fin(x);
    free(t);
}
#define MANY 0x100000u

R i_glShaderSource(struct ctx *x, uint32_t shader, uint32_t n, const void *strings, const void *lengths) {
    uint32_t len;
    char *t = n && n < MANY && strings ? join(n, strings, lengths, 0, &len) : 0;
    if (!t) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    uint32_t *w = rec_data(x, OP_glShaderSource, 3, len);
    w[0] = shader;
    put_temp(x, w + 1, t, len);
    return 0;
}
R i_glCreateShaderProgramvEXT(struct ctx *x, uint32_t type, uint32_t n, const void *strings) {
    uint32_t len;
    char *t = n && n < MANY && strings ? join(n, strings, 0, 0, &len) : 0;
    if (!t) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    uint32_t *w = rec_data(x, OP_glCreateShaderProgramvEXT, 4, len), name = shader_name(x, 1);
    w[0] = name;
    w[1] = type;
    put_temp(x, w + 2, t, len);
    return name;
}
R i_glTransformFeedbackVaryings(struct ctx *x, uint32_t program, uint32_t n, const void *names, uint32_t mode_) {
    uint32_t len;
    char *t = n < MANY && (names || !n) ? join(n, names, 0, 1, &len) : 0;
    if (!t) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    uint32_t *w = rec_data(x, OP_glTransformFeedbackVaryings, 5, len);
    w[0] = program;
    w[1] = n;
    w[4] = mode_;
    put_temp(x, w + 2, t, len);
    return 0;
}
R i_glGetUniformIndices(struct ctx *x, uint32_t program, uint32_t n, const void *names, void *out) {
    uint32_t len;
    char *t = n && n < MANY && names && out ? join(n, names, 0, 1, &len) : 0;
    if (!t) return 0;
    uint32_t w[9] = {0, 0, 0, program, n, ADDR(t), len, ADDR(out), n * 4};
    ask(x, OP_glGetUniformIndices, w, 6);
    free(t);
    return 0;
}

// ---- bindings ----
static void rec1(struct ctx *x, uint32_t op, uint32_t a) { rec(x, op, 1)[0] = a; }
static void rec2(struct ctx *x, uint32_t op, uint32_t a, uint32_t b) {
    uint32_t *w = rec(x, op, 2);
    w[0] = a, w[1] = b;
}

R i_glActiveTexture(struct ctx *x, uint32_t t) {
    if (t - 0x84c0 < UNITS) x->unit = t - 0x84c0;
    rec1(x, OP_glActiveTexture, t);
    return 0;
}
R i_glClientActiveTexture(struct ctx *x, uint32_t t) {
    if (t - 0x84c0 < 8) x->client_unit = t - 0x84c0;
    rec1(x, OP_glClientActiveTexture, t);
    return 0;
}

static struct surf *tex_surface(struct ctx *x, uint32_t name) {
    os_unfair_lock_lock(&x->g->lock);
    struct obj *o = obj_find(x->g, K_TEX, name);
    struct surf *s = o ? o->surf : 0;
    os_unfair_lock_unlock(&x->g->lock);
    return s;
}

R i_glBindTexture(struct ctx *x, uint32_t target, uint32_t name) {
    rec2(x, OP_glBindTexture, target, name);
    name_seen(x, K_TEX, name);
    if (target != GL_TEXTURE_2D) return 0;
    x->tex2d[x->unit] = name;
    struct surf *s = name && x->g->nsurf ? tex_surface(x, name) : 0;
    if (s) {
        x->surf_units |= 1u << x->unit;
        surf_check_seed(x, s);
    } else {
        x->surf_units &= ~(1u << x->unit);
    }
    return 0;
}
R i_glBindSampler(struct ctx *x, uint32_t unit, uint32_t name) {
    rec2(x, OP_glBindSampler, unit, name);
    return 0;
}
R i_glBindTransformFeedback(struct ctx *x, uint32_t target, uint32_t name) {
    x->tf = name;
    rec2(x, OP_glBindTransformFeedback, target, name);
    return 0;
}
R i_glBindProgramPipelineEXT(struct ctx *x, uint32_t name) {
    x->pipeline = name;
    name_seen(x, K_PIPE, name);
    rec1(x, OP_glBindProgramPipelineEXT, name);
    return 0;
}
R i_glBindRenderbuffer(struct ctx *x, uint32_t target, uint32_t name) {
    rec2(x, OP_glBindRenderbuffer, target, name);
    if (target == GL_RENDERBUFFER) x->rb = name;
    name_seen(x, K_RB, name);
    return 0;
}

static struct fbo *fbo_get(struct ctx *x, uint32_t name) {
    if (!name) return &x->fbo0;
    for (struct fbo *f = x->fbos; f; f = f->next)
        if (f->name == name) return f;
    struct fbo *f = calloc(1, sizeof *f);
    if (!f) return &x->fbo0;
    f->name = name;
    f->next = x->fbos;
    return x->fbos = f;
}
R i_glBindFramebuffer(struct ctx *x, uint32_t target, uint32_t name) {
    rec2(x, OP_glBindFramebuffer, target, name);
    name_seen(x, K_FBO, name);
    struct fbo *f = fbo_get(x, name);
    if (target == GL_FRAMEBUFFER || target == GL_DRAW_FRAMEBUFFER) x->draw_fbo = f, x->target_known = 0;
    if (target == GL_FRAMEBUFFER || target == GL_READ_FRAMEBUFFER) x->read_fbo = f;
    return 0;
}
R i_glDeleteFramebuffers(struct ctx *x, uint32_t n, const void *names) {
    if (!del(x, OP_glDeleteFramebuffers, n, names)) return 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t name = ((const uint32_t *)names)[i];
        struct fbo **p = &x->fbos;
        while (*p && (*p)->name != name) p = &(*p)->next;
        struct fbo *f = *p;
        if (!f || !name) continue;
        if (x->draw_fbo == f) x->draw_fbo = &x->fbo0, x->target_known = 0;
        if (x->read_fbo == f) x->read_fbo = &x->fbo0;
        *p = f->next;
        free(f);
    }
    return 0;
}
static void attached(struct ctx *x, uint32_t target, uint32_t attachment, enum kind k, uint32_t name) {
    if (attachment != GL_COLOR_ATTACHMENT0) return;
    struct fbo *f = target == GL_READ_FRAMEBUFFER ? x->read_fbo : x->draw_fbo;
    f->att_kind = (uint8_t)k;
    f->att_name = name;
    x->target_known = 0;
}
R i_glFramebufferTexture2D(struct ctx *x, uint32_t target, uint32_t attachment, uint32_t textarget, uint32_t tex,
                           uint32_t level) {
    uint32_t *w = rec(x, OP_glFramebufferTexture2D, 5);
    w[0] = target, w[1] = attachment, w[2] = textarget, w[3] = tex, w[4] = level;
    attached(x, target, attachment, K_TEX, tex);
    return 0;
}
R i_glFramebufferRenderbuffer(struct ctx *x, uint32_t target, uint32_t attachment, uint32_t rbtarget, uint32_t rb) {
    uint32_t *w = rec(x, OP_glFramebufferRenderbuffer, 4);
    w[0] = target, w[1] = attachment, w[2] = rbtarget, w[3] = rb;
    attached(x, target, attachment, K_RB, rb);
    return 0;
}

static void rb_respecified(struct ctx *x) {
    if (!x->rb || !x->g->nsurf) return;
    submit(x);
    target_drop(x);
    obj_free(x->g, K_RB, x->rb);
}
R i_glRenderbufferStorage(struct ctx *x, uint32_t target, uint32_t format, uint32_t width, uint32_t height) {
    uint32_t *w = rec(x, OP_glRenderbufferStorage, 4);
    w[0] = target, w[1] = format, w[2] = width, w[3] = height;
    rb_respecified(x);
    return 0;
}
R i_glRenderbufferStorageMultisample(struct ctx *x, uint32_t target, uint32_t samples, uint32_t format,
                                     uint32_t width, uint32_t height) {
    uint32_t *w = rec(x, OP_glRenderbufferStorageMultisample, 5);
    w[0] = target, w[1] = samples, w[2] = format, w[3] = width, w[4] = height;
    rb_respecified(x);
    return 0;
}

// Finds the surface behind colour attachment 0 of the draw framebuffer, fetching the next buffer of a layer
// if the last one was presented, and notes that it is being rendered to.
void prep_target(struct ctx *x) {
    if (!x->target_known) {
        struct surf *s = 0;
        struct fbo *f = x->draw_fbo;
        if (f->att_name && x->g->nsurf) {
            os_unfair_lock_lock(&x->g->lock);
            struct obj *o = obj_find(x->g, f->att_kind, f->att_name);
            os_unfair_lock_unlock(&x->g->lock);
            if (o && o->win && o->win->presented) window_acquire(x, o);
            s = o ? o->surf : 0;
        }
        if (s) surf_get(s->ref, s->plane); // one more reference
        surf_put(x->target);
        x->target = s;
        x->target_known = 1;
    }
    if (x->target) surf_drawn(x, x->target);
}

R i_glEnable(struct ctx *x, uint32_t cap) {
    if (cap == GL_SCISSOR_TEST) x->scissor = 1;
    if (cap == GL_PRIMITIVE_RESTART_FIXED_INDEX) x->restart = 1;
    rec1(x, OP_glEnable, cap);
    return 0;
}
R i_glDisable(struct ctx *x, uint32_t cap) {
    if (cap == GL_SCISSOR_TEST) x->scissor = 0;
    if (cap == GL_PRIMITIVE_RESTART_FIXED_INDEX) x->restart = 0;
    rec1(x, OP_glDisable, cap);
    return 0;
}

// ---- buffer objects ----
uint32_t *buffer_binding(struct ctx *c, uint32_t target) {
    switch (target) {
    case GL_ARRAY_BUFFER: return &c->array_buffer;
    case GL_ELEMENT_ARRAY_BUFFER: return &c->vao->elements;
    case GL_COPY_READ_BUFFER: return &c->copy_read;
    case GL_COPY_WRITE_BUFFER: return &c->copy_write;
    case GL_PIXEL_PACK_BUFFER: return &c->pack.buffer;
    case GL_PIXEL_UNPACK_BUFFER: return &c->unpack.buffer;
    case GL_UNIFORM_BUFFER: return &c->uniform_buffer;
    case GL_TRANSFORM_FEEDBACK_BUFFER: return &c->tf_buffer;
    }
    return 0;
}
static void buffer_bound(struct ctx *x, uint32_t target, uint32_t name) {
    uint32_t *b = buffer_binding(x, target);
    if (b) *b = name;
    name_seen(x, K_BUF, name);
}
R i_glBindBuffer(struct ctx *x, uint32_t target, uint32_t name) {
    rec2(x, OP_glBindBuffer, target, name);
    buffer_bound(x, target, name);
    return 0;
}
R i_glBindBufferBase(struct ctx *x, uint32_t target, uint32_t i, uint32_t name) {
    uint32_t *w = rec(x, OP_glBindBufferBase, 3);
    w[0] = target, w[1] = i, w[2] = name;
    buffer_bound(x, target, name);
    return 0;
}
R i_glBindBufferRange(struct ctx *x, uint32_t target, uint32_t i, uint32_t name, uint32_t offset, uint32_t size) {
    uint32_t *w = rec(x, OP_glBindBufferRange, 5);
    w[0] = target, w[1] = i, w[2] = name, w[3] = offset, w[4] = size;
    buffer_bound(x, target, name);
    return 0;
}

static struct obj *buffer_find(struct ctx *x, uint32_t target) {
    uint32_t *b = buffer_binding(x, target);
    if (!b || !*b || !x->g->nbuf) return 0;
    os_unfair_lock_lock(&x->g->lock);
    struct obj *o = obj_find(x->g, K_BUF, *b);
    os_unfair_lock_unlock(&x->g->lock);
    return o;
}

static void read_buffer(struct ctx *x, uint32_t target, uint32_t offset, uint8_t *out, uint32_t len, int *ok) {
    while (len && *ok) {
        uint32_t n = len < MAX_CALL ? len : MAX_CALL;
        uint32_t w[7] = {0, 0, 0, target, offset, ADDR(out), n};
        *ok = ask_ok(x, OP_n42ReadBuffer, w, 4, 0);
        offset += n, out += n, len -= n;
    }
}

// The guest copy of the buffer bound to `target`, created on demand; with `contents` it is also filled.
struct obj *buffer_copy(struct ctx *x, uint32_t target, int contents) {
    uint32_t *b = buffer_binding(x, target);
    if (!b || !*b) return 0;
    struct obj *o = buffer_find(x, target);
    if (!o) {
        uint32_t size = 0, w[7] = {0, 0, 0, target, 0x8764 /* GL_BUFFER_SIZE */, ADDR(&size), 4};
        if (!ask_ok(x, OP_glGetBufferParameteriv, w, 4, 0)) return 0;
        uint8_t *copy = malloc(size ? size : 1);
        if (!copy) return 0;
        os_unfair_lock_lock(&x->g->lock);
        if ((o = obj_make(x->g, K_BUF, *b)) && !o->copy) o->copy = copy, o->size = size, copy = 0;
        os_unfair_lock_unlock(&x->g->lock);
        free(copy);
        if (!o) return 0;
    }
    if (contents && !o->valid) {
        int ok = 1;
        read_buffer(x, target, 0, o->copy, o->size, &ok);
        if (!ok) return 0;
        o->valid = 1;
    }
    return o;
}

// The GPU changes the buffer bound to `target`, so the copy is out of date.
void buffers_written(struct ctx *x, uint32_t target) {
    struct obj *o = buffer_find(x, target);
    if (o) o->valid = 0;
}

static void unmapped(struct ctx *x, struct obj *o) {
    if (!o->mapped) return;
    o->mapped = 0;
    __sync_fetch_and_sub(&x->g->nmapped, 1);
}

static void sub_data(struct ctx *x, uint32_t target, uint32_t offset, const uint8_t *p, uint32_t len) {
    while (len) {
        uint32_t n = len < MAX_CALL ? len : MAX_CALL;
        uint32_t *w = rec_data(x, OP_glBufferSubData, 5, n);
        w[0] = target, w[1] = offset, w[2] = n;
        put(x, w + 3, p, n);
        fin(x);
        offset += n, p += n, len -= n;
    }
}

R i_glBufferData(struct ctx *x, uint32_t target, uint32_t size, const void *p, uint32_t usage) {
    if ((int32_t)size < 0) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    struct obj *o = buffer_find(x, target);
    if (o) {
        unmapped(x, o);
        if (o->size != size) {
            uint8_t *copy = realloc(o->copy, size ? size : 1);
            if (!copy) {
                fail(x, GL_OUT_OF_MEMORY);
                return 0;
            }
            o->copy = copy, o->size = size;
        }
        if (p) memcpy(o->copy, p, size);
        o->valid = 1; // without data the contents are undefined, so the old copy will do
    }
    int whole = p && size <= MAX_CALL;
    uint32_t *w = rec_data(x, OP_glBufferData, 5, whole ? size : 0);
    w[0] = target, w[1] = size, w[4] = usage;
    put(x, w + 2, whole ? p : 0, size);
    fin(x);
    if (p && !whole) sub_data(x, target, 0, p, size);
    return 0;
}
R i_glBufferSubData(struct ctx *x, uint32_t target, uint32_t offset, uint32_t size, const void *p) {
    if ((int32_t)size < 0 || (int32_t)offset < 0) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    if (!p) return 0;
    struct obj *o = buffer_find(x, target);
    if (o && o->mapped) {
        fail(x, GL_INVALID_OPERATION);
        return 0;
    }
    if (o && offset <= o->size && size <= o->size - offset) memcpy(o->copy + offset, p, size);
    sub_data(x, target, offset, p, size);
    return 0;
}
R i_glCopyBufferSubData(struct ctx *x, uint32_t from, uint32_t to, uint32_t a, uint32_t b, uint32_t size) {
    buffers_written(x, to);
    uint32_t *w = rec(x, OP_glCopyBufferSubData, 5);
    w[0] = from, w[1] = to, w[2] = a, w[3] = b, w[4] = size;
    return 0;
}

enum { MAP_READ = 1, MAP_WRITE = 2, MAP_INVALIDATE_RANGE = 4, MAP_INVALIDATE_BUFFER = 8, MAP_FLUSH_EXPLICIT = 16 };

static void *map(struct ctx *x, uint32_t target, uint32_t offset, uint32_t len, uint32_t access, int whole) {
    int discard = !(access & MAP_READ) && access & (MAP_INVALIDATE_RANGE | MAP_INVALIDATE_BUFFER);
    struct obj *o = buffer_copy(x, target, !discard);
    if (o && whole) len = o->size;
    if (!o || o->mapped || !(access & (MAP_READ | MAP_WRITE))) {
        fail(x, GL_INVALID_OPERATION);
        return 0;
    }
    if (offset > o->size || len > o->size - offset) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    if (access & MAP_INVALIDATE_BUFFER) o->valid = 1;
    o->map_off = offset, o->map_len = len, o->map_access = access;
    o->mapped = 1;
    __sync_fetch_and_add(&x->g->nmapped, 1);
    return o->copy + offset;
}
R i_glMapBufferOES(struct ctx *x, uint32_t target, uint32_t access) {
    if (access != 0x88b9 /* GL_WRITE_ONLY */) {
        fail(x, GL_INVALID_ENUM);
        return 0;
    }
    return (R)map(x, target, 0, 0, MAP_WRITE, 1);
}
R i_glMapBufferRange(struct ctx *x, uint32_t target, uint32_t offset, uint32_t len, uint32_t access) {
    return (R)map(x, target, offset, len, access, 0);
}
R i_glFlushMappedBufferRange(struct ctx *x, uint32_t target, uint32_t offset, uint32_t len) {
    struct obj *o = buffer_find(x, target);
    if (!o || !o->mapped || !(o->map_access & MAP_FLUSH_EXPLICIT)) fail(x, GL_INVALID_OPERATION);
    else if (offset > o->map_len || len > o->map_len - offset) fail(x, GL_INVALID_VALUE);
    else sub_data(x, target, o->map_off + offset, o->copy + o->map_off + offset, len);
    return 0;
}
R i_glUnmapBuffer(struct ctx *x, uint32_t target) {
    struct obj *o = buffer_find(x, target);
    if (!o || !o->mapped) {
        fail(x, GL_INVALID_OPERATION);
        return 0;
    }
    unmapped(x, o);
    if (o->map_access & MAP_WRITE && !(o->map_access & MAP_FLUSH_EXPLICIT))
        sub_data(x, target, o->map_off, o->copy + o->map_off, o->map_len);
    return 1;
}
R i_glGetBufferPointerv(struct ctx *x, uint32_t target, uint32_t pname, void *out) {
    struct obj *o = buffer_find(x, target);
    if (pname != 0x88bd) fail(x, GL_INVALID_ENUM);
    else if (out) *(void **)out = o && o->mapped ? o->copy + o->map_off : 0;
    return 0;
}
static int buffer_local(struct ctx *x, uint32_t target, uint32_t pname, uint32_t *v) {
    struct obj *o = buffer_find(x, target);
    int m = o && o->mapped;
    switch (pname) {
    case 0x88bc: *v = (uint32_t)m; return 1;
    case 0x88bb: *v = 0x88b9; return 1;
    case 0x911f: *v = m ? o->map_access : 0; return 1;
    case 0x9120: *v = m ? o->map_len : 0; return 1;
    case 0x9121: *v = m ? o->map_off : 0; return 1;
    }
    return 0;
}
R i_glGetBufferParameteriv(struct ctx *x, uint32_t target, uint32_t pname, void *out) {
    uint32_t v;
    if (!out) return 0;
    if (buffer_local(x, target, pname, &v)) return *(uint32_t *)out = v, 0;
    uint32_t w[7] = {0, 0, 0, target, pname, ADDR(out), 4};
    return ask(x, OP_glGetBufferParameteriv, w, 4);
}
R i_glGetBufferParameteri64v(struct ctx *x, uint32_t target, uint32_t pname, void *out) {
    uint32_t v;
    if (!out) return 0;
    if (buffer_local(x, target, pname, &v)) return *(uint64_t *)out = v, 0;
    uint32_t w[7] = {0, 0, 0, target, pname, ADDR(out), 8};
    return ask(x, OP_glGetBufferParameteri64v, w, 4);
}

// ---- synchronisation ----
R i_glFlush(struct ctx *x) {
    surf_flush_all(x, 1);
    rec(x, OP_glFlush, 0);
    submit(x);
    return 0;
}
R i_glFinish(struct ctx *x) {
    surf_flush_all(x, 1);
    uint32_t w[3];
    ask(x, OP_glFinish, w, 0);
    return 0;
}
R i_glFenceSync(struct ctx *x, uint32_t condition, uint32_t flags) {
    surf_flush_all(x, 0);
    uint32_t *w = rec(x, OP_glFenceSync, 3), name = name_new(x, K_SYNC);
    w[0] = name, w[1] = condition, w[2] = flags;
    return name;
}
R i_glClientWaitSync(struct ctx *x, uint32_t name, uint32_t flags, uint64_t timeout) {
    if (timeout) surf_flush_all(x, 1); // a caller that waits is about to use the results
    uint32_t w[7] = {0, 0, 0, name, flags, (uint32_t)timeout, (uint32_t)(timeout >> 32)}, v;
    return ask_ok(x, OP_glClientWaitSync, w, 4, &v) ? v : 0x911d; // GL_WAIT_FAILED
}
R i_glFinishObjectAPPLE(struct ctx *x, uint32_t type, uint32_t name) {
    struct surf *s = type == 0x1702 /* GL_TEXTURE */ && x->g->nsurf ? tex_surface(x, name) : 0;
    if (s && s->uncopied) {
        uint32_t w[4] = {0, 0, 0, s->id};
        ask(x, OP_n42SurfaceSync, w, 1);
        s->uncopied = 0;
        return 0;
    }
    uint32_t w[5] = {0, 0, 0, type, name};
    ask(x, OP_glFinishObjectAPPLE, w, 2);
    return 0;
}

// ---- contexts ----
struct group *group_create(uint32_t api) {
    struct group *g = n42_attach() ? calloc(1, sizeof *g) : 0;
    if (!g) return 0;
    g->api = api;
    uint32_t w[3];
    if (n42_call(0, OP_n42SharegroupCreate, w, 0, &g->id) == ST_DONE && g->id) return g;
    free(g);
    return 0;
}
void group_destroy(struct group *g) {
    if (!g) return;
    for (unsigned i = 0; i < OBJ_BUCKETS; i++)
        while (g->objs[i]) obj_free(g, g->objs[i]->kind, g->objs[i]->name);
    uint32_t w[4] = {0, 0, 0, g->id};
    n42_call(0, OP_n42SharegroupDestroy, w, 1, 0);
    free(g);
}

struct ctx *ctx_create(struct group *g, uint32_t api) {
    struct ctx *c = calloc(1, sizeof *c);
    if (!c) return 0;
    c->g = g;
    c->api = api;
    c->blk = malloc((BATCH_WORDS + 3) * 4);
    c->data = malloc(BATCH_DATA);
    uint32_t w[6] = {0, 0, 0, api, g->id, 0};
    if (!c->blk || !c->data || n42_call(0, OP_n42ContextCreate, w, 3, &c->id) != ST_DONE || !c->id) {
        free(c->blk);
        free(c->data);
        free(c);
        return 0;
    }
    c->vao = &c->vao0;
    c->draw_fbo = c->read_fbo = &c->fbo0;
    c->pack.align = c->unpack.align = 4;
    for (unsigned i = 0; i < A_COUNT; i++) c->vao0.a[i].size = 4, c->vao0.a[i].type = 0x1406;
    return c;
}
void ctx_destroy(struct ctx *c) {
    if (!c) return;
    surf_flush_all(c, 0);
    submit(c);
    surf_forget(c);
    target_drop(c);
    uint32_t w[3];
    n42_call(c->id, OP_n42ContextDestroy, w, 0, 0);
    for (struct fbo *f = c->fbos, *n; f; f = n) n = f->next, free(f);
    for (struct vao *v = c->vao0.next, *n; v; v = n) n = v->next, free(v);
    free(c->blk);
    free(c->data);
    free(c);
}

uint32_t ctx_param_set(struct ctx *c, uint32_t name, uint32_t value) {
    uint32_t i = 0, *w = rec(c, OP_n42ContextParameter, 2);
    w[0] = name, w[1] = value;
    while (i < c->nparams && c->params[i].name != name) i++;
    if (i == 16) return 0;
    if (i == c->nparams) c->nparams++;
    c->params[i].name = name;
    c->params[i].value = value;
    return 0;
}
uint32_t ctx_param_get(struct ctx *c, uint32_t name) {
    for (uint32_t i = 0; i < c->nparams; i++)
        if (c->params[i].name == name) return c->params[i].value;
    return 0;
}
