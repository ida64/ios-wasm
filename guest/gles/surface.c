// IOSurface storage, layer windows and presentation.
#include "n42.h"

#define BUCKETS 64
static os_lock lock; // guards the table, reference counts and rendering lists
static struct surf *table[BUCKETS];

static int read_only(void *address) {
#ifdef N42_TEST
    (void)address;
    return 0;
#else
    uintptr_t at = (uintptr_t)address, size = 0;
    int info[16] = {0};
    uint32_t n = 9; // VM_REGION_BASIC_INFO_COUNT_64
    mach_port object = 0;
    if (vm_region_64(mach_task_self_, &at, &size, 9 /* VM_REGION_BASIC_INFO_64 */, info, &n, &object)) return 0;
    return at <= (uintptr_t)address && !(info[0] & 2 /* VM_PROT_WRITE */);
#endif
}

static uint32_t blocks(size_t n, size_t block) { return (uint32_t)(block > 1 ? (n + block - 1) / block : n); }

static struct surf *surf_new(IOSurfaceRef ref, uint32_t ios_id, uint32_t plane) {
    size_t planes = IOSurfaceGetPlaneCount(ref);
    if (plane && plane >= planes) return 0;
    void *base;
    size_t w, h, bpr, bpe, ew, eh;
    if (planes) {
        base = IOSurfaceGetBaseAddressOfPlane(ref, plane);
        w = IOSurfaceGetWidthOfPlane(ref, plane), h = IOSurfaceGetHeightOfPlane(ref, plane);
        bpr = IOSurfaceGetBytesPerRowOfPlane(ref, plane), bpe = IOSurfaceGetBytesPerElementOfPlane(ref, plane);
        ew = IOSurfaceGetElementWidthOfPlane(ref, plane), eh = IOSurfaceGetElementHeightOfPlane(ref, plane);
    } else {
        base = IOSurfaceGetBaseAddress(ref);
        w = IOSurfaceGetWidth(ref), h = IOSurfaceGetHeight(ref);
        bpr = IOSurfaceGetBytesPerRow(ref), bpe = IOSurfaceGetBytesPerElement(ref);
        ew = IOSurfaceGetElementWidth(ref), eh = IOSurfaceGetElementHeight(ref);
    }
    w = blocks(w, ew), h = blocks(h, eh);
    if (!base || !w || !h || !n42_attach()) return 0;
    struct surf *s = calloc(1, sizeof *s);
    if (!s) return 0;
    s->seed = IOSurfaceGetSeed(ref);
    s->format = IOSurfaceGetPixelFormat(ref);
    uint32_t a[13] = {0, 0, 0, ios_id, plane, ADDR(base), (uint32_t)(bpr * h), (uint32_t)w, (uint32_t)h,
                      (uint32_t)bpr, s->format, (uint32_t)bpe, (uint32_t)read_only(base)};
    uint32_t st = n42_call(0, OP_n42SurfaceCreate, a, 10, &s->id);
    if (st != ST_DONE || !s->id) {
        n42_log(1, "surface %u plane %u (%ux%u, format %08x) was refused: %08x", ios_id, plane, (uint32_t)w,
                (uint32_t)h, s->format, st);
        free(s);
        return 0;
    }
    s->ref = ref;
    CFRetain(ref);
    s->ios_id = ios_id;
    s->plane = plane;
    s->gpu_only = surface_is_display(ref) != 0;
    s->w = (uint32_t)w;
    s->h = (uint32_t)h;
    return s;
}

struct surf *surf_get(IOSurfaceRef ref, uint32_t plane) {
    if (!ref) return 0;
    uint32_t id = IOSurfaceGetID(ref);
    struct surf **b = &table[id % BUCKETS], *s;
    os_unfair_lock_lock(&lock);
    for (s = *b; s && (s->ios_id != id || s->plane != plane); s = s->next) {}
    if (!s && (s = surf_new(ref, id, plane))) {
        s->next = *b;
        *b = s;
    }
    if (s) s->refs++;
    os_unfair_lock_unlock(&lock);
    return s;
}

static void unlist(struct surf *s) {
    struct ctx *c = s->dirty_ctx;
    if (!c) return;
    s->dirty_ctx = 0;
    for (uint32_t i = 0; i < c->ndirty; i++)
        if (c->dirty[i] == s) {
            c->dirty[i] = c->dirty[--c->ndirty];
            return;
        }
}

void surf_put(struct surf *s) {
    if (!s) return;
    os_unfair_lock_lock(&lock);
    int last = --s->refs == 0;
    if (last) {
        struct surf **p = &table[s->ios_id % BUCKETS];
        while (*p != s) p = &(*p)->next;
        *p = s->next;
        unlist(s);
    }
    os_unfair_lock_unlock(&lock);
    if (!last) return;
    uint32_t a[4] = {0, 0, 0, s->id};
    n42_call(0, OP_n42SurfaceDestroy, a, 1, 0); // writes newer rendering back first
    CFRelease(s->ref);
    free(s);
}

// The CPU changed the surface if its seed moved. Submitted at once because other contexts trust s->seed.
void surf_check_seed(struct ctx *c, struct surf *s) {
    uint32_t seed = IOSurfaceGetSeed(s->ref);
    if (seed == s->seed) return;
    uint32_t *w = rec(c, OP_n42SurfaceInvalidate, 4);
    w[0] = s->id, w[1] = seed, w[2] = 0, w[3] = 0xffffffff;
    submit(c);
    s->seed = seed;
}

void surf_drawn(struct ctx *c, struct surf *s) {
    if (s->dirty_ctx == c && s->unflushed) return;
    os_unfair_lock_lock(&lock);
    if (s->dirty_ctx != c) {
        unlist(s);
        if (c->ndirty == DIRTY_MAX) {
            struct surf *old = c->dirty[0];
            uint32_t *w = rec(c, OP_n42SurfaceFlush, 2);
            w[0] = old->id, w[1] = 0;
            old->dirty_ctx = 0;
            old->unflushed = 0;
            c->ndirty--;
            for (uint32_t i = 0; i < c->ndirty; i++) c->dirty[i] = c->dirty[i + 1];
        }
        c->dirty[c->ndirty++] = s;
        s->dirty_ctx = c;
    }
    s->unflushed = 1;
    s->uncopied = !s->gpu_only;
    os_unfair_lock_unlock(&lock);
}

// Announces finished rendering. Stock IOSurfaceLock waits for the GPU, but the host cannot see that call, so
// every surface a CPU could read is also written to guest memory here. With `wait` that has happened when
// the function returns.
void surf_flush_all(struct ctx *c, int wait) {
    uint32_t ids[DIRTY_MAX], n = 0;
    if (!c->ndirty) return;
    os_unfair_lock_lock(&lock);
    for (uint32_t i = 0; i < c->ndirty; i++) {
        struct surf *s = c->dirty[i];
        if (s->uncopied && wait) {
            ids[n++] = s->id;
            s->uncopied = 0;
        } else if (s->unflushed) {
            uint32_t *w = rec(c, OP_n42SurfaceFlush, 2);
            w[0] = s->id, w[1] = s->uncopied;
        }
        s->unflushed = 0;
    }
    os_unfair_lock_unlock(&lock);
    while (n) {
        uint32_t a[4] = {0, 0, 0, ids[--n]};
        ask(c, OP_n42SurfaceSync, a, 1);
    }
}

void surf_forget(struct ctx *c) {
    os_unfair_lock_lock(&lock);
    for (uint32_t i = 0; i < c->ndirty; i++) c->dirty[i]->dirty_ctx = 0;
    c->ndirty = 0;
    os_unfair_lock_unlock(&lock);
}

// ---- storage of textures and renderbuffers ----

// Forgets which surface is being drawn to; prep_target finds out again.
void target_drop(struct ctx *c) {
    struct surf *s = c->target;
    c->target_known = 0;
    c->target = 0;
    if (!s) return;
    submit(c);
    surf_put(s);
}

// Gives an object new storage. The host may still refer to the old surface in queued records, so the batch
// goes first.
void storage_replaced(struct ctx *c, enum kind k, uint32_t name, struct surf *s) {
    struct group *g = c->g;
    if (!s && !g->nsurf) return;
    struct surf *old = 0;
    os_unfair_lock_lock(&g->lock);
    struct obj *o = s ? obj_make(g, k, name) : obj_find(g, k, name);
    if (o) {
        old = o->surf;
        o->surf = s;
        g->nsurf += (s != 0) - (old != 0);
    }
    os_unfair_lock_unlock(&g->lock);
    if (s && !o) old = s; // out of memory: the host keeps working, only change tracking is lost
    target_drop(c);
    if (old) {
        submit(c);
        surf_put(old);
    }
}

void tex_respecified(struct ctx *c, uint32_t target) {
    if (target != GL_TEXTURE_2D || !(c->surf_units >> c->unit & 1)) return;
    c->surf_units &= ~(1u << c->unit);
    storage_replaced(c, K_TEX, c->tex2d[c->unit], 0);
}

int tex_image_surface(struct ctx *c, IOSurfaceRef ref, uint32_t target, uint32_t ifmt, uint32_t w, uint32_t h,
                      uint32_t fmt, uint32_t type, uint32_t plane, int invert) {
    int tex = target == GL_TEXTURE_2D;
    uint32_t name = tex ? c->tex2d[c->unit] : c->rb;
    if ((!tex && target != GL_RENDERBUFFER) || !name) return 0;
    struct surf *s = surf_get(ref, plane);
    if (!s) return 0;
    uint32_t *a = rec(c, OP_n42TexImageSurface, 8);
    a[0] = s->id, a[1] = target, a[2] = ifmt, a[3] = w, a[4] = h, a[5] = fmt, a[6] = type, a[7] = invert != 0;
    if (tex) c->surf_units |= 1u << c->unit;
    surf_check_seed(c, s);
    storage_replaced(c, tex ? K_TEX : K_RB, name, s);
    return 1;
}

#define CC(a, b, c, d) ((uint32_t)(a) << 24 | (b) << 16 | (c) << 8 | (d))
int attach_image_formats(uint32_t target, uint32_t fourcc, uint32_t *ifmt, uint32_t *fmt, uint32_t *type) {
    static const struct { uint32_t cc, tex, rb, fmt, type; } f[] = {
        {CC('B', 'G', 'R', 'A'), 0x1908, 0x8058, GL_BGRA, 0x8367},
        {CC('S', '3', 'b', 'b'), 0x1908, 0x8058, GL_BGRA, 0x8367},
        {CC('R', 'G', 'B', 'A'), 0x1908, 0x8058, 0x1908, 0x8367},
        {CC('L', '5', '6', '5'), 0x1907, 0x8d62, 0x1907, 0x8363},
        {CC('L', '5', '5', '5'), 0x1908, 0x8057, 0x1908, 0x8034},
        {CC('S', '5', '5', '5'), 0x1908, 0x8057, 0x1908, 0x8034},
        {CC('5', '5', '5', '1'), 0x1908, 0x8057, 0x1908, 0x8034},
        {CC('s', '5', '5', '1'), 0x1908, 0x8057, 0x1908, 0x8034},
        {CC('4', '4', '4', '4'), 0x1908, 0x8056, GL_BGRA, 0x8033},
        {CC('A', '0', '0', '8'), 0x1906, 0x1906, 0x1906, GL_UNSIGNED_BYTE},
        {CC('L', '0', '0', '8'), 0x1909, 0x1909, 0x1909, GL_UNSIGNED_BYTE},
    };
    for (unsigned i = 0; i < sizeof f / sizeof *f; i++)
        if (f[i].cc == fourcc) {
            *ifmt = target == GL_RENDERBUFFER ? f[i].rb : f[i].tex;
            *fmt = f[i].fmt, *type = f[i].type;
            return 1;
        }
    return 0;
}

// ---- layer windows ----

// QuartzCore calls these with its own lock held, on any thread. A buffer stays registered from create to
// destroy, so cycling through the layer's buffers does not register them again for every frame.
static int buffer_created(void *context, IOSurfaceRef ref) {
    struct window *w = context;
    struct surf *s = surf_get(ref, 0);
    if (!s) return 1; // window_acquire reports the problem
    s->gpu_only = 1;
    os_unfair_lock_lock(&w->lock);
    for (int i = 0; i < WINDOW_BUFFERS && s; i++)
        if (!w->buffers[i]) w->buffers[i] = s, s = 0;
    os_unfair_lock_unlock(&w->lock);
    surf_put(s);
    return 1;
}
static void buffer_destroyed(void *context, IOSurfaceRef ref) {
    struct window *w = context;
    struct surf *s = 0;
    os_unfair_lock_lock(&w->lock);
    for (int i = 0; i < WINDOW_BUFFERS && !s; i++)
        if (w->buffers[i] && w->buffers[i]->ref == ref) s = w->buffers[i], w->buffers[i] = 0;
    os_unfair_lock_unlock(&w->lock);
    surf_put(s);
}
// Which of the wanted layouts are acceptable: bit 0 rotated, bit 1 tiled. Neither.
static uint32_t buffer_layout(void *context, uint32_t width, uint32_t height, uint32_t flags) {
    (void)context, (void)width, (void)height, (void)flags;
    return 0;
}

void window_free(struct window *w) {
    if (!w) return;
    w->native->detach(w->native); // does not call buffer_destroyed
    for (int i = 0; i < WINDOW_BUFFERS; i++) surf_put(w->buffers[i]);
    free(w);
}

// Copies the previous frame for kEAGLDrawablePropertyRetainedBacking with two private framebuffers.
static void copy_frame(struct ctx *c, struct surf *from, struct surf *to, const struct window *win) {
    uint32_t tex[2] = {name_new(c, K_TEX), name_new(c, K_TEX)};
    uint32_t fbo[2] = {name_new(c, K_FBO), name_new(c, K_FBO)};
    struct surf *s[2] = {from, to};
    uint32_t *w = rec_data(c, OP_glGenTextures, 3, sizeof tex);
    w[0] = 2, put(c, w + 1, tex, sizeof tex);
    w = rec_data(c, OP_glGenFramebuffers, 3, sizeof fbo);
    w[0] = 2, put(c, w + 1, fbo, sizeof fbo);
    for (int i = 0; i < 2; i++) {
        uint32_t target = i ? GL_DRAW_FRAMEBUFFER : GL_READ_FRAMEBUFFER;
        w = rec(c, OP_glBindTexture, 2), w[0] = GL_TEXTURE_2D, w[1] = tex[i];
        w = rec(c, OP_n42TexImageSurface, 8);
        w[0] = s[i]->id, w[1] = GL_TEXTURE_2D, w[2] = win->ifmt == 0x8d62 ? 0x1907 : 0x1908;
        w[3] = s[i]->w, w[4] = s[i]->h, w[5] = win->fmt, w[6] = win->type, w[7] = 0;
        w = rec(c, OP_glBindFramebuffer, 2), w[0] = target, w[1] = fbo[i];
        w = rec(c, OP_glFramebufferTexture2D, 5);
        w[0] = target, w[1] = GL_COLOR_ATTACHMENT0, w[2] = GL_TEXTURE_2D, w[3] = tex[i], w[4] = 0;
    }
    if (c->scissor) w = rec(c, OP_glDisable, 1), w[0] = GL_SCISSOR_TEST;
    w = rec(c, OP_glBlitFramebuffer, 10);
    w[0] = w[1] = w[4] = w[5] = 0;
    w[2] = w[6] = to->w, w[3] = w[7] = to->h;
    w[8] = 0x4000 /* colour */, w[9] = 0x2600 /* nearest */;
    if (c->scissor) w = rec(c, OP_glEnable, 1), w[0] = GL_SCISSOR_TEST;
    w = rec(c, OP_glBindTexture, 2), w[0] = GL_TEXTURE_2D, w[1] = c->tex2d[c->unit];
    w = rec(c, OP_glBindFramebuffer, 2), w[0] = GL_READ_FRAMEBUFFER, w[1] = c->read_fbo->name;
    w = rec(c, OP_glBindFramebuffer, 2), w[0] = GL_DRAW_FRAMEBUFFER, w[1] = c->draw_fbo->name;
    w = rec_data(c, OP_glDeleteFramebuffers, 3, sizeof fbo), w[0] = 2, put(c, w + 1, fbo, sizeof fbo);
    w = rec_data(c, OP_glDeleteTextures, 3, sizeof tex), w[0] = 2, put(c, w + 1, tex, sizeof tex);
}

// Attaches the layer's next free buffer to the renderbuffer. May wait until the compositor frees one.
int window_acquire(struct ctx *c, struct obj *rb) {
    struct window *win = rb->win;
    struct native_window *n = win->native;
    win->presented = 0;
    submit(c); // the compositor may be waiting for this work
    if (n->version >= 2) n->begin_properties(n);
    IOSurfaceRef ref = n->begin_surface(n);
    struct surf *s = surf_get(ref, 0), *old = rb->surf;
    win->starved = !s;
    if (!s) return 0;
    s->gpu_only = 1;
    if (win->retained && old && old != s && old->w == s->w && old->h == s->h) copy_frame(c, old, s, win);
    uint32_t bound = c->rb, *w;
    if (bound != rb->name) w = rec(c, OP_glBindRenderbuffer, 2), w[0] = GL_RENDERBUFFER, w[1] = rb->name;
    w = rec(c, OP_n42TexImageSurface, 8);
    w[0] = s->id, w[1] = GL_RENDERBUFFER, w[2] = win->ifmt, w[3] = s->w, w[4] = s->h;
    w[5] = win->fmt, w[6] = win->type, w[7] = 1;
    if (bound != rb->name) w = rec(c, OP_glBindRenderbuffer, 2), w[0] = GL_RENDERBUFFER, w[1] = bound;
    storage_replaced(c, K_RB, rb->name, s);
    return 1;
}

int bind_window(struct ctx *c, struct native_window *native, uint32_t ifmt, int retained) {
    if (!c->rb) {
        fail(c, GL_INVALID_OPERATION);
        return 0;
    }
    i_glRenderbufferStorage(c, GL_RENDERBUFFER, 0x8058, 0, 0); // drops the previous storage and window
    if (!native) return 1;
    uint32_t fourcc = CC('B', 'G', 'R', 'A');
    struct window *w = calloc(1, sizeof *w);
    if (!w) return 0;
    w->native = native;
    w->ifmt = ifmt;
    w->fmt = GL_BGRA, w->type = 0x8367;
    if (ifmt == 0x8d62) fourcc = CC('L', '5', '6', '5'), w->fmt = 0x1907, w->type = 0x8363;
    w->retained = retained != 0;
    const struct { void *context; int (*created)(void *, IOSurfaceRef); void (*destroyed)(void *, IOSurfaceRef);
                   uint32_t (*layout)(void *, uint32_t, uint32_t, uint32_t); } callbacks =
        {w, buffer_created, buffer_destroyed, buffer_layout};
    if (native->attach(native, fourcc, &callbacks) != 1) {
        free(w);
        return 0;
    }
    os_unfair_lock_lock(&c->g->lock);
    struct obj *o = obj_make(c->g, K_RB, c->rb);
    if (o) o->win = w;
    os_unfair_lock_unlock(&c->g->lock);
    if (o && window_acquire(c, o)) return 1;
    if (o) o->win = 0;
    submit(c);
    window_free(w);
    return 0;
}

int present(struct ctx *c, uint32_t mode, double time) {
    os_unfair_lock_lock(&c->g->lock);
    struct obj *o = c->rb ? obj_find(c->g, K_RB, c->rb) : 0;
    os_unfair_lock_unlock(&c->g->lock);
    if (!o || !o->win) {
        fail(c, GL_INVALID_OPERATION);
        return 0;
    }
    if (o->win->presented) return 1; // nothing was drawn since the last present
    surf_flush_all(c, 0);
    if (o->surf) {
        uint32_t *w = rec(c, OP_n42Present, 3);
        w[0] = o->surf->id, w[1] = c->rb, w[2] = 0;
    }
    uint32_t a[4] = {0, 0, 0, 2}; // at most two unfinished frames
    ask(c, OP_n42FrameSync, a, 1);
    struct native_window *n = o->win->native;
    if (n->version < 5) mode = 1; // no timed presentation
    if (n->swap(n, mode, time) || o->win->starved) {
        o->win->presented = 1;
        c->target_known = 0;
    }
    return 1;
}
