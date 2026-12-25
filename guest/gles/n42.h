#pragma once
// Shared definitions of the guest OpenGLES library. The wire format is docs/gles-protocol.md.
#include "sys.h"
#include "ops.h"

#define EXPORT __attribute__((visibility("default")))
typedef uintptr_t R; // every GL function returns nothing, a 32-bit value or a pointer

// ---- layouts shared with system code; dispatch.c explains how they were found ----
#define TABLE_SLOTS 0x40b
#define GL_TSD_KEY 30 // thread-specific slot the stock entry points read

struct ctx;
struct group;

// Data behind EAGLContext._private. Stock entry points inside the shared cache index it directly.
struct priv {
    void *self;          // 0x00 EAGLContext, not retained
    void *sharegroup;    // 0x04 EAGLSharegroup, retained
    uint32_t api;        // 0x08
    uint32_t flags;      // 0x0c bit 0: the client keeps the current context alive itself
    struct ctx *gli;     // 0x10 first argument of every table entry; &gli is the "macro context"
    void *table[TABLE_SLOTS]; // 0x14
    void *saved[TABLE_SLOTS]; // 0x1040 originals of entries replaced through GLCSelectDispatch*
};
#if __SIZEOF_POINTER__ == 4
_Static_assert(offsetof(struct priv, gli) == 0x10, "layout");
_Static_assert(offsetof(struct priv, table) == 0x14, "layout");
_Static_assert(offsetof(struct priv, saved) == 0x1040, "layout");
_Static_assert(sizeof(struct priv) == 0x206c, "layout");
#endif

struct entry { const char *name; void *fn; };
extern const struct entry entries[NGL]; // sorted by name

// ---- wire ----
#define AT_OFFSET 0xffffffffu            // length word: the pointer is an offset into a bound buffer object
#define BAD_LEN 0xffffffffu
#define MAX_CALL (8u << 20)              // largest payload of one operation
#define BATCH_WORDS 8192u                // record words per batch
#define BATCH_DATA (64u << 10)           // copied payload bytes per batch
#define COPY_MAX (8u << 10)              // larger payloads are read from the application's memory at once

enum { ST_DONE = 0, ST_AGAIN = 1, ST_BAD_CONTEXT = 0xfffffffd, ST_TOO_LARGE = 0xfffffffc, ST_NO_RESOURCES = 0xfffffff9 };

#ifdef N42_TEST
uint32_t n42_addr(const void *p);
uint32_t n42_hvc(uint32_t op, uint32_t *block, uint32_t words);
#define ADDR(p) n42_addr(p)
#else
#define ADDR(p) ((uint32_t)(uintptr_t)(p))
#include "n42_hvc.h"
#endif

// ---- GL constants used by name ----
enum {
    GL_INVALID_ENUM = 0x500, GL_INVALID_VALUE = 0x501, GL_INVALID_OPERATION = 0x502, GL_OUT_OF_MEMORY = 0x505,
    GL_TEXTURE_2D = 0xde1, GL_RENDERBUFFER = 0x8d41, GL_FRAMEBUFFER = 0x8d40,
    GL_READ_FRAMEBUFFER = 0x8ca8, GL_DRAW_FRAMEBUFFER = 0x8ca9, GL_COLOR_ATTACHMENT0 = 0x8ce0,
    GL_ARRAY_BUFFER = 0x8892, GL_ELEMENT_ARRAY_BUFFER = 0x8893, GL_PIXEL_PACK_BUFFER = 0x88eb,
    GL_PIXEL_UNPACK_BUFFER = 0x88ec, GL_UNIFORM_BUFFER = 0x8a11, GL_TRANSFORM_FEEDBACK_BUFFER = 0x8c8e,
    GL_COPY_READ_BUFFER = 0x8f36, GL_COPY_WRITE_BUFFER = 0x8f37,
    GL_UNSIGNED_BYTE = 0x1401, GL_UNSIGNED_SHORT = 0x1403, GL_UNSIGNED_INT = 0x1405,
    GL_BGRA = 0x80e1, GL_SCISSOR_TEST = 0xc11, GL_PRIMITIVE_RESTART_FIXED_INDEX = 0x8d69,
};

// ---- surfaces ----
struct surf { // one plane of an IOSurface, registered once per process
    struct surf *next;
    IOSurfaceRef ref;
    uint32_t ios_id, plane, id, refs, seed;
    uint32_t w, h, format;
    struct ctx *dirty_ctx;   // context whose rendering list holds it
    uint8_t unflushed;       // rendered since the last flush
    uint8_t uncopied;        // rendered since it was last written to guest memory
    uint8_t gpu_only;        // layer or display buffer: only GL and the display read it
};
struct surf *surf_get(IOSurfaceRef ref, uint32_t plane);
void surf_put(struct surf *s);
void surf_check_seed(struct ctx *c, struct surf *s);
void surf_drawn(struct ctx *c, struct surf *s);
void surf_flush_all(struct ctx *c, int wait);
int surface_is_display(IOSurfaceRef ref); // eagl.m
void surf_forget(struct ctx *c);

// ---- layer windows (_EAGLNativeWindowObject of QuartzCore) ----
struct native_window {
    int32_t version;
    int (*attach)(struct native_window *, uint32_t fourcc, const void *callbacks); // returns 1 on success
    void (*detach)(struct native_window *);
    IOSurfaceRef (*begin_surface)(struct native_window *);
    int (*swap)(struct native_window *, uint32_t mode, double time);
    void (*collect)(struct native_window *);
    uint32_t (*begin_properties)(struct native_window *); // version 2 and later
    uint32_t (*estimated_size)(struct native_window *);
};
#define WINDOW_BUFFERS 8
struct window {
    struct native_window *native;
    struct surf *buffers[WINDOW_BUFFERS]; // referenced from create to destroy
    os_lock lock;
    uint32_t ifmt, fmt, type;
    uint8_t retained;
    uint8_t presented; // the current buffer was handed to the layer; the next drawing needs a new one
    uint8_t starved;   // no buffer was free: drawing goes to the old one, and the next frame tries again
};

// ---- objects ----
enum kind { K_TEX, K_BUF, K_RB, K_SAMPLER, K_QUERY, K_FENCE, K_SYNC, K_PROG, K_GROUP_KINDS,
            K_FBO = K_GROUP_KINDS, K_VAO, K_TF, K_PIPE, K_KINDS };

struct obj { // only textures, renderbuffers and buffers that need state in the guest have one
    struct obj *next;
    uint32_t name;
    uint8_t kind;
    struct surf *surf;       // K_TEX, K_RB: storage
    struct window *win;      // K_RB: layer
    // K_BUF
    uint8_t *copy;
    uint32_t size;
    uint8_t valid;           // copy holds the contents
    uint8_t mapped;
    uint32_t map_off, map_len, map_access;
};

#define OBJ_BUCKETS 64
struct group {
    uint32_t id, api;
    os_lock lock;
    uint32_t next[K_GROUP_KINDS]; // names are never reused, so a name still in use by the host cannot clash
    struct obj *objs[OBJ_BUCKETS];
    uint32_t nsurf, nbuf, nmapped; // objects with a surface, buffer objects, mapped buffers
};
struct group *group_create(uint32_t api);
void group_destroy(struct group *g);
struct obj *obj_find(struct group *g, enum kind k, uint32_t name);
struct obj *obj_make(struct group *g, enum kind k, uint32_t name);
void obj_free(struct group *g, enum kind k, uint32_t name);

// ---- vertex arrays ----
enum { A_VERTEX = 16, A_NORMAL, A_COLOR, A_POINT_SIZE, A_MATRIX_INDEX, A_WEIGHT, A_TEXCOORD, A_COUNT = A_TEXCOORD + 8 };
struct array { const uint8_t *ptr; uint32_t stride, size, type, buffer, divisor; uint8_t norm, integer; };
struct vao {
    struct vao *next;
    uint32_t name;
    uint32_t enabled, client; // bit per array: enabled; pointer refers to client memory
    uint32_t elements;        // GL_ELEMENT_ARRAY_BUFFER
    struct array a[A_COUNT];
};

struct fbo { struct fbo *next; uint32_t name, att_name; uint8_t att_kind; }; // colour attachment 0
struct pixels { uint32_t align, row_length, image_height, skip_px, skip_rows, skip_images, buffer; };

#define UNITS 32
#define DIRTY_MAX 32
struct ctx {
    uint32_t id, api;
    struct group *g;
    uint32_t *blk;           // call block of the batch: 3 header words, then n record words
    uint32_t n;
    uint8_t *data;
    uint32_t ndata;
    uint8_t direct;          // the batch refers to application memory: submit before returning
    uint8_t logged;
    uint8_t scissor, restart;
    uint32_t err;            // error raised by this library
    uint32_t next[K_KINDS - K_GROUP_KINDS];

    struct vao vao0, *vao;
    struct fbo fbo0, *fbos, *draw_fbo, *read_fbo;
    struct surf *target;     // referenced surface behind draw_fbo, valid if target_known
    uint8_t target_known;
    uint32_t rb, program, tf, pipeline;
    uint32_t array_buffer, copy_read, copy_write, uniform_buffer, tf_buffer;
    struct pixels pack, unpack;
    uint32_t unit, client_unit;
    uint32_t tex2d[UNITS];
    uint32_t surf_units;     // units whose 2D texture is a surface
    struct surf *dirty[DIRTY_MAX];
    uint32_t ndirty;
    struct { uint32_t name, value; } params[16];
    uint32_t nparams;
};
struct ctx *ctx_create(struct group *g, uint32_t api);
void ctx_destroy(struct ctx *c);
uint32_t ctx_param_set(struct ctx *c, uint32_t name, uint32_t value);
uint32_t ctx_param_get(struct ctx *c, uint32_t name);

// ---- encoder ----
int n42_attach(void);
void n42_log(uint32_t level, const char *fmt, ...);
uint32_t n42_call(uint32_t cid, uint32_t op, uint32_t *w, uint32_t nargs, uint32_t *value);
void submit(struct ctx *c);
R ask(struct ctx *c, uint32_t op, uint32_t *w, uint32_t nargs); // 0 on failure
int ask_ok(struct ctx *c, uint32_t op, uint32_t *w, uint32_t nargs, uint32_t *value);
void put_slow(struct ctx *c, uint32_t *w, const void *p, uint32_t len);

static inline void fail(struct ctx *c, uint32_t e) { if (!c->err) c->err = e; }

static inline uint32_t *rec(struct ctx *c, uint32_t op, uint32_t nargs) {
    if (__builtin_expect(c->n + nargs + 1 > BATCH_WORDS, 0)) submit(c);
    uint32_t *w = c->blk + 3 + c->n;
    *w = op | (nargs + 1) << 16;
    c->n += nargs + 1;
    return w + 1;
}
static inline uint32_t room(uint32_t len) { return len > COPY_MAX ? 0 : (len + 7) & ~7u; }
// A record with one or two payloads. Reserves first: submitting between the words and the payload would send
// an unfinished record.

static inline uint32_t *rec_data(struct ctx *c, uint32_t op, uint32_t nargs, uint32_t bytes) {
    // `bytes` may be the sum of two payloads, each padded to 8
    if (c->ndata + (bytes > 2 * COPY_MAX ? 2 * COPY_MAX : bytes) + 16 > BATCH_DATA) submit(c);
    return rec(c, op, nargs);
}
static inline void put(struct ctx *c, uint32_t *w, const void *p, uint32_t len) {
    if (!p) { w[0] = w[1] = 0; return; }
    put_slow(c, w, p, len);
}
static inline void fin(struct ctx *c) { if (c->direct) submit(c); }
static inline uint32_t fbits(float f) { union { float f; uint32_t u; } v = {f}; return v.u; }

// ---- GL helpers ----
uint32_t count_bad(struct ctx *c);
static inline uint32_t count(struct ctx *c, uint32_t n, uint32_t size) { // n is a GLsizei
    if (n > MAX_CALL / size) return count_bad(c);
    return n * size;
}
static inline uint32_t len0(const void *s) { return s ? (uint32_t)strlen(s) : 0; }
uint32_t pcount(uint32_t pname); // number of values of a parameter
uint32_t *buffer_binding(struct ctx *c, uint32_t target);
struct obj *buffer_copy(struct ctx *c, uint32_t target, int contents);
void buffers_written(struct ctx *c, uint32_t target);
void prep_target(struct ctx *c); // before anything that writes to the draw framebuffer
void prep_draw(struct ctx *c);
void target_drop(struct ctx *c);
void tex_respecified(struct ctx *c, uint32_t target);
void storage_replaced(struct ctx *c, enum kind k, uint32_t name, struct surf *s); // takes over a reference
int window_acquire(struct ctx *c, struct obj *rb);
void window_free(struct window *w);
int get_local(struct ctx *c, uint32_t pname, uint32_t *v);
uint32_t name_new(struct ctx *c, enum kind k);
void name_seen(struct ctx *c, enum kind k, uint32_t name);

// ---- EAGL level, called by eagl.m ----
int tex_image_surface(struct ctx *c, IOSurfaceRef s, uint32_t target, uint32_t ifmt, uint32_t w, uint32_t h,
                      uint32_t fmt, uint32_t type, uint32_t plane, int invert);
int attach_image_formats(uint32_t target, uint32_t fourcc, uint32_t *ifmt, uint32_t *fmt, uint32_t *type);
int bind_window(struct ctx *c, struct native_window *native, uint32_t ifmt, int retained);
int present(struct ctx *c, uint32_t mode, double time);

// ---- dispatch.c ----
void dispatch_fill(struct priv *p);

#ifndef N42_TEST
static inline void **tsd(void) {
    uintptr_t p;
    __asm__("mrc p15, 0, %0, c13, c0, 3" : "=r"(p));
    return (void **)(p & ~3u);
}
static inline struct ctx *current(void) {
    struct priv *p = tsd()[GL_TSD_KEY];
    return p ? p->gli : 0;
}
#endif

#include "protos.h"
