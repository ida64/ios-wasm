// The dispatch table that system frameworks read directly, and the GLC* functions that edit it.
//
// Layout (struct priv). QuartzCore, CoreImage and CoreVideo call -getMacroContextPrivate and use the result as
// {context, table...}, calling table[n](context, args...). The stock entry points in the shared cache, which
// other cached images reach through direct branches, do the same with the struct in thread-specific slot 30.
//
// Which slot belongs to which function is not published. The stock entry points know, so each of them is
// called once with a table of probe functions that return their own index. The stock library stays mapped as
// part of the shared cache when this one replaces it, and its symbol table gives the addresses. Nothing here
// depends on the build of the system.
#include "n42.h"

static R invalid(struct ctx *c) {
    fail(c, GL_INVALID_OPERATION);
    return 0;
}

#ifndef N42_TEST
static const struct entry *find_entry(const char *name) {
    uint32_t lo = 0, hi = NGL;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        int d = strcmp(name, entries[mid].name);
        if (!d) return &entries[mid];
        if (d < 0) hi = mid;
        else lo = mid + 1;
    }
    return 0;
}

extern const uint8_t n42_probe[];
#define PROBE(i) ((void *)(((uintptr_t)n42_probe & ~1u) + 8 * (i) + 1))
typedef uint32_t (*stock_fn)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t, uint32_t, uint32_t);

struct cache_header { char magic[16]; uint32_t map_off, map_count, image_off, image_count; };
struct cache_map { uint64_t address, size, file_off; uint32_t max, init; };
struct cache_image { uint64_t address, mtime, inode; uint32_t path_off, pad; };
struct nlist { uint32_t name; uint8_t type, sect; uint16_t desc; uint32_t value; };

struct image { uintptr_t slide; const struct nlist *syms; uint32_t nsyms; const char *strings; };

static int stock_image(struct image *out) {
    const void *(*range)(size_t *) = (const void *(*)(size_t *))dlsym((void *)-2, "_dyld_get_shared_cache_range");
    size_t len = 0;
    const uint8_t *base = range ? range(&len) : 0;
    const struct cache_header *h = (const void *)base;
    if (!base || len < 0x1000 || memcmp(h->magic, "dyld_v1", 7)) return 0;
    const struct cache_map *map = (const void *)(base + h->map_off);
    const struct cache_image *img = (const void *)(base + h->image_off);
    uint32_t text = (uint32_t)map[0].address;
    for (uint32_t i = 0; i < h->image_count; i++) {
        if (strcmp((const char *)base + img[i].path_off, "/System/Library/Frameworks/OpenGLES.framework/OpenGLES"))
            continue;
        const uint32_t *mh = (const void *)(base + ((uint32_t)img[i].address - text));
        const uint32_t *lc = mh + 7, *symtab = 0;
        uint32_t linkedit = 0;
        for (uint32_t n = mh[4]; n; n--, lc = (const void *)((const uint8_t *)lc + lc[1])) {
            if (lc[0] == 2) symtab = lc;
            if (lc[0] == 1 && !strcmp((const char *)(lc + 2), "__LINKEDIT")) linkedit = lc[6] - lc[8];
        }
        if (!symtab || !linkedit) return 0;
        out->slide = (uintptr_t)base - text;
        const uint8_t *file = (const uint8_t *)(uintptr_t)linkedit + out->slide; // address of file offset 0
        out->syms = (const void *)(file + symtab[2]);
        out->nsyms = symtab[3];
        out->strings = (const char *)file + symtab[4];
        return 1;
    }
    return 0;
}

static uint32_t learn_slots(void **table) {
    struct image im;
    struct priv *p;
    uint32_t known = 0;
    if (!stock_image(&im) || !(p = calloc(1, sizeof *p))) return 0;
    for (uint32_t i = 0; i < TABLE_SLOTS; i++) p->table[i] = PROBE(i);
    void **slot = &tsd()[GL_TSD_KEY], *before = *slot;
    *slot = p;
    for (uint32_t i = 0; i < im.nsyms; i++) {
        const struct nlist *s = &im.syms[i];
        const char *name = im.strings + s->name;
        if (s->type & 0xe0 || (s->type & 0xe) != 0xe) continue; // not defined in a section
        const struct entry *e = name[0] == '_' && name[1] == 'g' && name[2] == 'l' ? find_entry(name + 1) : 0;
        if (!e) continue;
        const uint32_t x = ~0u;
        stock_fn f = (stock_fn)(s->value + im.slide + (s->desc >> 3 & 1)); // N_ARM_THUMB_DEF
        uint32_t n = f(x, x, x, x, x, x, x, x, x, x, x, x);
        if (n >= TABLE_SLOTS) continue;
        table[n] = e->fn;
        known++;
    }
    *slot = before;
    free(p);
    return known;
}
#endif

static void *master[TABLE_SLOTS];
static os_lock master_lock;
static int master_ready;

void dispatch_fill(struct priv *p) {
    os_unfair_lock_lock(&master_lock);
    if (!master_ready) {
        master_ready = 1;
        for (uint32_t i = 0; i < TABLE_SLOTS; i++) master[i] = (void *)invalid;
#ifndef N42_TEST
        uint32_t known = learn_slots(master);
        if (known != NGL) n42_log(1, "dispatch table: %u of %u entry points placed", known, (uint32_t)NGL);
#endif
    }
    os_unfair_lock_unlock(&master_lock);
    memcpy(p->table, master, sizeof master);
}

// ---- replacing table entries, used by profiling tools ----
// The exported gl* functions of this library do not go through the table, so replacements take effect for the
// callers described above only.
#ifndef N42_TEST
struct priv *eagl_priv(void *context); // eagl.m

EXPORT void **GLCFrontDispatch(void *c) { return eagl_priv(c)->table; }
EXPORT void **GLCBackDispatch(void *c) { return eagl_priv(c)->saved; }
EXPORT struct ctx *GLIContextFromEAGLContext(void *c) { return eagl_priv(c)->gli; }

EXPORT void GLCSelectDispatchFunction(void *c, void *fn, uint32_t slot) {
    struct priv *p = eagl_priv(c);
    if (slot >= TABLE_SLOTS) return;
    if (!p->saved[slot]) p->saved[slot] = p->table[slot];
    p->table[slot] = fn;
}
EXPORT void GLCSelectDispatchBounded(void *c, void *const *fns, uint32_t n) {
    for (uint32_t i = 0; i < n && i < TABLE_SLOTS; i++) GLCSelectDispatchFunction(c, fns[i], i);
}
EXPORT void GLCRestoreDispatchFunction(void *c, uint32_t slot) {
    struct priv *p = eagl_priv(c);
    if (slot >= TABLE_SLOTS || !p->saved[slot]) return;
    p->table[slot] = p->saved[slot];
    p->saved[slot] = 0;
}
EXPORT void GLCRestoreDispatch(void *c) {
    for (uint32_t i = 0; i < TABLE_SLOTS; i++) GLCRestoreDispatchFunction(c, i);
}
EXPORT uint32_t GLCSetCompilationPerformanceCallback(void *callback) {
    (void)callback;
    return 0; // the stock function does nothing either
}
enum { PARAM_PROFILER = 0x7aa };
EXPORT uint32_t GLCSetProfilerStorage(struct ctx *c, uint32_t v) { return ctx_param_set(c, PARAM_PROFILER, v); }
EXPORT uint32_t GLCGetProfilerStorage(struct ctx *c, uint32_t *v) {
    *v = ctx_param_get(c, PARAM_PROFILER);
    return 0;
}
#endif
