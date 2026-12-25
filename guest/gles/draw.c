// Vertex arrays and draw calls. Client memory is sent per draw (protocol section 5).
#include "n42.h"

// ---- vertex array objects ----
R i_glBindVertexArray(struct ctx *x, uint32_t name) {
    rec(x, OP_glBindVertexArray, 1)[0] = name;
    name_seen(x, K_VAO, name);
    struct vao *v = &x->vao0;
    while (v && v->name != name) v = v->next;
    if (!v && (v = calloc(1, sizeof *v))) {
        v->name = name;
        for (unsigned i = 0; i < A_COUNT; i++) v->a[i].size = 4, v->a[i].type = 0x1406;
        v->next = x->vao0.next;
        x->vao0.next = v;
    }
    x->vao = v ? v : &x->vao0;
    return 0;
}
R i_glDeleteVertexArrays(struct ctx *x, uint32_t n, const void *names) {
    uint32_t len = count(x, n, 4);
    if (len == BAD_LEN || !names || !n) return 0;
    uint32_t *w = rec_data(x, OP_glDeleteVertexArrays, 3, len);
    w[0] = n;
    put(x, w + 1, names, len);
    fin(x);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t name = ((const uint32_t *)names)[i];
        for (struct vao *p = &x->vao0; name && p->next; p = p->next) {
            struct vao *v = p->next;
            if (v->name != name) continue;
            if (x->vao == v) x->vao = &x->vao0;
            p->next = v->next;
            free(v);
            break;
        }
    }
    return 0;
}

static void pointer(struct ctx *x, uint32_t i, uint32_t size, uint32_t type, uint32_t norm, uint32_t integer,
                    uint32_t stride, const void *p) {
    struct vao *v = x->vao;
    struct array *a = &v->a[i];
    a->ptr = p, a->size = size, a->type = type, a->stride = stride;
    a->norm = norm != 0, a->integer = (uint8_t)integer, a->buffer = x->array_buffer;
    if (a->buffer) v->client &= ~(1u << i);
    else v->client |= 1u << i;
}
static uint32_t offset_of(const void *p) { return (uint32_t)(uintptr_t)p; }

R i_glVertexAttribPointer(struct ctx *x, uint32_t i, uint32_t size, uint32_t type, uint32_t norm, uint32_t stride,
                          const void *p) {
    if (i >= 16 || (int32_t)stride < 0 || (size - 1 > 3 && size != GL_BGRA)) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    pointer(x, i, size, type, norm, 0, stride, p);
    if (!x->array_buffer) return 0;
    uint32_t *w = rec(x, OP_glVertexAttribPointer, 7);
    w[0] = i, w[1] = size, w[2] = type, w[3] = norm, w[4] = stride, w[5] = offset_of(p), w[6] = AT_OFFSET;
    return 0;
}
R i_glVertexAttribIPointer(struct ctx *x, uint32_t i, uint32_t size, uint32_t type, uint32_t stride, const void *p) {
    // The bridge has no integer client arrays. They need ES 3, which this device does not offer.
    if (i >= 16 || (int32_t)stride < 0 || size - 1 > 3 || (!x->array_buffer && p)) {
        fail(x, i >= 16 || (int32_t)stride < 0 || size - 1 > 3 ? GL_INVALID_VALUE : GL_INVALID_OPERATION);
        return 0;
    }
    pointer(x, i, size, type, 0, 1, stride, p);
    if (!x->array_buffer) return 0;
    uint32_t *w = rec(x, OP_glVertexAttribIPointer, 6);
    w[0] = i, w[1] = size, w[2] = type, w[3] = stride, w[4] = offset_of(p), w[5] = AT_OFFSET;
    return 0;
}
static R fixed(struct ctx *x, uint32_t op, uint32_t i, uint32_t size, uint32_t type, uint32_t stride, const void *p,
               int sized) {
    if ((int32_t)stride < 0) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    pointer(x, i, size, type, i == A_NORMAL || i == A_COLOR, 0, stride, p);
    if (!x->array_buffer) return 0;
    uint32_t *w = rec(x, op, sized ? 5 : 4);
    if (sized) *w++ = size;
    w[0] = type, w[1] = stride, w[2] = offset_of(p), w[3] = AT_OFFSET;
    return 0;
}
#define SIZED(fn, i) \
    R i_##fn(struct ctx *x, uint32_t size, uint32_t type, uint32_t stride, const void *p) { \
        return fixed(x, OP_##fn, i, size, type, stride, p, 1); }
#define UNSIZED(fn, i, size) \
    R i_##fn(struct ctx *x, uint32_t type, uint32_t stride, const void *p) { \
        return fixed(x, OP_##fn, i, size, type, stride, p, 0); }
SIZED(glVertexPointer, A_VERTEX)
SIZED(glColorPointer, A_COLOR)
SIZED(glTexCoordPointer, A_TEXCOORD + x->client_unit)
SIZED(glMatrixIndexPointerOES, A_MATRIX_INDEX)
SIZED(glWeightPointerOES, A_WEIGHT)
UNSIZED(glNormalPointer, A_NORMAL, 3)
UNSIZED(glPointSizePointerOES, A_POINT_SIZE, 1)

static R attrib_enable(struct ctx *x, uint32_t op, uint32_t arg, uint32_t i, int on) {
    if (i < A_COUNT) {
        if (on) x->vao->enabled |= 1u << i;
        else x->vao->enabled &= ~(1u << i);
    }
    rec(x, op, 1)[0] = arg;
    return 0;
}
R i_glEnableVertexAttribArray(struct ctx *x, uint32_t i) {
    return attrib_enable(x, OP_glEnableVertexAttribArray, i, i < 16 ? i : ~0u, 1);
}
R i_glDisableVertexAttribArray(struct ctx *x, uint32_t i) {
    return attrib_enable(x, OP_glDisableVertexAttribArray, i, i < 16 ? i : ~0u, 0);
}
static const uint16_t fixed_enum[] = {0x8074, 0x8075, 0x8076, 0x8b9c, 0x8844, 0x86ad, 0x8078}; // from A_VERTEX
static uint32_t fixed_index(struct ctx *x, uint32_t array) {
    for (uint32_t i = 0; i < 7; i++)
        if (fixed_enum[i] == array) return A_VERTEX + i + (array == 0x8078 ? x->client_unit : 0);
    return ~0u;
}
R i_glEnableClientState(struct ctx *x, uint32_t array) {
    return attrib_enable(x, OP_glEnableClientState, array, fixed_index(x, array), 1);
}
R i_glDisableClientState(struct ctx *x, uint32_t array) {
    return attrib_enable(x, OP_glDisableClientState, array, fixed_index(x, array), 0);
}
R i_glVertexAttribDivisor(struct ctx *x, uint32_t i, uint32_t divisor) {
    if (i < 16) x->vao->a[i].divisor = divisor;
    uint32_t *w = rec(x, OP_glVertexAttribDivisor, 2);
    w[0] = i, w[1] = divisor;
    return 0;
}

// ---- drawing ----
void prep_draw(struct ctx *x) {
    prep_target(x);
    for (uint32_t m = x->surf_units; m; m &= m - 1) {
        uint32_t u = (uint32_t)__builtin_ctz(m);
        os_unfair_lock_lock(&x->g->lock);
        struct obj *o = obj_find(x->g, K_TEX, x->tex2d[u]);
        os_unfair_lock_unlock(&x->g->lock);
        if (o && o->surf) surf_check_seed(x, o->surf);
        else x->surf_units &= ~(1u << u);
    }
}

static uint32_t element_size(const struct array *a) {
    uint32_t n = a->size == GL_BGRA ? 4 : a->size;
    switch (a->type) {
    case 0x1400: case 0x1401: return n;
    case 0x1402: case 0x1403: case 0x140b: case 0x8d61: return n * 2;
    case 0x8368: case 0x8d9f: return 4; // packed 2_10_10_10
    }
    return n * 4;
}

struct block { const uint8_t *lo, *hi; uint32_t stride, divisor, first, n; };

// Sends the client arrays in `need` for vertices first .. first + n - 1. Interleaved arrays share a block.
static int client_arrays(struct ctx *x, uint32_t need, uint32_t first, uint32_t n, uint32_t instances) {
    struct block b[16];
    uint8_t in[A_COUNT];
    uint32_t nb = 0;
    for (uint32_t m = need; m; m &= m - 1) {
        uint32_t i = (uint32_t)__builtin_ctz(m), k, size;
        const struct array *a = &x->vao->a[i];
        size = element_size(a);
        in[i] = 0xff;
        if (!a->ptr) continue;
        uint32_t stride = a->stride ? a->stride : size;
        const uint8_t *lo = a->ptr, *hi = lo + size;
        for (k = 0; k < nb; k++) {
            if (b[k].stride != stride || b[k].divisor != a->divisor) continue;
            const uint8_t *l = lo < b[k].lo ? lo : b[k].lo, *h = hi > b[k].hi ? hi : b[k].hi;
            if ((size_t)(h - l) > stride) continue;
            b[k].lo = l, b[k].hi = h;
            break;
        }
        if (k == nb) {
            if (nb == 16) return 0;
            b[nb++] = (struct block){lo, hi, stride, a->divisor, a->divisor ? 0 : first,
                                     a->divisor ? (instances + a->divisor - 1) / a->divisor : n};
        }
        in[i] = (uint8_t)k;
    }
    for (uint32_t k = 0; k < nb; k++) {
        uint64_t len = (uint64_t)(b[k].n - 1) * b[k].stride + (size_t)(b[k].hi - b[k].lo);
        if (!b[k].n) continue;
        if (len > MAX_CALL) {
            fail(x, GL_OUT_OF_MEMORY);
            submit(x); // earlier blocks may refer to application memory
            return 0;
        }
        uint32_t *w = rec_data(x, OP_n42ClientData, 5, (uint32_t)len);
        w[0] = k, w[1] = b[k].stride, w[2] = b[k].first;
        put(x, w + 3, b[k].lo + (size_t)b[k].first * b[k].stride, (uint32_t)len);
    }
    for (uint32_t m = need; m; m &= m - 1) {
        uint32_t i = (uint32_t)__builtin_ctz(m), k = in[i];
        const struct array *a = &x->vao->a[i];
        if (k == 0xff || !b[k].n) continue;
        uint32_t *w = rec(x, OP_n42ClientArray, 7), j = i - A_VERTEX;
        w[0] = i < A_VERTEX ? 0 : fixed_enum[j < 6 ? j : 6];
        w[1] = i < A_VERTEX ? i : i >= A_TEXCOORD ? i - A_TEXCOORD : 0;
        w[2] = a->size, w[3] = a->type, w[4] = a->norm, w[5] = k, w[6] = (uint32_t)(a->ptr - b[k].lo);
    }
    return 1;
}

static int buffer_is_mapped(struct ctx *x, uint32_t name) {
    os_unfair_lock_lock(&x->g->lock);
    struct obj *o = name ? obj_find(x->g, K_BUF, name) : 0;
    os_unfair_lock_unlock(&x->g->lock);
    return o && o->mapped;
}

// Common checks. Returns 0 if the draw must not happen.
static int draw_ok(struct ctx *x, uint32_t n, uint32_t instances, int elements) {
    if ((int32_t)n < 0 || (int32_t)instances < 0) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    if (__builtin_expect(x->g->nmapped, 0)) {
        int bad = elements && buffer_is_mapped(x, x->vao->elements);
        for (uint32_t m = x->vao->enabled & ~x->vao->client; m && !bad; m &= m - 1)
            bad = buffer_is_mapped(x, x->vao->a[__builtin_ctz(m)].buffer);
        if (bad) {
            fail(x, GL_INVALID_OPERATION);
            return 0;
        }
    }
    prep_draw(x);
    return 1;
}

static R draw_arrays(struct ctx *x, uint32_t mode_, uint32_t first, uint32_t n, uint32_t instances, int instanced) {
    if ((int32_t)first < 0) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    if (!draw_ok(x, n, instances, 0)) return 0;
    uint32_t need = x->vao->enabled & x->vao->client;
    if (need && n && instances && !client_arrays(x, need, first, n, instances)) return 0;
    uint32_t *w = rec(x, instanced ? OP_glDrawArraysInstanced : OP_glDrawArrays, 3 + (uint32_t)instanced);
    w[0] = mode_, w[1] = first, w[2] = n;
    if (instanced) w[3] = instances;
    fin(x);
    return 0;
}
R i_glDrawArrays(struct ctx *x, uint32_t mode_, uint32_t first, uint32_t n) {
    return draw_arrays(x, mode_, first, n, 1, 0);
}
R i_glDrawArraysInstanced(struct ctx *x, uint32_t mode_, uint32_t first, uint32_t n, uint32_t instances) {
    return draw_arrays(x, mode_, first, n, instances, 1);
}

static void index_range(const void *p, uint32_t n, uint32_t type, int restart, uint32_t *lo, uint32_t *hi) {
    uint32_t a = ~0u, b = 0;
#define SCAN(T, cut) for (uint32_t i = 0; i < n; i++) { \
        T v; \
        memcpy(&v, (const uint8_t *)p + i * sizeof(T), sizeof(T)); \
        if (restart && v == cut) continue; \
        if (v < a) a = v; \
        if (v > b) b = v; \
    }
    if (type == GL_UNSIGNED_BYTE) SCAN(uint8_t, 0xff)
    else if (type == GL_UNSIGNED_SHORT) SCAN(uint16_t, 0xffff)
    else SCAN(uint32_t, 0xffffffffu)
#undef SCAN
    *lo = a, *hi = b;
}

enum { PLAIN, INSTANCED, RANGE };
static R draw_elements(struct ctx *x, int form, uint32_t mode_, uint32_t start, uint32_t end, uint32_t n,
                       uint32_t type, const void *p, uint32_t instances) {
    uint32_t size = type == GL_UNSIGNED_BYTE ? 1 : type == GL_UNSIGNED_SHORT ? 2 : type == GL_UNSIGNED_INT ? 4 : 0;
    if (!size) {
        fail(x, GL_INVALID_ENUM);
        return 0;
    }
    if (!draw_ok(x, n, instances, 1)) return 0;
    uint32_t len = count(x, n, size), need = x->vao->enabled & x->vao->client, in_buffer = x->vao->elements;
    if (len == BAD_LEN || (!in_buffer && !p)) return 0;
    if (need && n && instances) {
        const void *src = p;
        uint32_t lo, hi;
        if (in_buffer) {
            struct obj *o = buffer_copy(x, GL_ELEMENT_ARRAY_BUFFER, 1);
            uint32_t at = offset_of(p);
            if (!o || at > o->size || len > o->size - at) {
                fail(x, GL_INVALID_OPERATION);
                return 0;
            }
            src = o->copy + at;
        }
        index_range(src, n, type, x->restart, &lo, &hi);
        if (lo > hi) return 0;
        if (hi - lo == ~0u || !client_arrays(x, need, lo, hi - lo + 1, instances)) return 0;
    }
    uint32_t op = form == INSTANCED ? OP_glDrawElementsInstanced : form == RANGE ? OP_glDrawRangeElements
                                                                                 : OP_glDrawElements;
    uint32_t *w = rec_data(x, op, form == RANGE ? 7 : form == INSTANCED ? 6 : 5, in_buffer ? 0 : len);
    *w++ = mode_;
    if (form == RANGE) *w++ = start, *w++ = end;
    w[0] = n, w[1] = type;
    if (in_buffer) w[2] = offset_of(p), w[3] = AT_OFFSET;
    else put(x, w + 2, p, len);
    if (form == INSTANCED) w[4] = instances;
    fin(x);
    return 0;
}
R i_glDrawElements(struct ctx *x, uint32_t mode_, uint32_t n, uint32_t type, const void *p) {
    return draw_elements(x, PLAIN, mode_, 0, 0, n, type, p, 1);
}
R i_glDrawElementsInstanced(struct ctx *x, uint32_t mode_, uint32_t n, uint32_t type, const void *p,
                            uint32_t instances) {
    return draw_elements(x, INSTANCED, mode_, 0, 0, n, type, p, instances);
}
R i_glDrawRangeElements(struct ctx *x, uint32_t mode_, uint32_t start, uint32_t end, uint32_t n, uint32_t type,
                        const void *p) {
    return draw_elements(x, RANGE, mode_, start, end, n, type, p, 1);
}
