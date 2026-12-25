// State queries: value counts, answers known in the guest, text results.
#include "n42.h"

uint32_t pcount(uint32_t p) {
    switch (p) {
    case 0xb02: case 0x8126 + 3: case 0x1204: return 3; // normal, distance attenuation, spot direction
    case 0xb12: case 0xb22: case 0xb70: case 0xd3a: case 0x846d: case 0x846e: return 2;
    case 0xb00: case 0xb03: case 0xb53: case 0xb66: case 0xba2: case 0xc10: case 0xc22: case 0xc23: case 0x8005:
    case 0x1200: case 0x1201: case 0x1202: case 0x1203: case 0x1600: case 0x1602: case 0x2201: case 0x1004:
    case 0x8b9d: return 4; // colours, boxes, light and material vectors, crop rectangle
    case 0xba6: case 0xba7: case 0xba8: case 0x898d: case 0x898e: case 0x898f: return 16; // matrices
    }
    return 1;
}
// Lists whose length is itself a query.
static uint32_t list_count(struct ctx *x, uint32_t p) {
    uint32_t q = p == 0x86a3 ? 0x86a2 : p == 0x8df8 ? 0x8df9 : p == 0x87ff ? 0x87fe : 0, n = 0;
    if (!q) return pcount(p);
    uint32_t w[6] = {0, 0, 0, q, ADDR(&n), 4};
    ask(x, OP_glGetIntegerv, w, 3);
    return n < 1024 ? n : 0;
}

static const struct array *array_of(struct ctx *x, uint32_t i) { return &x->vao->a[i]; }

// Values this library knows. Client arrays exist only here; bindings save a round trip.
int get_local(struct ctx *x, uint32_t p, uint32_t *v) {
    uint32_t tex = A_TEXCOORD + x->client_unit;
    switch (p) {
    case 0x84e0: *v = 0x84c0 + x->unit; return 1;
    case 0x84e1: *v = 0x84c0 + x->client_unit; return 1;
    case 0x8069: *v = x->tex2d[x->unit]; return 1;
    case 0x8b8d: *v = x->program; return 1;
    case 0x8ca6: *v = x->draw_fbo->name; return 1;
    case 0x8caa: *v = x->read_fbo->name; return 1;
    case 0x8ca7: *v = x->rb; return 1;
    case 0x85b5: *v = x->vao->name; return 1;
    case 0x8894: *v = x->array_buffer; return 1;
    case 0x8895: *v = x->vao->elements; return 1;
    case 0x8f36: *v = x->copy_read; return 1;
    case 0x8f37: *v = x->copy_write; return 1;
    case 0x88ed: *v = x->pack.buffer; return 1;
    case 0x88ef: *v = x->unpack.buffer; return 1;
    case 0xcf5: *v = x->unpack.align; return 1;
    case 0xd05: *v = x->pack.align; return 1;
    }
    static const struct { uint16_t name; uint8_t array, field; } q[] = {
        {0x807a, A_VERTEX, 0}, {0x807b, A_VERTEX, 1}, {0x807c, A_VERTEX, 2}, {0x8896, A_VERTEX, 3},
        {0x807e, A_NORMAL, 1}, {0x807f, A_NORMAL, 2}, {0x8897, A_NORMAL, 3},
        {0x8081, A_COLOR, 0}, {0x8082, A_COLOR, 1}, {0x8083, A_COLOR, 2}, {0x8898, A_COLOR, 3},
        {0x8088, A_TEXCOORD, 0}, {0x8089, A_TEXCOORD, 1}, {0x808a, A_TEXCOORD, 2}, {0x889a, A_TEXCOORD, 3},
        {0x898a, A_POINT_SIZE, 1}, {0x898b, A_POINT_SIZE, 2}, {0x8b9f, A_POINT_SIZE, 3},
        {0x8846, A_MATRIX_INDEX, 0}, {0x8847, A_MATRIX_INDEX, 1}, {0x8848, A_MATRIX_INDEX, 2}, {0x8b9e, A_MATRIX_INDEX, 3},
        {0x86ab, A_WEIGHT, 0}, {0x86a9, A_WEIGHT, 1}, {0x86aa, A_WEIGHT, 2}, {0x889e, A_WEIGHT, 3},
    };
    for (unsigned i = 0; i < sizeof q / sizeof *q; i++) {
        if (q[i].name != p) continue;
        const struct array *a = array_of(x, q[i].array == A_TEXCOORD ? tex : q[i].array);
        *v = q[i].field == 0 ? a->size : q[i].field == 1 ? a->type : q[i].field == 2 ? a->stride : a->buffer;
        return 1;
    }
    return 0;
}

static R get(struct ctx *x, uint32_t op, uint32_t p, void *out, uint32_t size) {
    uint32_t len = list_count(x, p) * size;
    if (!out || !len) return 0;
    uint32_t w[6] = {0, 0, 0, p, ADDR(out), len};
    return ask(x, op, w, 3);
}
R i_glGetIntegerv(struct ctx *x, uint32_t p, void *out) {
    uint32_t v;
    if (!out || !get_local(x, p, &v)) return get(x, OP_glGetIntegerv, p, out, 4);
    *(uint32_t *)out = v;
    return 0;
}
R i_glGetFloatv(struct ctx *x, uint32_t p, void *out) {
    uint32_t v;
    if (!out || !get_local(x, p, &v)) return get(x, OP_glGetFloatv, p, out, 4);
    *(float *)out = (float)v;
    return 0;
}
R i_glGetFixedv(struct ctx *x, uint32_t p, void *out) {
    uint32_t v;
    if (!out || !get_local(x, p, &v)) return get(x, OP_glGetFixedv, p, out, 4);
    *(uint32_t *)out = v > 0x7fff ? 0x7fffffff : v << 16;
    return 0;
}
R i_glGetBooleanv(struct ctx *x, uint32_t p, void *out) {
    uint32_t v;
    if (!out || !get_local(x, p, &v)) return get(x, OP_glGetBooleanv, p, out, 1);
    *(uint8_t *)out = v != 0;
    return 0;
}
R i_glGetInteger64v(struct ctx *x, uint32_t p, void *out) {
    uint32_t v;
    if (!out || !get_local(x, p, &v)) return get(x, OP_glGetInteger64v, p, out, 8);
    *(uint64_t *)out = v;
    return 0;
}

R i_glGetPointerv(struct ctx *x, uint32_t p, void *out) {
    static const struct { uint16_t name; uint8_t array; } q[] = {
        {0x808e, A_VERTEX}, {0x808f, A_NORMAL}, {0x8090, A_COLOR}, {0x8092, A_TEXCOORD},
        {0x898c, A_POINT_SIZE}, {0x8849, A_MATRIX_INDEX}, {0x86ac, A_WEIGHT},
    };
    for (unsigned i = 0; out && i < sizeof q / sizeof *q; i++)
        if (q[i].name == p) {
            *(const void **)out = array_of(x, q[i].array + (q[i].array == A_TEXCOORD ? x->client_unit : 0))->ptr;
            return 0;
        }
    fail(x, GL_INVALID_ENUM);
    return 0;
}

// ---- generic vertex attributes ----
static int attrib_local(struct ctx *x, uint32_t i, uint32_t p, uint32_t *v) {
    if (i >= 16) return 0;
    const struct array *a = array_of(x, i);
    switch (p) {
    case 0x8622: *v = x->vao->enabled >> i & 1; return 1;
    case 0x8623: *v = a->size; return 1;
    case 0x8624: *v = a->stride; return 1;
    case 0x8625: *v = a->type; return 1;
    case 0x886a: *v = a->norm; return 1;
    case 0x889f: *v = a->buffer; return 1;
    case 0x88fd: *v = a->integer; return 1;
    case 0x88fe: *v = a->divisor; return 1;
    }
    return 0;
}
static R get_attrib(struct ctx *x, uint32_t op, uint32_t i, uint32_t p, void *out) {
    uint32_t w[7] = {0, 0, 0, i, p, ADDR(out), p == 0x8626 /* current value */ ? 16 : 4};
    return ask(x, op, w, 4);
}
#define GET_ATTRIB(fn, T) \
    R i_##fn(struct ctx *x, uint32_t i, uint32_t p, void *out) { \
        uint32_t v; \
        if (!out) return 0; \
        if (!attrib_local(x, i, p, &v)) return get_attrib(x, OP_##fn, i, p, out); \
        *(T *)out = (T)v; \
        return 0; }
GET_ATTRIB(glGetVertexAttribiv, uint32_t)
GET_ATTRIB(glGetVertexAttribfv, float)
GET_ATTRIB(glGetVertexAttribIiv, uint32_t)
GET_ATTRIB(glGetVertexAttribIuiv, uint32_t)
R i_glGetVertexAttribPointerv(struct ctx *x, uint32_t i, uint32_t p, void *out) {
    if (p != 0x8645) fail(x, GL_INVALID_ENUM);
    else if (i >= 16) fail(x, GL_INVALID_VALUE);
    else if (out) *(const void **)out = array_of(x, i)->ptr;
    return 0;
}

// ---- errors and strings ----
R i_glGetError(struct ctx *x) {
    submit(x); // a refused record is an error too
    uint32_t e = x->err, w[3];
    x->err = 0;
    return e ? e : ask(x, OP_glGetError, w, 0);
}

static os_lock string_lock;
// Strings live as long as the process, as applications keep the pointers.
static R string(struct ctx *x, char **slot, uint32_t op, uint32_t name, uint32_t index) {
    enum { MAX = 16384 };
    if (*slot) return (R)*slot;
    char *t = malloc(MAX);
    if (!t) return 0;
    uint32_t w[7] = {0, 0, 0, name}, n = 4, len;
    if (op == OP_glGetStringi) w[n++] = index;
    w[n] = ADDR(t), w[n + 1] = MAX - 1;
    if (ask_ok(x, op, w, n - 1, &len) && len && len < MAX) {
        t[len] = 0;
        char *s = strdup(t);
        os_unfair_lock_lock(&string_lock);
        if (!*slot) *slot = s, s = 0;
        os_unfair_lock_unlock(&string_lock);
        free(s);
    }
    free(t);
    return (R)*slot;
}
R i_glGetString(struct ctx *x, uint32_t name) {
    static char *s[4][5];
    uint32_t i = name == 0x8b8c ? 4 : name - 0x1f00;
    if (i > 4 || (i == 4 && name != 0x8b8c) || x->api > 3) {
        fail(x, GL_INVALID_ENUM);
        return 0;
    }
    return string(x, &s[x->api][i], OP_glGetString, name, 0);
}
R i_glGetStringi(struct ctx *x, uint32_t name, uint32_t index) {
    static char *s[256];
    if (name != 0x1f03 || index >= 256) {
        fail(x, name != 0x1f03 ? GL_INVALID_ENUM : GL_INVALID_VALUE);
        return 0;
    }
    return string(x, &s[index], OP_glGetStringi, name, index);
}

// Queries that return text: arguments, capacity, then length, optional values and text. The text goes through
// a copy because the host returns the whole capacity, while GL writes only the text.
static R text(struct ctx *x, uint32_t op, const uint32_t *args, uint32_t nargs, uint32_t cap, void *length,
              void *v1, void *v2, uint32_t values, void *out) {
    if ((int32_t)cap < 0) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    if (cap > 1u << 20) cap = 1u << 20;
    if (!cap || !out) {
        // the length is still wanted; ask with a one byte buffer
        cap = 1, out = 0;
    }
    uint32_t w[16] = {0}, n = 3, got = 0;
    uint8_t *t = calloc(1, cap);
    if (!t) return 0;
    for (uint32_t i = 0; i < nargs; i++) w[n++] = args[i];
    w[n++] = cap;
    w[n++] = ADDR(&got), w[n++] = 4;
    if (values) {
        w[n++] = v1 ? ADDR(v1) : 0, w[n++] = v1 ? 4 : 0;
        w[n++] = v2 ? ADDR(v2) : 0, w[n++] = v2 ? 4 : 0;
    }
    w[n++] = ADDR(t), w[n++] = cap;
    if (ask_ok(x, op, w, n - 3, 0)) {
        if (got >= cap) got = cap - 1;
        if (out) {
            memcpy(out, t, got);
            ((char *)out)[got] = 0;
        }
        if (length) *(uint32_t *)length = got;
    }
    free(t);
    return 0;
}
#define TEXT(fn) \
    R i_##fn(struct ctx *x, uint32_t name, uint32_t cap, void *len, void *out) { \
        return text(x, OP_##fn, &name, 1, cap, len, 0, 0, 0, out); }
TEXT(glGetProgramInfoLog)
TEXT(glGetShaderInfoLog)
TEXT(glGetShaderSource)
TEXT(glGetProgramPipelineInfoLogEXT)
#define ACTIVE(fn) \
    R i_##fn(struct ctx *x, uint32_t p, uint32_t i, uint32_t cap, void *len, void *size, void *type, void *out) { \
        uint32_t a[2] = {p, i}; \
        return text(x, OP_##fn, a, 2, cap, len, size, type, 1, out); }
ACTIVE(glGetActiveAttrib)
ACTIVE(glGetActiveUniform)
ACTIVE(glGetTransformFeedbackVarying)
R i_glGetActiveUniformBlockName(struct ctx *x, uint32_t p, uint32_t i, uint32_t cap, void *len, void *out) {
    uint32_t a[2] = {p, i};
    return text(x, OP_glGetActiveUniformBlockName, a, 2, cap, len, 0, 0, 0, out);
}
R i_glGetObjectLabelEXT(struct ctx *x, uint32_t type, uint32_t name, uint32_t cap, void *len, void *out) {
    uint32_t a[2] = {type, name};
    return text(x, OP_glGetObjectLabelEXT, a, 2, cap, len, 0, 0, 0, out);
}

R i_glGetAttachedShaders(struct ctx *x, uint32_t p, uint32_t cap, void *n, void *out) {
    uint32_t s[16] = {0}, got = 0, max = cap < 16 ? cap : 16;
    if ((int32_t)cap < 0) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    uint32_t w[9] = {0, 0, 0, p, max, ADDR(&got), 4, ADDR(s), max * 4};
    if (!ask_ok(x, OP_glGetAttachedShaders, w, 6, 0)) return 0;
    if (got > max) got = max;
    if (out) memcpy(out, s, got * 4);
    if (n) *(uint32_t *)n = got;
    return 0;
}
R i_glGetProgramBinary(struct ctx *x, uint32_t p, uint32_t cap, void *length, void *format, void *out) {
    uint32_t len = count(x, cap, 1), got = 0;
    if (len == BAD_LEN || !out || !format) return 0;
    uint32_t w[11] = {0, 0, 0, p, cap, ADDR(&got), 4, ADDR(format), 4, ADDR(out), len};
    ask(x, OP_glGetProgramBinary, w, 8);
    if (length) *(uint32_t *)length = got;
    return 0;
}
R i_glGetSynciv(struct ctx *x, uint32_t name, uint32_t pname, uint32_t cap, void *length, void *out) {
    uint32_t got = 0, w[10] = {0, 0, 0, name, pname, cap, ADDR(&got), 4, ADDR(out), 4};
    if (!cap || !out) return 0;
    ask(x, OP_glGetSynciv, w, 7);
    if (length) *(uint32_t *)length = got;
    return 0;
}
R i_glGetActiveUniformBlockiv(struct ctx *x, uint32_t p, uint32_t i, uint32_t pname, void *out) {
    uint32_t n = 1;
    if (!out) return 0;
    if (pname == 0x8a43 /* indices */) {
        uint32_t w[8] = {0, 0, 0, p, i, 0x8a42, ADDR(&n), 4};
        ask(x, OP_glGetActiveUniformBlockiv, w, 5);
        if (n > 4096) return 0;
    }
    if (!n) return 0;
    uint32_t w[8] = {0, 0, 0, p, i, pname, ADDR(out), n * 4};
    return ask(x, OP_glGetActiveUniformBlockiv, w, 5);
}

// ---- uniform values ----
static uint32_t uniform_words(uint32_t type) {
    switch (type) {
    case 0x8b50: case 0x8b53: case 0x8b57: case 0x8dc6: return 2;
    case 0x8b51: case 0x8b54: case 0x8b58: case 0x8dc7: return 3;
    case 0x8b52: case 0x8b55: case 0x8b59: case 0x8dc8: case 0x8b5a: return 4;
    case 0x8b65: case 0x8b67: return 6;
    case 0x8b66: case 0x8b69: return 8;
    case 0x8b5b: return 9;
    case 0x8b68: case 0x8b6a: return 12;
    case 0x8b5c: return 16;
    }
    return 1;
}
// The host copies exactly the size it is told, so the type behind a location has to be found first.
static uint32_t location_words(struct ctx *x, uint32_t p, uint32_t location) {
    uint32_t n = 0;
    char name[256];
    i_glGetProgramiv(x, p, 0x8b86 /* active uniforms */, &n);
    for (uint32_t i = 0; i < n && i < 4096; i++) {
        uint32_t len = 0, size = 0, type = 0;
        i_glGetActiveUniform(x, p, i, sizeof name - 12, &len, &size, &type, name);
        if (!len) continue;
        if (i_glGetUniformLocation(x, p, name) == location) return uniform_words(type);
        if (name[len - 1] == ']') while (len && name[--len] != '[') {}
        for (uint32_t e = 1; e < size && e < 1024; e++) {
            char digits[12], *d = digits + sizeof digits, *q = name + len;
            *--d = 0, *--d = ']';
            for (uint32_t v = e; v; v /= 10) *--d = (char)('0' + v % 10);
            *--d = '[';
            memcpy(q, d, (size_t)(digits + sizeof digits - d));
            if (i_glGetUniformLocation(x, p, name) == location) return uniform_words(type);
        }
    }
    return 0;
}
static R get_uniform(struct ctx *x, uint32_t op, uint32_t p, uint32_t location, void *out) {
    uint32_t n = out ? location_words(x, p, location) : 0;
    if (!n) {
        fail(x, GL_INVALID_OPERATION);
        return 0;
    }
    uint32_t w[7] = {0, 0, 0, p, location, ADDR(out), n * 4};
    return ask(x, op, w, 4);
}
R i_glGetUniformfv(struct ctx *x, uint32_t p, uint32_t l, void *out) { return get_uniform(x, OP_glGetUniformfv, p, l, out); }
R i_glGetUniformiv(struct ctx *x, uint32_t p, uint32_t l, void *out) { return get_uniform(x, OP_glGetUniformiv, p, l, out); }
R i_glGetUniformuiv(struct ctx *x, uint32_t p, uint32_t l, void *out) { return get_uniform(x, OP_glGetUniformuiv, p, l, out); }
