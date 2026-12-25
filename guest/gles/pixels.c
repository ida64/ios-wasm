// Image uploads and readbacks: sizes in client memory, and splitting of images above the call limit.
#include "n42.h"

static uint32_t components(uint32_t format) {
    switch (format) {
    case 0x1901: case 0x1902: case 0x1903: case 0x1906: case 0x1909: case 0x8d94: return 1;
    case 0x190a: case 0x8227: case 0x8228: return 2;
    case 0x1907: case 0x8d98: case 0x80e0: return 3;
    case 0x1908: case 0x80e1: case 0x8d99: return 4;
    }
    return 0;
}
// Bytes per pixel, 0 if unknown.
static uint32_t pixel_size(uint32_t format, uint32_t type) {
    switch (type) {
    case 0x8033: case 0x8034: case 0x8363: case 0x8365: case 0x8366: case 0x85ba: case 0x85bb: return 2;
    case 0x8035: case 0x8036: case 0x8367: case 0x8368: case 0x84fa: case 0x8c3b: case 0x8c3e: return 4;
    case 0x8dad: return 8;
    case 0x1400: case 0x1401: return components(format);
    case 0x1402: case 0x1403: case 0x140b: case 0x8d61: return components(format) * 2;
    case 0x1404: case 0x1405: case 0x1406: return components(format) * 4;
    }
    return 0;
}

struct layout { uint32_t bpp; uint64_t row, image, skip; };
static struct layout layout(const struct pixels *p, uint32_t bpp, uint32_t w, uint32_t h, int volume) {
    struct layout l = {bpp, 0, 0, 0};
    l.row = ((uint64_t)(p->row_length ? p->row_length : w) * bpp + p->align - 1) & ~(uint64_t)(p->align - 1);
    l.image = l.row * (volume && p->image_height ? p->image_height : h);
    l.skip = (uint64_t)p->skip_px * bpp + p->skip_rows * l.row + (volume ? p->skip_images * l.image : 0);
    return l;
}
// Bytes from the client's pointer to the end of the last pixel.
static uint64_t extent(const struct layout *l, uint32_t w, uint32_t h, uint32_t d) {
    return l->skip + (d - 1) * l->image + (h - 1) * l->row + (uint64_t)w * l->bpp;
}

// Rows that fit in one call after the first one, which needs `first` bytes.
static uint32_t rows_per_call(const struct layout *l, uint64_t first) {
    return l->row > MAX_CALL ? 1 : (MAX_CALL - (uint32_t)first) / (uint32_t)l->row + 1;
}

R i_glPixelStorei(struct ctx *x, uint32_t pname, uint32_t v) {
    uint32_t *w = rec(x, OP_glPixelStorei, 2);
    w[0] = pname, w[1] = v;
    if ((int32_t)v < 0) return 0;
    int aligned = v == 1 || v == 2 || v == 4 || v == 8;
    switch (pname) {
    case 0xcf5: if (aligned) x->unpack.align = v; break;
    case 0xcf2: x->unpack.row_length = v; break;
    case 0x806e: x->unpack.image_height = v; break;
    case 0xcf4: x->unpack.skip_px = v; break;
    case 0xcf3: x->unpack.skip_rows = v; break;
    case 0x806d: x->unpack.skip_images = v; break;
    case 0xd05: if (aligned) x->pack.align = v; break;
    case 0xd02: x->pack.row_length = v; break;
    case 0xd04: x->pack.skip_px = v; break;
    case 0xd03: x->pack.skip_rows = v; break;
    }
    return 0;
}

// Checks an upload. Returns 0: nothing to do; 1: one call; 2: split. A pixel buffer offset counts as one call.
static int upload(struct ctx *x, uint32_t w, uint32_t h, uint32_t d, uint32_t format, uint32_t type, const void *p,
                  int volume, struct layout *l, uint32_t *len) {
    *len = 0;
    if ((int32_t)w < 0 || (int32_t)h < 0 || (int32_t)d < 0) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    if (x->unpack.buffer) {
        *len = AT_OFFSET;
        return 1;
    }
    if (!p || !w || !h || !d) return 1;
    uint32_t bpp = pixel_size(format, type);
    if (!bpp) {
        fail(x, GL_INVALID_ENUM);
        return 0;
    }
    if (w > 16384 || h > 16384 || d > 16384) {
        fail(x, GL_INVALID_VALUE);
        return 0;
    }
    *l = layout(&x->unpack, bpp, w, h, volume);
    uint64_t n = extent(l, w, h, d);
    if (n > MAX_CALL) return 2;
    *len = (uint32_t)n;
    return 1;
}
static void put_image(struct ctx *x, uint32_t *w, const void *p, uint32_t len) {
    if (len == AT_OFFSET) w[0] = (uint32_t)(uintptr_t)p, w[1] = AT_OFFSET;
    else if (!len) w[0] = w[1] = 0;
    else put(x, w, p, len);
}

static void sub2d(struct ctx *x, uint32_t t, uint32_t level, uint32_t xo, uint32_t yo, uint32_t w, uint32_t h,
                  uint32_t format, uint32_t type, const void *p, uint32_t len) {
    uint32_t *a = rec_data(x, OP_glTexSubImage2D, 10, len == AT_OFFSET ? 0 : len);
    a[0] = t, a[1] = level, a[2] = xo, a[3] = yo, a[4] = w, a[5] = h, a[6] = format, a[7] = type;
    put_image(x, a + 8, p, len);
    fin(x);
}
// Sends an image that is too large for one call as bands of rows. The host applies GL_UNPACK_SKIP_* to every
// band, so the pointer only moves by whole rows.
static void bands2d(struct ctx *x, uint32_t t, uint32_t level, uint32_t xo, uint32_t yo, uint32_t w, uint32_t h,
                    uint32_t format, uint32_t type, const uint8_t *p, const struct layout *l) {
    uint64_t fixed = l->skip + (uint64_t)w * l->bpp;
    if (fixed > MAX_CALL) {
        fail(x, GL_OUT_OF_MEMORY);
        return;
    }
    uint32_t rows = rows_per_call(l, fixed);
    for (uint32_t y = 0; y < h; y += rows) {
        uint32_t n = h - y < rows ? h - y : rows;
        sub2d(x, t, level, xo, yo + y, w, n, format, type, p + y * l->row, (uint32_t)extent(l, w, n, 1));
    }
}

R i_glTexImage2D(struct ctx *x, uint32_t t, uint32_t level, uint32_t ifmt, uint32_t w, uint32_t h, uint32_t border,
                 uint32_t format, uint32_t type, const void *p) {
    struct layout l;
    uint32_t len;
    int k = upload(x, w, h, 1, format, type, p, 0, &l, &len);
    if (!k) return 0;
    uint32_t *a = rec_data(x, OP_glTexImage2D, 10, len == AT_OFFSET ? 0 : len);
    a[0] = t, a[1] = level, a[2] = ifmt, a[3] = w, a[4] = h, a[5] = border, a[6] = format, a[7] = type;
    put_image(x, a + 8, p, len);
    fin(x);
    if (k == 2) bands2d(x, t, level, 0, 0, w, h, format, type, p, &l);
    if (!level) tex_respecified(x, t);
    return 0;
}
R i_glTexSubImage2D(struct ctx *x, uint32_t t, uint32_t level, uint32_t xo, uint32_t yo, uint32_t w, uint32_t h,
                    uint32_t format, uint32_t type, const void *p) {
    struct layout l;
    uint32_t len;
    if (!p && !x->unpack.buffer) return 0;
    int k = upload(x, w, h, 1, format, type, p, 0, &l, &len);
    if (k == 1) sub2d(x, t, level, xo, yo, w, h, format, type, p, len);
    else if (k == 2) bands2d(x, t, level, xo, yo, w, h, format, type, p, &l);
    return 0;
}

static void sub3d(struct ctx *x, uint32_t t, uint32_t level, uint32_t xo, uint32_t yo, uint32_t zo, uint32_t w,
                  uint32_t h, uint32_t d, uint32_t format, uint32_t type, const void *p, uint32_t len) {
    uint32_t *a = rec_data(x, OP_glTexSubImage3D, 12, len == AT_OFFSET ? 0 : len);
    a[0] = t, a[1] = level, a[2] = xo, a[3] = yo, a[4] = zo, a[5] = w, a[6] = h, a[7] = d, a[8] = format, a[9] = type;
    put_image(x, a + 10, p, len);
    fin(x);
}
static void slices3d(struct ctx *x, uint32_t t, uint32_t level, uint32_t xo, uint32_t yo, uint32_t zo, uint32_t w,
                     uint32_t h, uint32_t d, uint32_t format, uint32_t type, const uint8_t *p, const struct layout *l) {
    uint64_t one = extent(l, w, h, 1);
    if (one > MAX_CALL) {
        fail(x, GL_OUT_OF_MEMORY);
        return;
    }
    for (uint32_t z = 0; z < d; z++) sub3d(x, t, level, xo, yo, zo + z, w, h, 1, format, type, p + z * l->image, (uint32_t)one);
}
R i_glTexImage3D(struct ctx *x, uint32_t t, uint32_t level, uint32_t ifmt, uint32_t w, uint32_t h, uint32_t d,
                 uint32_t border, uint32_t format, uint32_t type, const void *p) {
    struct layout l;
    uint32_t len;
    int k = upload(x, w, h, d, format, type, p, 1, &l, &len);
    if (!k) return 0;
    uint32_t *a = rec_data(x, OP_glTexImage3D, 11, len == AT_OFFSET ? 0 : len);
    a[0] = t, a[1] = level, a[2] = ifmt, a[3] = w, a[4] = h, a[5] = d, a[6] = border, a[7] = format, a[8] = type;
    put_image(x, a + 9, p, len);
    fin(x);
    if (k == 2) slices3d(x, t, level, 0, 0, 0, w, h, d, format, type, p, &l);
    return 0;
}
R i_glTexSubImage3D(struct ctx *x, uint32_t t, uint32_t level, uint32_t xo, uint32_t yo, uint32_t zo, uint32_t w,
                    uint32_t h, uint32_t d, uint32_t format, uint32_t type, const void *p) {
    struct layout l;
    uint32_t len;
    if (!p && !x->unpack.buffer) return 0;
    int k = upload(x, w, h, d, format, type, p, 1, &l, &len);
    if (k == 1) sub3d(x, t, level, xo, yo, zo, w, h, d, format, type, p, len);
    else if (k == 2) slices3d(x, t, level, xo, yo, zo, w, h, d, format, type, p, &l);
    return 0;
}

R i_glReadPixels(struct ctx *x, uint32_t x0, uint32_t y0, uint32_t w, uint32_t h, uint32_t format, uint32_t type,
                 void *out) {
    prep_target(x);
    if (x->pack.buffer) {
        buffers_written(x, GL_PIXEL_PACK_BUFFER);
        uint32_t a[11] = {0, 0, 0, x0, y0, w, h, format, type, (uint32_t)(uintptr_t)out, AT_OFFSET};
        return ask(x, OP_glReadPixels, a, 8);
    }
    uint32_t bpp = pixel_size(format, type);
    if ((int32_t)w < 0 || (int32_t)h < 0 || !bpp) {
        fail(x, bpp ? GL_INVALID_VALUE : GL_INVALID_ENUM);
        return 0;
    }
    if (!w || !h || !out) return 0;
    struct layout l = layout(&x->pack, bpp, w, h, 0);
    uint64_t fixed = l.skip + (uint64_t)w * bpp;
    if (w > 16384 || h > 16384 || fixed > MAX_CALL) {
        fail(x, GL_OUT_OF_MEMORY);
        return 0;
    }
    uint32_t rows = rows_per_call(&l, fixed);
    // The host returns whole ranges. If GL would leave bytes between the rows alone, go through a copy.
    int gaps = l.skip || l.row != (uint64_t)w * bpp;
    uint8_t *to = out;
    for (uint32_t y = 0; y < h; y += rows, to += rows * l.row) {
        uint32_t n = h - y < rows ? h - y : rows, len = (uint32_t)extent(&l, w, n, 1);
        uint8_t *buf = gaps ? malloc(len) : to;
        if (!buf) {
            fail(x, GL_OUT_OF_MEMORY);
            return 0;
        }
        uint32_t a[11] = {0, 0, 0, x0, y0 + y, w, n, format, type, ADDR(buf), len};
        int ok = ask_ok(x, OP_glReadPixels, a, 8, 0);
        if (gaps) {
            for (uint32_t r = 0; ok && r < n; r++)
                memcpy(to + l.skip + r * l.row, buf + l.skip + r * l.row, (size_t)w * bpp);
            free(buf);
        }
        if (!ok) return 0;
    }
    return 0;
}

R i_glGetTexImage(struct ctx *x, uint32_t t, uint32_t level, uint32_t format, uint32_t type, void *out) {
    uint32_t size[2] = {0, 0}, bpp = pixel_size(format, type);
    if (!bpp || !out) {
        if (!bpp) fail(x, GL_INVALID_ENUM);
        return 0;
    }
    for (uint32_t i = 0; i < 2; i++) i_glGetTexLevelParameteriv(x, t, level, 0x1000 + i, &size[i]);
    if (!size[0] || !size[1] || size[0] > 16384 || size[1] > 16384) return 0;
    struct layout l = layout(&x->pack, bpp, size[0], size[1], 0);
    uint64_t len = extent(&l, size[0], size[1], 1);
    if (len > MAX_CALL) {
        fail(x, GL_OUT_OF_MEMORY);
        return 0;
    }
    uint32_t a[9] = {0, 0, 0, t, level, format, type, ADDR(out), (uint32_t)len};
    return ask(x, OP_glGetTexImage, a, 6);
}
