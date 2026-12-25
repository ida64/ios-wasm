// Host-side tests of the guest library's encoder: a stand-in for the bridge decodes every call by the rules of
// docs/gles-protocol.md with the argument letters of ops.txt, and records what it saw.
#include "n42.h"

static int checks, failures;
#define CHECK(e) do { checks++; if (!(e)) { failures++; printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #e); } } while (0)

// ---- operations ----
static struct { char name[64], sig[24]; int mode; } ops[NOPS]; // mode: first letter
static void load_ops(const char *path) {
    FILE *f = fopen(path, "r");
    char mode[16];
    int n = 0;
    if (!f) exit(2);
    while (n < NOPS && fscanf(f, "%63s %23s %15s", ops[n].name, ops[n].sig, mode) == 3) {
        ops[n].mode = !strcmp(mode, "async") ? 'a' : !strcmp(mode, "sync") ? 's' : mode[0];
        if (ops[n].sig[0] == '-') ops[n].sig[0] = 0;
        n++;
    }
    fclose(f);
    CHECK(n == NOPS);
}
static uint32_t op_words(uint32_t op) {
    uint32_t n = 0;
    for (const char *s = ops[op].sig; *s; s++) n += strchr("<>h", *s) ? 2 : 1;
    return n;
}

// ---- 32-bit addresses ----
#define SEEN (1u << 20)
static const void *seen[SEEN];
static uint32_t slot_of(uint32_t a) { // linear probing; one entry per 32-bit address, the newest pointer wins
    uint32_t i = a * 2654435761u >> 12;
    while (seen[i] && (uint32_t)(uintptr_t)seen[i] != a) i = (i + 1) % SEEN;
    return i;
}
uint32_t n42_addr(const void *p) {
    if (p) seen[slot_of((uint32_t)(uintptr_t)p)] = p;
    return (uint32_t)(uintptr_t)p;
}
static void *resolve(uint32_t a) {
    const void *p = seen[slot_of(a)];
    if (p) return (void *)p;
    printf("unknown guest address %08x\n", a);
    abort();
}

// ---- the bridge ----
struct call { uint32_t op, cid, n, w[16]; uint8_t *in; uint32_t in_len; int hvc; };
static struct call calls[60000];
static uint32_t ncalls, nhvc, nbatch, again, reject_op = ~0u, reject_status, next_id = 100, answer;
static uint8_t *answer_data;
static uint32_t answer_len;
static uint32_t refuse; // status for every call, as on a host without a renderer
static void *cookie;

static void reset(void) {
    for (uint32_t i = 0; i < ncalls; i++) free(calls[i].in), calls[i].in = 0;
    ncalls = nhvc = nbatch = 0;
}
static void record(uint32_t op, uint32_t cid, const uint32_t *w, uint32_t n) {
    uint32_t total_in = 0, k = 0;
    CHECK(op < NOPS && n == op_words(op) && n <= 16);
    if (ncalls == sizeof calls / sizeof *calls) abort();
    struct call *c = &calls[ncalls++];
    *c = (struct call){.op = op, .cid = cid, .n = n, .hvc = (int)nhvc};
    memcpy(c->w, w, n * 4);
    for (const char *s = ops[op].sig; *s; s++) {
        if (*s == '<' || *s == '>') {
            uint32_t a = w[k], len = w[k + 1];
            if (len != AT_OFFSET && a) {
                uint8_t *p = resolve(a);
                CHECK(len <= MAX_CALL);
                if (*s == '<') {
                    c->in = realloc(c->in, total_in + len + 1);
                    memcpy(c->in + total_in, p, len); // the sanitizer checks the length
                    total_in += len;
                } else if (answer_data) {
                    memcpy(p, answer_data, len < answer_len ? len : answer_len);
                } else {
                    memset(p, 0, len);
                }
            } else if (len != AT_OFFSET) {
                CHECK(!len);
            }
        }
        k += strchr("<>h", *s) ? 2 : 1;
    }
    c->in_len = total_in;
}
uint32_t n42_hvc(uint32_t op, uint32_t *b, uint32_t words) {
    CHECK(op < NOPS && words >= 3 && words <= 65536 && !((uintptr_t)b & 3));
    nhvc++;
    if (op == OP_n42Attach) cookie = resolve(b[3]);
    if (refuse) return refuse;
    if (op != OP_n42Batch) {
        CHECK(ops[op].mode == 's' || ops[op].mode == 'h' || !strncmp(ops[op].name, "n42", 3));
        if (again) return again--, b[1] = 7, ST_AGAIN;
        record(op, b[0], b + 3, words - 3);
        b[2] = answer;
        if (op == OP_n42ContextCreate || op == OP_n42SharegroupCreate || op == OP_n42SurfaceCreate || op == OP_n42Attach)
            b[2] = next_id++;
        return ST_DONE;
    }
    nbatch++;
    uint32_t n = words - 3, at = b[2];
    CHECK(n && n <= BATCH_WORDS);
    while (at < n) {
        uint32_t o = b[3 + at] & 0xffff, len = b[3 + at] >> 16;
        CHECK(o < NOPS && ops[o].mode == 'a' && len == op_words(o) + 1 && len <= n - at);
        if (o == reject_op) return b[2] = at, reject_op = ~0u, reject_status;
        record(o, b[0], b + 4 + at, len - 1);
        at += len;
        b[2] = at;
        if (again && at < n) return again--, b[1] = 9, ST_AGAIN;
    }
    return ST_DONE;
}
static uint32_t find_from(uint32_t op, uint32_t i) {
    while (i < ncalls && calls[i].op != op) i++;
    return i;
}
static struct call *find(uint32_t op) {
    static struct call none;
    uint32_t i = find_from(op, 0);
    return i < ncalls ? &calls[i] : &none;
}
static uint32_t times(uint32_t op) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < ncalls; i++) n += calls[i].op == op;
    return n;
}

// ---- system functions ----
struct __IOSurface { uint32_t id, seed, w, h, bpr, format; int retained, display; uint8_t *base; };
uint32_t IOSurfaceGetID(IOSurfaceRef s) { return s->id; }
uint32_t IOSurfaceGetSeed(IOSurfaceRef s) { return s->seed; }
uint32_t IOSurfaceGetPixelFormat(IOSurfaceRef s) { return s->format; }
size_t IOSurfaceGetPlaneCount(IOSurfaceRef s) { return s->format == 0x34323066 ? 2 : 0; }
size_t IOSurfaceGetWidth(IOSurfaceRef s) { return s->w; }
size_t IOSurfaceGetHeight(IOSurfaceRef s) { return s->h; }
size_t IOSurfaceGetBytesPerRow(IOSurfaceRef s) { return s->bpr; }
size_t IOSurfaceGetBytesPerElement(IOSurfaceRef s) { return s->bpr / s->w; }
size_t IOSurfaceGetElementWidth(IOSurfaceRef s) { return (void)s, 1; }
size_t IOSurfaceGetElementHeight(IOSurfaceRef s) { return (void)s, 1; }
void *IOSurfaceGetBaseAddress(IOSurfaceRef s) { return s->base; }
size_t IOSurfaceGetWidthOfPlane(IOSurfaceRef s, size_t p) { return p ? s->w / 2 : s->w; }
size_t IOSurfaceGetHeightOfPlane(IOSurfaceRef s, size_t p) { return p ? s->h / 2 : s->h; }
size_t IOSurfaceGetBytesPerRowOfPlane(IOSurfaceRef s, size_t p) { return (void)p, s->w; }
size_t IOSurfaceGetBytesPerElementOfPlane(IOSurfaceRef s, size_t p) { return (void)s, p ? 2 : 1; }
size_t IOSurfaceGetElementWidthOfPlane(IOSurfaceRef s, size_t p) { return (void)s, (void)p, 1; }
size_t IOSurfaceGetElementHeightOfPlane(IOSurfaceRef s, size_t p) { return (void)s, (void)p, 1; }
void *IOSurfaceGetBaseAddressOfPlane(IOSurfaceRef s, size_t p) { return s->base + (p ? s->w * s->h : 0); }
const void *CFRetain(const void *s) { return ((IOSurfaceRef)s)->retained++, s; }
void CFRelease(const void *s) { ((IOSurfaceRef)s)->retained--; }
int surface_is_display(IOSurfaceRef s) { return s->display; }

static struct __IOSurface *surface(uint32_t id, uint32_t w, uint32_t h, uint32_t format) {
    struct __IOSurface *s = calloc(1, sizeof *s);
    *s = (struct __IOSurface){.id = id, .seed = 1, .w = w, .h = h, .bpr = w * 4, .format = format, .base = calloc(h, w * 4)};
    return s;
}

// A layer with `free_buffers` buffers left to hand out.
static struct layer {
    struct native_window win;
    struct { void *context; int (*created)(void *, IOSurfaceRef); void (*destroyed)(void *, IOSurfaceRef);
             uint32_t (*layout)(void *, uint32_t, uint32_t, uint32_t); } cb;
    struct __IOSurface *buf[3], *cur;
    int next, free_buffers, attached, swaps, known[3];
    uint32_t mode, fourcc;
    double time;
} layer;
static int l_attach(struct native_window *n, uint32_t cc, const void *cb) {
    struct layer *l = (void *)n;
    memcpy(&l->cb, cb, sizeof l->cb);
    l->fourcc = cc;
    return ++l->attached;
}
static void l_detach(struct native_window *n) { ((struct layer *)n)->attached--; }
static IOSurfaceRef l_begin(struct native_window *n) {
    struct layer *l = (void *)n;
    if (!l->free_buffers) return 0;
    l->free_buffers--;
    int i = l->next++ % 3;
    l->cur = l->buf[i];
    if (!l->known[i]++) CHECK(l->cb.created(l->cb.context, l->cur) == 1);
    return l->cur;
}
static int l_swap(struct native_window *n, uint32_t mode, double time) {
    struct layer *l = (void *)n;
    if (!l->cur) return 0;
    l->cur = 0, l->mode = mode, l->time = time;
    return ++l->swaps;
}
static uint32_t l_props(struct native_window *n) { return ((struct layer *)n)->cb.layout(((struct layer *)n)->cb.context, 64, 32, 0xff); }

// ---- tests ----
static int mapped(void *p) {
    uint8_t c;
    vm_size_t n = 0;
    return vm_read_overwrite(mach_task_self(), (vm_address_t)p, 1, (vm_address_t)&c, &n) == KERN_SUCCESS;
}
static void test_refused(void) {
    refuse = ST_NO_RESOURCES;
    for (uint32_t i = 1; i <= 3; i++) {
        CHECK(!group_create(2) && nhvc == i); // one call each time, nothing logged
        CHECK(cookie && !mapped(cookie));
    }
    refuse = 0;
    nhvc = 0;
}
static struct ctx *A, *B;

static void test_batching(void) {
    reset();
    i_glClearColor(A, 1.0f, 0.5f, 0, 1.0f);
    i_glClear(A, 0x4000);
    CHECK(nhvc == 0);
    i_glFlush(A);
    CHECK(nhvc == 1 && ncalls == 3 && calls[0].op == OP_glClearColor && calls[0].w[0] == 0x3f800000 && calls[0].w[1] == 0x3f000000);
    CHECK(calls[1].op == OP_glClear && calls[2].op == OP_glFlush && calls[0].cid == A->id);

    // small client data is copied, so the application may change it at once
    reset();
    float v[4] = {1, 2, 3, 4};
    i_glUniform4fv(A, 5, 1, v);
    v[0] = 9;
    submit(A);
    CHECK(ncalls == 1 && calls[0].in_len == 16 && ((float *)calls[0].in)[0] == 1);

    // large data goes out before the call returns
    reset();
    float *big = calloc(1024, 64);
    i_glUniformMatrix4fv(A, 1, 1024, 0, big);
    CHECK(ncalls == 1 && calls[0].in_len == 65536 && !A->n && !A->direct);
    free(big);

    // nothing is lost when the batch fills up
    reset();
    for (uint32_t i = 0; i < 20000; i++) i_glUniform1i(A, i, 7);
    for (uint32_t i = 0; i < 2000; i++) i_glVertexAttrib4fv(A, i, v);
    submit(A);
    CHECK(ncalls == 22000 && nbatch > 5);
    int order = 1;
    for (uint32_t i = 0; i < 22000; i++) order &= calls[i].w[0] == (i < 20000 ? i : i - 20000);
    CHECK(order);

    // partial progress, and a refused record in the middle
    reset();
    for (uint32_t i = 0; i < 10; i++) i_glEnable(A, 0xb00 + i);
    again = 4;
    submit(A);
    CHECK(ncalls == 10 && nhvc == 5);
    reset();
    i_glEnable(A, 1), i_glUniform1i(A, 2, 3), i_glEnable(A, 4), i_glEnable(A, 5);
    reject_op = OP_glUniform1i, reject_status = 0xfffffffe;
    A->logged = 1;
    submit(A);
    CHECK(ncalls == 3 && calls[1].w[0] == 4 && calls[2].w[0] == 5);
    CHECK(i_glGetError(A) == GL_INVALID_OPERATION);
    answer = 0;
    CHECK(i_glGetError(A) == 0);

    // bad counts never reach the host
    reset();
    i_glUniform4fv(A, 0, (uint32_t)-1, v);
    i_glDeleteTextures(A, (uint32_t)-5, v);
    submit(A);
    CHECK(!ncalls && i_glGetError(A) == GL_INVALID_VALUE);

    // synchronous calls send the batch first and survive "again"
    reset();
    i_glClear(A, 1);
    again = 3, answer = 42;
    CHECK(i_glGetUniformLocation(A, 3, "name") == 42);
    CHECK(ncalls == 2 && calls[1].in_len == 4 && !memcmp(calls[1].in, "name", 4));
    answer = 0;
}

static void test_names(void) {
    uint32_t a[3], b[2], f[1], g[1];
    i_glGenTextures(A, 3, a);
    i_glGenTextures(B, 2, b); // same sharegroup
    CHECK(a[0] && a[1] != a[0] && b[0] != a[0] && b[0] != a[1] && b[0] != a[2] && b[1] != b[0]);
    i_glBindTexture(A, GL_TEXTURE_2D, a[2] + 50);
    i_glGenTextures(A, 1, a);
    CHECK(a[0] == b[1] + 0 + (a[0] - b[1]) && a[0] > a[2] + 50);
    i_glGenFramebuffers(A, 1, f), i_glGenFramebuffers(B, 1, g);
    CHECK(f[0] == g[0]); // per context
    uint32_t s = (uint32_t)i_glCreateShader(A, 0x8b31), p = (uint32_t)i_glCreateProgram(A);
    CHECK(!(s & 1) && p & 1 && s && s != p);
    submit(A), submit(B), reset();
    i_glDeleteShader(A, s), i_glDeleteShader(A, p); // one dispatch slot for both
    submit(A);
    CHECK(calls[0].op == OP_glDeleteShader && calls[1].op == OP_glDeleteProgram);
    const char *src[] = {"void ", "main(){}XX", ""};
    int32_t len[] = {-1, 8, 0};
    reset();
    i_glShaderSource(A, 8, 3, src, len);
    submit(A);
    CHECK(calls[0].in_len == 13 && !memcmp(calls[0].in, "void main(){}", 13));
}

static void test_arrays(void) {
    struct { float pos[2]; uint8_t colour[4]; float tex[2]; } v[40];
    memset(v, 0, sizeof v);
    for (int i = 0; i < 40; i++) v[i].pos[0] = (float)i;
    submit(A), reset();
    i_glBindBuffer(A, GL_ARRAY_BUFFER, 0);
    i_glVertexAttribPointer(A, 0, 2, 0x1406, 0, sizeof v[0], v[0].pos);
    i_glVertexAttribPointer(A, 1, 4, 0x1401, 1, sizeof v[0], v[0].colour);
    i_glVertexAttribPointer(A, 2, 2, 0x1406, 0, sizeof v[0], v[0].tex);
    for (uint32_t i = 0; i < 3; i++) i_glEnableVertexAttribArray(A, i);
    submit(A);
    CHECK(!times(OP_glVertexAttribPointer)); // client pointers stay in the guest
    reset();
    i_glDrawArrays(A, 5, 3, 4);
    submit(A);
    struct call *d = find(OP_n42ClientData), *arr = find(OP_n42ClientArray);
    CHECK(times(OP_n42ClientData) == 1 && times(OP_n42ClientArray) == 3 && calls[ncalls - 1].op == OP_glDrawArrays);
    CHECK(d->w[1] == sizeof v[0] && d->w[2] == 3 && d->in_len == 4 * sizeof v[0] && *(float *)d->in == 3);
    CHECK(arr[1].w[1] == 1 && arr[1].w[2] == 4 && arr[1].w[3] == 0x1401 && arr[1].w[4] == 1 && arr[1].w[6] == 8);

    // elements: only the vertices that are used
    uint16_t idx[] = {7, 9, 8, 9, 7, 8};
    reset();
    i_glDrawElements(A, 4, 6, GL_UNSIGNED_SHORT, idx);
    submit(A);
    d = find(OP_n42ClientData);
    CHECK(d->w[2] == 7 && d->in_len == 3 * sizeof v[0]);
    d = find(OP_glDrawElements);
    CHECK(d->w[1] == 6 && d->w[4] == 12 && !memcmp(d->in, idx, 12));

    // indices in a buffer, attributes in client memory: the index buffer is read once
    i_glBindBuffer(A, GL_ELEMENT_ARRAY_BUFFER, 77);
    uint32_t size = 12;
    answer_data = (uint8_t *)&size, answer_len = 4;
    CHECK(buffer_copy(A, GL_ELEMENT_ARRAY_BUFFER, 0));
    answer_data = (uint8_t *)idx, answer_len = 12;
    reset();
    i_glDrawElements(A, 4, 4, GL_UNSIGNED_SHORT, (void *)4);
    i_glDrawElements(A, 4, 4, GL_UNSIGNED_SHORT, (void *)4);
    submit(A);
    CHECK(times(OP_n42ReadBuffer) == 1);
    d = find(OP_glDrawElements);
    CHECK(d->w[2] == GL_UNSIGNED_SHORT && d->w[3] == 4 && d->w[4] == AT_OFFSET);
    CHECK(find(OP_n42ClientData)->w[2] == 7);
    i_glDrawElements(A, 4, 6, GL_UNSIGNED_SHORT, (void *)4); // past the end
    CHECK(i_glGetError(A) == GL_INVALID_OPERATION);
    answer_data = 0;
    i_glBindBuffer(A, GL_ELEMENT_ARRAY_BUFFER, 0);

    // instanced attributes use their own range; a null pointer is skipped
    i_glVertexAttribDivisor(A, 1, 2);
    i_glVertexAttribPointer(A, 2, 2, 0x1406, 0, 0, 0);
    submit(A), reset();
    i_glDrawArraysInstanced(A, 4, 10, 3, 5);
    submit(A);
    CHECK(times(OP_n42ClientData) == 2 && times(OP_n42ClientArray) == 2);
    d = find(OP_n42ClientData);
    CHECK(d[0].w[2] == 10 && d[1].w[2] == 0 && d[1].in_len == 2 * sizeof v[0] + 4);

    // queries see the client state
    int32_t q = 0;
    void *ptr = 0;
    i_glGetVertexAttribiv(A, 0, 0x8624, &q);
    i_glGetVertexAttribPointerv(A, 0, 0x8645, &ptr);
    CHECK(q == sizeof v[0] && ptr == v);

    // buffer attributes are sent as offsets, and vertex array objects keep the two kinds apart
    uint32_t vao;
    i_glGenVertexArrays(A, 1, &vao);
    i_glBindVertexArray(A, vao);
    i_glBindBuffer(A, GL_ARRAY_BUFFER, 78);
    i_glVertexAttribPointer(A, 0, 3, 0x1406, 0, 12, (void *)24);
    i_glEnableVertexAttribArray(A, 0);
    submit(A), reset();
    i_glDrawArrays(A, 4, 0, 3);
    i_glBindVertexArray(A, 0);
    submit(A);
    CHECK(!times(OP_n42ClientData));
    i_glDeleteVertexArrays(A, 1, &vao);
    for (uint32_t i = 0; i < 3; i++) i_glDisableVertexAttribArray(A, i);
    i_glBindBuffer(A, GL_ARRAY_BUFFER, 0);
    i_glDrawArrays(A, 4, 0, (uint32_t)-1);
    CHECK(i_glGetError(A) == GL_INVALID_VALUE);

    // fixed-function arrays
    submit(B), reset();
    i_glVertexPointer(B, 2, 0x1406, sizeof v[0], v[0].pos);
    i_glClientActiveTexture(B, 0x84c1);
    i_glTexCoordPointer(B, 2, 0x1406, sizeof v[0], v[0].tex);
    i_glEnableClientState(B, 0x8074), i_glEnableClientState(B, 0x8078);
    i_glDrawArrays(B, 4, 0, 3);
    submit(B);
    arr = find(OP_n42ClientArray);
    CHECK(times(OP_n42ClientData) == 1 && arr[0].w[0] == 0x8074 && arr[1].w[0] == 0x8078 && arr[1].w[1] == 1 && arr[1].w[6] == 12);
    i_glDisableClientState(B, 0x8074), i_glDisableClientState(B, 0x8078);
}

static void test_buffers(void) {
    uint8_t data[64];
    uint32_t size = 64;
    memset(data, 5, sizeof data);
    i_glBindBuffer(A, GL_ARRAY_BUFFER, 90);
    submit(A), reset();
    answer_data = (uint8_t *)&size, answer_len = 4;
    CHECK(buffer_copy(A, GL_ARRAY_BUFFER, 0));
    answer_data = data, answer_len = 64;
    uint8_t *p = (uint8_t *)i_glMapBufferOES(A, GL_ARRAY_BUFFER, 0x88b9);
    CHECK(p && p[63] == 5 && times(OP_n42ReadBuffer) == 1); // unwritten bytes must survive
    answer_data = 0;
    CHECK(!i_glMapBufferOES(A, GL_ARRAY_BUFFER, 0x88b9) && i_glGetError(A) == GL_INVALID_OPERATION);
    i_glVertexAttribPointer(A, 0, 1, 0x1401, 0, 0, 0);
    i_glEnableVertexAttribArray(A, 0);
    i_glDrawArrays(A, 0, 0, 1);
    CHECK(i_glGetError(A) == GL_INVALID_OPERATION);
    i_glDisableVertexAttribArray(A, 0);
    p[3] = 6;
    submit(A), reset();
    CHECK(i_glUnmapBuffer(A, GL_ARRAY_BUFFER) == 1);
    submit(A);
    CHECK(ncalls == 1 && calls[0].op == OP_glBufferSubData && calls[0].in_len == 64 && calls[0].in[3] == 6);

    reset();
    i_glBufferData(A, GL_ARRAY_BUFFER, 32, 0, 0x88e8);
    p = (uint8_t *)i_glMapBufferRange(A, GL_ARRAY_BUFFER, 8, 16, 2 | 16);
    memset(p, 9, 16);
    i_glFlushMappedBufferRange(A, GL_ARRAY_BUFFER, 4, 8);
    CHECK(i_glUnmapBuffer(A, GL_ARRAY_BUFFER) == 1);
    submit(A);
    struct call *s = find(OP_glBufferSubData);
    CHECK(!times(OP_n42ReadBuffer) && times(OP_glBufferSubData) == 1 && s->w[1] == 12 && s->w[2] == 8 && s->in[0] == 9);
    CHECK(!i_glMapBufferRange(A, GL_ARRAY_BUFFER, 20, 16, 2) && i_glGetError(A) == GL_INVALID_VALUE);

    // more than one call can carry
    uint32_t big = 20u << 20;
    uint8_t *b = calloc(1, big);
    b[big - 1] = 3;
    reset();
    i_glBindBuffer(A, GL_ARRAY_BUFFER, 91);
    i_glBufferData(A, GL_ARRAY_BUFFER, big, b, 0x88e4);
    CHECK(find(OP_glBufferData)->w[1] == big && !find(OP_glBufferData)->in_len && times(OP_glBufferSubData) == 3);
    s = &calls[ncalls - 1];
    CHECK(s->w[1] == 16u << 20 && s->in_len == 4u << 20 && s->in[s->in_len - 1] == 3 && !A->n);
    free(b);
    uint32_t names[] = {90, 91};
    i_glDeleteBuffers(A, 2, names);
    CHECK(!A->array_buffer);
    submit(A);
}

static void test_pixels(void) {
    uint8_t *img = malloc(3 * 5 + 5 * 16);
    reset();
    i_glTexImage2D(A, GL_TEXTURE_2D, 0, 0x1907, 5, 5, 0, 0x1907, 0x1401, img);
    i_glPixelStorei(A, 0xcf5, 1);
    i_glTexSubImage2D(A, GL_TEXTURE_2D, 0, 0, 0, 5, 5, 0x1907, 0x1401, img);
    submit(A);
    CHECK(calls[0].in_len == 4 * 16 + 15 && calls[2].in_len == 75);
    i_glPixelStorei(A, 0xcf5, 4);
    submit(A), reset();
    i_glTexImage2D(A, GL_TEXTURE_2D, 0, 0x1908, 4096, 4096, 0, 0x1908, 0x1401, 0);
    submit(A);
    CHECK(ncalls == 1 && !calls[0].in_len);
    uint8_t *big = calloc(4096 * 4, 4096);
    reset();
    i_glTexImage2D(A, GL_TEXTURE_2D, 0, 0x1908, 4096, 4096, 0, 0x1908, 0x1401, big);
    CHECK(times(OP_glTexImage2D) == 1 && times(OP_glTexSubImage2D) == 8);
    uint32_t rows = 0;
    for (uint32_t i = 1; i < ncalls; i++) {
        CHECK(calls[i].w[3] == rows);
        rows += calls[i].w[5];
    }
    CHECK(rows == 4096);
    free(big);
    i_glTexImage2D(A, GL_TEXTURE_2D, 0, 0x1908, 4, 4, 0, 0x1234, 0x1401, img);
    CHECK(i_glGetError(A) == GL_INVALID_ENUM);
    free(img);

    // reading leaves the padding between rows alone
    uint8_t out[4 * 8];
    memset(out, 0xee, sizeof out);
    i_glReadPixels(A, 0, 0, 5, 4, 0x1906, 0x1401, out);
    CHECK(out[4] == 0 && out[5] == 0xee && out[8] == 0 && out[28] == 0 && out[29] == 0xee);
}

static void test_queries(void) {
    int32_t v[17];
    memset(v, 0xff, sizeof v);
    i_glGetIntegerv(A, 0xba2, v);
    CHECK(v[3] == 0 && v[4] == -1);
    submit(A), reset();
    i_glBindRenderbuffer(A, GL_RENDERBUFFER, 12);
    i_glGetIntegerv(A, 0x8ca7, v);
    CHECK(v[0] == 12 && !nhvc);
    answer = 5, answer_data = (uint8_t *)"Hello", answer_len = 5;
    const char *s = (const char *)i_glGetString(A, 0x1f01);
    CHECK(s && !strcmp(s, "Hello"));
    reset();
    CHECK((const char *)i_glGetString(B, 0x1f01) == s && !nhvc);
    answer = 0, answer_data = 0;
    char log[8] = "zzzzzzz";
    uint32_t len = 9;
    i_glGetShaderInfoLog(A, 2, 8, &len, log);
    CHECK(len == 0 && log[0] == 0 && log[1] == 'z');
}

static void test_surfaces(void) {
    struct __IOSurface *s = surface(500, 64, 32, 0x42475241), *yuv = surface(501, 16, 16, 0x34323066);
    uint32_t t[2], fbo;
    i_glGenTextures(A, 2, t);
    i_glBindTexture(A, GL_TEXTURE_2D, t[0]);
    submit(A), reset();
    CHECK(tex_image_surface(A, s, GL_TEXTURE_2D, 0x1908, 64, 32, GL_BGRA, 0x8367, 0, 0));
    struct call *c = find(OP_n42SurfaceCreate);
    CHECK(c->w[0] == 500 && c->w[3] == 64 * 4 * 32 && c->w[4] == 64 && c->w[5] == 32 && c->w[6] == 256 && c->w[8] == 4);
    CHECK(s->retained == 1);
    CHECK(tex_image_surface(B, s, GL_TEXTURE_2D, 0x1908, 64, 32, GL_BGRA, 0x8367, 0, 0) == 0); // nothing bound in B
    submit(A);
    CHECK(find(OP_n42TexImageSurface)->w[7] == 0 && times(OP_n42SurfaceCreate) == 1);

    reset();
    i_glDrawArrays(A, 4, 0, 3);
    submit(A);
    CHECK(!times(OP_n42SurfaceInvalidate));
    s->seed = 2;
    i_glDrawArrays(A, 4, 0, 3);
    i_glDrawArrays(A, 4, 0, 3);
    submit(A);
    CHECK(times(OP_n42SurfaceInvalidate) == 1 && find(OP_n42SurfaceInvalidate)->w[1] == 2);

    // rendering to it: flush makes it readable by the CPU
    i_glGenFramebuffers(A, 1, &fbo);
    i_glBindTexture(A, GL_TEXTURE_2D, 0);
    i_glBindFramebuffer(A, GL_FRAMEBUFFER, fbo);
    i_glFramebufferTexture2D(A, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t[0], 0);
    submit(A), reset();
    i_glClear(A, 0x4000);
    i_glFlush(A);
    CHECK(times(OP_n42SurfaceSync) == 1);
    i_glFlush(A);
    CHECK(times(OP_n42SurfaceSync) == 1);
    reset();
    i_glClear(A, 0x4000);
    i_glFenceSync(A, 0x9117, 0);
    submit(A);
    uint32_t f = find_from(OP_n42SurfaceFlush, 0);
    CHECK(calls[f].w[1] == 1 && find_from(OP_glClear, 0) < f && f < find_from(OP_glFenceSync, 0));

    // the last reference goes only after the batch that still names the surface
    reset();
    i_glDeleteTextures(A, 1, t);
    CHECK(find_from(OP_glDeleteTextures, 0) < find_from(OP_n42SurfaceDestroy, 0) && times(OP_n42SurfaceDestroy) == 1);
    CHECK(s->retained == 0 && !A->g->nsurf);

    // planes
    i_glBindTexture(A, GL_TEXTURE_2D, t[1]);
    reset();
    CHECK(tex_image_surface(A, yuv, GL_TEXTURE_2D, 0x8227, 8, 8, 0x8227, 0x1401, 1, 0));
    c = find(OP_n42SurfaceCreate);
    CHECK(c->w[1] == 1 && c->w[4] == 8 && c->w[8] == 2);
    CHECK(!tex_image_surface(A, yuv, GL_TEXTURE_2D, 0x1909, 8, 8, 0x1909, 0x1401, 2, 0));
    i_glTexImage2D(A, GL_TEXTURE_2D, 0, 0x1908, 1, 1, 0, 0x1908, 0x1401, 0); // new storage lets go of it
    CHECK(yuv->retained == 0);
    i_glDeleteTextures(A, 1, t + 1);
    submit(A);
}

static void test_layer(void) {
    uint32_t rb, fbo;
    layer.win = (struct native_window){5, l_attach, l_detach, l_begin, l_swap, 0, l_props, 0};
    for (uint32_t i = 0; i < 3; i++) layer.buf[i] = surface(600 + i, 64, 32, 0x42475241);
    layer.free_buffers = 2;
    CHECK(!bind_window(B, &layer.win, 0x8058, 0) && i_glGetError(B) == GL_INVALID_OPERATION);
    i_glGenRenderbuffers(A, 1, &rb), i_glGenFramebuffers(A, 1, &fbo);
    i_glBindRenderbuffer(A, GL_RENDERBUFFER, rb), i_glBindFramebuffer(A, GL_FRAMEBUFFER, fbo);
    i_glFramebufferRenderbuffer(A, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    i_glEnable(A, GL_SCISSOR_TEST);
    submit(A), reset();
    CHECK(bind_window(A, &layer.win, 0x8058, 1) && layer.attached == 1 && layer.fourcc == 0x42475241);
    i_glClear(A, 0x4000);
    submit(A);
    struct call *c = find(OP_n42TexImageSurface);
    CHECK(c->w[1] == GL_RENDERBUFFER && c->w[2] == 0x8058 && c->w[3] == 64 && c->w[4] == 32 && c->w[7] == 1);

    reset();
    CHECK(present(A, 3, 1.5) && layer.swaps == 1 && layer.mode == 3 && layer.time == 1.5);
    uint32_t p = find_from(OP_n42Present, 0);
    CHECK(p < ncalls && calls[p].w[1] == rb && !times(OP_n42SurfaceSync) && times(OP_n42FrameSync) == 1);
    CHECK(present(A, 1, 0) && layer.swaps == 1); // nothing new was drawn

    // the next drawing gets the next buffer, with the old frame copied in
    reset();
    i_glClear(A, 0x4000);
    submit(A);
    CHECK(times(OP_glBlitFramebuffer) == 1 && times(OP_n42TexImageSurface) == 3);
    CHECK(find_from(OP_glBlitFramebuffer, 0) < find_from(OP_glClear, 0));
    uint32_t i = find_from(OP_glDisable, 0), j = find_from(OP_glEnable, 0), k = find_from(OP_glBlitFramebuffer, 0);
    CHECK(i < k && k < j && j < ncalls);

    // no free buffer: keep going with the old one and try again a frame later
    present(A, 1, 0);
    i_glClear(A, 0x4000);
    CHECK(present(A, 1, 0) && layer.swaps == 2);
    layer.free_buffers = 1;
    submit(A), reset();
    i_glClear(A, 0x4000);
    CHECK(present(A, 1, 0) && layer.swaps == 3 && times(OP_n42SurfaceCreate) == 1);
    layer.free_buffers = 1;
    reset();
    i_glClear(A, 0x4000);
    submit(A);
    CHECK(!times(OP_n42SurfaceCreate)); // buffers stay registered while the layer keeps them

    reset();
    CHECK(bind_window(A, 0, 0, 0) && layer.attached == 0 && times(OP_n42SurfaceDestroy) == 3);
    CHECK(!layer.buf[0]->retained && !layer.buf[1]->retained && !layer.buf[2]->retained);
    i_glDisable(A, GL_SCISSOR_TEST);
}

// Calls every table entry with small random arguments. The stand-in checks every record it gets.
static void test_all_entries(void) {
    static uint8_t pool[1 << 16];
    typedef R (*fn)(struct ctx *, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
    uint32_t rnd = 1, called = 0;
    CHECK(sizeof entries / sizeof *entries == NGL);
    for (uint32_t e = 1; e < NGL; e++) CHECK(strcmp(entries[e - 1].name, entries[e].name) < 0);
    for (uint32_t e = 0; e < NGL; e++) {
        uint32_t op = 0;
        while (strcmp(ops[op].name, entries[e].name)) op++;
        // Taking strings from random memory or more arguments than registers is not possible here.
        if (strlen(ops[op].sig) > 7 || strstr(entries[e].name, "Source") || strstr(entries[e].name, "Varyings") ||
            strstr(entries[e].name, "Program") || strstr(entries[e].name, "UniformIndices") || strstr(entries[e].name, "Pointer"))
            continue;
        called++;
        for (int round = 0; round < 40; round++) {
            uintptr_t a[7] = {0};
            uint32_t k = 0;
            for (const char *s = ops[op].sig; *s; s++, k++) {
                rnd = rnd * 1103515245 + 12345;
                a[k] = *s == '<' || *s == '>' ? (round & 7 ? (uintptr_t)pool + (rnd >> 8 & 0xff0) : 0) : rnd >> 16 & (round & 1 ? 0x1f : 3);
            }
            if (!strcmp(entries[e].name, "glFenceSync")) a[2] = 0;
            reset();
            ((fn)entries[e].fn)(B, a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
            submit(B);
        }
        B->err = 0;
    }
    printf("%u of %u entry points called with random arguments\n", called, NGL);
}

int main(int argc, char **argv) {
    (void)argc;
    load_ops(argv[1]);
    test_refused();
    struct group *g = group_create(2);
    CHECK(g && mapped(cookie)); // a refusal is not remembered
    A = ctx_create(g, 2), B = ctx_create(g, 2);
    CHECK(A && B && A->id != B->id);
    test_batching();
    test_names();
    test_arrays();
    test_buffers();
    test_pixels();
    test_queries();
    test_surfaces();
    test_layer();
    test_all_entries();
    ctx_destroy(A), ctx_destroy(B);
    reset();
    group_destroy(g);
    CHECK(times(OP_n42SharegroupDestroy) == 1);
    reset();
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
