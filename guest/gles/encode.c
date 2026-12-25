// Batches, synchronous calls and the per-process connection to the host.
#include "n42.h"

static os_lock attach_lock;
static int attached_pid;

uint32_t n42_call(uint32_t cid, uint32_t op, uint32_t *w, uint32_t nargs, uint32_t *value) {
    uint32_t st;
    w[0] = cid;
    w[1] = w[2] = 0;
    do st = n42_hvc(op, w, nargs + 3); while (st == ST_AGAIN);
    if (value) *value = st == ST_DONE ? w[2] : 0;
    return st;
}

// The cookie page lets the host recognise this process; see "Attach" in the protocol.
int n42_attach(void) {
    int ok = 1, pid = getpid();
    os_unfair_lock_lock(&attach_lock);
    if (attached_pid != pid) {
        uintptr_t page = 0;
        ok = vm_allocate(mach_task_self_, &page, 0x4000, 1 /* anywhere */) == 0;
        if (ok) {
            *(volatile uint32_t *)page = 0;
            mlock((void *)page, 0x1000);
            minherit((void *)page, 0x4000, 2 /* VM_INHERIT_NONE */);
            uint32_t w[5] = {0, 0, 0, ADDR((void *)page), NOPS}, owner;
            ok = n42_call(0, OP_n42Attach, w, 2, &owner) == ST_DONE && owner;
        }
        if (ok) {
            attached_pid = pid;
        } else if (page) { // callers may try again for every frame
            munlock((void *)page, 0x1000);
            vm_deallocate(mach_task_self_, page, 0x4000);
        }
    }
    os_unfair_lock_unlock(&attach_lock);
    return ok;
}

void n42_log(uint32_t level, const char *fmt, ...) {
    char text[256];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(text, sizeof text, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n >= sizeof text) n = sizeof text - 1;
    uint32_t w[6] = {0, 0, 0, level, ADDR(text), (uint32_t)n};
    n42_call(0, OP_n42Log, w, 3, 0);
}

static void op_failed(struct ctx *c, uint32_t st, uint32_t op) {
    fail(c, st == ST_TOO_LARGE || st == ST_NO_RESOURCES ? GL_OUT_OF_MEMORY : GL_INVALID_OPERATION);
    if (!c->logged) {
        c->logged = 1;
        n42_log(1, "context %u: operation %u failed with status %08x", c->id, op, st);
    }
}

void submit(struct ctx *c) {
    uint32_t *b = c->blk, n = c->n;
    c->n = c->ndata = 0;
    c->direct = 0;
    while (n) {
        uint32_t at, st = n42_call(c->id, OP_n42Batch, b, n, 0);
        if (st == ST_DONE) return;
        // Word 2 is the offset of the record that was refused. Skip it and send the rest: the three words
        // before the remainder were already taken, so they can hold its header.
        at = b[2];
        if (at >= n) { op_failed(c, st, OP_n42Batch); return; }
        uint32_t len = b[3 + at] >> 16;
        op_failed(c, st, b[3 + at] & 0xffff);
        if (st == ST_BAD_CONTEXT || !len || len > n - at) return;
        b += at + len;
        n -= at + len;
    }
}

int ask_ok(struct ctx *c, uint32_t op, uint32_t *w, uint32_t nargs, uint32_t *value) {
    submit(c);
    uint32_t st = n42_call(c->id, op, w, nargs, value);
    if (st != ST_DONE) op_failed(c, st, op);
    return st == ST_DONE;
}

R ask(struct ctx *c, uint32_t op, uint32_t *w, uint32_t nargs) {
    uint32_t v;
    return ask_ok(c, op, w, nargs, &v) ? v : 0;
}

void put_slow(struct ctx *c, uint32_t *w, const void *p, uint32_t len) {
    w[1] = len;
    if (len > COPY_MAX || c->ndata + room(len) > BATCH_DATA) {
        w[0] = ADDR(p);
        c->direct = 1;
        return;
    }
    uint8_t *d = c->data + c->ndata;
    memcpy(d, p, len);
    w[0] = ADDR(d);
    c->ndata += room(len);
}

uint32_t count_bad(struct ctx *c) {
    fail(c, GL_INVALID_VALUE);
    return BAD_LEN;
}
