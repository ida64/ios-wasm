// n42-selftest: run inside the guest (for example from a root shell or a launchd job). Prints one line per
// assumption of the graphics bridge that cannot be checked on the build machine.
#include "sys.h"
#include "ops.h"
#include "n42_hvc.h"

int printf(const char *, ...);
int usleep(uint32_t);
typedef void *Ref;
extern Ref const kCFAllocatorDefault, kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerElement, kIOSurfacePixelFormat;
extern const uint8_t kCFTypeDictionaryKeyCallBacks[], kCFTypeDictionaryValueCallBacks[];
Ref CFDictionaryCreateMutable(Ref, long, const void *, const void *);
void CFDictionarySetValue(Ref, const void *, const void *);
Ref CFNumberCreate(Ref, long type, const void *);
IOSurfaceRef IOSurfaceCreate(Ref);
IOSurfaceRef IOSurfaceLookup(uint32_t);
int IOSurfaceLock(IOSurfaceRef, uint32_t options, uint32_t *seed);
int IOSurfaceUnlock(IOSurfaceRef, uint32_t options, uint32_t *seed);
int vm_protect(mach_port, uintptr_t, uintptr_t, int maximum, int protection);
typedef void *id;
id objc_msgSend(id, const char *, ...);
id objc_getClass(const char *);
const char *sel_registerName(const char *);

void glGenTextures(int, uint32_t *);
void glBindTexture(uint32_t, uint32_t);
void glGenFramebuffers(int, uint32_t *);
void glBindFramebuffer(uint32_t, uint32_t);
void glFramebufferTexture2D(uint32_t, uint32_t, uint32_t, uint32_t, int);
uint32_t glCheckFramebufferStatus(uint32_t);
void glClearColor(float, float, float, float);
void glClear(uint32_t);
void glFlush(void);
void glReadPixels(int, int, int, int, uint32_t, uint32_t, void *);
uint32_t glGetError(void);
const char *glGetString(uint32_t);

static int failed;
static void line(int ok, const char *what) {
    printf("%s  %s\n", ok ? "ok    " : "FAILED", what);
    failed += !ok;
}

static IOSurfaceRef make_surface(int w, int h) {
    int v[4] = {w, h, 4, 0x42475241};
    Ref keys[4] = {kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerElement, kIOSurfacePixelFormat};
    Ref d = CFDictionaryCreateMutable(kCFAllocatorDefault, 0, kCFTypeDictionaryKeyCallBacks, kCFTypeDictionaryValueCallBacks);
    for (int i = 0; i < 4; i++) CFDictionarySetValue(d, keys[i], CFNumberCreate(kCFAllocatorDefault, 3 /* SInt32 */, &v[i]));
    return IOSurfaceCreate(d);
}

// Protection bits of the mapping at an address, or -1.
static int protection(const void *p) {
    uintptr_t at = (uintptr_t)p, size = 0;
    int info[16] = {0};
    uint32_t n = 9;
    mach_port object = 0;
    if (vm_region_64(mach_task_self_, &at, &size, 9, info, &n, &object) || at > (uintptr_t)p) return -1;
    return info[0];
}

static uint32_t attach(uintptr_t page) {
    uint32_t w[5] = {0, 0, 0, (uint32_t)page, NOPS}, st;
    do st = n42_hvc(OP_n42Attach, w, 5); while (st == 1);
    return st ? 0 : w[2];
}

static void test_seed(IOSurfaceRef s) {
    int all = 1;
    for (int i = 0; i < 8; i++) {
        uint32_t before = IOSurfaceGetSeed(s);
        IOSurfaceLock(s, 0, 0);
        ((volatile uint32_t *)IOSurfaceGetBaseAddress(s))[i] = (uint32_t)i;
        IOSurfaceUnlock(s, 0, 0);
        all &= IOSurfaceGetSeed(s) != before;
    }
    line(all, "IOSurfaceGetSeed changes after every locked CPU write");
    uint32_t before = IOSurfaceGetSeed(s);
    IOSurfaceLock(s, 1 /* read only */, 0);
    IOSurfaceUnlock(s, 1, 0);
    printf("info    a read-only lock %s the seed\n", IOSurfaceGetSeed(s) == before ? "keeps" : "changes");
}

static void test_mlock(void) {
    uintptr_t page = 0;
    vm_allocate(mach_task_self_, &page, 0x4000, 1);
    *(volatile uint32_t *)page = 0;
    int locked = mlock((void *)page, 0x1000) == 0;
    uint32_t id = attach(page), again = 0;
    line(locked && id, "mlock succeeds and the bridge accepts this process");
    // Touch more memory than is likely to be free, in pieces, so that the pager has to work.
    for (int round = 0; round < 6; round++) {
        uintptr_t big = 0, size = 48u << 20;
        if (vm_allocate(mach_task_self_, &big, size, 1)) break;
        for (uintptr_t i = 0; i < size; i += 4096) *(volatile uint32_t *)(big + i) = (uint32_t)i;
        usleep(200000);
        vm_deallocate(mach_task_self_, big, size);
        again = attach(page);
        if (again != id) break;
    }
    line(id && again == id, "the locked cookie page stays at its physical address under memory pressure");
}

static void test_protection(IOSurfaceRef s) {
    int p = protection(IOSurfaceGetBaseAddress(s));
    line(p > 0 && p & 2, "vm_region shows this process's own surface as writable");
    uintptr_t page = 0;
    vm_allocate(mach_task_self_, &page, 0x1000, 1);
    *(volatile uint32_t *)page = 1;
    vm_protect(mach_task_self_, page, 0x1000, 0, 1);
    p = protection((void *)page);
    line(p == 1, "vm_region shows a page without write permission as read-only");
    int writable = 0, read_only = 0;
    for (uint32_t id = 1; id < 512; id++) {
        IOSurfaceRef other = IOSurfaceLookup(id);
        if (!other || other == s) continue;
        p = protection(IOSurfaceGetBaseAddress(other));
        if (p > 0) *(p & 2 ? &writable : &read_only) += 1;
        CFRelease(other);
    }
    printf("info    surfaces of other processes: %d mapped writable, %d mapped read-only\n", writable, read_only);
}

static void test_gl(IOSurfaceRef s) {
    id (*send)(id, const char *, uint32_t) = (void *)objc_msgSend;
    id class = objc_getClass("EAGLContext");
    id c = send(send(class, sel_registerName("alloc"), 0), sel_registerName("initWithAPI:"), 2);
    line(c != 0, "an OpenGL ES 2 context can be created");
    if (!c) return;
    send(class, sel_registerName("setCurrentContext:"), (uint32_t)(uintptr_t)c);
    printf("info    renderer: %s\n", glGetString(0x1f01));
    uint32_t tex, fbo;
    glGenTextures(1, &tex);
    glBindTexture(0xde1, tex);
    id (*attach_image)(id, const char *, uint32_t, IOSurfaceRef, uint32_t) = (void *)objc_msgSend;
    line((signed char)(uintptr_t)attach_image(c, sel_registerName("attachImage:toCoreSurface:invertedRender:"), 0xde1, s, 0),
         "a surface can be attached to a texture");
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(0x8d40, fbo);
    glFramebufferTexture2D(0x8d40, 0x8ce0, 0xde1, tex, 0);
    line(glCheckFramebufferStatus(0x8d40) == 0x8cd5, "a framebuffer with that texture is complete");
    glClearColor(1, 0, 0, 1);
    glClear(0x4000);
    uint8_t px[4] = {0};
    glReadPixels(3, 3, 1, 1, 0x1908, 0x1401, px);
    line(px[0] == 255 && px[1] == 0 && px[2] == 0 && px[3] == 255, "glReadPixels returns the cleared colour");
    glClearColor(0, 1, 0, 1);
    glClear(0x4000);
    glFlush();
    IOSurfaceLock(s, 1, 0);
    uint32_t v = *(volatile uint32_t *)IOSurfaceGetBaseAddress(s);
    IOSurfaceUnlock(s, 1, 0);
    line(v == 0xff00ff00, "rendering is in guest memory after glFlush");
    uint32_t e = glGetError();
    line(e == 0, "no GL error is left");
}

int main(void) {
    printf("graphics bridge self-test\n");
    IOSurfaceRef s = make_surface(64, 32);
    line(s != 0, "IOSurfaceCreate works");
    test_mlock();
    if (s) {
        test_seed(s);
        test_protection(s);
        test_gl(s);
    }
    printf("%d failed\n", failed);
    return failed != 0;
}
