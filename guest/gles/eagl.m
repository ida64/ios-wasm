// EAGLContext and EAGLSharegroup with the method list and instance layout of the stock classes.
#include "objc.h"
#include "n42.h"

#define KEY(symbol, value) EXPORT NSString *const symbol = @value
KEY(kEAGLColorFormatRGB565, "EAGLColorFormat565");
KEY(kEAGLColorFormatRGBA8, "EAGLColorFormat8888");
KEY(kEAGLColorFormatRGBA_XR10_64BPP, "EAGLColorFormatRGBA_XR10_64BPP");
KEY(kEAGLColorFormatSRGBA8, "EAGLColorFormatS8888");
KEY(kEAGLColorFormatSRGBA_XR10_64BPP, "EAGLColorFormatSRGBA_XR10_64BPP");
KEY(kEAGLColorFormatSRGB_XR10, "EAGLColorFormatSRGB_XR10");
KEY(kEAGLColorFormatSRGB_XR10_A8_2P, "EAGLColorFormatSRGB_XR10_A8_2P");
KEY(kEAGLContextPropertyAccelerated, "EAGLContextPropertyAccelerated");
KEY(kEAGLContextPropertyClientRetainRelease, "EAGLContextPropertyClientRetainRelease");
KEY(kEAGLContextPropertySharedWithCompute, "EAGLContextPropertySharedWithCompute");
KEY(kEAGLContextPropertySharegroup, "EAGLContextPropertySharegroup");
KEY(kEAGLContextPropertyVisibleInDebugTools, "EAGLContextPropertyVisibleInDebugTools");
KEY(kEAGLDrawablePropertyColorFormat, "EAGLDrawablePropertyColorFormat");
KEY(kEAGLDrawablePropertyRetainedBacking, "EAGLDrawablePropertyRetained");

enum { PARAM_THREADED = 0x139, PARAM_FENCE_QUEUE = 0x263, PARAM_FENCE_BLOCK = 0x264 };

struct group_priv { // behind EAGLSharegroup._private
    uint32_t api;
    int32_t loaded;   // 1 once the renderer accepted the sharegroup
    uint8_t counted;
    void *format;
    struct group *shared;
};

__attribute__((visibility("default"))) @interface EAGLSharegroup : NSObject {
@package
    struct group_priv *_private;
    NSString *debugLabel;
}
@property (copy, nonatomic) NSString *debugLabel;
- (id)initWithAPI:(uint32_t)api;
- (id)initWithAPI:(uint32_t)api sharedWithCompute:(BOOL)compute;
- (uint32_t)APIs;
- (struct group *)getGLIShared;
@end

__attribute__((visibility("default"))) @interface EAGLContext : NSObject {
@protected
    struct priv *_private;
@package
    NSString *debugLabel;
}
@property (readonly) uint32_t API;
@property (readonly) EAGLSharegroup *sharegroup;
@property (copy, nonatomic) NSString *debugLabel;
@property (getter=isMultiThreaded, nonatomic) BOOL multiThreaded;
+ (BOOL)setCurrentContext:(EAGLContext *)context;
+ (EAGLContext *)currentContext;
- (id)initWithAPI:(uint32_t)api;
- (id)initWithAPI:(uint32_t)api properties:(NSDictionary *)properties;
- (struct ctx **)getMacroContextPrivate;
- (uint32_t)setParameter:(uint32_t)name to:(int *)value;
- (uint32_t)getParameter:(uint32_t)name to:(int *)value;
- (BOOL)presentRenderbuffer:(uint32_t)target;
@end

int surface_is_display(IOSurfaceRef ref) {
    const void *v = IOSurfaceCopyValue(ref, @"CAWindowServerSurface"); // set by the window server on its own buffers
    if (!v) return 0;
    CFRelease(v);
    return 1;
}

// ---- current context ----
static unsigned long exit_key;
static os_lock exit_lock;
static int have_exit_key;

static void thread_exit(void *value) {
    struct priv *p = value;
    if (p->flags & 1) return; // the client owns it and may have released it already
    submit(p->gli);
    [(EAGLContext *)p->self release];
}

static BOOL set_current(struct priv *p) {
    os_unfair_lock_lock(&exit_lock);
    if (!have_exit_key) have_exit_key = pthread_key_create(&exit_key, thread_exit) == 0;
    int ok = have_exit_key;
    os_unfair_lock_unlock(&exit_lock);
    // Slot 30 is what this library, the stock entry points and the macro interface use. The second key only
    // exists to be told when the thread ends.
    return ok && pthread_setspecific(GL_TSD_KEY, p) == 0 && pthread_setspecific(exit_key, p) == 0;
}

@implementation EAGLSharegroup
@synthesize debugLabel;

- (id)init {
    return nil; // as in the stock class
}
- (id)initWithAPI:(uint32_t)api {
    return [self initWithAPI:api sharedWithCompute:NO];
}
- (id)initWithAPI:(uint32_t)api sharedWithCompute:(BOOL)compute {
    if ((self = [super init])) {
        // The device's GPU has no ES 3 renderer. Frameworks ask for 3 first and fall back to 2.
        _private = api == 1 || api == 2 ? calloc(1, sizeof *_private) : 0;
        if (_private) {
            _private->api = api;
            _private->counted = 1;
            [self loadGLIPlugin:0 sharedWithCompute:compute];
        }
        if (!_private || _private->loaded != 1) {
            [self release];
            return nil;
        }
    }
    return self;
}
- (void)loadGLIPlugin:(void *)format sharedWithCompute:(BOOL)compute {
    _private->format = format;
    if (!_private->shared) _private->shared = group_create(_private->api);
    if (_private->shared) _private->loaded = 1;
}
- (void)dealloc {
    if (_private) {
        group_destroy(_private->shared);
        free(_private);
        _private = 0;
    }
    [self setDebugLabel:0];
    [super dealloc];
}
- (uint32_t)APIs {
    return _private->api;
}
- (struct group *)getGLIShared {
    return _private->shared;
}
@end

@implementation EAGLContext
@synthesize debugLabel;

- (id)init {
    abort(); // as in the stock class
}
- (id)initWithAPI:(uint32_t)api {
    return [self initWithAPI:api properties:0];
}
- (id)initWithAPI:(uint32_t)api sharedWithCompute:(BOOL)compute {
    NSMutableDictionary *d = [[NSMutableDictionary alloc] init];
    if (compute) [d setObject:kCFBooleanTrue forKey:kEAGLContextPropertySharedWithCompute];
    self = [self initWithAPI:api properties:(NSDictionary *)d];
    [d release];
    return self;
}
- (id)initWithAPI:(uint32_t)api sharegroup:(EAGLSharegroup *)group {
    NSMutableDictionary *d = [[NSMutableDictionary alloc] init];
    if (group) [d setObject:group forKey:kEAGLContextPropertySharegroup];
    self = [self initWithAPI:api properties:(NSDictionary *)d];
    [d release];
    return self;
}
- (id)initWithAPI:(uint32_t)api properties:(NSDictionary *)properties {
    return [self commonInitWithAPI:api properties:properties];
}
- (id)commonInitWithAPI:(uint32_t)api properties:(NSDictionary *)properties {
    if (!(self = [super init])) return nil;
    NSObject *p = (NSObject *)properties;
    EAGLSharegroup *group = [p objectForKey:kEAGLContextPropertySharegroup];
    if (group && ![group isKindOfClass:[EAGLSharegroup class]]) {
        NSLog(@"-[EAGLContext initWithAPI:properties:]: the sharegroup property is not an EAGLSharegroup");
        group = 0;
    } else {
        group = group ? [group retain]
                      : [[EAGLSharegroup alloc] initWithAPI:api
                                          sharedWithCompute:[[p objectForKey:kEAGLContextPropertySharedWithCompute] boolValue]];
    }
    struct ctx *c = group && [group APIs] == api ? ctx_create([group getGLIShared], api) : 0;
    _private = c ? calloc(1, sizeof *_private) : 0;
    if (!_private) {
        ctx_destroy(c);
        [group release];
        [self release];
        return nil;
    }
    _private->self = self;
    _private->sharegroup = group;
    _private->api = api;
    _private->gli = c;
    if ([[p objectForKey:kEAGLContextPropertyClientRetainRelease] boolValue]) _private->flags |= 1;
    dispatch_fill(_private);
    return self;
}
- (void)dealloc {
    if (_private) {
        if (tsd()[GL_TSD_KEY] == _private) set_current(0);
        ctx_destroy(_private->gli);
        [(EAGLSharegroup *)_private->sharegroup release];
        free(_private);
        _private = 0;
    }
    [self setDebugLabel:0];
    [super dealloc];
}

+ (BOOL)setCurrentContext:(EAGLContext *)context {
    struct priv *old = tsd()[GL_TSD_KEY], *p = context ? context->_private : 0;
    if (old == p) return YES;
    if (old) {
        surf_flush_all(old->gli, 0);
        submit(old->gli); // another context may depend on this one's work
    }
    if (!set_current(p)) return NO;
    if (p && !(p->flags & 1)) [context retain];
    if (old && !(old->flags & 1)) [(EAGLContext *)old->self release];
    return YES;
}
+ (EAGLContext *)currentContext {
    struct priv *p = tsd()[GL_TSD_KEY];
    return p ? (EAGLContext *)p->self : 0;
}
- (uint32_t)API {
    return _private->api;
}
- (EAGLSharegroup *)sharegroup {
    return (EAGLSharegroup *)_private->sharegroup;
}
- (struct ctx **)getMacroContextPrivate {
    return &_private->gli;
}
- (struct ctx **)GetMacroContextPrivate {
    return [self getMacroContextPrivate];
}

// ---- parameters ----
- (uint32_t)setParameter:(uint32_t)name to:(int *)value {
    if (name == PARAM_FENCE_QUEUE || name == PARAM_FENCE_BLOCK) return 10000; // only through setBlockFence:onQueue:
    return ctx_param_set(_private->gli, name, value ? (uint32_t)*value : 0);
}
- (uint32_t)getParameter:(uint32_t)name to:(int *)value {
    // The host GPU is never reset, so the restart status (0x13d) is 0 like every parameter that was not set.
    if (value) *value = (int)ctx_param_get(_private->gli, name);
    return 0;
}
- (BOOL)isMultiThreaded {
    int v = 0;
    [self getParameter:PARAM_THREADED to:&v];
    return v != 0;
}
- (void)setMultiThreaded:(BOOL)on {
    int v = on;
    [self setParameter:PARAM_THREADED to:&v];
}

struct block_fence { uint32_t context, sync; struct block { void *isa; int flags, reserved; void (*invoke)(void *); } *block; };
static void fence_wait(void *arg) {
    struct block_fence *f = arg;
    uint32_t w[7] = {0, 0, 0, f->sync, 0, 0xffffffff, 0x7fffffff};
    n42_call(f->context, OP_glClientWaitSync, w, 4, 0);
    f->block->invoke(f->block);
    _Block_release(f->block);
    free(f);
}
// Runs the block on the queue once the GPU has finished everything issued so far.
- (BOOL)setBlockFence:(id)block onQueue:(id)queue {
    struct ctx *c = _private->gli;
    struct block_fence *f = block && queue ? malloc(sizeof *f) : 0;
    if (!f) return NO;
    f->context = c->id;
    f->block = _Block_copy(block);
    f->sync = (uint32_t)i_glFenceSync(c, 0x9117, 0);
    submit(c);
    dispatch_async_f(queue, f, fence_wait);
    return YES;
}

// ---- storage and presentation ----
- (BOOL)renderbufferStorage:(uint32_t)target fromDrawable:(id)drawable {
    static const char *const refused = "-[EAGLContext renderbufferStorage:fromDrawable:]";
    uint32_t format = 0x8058;
    BOOL retained = NO;
    struct native_window *window = 0;
    if (target != GL_RENDERBUFFER) return NO;
    if (drawable) {
        NSObject *layer = (NSObject *)drawable;
        if ([layer respondsToSelector:@selector(nativeWindow)]) window = [layer nativeWindow];
        if (!window) {
            NSLog(@"%s: invalid drawable", refused);
            return NO;
        }
        NSObject *d = [layer respondsToSelector:@selector(drawableProperties)] ? (NSObject *)[layer drawableProperties] : 0;
        retained = [[d objectForKey:kEAGLDrawablePropertyRetainedBacking] boolValue];
        NSObject *name = [d objectForKey:kEAGLDrawablePropertyColorFormat];
        if (!name || [name isEqualToString:kEAGLColorFormatRGBA8]) format = 0x8058;
        else if ([name isEqualToString:kEAGLColorFormatRGB565]) format = 0x8d62;
        else if ([name isEqualToString:kEAGLColorFormatSRGBA8]) format = 0x8c43;
        else {
            NSLog(@"%s: color format %@ is not supported by this device", refused, name);
            return NO;
        }
    }
    return bind_window(_private->gli, window, format, retained) != 0;
}
- (BOOL)presentRenderbuffer:(uint32_t)target {
    present(_private->gli, 1, 0);
    return YES;
}
- (BOOL)presentRenderbuffer:(uint32_t)target atTime:(double)time {
    present(_private->gli, time == 0 ? 1 : 3, time);
    return YES;
}
- (BOOL)presentRenderbuffer:(uint32_t)target afterMinimumDuration:(double)duration {
    present(_private->gli, duration == 0 ? 1 : 5, duration);
    return YES;
}
- (BOOL)attachImage:(uint32_t)target toCoreSurface:(IOSurfaceRef)surface invertedRender:(BOOL)invert {
    uint32_t cc = IOSurfaceGetPixelFormat(surface), ifmt, fmt, type;
    if (!attach_image_formats(target, cc, &ifmt, &fmt, &type)) {
        NSLog(@"-[EAGLContext attachImage:toCoreSurface:invertedRender:]: pixel format %08x is not supported", cc);
        return NO;
    }
    return [self texImageIOSurface:surface target:target internalFormat:ifmt width:(uint32_t)IOSurfaceGetWidth(surface)
                            height:(uint32_t)IOSurfaceGetHeight(surface) format:fmt type:type plane:0 invert:invert];
}
- (BOOL)texImageIOSurface:(IOSurfaceRef)surface target:(uint32_t)target internalFormat:(uint32_t)ifmt
                    width:(uint32_t)w height:(uint32_t)h format:(uint32_t)fmt type:(uint32_t)type
                    plane:(uint32_t)plane invert:(BOOL)invert {
    return tex_image_surface(_private->gli, surface, target, ifmt, w, h, fmt, type, plane, invert) != 0;
}

// ---- display notifications ----
// Only renderers that signal the display themselves use this; the stock method checks for that as well.
- (void)sendNotification:(uint32_t)a forTransaction:(uint32_t)b onLayer:(uint32_t)c {
}
- (void)swapNotification:(IOMobileFramebufferRef)display forTransaction:(uint32_t)transaction onLayer:(uint32_t)layer {
    submit(_private->gli);
    IOMobileFramebufferSwapSignal(display, transaction, layer);
}

struct priv *eagl_priv(void *context) { return ((EAGLContext *)context)->_private; }
@end

EXPORT struct ctx **EAGLGetCurrentMacroContextPrivate(void) {
    struct priv *p = tsd()[GL_TSD_KEY];
    return p ? &p->gli : 0;
}
EXPORT void EAGLGetVersion(uint32_t *major, uint32_t *minor) {
    if (major) *major = 1;
    if (minor) *minor = 0;
}
EXPORT BOOL EAGLMemoryNotificationRecycling(int level) {
    return NO; // there is no kernel accelerator whose caches could be emptied
}
