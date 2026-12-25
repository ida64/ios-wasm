#pragma once
// The few Objective-C and Foundation declarations eagl.m needs.
#include "sys.h"
typedef struct objc_class *Class;
typedef struct objc_object { Class isa; } *id;
typedef struct objc_selector *SEL;
typedef signed char BOOL;
#define YES ((BOOL)1)
#define NO ((BOOL)0)
#define nil ((id)0)

@class NSString, NSDictionary;
__attribute__((objc_root_class)) @interface NSObject { Class isa; }
+ (id)alloc;
+ (Class)class;
- (id)init;
- (void)dealloc;
- (id)retain;
- (void)release;
- (BOOL)isKindOfClass:(Class)c;
- (BOOL)respondsToSelector:(SEL)s;
@end
@interface NSObject (Uses)
- (id)objectForKey:(id)key;
- (BOOL)isEqualToString:(NSString *)s;
- (BOOL)boolValue;
// CAEAGLLayer
- (void *)nativeWindow;
- (NSDictionary *)drawableProperties;
@end
@interface NSNumber : NSObject
@end
@interface NSMutableDictionary : NSObject
- (void)setObject:(id)o forKey:(id)k;
@end
extern id const kCFBooleanTrue;
void NSLog(NSString *format, ...);

typedef struct __IOMobileFramebuffer *IOMobileFramebufferRef;
int IOMobileFramebufferSwapSignal(IOMobileFramebufferRef, uint32_t transaction, uint32_t layer);
const void *IOSurfaceCopyValue(IOSurfaceRef, id key);
void dispatch_async_f(void *queue, void *context, void (*work)(void *));
void *_Block_copy(const void *);
void _Block_release(const void *);
