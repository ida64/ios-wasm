#pragma once
// Declarations of the system functions this library calls. The iOS SDK is not used or copied.
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>

#ifdef N42_TEST
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach.h>
#include <sys/mman.h>
#include <unistd.h>
#else
void *malloc(size_t);
void *calloc(size_t, size_t);
void *realloc(void *, size_t);
void free(void *);
void *memcpy(void *, const void *, size_t);
void *memset(void *, int, size_t);
int memcmp(const void *, const void *, size_t);
size_t strlen(const char *);
int strcmp(const char *, const char *);
char *strdup(const char *);
int vsnprintf(char *, size_t, const char *, va_list);
int getpid(void);
_Noreturn void abort(void);
int mlock(const void *, size_t);
int munlock(const void *, size_t);
int minherit(void *, size_t, int);
int pthread_setspecific(unsigned long key, const void *value);
int pthread_key_create(unsigned long *key, void (*destructor)(void *));
void *dlsym(void *handle, const char *name);
typedef uint32_t mach_port;
extern mach_port mach_task_self_;
int vm_allocate(mach_port task, uintptr_t *address, uintptr_t size, int flags);
int vm_deallocate(mach_port task, uintptr_t address, uintptr_t size);
int vm_region_64(mach_port task, uintptr_t *address, uintptr_t *size, int flavor, int *info, uint32_t *count,
                 mach_port *object);
#endif

typedef struct { uint32_t v; } os_lock;
void os_unfair_lock_lock(os_lock *);
void os_unfair_lock_unlock(os_lock *);

typedef struct __IOSurface *IOSurfaceRef;
uint32_t IOSurfaceGetID(IOSurfaceRef);
uint32_t IOSurfaceGetSeed(IOSurfaceRef);
uint32_t IOSurfaceGetPixelFormat(IOSurfaceRef);
size_t IOSurfaceGetPlaneCount(IOSurfaceRef);
size_t IOSurfaceGetWidth(IOSurfaceRef);
size_t IOSurfaceGetHeight(IOSurfaceRef);
size_t IOSurfaceGetBytesPerRow(IOSurfaceRef);
size_t IOSurfaceGetBytesPerElement(IOSurfaceRef);
size_t IOSurfaceGetElementWidth(IOSurfaceRef);
size_t IOSurfaceGetElementHeight(IOSurfaceRef);
void *IOSurfaceGetBaseAddress(IOSurfaceRef);
size_t IOSurfaceGetWidthOfPlane(IOSurfaceRef, size_t);
size_t IOSurfaceGetHeightOfPlane(IOSurfaceRef, size_t);
size_t IOSurfaceGetBytesPerRowOfPlane(IOSurfaceRef, size_t);
size_t IOSurfaceGetBytesPerElementOfPlane(IOSurfaceRef, size_t);
size_t IOSurfaceGetElementWidthOfPlane(IOSurfaceRef, size_t);
size_t IOSurfaceGetElementHeightOfPlane(IOSurfaceRef, size_t);
void *IOSurfaceGetBaseAddressOfPlane(IOSurfaceRef, size_t);
const void *CFRetain(const void *);
void CFRelease(const void *);
