#pragma once
#include <stdint.h>
// The hypervisor call of the bridge: r0 = operation, r1 = call block, r2 = words. Returns the status.
static inline uint32_t n42_hvc(uint32_t op, uint32_t *block, uint32_t words) {
    register uint32_t r0 __asm__("r0") = op;
    register uint32_t *r1 __asm__("r1") = block;
    register uint32_t r2 __asm__("r2") = words;
    __asm__ volatile(".inst.w 0xf7e48e42" /* hvc #0x4e42 */ : "+r"(r0) : "r"(r1), "r"(r2) : "memory");
    return r0;
}
