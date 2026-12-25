@ One function per dispatch slot that returns its own index. dispatch.c lets the stock entry points call them.
    .syntax unified
    .thumb
    .section __TEXT,__text,regular,pure_instructions
    .align 3
    .globl _n42_probe
    .private_extern _n42_probe
    .thumb_func _n42_probe
_n42_probe:
    .set slot, 0
    .rept 0x40b
    movw r0, #slot
    bx lr
    nop
    .set slot, slot + 1
    .endr
