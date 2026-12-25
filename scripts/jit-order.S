@ Data in a writable code page: core 0 stores a new value and then a flag, core 1 reads the flag and
@ then the value, all in one translated block. For scripts/jit-lab.mjs --program.
@ Results at 0x80300000: values on core 1 older than the flag, which must be 0; reads; rounds.
.syntax unified
.arch armv7-a
.arch_extension idiv
.arm
.text
.equ ROUNDS, 2000
.macro set reg, value
    movw \reg, #:lower16:\value
    movt \reg, #:upper16:\value
.endm
    b start
.org 0x100
start:
    set r10, 0x80300000
    mov r9, #0
    mov r11, #0
    set r8, ROUNDS
    mrc p15, 0, r0, c0, c0, 5
    tst r0, #3
    bne reader
    set r0, 0x3f101220              @ start core 1
    mov r1, #3
    str r1, [r0]
    set r2, value
    mov r1, #1
1:  set r3, 1000000                 @ time for core 1 to translate the block again
2:  subs r3, r3, #1
    bne 2b
    str r1, [r2]
    dmb
    str r1, [r10, #0x100]
    add r1, r1, #1
    cmp r1, r8
    bls 1b
1:  ldr r0, [r10, #0x140]
    cmp r0, #0
    beq 1b
    movw r0, #0xd0e
    str r0, [r10, #60]
1:  wfi
    b 1b
.org 0x1000
reader:
    mov r4, #1
    mov r5, #3
1:  add r11, r11, #1
    .rept 20                        @ between the block's entry and the flag
    udiv r5, r8, r4
    add r4, r5, #1
    .endr
    ldr r1, [r10, #0x100]
    dmb
    ldr r0, value
    cmp r0, r1
    addlo r9, r9, #1
    cmp r1, r8
    blo 1b
    str r9, [r10, #0]
    str r11, [r10, #4]
    str r1, [r10, #8]
    dmb
    mov r0, #1
    str r0, [r10, #0x140]
1:  wfi
    b 1b
value: .word 0
