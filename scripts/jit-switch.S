@ Processes that take turns on core 0, each with its own code at the same address, while core 1 flushes
@ all TLBs over and over, for scripts/jit-lab.mjs --program --threads.
@ Results at 0x80300000: calls that ran another process's code and aborts, which must be 0; switches;
@ flushes.
.syntax unified
.arch armv7-a
.arm
.text
.ifndef SWITCHES
.equ SWITCHES, 400000
.endif
.equ PROCESSES, 16                  @ more than the emulated TLB keeps apart
.equ TABLE, 0x80200000              @ TTBR1: identity sections for DRAM
.equ TABLES, 0x80208000             @ TTBR0 of each process, 512 bytes
.equ LEVEL2, 0x80210000
.equ CODE, 0x80240000               @ one page for each process
.equ FUNCTION, 0x00500000           @ its address in every process, not global
.macro set reg, value
    movw \reg, #:lower16:\value
    movt \reg, #:upper16:\value
.endm
vectors:
    b start
    b .
    b .
    b abort
    b abort
    b .
    b .
    b .
abort:
    set r0, 0x80300004
    ldr r1, [r0]
    add r1, r1, #1
    str r1, [r0]
    b .
.org 0x100
start:
    set r10, 0x80300000
    mrc p15, 0, r0, c0, c0, 5
    tst r0, #3
    bne mmu_on

    set r0, TABLE
    add r0, r0, #0x2000
    set r1, 0x80000c02
    mov r2, #4
1:  str r1, [r0], #4
    add r1, r1, #0x100000
    subs r2, r2, #1
    bne 1b
    mov r2, #0
    set r3, TABLES
    set r4, LEVEL2
    set r5, CODE
    set r6, 0xe3a00000              @ mov r0, #n
    set r7, 0xe12fff1e              @ bx lr
    set r8, 0x47702000              @ Thumb: movs r0, #n; bx lr
1:  orr r0, r4, #1
    str r0, [r3, #20]
    set r1, 0x832
    orr r0, r5, r1
    mov r1, #256
2:  str r0, [r4], #4                @ every page of the MiB
    subs r1, r1, #1
    bne 2b
    str r6, [r5]
    str r7, [r5, #4]
    str r8, [r5, #8]
    add r3, r3, #512
    add r5, r5, #0x1000
    add r6, r6, #1
    add r8, r8, #1
    add r2, r2, #1
    cmp r2, #PROCESSES
    bne 1b
    dsb
    set r0, 0x3f101220              @ start core 1
    mov r1, #3
    str r1, [r0]

mmu_on:
    set r0, TABLE
    mcr p15, 0, r0, c2, c0, 1
    set r0, TABLES
    mcr p15, 0, r0, c2, c0, 0
    mov r0, #5
    mcr p15, 0, r0, c2, c0, 2       @ TTBCR.N = 5: TTBR1 above 128 MiB
    mov r0, #1
    mcr p15, 0, r0, c13, c0, 1
    mov r0, #1
    mcr p15, 0, r0, c3, c0, 0
    mov r0, #0
    mcr p15, 0, r0, c8, c7, 0
    dsb
    isb
    mrc p15, 0, r0, c1, c0, 0
    orr r0, r0, #1
    mcr p15, 0, r0, c1, c0, 0
    isb
    mov r9, #0
    mov r8, #0
    mrc p15, 0, r0, c0, c0, 5
    tst r0, #3
    bne flush

switch:
    and r6, r8, #PROCESSES - 1
    mov r2, #0                      @ through ASID 0, as the kernel does
    mcr p15, 0, r2, c13, c0, 1
    isb
    set r0, TABLES
    add r0, r0, r6, lsl #9
    mcr p15, 0, r0, c2, c0, 0
    isb
    add r1, r6, #1
    mcr p15, 0, r1, c13, c0, 1
    isb
    set r5, FUNCTION
    mov r4, #64                     @ pages apart, so that the calls spread over the TLB
1:  blx r5
    cmp r0, r6
    addne r9, r9, #1
    add r3, r5, #9
    blx r3
    cmp r0, r6
    addne r9, r9, #1
    add r5, r5, #0x4000
    subs r4, r4, #1
    bne 1b
    add r8, r8, #1
    set r0, SWITCHES
    cmp r8, r0
    bne switch
    str r9, [r10]
    str r8, [r10, #8]
    dmb
    movw r0, #0xd0e
    str r0, [r10, #60]
1:  wfi
    b 1b

flush:
    mov r0, #0
    mcr p15, 0, r0, c8, c3, 0       @ TLBIALLIS
    dsb
    and r0, r8, #PROCESSES - 1
    add r0, r0, #1
    mcr p15, 0, r0, c8, c3, 2       @ TLBIASIDIS
    dsb
    add r8, r8, #1
    str r8, [r10, #12]
    mov r1, #200
1:  subs r1, r1, #1
    bne 1b
    b flush
