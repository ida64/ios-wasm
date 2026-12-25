@ Pages remapped to other code while both cores call them, for scripts/jit-lab.mjs --program.
@ Results at 0x80300000: wrong results on core 0 and core 1, rounds on core 0 and core 1, aborts,
@ rounds in which core 1 was asleep in WFI during the maintenance. The first, second and fifth
@ must be 0, the rounds 40960 (a000), the last near 20480 (5000). Loaded at the start of DRAM, which is also physical address 0.
.syntax unified
.arch armv7-a
.arm
.text
.equ ROUNDS, 40960                  @ a quarter for each kind of maintenance
.equ TABLE_A, 0x80200000            @ TTBR0 of ASID 1, and TTBR1
.equ TABLE_B, 0x80204000            @ TTBR0 of ASID 2
.equ LOW_A, 0x80208000
.equ LOW_B, 0x80208400
.equ HIGH, 0x80208800
.equ CODE, 0x80240000               @ pages 0..5
.equ LOW, 0x00500000                @ not global; page 0 or 1, page 2 for ASID 2
.equ JOIN, 0x00502ff8               @ fixed page 3, runs on into page 4 or 5
.equ UP, 0x90000000                 @ global, upper half; page 1 or 0
.equ BIG, 0x00800000                @ not global, a 1 MiB section: 0x80200000 or 0x80300000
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
    set r0, 0x80300010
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

    set r0, TABLE_A                 @ identity sections for the first 4 MiB of DRAM
    set r1, TABLE_B
    mov r2, #0
1:  add r3, r2, #0x80000000
    orr r3, r3, #0xc00
    orr r3, r3, #2
    add r4, r0, #0x2000
    str r3, [r4, r2, lsr #18]
    add r2, r2, #0x100000
    cmp r2, #0x400000
    bne 1b
    set r2, LOW_A + 1
    str r2, [r0, #20]
    set r2, LOW_B + 1
    str r2, [r1, #20]
    set r2, HIGH + 1
    add r4, r0, #0x2400
    str r2, [r4]
    set r0, LOW_A
    set r1, LOW_B
    set r2, CODE + 0x2832           @ page 2, not global
    str r2, [r1]
    set r2, CODE + 0x3832
    str r2, [r0, #8]
    str r2, [r1, #8]
    set r2, CODE + 0x5832
    str r2, [r1, #12]

    set r4, CODE                    @ pages 0, 1, 2: return 1, 2, 3
    set r5, 0xe3a00001              @ mov r0, #1
    set r6, 0xe12fff1e              @ bx lr
    mov r7, #3
1:  str r5, [r4]
    str r6, [r4, #4]
    add r5, r5, #1
    add r4, r4, #0x1000
    subs r7, r7, #1
    bne 1b
    set r5, 0xe3a00064              @ page 3, last two words: mov r0, #100; nop
    set r7, 0xe320f000
    add r3, r4, #0xf00
    str r5, [r3, #0xf8]
    str r7, [r3, #0xfc]
    set r5, 0xe2800001              @ pages 4, 5: add r0, r0, #1 or #2; bx lr
    add r4, r4, #0x1000
    str r5, [r4]
    str r6, [r4, #4]
    add r5, r5, #1
    add r4, r4, #0x1000
    str r5, [r4]
    str r6, [r4, #4]
    set r3, 0x80340000              @ the second section's version of page 0
    set r5, 0xe3a00002
    str r5, [r3]
    str r6, [r3, #4]
    mov r8, #0
    bl map
    dsb
    set r0, 0x3f101220              @ start core 1
    mov r1, #3
    str r1, [r0]

mmu_on:
    set r0, TABLE_A
    mcr p15, 0, r0, c2, c0, 1
    mcr p15, 0, r0, c2, c0, 0
    mov r0, #1
    mcr p15, 0, r0, c2, c0, 2       @ TTBCR.N = 1: TTBR1 above 0x80000000
    mcr p15, 0, r0, c13, c0, 1      @ ASID 1
    mov r0, #3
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
    mrc p15, 0, r0, c0, c0, 5
    tst r0, #3
    bne second

    mov r8, #1
round:
    tst r8, #4                      @ half of the rounds find core 1 asleep
    beq 3f
1:  ldr r0, [r10, #0x180]
    cmp r0, r8
    bne 1b
    mrrc p15, 1, r1, r2, c14
2:  mrrc p15, 1, r0, r2, c14        @ 50 us to fall asleep
    sub r0, r0, r1
    cmp r0, #1200
    blo 2b
3:  bl map
    dsb
    @ rounds take turns: by address and ASID, by address for all ASIDs, by ASID, everything
    set r1, LOW
    set r2, 0x00503000
    ands r0, r8, #3
    orreq r3, r1, #1
    mcreq p15, 0, r3, c8, c3, 1
    orreq r3, r2, #1
    mcreq p15, 0, r3, c8, c3, 1
    cmp r0, #1
    mcreq p15, 0, r1, c8, c3, 3
    mcreq p15, 0, r2, c8, c3, 3
    cmp r0, #2
    moveq r3, #1
    mcreq p15, 0, r3, c8, c3, 2
    set r3, BIG + 0x10000           @ not the page that is called
    cmp r0, #0
    orreq r1, r3, #1
    mcreq p15, 0, r1, c8, c3, 1
    cmp r0, #1
    mcreq p15, 0, r3, c8, c3, 3
    set r3, UP
    cmp r0, #3
    mcrne p15, 0, r3, c8, c3, 3
    mcreq p15, 0, r3, c8, c3, 0
    dsb
    isb
    tst r8, #4
    beq 1f
    ldr r0, [r10, #0x184]           @ not yet awake?
    cmp r0, r8
    ldrne r0, [r10, #20]
    addne r0, r0, #1
    strne r0, [r10, #20]
1:  str r8, [r10, #0x100]           @ published after the DSB
    dmb
    mov r7, #30
1:  bl check
    subs r7, r7, #1
    bne 1b
    @ another process: its own page at LOW, the same one at UP; no maintenance
    set r0, TABLE_B
    mov r1, #2
    bl switch
    mov r7, #5
1:  set r3, LOW
    blx r3
    cmp r0, #3
    addne r9, r9, #1
    set r3, JOIN
    blx r3
    cmp r0, #102
    addne r9, r9, #1
    bl check_up
    subs r7, r7, #1
    bne 1b
    set r0, TABLE_A
    mov r1, #1
    bl switch
    bl check
1:  ldr r0, [r10, #0x140]           @ core 1 has checked this round
    cmp r0, r8
    bne 1b
    dmb
    str r9, [r10, #0]
    str r8, [r10, #8]
    add r8, r8, #1
    cmp r8, #ROUNDS
    bls round
    movw r0, #0xd0e
    str r0, [r10, #60]
1:  wfi
    b 1b

second:
    mov r8, #1
next:
    tst r8, #4
    beq 1f
    movw r0, #4800                  @ 200 us
    mcr p15, 0, r0, c14, c3, 0
    mov r0, #1
    mcr p15, 0, r0, c14, c3, 1
    isb
    str r8, [r10, #0x180]
    dsb
    wfi
    mov r0, #0
    mcr p15, 0, r0, c14, c3, 1
    isb
    str r8, [r10, #0x184]
1:  set r3, LOW                     @ either page until the new round is announced
    blx r3
    sub r0, r0, #1
    cmp r0, #1
    addhi r9, r9, #1
    set r3, UP
    blx r3
    sub r0, r0, #1
    cmp r0, #1
    addhi r9, r9, #1
    ldr r1, [r10, #0x100]
    cmp r1, r8
    bne 1b
    dmb
    isb
    mov r7, #30
2:  bl check
    subs r7, r7, #1
    bne 2b
    str r9, [r10, #4]
    str r8, [r10, #12]
    dmb
    str r8, [r10, #0x140]
    add r8, r8, #1
    cmp r8, #ROUNDS
    bls next
1:  wfi
    b 1b

@ Maps for round r8: odd rounds use the second page of each pair, UP the other way round.
map:
    and r0, r8, #1
    set r1, CODE + 0x832
    add r1, r1, r0, lsl #12
    set r2, LOW_A
    str r1, [r2]
    add r1, r1, #0x4000
    str r1, [r2, #12]
    eor r0, r0, #1
    set r1, CODE + 0x32
    add r1, r1, r0, lsl #12
    set r2, HIGH
    str r1, [r2]
    eor r0, r0, #1
    set r1, 0x80220c02              @ section, not global
    add r1, r1, r0, lsl #20
    set r2, TABLE_A
    str r1, [r2, #32]
    bx lr

switch:                             @ through ASID 0, as the kernel does
    mov r2, #0
    mcr p15, 0, r2, c13, c0, 1
    isb
    mcr p15, 0, r0, c2, c0, 0
    isb
    mcr p15, 0, r1, c13, c0, 1
    isb
    bx lr

@ Counts wrong results for round r8 in r9.
check:
    mov r12, lr
    and r6, r8, #1
    set r3, LOW
    blx r3
    sub r0, r0, #1
    cmp r0, r6
    addne r9, r9, #1
    set r3, JOIN
    blx r3
    sub r0, r0, #101
    cmp r0, r6
    addne r9, r9, #1
    set r3, BIG + 0x40000
    blx r3
    sub r0, r0, #1
    cmp r0, r6
    addne r9, r9, #1
    mov lr, r12
check_up:
    mov r12, lr
    and r6, r8, #1
    set r3, UP
    blx r3
    rsb r0, r0, #2
    cmp r0, r6
    addne r9, r9, #1
    bx r12
