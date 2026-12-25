@ Code patched by core 0 while core 1 calls it, for scripts/jit-lab.mjs --program. Use --hot 1: pages
@ that are rewritten often need 32 times the executions before they are translated.
@ Results at 0x80300000: wrong results on core 0 and core 1, results on core 1 that were neither the old
@ nor the new value, aborts, rounds on core 0 and core 1; all but the rounds must be 0.
@ Rounds take turns: a store and invalidation by address, a store and invalidate-all, STM and
@ invalidation by address, and a store while core 1 sleeps.
.syntax unified
.arch armv7-a
.arm
.text
.ifndef ROUNDS
.equ ROUNDS, 40000
.endif
.ifndef CALLS
.equ CALLS, 1000                   @ enough for the new code to be translated within its round
.endif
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
    set r0, 0x8030000c
    ldr r1, [r0]
    add r1, r1, #1
    str r1, [r0]
    b .
.org 0x100
start:
    set r10, 0x80300000
    set r5, far                     @ another page, reached through the jump cache
    mov r9, #0
    mov r11, #0
    mov r8, #1
    mrc p15, 0, r0, c0, c0, 5
    tst r0, #3
    bne second
    set r0, 0x3f101220              @ start core 1
    mov r1, #3
    str r1, [r0]

round:
    and r2, r8, #0xff0              @ movw r0, #(r8 & 0xfff)
    and r3, r8, #0xf
    orr r2, r2, r3
    and r3, r8, #0xf00
    orr r2, r2, r3
    set r3, 0xe3000000
    orr r2, r2, r3
    set r3, 0xe12fff1e              @ bx lr
    adr r1, near
    and r0, r8, #3
    cmp r0, #2
    stmiaeq r1, {r2, r3}
    stmiaeq r5, {r2, r3}
    strne r2, [r1]
    strne r2, [r5]
    set r4, datum                   @ a literal in a code page: data, so no maintenance
    str r8, [r4]
    mcr p15, 0, r1, c7, c11, 1
    mcr p15, 0, r5, c7, c11, 1
    dsb
    cmp r0, #1
    mcreq p15, 0, r1, c7, c1, 0
    mcrne p15, 0, r1, c7, c5, 1
    mcrne p15, 0, r5, c7, c5, 1
    dsb
    isb
    str r8, [r10, #0x100]           @ published after the DSB
    dmb
    bl check
1:  ldr r0, [r10, #0x140]
    cmp r0, r8
    bne 1b
    dmb
    str r9, [r10, #0]
    str r8, [r10, #16]
    add r8, r8, #1
    set r0, ROUNDS
    cmp r8, r0
    bls round
    movw r0, #0xd0e
    str r0, [r10, #60]
1:  wfi
    b 1b

second:
    @ the value of this round or the one before until the round is announced
1:  bl near
    bl either
    blx r5
    bl either
    and r0, r8, #3
    cmp r0, #3
    bne 2f
    mov r0, #400                    @ sleep until the timer is due, which needs no handler
    mcr p15, 0, r0, c14, c3, 0
    mov r0, #1
    mcr p15, 0, r0, c14, c3, 1
    isb
    wfi
    mov r0, #0
    mcr p15, 0, r0, c14, c3, 1
2:  ldr r1, [r10, #0x100]
    cmp r1, r8
    bne 1b
    dmb
    isb
    bl check
    str r9, [r10, #4]
    str r11, [r10, #8]
    str r8, [r10, #20]
    dmb
    str r8, [r10, #0x140]
    add r8, r8, #1
    set r0, ROUNDS
    cmp r8, r0
    bls 1b
1:  wfi
    b 1b

either:
    sub r1, r8, r0
    ubfx r1, r1, #0, #12
    cmp r1, #1
    addhi r11, r11, #1
    bx lr

@ Counts wrong results for round r8 in r9.
check:
    mov r12, lr
    ubfx r6, r8, #0, #12
    set r7, CALLS
1:  bl near
    cmp r0, r6
    addne r9, r9, #1
    blx r5
    cmp r0, r6
    addne r9, r9, #1
    set r3, literal
    blx r3
    cmp r0, r8
    addne r9, r9, #1
    subs r7, r7, #1
    bne 1b
    bx r12

.balign 64
near:
    movw r0, #0
    bx lr

.org 0x1000
far:
    movw r0, #0
    bx lr
.org 0x2000
literal:
    ldr r0, datum
    bx lr
datum: .word 0
