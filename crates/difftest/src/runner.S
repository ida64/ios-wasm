@ Bare-metal case runner for QEMU's `virt` machine. Loaded at 0x80000000, one read-only page.
@ For every slot: load the complete state, enter the case through an exception return, and save
@ the complete state in whatever exception ends it. Field offsets are mirrored in image.rs.
.syntax unified
.arch armv7-a
.arch_extension virt
.fpu neon-vfpv4
.arm

.equ DATA,   0x80001000      @ the only writable page a privileged case can see
.equ FRAME,  0x100           @ in DATA: copy of the r0-r15 load frame
.equ CUR,    0x80            @ in DATA: output area of the running case
.equ HEADER, 0x80100000      @ count, next index, running index, done
.equ SLOTS,  0x80104000      @ physical address of each slot
.equ L1,     0x80004000
.equ SCTLR_BASE, 0x00c5187d  @ MMU, caches, no alignment checks, vectors at VBAR, no AFE/TRE

vectors:
    b reset
    b v_und
    b v_svc
    b v_pabt
    b v_dabt
    b v_5
    b v_irq
    b v_fiq

.macro entry name, number
\name:
    str r0, [pc, #(0x1000 - (. + 8 - vectors))]
    mov r0, #\number
    b common
.endm
    entry v_und, 1
    entry v_svc, 2
    entry v_pabt, 3
    entry v_dabt, 4
    entry v_5, 5
    entry v_irq, 6
    entry v_fiq, 7

common:
    str r1, [pc, #(0x1004 - (. + 8 - vectors))]
    ldr r1, =DATA + 8
    stm r1, {r2-r12}
    mrs r4, spsr
    mov r5, lr
    mrs r6, cpsr
    mov r2, #1
    mcr p15, 0, r2, c2, c0, 2       @ TTBCR.N = 1: this page and the slots come from TTBR1
    ldr r2, =SCTLR_BASE
    mcr p15, 0, r2, c1, c0, 0
    ldr r2, =0x55555555
    mcr p15, 0, r2, c3, c0, 0
    mcr p15, 0, r2, c8, c7, 0
    dsb
    isb
    cpsid aif
    ldr r1, =DATA
    ldr r7, [r1, #CUR]
    mov r3, #0
1:  ldr r2, [r1, r3]
    str r2, [r7, r3]
    add r3, r3, #4
    cmp r3, #52
    bne 1b
    str r0, [r7, #0x3c]
    str r4, [r7, #0x40]
    str r6, [r7, #0x6c]
    str r5, [r7, #0x70]
    mrc p15, 0, r2, c5, c0, 0
    str r2, [r7, #0x4c]
    mrc p15, 0, r2, c6, c0, 0
    str r2, [r7, #0x50]
    mrc p15, 0, r2, c5, c0, 1
    str r2, [r7, #0x54]
    mrc p15, 0, r2, c6, c0, 2
    str r2, [r7, #0x58]
    mrc p15, 0, r2, c13, c0, 1
    str r2, [r7, #0x5c]
    mrc p15, 0, r2, c7, c4, 0
    str r2, [r7, #0x60]
    mrc p15, 0, r2, c13, c0, 2
    str r2, [r7, #0x64]
    mrc p15, 0, r2, c13, c0, 3
    str r2, [r7, #0x68]
    mov r2, #0xf00000
    mcr p15, 0, r2, c1, c0, 2
    isb
    vmrs r2, fpexc
    str r2, [r7, #0x48]
    mov r2, #0x40000000
    vmsr fpexc, r2
    vmrs r2, fpscr
    str r2, [r7, #0x44]
    add r2, r7, #0x100
    vstmia r2!, {d0-d15}
    vstmia r2!, {d16-d31}
    cps #0x1f
    str sp, [r7, #0x80]
    str lr, [r7, #0x84]
    cps #0x13
    add r2, r7, #0x88
    str sp, [r2], #4
    str lr, [r2], #4
    mrs r3, spsr
    str r3, [r2], #4
    cps #0x17
    str sp, [r2], #4
    str lr, [r2], #4
    mrs r3, spsr
    str r3, [r2], #4
    cps #0x12
    str sp, [r2], #4
    str lr, [r2], #4
    mrs r3, spsr
    str r3, [r2], #4
    cps #0x11
    stmia r2!, {r8-r12}
    str sp, [r2], #4
    str lr, [r2], #4
    mrs r3, spsr
    str r3, [r2], #4
    cps #0x1b
    str sp, [r7, #0x34]
    str lr, [r7, #0x38]
    mrs r3, spsr
    str r3, [r7, #0x74]
    ldr r2, =0x600dca5e
    str r2, [r7, #0x200]
    b next

reset:
    cpsid aif, #0x13
    ldr r0, =vectors_va
    mcr p15, 0, r0, c12, c0, 0
    ldr r0, =L1
    mcr p15, 0, r0, c2, c0, 0
    mcr p15, 0, r0, c2, c0, 1
    mov r0, #1
    mcr p15, 0, r0, c2, c0, 2
    ldr r0, =0x55555555
    mcr p15, 0, r0, c3, c0, 0
    mcr p15, 0, r0, c8, c7, 0
    dsb
    isb
    ldr r0, =SCTLR_BASE
    mcr p15, 0, r0, c1, c0, 0
    isb

next:
    ldr r0, =HEADER
    ldm r0, {r1, r2}
    cmp r2, r1
    beq finished
    str r2, [r0, #8]
    add r3, r2, #1
    str r3, [r0, #4]
    ldr r0, =SLOTS
    ldr r7, [r0, r2, lsl #2]
    ldr r1, =DATA
    add r2, r7, #0x400
    str r2, [r1, #CUR]
    add r1, r1, #FRAME
    mov r3, #0
1:  ldr r2, [r7, r3]
    str r2, [r1, r3]
    add r3, r3, #4
    cmp r3, #64
    bne 1b
    mov r2, #0xf00000
    mcr p15, 0, r2, c1, c0, 2
    isb
    mov r2, #0x40000000
    vmsr fpexc, r2
    add r2, r7, #0x100
    vldmia r2!, {d0-d15}
    vldmia r2!, {d16-d31}
    ldr r2, [r7, #0x44]
    vmsr fpscr, r2
    cps #0x1f
    ldr sp, [r7, #0x80]
    ldr lr, [r7, #0x84]
    cps #0x13
    add r2, r7, #0x88
    ldr sp, [r2], #4
    ldr lr, [r2], #4
    ldr r3, [r2], #4
    msr spsr_cxsf, r3
    cps #0x17
    ldr sp, [r2], #4
    ldr lr, [r2], #4
    ldr r3, [r2], #4
    msr spsr_cxsf, r3
    cps #0x12
    ldr sp, [r2], #4
    ldr lr, [r2], #4
    ldr r3, [r2], #4
    msr spsr_cxsf, r3
    cps #0x11
    ldmia r2!, {r8-r12}
    ldr sp, [r2], #4
    ldr lr, [r2], #4
    ldr r3, [r2], #4
    msr spsr_cxsf, r3
    cps #0x1b
    ldr r2, [r7, #0x40]
    msr spsr_cxsf, r2
    ldr r2, [r7, #0x48]
    vmsr fpexc, r2
    ldr r2, [r7, #0x60]
    mcr p15, 0, r2, c1, c0, 2
    ldr r2, [r7, #0x5c]
    mcr p15, 0, r2, c13, c0, 1
    ldr r2, [r7, #0x64]
    mcr p15, 0, r2, c10, c2, 0
    ldr r2, [r7, #0x68]
    mcr p15, 0, r2, c10, c2, 1
    ldr r2, [r7, #0x6c]
    mcr p15, 0, r2, c13, c0, 2
    ldr r2, [r7, #0x70]
    mcr p15, 0, r2, c13, c0, 3
    mov r2, #0
    mcr p15, 0, r2, c5, c0, 0
    mcr p15, 0, r2, c6, c0, 0
    mcr p15, 0, r2, c5, c0, 1
    mcr p15, 0, r2, c6, c0, 2
    mcr p15, 0, r2, c7, c4, 0
    clrex
    ldr r1, [r7, #0x4c]
    ldr r2, [r7, #0x50]
    ldr r3, [r7, #0x54]
    ldr r4, [r7, #0x58]
    ldr r0, =DATA + FRAME
    mcr p15, 0, r2, c2, c0, 0
    mcr p15, 0, r3, c2, c0, 2
    mcr p15, 0, r1, c1, c0, 0
    mcr p15, 0, r4, c3, c0, 0
    mcr p15, 0, r2, c8, c7, 0
    dsb
    isb
    ldm r0, {r0-r15}^

finished:
    ldr r0, =HEADER
    mov r1, #1
    str r1, [r0, #12]
    dsb
    ldr r0, =0x84000008             @ PSCI SYSTEM_OFF
    hvc #0
    b .

.equ vectors_va, 0x80000000
.ltorg
