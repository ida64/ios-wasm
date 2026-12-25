@ Small programs for scripts/jit-lab.mjs --program. Results go to 0x80300000. Loaded at the start of
@ DRAM, which is also physical address 0, so the vectors work with the MMU off.
.syntax unified
.arch armv7-a
.arch_extension idiv
.fpu neon-vfpv4
.arm
.text
vectors:
    b start
    b .
    b on_svc
    b .
    b on_abort
    b .
    b .
    b .
on_svc:
    add r11, r11, #1
    movs pc, lr
on_abort:                       @ skip the faulting instruction
    add r11, r11, #1
    subs pc, lr, #4
.org 0x100
start:
    movw r10, #0
    movt r10, #0x8030
    mrc p15, 0, r0, c0, c0, 5
    tst r0, #3
    mov r1, #0x10000
    movt r1, #0x8038
    addeq sp, r1, #0x1000
    addne sp, r1, #0x2000
    cps #0x17
    add sp, r1, #0x3000
    cps #0x13
    mrc p15, 0, r0, c1, c0, 2
    orr r0, r0, #0xf00000
    mcr p15, 0, r0, c1, c0, 2
    isb
    mov r0, #0x40000000
    vmsr fpexc, r0
    mrc p15, 0, r0, c0, c0, 5
    tst r0, #3
    bne second

    @ 0: loop with flags
    movw r1, #0x86a0
    movt r1, #1
    mov r0, #0
1:  add r0, r0, r1
    eor r0, r0, r0, ror #7
    subs r1, r1, #1
    bne 1b
    str r0, [r10, #0]

    @ 1: LDM/STM copy and byte checksum, unaligned words
    movw r1, #0
    movt r1, #0x8031
    mov r2, #4096
    mov r3, #17
1:  mul r3, r3, r2
    add r3, r3, #99
    str r3, [r1], #4
    subs r2, r2, #1
    bne 1b
    mov r9, #20
2:  movw r0, #0
    movt r0, #0x8031
    add r1, r0, #0x8000
    mov r2, #512
1:  ldmia r0!, {r3-r8, r12, lr}
    stmia r1!, {r3-r8, r12, lr}
    subs r2, r2, #1
    bne 1b
    subs r9, r9, #1
    bne 2b
    mov r2, #0x3f00
    sub r1, r1, #0x4000
    mov r0, #0
1:  ldrb r3, [r1, r2]
    ldr r4, [r1, r2, lsr #1]
    add r0, r4, r0, ror #3
    sub r0, r0, r3
    subs r2, r2, #1
    bpl 1b
    str r0, [r10, #4]

    @ 2: Thumb CRC with IT blocks
    blx crc
    str r0, [r10, #8]

    @ 3: alignment faults in a hot loop; 4: SVC in a hot loop
    mov r11, #0
    movw r1, #1000
    add r2, r10, #0x100
    add r2, r2, #2
1:  ldrd r4, r5, [r2]           @ always faults
    subs r1, r1, #1
    bne 1b
    str r11, [r10, #12]
    mov r11, #0
    movw r1, #1000
1:  svc #1
    subs r1, r1, #1
    bne 1b
    str r11, [r10, #16]

    @ 5: patched function, with cache maintenance
    mov r9, #0
    mov r8, #0
    adr r7, patched
    movw r6, #0x0000            @ movw r0, #0
    movt r6, #0xe300
1:  add r5, r6, r8
    str r5, [r7]
    mcr p15, 0, r7, c7, c11, 1
    dsb
    mcr p15, 0, r7, c7, c5, 1
    dsb
    isb
    mov r4, #60
2:  bl patched
    add r9, r9, r0
    subs r4, r4, #1
    bne 2b
    add r8, r8, #1
    cmp r8, #200
    bne 1b
    str r9, [r10, #20]

    @ 6: plain data in the code page, no maintenance: seen by a function, and in the same block
    mov r9, #0
    movw r8, #3000
    adr r7, datum
1:  str r8, [r7]
    ldr r1, datum
    add r9, r9, r1
    add r5, r8, #5
    str r5, [r7]
    bl read_datum
    add r9, r9, r0, lsl #1
    subs r8, r8, #1
    bne 1b
    str r9, [r10, #24]

    @ 7, 8: VFP and NEON
    vmov.f32 s0, #1.0
    vmov.f32 s1, #0.5
    vmov.i32 q2, #3
    vmov.i32 q3, #0
    movw r1, #5000
1:  vadd.f32 s0, s0, s1
    vmul.f32 s2, s0, s1
    vcvt.f64.f32 d2, s2
    vcmp.f64 d2, #0
    vmrs APSR_nzcv, fpscr
    vaddgt.f32 s0, s0, s1
    vmla.i32 q3, q2, q2
    vadd.i32 q2, q2, q3
    vext.8 q3, q3, q2, #3
    subs r1, r1, #1
    bne 1b
    vstr s0, [r10, #28]
    vmov r0, r1, d6
    eor r0, r0, r1
    vmov r1, r2, d5
    eor r0, r0, r1
    str r0, [r10, #32]

    @ 9: both cores count with exclusives; 10, 11: code patched for the other core
    movw r0, #0x1220
    movt r0, #0x3f10
    mov r1, #3
    str r1, [r0]
    bl count
    add r7, r10, #0x200
    adr r6, shared
    mov r8, #1
    movw r5, #0x0000
    movt r5, #0xe300
1:  add r4, r5, r8
    str r4, [r6]
    mcr p15, 0, r6, c7, c11, 1
    dsb
    mcr p15, 0, r6, c7, c5, 1
    mcr p15, 0, r0, c7, c1, 0   @ ICIALLUIS
    dsb
    isb
    str r8, [r7]                @ version published
    dmb
2:  ldr r0, [r7, #64]           @ version seen
    cmp r0, r8
    bne 2b
    add r8, r8, #1
    cmp r8, #400
    bne 1b
    ldr r0, [r10, #0x140]
    str r0, [r10, #36]
    movw r0, #0xd0e
    str r0, [r10, #60]
1:  wfi
    b 1b

second:
    bl count
    add r7, r10, #0x200
    mov r8, #1
    mov r9, #0
1:  mov r6, #40                 @ keep the function hot
2:  bl shared
    subs r6, r6, #1
    bne 2b
3:  ldr r1, [r7]
    cmp r1, r8
    bne 3b
    dmb
    isb
    bl shared
    cmp r0, r8
    addne r9, r9, #1
    str r9, [r10, #40]
    str r8, [r7, #64]
    add r8, r8, #1
    cmp r8, #400
    bne 1b
    str r8, [r10, #44]
1:  wfi
    b 1b

count:
    movw r1, #50000
    add r2, r10, #0x140
1:  ldrex r3, [r2]
    add r3, r3, #1
    strex r12, r3, [r2]
    cmp r12, #0
    bne 1b
    subs r1, r1, #1
    bne 1b
    bx lr

.align 6
patched:
    movw r0, #0
    bx lr
.align 6
read_datum:
    ldr r0, datum
    bx lr
datum: .word 0
.align 6
shared:
    movw r0, #0
    bx lr

.thumb
.thumb_func
crc:
    push {r4-r7, lr}
    movw r1, #0
    movt r1, #0x8031
    mov r0, #-1
    movw r7, #0x8320
    movt r7, #0xedb8
    mov r2, #2048
1:  ldrb r3, [r1], #1
    eors r0, r3
    movs r4, #8
2:  tst r0, #1
    lsr r0, r0, #1
    it ne
    eorne r0, r7
    subs r4, #1
    bne 2b
    cbz r3, 3f
    ands r5, r3, #6
    ittee eq
    addeq r0, #7
    rsbeq r6, r3, #0
    movne r6, r5
    eorne r0, r6
    adds r0, r0, r6
    adc r0, r0, #0
3:  subs r2, #1
    bne 1b
    pop {r4-r7, pc}
