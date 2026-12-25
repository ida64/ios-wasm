//! Hand-written cases for behaviour that random operands rarely reach.
use crate::case::{Case, DATA_VA, Insn, Isa};

/// Set, mode, name, initial `r0-r3`, CPSR flags, source. r4 points into the data pages, r5 is
/// 4 bytes before the end of the last mapped page, and `d0`-`d3` hold integers and floats.
type Row = (Isa, u32, &'static str, [u32; 4], u32, &'static str);
const C: u32 = 1 << 29;
const V: u32 = 1 << 28;
const A: Isa = Isa::A32;
const T: Isa = Isa::T32;

const ROWS: &[Row] = &[
    // Shifter operand at the amounts where the carry comes from somewhere else.
    (A, 0x10, "lsl-reg-0-keeps-carry", [0x8000_0001, 0, 0, 0], C, "movs r2, r0, lsl r1"),
    (A, 0x10, "lsl-reg-32", [0x8000_0001, 32, 0, 0], 0, "movs r2, r0, lsl r1"),
    (A, 0x10, "lsl-reg-33", [0x8000_0001, 33, 0, 0], C, "movs r2, r0, lsl r1"),
    (A, 0x10, "lsr-reg-32", [0x8000_0001, 32, 0, 0], 0, "movs r2, r0, lsr r1"),
    (A, 0x10, "lsr-reg-33", [0x8000_0001, 33, 0, 0], C, "movs r2, r0, lsr r1"),
    (A, 0x10, "asr-reg-255", [0x8000_0001, 255, 0, 0], 0, "movs r2, r0, asr r1"),
    (A, 0x10, "ror-reg-32", [0x8000_0001, 32, 0, 0], 0, "movs r2, r0, ror r1"),
    (A, 0x10, "shift-uses-low-byte", [0x8000_0001, 0x100, 0, 0], C, "movs r2, r0, lsr r1"),
    (A, 0x10, "lsr-imm-32", [0x8000_0001, 0, 0, 0], 0, "movs r2, r0, lsr #32\n asrs r3, r0, #32"),
    (A, 0x10, "rrx", [3, 0, 0, 0], C, "rrxs r2, r0\n rrxs r3, r0"),
    (A, 0x10, "rotated-imm-carry", [0, 0, 0, 0], C, "movs r2, #0x3fc\n movs r3, #0xf000000f"),
    (A, 0x10, "sbc-borrow-chain", [0, 1, 0, 0], C, "subs r2, r0, r1\n sbcs r3, r0, r0\n rscs r0, r1, #0"),
    (A, 0x10, "adc-overflow", [0x7fff_ffff, 0, 0, 0], C, "adcs r2, r0, #0"),
    // Division never traps.
    (A, 0x10, "div-by-zero", [7, 0, 0, 0], 0, "sdiv r2, r0, r1\n udiv r3, r0, r1"),
    (A, 0x10, "div-overflow", [0x8000_0000, 0xffff_ffff, 0, 0], 0, "sdiv r2, r0, r1\n udiv r3, r0, r1"),
    (A, 0x10, "umaal-max", [!0, !0, !0, !0], 0, "umaal r2, r3, r0, r1"),
    (A, 0x10, "smlad-q", [0x7fff_ffff, 0x7fff_7fff, 0x8000_8000, 0], 0, "smlad r3, r2, r2, r0"),
    // PC as an operand.
    (A, 0x10, "pc-reads", [0; 4], 0, "mov r0, pc\n add r1, pc, #4\n sub r2, pc, r0\n ldr r3, [pc, #-8]"),
    (T, 0x10, "pc-reads-t", [0; 4], 0, "mov r0, pc\n nop\n mov r1, pc\n adr r2, . + 8\n ldr r3, [pc, #0]\n sub r3, pc, #3"),
    (T, 0x10, "ldrd-literal", [0; 4], 0, "nop\n ldrd r0, r1, [pc, #8]"),
    // Direct branches at both ends of their range, and interworking.
    (A, 0x10, "b-forward-limit", [0; 4], 0, "b . + 0x2000004"),
    (A, 0x10, "bl-backward-limit", [0; 4], 0, "bl . - 0x1fffff8"),
    (A, 0x10, "blx-reg-lr", [0; 4], 0, "adr r0, 1f + 1\n blx r0\n nop\n1: .inst 0xbeffbeff"),
    (T, 0x10, "bl-forward-limit", [0; 4], 0, "bl . + 0x1000002"),
    (T, 0x10, "bl-backward-limit", [0; 4], 0, "bl . - 0xfffffc"),
    (T, 0x10, "blx-from-halfword", [0; 4], 0, "nop\n blx 1f\n nop\n nop\n1: .inst.w 0xe12fff7f"),
    (T, 0x10, "beq-w-limit", [0; 4], 1 << 30, ".inst.w 0xf03fafff"),
    (T, 0x10, "bx-pc", [0; 4], 0, "bx pc\n nop\n .inst.w 0xe12fff7f"),
    (T, 0x10, "loop", [5, 0, 0, 0], 0, "1: adds r1, r1, r0\n subs r0, #1\n bne 1b\n cbz r0, 2f\n movs r2, #9\n2: movs r3, #1"),
    (A, 0x10, "loop", [5, 0, 0, 0], 0, "1: add r1, r1, r0\n subs r0, r0, #1\n bne 1b\n mov r3, #1"),
    // IT blocks: branches out, faults and traps inside, flags set inside and used afterwards.
    (T, 0x10, "it-flags-change-inside", [1, 1, 0, 0], 0, "cmp r0, r1\n itte eq\n subeq r0, #5\n cmpeq r0, #0\n movne r2, #7\n mov r3, #1"),
    (T, 0x10, "it-branch-last", [1, 1, 0, 0], 1 << 30, "itt eq\n moveq r2, #3\n beq 1f\n movs r3, #1\n1: movs r0, #2"),
    (T, 0x10, "it-svc", [0; 4], 1 << 30, "ite eq\n svceq #1\n movne r0, #1"),
    (T, 0x10, "it-fault", [0x20, 0, 0, 0], 1 << 30, "itett eq\n moveq r2, #3\n movne r3, #3\n ldreq r1, [r0]\n moveq r0, #1"),
    (T, 0x10, "it-undefined", [0; 4], 1 << 30, "itt eq\n moveq r2, #3\n .inst.n 0xde00"),
    (T, 0x10, "it-vadd", [0; 4], 0, "ite eq\n vaddeq.f32 s0, s1, s2\n vaddne.f64 d3, d2, d3"),
    // Base registers survive an abort anywhere in the transfer.
    (A, 0x10, "ldm-abort-writeback", [0; 4], 0, "ldmia r5!, {r0-r3}"),
    (A, 0x10, "stm-abort-writeback", [1, 2, 3, 4], 0, "stmia r5!, {r0-r3}"),
    (A, 0x10, "ldr-abort-pre-index", [0; 4], 0, "ldr r0, [r5, #8]!"),
    (A, 0x10, "ldr-abort-post-index", [0; 4], 0, "add r5, r5, #4\n ldr r0, [r5], #4"),
    (A, 0x10, "strd-abort", [1, 2, 3, 4], 0, "strd r0, r1, [r5], #8"),
    (A, 0x10, "vldm-abort", [0; 4], 0, "vldmia r5!, {d0-d3}"),
    (A, 0x10, "ldr-crosses-into-hole", [0; 4], 0, "ldr r0, [r5, #2]"),
    (T, 0x10, "push-pop", [1, 2, 3, 4], 0, "mov r6, sp\n mov sp, r4\n push {r0-r3, lr}\n pop {r0, r1}\n pop.w {r2, r3, r7}\n mov sp, r6"),
    (T, 0x10, "tbb", [2, 0, 0, 0], 0, "tbb [pc, r0]\n1: .byte (2f - 1b) / 2, (2f - 1b) / 2, (3f - 1b) / 2, 0\n2: movs r1, #1\n3: movs r2, #1"),
    // Exclusives.
    (A, 0x10, "atomic-add", [0; 4], 0, "1: ldrex r0, [r4]\n add r0, r0, #1\n strex r1, r0, [r4]\n cmp r1, #0\n bne 1b\n ldr r2, [r4]"),
    (A, 0x10, "ldrex-unaligned", [0; 4], 0, "add r4, r4, #2\n ldrex r0, [r4]"),
    // Saturation, GE flags and packing.
    (A, 0x10, "sel-by-ge", [0x8001_7fff, 0x0001_8001, 0, 0], 0, "sadd16 r2, r0, r1\n sel r3, r0, r1\n uadd8 r2, r0, r1\n sel r2, r0, r1"),
    (A, 0x10, "qdadd-double-saturation", [0x7fff_ffff, 0x7fff_ffff, 0, 0], 0, "qdadd r2, r0, r1\n mrs r3, cpsr"),
    (A, 0x10, "ssat-asr-32", [0x8000_0000, 0x7fff_ffff, 0, 0], 0, "ssat r2, #1, r0, asr #32\n usat r3, #0, r1, lsl #4"),
    // Privileged state.
    (A, 0x13, "cps-to-irq-bank", [1, 2, 3, 4], 0, "cps #0x12\n mov sp, r0\n cps #0x1f\n mov sp, r1\n cps #0x13\n mov r2, sp"),
    (A, 0x13, "fiq-banks", [1, 2, 3, 4], 0, "cps #0x11\n mov r8, r0\n mov r12, r1\n cps #0x13\n mov r2, r8"),
    (A, 0x10, "user-cannot-change-mode", [0x13, 0, 0, 0], 0, "msr cpsr_c, r0\n cps #0x13\n mrs r1, cpsr"),
    (A, 0x13, "msr-mode", [0x1f, 0, 0, 0], V, "msr cpsr_c, r0\n mrs r1, cpsr"),
    (A, 0x10, "user-reads-spsr-after-svc", [0; 4], 0, "svc #0x123"),
    // Floating point: rounding, defaults and flags.
    (A, 0x10, "vfp-flag-transfer", [0; 4], 0, "vcmp.f64 d2, d2\n vmrs APSR_nzcv, fpscr\n movvs r0, #1\n moveq r1, #1"),
    (A, 0x10, "vfp-round-modes", [0x0040_0000, 0x0080_0000, 0x00c0_0000, 0], 0, "vmsr fpscr, r0\n vdiv.f32 s4, s5, s6\n vmsr fpscr, r1\n vdiv.f32 s7, s5, s6\n vmsr fpscr, r2\n vcvtr.s32.f32 s8, s5\n vmrs r3, fpscr"),
    (A, 0x10, "vfma-single-rounding", [0; 4], 0, "vfma.f64 d3, d2, d2\n vfnms.f32 s4, s5, s6\n vmla.f64 d1, d2, d2"),
    (A, 0x10, "vmov-lanes", [0x1122_3344, 0, 0, 0], 0, "vmov.8 d0[7], r0\n vmov.16 d1[2], r0\n vmov.s8 r1, d0[7]\n vmov.u16 r2, d1[2]\n vdup.8 q8, r0"),
    (A, 0x10, "neon-saturation-sticky", [0; 4], 0, "vmov.i32 q0, #0x7f000000\n vqadd.s32 q1, q0, q0\n vmov.i32 q0, #0\n vqadd.s32 q2, q0, q0\n vmrs r0, fpscr"),
    (A, 0x10, "neon-structures", [0; 4], 0, "vld3.8 {d0, d1, d2}, [r4]!\n vst4.16 {d0, d2, d4, d6}, [r4:64]\n vld1.32 {d7[]}, [r4]\n vld2.8 {d8[3], d9[3]}, [r4], r0"),
    (A, 0x10, "neon-misaligned-hint", [0; 4], 0, "add r4, r4, #4\n vld1.64 {d0}, [r4:64]"),
];

/// Assembler source and instruction set of every row.
pub fn sources() -> impl Iterator<Item = (String, bool)> {
    ROWS.iter().map(|(isa, .., source)| {
        let thumb = *isa != Isa::A32;
        (format!(".syntax unified\n.arch_extension idiv\n.arch_extension virt\n{}\n{source}\n", if thumb { ".thumb" } else { ".arm" }), thumb)
    })
}

pub fn cases(assemble: impl Fn(&str) -> Result<Vec<u8>, String>) -> Result<Vec<Case>, String> {
    ROWS.iter().zip(sources()).map(|(row, (source, thumb))| Ok(case(row, &assemble(&source).map_err(|e| format!("{}: {e}", row.2))?, thumb))).collect()
}
/// From machine code made elsewhere, in the order of `sources`.
pub fn cases_from(code: &[Vec<u8>]) -> Vec<Case> { ROWS.iter().zip(sources()).zip(code).map(|((row, (_, thumb)), code)| case(row, code, thumb)).collect() }

fn case(&(_, mode, name, registers, flags, _): &Row, bytes: &[u8], thumb: bool) -> Case {
    let mut case = Case::new("hand", name, thumb);
    case.cpu.cpsr = case.cpu.cpsr & !0x1f | mode | flags;
    case.cpu.r[..4].copy_from_slice(&registers);
    case.cpu.r[4] = DATA_VA + 0x800;
    case.cpu.r[5] = DATA_VA + 0x2ffc;
    case.cpu.r[6..13].copy_from_slice(&[6, 7, 0x88, 0x99, 0xaa, 0xbb, 0xcc]);
    for (i, sp) in case.cpu.banked_sp.iter_mut().enumerate() { *sp = DATA_VA + 0x400 + i as u32 * 0x40 }
    for spsr in &mut case.cpu.spsr { *spsr = 0x10 }
    case.cpu.r[13] = DATA_VA + 0x700;
    case.cpu.r[14] = 0x1234_5678;
    case.cpu.d[..4].copy_from_slice(&[0x0123_4567_89ab_cdef, 0x3f80_0000_7fc0_0001, 0x3ff5_5555_5555_5555, 0x4040_0000_40e0_0000]);
    for (i, b) in case.data.iter_mut().enumerate() { *b = (i * 7 + (i >> 8)) as u8 }
    case.code = decode(bytes, thumb);
    case
}

fn decode(bytes: &[u8], thumb: bool) -> Vec<Insn> {
    if !thumb { return bytes.chunks_exact(4).map(|w| Insn { word: u32::from_le_bytes(w.try_into().unwrap()), isa: Isa::A32 }).collect() }
    let mut halves = bytes.chunks_exact(2).map(|h| u16::from_le_bytes([h[0], h[1]]) as u32);
    let mut out = Vec::new();
    while let Some(first) = halves.next() {
        match (first >> 11 >= 0x1d).then(|| halves.next()).flatten() {
            Some(second) => out.push(Insn { word: first << 16 | second, isa: Isa::T32 }),
            None => out.push(Insn { word: first, isa: Isa::T16 }),
        }
    }
    out
}
