//! Cases whose instructions depend on each other or on system state.
use super::{MODES, base, fill, pointer, single, spsr, target};
use crate::case::*;
use crate::rng::Rng;
use n42_core::cpu::state::CPSR_T;

/// The privileged modes with an SPSR.
const BANKED: [u32; 5] = [0x13, 0x17, 0x1b, 0x12, 0x11];

fn arm(word: u32) -> Insn { Insn { word, isa: Isa::A32 } }
fn wide(word: u32) -> Insn { Insn { word, isa: Isa::T32 } }
fn poke(case: &mut Case, va: u32, value: u32) {
    let at = (va - DATA_VA) as usize;
    case.data[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn set_mode(case: &mut Case, mode: u32) { case.cpu.cpsr = case.cpu.cpsr & !0x1f | mode }

/// Load/store-exclusive sequences on r0 (address), r1 (another address), r2-r5 (data), r6 (status).
pub fn exclusive(rng: &mut Rng, class: &'static str, thumb: bool) -> Case {
    let mut case = base(rng, class, thumb);
    let kind = rng.below(4) as usize;
    let align = [4, 1, 2, 8][kind];
    let load = |n: u32, t: u32| if thumb {
        wide([0xe850_0f00, 0xe8d0_0f4f, 0xe8d0_0f5f, 0xe8d0_007f | (t + 1) << 8][kind] | n << 16 | t << 12)
    } else { arm([0xe190_0f9f, 0xe1d0_0f9f, 0xe1f0_0f9f, 0xe1b0_0f9f][kind] | n << 16 | t << 12) };
    let store = |n: u32, d: u32, t: u32| if thumb {
        wide([0xe840_0000 | d << 8, 0xe8c0_0f40 | d, 0xe8c0_0f50 | d, 0xe8c0_0070 | (t + 1) << 8 | d][kind] | n << 16 | t << 12)
    } else { arm([0xe180_0f90, 0xe1c0_0f90, 0xe1e0_0f90, 0xe1a0_0f90][kind] | n << 16 | d << 12 | t) };
    let clrex = if thumb { wide(0xf3bf_8f2f) } else { arm(0xf57f_f01f) };
    case.cpu.r[0] = DATA_VA + 0x400 + rng.below(0x400) & !(align - 1);
    case.cpu.r[1] = case.cpu.r[0] + 0x800;
    let (name, code) = match rng.below(8) {
        7 => {
            // A store in between changes what LDREX saw; an equal value may or may not matter.
            if rng.chance(30) { case.cpu.r[7] = 0; case.data.fill(0) }
            ("competing-store", vec![load(0, 2), if thumb { wide(0xf8c0_7000) } else { arm(0xe580_7000) }, store(0, 6, 4)])
        }
        0 => ("store-succeeds", vec![load(0, 2), store(0, 6, 4)]),
        1 => ("cleared", vec![load(0, 2), clrex, store(0, 6, 4)]),
        2 => ("second-store-fails", vec![load(0, 2), store(0, 6, 4), store(0, 7, 2)]),
        3 => ("store-alone", vec![store(0, 6, 4)]),
        4 => ("other-address", vec![load(0, 2), store(1, 6, 4)]),
        5 => ("reloaded", vec![load(0, 2), load(1, 2), store(1, 6, 4)]),
        _ => {
            // Faults: the load must raise them, or the store when the page is read-only.
            case.cpu.r[0] = if rng.chance(50) { VIEW_VA + rng.below(0x800) & !(align - 1) } else { pointer(rng, 1) };
            ("faults", vec![load(0, 2), store(0, 6, 4)])
        }
    };
    case.name = format!("{name}-{}", ["word", "byte", "half", "double"][kind]);
    case.code = code;
    case
}

/// VFP and NEON with FPEXC.EN clear or CPACR denying access.
pub fn fp_disabled(rng: &mut Rng) -> Case {
    let class = rng.pick(&["vfp-arith", "vfp-convert", "vfp-move", "vfp-mem", "neon-3same", "neon-2misc", "neon-mem"]);
    let index = rng.word();
    let mut case = single(rng, class, index);
    case.class = "fp-disabled";
    // Whether a disabled instruction that fails its condition traps is the implementation's choice.
    if !case.cpu.thumb() { if case.code[0].word >> 28 != 15 { case.code[0].word |= 0xe << 28; case.code[0].word &= 0xefff_ffff } }
    else { case.cpu.cpsr &= !0x0600_fc00 }
    match rng.below(4) {
        0 => case.cpu.fpexc = 0,
        1 => case.cpu.cp15.cpacr = 0,
        2 => case.cpu.cp15.cpacr = 5 << 20,
        _ => { case.cpu.fpexc = 0; case.cpu.cp15.cpacr = 5 << 20 }
    }
    case
}

pub fn undefined(rng: &mut Rng) -> Case {
    let thumb = rng.chance(50);
    let mut case = base(rng, "undefined", thumb);
    // Coprocessors other than 10, 11, 14 and 15 do not exist.
    let coprocessor = rng.pick(&[0u32, 1, 2, 3, 4, 5, 6, 7, 12, 13]) << 8;
    let transfer = 0x0c10_0000 | rng.word() & 0x01ef_00ff | 1 << 23 | 0x2000 | rng.below(12) << 16;
    let (name, word) = match rng.below(5) {
        0 => ("cdp-mcr-mrc", 0xee00_0000 | rng.word() & 0x00ff_00ff | 0x2000 | coprocessor),
        1 => ("ldc-stc", 0xe000_0000 | transfer | coprocessor),
        2 if thumb => ("t32-store-no-index", 0xf840_0800 | rng.below(13) << 16 | rng.below(13) << 12 | rng.below(256)),
        2 => ("parallel-group-0", 0xe600_0f10 | rng.word() & 0x0040_0000 | rng.below(13) << 16 | rng.below(13) << 12 | rng.below(13)),
        3 if thumb => ("t32-store-literal", 0xf8cf_0000 | rng.below(13) << 12 | rng.below(4096)),
        3 => ("media-unallocated", 0xe710_00b0 | rng.below(13) << 16 | rng.below(13) << 12 | rng.below(13)),
        _ => ("udf", if thumb { 0xf7f0_a000 | rng.word() & 0x000f_0fff } else { 0xe7f0_00f0 | rng.word() & 0x000f_ff0f }),
    };
    case.name = name.into();
    case.code.push(if thumb { wide(word) } else { arm(word) });
    case
}

/// A return state for the current mode's SPSR and an address that is valid in that state.
fn returning(rng: &mut Rng, case: &mut Case) -> (u32, u32) {
    let mode = bank(case.cpu.cpsr);
    let mut state = if mode == bank(0x1b) { case.cpu.cpsr } else { spsr(rng) };
    // Return into an IT block with one or two instructions left (mask bits 26:25 stay clear).
    if mode != bank(0x1b) && state & CPSR_T != 0 && rng.chance(30) { state |= rng.below(14) << 12 | rng.pick(&[0x800, 0x400, 0xc00]) }
    case.cpu.spsr[mode] = state;
    // Breakpoints around the code only stop the instruction set the case starts in.
    let same_set = (state ^ case.cpu.cpsr) & CPSR_T == 0;
    let to = loop { let to = target(rng, true) & !3; if same_set || to >> 12 != CODE_VA >> 12 { break to } };
    (state, if state & CPSR_T != 0 { to | rng.below(2) * 2 } else { to })
}

pub fn exception(rng: &mut Rng) -> Case {
    let thumb = rng.chance(40);
    let mut case = base(rng, "exception", thumb);
    let mode = rng.pick(&BANKED);
    let any_mode = rng.pick(&MODES);
    for sp in &mut case.cpu.banked_sp { *sp = pointer(rng, 4) }
    case.fenced = true;
    set_mode(&mut case, mode);
    let base_register = rng.below(8);
    let at = DATA_VA + 0x800 + rng.below(0x200) * 4;
    let (p, u, w) = (rng.below(2), rng.below(2), rng.below(2));
    let puw = p << 24 | u << 23 | w << 21;
    let masks = 1 + rng.below(7);
    let (name, insn) = match rng.below(16) {
        0 => { set_mode(&mut case, any_mode); ("svc", if thumb { Insn { word: 0xdf00 | rng.below(256), isa: Isa::T16 } } else { arm(0xef00_0000 | rng.word() >> 8) }) }
        1 => { set_mode(&mut case, any_mode); ("bkpt", if thumb { Insn { word: 0xbe00 | rng.below(256), isa: Isa::T16 } } else { arm(0xe120_0070 | rng.below(0x1000) << 8 | rng.below(16)) }) }
        2 => { set_mode(&mut case, any_mode); ("udf", if thumb { Insn { word: 0xde00 | rng.below(256), isa: Isa::T16 } } else { arm(0xe7f0_00f0 | rng.below(0x1000) << 8) }) }
        3 => {
            let (_, to) = returning(rng, &mut case);
            let imm = rng.below(3) * 4;
            case.cpu.r[14] = to + imm;
            ("subs-pc-lr", if thumb { wide(0xf3de_8f00 | imm) } else { arm(0xe25e_f000 | imm) })
        }
        4 if !thumb => {
            let (_, to) = returning(rng, &mut case);
            case.cpu.r[base_register as usize] = to;
            ("movs-pc", arm(0xe1b0_f000 | base_register))
        }
        5 if !thumb => {
            let list = rng.below(0x8000) & !(1 << base_register);
            let (_, to) = returning(rng, &mut case);
            case.cpu.r[base_register as usize] = at;
            for i in 0..512 { poke(&mut case, DATA_VA + 0x400 + i * 4, to) }
            ("ldm-exception-return", arm(0xe850_8000 | puw | base_register << 16 | list))
        }
        13 | 14 if !thumb => {
            // Every flag-setting operation with PC as destination returns through the SPSR. The
            // second operand is solved for, so that the result is a sane address.
            let (_, to) = returning(rng, &mut case);
            let (op, a, c) = (rng.pick(&[0u32, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]), rng.word(), case.cpu.cpsr >> 29 & 1);
            let (a, b) = match op {
                0 => (to | a, to | !a), 1 => (a, a ^ to), 2 => (a, a.wrapping_sub(to)), 3 => (a, to.wrapping_add(a)), 4 => (a, to.wrapping_sub(a)),
                5 => (a, to.wrapping_sub(a).wrapping_sub(c)), 6 => (a, a.wrapping_sub(to).wrapping_sub(1 - c)), 7 => (a, to.wrapping_add(a).wrapping_add(1 - c)),
                12 => (to & a, to & !a), 13 => (0, to), 14 => (to | a, a & !to), _ => (0, !to),
            };
            let amount = 1 + rng.below(31);
            let first = if matches!(op, 13 | 15) { 0 } else { base_register };
            case.cpu.r[base_register as usize] = a;
            case.cpu.r[8 + base_register as usize % 5] = b.rotate_left(amount);
            if mode == 0x11 { case.cpu.fiq_r8_r12 = [0; 5] }
            ("alus-pc", arm(0xe010_f060 | op << 21 | first << 16 | amount << 7 | (8 + base_register % 5)))
        }
        6 if !thumb => {
            let list = 1 + rng.below(0x7fff);
            case.cpu.r[base_register as usize] = pointer(rng, 4);
            ("ldm-user-bank", arm(0xe850_0000 | puw & !(1 << 21) | base_register << 16 | list))
        }
        7 if !thumb => {
            let list = 1 + rng.below(0x7fff);
            case.cpu.r[base_register as usize] = pointer(rng, 4);
            ("stm-user-bank", arm(0xe840_0000 | puw & !(1 << 21) | base_register << 16 | list))
        }
        8 => {
            let to = rng.pick(&BANKED);
            ("srs", if thumb { wide(if u == 1 { 0xe98d_c000 } else { 0xe80d_c000 } | w << 21 | to) } else { arm(0xf84d_0500 | puw | to) })
        }
        9 => {
            let (state, to) = returning(rng, &mut case);
            case.cpu.r[base_register as usize] = at;
            let first = match (if thumb { 1 - u } else { p }, u) { (0, 1) => at, (1, 1) => at + 4, (0, _) => at - 4, _ => at - 8 };
            poke(&mut case, first, to);
            poke(&mut case, first + 4, state);
            ("rfe", if thumb { wide(if u == 1 { 0xe990_c000 } else { 0xe810_c000 } | w << 21 | base_register << 16) } else { arm(0xf810_0a00 | puw | base_register << 16) })
        }
        10 => {
            if rng.chance(20) { set_mode(&mut case, 0x10) }
            let to = rng.pick(&MODES);
            let (change, with_mode) = (rng.pick(&[0, 2, 3]), rng.below(2));
            let with_mode = if change == 0 { 1 } else { with_mode };
            let (masks, to) = (if change == 0 { 0 } else { masks }, if with_mode == 1 { to } else { 0 });
            if thumb && with_mode == 0 && rng.chance(50) { ("cps-t16", Insn { word: 0xb660 | (change & 1) << 4 | masks, isa: Isa::T16 }) }
            else if thumb { ("cps-t32", wide(0xf3af_8000 | change << 9 | with_mode << 8 | masks << 5 | to)) }
            else { ("cps", arm(0xf100_0000 | change << 18 | with_mode << 17 | masks << 6 | to)) }
        }
        11 => {
            let fields = 1 + rng.below(15);
            let value = spsr(rng);
            case.cpu.r[base_register as usize] = value;
            // SPSR may hold any T; CPSR writes must leave it alone, and mode bits must be valid.
            if rng.chance(50) { ("msr-cpsr", if thumb { wide(0xf380_8000 | base_register << 16 | fields << 8) } else { arm(0xe120_f000 | fields << 16 | base_register) }) }
            else { ("msr-spsr", if thumb { wide(0xf390_8000 | base_register << 16 | fields << 8) } else { arm(0xe160_f000 | fields << 16 | base_register) }) }
        }
        _ => {
            let from_spsr = rng.chance(50);
            if !from_spsr { set_mode(&mut case, any_mode) }
            ("mrs", if thumb { wide(if from_spsr { 0xf3ff_8000 } else { 0xf3ef_8000 } | base_register << 8) } else { arm(if from_spsr { 0xe14f_0000 } else { 0xe10f_0000 } | base_register << 12) })
        }
    };
    if thumb && matches!(name, "svc" | "udf" | "bkpt") && rng.chance(40) { case.cpu.cpsr |= (rng.below(14) << 4 | 8) << 8 & 0xfc00 }
    case.name = name.into();
    case.code.push(insn);
    case
}

/// CRn, opc1, CRm, opc2, and the bits a write may set (zero: only read it).
const CP15: [(&str, [u32; 4], u32); 18] = [
    ("tpidrurw", [13, 0, 0, 2], !0), ("tpidruro", [13, 0, 0, 3], !0), ("tpidrprw", [13, 0, 0, 4], !0), ("contextidr", [13, 0, 0, 1], !0),
    ("dfar", [6, 0, 0, 0], !0), ("ifar", [6, 0, 0, 2], !0), ("dfsr", [5, 0, 0, 0], 0xcff), ("ifsr", [5, 0, 0, 1], 0x40f), ("par", [7, 0, 4, 0], 0xffff_f000),
    ("dacr", [3, 0, 0, 0], 0), ("ttbr0", [2, 0, 0, 0], 0), ("ttbr1", [2, 0, 0, 1], 0), ("ttbcr", [2, 0, 0, 2], 0), ("vbar", [12, 0, 0, 0], 0),
    ("prrr", [10, 0, 2, 0], 0), ("nmrr", [10, 0, 2, 1], 0), ("cpacr", [1, 0, 0, 2], 0), ("tpidruro-read", [13, 0, 0, 3], 0),
];
/// Write-only operations with no visible effect here; barriers are allowed in User mode.
const CP15_OPS: [(&str, [u32; 4]); 11] = [
    ("isb", [7, 0, 5, 4]), ("dsb", [7, 0, 10, 4]), ("dmb", [7, 0, 10, 5]), ("dccmvac", [7, 0, 10, 1]), ("dccmvau", [7, 0, 11, 1]),
    ("iciallu", [7, 0, 5, 0]), ("icimvau", [7, 0, 5, 1]), ("bpiall", [7, 0, 5, 6]), ("tlbiall", [8, 0, 7, 0]), ("tlbimva", [8, 0, 7, 1]), ("tlbiasid", [8, 0, 7, 2]),
];
fn mcr([crn, op1, crm, op2]: [u32; 4], t: u32, read: bool) -> u32 {
    0xee00_0f10 | op1 << 21 | (read as u32) << 20 | crn << 16 | t << 12 | op2 << 5 | crm
}

pub fn cp15(rng: &mut Rng) -> Case {
    let thumb = rng.chance(40);
    let mut case = base(rng, "cp15", thumb);
    let insn = |word| if thumb { wide(word) } else { arm(word) };
    let t = rng.below(13);
    if rng.chance(30) {
        let (name, register) = rng.pick(&CP15_OPS);
        case.cpu.r[t as usize] = DATA_VA + rng.below(0x40) * 64;
        case.name = name.into();
        case.code.push(insn(mcr(register, t, false)));
    } else {
        let (name, register, writable) = rng.pick(&CP15);
        case.name = name.into();
        if writable != 0 {
            case.cpu.r[t as usize] &= writable;
            case.code.push(insn(mcr(register, t, false)));
        }
        case.code.push(insn(mcr(register, rng.below(13), true)));
    }
    case
}

/// One access through a random descriptor. The mapped page is the case's own data or code page.
pub fn mmu(rng: &mut Rng) -> Case {
    let fetch = rng.chance(20);
    let thumb = fetch && rng.chance(50);
    let mut case = base(rng, "mmu", thumb);
    fill(rng, &mut case.data);
    case.fenced = true;
    let cpu = &mut case.cpu;
    let n = rng.below(8);
    cpu.cp15.ttbcr = n;
    let afe = rng.chance(50);
    if afe { cpu.cp15.sctlr |= SCTLR_AFE }
    // The code's own mapping stays in domain 2; every other domain is free. 2 is reserved.
    let domain = 3 + rng.below(13);
    let access = rng.pick(&[0u32, 1, 1, 1, 3]);
    let ap = loop { let ap = rng.below(8); if ap != 4 || afe { break ap } };
    cpu.cp15.dacr = 0x11 | access << (domain * 2);
    let (xn, pxn) = (rng.chance(30) as u32, rng.chance(10) as u32);
    let (shared, ng) = (rng.below(2), rng.below(2));
    let page = if fetch { CODE } else { DATA };
    let (ap10, ap2) = (ap & 3, ap >> 2);
    let entry = |offset, value| Entry { offset, value, relocate: true };
    let (l1, va) = (L1 + 2 * 4, 0x0020_0000);
    let small = |i: u32| (page + i * 0x1000) | ng << 11 | shared << 10 | ap2 << 9 | 1 << 6 | ap10 << 4 | 0xe | xn;
    let section = ng << 17 | shared << 16 | ap2 << 15 | 1 << 12 | ap10 << 10 | xn << 4 | 0xe | pxn;
    let table = L2_EXTRA | domain << 5 | pxn << 2 | 1;
    let (name, start) = match if rng.chance(2) { 6 } else { rng.pick(&[0, 1, 2, 3, 4, 5, 7, 8]) } {
        0..=2 => {
            let index = rng.below(255);
            case.tables.push(entry(l1, table));
            case.tables.push(entry(L2_EXTRA + index * 4, small(0)));
            if !fetch && rng.chance(60) { case.tables.push(entry(L2_EXTRA + index * 4 + 4, small(1))) }
            ("small-page", va + index * 0x1000)
        }
        3 => {
            let block = rng.below(16);
            case.align = 0x1_0000;
            case.tables.push(entry(l1, table));
            let large = xn << 15 | 1 << 12 | ng << 11 | shared << 10 | ap2 << 9 | ap10 << 4 | 0xd;
            for i in 0..16 { case.tables.push(entry(L2_EXTRA + (block * 16 + i) * 4, large)) }
            ("large-page", va + block * 0x1_0000 + page)
        }
        4..=5 => {
            case.align = 0x10_0000;
            case.tables.push(entry(l1, section | domain << 5));
            ("section", va + page)
        }
        6 => {
            // Supersections always use domain 0, a client here; index 16 starts a 16 MiB block.
            case.align = 0x100_0000;
            for i in 16..32 { case.tables.push(entry(L1 + i * 4, section | 1 << 18)) }
            ("supersection", 0x0100_0000 + page)
        }
        7 => ("no-table", if rng.chance(70) { va } else { 0x9000_0000 + rng.below(0x1000) * 0x1000 }),
        _ => {
            // A table outside RAM: the walk itself aborts.
            case.tables.push(Entry { offset: l1, value: 0x0f00_0000 | domain << 5 | 1, relocate: false });
            ("table-outside-ram", va)
        }
    };
    if n == 0 { case.tables.push(Entry { offset: L1 + 0x800 * 4, value: 0x8000_8001, relocate: false }) }
    case.name = name.into();
    if fetch {
        let to = start + ENTRY + 0x100 + rng.below(0x40) * 4;
        case.cpu.r[0] = to | thumb as u32;
        case.code.push(if thumb { Insn { word: 0x4700, isa: Isa::T16 } } else { arm(0xe12f_ff10) });
        return case;
    }
    let offset = if rng.chance(20) { 0x0ff0 + rng.below(16) } else { rng.below(0x1000) };
    case.cpu.r[0] = start + if rng.chance(70) { offset & !7 } else { offset };
    if name != "table-outside-ram" && rng.chance(20) {
        set_mode(&mut case, rng.pick(&MODES[1..]));
        case.name += "-ats";
        case.code.push(arm(mcr([7, 0, 8, rng.below(4)], 0, false)));
        return case;
    }
    const ACCESSES: [u32; 22] = [
        0xe590_2000, 0xe580_2000, 0xe5d0_2000, 0xe5c0_2000, 0xe1d0_20b0, 0xe1c0_20b0, 0xe1d0_20f0, // ldr str ldrb strb ldrh strh ldrsh
        0xe4b0_2000, 0xe4a0_2000, 0xe4f0_2000, 0xe4e0_2000, 0xe0f0_20b0, 0xe0e0_20b0, // the unprivileged forms
        0xe1c0_20d0, 0xe1c0_20f0, 0xed90_0b00, 0xed80_0b00, 0xe190_2f9f, // ldrd strd vldr vstr ldrex
        0xe890_001c, 0xe880_001c, 0xf420_0a0f, 0xf400_0a0f, // ldm stm vld1 vst1
    ];
    case.code.push(arm(rng.pick(&ACCESSES)));
    case
}
