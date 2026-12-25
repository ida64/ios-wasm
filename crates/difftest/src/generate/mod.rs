//! Random cases, one per (class, seed, index), so that every failure can be replayed alone.
mod special;
mod table;

use crate::case::{CODE_VA, Case, DATA_LEN, DATA_VA, ENTRY, HOLE_VA, L2, Insn, Isa, SCTLR_A, SCTLR_TRE, VIEW_VA};
use crate::rng::Rng;
use n42_core::cpu::CpuState;
use std::sync::LazyLock;
use table::{Fields, It, Pattern, Setup};

pub const CLASSES: [&str; 31] = [
    "a32-int", "a32-mem", "a32-branch", "a32-seq", "t16", "t32-int", "t32-mem", "t-branch", "t-it", "t-seq",
    "a32-exclusive", "t32-exclusive", "vfp-arith", "vfp-convert", "vfp-move", "vfp-mem", "neon-3same", "neon-3diff",
    "neon-scalar", "neon-shift", "neon-2misc", "neon-any", "neon-mem", "fp-disabled", "mmu", "exception", "cp15", "undefined",
    "fp-seq", "loop", "page-end",
];

static PATTERNS: LazyLock<Vec<Pattern>> = LazyLock::new(table::patterns);

/// Modes worth starting in; the runner enters through UND, whose SPSR is therefore not free.
const MODES: [u32; 7] = [0x10, 0x1f, 0x13, 0x17, 0x1b, 0x12, 0x11];

pub fn generate(class: &'static str, seed: u64, index: u32) -> Case {
    let salt = class.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    let rng = &mut Rng(Rng(seed ^ salt).next() ^ (index as u64).wrapping_mul(0xd6e8_feb8_6659_fd93));
    match class {
        "a32-seq" => sequence(rng, class, false),
        "t-seq" => sequence(rng, class, true),
        "t-it" => it_block(rng),
        "fp-seq" => fp_sequence(rng),
        "loop" => counted_loop(rng),
        "page-end" => page_end(rng),
        "a32-exclusive" => special::exclusive(rng, class, false),
        "t32-exclusive" => special::exclusive(rng, class, true),
        "fp-disabled" => special::fp_disabled(rng),
        "mmu" => special::mmu(rng),
        "exception" => special::exception(rng),
        "cp15" => special::cp15(rng),
        "undefined" => special::undefined(rng),
        _ => single(rng, class, index),
    }
}

/// One instruction per case, cycling through the class's patterns.
fn single(rng: &mut Rng, class: &'static str, index: u32) -> Case {
    let mut patterns = PATTERNS.iter().filter(|p| p.class == class);
    let count = patterns.clone().count();
    let pattern = patterns.nth(index as usize % count).unwrap_or_else(|| panic!("no patterns in class {class}"));
    let coprocessor = class.starts_with("vfp") || class.starts_with("neon");
    let thumb = pattern.isa != Isa::A32 || coprocessor && rng.chance(25);
    let mut case = base(rng, class, thumb);
    case.name = pattern.name.into();
    if coprocessor { case.cpu.fpscr = fpscr(rng) }
    let insn = encode(rng, pattern, thumb);
    if thumb && rng.chance(25) && pattern.it != It::Never { set_it(&mut case.cpu, rng.below(14) << 4 | 8) }
    push(rng, &mut case, pattern, insn);
    case
}

fn sequence(rng: &mut Rng, class: &'static str, thumb: bool) -> Case {
    let mut case = base(rng, class, thumb);
    let classes: &[&str] = if thumb { &["t16", "t32-int", "t32-int", "t32-mem"] } else { &["a32-int", "a32-int", "a32-mem"] };
    let pool: Vec<&Pattern> = PATTERNS.iter().filter(|p| classes.contains(&p.class) && p.name != "udf").collect();
    for _ in 0..2 + rng.below(7) {
        let pattern = rng.pick(&pool);
        let insn = encode(rng, pattern, thumb);
        push(rng, &mut case, pattern, insn);
    }
    case.name = "sequence".into();
    case
}

/// VFP and NEON with a few integer instructions in between, in one rounding mode.
fn fp_sequence(rng: &mut Rng) -> Case {
    let thumb = rng.chance(30);
    let mut case = base(rng, "fp-seq", thumb);
    case.cpu.fpscr = fpscr(rng);
    let integer = if thumb { "t32-int" } else { "a32-int" };
    let scalar: Vec<&Pattern> = PATTERNS.iter().filter(|p| p.class.starts_with("vfp") && p.name != "vmsr-fpscr").collect();
    let vector: Vec<&Pattern> = PATTERNS.iter().filter(|p| p.class.starts_with("neon") && p.class != "neon-any").collect();
    let whole: Vec<&Pattern> = PATTERNS.iter().filter(|p| p.class == integer && p.name != "udf").collect();
    for _ in 0..2 + rng.below(8) {
        let pattern = match rng.below(10) { 0..=4 => rng.pick(&scalar), 5..=7 => rng.pick(&vector), _ => rng.pick(&whole) };
        let insn = encode(rng, pattern, thumb);
        push(rng, &mut case, pattern, insn);
    }
    case.name = "sequence".into();
    case
}

/// A counted loop on r12 with conditional skips in its body, so that flags and values live
/// across back edges and side exits.
fn counted_loop(rng: &mut Rng) -> Case {
    let thumb = rng.chance(50);
    let mut case = base(rng, "loop", thumb);
    case.cpu.fpscr = fpscr(rng);
    case.fenced = true;
    let pool: Vec<&Pattern> = PATTERNS.iter().filter(|p| {
        let class = if thumb { matches!(p.class, "t16" | "t32-int" | "t32-mem") } else { matches!(p.class, "a32-int" | "a32-mem") };
        (class || matches!(p.class, "vfp-arith" | "neon-3same" | "neon-shift")) && !p.name.starts_with("ldm") && !p.name.starts_with("msr") && !matches!(p.name, "udf" | "add-hi" | "mov-hi")
    }).collect();
    let skip = |rng: &mut Rng, bytes: u32| {
        let cond = rng.below(14);
        if thumb { Insn { word: 0xd000 | cond << 8 | (bytes / 2 - 1) & 0xff, isa: Isa::T16 } } else { Insn { word: 0x0a00_0000 | cond << 28 | (bytes / 4 - 1) & 0xff_ffff, isa: Isa::A32 } }
    };
    for _ in 0..1 + rng.below(6) {
        let (pattern, insn) = loop {
            let pattern = rng.pick(&pool);
            let insn = encode(rng, pattern, thumb);
            let f = Fields { word: insn.word, text: &pattern.text };
            // Every letter that can name a written register leaves the counter alone.
            if pattern.class.starts_with("vfp") || pattern.class.starts_with("neon") || b"dhltnm".iter().all(|r| !f.has(*r) || f.g(*r) != 12) { break (pattern, insn) }
        };
        if rng.chance(30) { let s = skip(rng, insn.len()); case.code.push(s) }
        push(rng, &mut case, pattern, insn);
    }
    case.fenced = true;
    let mut length = case.code_len();
    // Leave the loop early on some condition, over the decrement and the back edge.
    if rng.chance(40) { let s = skip(rng, if thumb { 6 } else { 8 }); case.code.push(s); length += s.len() }
    if thumb {
        case.code.push(Insn { word: 0xf1bc_0c01, isa: Isa::T32 });
        case.code.push(Insn { word: 0xd100 | (length + 8).wrapping_neg() / 2 & 0xff, isa: Isa::T16 });
    } else {
        case.code.push(Insn { word: 0xe25c_c001, isa: Isa::A32 });
        case.code.push(Insn { word: 0x1a00_0000 | (length + 12).wrapping_neg() / 4 & 0xff_ffff, isa: Isa::A32 });
    }
    case.cpu.r[12] = 1 + rng.below(12);
    if bank_is_fiq(&case.cpu) { case.cpu.cpsr = case.cpu.cpsr & !0x1f | 0x13 }
    case.name = "loop".into();
    case
}
fn bank_is_fiq(cpu: &CpuState) -> bool { cpu.cpsr & 0x1f == 0x11 }

/// A sequence across the end of the code page into a page that may or may not be executable.
fn page_end(rng: &mut Rng) -> Case {
    let thumb = rng.chance(70);
    let mut case = sequence(rng, "page-end", thumb);
    let length = case.code_len();
    let step = if thumb { 2 } else { 4 };
    case.cpu.r[15] = DATA_VA - rng.below(length / step + 1) * step;
    if case.cpu.r[15] == DATA_VA { case.cpu.r[15] -= step }
    // Entry 2 of the second-level table maps the first data page; bit 0 is XN. An executable one is
    // read-only, so that the code does not modify itself.
    if rng.chance(50) { for e in &mut case.tables { if e.offset == L2 + 2 * 4 { e.value = e.value & !1 | 0x200 } } }
    case.name = if thumb { "t32" } else { "a32" }.into();
    case
}

/// IT with one to four instructions, then one more that must run unconditionally.
fn it_block(rng: &mut Rng) -> Case {
    let mut case = base(rng, "t-it", true);
    let pool: Vec<&Pattern> = PATTERNS.iter()
        .filter(|p| matches!(p.class, "t16" | "t32-int" | "t32-mem") && p.it == It::Any && !matches!(p.name, "udf" | "hints")).collect();
    let length = 1 + rng.below(4);
    let cond = rng.below(14);
    let mut mask = 1 << (4 - length);
    for bit in 5 - length..4 { mask |= rng.below(2) << bit }
    case.code.push(Insn { word: 0xbf00 | cond << 4 | mask, isa: Isa::T16 });
    for _ in 0..=length {
        let pattern = rng.pick(&pool);
        let insn = encode(rng, pattern, true);
        push(rng, &mut case, pattern, insn);
    }
    case.name = format!("it-{length}");
    case
}

/// Random registers in a random mode, random data, default mapping.
fn base(rng: &mut Rng, class: &'static str, thumb: bool) -> Case {
    let mut case = Case::new(class, "", thumb);
    let mode = if rng.chance(60) { 0x10 } else { rng.pick(&MODES) };
    let cpu = &mut case.cpu;
    // Flags, Q, GE and the interrupt masks are free; the runner has no interrupt source.
    cpu.cpsr = rng.word() & 0xf80f_01c0 | cpu.cpsr & 0x20 | mode;
    for r in &mut cpu.r[..13] { *r = rng.int() }
    cpu.r[13] = pointer(rng, 8);
    cpu.r[14] = rng.word();
    for i in 0..6 { cpu.banked_sp[i] = pointer(rng, 8); cpu.banked_lr[i] = rng.word(); cpu.spsr[i] = spsr(rng) }
    for i in 0..5 { cpu.usr_r8_r12[i] = rng.word(); cpu.fiq_r8_r12[i] = rng.word() }
    for d in &mut cpu.d { *d = rng.dreg() }
    cpu.cp15.contextidr = rng.word();
    cpu.cp15.tpidrurw = rng.word();
    cpu.cp15.tpidruro = rng.word();
    if rng.chance(10) { cpu.cp15.sctlr |= SCTLR_A }
    if rng.chance(20) { cpu.cp15.sctlr |= SCTLR_TRE }
    if thumb && rng.chance(50) { cpu.r[15] += 2 }
    fill(rng, &mut case.data);
    case.fenced = false;
    case.literal_seed = rng.next();
    case
}

fn fill(rng: &mut Rng, data: &mut [u8]) { for w in data.chunks_exact_mut(8) { w.copy_from_slice(&rng.next().to_le_bytes()) } }

/// A return state every core accepts: valid mode, little endian, no Jazelle, no IT state.
fn spsr(rng: &mut Rng) -> u32 { rng.word() & 0xf80f_01e0 | rng.pick(&MODES) }

fn fpscr(rng: &mut Rng) -> u32 {
    let mode = rng.word() & 0xf7c0_0000;
    // Half the cases use plain round-to-nearest; cumulative flags usually start clear.
    let mode = if rng.chance(50) { mode & !0x07c0_0000 } else { mode };
    mode | if rng.chance(10) { rng.word() & 0x0800_009f } else { 0 }
}

fn set_it(cpu: &mut CpuState, it: u32) { cpu.cpsr |= (it & 0xfc) << 8 | (it & 3) << 25 }

/// An address in the case's window: mostly comfortable, sometimes at an edge, read-only,
/// unmapped or misaligned.
fn pointer(rng: &mut Rng, align: u32) -> u32 {
    let near = |rng: &mut Rng, at: u32| at.wrapping_sub(32).wrapping_add(rng.below(64));
    let address = match rng.below(100) {
        0..=74 => DATA_VA + 0x400 + rng.below(DATA_LEN - 0x800),
        75..=79 => near(rng, DATA_VA + 0x1000),
        80..=83 => near(rng, VIEW_VA),
        84..=87 => near(rng, HOLE_VA),
        88..=89 => near(rng, DATA_VA),
        90..=92 => VIEW_VA + 0x400 + rng.below(0x800),
        93..=94 => CODE_VA + rng.below(0x1000),
        95 => HOLE_VA + rng.below(0x10_0000),
        _ => return DATA_VA + 0x400 + rng.below(DATA_LEN - 0x800),
    };
    address & !(align - 1)
}

/// Somewhere execution stops at once with its exact address on record. The state change that bit
/// 0 asks for is legal: ARM targets are word aligned.
fn target(rng: &mut Rng, thumb: bool) -> u32 {
    let page = match rng.below(4) { 0 => HOLE_VA + rng.below(0x100) * 0x1000, 1 => rng.pick(&[DATA_VA, VIEW_VA]), _ => rng.below(0x700) << 20 | 0x20_0000 };
    let address = page | rng.below(0x400) << 2;
    match rng.below(4) {
        0 => address | 1,
        1 => address | 3,
        2 if thumb => CODE_VA + ENTRY + 0x100 + rng.below(0x100) * 2 | 1,
        2 => CODE_VA + ENTRY + 0x100 + rng.below(0x100) * 4,
        _ => address,
    }
}

/// Random bits in the pattern's free positions until its constraints hold.
fn encode(rng: &mut Rng, p: &Pattern, thumb: bool) -> Insn {
    let (mut fixed, mut value) = (0u32, 0u32);
    for c in &p.text { fixed = fixed << 1 | matches!(c, b'0' | b'1') as u32; value = value << 1 | (*c == b'1') as u32 }
    for _ in 0..100_000 {
        let mut word = rng.word() & !fixed | value;
        if p.isa == Isa::T16 { word &= 0xffff }
        if p.isa == Isa::A32 && p.text[0] == b'c' {
            let cond = if thumb || rng.chance(70) { 14 } else { rng.below(14) };
            word = word & 0x0fff_ffff | cond << 28;
        }
        let f = Fields { word, text: &p.text };
        if !(p.ok)(&f) { continue }
        if !thumb || p.isa != Isa::A32 { return Insn { word, isa: p.isa } }
        // Thumb adds restrictions: SP is no operand, and only VLDR may use the PC as a base.
        if [b't', b'u'].iter().any(|r| f.has(*r) && p.class.starts_with("vfp") && f.g(*r) == 13) { continue }
        if p.class == "vfp-mem" && f.g(b'n') == 15 && !(p.name == "vldr-vstr" && f.g(b'L') == 1) { continue }
        return Insn { word: to_t32(word), isa: Isa::T32 };
    }
    panic!("pattern {} has no valid encoding", p.name)
}

/// VFP and NEON instructions exist in both sets with the same fields.
pub fn to_t32(a32: u32) -> u32 {
    match a32 >> 24 {
        0xf2 | 0xf3 => a32 & 0x00ff_ffff | 0xef00_0000 | (a32 >> 24 & 1) << 28,
        0xf4 => a32 & 0x00ff_ffff | 0xf900_0000,
        _ => a32,
    }
}

/// Appends the instruction and prepares the registers and memory it needs.
fn push(rng: &mut Rng, case: &mut Case, p: &Pattern, insn: Insn) {
    case.code.push(insn);
    // T32 forms of VFP and NEON keep every field in place, except the bits that become fixed.
    let f = Fields { word: insn.word, text: &p.text };
    let thumb = case.cpu.thumb();
    let mut set = |r: u32, v: u32| if r != 15 { case.cpu.r[r as usize] = v };
    match p.setup {
        Setup::None => {}
        Setup::Mem(align) => {
            if f.has(b'm') && p.class != "vfp-move" { let v = if rng.chance(90) { rng.below(64) } else { rng.word() }; set(f.g(b'm'), v) }
            let v = pointer(rng, align);
            // SP must stay word aligned.
            set(f.g(b'n'), if f.g(b'n') == 13 { v & !3 } else { v });
        }
        Setup::Stack => { let v = pointer(rng, 4); set(13, v) }
        Setup::Target => { let v = target(rng, thumb); set(f.g(b'm'), v); case.fenced = true }
        Setup::LoadTarget => {
            let v = DATA_VA + 0x400 + rng.below(0x600) * 4;
            set(if f.has(b'n') { f.g(b'n') } else { 13 }, v);
            for w in case.data.chunks_exact_mut(4) { w.copy_from_slice(&target(rng, thumb).to_le_bytes()) }
            case.fenced = true;
        }
        Setup::Fence => {
            case.fenced = true;
            if f.has(b'n') && f.has(b'm') { let v = pointer(rng, 2); set(f.g(b'n'), v); set(f.g(b'm'), rng.below(64)) }
        }
    }
    if p.name == "vmsr-fpscr" {
        // Vector length and stride, and the trap enables, do not exist on these cores.
        let v = rng.word() & 0xffc0_009f;
        case.cpu.r[f.g(b't') as usize] = v;
    }
}

/// Every pattern with sample encodings, for checking the table against LLVM.
pub fn samples(seed: u64, count: u32) -> Vec<(&'static str, &'static str, Vec<Insn>)> {
    let rng = &mut Rng(seed);
    PATTERNS.iter().map(|p| (p.class, p.name, (0..count).map(|_| encode(rng, p, p.isa != Isa::A32)).collect())).collect()
}

