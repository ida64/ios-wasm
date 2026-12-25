//! Runs batches on two sides, compares them, and shrinks what differs.
use crate::case::{Case, Insn, Isa, DATA_LEN, FIELDS, Field, Flat, bank};
use crate::engine::{self, DABT, Engine, Outcome, PABT, Run};
use crate::mem::TestMem;
use crate::layout;
#[cfg(not(target_arch = "wasm32"))]
use crate::qemu::Reference;
use n42_core::bus::Ram;
use n42_core::cpu::CpuState;

/// One of the two implementations being compared.
pub enum Side<'a> {
    #[cfg(not(target_arch = "wasm32"))]
    Qemu(&'a Reference),
    /// Any pair of `step` functions; called once per batch and thread.
    Steps(&'a (dyn Fn() -> Engine<'static> + Sync)),
    /// Another side that is given different cases than it claims: a deliberately wrong reference.
    Altered(&'a Side<'a>, fn(&Case) -> Case),
}

impl Side<'_> {
    fn run(&self, cases: &[Case], slots: &[u32], ram_size: u32) -> Result<Vec<Run>, String> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Side::Qemu(reference) => reference.run(cases, slots, ram_size),
            Side::Steps(engine) => {
                let ram = Ram::new(ram_size);
                layout::fill(&ram, cases, slots);
                let mut engine = engine();
                let mut mem = TestMem::new(&ram, engine.core_mmu);
                Ok(cases.iter().zip(slots).map(|(case, slot)| engine::run(&mut engine, &mut mem, case, *slot)).collect())
            }
            Side::Altered(side, alter) => side.run(&cases.iter().map(alter).collect::<Vec<_>>(), slots, ram_size),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Difference { pub what: String, pub want: u64, pub got: u64 }

#[derive(Clone, Debug)]
pub enum Verdict {
    Same,
    /// An understood difference: QEMU departs from the manual, or a documented limit of ours.
    Known(&'static str),
    Different(Vec<Difference>), Failed(String), Skipped(&'static str) }

/// Runs every case on both sides, in as many batches as the memory layout needs.
pub fn compare(cases: &[Case], want: &Side, got: &Side) -> Result<Vec<Verdict>, String> {
    Ok(both(cases, want, got)?.iter().zip(cases).map(|((w, g), case)| verdict(case, w, g)).collect())
}

fn both(cases: &[Case], want: &Side, got: &Side) -> Result<Vec<(Run, Run)>, String> {
    let mut all = Vec::with_capacity(cases.len());
    while all.len() < cases.len() {
        let rest = &cases[all.len()..];
        let (slots, size) = layout::layout(rest);
        let batch = &rest[..slots.len()];
        let got = got.run(batch, &slots, size)?;
        // What the candidate cannot finish may hang the reference; do not ask it.
        let wanted: Vec<usize> = (0..batch.len()).filter(|i| !matches!(got[*i], Run::Skipped(_))).collect();
        let subset: Vec<Case> = wanted.iter().map(|i| batch[*i].clone()).collect();
        let subset_slots: Vec<u32> = wanted.iter().map(|i| slots[*i]).collect();
        let mut results = if subset.is_empty() { Vec::new() } else { want.run(&subset, &subset_slots, size)? }.into_iter();
        for g in got {
            let w = if matches!(g, Run::Skipped(_)) { Run::Skipped("candidate skipped") } else { results.next().ok_or("missing reference result")? };
            all.push((w, g));
        }
    }
    Ok(all)
}

fn verdict(case: &Case, want: &Run, got: &Run) -> Verdict {
    match (want, got) {
        (_, Run::Skipped(why)) | (Run::Skipped(why), _) => Verdict::Skipped(why),
        (Run::Done(w), Run::Done(g)) => { 
            let d = differences(case, w, g);
            if d.is_empty() { Verdict::Same } else { known(case, &d, w, g).map_or(Verdict::Different(d), Verdict::Known) }
        }
        (_, Run::Failed(why)) => Verdict::Failed(format!("candidate {why}")),
        (Run::Failed(why), _) => Verdict::Failed(why.clone()),
    }
}

/// Differences that are understood. QEMU 11 departs from the ARMv7-A manual (DDI 0406C) in all but
/// the first.
fn known(case: &Case, all: &[Difference], want: &Outcome, got: &Outcome) -> Option<&'static str> {
    if let [d] = all && d.what == "par" && d.want == d.got | 2 && case.name == "supersection-ats" { return Some("ours: ATS1C* does not report supersections in PAR.SS") }
    let vector = |o: &Outcome| o.state.get(Field::Vector);
    let status = |o: &Outcome| if vector(o) == DABT { o.state.get(Field::Dfsr) & 0x40f } else { o.state.get(Field::Ifsr) & 0x40f };
    if let Some(i) = insn_at(case, got.pc) && vector(got) == DABT && status(got) == 1 {
        // A8.8.322 and others: the alignment of a single-lane access is checked like any other.
        let lane = matches!(i.word >> 24, 0xf4 | 0xf9) && i.word >> 23 & 1 == 1 && i.word >> 10 & 3 != 3 && i.word >> 4 & 3 != 0;
        if lane && !(vector(want) == DABT && status(want) == 1 && want.pc == got.pc) { return Some("QEMU: no alignment check on single-lane VLDn/VSTn") }
    }
    // The manual's pseudocode moves 64-bit elements as two words, so SCTLR.A asks for word
    // alignment only; its table A3-1 speaks of element alignment. The two sides differ.
    if let Some(i) = insn_at(case, want.pc) && vector(want) == DABT && status(want) == 1 && case.cpu.cp15.sctlr & 2 != 0 {
        let doubles = matches!(i.word >> 24, 0xf4 | 0xf9) && i.word >> 23 & 1 == 0 && i.word >> 6 & 3 == 3;
        if doubles && want.state.get(Field::Dfar) % 8 == 4 { return Some("QEMU: SCTLR.A demands doubleword alignment of VLD1.64/VST1.64") }
    }
    // B3.12.2: the whole walk (external abort, translation, access flag) comes before the domain.
    // B9.3.20: every flag-setting data-processing instruction with PC as destination is an
    // exception return, not only MOVS and SUBS. The candidate must have restored the SPSR.
    if let [i] = case.code[..] && case.name == "alus-pc" && !matches!(i.word >> 21 & 15, 2 | 13) {
        let spsr = case.cpu.spsr[bank(case.cpu.cpsr)];
        if vector(got) == PABT && got.state.get(Field::Bank(2, 2)) == spsr && got.pc & !3 == want.pc & !3 { return Some("QEMU: only MOVS and SUBS to PC return from an exception") }
    }
    // Address translation instructions report the same walks in PAR.
    let (par, want_par) = (got.state.get(Field::Par), want.state.get(Field::Par));
    let translated = case.name.ends_with("-ats") && par & 1 == 1;
    let (status_got, status_want) = if translated { (par >> 1 & 0xf, if want_par & 1 == 1 { want_par >> 1 & 0xf } else { 0 }) } else { (status(got), status(want)) };
    let walk_fault = matches!(status_got, 3 | 6 | 7 | 0xc | 0xe);
    if walk_fault && vector(want) == vector(got) && matches!(status_want, 9 | 0xb) { return Some("QEMU: domain fault reported before a fault of the walk") }
    let afe = case.cpu.cp15.sctlr & crate::case::SCTLR_AFE != 0;
    let manager = case.cpu.cp15.dacr & 0xaaaa_aaaa != 0;
    if afe && manager && matches!(status_got, 3 | 6) && (matches!(status_want, 0 | engine::FSR_DEBUG) || want.state.get(Field::Dfar) != got.state.get(Field::Dfar)) { return Some("QEMU: no access flag fault in a manager domain") }
    None
}

/// Bits both sides define. Everything masked here is UNKNOWN or implementation-defined.
fn mask(field: Field, want: &Outcome) -> u32 {
    let (vector, ifsr) = (want.state.get(Field::Vector), want.state.get(Field::Ifsr));
    match field {
        // No vector length, stride or trap enables on these cores.
        Field::Fpscr => 0xffc0_009f,
        Field::Fpexc => 1 << 30,
        // The domain is only reported once a first-level descriptor was found.
        Field::Dfsr => if vector == DABT && matches!(want.state.get(field) & 0x40f, 1 | 5 | 8 | 0xc) { 0xc0f } else { 0xcff },
        Field::Ifsr => 0x40f,
        Field::Ifar => if vector == PABT && ifsr & 0x40f == engine::FSR_DEBUG { 0 } else { !0 },
        Field::Par => match want.state.get(Field::Par) & 3 { 0 => 0xffff_f001, 2 => 0xff00_0003, _ => 0x7f },
        _ => !0,
    }
}

fn insn_at(case: &Case, pc: u32) -> Option<Insn> {
    let mut at = case.cpu.r[15];
    case.code.iter().copied().find(|i| { let here = at == pc; at = at.wrapping_add(i.len()); here })
}

/// What an aborted instruction may have transferred before the fault.
#[derive(Default)]
struct Partial { registers: [Option<Field>; 15], vectors: bool, stores: bool }
impl Partial {
    fn of(insn: Insn, cpsr: u32) -> Self {
        let w = insn.word;
        let pair = |a: u32, b: u32| 1 << (w >> a & 15) | 1 << (w >> b & 15);
        // Registers in the transfer and the base, which is always restored (although the reference
        // forgets it in the user-bank form, hence no base there).
        let (list, base, load, user) = match insn.isa {
            Isa::A32 if w >> 25 & 7 == 4 && w >> 28 != 15 => (w & 0xffff, if w >> 22 & 1 == 1 && w >> 15 & 1 == 0 { 16 } else { w >> 16 & 15 }, w >> 20 & 1 == 1, w >> 22 & 1 == 1 && w >> 15 & 1 == 0),
            Isa::A32 if w & 0x0e10_00d0 == 0x0000_00d0 && w >> 28 != 15 => (3 << (w >> 12 & 15), w >> 16 & 15, w >> 5 & 1 == 0, false),
            Isa::T32 if w >> 25 == 0x74 && w >> 22 & 1 == 0 => (w & 0xffff, w >> 16 & 15, w >> 20 & 1 == 1, false),
            Isa::T32 if w >> 25 == 0x74 => (pair(12, 8), w >> 16 & 15, w >> 20 & 1 == 1, false),
            Isa::T16 if w >> 12 == 0xc => (w & 0xff, w >> 8 & 7, w >> 11 & 1 == 1, false),
            Isa::T16 if w >> 12 == 0xb => (w & 0xff, 13, w >> 11 & 1 == 1, false),
            // Everything else with several transfers is VFP or NEON.
            _ => {
                let vector = match insn.isa { Isa::A32 => w >> 25 & 7 == 6 || w >> 24 == 0xf4, Isa::T32 => w >> 25 & 7 == 6, Isa::T16 => false };
                return Self { vectors: vector, stores: vector, ..Default::default() };
            }
        };
        if !load { return Self { stores: true, ..Default::default() } }
        let mode = if user { 0 } else { bank(cpsr) };
        let registers = std::array::from_fn(|i| (list >> i & 1 == 1 && i as u32 != base).then(|| match i as u8 {
            r @ 0..=7 => Field::R(r),
            r @ 8..=12 => if mode == 5 { Field::Fiq(r - 8) } else { Field::R(r) },
            r => Field::Bank(mode as u8, r - 13),
        }));
        Self { registers, ..Default::default() }
    }
}

fn differences(case: &Case, want: &Outcome, got: &Outcome) -> Vec<Difference> {
    let mut out = Vec::new();
    // After a data abort the reference may have performed part of a multiple transfer; exactly
    // those registers and bytes are UNKNOWN, so the candidate may leave them unchanged.
    let aborted = want.state.get(Field::Vector) == DABT && got.state.get(Field::Vector) == DABT;
    let before = got.before.as_ref();
    let partial = match (aborted.then(|| insn_at(case, got.pc)).flatten(), before) {
        (Some(i), Some(b)) => Partial::of(i, b.get(Field::Cpsr)),
        _ => Partial::default(),
    };
    for (i, field) in FIELDS.into_iter().enumerate() {
        let m = mask(field, want);
        let (w, g) = (want.state.words[i] & m, got.state.words[i] & m);
        if w == g || partial.registers.contains(&Some(field)) && before.is_some_and(|b| b.words[i] == g) { continue }
        out.push(Difference { what: field.to_string(), want: w.into(), got: g.into() });
    }
    for i in 0..32 {
        let (w, g) = (want.state.d[i], got.state.d[i]);
        if w == g || partial.vectors && before.is_some_and(|b| b.d[i] == g) { continue }
        out.push(Difference { what: format!("d{i}"), want: w, got: g });
    }
    if want.pc != got.pc { out.push(Difference { what: "pc".into(), want: want.pc.into(), got: got.pc.into() }) }
    let mut bytes = 0;
    for (i, ((w, g), old)) in want.data.iter().zip(&got.data).zip(&case.data).enumerate() {
        if w == g || partial.stores && (g == old || w == old) { continue }
        bytes += 1;
        if bytes <= 8 { out.push(Difference { what: format!("[{:#x}]", crate::case::DATA_VA as usize + i), want: *w as u64, got: *g as u64 }) }
    }
    out
}

/// Reduces a failing case to one instruction where possible, then clears irrelevant state.
pub fn shrink(case: &Case, want: &Side, got: &Side) -> Result<(Case, Verdict), String> {
    let mut case = case.clone();
    if case.code.len() > 1 {
        let prefixes: Vec<Case> = (0..=case.code.len()).map(|n| Case { code: case.code[..n].to_vec(), ..case.clone() }).collect();
        let runs = both(&prefixes, want, got)?;
        if let Some(n) = (1..prefixes.len()).find(|n| bad(&verdict(&prefixes[*n], &runs[*n].0, &runs[*n].1))) {
            let mut best = prefixes[n].clone();
            if let Run::Done(state) = &runs[n - 1].0 && let Some(single) = resume(&prefixes[n], n - 1, state) && bad(&one(&single, want, got)?) { best = single }
            case = best;
        }
    }
    let mut edits: Vec<fn(&mut Case, usize)> = Vec::new();
    let mut arguments = Vec::new();
    let mut edit = |f: fn(&mut Case, usize), n: usize| for i in 0..n { edits.push(f); arguments.push(i) };
    edit(nop, case.code.len());
    edit(|c, _| c.data.fill(0), 1);
    edit(|c, _| c.fenced = true, 1);
    edit(|c, _| c.cpu.cp15.sctlr &= !(crate::case::SCTLR_A | crate::case::SCTLR_TRE), 1);
    edit(|c, i| c.cpu.d[i] = 0, 32);
    edit(|c, i| c.cpu.r[i] = 0, 15);
    edit(|c, i| { c.cpu.banked_sp[i] = 0; c.cpu.banked_lr[i] = 0; if i != 3 { c.cpu.spsr[i] = 0x10 } }, 6);
    edit(|c, _| { c.cpu.usr_r8_r12 = [0; 5]; c.cpu.fiq_r8_r12 = [0; 5] }, 1);
    edit(|c, i| c.cpu.cpsr &= !(1 << (i + 27)), 5);
    edit(|c, _| c.cpu.cpsr &= !0x000f_01c0, 1);
    edit(|c, _| c.cpu.fpscr &= 0x07c0_0000, 1);
    edit(|c, i| c.cpu.fpscr &= !(1 << (i + 22)), 5);
    edit(|c, i| c.cpu.d[i] &= 0xffff_ffff, 32);
    edit(|c, i| c.cpu.d[i] &= !0xffff_ffff, 32);
    // Apply as many edits as possible at once; every round finds the first one that matters.
    let (mut next, mut verdict) = (0, one(&case, want, got)?);
    while next < edits.len() {
        let mut trial = case.clone();
        let trials: Vec<Case> = (next..edits.len()).map(|i| { edits[i](&mut trial, arguments[i]); trial.clone() }).collect();
        let verdicts = compare(&trials, want, got)?;
        let kept = verdicts.iter().take_while(|v| bad(v)).count();
        if kept > 0 { case = trials[kept - 1].clone(); verdict = verdicts[kept - 1].clone() }
        next += kept + 1;
    }
    Ok((case, verdict))
}

/// The deliberate error of the self-tests: A32 `ADD` (register) becomes `SUB`.
pub fn swapped(word: u32) -> Option<u32> {
    (word >> 28 == 14 && word >> 20 & 0xfe == 0x08 && word & 0x90 != 0x90).then_some(word ^ 0x00c0_0000)
}

/// Removes an instruction without moving the others.
fn nop(case: &mut Case, i: usize) {
    if case.code.len() < 2 { return }
    case.code[i].word = match case.code[i].isa { Isa::A32 => 0xe320_f000, Isa::T16 => 0xbf00, Isa::T32 => 0xf3af_8000 };
}

pub fn bad(v: &Verdict) -> bool { matches!(v, Verdict::Different(_) | Verdict::Failed(_)) }

fn one(case: &Case, want: &Side, got: &Side) -> Result<Verdict, String> { Ok(compare(std::slice::from_ref(case), want, got)?.remove(0)) }

/// The last instruction of `case` alone, starting from the state the reference reached before it.
fn resume(case: &Case, index: usize, state: &Outcome) -> Option<Case> {
    let start = case.cpu.r[15] + case.code[..index].iter().map(|i| i.len()).sum::<u32>();
    // The prefix must have run into the breakpoint right behind it.
    if state.state.get(Field::Vector) != PABT || state.pc != start { return None }
    let mut cpu = case.cpu.clone();
    load(&mut cpu, &state.state);
    cpu.cpsr = state.state.get(Field::Bank(2, 2));
    // The breakpoint itself overwrote the Abort bank.
    let abort = Flat::of(&case.cpu);
    let mode = bank(cpu.cpsr);
    for (i, slot) in [&mut cpu.banked_sp, &mut cpu.banked_lr].into_iter().enumerate() {
        for b in 0..6 { slot[b] = if b == 2 && i == 1 { abort.get(Field::Bank(2, 1)) } else { state.state.get(Field::Bank(b as u8, i as u8)) } }
    }
    cpu.spsr = std::array::from_fn(|b| match b { 0 => 0x10, 2 => abort.get(Field::Bank(2, 2)), _ => state.state.get(Field::Bank(b as u8, 2)) });
    cpu.r[13] = cpu.banked_sp[mode];
    cpu.r[14] = cpu.banked_lr[mode];
    if mode == 5 { cpu.r[8..13].copy_from_slice(&cpu.fiq_r8_r12) }
    cpu.r[15] = start;
    let mut data = state.data.clone();
    data.resize(DATA_LEN as usize, 0);
    Some(Case { cpu, data, code: vec![case.code[index]], name: format!("{} (step {})", case.name, index + 1), ..case.clone() })
}

fn load(cpu: &mut CpuState, flat: &Flat) {
    for i in 0..13 { cpu.r[i] = flat.get(Field::R(i as u8)) }
    for i in 0..5 { cpu.usr_r8_r12[i] = flat.get(Field::R(i as u8 + 8)); cpu.fiq_r8_r12[i] = flat.get(Field::Fiq(i as u8)) }
    cpu.d = flat.d;
    cpu.fpscr = flat.get(Field::Fpscr);
    cpu.fpexc = flat.get(Field::Fpexc) & 1 << 30;
    cpu.cp15.contextidr = flat.get(Field::Contextidr);
    cpu.cp15.tpidrurw = flat.get(Field::Tpidrurw);
    cpu.cp15.tpidruro = flat.get(Field::Tpidruro);
}
