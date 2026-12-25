//! Text for one failing case.
use crate::case::{Case, FIELDS, Field, Flat, Insn, Isa};
use crate::run::Verdict;
use std::fmt::Write;

/// The instructions, every register that is not zero, and the differences.
pub fn describe(case: &Case, verdict: &Verdict, disassemble: fn(Insn) -> String) -> String {
    let mut out = String::new();
    for i in &case.code {
        let encoding = if i.isa == Isa::T16 { format!("{:04x}    ", i.word) } else { format!("{:08x}", i.word) };
        let _ = writeln!(out, "   {encoding} {:?}  {}", i.isa, disassemble(*i));
    }
    let flat = Flat::of(&case.cpu);
    let mut state: Vec<String> = FIELDS.iter().zip(flat.words)
        .filter(|(f, v)| *v != 0 && !matches!(f, Field::Fpexc | Field::Bank(_, 2) | Field::Contextidr | Field::Tpidrurw | Field::Tpidruro))
        .map(|(f, v)| format!("{f}={v:#x}")).collect();
    state.extend(flat.d.iter().enumerate().filter(|(_, v)| **v != 0).map(|(i, v)| format!("d{i}={v:#018x}")));
    let c = &case.cpu.cp15;
    let _ = writeln!(out, "   from pc={:#x} sctlr={:#x} fpexc={:#x} cpacr={:#x} {}", case.cpu.r[15], c.sctlr, case.cpu.fpexc, c.cpacr, state.join(" "));
    match verdict {
        Verdict::Different(list) => for d in list { let _ = writeln!(out, "     {:10} reference {:#x}  candidate {:#x}", d.what, d.want, d.got); },
        other => { let _ = writeln!(out, "     {other:?}"); }
    }
    out
}
