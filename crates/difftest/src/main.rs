//! `n42-difftest`: compares the interpreter with QEMU and reports per-class results.
use n42_difftest::asm::{assemble, disassemble, predictable};
use n42_difftest::case::{Case, Isa};
use n42_difftest::engine::Engine;
use n42_difftest::generate::{CLASSES, generate, samples};
use n42_difftest::qemu::Reference;
use n42_difftest::report::describe;
use n42_difftest::run::{Side, swapped, Verdict, bad, compare, shrink};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const USAGE: &str = "usage: n42-difftest [options]
  --class A,B      classes to run (default: all; 'hand' is the hand-written set)
  --count N        cases per class (default 20000)
  --seed N         (default 1)
  --only N         run only the case with this index, always printed in full
  --jobs N         parallel QEMU processes
  --show N         failures to shrink and print per instruction pattern (default 1)
  --core-mmu       use cpu::mmu instead of the harness's page walker
  --core-exceptions  use cpu::exception instead of the harness's exception entry
  --qemu PATH      reference program
  --self-test      prove that wrong references are detected
  --check-table    check generated encodings against LLVM's notion of predictable
  --hand-code      print the machine code of the hand-written cases, for jit.mjs";

struct Options {
    classes: Vec<&'static str>, count: u32, seed: u64, only: Option<u32>, jobs: usize, show: usize,
    core_mmu: bool, core_exceptions: bool, qemu: String, self_test: bool, check_table: bool, hand_code: bool,
}

fn options() -> Result<Options, String> {
    let mut o = Options {
        classes: CLASSES.into_iter().chain(["hand"]).collect(), count: 20_000, seed: 1, only: None,
        jobs: std::thread::available_parallelism().map_or(4, |n| n.get()), show: 1,
        core_mmu: false, core_exceptions: false, qemu: "/opt/homebrew/bin/qemu-system-arm".into(), self_test: false, check_table: false, hand_code: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        fn number<T: std::str::FromStr>(s: String) -> Result<T, String> { s.parse().map_err(|_| format!("not a number: {s}")) }
        match arg.as_str() {
            "--class" => o.classes = value()?.split(',').map(|c| CLASSES.into_iter().chain(["hand"]).find(|k| *k == c).ok_or(format!("unknown class {c}; known: {CLASSES:?}, hand"))).collect::<Result<_, _>>()?,
            "--count" => o.count = number(value()?)?,
            "--seed" => o.seed = number(value()?)?,
            "--only" => o.only = Some(number(value()?)?),
            "--jobs" => o.jobs = number::<usize>(value()?)?.max(1),
            "--show" => o.show = number(value()?)?,
            "--core-mmu" => o.core_mmu = true,
            "--core-exceptions" => o.core_exceptions = true,
            "--qemu" => o.qemu = value()?,
            "--self-test" => o.self_test = true,
            "--check-table" => o.check_table = true,
            "--hand-code" => o.hand_code = true,
            _ => return Err(USAGE.into()),
        }
    }
    Ok(o)
}

fn main() {
    let result = options().and_then(|o| {
        if o.hand_code {
            for (source, _) in n42_difftest::hand::sources() { println!("{}", assemble(&source)?.iter().map(|b| format!("{b:02x}")).collect::<String>()) }
            return Ok(true);
        }
        if o.check_table { return check_table(o.seed) }
        let reference = Reference::new(&o.qemu)?;
        if o.self_test { self_test(&reference, &o) } else { test(&reference, &o) }
    });
    match result {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => { eprintln!("{e}"); std::process::exit(2) }
    }
}

struct Failure { index: u32, case: Case, verdict: Verdict }
#[derive(Default)]
struct Tally { run: usize, passed: usize, skipped: usize, known: BTreeMap<&'static str, usize>, failures: Vec<Failure> }

/// Runs one class in parallel chunks.
fn run_class(class: &'static str, o: &Options, want: &Side, got: &Side) -> Result<Tally, String> {
    const CHUNK: u32 = 2000;
    let hand = if class == "hand" { n42_difftest::hand::cases(assemble)? } else { Vec::new() };
    let count = if class == "hand" { hand.len() as u32 } else { o.count };
    let indexes: Vec<u32> = match o.only { Some(i) => vec![i], None => (0..count).collect() };
    let chunks: Vec<&[u32]> = indexes.chunks(CHUNK as usize).collect();
    let next = AtomicUsize::new(0);
    let total = Mutex::new((Tally::default(), None));
    std::thread::scope(|scope| for _ in 0..o.jobs.min(chunks.len()) {
        scope.spawn(|| while let Some(chunk) = chunks.get(next.fetch_add(1, Relaxed)) {
            let cases: Vec<Case> = chunk.iter().filter_map(|i| if class == "hand" { hand.get(*i as usize).cloned() } else { Some(generate(class, o.seed, *i)) }).collect();
            let result = compare(&cases, want, got);
            let (tally, error) = &mut *total.lock().unwrap();
            match result {
                Err(e) => *error = Some(e),
                Ok(verdicts) => for ((verdict, case), index) in verdicts.into_iter().zip(cases).zip(*chunk) {
                    tally.run += 1;
                    match verdict {
                        Verdict::Same => tally.passed += 1,
                        Verdict::Skipped(_) => tally.skipped += 1,
                        Verdict::Known(why) => *tally.known.entry(why).or_default() += 1,
                        _ => tally.failures.push(Failure { index: *index, case, verdict }),
                    }
                },
            }
        });
    });
    let (mut tally, error) = total.into_inner().unwrap();
    tally.failures.sort_by_key(|f| f.index);
    error.map_or(Ok(tally), Err)
}

fn test(reference: &Reference, o: &Options) -> Result<bool, String> {
    let (core_mmu, core_exceptions) = (o.core_mmu, o.core_exceptions);
    let engine = move || Engine::interpreter(core_mmu, core_exceptions);
    // A panicking candidate is a result, not a crash of the harness.
    std::panic::set_hook(Box::new(|_| {}));
    let (want, got) = (Side::Qemu(reference), Side::Steps(&engine));
    let mut table = Vec::new();
    for class in &o.classes {
        let started = std::time::Instant::now();
        let tally = run_class(class, o, &want, &got)?;
        let mut groups: BTreeMap<&str, Vec<&Failure>> = BTreeMap::new();
        for f in &tally.failures { groups.entry(&f.case.name).or_default().push(f) }
        for (name, failures) in groups {
            println!("== {class}/{name}: {} mismatches", failures.len());
            for f in failures.iter().take(o.show.max(o.only.is_some() as usize)) {
                if o.show == 0 { print!("{}", describe(&f.case, &f.verdict, disassemble)); continue }
                println!("-- replay: --class {class} --seed {} --only {}", o.seed, f.index);
                let (case, verdict) = shrink(&f.case, &want, &got)?;
                // A failure that depends on something outside the case would vanish here.
                if bad(&verdict) { print!("{}", describe(&case, &verdict, disassemble)) } else { print!("   not reproducible alone; original:\n{}", describe(&f.case, &f.verdict, disassemble)) }
            }
        }
        for (why, count) in &tally.known { println!("== {class}: {count} known differences, {why}") }
        table.push(format!("{class:14} {:>8} {:>8} {:>8} {:>8} {:>8}   {:.1}s", tally.run, tally.passed, tally.failures.len(), tally.known.values().sum::<usize>(), tally.skipped, started.elapsed().as_secs_f32()));
        println!("{}", table.last().unwrap());
    }
    println!("\n{:14} {:>8} {:>8} {:>8} {:>8} {:>8}", "class", "cases", "passed", "failed", "known", "skipped");
    for line in &table { println!("{line}") }
    Ok(table.iter().all(|l| l.split_whitespace().nth(3) == Some("0")))
}

/// The reference is given code with one operation exchanged; exactly the cases where that
/// changes the result must fail, and shrinking must name the exchanged instruction.
fn self_test(reference: &Reference, o: &Options) -> Result<bool, String> {
    fn alter(case: &Case) -> Case {
        let mut c = case.clone();
        for i in &mut c.code { if i.isa == Isa::A32 { i.word = swapped(i.word).unwrap_or(i.word) } }
        c
    }
    fn wrong_flag(case: &Case) -> Case { let mut c = case.clone(); c.cpu.cpsr ^= 1 << 29; c }
    let mut ok = true;
    let mut check = |what: &str, good: bool| { println!("{} {what}", if good { "ok    " } else { "FAILED" }); ok &= good };
    let engine = move || Engine::interpreter(false, false);
    std::panic::set_hook(Box::new(|_| {}));
    let qemu = Side::Qemu(reference);
    let steps = Side::Steps(&engine);
    let cases: Vec<Case> = (0..2000).map(|i| generate("a32-seq", o.seed, i)).collect();
    check("the reference agrees with itself", compare(&cases, &qemu, &qemu)?.iter().all(|v| matches!(v, Verdict::Same)));
    let mut found: Vec<Vec<bool>> = Vec::new();
    for (name, honest) in [("QEMU", &qemu), ("the interpreter", &steps)] {
        let broken = Side::Altered(honest, alter);
        let verdicts = compare(&cases, &broken, honest)?;
        let has = |c: &Case| c.code.iter().any(|i| i.isa == Isa::A32 && swapped(i.word).is_some());
        let failed: Vec<bool> = verdicts.iter().map(bad).collect();
        let affected = cases.iter().filter(|c| has(c)).count();
        // Some exchanged instructions are never reached, or their results are overwritten.
        let count = failed.iter().filter(|f| **f).count();
        check(&format!("{name} with ADD and SUB exchanged: {count} of {affected} affected cases differ"), count * 4 > affected);
        found.push(failed);
        check("  and no unaffected case does", cases.iter().zip(&verdicts).all(|(c, v)| has(c) || !bad(v)));
        let mut named = 0;
        let sample: Vec<&Case> = cases.iter().zip(&verdicts).filter(|(_, v)| bad(v)).map(|(c, _)| c).take(10).collect();
        for case in &sample {
            let (small, verdict) = shrink(case, &broken, honest)?;
            named += (small.code.len() == 1 && has(&small) && bad(&verdict)) as usize;
        }
        check(&format!("  shrinking names the exchanged instruction in {named} of {} cases", sample.len()), named == sample.len() && named > 0);
    }
    check("both find the same cases", found[0] == found[1]);
    let broken = Side::Altered(&qemu, wrong_flag);
    check("a reference started with the wrong carry flag always differs or overwrites it", compare(&cases, &broken, &qemu)?.iter().filter(|v| bad(v)).count() > cases.len() / 2);
    Ok(ok)
}

fn check_table(seed: u64) -> Result<bool, String> {
    let mut ok = true;
    for (class, name, insns) in samples(seed, 400) {
        let Some(verdicts) = predictable(insns[0].isa, &insns) else { return Err("llvm-mc is not available".into()) };
        let rejected: Vec<_> = insns.iter().zip(&verdicts).filter(|(_, ok)| !**ok).map(|(i, _)| *i).collect();
        if rejected.is_empty() { continue }
        ok = false;
        println!("{class}/{name}: LLVM rejects {} of {}, e.g. {:08x} {}", rejected.len(), insns.len(), rejected[0].word, disassemble(rejected[0]));
    }
    Ok(ok)
}
