//! Assembly and disassembly through clang and LLVM tools.
use crate::case::{Insn, Isa};
use std::io::Write;
use std::process::{Command, Stdio};

fn pipe(program: &str, args: &[&str], input: &str) -> Result<(Vec<u8>, String), String> {
    let mut child = Command::new(program).args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().map_err(|e| format!("{program}: {e}"))?;
    let mut stdin = child.stdin.take().unwrap();
    let text = input.to_owned();
    let writer = std::thread::spawn(move || { let _ = stdin.write_all(text.as_bytes()); });
    let out = child.wait_with_output().map_err(|e| format!("{program}: {e}"))?;
    let _ = writer.join();
    Ok((out.stdout, String::from_utf8_lossy(&out.stderr).into_owned()))
}

/// Assembles position-independent ARM or Thumb source and returns its `.text`.
pub fn assemble(source: &str) -> Result<Vec<u8>, String> {
    let object = std::env::temp_dir().join(format!("n42-difftest-{}-{:?}.o", std::process::id(), std::thread::current().id()));
    let path = object.to_string_lossy().into_owned();
    let (_, errors) = pipe("clang", &["-target", "armv7a-none-eabi", "-mfpu=neon-vfpv4", "-c", "-x", "assembler", "-", "-o", &path], source)?;
    let bytes = std::fs::read(&object).map_err(|_| format!("clang could not assemble:\n{errors}"));
    let _ = std::fs::remove_file(&object);
    section_text(&bytes?).ok_or_else(|| "clang produced no usable .text section".into())
}

/// Contents of `.text` in a 32-bit little-endian ELF object.
fn section_text(elf: &[u8]) -> Option<Vec<u8>> {
    let half = |at: usize| Some(u16::from_le_bytes(elf.get(at..at + 2)?.try_into().ok()?) as usize);
    let word = |at: usize| Some(u32::from_le_bytes(elf.get(at..at + 4)?.try_into().ok()?) as usize);
    let (table, size, count, names) = (word(0x20)?, half(0x2e)?, half(0x30)?, half(0x32)?);
    let names = word(table + names * size + 16)?;
    (0..count).find_map(|i| {
        let at = table + i * size;
        if !elf.get(names + word(at)?..)?.starts_with(b".text\0") { return None }
        let from = word(at + 16)?;
        elf.get(from..from + word(at + 20)?).map(<[u8]>::to_vec)
    })
}

fn llvm_mc() -> &'static str {
    const HOMEBREW: &str = "/opt/homebrew/opt/llvm/bin/llvm-mc";
    if std::path::Path::new(HOMEBREW).exists() { HOMEBREW } else { "llvm-mc" }
}
fn decode(isa: Isa, input: &str) -> Result<(Vec<u8>, String), String> {
    let triple = if isa == Isa::A32 { "-triple=armv7a" } else { "-triple=thumbv7a" };
    pipe(llvm_mc(), &["--disassemble", triple, "-mattr=+neon,+vfp4,+fp16,+hwdiv,+hwdiv-arm,+virtualization,+mp"], input)
}
fn hex(i: Insn) -> String { i.bytes().iter().map(|b| format!("{b:#04x} ")).collect() }

/// Text of one instruction, or why there is none.
pub fn disassemble(i: Insn) -> String {
    match decode(i.isa, &(hex(i) + "\n")) {
        Err(_) => "(no llvm-mc)".into(),
        Ok((out, errors)) => {
            let out = String::from_utf8_lossy(&out);
            let text = out.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with('.')).unwrap_or("(LLVM: not an instruction)").replace('\t', " ");
            if errors.contains("potentially undefined") { text + "  (LLVM: unpredictable)" } else { text }
        }
    }
}

/// For each instruction, whether LLVM considers it valid and predictable. `None` without llvm-mc.
pub fn predictable(isa: Isa, insns: &[Insn]) -> Option<Vec<bool>> {
    let input: String = insns.iter().map(|i| hex(*i) + "\n").collect();
    let (_, errors) = decode(isa, &input).ok()?;
    let mut ok = vec![true; insns.len()];
    for line in errors.lines().filter(|l| l.contains("warning:") || l.contains("error:")) {
        if let Some(n) = line.split(':').nth(1).and_then(|n| n.parse::<usize>().ok()) { if let Some(slot) = ok.get_mut(n.wrapping_sub(1)) { *slot = false } }
    }
    Some(ok)
}
