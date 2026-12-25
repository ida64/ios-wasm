//! Checks translated code: every run is rehearsed, rolled back and repeated by the interpreter from
//! the same state, whose result stays. The first difference stops the machine.
//!
//! While this is on no page has a fast write mapping and regions are not chained, so all stores
//! arrive at `record`. Device registers are not touched twice: a rehearsal that reaches one leaves
//! as it does after a fault. Everything must run on one thread.
use super::*;
use crate::jit::emit::INFO_WRITE;
use std::fmt::Write;

#[derive(Default)]
pub(super) struct Shadow {
    phase: Phase,
    /// Address and length of each write in the current phase; `old` holds the bytes before it.
    writes: Vec<(u32, u32)>,
    old: Vec<u8>,
    stats: ShadowStats,
    divergence: Option<String>,
}
#[derive(Clone, Copy, Default, PartialEq)]
enum Phase { #[default] Idle, Rehearsal, Reference }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowStats {
    /// Runs of generated code that were compared, and the instructions they covered.
    pub runs: u64,
    pub instructions: u64,
    /// Instructions generated code claimed beyond those, because it counts a block when it enters it.
    pub overcounted: u64,
}

impl Shadow {
    pub(super) fn record(&mut self, ram: &Ram, pa: u32, len: u32) {
        if self.phase == Phase::Idle { return }
        let at = self.old.len();
        self.old.resize(at + len as usize, 0);
        if ram.read(pa, &mut self.old[at..]) { self.writes.push((pa, len)) } else { self.old.truncate(at) }
    }
    fn begin(&mut self, phase: Phase) {
        self.phase = phase;
        self.writes.clear();
        self.old.clear();
    }
    /// Undoes the rehearsal's writes and returns the bytes it left behind, by address.
    fn roll_back(&mut self, ram: &Ram) -> Vec<(u32, u8)> {
        let mut left = Vec::with_capacity(self.old.len());
        for &(pa, len) in &self.writes {
            let start = left.len();
            left.resize(start + len as usize, (0, 0));
            for (i, b) in left[start..].iter_mut().enumerate() { *b = (pa + i as u32, byte(ram, pa + i as u32)) }
        }
        left.sort_unstable();
        left.dedup();
        let mut end = self.old.len();
        for &(pa, len) in self.writes.iter().rev() {
            let start = end - len as usize;
            let _ = ram.write(pa, &self.old[start..end]);
            end = start;
        }
        left
    }
    /// Addresses where the reference left something else than the rehearsal.
    fn compare(&self, ram: &Ram, rehearsed: &[(u32, u8)]) -> Vec<(u32, u8, u8)> {
        let mut wrong: Vec<_> = rehearsed.iter().map(|&(pa, b)| (pa, b, byte(ram, pa))).filter(|(_, a, b)| a != b).collect();
        let mut old = self.old.iter();
        let mut seen = BTreeSet::new();
        for &(pa, len) in &self.writes {
            for (pa, &before) in (pa..pa + len).zip(&mut old) {
                // Only the first write to a byte knows what the rehearsal left alone.
                if rehearsed.binary_search_by_key(&pa, |r| r.0).is_ok() || !seen.insert(pa) { continue }
                if byte(ram, pa) != before { wrong.push((pa, before, byte(ram, pa))) }
            }
        }
        wrong
    }
}
fn byte(ram: &Ram, pa: u32) -> u8 {
    let mut b = [0];
    let _ = ram.read(pa, &mut b);
    b[0]
}

/// `jit_host_addr` that records writes and creates no fast write mapping.
pub(super) fn host_addr(m: &Machine, shadow: &Mutex<Shadow>, cpu: &CpuState, va: u32, info: u32) -> u32 {
    let (len, align, write) = (info & 0xff, info >> 8 & 0xff, info & INFO_WRITE != 0);
    if va & align.wrapping_sub(1) != 0 || (va & 0xfff) + len > 0x1000 { return u32::MAX }
    let access = if write { Access::Write } else { Access::Read };
    let place = m.cores[cpu.cpu_id as usize].tlb().lookup(&m.ram, cpu, va, access, cpu.privileged(), |_| true);
    let Ok(mmu::Location::Dram { offset, .. }) = place else { return u32::MAX };
    if write {
        let pa = DRAM_BASE.wrapping_add(offset);
        if m.code().is_some_and(|c| c.is_code_page(pa)) { return u32::MAX }
        lock(shadow).record(&m.ram, pa, len);
    }
    offset
}

impl Machine {
    /// Generated code is running on trial and must not reach a device.
    pub(super) fn rehearsing(&self) -> bool { self.shadow.as_ref().is_some_and(|s| lock(s).phase == Phase::Rehearsal) }
    /// How the first wrong run of generated code differed from the interpreter.
    pub fn divergence(&self) -> Option<String> { lock(self.shadow.as_ref()?).divergence.clone() }
    pub fn shadow_stats(&self) -> Option<ShadowStats> { Some(lock(self.shadow.as_ref()?).stats) }
}

/// The same registers; `r[15]` has no meaning between instructions.
fn differences(a: &CpuState, b: &CpuState) -> Vec<String> {
    let mut out = Vec::new();
    let mut check = |name: String, a: u64, b: u64| if a != b { out.push(format!("{name}: generated {a:#x}, interpreter {b:#x}")) };
    for i in 0..15 { check(format!("r{i}"), a.r[i].into(), b.r[i].into()) }
    check("next_pc".into(), a.next_pc.into(), b.next_pc.into());
    check("cpsr".into(), a.cpsr.into(), b.cpsr.into());
    check("fpscr".into(), a.fpscr.into(), b.fpscr.into());
    for i in 0..32 { check(format!("d{i}"), a.d[i], b.d[i]) }
    let rest = |s: &CpuState| {
        let mut s = s.clone();
        (s.r, s.next_pc, s.cpsr, s.fpscr, s.d) = ([0; 16], 0, 0, 0, [0; 32]);
        s
    };
    if rest(a) != rest(b) { out.push(format!("other state: generated {:x?}\ninterpreter {:x?}", rest(a), rest(b))) }
    out
}

impl<H: CodeHost> JitEngine<H> {
    pub(super) fn run_checked(&mut self, code: &CodeCache, cpu: &mut CpuState, mem: &mut CoreMemory, budget: u32) -> (u32, BlockExit) {
        let machine = mem.vm.host.machine;
        let Some(shadow) = &machine.shadow else { return (0, BlockExit::Interpret) };
        let mut done = 0;
        while done < budget {
            let Some((key, index)) = self.find(code, cpu, mem) else { break };
            // SAFETY: `context` is this core's context, on its own thread.
            unsafe { &(*context(cpu)).attention }.store(0, SeqCst);
            if mem.interrupted(cpu) { return (done, BlockExit::Next) }
            let before = cpu.clone();
            // Short budgets test leaving a loop, longer ones going round in it.
            let limit = [1, 40, budget - done, 7][lock(shadow).stats.runs as usize % 4].min(budget - done) as i32;
            lock(shadow).begin(Phase::Rehearsal);
            let raw = context(cpu);
            // SAFETY: `find` installed the block, and `cpu` is not used until the call returns.
            let (exit, ran) = unsafe {
                (*raw).prepare(limit);
                let exit = self.host.call(index, raw);
                (exit, limit.wrapping_sub((*raw).budget).max(0) as u32)
            };
            let after = cpu.clone();
            cpu.clone_from(&before);
            let rehearsed = {
                let mut s = lock(shadow);
                let bytes = s.roll_back(&machine.ram);
                s.begin(Phase::Reference);
                bytes
            };
            // A run that hands an instruction to the interpreter has counted its whole block, so
            // the interpreter may arrive there a little earlier.
            let slack = if exit == BlockExit::Next as i32 { 0 } else { 200 };
            let (mut steps, mut fetch, mut wrong) = (0, FetchPage::NONE, Vec::new());
            let verdict = loop {
                if cpu.next_pc == after.next_pc && steps + slack >= ran {
                    wrong = differences(&after, cpu);
                    wrong.extend(lock(shadow).compare(&machine.ram, &rehearsed).iter()
                        .map(|(pa, a, b)| format!("memory {pa:#010x}: generated {a:#04x}, interpreter {b:#04x}")));
                    if wrong.is_empty() { break Ok(()) }
                }
                if steps >= ran { break Err(format!("after {steps} instructions the interpreter is at {:#010x}", cpu.next_pc)) }
                steps += 1;
                let pc = cpu.next_pc;
                let result = fetch.instruction(cpu, &mut mem.vm).and_then(|(insn, len)| {
                    cpu.r[15] = pc;
                    cpu.next_pc = pc.wrapping_add(len);
                    if cpu.thumb() { thumb::step(cpu, mem, insn, len == 4) } else { arm::step(cpu, mem, insn) }
                });
                if let Err(trap) = result { break Err(format!("the interpreter took {trap:x?} at {pc:#010x} after {steps} instructions")) }
            };
            let mut s = lock(shadow);
            s.begin(Phase::Idle);
            if let Err(why) = verdict {
                let report = describe(machine, &key, &before, &after, cpu, exit, ran, limit, &why, &wrong);
                s.divergence = Some(report);
                drop(s);
                machine.stop();
                return (done, BlockExit::Next);
            }
            s.stats.runs += 1;
            s.stats.instructions += u64::from(steps);
            s.stats.overcounted += u64::from(ran - steps);
            drop(s);
            done += steps;
            if exit != BlockExit::Next as i32 || steps == 0 { break }
        }
        (done, if done < budget { BlockExit::Interpret } else { BlockExit::Next })
    }
}

#[allow(clippy::too_many_arguments)]
fn describe(
    m: &Machine, key: &BlockKey, before: &CpuState, after: &CpuState, now: &CpuState, exit: i32, ran: u32, limit: i32, why: &str, wrong: &[String],
) -> String {
    let mut page = [0; 0x1000];
    let _ = m.ram.read(key.pa & !0xfff, &mut page);
    let region = translate::translate(*key, &page, &translate::Config::default());
    let mut out = format!("block {key:x?}: exit {exit}, {ran} instructions of {limit}, to {:#010x}; {why}\n", after.next_pc);
    for line in wrong { let _ = writeln!(out, "  {line}"); }
    let (start, end) = ((region.span.0 & 0xfff) as usize, region.span.1.wrapping_sub(key.va & !0xfff) as usize);
    let _ = write!(out, "code {:#010x}:", region.span.0);
    for half in page[start..end.clamp(start, 0x1000)].chunks(2) { let _ = write!(out, " {:02x}{:02x}", half[half.len() - 1], half[0]); }
    let _ = write!(out, "\n{region}\nbefore {before:x?}\ngenerated {after:x?}\ninterpreter {now:x?}");
    out
}
