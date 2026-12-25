//! A test case, its fixed virtual layout, and its image inside one physical slot.
use crate::rng::Rng;
use n42_core::cpu::CpuState;

/// Offsets inside a slot. The runner reads `STATE` and writes `RESULT`.
pub const RESULT: u32 = 0x400;
pub const L2: u32 = 0x800;
pub const L2_EXTRA: u32 = 0xc00;
pub const CODE: u32 = 0x1000;
pub const DATA: u32 = 0x2000;
pub const DATA_LEN: u32 = 0x2000;
pub const L1: u32 = 0x4000;
pub const SLOT_SIZE: u32 = 0x8000;

/// Default mapping: code (read-only, executable), two data pages (full access, XN), a second view
/// of data page 1 (user read-only, XN), then nothing.
pub const VA: u32 = 0x0010_0000;
pub const CODE_VA: u32 = VA + CODE;
pub const DATA_VA: u32 = VA + DATA;
pub const VIEW_VA: u32 = VA + 0x4000;
pub const HOLE_VA: u32 = VA + 0x5000;
/// Offset of the first instruction inside the code page.
pub const ENTRY: u32 = 0x800;

pub const SCTLR: u32 = 0x00c5_187d;
pub const SCTLR_A: u32 = 1 << 1;
pub const SCTLR_TRE: u32 = 1 << 28;
pub const SCTLR_AFE: u32 = 1 << 29;
pub const FPEXC_EN: u32 = 1 << 30;

/// Every memory type Normal, write-back: unaligned accesses stay predictable.
pub const PRRR: u32 = 0x0000_aaaa;
pub const NMRR: u32 = 0xffff_ffff;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa { A32, T16, T32 }

/// `word` is what the matching `step` receives: T32 has its first halfword in the upper half.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Insn { pub word: u32, pub isa: Isa }
impl Insn {
    pub fn len(self) -> u32 { if self.isa == Isa::T16 { 2 } else { 4 } }
    pub fn is_empty(self) -> bool { false }
    pub fn bytes(self) -> Vec<u8> {
        match self.isa {
            Isa::A32 => self.word.to_le_bytes().to_vec(),
            Isa::T16 => (self.word as u16).to_le_bytes().to_vec(),
            Isa::T32 => self.word.rotate_left(16).to_le_bytes().to_vec(),
        }
    }
}

/// A word in the case's translation tables; `relocate` adds the slot's physical address.
#[derive(Clone, Copy, Debug)]
pub struct Entry { pub offset: u32, pub value: u32, pub relocate: bool }

#[derive(Clone, Debug)]
pub struct Case {
    pub class: &'static str,
    pub name: String,
    /// Initial state. `r[15]` is the entry address; `ttbr0` is relative to the slot.
    /// `spsr[Und]` always equals `cpsr`, because the runner enters through it.
    pub cpu: CpuState,
    pub code: Vec<Insn>,
    pub data: Vec<u8>,
    /// Surround the code with breakpoints (for branches) instead of random literals.
    pub fenced: bool,
    pub literal_seed: u64,
    pub tables: Vec<Entry>,
    /// Physical alignment of the slot; sections need 1 MiB, supersections 16 MiB.
    pub align: u32,
}

pub const BKPT_ARM: u32 = 0xe12f_ff7f;
pub const BKPT_THUMB: u16 = 0xbeff;

impl Case {
    /// A case with the default mapping, zero data and a user-mode state.
    pub fn new(class: &'static str, name: impl Into<String>, thumb: bool) -> Self {
        let mut cpu = CpuState::new(0);
        cpu.cpsr = if thumb { 0x30 } else { 0x10 };
        cpu.r[15] = CODE_VA + ENTRY;
        cpu.fpexc = FPEXC_EN;
        cpu.cp15.sctlr = SCTLR;
        cpu.cp15.cpacr = 0xf << 20;
        cpu.cp15.ttbr0 = L1;
        cpu.cp15.ttbcr = 4;
        // Domain 0 holds the runner's page, 1 its private view of RAM, 2 the case.
        cpu.cp15.dacr = 0x11;
        cpu.cp15.prrr = PRRR;
        cpu.cp15.nmrr = NMRR;
        let small = |page: u32, pa: u32, flags: u32| Entry { offset: L2 + page * 4, value: pa | flags | 0x4e, relocate: true };
        let tables = vec![
            Entry { offset: L1 + (VA >> 20) * 4, value: L2 | 2 << 5 | 1, relocate: true },
            small(1, CODE, 0x230),
            small(2, DATA, 0x31),
            small(3, DATA + 0x1000, 0x31),
            small(4, DATA + 0x1000, 0x21),
        ];
        Self { class, name: name.into(), cpu, code: Vec::new(), data: vec![0; DATA_LEN as usize], fenced: true, literal_seed: 0, tables, align: SLOT_SIZE }
    }
    pub fn code_len(&self) -> u32 { self.code.iter().map(|i| i.len()).sum() }
    pub fn code_end(&self) -> u32 { self.cpu.r[15] + self.code_len() }

    pub fn cpu_at(&self, slot: u32) -> CpuState {
        let mut cpu = self.cpu.clone();
        cpu.cp15.ttbr0 = cpu.cp15.ttbr0.wrapping_add(slot);
        cpu.cp15.ttbr1 = crate::layout::TTBR1;
        cpu.cp15.vbar = crate::layout::BASE;
        cpu.spsr[3] = cpu.cpsr;
        cpu.next_pc = cpu.r[15];
        cpu
    }

    fn code_page(&self) -> Vec<u8> {
        let mut page = Vec::with_capacity(0x1000);
        let thumb = self.cpu.thumb();
        while page.len() < 0x1000 {
            if thumb { page.extend_from_slice(&BKPT_THUMB.to_le_bytes()) } else { page.extend_from_slice(&BKPT_ARM.to_le_bytes()) }
        }
        let start = (self.cpu.r[15] & 0xfff) as usize;
        let code: Vec<u8> = self.code.iter().flat_map(|i| i.bytes()).collect();
        if !self.fenced {
            let mut rng = Rng(self.literal_seed);
            let after = (start + code.len() + 32) & !3;
            for i in (0..(start & !3)).step_by(4).chain((after.min(0x1000)..0x1000).step_by(4)) { page[i..i + 4].copy_from_slice(&rng.word().to_le_bytes()) }
        }
        let here = code.len().min(0x1000 - start);
        page[start..start + here].copy_from_slice(&code[..here]);
        page
    }

    /// Everything the slot holds before the case runs.
    pub fn image(&self, slot: u32) -> Vec<u8> {
        let mut image = vec![0; L1 as usize];
        put_state(&mut image, &self.cpu_at(slot));
        image[CODE as usize..DATA as usize].copy_from_slice(&self.code_page());
        image[DATA as usize..L1 as usize].copy_from_slice(&self.data);
        // Code that reaches the end of its page continues in the first data page, which is only
        // executable if the case says so, and is followed by a breakpoint there.
        if self.code_end() > CODE_VA + 0xfff {
            let mut tail: Vec<u8> = self.code.iter().flat_map(|i| i.bytes()).skip((DATA_VA - self.cpu.r[15]) as usize).collect();
            if self.cpu.thumb() { tail.extend_from_slice(&BKPT_THUMB.to_le_bytes()) } else { tail.extend_from_slice(&BKPT_ARM.to_le_bytes()) }
            image[DATA as usize..DATA as usize + tail.len()].copy_from_slice(&tail);
        }
        for e in &self.tables {
            let at = e.offset as usize;
            if image.len() < at + 4 { image.resize(at + 4, 0) }
            put(&mut image, at, if e.relocate { e.value.wrapping_add(slot) } else { e.value });
        }
        image
    }
}

pub fn put(image: &mut [u8], at: usize, v: u32) { image[at..at + 4].copy_from_slice(&v.to_le_bytes()) }
pub fn get(image: &[u8], at: usize) -> u32 { u32::from_le_bytes(image[at..at + 4].try_into().unwrap()) }

fn put_state(image: &mut [u8], cpu: &CpuState) {
    let flat = Flat::of(cpu);
    let mut at = |offset: usize, v: u32| put(image, offset, v);
    for i in 0..13 { at(i * 4, flat.get(Field::R(i as u8))) }
    at(0x34, flat.get(Field::Bank(3, 0)));
    at(0x38, flat.get(Field::Bank(3, 1)));
    at(0x3c, cpu.r[15] | cpu.thumb() as u32);
    let c = &cpu.cp15;
    for (i, v) in [cpu.cpsr, cpu.fpscr, cpu.fpexc, c.sctlr, c.ttbr0, c.ttbcr, c.dacr, c.contextidr, c.cpacr, c.prrr, c.nmrr, c.tpidrurw, c.tpidruro].into_iter().enumerate() {
        at(0x40 + i * 4, v);
    }
    for (i, f) in BANKS.into_iter().enumerate() { at(0x80 + i * 4, flat.get(f)) }
    for (i, d) in cpu.d.iter().enumerate() { at(0x100 + i * 8, *d as u32); at(0x104 + i * 8, (*d >> 32) as u32) }
}

/// Bank numbers follow `n42_core::cpu::state::Bank`; the second index is SP, LR, SPSR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field { R(u8), Bank(u8, u8), Fiq(u8), Cpsr, Vector, Fpscr, Fpexc, Dfsr, Dfar, Ifsr, Ifar, Contextidr, Par, Tpidrurw, Tpidruro }
const BANKS: [Field; 19] = [
    Field::Bank(0, 0), Field::Bank(0, 1), Field::Bank(1, 0), Field::Bank(1, 1), Field::Bank(1, 2),
    Field::Bank(2, 0), Field::Bank(2, 1), Field::Bank(2, 2), Field::Bank(4, 0), Field::Bank(4, 1), Field::Bank(4, 2),
    Field::Fiq(0), Field::Fiq(1), Field::Fiq(2), Field::Fiq(3), Field::Fiq(4),
    Field::Bank(5, 0), Field::Bank(5, 1), Field::Bank(5, 2),
];
pub const FIELDS: [Field; 47] = {
    let mut f = [Field::Cpsr; 47];
    let mut i = 0;
    while i < 13 { f[i] = Field::R(i as u8); i += 1 }
    while i < 32 { f[i] = BANKS[i - 13]; i += 1 }
    let rest = [
        Field::Cpsr, Field::Vector, Field::Fpscr, Field::Fpexc, Field::Dfsr, Field::Dfar, Field::Ifsr, Field::Ifar,
        Field::Contextidr, Field::Par, Field::Tpidrurw, Field::Tpidruro, Field::Bank(3, 0), Field::Bank(3, 1), Field::Bank(3, 2),
    ];
    while i < 47 { f[i] = rest[i - 32]; i += 1 }
    f
};
/// Where the runner stores each of `FIELDS` in its result.
const RESULT_AT: [usize; 47] = {
    let mut at = [0; 47];
    let mut i = 0;
    while i < 13 { at[i] = i * 4; i += 1 }
    let mut bank = 0;
    while i < 32 { at[i] = 0x80 + bank * 4; bank += 1; i += 1 }
    let rest = [0x6c, 0x3c, 0x44, 0x48, 0x4c, 0x50, 0x54, 0x58, 0x5c, 0x60, 0x64, 0x68, 0x34, 0x38, 0x74];
    while i < 47 { at[i] = rest[i - 32]; i += 1 }
    at
};

impl std::fmt::Display for Field {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        const MODE: [&str; 6] = ["usr", "svc", "abt", "und", "irq", "fiq"];
        match self {
            Field::R(i) => write!(f, "r{i}"),
            Field::Bank(b, i) => write!(f, "{}_{}", ["sp", "lr", "spsr"][*i as usize], MODE[*b as usize]),
            Field::Fiq(i) => write!(f, "r{}_fiq", i + 8),
            other => write!(f, "{}", format!("{other:?}").to_lowercase()),
        }
    }
}

/// The whole architectural state without a notion of "current" bank.
#[derive(Clone, Debug, PartialEq)]
pub struct Flat { pub words: [u32; 47], pub d: [u64; 32] }
impl Flat {
    pub fn get(&self, field: Field) -> u32 { self.words[FIELDS.iter().position(|f| *f == field).unwrap()] }

    pub fn of(cpu: &CpuState) -> Self {
        let current = bank(cpu.cpsr);
        let fiq = current == 5;
        let c = &cpu.cp15;
        let words = FIELDS.map(|field| match field {
            Field::R(i @ 0..=7) => cpu.r[i as usize],
            Field::R(i) => if fiq { cpu.usr_r8_r12[i as usize - 8] } else { cpu.r[i as usize] },
            Field::Fiq(i) => if fiq { cpu.r[i as usize + 8] } else { cpu.fiq_r8_r12[i as usize] },
            Field::Bank(b, 0) => if b as usize == current { cpu.r[13] } else { cpu.banked_sp[b as usize] },
            Field::Bank(b, 1) => if b as usize == current { cpu.r[14] } else { cpu.banked_lr[b as usize] },
            Field::Bank(b, _) => cpu.spsr[b as usize],
            Field::Cpsr => cpu.cpsr,
            Field::Vector => 0,
            Field::Fpscr => cpu.fpscr,
            Field::Fpexc => cpu.fpexc,
            Field::Dfsr => c.dfsr,
            Field::Dfar => c.dfar,
            Field::Ifsr => c.ifsr,
            Field::Ifar => c.ifar,
            Field::Contextidr => c.contextidr,
            Field::Par => c.par,
            Field::Tpidrurw => c.tpidrurw,
            Field::Tpidruro => c.tpidruro,
        });
        Self { words, d: cpu.d }
    }
    /// Decodes what the runner saved.
    pub fn of_result(result: &[u8]) -> Self {
        Self {
            words: RESULT_AT.map(|at| get(result, at)),
            d: std::array::from_fn(|i| get(result, 0x100 + i * 8) as u64 | (get(result, 0x104 + i * 8) as u64) << 32),
        }
    }
}

/// Index of the register bank a CPSR value selects (System shares User's).
pub fn bank(cpsr: u32) -> usize {
    match cpsr & 0x1f { 0x13 => 1, 0x17 => 2, 0x1b => 3, 0x12 => 4, 0x11 => 5, _ => 0 }
}
