//! Lowers IR regions to WebAssembly modules.
//!
//! # Module
//! One module holds a batch of regions, one function each, of type `(cpu: i32) -> i32`. `cpu` points
//! to a [`JitCpu`]; the result is a `BlockExit`. Imports from `env`: `memory` (shared), `table`,
//! `base` (table index of the first function) and the functions in [`HELPERS`]. An active element
//! segment installs the functions at `base..`; the first is also exported as `run`.
//!
//! # Entering and leaving
//! Every function first returns `Next` if `JitCpu::budget` is not positive or `JitCpu::attention` is
//! set, having changed nothing; loops repeat the check on each back edge. Every way out has stored
//! all guest state, `next_pc` included.
//!
//! A `Next` exit continues directly in the successor when it is known: exits listed by [`links`]
//! through their link cell (table index, 0 = unlinked), all others through [`JitCpu::jumps`].
//!
//! # Memory
//! Accesses use the inline probe described in `cpu::mmu`; `Op::HostAddr` yields a DRAM offset, to
//! which each access adds `Ram::base()`. On a miss a helper does the access. A helper that fails has
//! changed nothing and raised nothing: the block leaves with `Interpret` at the instruction, and the
//! interpreter repeats it and takes the exception.
use super::cache::{Exit as Link, LINKS};
use super::ir::{self, BlockId, ExitId, Lane, Loop, Mem, Op, Region, Span, Target, Term, Val, Var};
use super::translate::{KEY_PRIVILEGED, KEY_THUMB, KEY_WRITABLE};
use super::wasm::{Encoder, Ty, op};
use super::{BlockExit, BlockKey};
use crate::bus::{Ram, Size};
use crate::cpu::mmu::{self, CpuContext, Location, Tlb};
use crate::cpu::state::{CPSR_T, CpuState};
use crate::cpu::{Access, Memory};
use std::alloc::{Layout, alloc_zeroed, handle_alloc_error};
use std::mem::offset_of;
use std::sync::atomic::AtomicU32;

// ---- State shared with generated code ----

pub const JUMPS: usize = 8192;
/// Slots that the addresses of one 4 KiB page map to: an aligned run.
const PAGE_JUMPS: usize = 2048;
/// Pages of one program differ in their upper bits only, so those take part in the index.
fn jump_index(pc: u32) -> usize { ((pc ^ pc >> 12) >> 1) as usize % JUMPS }

/// Direct-mapped cache from guest addresses to function-table indexes, for exits without a link.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Jump {
    /// Guest address, with bit 0 set for Thumb.
    pub pc: u32,
    /// `jump_flags` of the block; `u32::MAX` marks an empty entry.
    pub flags: u32,
    pub index: u32,
    /// `Tlb::jump_space` when the entry was made.
    pub space: u32,
}
const NO_JUMP: Jump = Jump { pc: 0, flags: u32::MAX, index: 0, space: 0 };

/// Everything generated code reaches from its argument.
#[repr(C, align(16))]
pub struct JitCpu {
    pub ctx: CpuContext,
    /// Guest instructions left; generated code subtracts what it executes.
    pub budget: i32,
    /// Any thread stores non-zero to make generated code return soon.
    pub attention: AtomicU32,
    /// Calls that may still nest when tail calls are not used.
    pub depth: u32,
    /// Result of `jit_load`.
    pub value: u32,
    pub jumps: [Jump; JUMPS],
    /// Bits of the pages, by number modulo 4096, that may have entries in `jumps`.
    jump_pages: [u64; 64],
}
/// The part of `BlockKey::flags` that a jump must know about its target. The Thumb bit is part of the
/// address, and whether the page is writable follows from the address.
fn jump_flags(flags: u32) -> u32 { flags & !(KEY_THUMB | KEY_WRITABLE) }
fn page_bit(va: u32) -> (usize, u64) { ((va >> 18 & 63) as usize, 1 << (va >> 12 & 63)) }
impl JitCpu {
    /// Built in place: it is too large for a worker's stack.
    pub fn new(cpu_id: u32) -> Box<Self> {
        let ctx = CpuContext::new(cpu_id);
        let layout = Layout::new::<Self>();
        // SAFETY: the layout is non-zero sized. `ctx` is moved in bitwise and its old box freed
        // without dropping it; every other field is an integer, for which zero is valid.
        let mut cpu = unsafe {
            let p = alloc_zeroed(layout).cast::<Self>();
            if p.is_null() { handle_alloc_error(layout) }
            let ctx = Box::into_raw(ctx);
            std::ptr::copy_nonoverlapping(ctx, &raw mut (*p).ctx, 1);
            drop(Box::from_raw(ctx.cast::<std::mem::ManuallyDrop<CpuContext>>()));
            Box::from_raw(p)
        };
        cpu.clear_jumps();
        cpu
    }
    /// Call before each entry into generated code from the dispatcher.
    pub fn prepare(&mut self, budget: i32) {
        self.budget = budget;
        self.depth = 64;
    }
    /// Lets indirect and cross-page exits reach the block `key` at table index `index`, in the
    /// current address space (`Tlb::sync` must have run). `forget` must follow when the block is
    /// removed, and `forget_page` when the TLB drops a page.
    pub fn remember(&mut self, key: &BlockKey, index: u32) {
        let Some(space) = self.ctx.tlb.jump_space(key.va, key.flags & KEY_PRIVILEGED != 0) else { return };
        let pc = key.va | (key.flags & KEY_THUMB != 0) as u32;
        self.jumps[jump_index(pc)] = Jump { pc, flags: jump_flags(key.flags), index, space };
        let (word, bit) = page_bit(pc);
        self.jump_pages[word] |= bit;
    }
    pub fn forget(&mut self, key: &BlockKey) {
        let pc = key.va | (key.flags & KEY_THUMB != 0) as u32;
        let jump = &mut self.jumps[jump_index(pc)];
        if jump.pc == pc { *jump = NO_JUMP }
    }
    /// `va` is any address in a 4 KiB page.
    pub fn forget_page(&mut self, va: u32) {
        let (word, bit) = page_bit(va);
        // Most pages hold data.
        if self.jump_pages[word] & bit == 0 { return }
        let start = jump_index(va & !0xfff) & !(PAGE_JUMPS - 1);
        for jump in &mut self.jumps[start..][..PAGE_JUMPS] { if (jump.pc ^ va) >> 12 == 0 { *jump = NO_JUMP } }
    }
    pub fn clear_jumps(&mut self) {
        self.jumps.fill(NO_JUMP);
        self.jump_pages.fill(0);
    }
    /// Where generated code would jump for `pc` (bit 0 set for Thumb).
    #[cfg(test)]
    pub(crate) fn jump_target(&self, pc: u32, flags: u32) -> Option<u32> {
        let jump = &self.jumps[jump_index(pc)];
        let space = self.ctx.tlb.jump_space(pc, flags & KEY_PRIVILEGED != 0);
        (jump.pc == pc && jump.flags == jump_flags(flags) && Some(jump.space) == space).then_some(jump.index)
    }
}

const NEXT_PC: u32 = offset_of!(CpuState, next_pc) as u32;
const CPSR: u32 = offset_of!(CpuState, cpsr) as u32;
const BUDGET: u32 = offset_of!(JitCpu, budget) as u32;
const ATTENTION: u32 = offset_of!(JitCpu, attention) as u32;
const DEPTH: u32 = offset_of!(JitCpu, depth) as u32;
const VALUE: u32 = offset_of!(JitCpu, value) as u32;
const JUMP: u32 = offset_of!(JitCpu, jumps) as u32;

// ---- Slow-path helpers ----

const I32: Ty = Ty::I32;
/// Type indexes: 0 = blocks, 1 = three parameters, 2 = four parameters.
const TYPES: [(&[Ty], &[Ty]); 3] = [(&[I32], &[I32]), (&[I32; 3], &[I32]), (&[I32; 4], &[I32])];
/// Imported functions with their type index. The emulator exports them under these names:
/// * `jit_load(cpu, va, info) -> ok`: result in `JitCpu::value`; see [`load`];
/// * `jit_store(cpu, va, info, value) -> ok`; see [`store`];
/// * `jit_host_addr(cpu, va, info) -> offset`: DRAM offset, or `u32::MAX`; see [`host_addr`].
pub const HELPERS: [(&str, u32); 3] = [("jit_load", 1), ("jit_store", 2), ("jit_host_addr", 1)];
const LOAD: u32 = 0;
const STORE: u32 = 1;
const HOST_ADDR: u32 = 2;

const INFO_SIGNED: u32 = 1 << 4;
pub(crate) const INFO_USER: u32 = 1 << 5;
pub(crate) const INFO_WRITE: u32 = 1 << 16;

fn size(info: u32) -> Size { match info & 7 { 1 => Size::Byte, 2 => Size::Half, _ => Size::Word } }

/// Body of `jit_load`: the extended value, or `None` when the access faults.
pub fn load(mem: &mut impl Memory, cpu: &CpuState, va: u32, info: u32) -> Option<u32> {
    let v = mem.read(cpu, va, size(info), info & INFO_USER != 0).ok()?;
    Some(match size(info) {
        Size::Byte if info & INFO_SIGNED != 0 => v as i8 as u32,
        Size::Half if info & INFO_SIGNED != 0 => v as i16 as u32,
        _ => v,
    })
}
/// Body of `jit_store`: whether the store happened.
pub fn store(mem: &mut impl Memory, cpu: &CpuState, va: u32, info: u32, value: u32) -> bool {
    mem.write(cpu, va, size(info), value, info & INFO_USER != 0).is_ok()
}
/// Body of `jit_host_addr`: DRAM offset of a range that lies in one page, or `u32::MAX`.
pub fn host_addr(tlb: &Tlb, ram: &Ram, cpu: &CpuState, va: u32, info: u32, is_code: impl Fn(u32) -> bool) -> u32 {
    let (len, align) = (info & 0xff, info >> 8 & 0xff);
    let access = if info & INFO_WRITE != 0 { Access::Write } else { Access::Read };
    if va & align.wrapping_sub(1) != 0 || (va & 0xfff) + len > 0x1000 { return u32::MAX }
    match tlb.lookup(ram, cpu, va, access, cpu.privileged(), is_code) {
        Ok(Location::Dram { offset, code: false }) => offset,
        _ => u32::MAX,
    }
}

// ---- Links ----

/// The exits that own link cell 0, 1, ...: static, on the region's own page, used by a terminator.
fn link_exits(r: &Region) -> [Option<ExitId>; LINKS] {
    let mut out = [None; LINKS];
    let mut n = 0;
    for target in r.blocks.iter().flat_map(|b| b.term.targets()) {
        let Target::Exit(id) = target else { continue };
        let e = &r.exits[id.0 as usize];
        let near = e.code == BlockExit::Next && !e.stay && e.pc.is_some_and(|pc| (pc ^ r.key.va) >> 12 == 0);
        if n < LINKS && near && !out.contains(&Some(id)) { out[n] = Some(id); n += 1 }
    }
    out
}
/// Targets of the region's link cells, for `NewBlock::exits`.
pub fn links(r: &Region) -> [Option<Link>; LINKS] {
    link_exits(r).map(|id| {
        let e = &r.exits[id?.0 as usize];
        Some(Link { va: e.pc?, flags: e.flags })
    })
}

// ---- Emitter ----

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// `Ram::base()`.
    pub ram_base: u32,
    /// The engine supports `return_call_indirect`. Otherwise chained blocks are nested calls.
    pub tail_calls: bool,
}

/// One region of a batch.
pub struct Source<'a> {
    pub region: &'a Region,
    /// Address of the block's link cells, `CodeCache::link_cells`.
    pub links: u32,
}

/// Reuses its buffers from module to module.
pub struct Emitter { config: Config, module: Encoder, scratch: Scratch }
impl Emitter {
    pub fn new(config: Config) -> Self { Self { config, module: Encoder::default(), scratch: Scratch::default() } }

    /// Builds a module with one function per source, in order. The regions must be well formed.
    pub fn emit(&mut self, sources: &[Source]) -> &[u8] {
        let (m, count) = (&mut self.module, sources.len() as u32);
        m.begin();
        m.types(&TYPES);
        m.imports(&HELPERS);
        m.functions(HELPERS.len() as u32, count, 0);
        let code = m.begin_code(count);
        for source in sources {
            self.scratch.reset(source.region);
            let links = link_exits(source.region);
            let s = &mut self.scratch;
            Lower { r: source.region, links, cells: source.links, jump_flags: None, config: self.config, s }.function();
            m.body(&self.scratch.locals, &self.scratch.code.bytes);
        }
        m.end_code(code);
        &m.bytes
    }
}

/// Where the value of an operation is.
#[derive(Clone, Copy, PartialEq)]
enum Loc {
    /// Not computed yet; computed where it is first used.
    Deferred,
    Local(u32),
    /// Equal to a variable's current value.
    Var(Var),
}

#[derive(Clone, Copy, PartialEq)]
enum Label { Tail(Way), Stub(u16), Block(u16), Loop(u16), If }

/// State that a deferred operation may depend on and that is about to change.
#[derive(Clone, Copy)]
enum Change { Var(Var), State { off: u32, len: u32 }, Memory }

const CPU: u32 = 0;
const NONE: u32 = u32::MAX;

#[derive(Default)]
struct Scratch {
    code: Encoder,
    /// Types of the locals after the parameter.
    locals: Vec<Ty>,
    free: Vec<u32>,
    labels: Vec<Label>,
    vars: [u32; Var::COUNT],
    budget: u32,
    /// Locals holding the privileged and the user TLB view.
    views: [u32; 2],
    /// By operation: uses not yet emitted, and location.
    uses: Vec<u16>,
    locs: Vec<Loc>,
    /// Values that depend on mutable state.
    pending: Vec<u16>,
    /// By block: whether it needs a label.
    labelled: Vec<bool>,
    /// By block: variables that may differ from their home on entry.
    dirty: Vec<u32>,
    /// By `Way`: variables to store.
    stores: [u32; 3],
    /// Distinct stubs of the exits of each kind.
    stubs: Vec<(Way, Option<Span>)>,
    /// `local.set` that ends the code so far: start, end and local.
    last_set: (usize, usize, u32),
}
impl Scratch {
    fn reset(&mut self, r: &Region) {
        self.code.bytes.clear();
        self.locals.clear();
        self.free.clear();
        self.labels.clear();
        self.pending.clear();
        self.stubs.clear();
        self.last_set.1 = usize::MAX;
        self.vars = [NONE; Var::COUNT];
        self.views = [NONE; 2];
        self.uses.clear();
        self.uses.resize(r.insts.len(), 0);
        self.locs.clear();
        self.locs.resize(r.insts.len(), Loc::Deferred);
        self.labelled.clear();
        self.labelled.resize(r.blocks.len(), false);
        self.stores = [0; 3];
    }
    fn new_local(&mut self, ty: Ty) -> u32 {
        self.locals.push(ty);
        self.locals.len() as u32
    }
    /// A temporary; returned by `release`.
    fn temp(&mut self, ty: Ty) -> u32 {
        match self.free.iter().rposition(|&l| self.locals[l as usize - 1] == ty) {
            Some(i) => self.free.swap_remove(i),
            None => self.new_local(ty),
        }
    }
    fn release(&mut self, local: u32) { self.free.push(local) }
    fn set(&mut self, local: u32) {
        let start = self.code.bytes.len();
        self.code.set(local);
        self.last_set = (start, self.code.bytes.len(), local);
    }
    /// `local.get`, folded with a directly preceding `local.set`. `last`: the value dies here.
    fn get(&mut self, local: u32, last: bool) {
        let (start, end, set) = self.last_set;
        if end != self.code.bytes.len() || set != local { return self.code.get(local) }
        self.code.bytes.truncate(start);
        if !last { self.code.tee(local) }
        self.last_set.1 = usize::MAX;
    }
}

fn wasm_ty(ty: ir::Ty) -> Ty {
    match ty { ir::Ty::I32 => Ty::I32, ir::Ty::I64 => Ty::I64, ir::Ty::F32 => Ty::F32, ir::Ty::F64 => Ty::F64, ir::Ty::V128 => Ty::V128 }
}
fn ty_bytes(ty: ir::Ty) -> u32 {
    match ty { ir::Ty::I32 | ir::Ty::F32 => 4, ir::Ty::I64 | ir::Ty::F64 => 8, ir::Ty::V128 => 16 }
}
fn full(ty: ir::Ty) -> Mem {
    match ty { ir::Ty::I32 => Mem::I32, ir::Ty::I64 => Mem::I64, ir::Ty::F32 => Mem::F32, ir::Ty::F64 => Mem::F64, ir::Ty::V128 => Mem::V128 }
}
fn is_const(op: &Op) -> bool { matches!(op, Op::I32(_) | Op::I64(_) | Op::F32(_) | Op::F64(_)) }

/// The kinds of exits: to the dispatcher, through a link cell, through the jump cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way { Back, Cell, Jump }
const WAYS: [Way; 3] = [Way::Back, Way::Cell, Way::Jump];

// `Back` and `Cell` exits pass a word to their tail: the page offset of `next_pc` and a detail.
const EXIT_PC: u32 = 0xfff;
/// `Cell`: number of the link cell.
const EXIT_CELL_SHIFT: u32 = 12;
/// `Back`: `next_pc` is in `Var::PC` instead.
const EXIT_FAR: u32 = 1 << 12;
/// `Back`: the `BlockExit`.
const EXIT_CODE_SHIFT: u32 = 13;

struct Lower<'a> {
    r: &'a Region,
    links: [Option<ExitId>; LINKS],
    cells: u32,
    /// `Jump::flags` of the exits that use the jump cache.
    jump_flags: Option<u32>,
    config: Config,
    s: &'a mut Scratch,
}

impl<'a> Lower<'a> {
    fn function(&mut self) {
        let r = self.r;
        let last = r.blocks.len() - 1;
        self.analyse();

        let c = &mut self.s.code;
        let budget = self.s.budget;
        c.get(CPU);
        c.mem(op::I32_LOAD, 2, BUDGET);
        c.tee(budget);
        c.i32(0);
        c.op(op::I32_LE_S);
        c.get(CPU);
        c.atomic(op::ATOMIC_I32_LOAD, 2, ATTENTION);
        c.op(op::I32_OR);
        c.if_();
        c.i32(BlockExit::Next as u32);
        c.op(op::RETURN);
        c.end();
        for (offset, view) in [mmu::VIEW_PRIVILEGED, mmu::VIEW_USER].into_iter().zip(self.s.views) {
            if view == NONE { continue }
            c.get(CPU);
            c.get(CPU);
            c.mem(op::I32_LOAD, 2, offset);
            c.op(op::I32_ADD);
            c.set(view);
        }
        for v in vars(r.load) {
            let Some(home) = v.home() else { continue };
            c.get(CPU);
            c.mem(op::I32_LOAD, 2, home as u32);
            c.set(self.s.vars[v.0 as usize]);
        }

        let used = |s: &Scratch, way: Way| s.stubs.iter().any(|stub| stub.0 == way);
        for way in WAYS {
            if used(self.s, way) { self.open_exit(way, Label::Tail(way)) }
        }
        for i in 0..self.s.stubs.len() { self.open_exit(self.s.stubs[i].0, Label::Stub(i as u16)) }
        self.level(0, last as u16, &r.loops);
        self.s.code.op(op::UNREACHABLE);
        for i in (0..self.s.stubs.len()).rev() {
            self.close();
            let (way, stub) = self.s.stubs[i];
            if let Some(stub) = stub { self.span(stub, None) }
            if self.s.labels.last() != Some(&Label::Tail(way)) { self.branch_to(Label::Tail(way)) }
        }
        for way in WAYS.into_iter().rev() {
            if !used(self.s, way) { continue }
            self.close();
            self.tail(way);
        }
    }

    /// Allocates the fixed locals and finds the labels, the jump flags and what exits need.
    fn analyse(&mut self) {
        let (r, s) = (self.r, &mut *self.s);
        s.budget = s.new_local(I32);
        let mut used = r.load | r.store | Var::PC.bit();
        for o in &r.insts {
            match *o {
                Op::Get(v) | Op::Set(v, _) => used |= v.bit(),
                Op::Load { user, .. } | Op::Store { user, .. } => {
                    let view = (user || r.key.flags & KEY_PRIVILEGED == 0) as usize;
                    if s.views[view] == NONE { s.views[view] = s.new_local(I32) }
                }
                Op::HostAddr { .. } => {
                    let view = (r.key.flags & KEY_PRIVILEGED == 0) as usize;
                    if s.views[view] == NONE { s.views[view] = s.new_local(I32) }
                }
                _ => {}
            }
        }
        for v in vars(used) { s.vars[v.0 as usize] = s.new_local(I32) }

        for (i, b) in r.blocks.iter().enumerate() {
            for t in b.term.targets() {
                if let Target::Block(t) = t && t.0 as usize != i + 1 { s.labelled[t.0 as usize] = true }
            }
        }
        // Exits that need the jump cache all do so with the same flags, bar rare exceptions.
        let flags = r.blocks.iter().flat_map(|b| b.term.targets()).find_map(|t| match t {
            Target::Exit(id) if self.way(id) == Way::Jump => Some(jump_flags(r.exits[id.0 as usize].flags)),
            _ => None,
        });
        self.jump_flags = flags;
        self.find_stores();
    }

    /// Finds the distinct exit stubs, and which variables each kind of exit may have to store.
    fn find_stores(&mut self) {
        let r = self.r;
        let sets = |span: Span| r.insts[span.range()].iter().fold(0, |m, o| if let Op::Set(v, _) = o { m | v.bit() } else { m });
        self.s.dirty.clear();
        self.s.dirty.resize(r.blocks.len(), 0);
        loop {
            let mut changed = false;
            for (i, b) in r.blocks.iter().enumerate() {
                let out = self.s.dirty[i] | sets(b.ops);
                for t in b.term.targets() {
                    let (Target::Block(t) | Target::Loop(t, _)) = t else { continue };
                    let d = &mut self.s.dirty[t.0 as usize];
                    changed |= out & !*d != 0;
                    *d |= out;
                }
            }
            if !changed { break }
        }
        for (i, b) in r.blocks.iter().enumerate() {
            let mut dirty = self.s.dirty[i];
            for o in &r.insts[b.ops.range()] {
                if let Some(id) = o.exit() { self.note_exit(id, Way::Back, dirty) }
                if let Op::Set(v, _) = o { dirty |= v.bit() }
            }
            for t in b.term.targets() {
                match t {
                    Target::Loop(_, id) => self.note_exit(id, Way::Back, dirty),
                    Target::Exit(id) => self.note_exit(id, self.way(id), dirty),
                    Target::Block(_) => {}
                }
            }
        }
    }
    fn note_exit(&mut self, id: ExitId, way: Way, mut dirty: u32) {
        let stub = self.r.exits[id.0 as usize].stub;
        if let Some(span) = stub {
            for o in &self.r.insts[span.range()] { if let Op::Set(v, _) = o { dirty |= v.bit() } }
        }
        self.s.stores[way as usize] |= dirty & self.r.store;
        if !self.s.stubs.contains(&(way, stub)) { self.s.stubs.push((way, stub)) }
    }

    // ---- Control flow ----

    /// Blocks `first..=last` with the loops strictly inside, all within the current label.
    fn level(&mut self, first: u16, last: u16, mut loops: &[Loop]) {
        let inner = |b: u16| loops.iter().any(|l| l.first.0 < b && b <= l.last.0);
        for b in (first + 1..=last).rev() {
            if self.s.labelled[b as usize] && !inner(b) {
                self.s.code.block();
                self.s.labels.push(Label::Block(b));
            }
        }
        let mut b = first;
        while b <= last {
            if self.s.labels.last() == Some(&Label::Block(b)) {
                self.s.code.end();
                self.s.labels.pop();
            }
            if let Some((l, rest)) = loops.split_first() && l.first.0 == b {
                let nested = rest.iter().take_while(|n| n.last <= l.last).count();
                self.s.code.loop_();
                self.s.labels.push(Label::Loop(b));
                self.level(b, l.last.0, &rest[..nested]);
                self.s.code.end();
                self.s.labels.pop();
                loops = &rest[nested..];
                b = l.last.0 + 1;
            } else {
                self.block(b);
                b += 1;
            }
        }
    }

    fn block(&mut self, id: u16) {
        let b = &self.r.blocks[id as usize];
        if b.insns != 0 {
            let budget = self.s.budget;
            self.s.get(budget, false);
            self.s.code.i32(b.insns.into());
            self.s.code.op(op::I32_SUB);
            self.s.set(budget);
        }
        let next = Target::Block(BlockId(id + 1));
        // A branch to the next instruction has two equal targets; its condition is not needed.
        let term = match b.term { Term::Branch { then, other, .. } if then == other => Term::Jump(then), t => t };
        let cond = match term { Term::Branch { cond, .. } => Some(cond), Term::Jump(_) => None };
        self.span(b.ops, cond);
        match term {
            Term::Jump(t) => self.go(t, next),
            Term::Branch { cond, then, other } => {
                self.push(cond);
                if then == next {
                    self.s.code.op(op::I32_EQZ);
                    self.go_if(other);
                } else {
                    self.go_if(then);
                    self.go(other, next);
                }
            }
        }
    }

    fn go(&mut self, t: Target, next: Target) {
        if t == next { return }
        match t {
            Target::Block(b) => self.branch_to(Label::Block(b.0)),
            Target::Loop(b, exit) => self.back_edge(b, exit),
            Target::Exit(id) => self.leave(id, self.way(id)),
        }
    }
    /// Consumes a condition from the stack.
    fn go_if(&mut self, t: Target) {
        if let Target::Block(b) = t {
            let depth = self.depth(Label::Block(b.0));
            return self.s.code.br_if(depth);
        }
        self.open_if();
        self.go(t, Target::Block(BlockId(u16::MAX)));
        self.close();
    }
    fn back_edge(&mut self, header: BlockId, exit: ExitId) {
        let depth = self.depth(Label::Loop(header.0));
        let budget = self.s.budget;
        self.s.get(budget, false);
        let c = &mut self.s.code;
        c.i32(0);
        c.op(op::I32_GT_S);
        c.get(CPU);
        c.atomic(op::ATOMIC_I32_LOAD, 2, ATTENTION);
        c.op(op::I32_EQZ);
        c.op(op::I32_AND);
        c.br_if(depth);
        self.hand_back(exit);
    }
    fn depth(&self, label: Label) -> u32 {
        self.s.labels.iter().rev().position(|l| *l == label).expect("target outside its loop") as u32
    }
    fn branch_to(&mut self, label: Label) {
        let depth = self.depth(label);
        self.s.code.br(depth);
    }
    fn open_if(&mut self) {
        self.s.code.if_();
        self.s.labels.push(Label::If);
    }
    fn close(&mut self) {
        self.s.code.end();
        self.s.labels.pop();
    }

    // ---- Exits ----

    fn cell(&self, id: ExitId) -> Option<u32> {
        self.links.iter().position(|l| *l == Some(id)).filter(|_| self.cells != 0).map(|i| i as u32)
    }
    /// How a terminator leaves through `id`.
    fn way(&self, id: ExitId) -> Way {
        let e = self.r.exits[id.0 as usize];
        if e.code != BlockExit::Next || e.stay { Way::Back }
        else if self.cell(id).is_some() { Way::Cell }
        else if self.jump_flags.is_none_or(|f| f == jump_flags(e.flags)) { Way::Jump }
        else { Way::Back }
    }
    /// Leaves by way of the exit's stub and the tail for `way`.
    fn leave(&mut self, id: ExitId, way: Way) {
        let e = self.r.exits[id.0 as usize];
        let near = e.pc.filter(|pc| way != Way::Jump && (pc ^ self.r.key.va) & !EXIT_PC == 0);
        if near.is_none() && let Some(pc) = e.pc {
            self.s.code.i32(pc);
            self.s.code.set(self.s.vars[Var::PC.0 as usize]);
        }
        let detail = match way {
            Way::Back => (e.code as u32) << EXIT_CODE_SHIFT,
            Way::Cell => self.cell(id).unwrap_or(0) << EXIT_CELL_SHIFT,
            Way::Jump => 0,
        };
        if way != Way::Jump { self.s.code.i32(near.map_or(EXIT_FAR, |pc| pc & EXIT_PC) | detail) }
        let stub = self.s.stubs.iter().position(|s| *s == (way, e.stub)).expect("every exit's stub is listed");
        self.branch_to(Label::Stub(stub as u16));
    }
    /// Leaves to the dispatcher.
    fn hand_back(&mut self, id: ExitId) { self.leave(id, Way::Back) }
    fn open_exit(&mut self, way: Way, label: Label) {
        if way == Way::Jump { self.s.code.block() } else { self.s.code.block_value(I32) }
        self.s.labels.push(label);
    }
    /// Continues in the function at table index `t`.
    fn jump_to(&mut self, t: u32) {
        if self.config.tail_calls {
            self.s.code.get(CPU);
            self.s.code.get(t);
            return self.s.code.return_call_indirect(0);
        }
        let depth = self.s.temp(I32);
        let c = &mut self.s.code;
        c.get(CPU);
        c.mem(op::I32_LOAD, 2, DEPTH);
        c.tee(depth);
        self.open_if();
        let c = &mut self.s.code;
        c.get(CPU);
        c.get(depth);
        c.i32(1);
        c.op(op::I32_SUB);
        c.mem(op::I32_STORE, 2, DEPTH);
        c.get(CPU);
        c.get(t);
        c.call_indirect(0);
        c.op(op::RETURN);
        self.close();
        self.s.release(depth);
    }

    /// The common end of all exits of one kind, entered with the exit word on the stack.
    fn tail(&mut self, way: Way) {
        let pc = self.s.vars[Var::PC.0 as usize];
        let (word, t) = (self.s.temp(I32), self.s.temp(I32));
        if way != Way::Jump { self.s.set(word) }
        for v in vars(self.s.stores[way as usize]) {
            let Some(home) = v.home() else { continue };
            self.s.code.get(CPU);
            self.s.code.get(self.s.vars[v.0 as usize]);
            self.s.code.mem(op::I32_STORE, 2, home as u32);
        }
        let c = &mut self.s.code;
        c.get(CPU);
        if way != Way::Cell { c.get(pc) }
        if way != Way::Jump {
            c.get(word);
            c.i32(EXIT_PC);
            c.op(op::I32_AND);
            c.i32(self.r.key.va & !EXIT_PC);
            c.op(op::I32_OR);
        }
        if way == Way::Back {
            c.get(word);
            c.i32(EXIT_FAR);
            c.op(op::I32_AND);
            c.op(op::SELECT);
        }
        c.mem(op::I32_STORE, 2, NEXT_PC);
        c.get(CPU);
        c.get(self.s.budget);
        c.mem(op::I32_STORE, 2, BUDGET);
        match way {
            Way::Back => {
                c.get(word);
                c.i32(EXIT_CODE_SHIFT);
                c.op(op::I32_SHR_U);
            }
            Way::Cell => {
                c.get(word);
                c.i32(EXIT_CELL_SHIFT - 2);
                c.op(op::I32_SHR_U);
                c.i32((LINKS as u32 - 1) << 2);
                c.op(op::I32_AND);
                c.i32(self.cells);
                c.op(op::I32_ADD);
                c.atomic(op::ATOMIC_I32_LOAD, 2, 0);
                c.tee(t);
                self.open_if();
                self.jump_to(t);
                self.close();
                self.s.code.i32(BlockExit::Next as u32);
            }
            Way::Jump => {
                self.jump(self.jump_flags.unwrap_or(0), pc, t);
                self.s.code.i32(BlockExit::Next as u32);
            }
        }
        self.s.code.op(op::RETURN);
        self.s.release(word);
        self.s.release(t);
    }
    /// Continues in the block that `JitCpu::jumps` holds for address `pc`, if any. All state is
    /// stored. Clobbers `t`.
    fn jump(&mut self, flags: u32, pc: u32, t: u32) {
        let c = &mut self.s.code;
        if self.r.load & Var::CPSR.bit() != 0 {
            c.get(self.s.vars[Var::CPSR.0 as usize]);
        } else {
            c.get(CPU);
            c.mem(op::I32_LOAD, 2, CPSR);
        }
        c.i32(CPSR_T.trailing_zeros());
        c.op(op::I32_SHR_U);
        c.i32(1);
        c.op(op::I32_AND);
        c.get(pc);
        c.op(op::I32_OR);
        c.tee(pc);
        c.get(pc);
        c.i32(12);
        c.op(op::I32_SHR_U);
        c.op(op::I32_XOR);
        c.i32(3);
        c.op(op::I32_SHL);
        c.i32((JUMPS as u32 - 1) << 4);
        c.op(op::I32_AND);
        c.get(CPU);
        c.op(op::I32_ADD);
        c.tee(t);
        // Address and flags as one i64, then the address space.
        c.mem(op::I64_LOAD, 3, JUMP);
        c.get(pc);
        c.op(op::I64_EXTEND_I32_U);
        c.i64(u64::from(flags) << 32);
        c.op(op::I64_OR);
        c.op(op::I64_EQ);
        c.get(t);
        c.mem(op::I32_LOAD, 2, JUMP + offset_of!(Jump, space) as u32);
        c.get(CPU);
        c.get(pc);
        c.i32(29);
        c.op(op::I32_SHR_U);
        c.i32(4);
        c.op(op::I32_AND);
        c.op(op::I32_ADD);
        c.mem(op::I32_LOAD, 2, mmu::SPACES);
        c.op(op::I32_EQ);
        c.op(op::I32_AND);
        self.open_if();
        self.s.code.get(t);
        self.s.code.mem(op::I32_LOAD, 2, JUMP + offset_of!(Jump, index) as u32);
        self.s.set(t);
        self.jump_to(t);
        self.close();
    }

    // ---- Values ----

    /// Emits the effects of a span; `result` is used once after it.
    fn span(&mut self, span: Span, result: Option<Val>) {
        let r = self.r;
        self.s.pending.clear();
        self.s.uses[span.range()].fill(0);
        self.s.locs[span.range()].fill(Loc::Deferred);
        if let Some(v) = result { self.s.uses[v.0 as usize] = 1 }
        for i in span.range().rev() {
            if self.s.uses[i] != 0 || r.insts[i].has_effect() { r.insts[i].uses(|v| self.s.uses[v.0 as usize] += 1) }
        }
        for i in span.range() { self.lower(i) }
    }

    fn uses(&self, v: Val) -> u16 { self.s.uses[v.0 as usize] }
    fn ty(&self, i: usize) -> Ty { self.r.ty(Val(i as u16)).map_or(I32, wasm_ty) }

    /// Pushes a value, consuming one use.
    fn push(&mut self, v: Val) {
        let i = v.0 as usize;
        self.s.uses[i] -= 1;
        let last = self.s.uses[i] == 0;
        match self.s.locs[i] {
            Loc::Local(l) => {
                self.s.get(l, last);
                if last { self.s.release(l) }
            }
            Loc::Var(v) => self.s.get(self.s.vars[v.0 as usize], false),
            Loc::Deferred => {
                self.compute(i);
                if !last && !is_const(&self.r.insts[i]) { self.keep(i); let l = self.local(i); self.s.get(l, false) }
            }
        }
    }
    /// Moves the value on the stack to a new temporary, the location of operation `i`.
    fn keep(&mut self, i: usize) {
        let ty = self.ty(i);
        let l = self.s.temp(ty);
        self.s.set(l);
        self.s.locs[i] = Loc::Local(l);
    }
    fn local(&self, i: usize) -> u32 {
        match self.s.locs[i] { Loc::Local(l) => l, Loc::Var(v) => self.s.vars[v.0 as usize], Loc::Deferred => unreachable!() }
    }
    /// Makes a value available in a local until the matching `unpin`, which consumes one use.
    fn pin(&mut self, v: Val) -> u32 {
        let i = v.0 as usize;
        if self.s.locs[i] == Loc::Deferred { self.compute(i); self.keep(i) }
        self.local(i)
    }
    fn unpin(&mut self, v: Val) {
        let i = v.0 as usize;
        self.s.uses[i] -= 1;
        if self.s.uses[i] == 0 && let Loc::Local(l) = self.s.locs[i] { self.s.release(l) }
    }
    /// Takes the result of operation `i` from the stack.
    fn define(&mut self, i: usize) { if self.s.uses[i] == 0 { self.s.code.op(op::DROP) } else { self.keep(i) } }

    /// Saves every pending value that `change` would alter. Leaves the stack as it is.
    fn flush(&mut self, change: Change) {
        let mut kept = 0;
        for k in 0..self.s.pending.len() {
            let i = self.s.pending[k] as usize;
            if self.s.uses[i] == 0 || matches!(self.s.locs[i], Loc::Local(_)) { continue }
            let affected = match (change, self.s.locs[i], &self.r.insts[i]) {
                (Change::Var(v), Loc::Var(held), _) => v == held,
                (Change::State { off, len }, Loc::Deferred, &Op::LoadState { off: from, ty }) =>
                    off < u32::from(from) + ty_bytes(ty) && u32::from(from) < off + len,
                (Change::Memory, Loc::Deferred, Op::HostLoad { .. }) => true,
                _ => false,
            };
            if affected {
                match self.s.locs[i] { Loc::Var(v) => self.s.get(self.s.vars[v.0 as usize], false), _ => self.compute(i) }
                self.keep(i);
            } else {
                self.s.pending[kept] = i as u16;
                kept += 1;
            }
        }
        self.s.pending.truncate(kept);
    }

    /// Emits operation `i` if it has effects; others wait for their first use.
    fn lower(&mut self, i: usize) {
        let used = self.s.uses[i] != 0;
        match self.r.insts[i] {
            Op::Get(v) if used => {
                self.s.locs[i] = Loc::Var(v);
                self.s.pending.push(i as u16);
            }
            Op::LoadState { .. } | Op::HostLoad { atomic: false, .. } if used => self.s.pending.push(i as u16),
            Op::HostLoad { atomic: true, .. } if used => {
                self.flush(Change::Memory);
                self.compute(i);
                self.keep(i);
            }
            Op::Set(var, v) => {
                let from = v.0 as usize;
                let first = self.s.locs[from] == Loc::Deferred && self.uses(v) > 1 && !is_const(&self.r.insts[from]);
                if first { self.s.uses[from] -= 1; self.compute(from) } else { self.push(v) }
                self.flush(Change::Var(var));
                let local = self.s.vars[var.0 as usize];
                self.s.set(local);
                if first {
                    self.s.locs[from] = Loc::Var(var);
                    self.s.pending.push(v.0);
                }
            }
            Op::StoreState { off, val } => {
                let ty = self.r.ty(val).unwrap_or(ir::Ty::I32);
                self.s.code.get(CPU);
                self.push(val);
                self.flush(Change::State { off: off.into(), len: ty_bytes(ty) });
                self.store_op(full(ty), off.into());
            }
            Op::Load { addr, mem, user, exit } => {
                self.flush(Change::Memory);
                let a = self.pin(addr);
                let entry = self.probe(a, mem.bytes(), 1, user, mmu::TAG_READ);
                self.s.code.if_value(I32);
                self.s.labels.push(Label::If);
                self.dram_offset(a, entry);
                self.load_op(mem, self.config.ram_base);
                self.s.code.else_();
                let signed = matches!(mem, Mem::S8 | Mem::S16) as u32 * INFO_SIGNED;
                self.call_helper(LOAD, a, mem.bytes() | signed | user as u32 * INFO_USER, None);
                self.s.code.op(op::I32_EQZ);
                self.leave_if(exit);
                self.s.code.get(CPU);
                self.s.code.mem(op::I32_LOAD, 2, VALUE);
                self.close();
                self.s.release(entry);
                self.unpin(addr);
                self.define(i);
            }
            Op::Store { addr, val, mem, user, exit } => {
                self.flush(Change::Memory);
                let v = self.pin(val);
                let a = self.pin(addr);
                let entry = self.probe(a, mem.bytes(), 1, user, mmu::TAG_WRITE);
                self.open_if();
                self.dram_offset(a, entry);
                self.s.code.get(v);
                self.store_op(mem, self.config.ram_base);
                self.s.code.else_();
                self.call_helper(STORE, a, mem.bytes() | user as u32 * INFO_USER, Some(v));
                self.s.code.op(op::I32_EQZ);
                self.leave_if(exit);
                self.close();
                self.s.release(entry);
                self.unpin(addr);
                self.unpin(val);
            }
            Op::HostAddr { addr, len, align, write, exit } => {
                self.flush(Change::Memory);
                let a = self.pin(addr);
                let tag = if write { mmu::TAG_WRITE } else { mmu::TAG_READ };
                let entry = self.probe(a, len.into(), align.into(), false, tag);
                self.s.code.if_value(I32);
                self.s.labels.push(Label::If);
                self.dram_offset(a, entry);
                self.s.code.else_();
                let info = u32::from(len) | u32::from(align) << 8 | write as u32 * INFO_WRITE;
                self.call_helper(HOST_ADDR, a, info, None);
                self.s.code.tee(entry);
                self.s.code.i32(0);
                self.s.code.op(op::I32_LT_S);
                self.leave_if(exit);
                self.s.code.get(entry);
                self.close();
                self.s.release(entry);
                self.unpin(addr);
                self.define(i);
            }
            Op::HostStore { ptr, off, val, mem } => {
                self.push(ptr);
                self.push(val);
                self.flush(Change::Memory);
                self.store_op(mem, self.config.ram_base + u32::from(off));
            }
            Op::HostCas { ptr, cond, old, new, mem } => self.compare_and_swap(i, [ptr, cond, old, new], mem),
            Op::Guard { cond, exit } => {
                self.push(cond);
                self.s.code.op(op::I32_EQZ);
                self.leave_if(exit);
            }
            Op::Fence => {
                self.flush(Change::Memory);
                self.s.code.fence();
            }
            _ => {}
        }
    }

    /// Consumes a condition from the stack.
    fn leave_if(&mut self, exit: ExitId) {
        self.open_if();
        self.hand_back(exit);
        self.close();
    }

    /// Pushes the operation's result.
    fn compute(&mut self, i: usize) {
        match self.r.insts[i] {
            Op::I32(v) => self.s.code.i32(v),
            Op::I64(v) => self.s.code.i64(v),
            Op::F32(v) => self.s.code.f32(v),
            Op::F64(v) => self.s.code.f64(v),
            Op::V128(p) => self.s.code.v128(&self.r.pool[p.0 as usize]),
            Op::Un(o, a) => { self.push(a); self.wasm_op(o.wasm()) }
            Op::Bin(o, a, b) => { self.push(a); self.push(b); self.wasm_op(o.wasm()) }
            Op::Select { c, t, f } => { self.push(t); self.push(f); self.push(c); self.s.code.op(op::SELECT) }
            Op::BitSelect { t, f, mask } => { self.push(t); self.push(f); self.push(mask); self.s.code.simd(op::V128_BITSELECT) }
            Op::Extract { lane, idx, a } => { self.push(a); self.lane(lane.extract(), lane, idx) }
            Op::Replace { lane, idx, a, v } => { self.push(a); self.push(v); self.lane(lane.replace(), lane, idx) }
            Op::Shuffle { mask, a, b } => { self.push(a); self.push(b); self.s.code.shuffle(&self.r.pool[mask.0 as usize]) }
            Op::LoadState { off, ty } => { self.s.code.get(CPU); self.load_op(full(ty), off.into()) }
            Op::HostLoad { ptr, off, mem, atomic } => {
                self.push(ptr);
                let offset = self.config.ram_base + u32::from(off);
                if atomic { self.atomic_load(mem, offset) } else { self.load_op(mem, offset) }
            }
            ref o => unreachable!("{o:?} is lowered in order"),
        }
    }
    fn wasm_op(&mut self, (prefix, code): (Option<u8>, u32)) {
        match prefix {
            None => self.s.code.op(code as u8),
            Some(p) => { self.s.code.byte(p); self.s.code.u32(code) }
        }
    }
    fn lane(&mut self, op: u32, lane: Lane, idx: u8) { self.s.code.lane(op, idx % lane.count()) }

    // ---- Memory ----

    /// Pushes whether the fast path applies to `len` bytes at local `a`. Returns a temporary with
    /// the address of the TLB entry.
    fn probe(&mut self, a: u32, len: u32, align: u32, user: bool, tag: u32) -> u32 {
        const PAGE: u32 = 0xffff_f000;
        let view = self.s.views[(user || self.r.key.flags & KEY_PRIVILEGED == 0) as usize];
        let entry = self.s.temp(I32);
        self.s.get(a, false);
        let c = &mut self.s.code;
        c.i32(mmu::INDEX_SHIFT);
        c.op(op::I32_SHR_U);
        c.i32(mmu::INDEX_MASK);
        c.op(op::I32_AND);
        c.get(view);
        c.op(op::I32_ADD);
        c.tee(entry);
        c.mem(op::I32_LOAD, 2, tag);
        c.get(a);
        if len <= align {
            c.i32(PAGE | (align - 1));
            c.op(op::I32_AND);
        } else {
            c.i32(len - 1);
            c.op(op::I32_ADD);
            c.i32(PAGE);
            c.op(op::I32_AND);
            if align > 1 {
                c.get(a);
                c.i32(align - 1);
                c.op(op::I32_AND);
                c.op(op::I32_OR);
            }
        }
        c.op(op::I32_EQ);
        entry
    }
    /// Pushes the DRAM offset for address `a` after a hit.
    fn dram_offset(&mut self, a: u32, entry: u32) {
        let c = &mut self.s.code;
        c.get(a);
        c.get(entry);
        c.mem(op::I32_LOAD, 2, mmu::ADDEND);
        c.op(op::I32_ADD);
    }
    fn call_helper(&mut self, helper: u32, a: u32, info: u32, value: Option<u32>) {
        let c = &mut self.s.code;
        c.get(CPU);
        c.get(a);
        c.i32(info);
        if let Some(v) = value { c.get(v) }
        c.call(helper);
    }
    fn load_op(&mut self, mem: Mem, offset: u32) {
        let c = &mut self.s.code;
        match mem {
            Mem::U8 => c.mem(op::I32_LOAD8_U, 0, offset),
            Mem::S8 => c.mem(op::I32_LOAD8_S, 0, offset),
            Mem::U16 => c.mem(op::I32_LOAD16_U, 1, offset),
            Mem::S16 => c.mem(op::I32_LOAD16_S, 1, offset),
            Mem::I32 => c.mem(op::I32_LOAD, 2, offset),
            Mem::I64 => c.mem(op::I64_LOAD, 3, offset),
            Mem::F32 => c.mem(op::F32_LOAD, 2, offset),
            Mem::F64 => c.mem(op::F64_LOAD, 3, offset),
            Mem::V128 => c.simd_mem(op::V128_LOAD, 4, offset),
        }
    }
    fn store_op(&mut self, mem: Mem, offset: u32) {
        let c = &mut self.s.code;
        match mem {
            Mem::U8 | Mem::S8 => c.mem(op::I32_STORE8, 0, offset),
            Mem::U16 | Mem::S16 => c.mem(op::I32_STORE16, 1, offset),
            Mem::I32 => c.mem(op::I32_STORE, 2, offset),
            Mem::I64 => c.mem(op::I64_STORE, 3, offset),
            Mem::F32 => c.mem(op::F32_STORE, 2, offset),
            Mem::F64 => c.mem(op::F64_STORE, 3, offset),
            Mem::V128 => c.simd_mem(op::V128_STORE, 4, offset),
        }
    }
    fn atomic_load(&mut self, mem: Mem, offset: u32) {
        let c = &mut self.s.code;
        let (code, align, convert) = match mem {
            Mem::U8 => (op::ATOMIC_I32_LOAD8_U, 0, None),
            Mem::S8 => (op::ATOMIC_I32_LOAD8_U, 0, Some(op::I32_EXTEND8_S)),
            Mem::U16 => (op::ATOMIC_I32_LOAD16_U, 1, None),
            Mem::S16 => (op::ATOMIC_I32_LOAD16_U, 1, Some(op::I32_EXTEND16_S)),
            Mem::I32 => (op::ATOMIC_I32_LOAD, 2, None),
            Mem::F32 => (op::ATOMIC_I32_LOAD, 2, Some(op::F32_REINTERPRET_I32)),
            Mem::I64 => (op::ATOMIC_I64_LOAD, 3, None),
            Mem::F64 => (op::ATOMIC_I64_LOAD, 3, Some(op::F64_REINTERPRET_I64)),
            Mem::V128 => unreachable!("atomic vector load"),
        };
        c.atomic(code, align, offset);
        if let Some(o) = convert { c.op(o) }
    }
    fn compare_and_swap(&mut self, i: usize, [ptr, cond, old, new]: [Val; 4], mem: Mem) {
        self.flush(Change::Memory);
        // Values first computed inside the `if` would be undefined after it.
        let (p, o, n) = (self.pin(ptr), self.pin(old), self.pin(new));
        self.push(cond);
        let (code, align, mask) = match mem {
            Mem::U8 | Mem::S8 => (op::ATOMIC_I32_CMPXCHG8_U, 0, 0xff),
            Mem::U16 | Mem::S16 => (op::ATOMIC_I32_CMPXCHG16_U, 1, 0xffff),
            Mem::I32 => (op::ATOMIC_I32_CMPXCHG, 2, 0),
            _ => (op::ATOMIC_I64_CMPXCHG, 3, 0),
        };
        let c = &mut self.s.code;
        let expected = |c: &mut Encoder| {
            c.get(o);
            if mask != 0 { c.i32(mask); c.op(op::I32_AND) }
        };
        c.if_value(I32);
        c.get(p);
        expected(c);
        c.get(n);
        c.atomic(code, align, self.config.ram_base);
        expected(c);
        c.op(if align == 3 { op::I64_EQ } else { op::I32_EQ });
        c.else_();
        c.i32(0);
        c.end();
        self.unpin(ptr);
        self.unpin(old);
        self.unpin(new);
        self.define(i);
    }
}

fn vars(mask: u32) -> impl Iterator<Item = Var> { (0..Var::COUNT as u8).map(Var).filter(move |v| mask & v.bit() != 0) }

#[cfg(test)]
mod tests {
    use super::*;
    use super::ir::{Bin, Block, Exit, Un};
    use crate::bus::DRAM_BASE;
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};

    const RAM_AT: u32 = 0x10_0000;
    const RAM_LEN: u32 = 0x4000;
    const CPU_AT: u32 = 0x20_0000;
    const CELLS: u32 = 0x1000;
    /// Table index of the first block of the module.
    const BASE: u32 = 5;
    const VA: u32 = DRAM_BASE;
    /// Loads from here succeed in the helper with this value; every other miss fails.
    const MMIO: u32 = 0x3000_0000;
    const MMIO_VALUE: u32 = 0x8765_43a1;

    /// stdin: length of the module, module, then `address, length, bytes` until the end. stdout:
    /// result of the first block, then the final contents of every segment.
    const HARNESS: &str = r#"
const input = require("fs").readFileSync(0);
const memory = new WebAssembly.Memory({ initial: 64, maximum: 65536, shared: true });
const bytes = new Uint8Array(memory.buffer), words = new Int32Array(memory.buffer);
const table = new WebAssembly.Table({ element: "anyfunc", initial: 100 });
let at = 4 + input.readUInt32LE(0);
const module = new WebAssembly.Module(input.subarray(4, at));
const segments = [];
while (at < input.length) {
  const [to, length] = [input.readUInt32LE(at), input.readUInt32LE(at + 4)];
  bytes.set(input.subarray(at + 8, at + 8 + length), to);
  segments.push([to, length]);
  at += 8 + length;
}
const [value, base, mmio] = process.argv.slice(1).map(Number);
const env = {
  memory, table, base,
  jit_load(cpu, va, info) {
    if (va >>> 0 !== mmio) return 0;
    const v = words[value >> 2];
    words[(cpu + VALUE) >> 2] = info & 16 ? v << 24 >> 24 : v;
    return 1;
  },
  jit_store(cpu, va, info, v) { if (va >>> 0 !== mmio) return 0; words[value >> 2] = v; return 1; },
  jit_host_addr: () => -1,
};
const { run } = new WebAssembly.Instance(module, { env }).exports;
if (table.get(base) !== run) throw new Error("not installed");
const out = [Buffer.from(new Int32Array([run(CPU)]).buffer)];
for (const [to, length] of segments) out.push(Buffer.from(bytes.slice(to, to + length)));
process.stdout.write(Buffer.concat(out));
"#;

    struct Machine { cpu: Box<JitCpu>, ram: Ram, cells: [u32; 2 * LINKS], mmio: u32, tail_calls: bool }
    impl Machine {
        /// Supervisor mode, MMU off, first two DRAM pages in the TLB.
        fn new() -> Self {
            let mut cpu = JitCpu::new(0);
            cpu.prepare(1000);
            let ram = Ram::new(RAM_LEN);
            for page in [VA, VA + 0x1000] {
                for access in [Access::Read, Access::Write] {
                    cpu.ctx.tlb.lookup(&ram, &cpu.ctx.state, page, access, true, |_| false).unwrap();
                }
            }
            Self { cpu, ram, cells: [0; 2 * LINKS], mmio: MMIO_VALUE, tail_calls: true }
        }
        fn r(&mut self) -> &mut [u32; 16] { &mut self.cpu.ctx.state.r }
        /// Runs the first region in node. `None` without node.
        fn run(&mut self, regions: &[&Region]) -> Option<BlockExit> {
            let config = Config { ram_base: RAM_AT, tail_calls: self.tail_calls };
            let mut emitter = Emitter::new(config);
            let sources: Vec<_> = regions.iter().zip(0..)
                .map(|(region, i)| Source { region, links: CELLS + i * 4 * LINKS as u32 }).collect();
            let module = emitter.emit(&sources);
            let mut input = (module.len() as u32).to_le_bytes().to_vec();
            input.extend_from_slice(module);

            let mut ram = vec![0; RAM_LEN as usize];
            assert!(self.ram.read(DRAM_BASE, &mut ram));
            let size = size_of::<JitCpu>();
            // SAFETY: plain integers without padding that matters; read and written as bytes.
            let cpu = unsafe { std::slice::from_raw_parts_mut((&raw mut *self.cpu).cast::<u8>(), size) };
            let cells: Vec<u8> = self.cells.iter().flat_map(|c| c.to_le_bytes()).collect();
            let mmio = CELLS + cells.len() as u32;
            for (at, bytes) in [(CPU_AT, &*cpu), (RAM_AT, &ram), (CELLS, &cells), (mmio, &self.mmio.to_le_bytes())] {
                input.extend_from_slice(&at.to_le_bytes());
                input.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                input.extend_from_slice(bytes);
            }
            let script = HARNESS.replace("CPU", &CPU_AT.to_string()).replace("VALUE", &VALUE.to_string());
            let mut node = match Command::new("node").args(["-e", &script])
                .args([mmio, BASE, MMIO].map(|n| n.to_string()))
                .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn() {
                Ok(node) => node,
                Err(e) => { eprintln!("skipped, node does not start: {e}"); return None }
            };
            node.stdin.take().unwrap().write_all(&input).unwrap();
            let mut out = Vec::new();
            node.stdout.take().unwrap().read_to_end(&mut out).unwrap();
            assert!(node.wait().unwrap().success(), "node failed");
            let (code, out) = out.split_at(4);
            let (after, out) = out.split_at(size);
            cpu.copy_from_slice(after);
            let (after, out) = out.split_at(RAM_LEN as usize);
            assert!(self.ram.write(DRAM_BASE, after));
            self.mmio = u32::from_le_bytes(out[out.len() - 4..].try_into().unwrap());
            Some(if code[0] == 0 { BlockExit::Next } else { BlockExit::Interpret })
        }
    }

    const KEY: BlockKey = BlockKey { pa: VA, va: VA, flags: KEY_PRIVILEGED };
    const NEXT: ExitId = ExitId(0);
    const FAULT: ExitId = ExitId(1);
    fn exit(code: BlockExit, pc: impl Into<Option<u32>>) -> Exit { Exit { code, pc: pc.into(), flags: KEY.flags, stub: None, stay: false } }

    /// Region under construction, with `NEXT` at VA + 0x100 and `FAULT` at VA + 4.
    struct Asm { r: Region, start: u16 }
    impl Asm {
        fn new(regs: u32) -> Self {
            let exits = vec![exit(BlockExit::Next, VA + 0x100), exit(BlockExit::Interpret, VA + 4)];
            Self {
                r: Region {
                    key: KEY, insts: vec![], blocks: vec![], exits, loops: vec![], pool: vec![],
                    load: regs, store: regs, span: (VA, VA + 4), insns: 0,
                },
                start: 0,
            }
        }
        fn op(&mut self, op: Op) -> Val { self.r.insts.push(op); Val(self.r.insts.len() as u16 - 1) }
        fn i(&mut self, v: u32) -> Val { self.op(Op::I32(v)) }
        fn get(&mut self, n: u8) -> Val { self.op(Op::Get(Var(n))) }
        fn set(&mut self, n: u8, v: Val) { self.op(Op::Set(Var(n), v)); }
        fn bin(&mut self, o: Bin, a: Val, b: Val) -> Val { self.op(Op::Bin(o, a, b)) }
        fn add(&mut self, a: Val, n: u32) -> Val { let n = self.i(n); self.bin(Bin::I32Add, a, n) }
        fn load(&mut self, addr: Val, mem: Mem) -> Val { self.op(Op::Load { addr, mem, user: false, exit: FAULT }) }
        fn store(&mut self, addr: Val, val: Val, mem: Mem) { self.op(Op::Store { addr, val, mem, user: false, exit: FAULT }); }
        fn span(&mut self) -> Span {
            let span = Span { start: self.start, end: self.r.insts.len() as u16 };
            self.start = span.end;
            span
        }
        fn end(&mut self, insns: u16, term: Term) {
            let ops = self.span();
            self.r.insns += u32::from(insns);
            self.r.blocks.push(Block { ops, term, insns });
        }
        fn jump(&mut self, insns: u16, to: Target) { self.end(insns, Term::Jump(to)) }
    }
    fn to(b: u16) -> Target { Target::Block(BlockId(b)) }
    fn looped(first: u16, last: u16) -> Loop { Loop { first: BlockId(first), last: BlockId(last) } }

    /// `do { *r1++ = *r0++ } while (--r2)` for words.
    fn copy_loop() -> Region {
        let mut a = Asm::new(0b1111);
        a.r.exits.push(exit(BlockExit::Next, VA));
        let (from, dest) = (a.get(0), a.get(1));
        let v = a.load(from, Mem::I32);
        a.store(dest, v, Mem::I32);
        let from = a.add(from, 4);
        a.set(0, from);
        let dest = a.add(dest, 4);
        a.set(1, dest);
        a.set(3, v);
        let n = a.get(2);
        let n = a.add(n, u32::MAX);
        a.set(2, n);
        a.end(5, Term::Branch { cond: n, then: Target::Loop(BlockId(0), ExitId(2)), other: Target::Exit(NEXT) });
        a.r.loops.push(looped(0, 0));
        a.r
    }

    #[test]
    fn copy_loop_moves_memory_and_counts_instructions() {
        let mut m = Machine::new();
        let data: Vec<u8> = (0..400u32).map(|i| (i * 7) as u8).collect();
        assert!(m.ram.write(VA + 0x10, &data));
        m.r()[..3].copy_from_slice(&[VA + 0x10, VA + 0x1003, 100]);
        let Some(exit) = m.run(&[&copy_loop()]) else { return };
        let mut copy = vec![0; 400];
        assert!(m.ram.read(VA + 0x1003, &mut copy));
        assert_eq!((exit, m.cpu.ctx.state.next_pc, m.cpu.budget), (BlockExit::Next, VA + 0x100, 500));
        assert_eq!(copy, data);
        assert_eq!(m.r()[..4], [VA + 0x1a0, VA + 0x1193, 0, u32::from_le_bytes(data[396..].try_into().unwrap())]);
    }

    #[test]
    fn loops_stop_on_budget_and_attention() {
        for (budget, attention, left, pc) in [(12, 0, 97, VA), (1000, 1, 100, 0)] {
            let mut m = Machine::new();
            m.cpu.prepare(budget);
            *m.cpu.attention.get_mut() = attention;
            m.r()[..3].copy_from_slice(&[VA, VA + 0x1000, 100]);
            let Some(exit) = m.run(&[&copy_loop()]) else { return };
            assert_eq!((exit, m.r()[2], m.cpu.ctx.state.next_pc), (BlockExit::Next, left, pc));
        }
    }

    #[test]
    fn a_fault_leaves_the_state_of_the_faulting_iteration() {
        let mut m = Machine::new();
        // The third word crosses into a page that is not in the TLB.
        m.r()[..3].copy_from_slice(&[VA, VA + 0x1ff7, 100]);
        let Some(exit) = m.run(&[&copy_loop()]) else { return };
        assert_eq!(exit, BlockExit::Interpret);
        assert_eq!(m.cpu.ctx.state.next_pc, VA + 4);
        assert_eq!(m.r()[..3], [VA + 8, VA + 0x1fff, 98]);
    }

    #[test]
    fn slow_path_accesses_use_the_helpers() {
        let mut a = Asm::new(0b111);
        let p = a.get(0);
        let v = a.load(p, Mem::S8);
        a.set(1, v);
        let n = a.i(77);
        a.store(p, n, Mem::I32);
        a.jump(2, Target::Exit(NEXT));
        let mut m = Machine::new();
        m.r()[0] = MMIO;
        let Some(exit) = m.run(&[&a.r]) else { return };
        assert_eq!((exit, m.r()[1], m.mmio), (BlockExit::Next, MMIO_VALUE as i8 as u32, 77));
    }

    #[test]
    fn deferred_reads_keep_their_place() {
        let slot = offset_of!(CpuState, d) as u16;
        let mut a = Asm::new(0b1_1111);
        // Swap through values read before both writes.
        let (x, y) = (a.get(0), a.get(1));
        a.set(0, y);
        a.set(1, x);
        // A state word read before a wider overlapping store.
        let old = a.op(Op::LoadState { off: slot + 4, ty: ir::Ty::I32 });
        let wide = a.op(Op::I64(0x1111_1111_2222_2222));
        a.op(Op::StoreState { off: slot, val: wide });
        a.set(2, old);
        // Memory read before it is overwritten, used after.
        let p = a.get(3);
        let ptr = a.op(Op::HostAddr { addr: p, len: 8, align: 4, write: true, exit: FAULT });
        let before = a.op(Op::HostLoad { ptr, off: 4, mem: Mem::I32, atomic: false });
        let sum = a.bin(Bin::I32Add, x, y);
        a.op(Op::HostStore { ptr, off: 4, val: sum, mem: Mem::I32 });
        a.set(3, before);
        // A value set to a variable that changes before its second use.
        let twice = a.bin(Bin::I32Shl, sum, sum);
        a.set(4, twice);
        let zero = a.i(0);
        a.set(4, zero);
        let after = a.bin(Bin::I32Or, twice, sum);
        a.set(4, after);
        a.jump(1, Target::Exit(NEXT));

        let mut m = Machine::new();
        m.r()[..4].copy_from_slice(&[3, 4, 0, VA + 0x20]);
        m.cpu.ctx.state.d[0] = 0xaaaa_aaaa_bbbb_bbbb;
        assert!(m.ram.write_u32(VA + 0x24, 99));
        let Some(exit) = m.run(&[&a.r]) else { return };
        assert_eq!(exit, BlockExit::Next);
        assert_eq!(m.r()[..5], [4, 3, 0xaaaa_aaaa, 99, 7 << 7 | 7]);
        assert_eq!(m.cpu.ctx.state.d[0], 0x1111_1111_2222_2222);
        assert_eq!(m.ram.read_u32(VA + 0x24), Some(7));
    }

    /// Nested loops with a diamond inside, a loop exit from the middle and shared exit stubs.
    #[test]
    fn nested_control_flow_matches_a_model() {
        let stub_vars = Var::CPSR.bit();
        let mut a = Asm::new(0b1_1111 | stub_vars);
        a.r.exits.extend([exit(BlockExit::Next, VA), exit(BlockExit::Next, VA + 0x200)]);
        // b0: r2 = 0
        let zero = a.i(0);
        a.set(2, zero);
        a.jump(1, to(1));
        // b1 (outer head): r1 = r0
        let x = a.get(0);
        a.set(1, x);
        a.jump(1, to(2));
        // b2 (inner head): if r1 & 1 goto b4
        let y = a.get(1);
        let one = a.i(1);
        let odd = a.bin(Bin::I32And, y, one);
        a.end(1, Term::Branch { cond: odd, then: to(4), other: to(3) });
        // b3: r2 += r1; goto b5
        let (s, y) = (a.get(2), a.get(1));
        let s = a.bin(Bin::I32Add, s, y);
        a.set(2, s);
        a.jump(1, to(5));
        // b4: r2 = r2 * 3 + 1; if r2 > r3 leave both loops
        let s = a.get(2);
        let three = a.i(3);
        let s = a.bin(Bin::I32Mul, s, three);
        let s = a.add(s, 1);
        a.set(2, s);
        let limit = a.get(3);
        let big = a.bin(Bin::I32GtU, s, limit);
        a.end(1, Term::Branch { cond: big, then: to(7), other: to(5) });
        // b5: if --r1 continue the inner loop
        let y = a.get(1);
        let y = a.add(y, u32::MAX);
        a.set(1, y);
        a.end(1, Term::Branch { cond: y, then: Target::Loop(BlockId(2), ExitId(2)), other: to(6) });
        // b6: if --r0 continue the outer loop
        let x = a.get(0);
        let x = a.add(x, u32::MAX);
        a.set(0, x);
        a.end(1, Term::Branch { cond: x, then: Target::Loop(BlockId(1), ExitId(2)), other: Target::Exit(ExitId(3)) });
        // b7
        let m = a.i(1);
        a.set(4, m);
        a.jump(1, Target::Exit(NEXT));
        // stub: cpsr ^= r2 << 28
        let (c, s) = (a.op(Op::Get(Var::CPSR)), a.get(2));
        let n = a.i(28);
        let s = a.bin(Bin::I32Shl, s, n);
        let c = a.bin(Bin::I32Xor, c, s);
        a.op(Op::Set(Var::CPSR, c));
        let stub = Some(a.span());
        for e in &mut a.r.exits { e.stub = stub }
        a.r.loops = vec![looped(1, 6), looped(2, 5)];

        for (n, limit, budget) in [(5, u32::MAX, 1000), (6, 50, 1000), (9, u32::MAX, 40)] {
            // r[0..5], next_pc, budget
            let model = || {
                let (mut r, mut left) = ([n, 0, 0, limit, 0], budget - 1);
                loop {
                    r[1] = r[0];
                    left -= 1;
                    loop {
                        left -= 2;
                        if r[1] & 1 == 0 { r[2] += r[1] } else {
                            r[2] = r[2] * 3 + 1;
                            if r[2] > limit { r[4] = 1; return (r, VA + 0x100, left - 1) }
                        }
                        r[1] -= 1;
                        left -= 1;
                        if r[1] == 0 { break }
                        if left <= 0 { return (r, VA, left) }
                    }
                    r[0] -= 1;
                    left -= 1;
                    if r[0] == 0 { return (r, VA + 0x200, left) }
                    if left <= 0 { return (r, VA, left) }
                }
            };
            let (r, pc, left) = model();
            let mut m = Machine::new();
            m.cpu.prepare(budget);
            m.r()[..5].copy_from_slice(&[n, 0, 0, limit, 0]);
            let cpsr = m.cpu.ctx.state.cpsr;
            let Some(exit) = m.run(&[&a.r]) else { return };
            assert_eq!((exit, m.cpu.ctx.state.next_pc, m.cpu.budget), (BlockExit::Next, pc, left));
            assert_eq!(m.r()[..5], r);
            assert_eq!(m.cpu.ctx.state.cpsr, cpsr ^ r[2] << 28);
        }
    }

    #[test]
    fn a_branch_with_equal_targets_is_a_jump() {
        let mut a = Asm::new(0b1);
        let c = a.get(0);
        a.end(1, Term::Branch { cond: c, then: to(1), other: to(1) });
        let n = a.i(8);
        a.set(0, n);
        a.jump(1, Target::Exit(NEXT));
        let mut m = Machine::new();
        let Some(exit) = m.run(&[&a.r]) else { return };
        assert_eq!((exit, m.r()[0]), (BlockExit::Next, 8));
    }

    /// Translated guest code in node, in `ir::eval` and in the interpreter: a loop adding the product
    /// of a number and a word to another number, with the carry kept in C across iterations.
    #[test]
    fn a_carry_chain_agrees_with_the_evaluator_and_the_interpreter() {
        // mov r4, #0; adds r7, r4, #0
        // 1: ldr r6, [r2], #4; ldr r12, [r1]; mov r5, #0; umlal r4, r5, r6, r3; adcs r8, r12, r4
        //    str r8, [r1], #4; mov r4, r5; sub r0, r0, #1; teq r0, #0; bne 1b
        // umaal r4, r5, r6, r3; adc r9, r4, #0; bx lr
        const CODE: [u16; 27] = [
            0xf04f, 0x0400, 0xf114, 0x0700, 0xf852, 0x6b04, 0xf8d1, 0xc000, 0xf04f, 0x0500, 0xfbe6, 0x4503, 0xeb5c, 0x0804,
            0xf841, 0x8b04, 0x462c, 0xf1a0, 0x0001, 0xf090, 0x0f00, 0xd1ed, 0xfbe6, 0x4563, 0xf144, 0x0900, 0x4770,
        ];
        const DATA: u32 = VA + 0x1000;
        const WORDS: u32 = 33;
        let mut page = [0; 0x1000];
        for (i, h) in CODE.iter().enumerate() { page[2 * i..][..2].copy_from_slice(&h.to_le_bytes()) }
        let mut m = Machine::new();
        let state = &mut m.cpu.ctx.state;
        state.cpsr |= CPSR_T;
        state.next_pc = VA;
        state.r[..4].copy_from_slice(&[WORDS, DATA, DATA + 0x200, 0xffff_fffb]);
        state.r[14] = VA + 0x801;
        let key = BlockKey { pa: VA, va: VA, flags: super::super::translate::key_flags(state) };
        let region = super::super::translate::translate(key, &page, &Default::default());
        assert_eq!(region.insns, 15, "one region, no fallback");
        let mut data = vec![0u8; 0x1000];
        for (i, b) in data.iter_mut().enumerate() { *b = if i % 7 < 4 { 0xff } else { (i * 37) as u8 } }
        assert!(m.ram.write(DATA, &data));

        let mut eval = (state.clone(), ir::eval::Flat { base: DATA, bytes: data.clone(), faults: vec![] });
        assert_eq!(ir::eval::run(&region, &mut eval.0, &mut eval.1, 1000), BlockExit::Next);
        let mut step = (state.clone(), ir::eval::Flat { base: DATA, bytes: data, faults: vec![] });
        while step.0.next_pc != VA + 0x800 {
            let pc = step.0.next_pc;
            let first = u32::from(CODE[(pc - VA) as usize / 2]);
            let wide = first >> 11 >= 0x1d;
            let insn = if wide { first << 16 | u32::from(CODE[(pc - VA) as usize / 2 + 1]) } else { first };
            step.0.r[15] = pc;
            step.0.next_pc = pc + if wide { 4 } else { 2 };
            crate::cpu::thumb::step(&mut step.0, &mut step.1, insn, wide).unwrap();
        }
        step.0.r[15] = 0;
        assert_eq!(eval, step);

        let Some(exit) = m.run(&[&region]) else { return };
        assert_eq!(exit, BlockExit::Next);
        assert_eq!(m.cpu.ctx.state, step.0);
        let mut after = vec![0; 0x1000];
        assert!(m.ram.read(DATA, &mut after));
        assert_eq!(after, step.1.bytes);
    }

    #[test]
    fn compare_and_swap_ignores_high_bits_and_honours_its_condition() {
        let mut a = Asm::new(0b1111);
        let p = a.get(0);
        let ptr = a.op(Op::HostAddr { addr: p, len: 2, align: 2, write: true, exit: FAULT });
        let (cond, old) = (a.get(1), a.get(2));
        let new = a.i(0xffff_1234);
        let ok = a.op(Op::HostCas { ptr, cond, old, new, mem: Mem::U16 });
        a.set(3, ok);
        a.set(2, new);
        a.jump(1, Target::Exit(NEXT));
        for (cond, old, ok) in [(1, 0xabcd_0005, 1), (1, 6, 0), (0, 5, 0)] {
            let mut m = Machine::new();
            assert!(m.ram.write_u32(VA + 0x20, 0x7777_0005));
            m.r()[..4].copy_from_slice(&[VA + 0x20, cond, old, 9]);
            let Some(exit) = m.run(&[&a.r]) else { return };
            assert_eq!((exit, m.r()[3]), (BlockExit::Next, ok));
            assert_eq!(m.ram.read_u32(VA + 0x20), Some(if ok == 1 { 0x7777_1234 } else { 0x7777_0005 }));
        }
        let mut m = Machine::new();
        m.r()[0] = VA + 0x21;
        let Some(exit) = m.run(&[&a.r]) else { return };
        assert_eq!(exit, BlockExit::Interpret, "misaligned");
    }

    #[test]
    fn vector_and_float_values_reach_their_operations() {
        let d = offset_of!(CpuState, d) as u16;
        let mut a = Asm::new(0b11);
        a.r.pool.push(std::array::from_fn(|i| 15 - i as u8));
        let q = a.op(Op::LoadState { off: d, ty: ir::Ty::V128 });
        let rev = a.op(Op::Shuffle { mask: ir::PoolId(0), a: q, b: q });
        let sum = a.bin(Bin::I8x16Add, rev, q);
        a.op(Op::StoreState { off: d + 16, val: sum });
        let lane = a.op(Op::Extract { lane: Lane::I16x8S, idx: 7, a: q });
        a.set(0, lane);
        let half = a.op(Op::F64(0.5f64.to_bits()));
        let x = a.get(1);
        let x = a.op(Op::Un(Un::F64ConvertI32U, x));
        let x = a.bin(Bin::F64Mul, x, half);
        a.op(Op::StoreState { off: d + 32, val: x });
        let mask = a.op(Op::V128(ir::PoolId(0)));
        let mixed = a.op(Op::BitSelect { t: q, f: rev, mask });
        a.op(Op::StoreState { off: d + 48, val: mixed });
        a.jump(1, Target::Exit(NEXT));

        let bytes: [u8; 16] = std::array::from_fn(|i| 0x80 + 7 * i as u8);
        let v = u128::from_le_bytes(bytes);
        let mut m = Machine::new();
        m.r()[1] = 7;
        m.cpu.ctx.state.d[..2].copy_from_slice(&[v as u64, (v >> 64) as u64]);
        let Some(_) = m.run(&[&a.r]) else { return };
        let q = |i: usize| (u128::from(m.cpu.ctx.state.d[i]) | u128::from(m.cpu.ctx.state.d[i + 1]) << 64).to_le_bytes();
        assert_eq!(q(2), std::array::from_fn(|i| bytes[i].wrapping_add(bytes[15 - i])));
        assert_eq!(q(6), std::array::from_fn(|i| { let k = 15 - i as u8; bytes[i] & k | bytes[15 - i] & !k }));
        assert_eq!(f64::from_bits(m.cpu.ctx.state.d[4]), 3.5);
        assert_eq!(m.cpu.ctx.state.r[0], i16::from_le_bytes([bytes[14], bytes[15]]) as u32);
    }

    #[test]
    fn jumps_ignore_whether_the_target_is_writable() {
        let mut cpu = JitCpu::new(0);
        cpu.remember(&BlockKey { flags: KEY.flags | KEY_WRITABLE, ..KEY }, 7);
        assert_eq!(cpu.jumps[jump_index(VA)].flags, jump_flags(KEY.flags));
    }

    #[test]
    fn dropping_a_page_removes_exactly_its_jumps() {
        let mut cpu = JitCpu::new(0);
        let keys: Vec<_> = [0x1000, 0x1002, 0x1ffe, 0x2000, 0x100_1000, 0x7f0a_b123 & !1].iter()
            .map(|&va| BlockKey { pa: va, va, flags: KEY_THUMB }).collect();
        for k in &keys { cpu.remember(k, 7) }
        let found = |cpu: &JitCpu| keys.iter().map(|k| cpu.jumps[jump_index(k.va | 1)].pc == k.va | 1).collect::<Vec<_>>();
        assert_eq!(found(&cpu), [true; 6]);
        cpu.forget_page(0x3000);
        assert_eq!(found(&cpu), [true; 6]);
        cpu.forget_page(0x1abc);
        assert_eq!(found(&cpu), [false, false, false, true, true, true]);
        cpu.forget(&keys[3]);
        cpu.forget_page(0x7f0a_b000);
        assert_eq!(found(&cpu), [false, false, false, false, true, false]);
    }

    /// Block 0 counts r0 down and leaves through a link; block 1 goes back through `Var::PC`.
    #[test]
    fn blocks_continue_in_each_other_until_the_budget_ends() {
        let mut a = Asm::new(0b11);
        let n = a.get(0);
        let n = a.add(n, 1);
        a.set(0, n);
        a.jump(3, Target::Exit(NEXT));
        let first = a.r;
        assert_eq!(links(&first)[..2], [Some(Link { va: VA + 0x100, flags: KEY.flags }), None]);

        let mut a = Asm::new(0b11);
        a.r.key = BlockKey { pa: VA + 0x100, va: VA + 0x100, flags: KEY.flags };
        a.r.exits[0] = exit(BlockExit::Next, None);
        let n = a.get(1);
        let n = a.add(n, 1);
        a.set(1, n);
        let pc = a.i(VA);
        a.op(Op::Set(Var::PC, pc));
        a.jump(2, Target::Exit(NEXT));
        let second = a.r;
        assert_eq!(links(&second), [None; LINKS]);

        for (tail_calls, linked, remembered, counts) in [
            (true, true, true, [200, 200]),
            (true, false, true, [1, 0]),
            (true, true, false, [1, 1]),
            // The first call and 64 nested ones.
            (false, true, true, [33, 32]),
        ] {
            let mut m = Machine::new();
            m.tail_calls = tail_calls;
            if linked { m.cells[0] = BASE + 1 }
            if remembered { m.cpu.remember(&KEY, BASE) }
            // Same address, other instruction set: must not match.
            m.cpu.remember(&BlockKey { flags: KEY.flags | KEY_THUMB, ..second.key }, 99);
            let Some(exit) = m.run(&[&first, &second]) else { return };
            assert_eq!(exit, BlockExit::Next);
            assert_eq!(m.r()[..2], counts, "{tail_calls} {linked} {remembered}");
            assert_eq!(m.cpu.budget, 1000 - (3 * counts[0] + 2 * counts[1]) as i32);
        }
    }
}
