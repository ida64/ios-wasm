//! Translated-block cache shared by the CPU threads.
//!
//! `CodeCache` is shared; each CPU thread owns one `CpuView` with the fast front and the hotness
//! counters. A block has the same function-table index on every CPU: `table_base + slot`.
//!
//! Life of a block: `CpuView::lookup` counts executions and queues a hot key; any thread calls
//! `take_batch`, translates the page snapshots, calls `reserve`, emits one module whose block `i`
//! uses `link_cells(first + i)`, and calls `publish`. Each CPU installs the module when it first
//! needs one of its blocks.
//!
//! Three rules make this safe between threads:
//! - A page is marked in `is_code_page` before its bytes are read, and no job on it is handed out
//!   until every running CPU has dropped its fast write mappings of the page (`CpuHooks`). From then
//!   on every write to it is followed by `note_write`.
//! - `publish` registers the bytes a block covers and then compares them with RAM. A racing writer
//!   therefore either changes the bytes before the comparison or finds the block and kills it.
//! - A killed block is unlinked at once, but its table slots are reused only after every running CPU
//!   has passed `checkpoint`, where it also replaces them with the stub.
//!
//! Another core may be running the old code while its bytes change or an instruction-cache operation
//! runs. The writer therefore works in this order:
//! 1. Store the bytes. A translation started later reads the new ones.
//! 2. `kill` under the lock: remove the block from the map, cut its links, and then post mail. A core
//!    that has not read the mail can still enter the block; one that has cannot find it again.
//! 3. At the next DSB or ISB the writer waits until every other core has read its mail or is outside
//!    guest code (`Machine::synchronize`). Only then may the guest rely on the change.
use super::{BlockKey, WasmHost};
use crate::bus::{DRAM_BASE, Ram};
use crate::cpu::Maintenance;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::*, fence};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

pub const CPUS: usize = 2;
/// Link cells per block. A static exit with a higher index cannot be chained directly.
pub const LINKS: usize = 8;
pub const PAGE: u32 = 0x1000;
const LINE: u32 = 64;
const FRONT: usize = 8192;
/// Sets of four execution counters per CPU.
const HEAT_SETS: usize = 16384;
/// Counted executions after which all counters are halved, so that only code that is hot now counts.
const HEAT_PERIOD: u32 = 1 << 21;
/// Estimated memory the browser needs for a module, for each block, and per wasm byte: machine code
/// of two tiers, tables and the module's own copy of the bytes. Measured in node.
const MODULE_COST: usize = 20_000;
const BLOCK_COST: usize = 6_000;
const BYTE_COST: usize = 7;
const MAX_QUEUE: usize = 1024;
/// Requests for a refused block that are ignored before it is tried again.
const REFUSALS: u8 = 64;
/// A new block then has to be this much hotter, or it would push out one that is used as much.
const FULL_HOT: u32 = 2;
const MAX_REFUSED: usize = 1 << 16;
/// Each rewrite of a page doubles its hotness threshold, up to this many times.
const MAX_PENALTY: u8 = 5;

const MAIL: u32 = 1;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Function-table entries reserved for generated blocks.
    pub slots: u32,
    /// Limit on the memory that live modules need in the browser, as estimated by `footprint`.
    pub budget: usize,
    /// Executions before a block is compiled; `FULL_HOT` times as many once the budget is used up.
    pub hot: u32,
}
impl Default for Config {
    fn default() -> Self { Self { slots: 131_072, budget: 1100 << 20, hot: 120 } }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstallError { OutOfMemory, Invalid(String) }

/// Installs batch modules at fixed table indices. Before `install` and after `release_range` the
/// entries hold a stub that returns `BlockExit::Next`, because another CPU may already have linked
/// a block to an index that this CPU has not installed.
pub trait BlockHost: WasmHost {
    /// Installs the module's `count` blocks at `base..base + count`; on error the stubs stay.
    fn install(&mut self, module: &[u8], base: u32, count: u32) -> Result<(), InstallError>;
    fn release_range(&mut self, base: u32, count: u32);
}

/// Per-CPU structures outside the cache that can still lead to removed code or stale mappings.
pub trait CpuHooks {
    /// Forget every table index cached by virtual address, or that of one block.
    fn clear_jump_cache(&mut self);
    fn forget_block(&mut self, key: &BlockKey);
    /// Turn fast write mappings of pages for which `CodeCache::is_code_page` holds into slow ones.
    fn demote_code_pages(&mut self, cache: &CodeCache);
}

/// A block to translate, with a snapshot of its physical page.
pub struct Job { pub key: BlockKey, pub page: Box<[u8; PAGE as usize]> }
impl Job {
    /// Offset of the block's entry in `page`.
    pub fn entry(&self) -> usize { (self.key.pa % PAGE) as usize }
}

/// A static exit to another block in the same virtual and physical page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exit { pub va: u32, pub flags: u32 }

pub struct NewBlock {
    pub job: Job,
    /// Bytes of the page the translation depends on.
    pub start: u32,
    pub end: u32,
    /// By link cell. `None` for exits that must not be chained.
    pub exits: [Option<Exit>; LINKS],
}

/// Consecutive slots for one module. Must be passed to `publish` or `cancel`.
#[derive(Debug, PartialEq, Eq)]
#[must_use]
pub struct Reservation { first: u32, count: u32 }
impl Reservation {
    pub fn first(&self) -> u32 { self.first }
    pub fn count(&self) -> u32 { self.count }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub live_blocks: usize, pub live_modules: usize, pub live_bytes: usize,
    /// Estimates; see `Config::budget`.
    pub live_footprint: usize, pub retired_footprint: usize,
    pub queued: usize, pub published: u64, pub stale: u64, pub killed: u64, pub evicted_modules: u64,
    pub refused: u64, pub install_failures: u64,
    /// Published blocks that had been published before, estimated.
    pub repeated: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry { Queued, Building, Live(u32), Refused(u8) }

struct Block { key: BlockKey, start: u32, code: Box<[u8]>, exits: [Option<Exit>; LINKS], module: u32 }
struct Module { first: u32, count: u32, live: u32, wasm: Arc<[u8]> }
impl Module { fn footprint(&self) -> usize { footprint(self.count, self.wasm.len()) } }
struct Retired { ticket: u64, first: u32, count: u32, footprint: usize }
fn footprint(blocks: u32, bytes: usize) -> usize { MODULE_COST + blocks as usize * BLOCK_COST + bytes * BYTE_COST }

/// Values of `CodeCache::touched`.
const UNUSED: u8 = 0;
const USED: u8 = 1;
/// Nothing leads to the block except the dispatcher, which would notice that it is still in use.
const CUT: u8 = 2;

#[derive(Default)]
struct Page {
    blocks: Vec<u32>,
    /// Queued and building blocks.
    jobs: u32,
    /// 64-byte lines covered by `blocks`.
    lines: u64,
    ticket: u64,
    /// A block was published since the last penalty.
    fresh: bool,
}

#[derive(Default)]
struct Mailbox { protect: bool, forget: Vec<BlockKey>, flush_front: bool, freed: Vec<u32> }

#[derive(Default)]
struct Cpu { attached: bool, parked: bool, acked: u64, mail: Mailbox }

/// Multiplicative hash; the keys are guest addresses, so hostile collisions only slow the guest.
#[derive(Default)]
struct Mix(u64);
impl Hasher for Mix {
    fn finish(&self) -> u64 { self.0 ^ self.0 >> 32 }
    fn write(&mut self, bytes: &[u8]) { for &b in bytes { self.write_u32(b.into()) } }
    fn write_u32(&mut self, v: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(v)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}
type Map<K, V> = HashMap<K, V, BuildHasherDefault<Mix>>;

struct Inner {
    entries: Map<BlockKey, Entry>,
    pages: Map<u32, Page>,
    queue: VecDeque<BlockKey>,
    blocks: Vec<Option<Box<Block>>>,
    modules: Map<u32, Module>,
    /// Module ids, oldest first; may contain ids that are already gone. Those on probation are cut
    /// off, and are evicted next if they stay unused.
    active: VecDeque<u32>,
    probation: VecDeque<u32>,
    /// Hashes of the keys published so far, one bit each.
    known: Box<[u64]>,
    next_module: u32,
    /// Free slot runs, sorted and coalesced.
    free: Vec<(u32, u32)>,
    retired: VecDeque<Retired>,
    /// Slots of live modules. Those of retired ones come back only when every CPU has passed a
    /// checkpoint, so waiting for them here, with the lock held, would never end.
    live_slots: u32,
    /// Number of the last event that CPUs must acknowledge.
    seq: u64,
    cpus: [Cpu; CPUS],
    refused: usize,
    stats: Stats,
}

pub struct CodeCache {
    config: Config,
    links: Box<[AtomicU32]>,
    /// Whether the dispatcher ran the slot's block since eviction last looked at it.
    touched: Box<[AtomicU8]>,
    /// One bit per DRAM page.
    code_pages: Box<[AtomicU32]>,
    penalty: Box<[AtomicU8]>,
    pages: u32,
    /// The threshold at present.
    hot: AtomicU32,
    /// Bumped by each publication.
    generation: AtomicU32,
    signal: [AtomicU32; CPUS],
    /// Index of slot 0; 0 until the first CPU attaches.
    table_base: AtomicU32,
    inner: Mutex<Inner>,
    /// Signalled when a block is queued or may have become ready.
    work: Condvar,
}

fn zeroed<T: Default>(n: usize) -> Box<[T]> { (0..n).map(|_| T::default()).collect() }

/// Bits of the lines touched by the non-empty in-page range `start..end`.
fn line_mask(start: u32, end: u32) -> u64 {
    let (first, last) = (start / LINE, (end - 1) / LINE);
    (u64::MAX >> (63 - (last - first))) << first
}

impl CodeCache {
    /// `ram_size` is the DRAM size in bytes.
    pub fn new(config: Config, ram_size: u32) -> Self {
        assert!(config.slots > 0 && config.slots <= 1 << 20 && config.hot > 0);
        let pages = ram_size.div_ceil(PAGE);
        Self {
            links: zeroed(config.slots as usize * LINKS),
            touched: zeroed(config.slots as usize),
            code_pages: zeroed(pages.div_ceil(32) as usize),
            penalty: zeroed(pages as usize),
            pages,
            hot: AtomicU32::new(config.hot),
            generation: AtomicU32::new(1),
            signal: Default::default(),
            table_base: AtomicU32::new(0),
            inner: Mutex::new(Inner {
                entries: Map::default(), pages: Map::default(), queue: VecDeque::new(),
                blocks: (0..config.slots).map(|_| None).collect(),
                modules: Map::default(), active: VecDeque::new(), probation: VecDeque::new(), next_module: 1,
                known: zeroed(1 << 14),
                free: vec![(0, config.slots)], retired: VecDeque::new(), live_slots: 0, seq: 0,
                cpus: Default::default(), refused: 0, stats: Stats::default(),
            }),
            work: Condvar::new(),
            config,
        }
    }
    pub fn config(&self) -> &Config { &self.config }
    pub fn stats(&self) -> Stats {
        let g = self.lock();
        Stats {
            live_modules: g.modules.len(), queued: g.queue.len(),
            retired_footprint: g.retired.iter().map(|r| r.footprint).sum(), ..g.stats
        }
    }
    fn lock(&self) -> MutexGuard<'_, Inner> { self.inner.lock().unwrap() }

    fn page_index(&self, pa: u32) -> Option<u32> {
        pa.checked_sub(DRAM_BASE).map(|off| off / PAGE).filter(|&p| p < self.pages)
    }
    /// Whether writes to the page at `pa` must take the slow path and be reported.
    /// `pa` is the canonical DRAM address, not the alias at 0.
    pub fn is_code_page(&self, pa: u32) -> bool {
        self.page_index(pa).is_some_and(|p| self.code_pages[p as usize / 32].load(Acquire) >> (p % 32) & 1 != 0)
    }
    fn set_code_page(&self, page: u32, on: bool) {
        let word = &self.code_pages[page as usize / 32];
        if on { word.fetch_or(1 << (page % 32), SeqCst); } else { word.fetch_and(!(1 << (page % 32)), SeqCst); }
    }
    /// Host address of the `LINKS` consecutive u32 link cells of a slot. A cell holds the table index
    /// of the exit's target, or 0.
    pub fn link_cells(&self, slot: u32) -> usize { self.links[slot as usize * LINKS..][..LINKS].as_ptr() as usize }

    /// Whether a live block depends on any of the `len` bytes at `pa`, which lie in one page. Blocks
    /// contain folded literals, so generated code must not store there itself: it could go on with
    /// the old value.
    pub fn covers(&self, pa: u32, len: u32) -> bool {
        if len == 0 || !self.is_code_page(pa) { return false }
        let (start, end) = (pa % PAGE, (pa % PAGE).saturating_add(len).min(PAGE));
        let g = self.lock();
        g.pages.get(&self.page_index(pa).unwrap()).is_some_and(|p| {
            p.lines & line_mask(start, end) != 0 && p.blocks.iter().any(|&slot| {
                let b = g.blocks[slot as usize].as_ref().unwrap();
                b.start < end && start < b.start + b.code.len() as u32
            })
        })
    }

    /// Must follow every store to a code page, and every DMA write to DRAM. Kills the blocks whose
    /// bytes changed, and tells whether there were any. The guest may keep running the old code until
    /// its next synchronisation.
    pub fn note_write(&self, ram: &Ram, pa: u32, len: u32) -> bool {
        let Some(last) = len.checked_sub(1).map(|n| pa.saturating_add(n)) else { return false };
        let mut killed = false;
        // Orders the caller's store before the page test; pairs with `publish`.
        fence(SeqCst);
        let mut at = pa;
        loop {
            let page_last = at | (PAGE - 1);
            if self.is_code_page(at) {
                let page = self.page_index(at).unwrap();
                killed |= self.verify(ram, &mut self.lock(), page, at % PAGE, last.min(page_last) % PAGE + 1);
            }
            if page_last >= last { return killed }
            at = page_last + 1;
        }
    }

    /// Kills the blocks of `page` that overlap `start..end` and no longer match RAM. False if there
    /// were none.
    fn verify(&self, ram: &Ram, g: &mut Inner, page: u32, start: u32, end: u32) -> bool {
        let Some(p) = g.pages.get(&page) else { return false };
        if p.lines & line_mask(start, end) == 0 { return false }
        let mut bytes = [0; PAGE as usize];
        // A failed read cannot happen for a DRAM page; treating it as a change is the safe answer.
        let readable = ram.read(DRAM_BASE + page * PAGE, &mut bytes);
        let stale: Vec<u32> = p.blocks.iter().copied().filter(|&slot| {
            let b = g.blocks[slot as usize].as_ref().unwrap();
            let (from, to) = (b.start as usize, b.start as usize + b.code.len());
            b.start < end && to > start as usize && !(readable && bytes[from..to] == *b.code)
        }).collect();
        if stale.is_empty() { return false }
        self.penalise(g, page);
        for slot in stale { self.kill(g, slot) }
        true
    }
    fn penalise(&self, g: &mut Inner, page: u32) {
        let Some(p) = g.pages.get_mut(&page) else { return };
        if !std::mem::take(&mut p.fresh) { return }
        let level = &self.penalty[page as usize];
        level.store((level.load(Relaxed) + 1).min(MAX_PENALTY), Relaxed);
    }
    /// Compares the blocks of pages that a device wrote with RAM. CPU stores report themselves.
    pub fn verify_written(&self, ram: &Ram) {
        // Held to the end: a CPU that finds nothing because another one took the note must wait until
        // that one has removed the blocks.
        let g = &mut *self.lock();
        for (i, word) in self.code_pages.iter().enumerate() {
            // Asking first would lose the write to a page that becomes a code page right now; its
            // blocks are compared when they are published.
            let mut pages = ram.take_written(i) & word.load(SeqCst);
            while pages != 0 {
                let page = i as u32 * 32 + pages.trailing_zeros();
                pages &= pages - 1;
                self.verify(ram, g, page, 0, PAGE);
            }
        }
    }

    /// Guest maintenance. For `IcacheMva`, `pa` is the translated address including the offset in the
    /// page. TLB operations do not concern the cache: links stay inside one page, whose mapping the
    /// dispatcher rechecks on entry, and everything else goes through the owner's jump cache.
    pub fn maintain(&self, ram: &Ram, op: Maintenance, pa: Option<u32>) {
        match (op, pa) {
            (Maintenance::IcacheMva(_), Some(pa)) => { self.note_write(ram, pa & !(LINE - 1), LINE); }
            (Maintenance::IcacheMva(_), None) | (Maintenance::IcacheAll, _) => self.verify_written(ram),
            _ => {}
        }
    }

    /// Removes a live block: no new entry, no link to it, and mail for the private fronts.
    fn kill(&self, g: &mut Inner, slot: u32) {
        let Some(block) = g.blocks[slot as usize].take() else { return };
        // A dead block must not make its module look used.
        self.touched[slot as usize].store(UNUSED, SeqCst);
        g.entries.remove(&block.key);
        g.stats.live_blocks -= 1;
        g.stats.killed += 1;
        let page = (block.key.pa - DRAM_BASE) / PAGE;
        if let Some(p) = g.pages.get_mut(&page) {
            p.blocks.retain(|&s| s != slot);
            p.lines = 0;
            for &other in &p.blocks {
                let b = g.blocks[other as usize].as_ref().unwrap();
                p.lines |= line_mask(b.start, b.start + b.code.len() as u32);
            }
        }
        self.unlink(g, &block.key);
        for i in 0..LINKS { self.cell(slot, i).store(0, SeqCst) }
        self.forget(g, block.key);
        let module = g.modules.get_mut(&block.module).unwrap();
        module.live -= 1;
        if module.live == 0 { self.retire(g, block.module) }
        self.drop_idle_page(g, page);
    }
    /// Makes every CPU drop its private ways to a block.
    fn forget(&self, g: &mut Inner, key: BlockKey) {
        for cpu in g.cpus.iter_mut().filter(|c| c.attached) {
            // A CPU that sleeps for long must not accumulate an unbounded list.
            if cpu.mail.forget.len() < FRONT { cpu.mail.forget.push(key) } else { cpu.mail.flush_front = true }
        }
        self.post(g);
    }
    /// Sets the link cells from and to a live block. The page list is short, and includes the block.
    fn link(&self, g: &Inner, slot: u32) {
        let base = self.table_base.load(Acquire);
        let b = g.blocks[slot as usize].as_ref().unwrap();
        for (l, exit) in b.exits.iter().enumerate() {
            let Some(Entry::Live(t)) = exit.and_then(|e| g.entries.get(&target(&b.key, e)).copied()) else { continue };
            if t == slot || self.touched[t as usize].load(Relaxed) != CUT { self.cell(slot, l).store(base + t, Release) }
        }
        let Some(p) = g.pages.get(&((b.key.pa - DRAM_BASE) / PAGE)) else { return };
        for &other in p.blocks.iter().filter(|&&s| s != slot) {
            let o = g.blocks[other as usize].as_ref().unwrap();
            for (l, exit) in o.exits.iter().enumerate() {
                if exit.is_some_and(|e| target(&o.key, e) == b.key) { self.cell(other, l).store(base + slot, Release) }
            }
        }
    }
    /// Clears the link cells of other blocks that lead to `key`.
    fn unlink(&self, g: &Inner, key: &BlockKey) {
        let Some(p) = g.pages.get(&((key.pa - DRAM_BASE) / PAGE)) else { return };
        for &other in &p.blocks {
            let b = g.blocks[other as usize].as_ref().unwrap();
            for (l, exit) in b.exits.iter().enumerate() {
                if exit.is_some_and(|e| target(&b.key, e) == *key) { self.cell(other, l).store(0, SeqCst) }
            }
        }
    }
    fn cell(&self, slot: u32, link: usize) -> &AtomicU32 { &self.links[slot as usize * LINKS + link] }

    fn drop_idle_page(&self, g: &mut Inner, page: u32) {
        if g.pages.get(&page).is_some_and(|p| p.blocks.is_empty() && p.jobs == 0) {
            g.pages.remove(&page);
            self.set_code_page(page, false);
        }
    }
    /// Numbers an event and tells every CPU to pass a checkpoint. Its mail is already in the boxes.
    fn post(&self, g: &mut Inner) {
        g.seq += 1;
        for signal in &self.signal { signal.fetch_or(MAIL, SeqCst); }
    }
    fn quiesced(g: &Inner, ticket: u64) -> bool {
        g.cpus.iter().all(|c| !c.attached || c.parked || c.acked >= ticket)
    }
    fn retire(&self, g: &mut Inner, id: u32) {
        let Some(m) = g.modules.remove(&id) else { return };
        for cpu in g.cpus.iter_mut().filter(|c| c.attached) { cpu.mail.freed.push(id) }
        self.post(g);
        g.live_slots -= m.count;
        g.stats.live_bytes -= m.wasm.len();
        g.stats.live_footprint -= m.footprint();
        g.retired.push_back(Retired { ticket: g.seq, first: m.first, count: m.count, footprint: m.footprint() });
    }
    fn reclaim(&self, g: &mut Inner) {
        while g.retired.front().is_some_and(|r| Self::quiesced(g, r.ticket)) {
            let r = g.retired.pop_front().unwrap();
            free_run(&mut g.free, r.first, r.count);
        }
    }
    /// Evicts whole modules that are not used any more until the footprint is at most `budget` and an
    /// eighth of the slots is free.
    fn trim(&self, g: &mut Inner, budget: usize) {
        let limit = self.config.slots - self.config.slots / 8;
        // Generated code runs from block to block without telling anybody. A module is therefore cut
        // off some time before its turn, and counts as used if the dispatcher finds it again.
        let full = |g: &Inner, part: usize| {
            g.stats.live_footprint > budget / 4 * part || g.live_slots as usize > limit as usize / 4 * part
        };
        if full(g, 4) { self.hot.store(self.config.hot * FULL_HOT, Relaxed) }
        else if !full(g, 3) { self.hot.store(self.config.hot, Relaxed) }
        // Each round evicts a module, or takes one from `probation`, which nothing refills here.
        while full(g, 4) && g.modules.len() > 1 {
            let spare = g.probation.pop_front();
            let Some(id) = spare.or_else(|| g.active.pop_front()) else { return };
            let Some(m) = g.modules.get(&id) else { continue };
            let run = m.first..m.first + m.count;
            if spare.is_some() && run.clone().any(|s| self.touched[s as usize].load(Relaxed) == USED) {
                g.active.push_back(id);
                continue;
            }
            g.stats.evicted_modules += 1;
            for slot in run { self.kill(g, slot) }
        }
        while full(g, 3) && g.probation.len() < g.active.len() / 3 {
            let Some(id) = g.active.pop_front() else { return };
            self.cut_off(g, id);
            if g.modules.contains_key(&id) { g.probation.push_back(id) }
        }
    }
    fn cut_off(&self, g: &mut Inner, id: u32) {
        let Some(m) = g.modules.get(&id) else { return };
        for slot in m.first..m.first + m.count {
            let Some(b) = &g.blocks[slot as usize] else { continue };
            let key = b.key;
            // Before the links, so that `link` cannot restore one in between.
            self.touched[slot as usize].store(CUT, SeqCst);
            self.unlink(g, &key);
            self.forget(g, key);
        }
    }

    /// Queues `key` for compilation unless it is already known.
    fn request(&self, g: &mut Inner, key: BlockKey) {
        let Some(page) = self.page_index(key.pa) else { return };
        if g.queue.len() >= MAX_QUEUE { return }
        match g.entries.get_mut(&key) {
            Some(Entry::Refused(left)) if *left > 0 => { *left -= 1; return }
            Some(Entry::Refused(_)) => g.refused -= 1,
            Some(_) => return,
            None => {}
        }
        g.entries.insert(key, Entry::Queued);
        g.queue.push_back(key);
        let p = g.pages.entry(page).or_default();
        p.jobs += 1;
        if p.jobs == 1 && p.blocks.is_empty() {
            p.ticket = g.seq + 1;
            self.set_code_page(page, true);
            for cpu in g.cpus.iter_mut().filter(|c| c.attached) { cpu.mail.protect = true }
            self.post(g);
        }
        self.work.notify_one();
    }
    /// Sleeps until a block is queued, but not longer than `timeout`.
    pub fn wait_for_work(&self, timeout: Duration) {
        let g = self.lock();
        if g.queue.is_empty() { drop(self.work.wait_timeout(g, timeout)) }
    }

    /// Hands out up to `max` blocks to translate, or none while fewer than `min` are ready. A larger
    /// batch makes one module cheaper per block; call with `min` 1 when the queue has waited.
    pub fn take_batch(&self, ram: &Ram, min: usize, max: usize) -> Vec<Job> {
        // More than this may never find a free run of slots.
        let max = max.min((self.config.slots as usize / 8).max(1));
        let mut g = self.lock();
        let g = &mut *g;
        let ready = |g: &Inner, k: &BlockKey| {
            let page = (k.pa - DRAM_BASE) / PAGE;
            g.pages.get(&page).is_some_and(|p| Self::quiesced(g, p.ticket))
        };
        let mut jobs = Vec::new();
        if g.queue.iter().filter(|k| ready(g, k)).take(min.max(1)).count() < min.max(1) { return jobs }
        for _ in 0..g.queue.len() {
            if jobs.len() == max { break }
            let key = g.queue.pop_front().unwrap();
            if !ready(g, &key) { g.queue.push_back(key); continue }
            let mut page = Box::new([0; PAGE as usize]);
            if ram.read(key.pa & !(PAGE - 1), &mut *page) {
                g.entries.insert(key, Entry::Building);
                jobs.push(Job { key, page });
            } else {
                // DRAM ends inside this page.
                self.finish_job(g, key, Some(Entry::Refused(REFUSALS)));
            }
        }
        jobs
    }
    /// Ends a queued or building job; `entry` replaces it in the map.
    fn finish_job(&self, g: &mut Inner, key: BlockKey, entry: Option<Entry>) {
        match entry {
            Some(e) => {
                if matches!(e, Entry::Refused(_)) { self.count_refusal(g) }
                g.entries.insert(key, e);
            }
            None => { g.entries.remove(&key); }
        }
        let page = (key.pa - DRAM_BASE) / PAGE;
        if let Some(p) = g.pages.get_mut(&page) { p.jobs -= 1 }
        self.drop_idle_page(g, page);
    }
    fn count_refusal(&self, g: &mut Inner) {
        if g.refused >= MAX_REFUSED {
            g.entries.retain(|_, e| !matches!(e, Entry::Refused(_)));
            g.refused = 0;
        }
        g.refused += 1;
        g.stats.refused += 1;
    }
    /// Reports that a job cannot be translated; it stays interpreted for a while.
    pub fn refuse(&self, job: Job) { self.finish_job(&mut self.lock(), job.key, Some(Entry::Refused(REFUSALS))) }
    /// Puts jobs back at the front of the queue, for when `reserve` has no room yet.
    pub fn requeue(&self, jobs: Vec<Job>) {
        let mut g = self.lock();
        for job in jobs.into_iter().rev() {
            g.entries.insert(job.key, Entry::Queued);
            g.queue.push_front(job.key);
        }
    }

    /// Reserves slots for a module of `count` blocks. `None` when old modules have not been
    /// released by every CPU yet, or when `count` is 0 or larger than the table.
    pub fn reserve(&self, count: u32) -> Option<Reservation> {
        let mut g = self.lock();
        let g = &mut *g;
        self.reclaim(g);
        let retired: usize = g.retired.iter().map(|r| r.footprint).sum();
        if count == 0 || count > self.config.slots || retired > self.config.budget / 4 { return None }
        let Some(i) = g.free.iter().position(|&(_, n)| n >= count) else {
            // Free slots exist only in fragments, so make a larger hole; but once, not again and again
            // while the evicted slots wait for the CPUs.
            if g.retired.is_empty() { let half = g.stats.live_footprint / 2; self.trim(g, half) }
            return None;
        };
        let (first, n) = g.free[i];
        if n == count { g.free.remove(i); } else { g.free[i] = (first + count, n - count) }
        Some(Reservation { first, count })
    }
    pub fn cancel(&self, r: Reservation) { free_run(&mut self.lock().free, r.first, r.count) }

    /// Makes a module's blocks available; `blocks[i]` is in slot `first + i`. Blocks whose bytes
    /// changed since `take_batch` are dropped. Returns the number that went live. A CPU must have
    /// attached, and every extent must be a non-empty part of the page.
    pub fn publish(&self, ram: &Ram, r: Reservation, blocks: Vec<NewBlock>, wasm: Vec<u8>) -> usize {
        assert!(blocks.len() == r.count as usize);
        assert!(blocks.iter().all(|b| b.start < b.end && b.end <= PAGE), "bad block extent");
        let mut g = self.lock();
        let g = &mut *g;
        let id = g.next_module;
        g.next_module = id.wrapping_add(1).max(1);
        assert!(self.table_base.load(Acquire) != 0, "no CPU attached");
        let mut live = 0;
        for (i, b) in blocks.into_iter().enumerate() {
            let (key, slot) = (b.job.key, r.first + i as u32);
            // The page bit has been set since `request`, so a write that this fence orders after the
            // comparison sees the bit and waits for the lock.
            fence(SeqCst);
            let code: Box<[u8]> = b.job.page[b.start as usize..b.end as usize].into();
            let mut now = [0; PAGE as usize];
            let now = &mut now[..code.len()];
            if !ram.read((key.pa & !(PAGE - 1)) + b.start, now) || *now != *code {
                g.stats.stale += 1;
                self.finish_job(g, key, None);
                continue;
            }
            let page = (key.pa - DRAM_BASE) / PAGE;
            for l in 0..LINKS { self.cell(slot, l).store(0, Relaxed) }
            g.blocks[slot as usize] = Some(Box::new(Block { key, start: b.start, code, exits: b.exits, module: id }));
            let p = g.pages.get_mut(&page).unwrap();
            p.blocks.push(slot);
            p.lines |= line_mask(b.start, b.end);
            p.fresh = true;
            let hash = BuildHasherDefault::<Mix>::default().hash_one(key) as usize;
            let word = &mut g.known[hash / 64 % (1 << 14)];
            g.stats.repeated += *word >> (hash % 64) & 1;
            *word |= 1 << (hash % 64);
            self.touched[slot as usize].store(UNUSED, Relaxed);
            live += 1;
            g.stats.live_blocks += 1;
            self.finish_job(g, key, Some(Entry::Live(slot)));
            self.link(g, slot);
        }
        if live == 0 {
            // No CPU has seen these slots.
            free_run(&mut g.free, r.first, r.count);
            return 0;
        }
        g.stats.live_bytes += wasm.len();
        g.stats.live_footprint += footprint(r.count, wasm.len());
        g.live_slots += r.count;
        g.stats.published += live as u64;
        g.modules.insert(id, Module { first: r.first, count: r.count, live, wasm: wasm.into() });
        // The new module joins after the sweep, or it would be evicted before its first use.
        self.trim(g, self.config.budget);
        g.active.push_back(id);
        self.reclaim(g);
        self.generation.fetch_add(1, Release);
        live as usize
    }

    /// A module failed to install on some CPU.
    fn reject(&self, id: u32, error: &InstallError) {
        let mut g = self.lock();
        let g = &mut *g;
        g.stats.install_failures += 1;
        let Some(m) = g.modules.get(&id) else { return };
        let keys: Vec<(u32, BlockKey)> = (m.first..m.first + m.count)
            .filter_map(|s| g.blocks[s as usize].as_ref().map(|b| (s, b.key))).collect();
        for (slot, key) in keys {
            self.kill(g, slot);
            if matches!(error, InstallError::Invalid(_)) {
                self.count_refusal(g);
                g.entries.insert(key, Entry::Refused(REFUSALS));
            }
        }
        if *error == InstallError::OutOfMemory { let half = g.stats.live_footprint / 2; self.trim(g, half) }
    }
}

/// Key of a same-page exit's target.
fn target(from: &BlockKey, e: Exit) -> BlockKey {
    let mismatch = (from.va ^ e.va) & !(PAGE - 1);
    // A cross-page exit is never linked: a target outside DRAM matches no block.
    let pa = if mismatch == 0 { from.pa & !(PAGE - 1) | e.va & (PAGE - 1) } else { 0 };
    BlockKey { pa, va: e.va, flags: e.flags }
}

fn free_run(free: &mut Vec<(u32, u32)>, first: u32, count: u32) {
    let i = free.partition_point(|&(f, _)| f < first);
    free.insert(i, (first, count));
    if free.get(i + 1).is_some_and(|next| first + count == next.0) { free[i].1 += free.remove(i + 1).1 }
    if i > 0 && free[i - 1].0 + free[i - 1].1 == first { free[i - 1].1 += free.remove(i).1 }
}

#[derive(Clone, Copy)]
struct Front {
    key: BlockKey,
    /// Table index, or 0 when the block is not compiled or not installed here.
    index: u32,
    /// `CodeCache::generation` when the shared map was last searched for `key`.
    generation: u32,
}
const EMPTY: Front = Front { key: BlockKey { pa: 0, va: 0, flags: 0 }, index: 0, generation: 0 };

/// Executions of a block that is not compiled. `tag` is never 0 in use.
#[derive(Clone, Copy, Default)]
struct Heat { tag: u16, count: u16 }

/// One CPU thread's private part of the cache.
pub struct CpuView {
    cpu: usize,
    base: u32,
    front: Box<[Front]>,
    heat: Box<[[Heat; 4]]>,
    counted: u32,
    /// Module id to first slot and count.
    installed: Map<u32, (u32, u32)>,
    last_error: Option<InstallError>,
}

fn front_index(k: &BlockKey) -> usize {
    ((k.pa >> 1 ^ k.pa >> 14 ^ k.flags.wrapping_mul(0x9e37_79b1) >> 19) as usize) & (FRONT - 1)
}

impl CpuView {
    /// `table_base` is the index of slot 0 in this thread's function table; every thread must have
    /// reserved the same region. Call it on the CPU's own thread, before any guest memory access.
    pub fn attach(cache: &CodeCache, cpu: usize, table_base: u32) -> Result<Self, String> {
        if cpu >= CPUS || table_base == 0 { return Err(format!("bad CPU {cpu} or table base {table_base}")) }
        if let Err(other) = cache.table_base.compare_exchange(0, table_base, AcqRel, Acquire)
            && other != table_base { return Err(format!("table base {table_base} differs from {other}")) }
        let mut g = cache.lock();
        if g.cpus[cpu].attached { return Err(format!("CPU {cpu} is already attached")) }
        g.cpus[cpu] = Cpu { attached: true, acked: g.seq, ..Cpu::default() };
        // The caller's TLB may predate the pages that are already marked.
        g.cpus[cpu].mail.protect = true;
        g.cpus[cpu].mail.flush_front = true;
        cache.signal[cpu].store(MAIL, SeqCst);
        Ok(Self { cpu, base: table_base, front: vec![EMPTY; FRONT].into(), heat: zeroed(HEAT_SETS), counted: 0, installed: Map::default(), last_error: None })
    }
    /// Removes this CPU's modules from its table and stops other CPUs from waiting for it.
    pub fn detach(mut self, cache: &CodeCache, host: &mut impl BlockHost) {
        for (_, (first, count)) in self.installed.drain() { host.release_range(self.base + first, count) }
        cache.lock().cpus[self.cpu] = Cpu::default();
    }
    /// The last module that failed to install.
    pub fn take_error(&mut self) -> Option<InstallError> { self.last_error.take() }

    /// Acknowledges what other threads did since the last call. The thread must not be inside
    /// generated code. Costs one load when nothing happened; `lookup` calls it too.
    #[inline]
    pub fn checkpoint(&mut self, cache: &CodeCache, host: &mut impl BlockHost, hooks: &mut impl CpuHooks) {
        if cache.signal[self.cpu].load(Acquire) != 0 { self.drain(cache, host, hooks) }
    }
    #[cold]
    fn drain(&mut self, cache: &CodeCache, host: &mut impl BlockHost, hooks: &mut impl CpuHooks) {
        // Clear the signal first: mail that arrives later raises it again.
        cache.signal[self.cpu].store(0, SeqCst);
        let (mail, seq) = {
            let mut g = cache.lock();
            g.cpus[self.cpu].parked = false;
            (std::mem::take(&mut g.cpus[self.cpu].mail), g.seq)
        };
        if mail.protect {
            hooks.demote_code_pages(cache);
            cache.work.notify_one();
        }
        if mail.flush_front {
            self.front.fill(EMPTY);
            hooks.clear_jump_cache();
        }
        for key in &mail.forget {
            hooks.forget_block(key);
            let e = &mut self.front[front_index(key)];
            if e.key == *key { e.index = 0 }
        }
        for id in &mail.freed {
            if let Some((first, count)) = self.installed.remove(id) { host.release_range(self.base + first, count) }
        }
        let mut g = cache.lock();
        g.cpus[self.cpu].acked = seq;
        cache.reclaim(&mut g);
    }
    /// Before the thread sleeps: other CPUs stop waiting for its checkpoints.
    pub fn park(&mut self, cache: &CodeCache, host: &mut impl BlockHost, hooks: &mut impl CpuHooks) {
        self.checkpoint(cache, host, hooks);
        let mut g = cache.lock();
        g.cpus[self.cpu].parked = true;
        cache.reclaim(&mut g);
    }
    /// After sleeping, before any guest memory access.
    pub fn unpark(&mut self, cache: &CodeCache, host: &mut impl BlockHost, hooks: &mut impl CpuHooks) {
        cache.signal[self.cpu].fetch_or(MAIL, SeqCst);
        self.drain(cache, host, hooks);
    }

    /// Counts an execution of `key` and returns the table index to call, or `None` to interpret.
    /// The index is valid until the next `checkpoint`, `lookup` or `park` of this view.
    #[inline]
    pub fn lookup(
        &mut self, cache: &CodeCache, host: &mut impl BlockHost, hooks: &mut impl CpuHooks, key: BlockKey,
    ) -> Option<u32> {
        self.checkpoint(cache, host, hooks);
        let e = &mut self.front[front_index(&key)];
        if e.key == key && e.index != 0 {
            let touched = &cache.touched[(e.index - self.base) as usize];
            match touched.load(Relaxed) {
                USED => return Some(e.index),
                UNUSED => { touched.store(USED, Relaxed); return Some(e.index) }
                // The mail about it is on its way; `search` links the block again.
                _ => return self.search(cache, host, key, false),
            }
        }
        let generation = cache.generation.load(Acquire);
        if e.key != key { *e = Front { key, index: 0, generation: generation.wrapping_sub(1) } }
        let seen = std::mem::replace(&mut e.generation, generation) == generation;
        let hot = self.warm(cache, &key);
        if seen && !hot { return None }
        self.search(cache, host, key, hot)
    }
    /// Counts an execution of a block without code; true when it has become hot.
    fn warm(&mut self, cache: &CodeCache, key: &BlockKey) -> bool {
        self.counted += 1;
        if self.counted == HEAT_PERIOD {
            self.counted = 0;
            for h in self.heat.iter_mut().flatten() { h.count /= 2 }
        }
        let Some(page) = cache.page_index(key.pa) else { return false };
        let hash = (key.pa ^ key.va.rotate_left(16) ^ key.flags).wrapping_mul(0x9e37_79b1);
        let (set, tag) = (&mut self.heat[(hash >> 16) as usize % HEAT_SETS], hash as u16 | 1);
        let i = set.iter().position(|h| h.tag == tag).unwrap_or_else(|| {
            let coldest = (0..4).min_by_key(|&i| set[i].count).unwrap();
            set[coldest] = Heat { tag, count: 0 };
            coldest
        });
        let h = &mut set[i];
        h.count = h.count.saturating_add(1);
        let limit = cache.hot.load(Relaxed) << cache.penalty[page as usize].load(Relaxed);
        if u32::from(h.count) < limit.min(u16::MAX.into()) { return false }
        h.count = 0;
        true
    }
    #[cold]
    fn search(&mut self, cache: &CodeCache, host: &mut impl BlockHost, key: BlockKey, hot: bool) -> Option<u32> {
        let (slot, id, new) = {
            let mut g = cache.lock();
            let Some(&Entry::Live(slot)) = g.entries.get(&key) else {
                if hot { cache.request(&mut g, key) }
                return None;
            };
            if cache.touched[slot as usize].load(Relaxed) == CUT {
                cache.touched[slot as usize].store(USED, SeqCst);
                cache.link(&g, slot);
            }
            let id = g.blocks[slot as usize].as_ref().unwrap().module;
            let new = (!self.installed.contains_key(&id)).then(|| {
                let m = &g.modules[&id];
                (m.first, m.count, m.wasm.clone())
            });
            (slot, id, new)
        };
        // The module may be retired meanwhile, but its slots cannot be reused before this CPU's next
        // checkpoint, which then releases them.
        if let Some((first, count, wasm)) = new {
            if let Err(error) = host.install(&wasm, self.base + first, count) {
                cache.reject(id, &error);
                self.last_error = Some(error);
                return None;
            }
            self.installed.insert(id, (first, count));
        } else {
            cache.touched[slot as usize].store(USED, Relaxed);
        }
        self.front[front_index(&key)].index = self.base + slot;
        Some(self.base + slot)
    }
}

/// Function table without a wasm engine: it records which module block each entry holds.
#[cfg(test)]
pub(crate) mod mock {
    use super::*;

    pub struct MockHost {
        pub base: u32,
        /// Module bytes and block number per entry; `None` is the stub.
        pub table: Vec<Option<(Arc<[u8]>, u32)>>,
        pub installs: usize,
        pub fail: Option<InstallError>,
    }
    impl MockHost {
        pub fn new(base: u32, slots: u32) -> Self {
            Self { base, table: vec![None; slots as usize], installs: 0, fail: None }
        }
        pub fn entry(&self, index: u32) -> Option<&(Arc<[u8]>, u32)> { self.table[(index - self.base) as usize].as_ref() }
    }
    impl BlockHost for MockHost {
        fn install(&mut self, module: &[u8], base: u32, count: u32) -> Result<(), InstallError> {
            if let Some(e) = &self.fail { return Err(e.clone()) }
            let bytes: Arc<[u8]> = module.into();
            for i in 0..count {
                let entry = &mut self.table[(base - self.base + i) as usize];
                assert!(entry.is_none(), "slot reused before it was released");
                *entry = Some((bytes.clone(), i));
            }
            self.installs += 1;
            Ok(())
        }
        fn release_range(&mut self, base: u32, count: u32) {
            for i in 0..count { assert!(self.table[(base - self.base + i) as usize].take().is_some()) }
        }
    }
    impl WasmHost for MockHost {
        fn instantiate(&mut self, module: &[u8]) -> Result<u32, String> {
            let index = self.base + self.table.len() as u32;
            self.table.push(None);
            self.install(module, index, 1).map(|()| index).map_err(|e| format!("{e:?}"))
        }
        fn release(&mut self, index: u32) { self.release_range(index, 1) }
    }
}

#[cfg(test)]
mod tests {
    use super::{mock::MockHost, *};
    use std::sync::atomic::AtomicBool;

    const BASE: u32 = 100;
    const CODE: u32 = DRAM_BASE + 0x4000;

    #[derive(Default)]
    struct Hooks { jumps_cleared: usize, forgotten: Vec<BlockKey>, demoted: usize }
    impl CpuHooks for Hooks {
        fn clear_jump_cache(&mut self) { self.jumps_cleared += 1 }
        fn forget_block(&mut self, key: &BlockKey) { self.forgotten.push(*key) }
        fn demote_code_pages(&mut self, _: &CodeCache) { self.demoted += 1 }
    }
    struct Cpu0 { view: CpuView, host: MockHost, hooks: Hooks }
    impl Cpu0 {
        fn new(cache: &CodeCache, cpu: usize) -> Self {
            Self {
                view: CpuView::attach(cache, cpu, BASE).unwrap(),
                host: MockHost::new(BASE, cache.config.slots), hooks: Hooks::default(),
            }
        }
        fn lookup(&mut self, c: &CodeCache, key: BlockKey) -> Option<u32> {
            self.view.lookup(c, &mut self.host, &mut self.hooks, key)
        }
        fn checkpoint(&mut self, c: &CodeCache) { self.view.checkpoint(c, &mut self.host, &mut self.hooks) }
        fn heat(&mut self, c: &CodeCache, key: BlockKey) {
            for _ in 0..c.config.hot << MAX_PENALTY { self.lookup(c, key); }
        }
        /// "Executes" a table entry: the module bytes hold the first code word of each block.
        fn run(&self, index: u32) -> Option<u32> {
            self.host.entry(index).map(|(m, i)| u32::from_le_bytes(m[*i as usize * 4..][..4].try_into().unwrap()))
        }
    }
    fn key(pa: u32) -> BlockKey { BlockKey { pa, va: pa - DRAM_BASE + 0x10_0000, flags: 1 } }
    fn exit_to(pa: u32) -> Option<Exit> { Some(Exit { va: key(pa).va, flags: 1 }) }
    fn setup(config: Config) -> (CodeCache, Ram) {
        let ram = Ram::new(0x10_0000);
        (CodeCache::new(config, ram.size()), ram)
    }
    fn small() -> Config { Config { slots: 64, budget: 1 << 30, hot: 2 } }

    /// Compiles jobs as 16-byte blocks. `exits` gives each block's targets.
    fn compile(c: &CodeCache, ram: &Ram, jobs: Vec<Job>, exits: impl Fn(u32) -> Vec<u32>, pad: usize) -> usize {
        if jobs.is_empty() { return 0 }
        let Some(r) = c.reserve(jobs.len() as u32) else { c.requeue(jobs); return 0 };
        let mut wasm = Vec::new();
        let blocks = jobs.into_iter().map(|job| {
            let at = job.entry();
            wasm.extend_from_slice(&job.page[at..at + 4]);
            let mut links = [None; LINKS];
            for (l, pa) in links.iter_mut().zip(exits(job.key.pa)) { *l = exit_to(pa) }
            NewBlock { job, start: at as u32, end: at as u32 + 16, exits: links }
        }).collect();
        wasm.resize(wasm.len() + pad, 0);
        c.publish(ram, r, blocks, wasm)
    }
    fn build(c: &CodeCache, ram: &Ram, cpu: &mut Cpu0, pas: &[u32], exits: impl Fn(u32) -> Vec<u32>) {
        for &pa in pas { cpu.heat(c, key(pa)) }
        cpu.checkpoint(c);
        assert_eq!(compile(c, ram, c.take_batch(ram, 1, 64), exits, 0), pas.len());
    }
    fn store(c: &CodeCache, ram: &Ram, pa: u32, v: u32) { assert!(ram.write_u32(pa, v)); c.note_write(ram, pa, 4); }
    fn link(c: &CodeCache, index: u32, l: usize) -> u32 { c.cell(index - BASE, l).load(SeqCst) }

    #[test]
    fn cold_blocks_stay_interpreted_and_hot_ones_are_queued_once() {
        let (c, ram) = setup(Config { hot: 5, ..small() });
        let mut cpu = Cpu0::new(&c, 0);
        for _ in 0..4 { assert_eq!(cpu.lookup(&c, key(CODE)), None) }
        assert_eq!(c.stats().queued, 0);
        for _ in 0..40 { assert_eq!(cpu.lookup(&c, key(CODE)), None) }
        assert_eq!(c.stats().queued, 1);
        assert!(c.is_code_page(CODE) && !c.is_code_page(CODE + PAGE));
        assert!(c.take_batch(&ram, 2, 8).is_empty());
        assert_eq!(compile(&c, &ram, c.take_batch(&ram, 1, 8), |_| vec![], 0), 1);
        assert!(cpu.lookup(&c, key(CODE)).is_some());
        assert_eq!(cpu.lookup(&c, BlockKey { flags: 0, ..key(CODE) }), None);
        assert_eq!(cpu.lookup(&c, key(DRAM_BASE + 0x100_0000)), None);
    }

    #[test]
    fn colliding_cold_blocks_still_become_hot() {
        let (c, _ram) = setup(Config { hot: 8, ..small() });
        let mut cpu = Cpu0::new(&c, 0);
        let (a, b) = (key(CODE), key(CODE + 0x4000 + 2));
        let b = BlockKey { pa: (0..).map(|i| b.pa + 2 * i).find(|&pa| front_index(&key(pa)) == front_index(&a)).unwrap(), ..b };
        for _ in 0..64 { cpu.lookup(&c, a); cpu.lookup(&c, b); }
        assert_eq!(c.stats().queued, 2);
    }

    #[test]
    fn a_job_waits_until_every_running_cpu_dropped_its_fast_writes() {
        let (c, ram) = setup(small());
        let (mut a, mut b) = (Cpu0::new(&c, 0), Cpu0::new(&c, 1));
        b.checkpoint(&c);
        let demoted = b.hooks.demoted;
        a.heat(&c, key(CODE));
        a.checkpoint(&c);
        assert!(c.take_batch(&ram, 1, 8).is_empty());
        b.checkpoint(&c);
        assert_eq!(b.hooks.demoted, demoted + 1);
        assert_eq!(c.take_batch(&ram, 1, 8).len(), 1);
        // A sleeping CPU does not hold up the others, and catches up when it wakes.
        b.view.park(&c, &mut b.host, &mut b.hooks);
        a.heat(&c, key(CODE + PAGE));
        a.checkpoint(&c);
        assert_eq!(c.take_batch(&ram, 1, 8).len(), 1);
        b.view.unpark(&c, &mut b.host, &mut b.hooks);
        assert_eq!(b.hooks.demoted, demoted + 2);
    }

    #[test]
    fn invalidating_a_chained_block_unlinks_it_everywhere() {
        let (c, ram) = setup(small());
        let mut cpu = Cpu0::new(&c, 0);
        let (a, b, d) = (CODE, CODE + 0x40, CODE + 0x80);
        let exits = move |pa| if pa == b { vec![a, b] } else { vec![b, a] };
        build(&c, &ram, &mut cpu, &[a, b, d], exits);
        let [ia, ib, id] = [a, b, d].map(|pa| cpu.lookup(&c, key(pa)).unwrap());
        assert_eq!([link(&c, ia, 0), link(&c, ia, 1), link(&c, ib, 0), link(&c, ib, 1)], [ib, ia, ia, ib]);
        assert_eq!([link(&c, id, 0), link(&c, id, 1)], [ib, ia]);
        store(&c, &ram, b + 4, 7);
        assert_eq!([link(&c, ia, 0), link(&c, ia, 1), link(&c, ib, 0), link(&c, ib, 1)], [0, ia, 0, 0]);
        assert_eq!([link(&c, id, 0), link(&c, id, 1)], [0, ia]);
        assert_eq!(cpu.lookup(&c, key(b)), None);
        assert_eq!(cpu.lookup(&c, key(a)), Some(ia));
        build(&c, &ram, &mut cpu, &[b], exits);
        let new = cpu.lookup(&c, key(b)).unwrap();
        assert_ne!(new, ib);
        assert_eq!([link(&c, ia, 0), link(&c, id, 0), link(&c, new, 0), link(&c, new, 1)], [new, new, ia, new]);
    }

    #[test]
    fn cross_page_exits_are_never_linked() {
        let (c, ram) = setup(small());
        let mut cpu = Cpu0::new(&c, 0);
        build(&c, &ram, &mut cpu, &[CODE, CODE + PAGE], |pa| vec![pa ^ PAGE]);
        let index = cpu.lookup(&c, key(CODE)).unwrap();
        assert_eq!(link(&c, index, 0), 0);
    }

    #[test]
    fn self_modifying_code_is_recompiled_and_backs_off() {
        let (c, ram) = setup(small());
        let mut cpu = Cpu0::new(&c, 0);
        for v in 1..=4 {
            store(&c, &ram, CODE, v);
            assert_eq!(cpu.lookup(&c, key(CODE)), None);
            build(&c, &ram, &mut cpu, &[CODE], |_| vec![]);
            let index = cpu.lookup(&c, key(CODE)).unwrap();
            assert_eq!(cpu.run(index), Some(v));
        }
        assert_eq!(c.penalty[4].load(Relaxed), 3);
        // Data next to the code, and a store of the same value, leave the block alone.
        store(&c, &ram, CODE + 0x400, 9);
        store(&c, &ram, CODE, 4);
        assert!(cpu.lookup(&c, key(CODE)).is_some());
        store(&c, &ram, CODE, 5);
        assert!(!c.is_code_page(CODE));
    }

    #[test]
    fn a_write_between_snapshot_and_publication_drops_the_block() {
        let (c, ram) = setup(small());
        let mut cpu = Cpu0::new(&c, 0);
        cpu.heat(&c, key(CODE));
        cpu.checkpoint(&c);
        let jobs = c.take_batch(&ram, 1, 1);
        store(&c, &ram, CODE + 8, 1);
        assert_eq!(compile(&c, &ram, jobs, |_| vec![], 0), 0);
        assert_eq!(cpu.lookup(&c, key(CODE)), None);
        assert_eq!((c.stats().stale, c.stats().live_blocks), (1, 0));
        assert_eq!(c.lock().free, [(0, 64)]);
    }

    #[test]
    fn dma_and_cache_maintenance_find_changed_code() {
        for op in [None, Some(Maintenance::IcacheAll), Some(Maintenance::IcacheMva(0))] {
            let (c, ram) = setup(small());
            let mut cpu = Cpu0::new(&c, 0);
            let keep = CODE + 3 * PAGE;
            build(&c, &ram, &mut cpu, &[CODE + PAGE, keep], |_| vec![]);
            assert!(ram.write(CODE + 0x800, &[0xee; PAGE as usize]));
            match op {
                None => { c.note_write(&ram, CODE + 0x800, PAGE); }
                Some(op) => c.maintain(&ram, op, Some(CODE + PAGE + 12)),
            }
            assert_eq!(cpu.lookup(&c, key(CODE + PAGE)), None, "{op:?}");
            assert!(cpu.lookup(&c, key(keep)).is_some());
        }
        let (c, ram) = setup(small());
        c.note_write(&ram, u32::MAX - 2, u32::MAX);
        c.note_write(&ram, 0, u32::MAX);
        c.note_write(&ram, CODE, 0);
    }

    /// The first CPU to come takes the note that a device has written. The other must not go on
    /// before the blocks are compared.
    #[test]
    fn simultaneous_invalidations_both_wait_for_the_comparison() {
        const BLOCKS: u32 = 48;
        let (c, ram) = setup(Config { slots: 1024, ..small() });
        let mut cpu = Cpu0::new(&c, 0);
        let pas: Vec<u32> = (0..BLOCKS).map(|i| CODE + i * PAGE).collect();
        for round in 1..=300 {
            build(&c, &ram, &mut cpu, &pas, |_| vec![]);
            for &pa in &pas { assert!(ram.write_u32(pa, round)) }
            let ready = AtomicU32::new(0);
            std::thread::scope(|s| for _ in 0..CPUS {
                s.spawn(|| {
                    ready.fetch_add(1, SeqCst);
                    while ready.load(SeqCst) != CPUS as u32 { std::hint::spin_loop() }
                    c.maintain(&ram, Maintenance::IcacheAll, None);
                    assert_eq!(c.stats().live_blocks, 0, "round {round}");
                });
            });
        }
    }

    #[test]
    fn every_cpu_forgets_the_jumps_of_a_removed_block() {
        let (c, ram) = setup(small());
        let (mut a, mut b) = (Cpu0::new(&c, 0), Cpu0::new(&c, 1));
        b.checkpoint(&c);
        a.heat(&c, key(CODE));
        a.checkpoint(&c);
        b.checkpoint(&c);
        assert_eq!(compile(&c, &ram, c.take_batch(&ram, 1, 1), |_| vec![], 0), 1);
        store(&c, &ram, CODE, 1);
        for cpu in [&mut a, &mut b] {
            cpu.checkpoint(&c);
            assert_eq!((cpu.hooks.jumps_cleared, &cpu.hooks.forgotten[..]), (1, &[key(CODE)][..]));
        }
    }

    #[test]
    fn eviction_respects_both_limits_and_prefers_unused_modules() {
        let budget = 8 * footprint(1, 1000);
        let (c, ram) = setup(Config { budget, ..small() });
        let mut cpu = Cpu0::new(&c, 0);
        let hot = CODE;
        for i in 0..200u32 {
            let pa = CODE + i * 0x40;
            cpu.heat(&c, key(pa));
            cpu.checkpoint(&c);
            compile(&c, &ram, c.take_batch(&ram, 1, 4), |_| vec![], 996);
            assert!(cpu.lookup(&c, key(pa)).is_some());
            assert!(cpu.lookup(&c, key(hot)).is_some(), "the busy block was evicted at {i}");
            assert!(c.stats().live_footprint <= budget);
        }
        assert_eq!(c.hot.load(Relaxed), c.config.hot * FULL_HOT);
        let s = c.stats();
        assert!(s.evicted_modules > 150 && s.live_blocks == s.live_modules, "{s:?}");
        cpu.checkpoint(&c);
        let filled = cpu.host.table.iter().filter(|e| e.is_some()).count();
        assert_eq!(filled, c.stats().live_modules);
        assert_eq!(c.stats().retired_footprint, 0);
    }

    #[test]
    fn a_cut_off_block_is_linked_again_when_the_dispatcher_finds_it() {
        let (c, ram) = setup(small());
        let mut cpu = Cpu0::new(&c, 0);
        let (a, b) = (CODE, CODE + 0x40);
        build(&c, &ram, &mut cpu, &[a, b], move |pa| if pa == a { vec![b] } else { vec![a, b] });
        let [ia, ib] = [a, b].map(|pa| cpu.lookup(&c, key(pa)).unwrap());
        let links = || [link(&c, ia, 0), link(&c, ib, 0), link(&c, ib, 1)];
        assert_eq!(links(), [ib, ia, ib]);
        cpu.hooks.forgotten.clear();
        { let mut g = c.lock(); let id = g.active[0]; c.cut_off(&mut g, id) }
        assert_eq!(links(), [0, 0, 0]);
        cpu.checkpoint(&c);
        assert_eq!(cpu.hooks.forgotten.len(), 2);
        assert_eq!(cpu.lookup(&c, key(b)), Some(ib));
        assert_eq!(links(), [ib, 0, ib]);
        assert_eq!(cpu.lookup(&c, key(a)), Some(ia));
        assert_eq!(links(), [ib, ia, ib]);
        assert_eq!(c.stats().live_blocks, 2);
    }

    #[test]
    fn a_full_table_does_not_wait_for_a_cpu_that_is_busy() {
        let (c, ram) = setup(Config { slots: 32, ..small() });
        let mut cpu = Cpu0::new(&c, 0);
        // Runs a long stretch of generated code, so nothing it could use comes back.
        let mut busy = Cpu0::new(&c, 1);
        busy.checkpoint(&c);
        for i in 0..200u32 {
            let pa = CODE + i % 64 * 0x40;
            cpu.heat(&c, key(pa));
            cpu.checkpoint(&c);
            if i < 16 { busy.checkpoint(&c) }
            compile(&c, &ram, c.take_batch(&ram, 1, 4), |_| vec![], 0);
            cpu.lookup(&c, key(pa));
            // Dead blocks that were in use when they died.
            if i % 3 == 0 { store(&c, &ram, pa, i + 1) }
        }
        let g = c.lock();
        let live: u32 = g.modules.values().map(|m| m.count).sum();
        assert_eq!(g.live_slots, live);
        assert!(live <= 28 && !g.retired.is_empty());
        drop(g);
        busy.checkpoint(&c);
        cpu.checkpoint(&c);
        c.reclaim(&mut c.lock());
        assert!(c.lock().retired.is_empty());
    }

    #[test]
    fn asking_again_for_slots_does_not_empty_the_cache() {
        let (c, ram) = setup(Config { slots: 32, ..small() });
        let (mut cpu, mut busy) = (Cpu0::new(&c, 0), Cpu0::new(&c, 1));
        busy.checkpoint(&c);
        for i in 0..28 {
            cpu.heat(&c, key(CODE + i * 0x40));
            cpu.checkpoint(&c);
            busy.checkpoint(&c);
            assert_eq!(compile(&c, &ram, c.take_batch(&ram, 1, 1), |_| vec![], 0), 1);
        }
        let before = c.stats().live_blocks;
        for _ in 0..10 { assert_eq!(c.reserve(20), None) }
        assert!(c.stats().live_blocks * 3 >= before, "{} of {before} left", c.stats().live_blocks);
        busy.checkpoint(&c);
        cpu.checkpoint(&c);
        assert!((0..10).find_map(|_| c.reserve(8)).is_some());
    }

    #[test]
    fn slots_are_not_reused_while_another_cpu_may_run_them() {
        let (c, ram) = setup(Config { slots: 1, ..small() });
        let (mut a, mut b) = (Cpu0::new(&c, 0), Cpu0::new(&c, 1));
        b.checkpoint(&c);
        a.heat(&c, key(CODE));
        a.checkpoint(&c);
        b.checkpoint(&c);
        assert_eq!(compile(&c, &ram, c.take_batch(&ram, 1, 1), |_| vec![], 0), 1);
        let index = b.lookup(&c, key(CODE)).unwrap();
        store(&c, &ram, CODE, 5);
        a.checkpoint(&c);
        assert_eq!(c.reserve(1), None);
        assert_eq!(b.run(index), Some(0));
        b.checkpoint(&c);
        assert_eq!(b.run(index), None);
        let r = c.reserve(1).unwrap();
        c.cancel(r);
    }

    #[test]
    fn a_module_that_fails_to_install_is_interpreted() {
        let (c, ram) = setup(small());
        let mut cpu = Cpu0::new(&c, 0);
        build(&c, &ram, &mut cpu, &[CODE], |_| vec![]);
        cpu.host.fail = Some(InstallError::Invalid("bad".into()));
        assert_eq!(cpu.lookup(&c, key(CODE)), None);
        assert!(matches!(cpu.view.take_error(), Some(InstallError::Invalid(_))));
        cpu.heat(&c, key(CODE));
        assert_eq!((c.stats().queued, c.stats().live_blocks), (0, 0));
    }

    /// Two CPUs run, chain and compile the same blocks while both rewrite them. After a thread has
    /// seen that version `v` was written, it must never enter code compiled from an older version.
    #[test]
    fn concurrent_invalidation_never_exposes_old_code() {
        // Room for fewer blocks than are in use: limited by footprint, and by slots alone.
        rewrite_on_two_cpus(Config { slots: 96, budget: 6 * footprint(3, 212), hot: 1 });
        rewrite_on_two_cpus(Config { slots: 24, budget: 1 << 30, hot: 1 });
    }
    fn rewrite_on_two_cpus(config: Config) {
        let (c, ram) = setup(config);
        const BLOCKS: u32 = 32;
        let block = |i: u32| CODE + i / 4 * PAGE + i % 4 * 0x40;
        let seen: [AtomicU32; BLOCKS as usize] = Default::default();
        let (done, ran) = (AtomicBool::new(false), AtomicU32::new(0));
        std::thread::scope(|s| {
            for cpu in 0..2u32 {
                let (c, ram, seen, done, ran) = (&c, &ram, &seen, &done, &ran);
                s.spawn(move || {
                    let mut me = Cpu0::new(c, cpu as usize);
                    let mut rng = 0x1234_5678 + cpu;
                    for step in 0..60_000u32 {
                        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                        let i = rng % BLOCKS;
                        // Each CPU writes its own half, so versions of a block only grow.
                        if rng >> 8 & 127 == 0 && i % 2 == cpu {
                            let v = seen[i as usize].load(Relaxed) + 1;
                            store(c, ram, block(i), v);
                            seen[i as usize].store(v, Release);
                        }
                        let least = seen[i as usize].load(Acquire);
                        if let Some(index) = me.lookup(c, key(block(i))) {
                            let version = me.run(index).expect("lookup returned the stub");
                            assert!(version >= least, "block {i}: ran {version}, {least} was written");
                            ran.fetch_add(1, Relaxed);
                            // Follow a link as generated code does; the stub is a legal target.
                            let next = i / 4 * 4 + (i + 1) % 4;
                            let least = seen[next as usize].load(Acquire);
                            let to = link(c, index, 0);
                            if to != 0 && let Some(version) = me.run(to) { assert!(version >= least) }
                        }
                        if step % 16 == 0 {
                            compile(c, ram, c.take_batch(ram, 1, 3), |pa| vec![pa & !0xff | (pa + 0x40) & 0xff], 200);
                        }
                        if step % 1000 == 999 {
                            me.view.park(c, &mut me.host, &mut me.hooks);
                            std::thread::yield_now();
                            me.view.unpark(c, &mut me.host, &mut me.hooks);
                        }
                    }
                    if done.swap(true, SeqCst) { assert!(ran.load(Relaxed) > 1000) }
                    me.view.detach(c, &mut me.host);
                    assert!(me.host.table.iter().all(|e| e.is_none()));
                });
            }
        });
        // Nothing leaked: killing everything returns every slot.
        for i in 0..BLOCKS { store(&c, &ram, block(i), u32::MAX) }
        let s = c.stats();
        assert_eq!((s.live_blocks, s.live_modules, s.live_bytes), (0, 0, 0));
        c.reclaim(&mut c.lock());
        assert_eq!(c.lock().free, [(0, config.slots)]);
        assert!(s.published > 100 && s.killed > 100 && s.evicted_modules > 10, "{s:?}");
    }
}
