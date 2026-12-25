//! The machine: physical bus, clock, two CPU cores and the device loop.
//!
//! Threads: each core is driven by [`Machine::run`] from its own thread, the devices by
//! [`Machine::run_devices`] and [`Machine::wait_devices`]. [`Machine::run_lockstep`] drives
//! everything from one thread, reproducibly.
//!
//! Everything that must stop a core goes through its `attention` word, which is checked before
//! every instruction. Cross-thread handshakes use sequentially consistent accesses: a waker
//! publishes its request and then looks whether the core sleeps, the core announces its sleep and
//! then looks for requests, so one of the two always sees the other.
use crate::bus::{Ctx, DRAM_BASE, DRAM_SIZE, Device, IRQ_COUNT, IrqLines, Ram, Size};
use crate::cpu::state::{CPSR_F, CPSR_I};
use crate::cpu::mmu::Vm;
use crate::cpu::{Access, CpuState, Maintenance, Memory, Trap, arm, cp15, exception, mmu, thumb};
use crate::dev::cdma::{self, Cdma};
use crate::dev::dart::{self, Dart, DartPort};
use crate::dev::display::{self, BootFramebuffer, Display, Dsi, PixelFormat};
use crate::dev::ehci::Ehci;
use crate::dev::gpio::{self, Gpio, Pads};
use crate::dev::hdq::HdqGauge;
use crate::dev::i2c::I2c;
use crate::dev::iop::{FLASH_COMMAND_SIZE, FlashEndpoint, Iop};
use crate::dev::jpeg::Jpeg;
use crate::dev::nand::{self, Nand};
use crate::dev::pmu::{self, Pmu};
use crate::dev::multitouch::Multitouch;
pub use crate::dev::multitouch::Phase as TouchPhase;
use crate::dev::scaler::{Format, Image, Scaler};
use crate::dev::sensors::{self, Sensors};
use crate::dev::sha::{self, Sha};
use crate::dev::spi::{self, Spi};
use crate::dev::uart::{self, Pacing, Uart};
use crate::dev::usb_disk::UsbDisk;
use crate::dev::usb_net::{Cable, UsbNet};
use crate::dev::usb_phy::{self, Ohci, UsbDevCtrl, UsbRegs};
use crate::dev::{aic, audio, pmgr, wdt};
use crate::gpu::HVC_GLES;
use crate::gpu::protocol::{self, Gl, Park};
use crate::jit::cache::{self, BlockHost, CodeCache, CpuHooks, CpuView, InstallError, NewBlock};
use crate::jit::emit::{self, JitCpu};
use crate::jit::{BlockExit, BlockKey, translate};
use crate::storage::{IoError, ReadAt, WriteAt};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering::Relaxed, Ordering::SeqCst, fence};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

mod shadow;
pub const CORES: usize = 2;
/// The call with which the program from guest/firstboot says that it waits for `Machine::shut_down`.
const HVC_STOP: u32 = 0x4e43;
/// What the guest gets to switch itself off after `Machine::shut_down`; then the host may stop it.
pub const SHUT_DOWN_TIME: Duration = Duration::from_secs(15);

/// Guest time never advances by more than this between two looks at the host clock, so a stalled
/// host slows the guest down instead of confronting it with a burst of expired timers.
const MAX_STEP_NS: u64 = 25_000_000;
/// Longest single sleep. Must stay below `MAX_STEP_NS`, or idle time would be lost.
const MAX_SLEEP_NS: u64 = 10_000_000;
/// Instructions between two looks at the clock.
const POLL: u32 = 1024;
/// The same with translated code.
const JIT_POLL: u32 = 8192;
/// Lockstep mode: instructions per core and round, and guest speed in instructions per tick.
const QUANTUM: u64 = 512;
const INSTRUCTIONS_PER_TICK: u64 = 16;

/// The kernel copies its reset vector (0x80003000) to the first DRAM page, which the SoC also shows
/// at physical address 0. That code is position independent, picks its core from MPIDR and jumps to
/// the handler `cpu_start` registered.
const RESET_VECTOR: u32 = DRAM_BASE;
/// PMGR registers written by `enable_core` (AppleS5L8950X kext, 0x8114e090); bit n is core n.
/// Power-up writes 0x3f101214 and then this one.
const PMGR_CORE_ON: u32 = 0x3f10_1220;
const PMGR_CORE_OFF: u32 = 0x3f10_1210;

// Bits of a core's attention word. FIQ and IRQ sit at the CPSR bits that mask them.
const FIQ: u32 = CPSR_F;
const IRQ: u32 = CPSR_I;
/// The virtual timer is due. Masked by CPSR.I like IRQ.
const TIMER: u32 = CPSR_I << 1;
/// TLB or instruction-cache entries were removed; cached translations must be dropped.
const MAIL: u32 = 1 << 9;
/// This core broadcast maintenance and must wait for the others.
const SYNC: u32 = 1 << 10;
const STOP: u32 = 1 << 11;
const START: u32 = 1 << 12;
/// Checking the jump cache for more pages than this costs more than filling it again.
const MAX_DROPS: usize = 32;
/// Not a page address.
const ALL_PAGES: u32 = 1;
/// What ends WFI even when masked.
const WAKE: u32 = FIQ | IRQ | TIMER | START | STOP;

/// Where guest time comes from.
pub enum Clock {
    /// Advances with executed instructions; only for `run_lockstep`.
    Virtual,
    /// Monotonic nanoseconds, common to all threads.
    Host(Box<dyn Fn() -> u64 + Send + Sync>),
}

pub struct Config {
    /// A non-zero multiple of 4.
    pub ram_size: u32,
    pub clock: Clock,
    /// The USB root disk.
    pub disk: Option<Arc<dyn WriteAt>>,
    /// Plugs in a USB Ethernet adapter; the host has the other end of its cable.
    pub network: Option<Arc<Cable>>,
    /// Backing store of the flash behind the IOP, at least `nand::STORE_BYTES`. Without one the
    /// flash starts blank and is forgotten.
    pub nand: Option<Arc<dyn WriteAt>>,
    /// Calendar time at the start.
    pub unix_time: u32,
    /// Unique chip number; the same as in `boot::Config`.
    pub ecid: u64,
    /// Turns the OpenGL ES bridge on; tells how a core's thread waits for the GPU worker.
    pub gl: Option<Box<dyn Park>>,
    /// Set when the cores run with a `BlockEngine`.
    pub jit: Option<cache::Config>,
    /// Checks every run of translated code against the interpreter; see `Machine::divergence`. Slow,
    /// and only for `run_lockstep_with`.
    pub shadow: bool,
}
impl Default for Config {
    fn default() -> Self { Self { ram_size: DRAM_SIZE, clock: Clock::Virtual, disk: None, network: None, nand: None, unix_time: 0, ecid: 0, gl: None, jit: None, shadow: false } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunExit {
    /// The budget is used up.
    Budget,
    /// The core sleeps or is switched off. From `run_lockstep`: nothing can wake the machine.
    Idle,
    /// `stop` was called.
    Stopped,
    /// The machine reset or switched itself off; see `reset_reason`.
    Reset,
}

pub enum HypercallResult {
    Done,
    /// Execute the same HVC again after a short wait; interrupts are taken in between.
    Retry,
}
/// The guest-to-host call. It may sleep: other cores do not wait for the calling one meanwhile, so
/// a handler must not keep translations across a sleep. A returned `Trap::Fault` is taken by the
/// guest at the HVC, which is executed again afterwards, so handlers may fault on arguments that
/// are paged out.
pub trait Hypercall: Send + Sync {
    /// `Trap::Undefined` for numbers that do not exist.
    fn call(&self, ctx: &Ctx, cpu: &mut CpuState, number: u32) -> Result<HypercallResult, Trap>;
}
/// The OpenGL ES bridge as a hypercall.
struct GlCalls(Arc<Gl>);
impl Hypercall for GlCalls {
    fn call(&self, ctx: &Ctx, cpu: &mut CpuState, number: u32) -> Result<HypercallResult, Trap> {
        if number != HVC_GLES { return Err(Trap::Undefined) }
        cpu.r[0] = self.0.call(cpu, ctx.ram, cpu.r[0], cpu.r[1], cpu.r[2]).map_err(Trap::Fault)?;
        Ok(HypercallResult::Done)
    }
}

/// Executes translated code on behalf of one core, on that core's thread. Either every core runs
/// with an engine on [`Machine::code`] or none does. [`JitEngine`] is the real one.
pub trait BlockEngine {
    /// Called with `cpu.next_pc` somewhere control flow arrives. Runs about `budget` instructions
    /// and returns how many. `Next` means that the budget is used up or `CoreMemory::interrupted`;
    /// `Interpret` that the interpreter must execute the next instruction.
    fn run(&mut self, cpu: &mut CpuState, mem: &mut CoreMemory, budget: u32) -> (u32, BlockExit);
    /// The thread is about to sleep, or has woken up.
    fn park(&mut self, cpu: &mut CpuState, mem: &mut CoreMemory);
    fn unpark(&mut self, cpu: &mut CpuState, mem: &mut CoreMemory);
}

// ---- Clock ----

struct GuestClock {
    source: Clock,
    /// Host time last seen and host time that is not passed on, both in ns. `version` is odd while
    /// the pair changes.
    seen: AtomicU64,
    lost: AtomicU64,
    version: AtomicU32,
    writer: Mutex<()>,
    /// Ticks of the virtual clock.
    ticks: AtomicU64,
}
impl GuestClock {
    fn new(source: Clock) -> Self {
        let start = match &source { Clock::Host(host) => host(), Clock::Virtual => 0 };
        Self {
            source, seen: AtomicU64::new(start), lost: AtomicU64::new(start), version: AtomicU32::new(0),
            writer: Mutex::new(()), ticks: AtomicU64::new(0),
        }
    }
    fn now(&self) -> u64 {
        let Clock::Host(host) = &self.source else { return self.ticks.load(Relaxed) };
        let host = host();
        loop {
            let version = self.version.load(SeqCst);
            let (seen, lost) = (self.seen.load(SeqCst), self.lost.load(SeqCst));
            if version & 1 != 0 || self.version.load(SeqCst) != version { std::hint::spin_loop(); continue }
            if host <= seen.saturating_add(MAX_STEP_NS) {
                if host > seen + MAX_STEP_NS / 32 { self.seen.fetch_max(host, SeqCst); }
                return to_ticks(host.max(seen) - lost);
            }
            let _writer = lock(&self.writer);
            if self.version.load(SeqCst) != version { continue }
            self.version.store(version.wrapping_add(1), SeqCst);
            let seen = self.seen.swap(host, SeqCst);
            self.lost.fetch_add(host.saturating_sub(seen).saturating_sub(MAX_STEP_NS), SeqCst);
            self.version.store(version.wrapping_add(2), SeqCst);
        }
    }
}
fn to_ticks(ns: u64) -> u64 { ns.saturating_mul(3) / 125 }
fn to_ns(ticks: u64) -> u64 { ticks.saturating_mul(125) / 3 }

/// A panic in one device must not take the lock, and with it the whole machine, down.
fn lock<T: ?Sized>(m: &Mutex<T>) -> MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }

// ---- Bus ----

struct Slot {
    name: &'static str,
    device: Arc<Mutex<dyn Device>>,
    /// Copy of `Device::deadline`, `u64::MAX` for none. Written with the device locked.
    deadline: AtomicU64,
}
/// Physical addresses `first..=last` belong to `slot`; the device sees `pa - base`.
struct Region { first: u32, last: u32, base: u32, slot: usize }

/// Physical address, length, and the device offset of its first byte.
pub type Window = (u32, u32, u32);

#[derive(Default)]
struct Bus {
    slots: Vec<Slot>,
    /// Sorted and without overlap.
    regions: Vec<Region>,
    unmapped: Mutex<BTreeSet<(u32, bool)>>,
    notes: Vec<Note>,
}
type Note = (&'static str, Box<dyn Fn() -> Vec<u32> + Send + Sync>);
/// Distinct unmapped registers remembered for diagnostics.
const MAX_UNMAPPED: usize = 4096;

impl Bus {
    /// `unmodelled` lists the offsets the guest used that have no behaviour in the device.
    fn add<T: Device + 'static>(&mut self, name: &'static str, device: T, windows: &[Window], unmodelled: fn(&T) -> Vec<u32>) -> Handle<T> {
        let device = Arc::new(Mutex::new(device));
        let probed = device.clone();
        self.notes.push((name, Box::new(move || unmodelled(&lock(&probed)))));
        Handle { slot: self.attach(name, device.clone(), windows), device }
    }
    fn attach(&mut self, name: &'static str, device: Arc<Mutex<dyn Device>>, windows: &[Window]) -> usize {
        let slot = self.slots.len();
        let deadline = AtomicU64::new(lock(&device).deadline().unwrap_or(u64::MAX));
        self.slots.push(Slot { name, device, deadline });
        for &(first, len, offset) in windows {
            assert!(len != 0 && len - 1 <= u32::MAX - first, "{name}: bad window");
            let new = Region { first, last: first + (len - 1), base: first.wrapping_sub(offset), slot };
            let mut kept = Vec::with_capacity(self.regions.len() + 2);
            for r in self.regions.drain(..) {
                if r.first < new.first { kept.push(Region { last: r.last.min(new.first - 1), ..r }) }
                if r.last > new.last { kept.push(Region { first: r.first.max(new.last + 1), ..r }) }
            }
            kept.push(new);
            kept.sort_by_key(|r| r.first);
            self.regions = kept;
        }
        slot
    }
    /// Finds the device for an access that lies inside one region.
    fn find(&self, pa: u32, size: Size) -> Option<(usize, u32)> {
        let r = &self.regions[self.regions.partition_point(|r| r.first <= pa).checked_sub(1)?];
        (pa.checked_add(size as u32 - 1)? <= r.last && pa % size as u32 == 0).then(|| (r.slot, pa.wrapping_sub(r.base)))
    }
    fn log_unmapped(&self, pa: u32, write: bool) {
        let mut seen = lock(&self.unmapped);
        if seen.len() < MAX_UNMAPPED { seen.insert((pa, write)); }
    }
}

/// A device the machine also talks to directly, outside bus accesses.
struct Handle<T> { slot: usize, device: Arc<Mutex<T>> }

/// The host's end of the console UART. Every byte is visible to the host at once.
struct Console { output: Arc<Mutex<Vec<u8>>>, input: VecDeque<u8> }
/// Console output kept while the host does not fetch it; then the older half is dropped.
const MAX_OUTPUT: usize = 1 << 20;
impl uart::SerialPort for Console {
    fn send(&mut self, byte: u8) {
        let mut output = lock(&self.output);
        if output.len() >= MAX_OUTPUT { output.drain(..MAX_OUTPUT / 2); }
        output.push(byte);
    }
    fn ready(&self) -> bool { !self.input.is_empty() }
    fn receive(&mut self) -> Option<uart::Line> { self.input.pop_front().map(uart::Line::Byte) }
}

/// Single-wire link to the backlight driver. Words are sent at once, without an interrupt.
struct Dwi { regs: pmgr::Registers, host: Arc<sensors::Host> }
const DWI_BUSY: u32 = 0x10;
const DWI_BACKLIGHT: u32 = 0x14;
impl Device for Dwi {
    fn read(&mut self, ctx: &Ctx, offset: u32, size: Size) -> u32 {
        let value = self.regs.read(ctx, offset, size);
        if offset == DWI_BUSY { value & !1 } else { value }
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        self.regs.write(ctx, offset, size, value);
        if offset == DWI_BACKLIGHT && size == Size::Word { self.host.set_backlight_word(value) }
    }
}

/// A scaler whose surfaces may have been drawn by the GPU: a job waits until its source has been
/// written back to memory, and the surfaces learn of the pixels it wrote.
struct CoherentScaler { scaler: Scaler, read: DartPort, write: DartPort, gl: Option<Arc<Gl>>, retry_at: u64 }
/// 50 us.
const FLUSH_POLL: u64 = 1200;
/// Calls `f` for every 4 KiB page of an image, as far as it is mapped.
fn image_pages(image: &Image, port: &DartPort, ctx: &Ctx, write: bool, mut f: impl FnMut(u32)) {
    let (sub_x, sub_y) = image.format.subsampling();
    let chroma = image.format.is_yuv() && image.format != Format::Yuyv;
    for i in 0..1 + usize::from(chroma) {
        let (plane, (x, y)) = (&image.planes[i], image.origin[i]);
        let (width, rows, bytes) = if i == 0 { (image.width, image.height, image.format.bytes()) }
            else { (image.width.div_ceil(sub_x), image.height.div_ceil(sub_y), 2) };
        let (x, y, stride) = (u64::from(x), u64::from(y), u64::from(plane.stride));
        let end = y + u64::from(rows);
        // Tiles are 256 bytes by 16 rows.
        let (first, last) = if plane.tiled { ((y & !15) * stride, end.next_multiple_of(16) * stride) }
            else { (y * stride + x * u64::from(bytes), (end - 1) * stride + (x + u64::from(width)) * u64::from(bytes)) };
        let base = u64::from(plane.base);
        let (first, last) = ((base + first) >> 12, (base + last).min(1 << 32).div_ceil(0x1000));
        for page in first..last {
            if let Some(pa) = port.translate(ctx, (page << 12) as u32, write) { f(pa) }
        }
    }
}
impl Device for CoherentScaler {
    fn read(&mut self, ctx: &Ctx, offset: u32, size: Size) -> u32 { self.scaler.read(ctx, offset, size) }
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) { self.scaler.write(ctx, offset, size, value) }
    fn deadline(&self) -> Option<u64> { self.scaler.deadline().map(|d| d.max(self.retry_at)) }
    fn tick(&mut self, ctx: &Ctx) {
        let (Some(gl), Some(job)) = (&self.gl, self.scaler.job().copied()) else { return self.scaler.tick(ctx) };
        let mut ready = true;
        image_pages(&job.src, &self.read, ctx, false, |pa| ready &= gl.flush_for_device(pa, 0x1000));
        if !ready {
            self.retry_at = ctx.now + FLUSH_POLL;
            return;
        }
        self.scaler.tick(ctx);
        image_pages(&job.dst, &self.write, ctx, true, |pa| gl.surfaces().device_wrote(pa, 0x1000));
    }
}

/// The IOP's access to the flash; the machine keeps one for `flush_flash`.
struct Flash(Arc<Mutex<Nand>>);
impl FlashEndpoint for Flash {
    fn command(&mut self, ctx: &Ctx, cmd: &mut [u8; FLASH_COMMAND_SIZE]) { lock(&self.0).command(ctx, cmd) }
}

/// Flash contents that nobody keeps. Unwritten blocks read as zero and take no memory.
#[derive(Default)]
struct Volatile { blocks: Mutex<HashMap<u64, Box<[u8; VOLATILE_BLOCK]>>> }
const VOLATILE_BLOCK: usize = 4096;
impl Volatile {
    /// Calls `f` with the block number, the range in it and the range of the request, for each block.
    fn each(offset: u64, len: usize, mut f: impl FnMut(u64, Range<usize>, Range<usize>)) -> Result<(), IoError> {
        if offset.checked_add(len as u64).is_none_or(|end| end > nand::STORE_BYTES) { return Err(IoError::OutOfRange) }
        let mut done = 0;
        while done < len {
            let at = offset + done as u64;
            let start = (at % VOLATILE_BLOCK as u64) as usize;
            let n = (VOLATILE_BLOCK - start).min(len - done);
            f(at / VOLATILE_BLOCK as u64, start..start + n, done..done + n);
            done += n;
        }
        Ok(())
    }
}
impl ReadAt for Volatile {
    fn len(&self) -> u64 { nand::STORE_BYTES }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        let blocks = lock(&self.blocks);
        Self::each(offset, out.len(), |block, inside, at| match blocks.get(&block) {
            Some(b) => out[at].copy_from_slice(&b[inside]),
            None => out[at].fill(0),
        })
    }
}
impl WriteAt for Volatile {
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<(), IoError> {
        let mut blocks = lock(&self.blocks);
        Self::each(offset, data.len(), |block, inside, at| {
            blocks.entry(block).or_insert_with(|| Box::new([0; VOLATILE_BLOCK]))[inside].copy_from_slice(&data[at])
        })
    }
    fn flush(&self) -> Result<(), IoError> { Ok(()) }
}

// ---- Cores ----

struct Core {
    attention: AtomicU32,
    /// Set while the thread may use translations. A core that sleeps or waits for others clears it.
    in_guest: AtomicBool,
    asleep: AtomicBool,
    sleep: Mutex<()>,
    wake: Condvar,
    instructions: AtomicU64,
    /// Pages the TLB dropped one by one, whose addresses must leave the jump cache before generated
    /// code runs again; and how many there are.
    dropped: Mutex<Vec<u32>>,
    drops: AtomicU32,
    /// Not started yet or switched off.
    parked: AtomicBool,
    /// Switch off once in WFI.
    power_off: AtomicBool,
    /// Written when the core goes to sleep in WFI, for `stall_report`.
    nap: Mutex<Nap>,
    /// Whoever holds this lock owns `context.state`.
    local: Mutex<Local>,
    /// From `Box::into_raw`. The TLB and the attention word in it are shared.
    context: *mut JitCpu,
}
/// Where a core sleeps, since when, and when its timer is due.
#[derive(Clone, Copy, Default)]
struct Nap { pc: u32, lr: u32, cpsr: u32, since: u64, timer: Option<u64> }
struct Local {
    /// Inside WFI; kept across calls of `run`.
    waiting: bool,
}
// SAFETY: `context` points to a heap allocation this struct owns. Its TLB and attention word are
// atomics; everything else in it is only accessed through the guard of `local`.
unsafe impl Send for Core {}
unsafe impl Sync for Core {}
impl Drop for Core {
    // SAFETY: created by `Box::into_raw` in `new` and freed only here.
    fn drop(&mut self) { drop(unsafe { Box::from_raw(self.context) }) }
}
impl Core {
    fn new(id: usize) -> Self {
        Self {
            attention: AtomicU32::new(0), in_guest: AtomicBool::new(false), asleep: AtomicBool::new(false),
            sleep: Mutex::new(()), wake: Condvar::new(), instructions: AtomicU64::new(0),
            dropped: Mutex::default(), drops: AtomicU32::new(0),
            parked: AtomicBool::new(true), power_off: AtomicBool::new(false), nap: Mutex::default(), local: Mutex::new(Local { waiting: false }),
            context: Box::into_raw(JitCpu::new(id as u32)),
        }
    }
    /// Any thread may invalidate entries.
    // SAFETY: the allocation lives as long as `self`, and nobody makes a `&mut` to the TLB.
    fn tlb(&self) -> &mmu::Tlb { unsafe { &(*self.context).ctx.tlb } }
    /// The registers, borrowed from the lock that protects them.
    fn state<'a>(&'a self, _owner: &'a mut Local) -> &'a mut CpuState {
        // SAFETY: `_owner` comes from `self.local`, so this is the only reference to `state`.
        unsafe { &mut (*self.context).ctx.state }
    }
    fn reset(&self, local: &mut Local) {
        local.waiting = false;
        self.power_off.store(false, SeqCst);
        exception::reset(self.state(local));
        self.tlb().maintain(Maintenance::TlbAll);
    }
    fn has(&self, bits: u32) -> bool { self.attention.load(SeqCst) & bits != 0 }
    fn raise(&self, bits: u32) {
        self.attention.fetch_or(bits, SeqCst);
        // Makes translated code return, which then looks at the bits.
        // SAFETY: the word is atomic, and the allocation lives as long as `self`.
        unsafe { &(*self.context).attention }.store(1, SeqCst);
        if bits & WAKE != 0 && self.asleep.load(SeqCst) {
            drop(lock(&self.sleep));
            self.wake.notify_all();
        }
    }
    /// Tells the owner about a page the TLB dropped, before `raise(MAIL)`.
    fn drop_page(&self, op: Maintenance) {
        let (Maintenance::TlbMva(va) | Maintenance::TlbMvaAllAsid(va)) = op else { return };
        let mut list = lock(&self.dropped);
        // One marker for all pages if a sleeping core does not read its list.
        if list.len() == MAX_DROPS { list.clear(); list.push(ALL_PAGES) } else if list[..] != [ALL_PAGES] { list.push(va & !0xfff) }
        self.drops.store(list.len() as u32, SeqCst);
    }
    /// Clears `bits` and returns those that were set.
    fn take(&self, bits: u32) -> u32 { self.attention.fetch_and(!bits, SeqCst) & bits }
    /// Sleeps until one of `bits` is raised or `ns` have passed. Nobody has to wait for a sleeping
    /// core, because it looks at its attention word before the next instruction.
    fn sleep(&self, bits: u32, ns: u64) {
        self.in_guest.store(false, SeqCst);
        let guard = lock(&self.sleep);
        self.asleep.store(true, SeqCst);
        if !self.has(bits) { drop(self.wake.wait_timeout(guard, Duration::from_nanos(ns))) }
        self.asleep.store(false, SeqCst);
        self.in_guest.store(true, SeqCst);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetReason { Watchdog, Restart, PowerOff }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Home, Power, VolumeUp, VolumeDown,
    /// The switch at the side; "pressed" is silent.
    Ringer,
}

pub struct Machine {
    pub ram: Ram,
    pub irq: Arc<IrqLines>,
    clock: GuestClock,
    bus: Bus,
    cores: [Core; CORES],
    code: Option<CodeCache>,
    shadow: Option<Mutex<shadow::Shadow>>,
    console: Handle<Uart<Console>>,
    output: Arc<Mutex<Vec<u8>>>,
    ehci: Handle<Ehci>,
    iop: Handle<Iop>,
    flash: Arc<Mutex<Nand>>,
    display: Handle<Display>,
    dsi: Handle<Dsi>,
    pads: Arc<Pads>,
    pmu: Pmu,
    aic: Arc<aic::AicLines>,
    watchdog: Arc<wdt::ResetLine>,
    hypercall: Option<Box<dyn Hypercall>>,
    gl: Option<Arc<Gl>>,
    audio: Arc<audio::Output>,
    touch: Multitouch,
    sensors: Arc<sensors::Host>,
    stopping: AtomicBool,
    /// Set by `HVC_STOP`.
    can_shut_down: AtomicBool,
    /// Guest time at which the device thread looks at deadlines again; 0 while it runs.
    device_wake: AtomicU64,
    device_sleep: Mutex<()>,
    device_kick: Condvar,
}

/// `Machine::new` attaches the interrupt controller first; its window depends on the core.
const AIC_SLOT: usize = 0;
/// AIC registers for `stall_report`: one bit per interrupt, or one word where noted.
const AIC_TARGET: u32 = 0x3000;
const AIC_SOFT: u32 = 0x4000;
const AIC_MASK: u32 = 0x4100;
const AIC_LINES: u32 = 0x4200;
/// Per-CPU windows, 0x80 bytes each.
const AIC_WINDOWS: u32 = 0x5000;
const AIC_IPI: u32 = 0x08;
const AIC_IPI_MASK: u32 = 0x24;
/// AIC software interrupt with which the kernel rings the IOP.
const IOP_DOORBELL: usize = 3;
/// The device tree leaves this EHCI port free: always powered, no cable detection.
const DISK_PORT: usize = 3;
const NETWORK_PORT: usize = 5;
/// `lcd-panel-id` in the device tree that `boot` completes.
const PANEL_ID: u32 = 8;
/// Bus error reporting of arm-io (two blocks), the GPU and the DSI controller. Nothing raises
/// errors here.
const BUS_ERROR_BLOCKS: [Window; 4] = [
    (0x3fb0_0000, 0x1000, 0), (0x3fc0_0000, 0x1000, 0x1000), (0x3f10_b000, 0x1000, 0x2000), (0x3f11_0000, 0x1000, 0x3000),
];

fn boot_picture(base: u32) -> BootFramebuffer {
    BootFramebuffer { base, stride: display::PANEL_WIDTH * 4, format: PixelFormat::Bgra8888 }
}

impl Machine {
    /// Builds the board. Fails if the flash store cannot be read or holds something else.
    pub fn new(config: Config) -> Result<Self, IoError> {
        let ram = Ram::new(config.ram_size);
        let gl = config.gl.map(|park| Arc::new(Gl::new(&ram, protocol::RING_WORDS, park)));
        let mut bus = Bus::default();
        let irq: Arc<IrqLines> = Arc::default();

        let aic = aic::Aic::new();
        let aic_lines = aic.lines();
        bus.add("aic", aic, &[(aic::BASE, aic::SIZE, 0)], |d| d.unmodelled().map(|(offset, _)| offset).collect());
        bus.add("pmgr", pmgr::Pmgr::new(), &[(pmgr::BASE, pmgr::SIZE, 0)], |d| d.unmodelled().collect());
        // Inside the window of PMGR, so it comes after it.
        let watchdog = wdt::Wdt::new();
        let reset_line = watchdog.reset_line();
        bus.add("wdt", watchdog, &[(wdt::BASE, wdt::SIZE, 0)], |_| Vec::new());
        bus.add("temperature", pmgr::TempSensors::new(), &[(pmgr::TEMPERATURE_BASE, pmgr::TEMPERATURE_SIZE, 0)], |d| d.unmodelled().collect());
        bus.add("pwm", pmgr::Pwm::new(), &[(pmgr::PWM_BASE, pmgr::PWM_SIZE, 0)], |d| d.unmodelled().collect());
        bus.add("chipid", pmgr::ChipId::new(config.ecid), &[(pmgr::CHIP_ID_BASE, pmgr::CHIP_ID_SIZE, 0)], |d| d.unmodelled().collect());
        bus.add("tunables", pmgr::Registers::new(pmgr::TUNABLES_SIZE), &pmgr::TUNABLES, |d| d.unmodelled().collect());
        bus.add("bus-errors", pmgr::Registers::new(0x4000), &BUS_ERROR_BLOCKS, |d| d.unmodelled().collect());

        let gpio = Gpio::new(irq.clone());
        let pads = gpio.pads();
        bus.add("gpio", gpio, &[(gpio::BASE, gpio::SIZE, 0)], |d| d.pads().unmodelled());

        let output = Arc::default();
        let port = Console { output: Arc::clone(&output), input: VecDeque::new() };
        let console = bus.add("uart6", Uart::new(uart::IRQ[5], Pacing::Immediate, port), &[(uart::BASE[5], uart::SIZE, 0)], |d| d.unmodelled().collect());
        bus.add("uart5", Uart::new(uart::IRQ[4], Pacing::Immediate, HdqGauge::new()), &[(uart::BASE[4], uart::SIZE, 0)], |d| d.unmodelled().collect());
        for (i, name) in ["uart1", "uart2", "uart3", "uart4"].into_iter().enumerate() {
            bus.add(name, Uart::new(uart::IRQ[i], Pacing::Baud, uart::Unconnected), &[(uart::BASE[i], uart::SIZE, 0)], |d| d.unmodelled().collect());
        }

        let sensors = Sensors::new(pads.clone());
        let dwi = Dwi { regs: pmgr::Registers::new(0x1000), host: sensors.host.clone() };
        bus.add("dwi", dwi, &[(0x3f70_0000, 0x1000, 0)], |d| d.regs.unmodelled().collect());
        let touch = Multitouch::new(pads.clone());
        let spi1 = bus.add("spi1", Spi::new(spi::SPI1, Box::new(touch.clone()), pads.clone()), &[(spi::SPI1.base, spi::SIZE, 0)], |d| d.unmodelled().collect());
        let codec = audio::Codec::new(pads.clone());
        let sound = audio::Audio::new(&codec);
        let audio_output = sound.output();
        bus.add("spi3", Spi::new(spi::SPI3, Box::new(codec), pads.clone()), &[(spi::SPI3.base, spi::SIZE, 0)], |d| d.unmodelled().collect());
        // One of its windows, the audio clock dividers, lies inside PMGR's.
        let sound = bus.add("audio", sound, &audio::WINDOWS, |d| d.unmodelled().collect());
        bus.add("ae2", audio::Ae2::new(), &audio::AE2_WINDOWS, |d| d.unmodelled().collect());

        let pmu = Pmu::new(pads.clone(), config.unix_time);
        let supplied = pmu.clone();
        sensors.host.connect_supply(move |on| supplied.set_cable(on));
        // The battery daemon resets the gauge while this input is low.
        pmu.set_gpio(5, true);
        for (i, name) in ["i2c0", "i2c1", "i2c2"].into_iter().enumerate() {
            let mut i2c = I2c::new(i, &*pads);
            if i == 0 { i2c.attach_pmu(pmu.clone()) }
            // i2c2 has a second node for the light sensor, which sits on i2c1.
            if let Some(&parts) = [&sensors.i2c0, &sensors.i2c1].get(i) {
                i2c.attach_sensors(parts.clone());
                let parts = parts.clone();
                let list = move || parts.unmodelled().iter().map(|&(chip, register)| u32::from(chip) << 8 | u32::from(register)).collect();
                bus.notes.push(("sensors", Box::new(list)));
            }
            bus.add(name, i2c, &[(0x3320_0000 + 0x10_0000 * i as u32, 0x1000, 0)], |d| d.unmodelled().collect());
        }

        let mut cdma = Cdma::new();
        let sha = bus.add("sha", Sha::new(), &[(sha::BASE, sha::SIZE, 0)], |d| d.unmodelled().keys().copied().collect());
        cdma.attach(sha::FIFO, Box::new(sha.device));
        for fifo in [spi::TX_DATA, spi::RX_DATA] { cdma.attach(spi::SPI1.base + fifo, Box::new(spi1.device.clone())) }
        for fifo in audio::fifos() { cdma.attach(fifo, Box::new(sound.device.clone())) }
        bus.add("cdma", cdma, &[(cdma::BASE, cdma::SIZE, 0)], |d| d.diagnostics().unmodelled.keys().copied().collect());

        let mut opening = nand::Opening::new(config.nand.unwrap_or_else(|| Arc::new(Volatile::default())));
        let flash = loop {
            match opening.poll() {
                Err(IoError::Pending) => std::thread::sleep(Duration::from_millis(1)),
                result => break Arc::new(Mutex::new(result?)),
            }
        };
        let iop = bus.add("iop", Iop::new(Box::new(Flash(flash.clone())), aic_lines.clone()), &[(0x3f30_0000, 0x1000, 0)], |_| Vec::new());
        for base in nand::REGISTER_BASES { bus.add("fmi", nand::FlashRegs::new(), &[(base, 0x1000, 0)], |d| d.unmodelled()); }

        bus.add("usb-phy", UsbRegs::phy(), &[(usb_phy::PHY_BASE, 0x1000, 0)], UsbRegs::unmodelled);
        bus.add("usb-complex", UsbRegs::complex(), &[(usb_phy::COMPLEX_BASE, 0x1000, 0)], UsbRegs::unmodelled);
        bus.add("usb-device", UsbDevCtrl::new(), &[(usb_phy::DEVICE_BASE, 0x1_0000, 0)], UsbDevCtrl::unmodelled);
        bus.add("ehci-extension", UsbRegs::ehci_ext(), &[(usb_phy::EHCI_EXT_BASE, 0x1_0000, 0)], UsbRegs::unmodelled);
        for (base, irq) in usb_phy::OHCI_BASE.into_iter().zip(usb_phy::OHCI_IRQ) {
            bus.add("ohci", Ohci::new(irq), &[(base, 0x1_0000, 0)], Ohci::unmodelled);
        }
        let mut ehci = Ehci::new();
        if let Some(disk) = config.disk {
            let plugged = ehci.attach(DISK_PORT, Box::new(UsbDisk::new(disk)));
            debug_assert!(plugged.is_ok());
        }
        if let Some(cable) = config.network {
            let plugged = ehci.attach(NETWORK_PORT, Box::new(UsbNet::new(cable)));
            debug_assert!(plugged.is_ok());
        }
        let ehci = bus.add("ehci", ehci, &[(usb_phy::EHCI_BASE, 0x1_0000, 0)], Ehci::unmodelled);

        let picture = Display::new(boot_picture(DRAM_BASE));
        let panel = Dsi::new(picture.output(), PANEL_ID);
        let display = bus.add("display", picture, &display::WINDOWS, Display::unmodelled);
        let dsi = bus.add("dsi", panel, &[(display::DSI_BASE, display::DSI_SIZE, 0)], Dsi::unmodelled);
        let dart = Dart::new(dart::NRT_IRQ);
        // Streams 2 and 3 serve the scalers.
        for (name, base, irq) in [("scaler0", 0x3830_0000, 9), ("scaler1", 0x3840_0000, 0xa)] {
            let scaler = CoherentScaler {
                scaler: Scaler::new(irq, dart.port(2), dart.port(3)), read: dart.port(2), write: dart.port(3),
                gl: gl.clone(), retry_at: 0,
            };
            bus.add(name, scaler, &[(base, 0x1000, 0)], |d| d.scaler.unmodelled().collect());
        }
        bus.add("dart-nrt", dart, &[(dart::NRT_BASE, dart::SIZE, 0)], Dart::unmodelled);
        bus.add("dart-rt", Dart::new(dart::RT_IRQ), &[(dart::RT_BASE, dart::SIZE, 0)], Dart::unmodelled);
        for (name, base, irq) in [("jpeg0", 0x3820_0000, 0x76), ("jpeg1", 0x3850_0000, 0x7e)] {
            bus.add(name, Jpeg::new(irq), &[(base, 0x1000, 0)], |d| d.unmodelled().collect());
        }

        Ok(Self {
            ram, irq, clock: GuestClock::new(config.clock), bus,
            cores: std::array::from_fn(Core::new), code: config.jit.map(|c| CodeCache::new(c, config.ram_size)),
            shadow: config.shadow.then(Default::default),
            console, output, audio: audio_output, ehci, iop, flash, display, dsi, pads, pmu, touch, sensors: sensors.host, aic: aic_lines, watchdog: reset_line,
            hypercall: gl.clone().map(|gl| Box::new(GlCalls(gl)) as _), gl,
            stopping: AtomicBool::new(false), can_shut_down: AtomicBool::new(false),
            device_wake: AtomicU64::new(0), device_sleep: Mutex::new(()),
            device_kick: Condvar::new(),
        })
    }
    /// Adds a device. Where windows overlap, the device attached last wins.
    pub fn attach(&mut self, name: &'static str, device: impl Device + 'static, windows: &[Window]) {
        self.bus.add(name, device, windows, |_| Vec::new());
    }
    /// Replaces the hypercall handler, by default the OpenGL ES bridge if `Config::gl` was set.
    pub fn set_hypercall(&mut self, handler: Box<dyn Hypercall>) { self.hypercall = Some(handler) }

    /// Guest time in 24 MHz ticks.
    pub fn now(&self) -> u64 { self.clock.now() }
    /// Instructions a core has executed.
    pub fn instructions(&self, core: usize) -> u64 { self.cores.get(core).map_or(0, |c| c.instructions.load(Relaxed)) }
    /// Copy of a core's registers. Waits while the core is inside `run`.
    pub fn cpu(&self, core: usize) -> CpuState {
        let core = &self.cores[core];
        core.state(&mut lock(&core.local)).clone()
    }
    /// Translated code; present if `Config::jit` was set.
    pub fn code(&self) -> Option<&CodeCache> { self.code.as_ref() }
    /// Moves everything the guest printed on UART6 since the last call to the end of `out`.
    pub fn take_serial(&self, out: &mut Vec<u8>) { out.append(&mut lock(&self.output)) }
    /// Types on the guest's console.
    pub fn send_serial(&self, bytes: &[u8]) { self.with(&self.console, |uart, _| uart.port().input.extend(bytes)) }
    /// Asks the guest to end its programs, unmount its volumes and switch itself off; `reset_reason`
    /// tells when it has. False if it has not started far enough to be asked.
    pub fn shut_down(&self) -> bool {
        let asked = self.can_shut_down.load(SeqCst);
        if asked { self.send_serial(b"stop\n") }
        asked
    }
    /// What the guest used that has no model: addresses without a device, stored-only device
    /// registers, and system registers of cores that are not running. Each appears once.
    pub fn diagnostics(&self) -> Vec<String> {
        let unmapped = lock(&self.bus.unmapped).clone();
        let mut out: Vec<String> = unmapped.iter().map(|&(pa, write)| format!("unmapped {} {pa:#010x}", if write { "write" } else { "read" })).collect();
        for (name, list) in &self.bus.notes { out.extend(list().iter().map(|offset| format!("{name}: stored only +{offset:#x}"))) }
        for (i, core) in self.cores.iter().enumerate() {
            let Ok(mut local) = core.local.try_lock() else { continue };
            out.extend(cp15::touched(core.state(&mut local)).map(|(cp, key)| format!("cpu{i}: stored only p{cp} {key:#06x}")));
        }
        out.extend(lock(&self.iop.device).notes().iter().map(|n| format!("iop: {} {:#x}", n.what, n.value)));
        out
    }
    /// What the guest may be waiting for, for a machine that does nothing although it should. Takes
    /// no lock that a stuck thread could hold, and changes nothing.
    pub fn stall_report(&self) -> Vec<String> {
        let now = self.now();
        let us = |t: u64| t.wrapping_sub(now) as i64 / 24;
        let mut out = vec![format!("time: guest {} us, device thread wakes in {} us", now / 24, us(self.device_wake.load(SeqCst)))];
        for (i, core) in self.cores.iter().enumerate() {
            let nap = core.nap.try_lock().map(|n| *n).unwrap_or_default();
            out.push(format!(
                "cpu{i}: attention {:#x} asleep {} in guest {} parked {} instructions {}, last slept at pc {:#x} lr {:#x} cpsr {:#x} {} us ago, timer {}",
                core.attention.load(SeqCst), core.asleep.load(SeqCst), core.in_guest.load(SeqCst), core.parked.load(SeqCst),
                core.instructions.load(Relaxed), nap.pc, nap.lr, nap.cpsr, -us(nap.since),
                nap.timer.map_or("off".into(), |t| format!("due in {} us", us(t))),
            ));
        }
        for slot in &self.bus.slots {
            let locked = slot.device.try_lock().is_err();
            let deadline = slot.deadline.load(SeqCst);
            let late = us(deadline);
            if locked || deadline != u64::MAX && late < -1000 { out.push(format!("{}: {} deadline in {late} us", slot.name, if locked { "locked," } else { "overdue," })) }
        }
        if let Ok(mut aic) = self.bus.slots[AIC_SLOT].device.try_lock() {
            let ctx = self.context();
            // None of these registers changes when it is read.
            let mut word = |offset| aic.read(&ctx, offset, Size::Word);
            for i in 0..IRQ_COUNT as u32 / 32 {
                let (soft, mask, lines) = (word(AIC_SOFT + i * 4), word(AIC_MASK + i * 4), word(AIC_LINES + i * 4));
                let raised = soft | lines;
                for irq in (0..32).filter(|b| raised >> b & 1 != 0).map(|b| i * 32 + b) {
                    let target = word(AIC_TARGET + irq * 4);
                    out.push(format!("aic: irq {irq:#x} raised, {}, target {target:#x}", if mask >> (irq % 32) & 1 != 0 { "masked" } else { "open" }));
                }
            }
            for cpu in 0..CORES as u32 {
                let [ipi, mask] = [AIC_IPI, AIC_IPI_MASK].map(|register| word(AIC_WINDOWS + cpu * 0x80 + register));
                out.push(format!("aic: cpu{cpu} ipi {ipi:#x} mask {mask:#x}"));
            }
        } else { out.push("aic: locked".into()) }
        out.push(match self.ehci.device.try_lock() {
            Ok(ehci) => ehci.state_line(now, &self.ram),
            Err(_) => "ehci: locked".into(),
        });
        out
    }
    /// Makes everything the guest wrote to flash durable. After `Pending`, call again.
    pub fn flush_flash(&self) -> Result<(), IoError> { lock(&self.flash).flush() }
    /// Why the machine stopped running, or `None` while it runs.
    pub fn reset_reason(&self) -> Option<ResetReason> {
        let reason = match self.pmu.power() {
            pmu::Power::Off => return Some(ResetReason::PowerOff),
            pmu::Power::Reset => ResetReason::Restart,
            _ if self.watchdog.asserted() => ResetReason::Watchdog,
            _ => return None,
        };
        // "Halt while charging" is a reset after which iBoot stays in the charging screen.
        Some(if self.pmu.halt_requested() { ResetReason::PowerOff } else { reason })
    }

    /// Where the boot loader's picture is. Call it before `boot`.
    pub fn set_framebuffer(&self, base: u32) {
        let picture = Display::new(boot_picture(base));
        let panel = Dsi::new(picture.output(), PANEL_ID);
        self.with(&self.display, |d, _| *d = picture);
        self.with(&self.dsi, |d, _| *d = panel);
    }
    /// What is on screen as of the last vertical sync.
    pub fn scanout(&self) -> Option<display::Frame> { self.display_output().scanout() }
    /// For the thread that presents pictures. `set_framebuffer` replaces it.
    pub fn display_output(&self) -> Arc<display::Output> { lock(&self.display.device).output() }
    pub fn gl(&self) -> Option<&Arc<Gl>> { self.gl.as_ref() }
    /// Playback samples, for the host's listener.
    pub fn audio(&self) -> &Arc<audio::Output> { &self.audio }
    /// Orientation, light and the like, and what the guest does with backlight and speaker.
    pub fn sensors(&self) -> &sensors::Host { &self.sensors }
    /// A finger event in display pixels. False if the guest cannot take it; see `Multitouch::touch`.
    pub fn touch(&self, id: u8, phase: TouchPhase, x: u16, y: u16) -> bool {
        let taken = self.touch.touch(self.now(), id.into(), x.into(), y.into(), phase);
        self.update_interrupts();
        taken
    }
    pub fn button(&self, button: Button, pressed: bool) {
        let (pad, pmu) = match button {
            Button::Home => (gpio::Button::Home, Some(pmu::Button::Menu)),
            Button::Power => (gpio::Button::Power, Some(pmu::Button::Hold)),
            Button::VolumeUp => (gpio::Button::VolumeUp, None),
            Button::VolumeDown => (gpio::Button::VolumeDown, None),
            Button::Ringer => (gpio::Button::Silent, Some(pmu::Button::Ringer)),
        };
        self.pads.set_button(pad, pressed);
        if let Some(button) = pmu { self.pmu.set_button(button, pressed) }
        self.update_interrupts();
    }

    /// Makes `run` and `wait_devices` return on all threads until `resume`.
    pub fn stop(&self) {
        self.stopping.store(true, SeqCst);
        for core in &self.cores { core.raise(STOP) }
        self.kick_devices();
    }
    pub fn resume(&self) {
        self.stopping.store(false, SeqCst);
        for core in &self.cores { core.take(STOP); }
    }

    /// Resets core 0, lets `setup` place the boot state, and makes the core runnable.
    pub fn boot(&self, setup: impl FnOnce(&mut CpuState)) { self.launch(&self.cores[0], setup) }
    fn launch(&self, core: &Core, setup: impl FnOnce(&mut CpuState)) {
        let mut local = lock(&core.local);
        core.reset(&mut local);
        setup(core.state(&mut local));
        core.parked.store(false, SeqCst);
        core.raise(START);
    }
    /// Releases a parked core from reset, as PMGR does.
    fn start_core(&self, core: &Core) {
        core.power_off.store(false, SeqCst);
        if core.parked.load(SeqCst) { core.raise(START) }
    }

    // ---- Physical accesses ----

    fn device<R>(&self, core: usize, pa: u32, size: Size, access: impl FnOnce(&mut dyn Device, &Ctx, u32) -> R) -> Option<R> {
        let (index, mut offset) = self.bus.find(pa, size)?;
        if index == AIC_SLOT { offset = aic::banked(core, offset) }
        let slot = &self.bus.slots[index];
        let ctx = self.context();
        let mut device = lock(&slot.device);
        let result = access(&mut *device, &ctx, offset);
        self.note_deadline(slot, &*device);
        drop(device);
        self.update_interrupts();
        Some(result)
    }
    fn context(&self) -> Ctx<'_> { Ctx { ram: &self.ram, irq: &self.irq, now: self.now() } }
    /// Uses a device from the host side, with the same consequences as a bus access.
    fn with<T: Device, R>(&self, handle: &Handle<T>, access: impl FnOnce(&mut T, &Ctx) -> R) -> R {
        let mut device = lock(&handle.device);
        let result = access(&mut device, &self.context());
        self.note_deadline(&self.bus.slots[handle.slot], &*device);
        drop(device);
        self.update_interrupts();
        result
    }
    /// Reads a device register for `core`; addresses without a device read as zero.
    pub fn read_device(&self, core: usize, pa: u32, size: Size) -> u32 {
        let Some(value) = self.device(core, pa, size, |d, ctx, offset| d.read(ctx, offset, size)) else {
            self.bus.log_unmapped(pa, false);
            return 0;
        };
        value & u32::MAX >> (32 - 8 * size as u32)
    }
    pub fn write_device(&self, core: usize, pa: u32, size: Size, value: u32) {
        if self.device(core, pa, size, |d, ctx, offset| d.write(ctx, offset, size, value)).is_none() { self.bus.log_unmapped(pa, true) }
        if pa & !(aic::SIZE - 1) == aic::BASE {
            // Only now that the controller is unlocked again: the IOP uses its outputs.
            if self.aic.take_soft(IOP_DOORBELL) { self.with(&self.iop, |iop, ctx| iop.doorbell(ctx)) }
            if self.aic.take_soft_timer(aic::IOP_CPU) { self.with(&self.iop, |iop, ctx| iop.nmi(ctx)) }
        }
        if pa == PMGR_CORE_ON || pa == PMGR_CORE_OFF {
            for (_, core) in self.cores.iter().enumerate().filter(|(i, _)| value >> i & 1 != 0) {
                if pa == PMGR_CORE_ON { self.start_core(core) } else { core.power_off.store(true, SeqCst) }
            }
        }
    }

    // ---- Devices and interrupts ----

    /// Copies the interrupt controller's outputs to the cores. Several threads may do this at
    /// once; whoever stores last has looked at the outputs again after storing.
    fn update_interrupts(&self) {
        for (i, core) in self.cores.iter().enumerate() {
            loop {
                fence(SeqCst);
                let mut level = 0;
                if self.aic.irq(i, &self.irq) { level |= IRQ }
                if self.aic.fiq(i) { level |= FIQ }
                let shown = core.attention.load(SeqCst) & (IRQ | FIQ);
                if shown == level { break }
                core.take(shown & !level);
                core.raise(level & !shown);
            }
        }
    }
    /// The caller holds the device lock.
    fn note_deadline(&self, slot: &Slot, device: &dyn Device) {
        let deadline = device.deadline().unwrap_or(u64::MAX);
        if slot.deadline.load(Relaxed) == deadline { return }
        slot.deadline.store(deadline, SeqCst);
        if deadline < self.device_wake.load(SeqCst) { self.kick_devices() }
    }
    fn kick_devices(&self) {
        drop(lock(&self.device_sleep));
        self.device_kick.notify_all();
    }
    fn next_deadline(&self) -> u64 {
        self.bus.slots.iter().map(|s| s.deadline.load(SeqCst)).min().unwrap_or(u64::MAX)
    }
    /// Runs every device whose deadline has passed. Returns the host nanoseconds until the next
    /// deadline, `None` if there is none.
    pub fn run_devices(&self) -> Option<u64> {
        self.device_wake.store(0, SeqCst);
        // Nothing else tells the touch controller that the guest pulled its reset pad.
        self.touch.poll();
        let now = self.now();
        let mut ran = false;
        for slot in &self.bus.slots {
            if slot.deadline.load(SeqCst) > now { continue }
            let mut device = lock(&slot.device);
            // Another thread may have moved the deadline meanwhile.
            if device.deadline().is_some_and(|d| d <= now) { device.tick(&Ctx { now, ..self.context() }); }
            self.note_deadline(slot, &*device);
            ran = true;
        }
        if ran { self.update_interrupts() }
        if self.reset_reason().is_some() { for core in &self.cores { core.raise(STOP) } }
        let next = self.next_deadline();
        (next != u64::MAX).then(|| to_ns(next.saturating_sub(now)))
    }
    /// Blocks until the next deadline, `stop`, or `max_ns`, whichever comes first.
    pub fn wait_devices(&self, max_ns: u64) -> RunExit {
        let limit = max_ns.min(MAX_SLEEP_NS);
        let guard = lock(&self.device_sleep);
        let now = self.now();
        let planned = self.next_deadline().min(now + limit * 3 / 125);
        self.device_wake.store(planned, SeqCst);
        // A deadline moved before the store above was announced to nobody.
        let next = self.next_deadline().min(planned);
        if next > now && !self.stopping.load(SeqCst) {
            let _ = self.device_kick.wait_timeout(guard, Duration::from_nanos(to_ns(next - now).max(1)));
        }
        self.device_wake.store(0, SeqCst);
        self.exit_request().unwrap_or(RunExit::Idle)
    }
    fn exit_request(&self) -> Option<RunExit> {
        if self.reset_reason().is_some() { return Some(RunExit::Reset) }
        self.stopping.load(SeqCst).then_some(RunExit::Stopped)
    }

    // ---- Execution ----

    /// Runs one core for about `budget` instructions; call it from one thread per core. Sleeps
    /// inside while the core waits, but returns `Idle` at least every 10 ms.
    pub fn run(&self, core: usize, budget: u64, jit: Option<&mut dyn BlockEngine>) -> RunExit {
        self.run_core(core, budget, jit, true).1
    }

    /// Runs both cores and all devices on the calling thread until each core had `budget`
    /// instructions worth of time. The same start state gives the same result with `Clock::Virtual`.
    pub fn run_lockstep(&self, budget: u64) -> RunExit { self.lockstep(budget, None) }
    /// The same with translated code, which makes rounds slightly longer than their quantum.
    pub fn run_lockstep_with(&self, budget: u64, engines: &mut [&mut dyn BlockEngine; CORES]) -> RunExit {
        let exit = self.lockstep(budget, Some(engines));
        // A core that is switched off would otherwise never let the cache reuse or protect a page.
        for (id, engine) in engines.iter_mut().enumerate() {
            engine.unpark(self.cores[id].state(&mut lock(&self.cores[id].local)), &mut self.memory(id));
        }
        exit
    }
    fn lockstep(&self, budget: u64, mut engines: Option<&mut [&mut dyn BlockEngine; CORES]>) -> RunExit {
        let mut spent = 0;
        while spent < budget {
            let quantum = QUANTUM.min(budget - spent);
            let mut idle = true;
            for core in 0..CORES {
                let engine = engines.as_mut().map(|e| &mut *e[core] as &mut dyn BlockEngine);
                match self.run_core(core, quantum, engine, false) {
                    (_, exit @ (RunExit::Stopped | RunExit::Reset)) => return exit,
                    (ran, _) => idle &= ran == 0,
                }
            }
            spent += quantum;
            let now = self.now();
            let mut next = now + quantum.div_ceil(INSTRUCTIONS_PER_TICK);
            if idle && self.cores.iter().all(|c| !c.has(WAKE)) {
                let timers = self.cores.iter().filter(|c| !c.parked.load(SeqCst));
                let timer = timers.filter_map(|c| cp15::virtual_timer_deadline(c.state(&mut lock(&c.local)))).min();
                let event = timer.unwrap_or(u64::MAX).min(self.next_deadline());
                if event == u64::MAX { return RunExit::Idle }
                next = next.max(event);
            }
            self.clock.ticks.store(next, Relaxed);
            self.run_devices();
        }
        self.exit_request().unwrap_or(RunExit::Budget)
    }

    fn run_core(&self, id: usize, budget: u64, mut jit: Option<&mut dyn BlockEngine>, block: bool) -> (u64, RunExit) {
        let Some(core) = self.cores.get(id) else { return (0, RunExit::Stopped) };
        let mut local = lock(&core.local);
        let mut left = budget;
        core.in_guest.store(true, SeqCst);
        let exit = loop {
            if let Some(exit) = self.exit_request() { break exit }
            if left == 0 { break RunExit::Budget }
            if core.take(START) != 0 && core.parked.swap(false, SeqCst) {
                core.reset(&mut local);
                core.state(&mut local).next_pc = RESET_VECTOR;
            }
            if local.waiting && core.power_off.swap(false, SeqCst) { core.parked.store(true, SeqCst) }
            let parked = core.parked.load(SeqCst);
            if local.waiting || parked {
                if !self.wait_for_wake(id, core.state(&mut local), parked, &mut jit, block) { break RunExit::Idle }
                local.waiting &= parked;
                continue;
            }
            let limit = left.min(if jit.is_some() { JIT_POLL } else { POLL }.into()) as u32;
            let (ran, wfi) = self.slice(id, core.state(&mut local), limit, &mut jit);
            local.waiting = wfi;
            core.instructions.fetch_add(ran.into(), Relaxed);
            left = left.saturating_sub(ran.into());
        };
        core.in_guest.store(false, SeqCst);
        (budget - left, exit)
    }

    fn sleep(&self, id: usize, cpu: &mut CpuState, bits: u32, ns: u64, jit: &mut Option<&mut dyn BlockEngine>) {
        if let Some(engine) = jit { engine.park(cpu, &mut self.memory(id)) }
        self.cores[id].sleep(bits, ns);
        if let Some(engine) = jit { engine.unpark(cpu, &mut self.memory(id)) }
    }
    /// Waits for whatever ends WFI or releases a parked core. False if nothing has arrived yet.
    fn wait_for_wake(&self, id: usize, cpu: &mut CpuState, parked: bool, jit: &mut Option<&mut dyn BlockEngine>, block: bool) -> bool {
        let core = &self.cores[id];
        let bits = if parked { START | STOP } else { WAKE };
        let arrived = |cpu: &CpuState| {
            if !parked { self.poll_timer(core, cpu); }
            core.has(bits)
        };
        if arrived(cpu) { return true }
        if !block { return false }
        let timer = if parked { None } else { cp15::virtual_timer_deadline(cpu) };
        let now = self.now();
        *lock(&core.nap) = Nap { pc: cpu.next_pc, lr: cpu.r[14], cpsr: cpu.cpsr, since: now, timer };
        let ns = timer.map_or(MAX_SLEEP_NS, |t| to_ns(t.saturating_sub(now)).clamp(1, MAX_SLEEP_NS));
        self.sleep(id, cpu, bits, ns, jit);
        arrived(cpu)
    }

    /// Executes up to `limit` instructions; returns early when the core stops, waits or is reset.
    /// The flag tells that it reached WFI.
    fn slice(&self, id: usize, cpu: &mut CpuState, limit: u32, jit: &mut Option<&mut dyn BlockEngine>) -> (u32, bool) {
        let core = &self.cores[id];
        let mut mem = self.memory(id);
        self.poll_timer(core, cpu);
        let mut fetch = FetchPage::NONE;
        let mut ran = 0;
        // Where straight-line execution continues; anything else is a jump.
        let mut expected = None;
        // Translated code stopped at this instruction and probably goes on after it.
        let mut left_block = false;
        while ran < limit {
            let attention = core.attention.load(Relaxed);
            if attention != 0 && unmasked(attention, cpu) != 0 {
                if attention & (STOP | START) != 0 { return (ran, false) }
                if attention & (MAIL | SYNC) != 0 {
                    self.synchronize(id);
                    fetch = FetchPage::NONE;
                }
                self.take_interrupt(id, cpu);
            }
            if let Some(engine) = jit && expected != Some(cpu.next_pc) {
                let (done, exit) = engine.run(cpu, &mut mem, limit - ran);
                ran = ran.saturating_add(done);
                if exit == BlockExit::Next || ran >= limit { continue }
                left_block = done != 0;
            }
            ran += 1;
            let pc = cpu.next_pc;
            let result = fetch.instruction(cpu, &mut mem.vm).and_then(|(insn, len)| {
                cpu.r[15] = pc;
                cpu.next_pc = pc.wrapping_add(len);
                expected = (!std::mem::take(&mut left_block)).then_some(cpu.next_pc);
                if cpu.thumb() { thumb::step(cpu, &mut mem, insn, len == 4) } else { arm::step(cpu, &mut mem, insn) }
            });
            let Err(trap) = result else { continue };
            // After a failed fetch it still names the instruction before.
            cpu.r[15] = pc;
            if let Trap::Hypercall(number) = trap {
                self.call_host(id, cpu, number, jit);
                continue;
            }
            match exception::take(cpu, trap) {
                Some(Trap::Wfi) => return (ran, true),
                // The lock holder needs time; on a single thread that means ending the round.
                Some(_) if matches!(self.clock.source, Clock::Virtual) => return (limit, false),
                Some(_) => for _ in 0..32 { std::hint::spin_loop() },
                None => {}
            }
        }
        (ran, false)
    }

    /// Brings the `TIMER` bit up to date.
    fn poll_timer(&self, core: &Core, cpu: &CpuState) -> bool {
        let due = cp15::virtual_timer_pending(cpu, self.now());
        if due != core.has(TIMER) { if due { core.raise(TIMER) } else { core.take(TIMER); } }
        due
    }
    fn memory(&self, id: usize) -> CoreMemory<'_> {
        CoreMemory { vm: Vm { ram: &self.ram, tlb: self.cores[id].tlb(), host: Port { machine: self, id } } }
    }
    fn take_interrupt(&self, id: usize, cpu: &mut CpuState) {
        // The attention bits may be stale, the sources are not.
        let (irq, fiq) = (self.aic.irq(id, &self.irq), self.aic.fiq(id));
        let timer = self.poll_timer(&self.cores[id], cpu);
        if let Some(exception) = exception::pending(cpu, irq, timer, fiq) { exception::enter(cpu, exception) }
    }

    /// Maintenance issued by core `id`. TLB entries of all cores are gone when this returns, but
    /// another core may still be finishing an instruction or block that used them; `synchronize`
    /// waits for that before `id` executes its next instruction.
    fn maintain(&self, id: usize, op: Maintenance, pa: Option<u32>, broadcast: bool) {
        if let Some(code) = &self.code {
            code.maintain(&self.ram, op, pa);
            self.cores[id].drop_page(op);
        }
        self.cores[id].raise(if broadcast { MAIL | SYNC } else { MAIL });
        if !broadcast { return }
        for (_, other) in self.cores.iter().enumerate().filter(|(i, _)| *i != id) {
            other.tlb().maintain(op);
            if self.code.is_some() { other.drop_page(op) }
            other.raise(MAIL);
        }
    }
    /// Runs between two instructions of core `id`, so other cores need not wait for it meanwhile
    /// and two broadcasting cores cannot block each other.
    fn synchronize(&self, id: usize) {
        let core = &self.cores[id];
        if core.take(SYNC) != 0 {
            core.in_guest.store(false, SeqCst);
            for (_, other) in self.cores.iter().enumerate().filter(|(i, _)| *i != id) {
                let mut spins = 0u32;
                while other.in_guest.load(SeqCst) && other.has(MAIL) {
                    spins = spins.wrapping_add(1);
                    if spins % 256 == 0 { std::thread::yield_now() } else { std::hint::spin_loop() }
                }
            }
            core.in_guest.store(true, SeqCst);
        }
        core.take(MAIL);
    }

    fn call_host(&self, id: usize, cpu: &mut CpuState, number: u32, jit: &mut Option<&mut dyn BlockEngine>) {
        let core = &self.cores[id];
        core.in_guest.store(false, SeqCst);
        let result = match &self.hypercall {
            _ if number == HVC_STOP => {
                self.can_shut_down.store(true, SeqCst);
                Ok(HypercallResult::Done)
            }
            Some(handler) => handler.call(&self.context(), cpu, number),
            None => Err(Trap::Undefined),
        };
        core.in_guest.store(true, SeqCst);
        match result {
            Ok(HypercallResult::Done) => if cpu.thumb() { thumb::advance_it(cpu) },
            Ok(HypercallResult::Retry) => {
                cpu.next_pc = cpu.r[15];
                if matches!(self.clock.source, Clock::Host(_)) { self.sleep(id, cpu, WAKE, 100_000, jit) }
            }
            Err(trap) => { exception::take(cpu, trap); }
        }
    }
}

/// Attention bits that are not masked by the CPSR.
fn unmasked(attention: u32, cpu: &CpuState) -> u32 {
    attention & !(cpu.cpsr & (CPSR_I | CPSR_F) | (cpu.cpsr & CPSR_I) << 1)
}

// ---- Virtual memory of a core ----

/// A core's connection to the bus and the other core.
pub struct Port<'a> { machine: &'a Machine, id: usize }
impl mmu::Host for Port<'_> {
    fn mmio_read(&mut self, pa: u32, size: Size) -> Option<u32> {
        if self.machine.rehearsing() { return None }
        Some(self.machine.read_device(self.id, pa, size))
    }
    fn mmio_write(&mut self, pa: u32, size: Size, value: u32) -> bool {
        if self.machine.rehearsing() { return false }
        self.machine.write_device(self.id, pa, size, value);
        true
    }
    fn is_code_page(&self, pa: u32) -> bool { 
        self.machine.shadow.is_some() || self.machine.code.as_ref().is_some_and(|c| c.is_code_page(pa))
    }
    fn before_write(&mut self, pa: u32, len: u32) {
        if let Some(shadow) = &self.machine.shadow { lock(shadow).record(&self.machine.ram, pa, len) }
    }
    fn code_written(&mut self, pa: u32, len: u32) {
        if !self.machine.code.as_ref().is_some_and(|code| code.note_write(&self.machine.ram, pa, len)) { return }
        // The bytes may be a literal that another core's translation contains; it need not wait for
        // cache maintenance to see new data.
        for (_, other) in self.machine.cores.iter().enumerate().filter(|(i, _)| *i != self.id) { other.raise(MAIL) }
    }
    fn maintain(&mut self, op: Maintenance, broadcast: bool) { self.machine.maintain(self.id, op, None, broadcast) }
    fn now(&mut self) -> Result<u64, Trap> { Ok(self.machine.now()) }
}

/// What a core's instructions, hypercalls and translated code see as memory.
pub struct CoreMemory<'a> { vm: Vm<'a, Port<'a>> }
impl CoreMemory<'_> {
    /// Translated code must return to the machine: an interrupt, a stop or maintenance is waiting.
    pub fn interrupted(&self, cpu: &CpuState) -> bool {
        unmasked(self.vm.host.machine.cores[self.vm.host.id].attention.load(SeqCst), cpu) != 0
    }
}
impl Memory for CoreMemory<'_> {
    fn read(&mut self, cpu: &CpuState, va: u32, size: Size, user: bool) -> Result<u32, Trap> { self.vm.read(cpu, va, size, user) }
    fn write(&mut self, cpu: &CpuState, va: u32, size: Size, value: u32, user: bool) -> Result<(), Trap> {
        self.vm.write(cpu, va, size, value, user)
    }
    fn read64(&mut self, cpu: &CpuState, va: u32) -> Result<u64, Trap> { self.vm.read64(cpu, va) }
    fn write64(&mut self, cpu: &CpuState, va: u32, value: u64) -> Result<(), Trap> { self.vm.write64(cpu, va, value) }
    fn compare_exchange(&mut self, cpu: &CpuState, va: u32, bytes: u32, old: u64, new: u64) -> Result<bool, Trap> {
        self.vm.compare_exchange(cpu, va, bytes, old, new)
    }
    fn maintain(&mut self, cpu: &CpuState, op: Maintenance, broadcast: bool) {
        self.vm.tlb.maintain(op);
        let pa = match op {
            Maintenance::IcacheMva(va) => self.vm.translate(cpu, va, Access::Read, false).ok(),
            _ => None,
        };
        self.vm.host.machine.maintain(self.vm.host.id, op, pa, broadcast)
    }
    fn translate(&mut self, cpu: &CpuState, va: u32, access: Access, user: bool) -> Result<u32, Trap> {
        self.vm.translate(cpu, va, access, user)
    }
    fn now(&mut self) -> Result<u64, Trap> { self.vm.now() }
}

// ---- Translated code ----

/// The function table of the calling thread, able to run what is in it.
pub trait CodeHost: BlockHost {
    /// Calls the function at a table index and returns its `BlockExit` value.
    /// # Safety
    /// `index` holds an installed block, and `cpu` is the context of the core this thread runs,
    /// with nothing else borrowing its registers.
    unsafe fn call(&mut self, index: u32, cpu: *mut JitCpu) -> i32;
}

/// Runs the blocks of the machine's code cache on one core's thread.
pub struct JitEngine<H> {
    view: CpuView,
    host: H,
    stats: EngineStats,
    /// Instructions generated code left to the interpreter, by encoding; bit 32 is set for Thumb.
    fallbacks: Option<HashMap<u64, u64>>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngineStats {
    /// Entries into generated code from the dispatcher, and the instructions executed there.
    pub entries: u64,
    pub instructions: u64,
    /// Entries that ended with an instruction for the interpreter.
    pub handed_back: u64,
    /// Jumps to code that is not translated.
    pub absent: u64,
    /// Entries after which budget was left: the jump cache or a link had no target.
    pub missed: u64,
    /// Pages removed from the jump cache.
    pub dropped: u64,
}
impl<H: CodeHost> JitEngine<H> {
    /// `table_base` is the table index of slot 0, the same on every thread. Once per core.
    pub fn new(machine: &Machine, core: usize, host: H, table_base: u32) -> Result<Self, String> {
        let code = machine.code().ok_or("Config::jit is not set")?;
        Ok(Self { view: CpuView::attach(code, core, table_base)?, host, stats: EngineStats::default(), fallbacks: None })
    }
    pub fn stats(&self) -> EngineStats { self.stats }
    /// Counts from now on which instructions generated code leaves to the interpreter.
    pub fn trace_fallbacks(&mut self) { self.fallbacks = Some(HashMap::new()) }
    pub fn fallbacks(&self) -> Option<&HashMap<u64, u64>> { self.fallbacks.as_ref() }
    #[cold]
    fn note_fallback(&mut self, cpu: &CpuState, mem: &mut CoreMemory) {
        let Some(map) = &mut self.fallbacks else { return };
        let mut page = FetchPage::NONE;
        let Ok((insn, _)) = page.instruction(cpu, &mut mem.vm) else { return };
        *map.entry(u64::from(insn) | u64::from(cpu.thumb()) << 32).or_default() += 1;
    }
    /// The last block that could not be installed.
    pub fn take_error(&mut self) -> Option<InstallError> { self.view.take_error() }
}
/// The context around a core's registers. Derived from the reference, so that the compiler expects
/// generated code to change them.
fn context(cpu: &mut CpuState) -> *mut JitCpu { std::ptr::from_mut(cpu).cast() }

struct Hooks<'a> { cpu: *mut JitCpu, tlb: &'a mmu::Tlb }
impl CpuHooks for Hooks<'_> {
    // SAFETY: `cpu` comes from `context` on this core's thread. The parts of it that other threads
    // use are atomics, which `clear_jumps` does not touch.
    fn clear_jump_cache(&mut self) { unsafe { (*self.cpu).clear_jumps() } }
    // SAFETY: as above.
    fn forget_block(&mut self, key: &BlockKey) { unsafe { (*self.cpu).forget(key) } }
    fn demote_code_pages(&mut self, code: &CodeCache) { self.tlb.demote_code_pages(|pa| code.is_code_page(pa)) }
}
impl<H: CodeHost> JitEngine<H> {
    /// The table index of the block at `next_pc`.
    fn find(&mut self, code: &CodeCache, cpu: &mut CpuState, mem: &mut CoreMemory) -> Option<(BlockKey, u32)> {
        let removals = mem.vm.tlb.removals();
        mem.vm.tlb.sync(cpu);
        mem.vm.tlb.sync_space();
        let mut hooks = Hooks { cpu: context(cpu), tlb: mem.vm.tlb };
        let core = &mem.vm.host.machine.cores[mem.vm.host.id];
        if core.drops.load(SeqCst) != 0 {
            let mut list = lock(&core.dropped);
            core.drops.store(0, SeqCst);
            self.stats.dropped += list.len() as u64;
            for va in list.drain(..) {
                // SAFETY: as in `Hooks`.
                if va == ALL_PAGES { hooks.clear_jump_cache() } else { unsafe { (*hooks.cpu).forget_page(va) } }
            }
        }
        let pa = mem.vm.fetch_address(cpu, cpu.next_pc).ok()?;
        let writable = if mem.vm.tlb.writable(cpu.next_pc, cpu.privileged()) { translate::KEY_WRITABLE } else { 0 };
        let key = BlockKey { pa, va: cpu.next_pc, flags: translate::key_flags(cpu) | writable };
        let index = self.view.lookup(code, &mut self.host, &mut hooks, key)?;
        // Checked runs must not go on in another block.
        if mem.vm.host.machine.shadow.is_some() { return Some((key, index)) }
        // SAFETY: as in `Hooks`.
        let raw = unsafe { &mut *hooks.cpu };
        raw.remember(&key, index);
        // The address may come from a translation that another core has removed since.
        if mem.vm.tlb.removals() != removals { raw.forget(&key) }
        Some((key, index))
    }
}
impl<H: CodeHost> BlockEngine for JitEngine<H> {
    fn run(&mut self, cpu: &mut CpuState, mem: &mut CoreMemory, budget: u32) -> (u32, BlockExit) {
        let Some(code) = mem.vm.host.machine.code() else { return (0, BlockExit::Interpret) };
        if mem.vm.host.machine.shadow.is_some() { return self.run_checked(code, cpu, mem, budget) }
        let mut done = 0;
        while done < budget {
            let Some((_, index)) = self.find(code, cpu, mem) else { self.stats.absent += 1; break };
            let raw = context(cpu);
            // SAFETY: `raw` is this core's context, as in `Hooks`.
            unsafe {
                let attention = &(*raw).attention;
                attention.store(0, SeqCst);
            }
            // Whoever raises a bit from here on also sets the word again.
            if mem.interrupted(cpu) { return (done, BlockExit::Next) }
            let raw = context(cpu);
            let left = (budget - done).min(i32::MAX as u32) as i32;
            // SAFETY: `lookup` installed the block, and `cpu` is not used until the call returns.
            let (exit, ran) = unsafe {
                (*raw).prepare(left);
                let exit = self.host.call(index, raw);
                (exit, left.wrapping_sub((*raw).budget).max(0) as u32)
            };
            done += ran;
            self.stats.entries += 1;
            self.stats.instructions += u64::from(ran);
            if exit != BlockExit::Next as i32 {
                self.stats.handed_back += 1;
                if self.fallbacks.is_some() { self.note_fallback(cpu, mem) }
            } else if done < budget && !mem.interrupted(cpu) { self.stats.missed += 1 }
            // A block that did nothing would do nothing again.
            if exit != BlockExit::Next as i32 || ran == 0 && !mem.interrupted(cpu) { break }
        }
        (done, if done < budget { BlockExit::Interpret } else { BlockExit::Next })
    }
    fn park(&mut self, cpu: &mut CpuState, mem: &mut CoreMemory) {
        let Some(code) = mem.vm.host.machine.code() else { return };
        self.view.park(code, &mut self.host, &mut Hooks { cpu: context(cpu), tlb: mem.vm.tlb });
    }
    fn unpark(&mut self, cpu: &mut CpuState, mem: &mut CoreMemory) {
        let Some(code) = mem.vm.host.machine.code() else { return };
        self.view.unpark(code, &mut self.host, &mut Hooks { cpu: context(cpu), tlb: mem.vm.tlb });
    }
}

/// Bodies of the functions generated code imports; see `jit::emit::HELPERS`.
impl Machine {
    /// # Safety
    /// `cpu` is the argument the calling block received, on the thread that runs its core.
    pub unsafe fn jit_load(&self, cpu: *mut JitCpu, va: u32, info: u32) -> u32 {
        // SAFETY: the block does not touch the registers during the call.
        let state = unsafe { &(*cpu).ctx.state };
        let Some(value) = emit::load(&mut self.memory(state.cpu_id as usize), state, va, info) else { return 0 };
        // SAFETY: as above.
        unsafe { (*cpu).value = value }
        1
    }
    /// # Safety
    /// As for `jit_load`.
    pub unsafe fn jit_store(&self, cpu: *mut JitCpu, va: u32, info: u32, value: u32) -> u32 {
        // SAFETY: as in `jit_load`.
        let state = unsafe { &(*cpu).ctx.state };
        if let Some(code) = &self.code {
            let privileged = state.privileged() && info & emit::INFO_USER == 0;
            let is_code = |pa| self.shadow.is_some() || code.is_code_page(pa);
            let covered = |va| {
                let place = self.cores[state.cpu_id as usize].tlb().lookup(&self.ram, state, va, Access::Write, privileged, is_code);
                matches!(place, Ok(mmu::Location::Dram { offset, .. }) if code.covers(DRAM_BASE.wrapping_add(offset), 1))
            };
            // The interpreter does such a store, after which the block is not entered again.
            if (0..info & 7).any(|i| covered(va.wrapping_add(i))) { return 0 }
        }
        emit::store(&mut self.memory(state.cpu_id as usize), state, va, info, value).into()
    }
    /// # Safety
    /// As for `jit_load`.
    pub unsafe fn jit_host_addr(&self, cpu: *mut JitCpu, va: u32, info: u32) -> u32 {
        // SAFETY: as in `jit_load`.
        let state = unsafe { &(*cpu).ctx.state };
        if let Some(shadow) = &self.shadow { return shadow::host_addr(self, shadow, state, va, info) }
        let is_code = |pa| self.code.as_ref().is_some_and(|c| c.is_code_page(pa));
        emit::host_addr(self.cores[state.cpu_id as usize].tlb(), &self.ram, state, va, info, is_code)
    }

    /// Translates queued blocks as one module and makes them available to both cores. Any thread
    /// may do this. Does nothing until `min` blocks are waiting; returns how many it took.
    pub fn compile(&self, compiler: &mut Compiler, min: usize, max: usize) -> usize {
        self.compile_with(compiler, min, max, |_, _| {})
    }
    /// The same; `prepare` gets each module and its number of blocks before the cores can see it.
    pub fn compile_with(&self, compiler: &mut Compiler, min: usize, max: usize, mut prepare: impl FnMut(&[u8], u32)) -> usize {
        let Some(code) = &self.code else { return 0 };
        let mut jobs = code.take_batch(&self.ram, min, max);
        let taken = jobs.len();
        let mut regions = Vec::with_capacity(taken);
        for job in std::mem::take(&mut jobs) {
            let region = translate::translate(job.key, &job.page, &compiler.config);
            if region.insns == 0 { code.refuse(job) } else {
                regions.push(region);
                jobs.push(job);
            }
        }
        if jobs.is_empty() { return taken }
        let Some(slots) = code.reserve(jobs.len() as u32) else {
            code.requeue(jobs);
            return 0;
        };
        let sources: Vec<_> = (slots.first()..).zip(&regions)
            .map(|(slot, region)| emit::Source { region, links: if self.shadow.is_some() { 0 } else { code.link_cells(slot) as u32 } }).collect();
        let wasm = compiler.emitter.emit(&sources).to_vec();
        let blocks = jobs.into_iter().zip(&regions).map(|(job, region)| {
            let page = region.key.va & !0xfff;
            let (start, end) = (region.span.0.wrapping_sub(page), region.span.1.wrapping_sub(page));
            NewBlock { job, start, end, exits: emit::links(region) }
        }).collect();
        prepare(&wasm, slots.count());
        code.publish(&self.ram, slots, blocks, wasm);
        taken
    }
}
/// Turns guest blocks into modules; reuses its buffers.
pub struct Compiler { emitter: emit::Emitter, config: translate::Config }
impl Compiler {
    /// `tail_calls`: the wasm engine has `return_call_indirect`.
    pub fn new(machine: &Machine, tail_calls: bool) -> Self {
        // Generated code runs in the emulator's own 32-bit address space.
        let ram_base = machine.ram.base() as usize as u32;
        Self { emitter: emit::Emitter::new(emit::Config { ram_base, tail_calls }), config: translate::Config::default() }
    }
}

// ---- Instruction fetch ----

/// Host address of the page instructions come from, so that straight-line code skips the TLB.
/// Dropped when the core passes `MAIL`, which every removal of a translation raises.
struct FetchPage { page: u32, epoch: u32, privileged: bool, host: *const u8 }
impl FetchPage {
    /// No page address has bit 0 set.
    const NONE: Self = Self { page: 1, epoch: 0, privileged: false, host: std::ptr::null() };

    /// The instruction at `next_pc` in the form `step` wants, and its length.
    #[inline]
    fn instruction(&mut self, cpu: &CpuState, vm: &mut Vm<Port>) -> Result<(u32, u32), Trap> {
        let pc = cpu.next_pc;
        if self.page != pc & !0xfff || self.epoch != cpu.tlb_epoch || self.privileged != cpu.privileged() { self.fill(cpu, vm)? }
        let offset = pc & 0xffc;
        // SAFETY: `fill` checked that the whole page is in DRAM, which outlives `self`. The offset
        // is below the page size and word aligned.
        let word = u32::from_le(unsafe { AtomicU32::from_ptr(self.host.add(offset as usize).cast_mut().cast()) }.load(Relaxed));
        if !cpu.thumb() { return Ok((word, 4)) }
        let first = if pc & 2 == 0 { word & 0xffff } else { word >> 16 };
        if !thumb::is_wide(first as u16) { return Ok((first, 2)) }
        let second = if pc & 2 == 0 {
            word >> 16
        } else if pc & 0xfff == 0xffe {
            vm.fetch(cpu, pc.wrapping_add(2), Size::Half)?
        } else {
            // SAFETY: as above; `pc + 2` is in the same page and halfword aligned.
            u16::from_le(unsafe { AtomicU16::from_ptr(self.host.add((pc & 0xfff) as usize + 2).cast_mut().cast()) }.load(Relaxed)).into()
        };
        Ok((first << 16 | second, 4))
    }
    #[cold]
    fn fill(&mut self, cpu: &CpuState, vm: &mut Vm<Port>) -> Result<(), Trap> {
        let abort = Trap::Fault(mmu::external_abort(Access::Fetch, cpu.next_pc));
        let pa = vm.fetch_address(cpu, cpu.next_pc)?;
        let offset = vm.ram.offset(pa & !0xfff, 0x1000).ok_or(abort)?;
        // SAFETY: `offset` is inside the allocation.
        let host = unsafe { vm.ram.base().add(offset as usize) };
        *self = Self { page: cpu.next_pc & !0xfff, epoch: cpu.tlb_epoch, privileged: cpu.privileged(), host };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev::Pins;
    use crate::jit::ir::{self, Region};
    use std::time::Instant;

    const CODE: u32 = DRAM_BASE + 0x1_0000;
    const VECTORS: u32 = DRAM_BASE + 0x2_0000;
    const DATA: u32 = DRAM_BASE + 0x3_0000;
    const DEVICE: u32 = 0x3000_1000;
    const AIC_CPU: u32 = aic::BASE + 0x2000;

    fn machine(clock: Clock) -> Machine { Machine::new(Config { ram_size: 0x20_0000, clock, ..Config::default() }).unwrap() }
    fn host_clock() -> Clock {
        let start = Instant::now();
        Clock::Host(Box::new(move || start.elapsed().as_nanos() as u64))
    }
    fn load(m: &Machine, pa: u32, code: &[u32]) {
        for (i, w) in code.iter().enumerate() { assert!(m.ram.write_u32(pa + i as u32 * 4, *w)) }
    }
    fn word(m: &Machine, pa: u32) -> u32 { m.ram.read_u32(pa).unwrap() }
    /// Starts `core` at `pc` with `regs` in r0 onwards.
    fn start(m: &Machine, core: usize, pc: u32, regs: &[(usize, u32)]) {
        m.launch(&m.cores[core], |cpu| {
            cpu.next_pc = pc;
            cpu.cp15.vbar = VECTORS;
            for &(r, v) in regs { cpu.r[r] = v }
        });
    }
    /// Runs in lockstep long enough for both cores to have gone to sleep for good.
    fn settle(m: &Machine) {
        assert_eq!(m.run_lockstep(1 << 20), RunExit::Budget);
        for core in &m.cores { assert!(core.parked.load(SeqCst) || lock(&core.local).waiting) }
    }
    /// Runs both cores and the devices on threads until `done`; false after ten seconds.
    fn run_threads(m: &Machine, done: impl Fn() -> bool) -> bool {
        std::thread::scope(|s| {
            for core in 0..CORES { s.spawn(move || while m.run(core, 1 << 20, None) != RunExit::Stopped {}); }
            s.spawn(|| while m.wait_devices(u64::MAX) != RunExit::Stopped { m.run_devices(); });
            let start = Instant::now();
            while !done() && start.elapsed() < Duration::from_secs(10) { std::thread::sleep(Duration::from_micros(200)) }
            m.stop();
        });
        done()
    }

    /// Records accesses; asserts IRQ 5 from a given time until register 0 is written.
    #[derive(Default)]
    struct Probe { log: Arc<Mutex<Vec<(u32, u32, Option<u32>)>>>, due: Option<u64> }
    impl Device for Probe {
        fn read(&mut self, _: &Ctx, offset: u32, size: Size) -> u32 {
            lock(&self.log).push((offset, size as u32, None));
            0x1234_5600 + offset
        }
        fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
            lock(&self.log).push((offset, size as u32, Some(value)));
            if offset == 0 { ctx.irq.set(5, false) }
        }
        fn deadline(&self) -> Option<u64> { self.due }
        fn tick(&mut self, ctx: &Ctx) {
            self.due = None;
            ctx.irq.set(5, true);
        }
    }

    // ldr r1,[r0]; add r1,#1; str r1,[r0,#4]; ldrb r2,[r0,#1]; strh r2,[r0,#8]; ldrex r3,[r0];
    // ldr r4,[r0,#0x10]; 1: wfi; b 1b
    const MMIO: &[u32] = &[
        0xe5901000, 0xe2811001, 0xe5801004, 0xe5d02001, 0xe1c020b8, 0xe1903f9f, 0xe5904010, 0xe320f003,
        0xeafffffd,
    ];
    #[test]
    fn registers_are_reached_with_offset_and_size_and_holes_read_zero() {
        let mut m = machine(Clock::Virtual);
        let probe = Probe::default();
        let log = probe.log.clone();
        m.attach("probe", probe, &[(DEVICE, 0x10, 0x100)]);
        load(&m, CODE, MMIO);
        start(&m, 0, CODE, &[(0, DEVICE), (4, 77)]);
        settle(&m);
        let cpu = m.cpu(0);
        assert_eq!((cpu.r[1], cpu.r[2], cpu.r[3], cpu.r[4]), (0x1234_5701, 1, 0x1234_5700, 0));
        assert_eq!(*lock(&log), [
            (0x100, 4, None), (0x104, 4, Some(0x1234_5701)), (0x101, 1, None), (0x108, 2, Some(1)),
            // LDREX reads the register exactly once.
            (0x100, 4, None),
        ]);
        assert_eq!(m.diagnostics().iter().filter(|d| d.starts_with("unmapped")).collect::<Vec<_>>(), ["unmapped read 0x30001010"]);
        assert_eq!(m.instructions(0), 8);
    }

    #[test]
    fn later_windows_cover_earlier_ones() {
        let mut m = machine(Clock::Virtual);
        let (outer, inner) = (Probe::default(), Probe::default());
        let logs = (outer.log.clone(), inner.log.clone());
        m.attach("outer", outer, &[(DEVICE, 0x100, 0)]);
        m.attach("inner", inner, &[(DEVICE + 0x20, 0x10, 0)]);
        for offset in [0x1c, 0x20, 0x2c, 0x30] { m.read_device(0, DEVICE + offset, Size::Word); }
        assert_eq!(*lock(&logs.0), [(0x1c, 4, None), (0x30, 4, None)]);
        assert_eq!(*lock(&logs.1), [(0, 4, None), (0xc, 4, None)]);
        assert_eq!(m.read_device(0, DEVICE + 0xfe, Size::Word), 0);
        assert_eq!(m.read_device(0, u32::MAX, Size::Byte), 0);
    }

    // CNTV_TVAL = 240; CNTV_CTL = 1; cpsie i; 1: wfi; b 1b
    const SET_TIMER: &[u32] = &[0xe3a000f0, 0xee0e0f13, 0xe3a00001, 0xee0e0f33, 0xf1080080, 0xe320f003, 0xeafffffd];
    // mrrc CNTVCT, r4, r5; CNTV_CTL = 0; add r7, #1; subs pc, lr, #4
    const TIMER_HANDLER: &[u32] = &[0xec554f1e, 0xe3a00000, 0xee0e0f33, 0xe2877001, 0xe25ef004];
    #[test]
    fn timer_interrupts_through_its_own_vector() {
        let m = machine(Clock::Virtual);
        load(&m, CODE, SET_TIMER);
        load(&m, VECTORS + 0x1c, TIMER_HANDLER);
        start(&m, 0, CODE, &[]);
        settle(&m);
        let cpu = m.cpu(0);
        assert_eq!((cpu.r[7], cpu.r[5], cpu.cpsr & 0x1f), (1, 0, 0x13));
        assert!((240..300).contains(&cpu.r[4]), "fired at {}", cpu.r[4]);
    }

    // AIC: target 5 to CPU 0, unmask 5; cpsie i; 1: wfi; b 1b
    const AIC: &[u32] = &[
        0xe3a01001, 0xe3a02a03, 0xe2822014, 0xe7801002, 0xe3a01020, 0xe3042180, 0xe7801002, 0xf1080080,
        0xe320f003, 0xeafffffd,
    ];
    // r4 = event; str r4,[r6]; add r7,#1; write the device's register 0; unmask 5; subs pc,lr,#4
    const AIC_HANDLER: &[u32] = &[
        0xe3a02a02, 0xe5904000, 0xe2822004, 0xe7904002, 0xe5864000, 0xe2877001, 0xe583a000, 0xe3a01020,
        0xe3042180, 0xe7801002, 0xe25ef004,
    ];
    #[test]
    fn device_interrupts_through_the_irq_vector_and_goes_before_the_timer() {
        let mut m = machine(Clock::Virtual);
        m.attach("probe", Probe { due: Some(5000), ..Probe::default() }, &[(DEVICE, 0x10, 0)]);
        load(&m, CODE, AIC);
        // Copies r7 to r8 on the way, so r8 tells how many IRQs came first.
        load(&m, VECTORS + 0x18, &[0xea000000, 0xea00000d]);
        load(&m, VECTORS + 0x20, AIC_HANDLER);
        // mov r8,r7; CNTV_CTL = 0; subs pc,lr,#4
        load(&m, VECTORS + 0x58, &[0xe1a08007, 0xe3a0b000, 0xee0ebf33, 0xe25ef004]);
        m.boot(|cpu| {
            (cpu.next_pc, cpu.cp15.vbar) = (CODE, VECTORS);
            (cpu.r[0], cpu.r[3], cpu.r[6], cpu.r[8]) = (aic::BASE, DEVICE, DATA, 99);
            (cpu.cp15.cntv_ctl, cpu.cp15.cntv_cval) = (1, 5000);
        });
        settle(&m);
        let cpu = m.cpu(0);
        assert_eq!((cpu.r[7], cpu.r[8], word(&m, DATA)), (1, 1, 1 << 16 | 5));
    }

    #[test]
    fn sleeping_core_wakes_for_its_timer_and_for_a_device_on_another_thread() {
        let mut m = machine(host_clock());
        m.attach("probe", Probe { due: Some(240_000), ..Probe::default() }, &[(DEVICE, 0x10, 0)]);
        load(&m, CODE, AIC);
        load(&m, VECTORS + 0x18, AIC_HANDLER);
        load(&m, CODE + 0x1000, SET_TIMER);
        load(&m, VECTORS + 0x100 + 0x1c, TIMER_HANDLER);
        start(&m, 0, CODE, &[(0, aic::BASE), (3, DEVICE), (6, DATA)]);
        m.launch(&m.cores[1], |cpu| (cpu.next_pc, cpu.cp15.vbar) = (CODE + 0x1000, VECTORS + 0x100));
        assert!(run_threads(&m, || word(&m, DATA) != 0 && m.instructions(1) >= 12));
        assert_eq!((m.cpu(0).r[7], m.cpu(1).r[7]), (1, 1));
        assert!(m.cpu(1).r[4] < 2_400_000, "timer was {} ticks late", m.cpu(1).r[4]);
        // Asleep, not spinning.
        assert!(m.instructions(0) + m.instructions(1) < 1000);
    }

    // r5 = 2; PMGR + 0x1214 = r5; PMGR + 0x1220 = r5
    const START_SECOND: &[u32] = &[0xe3a05002, 0xe5845214, 0xe5845220];
    // MPIDR selects: core 1 loads r0-r2 from behind the code and jumps to r2.
    const RESET: &[u32] = &[0xee105fb0, 0xe20550ff, 0xe28f400c, 0xe8940007, 0xe3550001, 0x012fff12, 0xeafffffe];
    // 1: ldrex r2,[r0]; add r2,#1; strex r3,r2,[r0]; cmp r3,#0; bne 1b; subs r1,#1; bne 1b; 2: wfi; b 2b
    const COUNT: &[u32] = &[
        0xe1902f9f, 0xe2822001, 0xe1803f92, 0xe3530000, 0x1afffffa, 0xe2511001, 0x1afffff8, 0xe320f003,
        0xeafffffd,
    ];
    fn counting_machine(clock: Clock, rounds: u32) -> Machine {
        let m = machine(clock);
        load(&m, RESET_VECTOR, RESET);
        load(&m, RESET_VECTOR + RESET.len() as u32 * 4, &[DATA, rounds, CODE + 12]);
        load(&m, CODE, START_SECOND);
        load(&m, CODE + 12, COUNT);
        start(&m, 0, CODE, &[(0, DATA), (1, rounds), (4, 0x3f10_1000)]);
        m
    }
    #[test]
    fn two_cores_count_with_exclusives() {
        const ROUNDS: u32 = 200_000;
        let m = counting_machine(host_clock(), ROUNDS);
        run_threads(&m, || word(&m, DATA) == 2 * ROUNDS);
        assert_eq!((word(&m, DATA), m.cpu(1).cpu_id), (2 * ROUNDS, 1));

        let run = || {
            let m = counting_machine(Clock::Virtual, 5000);
            settle(&m);
            (word(&m, DATA), m.instructions(0), m.instructions(1), m.now(), m.cpu(1))
        };
        let first = run();
        assert_eq!(first.0, 10_000);
        assert_eq!(first, run());
    }

    #[test]
    fn core_switched_off_stops_at_wfi_and_restarts_at_the_reset_vector() {
        let m = counting_machine(Clock::Virtual, 10);
        settle(&m);
        m.write_device(0, PMGR_CORE_OFF, Size::Word, 2);
        // Running cores ignore a second start.
        m.write_device(0, PMGR_CORE_ON, Size::Word, 1);
        settle(&m);
        assert_eq!(word(&m, DATA), 20);
        assert!(m.cores[1].parked.load(SeqCst));
        m.write_device(0, PMGR_CORE_ON, Size::Word, 2);
        settle(&m);
        assert_eq!(word(&m, DATA), 30);
    }

    const PAGES: [u32; 2] = [DRAM_BASE + 0x4_0000, DRAM_BASE + 0x4_1000];
    const L1: u32 = DRAM_BASE + 0x4000;
    const L2: u32 = DRAM_BASE + 0x8000;
    const REMAPPED: u32 = 0x0010_0000;
    /// Identity sections for DRAM and arm-io; `REMAPPED` maps to page 0, which holds 0. Page 1 holds 1.
    fn mapped_machine(clock: Clock) -> Machine {
        let m = machine(clock);
        for i in (0x300..0x400).chain(0x800..0x802) { load(&m, L1 + i * 4, &[i << 20 | 0xc02]) }
        load(&m, L1 + (REMAPPED >> 20) * 4, &[L2 | 1]);
        load(&m, L2, &[PAGES[0] | 0x32]);
        load(&m, PAGES[1], &[1]);
        m
    }
    fn start_mapped(m: &Machine, core: usize, pc: u32, regs: &[(usize, u32)]) {
        start(m, core, pc, regs);
        let core = &m.cores[core];
        let mut local = lock(&core.local);
        let cpu = core.state(&mut local);
        (cpu.cp15.ttbr0, cpu.cp15.ttbr1, cpu.cp15.dacr) = (L1, L1, 1);
        cpu.cp15.sctlr |= 1;
        cpu.tlb_epoch += 1;
    }
    // For n in 1..=r5: map page n & 1, TLBIMVAAIS, DSB, publish n, wait until it is acknowledged.
    const REMAP: &[u32] = &[
        0xe3a06000, 0xe2866001, 0xe3160001, 0x01a07001, 0x11a07002, 0xe5807000, 0xf57ff04f, 0xee083f73,
        0xf57ff04f, 0xf57ff06f, 0xe5846000, 0xe5948004, 0xe1580006, 0x1afffffc, 0xe1560005, 0x1afffff0,
        0xe320f003, 0xeafffffd,
    ];
    // Reads the page all the time; once n appears the page must hold n & 1. Errors go to [r4,#8].
    const WATCH: &[u32] = &[
        0xe5938000, 0xe5946000, 0xf57ff05f, 0xe5937000, 0xe156000a, 0x0afffff9, 0xe1a0a006, 0xe2068001,
        0xe1570008, 0x12899001, 0xe5849008, 0xf57ff05f, 0xe5846004, 0xe1560005, 0x1afffff0, 0xe320f003,
        0xeafffffd,
    ];
    #[test]
    fn broadcast_invalidation_is_complete_on_the_other_core_after_dsb() {
        const ROUNDS: u32 = 20_000;
        let prepare = |clock| {
            let m = mapped_machine(clock);
            load(&m, CODE, REMAP);
            load(&m, CODE + 0x1000, WATCH);
            let regs = [(0, L2), (1, PAGES[0] | 0x32), (2, PAGES[1] | 0x32), (3, REMAPPED), (4, DATA), (5, ROUNDS)];
            start_mapped(&m, 0, CODE, &regs);
            start_mapped(&m, 1, CODE + 0x1000, &regs);
            m
        };
        let result = |m: &Machine| (word(m, DATA + 4), word(m, DATA + 8));
        let m = prepare(host_clock());
        assert!(run_threads(&m, || word(&m, DATA + 4) == ROUNDS), "stuck at {:?}", result(&m));
        assert_eq!(result(&m), (ROUNDS, 0));
        let m = prepare(Clock::Virtual);
        while result(&m).0 != ROUNDS { assert_eq!(m.run_lockstep(1 << 20), RunExit::Budget) }
        assert_eq!(result(&m).1, 0);
    }

    // r1 times TLBIALLIS and DSB, then store r2 to [r0] and sleep.
    const BROADCAST: &[u32] = &[0xee080f13, 0xf57ff04f, 0xe2511001, 0x1afffffb, 0xe5802000, 0xe320f003, 0xeafffffd];
    #[test]
    fn simultaneous_broadcasts_do_not_deadlock() {
        let m = mapped_machine(host_clock());
        load(&m, CODE, BROADCAST);
        for core in 0..2 { start_mapped(&m, core, CODE, &[(0, DATA + core as u32 * 4), (1, 20_000), (2, 1)]) }
        assert!(run_threads(&m, || word(&m, DATA) & word(&m, DATA + 4) == 1));
    }

    // Unmask IPIs, read the page, say so, wfi; then [r4,#8] = page, [r4,#12] = AIC's idea of the CPU.
    const SLEEPER: &[u32] = &[
        0xe3a01001, 0xe5801028, 0xe5938000, 0xe5841004, 0xe320f003, 0xe5937000, 0xe5906000, 0xe584600c,
        0xe5847008, 0xe320f003, 0xeafffffd,
    ];
    // Wait for the sleeper, remap, r5 times TLBIMVAAIS and DSB, then an IPI to core 1.
    const WAKER: &[u32] = &[
        0xe5946004, 0xe3560000, 0x0afffffc, 0xe5801000, 0xee083f73, 0xf57ff04f, 0xe2555001, 0x1afffffb,
        0xe3a06002, 0xe5896008, 0xe320f003, 0xeafffffd,
    ];
    #[test]
    fn broadcast_to_a_sleeping_core_and_ipi_wake() {
        let m = mapped_machine(host_clock());
        load(&m, CODE, WAKER);
        load(&m, CODE + 0x1000, SLEEPER);
        start_mapped(&m, 0, CODE, &[(0, L2), (1, PAGES[1] | 0x32), (3, REMAPPED), (4, DATA), (5, 100_000), (9, AIC_CPU)]);
        start_mapped(&m, 1, CODE + 0x1000, &[(0, AIC_CPU), (3, REMAPPED), (4, DATA)]);
        assert!(run_threads(&m, || word(&m, DATA + 8) != 0));
        assert_eq!((word(&m, DATA + 8), word(&m, DATA + 12)), (1, 1));
    }

    struct Answer;
    impl Hypercall for Answer {
        fn call(&self, _: &Ctx, cpu: &mut CpuState, number: u32) -> Result<HypercallResult, Trap> {
            if number != 7 { return Err(Trap::Undefined) }
            cpu.r[0] += 1;
            Ok(if cpu.r[0] < 3 { HypercallResult::Retry } else { HypercallResult::Done })
        }
    }
    #[test]
    fn hypercalls_retry_and_refuse() {
        let mut m = machine(Clock::Virtual);
        m.set_hypercall(Box::new(Answer));
        // hvc #7; mov r1,r0; hvc #9
        load(&m, CODE, &[0xe1400077, 0xe1a01000, 0xe1400079]);
        // Undefined vector: mov r2,lr; 1: wfi; b 1b
        load(&m, VECTORS + 4, &[0xe1a0200e, 0xe320f003, 0xeafffffd]);
        start(&m, 0, CODE, &[]);
        settle(&m);
        let cpu = m.cpu(0);
        assert_eq!((cpu.r[1], cpu.r[2], cpu.cpsr & 0x1f), (3, CODE + 12, 0x1b));
    }

    #[test]
    fn the_guest_is_asked_to_shut_down_on_its_console_once_it_waits_for_that() {
        let m = machine(Clock::Virtual);
        for (offset, value) in [(0, 3), (4, 5)] { m.write_device(0, uart::BASE[5] + offset, Size::Word, value) }
        // hvc #0x4e43; 1: ldr r3,[r0,#0x10]; tst r3,#1; beq 1b; ldr r3,[r0,#0x24]; strb r3,[r1],#1; b 1b
        load(&m, CODE, &[0xe144e473, 0xe5903010, 0xe3130001, 0x0afffffc, 0xe5903024, 0xe4c13001, 0xeafffff9]);
        start(&m, 0, CODE, &[(0, uart::BASE[5]), (1, DATA)]);
        let received = || {
            assert_eq!(m.run_lockstep(1 << 14), RunExit::Budget);
            let mut bytes = [0; 8];
            assert!(m.ram.read(DATA, &mut bytes));
            bytes
        };
        assert!(!m.shut_down(), "nobody listens yet");
        assert_eq!(received(), [0; 8], "and nothing is left for later");
        assert!(m.shut_down());
        assert_eq!(&received(), b"stop\n\0\0\0");
    }

    /// Stands in for generated code: every function counts r1 down like `COUNTDOWN`.
    struct Countdown { calls: Arc<AtomicU32> }
    impl crate::jit::WasmHost for Countdown {
        fn instantiate(&mut self, _: &[u8]) -> Result<u32, String> { unreachable!() }
        fn release(&mut self, _: u32) {}
    }
    impl BlockHost for Countdown {
        fn install(&mut self, module: &[u8], _: u32, _: u32) -> Result<(), InstallError> {
            assert!(module.starts_with(b"\0asm"));
            Ok(())
        }
        fn release_range(&mut self, _: u32, _: u32) {}
    }
    impl CodeHost for Countdown {
        unsafe fn call(&mut self, _: u32, cpu: *mut JitCpu) -> i32 {
            self.calls.fetch_add(1, Relaxed);
            // SAFETY: the caller's contract.
            let (state, budget, attention) = unsafe { (&mut (*cpu).ctx.state, &mut (*cpu).budget, &(*cpu).attention) };
            while *budget > 0 && attention.load(SeqCst) == 0 {
                state.r[1] -= 1;
                *budget -= 2;
                if state.r[1] == 0 {
                    state.next_pc += 8;
                    return BlockExit::Interpret as i32;
                }
            }
            BlockExit::Next as i32
        }
    }
    #[test]
    fn hot_code_runs_translated_until_it_is_overwritten() {
        // 1: subs r1,#1; bne 1b; mov r1,r2; str r4,[r3]; mov r5,#1; 2: wfi; b 2b
        const COUNTDOWN: &[u32] = &[0xe2511001, 0x1afffffd, 0xe1a01002, 0xe5834000, 0xe3a05001, 0xe320f003, 0xeafffffd];
        const ROUNDS: u32 = 3_000_000;
        let jit = cache::Config { slots: 64, hot: 4, ..cache::Config::default() };
        let m = Machine::new(Config { ram_size: 0x20_0000, clock: host_clock(), jit: Some(jit), ..Config::default() }).unwrap();
        load(&m, CODE, COUNTDOWN);
        // Turns the first instruction into "subs r1,#2".
        start(&m, 0, CODE, &[(1, ROUNDS), (2, 7), (3, CODE), (4, 0xe2511002)]);
        let calls = Arc::new(AtomicU32::new(0));
        let mut engine = JitEngine::new(&m, 0, Countdown { calls: calls.clone() }, 100).unwrap();
        let mut compiler = Compiler::new(&m, true);
        for _ in 0..10_000 {
            if m.cpu(0).r[5] == 1 { break }
            m.run(0, 4096, Some(&mut engine));
            m.compile(&mut compiler, 1, 16);
        }
        let cpu = m.cpu(0);
        assert_eq!((cpu.r[1], cpu.r[5]), (7, 1));
        assert!(calls.load(Relaxed) > 100);
        assert_eq!(m.instructions(0), 2 * u64::from(ROUNDS) + 4);
        let stats = m.code().unwrap().stats();
        assert!(stats.published >= 1 && stats.killed >= 1, "{stats:?}");
    }

    /// Table index of slot 0 for `Evaluator`.
    const TABLE: u32 = 100;
    /// Runs translated blocks without a wasm engine: evaluates their IR and follows link cells and the
    /// jump cache as generated code does. Memory is left to the interpreter. A module holds its number
    /// in `regions`.
    struct Evaluator<'a> {
        code: &'a CodeCache,
        regions: &'a Mutex<Vec<Vec<Region>>>,
        table: Vec<Option<(usize, usize)>>,
        /// Addresses of the blocks that ran.
        ran: &'a Mutex<BTreeSet<u32>>,
    }
    impl crate::jit::WasmHost for Evaluator<'_> {
        fn instantiate(&mut self, _: &[u8]) -> Result<u32, String> { unreachable!() }
        fn release(&mut self, _: u32) {}
    }
    impl BlockHost for Evaluator<'_> {
        fn install(&mut self, module: &[u8], base: u32, count: u32) -> Result<(), InstallError> {
            let module = u32::from_le_bytes(module.try_into().unwrap()) as usize;
            for i in 0..count as usize { self.table[(base - TABLE) as usize + i] = Some((module, i)) }
            Ok(())
        }
        fn release_range(&mut self, base: u32, count: u32) { self.table[(base - TABLE) as usize..][..count as usize].fill(None) }
    }
    impl CodeHost for Evaluator<'_> {
        unsafe fn call(&mut self, mut index: u32, cpu: *mut JitCpu) -> i32 {
            // SAFETY: the caller's contract.
            let cpu = unsafe { &mut *cpu };
            let regions = lock(self.regions);
            while cpu.budget > 0 && cpu.attention.load(SeqCst) == 0 {
                let Some((module, i)) = self.table[(index - TABLE) as usize] else { break };
                let region = &regions[module][i];
                lock(self.ran).insert(region.key.va);
                cpu.budget -= region.insns as i32;
                let mut nothing = ir::eval::Flat { base: 0, bytes: vec![], faults: vec![] };
                let state = &mut cpu.ctx.state;
                if ir::eval::run(region, state, &mut nothing, 64) != BlockExit::Next { return BlockExit::Interpret as i32 }
                let (pc, flags) = (state.next_pc, translate::key_flags(state) | region.key.flags & translate::KEY_WRITABLE);
                let link = emit::links(region).iter().position(|l| l.is_some_and(|l| (l.va, l.flags) == (pc, flags)));
                index = match link {
                    // SAFETY: the address of an atomic in the cache.
                    Some(l) => unsafe { &*(self.code.link_cells(index - TABLE) as *const AtomicU32).add(l) }.load(SeqCst),
                    None => cpu.jump_target(pc | flags & translate::KEY_THUMB, flags).unwrap_or(0),
                };
                if index == 0 { break }
            }
            BlockExit::Next as i32
        }
    }
    /// `Machine::compile` for an `Evaluator`.
    fn translate_queued(m: &Machine, regions: &Mutex<Vec<Vec<Region>>>) {
        let code = m.code().unwrap();
        let (mut module, mut blocks) = (Vec::new(), Vec::new());
        for job in code.take_batch(&m.ram, 1, 16) {
            let region = translate::translate(job.key, &job.page, &translate::Config::default());
            if region.insns == 0 { code.refuse(job); continue }
            let (start, end) = (region.span.0 - (region.key.va & !0xfff), region.span.1 - (region.key.va & !0xfff));
            blocks.push(NewBlock { job, start, end, exits: emit::links(&region) });
            module.push(region);
        }
        if blocks.is_empty() { return }
        let slots = code.reserve(blocks.len() as u32).unwrap();
        let mut regions = lock(regions);
        let number = regions.len() as u32;
        regions.push(module);
        code.publish(&m.ram, slots, blocks, number.to_le_bytes().into());
    }

    // A function that returns 1 is hooked, so that callers get 2: by a jump over its first bytes, as
    // MSHookFunction writes it, or by another page in its place.
    const RETURN_1: u32 = 0xe3a0_0001;
    const BX_LR: u32 = 0xe12f_ff1e;
    /// ldr pc,[pc,#-4], followed by the target.
    const JUMP: u32 = 0xe51f_f004;
    /// Thumb: bx pc; nop. ARM code follows.
    const BX_PC: u32 = 0x46c0_4778;
    const TARGET: u32 = CODE + 0x800;
    const FORMER_TARGET: u32 = CODE + 0x900;
    /// Physical pages behind the two at `REMAPPED`, and those that replace them.
    const OLD: [u32; 2] = [DRAM_BASE + 0x4_0000, DRAM_BASE + 0x4_1000];
    const NEW: [u32; 2] = [DRAM_BASE + 0x4_2000, DRAM_BASE + 0x4_3000];
    /// Read-only, not global small page.
    const READ_ONLY: u32 = 0xa32;
    const READ_WRITE: u32 = 0x832;
    const DSB: u32 = 0xf57f_f04f;
    // Maintenance with the operand in r8 or r9.
    const ICIMVAU: [u32; 2] = [0xee07_8f35, 0xee07_9f35];
    const ICIALLUIS: u32 = 0xee07_8f11;
    const DCCISW: u32 = 0xee07_8f5e;
    const TLBIMVAIS: u32 = 0xee08_8f33;
    const TLBIMVAAIS: u32 = 0xee08_8f73;
    const TLBIASIDIS: u32 = 0xee08_9f53;
    const TLBIALLIS: u32 = 0xee08_8f13;
    struct Hook {
        what: &'static str,
        /// Memory at the start.
        memory: &'static [(u32, &'static [u32])],
        /// Address of the function, with bit 0 set for Thumb.
        function: u32,
        /// What core 1 then does: up to four stores, a DSB and maintenance.
        stores: &'static [(u32, u32)],
        operands: [u32; 2],
        maintenance: &'static [u32],
    }
    const IN_PAGE: &[(u32, &[u32])] = &[(OLD[0], &[RETURN_1, BX_LR]), (NEW[0], &[JUMP, TARGET])];
    const REPLACE: &[(u32, u32)] = &[(L2, NEW[0] | READ_ONLY)];
    // mov r12,lr; bl 1f; bx r12; nop; 1: mov r0,#1; bx lr
    const CALLER: &[(u32, &[u32])] = &[(OLD[0], &[0xe1a0_c00e, 0xeb00_0001, 0xe12f_ff1c, 0xe320_f000, RETURN_1, BX_LR])];
    const HOOKS: &[Hook] = &[
        Hook {
            what: "ARM, by address", memory: IN_PAGE, function: REMAPPED, stores: &[(OLD[0], JUMP), (OLD[0] + 4, TARGET)],
            operands: [REMAPPED, 0], maintenance: &[ICIMVAU[0]],
        },
        Hook {
            what: "ARM, data cache by set and way", memory: IN_PAGE, function: REMAPPED, stores: &[(OLD[0], JUMP), (OLD[0] + 4, TARGET)],
            operands: [0, 0], maintenance: &[DCCISW, DSB, ICIALLUIS],
        },
        Hook {
            what: "Thumb", memory: &[(OLD[0], &[0x4770_2001, 0xbf00_bf00, 0xbf00_bf00])], function: REMAPPED | 1,
            stores: &[(OLD[0], BX_PC), (OLD[0] + 4, JUMP), (OLD[0] + 8, TARGET)], operands: [REMAPPED, 0], maintenance: &[ICIMVAU[0]],
        },
        Hook {
            what: "only the target, which is data", memory: &[(OLD[0], &[JUMP, FORMER_TARGET])], function: REMAPPED,
            stores: &[(OLD[0] + 4, TARGET)], operands: [0, 0], maintenance: &[],
        },
        Hook {
            what: "across a page boundary", memory: &[(OLD[0] + 0xffc, &[RETURN_1]), (OLD[1], &[BX_LR])], function: REMAPPED + 0xffc,
            stores: &[(OLD[0] + 0xffc, JUMP), (OLD[1], TARGET)], operands: [REMAPPED + 0xffc, REMAPPED + 0x1000], maintenance: &ICIMVAU,
        },
        Hook {
            what: "callee reached through a link", memory: CALLER, function: REMAPPED,
            stores: &[(OLD[0] + 0x10, JUMP), (OLD[0] + 0x14, TARGET)], operands: [REMAPPED + 0x10, 0], maintenance: &[ICIMVAU[0]],
        },
        Hook {
            what: "caller with a linked callee", memory: CALLER, function: REMAPPED, stores: &[(OLD[0], JUMP), (OLD[0] + 4, TARGET)],
            operands: [REMAPPED, 0], maintenance: &[ICIMVAU[0]],
        },
        Hook {
            what: "through its own address, writable for a moment", memory: IN_PAGE, function: REMAPPED,
            stores: &[(L2, OLD[0] | READ_WRITE), (REMAPPED, JUMP), (REMAPPED + 4, TARGET), (L2, OLD[0] | READ_ONLY)],
            operands: [REMAPPED, REMAPPED], maintenance: &[TLBIMVAIS, DSB, ICIMVAU[1]],
        },
        Hook { what: "other page, by address and ASID", memory: IN_PAGE, function: REMAPPED, stores: REPLACE, operands: [REMAPPED, 0], maintenance: &[TLBIMVAIS] },
        Hook { what: "other page, by address", memory: IN_PAGE, function: REMAPPED, stores: REPLACE, operands: [REMAPPED, 0], maintenance: &[TLBIMVAAIS] },
        Hook { what: "other page, by ASID", memory: IN_PAGE, function: REMAPPED, stores: REPLACE, operands: [0, 0], maintenance: &[TLBIASIDIS] },
        Hook { what: "other page, everything", memory: IN_PAGE, function: REMAPPED, stores: REPLACE, operands: [0, 0], maintenance: &[TLBIALLIS] },
        Hook {
            // nop; mov.w r0,#1; bx lr, whose second half and end are in the replaced page.
            what: "Thumb instruction across pages, only the second replaced",
            memory: &[(OLD[0] + 0xffc, &[0xf04f_bf00]), (OLD[1], &[0x4770_0001]), (NEW[1], &[0x4770_0002])], function: REMAPPED + 0xffd,
            stores: &[(L2 + 4, NEW[1] | READ_ONLY)], operands: [REMAPPED + 0x1000, 0], maintenance: &[TLBIMVAIS],
        },
        Hook {
            // The new page adds 1 before it returns.
            what: "code that runs on into a replaced page",
            memory: &[(OLD[0] + 0xff8, &[RETURN_1, 0xe320_f000]), (OLD[1], &[BX_LR]), (NEW[1], &[0xe280_0001, BX_LR])], function: REMAPPED + 0xff8,
            stores: &[(L2 + 4, NEW[1] | READ_ONLY)], operands: [REMAPPED + 0x1000, 0], maintenance: &[TLBIMVAIS],
        },
    ];
    #[test]
    fn a_function_hooked_by_the_other_core_never_runs_in_its_old_form() {
        // 1: blx r3; cmp r0,#1; addeq r10,r10,#1; cmp r0,#2; addeq r9,r9,#1; b 1b
        const CALLS: &[u32] = &[0xe12f_ff33, 0xe350_0001, 0x028a_a001, 0xe350_0002, 0x0289_9001, 0xeaff_fff9];
        for hook in HOOKS {
            let jit = cache::Config { slots: 256, hot: 2, ..cache::Config::default() };
            let m = Machine::new(Config { ram_size: 0x20_0000, clock: host_clock(), jit: Some(jit), ..Config::default() }).unwrap();
            for i in (0x300..0x400).chain(0x800..0x802) { load(&m, L1 + i * 4, &[i << 20 | 0xc02]) }
            load(&m, L1 + (REMAPPED >> 20) * 4, &[L2 | 1]);
            load(&m, L2, &OLD.map(|page| page | READ_ONLY));
            load(&m, CODE, CALLS);
            load(&m, TARGET, &[0xe3a0_0002, BX_LR]);
            load(&m, FORMER_TARGET, &[RETURN_1, BX_LR]);
            for (at, words) in hook.memory { load(&m, *at, words) }
            // The stores with address and value in r0 and r1, r2 and r3, ...; then wfi for ever.
            let mut program: Vec<u32> = (0..hook.stores.len() as u32).map(|i| 0xe580_0000 | 2 * i << 16 | (2 * i + 1) << 12).collect();
            program.push(DSB);
            program.extend_from_slice(hook.maintenance);
            program.extend([DSB, 0xf57f_f06f, 0xe320_f003, 0xeaff_fffd]);
            load(&m, CODE + 0x1000, &program);
            let mut regs: Vec<_> = hook.stores.iter().flat_map(|&(at, v)| [at, v]).enumerate().collect();
            regs.extend([(8, hook.operands[0]), (9, hook.operands[1])]);

            let (regions, ran) = (Mutex::default(), Mutex::default());
            let host = Evaluator { code: m.code().unwrap(), regions: &regions, table: vec![None; 256], ran: &ran };
            let mut engine = JitEngine::new(&m, 0, host, TABLE).unwrap();
            let mut call = |rounds| for _ in 0..rounds {
                m.run(0, 500, Some(&mut engine));
                translate_queued(&m, &regions);
            };
            let counts = || (m.cpu(0).r[10], m.cpu(0).r[9]);
            start_mapped(&m, 0, CODE, &[(3, hook.function)]);
            call(100);
            let before = counts();
            assert!(before.0 > 1000 && before.1 == 0, "{}: {before:?}", hook.what);
            assert!(lock(&ran).contains(&(hook.function & !1)), "{}: not translated", hook.what);

            start_mapped(&m, 1, CODE + 0x1000, &regs);
            while !lock(&m.cores[1].local).waiting { m.run(1, 100, None); }
            lock(&ran).clear();
            call(400);
            let after = counts();
            // One call may have been under way.
            assert!(after.0 <= before.0 + 1 && after.1 > 1000, "{}: {before:?}, then {after:?}", hook.what);
            assert!(lock(&ran).iter().any(|va| [hook.function & !1, TARGET].contains(va)), "{}: not translated again", hook.what);
        }
    }

    /// Read-only storage whose blocks arrive at random times after they are first asked for.
    struct Fickle { arrivals: Mutex<HashMap<u64, Instant>>, random: AtomicU64 }
    const FICKLE_BLOCK: u64 = 4096;
    /// Byte `at` of the disk.
    fn disk_byte(at: u64) -> u8 { (at / 512 * 7 ^ at) as u8 }
    impl ReadAt for Fickle {
        fn len(&self) -> u64 { 64 << 20 }
        fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
            let mut arrivals = lock(&self.arrivals);
            let mut ready = true;
            for block in offset / FICKLE_BLOCK..(offset + out.len() as u64).div_ceil(FICKLE_BLOCK) {
                let at = *arrivals.entry(block).or_insert_with(|| {
                    let r = self.random.fetch_add(0x9e37_79b9_7f4a_7c15, Relaxed).wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 40;
                    // A quarter is there at once, some take ten times as long.
                    let us = match r % 16 { 0..4 => 0, 4..15 => r / 16 % 300, _ => r / 16 % 3000 };
                    Instant::now() + Duration::from_micros(us)
                });
                ready &= Instant::now() >= at;
            }
            if !ready { return Err(IoError::Pending) }
            for (at, b) in (offset..).zip(out) { *b = disk_byte(at) }
            Ok(())
        }
    }
    impl WriteAt for Fickle {
        fn write_at(&self, _: u64, _: &[u8]) -> Result<(), IoError> { Err(IoError::Pending) }
        fn flush(&self) -> Result<(), IoError> { Ok(()) }
    }

    // For each of r3 commands at r2, 0x80 bytes apart: activate its three descriptors with the tokens at
    // +0x60, then sleep with interrupts masked until the last is done, acknowledging EHCI's interrupt
    // through the AIC. Counts commands at [r4].
    const DISK_DRIVER: &[u32] = &[
        0xe5926060, 0xe5927064, 0xe5928068, 0xe5826008, 0xe5827028, 0xe5828048, 0xf57ff05f, 0xe320f003,
        0xe5906004, 0xe156000a, 0x1a000003, 0xe5917014, 0xe5817014, 0xe3a07a01, 0xe5857000, 0xf57ff05f,
        0xe5926048, 0xe3160080, 0x1afffff3, 0xe2899001, 0xe5849000, 0xe2822080, 0xe2533001, 0x1affffe7,
        0xe320f003, 0xeafffffd,
    ];
    // For ever: TLBIALLIS, DSB, timer in r1 ticks, wfi, count at [r4].
    const NOISE: &[u32] = &[
        0xee080f13, 0xf57ff04f, 0xee0e1f13, 0xee0e2f33, 0xe320f003, 0xe2899001, 0xe5849000, 0xeafffff7,
    ];
    /// Longest time one read may take, on a busy host too.
    const READ_LIMIT: Duration = Duration::from_secs(5);
    /// Storage takes 0.2 ms on average. A core or device thread that misses its wake-up looks again only
    /// after 10 ms, so this tells whether wake-ups arrive.
    const AVERAGE_LIMIT: Duration = Duration::from_millis(5);
    #[test]
    fn disk_reads_complete_while_storage_is_late_and_the_other_core_broadcasts() {
        const COMMANDS: u32 = 3000;
        const HUB: u32 = usb_phy::EHCI_BASE;
        const QUEUES: u32 = DRAM_BASE + 0x5_0000;
        const HEAD: u32 = QUEUES;
        const CONTROL: u32 = QUEUES + 0x80;
        const BULK_IN: u32 = QUEUES + 0x100;
        const BULK_OUT: u32 = QUEUES + 0x180;
        const SETUP: u32 = QUEUES + 0x200;
        const WORK: u32 = DRAM_BASE + 0x10_0000;
        const WRAPPERS: u32 = DRAM_BASE + 0x20_0000;
        const BUFFERS: u32 = DRAM_BASE + 0x40_0000;
        // Token bits; OUT is 0.
        const ACTIVE: u32 = 0xc80;
        const IN: u32 = 1 << 8;
        const IOC: u32 = 1 << 15;
        const LEN: u32 = 4096;

        let disk = Arc::new(Fickle { arrivals: Mutex::default(), random: AtomicU64::new(1) });
        let m = Machine::new(Config { ram_size: 0x100_0000, clock: host_clock(), disk: Some(disk), ..Config::default() }).unwrap();
        let hub = |offset, value| m.write_device(0, HUB + offset, Size::Word, value);
        // Route the ports here, then power and reset the disk's.
        let port = 0x54 + (DISK_PORT as u32 - 1) * 4;
        for (offset, value) in [(0x50, 1), (port, 1 << 12), (port, 1 << 12 | 1 << 8 | 2), (port, 1 << 12)] { hub(offset, value) }
        for (queue, next, info, first) in [
            (HEAD, CONTROL, 1 << 15, 1), (CONTROL, BULK_IN, 64 << 16 | 1 << 14, SETUP),
            (BULK_IN, BULK_OUT, 512 << 16 | 1 << 8, WORK + 0x20), (BULK_OUT, HEAD, 512 << 16 | 2 << 8, WORK),
        ] {
            load(&m, queue, &[next | 2, info | 2 << 12, 1 << 30, 0, first, 1, if queue == HEAD { 0x40 } else { 0 }]);
        }
        // SET_CONFIGURATION 1: a setup packet and an empty reply.
        load(&m, SETUP + 0x80, &[0x0001_0900, 0]);
        load(&m, SETUP + 0x20, &[1, 1, 1 << 31 | IN | ACTIVE]);
        load(&m, SETUP, &[SETUP + 0x20, 1, 8 << 16 | 2 << 8 | ACTIVE, SETUP + 0x80]);

        let block = |i: u32| i.wrapping_mul(2_654_435_761) % (64 << 11);
        for i in 0..COMMANDS {
            let (at, wrapper, buffer) = (WORK + i * 0x80, WRAPPERS + i * 0x40, BUFFERS + i * LEN);
            // READ(10) of 8 blocks.
            let lba = block(i).to_be_bytes();
            let mut command = [0; 32];
            command[..4].copy_from_slice(b"USBC");
            command[4..12].copy_from_slice(&[i.to_le_bytes(), LEN.to_le_bytes()].concat());
            command[12..].copy_from_slice(&[0x80, 0, 10, 0x28, 0, lba[0], lba[1], lba[2], lba[3], 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0]);
            assert!(m.ram.write(wrapper, &command));
            load(&m, at, &[at + 0x80, 1, 0, wrapper]);
            load(&m, at + 0x20, &[at + 0x40, 1, 0, buffer, buffer + 0x1000]);
            load(&m, at + 0x40, &[at + 0xa0, 1, 0, wrapper + 0x20]);
            load(&m, at + 0x60, &[31 << 16 | ACTIVE, LEN << 16 | IN | ACTIVE, 13 << 16 | IN | IOC | ACTIVE]);
        }
        for (offset, value) in [(0x18, 0), (0x28, HEAD), (0x10, 1 | 1 << 5)] { hub(offset, value) }
        while word(&m, SETUP + 0x28) & 0x80 != 0 { m.run_devices(); }
        assert_eq!(word(&m, SETUP + 0x28) & 0xff, 0);
        // EHCI's interrupt goes to core 0, whose driver starts now.
        let irq = usb_phy::EHCI_IRQ as u32;
        hub(0x14, 0x3f);
        hub(0x18, 0x13);
        m.write_device(0, aic::BASE + 0x3000 + irq * 4, Size::Word, 1);
        m.write_device(0, aic::BASE + 0x4180, Size::Word, 1 << irq);
        load(&m, CODE, DISK_DRIVER);
        load(&m, CODE + 0x1000, NOISE);
        let unmask = aic::BASE + 0x4180;
        start(&m, 0, CODE, &[(0, AIC_CPU), (1, HUB), (2, WORK), (3, COMMANDS), (4, DATA), (5, unmask), (10, 1 << 16 | irq)]);
        start(&m, 1, CODE + 0x1000, &[(1, 700), (2, 1), (4, DATA + 4)]);

        let mut slowest = Duration::ZERO;
        let progress = Mutex::new((0, Instant::now()));
        let begin = Instant::now();
        std::thread::scope(|s| {
            for core in 0..CORES { let m = &m; s.spawn(move || while m.run(core, 1 << 20, None) != RunExit::Stopped {}); }
            s.spawn(|| while m.wait_devices(u64::MAX) != RunExit::Stopped { m.run_devices(); });
            loop {
                let (done, since) = &mut *lock(&progress);
                let now = word(&m, DATA);
                slowest = slowest.max(since.elapsed());
                if now != *done { (*done, *since) = (now, Instant::now()) }
                if now == COMMANDS || since.elapsed() > READ_LIMIT { break }
                std::thread::sleep(Duration::from_micros(50));
            }
            m.stop();
        });
        let report = m.stall_report().join("\n");
        assert_eq!(word(&m, DATA), COMMANDS, "stuck:\n{report}");
        let average = begin.elapsed() / COMMANDS;
        println!("reads took {average:?} on average and {slowest:?} at most; {} broadcasts", word(&m, DATA + 4));
        assert!(average < AVERAGE_LIMIT, "wake-ups are lost: {average:?} per read\n{report}");
        assert!(word(&m, DATA + 4) > 0);
        for i in 0..COMMANDS {
            let mut got = [0; LEN as usize];
            assert!(m.ram.read(BUFFERS + i * LEN, &mut got));
            let from = u64::from(block(i)) * 512;
            assert!((from..).zip(got).all(|(at, b)| b == disk_byte(at)), "command {i} read something else");
            assert_eq!(word(&m, WORK + i * 0x80 + 0x48) & 0x7fff_00ff, 0, "status of command {i}");
        }
    }

    #[test]
    fn iop_answers_its_doorbell_without_the_controller_lock() {
        let m = machine(Clock::Virtual);
        // Rings the IOP twice, from both cores at once, and sends the NMI; none of it may deadlock.
        std::thread::scope(|s| for core in 0..CORES {
            let m = &m;
            s.spawn(move || for _ in 0..1000 {
                m.write_device(core, aic::BASE + 0x4000, Size::Word, 1 << IOP_DOORBELL);
                m.write_device(core, aic::BASE + 0x511c, Size::Word, 1);
            });
        });
        assert_eq!(m.read_device(0, aic::BASE + 0x4000, Size::Word) >> IOP_DOORBELL & 1, 0);
        assert!(!m.aic.take_soft_timer(aic::IOP_CPU));
    }

    #[test]
    fn buttons_and_touch_reach_the_pads() {
        let m = machine(Clock::Virtual);
        assert!(m.pads.level(gpio::Button::Home as u32));
        m.button(Button::Home, true);
        assert!(!m.pads.level(gpio::Button::Home as u32));
        // The guest has not started the touch controller.
        assert!(!m.touch(0, TouchPhase::Down, 10, 10));
    }

    #[test]
    fn guest_time_follows_the_host_but_never_jumps_or_runs_backwards() {
        let host = Arc::new(AtomicU64::new(7_000_000_000));
        let source = host.clone();
        let clock = GuestClock::new(Clock::Host(Box::new(move || source.load(SeqCst))));
        assert_eq!(clock.now(), 0);
        host.fetch_add(1_000_000, SeqCst);
        assert_eq!(clock.now(), 24_000);
        host.fetch_add(60_000_000_000, SeqCst);
        let stalled = clock.now();
        assert!(stalled <= to_ticks(MAX_STEP_NS + 1_000_000), "{stalled}");
        host.fetch_sub(1_000, SeqCst);
        assert!(clock.now() >= stalled);
        host.fetch_add(1_001_000, SeqCst);
        assert_eq!(clock.now(), stalled + 24_000);

        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| (0..50_000).fold(0, |last, _| {
                    let now = clock.now();
                    assert!(now >= last);
                    now
                }));
            }
            for i in 0..50_000 { host.fetch_add(if i % 50 == 0 { 2 * MAX_STEP_NS } else { 1000 }, SeqCst); }
        });
    }

    #[test]
    fn watchdog_barks_before_it_bites() {
        let m = machine(Clock::Virtual);
        // Compare values and enable bits as the kernel programs them: 5 s and 10 s.
        for (offset, value) in [(8, 120_000_000), (4, 240_000_000), (0xc, 5)] { m.write_device(0, wdt::BASE + offset, Size::Word, value) }
        load(&m, CODE, &[0xe320f003, 0xeafffffd]);
        start(&m, 0, CODE, &[]);
        let mut barked = 0;
        let exit = loop {
            let exit = m.run_lockstep(QUANTUM);
            if exit != RunExit::Budget { break exit }
            if barked == 0 && m.irq.word(0) >> wdt::IRQ & 1 != 0 { barked = m.now() }
        };
        assert_eq!((exit, m.reset_reason()), (RunExit::Reset, Some(ResetReason::Watchdog)));
        assert!((120_000_000..120_001_000).contains(&barked), "{barked}");
        assert!((240_000_000..240_001_000).contains(&m.now()));
    }

    #[test]
    fn console_output_is_visible_at_once_and_input_interrupts() {
        let m = machine(Clock::Virtual);
        let register = |offset| uart::BASE[5] + offset;
        // 8N1, polled transmit and receive, as iBoot leaves the console.
        for (offset, value) in [(0, 3), (4, 5)] { m.write_device(0, register(offset), Size::Word, value) }
        for &b in b"ok" {
            m.write_device(0, register(0x20), Size::Word, b.into());
            let mut out = Vec::new();
            m.take_serial(&mut out);
            assert_eq!(out, [b]);
        }
        m.send_serial(b"x");
        m.clock.ticks.fetch_add(24_000, Relaxed);
        m.run_devices();
        assert_eq!(m.read_device(0, register(0x24), Size::Word) & 0xff, b'x'.into());
    }

    #[test]
    #[ignore = "measurement"]
    fn interpreter_speed() {
        // ldr, add, eor lsl, str, ldrb, add, cmp, addgt, subs, bne
        const BENCH: &[u32] = &[
            0xe5902000, 0xe0823001, 0xe0233182, 0xe5803004, 0xe5d04005, 0xe0855004, 0xe3540040, 0xc2855001,
            0xe2511001, 0x1afffff5, 0xe320f003, 0xeafffffd,
        ];
        let m = mapped_machine(host_clock());
        load(&m, CODE, BENCH);
        start_mapped(&m, 0, CODE, &[(0, DATA), (1, 20_000_000)]);
        let begin = Instant::now();
        while m.run(0, 1 << 24, None) == RunExit::Budget {}
        println!("{:.1} million instructions per second", m.instructions(0) as f64 / begin.elapsed().as_secs_f64() / 1e6);
    }
}
