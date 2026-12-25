//! Browser build of the emulator. Plain wasm exports, one instance per worker, one shared memory;
//! web/runtime.js is the other half of every interface here.
#![cfg(target_arch = "wasm32")]
mod gpu_host;
pub mod jit_host;

use n42_core::boot;
use n42_core::bus::Ram;
use n42_core::jit::{cache, emit::JitCpu};
use n42_core::dev::usb_net::Cable;
use n42_core::dev::display::{Blend, Csc, Frame, Gamma, Pages, PixelFormat, Plane};
use n42_core::machine::{Button, Clock, Config, Machine, ResetReason, SHUT_DOWN_TIME, TouchPhase};
use n42_core::storage::overlay::{Mailbox, Overlay, SharedFile};
use n42_core::storage::setup::{self, GuestFiles, Logs, SetupError, Step};
use n42_core::storage::{IoError, ReadAt, WriteAt};
use n42_net::Router;
use jit_host::{Runner, Translator};
use std::cell::{Cell, RefCell};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

const INPUT_SLOTS: usize = 64;
const SERIAL_BYTES: usize = 64 << 10;
/// Longest sleep of the device loop: the page cannot wake it, so this bounds input latency.
const MAX_IDLE_NS: u64 = 4_000_000;
/// Time between two flushes of the saved data.
const SAVE_MS: f64 = 1000.0;
/// Instructions a core runs before its worker returns to the event loop to receive messages.
const CPU_BUDGET: u64 = 20_000_000;

mod host {
    #[link(wasm_import_module = "n42")]
    unsafe extern "C" {
        /// Milliseconds on a clock that is the same for all workers.
        pub safe fn now() -> f64;
        pub fn random(out: *mut u8, len: usize);
        pub fn log(text: *const u8, len: usize);
        /// Reports a fatal error; the page stops the session. `erase` not 0: erasing the saved data helps.
        pub fn fail(text: *const u8, len: usize, erase: u32);
        /// The guest switched the machine off, or wants it to start again (`restart` not 0).
        pub safe fn ended(restart: u32);
        /// `Atomics.wait` with a timeout in milliseconds, and `Atomics.notify` for all waiters.
        pub fn wait(word: *const u32, expected: u32, timeout: f64);
        pub fn notify(word: *const u32);
        /// Sends a message to the network proxy. Only for the network worker.
        pub fn net_send(message: *const u8, len: usize);
    }
}
// SAFETY (both): the host only reads `len` bytes at the pointer during the call.
fn log(text: &str) { unsafe { host::log(text.as_ptr(), text.len()) } }
fn fail(text: &str, erase: bool) { unsafe { host::fail(text.as_ptr(), text.len(), erase.into()) } }
fn wait(word: &AtomicU32, expected: u32, timeout_ms: f64) {
    // SAFETY: `word` is a live, aligned word of shared memory.
    unsafe { host::wait(word.as_ptr(), expected, timeout_ms) }
}
fn notify(word: &AtomicU32) {
    // SAFETY: as in `wait`.
    unsafe { host::notify(word.as_ptr()) }
}

/// Guest DRAM comes straight from `memory.grow`: those pages are already zero, and clearing them
/// again would commit a whole gigabyte before the guest starts. It lives until the session ends.
struct Allocator;
const HUGE: usize = 512 << 20;
#[global_allocator]
static ALLOCATOR: Allocator = Allocator;
fn grow(layout: Layout) -> *mut u8 {
    const PAGE: usize = 64 << 10;
    if layout.align() > PAGE { return std::ptr::null_mut() }
    match core::arch::wasm32::memory_grow(0, layout.size().div_ceil(PAGE)) {
        usize::MAX => std::ptr::null_mut(),
        page => (page * PAGE) as *mut u8,
    }
}
// SAFETY: small layouts are forwarded to `System`; huge ones own fresh pages that are never reused.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 { if l.size() >= HUGE { grow(l) } else { unsafe { System.alloc(l) } } }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if l.size() >= HUGE { grow(l) } else { unsafe { System.alloc_zeroed(l) } }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) { if l.size() < HUGE { unsafe { System.dealloc(p, l) } } }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        if l.size() < HUGE && size < HUGE { return unsafe { System.realloc(p, l, size) } }
        // SAFETY: the caller guarantees that `size` is valid for this alignment.
        let new = unsafe { self.alloc(Layout::from_size_align_unchecked(size, l.align())) };
        if !new.is_null() {
            // SAFETY: both blocks are live, distinct and at least this long.
            unsafe { p.copy_to_nonoverlapping(new, l.size().min(size)); self.dealloc(p, l) }
        }
        new
    }
}

/// Shared with JavaScript; word offsets are `CONTROL` in web/runtime.js.
#[repr(C, align(64))]
struct Control {
    /// 0 waiting, 1 running, 2 stopping, 3 running until the guest has switched itself off.
    run: AtomicU32,
    /// A `Stage`, and the progress within it in thousandths.
    stage: AtomicU32,
    progress: AtomicU32,
    /// Frames presented by the GPU worker.
    frames: AtomicU32,
    spare: [AtomicU32; 4],
    /// Total bytes ever written to `serial`.
    serial_head: AtomicU32,
    input_head: AtomicU32,
    input_tail: AtomicU32,
    guest_ticks: AtomicU64,
    instructions: [AtomicU64; 2],
    /// Address of the audio ring that web/audio.js plays, once the machine runs.
    audio: AtomicU32,
    /// Set by the page before the start: bit 0 translates guest code to wasm, bit 1 logs how that goes.
    options: AtomicU32,
    /// What each worker is doing, in the order of `ROLES` in web/runtime.js.
    states: [AtomicU32; 6],
    reserved: [AtomicU32; 6],
    input: [[AtomicU32; 4]; INPUT_SLOTS],
    serial: [AtomicU8; SERIAL_BYTES],
}
const _: () = {
    assert!(std::mem::offset_of!(Control, serial_head) == 8 * 4);
    assert!(std::mem::offset_of!(Control, states) == 20 * 4);
    assert!(std::mem::offset_of!(Control, guest_ticks) == 12 * 4);
    assert!(std::mem::offset_of!(Control, input) == 32 * 4);
    assert!(std::mem::offset_of!(Control, serial) == 288 * 4);
};
static CONTROL: Control = Control {
    run: AtomicU32::new(0), stage: AtomicU32::new(0), progress: AtomicU32::new(0), frames: AtomicU32::new(0),
    spare: [const { AtomicU32::new(0) }; 4], serial_head: AtomicU32::new(0),
    input_head: AtomicU32::new(0), input_tail: AtomicU32::new(0), guest_ticks: AtomicU64::new(0),
    instructions: [const { AtomicU64::new(0) }; 2], audio: AtomicU32::new(0), options: AtomicU32::new(0),
    states: [const { AtomicU32::new(0) }; 6], reserved: [const { AtomicU32::new(0) }; 6],
    input: [const { [const { AtomicU32::new(0) }; 4] }; INPUT_SLOTS],
    serial: [const { AtomicU8::new(0) }; SERIAL_BYTES],
};
const STOP: u32 = 2;
const SHUT_DOWN: u32 = 3;
const OPTION_JIT: u32 = 1;
const OPTION_JIT_STATS: u32 = 2;
const STATS_MS: f64 = 10_000.0;
/// Rounds of 1 to 2 ms that the translating worker does before it returns to the event loop.
const TRANSLATOR_ROUNDS: u32 = 50;

/// Boot stages; the page shows the text for each.
#[repr(u32)]
enum Stage { Reading = 1, Indexing = 2, Preparing = 3, Running = 4 }
fn set_stage(stage: Stage) {
    CONTROL.progress.store(0, Relaxed);
    CONTROL.stage.store(stage as u32, SeqCst);
    notify(&CONTROL.stage);
}
fn stopping() -> bool { CONTROL.run.load(Relaxed) == STOP }

// ---- Storage ----

/// Requests to the storage worker (web/storage.js), which holds the IPSW and the saved data.
static MAILBOX: OnceLock<Arc<Mailbox>> = OnceLock::new();
const MAIL_SLOTS: usize = 32;
const MAIL_SLOT_BYTES: usize = 1 << 18;
/// Positions in the storage worker's file list; `LOGS` in web/main.js names those after the first.
const IMAGE: usize = 0;
const DISK_LOG: usize = 1;
const NAND_LOG: usize = 2;
const INDEX_LOG: usize = 3;
const PLAN_LOG: usize = 4;
const LOG_CHUNK: usize = 1 << 16;
fn mailbox() -> &'static Arc<Mailbox> { MAILBOX.get_or_init(|| Mailbox::new(MAIL_SLOTS, MAIL_SLOT_BYTES, notify)) }

fn open_file(file: usize, chunk: usize) -> Result<Arc<SharedFile>, SetupError> {
    let completed = mailbox().completed();
    loop {
        let seen = completed.load(SeqCst);
        match SharedFile::open(mailbox().clone(), file, chunk) {
            Ok(file) => return Ok(Arc::new(file)),
            Err(IoError::Pending) if stopping() => return Err(SetupError::Stopped),
            // Bounded, because opening files does not count as a completion.
            Err(IoError::Pending) => wait(completed, seen, 50.0),
            Err(IoError::Host(why)) => return Err(SetupError::Storage(why)),
            Err(error) => return Err(SetupError::Storage(format!("{error:?}"))),
        }
    }
}

struct SetupHost;
impl setup::Host for SetupHost {
    fn ticket(&self) -> u32 { mailbox().completed().load(SeqCst) }
    // Bounded, because a stop request does not count as a completion.
    fn wait(&self, ticket: u32) { wait(mailbox().completed(), ticket, 50.0) }
    fn stopping(&self) -> bool { stopping() }
    fn progress(&self, step: Step, thousandths: u32) {
        set_stage(match step { Step::Reading => Stage::Reading, Step::Indexing => Stage::Indexing, Step::Preparing => Stage::Preparing });
        CONTROL.progress.store(thousandths, Relaxed);
    }
    fn note(&self, line: &str) { log(line) }
}

/// Programs built from guest/, handed over by the device worker before `device_run`.
static GUEST_FILES: [OnceLock<&'static [u8]>; 3] = [const { OnceLock::new() }; 3];
/// `which`: 0 the first-boot helper, 1 the OpenGLES library, 2 the optional Cydia archive.
/// # Safety
/// `data` points to `len` bytes from `host_alloc` that are never written or freed again.
#[unsafe(no_mangle)]
unsafe extern "C" fn set_guest_file(which: usize, data: *const u8, len: usize) {
    // SAFETY: promised by the caller.
    if let Some(file) = GUEST_FILES.get(which) { let _ = file.set(unsafe { std::slice::from_raw_parts(data, len) }); }
}

/// The browser's time zone, handed over like the files above.
static TIMEZONE: OnceLock<&'static [u8]> = OnceLock::new();
/// # Safety
/// `data` points to `len` bytes from `host_alloc` that are never written or freed again.
#[unsafe(no_mangle)]
unsafe extern "C" fn set_timezone(data: *const u8, len: usize) {
    // SAFETY: promised by the caller.
    let _ = TIMEZONE.set(unsafe { std::slice::from_raw_parts(data, len) });
}

// ---- Input and serial ----

/// Touch positions are display pixels, 640x1136.
#[derive(Clone, Copy, Debug)]
enum Input { Touch { finger: u8, phase: TouchPhase, x: u16, y: u16 }, Button { button: Button, down: bool } }

fn decode_input([kind, code, x, y]: [u32; 4]) -> Option<Input> {
    let (id, action) = (code & 0xff, code >> 8);
    match kind {
        1 if id < 10 => {
            let phase = match action { 0 => TouchPhase::Down, 1 => TouchPhase::Move, 2 => TouchPhase::Up, _ => return None };
            Some(Input::Touch { finger: id as u8, phase, x: x.min(639) as u16, y: y.min(1135) as u16 })
        }
        2 => {
            let button = match id {
                0 => Button::Home, 1 => Button::Power, 2 => Button::VolumeUp, 3 => Button::VolumeDown, 4 => Button::Ringer,
                _ => return None,
            };
            Some(Input::Button { button, down: action != 0 })
        }
        _ => None,
    }
}
fn next_input() -> Option<Input> {
    loop {
        let tail = CONTROL.input_tail.load(Relaxed);
        if tail == CONTROL.input_head.load(Acquire) { return None }
        let slot = &CONTROL.input[tail as usize % INPUT_SLOTS];
        let words = std::array::from_fn(|i| slot[i].load(Relaxed));
        CONTROL.input_tail.store(tail.wrapping_add(1), Release);
        if let Some(input) = decode_input(words) { return Some(input) }
    }
}
fn write_serial(bytes: &[u8]) {
    let head = CONTROL.serial_head.load(Relaxed);
    for (i, b) in bytes.iter().enumerate() {
        CONTROL.serial[(head as usize).wrapping_add(i) % SERIAL_BYTES].store(*b, Relaxed);
    }
    CONTROL.serial_head.store(head.wrapping_add(bytes.len() as u32), Release);
}

// ---- Machine ----

static MACHINE: OnceLock<Machine> = OnceLock::new();
/// The machine, once the kernel is loaded.
pub(crate) fn machine() -> Option<&'static Machine> { MACHINE.get() }

fn random<const N: usize>() -> [u8; N] {
    let mut out = [0; N];
    // SAFETY: the host writes exactly `N` bytes to `out`.
    unsafe { host::random(out.as_mut_ptr(), N) }
    out
}
/// Opens the user's restore image and the saved data, builds the machine and loads the kernel.
fn create_machine() -> Result<(Machine, Arc<Overlay>), SetupError> {
    let image = open_file(IMAGE, MAIL_SLOT_BYTES)?;
    log(&format!("restore image: {} bytes", ReadAt::len(&*image)));
    let logs = Logs {
        disk: open_file(DISK_LOG, LOG_CHUNK)?, flash: open_file(NAND_LOG, LOG_CHUNK)?,
        index: open_file(INDEX_LOG, LOG_CHUNK)?, plan: open_file(PLAN_LOG, LOG_CHUNK)?,
    };
    let [first_boot, opengles, cydia] = [0, 1, 2].map(|i| GUEST_FILES[i].get().copied());
    if first_boot.is_none() || opengles.is_none() { log("built without all of the guest's own programs (guest/build.sh)") }
    let unix_time = (host::now() / 1000.0) as u32;
    let started = host::now();
    let timezone = TIMEZONE.get().and_then(|zone| std::str::from_utf8(zone).ok());
    let opened = setup::open(image, &logs, &GuestFiles { first_boot, opengles, cydia, activated: true, timezone }, random(), unix_time, &SetupHost)?;
    log(&format!("disk and kernel ready after {:.1} s", (host::now() - started) / 1000.0));

    let config = boot::Config::new(random(), u64::from_le_bytes(random()));
    let jit = CONTROL.options.load(SeqCst) & OPTION_JIT != 0;
    if jit { log("guest code is translated to WebAssembly (JIT)") }
    let machine = Machine::new(Config {
        jit: jit.then(cache::Config::default),
        clock: Clock::Host(Box::new(|| (host::now() * 1e6) as u64)),
        disk: Some(opened.disk.clone()),
        network: Some(cable().clone()),
        nand: Some(opened.flash),
        unix_time,
        ecid: config.ecid,
        gl: Some(Box::new(gpu_host::Sleep)),
        ..Config::default()
    }).map_err(|e| match e {
        IoError::Corrupt(why) => SetupError::Saved(why.into()),
        other => SetupError::Storage(format!("{other:?}")),
    })?;
    let handoff = boot::load(&machine.ram, &opened.kernel, opened.tree, &config).map_err(|e| SetupError::Image(e.0.into()))?;
    log(&format!("kernel loaded, entry {:#010x}, boot-args {:?}", handoff.entry, config.command_line));
    machine.set_framebuffer(handoff.framebuffer);
    machine.boot(|cpu| handoff.enter(cpu));
    Ok((machine, opened.disk))
}

// ---- Network ----

/// The cable between the guest's network adapter and the router, which runs on the network worker.
fn cable() -> &'static Arc<Cable> {
    static CABLE: OnceLock<Arc<Cable>> = OnceLock::new();
    CABLE.get_or_init(|| Arc::new(Cable::new(notify)))
}
thread_local! { static ROUTER: RefCell<Router> = RefCell::new(Router::new(u64::from_le_bytes(random()), host::now())); }

/// The word that changes when the guest sends something.
#[unsafe(no_mangle)]
extern "C" fn net_sent_address() -> *const u32 { cable().sent().as_ptr() }
/// Whether there is a connection to the proxy.
#[unsafe(no_mangle)]
extern "C" fn net_online(online: u32) { ROUTER.with_borrow_mut(|r| r.set_online(online != 0)) }
/// Takes a message from the proxy.
/// # Safety
/// `data` points to `len` bytes from `host_alloc(len, 1)`; the call frees them.
#[unsafe(no_mangle)]
unsafe extern "C" fn net_message(data: *mut u8, len: usize) {
    // SAFETY: promised by the caller; the layout is the one `host_alloc` used.
    let message = unsafe { Vec::from_raw_parts(data, len, len) };
    ROUTER.with_borrow_mut(|r| r.message(&message));
}
/// Moves everything that is ready between guest and proxy. Returns after how many milliseconds to call
/// it again at the latest.
#[unsafe(no_mangle)]
extern "C" fn net_poll() -> f64 {
    ROUTER.with_borrow_mut(|r| {
        while let Some(frame) = cable().receive() { r.frame(frame) }
        let delay = r.poll(host::now());
        while let Some(frame) = r.next_frame() { cable().send(&frame); }
        // SAFETY: the host only reads the message during the call.
        while let Some(m) = r.next_message() { unsafe { host::net_send(m.as_ptr(), m.len()) } }
        delay.unwrap_or(f64::INFINITY)
    })
}

// ---- Display ----

const SCANOUT_HEADER: usize = 4;
const LAYER_WORDS: usize = 16;
const MAX_LAYERS: usize = 4;
/// What the display shows, for the GPU worker. Header: sequence (odd while it is written), number of
/// layers, background 0xAARRGGBB, 0. Then for each layer, bottom to top: physical address, FourCC,
/// bytes per row, source x, y, width, height, destination x, y, width, height, flags (1 blend, 2
/// premultiplied, 4 flip vertically, 8 pages are scattered, 16 tiled), alpha, address and bytes per
/// row of plane 1, 0. The address only identifies scattered planes; `gpu_layer_read` reads all.
#[repr(C, align(64))]
struct Scanout([AtomicU32; SCANOUT_HEADER + MAX_LAYERS * LAYER_WORDS]);
static SCANOUT: Scanout = Scanout([const { AtomicU32::new(0) }; SCANOUT_HEADER + MAX_LAYERS * LAYER_WORDS]);
/// Planes of the published layers.
static PLANES: Mutex<[Option<[Plane; 2]>; MAX_LAYERS]> = Mutex::new([None; MAX_LAYERS]);

/// Colour matrix and gamma curves of the published frame.
static COLOUR: Mutex<Option<(Csc, Option<Arc<Gamma>>)>> = Mutex::new(None);

fn publish_scanout(ram: &Ram, frame: Option<&Frame>) {
    let words = &SCANOUT.0;
    let mut planes = PLANES.lock().unwrap_or_else(PoisonError::into_inner);
    *planes = [None; MAX_LAYERS];
    let sequence = words[0].load(Relaxed);
    words[0].store(sequence.wrapping_add(1), SeqCst);
    let mut count = 0;
    for layer in frame.iter().flat_map(|f| f.layers.iter().flatten()) {
        let fourcc = match layer.format {
            PixelFormat::Bgra8888 => b"BGRA", PixelFormat::Rgba8888 => b"RGBA", PixelFormat::Argb4444 => b"4444",
            PixelFormat::Argb1555 => b"L555", PixelFormat::Rgb565 => b"L565",
            PixelFormat::YCbCrBiPlanar => b"420f", PixelFormat::Yuyv => b"yuvs",
        };
        let address = |plane: &Plane| plane.locate(ram, 0).unwrap_or(0);
        let (source, dest, [first, second]) = (layer.source[0], layer.dest, &layer.planes);
        let flags = [
            layer.blend == Blend::Premultiplied, layer.blend == Blend::Premultiplied, layer.flip_y,
            first.pages != Pages::Direct, layer.tiled,
        ];
        let flags = flags.iter().enumerate().fold(0, |bits, (i, on)| bits | u32::from(*on) << i);
        let out = &words[SCANOUT_HEADER + count * LAYER_WORDS..][..LAYER_WORDS];
        let values = [
            address(first), u32::from_be_bytes(*fourcc), first.stride, source.x, source.y, source.w, source.h,
            dest.x, dest.y, dest.w, dest.h, flags, layer.alpha.into(), address(second), second.stride, 0,
        ];
        for (word, value) in out.iter().zip(values) { word.store(value, Relaxed) }
        planes[count] = Some(layer.planes);
        count += 1;
    }
    *COLOUR.lock().unwrap_or_else(PoisonError::into_inner) = frame.map(|f| (f.csc, f.gamma.clone()));
    words[1].store(count as u32, Relaxed);
    words[2].store(frame.map_or(0, |f| f.background) | 0xff00_0000, Relaxed);
    words[0].store(sequence.wrapping_add(2), SeqCst);
    notify(&words[0]);
}
/// Tells the GPU worker when the display shows something else. `shown` is the last frame's number.
fn show_frame(machine: &Machine, shown: &mut Option<u64>) {
    let frame = machine.scanout();
    let sequence = frame.as_ref().map(|f| f.sequence);
    if sequence != *shown {
        *shown = sequence;
        publish_scanout(&machine.ram, frame.as_ref());
    }
}
#[unsafe(no_mangle)]
extern "C" fn gpu_scanout() -> *const u32 { SCANOUT.0[0].as_ptr() }
/// Writes the colour matrix of the published frame (3 offsets before, 9 coefficients, 3 offsets after,
/// signed), whether there are gamma curves, and 3 x 256 curve words. Returns 0 if neither changes colours.
/// # Safety
/// `out` points to 784 writable words.
#[unsafe(no_mangle)]
unsafe extern "C" fn gpu_display_colour(out: *mut u32) -> u32 {
    let colour = COLOUR.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let Some((csc, gamma)) = colour.filter(|(csc, gamma)| *csc != Csc::IDENTITY || gamma.is_some()) else { return 0 };
    // SAFETY: promised by the caller.
    let out = unsafe { std::slice::from_raw_parts_mut(out, 784) };
    for (word, value) in out.iter_mut().zip(csc.pre.iter().chain(&csc.coef).chain(&csc.post)) { *word = i32::from(*value) as u32 }
    out[15] = gamma.is_some().into();
    match gamma {
        Some(gamma) => out[16..].copy_from_slice(gamma.0.as_flattened()),
        None => out[16..].fill(0),
    }
    1
}
/// Copies `len` bytes from `offset` in a plane of a published layer. Returns 0 if the layer is gone or
/// any byte is not in DRAM.
/// # Safety
/// `out` points to `len` writable bytes.
#[unsafe(no_mangle)]
unsafe extern "C" fn gpu_layer_read(layer: usize, plane: usize, offset: u32, out: *mut u8, len: usize) -> u32 {
    let planes = PLANES.lock().unwrap_or_else(PoisonError::into_inner).get(layer).copied().flatten();
    let (Some(machine), Some(plane)) = (machine(), planes.and_then(|p| p.get(plane).copied())) else { return 0 };
    // SAFETY: promised by the caller.
    let mut out = unsafe { std::slice::from_raw_parts_mut(out, len) };
    let mut offset = offset;
    while !out.is_empty() {
        let Some(pa) = plane.locate(&machine.ram, offset) else { return 0 };
        let (piece, rest) = out.split_at_mut(out.len().min(0x1000 - (pa & 0xfff) as usize));
        if !machine.ram.read(pa, piece) { return 0 }
        let Some(next) = offset.checked_add(piece.len() as u32) else { return 0 };
        (offset, out) = (next, rest);
    }
    1
}

#[unsafe(no_mangle)]
extern "C" fn control_address() -> *const Control {
    std::panic::set_hook(Box::new(|info| fail(&format!("Emulator error: {info}"), false)));
    &CONTROL
}
/// Memory for another worker's stack and thread-local data; null when there is none left.
#[unsafe(no_mangle)]
extern "C" fn host_alloc(size: usize, align: usize) -> *mut u8 {
    match Layout::from_size_align(size, align) {
        // SAFETY: the layout is not zero sized.
        Ok(layout) if size != 0 => unsafe { std::alloc::alloc_zeroed(layout) },
        _ => std::ptr::null_mut(),
    }
}
/// Buffers for the GPU worker, aligned to 16 bytes; null when there is no memory left.
#[unsafe(no_mangle)]
extern "C" fn gpu_alloc(len: usize) -> *mut u8 { host_alloc(len, 16) }
/// # Safety
/// `at` came from `gpu_alloc(len)` and is not used any more.
#[unsafe(no_mangle)]
unsafe extern "C" fn gpu_free(at: *mut u8, len: usize) {
    // SAFETY: `gpu_alloc` accepted this size and alignment.
    if !at.is_null() { unsafe { std::alloc::dealloc(at, Layout::from_size_align_unchecked(len, 16)) } }
}
#[unsafe(no_mangle)]
extern "C" fn ram_base() -> *const u8 { machine().map_or(std::ptr::null(), |m| m.ram.base()) }

/// Address of the storage mailbox, for web/storage.js.
#[unsafe(no_mangle)]
extern "C" fn mailbox_address() -> usize { mailbox().address() }

/// Prepares the machine, then serves its devices until the session stops.
#[unsafe(no_mangle)]
extern "C" fn device_run() {
    while CONTROL.run.load(SeqCst) == 0 { wait(&CONTROL.run, 0, f64::INFINITY) }
    // Stopped before the start: storage may not be there to answer, and nothing was written.
    if stopping() { return }
    set_stage(Stage::Reading);
    match create_machine() {
        Ok((machine, disk)) => {
            let machine = MACHINE.get_or_init(|| machine);
            serve_devices(machine, &disk);
            if let Err(message) = save(machine, &disk) { log(&format!("the last changes were not saved: {message}")) }
        }
        Err(SetupError::Stopped) => {}
        Err(error) => fail(&error.to_string(), matches!(error, SetupError::Saved(_))),
    }
    let completed = mailbox().completed();
    loop {
        let seen = completed.load(SeqCst);
        match mailbox().close() { Err(IoError::Pending) => wait(completed, seen, 50.0), _ => break }
    }
}
/// Makes everything the guest has written so far durable. `Pending`: call again.
fn flush(machine: &Machine, disk: &Overlay) -> Result<(), IoError> {
    disk.flush()?;
    machine.flush_flash()
}
/// Writes everything out, even while the session stops.
fn save(machine: &Machine, disk: &Overlay) -> Result<(), String> {
    let completed = mailbox().completed();
    loop {
        let seen = completed.load(SeqCst);
        match flush(machine, disk) {
            Ok(()) => return Ok(()),
            Err(IoError::Pending) => wait(completed, seen, 50.0),
            Err(error) => return Err(format!("{error:?}")),
        }
    }
}
/// Reports what a guest waits for that does nothing for seconds although it is still booting. Later,
/// an idle guest is normal.
struct StallWatch { checked: f64, since: f64, instructions: u64, next_report: f64 }
impl StallWatch {
    const CHECK_MS: f64 = 500.0;
    /// Both cores together, per second. Timers alone take one to two million.
    const IDLE: u64 = 5_000_000;
    const FIRST_MS: f64 = 2000.0;
    const REPEAT_MS: f64 = 5000.0;
    const BOOT_TICKS: u64 = 110 * 24_000_000;

    fn new() -> Self { Self { checked: host::now(), since: host::now(), instructions: 0, next_report: Self::FIRST_MS } }
    fn check(&mut self, machine: &Machine) {
        let now = host::now();
        if now - self.checked < Self::CHECK_MS || machine.now() > Self::BOOT_TICKS { return }
        let seconds = (now - self.checked) / 1000.0;
        self.checked = now;
        let instructions = (0..2).map(|core| machine.instructions(core)).sum::<u64>();
        let ran = instructions - std::mem::replace(&mut self.instructions, instructions);
        if ran as f64 > Self::IDLE as f64 * seconds {
            if self.next_report > Self::FIRST_MS { log(&format!("the guest went on after {:.1} s", (now - self.since) / 1000.0)) }
            (self.since, self.next_report) = (now, Self::FIRST_MS);
        } else if now - self.since > self.next_report {
            self.next_report = now - self.since + Self::REPEAT_MS;
            log(&format!("the guest has been idle for {:.1} s at {:.1} s", (now - self.since) / 1000.0, machine.now() as f64 / 24e6));
            for line in machine.stall_report() { log(&line) }
        }
    }
}
fn serve_devices(machine: &Machine, disk: &Overlay) {
    CONTROL.audio.store(machine.audio().address() as u32, SeqCst);
    set_stage(Stage::Running);
    let mut serial = Vec::new();
    let mut next_save = host::now() + SAVE_MS;
    let mut shown = None;
    let mut watch = StallWatch::new();
    let mut shut_down_by = None;
    while !stopping() {
        watch.check(machine);
        while let Some(input) = next_input() {
            match input {
                Input::Button { button, down } => machine.button(button, down),
                // False: the guest has not started its touch screen, so there is nobody to tell.
                Input::Touch { finger, phase, x, y } => { machine.touch(finger, phase, x, y); }
            }
        }
        machine.run_devices();
        machine.take_serial(&mut serial);
        write_serial(&serial);
        serial.clear();
        show_frame(machine, &mut shown);
        // Pending means that the storage worker is busy; the next round asks again.
        if host::now() >= next_save {
            match flush(machine, disk) {
                Ok(()) => next_save = host::now() + SAVE_MS,
                Err(IoError::Pending) => {}
                Err(error) => { fail(&format!("Changes can no longer be saved: {error:?}."), false); break }
            }
        }
        CONTROL.guest_ticks.store(machine.now(), Relaxed);
        for (core, count) in CONTROL.instructions.iter().enumerate() { count.store(machine.instructions(core), Relaxed) }
        if let Some(reason) = machine.reset_reason() {
            log(match reason {
                ResetReason::Watchdog => "the guest hung and its watchdog reset it",
                ResetReason::Restart => "the guest restarts",
                ResetReason::PowerOff => "the guest switched itself off",
            });
            host::ended((reason != ResetReason::PowerOff) as u32);
            break;
        }
        match shut_down_by {
            None if CONTROL.run.load(Relaxed) == SHUT_DOWN => {
                if !machine.shut_down() {
                    log("iOS has not started far enough to shut down, so it is stopped at once");
                    host::ended(0);
                    break;
                }
                shut_down_by = Some(host::now() + SHUT_DOWN_TIME.as_millis() as f64);
            }
            Some(end) if host::now() >= end => {
                log(&format!("iOS did not shut down within {} s, so it is stopped", SHUT_DOWN_TIME.as_secs()));
                host::ended(0);
                break;
            }
            _ => {}
        }
        machine.wait_devices(MAX_IDLE_NS);
    }
    machine.stop();
}
/// Waits until the kernel is loaded. `None`: the session stops.
fn wait_for_machine() -> Option<&'static Machine> {
    loop {
        if stopping() { return None }
        if let Some(machine) = machine() { return Some(machine) }
        let stage = CONTROL.stage.load(SeqCst);
        // Bounded, because a stop request notifies a different word.
        if stage != Stage::Running as u32 { wait(&CONTROL.stage, stage, 50.0) }
    }
}
/// Translates hot guest code for both cores for a while; only with the JIT on. Returns as `cpu_run`.
/// The browser frees code that is no longer used only between two calls.
#[unsafe(no_mangle)]
extern "C" fn jit_run() -> i32 {
    thread_local! { static TRANSLATOR: RefCell<Option<Translator>> = const { RefCell::new(None) } }
    let Some(machine) = wait_for_machine() else { return 0 };
    TRANSLATOR.with_borrow_mut(|t| t.get_or_insert_with(|| Translator::new(machine)).run(machine, TRANSLATOR_ROUNDS));
    !stopping() as i32
}
/// Runs one core for a while. Returns 1 to be called again, 0 when the session stops.
#[unsafe(no_mangle)]
extern "C" fn cpu_run(core: usize) -> i32 {
    let Some(machine) = wait_for_machine() else { return 0 };
    if machine.code().is_none() {
        machine.run(core, CPU_BUDGET, None);
    } else if let Err(why) = run_translated(machine, core) {
        fail(&format!("Translated code cannot run: {why}. Start without the JIT."), false);
        return 0;
    }
    !stopping() as i32
}
thread_local! {
    /// This worker's core, with the function table entries it runs.
    static RUNNER: RefCell<Option<Runner>> = const { RefCell::new(None) };
    static NEXT_STATS: Cell<f64> = const { Cell::new(0.0) };
}
fn run_translated(machine: &Machine, core: usize) -> Result<(), String> {
    RUNNER.with_borrow_mut(|runner| {
        let runner = match runner { Some(r) => r, None => runner.insert(Runner::new(machine, core, false)?) };
        runner.run(machine, core, CPU_BUDGET);
        if let Some(error) = runner.engine.take_error() { log(&format!("the browser refused a translated block: {error:?}")) }
        if CONTROL.options.load(Relaxed) & OPTION_JIT_STATS != 0 && host::now() >= NEXT_STATS.get() {
            NEXT_STATS.set(host::now() + STATS_MS);
            log(&format!("jit engine: {:?}", runner.engine.stats()));
            if let (0, Some(code)) = (core, machine.code()) { log(&format!("jit cache: {:?}", code.stats())) }
        }
        Ok(())
    })
}

// What translated code calls, by these names; see `n42_core::jit::emit::HELPERS`. It only runs after the
// machine exists, so without one there is nothing to answer.
/// # Safety
/// For all three: `cpu` is the argument of the calling block, on the thread that runs its core.
#[unsafe(no_mangle)]
unsafe extern "C" fn jit_load(cpu: *mut JitCpu, va: u32, info: u32) -> u32 {
    // SAFETY: promised by the caller, here and below.
    machine().map_or(0, |m| unsafe { m.jit_load(cpu, va, info) })
}
/// # Safety
/// As for `jit_load`.
#[unsafe(no_mangle)]
unsafe extern "C" fn jit_store(cpu: *mut JitCpu, va: u32, info: u32, value: u32) -> u32 {
    machine().map_or(0, |m| unsafe { m.jit_store(cpu, va, info, value) })
}
/// # Safety
/// As for `jit_load`.
#[unsafe(no_mangle)]
unsafe extern "C" fn jit_host_addr(cpu: *mut JitCpu, va: u32, info: u32) -> u32 {
    machine().map_or(0, |m| unsafe { m.jit_host_addr(cpu, va, info) })
}

/// For web/gpu/test: a machine without storage whose guest is written by the test itself.
#[cfg(feature = "gl-test")]
mod test_guest {
    use super::*;
    /// Returns the address of guest RAM, or null if the machine cannot be built.
    #[unsafe(no_mangle)]
    extern "C" fn test_machine(framebuffer: u32) -> *const u8 {
        let machine = Machine::new(Config {
            clock: Clock::Host(Box::new(|| (host::now() * 1e6) as u64)),
            gl: Some(Box::new(gpu_host::Sleep)),
            ..Config::default()
        });
        match machine {
            Ok(machine) => {
                machine.set_framebuffer(framebuffer);
                MACHINE.get_or_init(|| machine).ram.base()
            }
            Err(error) => { fail(&format!("{error:?}"), false); std::ptr::null() }
        }
    }
    /// Starts core 0 at `entry` and serves the devices until the session stops.
    #[unsafe(no_mangle)]
    extern "C" fn test_run(entry: u32) {
        let Some(machine) = machine() else { return };
        machine.boot(|cpu| cpu.next_pc = entry);
        set_stage(Stage::Running);
        let mut shown = None;
        while !stopping() {
            machine.run_devices();
            show_frame(machine, &mut shown);
            machine.wait_devices(MAX_IDLE_NS);
        }
        machine.stop();
    }
}
