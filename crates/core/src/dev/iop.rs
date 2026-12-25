//! High-level model of the I/O processor at 0x3f300000 (AIC vector 2, `iop-version` 2).
//!
//! The IOP is a small ARM core that the kernel starts on a firmware image held in DRAM. The kernel
//! only sees three registers, three AIC software interrupts and message rings in shared memory, so
//! this model answers at that level and never executes the image.
//!
//! Addresses quoted as evidence are virtual addresses in the 14G61 kernelcache: `AppleA5IOP`
//! 0x81309000 (registers), `EmbeddedIOP` 0x81133000 (rings and control messages), `AppleIOPFMI`
//! 0x80ec9000 (flash) and `AppleInterruptController` 0x80fa6000. "fw" offsets are in the
//! firmware image, which was read for reply values only.
//!
//! # Registers
//! | offset | meaning | evidence |
//! |---|---|---|
//! | +0x00 | 1 runs the core, 0 stops it | startCPU 0x813099ce/0x813099e8, stopCPU 0x81309a5c |
//! | +0x04 | physical address of the firmware image | startCPU 0x813099d4 |
//! | +0x34 | 0x01ff01ff for `iop-version` 2; meaning unknown | startCPU 0x813099d8 |
//!
//! # Interrupts
//! All three are AIC software interrupts, set up by the device tree's `IPID` functions
//! (0x80fa6ee8): the doorbell is vector 3 and the NMI is `0x10002` (AIC +0x511c). After each AIC
//! write the machine takes them from `AicLines` and calls [`Iop::doorbell`] or [`Iop::nmi`]. The
//! IOP interrupts the AP by latching vector 2, which the AIC driver clears with SW_CLR before it
//! calls the handler (0x80fa7298), so this model only ever raises it.
//!
//! # Configuration block
//! `cnfg` at image offset 0x13000, filled in by the AP before the core starts:
//! | offset | meaning | evidence |
//! |---|---|---|
//! | +0x00 | magic `cnfg` | image contents |
//! | +0x04 | bit 0: idle sleep disabled, bit 1: a debug option | 0x81134f84..0x81134fa0 |
//! | +0x08 | buffer of 8 x 128 bytes for messages from the IOP | 0x81134804..0x81134858 |
//! | +0x0c | the `%s-deep-idle-us` boot argument | 0x81134fa6 |
//! | +0x10 + 8n | ring address of endpoint n (n < 10) | registerEndpoint 0x81135abc |
//! | +0x14 + 8n | number of slots of endpoint n | same |
//!
//! # Addresses
//! The IOP sees AP physical address `p` at `p + 0x40000000` (0x81309b08). The firmware's own
//! translation table (fw 0x13174) also accepts the untranslated address.
//!
//! # Rings
//! A slot is 64 bytes and only word 0 is used: `item | owner`, items being 4-byte aligned
//! (receiveMessage 0x811363a4, sendMessage 0x81136470). Every slot starts as 1. The AP posts a
//! command as `item | 0`; the IOP returns the same slot as `item | 1` and raises vector 2. Slots
//! are used strictly in order on both sides. The AP matches replies by slot, not by item, and
//! keeps its index when the IOP is stopped and started again. The firmware does so too: `slep`
//! saves its context and the next start resumes it (fw 0x118, 0x206c). A start without a
//! preceding `slep` begins at slot 0.
//!
//! # Endpoints
//! Numbers and names from the table at 0x81137fdc and the creation loop at 0x811348e4:
//! | n | name | direction | used on this board |
//! |---|---|---|---|
//! | 0 | `_ctl` | AP to IOP | control messages |
//! | 1 | `_msg` | IOP to AP | console and panic text; this model has none to send |
//! | 2 | `dspt` | IOP to AP | no |
//! | 3 | `sdio` | AP to IOP | firmware serves it, no driver opens it |
//! | 4 | `dsp ` | AP to IOP | no |
//! | 5, 6 | `fmi0`, `fmi1` | AP to IOP | flash commands (0x80ecacd4) |
//! | 7, 8 | `audo`, `ae2W` | AP to IOP | only on the audio engine's own IOP |
//!
//! # Control messages
//! 64 bytes: +0 opcode, +4 status, which the AP presets to -1 (`_sendControlMessageGated`
//! 0x81135400). Any other value means finished: 0 is success and everything else an error.
//! The AP itself overwrites the opcode with `done` (0x811350d2).
//! * `nop `: the ping, sent after every start and every 10 s by the watchdog; +8 is a sequence
//!   number. No reply within 5 s makes the watchdog panic the kernel (0x81134ad0, 0x811358e8).
//! * `slep`: sent when the last endpoint closes, before stopCPU (0x81135378). An error panics.
//! * `inst`: statistics in +8..+0x38 for a user client (0x81136018). +8 is the 64-bit run time in
//!   timebase ticks (fw 0xbbd8).
//! * `spnd`, `rsum`: change the firmware's idle policy (fw 0xa50, 0x946); this kernel never sends
//!   them.
//! * Anything else gets status 1 (fw 0xa64). There is no terminate message in this version.
//!
//! # Flash commands
//! 512 bytes per bus (0x80ecfeaa): +0 opcode, +8 status, +0x10 bus. The contents belong to
//! [`FlashEndpoint`]. A command without a reply makes the kernel send the NMI and panic after its
//! timeout (0x80ecb3c0).
use super::super::bus::{Ctx, DRAM_BASE, Device, Ram, Size};
use super::aic::AicLines;
use std::sync::{Arc, atomic::{Ordering::{Acquire, Release}, fence}};

/// AIC vector the IOP raises towards the AP.
pub const IRQ: usize = 2;
/// Size of one flash command (`_fmiSendCommand` 0x80ecfeaa indexes the buffer by `bus << 9`).
pub const FLASH_COMMAND_SIZE: usize = 512;

const RUN: usize = 0;
const FIRMWARE_BASE: usize = 1;

/// Image layout, from the properties `IOP_s5l8950xiop_firmware` publishes (0x810533e0).
const IMAGE_SIZE: u32 = 0x23000;
const CONFIG: u32 = 0x13000;
const PANIC_LOG_BYTES: u32 = 0x15004;
const PANIC_LOG: u32 = 0x15008;
const PANIC_LOG_MAX: usize = 0x8000;
const PANIC_STRING: u32 = 0x20fe0;
const PANIC_FUNCTION: u32 = 0x20fe4;
/// Where this model puts its panic texts: the tail of the log buffer, which the log leaves free.
const PANIC_TEXT: u32 = PANIC_LOG + 0x7f00;

const CONFIG_MAGIC: u32 = u32::from_be_bytes(*b"cnfg");
const CONFIG_RINGS: u32 = CONFIG + 0x10;
const ENDPOINTS: usize = 10;
const SLOT: u32 = 64;
/// The kernel's largest ring has 8 slots; anything far beyond that is garbage.
const MAX_SLOTS: u32 = 256;
/// Set while the IOP owns a slot of an IOP-to-AP ring, or has returned one of an AP-to-IOP ring.
const RETURNED: u32 = 1;

const CONTROL: usize = 0;
const SDIO: usize = 3;
const FMI0: usize = 5;
const FMI1: usize = 6;
/// The endpoints on which the AP posts and the IOP answers. 1 and 2 run the other way.
const COMMAND_ENDPOINTS: [usize; 8] = [CONTROL, SDIO, 4, FMI0, FMI1, 7, 8, 9];

const NOP: u32 = u32::from_be_bytes(*b"nop ");
const SLEEP: u32 = u32::from_be_bytes(*b"slep");
const INSTRUMENT: u32 = u32::from_be_bytes(*b"inst");
const SUSPEND: u32 = u32::from_be_bytes(*b"spnd");
const RESUME: u32 = u32::from_be_bytes(*b"rsum");
const CONTROL_OK: u32 = 0;
const CONTROL_UNKNOWN: u32 = 1;
/// Status at +8 with which the firmware's SDIO task refuses an opcode (fw 0x170e).
const SDIO_REFUSED: u32 = 2;

const MAX_NOTES: usize = 32;

/// The flash controller side of the `fmi0` and `fmi1` endpoints.
pub trait FlashEndpoint: Send {
    /// Runs one flash command in place. The IOP copies the command from and back to DRAM and returns
    /// the slot; everything inside the 512 bytes, including the status at +8, is the callee's.
    fn command(&mut self, ctx: &Ctx, cmd: &mut [u8; FLASH_COMMAND_SIZE]);
}

/// Translates an address as the IOP sees it to an AP physical address. The caller still has to
/// bound the range with `Ram`.
pub fn to_physical(iop: u32) -> Option<u32> {
    match iop {
        0xc000_0000.. => Some(iop - 0x4000_0000),
        DRAM_BASE.. => Some(iop),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Stopped,
    Running,
    /// `slep` was acknowledged; nothing is answered until the core is stopped and started again.
    Asleep,
    /// The NMI was taken; only a stop leaves this state.
    Panicked,
}

/// Something the model does not know or had to refuse, recorded once per distinct value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Note { pub what: &'static str, pub value: u32 }

#[derive(Clone, Copy, Default)]
struct Ring { address: u32, slots: u32, next: u32 }

pub struct Iop {
    regs: Box<[u32; 0x400]>,
    state: State,
    firmware: u32,
    /// The image whose context `slep` saved, and which the next start resumes.
    resume: Option<u32>,
    started: u64,
    rings: [Ring; ENDPOINTS],
    flash: Box<dyn FlashEndpoint>,
    aic: Arc<AicLines>,
    notes: Vec<Note>,
}

impl Iop {
    /// `aic` is what `Aic::lines` returns.
    pub fn new(flash: Box<dyn FlashEndpoint>, aic: Arc<AicLines>) -> Self {
        Self {
            regs: Box::new([0; 0x400]),
            state: State::Stopped,
            firmware: 0,
            resume: None,
            started: 0,
            rings: [Ring::default(); ENDPOINTS],
            flash,
            aic,
            notes: Vec::with_capacity(MAX_NOTES),
        }
    }
    pub fn state(&self) -> State { self.state }
    pub fn notes(&self) -> &[Note] { &self.notes }

    /// The AP rang the doorbell (AIC software interrupt 3): serve everything it has posted.
    pub fn doorbell(&mut self, ctx: &Ctx) {
        if self.state != State::Running { return }
        fence(Acquire);
        let mut replied = false;
        for endpoint in COMMAND_ENDPOINTS {
            replied |= self.serve(ctx, endpoint);
            if self.state != State::Running { break }
        }
        if replied { self.aic.raise(IRQ) }
    }

    /// The AP sent the NMI (AIC +0x511c). The kernel does this to make a stuck IOP panic, waits a
    /// second, then prints what the panic variables point to and panics itself (0x811358e8).
    pub fn nmi(&mut self, ctx: &Ctx) {
        if !matches!(self.state, State::Running | State::Asleep) { return }
        self.state = State::Panicked;
        let mut log = String::from("emulated IOP\n");
        for note in &self.notes { log += &format!("{}: {:#010x}\n", note.what, note.value) }
        log.truncate(PANIC_LOG_MAX - 0x100);
        const STRING: &[u8] = b"NMI\0";
        const FUNCTION: &[u8] = b"emulated IOP\0";
        let function = PANIC_TEXT + STRING.len() as u32;
        // `start` checked that the whole image is in DRAM.
        let at = |offset| self.firmware + offset;
        let _ = ctx.ram.write(at(PANIC_LOG), log.as_bytes())
            && ctx.ram.write_u32(at(PANIC_LOG_BYTES), log.len() as u32)
            && ctx.ram.write(at(PANIC_TEXT), STRING)
            && ctx.ram.write(at(function), FUNCTION)
            && ctx.ram.write_u32(at(PANIC_FUNCTION), function)
            && ctx.ram.write_u32(at(PANIC_STRING), PANIC_TEXT);
    }

    fn note(&mut self, what: &'static str, value: u32) {
        let note = Note { what, value };
        if self.notes.len() < MAX_NOTES && !self.notes.contains(&note) { self.notes.push(note) }
    }

    fn start(&mut self, ctx: &Ctx) {
        let firmware = self.regs[FIRMWARE_BASE];
        if ctx.ram.offset(firmware, IMAGE_SIZE).is_none()
            || ctx.ram.read_u32(firmware + CONFIG) != Some(CONFIG_MAGIC)
        {
            return self.note("no firmware image at", firmware);
        }
        if self.resume.take() != Some(firmware) {
            self.rings = [Ring::default(); ENDPOINTS];
            self.started = ctx.now;
        }
        self.firmware = firmware;
        self.state = State::Running;
        self.doorbell(ctx);
    }

    fn stop(&mut self) {
        if self.state == State::Asleep { self.resume = Some(self.firmware) }
        self.state = State::Stopped;
    }

    /// Reads an endpoint's ring from the configuration block; `None` if it is absent or unusable.
    fn ring(&mut self, ram: &Ram, endpoint: usize) -> Option<Ring> {
        let entry = self.firmware + CONFIG_RINGS + 8 * endpoint as u32;
        let (address, slots) = (ram.read_u32(entry)?, ram.read_u32(entry + 4)?);
        if (address, slots) == (0, 0) { return None }
        let known = self.rings[endpoint];
        if (known.address, known.slots) == (address, slots) { return Some(known) }
        let usable = (1..=MAX_SLOTS).contains(&slots)
            && address % SLOT == 0
            && to_physical(address).is_some_and(|pa| ram.offset(pa, slots * SLOT).is_some());
        if !usable {
            self.note("unusable ring", address);
            return None;
        }
        let ring = Ring { address, slots, next: 0 };
        self.rings[endpoint] = ring;
        Some(ring)
    }

    /// Answers the posted slots of one endpoint; true if any was returned. Stops after one lap, so
    /// a guest CPU that keeps posting cannot hold the device thread: each post rings again.
    fn serve(&mut self, ctx: &Ctx, endpoint: usize) -> bool {
        let Some(mut ring) = self.ring(ctx.ram, endpoint) else { return false };
        let Some(base) = to_physical(ring.address) else { return false };
        let mut replied = false;
        for _ in 0..ring.slots {
            let slot = base + ring.next * SLOT;
            let Some(word) = ctx.ram.read_u32(slot) else { break };
            if word & RETURNED != 0 { break }
            fence(Acquire);
            let item = word & !3;
            match endpoint {
                CONTROL => self.control(ctx, item),
                FMI0 | FMI1 => self.flash(ctx, item),
                SDIO => {
                    self.note("SDIO message refused", item);
                    if let Some(message) = self.message(ctx.ram, item, 12) {
                        let _ = ctx.ram.write_u32(message + 8, SDIO_REFUSED);
                    }
                }
                // Nothing defines a reply here; returning the slot is all the sender can wait for.
                _ => self.note("message on unserved endpoint", endpoint as u32),
            }
            fence(Release);
            let _ = ctx.ram.write_u32(slot, item | RETURNED);
            fence(Release);
            replied = true;
            ring.next = (ring.next + 1) % ring.slots;
            if self.state != State::Running { break }
        }
        self.rings[endpoint] = ring;
        replied
    }

    /// Physical address of a message of `len` bytes, if all of it is in DRAM.
    fn message(&mut self, ram: &Ram, item: u32, len: u32) -> Option<u32> {
        let pa = to_physical(item).filter(|&pa| ram.offset(pa, len).is_some());
        if pa.is_none() { self.note("message outside DRAM", item) }
        pa
    }

    fn control(&mut self, ctx: &Ctx, item: u32) {
        // Without a readable message the status stays -1, which the driver reports as an error.
        let Some(message) = self.message(ctx.ram, item, SLOT) else { return };
        let Some(opcode) = ctx.ram.read_u32(message) else { return };
        let status = match opcode {
            NOP | SUSPEND | RESUME => CONTROL_OK,
            SLEEP => {
                self.state = State::Asleep;
                CONTROL_OK
            }
            INSTRUMENT => {
                // The other counters describe the firmware's scheduler, which does not exist here.
                let mut stats = [0; 0x30];
                stats[..8].copy_from_slice(&ctx.now.saturating_sub(self.started).to_le_bytes());
                let _ = ctx.ram.write(message + 8, &stats);
                CONTROL_OK
            }
            _ => {
                self.note("unknown control message", opcode);
                CONTROL_UNKNOWN
            }
        };
        let _ = ctx.ram.write_u32(message + 4, status);
    }

    fn flash(&mut self, ctx: &Ctx, item: u32) {
        let mut cmd = [0; FLASH_COMMAND_SIZE];
        let Some(message) = self.message(ctx.ram, item, FLASH_COMMAND_SIZE as u32) else { return };
        if !ctx.ram.read(message, &mut cmd) { return }
        self.flash.command(ctx, &mut cmd);
        let _ = ctx.ram.write(message, &cmd);
    }
}

fn lane(offset: u32, size: Size) -> (usize, u32, u32) {
    let shift = 8 * (offset & 3 & !(size as u32 - 1));
    ((offset >> 2) as usize & 0x3ff, shift, (u32::MAX >> (32 - 8 * size as u32)) << shift)
}

impl Device for Iop {
    fn read(&mut self, _ctx: &Ctx, offset: u32, size: Size) -> u32 {
        let (index, shift, mask) = lane(offset, size);
        if !matches!(offset & 0xffc, 0 | 4 | 0x34) { self.note("read of unknown register", offset) }
        (self.regs[index] & mask) >> shift
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        let (index, shift, mask) = lane(offset, size);
        if !matches!(offset & 0xffc, 0 | 4 | 0x34) { self.note("write of unknown register", offset) }
        self.regs[index] = self.regs[index] & !mask | value << shift & mask;
        if index != RUN { return }
        let run = self.regs[RUN] & 1 != 0;
        if !run { self.stop() } else if self.state == State::Stopped { self.start(ctx) }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::bus::IrqLines;
    use super::super::aic::Aic;
    use super::*;
    use std::sync::Mutex;

    const FW: u32 = DRAM_BASE + 0x1_0000;
    const RINGS: u32 = DRAM_BASE + 0x8_0000;
    const MESSAGE: u32 = DRAM_BASE + 0x9_0000;
    const COMMAND: u32 = DRAM_BASE + 0xa_0000;
    const IN_PROGRESS: u32 = u32::MAX;

    type Seen = Arc<Mutex<Vec<[u8; 512]>>>;
    struct Flash(Seen);
    impl FlashEndpoint for Flash {
        fn command(&mut self, _ctx: &Ctx, cmd: &mut [u8; 512]) {
            self.0.lock().unwrap().push(*cmd);
            cmd[8..12].copy_from_slice(&1u32.to_le_bytes());
            cmd[511] = 0xee;
        }
    }

    /// The AP's half of a ring, with the driver's index rules.
    struct Endpoint { number: u32, slots: u32, send: u32, receive: u32 }

    /// Plays EmbeddedIOP and AppleA5IOP.
    struct Ap { ram: Ram, irq: IrqLines, now: u64, iop: Iop, seen: Seen, control: Endpoint, fmi: Endpoint }

    macro_rules! ctx { ($ap:expr) => { Ctx { ram: &$ap.ram, irq: &$ap.irq, now: $ap.now } } }

    impl Ap {
        fn new() -> Self {
            let ram = Ram::new(0x10_0000);
            let endpoint = |number, slots| {
                let ring = RINGS + number * 0x1000;
                for i in 0..slots { assert!(ram.write_u32(ring + i * SLOT, 1)) }
                assert!(ram.write_u32(FW + CONFIG_RINGS + 8 * number, ring + 0x4000_0000));
                assert!(ram.write_u32(FW + CONFIG_RINGS + 8 * number + 4, slots));
                Endpoint { number, slots, send: 0, receive: 0 }
            };
            let (control, fmi) = (endpoint(0, 2), endpoint(5, 3));
            assert!(ram.write_u32(FW + CONFIG, CONFIG_MAGIC));
            let seen = Seen::default();
            let iop = Iop::new(Box::new(Flash(seen.clone())), Aic::new().lines());
            Self { ram, irq: IrqLines::default(), now: 0, iop, seen, control, fmi }
        }
        fn started() -> Self {
            let mut ap = Self::new();
            ap.start_cpu();
            assert_eq!(ap.iop.state(), State::Running);
            ap
        }
        fn reg(&mut self, offset: u32, value: u32) { self.iop.write(&ctx!(self), offset, Size::Word, value) }
        fn start_cpu(&mut self) {
            for (offset, value) in [(0, 0), (4, FW), (0x34, 0x01ff_01ff), (0, 1)] { self.reg(offset, value) }
        }
        fn word(&self, pa: u32) -> u32 { self.ram.read_u32(pa).unwrap() }
        fn irq(&self) -> bool { self.iop.aic.take_soft(IRQ) }
        fn post(&mut self, fmi: bool, item: u32) {
            let e = if fmi { &mut self.fmi } else { &mut self.control };
            assert!(self.ram.write_u32(RINGS + e.number * 0x1000 + e.send * SLOT, item));
            e.send = (e.send + 1) % e.slots;
        }
        fn ring_doorbell(&mut self) { self.iop.doorbell(&ctx!(self)) }
        /// True once the slot the driver waits for has come back.
        fn receive(&mut self, fmi: bool) -> bool {
            let e = if fmi { &mut self.fmi } else { &mut self.control };
            let done = self.ram.read_u32(RINGS + e.number * 0x1000 + e.receive * SLOT).unwrap() & 1 == 1;
            if done { e.receive = (e.receive + 1) % e.slots }
            done
        }
        fn send_control(&mut self, opcode: &[u8; 4]) -> u32 {
            assert!(self.ram.write_u32(MESSAGE, u32::from_be_bytes(*opcode)));
            assert!(self.ram.write_u32(MESSAGE + 4, IN_PROGRESS));
            self.post(false, MESSAGE + 0x4000_0000);
            self.ring_doorbell();
            assert!(self.irq() && self.receive(false));
            self.word(MESSAGE + 4)
        }
    }

    #[test]
    fn start_up_and_repeated_pings() {
        let mut ap = Ap::started();
        assert!(!ap.irq());
        for sequence in 1..=5 {
            assert!(ap.ram.write_u32(MESSAGE + 8, sequence));
            assert_eq!(ap.send_control(b"nop "), 0);
            assert_eq!(ap.word(MESSAGE + 8), sequence);
        }
        assert!(ap.iop.notes().is_empty());
    }

    #[test]
    fn message_posted_before_the_core_runs_is_answered_at_start() {
        let mut ap = Ap::new();
        assert!(ap.ram.write_u32(MESSAGE, NOP) && ap.ram.write_u32(MESSAGE + 4, IN_PROGRESS));
        ap.post(false, MESSAGE + 0x4000_0000);
        ap.ring_doorbell();
        assert!(!ap.irq());
        ap.start_cpu();
        assert!(ap.irq() && ap.receive(false));
        assert_eq!(ap.word(MESSAGE + 4), 0);
    }

    #[test]
    fn sleep_keeps_the_slot_position_for_the_next_start() {
        let mut ap = Ap::started();
        ap.send_control(b"nop ");
        ap.send_control(b"nop ");
        assert_eq!(ap.send_control(b"slep"), 0);
        assert_eq!(ap.iop.state(), State::Asleep);
        ap.reg(0, 0);
        assert_eq!(ap.iop.state(), State::Stopped);
        ap.start_cpu();
        assert_eq!(ap.control.send, 1);
        assert_eq!(ap.send_control(b"nop "), 0);
    }

    #[test]
    fn stop_without_sleep_is_a_cold_start() {
        let mut ap = Ap::started();
        ap.send_control(b"nop ");
        ap.reg(0, 0);
        ap.start_cpu();
        (ap.control.send, ap.control.receive) = (0, 0);
        assert_eq!(ap.send_control(b"nop "), 0);
    }

    #[test]
    fn unknown_control_message_is_refused() {
        let mut ap = Ap::started();
        assert_eq!(ap.send_control(b"term"), 1);
        assert_eq!(ap.send_control(b"nop "), 0);
        assert_eq!(ap.iop.notes().len(), 1);
    }

    #[test]
    fn statistics_report_the_run_time_only() {
        let mut ap = Ap::started();
        ap.now = 0x1_0000_0005;
        assert!(ap.ram.write(MESSAGE, &[0xff; 64]));
        assert_eq!(ap.send_control(b"inst"), 0);
        assert_eq!((ap.word(MESSAGE + 8), ap.word(MESSAGE + 12)), (5, 1));
        assert!((0x10..0x38).step_by(4).all(|o| ap.word(MESSAGE + o) == 0));
        assert_eq!(ap.word(MESSAGE + 0x38), u32::MAX);
    }

    #[test]
    fn flash_command_round_trip() {
        let mut ap = Ap::started();
        assert!(ap.ram.write_u32(COMMAND, 0x16) && ap.ram.write_u32(COMMAND + 0x1fc, 0x1122_3344));
        ap.post(true, COMMAND + 0x4000_0000);
        ap.ring_doorbell();
        assert!(ap.irq() && ap.receive(true));
        assert_eq!(ap.word(COMMAND + 8), 1);
        assert_eq!(ap.word(COMMAND + 0x1fc), 0xee22_3344);
        let seen = ap.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!((seen[0][0], &seen[0][508..]), (0x16, &[0x44, 0x33, 0x22, 0x11][..]));
    }

    #[test]
    fn a_full_flash_ring_is_served_in_order_by_one_doorbell() {
        let mut ap = Ap::started();
        for i in 0..3 {
            assert!(ap.ram.write_u32(COMMAND + i * 512, i));
            ap.post(true, COMMAND + i * 512 + 0x4000_0000);
        }
        ap.ring_doorbell();
        assert!((0..3).all(|_| ap.receive(true)));
        assert_eq!(ap.seen.lock().unwrap().iter().map(|c| c[0]).collect::<Vec<_>>(), [0, 1, 2]);
    }

    #[test]
    fn messages_outside_dram_are_returned_without_touching_memory() {
        let mut ap = Ap::started();
        // Below the aperture, past the end of DRAM, and straddling its end.
        for item in [0x1000, 0xffff_fffc, DRAM_BASE + 0x10_0000 - 0x20 + 0x4000_0000] {
            ap.post(false, item);
            ap.post(true, item);
            ap.ring_doorbell();
            assert!(ap.irq() && ap.receive(false) && ap.receive(true));
        }
        assert!(ap.seen.lock().unwrap().is_empty());
        assert_eq!(ap.iop.notes().len(), 3);
        assert_eq!(ap.send_control(b"nop "), 0);
    }

    #[test]
    fn malformed_rings_are_ignored_and_others_still_work() {
        let end = DRAM_BASE + 0x10_0000 + 0x4000_0000;
        for (address, slots) in [
            (RINGS + 0x4000_0000, 0),
            (RINGS + 0x4000_0000, u32::MAX),
            (RINGS + 0x4000_0004, 2),
            (0x1000, 2),
            (end - SLOT, 2),
            (0xffff_ffc0, 256),
            (0, 3),
        ] {
            let mut ap = Ap::started();
            let entry = FW + CONFIG_RINGS + 8 * FMI0 as u32;
            assert!(ap.ram.write_u32(entry, address) && ap.ram.write_u32(entry + 4, slots));
            ap.post(true, COMMAND + 0x4000_0000);
            assert_eq!(ap.send_control(b"nop "), 0);
            assert!(ap.seen.lock().unwrap().is_empty(), "{address:#x} {slots}");
            assert_eq!(ap.iop.notes(), [Note { what: "unusable ring", value: address }]);
        }
    }

    #[test]
    fn ring_that_shrinks_restarts_inside_its_bounds() {
        let mut ap = Ap::started();
        ap.post(true, COMMAND + 0x4000_0000);
        ap.post(true, COMMAND + 0x4000_0000);
        ap.ring_doorbell();
        assert!(ap.ram.write_u32(FW + CONFIG_RINGS + 8 * FMI0 as u32 + 4, 1));
        assert!(ap.ram.write_u32(RINGS + 0x5000, COMMAND + 0x4000_0000));
        ap.ring_doorbell();
        assert_eq!(ap.word(RINGS + 0x5000) & 1, 1);
        assert_eq!(ap.seen.lock().unwrap().len(), 3);
    }

    #[test]
    fn sdio_command_is_refused() {
        let mut ap = Ap::started();
        let ring = RINGS + 0x3000;
        assert!(ap.ram.write_u32(ring, COMMAND + 0x4000_0000));
        assert!(ap.ram.write_u32(FW + CONFIG_RINGS + 24, ring + 0x4000_0000));
        assert!(ap.ram.write_u32(FW + CONFIG_RINGS + 28, 1));
        ap.ring_doorbell();
        assert!(ap.irq());
        assert_eq!((ap.word(ring) & 1, ap.word(COMMAND + 8)), (1, SDIO_REFUSED));
    }

    #[test]
    fn bad_firmware_address_does_not_start_the_core() {
        for base in [0, DRAM_BASE + 0x10_0000 - 0x1000, u32::MAX, DRAM_BASE] {
            let mut ap = Ap::new();
            for (offset, value) in [(0, 0), (4, base), (0, 1)] { ap.reg(offset, value) }
            assert_eq!(ap.iop.state(), State::Stopped);
            ap.ring_doorbell();
            assert!(!ap.irq());
        }
    }

    #[test]
    fn nmi_leaves_a_panic_string_the_kernel_can_find() {
        let mut ap = Ap::started();
        ap.iop.nmi(&ctx!(ap));
        assert_eq!(ap.iop.state(), State::Panicked);
        let text = |pointer: u32| {
            let at = ap.word(FW + pointer);
            assert!(at != 0 && at < IMAGE_SIZE);
            let mut b = [0; 4];
            assert!(ap.ram.read(FW + at, &mut b));
            b
        };
        assert_eq!((&text(PANIC_STRING), &text(PANIC_FUNCTION)), (b"NMI\0", b"emul"));
        assert!(ap.word(FW + PANIC_LOG_BYTES) > 0);
    }

    #[test]
    fn unknown_registers_store_and_read_back() {
        let mut ap = Ap::new();
        ap.reg(0x40, 0x1122_3344);
        ap.iop.write(&ctx!(ap), 0x41, Size::Byte, 0xaa);
        assert_eq!(ap.iop.read(&ctx!(ap), 0x40, Size::Word), 0x1122_aa44);
        assert_eq!(ap.iop.read(&ctx!(ap), 0x42, Size::Half), 0x1122);
        for offset in 0..0x1000 { ap.iop.read(&ctx!(ap), offset, Size::Word); }
        assert_eq!(ap.iop.notes().len(), MAX_NOTES);
    }
}
