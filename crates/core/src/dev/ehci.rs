//! EHCI 1.0 host controller of the USB complex (0x36400000, AIC input 0xc).
//!
//! A transfer descriptor is handed to the device in one call instead of packet by packet, and
//! completes in no guest time, so bulk throughput is limited by the host alone. The driver queues
//! work by writing memory, without touching a register, so an enabled schedule is polled: after
//! progress every 10 us, then at doubling intervals up to one microframe. No descriptor is cached
//! between calls, which is why the async advance doorbell can be answered immediately.
//!
//! There is no hub model, hence no transaction translator: endpoints that are not high speed and
//! split isochronous descriptors get no answer and fail with a transaction error.
use super::usb_phy::{EHCI_IRQ, Regs, extract, merge};
use super::{UsbDevice, UsbResult};
use crate::bus::{Ctx, Device, Ram, Size};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}, fence};

/// Apple's device tree uses ports 1 (dock connector), 2 (baseband) and 4 (Wi-Fi). The driver only
/// operates ports that have a child node with `port` and `port-type`, so ports 3 and 5 need one added;
/// type 0 is a plain port, without cable detection or HSIC handshake. The A6 has no port 5.
pub const PORTS: usize = 5;

const CAPLENGTH: u32 = 0x10;
const USBCMD: u32 = 0x10;
const USBSTS: u32 = 0x14;
const USBINTR: u32 = 0x18;
const FRINDEX: u32 = 0x1c;
const CTRLDSSEGMENT: u32 = 0x20;
const PERIODICLISTBASE: u32 = 0x24;
const ASYNCLISTADDR: u32 = 0x28;
const CONFIGFLAG: u32 = 0x50;
const PORTSC: u32 = 0x54;
const PORTSC_END: u32 = PORTSC + 4 * PORTS as u32;
/// Synopsys INSNREG08, the mask of HSIC ports.
const HSIC_ENABLE: u32 = 0xb0;

const CMD_RUN: u32 = 1;
const CMD_RESET: u32 = 1 << 1;
const CMD_PERIODIC: u32 = 1 << 4;
const CMD_ASYNC: u32 = 1 << 5;
const CMD_DOORBELL: u32 = 1 << 6;

const STS_INT: u32 = 1;
const STS_ERROR: u32 = 1 << 1;
const STS_PORT: u32 = 1 << 2;
const STS_ROLLOVER: u32 = 1 << 3;
const STS_HOST_ERROR: u32 = 1 << 4;
const STS_ADVANCE: u32 = 1 << 5;
const STS_EVENTS: u32 = 0x3f;

const PORT_CONNECT: u32 = 1;
const PORT_CONNECT_CHANGE: u32 = 1 << 1;
const PORT_ENABLE: u32 = 1 << 2;
const PORT_CHANGES: u32 = 0x2a;
const PORT_RESUME: u32 = 1 << 6;
const PORT_SUSPEND: u32 = 1 << 7;
const PORT_RESET: u32 = 1 << 8;
const PORT_POWER: u32 = 1 << 12;
const PORT_OWNER: u32 = 1 << 13;
/// Indicator, test and wake fields: storage only.
const PORT_STORED: u32 = 0x007f_c000;

const TD_XACT: u32 = 1 << 3;
const TD_BUFFER: u32 = 1 << 5;
const TD_HALTED: u32 = 1 << 6;
const TD_ACTIVE: u32 = 1 << 7;
const TD_RETRIES: u32 = 3 << 10;
const TD_IOC: u32 = 1 << 15;
const TD_TOGGLE: u32 = 1 << 31;
const PID_OUT: u32 = 0;
const PID_IN: u32 = 1;
const PID_SETUP: u32 = 2;

const PAGE: u32 = 4096;
/// Largest transfer one descriptor can describe: five pages.
const TD_MAX: usize = 5 * PAGE as usize;

/// Guest ticks (24 MHz) per 125 us microframe.
const MICROFRAME: u64 = 3_000;
const POLL_MIN: u64 = 240;
const POLL_MAX: u64 = MICROFRAME;
/// Work done per `tick`, so that a hostile schedule cannot hold the device thread.
const TDS_PER_TICK: usize = 64;
const TDS_PER_QH: usize = 32;
const QHS_PER_TICK: usize = 64;
const LINKS_PER_FRAME: usize = 128;
/// Frames caught up after a pause; older ones are skipped, as an overrun host would.
const FRAMES_PER_TICK: u64 = 32;

/// A schedule or buffer address outside DRAM; stops the controller.
struct BusError;
type Dma<T> = Result<T, BusError>;

fn load(ram: &Ram, base: u32, offset: u32) -> Dma<u32> { ram.read_u32(base.wrapping_add(offset)).ok_or(BusError) }
fn store(ram: &Ram, base: u32, offset: u32, v: u32) -> Dma<()> {
    if ram.write_u32(base.wrapping_add(offset), v) { Ok(()) } else { Err(BusError) }
}
/// Replaces the token of a queue head, after everything written before it. If software changed the
/// token since `seen` was read, it is retiring the queue and its value stays.
fn store_token(ram: &Ram, qh: u32, seen: u32, new: u32) -> Dma<()> {
    let offset = ram.offset(qh.wrapping_add(0x18), 4).ok_or(BusError)?;
    // SAFETY: `offset` bounds the word, and queue heads are 32-byte aligned.
    let word = unsafe { AtomicU32::from_ptr(ram.base().add(offset as usize).cast()) };
    let _ = word.compare_exchange(seen.to_le(), new.to_le(), Release, Relaxed);
    Ok(())
}

/// Host address of `len` bytes of DRAM at `pa`, and how many of them precede the first aligned
/// double word. `Ram` copies single bytes; disk data is worth moving eight at a time.
fn split_copy(ram: &Ram, pa: u32, len: usize) -> Dma<(*mut u8, usize)> {
    let offset = u32::try_from(len).ok().and_then(|n| ram.offset(pa, n)).ok_or(BusError)?;
    // SAFETY: `offset` is within the allocation.
    Ok((unsafe { ram.base().add(offset as usize) }, ((8 - pa as usize % 8) % 8).min(len)))
}
fn copy_from_ram(ram: &Ram, pa: u32, out: &mut [u8]) -> Dma<()> {
    let (src, head) = split_copy(ram, pa, out.len())?;
    let (first, rest) = out.split_at_mut(head);
    let (words, tail) = rest.as_chunks_mut::<8>();
    let mut at = head;
    for w in words {
        // SAFETY: `at + 8` is within the range checked by `split_copy`, and `src + at` is aligned.
        *w = unsafe { AtomicU64::from_ptr(src.add(at).cast()) }.load(Relaxed).to_ne_bytes();
        at += 8;
    }
    let ok = ram.read(pa, first) && ram.read(pa + at as u32, tail);
    if ok { Ok(()) } else { Err(BusError) }
}
fn copy_to_ram(ram: &Ram, pa: u32, data: &[u8]) -> Dma<()> {
    let (dst, head) = split_copy(ram, pa, data.len())?;
    let (first, rest) = data.split_at(head);
    let (words, tail) = rest.as_chunks::<8>();
    let mut at = head;
    for w in words {
        // SAFETY: as in `copy_from_ram`.
        unsafe { AtomicU64::from_ptr(dst.add(at).cast()) }.store(u64::from_ne_bytes(*w), Relaxed);
        at += 8;
    }
    let ok = ram.write(pa, first) && ram.write(pa + at as u32, tail);
    if ok { Ok(()) } else { Err(BusError) }
}
/// Splits `len` bytes at `offset` of a page list into physically contiguous pieces, passing their
/// address and position. The caller has checked that the list is long enough.
fn pages(list: &[u32], offset: u32, len: u32, mut f: impl FnMut(u32, std::ops::Range<usize>) -> Dma<()>) -> Dma<()> {
    let mut done = 0;
    while done < len {
        let at = offset + done;
        let page = list.get((at / PAGE) as usize).ok_or(BusError)? & !(PAGE - 1);
        let n = (PAGE - at % PAGE).min(len - done);
        f(page + at % PAGE, done as usize..(done + n) as usize)?;
        done += n;
    }
    Ok(())
}

#[derive(Default)]
struct Port {
    device: Option<Box<dyn UsbDevice>>,
    /// PORTSC without the line state.
    sc: u32,
    address: u8,
    /// Address from SET_ADDRESS, effective after the status stage.
    new_address: Option<u8>,
}
impl Port {
    fn read(&self) -> u32 {
        // An idle high-speed device drives J until the port is enabled; resume drives K.
        let line = match self.sc {
            sc if sc & PORT_RESUME != 0 => 1 << 10,
            sc if sc & PORT_CONNECT == 0 || sc & PORT_RESET != 0 => 0,
            sc if sc & PORT_ENABLE == 0 || sc & PORT_SUSPEND != 0 => 1 << 11,
            _ => 0,
        };
        self.sc | line
    }
    /// Brings the connect status in line with power, routing and the attached device.
    fn update_connect(&mut self) {
        let present = self.device.is_some() && self.sc & (PORT_POWER | PORT_OWNER) == PORT_POWER;
        if present && self.sc & PORT_CONNECT == 0 {
            self.sc |= PORT_CONNECT | PORT_CONNECT_CHANGE;
        } else if !present {
            self.sc &= !(PORT_CONNECT | PORT_ENABLE | PORT_SUSPEND | PORT_RESUME);
        }
    }
    fn write(&mut self, v: u32) {
        self.sc &= !(v & PORT_CHANGES);
        self.sc = self.sc & !(PORT_STORED | PORT_POWER | PORT_OWNER) | v & (PORT_STORED | PORT_POWER | PORT_OWNER);
        if v & PORT_ENABLE == 0 { self.sc &= !(PORT_ENABLE | PORT_SUSPEND | PORT_RESUME) }
        self.update_connect();
        if self.sc & PORT_POWER == 0 {
            self.sc &= !PORT_RESET;
            return;
        }
        let was = self.sc;
        if v & PORT_RESET != 0 {
            self.sc = self.sc & !(PORT_ENABLE | PORT_SUSPEND | PORT_RESUME) | PORT_RESET;
        } else if was & PORT_RESET != 0 {
            self.sc &= !PORT_RESET;
            if let Some(device) = self.device.as_mut().filter(|_| was & PORT_CONNECT != 0) {
                device.reset();
                self.address = 0;
                self.new_address = None;
                self.sc |= PORT_ENABLE;
            }
        } else if was & PORT_ENABLE != 0 {
            if v & PORT_RESUME != 0 { self.sc |= PORT_RESUME }
            else if was & PORT_RESUME != 0 { self.sc &= !(PORT_RESUME | PORT_SUSPEND) }
            else if v & PORT_SUSPEND != 0 { self.sc |= PORT_SUSPEND }
        }
    }
    /// Runs a control setup stage, following address assignment.
    fn setup(&mut self, packet: [u8; 8]) -> UsbResult {
        self.new_address = (packet[..2] == [0x00, 0x05]).then_some(packet[2] & 0x7f);
        self.device.as_mut().map_or(UsbResult::Stall, |d| d.setup(packet))
    }
    fn data_in(&mut self, endpoint: u8, out: &mut [u8]) -> UsbResult {
        let Some(device) = &mut self.device else { return UsbResult::Stall };
        let result = device.data_in(endpoint, out);
        if endpoint == 0 && out.is_empty() && matches!(result, UsbResult::Ok(_)) && let Some(a) = self.new_address.take() {
            self.address = a;
        }
        result
    }
    fn data_out(&mut self, endpoint: u8, data: &[u8]) -> UsbResult {
        self.device.as_mut().map_or(UsbResult::Stall, |d| d.data_out(endpoint, data))
    }
}
/// The enabled port whose device has this address.
fn route(ports: &mut [Port; PORTS], address: u8) -> Option<&mut Port> {
    ports.iter_mut().find(|p| p.sc & (PORT_ENABLE | PORT_SUSPEND) == PORT_ENABLE && p.address == address && p.device.is_some())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    /// Nothing to do on this queue.
    Idle,
    /// The device was not ready.
    Waiting,
    Progress,
}

/// What crossed the bulk pipes, for `Ehci::state_line`. The wrappers of the bulk-only transport tell
/// which command the disk is working on, and its NAKs that it waits for storage.
#[derive(Default)]
struct Watch {
    /// Time of the current pass over a schedule.
    now: u64,
    command: [u8; 31],
    /// When the command arrived, until its status has been sent.
    sent: Option<u64>,
    /// Status byte of the command before, and when it was sent.
    status: Option<(u8, u64)>,
    /// Data bytes of the command moved so far.
    moved: u32,
    /// Since when the OUT and IN pipes have been answering NAK.
    nak: [Option<u64>; 2],
    /// Polls answered NAK since the last transfer on either pipe.
    polls: u32,
}
impl Watch {
    fn record(&mut self, pid: u32, endpoint: u8, result: Option<UsbResult>, data: &[u8]) {
        if endpoint == 0 || pid > PID_IN { return }
        let nak = &mut self.nak[pid as usize];
        let Some(UsbResult::Ok(n)) = result else {
            if result == Some(UsbResult::Nak) {
                nak.get_or_insert(self.now);
                self.polls = self.polls.saturating_add(1);
            } else {
                *nak = None;
            }
            return;
        };
        *nak = None;
        self.polls = 0;
        if pid == PID_OUT && data.len() == 31 && data.starts_with(b"USBC") {
            self.command.copy_from_slice(data);
            self.sent = Some(self.now);
            self.moved = 0;
        } else if pid == PID_IN && n == 13 && data.starts_with(b"USBS") {
            self.sent = None;
            self.status = Some((data[12], self.now));
        } else {
            self.moved = self.moved.saturating_add(n as u32);
        }
    }
    fn word(&self, at: usize) -> u32 { u32::from_le_bytes(std::array::from_fn(|i| self.command[at + i])) }
    /// Since when a storage read (`false`) or write (`true`) has held up the command.
    fn storage(&self) -> Option<(bool, u64)> {
        self.sent?;
        let [out, input] = self.nak;
        let reads = self.command[12] & 0x80 != 0;
        if self.moved < self.word(8) && !reads { out.map(|t| (true, t)) } else { input.map(|t| (!reads, t)) }
    }
}

pub struct Ehci {
    ports: [Port; PORTS],
    data: Box<[u8]>,
    regs: Regs,
    command: u32,
    events: u32,
    enable: u32,
    configured: bool,
    periodic_list: u32,
    async_list: u32,
    /// Next queue head to visit.
    async_at: u32,
    async_due: u64,
    poll: u64,
    /// Microframe count at guest time `epoch`; it advances from there while running.
    epoch: u64,
    epoch_frame: u64,
    /// First microframe the periodic schedule has not covered.
    periodic_at: u64,
    rollovers: u64,
    /// A device was plugged or unplugged; the interrupt line needs an update.
    replugged: bool,
    watch: Watch,
    /// Last call of `tick`, and since when the interrupt line has been up.
    ticked: u64,
    raised: Option<u64>,
}
impl Default for Ehci { fn default() -> Self { Self::new() } }
impl Ehci {
    pub fn new() -> Self {
        let mut hc = Self {
            ports: Default::default(),
            data: vec![0; TD_MAX].into(),
            regs: Regs::new(0x1_0000),
            command: 0, events: 0, enable: 0, configured: false,
            periodic_list: 0, async_list: 0, async_at: 0, async_due: 0, poll: POLL_MIN,
            epoch: 0, epoch_frame: 0, periodic_at: 0, rollovers: 0, replugged: false,
            watch: Watch::default(), ticked: 0, raised: None,
        };
        hc.reset();
        hc
    }
    /// Plugs a high-speed device into `port` (1 to `PORTS`). Returns it if the port does not exist
    /// or is occupied.
    pub fn attach(&mut self, port: usize, device: Box<dyn UsbDevice>) -> Result<(), Box<dyn UsbDevice>> {
        let Some(p) = port.checked_sub(1).and_then(|i| self.ports.get_mut(i)) else { return Err(device) };
        if p.device.is_some() { return Err(device) }
        p.device = Some(device);
        p.update_connect();
        self.port_events();
        Ok(())
    }
    pub fn detach(&mut self, port: usize) -> Option<Box<dyn UsbDevice>> {
        let p = self.ports.get_mut(port.checked_sub(1)?)?;
        let device = p.device.take()?;
        if p.sc & PORT_CONNECT != 0 { p.sc |= PORT_CONNECT_CHANGE }
        p.update_connect();
        self.port_events();
        Some(device)
    }
    /// Offsets the guest used whose meaning is not known.
    pub fn unmodelled(&self) -> Vec<u32> { self.regs.noted() }

    /// One line about the controller and the disk behind it, for a guest that seems stuck. Changes
    /// nothing. Ages are in milliseconds of guest time.
    pub fn state_line(&self, now: u64, ram: &Ram) -> String {
        use std::fmt::Write;
        let age = |since: u64| now.saturating_sub(since) / 24_000;
        let mut line = format!(
            "ehci: cmd {:#x} sts {:#x} intr {:#x} frindex {:#x}, async at {:#x} due in {} us, ticked {} ms ago, irq ",
            self.command, self.reg(now, USBSTS), self.enable, self.reg(now, FRINDEX), self.async_at,
            self.async_due.wrapping_sub(now) as i64 / 24, age(self.ticked),
        );
        // Writing to a `String` cannot fail.
        let _ = match self.raised {
            Some(t) => write!(line, "up for {} ms", age(t)),
            None => write!(line, "down"),
        };
        let mut qh = self.async_list;
        for _ in 0..8 {
            let word = |offset| ram.read_u32(qh.wrapping_add(offset));
            let (Some(link), Some(endpoint), Some(next), Some(token)) = (word(0), word(4), word(0x10), word(0x18)) else { break };
            // The descriptor to run next; an active one that stays there has been overlooked.
            let queued = if next & 1 == 0 { ram.read_u32((next & !0x1f) + 8).unwrap_or(0) } else { 0 };
            let at = if qh == self.async_at { "*" } else { "" };
            let _ = write!(line, "; {at}qh {qh:#x} ep {}.{} token {token:#x} next {queued:#x}", endpoint & 0x7f, endpoint >> 8 & 15);
            qh = link & !0x1f;
            if link & 7 != 2 || qh == self.async_list { break }
        }
        let watch = &self.watch;
        let c = &watch.command;
        let _ = match watch.sent {
            Some(t) => write!(
                line, "; disk: op {:#04x} lba {} blocks {} tag {:#x} for {} ms, {} of {} bytes, ",
                c[15], u32::from_be_bytes([c[17], c[18], c[19], c[20]]), u16::from_be_bytes([c[22], c[23]]),
                watch.word(4), age(t), watch.moved, watch.word(8),
            ),
            None => write!(line, "; disk: no command, "),
        };
        let _ = match (watch.storage(), watch.status) {
            (Some((write, t)), _) => write!(
                line, "storage {} pending for {} ms, {} polls", if write { "write or flush" } else { "read" }, age(t), watch.polls,
            ),
            (None, Some((status, t))) => write!(line, "last status {status} {} ms ago", age(t)),
            (None, None) => write!(line, "no status yet"),
        };
        line
    }

    fn port_events(&mut self) {
        self.replugged = true;
        if self.ports.iter().any(|p| p.sc & PORT_CHANGES != 0) { self.events |= STS_PORT }
    }
    fn reset(&mut self) {
        // Interrupt threshold of eight microframes; stored only, interrupts are not delayed.
        self.command = 8 << 16;
        self.events = 0;
        self.enable = 0;
        self.configured = false;
        self.periodic_list = 0;
        self.async_list = 0;
        self.async_at = 0;
        self.epoch_frame = 0;
        self.rollovers = 0;
        for p in &mut self.ports {
            // Unpowered, and routed to the companion controller until CONFIGFLAG is set.
            p.sc = PORT_OWNER;
        }
    }

    fn running(&self) -> bool { self.command & CMD_RUN != 0 }
    fn microframe(&self, now: u64) -> u64 {
        let elapsed = if self.running() { now.saturating_sub(self.epoch) / MICROFRAME } else { 0 };
        self.epoch_frame + elapsed
    }
    fn time_of(&self, microframe: u64) -> u64 {
        self.epoch + microframe.saturating_sub(self.epoch_frame) * MICROFRAME
    }
    /// Frame list entries as a power of two: 1024, 512 or 256.
    fn list_bits(&self) -> u32 { 10 - (self.command >> 2 & 3).min(2) }
    fn sync_frames(&mut self, now: u64) {
        let rollovers = self.microframe(now) >> (self.list_bits() + 3);
        if rollovers != self.rollovers {
            self.rollovers = rollovers;
            self.events |= STS_ROLLOVER;
        }
    }

    fn reg(&self, now: u64, offset: u32) -> u32 {
        match offset {
            0x00 => 0x0100 << 16 | CAPLENGTH,
            // Per-port power, one companion port on each of two companion controllers.
            0x04 => 2 << 12 | 1 << 8 | 1 << 4 | PORTS as u32,
            // 32-bit addresses, programmable frame list, no asynchronous park.
            0x08 => 1 << 4 | 1 << 1,
            USBCMD => self.command,
            USBSTS => {
                let halted = if self.running() { 0 } else { 1 << 12 };
                let schedules = if self.running() { (self.command & (CMD_PERIODIC | CMD_ASYNC)) << 10 } else { 0 };
                self.events | halted | schedules
            }
            USBINTR => self.enable,
            FRINDEX => (self.microframe(now) & 0x3fff) as u32,
            CTRLDSSEGMENT => 0,
            PERIODICLISTBASE => self.periodic_list,
            ASYNCLISTADDR => self.async_list,
            CONFIGFLAG => self.configured.into(),
            PORTSC..PORTSC_END => self.ports[(offset - PORTSC) as usize / 4].read(),
            _ => self.regs.get(offset),
        }
    }
    fn write_command(&mut self, now: u64, v: u32) {
        if v & CMD_RESET != 0 { return self.reset() }
        let frame = self.microframe(now);
        let old = self.command;
        self.command = v & 0x00ff_003d;
        if (old ^ self.command) & CMD_RUN != 0 {
            self.epoch = now;
            self.epoch_frame = frame;
        }
        self.rollovers = frame >> (self.list_bits() + 3);
        let started = self.command & if old & CMD_RUN == 0 { !0 } else { !old };
        if started & CMD_PERIODIC != 0 { self.periodic_at = frame }
        if started & CMD_ASYNC != 0 || v & CMD_DOORBELL != 0 {
            // After the doorbell the remembered queue head may be gone; the list head may not.
            self.async_at = self.async_list;
            self.poll = POLL_MIN;
            self.async_due = now;
        }
        if v & CMD_DOORBELL != 0 { self.events |= STS_ADVANCE }
    }
    fn update_irq(&mut self, ctx: &Ctx) {
        let up = self.events & self.enable != 0;
        self.raised = up.then(|| self.raised.unwrap_or(ctx.now));
        ctx.irq.set(EHCI_IRQ, up);
    }

    /// Runs the current descriptor of a queue head, or loads the next one, moving at most `limit`
    /// bytes.
    fn step(&mut self, ram: &Ram, qh: u32, limit: u32) -> Dma<Step> {
        let seen = load(ram, qh, 0x18)?;
        if seen & TD_HALTED != 0 { return Ok(Step::Idle) }
        let mut token = seen;
        if seen & TD_ACTIVE == 0 {
            // A short transfer continues at the alternate descriptor.
            let alternate = load(ram, qh, 0x14)?;
            let link = if seen >> 16 & 0x7fff != 0 && alternate & 1 == 0 { alternate } else { load(ram, qh, 0x10)? };
            if link & 1 != 0 { return Ok(Step::Idle) }
            let td = link & !0x1f;
            token = load(ram, td, 8)?;
            if token & TD_ACTIVE == 0 { return Ok(Step::Idle) }
            // Software fills the descriptor before it sets the active bit.
            fence(Acquire);
            store(ram, qh, 0x0c, td)?;
            store(ram, qh, 0x10, load(ram, td, 0)?)?;
            store(ram, qh, 0x14, load(ram, td, 4)?)?;
            for i in 0..5 { store(ram, qh, 0x1c + i * 4, load(ram, td, 0x0c + i * 4)?)? }
            // The data toggle comes from the descriptor only if the endpoint asks for it.
            if load(ram, qh, 4)? & 1 << 14 == 0 { token = token & !TD_TOGGLE | seen & TD_TOGGLE }
            if token & TD_HALTED != 0 {
                store_token(ram, qh, seen, token)?;
                return Ok(Step::Idle);
            }
        }

        let endpoint = load(ram, qh, 4)?;
        let mut buffers = [0; 5];
        for (i, b) in (0..).zip(&mut buffers) { *b = load(ram, qh, 0x1c + i * 4)? }
        let packet = (endpoint >> 16 & 0x7ff).max(1);
        let total = token >> 16 & 0x7fff;
        let start = (token >> 12 & 7) * PAGE + buffers[0] % PAGE;
        let want = total.min(limit);
        let pid = token >> 8 & 3;
        let number = (endpoint >> 8 & 15) as u8;
        let fits = start + total <= TD_MAX as u32;

        let high_speed = endpoint >> 12 & 3 == 2;
        let port = route(&mut self.ports, (endpoint & 0x7f) as u8).filter(|_| high_speed);
        // `None` is a transaction the device did not answer.
        let result = match (pid, port) {
            _ if !fits => Some(UsbResult::Stall),
            (PID_OUT, Some(port)) => {
                let data = &mut self.data[..want as usize];
                pages(&buffers, start, want, |pa, at| copy_from_ram(ram, pa, &mut data[at]))?;
                Some(port.data_out(number, data))
            }
            (PID_IN, Some(port)) => {
                let data = &mut self.data[..want as usize];
                let result = port.data_in(number, data);
                if let UsbResult::Ok(n) = result {
                    pages(&buffers, start, want.min(n as u32), |pa, at| copy_to_ram(ram, pa, &data[at]))?;
                }
                Some(result)
            }
            (PID_SETUP, Some(port)) if total == 8 => {
                let mut setup = [0; 8];
                pages(&buffers, start, 8, |pa, at| copy_from_ram(ram, pa, &mut setup[at]))?;
                match port.setup(setup) {
                    UsbResult::Ok(_) => Some(UsbResult::Ok(8)),
                    other => Some(other),
                }
            }
            _ => None,
        };
        self.watch.record(pid, number, result, &self.data[..want.min(TD_MAX as u32) as usize]);

        match result {
            Some(UsbResult::Ok(n)) if n > 0 || want == 0 || pid == PID_IN => {
                let n = want.min(n as u32);
                let short = pid == PID_IN && n < want;
                let packets = if pid == PID_SETUP { 1 } else if short { n / packet + 1 } else { n.div_ceil(packet).max(1) };
                let end = start + n;
                buffers[0] = (buffers[0] & !(PAGE - 1)) + end % PAGE;
                store(ram, qh, 0x1c, buffers[0])?;
                token = (token ^ (packets & 1) << 31) & !(0x7fff << 16 | 7 << 12) | (total - n) << 16 | (end / PAGE) << 12;
                if short || n == total {
                    token &= !TD_ACTIVE;
                    if short || token & TD_IOC != 0 { self.events |= STS_INT }
                }
            }
            Some(UsbResult::Ok(_) | UsbResult::Nak) => {
                // The nak counter is reloaded on each pass, so it ends one below the reload value.
                let nak = load(ram, qh, 0x14)?;
                let count = (endpoint >> 28).saturating_sub(1) << 1;
                if nak & 0x1e != count { store(ram, qh, 0x14, nak & !0x1e | count)? }
                if token != seen { store_token(ram, qh, seen, token)? }
                return Ok(Step::Waiting);
            }
            // Without a retry limit the transaction is repeated for ever.
            None if token & TD_RETRIES == 0 => {
                store_token(ram, qh, seen, token | TD_XACT)?;
                return Ok(Step::Waiting);
            }
            failed => {
                token = token & !TD_ACTIVE | TD_HALTED;
                if !fits { token |= TD_BUFFER }
                // A device that does not answer once will not answer the retries either.
                if failed.is_none() { token = token & !TD_RETRIES | TD_XACT }
                self.events |= STS_ERROR | if token & TD_IOC != 0 { STS_INT } else { 0 };
            }
        }
        store_token(ram, qh, seen, token)?;
        if token & TD_ACTIVE == 0 {
            let td = load(ram, qh, 0x0c)? & !0x1f;
            // The data and the queue head must be visible before the descriptor is given back.
            fence(Release);
            store(ram, td, 8, token)?;
        }
        Ok(Step::Progress)
    }

    fn run_async(&mut self, now: u64, ram: &Ram) -> Dma<()> {
        let first = self.async_at;
        let mut qh = first;
        let mut budget = TDS_PER_TICK;
        for _ in 0..QHS_PER_TICK {
            for _ in 0..TDS_PER_QH.min(budget) {
                if self.step(ram, qh, u32::MAX)? != Step::Progress { break }
                budget -= 1;
            }
            let link = load(ram, qh, 0)?;
            // Only queue heads belong here; anything else ends the pass.
            if link & 7 != 2 {
                qh = self.async_list;
                break;
            }
            qh = link & !0x1f;
            if qh == first || budget == 0 { break }
        }
        self.async_at = qh;
        self.poll = if budget < TDS_PER_TICK { POLL_MIN } else { (self.poll * 2).min(POLL_MAX) };
        self.async_due = now + self.poll;
        Ok(())
    }

    /// Covers all frames that have ended since the last call.
    fn run_periodic(&mut self, now: u64, ram: &Ram) -> Dma<()> {
        let end = self.microframe(now) & !7;
        self.periodic_at = self.periodic_at.max(end.saturating_sub(FRAMES_PER_TICK * 8));
        while self.periodic_at < end {
            let microframes = 0xff << (self.periodic_at & 7) & 0xff;
            let entry = (self.periodic_at >> 3) as u32 & ((1 << self.list_bits()) - 1);
            self.periodic_at = (self.periodic_at | 7) + 1;
            let mut link = load(ram, self.periodic_list, entry * 4)?;
            for _ in 0..LINKS_PER_FRAME {
                if link & 1 != 0 { break }
                let node = link & !0x1f;
                match link >> 1 & 3 {
                    0 => self.isochronous(ram, node, microframes)?,
                    1 => {
                        let schedule = load(ram, node, 8)?;
                        let packet = load(ram, node, 4)? >> 16 & 0x7ff;
                        let limit = (schedule >> 30).max(1) * packet.max(1);
                        for _ in 0..(schedule & microframes).count_ones() {
                            if self.step(ram, node, limit)? != Step::Progress { break }
                        }
                    }
                    2 => {
                        let token = load(ram, node, 0x0c)?;
                        if token & TD_ACTIVE != 0 {
                            store(ram, node, 0x0c, token & !TD_ACTIVE | TD_XACT)?;
                            self.events |= STS_ERROR | token >> 31;
                        }
                    }
                    // Frame span nodes only matter to split transactions; follow the normal path.
                    _ => {}
                }
                link = load(ram, node, 0)?;
            }
        }
        Ok(())
    }

    /// Runs the transactions of a high-speed isochronous descriptor due in `microframes`.
    fn isochronous(&mut self, ram: &Ram, itd: u32, microframes: u32) -> Dma<()> {
        for i in (0..8).filter(|i| microframes >> i & 1 != 0) {
            let slot = 4 + i * 4;
            let transaction = load(ram, itd, slot)?;
            if transaction >> 31 == 0 { continue }
            fence(Acquire);
            let mut buffers = [0; 7];
            for (i, b) in (0..).zip(&mut buffers) { *b = load(ram, itd, 0x24 + i * 4)? }
            let len = (transaction >> 16 & 0xfff).min(3 * 1024);
            let start = (transaction >> 12 & 7) * PAGE + transaction % PAGE;
            let number = (buffers[0] >> 8 & 15) as u8;
            let data = &mut self.data[..len as usize];
            // Status bits: 1 no answer, 4 buffer error.
            let (status, moved) = match route(&mut self.ports, (buffers[0] & 0x7f) as u8) {
                _ if start + len > 7 * PAGE => (4, 0),
                None => (1, 0),
                Some(port) if buffers[1] & 1 << 11 != 0 => match port.data_in(number, data) {
                    UsbResult::Ok(n) => {
                        let n = len.min(n as u32);
                        pages(&buffers, start, n, |pa, at| copy_to_ram(ram, pa, &data[at]))?;
                        (0, n)
                    }
                    UsbResult::Nak => (0, 0),
                    UsbResult::Stall => (1, 0),
                },
                Some(port) => {
                    pages(&buffers, start, len, |pa, at| copy_from_ram(ram, pa, &mut data[at]))?;
                    // Isochronous endpoints do not acknowledge, so a refusal goes unnoticed.
                    port.data_out(number, data);
                    (0, len)
                }
            };
            fence(Release);
            store(ram, itd, slot, transaction & 0xffff | moved << 16 | status << 28)?;
            if status != 0 { self.events |= STS_ERROR }
            if transaction & TD_IOC != 0 { self.events |= STS_INT }
        }
        Ok(())
    }
}

impl Device for Ehci {
    fn read(&mut self, ctx: &Ctx, offset: u32, size: Size) -> u32 {
        let reg = offset & !3;
        if !known(reg) { self.regs.note(reg) }
        if reg == USBSTS { self.sync_frames(ctx.now) }
        extract(self.reg(ctx.now, reg), offset, size)
    }
    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        let reg = offset & !3;
        let write_clear = match reg { USBSTS => !0, PORTSC..PORTSC_END => PORT_CHANGES, _ => 0 };
        let v = merge(self.reg(ctx.now, reg) & !write_clear, offset, size, value);
        self.sync_frames(ctx.now);
        match reg {
            0x00..CAPLENGTH | CTRLDSSEGMENT => {}
            USBCMD => self.write_command(ctx.now, v),
            USBSTS => self.events &= !v,
            USBINTR => self.enable = v & STS_EVENTS,
            FRINDEX => if !self.running() {
                self.epoch_frame = (v & 0x3fff).into();
                self.rollovers = self.epoch_frame >> (self.list_bits() + 3);
            },
            PERIODICLISTBASE => self.periodic_list = v & !0xfff,
            ASYNCLISTADDR => {
                self.async_list = v & !0x1f;
                self.async_at = self.async_list;
            }
            CONFIGFLAG => {
                self.configured = v & 1 != 0;
                for p in &mut self.ports {
                    p.sc = if self.configured { p.sc & !PORT_OWNER } else { p.sc | PORT_OWNER };
                    p.update_connect();
                }
                self.port_events();
            }
            PORTSC..PORTSC_END => {
                let port = &mut self.ports[(reg - PORTSC) as usize / 4];
                let before = port.sc;
                port.write(if self.configured { v } else { v | PORT_OWNER });
                if port.sc & PORT_RESET != 0 { (self.watch.sent, self.watch.nak) = (None, [None; 2]) }
                if port.sc & !before & PORT_CHANGES != 0 { self.events |= STS_PORT }
            }
            _ => {
                if !known(reg) { self.regs.note(reg) }
                self.regs.set(reg, v);
            }
        }
        self.update_irq(ctx);
    }
    fn deadline(&self) -> Option<u64> {
        if self.replugged { return Some(0) }
        if !self.running() { return None }
        let when = |on: u32, at: u64| if on != 0 { at } else { u64::MAX };
        let next = when(self.command & CMD_ASYNC, self.async_due)
            .min(when(self.command & CMD_PERIODIC, self.time_of((self.periodic_at | 7) + 1)))
            .min(when(self.enable & STS_ROLLOVER, self.time_of((self.rollovers + 1) << (self.list_bits() + 3))));
        (next != u64::MAX).then_some(next)
    }
    fn tick(&mut self, ctx: &Ctx) {
        self.replugged = false;
        self.ticked = ctx.now;
        self.watch.now = ctx.now;
        self.sync_frames(ctx.now);
        if self.running() {
            let mut done = Ok(());
            if self.command & CMD_PERIODIC != 0 { done = self.run_periodic(ctx.now, ctx.ram) }
            if done.is_ok() && self.command & CMD_ASYNC != 0 && ctx.now >= self.async_due {
                done = self.run_async(ctx.now, ctx.ram);
            }
            if done.is_err() {
                self.epoch_frame = self.microframe(ctx.now);
                self.command &= !CMD_RUN;
                self.events |= STS_HOST_ERROR;
            }
        }
        self.update_irq(ctx);
    }
}
fn known(reg: u32) -> bool {
    matches!(reg, 0x00..=ASYNCLISTADDR | CONFIGFLAG..PORTSC_END | HSIC_ENABLE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{DRAM_BASE, IrqLines};
    use crate::dev::usb_disk::UsbDisk;
    use crate::storage::{IoError, ReadAt, WriteAt};
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicU32;
    use std::sync::{Arc, Mutex};

    const HEAD: u32 = DRAM_BASE + 0x1000;
    const CONTROL: u32 = DRAM_BASE + 0x1080;
    const BULK_IN: u32 = DRAM_BASE + 0x1100;
    const BULK_OUT: u32 = DRAM_BASE + 0x1180;
    const TDS: u32 = DRAM_BASE + 0x2000;
    const FRAMES: u32 = DRAM_BASE + 0x4000;
    const DATA: u32 = DRAM_BASE + 0x1_0000;
    const IOC: u32 = TD_IOC;
    const RAM_SIZE: u32 = 0x10_0000;

    enum Reply { Data(Vec<u8>), Nak, Stall }
    #[derive(Default)]
    struct State { resets: u32, received: Vec<u8>, replies: VecDeque<Reply>, in_calls: u32 }
    /// Device descriptor on endpoint 0, `replies` on IN 1, everything accepted on OUT 2.
    struct Mock { state: Arc<Mutex<State>>, control: Option<Vec<u8>> }
    impl UsbDevice for Mock {
        fn reset(&mut self) { self.state.lock().unwrap().resets += 1 }
        fn setup(&mut self, p: [u8; 8]) -> UsbResult {
            let descriptor = || (0..18).map(|i| if i == 0 { 18 } else { i }).collect::<Vec<u8>>();
            self.control = match (p[0], p[1]) {
                (0x80, 6) => Some(descriptor()),
                (0, 5 | 9) => Some(vec![]),
                _ => None,
            };
            UsbResult::Ok(8)
        }
        fn data_in(&mut self, endpoint: u8, out: &mut [u8]) -> UsbResult {
            let mut state = self.state.lock().unwrap();
            state.in_calls += 1;
            let reply = match endpoint {
                0 => self.control.take().map_or(Reply::Stall, Reply::Data),
                1 => state.replies.pop_front().unwrap_or(Reply::Nak),
                _ => Reply::Stall,
            };
            match reply {
                Reply::Data(d) => {
                    out[..d.len()].copy_from_slice(&d);
                    UsbResult::Ok(d.len())
                }
                Reply::Nak => UsbResult::Nak,
                Reply::Stall => UsbResult::Stall,
            }
        }
        fn data_out(&mut self, endpoint: u8, data: &[u8]) -> UsbResult {
            if endpoint == 2 { self.state.lock().unwrap().received.extend(data) }
            UsbResult::Ok(data.len())
        }
    }

    struct Rig { ram: Ram, irq: IrqLines, now: u64, hc: Ehci, state: Arc<Mutex<State>> }
    impl Rig {
        fn new() -> Self {
            let mut rig = Self::unplugged();
            rig.plug();
            rig.bring_up()
        }
        /// Enables port 3 and starts the controller with four linked queue heads.
        fn bring_up(mut self) -> Self {
            let rig = &mut self;
            rig.w(CONFIGFLAG, 1);
            rig.enable_port();
            for (qh, next, info) in [
                (HEAD, CONTROL, 1 << 15),
                (CONTROL, BULK_IN, 64 << 16 | 1 << 14),
                (BULK_IN, BULK_OUT, 512 << 16 | 1 << 8),
                (BULK_OUT, HEAD, 512 << 16 | 2 << 8),
            ] {
                rig.put(qh, &[next | 2, info | 2 << 12, 1 << 30, 0, 1, 1, 0]);
            }
            rig.put(HEAD + 0x18, &[TD_HALTED]);
            rig.w(USBSTS, STS_EVENTS);
            rig.w(ASYNCLISTADDR, HEAD);
            rig.w(USBINTR, STS_INT | STS_ERROR | STS_HOST_ERROR);
            rig.w(USBCMD, CMD_RUN | CMD_ASYNC);
            assert_eq!(rig.r(USBSTS) & 0xf000, 0x8000);
            self
        }
        fn unplugged() -> Self {
            Self { ram: Ram::new(RAM_SIZE), irq: IrqLines::default(), now: 5_000, hc: Ehci::new(), state: Arc::default() }
        }
        fn plug(&mut self) {
            assert!(self.hc.attach(3, Box::new(Mock { state: self.state.clone(), control: None })).is_ok());
        }
        fn enable_port(&mut self) {
            self.w(PORTSC + 8, PORT_POWER);
            self.w(PORTSC + 8, PORT_POWER | PORT_RESET | PORT_CONNECT_CHANGE);
            assert_eq!(self.r(PORTSC + 8) & (PORT_ENABLE | PORT_RESET), PORT_RESET);
            self.w(PORTSC + 8, PORT_POWER);
            assert_eq!(self.r(PORTSC + 8), PORT_POWER | PORT_ENABLE | PORT_CONNECT);
        }
        fn w(&mut self, offset: u32, v: u32) {
            self.hc.write(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word, v);
        }
        fn r(&mut self, offset: u32) -> u32 {
            self.hc.read(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now }, offset, Size::Word)
        }
        /// Lets `ticks` of guest time pass, calling `tick` when due. Returns the number of calls.
        fn run(&mut self, ticks: u64) -> u32 {
            let end = self.now + ticks;
            let mut calls = 0;
            while let Some(at) = self.hc.deadline().filter(|at| *at <= end) {
                assert!(at >= self.now || calls == 0, "no progress in time");
                self.now = self.now.max(at);
                self.hc.tick(&Ctx { ram: &self.ram, irq: &self.irq, now: self.now });
                calls += 1;
            }
            self.now = end;
            calls
        }
        fn report(&self) -> String { self.hc.state_line(self.now, &self.ram) }
        fn line(&self) -> bool { self.irq.word(0) >> EHCI_IRQ & 1 != 0 }
        fn put(&self, pa: u32, words: &[u32]) {
            for (i, w) in (0..).zip(words) { assert!(self.ram.write_u32(pa + i * 4, *w)) }
        }
        fn get(&self, pa: u32) -> u32 { self.ram.read_u32(pa).unwrap() }
        fn bytes(&self, pa: u32, len: usize) -> Vec<u8> {
            let mut v = vec![0; len];
            assert!(self.ram.read(pa, &mut v));
            v
        }
        fn td(&self, i: u32) -> u32 { TDS + i * 0x40 }
        /// Writes descriptor `i`, linked to `i + 1`.
        fn fill(&self, i: u32, pid: u32, len: u32, data: u32, flags: u32) {
            let page = data & !0xfff;
            let token = len << 16 | flags | 3 << 10 | pid << 8 | TD_ACTIVE;
            self.put(self.td(i), &[self.td(i + 1), 1, token, data, page + 0x1000, page + 0x2000, page + 0x3000, page + 0x4000]);
        }
        fn end(&self, i: u32) { self.put(self.td(i), &[1, 1, 0]) }
        fn start(&self, qh: u32, i: u32) { self.put(qh + 0x10, &[self.td(i)]) }
        fn token(&self, i: u32) -> u32 { self.get(self.td(i) + 8) }
        /// A control transfer; returns the tokens of its data and status stages.
        fn control(&mut self, address: u32, request: [u8; 8], len: u32) -> (u32, u32) {
            self.put(CONTROL + 4, &[64 << 16 | 1 << 14 | 2 << 12 | address]);
            assert!(self.ram.write(DATA, &request));
            self.fill(0, PID_SETUP, 8, DATA, 0);
            let mut status = 1;
            if len > 0 {
                self.fill(1, PID_IN, len, DATA + 0x100, TD_TOGGLE);
                self.put(self.td(1) + 4, &[self.td(2)]);
                status = 2;
            }
            self.fill(status, if len > 0 { PID_OUT } else { PID_IN }, 0, 0, TD_TOGGLE | IOC);
            self.end(status + 1);
            self.put(CONTROL + 0x18, &[0]);
            self.start(CONTROL, 0);
            self.run(MICROFRAME);
            // The queue must not run whatever is written to these descriptors next.
            self.put(CONTROL + 0x10, &[1]);
            (self.token(1), self.token(status))
        }
        /// Queues a bulk-only command, its data (16 KiB per descriptor) and its status.
        fn queue_scsi(&self, cdb: &[u8], input: bool, data: u32, len: u32) {
            let mut wrapper = [0; 31];
            wrapper[..4].copy_from_slice(b"USBC");
            wrapper[4..8].copy_from_slice(&[1, 2, 3, 4]);
            wrapper[8..12].copy_from_slice(&len.to_le_bytes());
            wrapper[12] = (input as u8) << 7;
            wrapper[14] = cdb.len() as u8;
            wrapper[15..15 + cdb.len()].copy_from_slice(cdb);
            assert!(self.ram.write(WRAPPER, &wrapper));
            self.fill(0, PID_OUT, 31, WRAPPER, 0);
            let (mut out, mut inp) = (1, 32);
            for at in (0..len).step_by(0x4000) {
                let (slot, pid) = if input { (&mut inp, PID_IN) } else { (&mut out, PID_OUT) };
                self.fill(*slot, pid, (len - at).min(0x4000), data + at, 0);
                *slot += 1;
            }
            self.fill(inp, PID_IN, 13, WRAPPER + 0x100, IOC);
            self.end(out);
            self.end(inp + 1);
            self.start(BULK_IN, 32);
            self.start(BULK_OUT, 0);
        }
        /// Waits for the interrupt of the status wrapper and returns residue and status.
        fn finish_scsi(&mut self) -> (u32, u8) {
            for _ in 0..200 {
                if self.line() { break }
                self.run(MICROFRAME);
            }
            assert_eq!(self.r(USBSTS) & STS_EVENTS, STS_INT);
            self.w(USBSTS, STS_INT);
            let status = self.bytes(WRAPPER + 0x100, 13);
            assert_eq!(status[..8], *b"USBS\x01\x02\x03\x04");
            (u32::from_le_bytes([status[8], status[9], status[10], status[11]]), status[12])
        }
    }

    const WRAPPER: u32 = DRAM_BASE + 0x8000;

    /// Storage whose next `cold` reads answer `Pending`.
    struct Slow { bytes: Mutex<Vec<u8>>, cold: AtomicU32 }
    impl ReadAt for Slow {
        fn len(&self) -> u64 { self.bytes.lock().unwrap().len() as u64 }
        fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
            if self.cold.try_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_ok() { return Err(IoError::Pending) }
            let bytes = self.bytes.lock().unwrap();
            out.copy_from_slice(bytes.get(offset as usize..offset as usize + out.len()).ok_or(IoError::OutOfRange)?);
            Ok(())
        }
    }
    impl WriteAt for Slow {
        fn write_at(&self, offset: u64, data: &[u8]) -> Result<(), IoError> {
            let mut bytes = self.bytes.lock().unwrap();
            bytes.get_mut(offset as usize..offset as usize + data.len()).ok_or(IoError::OutOfRange)?.copy_from_slice(data);
            Ok(())
        }
        fn flush(&self) -> Result<(), IoError> { Ok(()) }
    }

    #[test]
    fn root_disk_works_behind_the_controller() {
        let pattern: Vec<u8> = (0..1u32 << 20).map(|i| (i ^ i >> 9) as u8).collect();
        let storage = Arc::new(Slow { bytes: Mutex::new(pattern.clone()), cold: AtomicU32::new(0) });
        let mut rig = Rig::unplugged();
        assert!(rig.hc.attach(3, Box::new(UsbDisk::new(storage.clone()))).is_ok());
        let mut rig = rig.bring_up();

        assert_eq!(rig.control(0, [0x80, 6, 0, 1, 0, 0, 64, 0], 64).0 & 0xff, 0);
        assert_eq!(rig.bytes(DATA + 0x100, 8), [18, 1, 0, 2, 0, 0, 0, 64]);
        assert_eq!(rig.control(0, [0, 5, 5, 0, 0, 0, 0, 0], 0).1 & 0xff, 0);
        assert_eq!(rig.control(5, [0x80, 6, 0, 2, 0, 0, 32, 0], 32).0 & 0x7fff_00ff, 0);
        assert_eq!(rig.control(5, [0, 9, 1, 0, 0, 0, 0, 0], 0).1 & 0xff, 0);
        for (qh, endpoint) in [(BULK_IN, 1), (BULK_OUT, 2)] {
            rig.put(qh + 4, &[512 << 16 | 2 << 12 | endpoint << 8 | 5]);
        }
        rig.w(USBSTS, STS_EVENTS);
        let data = DATA + 0x2_0200;

        // INQUIRY answers 36 of 64 bytes and stalls the endpoint, which the host then clears.
        rig.queue_scsi(&[0x12, 0, 0, 0, 64, 0], true, data, 64);
        rig.run(MICROFRAME);
        assert_eq!(rig.token(32) >> 16 & 0x7fff, 64 - 36);
        assert_eq!(rig.bytes(data + 8, 7), *b"N42WASM");
        assert_eq!(rig.token(33) & 0xff, TD_HALTED);
        assert_eq!(rig.control(5, [2, 1, 0, 0, 0x81, 0, 0, 0], 0).1 & 0xff, 0);
        rig.w(USBSTS, STS_EVENTS);
        rig.fill(33, PID_IN, 13, WRAPPER + 0x100, IOC);
        rig.put(BULK_IN + 0x0c, &[0, rig.td(33), 1, 0]);
        assert_eq!(rig.finish_scsi(), (64 - 36, 0));

        rig.queue_scsi(&[0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0], true, data, 8);
        assert_eq!(rig.finish_scsi(), (0, 0));
        assert_eq!(rig.bytes(data, 8), [0, 0, 7, 0xff, 0, 0, 2, 0]);

        // READ(10) of 100 blocks at 7. Storage has nothing yet: the endpoint stays pending at a
        // bounded rate, and endpoint 0 still gets its turn.
        storage.cold.store(u32::MAX, Relaxed);
        rig.queue_scsi(&[0x28, 0, 0, 0, 0, 7, 0, 0, 100, 0], true, data, 51_200);
        let polls = rig.run(80 * MICROFRAME);
        assert!((80..100).contains(&polls), "{polls} polls");
        assert_eq!(rig.token(32) & 0xff, TD_ACTIVE);
        let report = rig.report();
        assert!(report.contains("op 0x28 lba 7 blocks 100 tag 0x4030201 for 9 ms, 0 of 51200 bytes"), "{report}");
        assert!(report.contains("storage read pending for 9 ms"), "{report}");
        assert_eq!(rig.control(5, [0x80, 8, 0, 0, 0, 0, 1, 0], 1).0 & 0x7fff_00ff, 0);
        rig.w(USBSTS, STS_EVENTS);
        storage.cold.store(3, Relaxed);
        assert_eq!(rig.finish_scsi(), (0, 0));
        assert!(rig.bytes(data, 51_200) == pattern[7 * 512..][..51_200]);
        let report = rig.report();
        assert!(report.contains("disk: no command, last status 0") && report.contains("irq down"), "{report}");

        // WRITE(10) of 70 blocks at 1000.
        rig.queue_scsi(&[0x2a, 0, 0, 0, 3, 0xe8, 0, 0, 70, 0], false, data, 35_840);
        assert_eq!(rig.finish_scsi(), (0, 0));
        let bytes = storage.bytes.lock().unwrap();
        assert!(bytes[512_000..][..35_840] == pattern[7 * 512..][..35_840]);
        assert!(bytes[..512_000] == pattern[..512_000] && bytes[547_840..] == pattern[547_840..]);
    }

    #[test]
    fn device_is_enumerated() {
        let mut rig = Rig::unplugged();
        rig.w(USBINTR, STS_PORT);
        rig.plug();
        rig.w(CONFIGFLAG, 1);
        assert_eq!(rig.r(PORTSC + 8) & PORT_CONNECT, 0, "unpowered port");
        rig.w(PORTSC + 8, PORT_POWER);
        assert_eq!(rig.r(PORTSC + 8), PORT_POWER | 1 << 11 | PORT_CONNECT_CHANGE | PORT_CONNECT);
        assert!(rig.line());

        let mut rig = Rig::new();
        assert_eq!(rig.state.lock().unwrap().resets, 1);
        // 64 bytes are requested and 18 arrive.
        let (data, status) = rig.control(0, [0x80, 6, 0, 1, 0, 0, 64, 0], 64);
        assert_eq!(data >> 16 & 0x7fff, 64 - 18);
        assert_eq!((data | status) & 0xff, 0);
        assert_eq!(rig.bytes(DATA + 0x100, 2), [18, 1]);
        assert!(rig.line());

        assert_eq!(rig.control(0, [0, 5, 9, 0, 0, 0, 0, 0], 0).1 & 0xff, 0);
        assert_eq!(rig.control(0, [0x80, 6, 0, 1, 0, 0, 18, 0], 18).0 & 0xff, TD_ACTIVE, "nobody at address 0");
        assert_eq!(rig.token(0) & 0xff, TD_HALTED | TD_XACT);
        assert_eq!(rig.control(9, [0x80, 6, 0, 1, 0, 0, 18, 0], 18).0 & 0xff, 0);
        // An unsupported request stalls its data stage.
        assert_eq!(rig.control(9, [0x80, 0x55, 0, 0, 0, 0, 4, 0], 4).0 & 0xff, TD_HALTED);
        assert_eq!(rig.control(9, [0, 9, 1, 0, 0, 0, 0, 0], 0).1 & 0xff, 0);
    }

    #[test]
    fn bulk_data_crosses_pages_in_both_directions() {
        let mut rig = Rig::new();
        let pattern: Vec<u8> = (0..36_000u32).map(|i| (i * 7 + i / 251) as u8).collect();
        // Unaligned start, 18000 bytes per descriptor: every page boundary is crossed mid-packet.
        assert!(rig.ram.write(DATA + 0x123, &pattern));
        rig.fill(0, PID_OUT, 18_000, DATA + 0x123, 0);
        rig.fill(1, PID_OUT, 18_000, DATA + 0x123 + 18_000, IOC);
        rig.end(2);
        rig.start(BULK_OUT, 0);
        rig.run(POLL_MIN);
        assert_eq!((rig.token(0) & 0x7fff_00ff, rig.token(1) & 0x7fff_00ff), (0, 0));
        assert!(rig.state.lock().unwrap().received == pattern);
        assert!(rig.line());
        assert_eq!(rig.r(USBSTS) & STS_EVENTS, STS_INT);
        // 36 packets each: the toggle ends where it began.
        assert_eq!(rig.get(BULK_OUT + 0x18) & TD_TOGGLE, 0);
        rig.w(USBSTS, STS_INT);
        assert!(!rig.line());

        let to = DATA + 0x2_0005;
        rig.state.lock().unwrap().replies.extend([Reply::Data(pattern[..512].into()), Reply::Data(pattern[512..18_512].into())]);
        rig.fill(4, PID_IN, 512, to, 0);
        rig.fill(5, PID_IN, 18_000, to + 512, 0);
        rig.end(6);
        rig.start(BULK_IN, 4);
        rig.run(MICROFRAME);
        assert!(rig.bytes(to, 18_512) == pattern[..18_512]);
        assert_eq!(rig.bytes(to + 18_512, 4), [0; 4]);
        assert_ne!(rig.get(BULK_IN + 0x18) & TD_TOGGLE, 0, "1 + 36 packets");
        assert!(!rig.line(), "no descriptor asked for an interrupt");
    }

    #[test]
    fn short_packet_continues_at_the_alternate_descriptor() {
        let mut rig = Rig::new();
        rig.state.lock().unwrap().replies.extend([Reply::Data(vec![1; 1024]), Reply::Data(vec![2; 13])]);
        rig.fill(0, PID_IN, 4096, DATA, 0);
        rig.put(rig.td(0) + 4, &[rig.td(3)]);
        rig.fill(1, PID_IN, 4096, DATA + 0x1000, 0);
        rig.fill(3, PID_IN, 13, DATA + 0x2000, 0);
        rig.end(4);
        rig.start(BULK_IN, 0);
        rig.run(MICROFRAME);
        assert_eq!(rig.token(0) >> 16 & 0x7fff, 3072);
        assert_ne!(rig.token(1) & TD_ACTIVE, 0, "skipped");
        assert_eq!(rig.token(3) & 0x7fff_00ff, 0);
        assert_eq!(rig.bytes(DATA + 0x2000, 13), [2; 13]);
        assert!(rig.line(), "a short packet interrupts without IOC");
        // Two full packets, the empty one that ends the transfer, and the last: an even number.
        assert_eq!(rig.get(BULK_IN + 0x18) & TD_TOGGLE, 0);
    }

    #[test]
    fn stall_halts_one_queue_until_software_clears_it() {
        let mut rig = Rig::new();
        rig.state.lock().unwrap().replies.extend([Reply::Stall, Reply::Data(vec![5; 8])]);
        rig.fill(0, PID_IN, 512, DATA, 0);
        rig.fill(1, PID_IN, 8, DATA, 0);
        rig.end(2);
        rig.start(BULK_IN, 0);
        rig.fill(4, PID_OUT, 100, DATA, 0);
        rig.end(5);
        rig.start(BULK_OUT, 4);
        rig.run(10 * MICROFRAME);
        assert_eq!(rig.token(0) & 0xff, TD_HALTED);
        assert_eq!(rig.get(BULK_IN + 0x18) & 0xff, TD_HALTED);
        assert_ne!(rig.token(1) & TD_ACTIVE, 0);
        assert_eq!(rig.token(4) & 0xff, 0, "the other queue goes on");
        assert_eq!(rig.r(USBSTS) & STS_EVENTS, STS_ERROR);
        assert!(rig.line());
        rig.put(BULK_IN + 0x0c, &[0, rig.td(1), 1, 0]);
        rig.run(MICROFRAME);
        assert_eq!(rig.token(1) & 0xff, 0);
        assert_eq!(rig.bytes(DATA, 8), [5; 8]);
    }

    #[test]
    fn nak_leaves_the_transfer_pending_and_backs_off() {
        let mut rig = Rig::new();
        rig.fill(0, PID_IN, 512, DATA, IOC);
        rig.end(1);
        rig.put(BULK_IN + 4, &[4 << 28 | 512 << 16 | 2 << 12 | 1 << 8]);
        rig.start(BULK_IN, 0);
        let calls = rig.run(100 * MICROFRAME);
        assert!((100..110).contains(&calls), "{calls} polls");
        assert_eq!(rig.state.lock().unwrap().in_calls, calls);
        assert_eq!(rig.get(BULK_IN + 0x18) & 0xff, TD_ACTIVE);
        assert_eq!(rig.get(BULK_IN + 0x14) >> 1 & 15, 3, "nak counter");
        assert_ne!(rig.token(0) & TD_ACTIVE, 0);
        assert!(!rig.line());
        rig.state.lock().unwrap().replies.push_back(Reply::Data(vec![9; 512]));
        rig.run(MICROFRAME);
        assert_eq!(rig.token(0) & 0x7fff_00ff, 0);
        assert!(rig.line());
    }

    #[test]
    fn schedule_loops_are_bounded() {
        let mut rig = Rig::new();
        // The ring never comes back to its first element.
        rig.put(BULK_OUT, &[BULK_IN | 2]);
        // Descriptors that all point to themselves.
        rig.fill(0, PID_OUT, 0, DATA, IOC);
        rig.put(rig.td(0), &[rig.td(0), rig.td(0)]);
        rig.start(BULK_OUT, 0);
        rig.start(BULK_IN, 0);
        rig.run(20 * MICROFRAME);
        assert_eq!(rig.token(0) & TD_ACTIVE, 0);
        // A periodic list whose elements form a cycle, in every frame.
        for i in 0..1024 { rig.put(FRAMES + i * 4, &[DRAM_BASE + 0x3000]) }
        rig.put(DRAM_BASE + 0x3000, &[DRAM_BASE + 0x3000]);
        rig.w(PERIODICLISTBASE, FRAMES);
        rig.w(USBCMD, CMD_RUN | CMD_ASYNC | CMD_PERIODIC);
        rig.run(80 * MICROFRAME);
        assert_eq!(rig.r(USBSTS) & STS_HOST_ERROR, 0);
        // A long pause does not have to be made up for frame by frame.
        rig.now += 1 << 40;
        rig.run(MICROFRAME);
    }

    #[test]
    fn addresses_outside_dram_stop_the_controller() {
        for bad in [0, 0xffff_ffe0, DRAM_BASE + RAM_SIZE, DRAM_BASE - 0x20] {
            for case in 0..4 {
                let mut rig = Rig::new();
                rig.fill(0, PID_OUT, 5000, DATA + 0xff0, 0);
                rig.end(1);
                rig.start(BULK_OUT, 0);
                match case {
                    0 => rig.put(HEAD, &[bad | 2]),
                    1 => rig.put(BULK_OUT + 0x10, &[bad]),
                    2 => rig.put(rig.td(0) + 0x10, &[bad]),
                    _ => {
                        rig.w(PERIODICLISTBASE, bad);
                        rig.w(USBCMD, CMD_RUN | CMD_PERIODIC);
                    }
                }
                rig.run(10 * MICROFRAME);
                assert_eq!(rig.r(USBSTS) & (STS_HOST_ERROR | 1 << 12), STS_HOST_ERROR | 1 << 12, "{bad:#x} {case}");
                assert!(rig.line());
                assert_eq!(rig.hc.deadline(), None);
                assert!(rig.state.lock().unwrap().received.is_empty());
            }
        }
    }

    #[test]
    fn oversized_transfer_is_refused() {
        let mut rig = Rig::new();
        rig.fill(0, PID_OUT, 20_480, DATA + 1, 0);
        rig.end(1);
        rig.start(BULK_OUT, 0);
        rig.run(MICROFRAME);
        assert_eq!(rig.token(0) & 0xff, TD_HALTED | TD_BUFFER);
        assert!(rig.state.lock().unwrap().received.is_empty());
    }

    #[test]
    fn random_memory_and_registers_do_not_panic() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 16) as u32
        };
        for _ in 0..200 {
            let mut rig = Rig::new();
            for _ in 0..2 { rig.state.lock().unwrap().replies.push_back(Reply::Data(vec![])) }
            for i in 0..0x2000 {
                // Mostly plausible links, so that the walk gets somewhere.
                let v = match random() % 4 { 0 => random(), n => DRAM_BASE + random() % 0x8000 & !0x1c | n << 1 };
                rig.put(DRAM_BASE + i * 4, &[v]);
            }
            rig.w(PERIODICLISTBASE, FRAMES);
            rig.w(USBCMD, CMD_RUN | CMD_ASYNC | CMD_PERIODIC);
            for _ in 0..40 {
                rig.run(MICROFRAME);
                let reg = random() % 0x80;
                let v = random();
                if reg & !3 == USBCMD { rig.w(USBCMD, v | CMD_RUN) } else { rig.w(reg, v) }
                rig.r(random() % 0x1_0000);
                rig.report();
            }
        }
    }

    #[test]
    fn doorbell_drops_unlinked_queue_heads() {
        let mut rig = Rig::new();
        rig.run(MICROFRAME);
        rig.put(CONTROL, &[HEAD | 2]);
        rig.w(USBCMD, CMD_RUN | CMD_ASYNC | CMD_DOORBELL);
        assert_eq!(rig.r(USBCMD) & CMD_DOORBELL, 0);
        assert_ne!(rig.r(USBSTS) & STS_ADVANCE, 0);
        // The freed queue heads now hold something else.
        for i in 0..32 { rig.put(BULK_IN + i * 4, &[0xffff_ffff]) }
        rig.run(20 * MICROFRAME);
        assert_eq!(rig.r(USBSTS) & STS_HOST_ERROR, 0);
    }

    #[test]
    fn software_halt_survives_a_completion_in_flight() {
        let ram = Ram::new(0x1000);
        assert!(ram.write_u32(DRAM_BASE + 0x18, TD_HALTED));
        assert!(store_token(&ram, DRAM_BASE, TD_ACTIVE, 0).is_ok());
        assert_eq!(ram.read_u32(DRAM_BASE + 0x18), Some(TD_HALTED));
    }

    #[test]
    fn interrupt_endpoint_is_polled_in_its_microframes() {
        let mut rig = Rig::new();
        let qh = DRAM_BASE + 0x3000;
        rig.put(qh, &[1, 8 << 16 | 2 << 12 | 1 << 8, 1 << 30 | 0x02, 0, rig.td(0), 1, 0]);
        // Every fourth frame.
        for i in 0..1024 { rig.put(FRAMES + i * 4, &[if i % 4 == 0 { qh | 2 } else { 1 }]) }
        rig.fill(0, PID_IN, 16, DATA, IOC);
        rig.end(1);
        rig.w(PERIODICLISTBASE, FRAMES);
        rig.w(USBCMD, CMD_RUN | CMD_PERIODIC);
        rig.run(32 * 8 * MICROFRAME);
        assert!((7..=9).contains(&rig.state.lock().unwrap().in_calls));
        // One 8-byte packet per visit, so the transfer needs two.
        rig.state.lock().unwrap().replies.extend([Reply::Data(vec![1; 8]), Reply::Data(vec![2; 8])]);
        rig.run(4 * 8 * MICROFRAME);
        assert_eq!(rig.token(0) & TD_ACTIVE, TD_ACTIVE);
        rig.run(4 * 8 * MICROFRAME);
        assert_eq!(rig.token(0) & 0x7fff_00ff, 0);
        assert_eq!(rig.bytes(DATA + 6, 4), [1, 1, 2, 2]);
        assert!(rig.line());
    }

    #[test]
    fn isochronous_and_split_descriptors_complete() {
        let mut rig = Rig::new();
        let (itd, sitd) = (DRAM_BASE + 0x3000, DRAM_BASE + 0x3080);
        rig.state.lock().unwrap().replies.push_back(Reply::Data(vec![3; 100]));
        rig.put(itd, &[sitd | 4, 1 << 31 | 200 << 16 | IOC | 0xff0, 1 << 31 | 8 << 16 | 7 << 12 | 0xfff]);
        rig.put(itd + 0x24, &[DATA | 1 << 8, DATA + 0x1000 | 1 << 11 | 200, 1]);
        rig.put(sitd, &[1, 0, 0, TD_ACTIVE]);
        for i in 0..1024 { rig.put(FRAMES + i * 4, &[itd]) }
        rig.w(PERIODICLISTBASE, FRAMES);
        rig.w(USBCMD, CMD_RUN | CMD_PERIODIC);
        rig.run(8 * MICROFRAME);
        assert_eq!(rig.get(itd + 4), 100 << 16 | IOC | 0xff0);
        assert_eq!(rig.bytes(DATA + 0xff0, 100), [3; 100]);
        assert_eq!(rig.get(itd + 8) >> 28, 4);
        assert_eq!(rig.get(sitd + 0x0c), TD_XACT);
        assert_eq!(rig.r(USBSTS) & (STS_INT | STS_ERROR), STS_INT | STS_ERROR);
    }

    #[test]
    fn frame_index_runs_at_eight_kilohertz_and_rolls_over() {
        let mut rig = Rig::unplugged();
        rig.w(FRINDEX, 0x1ffe);
        rig.w(USBINTR, STS_ROLLOVER);
        rig.w(USBCMD, CMD_RUN);
        rig.run(MICROFRAME);
        assert_eq!(rig.r(FRINDEX), 0x1fff);
        assert!(!rig.line());
        assert_eq!(rig.run(MICROFRAME), 1);
        assert_eq!(rig.r(FRINDEX), 0x2000);
        assert!(rig.line());
        rig.w(USBCMD, 0);
        rig.now += 1_000_000;
        assert_eq!(rig.r(FRINDEX), 0x2000);
        assert_ne!(rig.r(USBSTS) & 1 << 12, 0);
        rig.w(USBCMD, CMD_RESET);
        assert_eq!((rig.r(USBCMD) & CMD_RESET, rig.r(USBINTR)), (0, 0));
    }

    #[test]
    fn port_suspends_resumes_and_reports_unplugging() {
        let mut rig = Rig::new();
        let port = PORTSC + 8;
        let on = PORT_POWER | PORT_ENABLE;
        rig.w(port, on | PORT_SUSPEND);
        assert_ne!(rig.control(0, [0x80, 6, 0, 1, 0, 0, 18, 0], 18).0 & 0xff, 0, "suspended");
        rig.w(port, on | PORT_SUSPEND | PORT_RESUME);
        assert_eq!(rig.r(port) & 0xc00, 1 << 10);
        rig.w(port, on | PORT_SUSPEND);
        assert_eq!(rig.r(port) & (PORT_ENABLE | PORT_SUSPEND | PORT_RESUME), PORT_ENABLE);
        assert_eq!(rig.control(0, [0x80, 6, 0, 1, 0, 0, 18, 0], 18).0 & 0xff, 0);
        rig.w(USBINTR, STS_PORT);
        rig.w(USBSTS, STS_EVENTS);
        assert!(rig.hc.detach(3).is_some());
        assert!(rig.hc.detach(3).is_none());
        rig.run(1);
        assert!(rig.line());
        assert_eq!(rig.r(port), PORT_POWER | PORT_CONNECT_CHANGE);
        // Off and on again, as the driver does it.
        rig.plug();
        rig.w(port, PORT_POWER | PORT_RESET);
        rig.w(port, PORT_RESET);
        rig.w(port, PORT_POWER);
        assert_eq!(rig.r(port) & (PORT_CONNECT | PORT_ENABLE | PORT_RESET), PORT_CONNECT);
    }
}
