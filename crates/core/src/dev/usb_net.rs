//! A USB Ethernet adapter with an ASIX AX88772A, for which iOS has a driver
//! (com.apple.driver.usb.ethernet.asix; addresses below are in the 14G61 kernelcache).
//!
//! What the driver depends on:
//! - Request 0x09 has to name the chip: bits 4 to 6 are 1 for this one (0x80f976fe).
//! - The PHY has to show 0x003b in register 2 and auto-negotiation in register 0 (0x80f970e6).
//! - The interrupt endpoint reports the link: 0xa1, 0, and bit 0 of byte 2 (0x80f97f90). It is then
//!   confirmed with PHY registers 1 and 6.
//! - Frames in both directions have a header of their length and its complement, 16 bits each, and
//!   start at even offsets. A transfer that would end on a packet boundary gets an empty frame added
//!   (0x80f97304).
//!
//! The endpoint conventions of `UsbDevice` are those of `usb_disk`; bulk OUT data has to come as whole
//! transfers, which one transfer descriptor always holds (the driver ends them after 0x1a04 bytes).
use super::{UsbDevice, UsbResult};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering::Release};
use std::sync::{Mutex, PoisonError};

const INTERRUPT_IN: u8 = 1;
const BULK_IN: u8 = 2;
const BULK_OUT: u8 = 3;
const DIR_IN: u8 = 0x80;
const PACKET: u16 = 512;

const HEADER: usize = 4;
/// An Ethernet frame without its checksum: 14 bytes, a VLAN tag and 1500 bytes.
pub const MAX_FRAME: usize = 1518;
const MIN_FRAME: usize = 14;
/// Frames waiting in one direction; more are dropped, as on a real cable.
const QUEUE: usize = 1024;

/// Address of the emulated adapter: locally administered, next to those in `boot::Config`.
pub const MAC: [u8; 6] = [0x02, 0x4e, 0x42, 0, 0, 4];

/// The network cable. The other end belongs to the host, on any thread.
pub struct Cable {
    to_guest: Mutex<VecDeque<Box<[u8]>>>,
    from_guest: Mutex<VecDeque<Box<[u8]>>>,
    /// Counts frames from the guest, for a host thread to sleep on.
    sent: AtomicU32,
    wake: fn(&AtomicU32),
}
impl Cable {
    /// `wake` runs after each change of `sent`.
    pub fn new(wake: fn(&AtomicU32)) -> Self {
        Self { to_guest: Mutex::default(), from_guest: Mutex::default(), sent: AtomicU32::new(0), wake }
    }
    pub fn sent(&self) -> &AtomicU32 { &self.sent }
    /// The next frame from the guest.
    pub fn receive(&self) -> Option<Box<[u8]>> { lock(&self.from_guest).pop_front() }
    /// Sends a frame to the guest. `false`: it was dropped.
    pub fn send(&self, frame: &[u8]) -> bool {
        let mut queue = lock(&self.to_guest);
        let fits = queue.len() < QUEUE && (MIN_FRAME..=MAX_FRAME).contains(&frame.len());
        if fits { queue.push_back(frame.into()) }
        fits
    }
    fn transmit(&self, frame: &[u8]) {
        {
            let mut queue = lock(&self.from_guest);
            if queue.len() == QUEUE { return }
            queue.push_back(frame.into());
        }
        self.sent.fetch_add(1, Release);
        (self.wake)(&self.sent);
    }
}
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> { m.lock().unwrap_or_else(PoisonError::into_inner) }

const DEVICE_DESCRIPTOR: [u8; 18] = [
    18, 1, 0x00, 0x02, 0xff, 0xff, 0, 64,
    0x95, 0x0b, 0x2a, 0x77, // 0b95:772a, which the driver matches
    0x01, 0x00, 1, 2, 0, 1,
];
const DEVICE_QUALIFIER: [u8; 10] = [10, 6, 0x00, 0x02, 0xff, 0xff, 0, 64, 1, 0];
const fn configuration(kind: u8) -> [u8; 39] {
    let [lo, hi] = if kind == 2 { PACKET } else { 64 }.to_le_bytes();
    [
        9, kind, 39, 0, 1, 1, 0, 0xc0, 0, // self powered, draws nothing from the port
        9, 4, 0, 0, 3, 0xff, 0xff, 0, 0,
        7, 5, DIR_IN | INTERRUPT_IN, 3, 8, 0, 11, // every 128 ms
        7, 5, DIR_IN | BULK_IN, 2, lo, hi, 0,
        7, 5, BULK_OUT, 2, lo, hi, 0,
    ]
}

// PHY registers.
const BMCR: usize = 0;
const BMCR_RESET: u16 = 1 << 15;
const BMCR_RESTART: u16 = 1 << 9;
/// 100 Mbit/s, auto-negotiation, full duplex.
const BMCR_DEFAULT: u16 = 0x3100;
const PHY_ADDRESS: u8 = 0x10;
const PHY: [u16; 32] = {
    let mut r = [0; 32];
    r[BMCR] = BMCR_DEFAULT;
    r[1] = 0x786d; // all 10 and 100 Mbit/s modes, negotiation complete, link up
    r[2] = 0x003b;
    r[3] = 0x1861;
    r[4] = 0x05e1; // offered and accepted by the partner: all modes and flow control
    r[5] = 0xc5e1;
    r[6] = 0x0001; // the partner negotiates
    r
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Control {
    Idle,
    /// Data for the guest.
    In,
    /// Data of a vendor request from the guest.
    Out { request: u8, address: u8, index: u16, left: usize },
    Ack,
    Stalled,
}

pub struct UsbNet {
    cable: std::sync::Arc<Cable>,
    configured: bool,
    halted: [bool; 4],
    control: Control,
    reply: [u8; 64],
    reply_len: usize,
    reply_sent: usize,
    mac: [u8; 6],
    multicast: [u8; 8],
    receive: u16,
    medium: u16,
    gaps: [u8; 3],
    phy: [u16; 32],
}
impl UsbNet {
    pub fn new(cable: std::sync::Arc<Cable>) -> Self {
        Self {
            cable, configured: false, halted: [false; 4], control: Control::Idle, reply: [0; 64], reply_len: 0, reply_sent: 0,
            mac: MAC, multicast: [0; 8], receive: 0, medium: 0, gaps: [0x15, 0x0c, 0x12], phy: PHY,
        }
    }
    fn configure(&mut self, on: bool) {
        self.configured = on;
        self.halted = [false; 4];
    }
    fn answer(&mut self, data: &[u8]) -> bool {
        self.reply[..data.len()].copy_from_slice(data);
        self.reply_len = data.len();
        true
    }
    fn string(&mut self, text: &str) -> bool {
        let mut out = vec![0, 3];
        out.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
        out[0] = out.len() as u8;
        self.answer(&out)
    }
    fn halt(&mut self, address: u16) -> Option<&mut bool> {
        match address {
            0x81 | 0x82 | 0x03 if self.configured => Some(&mut self.halted[address as usize & 3]),
            _ => None,
        }
    }

    /// Requests that return data. `false` stalls.
    fn control_in(&mut self, kind: u8, request: u8, value: u16, index: u16) -> bool {
        match (kind, request) {
            (0x80, 0) => self.answer(&[1, 0]),
            (0x81, 0) => self.answer(&[0, 0]),
            (0x82, 0) if index & 0x7f == 0 => self.answer(&[0, 0]),
            (0x82, 0) => match self.halt(index).copied() { Some(on) => self.answer(&[on as u8, 0]), None => false },
            (0x80, 6) => match value {
                0x100 => self.answer(&DEVICE_DESCRIPTOR),
                0x200 => self.answer(&configuration(2)),
                0x300 => self.answer(&[4, 3, 0x09, 0x04]),
                0x301 => self.string("N42WASM"),
                0x302 => self.string("USB Ethernet"),
                0x600 => self.answer(&DEVICE_QUALIFIER),
                0x700 => self.answer(&configuration(7)),
                _ => false,
            },
            (0x80, 8) => self.answer(&[self.configured as u8]),
            (0x81, 10) => self.answer(&[0]),
            (0xc0, 0x07) => {
                let v = if value as u8 & 0x1f == PHY_ADDRESS { self.phy[index as usize & 31] } else { 0xffff };
                self.answer(&v.to_le_bytes())
            }
            (0xc0, 0x09) => self.answer(&[0x10]),
            // There is no configuration memory.
            (0xc0, 0x0b) => self.answer(&[0xff, 0xff]),
            (0xc0, 0x0f) => self.answer(&self.receive.to_le_bytes()),
            (0xc0, 0x11) => self.answer(&{ self.gaps }),
            (0xc0, 0x13) => self.answer(&{ self.mac }),
            (0xc0, 0x15) => self.answer(&{ self.multicast }),
            // No second PHY; the built-in one.
            (0xc0, 0x19) => self.answer(&[0xe0, PHY_ADDRESS]),
            (0xc0, 0x1a) => self.answer(&self.medium.to_le_bytes()),
            // Wake-up settings, GPIO, PHY selection.
            (0xc0, 0x1c | 0x1e | 0x21) => self.answer(&[0]),
            _ => false,
        }
    }
    /// Requests without data.
    fn control_none(&mut self, kind: u8, request: u8, value: u16, index: u16) -> bool {
        match (kind, request) {
            (0x02, 1 | 3) if value == 0 => match self.halt(index) { Some(h) => { *h = request == 3; true } None => index & 0x7f == 0 },
            (0x00, 1 | 3 | 5) => true,
            (0x00, 9) if value < 2 => { self.configure(value == 1); true }
            (0x01, 11) if value == 0 => { self.configure(true); true }
            (0x40, 0x10) => { self.receive = value; true }
            (0x40, 0x12) => { self.gaps = [value as u8, (value >> 8) as u8, index as u8]; true }
            (0x40, 0x1b) => { self.medium = value; true }
            // Access to the PHY and configuration memory, wake-up, GPIO, reset, PHY selection, LEDs.
            (0x40, _) => true,
            _ => false,
        }
    }
    /// Data of a vendor request.
    fn control_data(&mut self, request: u8, address: u8, index: u16, data: &[u8]) {
        match request {
            0x08 if data.len() >= 2 && address & 0x1f == PHY_ADDRESS => {
                let value = u16::from_le_bytes([data[0], data[1]]);
                match index as usize & 31 {
                    BMCR => self.phy[BMCR] = if value & BMCR_RESET != 0 { BMCR_DEFAULT } else { value & !BMCR_RESTART },
                    4 => self.phy[4] = value,
                    _ => {}
                }
            }
            0x14 if data.len() >= 6 => self.mac.copy_from_slice(&data[..6]),
            0x16 if data.len() >= 8 => self.multicast.copy_from_slice(&data[..8]),
            _ => {}
        }
    }

    fn next_frame(&mut self, out: &mut [u8]) -> UsbResult {
        let mut queue = lock(&self.cable.to_guest);
        let Some(frame) = queue.front() else { return UsbResult::Nak };
        let total = HEADER + frame.len();
        // The driver reads into buffers far larger than a frame, so this one could never be sent.
        if out.len() < total { queue.pop_front(); return UsbResult::Stall }
        let len = frame.len() as u16;
        out[..2].copy_from_slice(&len.to_le_bytes());
        out[2..HEADER].copy_from_slice(&(!len).to_le_bytes());
        out[HEADER..total].copy_from_slice(frame);
        queue.pop_front();
        UsbResult::Ok(total)
    }
    fn take_frames(&mut self, mut transfer: &[u8]) {
        while let Some((&[a, b, c, d], rest)) = transfer.split_first_chunk() {
            let len = u16::from_le_bytes([a, b]);
            // After a damaged header the rest of the transfer has no known frame boundaries.
            if u16::from_le_bytes([c, d]) != !len || len as usize > MAX_FRAME { return }
            let Some((frame, rest)) = rest.split_at_checked(len as usize) else { return };
            if frame.len() >= MIN_FRAME { self.cable.transmit(frame) }
            transfer = rest.get(frame.len() % 2..).unwrap_or(&[]);
        }
    }
}

impl UsbDevice for UsbNet {
    fn reset(&mut self) {
        self.configure(false);
        self.control = Control::Idle;
        self.phy = PHY;
        self.mac = MAC;
    }
    fn setup(&mut self, packet: [u8; 8]) -> UsbResult {
        let [kind, request, v0, v1, i0, i1, l0, l1] = packet;
        let word = |a, b| u16::from_le_bytes([a, b]);
        let (value, index, length) = (word(v0, v1), word(i0, i1), word(l0, l1) as usize);
        (self.reply_len, self.reply_sent) = (0, 0);
        self.control = if kind & DIR_IN != 0 {
            if self.control_in(kind, request, value, index) { self.reply_len = self.reply_len.min(length); Control::In } else { Control::Stalled }
        } else if length != 0 {
            if kind == 0x40 && length <= self.reply.len() { Control::Out { request, index, address: value as u8, left: length } } else { Control::Stalled }
        } else if self.control_none(kind, request, value, index) { Control::Ack } else { Control::Stalled };
        UsbResult::Ok(8)
    }
    fn data_in(&mut self, endpoint: u8, out: &mut [u8]) -> UsbResult {
        match endpoint & 0x0f {
            0 => match self.control {
                Control::In => {
                    let n = out.len().min(self.reply_len - self.reply_sent);
                    out[..n].copy_from_slice(&self.reply[self.reply_sent..][..n]);
                    self.reply_sent += n;
                    UsbResult::Ok(n)
                }
                Control::Ack => { self.control = Control::Idle; UsbResult::Ok(0) }
                _ => UsbResult::Stall,
            },
            e if !self.configured || self.halted.get(e as usize).is_none_or(|h| *h) => UsbResult::Stall,
            INTERRUPT_IN => {
                let report = [0xa1, 0, 0x01, 0, 0, 0, 0, 0];
                let n = out.len().min(report.len());
                out[..n].copy_from_slice(&report[..n]);
                UsbResult::Ok(n)
            }
            BULK_IN => self.next_frame(out),
            _ => UsbResult::Stall,
        }
    }
    fn data_out(&mut self, endpoint: u8, data: &[u8]) -> UsbResult {
        match endpoint & 0x0f {
            0 => match self.control {
                Control::In if data.is_empty() => { self.control = Control::Idle; UsbResult::Ok(0) }
                Control::Out { request, index, address, left } if !data.is_empty() && data.len() <= left => {
                    self.reply[self.reply_len..][..data.len()].copy_from_slice(data);
                    self.reply_len += data.len();
                    self.control = if data.len() < left { Control::Out { request, index, address, left: left - data.len() } } else {
                        let (buffer, len) = (self.reply, self.reply_len);
                        self.control_data(request, address, index, &buffer[..len]);
                        Control::Ack
                    };
                    UsbResult::Ok(data.len())
                }
                _ => UsbResult::Stall,
            },
            BULK_OUT if self.configured && !self.halted[BULK_OUT as usize] => { self.take_frames(data); UsbResult::Ok(data.len()) }
            _ => UsbResult::Stall,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn plugged() -> (UsbNet, Arc<Cable>) {
        let cable = Arc::new(Cable::new(|_| {}));
        let mut net = UsbNet::new(cable.clone());
        net.setup([0, 9, 1, 0, 0, 0, 0, 0]);
        assert_eq!(net.data_in(0, &mut []), UsbResult::Ok(0));
        (net, cable)
    }
    fn read(net: &mut UsbNet, request: u8, value: u16, index: u16, len: usize) -> Vec<u8> {
        let ([v0, v1], [i0, i1]) = (value.to_le_bytes(), index.to_le_bytes());
        net.setup([0xc0, request, v0, v1, i0, i1, len as u8, 0]);
        let mut out = vec![0; len];
        assert_eq!(net.data_in(0, &mut out), UsbResult::Ok(len));
        assert_eq!(net.data_out(0, &[]), UsbResult::Ok(0));
        out
    }
    fn framed(payload: &[u8]) -> Vec<u8> {
        let len = payload.len() as u16;
        let mut out = [len.to_le_bytes(), (!len).to_le_bytes()].concat();
        out.extend(payload);
        if out.len() % 2 != 0 { out.push(0) }
        out
    }

    #[test]
    fn the_driver_finds_its_chip_a_negotiated_link_and_an_address() {
        let (mut net, _) = plugged();
        assert_eq!(read(&mut net, 0x09, 0, 0, 1)[0] >> 4 & 7, 1);
        assert_eq!(read(&mut net, 0x19, 0, 0, 2)[1], PHY_ADDRESS);
        assert_eq!(read(&mut net, 0x07, PHY_ADDRESS.into(), 2, 2), [0x3b, 0]);
        assert_eq!(read(&mut net, 0x13, 0, 0, 6), MAC);
        // Restarting the negotiation keeps it enabled, and the restart bit clears itself.
        net.setup([0x40, 0x08, PHY_ADDRESS, 0, 0, 0, 2, 0]);
        assert_eq!(net.data_out(0, &0x1200u16.to_le_bytes()), UsbResult::Ok(2));
        assert_eq!(net.data_in(0, &mut []), UsbResult::Ok(0));
        assert_eq!(read(&mut net, 0x07, PHY_ADDRESS.into(), 0, 2), 0x1000u16.to_le_bytes());
        let mut report = [0; 8];
        assert_eq!(net.data_in(INTERRUPT_IN, &mut report), UsbResult::Ok(8));
        assert_eq!((report[0], report[2] & 1), (0xa1, 1));
    }

    #[test]
    fn one_transfer_can_hold_several_frames() {
        let (mut net, cable) = plugged();
        // An odd length is padded between frames, but not at the end; the last header is empty.
        let (first, second) = (vec![0x11; 61], vec![0x22; 601]);
        let mut transfer = [framed(&first), framed(&second), vec![0, 0, 0xff, 0xff], framed(&first)].concat();
        transfer.pop();
        assert_eq!(net.data_out(BULK_OUT, &transfer), UsbResult::Ok(transfer.len()));
        for want in [&first, &second, &first] { assert_eq!(cable.receive().as_deref(), Some(&want[..])) }
        assert_eq!(cable.receive(), None);
        assert_eq!(cable.sent().load(std::sync::atomic::Ordering::Relaxed), 3);
        // A frame that is cut off is dropped.
        net.data_out(BULK_OUT, &framed(&second)[..100]);
        assert_eq!(cable.receive(), None);
    }

    #[test]
    fn damaged_headers_do_not_reach_the_host() {
        let (mut net, cable) = plugged();
        net.data_out(BULK_OUT, &[60, 0, 60, 0, 1, 2, 3]);
        assert_eq!(cable.receive(), None);
        net.data_out(BULK_OUT, &framed(&[7; 60]));
        assert_eq!(cable.receive().as_deref(), Some(&[7; 60][..]));
    }

    #[test]
    fn frames_for_the_guest_arrive_one_per_transfer() {
        let (mut net, cable) = plugged();
        let mut out = [0; 2048];
        assert_eq!(net.data_in(BULK_IN, &mut out), UsbResult::Nak);
        assert!(cable.send(&[5; 60]) && cable.send(&[6; MAX_FRAME]));
        assert!(!cable.send(&[0; MAX_FRAME + 1]) && !cable.send(&[0; MIN_FRAME - 1]));
        assert_eq!(net.data_in(BULK_IN, &mut out), UsbResult::Ok(64));
        assert_eq!(out[..64], framed(&[5; 60])[..]);
        assert_eq!(net.data_in(BULK_IN, &mut out), UsbResult::Ok(HEADER + MAX_FRAME));
        assert_eq!(net.data_in(BULK_IN, &mut out), UsbResult::Nak);
    }
}
