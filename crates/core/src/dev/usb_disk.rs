//! A fixed USB 2.0 disk: mass-storage class, bulk-only transport, SCSI transparent command set.
//!
//! How a host controller drives it through `UsbDevice`:
//! - Endpoint numbers carry no direction. Bulk IN is endpoint 1, bulk OUT is endpoint 2.
//! - One data call may cover a packet or a whole transfer descriptor; larger calls are faster.
//!   Command (31 bytes) and status (13 bytes) wrappers must arrive in one call.
//! - `Ok(n)` with `n < out.len()` means the device ended the transfer there. Slow storage never
//!   shortens a transfer: the whole call answers `Nak` and must be repeated with the same range.
//! - OUT data is taken whole or not at all.
//! - `setup` always answers `Ok(8)`; an unsupported request stalls in the following stage, as on
//!   the wire. Status stages are `data_in(0, [])` and `data_out(0, [])`.
use super::{UsbDevice, UsbResult};
use crate::storage::{IoError, WriteAt};
use std::sync::Arc;

pub const BLOCK_SIZE: u32 = 512;

const BULK_IN: u8 = 1;
const BULK_OUT: u8 = 2;
const CBW_LEN: usize = 31;
const CSW_LEN: usize = 13;
const CBW_SIGNATURE: u32 = 0x4342_5355;
const CSW_SIGNATURE: u32 = 0x5342_5355;
const DIR_IN: u8 = 0x80;

/// Transfers smaller than `DIRECT` are gathered in a buffer of `STAGE` bytes; larger ones go
/// straight between the caller's buffer and storage.
const STAGE: usize = 64 << 10;
const DIRECT: usize = 4 << 10;

/// Read-ahead unit and the farthest distance ahead of the host.
const AHEAD: u64 = 128 << 10;
const MAX_AHEAD: u64 = 1 << 20;
/// Read commands for which read-ahead stays on after storage last answered `Pending`.
const SLOW_COMMANDS: u32 = 64;
const STREAMS: usize = 4;

const VENDOR: &[u8; 8] = b"N42WASM ";
const PRODUCT: &[u8; 16] = b"Root Disk       ";
const REVISION: &[u8; 4] = b"1.00";
/// Bulk-only transport requires at least twelve characters from 0-9 and A-F.
const SERIAL: &str = "4E3432444953";

const DEVICE_DESCRIPTOR: [u8; 18] = [
    18, 1, 0x00, 0x02, 0, 0, 0, 64, // USB 2.0, class given by the interface, 64-byte endpoint 0
    0x09, 0x12, 0x01, 0x00, // 1209:0001, the pid.codes test identity
    0x00, 0x01, 1, 2, 3, 1,
];
const DEVICE_QUALIFIER: [u8; 10] = [10, 6, 0x00, 0x02, 0, 0, 0, 64, 1, 0];

const fn configuration(kind: u8, max_packet: u16) -> [u8; 32] {
    let [lo, hi] = max_packet.to_le_bytes();
    [
        9, kind, 32, 0, 1, 1, 0, 0xc0, 0, // self powered, draws nothing from the port
        9, 4, 0, 0, 2, 0x08, 0x06, 0x50, 0, // mass storage, SCSI transparent, bulk-only
        7, 5, DIR_IN | BULK_IN, 2, lo, hi, 0,
        7, 5, BULK_OUT, 2, lo, hi, 0,
    ]
}

/// Sense key, additional sense code and qualifier.
type Sense = [u8; 3];
const NO_SENSE: Sense = [0, 0, 0];
const STOPPED: Sense = [2, 0x04, 0x02];
const NO_MEDIUM: Sense = [2, 0x3a, 0x00];
const WRITE_ERROR: Sense = [3, 0x0c, 0x00];
const READ_ERROR: Sense = [3, 0x11, 0x00];
const BAD_OPCODE: Sense = [5, 0x20, 0x00];
const BAD_LBA: Sense = [5, 0x21, 0x00];
const BAD_FIELD: Sense = [5, 0x24, 0x00];
const BAD_LUN: Sense = [5, 0x25, 0x00];
const NO_SAVED_PAGES: Sense = [5, 0x39, 0x00];

const GOOD: u8 = 0;
const FAILED: u8 = 1;
const PHASE_ERROR: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Command,
    DataIn,
    DataOut,
    Status,
    /// An invalid command wrapper arrived; only reset recovery leaves this state.
    Broken,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Control { Idle, In, Ack, Stalled }

/// What a command wants to transfer.
enum Intent {
    Nothing,
    /// Write storage buffers back before reporting status.
    Flush,
    /// The first bytes of `stage`.
    Reply(usize),
    Read { start: u64, len: u64 },
    Write { start: u64, len: u64, flush: bool },
}

/// One sequential reader, recognised by the byte at which its next command should start.
#[derive(Clone, Copy)]
struct Stream { next: u64, hinted: u64, window: u64, used: u64 }

pub struct UsbDisk {
    disk: Arc<dyn WriteAt>,
    blocks: u64,

    control: Control,
    control_buf: [u8; 64],
    control_len: usize,
    control_sent: usize,
    configured: bool,
    halt_in: bool,
    halt_out: bool,

    phase: Phase,
    tag: u32,
    status: u8,
    flush: bool,
    /// Bytes the host announced.
    host_len: u32,
    /// Bytes this command will really transfer; never more than `host_len`.
    limit: u32,
    /// OUT bytes accepted from the host, including discarded ones.
    accepted: u32,
    /// Bytes sent to the host or committed to storage; the residue is `host_len - done`.
    done: u32,
    /// Disk offset of the first byte of the transfer.
    start: u64,

    /// IN: a copy of transfer bytes `stage_at..stage_at + stage_len`. OUT: bytes from `done` on.
    stage: Box<[u8]>,
    stage_at: u32,
    stage_len: usize,

    sense: Sense,
    stopped: bool,

    streams: [Stream; STREAMS],
    current: usize,
    clock: u64,
    slow: u32,
    scratch: Box<[u8]>,
}

fn be16(b: &[u8; 16], at: usize) -> u16 { u16::from_be_bytes([b[at], b[at + 1]]) }
fn be32(b: &[u8; 16], at: usize) -> u32 { u32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) }
fn be64(b: &[u8; 16], at: usize) -> u64 { (be32(b, at) as u64) << 32 | be32(b, at + 4) as u64 }

impl UsbDisk {
    /// A trailing partial block of `disk` is not visible to the host.
    pub fn new(disk: Arc<dyn WriteAt>) -> Self {
        let blocks = disk.len() / BLOCK_SIZE as u64;
        Self {
            disk,
            blocks,
            control: Control::Idle,
            control_buf: [0; 64],
            control_len: 0,
            control_sent: 0,
            configured: false,
            halt_in: false,
            halt_out: false,
            phase: Phase::Command,
            tag: 0,
            status: GOOD,
            flush: false,
            host_len: 0,
            limit: 0,
            accepted: 0,
            done: 0,
            start: 0,
            stage: vec![0; STAGE].into(),
            stage_at: 0,
            stage_len: 0,
            sense: NO_SENSE,
            stopped: false,
            streams: [Stream { next: u64::MAX, hinted: 0, window: 0, used: 0 }; STREAMS],
            current: 0,
            clock: 0,
            slow: 0,
            scratch: vec![0; AHEAD as usize].into(),
        }
    }

    /// Forgets the command in progress. Endpoint halts are separate: a bulk-only reset keeps them.
    fn abort(&mut self) {
        self.phase = Phase::Command;
        self.status = GOOD;
        self.flush = false;
        (self.host_len, self.limit, self.accepted, self.done) = (0, 0, 0, 0);
        self.stage_len = 0;
    }

    fn configure(&mut self, on: bool) {
        self.abort();
        self.configured = on;
        self.halt_in = false;
        self.halt_out = false;
    }

    // Endpoint 0.

    fn control_reply(&mut self, data: &[u8]) -> bool {
        self.control_buf[..data.len()].copy_from_slice(data);
        self.control_len = data.len();
        true
    }

    fn string(&mut self, text: &str) -> bool {
        let mut len = 2;
        for (unit, slot) in text.encode_utf16().zip(self.control_buf[2..].as_chunks_mut::<2>().0) {
            *slot = unit.to_le_bytes();
            len += 2;
        }
        self.control_buf[0] = len as u8;
        self.control_buf[1] = 3;
        self.control_len = len;
        true
    }

    fn descriptor(&mut self, kind: u8, index: u8) -> bool {
        match (kind, index) {
            (1, 0) => self.control_reply(&DEVICE_DESCRIPTOR),
            (2, 0) => self.control_reply(&configuration(2, 512)),
            (3, 0) => self.control_reply(&[4, 3, 0x09, 0x04]),
            (3, 1) => self.string("N42WASM"),
            (3, 2) => self.string("Root Disk"),
            (3, 3) => self.string(SERIAL),
            (6, 0) => self.control_reply(&DEVICE_QUALIFIER),
            (7, 0) => self.control_reply(&configuration(7, 64)),
            _ => false,
        }
    }

    fn endpoint_halt(&mut self, address: u16, change: Option<bool>) -> Option<bool> {
        let halt = match address {
            0x00 | 0x80 => return Some(false),
            0x81 if self.configured => &mut self.halt_in,
            0x02 if self.configured => &mut self.halt_out,
            _ => return None,
        };
        // After an invalid command wrapper only a bulk-only reset makes a halt clearable again.
        if let Some(on) = change && (on || self.phase != Phase::Broken) { *halt = on }
        Some(*halt)
    }

    /// Runs a control request. `false` stalls it.
    fn control(&mut self, [kind, request, v0, v1, i0, i1, l0, l1]: [u8; 8]) -> bool {
        let value = u16::from_le_bytes([v0, v1]);
        let index = u16::from_le_bytes([i0, i1]);
        let length = u16::from_le_bytes([l0, l1]);
        if kind & DIR_IN == 0 && length != 0 { return false }
        match (kind, request) {
            // GET_STATUS
            (0x80, 0) if value == 0 && index == 0 => self.control_reply(&[1, 0]),
            (0x81, 0) if value == 0 && index == 0 && self.configured => self.control_reply(&[0, 0]),
            (0x82, 0) if value == 0 => match self.endpoint_halt(index, None) {
                Some(halt) => self.control_reply(&[halt as u8, 0]),
                None => false,
            },
            // CLEAR_FEATURE and SET_FEATURE of ENDPOINT_HALT
            (0x02, 1 | 3) if value == 0 => self.endpoint_halt(index, Some(request == 3)).is_some(),
            // SET_ADDRESS; the host controller does the routing.
            (0x00, 5) => value < 128 && index == 0,
            // GET_DESCRIPTOR
            (0x80, 6) => self.descriptor(v1, v0),
            // GET_CONFIGURATION and SET_CONFIGURATION
            (0x80, 8) if value == 0 && index == 0 => self.control_reply(&[self.configured as u8]),
            (0x00, 9) if value < 2 && index == 0 => { self.configure(value == 1); true }
            // GET_INTERFACE and SET_INTERFACE
            (0x81, 10) if value == 0 && index == 0 && self.configured => self.control_reply(&[0]),
            (0x01, 11) if value == 0 && index == 0 && self.configured => { self.configure(true); true }
            // Bulk-Only Mass Storage Reset
            (0x21, 0xff) if value == 0 && index == 0 && self.configured => { self.abort(); true }
            // Get Max LUN
            (0xa1, 0xfe) if value == 0 && index == 0 && self.configured => self.control_reply(&[0]),
            _ => false,
        }
    }

    // SCSI commands.

    fn ready(&self) -> Result<(), Sense> {
        if self.blocks == 0 { return Err(NO_MEDIUM) }
        if self.stopped { return Err(STOPPED) }
        Ok(())
    }

    /// Offers `len` bytes of `stage`, cut to the allocation length of the command.
    fn reply(&self, len: usize, allocation: usize) -> Result<Intent, Sense> { Ok(Intent::Reply(len.min(allocation))) }

    fn execute(&mut self, cdb: &[u8; 16], lun: u8) -> Result<Intent, Sense> {
        let sense = std::mem::replace(&mut self.sense, NO_SENSE);
        if lun != 0 && !matches!(cdb[0], 0x03 | 0x12 | 0xa0) { return Err(BAD_LUN) }
        match cdb[0] {
            // TEST UNIT READY
            0x00 => self.ready().map(|()| Intent::Nothing),
            0x03 => self.request_sense(cdb, if lun == 0 { sense } else { BAD_LUN }),
            0x12 => self.inquiry(cdb, lun),
            0x1a | 0x5a => self.mode_sense(cdb),
            // START STOP UNIT
            0x1b => {
                match (cdb[4] >> 4, cdb[4] & 3) {
                    (0, 0) => self.stopped = true,
                    (0, 1) => self.stopped = false,
                    // Load and eject need removable media.
                    (0, _) => return Err(BAD_FIELD),
                    // Active, idle and standby all keep the unit usable.
                    (1..=3, _) => {}
                    _ => return Err(BAD_FIELD),
                }
                Ok(Intent::Flush)
            }
            // PREVENT ALLOW MEDIUM REMOVAL: nothing can be removed, so both settings hold.
            0x1e => if cdb[4] & 2 == 0 { Ok(Intent::Nothing) } else { Err(BAD_FIELD) },
            // READ CAPACITY(10)
            0x25 => {
                self.ready()?;
                if cdb[8] & 1 == 0 && be32(cdb, 2) != 0 { return Err(BAD_FIELD) }
                let last = u32::try_from(self.blocks - 1).unwrap_or(u32::MAX);
                self.stage[..4].copy_from_slice(&last.to_be_bytes());
                self.stage[4..8].copy_from_slice(&BLOCK_SIZE.to_be_bytes());
                self.reply(8, 8)
            }
            // READ CAPACITY(16)
            0x9e if cdb[1] & 0x1f == 0x10 => {
                self.ready()?;
                if cdb[14] & 1 == 0 && be64(cdb, 2) != 0 { return Err(BAD_FIELD) }
                self.stage[..32].fill(0);
                self.stage[..8].copy_from_slice(&(self.blocks - 1).to_be_bytes());
                self.stage[8..12].copy_from_slice(&BLOCK_SIZE.to_be_bytes());
                self.reply(32, be32(cdb, 10) as usize)
            }
            0x9e => Err(BAD_FIELD),
            // READ and WRITE
            0x28 | 0x88 | 0x2a | 0x8a => {
                // Protection information is not supported.
                if cdb[1] >> 5 != 0 { return Err(BAD_FIELD) }
                let (start, len) = self.extent(cdb)?;
                Ok(match cdb[0] {
                    0x28 | 0x88 => Intent::Read { start, len },
                    _ => Intent::Write { start, len, flush: cdb[1] & 8 != 0 },
                })
            }
            // SYNCHRONIZE CACHE; the whole disk is flushed whatever the range.
            0x35 | 0x91 => self.extent(cdb).map(|_| Intent::Flush),
            0xa0 => self.report_luns(cdb),
            _ => Err(BAD_OPCODE),
        }
    }

    /// Byte range named by a 10 or 16 byte command, checked against the capacity.
    fn extent(&self, cdb: &[u8; 16]) -> Result<(u64, u64), Sense> {
        self.ready()?;
        let (lba, count) = if cdb[0] & 0x80 == 0 {
            (be32(cdb, 2) as u64, be16(cdb, 7) as u64)
        } else {
            (be64(cdb, 2), be32(cdb, 10) as u64)
        };
        if lba.checked_add(count).is_none_or(|end| end > self.blocks) { return Err(BAD_LBA) }
        Ok((lba * BLOCK_SIZE as u64, count * BLOCK_SIZE as u64))
    }

    fn request_sense(&mut self, cdb: &[u8; 16], [key, code, qualifier]: Sense) -> Result<Intent, Sense> {
        let len = if cdb[1] & 1 == 0 {
            self.stage[..18].fill(0);
            self.stage[0] = 0x70;
            self.stage[2] = key;
            self.stage[7] = 10;
            self.stage[12] = code;
            self.stage[13] = qualifier;
            18
        } else {
            self.stage[..8].copy_from_slice(&[0x72, key, code, qualifier, 0, 0, 0, 0]);
            8
        };
        self.reply(len, cdb[4] as usize)
    }

    fn inquiry(&mut self, cdb: &[u8; 16], lun: u8) -> Result<Intent, Sense> {
        let allocation = be16(cdb, 3) as usize;
        let out = &mut self.stage[..64];
        out.fill(0);
        // Peripheral qualifier 3, type 0x1f: no such logical unit.
        if lun != 0 { out[0] = 0x7f }
        let len = match (cdb[1] & 3, cdb[2]) {
            (0, 0) => {
                // Byte 1 stays zero: the medium is not removable. SPC-3, response format 2.
                out[2..5].copy_from_slice(&[5, 2, 31]);
                out[8..16].copy_from_slice(VENDOR);
                out[16..32].copy_from_slice(PRODUCT);
                out[32..36].copy_from_slice(REVISION);
                36
            }
            (1, page) if lun == 0 => {
                let body = match page {
                    // Supported pages
                    0x00 => { out[4..8].copy_from_slice(&[0x00, 0x80, 0x83, 0xb1]); 4 }
                    // Unit serial number
                    0x80 => { out[4..4 + SERIAL.len()].copy_from_slice(SERIAL.as_bytes()); SERIAL.len() }
                    // Device identification: one ASCII designator, T10 vendor plus serial number
                    0x83 => {
                        let id = VENDOR.len() + SERIAL.len();
                        out[4..8].copy_from_slice(&[2, 1, 0, id as u8]);
                        out[8..16].copy_from_slice(VENDOR);
                        out[16..8 + id].copy_from_slice(SERIAL.as_bytes());
                        4 + id
                    }
                    // Block device characteristics: does not rotate
                    0xb1 => { out[5] = 1; 60 }
                    _ => return Err(BAD_FIELD),
                };
                out[1] = page;
                out[3] = body as u8;
                4 + body
            }
            _ => return Err(BAD_FIELD),
        };
        self.reply(len, allocation)
    }

    fn mode_sense(&mut self, cdb: &[u8; 16]) -> Result<Intent, Sense> {
        const CACHING: usize = 20;
        let long = cdb[0] == 0x5a;
        if !matches!((cdb[2] & 0x3f, cdb[3]), (0x08, 0) | (0x3f, 0 | 0xff)) { return Err(BAD_FIELD) }
        let write_cache = match cdb[2] >> 6 {
            1 => 0, // changeable values: none
            3 => return Err(NO_SAVED_PAGES),
            _ => 4,
        };
        let header = if long { 8 } else { 4 };
        let descriptor = if cdb[1] & 8 == 0 { 8 } else { 0 };
        let page = header + descriptor;
        let len = page + CACHING;
        let out = &mut self.stage[..len];
        out.fill(0);
        // Device-specific byte 0x10: writable, honours FUA.
        if long {
            out[1] = (len - 2) as u8;
            out[3] = 0x10;
            out[7] = descriptor as u8;
        } else {
            out[0] = (len - 1) as u8;
            out[2] = 0x10;
            out[3] = descriptor as u8;
        }
        if descriptor != 0 {
            let blocks = u32::try_from(self.blocks).unwrap_or(u32::MAX);
            out[header..header + 4].copy_from_slice(&blocks.to_be_bytes());
            out[header + 4..page].copy_from_slice(&BLOCK_SIZE.to_be_bytes());
        }
        out[page..page + 3].copy_from_slice(&[0x08, CACHING as u8 - 2, write_cache]);
        self.reply(len, if long { be16(cdb, 7) as usize } else { cdb[4] as usize })
    }

    fn report_luns(&mut self, cdb: &[u8; 16]) -> Result<Intent, Sense> {
        let allocation = be32(cdb, 6) as usize;
        let len = match cdb[2] {
            0 | 2 => 16,
            1 => 8, // well-known units only: none
            _ => return Err(BAD_FIELD),
        };
        if allocation < 16 { return Err(BAD_FIELD) }
        self.stage[..16].fill(0);
        self.stage[3] = len as u8 - 8;
        self.reply(len, allocation)
    }

    // Bulk-only transport.

    fn halt(&mut self, input: bool) { if input { self.halt_in = true } else { self.halt_out = true } }

    fn command(&mut self, data: &[u8]) -> UsbResult {
        let word = |at: usize| u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
        // Bytes 13 and 14 are the logical unit and the command length; their high bits are reserved.
        if data.len() != CBW_LEN || word(0) != CBW_SIGNATURE || data[13] > 15 || !(1..=16).contains(&data[14]) {
            self.abort();
            self.phase = Phase::Broken;
            self.halt_in = true;
            self.halt_out = true;
            return UsbResult::Stall;
        }
        self.abort();
        self.tag = word(4);
        self.host_len = word(8);
        self.phase = Phase::Status;
        let input = data[12] & DIR_IN != 0;
        let mut cdb = [0; 16];
        let used = data[14] as usize;
        cdb[..used].copy_from_slice(&data[15..15 + used]);

        let intent = self.execute(&cdb, data[13]).unwrap_or_else(|sense| {
            self.sense = sense;
            self.status = FAILED;
            Intent::Nothing
        });
        let (len, sends) = match intent {
            Intent::Nothing => (0, input),
            Intent::Flush => { self.flush = true; (0, input) }
            Intent::Reply(len) => (len as u64, true),
            Intent::Read { start, len } => { self.start = start; (len, true) }
            Intent::Write { start, len, .. } => { self.start = start; (len, false) }
        };
        let fits = len <= self.host_len as u64;
        if len == 0 {
            if self.host_len != 0 { self.halt(input) }
        } else if self.host_len == 0 {
            self.status = PHASE_ERROR;
        } else if sends != input || !(sends || fits) {
            // Wrong direction, or a write the host will not complete: touch nothing.
            self.status = PHASE_ERROR;
            self.halt(input);
        } else {
            if !fits { self.status = PHASE_ERROR }
            self.limit = len.min(self.host_len as u64) as u32;
            self.phase = if sends { Phase::DataIn } else { Phase::DataOut };
            match intent {
                Intent::Reply(len) => { self.stage_at = 0; self.stage_len = len }
                Intent::Read { .. } => self.begin_read(),
                Intent::Write { flush, .. } => self.flush = flush,
                Intent::Nothing | Intent::Flush => {}
            }
        }
        UsbResult::Ok(CBW_LEN)
    }

    fn send_data(&mut self, out: &mut [u8]) -> UsbResult {
        let n = out.len().min((self.limit - self.done) as usize);
        match self.load(&mut out[..n]) {
            Ok(()) => {}
            Err(IoError::Pending) => return UsbResult::Nak,
            Err(_) => {
                self.sense = READ_ERROR;
                self.status = self.status.max(FAILED);
                self.phase = Phase::Status;
                self.halt_in = true;
                return UsbResult::Stall;
            }
        }
        self.done += n as u32;
        if self.done == self.limit {
            self.phase = Phase::Status;
            // The transport requires a stall whenever less than the announced length was sent.
            if self.limit < self.host_len { self.halt_in = true }
        }
        UsbResult::Ok(n)
    }

    /// Copies the next `out.len()` bytes of the transfer, from `stage` if it has them all.
    fn load(&mut self, out: &mut [u8]) -> Result<(), IoError> {
        let staged = |s: &Self| {
            let from = s.done.checked_sub(s.stage_at)? as usize;
            (from + out.len() <= s.stage_len).then_some(from)
        };
        if staged(self).is_none() {
            // Only disk reads get here: a reply is staged completely.
            let at = self.start + self.done as u64;
            let result = if out.len() >= DIRECT {
                self.disk.read_at(at, out)
            } else {
                let n = self.stage.len().min((self.limit - self.done) as usize);
                self.stage_at = self.done;
                self.stage_len = 0;
                let result = self.disk.read_at(at, &mut self.stage[..n]);
                if result.is_ok() { self.stage_len = n }
                result
            };
            if result == Err(IoError::Pending) { self.slow = SLOW_COMMANDS }
            self.read_ahead(at);
            result?;
            if out.len() >= DIRECT { return Ok(()) }
        }
        let from = (self.done - self.stage_at) as usize;
        out.copy_from_slice(&self.stage[from..from + out.len()]);
        Ok(())
    }

    fn send_status(&mut self, out: &mut [u8]) -> UsbResult {
        // The host offered less than a status wrapper; keep it for the retry after the stall.
        if out.len() < CSW_LEN { self.halt_in = true; return UsbResult::Stall }
        if self.status == GOOD {
            match self.settle() {
                Ok(()) => {}
                Err(IoError::Pending) => return UsbResult::Nak,
                Err(_) => self.write_failed(),
            }
        }
        out[..4].copy_from_slice(&CSW_SIGNATURE.to_le_bytes());
        out[4..8].copy_from_slice(&self.tag.to_le_bytes());
        out[8..12].copy_from_slice(&(self.host_len - self.done).to_le_bytes());
        out[12] = self.status;
        self.abort();
        UsbResult::Ok(CSW_LEN)
    }

    /// Finishes everything the status depends on.
    fn settle(&mut self) -> Result<(), IoError> {
        self.drain()?;
        if self.flush { self.disk.flush()?; self.flush = false }
        Ok(())
    }

    fn write_failed(&mut self) {
        self.sense = WRITE_ERROR;
        self.status = FAILED;
        self.stage_len = 0;
    }

    fn receive_data(&mut self, data: &[u8]) -> UsbResult {
        if data.len() > (self.host_len - self.accepted) as usize {
            self.status = PHASE_ERROR;
            self.phase = Phase::Status;
            self.stage_len = 0;
            self.halt_out = true;
            return UsbResult::Stall;
        }
        // After a failed write, and beyond what the command needs, data is discarded.
        let wanted = if self.status == GOOD { self.limit.saturating_sub(self.accepted) as usize } else { 0 };
        match self.store(&data[..data.len().min(wanted)]) {
            Ok(()) => {}
            Err(IoError::Pending) => return UsbResult::Nak,
            Err(_) => self.write_failed(),
        }
        self.accepted += data.len() as u32;
        if self.accepted == self.host_len { self.phase = Phase::Status }
        UsbResult::Ok(data.len())
    }

    /// Takes all of `data`, or none of it when storage is pending.
    fn store(&mut self, data: &[u8]) -> Result<(), IoError> {
        let direct = data.len() >= DIRECT;
        if direct || self.stage_len + data.len() > self.stage.len() { self.drain()? }
        if direct {
            self.disk.write_at(self.start + self.done as u64, data)?;
            self.done += data.len() as u32;
        } else {
            self.stage[self.stage_len..][..data.len()].copy_from_slice(data);
            self.stage_len += data.len();
        }
        Ok(())
    }

    /// Commits staged OUT data. After an IN transfer the stage only holds a copy.
    fn drain(&mut self) -> Result<(), IoError> {
        if self.accepted == 0 || self.stage_len == 0 { return Ok(()) }
        self.disk.write_at(self.start + self.done as u64, &self.stage[..self.stage_len])?;
        self.done += self.stage_len as u32;
        self.stage_len = 0;
        Ok(())
    }

    // Read-ahead. Asking storage for bytes it does not have starts the fetch, so reading ahead is
    // asking early and ignoring the answer. Storage that is never pending is never asked.

    fn begin_read(&mut self) {
        self.clock += 1;
        self.slow = self.slow.saturating_sub(1);
        let (start, end) = (self.start, self.start + self.limit as u64);
        self.current = match self.streams.iter().position(|s| s.next == start) {
            Some(i) => {
                let s = &mut self.streams[i];
                s.window = (s.window * 2).clamp(AHEAD, MAX_AHEAD);
                i
            }
            None => {
                let i = (0..STREAMS).min_by_key(|&i| self.streams[i].used).unwrap_or(0);
                self.streams[i].hinted = start;
                self.streams[i].window = 0;
                i
            }
        };
        self.streams[self.current].next = end;
        self.streams[self.current].used = self.clock;
        self.read_ahead(start);
    }

    /// Requests the rest of the command and, for a sequential reader, the bytes after it.
    fn read_ahead(&mut self, at: u64) {
        if self.slow == 0 { return }
        let Stream { next, hinted, window, .. } = self.streams[self.current];
        let size = self.blocks * BLOCK_SIZE as u64;
        let stop = if window == 0 { next } else { size };
        let target = (next + window).min(at + MAX_AHEAD).min(stop);
        let mut from = hinted.max(at);
        while from < target {
            let to = (from / AHEAD * AHEAD + AHEAD).min(stop);
            if self.disk.read_at(from, &mut self.scratch[..(to - from) as usize]) == Err(IoError::Pending) {
                self.slow = SLOW_COMMANDS;
            }
            from = to;
        }
        self.streams[self.current].hinted = from;
    }
}

impl UsbDevice for UsbDisk {
    fn reset(&mut self) {
        self.configure(false);
        self.control = Control::Idle;
    }

    fn setup(&mut self, packet: [u8; 8]) -> UsbResult {
        self.control_len = 0;
        self.control_sent = 0;
        self.control = if !self.control(packet) {
            Control::Stalled
        } else if packet[0] & DIR_IN != 0 {
            self.control_len = self.control_len.min(u16::from_le_bytes([packet[6], packet[7]]) as usize);
            Control::In
        } else {
            Control::Ack
        };
        UsbResult::Ok(packet.len())
    }

    fn data_in(&mut self, endpoint: u8, out: &mut [u8]) -> UsbResult {
        match endpoint & 0x0f {
            0 => match self.control {
                Control::In => {
                    let n = out.len().min(self.control_len - self.control_sent);
                    out[..n].copy_from_slice(&self.control_buf[self.control_sent..][..n]);
                    self.control_sent += n;
                    UsbResult::Ok(n)
                }
                Control::Ack => { self.control = Control::Idle; UsbResult::Ok(0) }
                Control::Idle | Control::Stalled => UsbResult::Stall,
            },
            BULK_IN if self.configured && !self.halt_in => match self.phase {
                Phase::Command | Phase::DataOut => UsbResult::Nak,
                Phase::Broken => UsbResult::Stall,
                Phase::DataIn => self.send_data(out),
                Phase::Status => self.send_status(out),
            },
            _ => UsbResult::Stall,
        }
    }

    fn data_out(&mut self, endpoint: u8, data: &[u8]) -> UsbResult {
        match endpoint & 0x0f {
            0 if self.control == Control::In && data.is_empty() => { self.control = Control::Idle; UsbResult::Ok(0) }
            BULK_OUT if self.configured && !self.halt_out => match self.phase {
                Phase::Command => self.command(data),
                Phase::DataOut => self.receive_data(data),
                Phase::DataIn | Phase::Status => UsbResult::Nak,
                Phase::Broken => UsbResult::Stall,
            },
            _ => UsbResult::Stall,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::ReadAt;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, RwLock};

    const FETCH: u64 = 64 << 10;

    /// An in-memory disk whose bytes can take `latency` host transactions to arrive.
    #[derive(Default)]
    struct MemDisk {
        bytes: RwLock<Vec<u8>>,
        latency: u64,
        clock: AtomicU64,
        fetched: Mutex<BTreeMap<u64, u64>>,
        bad: Option<u64>,
        /// Number of further write and flush calls that answer `Pending`.
        busy: AtomicU32,
        flushes: AtomicU32,
    }
    impl MemDisk {
        fn patterned(len: usize) -> Self {
            let bytes = (0..len).map(|i| (i / 512) as u8 ^ (i as u8).wrapping_mul(31)).collect();
            Self { bytes: RwLock::new(bytes), ..Self::default() }
        }
        fn check(&self, offset: u64, len: usize) -> Result<std::ops::Range<usize>, IoError> {
            let end = offset.checked_add(len as u64).filter(|&e| e <= self.len()).ok_or(IoError::OutOfRange)?;
            if self.bad.is_some_and(|b| (offset..end).contains(&b)) { return Err(IoError::Corrupt("test")) }
            Ok(offset as usize..end as usize)
        }
        fn busy(&self) -> Result<(), IoError> {
            match self.busy.try_update(Relaxed, Relaxed, |n| n.checked_sub(1)) {
                Ok(_) => Err(IoError::Pending),
                Err(_) => Ok(()),
            }
        }
    }
    impl ReadAt for MemDisk {
        fn len(&self) -> u64 { self.bytes.read().unwrap().len() as u64 }
        fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
            let range = self.check(offset, out.len())?;
            if self.latency != 0 && !range.is_empty() {
                let now = self.clock.load(Relaxed);
                let mut fetched = self.fetched.lock().unwrap();
                let mut ready = true;
                for block in range.start as u64 / FETCH..=(range.end as u64 - 1) / FETCH {
                    ready &= *fetched.entry(block).or_insert(now + self.latency) <= now;
                }
                if !ready { return Err(IoError::Pending) }
            }
            out.copy_from_slice(&self.bytes.read().unwrap()[range]);
            Ok(())
        }
    }
    impl WriteAt for MemDisk {
        fn write_at(&self, offset: u64, data: &[u8]) -> Result<(), IoError> {
            self.busy()?;
            let range = self.check(offset, data.len())?;
            self.bytes.write().unwrap()[range].copy_from_slice(data);
            Ok(())
        }
        fn flush(&self) -> Result<(), IoError> {
            self.busy()?;
            self.flushes.fetch_add(1, Relaxed);
            Ok(())
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct Outcome { data: Vec<u8>, sent: usize, stalls: u32, status: u8, residue: u32 }

    /// A host that follows the transport's rules, moving `chunk` bytes per call.
    struct Host { dev: UsbDisk, disk: Arc<MemDisk>, chunk: usize, tag: u32, naks: u64 }
    impl Host {
        fn new(disk: MemDisk) -> Self {
            let disk = Arc::new(disk);
            let mut host = Self { dev: UsbDisk::new(disk.clone()), disk, chunk: 16 << 10, tag: 0x1000, naks: 0 };
            host.dev.reset();
            assert!(host.request([0x00, 9, 1, 0, 0, 0, 0, 0]));
            host
        }
        fn request(&mut self, packet: [u8; 8]) -> bool {
            assert_eq!(self.dev.setup(packet), UsbResult::Ok(8));
            self.dev.data_in(0, &mut []) == UsbResult::Ok(0)
        }
        fn get(&mut self, packet: [u8; 8]) -> Option<Vec<u8>> {
            assert_eq!(self.dev.setup(packet), UsbResult::Ok(8));
            let mut buf = vec![0; u16::from_le_bytes([packet[6], packet[7]]) as usize];
            let UsbResult::Ok(n) = self.dev.data_in(0, &mut buf) else { return None };
            assert_eq!(self.dev.data_out(0, &[]), UsbResult::Ok(0));
            buf.truncate(n);
            Some(buf)
        }
        fn clear_halt(&mut self, endpoint: u8) { assert!(self.request([0x02, 1, 0, 0, endpoint, 0, 0, 0])) }
        fn recover(&mut self) {
            assert!(self.request([0x21, 0xff, 0, 0, 0, 0, 0, 0]));
            self.clear_halt(0x81);
            self.clear_halt(0x02);
        }
        fn wait(&mut self, mut call: impl FnMut(&mut UsbDisk) -> UsbResult) -> UsbResult {
            for _ in 0..100_000 {
                self.disk.clock.fetch_add(1, Relaxed);
                match call(&mut self.dev) {
                    UsbResult::Nak => self.naks += 1,
                    done => return done,
                }
            }
            panic!("device never answered");
        }
        fn cbw(&mut self, cdb: &[u8], input: bool, len: u32) -> [u8; 31] {
            self.tag += 1;
            let mut cbw = [0; 31];
            cbw[..4].copy_from_slice(b"USBC");
            cbw[4..8].copy_from_slice(&self.tag.to_le_bytes());
            cbw[8..12].copy_from_slice(&len.to_le_bytes());
            cbw[12] = (input as u8) << 7;
            cbw[14] = cdb.len() as u8;
            cbw[15..15 + cdb.len()].copy_from_slice(cdb);
            cbw
        }
        fn status(&mut self) -> (u8, u32) {
            let mut csw = [0; 13];
            let mut result = self.wait(|d| d.data_in(1, &mut csw));
            if result == UsbResult::Stall {
                self.clear_halt(0x81);
                result = self.wait(|d| d.data_in(1, &mut csw));
            }
            assert_eq!(result, UsbResult::Ok(13));
            assert_eq!(&csw[..4], b"USBS");
            assert_eq!(csw[4..8], self.tag.to_le_bytes());
            (csw[12], u32::from_le_bytes(csw[8..12].try_into().unwrap()))
        }
        fn run(&mut self, cbw: [u8; 31], out: Option<&[u8]>) -> Outcome {
            assert_eq!(self.wait(|d| d.data_out(2, &cbw)), UsbResult::Ok(31));
            let len = u32::from_le_bytes(cbw[8..12].try_into().unwrap()) as usize;
            let (mut data, mut sent, mut stalls) = (Vec::new(), 0, 0);
            let chunk = self.chunk;
            if let Some(out) = out {
                assert_eq!(out.len(), len);
                for part in out.chunks(chunk) {
                    match self.wait(|d| d.data_out(2, part)) {
                        UsbResult::Ok(n) => { assert_eq!(n, part.len()); sent += n }
                        _ => { stalls += 1; self.clear_halt(0x02); break }
                    }
                }
            } else {
                while data.len() < len {
                    let mut part = vec![0; chunk.min(len - data.len())];
                    match self.wait(|d| d.data_in(1, &mut part)) {
                        UsbResult::Ok(n) => {
                            data.extend_from_slice(&part[..n]);
                            if n < part.len() { break }
                        }
                        _ => { stalls += 1; self.clear_halt(0x81); break }
                    }
                }
            }
            let (status, residue) = self.status();
            Outcome { data, sent, stalls, status, residue }
        }
        fn read(&mut self, cdb: &[u8], len: u32) -> Outcome { let c = self.cbw(cdb, true, len); self.run(c, None) }
        fn write(&mut self, cdb: &[u8], data: &[u8]) -> Outcome {
            let c = self.cbw(cdb, false, data.len() as u32);
            self.run(c, Some(data))
        }
        fn plain(&mut self, cdb: &[u8]) -> u8 { let o = self.read(cdb, 0); assert_eq!(o.residue, 0); o.status }
        fn sense(&mut self) -> Sense {
            let o = self.read(&[3, 0, 0, 0, 18, 0], 18);
            assert_eq!((o.data.len(), o.data[0], o.status, o.residue), (18, 0x70, 0, 0));
            [o.data[2], o.data[12], o.data[13]]
        }
        fn bytes(&self, at: usize, len: usize) -> Vec<u8> { self.disk.bytes.read().unwrap()[at..at + len].to_vec() }
    }
    fn rw10(op: u8, lba: u32, count: u16) -> [u8; 10] {
        let (l, c) = (lba.to_be_bytes(), count.to_be_bytes());
        [op, 0, l[0], l[1], l[2], l[3], 0, c[0], c[1], 0]
    }
    fn rw16(op: u8, lba: u64, count: u32) -> [u8; 16] {
        let mut cdb = [0; 16];
        cdb[0] = op;
        cdb[2..10].copy_from_slice(&lba.to_be_bytes());
        cdb[10..14].copy_from_slice(&count.to_be_bytes());
        cdb
    }
    fn small() -> Host { Host::new(MemDisk::patterned(1 << 20)) }

    #[test]
    fn enumerates_as_a_bulk_only_scsi_device() {
        let mut h = small();
        h.dev.reset();
        let device = h.get([0x80, 6, 0, 1, 0, 0, 64, 0]).unwrap();
        assert_eq!((device.len(), device[0], device[1], device[7]), (18, 18, 1, 64));
        assert_eq!(h.get([0x80, 6, 0, 1, 0, 0, 8, 0]).unwrap(), device[..8]);
        let config = h.get([0x80, 6, 0, 2, 0, 0, 255, 0]).unwrap();
        assert_eq!(config.len(), u16::from_le_bytes([config[2], config[3]]) as usize);
        // Every descriptor's length leads exactly to the next one and to the end.
        let (mut at, mut kinds) = (0, Vec::new());
        while at < config.len() { kinds.push(config[at + 1]); at += config[at] as usize }
        assert_eq!((at, kinds), (config.len(), vec![2, 4, 5, 5]));
        assert_eq!(config[14..17], [8, 6, 0x50]);
        assert_eq!((config[20], &config[22..24]), (0x81, &[0, 2][..]));
        assert_eq!((config[27], &config[29..31]), (0x02, &[0, 2][..]));
        let serial = h.get([0x80, 6, 3, 3, 9, 4, 255, 0]).unwrap();
        assert_eq!((serial[0] as usize, serial[1]), (serial.len(), 3));
        assert!(serial.len() >= 26 && serial[2..].chunks(2).all(|c| c[0].is_ascii_hexdigit() && c[1] == 0));
        assert_eq!(h.get([0x80, 6, 0, 6, 0, 0, 10, 0]).unwrap().len(), 10);
        assert_eq!(h.get([0x80, 6, 0, 7, 0, 0, 255, 0]).unwrap()[22..24], [64, 0]);

        assert_eq!(h.dev.data_out(2, &[0; 31]), UsbResult::Stall); // not configured yet
        assert!(h.request([0x00, 5, 9, 0, 0, 0, 0, 0]));
        assert_eq!(h.get([0x80, 8, 0, 0, 0, 0, 1, 0]).unwrap(), [0]);
        assert!(h.request([0x00, 9, 1, 0, 0, 0, 0, 0]));
        assert_eq!(h.get([0x80, 8, 0, 0, 0, 0, 1, 0]).unwrap(), [1]);
        assert_eq!(h.get([0xa1, 0xfe, 0, 0, 0, 0, 1, 0]).unwrap(), [0]);
        assert_eq!(h.plain(&[0; 6]), 0);
    }

    #[test]
    fn unsupported_control_requests_stall_until_the_next_setup() {
        let mut h = small();
        assert!(!h.request([0x00, 9, 2, 0, 0, 0, 0, 0]));
        assert!(!h.request([0x02, 1, 0, 0, 0x83, 0, 0, 0]));
        assert!(h.get([0x80, 6, 9, 3, 0, 0, 255, 0]).is_none());
        assert!(h.get([0xff; 8]).is_none());
        assert_eq!(h.dev.data_out(0, &[1, 2]), UsbResult::Stall);
        assert_eq!(h.get([0x80, 0, 0, 0, 0, 0, 2, 0]).unwrap(), [1, 0]);
    }

    #[test]
    fn inquiry_reports_a_fixed_disk() {
        let mut h = small();
        let o = h.read(&[0x12, 0, 0, 0, 36, 0], 36);
        assert_eq!((o.status, o.residue, o.stalls, o.data.len()), (0, 0, 0, 36));
        assert_eq!((o.data[0], o.data[1] & 0x80, o.data[4]), (0, 0, 31));
        // An allocation length beyond the data ends in a short packet and a residue.
        let o = h.read(&[0x12, 0, 0, 0, 255, 0], 255);
        assert_eq!((o.status, o.residue, o.data.len()), (0, 219, 36));
        assert_eq!(h.read(&[0x12, 0, 0, 0, 5, 0], 5).data.len(), 5);
        for page in h.read(&[0x12, 1, 0, 0, 8, 0], 8).data[4..].to_vec() {
            let o = h.read(&[0x12, 1, page, 0, 255, 0], 255);
            assert_eq!((o.status, o.data[1], o.data.len()), (0, page, 4 + o.data[3] as usize));
        }
        assert_eq!(h.read(&[0x12, 1, 0x55, 0, 255, 0], 255).status, 1);
        assert_eq!(h.sense(), BAD_FIELD);
    }

    #[test]
    fn other_logical_units_do_not_exist() {
        let mut h = small();
        let mut cbw = h.cbw(&[0x12, 0, 0, 0, 36, 0], true, 36);
        cbw[13] = 1;
        assert_eq!(h.run(cbw, None).data[0], 0x7f);
        let mut cbw = h.cbw(&rw10(0x28, 0, 1), true, 512);
        cbw[13] = 1;
        let o = h.run(cbw, None);
        assert_eq!((o.status, o.data.len()), (1, 0));
        assert_eq!(h.sense(), BAD_LUN);
        let o = h.read(&[0xa0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 0, 0], 16);
        assert_eq!((o.status, o.data), (0, [&[0, 0, 0, 8][..], &[0; 12]].concat()));
        assert_eq!(h.read(&[0xa0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0], 8).status, 1);
    }

    #[test]
    fn capacity_is_the_last_block() {
        let mut h = small();
        assert_eq!(h.read(&rw10(0x25, 0, 0), 8).data, [0, 0, 7, 0xff, 0, 0, 2, 0]);
        assert_eq!(h.read(&rw10(0x25, 1, 0), 8).status, 1);
        let mut cdb = rw16(0x9e, 0, 32);
        cdb[1] = 0x10;
        let o = h.read(&cdb, 32);
        assert_eq!((o.data.len(), &o.data[..12]), (32, &[0, 0, 0, 0, 0, 0, 7, 0xff, 0, 0, 2, 0][..]));
        cdb[1] = 0x11;
        assert_eq!(h.read(&cdb, 32).status, 1);

        struct Huge;
        impl ReadAt for Huge {
            fn len(&self) -> u64 { 3 << 40 }
            fn read_at(&self, _: u64, _: &mut [u8]) -> Result<(), IoError> { Ok(()) }
        }
        impl WriteAt for Huge {
            fn write_at(&self, _: u64, _: &[u8]) -> Result<(), IoError> { Ok(()) }
            fn flush(&self) -> Result<(), IoError> { Ok(()) }
        }
        h.dev = UsbDisk::new(Arc::new(Huge));
        assert!(h.request([0x00, 9, 1, 0, 0, 0, 0, 0]));
        assert_eq!(h.read(&rw10(0x25, 0, 0), 8).data[..4], [0xff; 4]);
        cdb[1] = 0x10;
        assert_eq!(h.read(&cdb, 32).data[..8], ((3u64 << 31) - 1).to_be_bytes());
    }

    #[test]
    fn reads_and_writes_reach_the_right_blocks() {
        for chunk in [512, 1024, 16 << 10, 20 << 10, 1 << 20] {
            let mut h = small();
            h.chunk = chunk;
            let o = h.read(&rw10(0x28, 3, 600), 600 * 512);
            assert_eq!((o.status, o.residue, o.stalls), (0, 0, 0));
            assert!(o.data == h.bytes(3 * 512, 600 * 512));
            assert!(h.read(&rw16(0x88, 2047, 1), 512).data == h.bytes(2047 * 512, 512));

            let new: Vec<u8> = (0..300 * 512).map(|i| (i * 7 / 3) as u8).collect();
            let before = h.bytes(0, 1 << 20);
            let o = h.write(&rw10(0x2a, 5, 300), &new);
            assert_eq!((o.status, o.residue, o.stalls, o.sent), (0, 0, 0, new.len()));
            assert_eq!(h.write(&rw16(0x8a, 2047, 1), &new[..512]).status, 0);
            let mut want = before;
            want[5 * 512..305 * 512].copy_from_slice(&new);
            want[2047 * 512..].copy_from_slice(&new[..512]);
            assert!(h.bytes(0, 1 << 20) == want);
            assert!(h.read(&rw10(0x28, 5, 300), 300 * 512).data == new);
        }
    }

    #[test]
    fn transfers_past_the_end_fail_without_moving_data() {
        let mut h = small();
        let before = h.bytes(0, 1 << 20);
        for (cdb, len) in [
            (rw10(0x28, 2047, 2).to_vec(), 1024),
            (rw10(0x28, u32::MAX, 1).to_vec(), 512),
            (rw16(0x88, u64::MAX, 1).to_vec(), 512),
            (rw16(0x88, 0, u32::MAX).to_vec(), 4096),
        ] {
            let o = h.read(&cdb, len);
            assert_eq!((o.status, o.residue, o.stalls, o.data.len()), (1, len, 1, 0));
            assert_eq!(h.sense(), BAD_LBA);
        }
        let o = h.write(&rw10(0x2a, 2047, 2), &[0xee; 1024]);
        assert_eq!((o.status, o.residue, o.sent), (1, 1024, 0));
        assert_eq!(h.sense(), BAD_LBA);
        assert!(h.bytes(0, 1 << 20) == before);
        assert_eq!(h.plain(&rw10(0x28, 2048, 0)), 0); // zero blocks at the end is valid
        assert_eq!(h.plain(&rw10(0x28, 2049, 0)), 1);
    }

    #[test]
    fn mode_sense_reports_writable_media_with_a_write_cache() {
        let mut h = small();
        let o = h.read(&[0x1a, 0, 0x3f, 0, 192, 0], 192);
        assert_eq!((o.status, o.data.len(), o.data[0]), (0, 32, 31));
        assert_eq!((o.data[2] & 0x80, o.data[3]), (0, 8));
        assert_eq!(o.data[4..12], [0, 0, 8, 0, 0, 0, 2, 0]);
        assert_eq!(o.data[12..15], [8, 18, 4]);
        let o = h.read(&[0x5a, 8, 8, 0, 0, 0, 0, 0, 28, 0], 28);
        assert_eq!((o.status, o.data[1], o.data[7], &o.data[8..11]), (0, 26, 0, &[8, 18, 4][..]));
        assert_eq!(h.read(&[0x1a, 8, 0x48, 0, 24, 0], 24).data[6], 0); // nothing is changeable
        assert_eq!(h.read(&[0x1a, 0, 0xc8, 0, 24, 0], 24).status, 1);
        assert_eq!(h.sense(), NO_SAVED_PAGES);
        assert_eq!(h.read(&[0x1a, 0, 0x1c, 0, 24, 0], 24).status, 1);
        assert_eq!(h.sense(), BAD_FIELD);
    }

    #[test]
    fn sense_is_reported_once_and_replaced_by_the_next_command() {
        let mut h = small();
        assert_eq!(h.plain(&[0xf7, 0, 0, 0, 0, 0]), 1);
        let o = h.read(&[3, 1, 0, 0, 8, 0], 8);
        assert_eq!(o.data, [0x72, 5, 0x20, 0, 0, 0, 0, 0]);
        assert_eq!(h.sense(), NO_SENSE);
        assert_eq!(h.plain(&[0xf7, 0, 0, 0, 0, 0]), 1);
        assert_eq!(h.plain(&[0; 6]), 0);
        assert_eq!(h.sense(), NO_SENSE);
    }

    #[test]
    fn a_stopped_unit_refuses_media_access_until_started() {
        let mut h = small();
        assert_eq!(h.plain(&[0x1e, 0, 0, 0, 1, 0]), 0);
        assert_eq!(h.plain(&[0x1e, 0, 0, 0, 0, 0]), 0);
        assert_eq!(h.plain(&[0x1b, 0, 0, 0, 2, 0]), 1); // eject
        assert_eq!(h.sense(), BAD_FIELD);
        assert_eq!(h.plain(&[0x1b, 0, 0, 0, 0, 0]), 0);
        assert_eq!(h.disk.flushes.load(Relaxed), 1);
        for cdb in [&[0; 6][..], &rw10(0x28, 0, 0), &rw10(0x35, 0, 0)] {
            assert_eq!(h.plain(cdb), 1);
            assert_eq!(h.sense(), STOPPED);
        }
        assert_eq!(h.plain(&[0x1b, 0, 0, 0, 1, 0]), 0);
        assert_eq!(h.plain(&[0; 6]), 0);
    }

    #[test]
    fn status_waits_for_the_flush() {
        let mut h = small();
        h.disk.busy.store(5, Relaxed);
        assert_eq!(h.plain(&rw10(0x35, 0, 0)), 0);
        assert_eq!((h.naks, h.disk.flushes.load(Relaxed)), (5, 1));
        assert_eq!(h.plain(&rw16(0x91, 0, 0)), 0);
        assert_eq!(h.disk.flushes.load(Relaxed), 2);
        let mut fua = rw10(0x2a, 0, 1);
        assert_eq!(h.write(&fua, &[1; 512]).status, 0);
        assert_eq!(h.disk.flushes.load(Relaxed), 2);
        fua[1] = 8;
        assert_eq!(h.write(&fua, &[1; 512]).status, 0);
        assert_eq!(h.disk.flushes.load(Relaxed), 3);
    }

    /// Checks one of the thirteen cases, then that the transport still works afterwards.
    fn case(h: &mut Host, o: Outcome, status: u8, moved: usize, stalls: u32, residue: Option<u32>) {
        assert_eq!((o.status, o.data.len() + o.sent, o.stalls), (status, moved, stalls));
        if let Some(residue) = residue { assert_eq!(o.residue, residue) }
        if status == 2 { h.recover() }
        assert!(h.read(&rw10(0x28, 9, 1), 512).data == h.bytes(9 * 512, 512));
    }

    #[test]
    fn thirteen_cases() {
        let mut h = small();
        let before = h.bytes(0, 1 << 20);
        let (ready, read, write) = ([0u8; 6], rw10(0x28, 1, 2), rw10(0x2a, 1, 2));
        // 1: Hn = Dn
        let o = h.read(&ready, 0);
        case(&mut h, o, 0, 0, 0, Some(0));
        // 2: Hn < Di
        let o = h.read(&read, 0);
        case(&mut h, o, 2, 0, 0, None);
        // 3: Hn < Do
        let o = h.write(&write, &[]);
        case(&mut h, o, 2, 0, 0, None);
        // 4: Hi > Dn
        let o = h.read(&ready, 512);
        case(&mut h, o, 0, 0, 1, Some(512));
        // 5: Hi > Di, ending on a packet boundary; seen one packet and one transfer at a time
        h.chunk = 512;
        let o = h.read(&read, 4096);
        assert!(o.data == before[512..1536]);
        case(&mut h, o, 0, 1024, 1, Some(3072));
        h.chunk = 16 << 10;
        let o = h.read(&read, 4096);
        case(&mut h, o, 0, 1024, 0, Some(3072));
        // 6: Hi = Di
        let o = h.read(&read, 1024);
        case(&mut h, o, 0, 1024, 0, Some(0));
        // 7: Hi < Di
        let o = h.read(&read, 512);
        case(&mut h, o, 2, 512, 0, None);
        // 8: Hi <> Do
        let o = h.read(&write, 1024);
        case(&mut h, o, 2, 0, 1, None);
        // 9: Ho > Dn
        let o = h.write(&ready, &[7; 512]);
        case(&mut h, o, 0, 0, 1, Some(512));
        // 10: Ho <> Di
        let o = h.write(&read, &[7; 1024]);
        case(&mut h, o, 2, 0, 1, None);
        // 13: Ho < Do
        let o = h.write(&write, &[7; 512]);
        case(&mut h, o, 2, 0, 1, None);
        assert!(h.bytes(0, 1 << 20) == before);
        // 11: Ho > Do
        for chunk in [512, 16 << 10] {
            h.chunk = chunk;
            let o = h.write(&write, &[7; 5120]);
            case(&mut h, o, 0, 5120, 0, Some(4096));
        }
        // 12: Ho = Do
        let o = h.write(&write, &[8; 1024]);
        case(&mut h, o, 0, 1024, 0, Some(0));
        let mut want = before;
        want[512..1536].fill(8);
        assert!(h.bytes(0, 1 << 20) == want);
    }

    #[test]
    fn an_invalid_wrapper_needs_full_reset_recovery() {
        let mut h = small();
        let good = h.cbw(&[0; 6], true, 0);
        let mut bad_signature = good;
        bad_signature[0] ^= 1;
        let mut bad_length = good;
        bad_length[14] = 17;
        for bad in [&good[..30], &[&good[..], &[0]].concat(), &[], &bad_signature, &bad_length] {
            assert_eq!(h.dev.data_out(2, bad), UsbResult::Stall);
            // Clearing the halts alone does not help.
            h.clear_halt(0x81);
            h.clear_halt(0x02);
            assert_eq!(h.get([0x82, 0, 0, 0, 0x81, 0, 2, 0]).unwrap(), [1, 0]);
            assert_eq!(h.dev.data_in(1, &mut [0; 13]), UsbResult::Stall);
            assert_eq!(h.dev.data_out(2, &good), UsbResult::Stall);
            // Nor does the reset alone.
            assert!(h.request([0x21, 0xff, 0, 0, 0, 0, 0, 0]));
            assert_eq!(h.dev.data_out(2, &good), UsbResult::Stall);
            h.recover();
            assert_eq!(h.get([0x82, 0, 0, 0, 0x81, 0, 2, 0]).unwrap(), [0, 0]);
            assert_eq!(h.plain(&[0; 6]), 0);
        }
    }

    #[test]
    fn recovery_abandons_a_transfer_in_progress() {
        let mut h = small();
        let cbw = h.cbw(&rw10(0x28, 0, 8), true, 4096);
        assert_eq!(h.dev.data_out(2, &cbw), UsbResult::Ok(31));
        assert_eq!(h.dev.data_in(1, &mut [0; 512]), UsbResult::Ok(512));
        h.recover();
        assert_eq!(h.plain(&[0; 6]), 0);
        let before = h.bytes(0, 4096);
        let cbw = h.cbw(&rw10(0x2a, 0, 8), false, 4096);
        assert_eq!(h.dev.data_out(2, &cbw), UsbResult::Ok(31));
        assert_eq!(h.dev.data_out(2, &[9; 512]), UsbResult::Ok(512));
        assert_eq!(h.dev.data_in(1, &mut [0; 13]), UsbResult::Nak);
        assert_eq!(h.dev.data_out(2, &[9; 4096]), UsbResult::Stall); // more than announced
        h.recover();
        assert_eq!(h.plain(&[0; 6]), 0);
        assert!(h.bytes(0, 4096) == before);
    }

    #[test]
    fn status_survives_a_stalled_first_attempt() {
        let mut h = small();
        assert!(h.request([0x02, 3, 0, 0, 0x81, 0, 0, 0]));
        assert_eq!(h.plain(&[0; 6]), 0);
        let cbw = h.cbw(&[0; 6], true, 0);
        assert_eq!(h.dev.data_out(2, &cbw), UsbResult::Ok(31));
        assert_eq!(h.dev.data_in(1, &mut [0; 5]), UsbResult::Stall);
        assert_eq!(h.status(), (0, 0));
    }

    #[test]
    fn storage_errors_stop_the_transfer_with_the_right_residue() {
        let mut h = Host::new(MemDisk { bad: Some(40 << 10), ..MemDisk::patterned(1 << 20) });
        let o = h.read(&rw10(0x28, 0, 128), 64 << 10);
        assert_eq!((o.status, o.data.len(), o.residue, o.stalls), (1, 32 << 10, 32 << 10, 1));
        assert_eq!(h.sense(), READ_ERROR);
        for chunk in [512, 16 << 10] {
            h.chunk = chunk;
            let o = h.write(&rw10(0x2a, 64, 128), &[3; 64 << 10]);
            assert_eq!((o.status, o.sent, o.stalls), (1, 64 << 10, 0));
            assert_eq!(o.residue, 64 << 10);
            assert_eq!(h.sense(), WRITE_ERROR);
        }
        assert_eq!(h.write(&rw10(0x2a, 0, 64), &[3; 32 << 10]).status, 0);
        assert_eq!(h.bytes(0, 32 << 10), [3; 32 << 10]);
    }

    #[test]
    fn pending_storage_only_delays_the_transfer() {
        for chunk in [512, 16 << 10] {
            let mut h = Host::new(MemDisk { latency: 20, ..MemDisk::patterned(1 << 20) });
            h.chunk = chunk;
            let o = h.read(&rw10(0x28, 100, 500), 250 << 10);
            assert_eq!((o.status, o.residue, o.stalls), (0, 0, 0));
            assert!(o.data == h.bytes(100 * 512, 250 << 10));
            assert!(h.naks >= 19);
            h.disk.busy.store(7, Relaxed);
            let naks = h.naks;
            let new: Vec<u8> = (0..200 << 10).map(|i| (i % 253) as u8).collect();
            let o = h.write(&rw10(0x2a, 1, 400), &new);
            assert_eq!((o.status, o.residue, h.naks - naks), (0, 0, 7));
            assert!(h.bytes(512, 200 << 10) == new);
        }
    }

    #[test]
    fn sequential_reads_run_ahead_of_the_host() {
        const LEN: usize = 16 << 20;
        let mut h = Host::new(MemDisk { latency: 100, ..MemDisk::patterned(LEN) });
        for lba in (0..LEN as u32 / 512).step_by(256) {
            let o = h.read(&rw10(0x28, lba, 256), 128 << 10);
            assert_eq!(o.status, 0);
            assert!(o.data == h.bytes(lba as usize * 512, 128 << 10));
        }
        // Without read-ahead each of the 256 fetches costs a full latency, 25600 waits.
        assert!(h.naks < 128 * 100 / 4, "{} waits", h.naks);
    }

    #[test]
    fn random_reads_fetch_nothing_extra() {
        let mut h = Host::new(MemDisk { latency: 10, ..MemDisk::patterned(4 << 20) });
        for lba in [4000, 1000, 6000, 3000, 7000, 2000] {
            assert_eq!(h.read(&rw10(0x28, lba, 8), 4096).status, 0);
        }
        assert_eq!(h.disk.fetched.lock().unwrap().len(), 6);
    }

    #[test]
    fn arbitrary_guest_input_never_panics() {
        let mut h = small();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut buf = [0; 5000];
        for _ in 0..200_000 {
            let r = next();
            let len = [0, 13, 31, 512, 1024, 4999][(r >> 8) as usize % 6];
            match r % 8 {
                0 => { h.dev.setup(next().to_le_bytes()); }
                1 => h.recover_quietly(),
                2..=4 => { h.dev.data_in((r >> 16) as u8 & 0x83, &mut buf[..len]); }
                5 => { h.dev.data_out((r >> 16) as u8 & 3, &buf[..len]); }
                _ => {
                    let ops = [0, 3, 0x12, 0x1a, 0x1b, 0x1e, 0x25, 0x28, 0x2a, 0x35, 0x5a, 0x88, 0x8a, 0x91, 0x9e, 0xa0];
                    let mut cdb = [0; 16];
                    cdb[..8].copy_from_slice(&(next() & next() & next()).to_le_bytes());
                    cdb[8..].copy_from_slice(&(next() & next() & next()).to_le_bytes());
                    cdb[0] = ops[(r >> 24) as usize % ops.len()];
                    let mut cbw = h.cbw(&cdb, r & 0x100 != 0, (next() & next() & 0x3fff) as u32);
                    cbw[13] = (r >> 40) as u8 & (r >> 48) as u8 & 1;
                    h.dev.data_out(2, &cbw);
                }
            }
        }
    }
    impl Host {
        fn recover_quietly(&mut self) {
            for packet in [[0, 9, 1, 0, 0, 0, 0, 0], [0x21, 0xff, 0, 0, 0, 0, 0, 0]] { self.dev.setup(packet); }
        }
    }

    /// `cargo test --release -p n42-core usb_disk -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark"]
    fn throughput() {
        const LEN: usize = 256 << 20;
        let disk = Arc::new(MemDisk { bytes: RwLock::new(vec![0x5a; LEN]), ..MemDisk::default() });
        let mut buf = vec![0; 1 << 20];
        for (chunk, command) in [(512, 128 << 10), (16 << 10, 16 << 10), (16 << 10, 1 << 20), (20 << 10, 1 << 20)] {
            for write in [false, true] {
                let mut h = Host::new(MemDisk::default());
                h.dev = UsbDisk::new(disk.clone());
                h.dev.setup([0, 9, 1, 0, 0, 0, 0, 0]);
                let begin = std::time::Instant::now();
                for at in (0..LEN).step_by(command) {
                    let cdb = rw10(if write { 0x2a } else { 0x28 }, (at / 512) as u32, (command / 512) as u16);
                    let cbw = h.cbw(&cdb, !write, command as u32);
                    assert_eq!(h.dev.data_out(2, &cbw), UsbResult::Ok(31));
                    for part in buf[..command].chunks_mut(chunk) {
                        let n = part.len();
                        let result = if write { h.dev.data_out(2, part) } else { h.dev.data_in(1, part) };
                        assert_eq!(result, UsbResult::Ok(n));
                    }
                    assert_eq!(h.dev.data_in(1, &mut [0; 13]), UsbResult::Ok(13));
                }
                let rate = LEN as f64 / begin.elapsed().as_secs_f64() / 1e6;
                println!("{:5} {command:7}-byte commands, {chunk:5}-byte calls: {rate:6.0} MB/s", if write { "write" } else { "read" });
            }
        }
    }
}
