//! The flash side of the IOP: a 16 GB PPN package behind the `fmi0` and `fmi1` endpoints.
//!
//! The kernel never drives the flash controller itself. `AppleIOPFMI` posts 512-byte commands to the
//! IOP and this model executes them on a page store. Kernel addresses quoted as evidence are virtual
//! addresses in the 14G61 kernelcache; "fw" offsets are in the IOP firmware image, which was read for
//! field meanings and reply values only.
//!
//! # Package
//! The geometry is what a 16 GB iPhone5,2 on iOS 10.3.4 reports in its PPN device information
//! (OrchardLinux/orchard issue 1000): 2 buses with one chip enable each, 2 CAUs of 1056 blocks, 256
//! MLC or 128 SLC pages, raw pages of 16448 bytes. A page is 4 logical pages of 4096 data and 16
//! metadata bytes. The identity strings, the ID bytes and the timings are made up.
//!
//! A row address is `page | block << 8 | cau << 19 | slc << 20` (0x811d0752, 0x80912268). SLC page n
//! and MLC page n of a block share storage here, so the SLC bit only limits the page number.
//!
//! # Commands
//! All: +0 opcode, +4 flags, +8 status, +0x10 bus.
//! | opcode | meaning | fields | evidence |
//! |---|---|---|---|
//! | 0x01 | configure | geometry at +0x1c.., PPN at +0x88 | 0x80ecb940, fw 0x2668 |
//! | 0x02, 0x13, 0x18 | reset, set feature, optional signals | | 0x80ecbb18 |
//! | 0x03 | erase one block | +0x18 CE, +0x1c row / 256 | 0x80ecea60, fw 0x8004 |
//! | 0x04, 0x06 | read, program one page | +0x18 CE, +0x1c row, +0x20 data, +0x24 metadata | 0x80ecf5e0, fw 0x80b4 |
//! | 0x05 | raw read; a PPN device returns only ones | +0x20 buffer | 0x80ece2d0, fw 0x85e8 |
//! | 0x0a, 0x0b | program, read a boot page of 0x600 bytes | +0x18 CE, +0x1c row, +0x20 buffer | 0x80ece4d4, fw 0x8614 |
//! | 0x0d | factory bad blocks of a CAU | as 0x10; a set bit, MSB first, is a good block | fw 0x6474, 0x811d0adc |
//! | 0x10, 0x12, 0x11 | read, program, erase a list of pages | see below | 0x80ecee7c, 0x80ed15e8 |
//! | 0x14 | chip IDs | +0x18 buffer, 16 x 5 bytes | 0x80ecbb18, fw 0x282c |
//! | 0x16, 0x17 | controller and die information | 0x80ecbea0 names every field | fw 0x886c, 0x89e0 |
//! | 0x19 | temperature | +0x18 degrees Celsius | 0x80ecc548, fw 0x7d70 |
//!
//! Status 1 is success, 2 a blank page and 0x8000_00xx an error; the kernel panics on 0 and on values
//! it does not know (0x80ecf214).
//!
//! The list commands have +0x1c/+0x20 address and byte count of a segment table for data, +0x24/+0x28
//! the same for metadata (a segment is address, length), and +0x2c/+0x30 address and size of the page
//! list: +8 entries (u16), +0xa logical pages (u16), +0xc OR of all page statuses (u8), +0xe + 6n
//! chip enable of CE index n (u16), and from +0x1c per page length (u16), column (u16), row (u32), CE
//! index (u8), logical pages (u8), status (u8), unused (u8) (0x811d0ca0, fw 0x8c98). Page statuses are
//! 0x40 for success, 0x49 for a blank page and 0x41 for a failure; `_analyzeSpansReadStatuses`
//! 0x811d55f8 refuses the more obvious 0x48.
//!
//! # Cells
//! A page is programmed once between erases, either as data or as a boot page. A second program
//! reports success, as the chip cannot tell, and leaves the page uncorrectable. Reading a page in the
//! format it was not written in is uncorrectable too.
//!
//! # What the first boot must do
//! A blank device publishes one `Unformatted` partition and nothing else (0x8090f3f0).
//! `nand-enable-reformat=1` is necessary but not sufficient: only `AppleSwissPPNFTL` reads it, to
//! format a file system partition without a signature (0x811bbb64), and that partition exists only
//! after the partition table does. The table is written by one call, method `copy` (0x636f7079) of the
//! `IOFlashPartitionScheme` user client, which needs root and a nonzero `/chosen/system-trusted`
//! (0x8090c8d0, 0x8090c9f4). It waits for the FTL, so the boot argument must be set in the same boot;
//! without it the FTL reports `failed` and no table is written (0x8090a9cc, 0x80910c24). Then
//! `AppleEffaceableNAND` appears and has to be formatted through its own user client.
//!
//! # Not modelled
//! AES in the transfer path (flags 4 and 8: data is kept as the kernel supplied it), toggle mode, wear,
//! bit errors, program order within a block, and flash firmware updates. Contents beyond 256 MiB make
//! programs fail.
use super::super::bus::{Ctx, Device, Ram, Size};
use super::super::storage::{IoError, WriteAt};
use super::iop::{FLASH_COMMAND_SIZE, FlashEndpoint, Note, to_physical};
use super::usb_phy::{Regs, extract, merge};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

const BUSES: u32 = 2;
const CAUS: u32 = 2;
const CAU_BITS: u32 = 1;
const BLOCKS: u32 = 1056;
const BLOCK_BITS: u32 = 11;
const PAGES: u32 = 256;
const PAGE_BITS: u32 = 8;
const SLC_PAGES: u32 = 128;
const PAGE_BYTES: usize = 16384;
const LOGICAL: usize = 4096;
const LOGICAL_META: usize = 16;
const PER_PAGE: usize = PAGE_BYTES / LOGICAL;
const META_BYTES: usize = PER_PAGE * LOGICAL_META;
const BOOT_BYTES: usize = 0x600;
const TOTAL_PAGES: usize = (BUSES * CAUS * BLOCKS * PAGES) as usize;
const SPEC_VERSION: u32 = 0x1_0200;
const MAX_TRANSACTION: u32 = 32;
/// JEDEC manufacturer SanDisk; the rest is arbitrary. The kernel only checks that it never changes.
const CHIP_ID: [u8; 8] = [0x45, 0xde, 0x94, 0x93, 0, 0, 0, 0];

/// Properties of `/arm-io/flash-controller0/disk` that iBoot fills in, as little-endian words. The
/// kernel takes the geometry from here, so it must be in the device tree the kernel is started with.
pub const DISK_PROPERTIES: [(&str, &[u32]); 23] = [
    ("#ce", &[BUSES]),
    ("#databus", &[BUSES]),
    // Eight bits per bus (0x80ecc6f0).
    ("ce-bitmap", &[0x0101]),
    ("#ce-blocks", &[CAUS * BLOCKS]),
    ("#die-ce", &[1]),
    ("#block-pages", &[PAGES]),
    ("#page-bytes", &[PAGE_BYTES as u32]),
    ("#spare-bytes", &[META_BYTES as u32]),
    ("device-readid", &[
        u32::from_le_bytes([CHIP_ID[0], CHIP_ID[1], CHIP_ID[2], CHIP_ID[3]]),
        u32::from_le_bytes([CHIP_ID[4], CHIP_ID[5], CHIP_ID[6], CHIP_ID[7]]),
    ]),
    // No vendor-specific interleaving; 0 makes the driver panic (0x80ecd0a8).
    ("vendor-type", &[0x1_0001]),
    ("ppn-device", &[1]),
    ("ppn-spec-version", &[SPEC_VERSION]),
    ("caus-ce", &[CAUS]),
    ("cau-bits", &[CAU_BITS]),
    ("blocks-cau", &[BLOCKS]),
    ("block-bits", &[BLOCK_BITS]),
    ("mlc-pages", &[PAGES]),
    ("slc-pages", &[SLC_PAGES]),
    ("page-bits", &[PAGE_BITS]),
    ("logical-page-size", &[LOGICAL as u32]),
    ("meta-per-logical-page", &[LOGICAL_META as u32]),
    ("valid-meta-per-logical-page", &[LOGICAL_META as u32]),
    // Pages per chip enable and command. With 0 the FTL waits for ever (0x811d0ca0).
    ("max-transaction-size", &[MAX_TRANSACTION]),
];

const OK: u32 = 1;
const BLANK: u32 = 2;
const DEVICE_TIMEOUT: u32 = 0x8000_0002;
const INVALID: u32 = 0x8000_0004;
const UNIMPLEMENTED: u32 = 0x8000_0005;
const UNCORRECTABLE: u32 = 0x8000_0024;
const ERASE_FAILED: u32 = 0x8021_0000;

const PAGE_OK: u8 = 0x40;
const PAGE_FAILED: u8 = 0x41;
const PAGE_BLANK: u8 = 0x49;
const PAGE_ERASE_FAILED: u8 = 0x45;

const LIST_HEADER: u32 = 0x1c;
const LIST_ENTRY: u32 = 12;
const MAX_ENTRIES: u32 = 128;
/// Largest segment table the driver allocates is 0x4000 bytes (0x80ed0d78).
const MAX_TABLE: u32 = 0x1_0000;
const MAX_NOTES: usize = 32;
/// Programmed pages held in memory, 256 MiB of them.
const MAX_PAGES: usize = 16384;
static ONES: [u8; PAGE_BYTES] = [0xff; PAGE_BYTES];

// Store layout. A store of zeros is a blank device.
const HEADER: [u32; 8] = [
    u32::from_le_bytes(*b"PPNs"), 1, BUSES, CAUS, BLOCKS, PAGES, PAGE_BYTES as u32, META_BYTES as u32,
];
const HEADER_BYTES: usize = HEADER.len() * 4;
const STATES_AT: u64 = 4096;
const META_AT: u64 = STATES_AT + TOTAL_PAGES as u64;
const DATA_AT: u64 = (META_AT + (TOTAL_PAGES * META_BYTES) as u64).next_multiple_of(PAGE_BYTES as u64);
/// Bytes the store must span. Almost all of it stays untouched, so it has to be sparse, for example an
/// `Overlay` on `Zero(STORE_BYTES)`.
pub const STORE_BYTES: u64 = DATA_AT + TOTAL_PAGES as u64 * PAGE_BYTES as u64;

/// State of a page, one byte each in the store.
const ERASED: u8 = 0;
const DATA: u8 = 1;
const BOOT: u8 = 2;
const SPOILED: u8 = 3;

fn word(cmd: &[u8], at: usize) -> u32 { u32::from_le_bytes(std::array::from_fn(|i| cmd[at + i])) }
fn half(cmd: &[u8], at: usize) -> u16 { u16::from_le_bytes([cmd[at], cmd[at + 1]]) }
fn put(cmd: &mut [u8], at: usize, v: u32) { cmd[at..at + 4].copy_from_slice(&v.to_le_bytes()) }

/// Index of the page a row address selects.
fn locate(bus: u32, ce: u16, row: u32) -> Option<usize> {
    let page = row & (PAGES - 1);
    let block = row >> PAGE_BITS & ((1 << BLOCK_BITS) - 1);
    let cau = row >> (PAGE_BITS + BLOCK_BITS) & (CAUS - 1);
    let mode = row >> (PAGE_BITS + BLOCK_BITS + CAU_BITS);
    let pages = match mode { 0 => PAGES, 1 => SLC_PAGES, _ => return None };
    // The driver numbers the chip enables of bus 1 from 8 (0x80eccfb0).
    if bus >= BUSES || ce & 7 != 0 || block >= BLOCKS || page >= pages { return None }
    Some((((bus * CAUS + cau) * BLOCKS + block) * PAGES + page) as usize)
}

/// Walks a table of (address, length) segments.
struct Segments<'a> { ram: &'a Ram, table: u32, left: u32, at: u32, len: u32, absent: bool }
impl<'a> Segments<'a> {
    fn new(ram: &'a Ram, table: u32, bytes: u32) -> Option<Self> {
        if bytes == 0 { return Some(Self { ram, table: 0, left: 0, at: 0, len: 0, absent: true }) }
        let table = to_physical(table)?;
        if bytes > MAX_TABLE { return None }
        ram.offset(table, bytes)?;
        Some(Self { ram, table, left: bytes, at: 0, len: 0, absent: false })
    }
    /// The next contiguous piece of at most `want` bytes.
    fn piece(&mut self, want: usize) -> Option<(u32, usize)> {
        while self.len == 0 {
            self.left = self.left.checked_sub(8)?;
            self.len = self.ram.read_u32(self.table + 4)?;
            self.at = to_physical(self.ram.read_u32(self.table)?)?;
            self.table += 8;
        }
        let n = want.min(self.len as usize);
        let at = self.at;
        self.len -= n as u32;
        // Past the last address only if the piece is outside DRAM, which the access then refuses.
        self.at = at.wrapping_add(n as u32);
        Some((at, n))
    }
    #[must_use]
    fn scatter(&mut self, mut data: &[u8]) -> bool {
        while !self.absent && !data.is_empty() {
            let Some((at, n)) = self.piece(data.len()) else { return false };
            let (head, tail) = data.split_at(n);
            if !self.ram.write(at, head) { return false }
            data = tail;
        }
        true
    }
    #[must_use]
    fn gather(&mut self, mut out: &mut [u8]) -> bool {
        while !out.is_empty() {
            let Some((at, n)) = self.piece(out.len()) else { return false };
            let (head, tail) = out.split_at_mut(n);
            if !self.ram.read(at, head) { return false }
            out = tail;
        }
        true
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Operation { Read, Program, Erase }

/// What a programmed page holds; blank pages have no entry. `Data` is the data followed by the metadata.
#[derive(Clone)]
enum Page { Data(Arc<Vec<u8>>), Boot(Arc<Vec<u8>>), Spoiled }

/// A change on its way to the store.
enum Change { Program(usize, Page), Erase(usize) }
impl Change {
    /// The writes it takes, in order. The state goes last, so that an interrupted program leaves the
    /// page blank.
    fn part(&self, n: usize) -> Option<(u64, &[u8])> {
        let (page, contents, state): (usize, &[u8], &[u8]) = match self {
            Change::Program(p, Page::Data(cells)) => (*p, cells, &[DATA]),
            Change::Program(p, Page::Boot(cells)) => (*p, cells, &[BOOT]),
            Change::Program(p, Page::Spoiled) => (*p, &[], &[SPOILED]),
            Change::Erase(p) => (*p, &[], &[ERASED; PAGES as usize]),
        };
        let (data, meta) = contents.split_at(contents.len().min(PAGE_BYTES));
        let parts = [
            (DATA_AT + (page * PAGE_BYTES) as u64, data),
            (META_AT + (page * META_BYTES) as u64, meta),
            (STATES_AT + page as u64, state),
        ];
        parts.into_iter().filter(|p| !p.1.is_empty()).nth(n)
    }
}

/// Opens a store in steps, as it may have to fetch its contents first.
pub struct Opening {
    store: Arc<dyn WriteAt>,
    identified: bool,
    states: Vec<u8>,
    next: usize,
    cells: Vec<u8>,
    pages: HashMap<usize, Page>,
}
impl Opening {
    /// `store` must span `STORE_BYTES`. One that reads as zeros becomes a blank device.
    pub fn new(store: Arc<dyn WriteAt>) -> Self {
        Self { store, identified: false, states: Vec::new(), next: 0, cells: Vec::new(), pages: HashMap::new() }
    }
    /// Call until the result is not `Pending`, and not again after that.
    pub fn poll(&mut self) -> Result<Nand, IoError> {
        if !self.identified {
            if self.store.len() < STORE_BYTES { return Err(IoError::OutOfRange) }
            let expected: [u8; HEADER_BYTES] = std::array::from_fn(|i| HEADER[i / 4].to_le_bytes()[i % 4]);
            let mut header = [0; HEADER_BYTES];
            self.store.read_at(0, &mut header)?;
            if header == [0; HEADER_BYTES] {
                self.store.write_at(0, &expected)?;
            } else if header != expected {
                return Err(IoError::Corrupt("not a flash store of this geometry"));
            }
            self.identified = true;
        }
        while self.states.len() < TOTAL_PAGES {
            let mut block = [0; LOGICAL];
            self.store.read_at(STATES_AT + self.states.len() as u64, &mut block)?;
            self.states.extend_from_slice(&block);
        }
        // Blank pages cost one byte each to skip; only programmed ones are fetched.
        while let Some(skip) = self.states[self.next..].iter().position(|s| *s != ERASED) {
            self.next += skip;
            let page = self.next;
            let state = &self.states[page];
            let (len, meta) = match *state { DATA => (PAGE_BYTES, META_BYTES), BOOT => (BOOT_BYTES, 0), _ => (0, 0) };
            if self.cells.len() < len {
                let mut data = vec![0; len];
                self.store.read_at(DATA_AT + (page * PAGE_BYTES) as u64, &mut data)?;
                self.cells = data;
            }
            if meta != 0 {
                let mut bytes = [0; META_BYTES];
                self.store.read_at(META_AT + (page * META_BYTES) as u64, &mut bytes)?;
                self.cells.extend_from_slice(&bytes);
            }
            let cells = std::mem::take(&mut self.cells);
            let contents = match *state {
                DATA => Page::Data(Arc::new(cells)),
                BOOT => Page::Boot(Arc::new(cells)),
                SPOILED => Page::Spoiled,
                _ => return Err(IoError::Corrupt("flash page state")),
            };
            self.pages.insert(page, contents);
            if self.pages.len() > MAX_PAGES { return Err(IoError::Corrupt("more flash contents than fit in memory")) }
            self.next += 1;
        }
        Ok(Nand {
            store: self.store.clone(), pages: std::mem::take(&mut self.pages),
            queue: VecDeque::new(), written: 0, notes: Vec::new(),
        })
    }
}

/// The package. Everything programmed is kept in memory, because a command has to finish inside the
/// call while the store may answer `Pending`. Changes go to the store in order, as far as it takes
/// them, on every command and `flush`.
pub struct Nand {
    store: Arc<dyn WriteAt>,
    pages: HashMap<usize, Page>,
    queue: VecDeque<Change>,
    /// Parts of the first queued change that the store already has.
    written: usize,
    notes: Vec<Note>,
}

impl Nand {
    /// Unusual or refused requests, once per distinct value.
    pub fn notes(&self) -> &[Note] { &self.notes }
    fn note(&mut self, what: &'static str, value: u32) {
        let note = Note { what, value };
        if self.notes.len() < MAX_NOTES && !self.notes.contains(&note) { self.notes.push(note) }
    }

    /// Upper bound of the bytes of page contents in memory.
    pub fn resident(&self) -> usize { (self.pages.len() + self.queue.len()) * (PAGE_BYTES + META_BYTES) }

    /// Makes everything the guest was told is done durable. After `Pending`, call again.
    pub fn flush(&mut self) -> Result<(), IoError> {
        self.drain()?;
        self.store.flush()
    }
    fn drain(&mut self) -> Result<(), IoError> {
        while let Some(change) = self.queue.front() {
            while let Some((offset, bytes)) = change.part(self.written) {
                self.store.write_at(offset, bytes)?;
                self.written += 1;
            }
            self.written = 0;
            self.queue.pop_front();
        }
        Ok(())
    }
    /// False if the store is broken; the change is then dropped and the guest sees a media error.
    fn commit(&mut self, change: Change) -> bool {
        self.queue.push_back(change);
        let Err(error) = self.drain() else { return true };
        if error == IoError::Pending { return true }
        self.queue.pop_back();
        if self.queue.is_empty() { self.written = 0 }
        self.note("the store failed; changes waiting", self.queue.len() as u32);
        false
    }

    /// Page status and, for a readable page, its data and metadata.
    fn load(&self, page: Option<usize>) -> (u8, &[u8], &[u8]) {
        match page.map(|p| self.pages.get(&p)) {
            Some(Some(Page::Data(cells))) => {
                let (data, meta) = cells.split_at(PAGE_BYTES);
                (PAGE_OK, data, meta)
            }
            Some(None) => (PAGE_BLANK, &ONES, &ONES[..META_BYTES]),
            _ => (PAGE_FAILED, &ONES, &ONES[..META_BYTES]),
        }
    }

    fn program(&mut self, page: Option<usize>, contents: Page) -> u8 {
        let Some(p) = page else { return PAGE_FAILED };
        if self.pages.len() + self.queue.len() >= MAX_PAGES {
            self.note("flash contents exceed the memory for them at page", p as u32);
            return PAGE_FAILED;
        }
        let contents = if self.pages.contains_key(&p) {
            self.note("page programmed twice", p as u32);
            Page::Spoiled
        } else {
            contents
        };
        if !self.commit(Change::Program(p, contents.clone())) { return PAGE_FAILED }
        self.pages.insert(p, contents);
        PAGE_OK
    }

    /// Erases the whole block that holds `page`, whichever mode it was used in.
    fn erase(&mut self, page: Option<usize>) -> u8 {
        let Some(p) = page else { return PAGE_ERASE_FAILED };
        let first = p - p % PAGES as usize;
        let block = first..first + PAGES as usize;
        // Formatting erases every block, most of which are blank already.
        if !block.clone().any(|p| self.pages.contains_key(&p)) { return PAGE_OK }
        if !self.commit(Change::Erase(first)) { return PAGE_ERASE_FAILED }
        for p in block { self.pages.remove(&p); }
        PAGE_OK
    }

    fn configure(&mut self, cmd: &[u8]) -> u32 {
        // The driver has these from `DISK_PROPERTIES`; any other value means that the device tree
        // describes a different chip, and transfers would go wrong silently.
        let expected = [
            (0x24, PAGES), (0x2c, PAGE_BYTES as u32), (0x34, LOGICAL as u32), (0x9c, LOGICAL_META as u32),
            (0xa0, LOGICAL_META as u32), (0x90, 0),
        ];
        for (at, value) in expected {
            if word(cmd, at) != value {
                self.note("configuration field differs from the device", at as u32);
                return INVALID;
            }
        }
        if word(cmd, 0x88) == 0 {
            self.note("configuration field differs from the device", 0x88);
            return INVALID;
        }
        OK
    }

    fn single(&mut self, ram: &Ram, bus: u32, cmd: &[u8], operation: Operation) -> u32 {
        let ce = half(cmd, 0x18);
        if ce & 7 != 0 { return DEVICE_TIMEOUT }
        let address = word(cmd, 0x1c);
        if operation == Operation::Erase {
            let page = address.checked_mul(PAGES).and_then(|row| locate(bus, ce, row));
            if page.is_none() { self.note("block out of range", address) }
            return if self.erase(page) == PAGE_OK { OK } else { ERASE_FAILED };
        }
        let Some(page) = locate(bus, ce, address) else {
            self.note("row out of range", address);
            return INVALID;
        };
        let (Some(data), Some(meta)) = (to_physical(word(cmd, 0x20)), to_physical(word(cmd, 0x24))) else { return INVALID };
        if operation == Operation::Read {
            let (status, from, from_meta) = self.load(Some(page));
            if !ram.write(data, from) || !ram.write(meta, from_meta) { return INVALID }
            // The firmware reports a blank page like any other (fw 0x97b6); it reads as all ones.
            if status == PAGE_FAILED { UNCORRECTABLE } else { OK }
        } else {
            let mut cells = vec![0; PAGE_BYTES + META_BYTES];
            let (into, into_meta) = cells.split_at_mut(PAGE_BYTES);
            if !ram.read(data, into) || !ram.read(meta, into_meta) { return INVALID }
            if self.program(Some(page), Page::Data(Arc::new(cells))) == PAGE_OK { OK } else { UNCORRECTABLE }
        }
    }

    fn boot_page(&mut self, ram: &Ram, bus: u32, cmd: &[u8], operation: Operation) -> u32 {
        let ce = half(cmd, 0x18);
        if ce & 7 != 0 { return DEVICE_TIMEOUT }
        let row = word(cmd, 0x1c);
        let Some(page) = locate(bus, ce, row) else {
            self.note("row out of range", row);
            return INVALID;
        };
        let Some(buffer) = to_physical(word(cmd, 0x20)) else { return INVALID };
        if operation == Operation::Program {
            let mut cells = vec![0; BOOT_BYTES];
            if !ram.read(buffer, &mut cells) { return INVALID }
            return if self.program(Some(page), Page::Boot(Arc::new(cells))) == PAGE_OK { OK } else { UNCORRECTABLE };
        }
        let (status, from) = match self.pages.get(&page) {
            Some(Page::Boot(cells)) => (OK, &cells[..]),
            None => (BLANK, &ONES[..BOOT_BYTES]),
            Some(_) => (UNCORRECTABLE, &ONES[..BOOT_BYTES]),
        };
        if ram.write(buffer, from) { status } else { INVALID }
    }

    fn list(&mut self, ram: &Ram, bus: u32, cmd: &[u8], operation: Operation) -> u32 {
        let (Some(list), Some(mut data), Some(mut meta)) = (
            to_physical(word(cmd, 0x2c)),
            Segments::new(ram, word(cmd, 0x1c), word(cmd, 0x20)),
            Segments::new(ram, word(cmd, 0x24), word(cmd, 0x28)),
        ) else { return INVALID };
        let mut header = [0; LIST_HEADER as usize];
        if !ram.read(list, &mut header) { return INVALID }
        let count = half(&header, 8) as u32;
        let size = LIST_HEADER + count * LIST_ENTRY;
        if count == 0 || count > MAX_ENTRIES || size > word(cmd, 0x30) || ram.offset(list, size).is_none() { return INVALID }
        // Bit 1 collects raw data for failure analysis (fw 0x8c98).
        if word(&header, 4) & 2 != 0 { return UNIMPLEMENTED }
        if word(cmd, 4) & 0xc != 0 { self.note("AES requested, data kept as supplied; key type", word(cmd, 0x40)) }

        let mut all = 0;
        for i in 0..count {
            let at = list + LIST_HEADER + i * LIST_ENTRY;
            let mut entry = [0; LIST_ENTRY as usize];
            if !ram.read(at, &mut entry) { return INVALID }
            let (row, index, logical) = (word(&entry, 4), entry[8] as usize, entry[9] as usize);
            let page = if index < 2 { locate(bus, half(&header, 0xe + 6 * index), row) } else { None };
            if page.is_none() { self.note("row out of range", row) }
            if operation != Operation::Erase && !(1..=PER_PAGE).contains(&logical) { return INVALID }
            let status = match operation {
                Operation::Erase => self.erase(page),
                Operation::Program => {
                    // The chip has no partial program.
                    if logical != PER_PAGE { return INVALID }
                    let mut cells = vec![0; PAGE_BYTES + META_BYTES];
                    let (into, into_meta) = cells.split_at_mut(PAGE_BYTES);
                    if !data.gather(into) || !meta.gather(into_meta) { return INVALID }
                    self.program(page, Page::Data(Arc::new(cells)))
                }
                Operation::Read => {
                    let raw = LOGICAL + LOGICAL_META;
                    let (len, column) = (half(&entry, 0) as usize, half(&entry, 2) as usize);
                    let first = column / raw;
                    if column % raw != 0 || len != logical * raw || first + logical > PER_PAGE { return INVALID }
                    let (status, from, from_meta) = self.load(page);
                    if !data.scatter(&from[first * LOGICAL..][..logical * LOGICAL])
                        || !meta.scatter(&from_meta[first * LOGICAL_META..][..logical * LOGICAL_META]) { return INVALID }
                    status
                }
            };
            if !ram.write(at + 10, &[status]) { return INVALID }
            all |= status;
        }
        if ram.write(list + 0xc, &[all]) { OK } else { INVALID }
    }

    fn bad_blocks(&mut self, ram: &Ram, cmd: &[u8]) -> u32 {
        let (Some(list), Some(mut data)) = (to_physical(word(cmd, 0x2c)), Segments::new(ram, word(cmd, 0x1c), word(cmd, 0x20)))
        else { return INVALID };
        // No CAU has any bad block, so the row does not matter.
        let done = !data.absent && data.scatter(&[0xff; BLOCKS as usize / 8])
            && ram.write(list + 0xc, &[PAGE_OK]) && ram.write(list + 0x26, &[PAGE_OK]);
        if done { OK } else { INVALID }
    }

    fn execute(&mut self, ram: &Ram, cmd: &mut [u8; FLASH_COMMAND_SIZE]) -> u32 {
        use Operation::*;
        let (opcode, bus) = (word(cmd, 0), word(cmd, 0x10));
        if bus >= BUSES { return INVALID }
        let present = half(cmd, 0x18) & 7 == 0;
        match opcode {
            0x01 => self.configure(cmd),
            0x02 | 0x13 | 0x18 => OK,
            0x03 => self.single(ram, bus, cmd, Erase),
            0x04 => self.single(ram, bus, cmd, Read),
            0x05 => {
                let Some(at) = to_physical(word(cmd, 0x20)) else { return INVALID };
                if ram.write(at, &ONES) && ram.write(at + PAGE_BYTES as u32, &ONES[..META_BYTES]) { OK } else { INVALID }
            }
            0x06 => self.single(ram, bus, cmd, Program),
            0x0a => self.boot_page(ram, bus, cmd, Program),
            0x0b => self.boot_page(ram, bus, cmd, Read),
            0x0d => self.bad_blocks(ram, cmd),
            0x10 => self.list(ram, bus, cmd, Read),
            0x11 => self.list(ram, bus, cmd, Erase),
            0x12 => self.list(ram, bus, cmd, Program),
            0x14 => {
                let mut ids = [0; 16 * 5];
                // The IOP decodes three bits, so both halves of the table show the same chips.
                for ce in [0, 8] { ids[ce * 5..][..5].copy_from_slice(&CHIP_ID[..5]) }
                match to_physical(word(cmd, 0x18)) { Some(at) if ram.write(at, &ids) => OK, _ => INVALID }
            }
            0x16 if present => {
                cmd[0x1c..0x2c].copy_from_slice(b"emulated-ppn-1.0");
                for (at, name) in [(0x2c, b"assembly"), (0x3c, b"unique  "), (0x4c, b"hardware")] {
                    cmd[at..at + 8].copy_from_slice(name);
                    cmd[at + 8..at + 16].copy_from_slice(b"-id-bus0");
                    cmd[at + 15] = b'0' + bus as u8;
                }
                cmd[0x5c..0x64].copy_from_slice(&CHIP_ID);
                // CAUs, blocks, pages, cell bits, page size, dies, ten timings in ns, queue depths,
                // the program buffer in pages, and four delays.
                let parameters = [
                    CAUS, CAU_BITS, BLOCKS, BLOCK_BITS, PAGES, SLC_PAGES, PAGE_BITS, 1, 2,
                    (PAGE_BYTES + META_BYTES) as u32, 1,
                    25, 20, 10, 15, 100, 5, 12, 25, 10, 12,
                    MAX_TRANSACTION, MAX_TRANSACTION, MAX_TRANSACTION, MAX_TRANSACTION,
                    5, 5, 5, 5,
                ];
                for (i, v) in parameters.into_iter().enumerate() { put(cmd, 0x70 + 4 * i, v) }
                OK
            }
            0x17 if present => {
                cmd[0x20..0x30].copy_from_slice(b"emulated-die-0-0");
                cmd[0x2f] = b'0' + bus as u8;
                cmd[0x30..0x38].copy_from_slice(&CHIP_ID);
                OK
            }
            0x16 | 0x17 => DEVICE_TIMEOUT,
            0x19 => {
                cmd[0x18..0x1a].copy_from_slice(&25i16.to_le_bytes());
                OK
            }
            _ => {
                self.note("unimplemented flash opcode", opcode);
                UNIMPLEMENTED
            }
        }
    }
}

impl FlashEndpoint for Nand {
    fn command(&mut self, ctx: &Ctx, cmd: &mut [u8; FLASH_COMMAND_SIZE]) {
        // An error here stays in the queue; the next change or `flush` reports it.
        let _ = self.drain();
        let status = self.execute(ctx.ram, cmd);
        if status == INVALID { self.note("invalid parameter in flash opcode", word(cmd, 0)) }
        put(cmd, 8, status);
    }
}

/// The register blocks of `flash-controller0`, each 0x1000 bytes. Only the IOP firmware uses the first
/// six. The kernel maps the last, the delay-line control, and writes it only for a toggle-mode device
/// (0x80ed0974), which this is not.
pub const REGISTER_BASES: [u32; 7] = [
    0x3120_0000, 0x3124_0000, 0x3128_0000, 0x3130_0000, 0x3134_0000, 0x3138_0000, 0x3100_0000,
];
/// One of them. Nothing in it has an effect; an access means that something unexpected happened.
pub struct FlashRegs(Regs);
impl FlashRegs {
    pub fn new() -> Self { Self(Regs::new(0x1000)) }
    /// Offsets the guest used.
    pub fn unmodelled(&self) -> Vec<u32> { self.0.noted() }
}
impl Default for FlashRegs { fn default() -> Self { Self::new() } }
impl Device for FlashRegs {
    fn read(&mut self, _: &Ctx, offset: u32, size: Size) -> u32 {
        self.0.note(offset);
        extract(self.0.get(offset), offset, size)
    }
    fn write(&mut self, _: &Ctx, offset: u32, size: Size, value: u32) {
        self.0.note(offset);
        self.0.set(offset, merge(self.0.get(offset), offset, size, value));
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::bus::{DRAM_BASE, IrqLines};
    use super::super::super::storage::ReadAt;
    use super::*;
    use std::ops::Range;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

    const LIST: u32 = DRAM_BASE + 0x1000;
    const TABLES: u32 = DRAM_BASE + 0x3000;
    const METAS: u32 = DRAM_BASE + 0x4000;
    const BUFFER: u32 = DRAM_BASE + 0x1_0000;
    const SLC: u32 = 1 << 20;

    #[derive(Default)]
    struct Sparse { pages: Mutex<HashMap<u64, Box<[u8; 4096]>>>, busy: AtomicUsize, broken: AtomicBool }
    /// Values of `busy`: every call works, every call or every other call is `Pending`.
    const IDLE: usize = 0;
    const STUCK: usize = 1;
    const SLOW: usize = 2;
    impl Sparse {
        fn ready(&self) -> Result<(), IoError> {
            if self.broken.load(Relaxed) { return Err(IoError::Host("gone".into())) }
            let busy = self.busy.load(Relaxed);
            if busy >= SLOW { self.busy.store(busy ^ 1, Relaxed) }
            if busy == STUCK || busy == SLOW { Err(IoError::Pending) } else { Ok(()) }
        }
    }
    /// The 4 KiB blocks of a request: number, range inside the block, range inside the request.
    fn blocks(offset: u64, len: usize) -> impl Iterator<Item = (u64, Range<usize>, Range<usize>)> {
        let mut done = 0;
        std::iter::from_fn(move || {
            let at = offset + done as u64;
            let (start, from) = ((at % 4096) as usize, done);
            let n = (4096 - start).min(len - done);
            done += n;
            (n != 0).then_some((at / 4096, start..start + n, from..done))
        })
    }
    impl ReadAt for Sparse {
        fn len(&self) -> u64 { STORE_BYTES }
        fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
            self.ready()?;
            if offset + out.len() as u64 > STORE_BYTES { return Err(IoError::OutOfRange) }
            let pages = self.pages.lock().unwrap();
            for (block, inside, range) in blocks(offset, out.len()) {
                match pages.get(&block) {
                    Some(p) => out[range].copy_from_slice(&p[inside]),
                    None => out[range].fill(0),
                }
            }
            Ok(())
        }
    }
    impl WriteAt for Sparse {
        fn write_at(&self, offset: u64, data: &[u8]) -> Result<(), IoError> {
            self.ready()?;
            if offset + data.len() as u64 > STORE_BYTES { return Err(IoError::OutOfRange) }
            let mut pages = self.pages.lock().unwrap();
            for (block, inside, range) in blocks(offset, data.len()) {
                pages.entry(block).or_insert_with(|| Box::new([0; 4096]))[inside].copy_from_slice(&data[range]);
            }
            Ok(())
        }
        fn flush(&self) -> Result<(), IoError> { Ok(()) }
    }

    struct Bench { ram: Ram, irq: IrqLines, store: Arc<Sparse>, nand: Nand }
    /// One page of a list command: bus-local CE index, row, first logical page, logical pages.
    type Entry = (u8, u32, usize, usize);
    impl Bench {
        fn new() -> Self {
            let store = Arc::new(Sparse::default());
            Self { ram: Ram::new(0x10_0000), irq: IrqLines::default(), nand: open(&store).unwrap(), store }
        }
        fn run(&mut self, cmd: &mut [u8; 512]) -> u32 {
            self.nand.command(&Ctx { ram: &self.ram, irq: &self.irq, now: 0 }, cmd);
            word(cmd, 8)
        }
        fn send(&mut self, opcode: u32, bus: u32, fields: &[(usize, u32)]) -> (u32, [u8; 512]) {
            let mut cmd = [0; 512];
            put(&mut cmd, 0, opcode);
            put(&mut cmd, 0x10, bus);
            for (at, v) in fields { put(&mut cmd, *at, *v) }
            (self.run(&mut cmd), cmd)
        }
        fn fill(&self, at: u32, len: usize, seed: u8) { assert!(self.ram.write(at, &pattern(len, seed))) }
        fn bytes(&self, at: u32, len: usize) -> Vec<u8> {
            let mut out = vec![0; len];
            assert!(self.ram.read(at, &mut out));
            out
        }
        /// Data goes to `BUFFER` in segments of 0x1800 bytes, metadata to `METAS`, both contiguous,
        /// with addresses as the IOP sees them.
        fn list(&mut self, opcode: u32, bus: u32, entries: &[Entry]) -> (u32, u8, Vec<u8>) {
            let logical: usize = entries.iter().map(|e| e.3).sum();
            let mut table = Vec::new();
            for at in (0..logical * LOGICAL).step_by(0x1800) {
                table.extend_from_slice(&(BUFFER + 0x4000_0000 + at as u32).to_le_bytes());
                table.extend_from_slice(&((logical * LOGICAL - at).min(0x1800) as u32).to_le_bytes());
            }
            assert!(self.ram.write(TABLES, &table));
            assert!(self.ram.write_u32(TABLES + 0x800, METAS));
            assert!(self.ram.write_u32(TABLES + 0x804, (logical * LOGICAL_META) as u32));
            let mut list = vec![0; 0x1c];
            list[8..10].copy_from_slice(&(entries.len() as u16).to_le_bytes());
            list[10..12].copy_from_slice(&(logical as u16).to_le_bytes());
            list[0xe..0x10].copy_from_slice(&(bus as u16 * 8).to_le_bytes());
            list[0x14..0x16].copy_from_slice(&1u16.to_le_bytes());
            for (ce, row, first, count) in entries {
                list.extend_from_slice(&((count * 4112) as u16).to_le_bytes());
                list.extend_from_slice(&((first * 4112) as u16).to_le_bytes());
                list.extend_from_slice(&row.to_le_bytes());
                list.extend_from_slice(&[*ce, *count as u8, 0, 0]);
            }
            assert!(self.ram.write(LIST, &list));
            let (status, _) = self.send(opcode, bus, &[
                (0x1c, TABLES + 0x4000_0000), (0x20, table.len() as u32), (0x24, TABLES + 0x800), (0x28, 8),
                (0x2c, LIST), (0x30, 0x142c),
            ]);
            let after = self.bytes(LIST, list.len());
            (status, after[0xc], after[0x1c..].chunks(12).map(|e| e[10]).collect())
        }
        fn boot(&mut self, opcode: u32, row: u32) -> u32 { self.send(opcode, 0, &[(0x1c, row), (0x20, BUFFER)]).0 }
    }
    fn open(store: &Arc<Sparse>) -> Result<Nand, IoError> {
        let mut opening = Opening::new(store.clone());
        settle(|| opening.poll())
    }
    fn settle<T>(mut step: impl FnMut() -> Result<T, IoError>) -> Result<T, IoError> {
        for _ in 0..10_000 {
            match step() { Err(IoError::Pending) => {} done => return done }
        }
        panic!("never settles");
    }
    fn pattern(len: usize, seed: u8) -> Vec<u8> { (0..len).map(|i| (i % 251) as u8 ^ seed).collect() }
    fn row(cau: u32, block: u32, page: u32) -> u32 { page | block << 8 | cau << 19 }

    #[test]
    fn identity_matches_the_device_tree_and_what_the_driver_reads() {
        let mut b = Bench::new();
        let property = |name: &str| DISK_PROPERTIES.iter().find(|p| p.0 == name).unwrap().1;
        for bus in 0..2 {
            assert_eq!(b.send(0x14, bus, &[(0x18, BUFFER)]).0, OK);
            // The driver looks a chip up at bus * 8 + ce, five bytes each.
            let id = b.bytes(BUFFER + bus * 40, 4);
            assert_eq!(word(&id, 0), property("device-readid")[0]);

            let (status, info) = b.send(0x16, bus, &[(0x18, bus * 8)]);
            assert_eq!(status, OK);
            for (at, name) in [
                (0x70, "caus-ce"), (0x74, "cau-bits"), (0x78, "blocks-cau"), (0x7c, "block-bits"),
                (0x80, "mlc-pages"), (0x84, "slc-pages"), (0x88, "page-bits"),
            ] { assert_eq!(word(&info, at), property(name)[0], "{name}") }
            assert_eq!(word(&info, 0x94), 16448);
            assert_eq!(b.send(0x17, bus, &[(0x18, bus * 8)]).0, OK);
        }
        let bits = property("cau-bits")[0] + property("block-bits")[0] + property("page-bits")[0];
        assert_eq!(1 << bits, SLC);
        assert_eq!(b.send(0x16, 0, &[(0x18, 1)]).0, DEVICE_TIMEOUT);
    }

    #[test]
    fn a_configuration_for_another_chip_is_refused() {
        let mut b = Bench::new();
        let good = [(0x24, 256), (0x2c, 16384), (0x34, 4096), (0x88, 1), (0x9c, 16), (0xa0, 16)];
        assert_eq!(b.send(1, 1, &good).0, OK);
        let mut other = good;
        other[1].1 = 8192;
        assert_eq!(b.send(1, 1, &other).0, INVALID);
    }

    #[test]
    fn lists_scatter_data_and_metadata_and_report_blank_pages() {
        let mut b = Bench::new();
        let (first, second) = (row(1, 1055, 255), row(0, 7, 0) | SLC);
        b.fill(BUFFER, 2 * PAGE_BYTES, 0x5a);
        b.fill(METAS, 2 * META_BYTES, 0xc3);
        assert_eq!(b.list(0x12, 1, &[(0, first, 0, 4), (0, second, 0, 4)]), (OK, 0x40, vec![0x40; 2]));
        b.fill(BUFFER, 3 * PAGE_BYTES, 0);
        b.fill(METAS, 3 * META_BYTES, 0);

        // Logical pages 1 and 2 of one page, a blank page, then the last logical page of the other.
        let read = [(0, second, 1, 2), (0, row(0, 7, 1), 0, 1), (0, first, 3, 1)];
        assert_eq!(b.list(0x10, 1, &read), (OK, 0x49, vec![0x40, 0x49, 0x40]));
        let (data, meta) = (pattern(2 * PAGE_BYTES, 0x5a), pattern(2 * META_BYTES, 0xc3));
        let got = b.bytes(BUFFER, 4 * LOGICAL);
        assert!(got[..2 * LOGICAL] == data[PAGE_BYTES + LOGICAL..PAGE_BYTES + 3 * LOGICAL]);
        assert!(got[2 * LOGICAL..3 * LOGICAL].iter().all(|v| *v == 0xff));
        assert!(got[3 * LOGICAL..] == data[3 * LOGICAL..PAGE_BYTES]);
        let got = b.bytes(METAS, 4 * LOGICAL_META);
        assert_eq!(got[..32], meta[META_BYTES + 16..META_BYTES + 48]);
        assert_eq!(got[32..48], [0xff; 16]);
        assert_eq!(got[48..], meta[48..64]);
        // The other bus is a different chip.
        assert_eq!(b.list(0x10, 0, &[(0, first, 0, 4)]), (OK, 0x49, vec![0x49]));
    }

    #[test]
    fn a_page_takes_one_program_per_erase() {
        let mut b = Bench::new();
        let (page, next, other) = (row(0, 3, 5), row(0, 3, 6), row(0, 4, 5));
        b.fill(BUFFER, 3 * PAGE_BYTES, 1);
        assert_eq!(b.list(0x12, 0, &[(0, page, 0, 4), (0, next, 0, 4), (0, other, 0, 4)]).1, 0x40);
        assert_eq!(b.list(0x12, 0, &[(0, page, 0, 4)]).1, 0x40);
        assert_eq!(b.list(0x10, 0, &[(0, page, 0, 4), (0, next, 0, 4)]), (OK, 0x41, vec![0x41, 0x40]));
        assert_eq!(b.send(4, 0, &[(0x1c, page), (0x20, BUFFER), (0x24, METAS)]).0, UNCORRECTABLE);

        // An erase in SLC mode, by block number as the partition driver sends it, clears the block.
        assert_eq!(b.send(3, 0, &[(0x1c, (page | SLC) >> 8)]).0, OK);
        assert_eq!(b.list(0x10, 0, &[(0, page, 0, 4), (0, next, 0, 4), (0, other, 0, 4)]).2, [0x49, 0x49, 0x40]);
        assert_eq!(b.list(0x12, 0, &[(0, page, 0, 4)]).1, 0x40);
        assert_eq!(b.list(0x10, 0, &[(0, page, 0, 4)]).1, 0x40);
        assert_eq!(b.list(0x11, 0, &[(0, row(0, 3, 0), 0, 0), (0, row(0, 4, 0), 0, 0)]), (OK, 0x40, vec![0x40; 2]));
        assert_eq!(b.list(0x10, 0, &[(0, page, 0, 4), (0, other, 0, 4)]).2, [0x49, 0x49]);
    }

    #[test]
    fn boot_pages_share_the_blocks_and_have_their_own_format() {
        let mut b = Bench::new();
        assert_eq!(b.boot(0xb, 1), BLANK);
        b.fill(BUFFER, BOOT_BYTES, 9);
        assert_eq!(b.boot(0xa, 1), OK);
        b.fill(BUFFER, BOOT_BYTES, 0);
        assert_eq!(b.boot(0xb, 1), OK);
        assert_eq!(b.bytes(BUFFER, BOOT_BYTES), pattern(BOOT_BYTES, 9));
        assert_eq!(b.list(0x10, 0, &[(0, 1, 0, 4)]).1, 0x41);
        assert_eq!(b.list(0x12, 0, &[(0, 2, 0, 4)]).1, 0x40);
        assert_eq!(b.boot(0xb, 2), UNCORRECTABLE);
        assert_eq!(b.send(3, 0, &[]).0, OK);
        assert_eq!((b.boot(0xb, 1), b.boot(0xb, 2)), (BLANK, BLANK));
    }

    #[test]
    fn single_pages_carry_all_metadata_and_blank_ones_read_as_ones() {
        let mut b = Bench::new();
        let fields = [(0x18, 8), (0x1c, row(1, 9, 3)), (0x20, BUFFER), (0x24, METAS)];
        assert_eq!(b.send(4, 1, &fields).0, OK);
        assert!(b.bytes(BUFFER, PAGE_BYTES).iter().chain(&b.bytes(METAS, META_BYTES)).all(|v| *v == 0xff));
        b.fill(BUFFER, PAGE_BYTES, 3);
        b.fill(METAS, META_BYTES, 4);
        assert_eq!(b.send(6, 1, &fields).0, OK);
        b.fill(BUFFER, PAGE_BYTES, 0);
        b.fill(METAS, META_BYTES, 0);
        assert_eq!(b.send(4, 1, &fields).0, OK);
        assert!(b.bytes(BUFFER, PAGE_BYTES) == pattern(PAGE_BYTES, 3));
        assert_eq!(b.bytes(METAS, META_BYTES), pattern(META_BYTES, 4));
    }

    #[test]
    fn every_factory_block_is_good() {
        let mut b = Bench::new();
        b.fill(BUFFER, 200, 0);
        assert_eq!(b.list(0x0d, 0, &[(0, row(1, 0, 0), 0, 4)]), (OK, 0x40, vec![0x40]));
        let got = b.bytes(BUFFER, 133);
        assert!(got[..132].iter().all(|v| *v == 0xff));
        assert_ne!(got[132], 0xff);
    }

    #[test]
    fn contents_and_page_states_survive_a_reopen() {
        let mut b = Bench::new();
        let page = row(1, 500, 17);
        b.fill(BUFFER, PAGE_BYTES, 0x21);
        b.fill(METAS, META_BYTES, 0x42);
        assert_eq!(b.list(0x12, 1, &[(0, page, 0, 4)]).1, 0x40);
        assert_eq!(b.boot(0xa, 0), OK);
        assert_eq!(b.list(0x12, 0, &[(0, row(0, 2, 0), 0, 4)]).1, 0x40);
        assert_eq!(b.send(3, 0, &[(0x1c, 2)]).0, OK);

        b.store.busy.store(SLOW, Relaxed);
        b.nand = open(&b.store).unwrap();
        b.fill(BUFFER, PAGE_BYTES, 0);
        b.fill(METAS, META_BYTES, 0);
        assert_eq!(b.list(0x10, 1, &[(0, page, 0, 4)]).1, 0x40);
        assert!(b.bytes(BUFFER, PAGE_BYTES) == pattern(PAGE_BYTES, 0x21));
        assert_eq!(b.bytes(METAS, META_BYTES), pattern(META_BYTES, 0x42));
        assert_eq!(b.boot(0xb, 0), OK);
        assert_eq!(b.list(0x10, 0, &[(0, row(0, 2, 0), 0, 4)]).1, 0x49);
    }

    #[test]
    fn a_busy_store_delays_changes_but_neither_commands_nor_their_order() {
        let mut b = Bench::new();
        b.store.busy.store(STUCK, Relaxed);
        for seed in 1..4 {
            b.fill(BUFFER, PAGE_BYTES, seed);
            assert_eq!(b.send(3, 0, &[]).0, OK);
            assert_eq!(b.list(0x12, 0, &[(0, seed as u32, 0, 4)]).1, 0x40);
        }
        assert_eq!(b.list(0x10, 0, &[(0, 2, 0, 4), (0, 3, 0, 4)]).2, [0x49, 0x40]);
        assert_eq!(b.nand.flush(), Err(IoError::Pending));
        assert_eq!(b.store.pages.lock().unwrap().len(), 1, "only the header is stored");

        b.store.busy.store(SLOW, Relaxed);
        settle(|| b.nand.flush()).unwrap();
        b.nand = open(&b.store).unwrap();
        b.fill(BUFFER, PAGE_BYTES, 0);
        assert_eq!(b.list(0x10, 0, &[(0, 3, 0, 4)]).1, 0x40);
        assert!(b.bytes(BUFFER, PAGE_BYTES) == pattern(PAGE_BYTES, 3));
        assert_eq!(b.list(0x10, 0, &[(0, 1, 0, 4), (0, 2, 0, 4)]).2, [0x49, 0x49]);
        b.store.busy.store(IDLE, Relaxed);
    }

    #[test]
    fn a_foreign_store_is_refused() {
        let store = Arc::new(Sparse::default());
        store.write_at(0, b"something else").unwrap();
        assert!(matches!(open(&store), Err(IoError::Corrupt(_))));
    }

    #[test]
    fn a_failing_store_is_a_media_error() {
        let mut b = Bench::new();
        assert_eq!(b.list(0x12, 0, &[(0, 0, 0, 4)]).1, 0x40);
        b.store.broken.store(true, Relaxed);
        assert_eq!(b.list(0x12, 0, &[(0, 1, 0, 4)]).1, 0x41);
        assert_eq!(b.send(3, 0, &[]).0, ERASE_FAILED);
        assert!(!b.nand.notes().is_empty());
        b.store.broken.store(false, Relaxed);
        b.nand = open(&b.store).unwrap();
        assert_eq!(b.list(0x10, 0, &[(0, 0, 0, 4), (0, 1, 0, 4)]).2, [0x40, 0x49]);
    }

    #[test]
    fn addresses_outside_the_package_fail_without_touching_it() {
        let mut b = Bench::new();
        for bad in [row(0, 1056, 0), row(1, 2047, 0), row(0, 0, 128) | SLC, 1 << 21, u32::MAX] {
            assert_eq!(b.list(0x12, 0, &[(0, bad, 0, 4)]).1, 0x41, "{bad:#x}");
            assert_eq!(b.list(0x10, 0, &[(0, bad, 0, 4)]).1, 0x41, "{bad:#x}");
            assert_eq!(b.send(4, 0, &[(0x1c, bad), (0x20, BUFFER), (0x24, METAS)]).0, INVALID);
            assert_eq!(b.boot(0xa, bad), INVALID);
        }
        assert_eq!(b.list(0x11, 0, &[(0, row(0, 1056, 0), 0, 0)]).1, 0x45);
        assert_eq!(b.send(3, 0, &[(0x1c, 1056)]).0, ERASE_FAILED);
        assert_eq!(b.send(3, 0, &[(0x1c, u32::MAX)]).0, ERASE_FAILED);
        // CE index 1 names chip enable 1, which is not there; index 9 does not exist.
        assert_eq!(b.list(0x10, 0, &[(1, 0, 0, 4), (9, 0, 0, 4)]).2, [0x41, 0x41]);
        assert_eq!(b.send(4, 2, &[(0x20, BUFFER), (0x24, METAS)]).0, INVALID);
        assert_eq!(b.store.pages.lock().unwrap().len(), 1, "only the header exists");
        assert!(!b.nand.notes().is_empty());
    }

    #[test]
    fn malformed_commands_get_an_error_and_never_panic() {
        let mut b = Bench::new();
        assert_eq!(b.list(0x12, 0, &[(0, 0, 0, 4)]).0, OK);
        for opcode in 0..0x40 {
            for value in [0, 1, 7, DRAM_BASE, DRAM_BASE + 0xf_fffc, 0xbfff_ffff, 0xc000_0004, u32::MAX] {
                let mut cmd = [0; 512];
                for field in cmd.chunks_mut(4).skip(1) { field.copy_from_slice(&value.to_le_bytes()) }
                put(&mut cmd, 0, opcode);
                put(&mut cmd, 0x10, 0);
                assert_ne!(b.run(&mut cmd), 0, "opcode {opcode:#x} with {value:#x}");
            }
        }
        // Transfers that run out of segments, and segments that leave DRAM.
        assert_eq!(b.list(0x10, 0, &[(0, 0, 0, 4)]).0, OK);
        let mut fields = [(0x1c, TABLES), (0x20, 8), (0x24, TABLES + 0x800), (0x28, 8), (0x2c, LIST), (0x30, 0x142c)];
        assert_eq!(b.send(0x10, 0, &fields).0, INVALID);
        fields[1].1 = 24;
        assert_eq!(b.send(0x10, 0, &fields).0, OK);
        assert!(b.ram.write_u32(TABLES + 8, DRAM_BASE + 0xf_f000));
        assert_eq!(b.send(0x10, 0, &fields).0, INVALID);
        fields[5].1 = 0x20;
        assert_eq!(b.send(0x10, 0, &fields).0, INVALID);
        assert_eq!(b.send(0x33, 0, &[]).0, UNIMPLEMENTED);
    }

    #[test]
    fn controller_registers_read_back_and_are_recorded() {
        let b = Bench::new();
        let ctx = Ctx { ram: &b.ram, irq: &b.irq, now: 0 };
        let mut regs = FlashRegs::new();
        regs.write(&ctx, 0x10, Size::Word, 0x1234_5678);
        assert_eq!(regs.read(&ctx, 0x12, Size::Half), 0x1234);
        assert_eq!(regs.unmodelled(), [0x10]);
    }
}
