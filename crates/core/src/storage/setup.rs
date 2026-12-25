//! From a restore image and the saved data to a bootable machine's disks and kernel. The command line
//! and the browser both use this; what differs between them is behind `Host`.
//!
//! The changes that make the image bootable (`prepare`) are made once per overlay. Records in the plan
//! log say how far that got, so that an interrupted first run is started afresh and an interrupted
//! update of used volumes is noticed.
use super::gpt::{Gpt, SubRange};
use super::overlay::{CompositeDisk, DISK_BYTES, Layout, LogHost, Opening, Overlay, Room, SYSTEM_ROOM, Zero};
use super::prepare::{self, GuestFile, Options, TrustPlan, prepare};
use super::udif::Udif;
use super::zip::{Deflated, Member, Zip, crc32};
use super::{IoError, ReadAt, WriteAt};
use crate::boot;
use crate::dev::nand;
use crate::firmware::{devicetree::Node, img3, patches};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

// Names in the restore image of 14G61, as its BuildManifest.plist lists them for n42ap.
const KERNEL: &str = "kernelcache.release.iphone5";
const DEVICE_TREE: &str = "Firmware/all_flash/DeviceTree.n42ap.img3";
const ROOT_IMAGE: &str = "058-74968-065.dmg";
const RAMDISKS: [&str; 2] = ["058-75249-065.dmg", "058-75393-065.dmg"];
/// Largest file that is read into memory.
const MAX_MEMBER: usize = 64 << 20;
const MAX_INDEX: u64 = 128 << 20;
const MAX_PLAN: u64 = 1 << 20;
/// Ties the flash log to its blank base.
const FLASH_ID: u64 = 0x6e34_326e_616e_6401;
/// Unit in which logs are read and written.
const PIECE: usize = 1 << 17;
/// Output bytes that are indexed between two progress reports.
const INDEX_STEP: u64 = 8 << 20;
/// Increase it when `prepare` does something else for the same guest files.
const PREPARATION: u32 = 5;
/// The same for what it does only with Cydia, so that other phones are not prepared again.
const CYDIA_PREPARATION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step { Reading, Indexing, Preparing }

/// What the preparation needs from the thread it runs on, which may block.
pub trait Host: Sync {
    /// Taken before an attempt; `wait` returns at once if something has finished since.
    fn ticket(&self) -> u32 { 0 }
    /// Sleeps until an operation that was `Pending` may be over.
    fn wait(&self, ticket: u32);
    /// Asks for the preparation to end as soon as that does no damage.
    fn stopping(&self) -> bool { false }
    fn progress(&self, step: Step, thousandths: u32);
    fn note(&self, line: &str);
}

/// Where the saved data is kept. Each starts out empty.
pub struct Logs {
    pub disk: Arc<dyn LogHost>, pub flash: Arc<dyn LogHost>,
    /// Restart points of the compressed system image, and the state of the preparation.
    pub index: Arc<dyn LogHost>, pub plan: Arc<dyn LogHost>,
}
/// Programs built from guest/, if there are any.
#[derive(Clone, Copy, Default)]
pub struct GuestFiles<'a> {
    pub first_boot: Option<&'a [u8]>,
    pub opengles: Option<&'a [u8]>,
    /// Optional uncompressed ustar archive of Cydia and its packages.
    pub cydia: Option<&'a [u8]>,
    /// Marks the emulated phone as activated in the overlay; see `prepare::Options::activated`.
    pub activated: bool,
    /// See `prepare::Options::timezone`. Not a reason to prepare a phone again.
    pub timezone: Option<&'a str>,
}

pub struct Opened {
    /// Decompressed and ready for `boot::load`.
    pub kernel: Vec<u8>,
    pub tree: Node,
    pub disk: Arc<Overlay>,
    pub layout: Layout,
    pub flash: Arc<Overlay>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SetupError {
    /// `Host::stopping` asked for it.
    Stopped,
    /// The restore image cannot be used.
    Image(String),
    /// The saved data cannot be used; erasing it helps.
    Saved(String),
    /// Reading or writing failed.
    Storage(String),
}
impl std::fmt::Display for SetupError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Self::Stopped => f.write_str("stopped"),
            Self::Image(why) => write!(f, "The restore image cannot be used: {why}."),
            Self::Saved(why) => write!(f, "The saved data cannot be used: {why}."),
            Self::Storage(why) => write!(f, "Storage failed: {why}."),
        }
    }
}
impl std::error::Error for SetupError {}
fn of_image(e: IoError) -> SetupError {
    match e {
        IoError::Corrupt(why) => SetupError::Image(why.into()),
        IoError::OutOfRange => SetupError::Image("it ends too early".into()),
        other => of_storage(other),
    }
}
fn of_saved(e: IoError) -> SetupError {
    match e {
        IoError::Corrupt(why) => SetupError::Saved(why.into()),
        IoError::OutOfRange => SetupError::Saved("it ends too early".into()),
        other => of_storage(other),
    }
}
fn of_storage(e: IoError) -> SetupError {
    match e { IoError::Host(why) => SetupError::Storage(why), other => SetupError::Storage(format!("{other:?}")) }
}

type Result<T, E = SetupError> = std::result::Result<T, E>;

/// Repeats `attempt` until it is no longer `Pending`.
fn finish<T>(host: &dyn Host, to: fn(IoError) -> SetupError, mut attempt: impl FnMut() -> Result<T, IoError>) -> Result<T> {
    loop {
        let ticket = host.ticket();
        match attempt() {
            Err(IoError::Pending) if host.stopping() => return Err(SetupError::Stopped),
            Err(IoError::Pending) => host.wait(ticket),
            done => return done.map_err(to),
        }
    }
}

/// A disk for code that cannot handle `Pending`.
struct Patient<'a, D: ?Sized> {
    host: &'a dyn Host, disk: Arc<D>,
    /// Set while a half-done change would do damage: then a request to stop has to wait.
    committing: &'a AtomicBool,
    stopped: &'a AtomicBool,
}
impl<D: ?Sized + Send + Sync> Patient<'_, D> {
    fn run(&self, mut attempt: impl FnMut() -> Result<(), IoError>) -> Result<(), IoError> {
        loop {
            let ticket = self.host.ticket();
            match attempt() {
                Err(IoError::Pending) if self.host.stopping() && !self.committing.load(Relaxed) => {
                    self.stopped.store(true, Relaxed);
                    return Err(IoError::Host("stopped".into()));
                }
                Err(IoError::Pending) => self.host.wait(ticket),
                done => return done,
            }
        }
    }
}
impl<D: ReadAt + ?Sized> ReadAt for Patient<'_, D> {
    fn len(&self) -> u64 { self.disk.len() }
    // In pieces: after `Pending` a compressed base may decode a long read again from its start, and with
    // a small cache below it would never get to the end.
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        for (i, piece) in out.chunks_mut(PIECE).enumerate() {
            let at = offset.checked_add((i * PIECE) as u64).ok_or(IoError::OutOfRange)?;
            self.run(|| self.disk.read_at(at, piece))?;
        }
        Ok(())
    }
}
impl<D: WriteAt + ?Sized> WriteAt for Patient<'_, D> {
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<(), IoError> { self.run(|| self.disk.write_at(offset, data)) }
    fn flush(&self) -> Result<(), IoError> { self.run(|| self.disk.flush()) }
}

struct Bytes(Vec<u8>);
impl ReadAt for Bytes {
    fn len(&self) -> u64 { self.0.len() as u64 }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), IoError> {
        let from = usize::try_from(offset).ok().and_then(|o| self.0.get(o..)?.get(..out.len())).ok_or(IoError::OutOfRange)?;
        out.copy_from_slice(from);
        Ok(())
    }
}

fn read_log(host: &dyn Host, log: &dyn LogHost, limit: u64) -> Result<Vec<u8>> {
    let len = log.len();
    if len > limit { return Err(SetupError::Saved("a file is too large".into())) }
    let mut out = vec![0; len as usize];
    for (i, piece) in out.chunks_mut(PIECE).enumerate() {
        finish(host, of_saved, || log.read_at((i * PIECE) as u64, piece))?;
    }
    Ok(out)
}
fn append(host: &dyn Host, log: &dyn LogHost, data: &[u8]) -> Result<()> {
    for piece in data.chunks(PIECE) { finish(host, of_storage, || log.append(piece))? }
    finish(host, of_storage, || log.flush())
}

fn member(host: &dyn Host, zip: &Zip, name: &str) -> Result<Member> {
    let entry = zip.find(name).ok_or_else(|| SetupError::Image(format!("it has no {name}, so it is not iOS 10.3.4 (14G61) for this device")))?;
    finish(host, of_image, || zip.open_entry(entry))
}
/// Like `Member::read_all`, but a step at a time: with a small cache below, a read of many megabytes
/// that starts over after every `Pending` never ends.
fn read_member(host: &dyn Host, zip: &Zip, name: &str) -> Result<Vec<u8>> {
    let member = member(host, zip, name)?;
    if member.len() > MAX_MEMBER as u64 { return Err(SetupError::Image(format!("{name} is too large"))) }
    if let Member::Deflated(d) = &member {
        while !finish(host, of_image, || d.build_index(INDEX_STEP))? {}
    }
    let mut out = vec![0; member.len() as usize];
    for (i, piece) in out.chunks_mut(PIECE).enumerate() {
        finish(host, of_image, || member.read_at((i * PIECE) as u64, piece))?;
    }
    match member {
        Member::Stored { crc32: want, .. } if crc32(0, &out) != want => Err(SetupError::Image(format!("{name} is damaged"))),
        _ => Ok(out),
    }
}

/// Restores the restart points of `image`, or finds them in one pass over it and saves them.
fn open_index(host: &dyn Host, image: &Deflated, log: &dyn LogHost) -> Result<()> {
    if log.len() != 0 {
        if log.len() <= MAX_INDEX && image.load_index(&read_log(host, log, MAX_INDEX)?).is_ok() { return Ok(()) }
        host.note("the saved index of the system image does not fit; building it again");
        finish(host, of_storage, || log.truncate(0))?;
    }
    host.progress(Step::Indexing, 0);
    while !finish(host, of_image, || image.build_index(INDEX_STEP))? {
        host.progress(Step::Indexing, (image.indexed() * 1000 / image.len().max(1)) as u32);
        if host.stopping() { return Err(SetupError::Stopped) }
    }
    append(host, log, &image.save_index().unwrap_or_default())
}

fn open_overlay(host: &dyn Host, base: Arc<dyn ReadAt>, id: u64, room: Room, log: &Arc<dyn LogHost>) -> Result<Arc<Overlay>> {
    let mut opening = Opening::new(base, id, log.clone()).with_room(room);
    finish(host, of_saved, || opening.poll()).map(Arc::new)
}

/// The user's system volume with an empty data volume behind it.
fn open_base(host: &dyn Host, zip: &Zip, index: &dyn LogHost) -> Result<CompositeDisk> {
    let member = member(host, zip, ROOT_IMAGE)?;
    if let Member::Deflated(image) = &member { open_index(host, image, index)? }
    host.progress(Step::Reading, 0);
    let member: Arc<dyn ReadAt> = Arc::new(member);
    let image: Arc<dyn ReadAt> = Arc::new(finish(host, of_image, || Udif::open(member.clone()))?);
    let table = finish(host, of_image, || Gpt::read(&*image))?;
    let system = finish(host, of_image, || table.find_hfsx(&*image))?;
    let volume: Arc<dyn ReadAt> = Arc::new(SubRange::new(image.clone(), system.start, system.len).map_err(of_image)?);
    finish(host, of_image, || CompositeDisk::new(volume.clone(), DISK_BYTES, SYSTEM_ROOM))
}

/// How far the preparation of the overlay got.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum State {
    /// The first one is being written. The guest has never run, so nothing is lost by starting over.
    First = 1,
    /// Volumes that the guest has used are being changed. The record holds the length of the disk's log
    /// before that. The log only grows, so cutting it there brings the volumes back as they were.
    Again = 2,
    /// The record holds the `TrustPlan`. Its key says for which files and settings that is complete.
    Done = 3,
}
/// Key of a preparation that left something out, for example because the guest had not shut its volume
/// down. The plan is valid, but the next start prepares again.
const INCOMPLETE: u32 = 0;
/// Records: magic, CRC-32 of what follows, state, key, body length, body. The last good one counts.
const RECORD: &[u8; 8] = b"n42setup";
const RECORD_HEAD: usize = 24;
fn record(state: State, key: u32, body: &[u8]) -> Vec<u8> {
    let mut rest = Vec::with_capacity(12 + body.len());
    for v in [state as u32, key, body.len() as u32] { rest.extend(v.to_le_bytes()) }
    rest.extend(body);
    [&RECORD[..], &crc32(0, &rest).to_le_bytes(), &rest].concat()
}
type Record<'a> = (State, u32, &'a [u8]);
/// The last record, the last one that says `Done`, and where the last one ends. What an interrupted
/// write left behind is skipped, also if an earlier version went on writing after it.
fn last_records(log: &[u8]) -> (Option<Record<'_>>, Option<Record<'_>>, usize) {
    let (mut last, mut done, mut end, mut at) = (None, None, 0, 0);
    while let Some(next) = log[at..].windows(RECORD.len()).position(|w| w == RECORD) {
        at += next;
        let Some((record, len)) = read_record(&log[at..]) else { at += 1; continue };
        at += len;
        (last, end) = (Some(record), at);
        if record.0 == State::Done { done = last }
    }
    (last, done, end)
}
fn read_record(log: &[u8]) -> Option<(Record<'_>, usize)> {
    let (head, rest) = log.split_at_checked(RECORD_HEAD)?;
    let word = |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
    let body = rest.get(..word(20) as usize)?;
    if crc32(crc32(0, &head[12..]), body) != word(8) { return None }
    let state = match word(12) { 1 => State::First, 2 => State::Again, 3 => State::Done, _ => return None };
    Some(((state, word(16), body), RECORD_HEAD + body.len()))
}
/// Identifies what a preparation puts on the volumes. `writable` is about the system volume.
fn key_of(files: &GuestFiles, writable: bool) -> u32 {
    let programs = [files.first_boot, files.opengles].map(Option::unwrap_or_default);
    let labels = prepare::DISABLED.iter().map(|label| label.as_bytes());
    let mut key = programs.into_iter().chain(labels).fold(crc32(0, &PREPARATION.to_le_bytes()), |crc, data| {
        crc32(crc32(crc, &(data.len() as u64).to_le_bytes()), data)
    });
    // Volumes prepared before there were these options keep their key.
    if let Some(cydia) = files.cydia { key = crc32(crc32(crc32(key, b"cydia"), &CYDIA_PREPARATION.to_le_bytes()), cydia) }
    if writable { key = crc32(key, b"writable") }
    if files.activated { key = crc32(key, b"activated") }
    if key == INCOMPLETE { 1 } else { key }
}

/// Opens everything a boot needs. `uuid` is random and names a new data volume; `now` is Unix time.
pub fn open(
    image: Arc<dyn ReadAt>, logs: &Logs, files: &GuestFiles, uuid: [u8; 8], now: u32, host: &dyn Host,
) -> Result<Opened> {
    host.progress(Step::Reading, 0);
    let zip = finish(host, of_image, || Zip::open(image.clone()))?;
    let firmware = |e: crate::firmware::Error| SetupError::Image(e.0.into());
    let mut kernel = boot::unpack_kernel(&read_member(host, &zip, KERNEL)?).map_err(firmware)?;
    let tree = boot::unpack_device_tree(&read_member(host, &zip, DEVICE_TREE)?).map_err(firmware)?;
    let base = open_base(host, &zip, &*logs.index)?;
    let (id, layout, room) = (base.id(), base.layout(), base.room());

    let records = read_log(host, &*logs.plan, MAX_PLAN)?;
    let (last, done, end) = last_records(&records);
    if end < records.len() { finish(host, of_storage, || logs.plan.truncate(end as u64))? }
    let saved = match last {
        Some((State::Again, _, start)) if start.len() == 8 => {
            let start = u64::from_le_bytes(std::array::from_fn(|i| start[i]));
            host.note("the last change to the volumes was interrupted; going back to the state before it");
            if logs.disk.len() > start { finish(host, of_storage, || logs.disk.truncate(start))? }
            finish(host, of_storage, || logs.disk.flush())?;
            // From here on the guest may write, and that must not be cut off the next time.
            let (state, key, body) = done.unwrap_or((State::Again, INCOMPLETE, &[]));
            append(host, &*logs.plan, &record(state, key, body))?;
            done
        }
        last => last,
    };
    // Overlays from before there was a plan log can be prepared like any other used one.
    let used = logs.disk.len() != 0 && !matches!(saved, Some((State::First, ..)));
    match saved {
        None if used => host.note("the saved data was never prepared; doing it now"),
        None => append(host, &*logs.plan, &record(State::First, 0, &[]))?,
        Some((State::First, ..)) => {
            if logs.disk.len() != 0 { host.note("the first preparation was interrupted; starting it afresh") }
            finish(host, of_storage, || logs.disk.truncate(0))?;
        }
        Some(_) => {}
    }
    let disk = open_overlay(host, Arc::new(base), id, room, &logs.disk)?;
    let flash = open_overlay(host, Arc::new(Zero(nand::STORE_BYTES)), FLASH_ID, Room::default(), &logs.flash)?;

    // An unpatched kernel refuses to mount the system volume for writing, and the guest does not start.
    let writable = files.cydia.is_some() && match patches::apply(&mut kernel) {
        Ok(()) => true,
        Err(why) => { host.note(&format!("the kernel stays as it is and the system volume read-only: {why}")); false }
    };
    let key = key_of(files, writable);
    let plan = match saved {
        Some((State::Done, made_for, plan)) if made_for == key => TrustPlan::from_bytes(plan).map_err(of_saved)?,
        _ => {
            let options = Options {
                disk: 0, files: &guest_files(files), disabled: &prepare::DISABLED, uuid, now, protected: true, activated: files.activated, timezone: files.timezone, cydia: files.cydia, writable,
            };
            match change_volumes(host, &zip, &disk, layout, &kernel, &options, &*logs.plan, logs.disk.len(), key, used) {
                Err(Change::Refused(why)) => match saved {
                    // The guest was not shut down, for example. What is there still works as it did.
                    Some((State::Done, _, plan)) => {
                        host.note(&format!("the guest keeps its old programs, because its volumes cannot be changed now: {why:?}"));
                        if !writable && saved_writable(host, &disk, layout, now)? {
                            host.note("the system volume is still set to be written to, so the kernel is patched for it");
                            patches::apply(&mut kernel).map_err(SetupError::Saved)?;
                        }
                        TrustPlan::from_bytes(plan).map_err(of_saved)?
                    }
                    _ if used => return Err(of_saved(why)),
                    _ => return Err(of_image(why)),
                },
                Err(Change::Failed(error)) => return Err(error),
                Ok(plan) => plan,
            }
        }
    };
    plan.apply(&mut kernel).map_err(of_saved)?;
    Ok(Opened { kernel, tree, disk, layout, flash })
}

/// Whether the saved system volume is one that only a patched kernel mounts.
fn saved_writable(host: &dyn Host, disk: &Arc<Overlay>, l: Layout, now: u32) -> Result<bool> {
    let (committing, stopped) = (AtomicBool::new(false), AtomicBool::new(false));
    let system = Arc::new(SubRange::new(disk.clone(), l.system_start, l.system_len).map_err(of_saved)?);
    prepare::root_is_writable(Arc::new(Patient { host, disk: system, committing: &committing, stopped: &stopped }), now)
        .map_err(|e| if stopped.load(Relaxed) { SetupError::Stopped } else { of_saved(e) })
}

fn guest_files<'a>(files: &GuestFiles<'a>) -> Vec<GuestFile<'a>> {
    files.first_boot.map(GuestFile::first_boot).into_iter().chain(files.opengles.map(GuestFile::opengles)).collect()
}

enum Change {
    /// Nothing was written.
    Refused(IoError),
    Failed(SetupError),
}
impl From<SetupError> for Change { fn from(e: SetupError) -> Self { Self::Failed(e) } }

fn change_volumes(
    host: &dyn Host, zip: &Zip, disk: &Arc<Overlay>, l: Layout, kernel: &[u8], options: &Options, log: &dyn LogHost, log_len: u64, key: u32, used: bool,
) -> Result<TrustPlan, Change> {
    host.progress(Step::Preparing, 0);
    let mut ramdisks: Vec<Arc<dyn ReadAt>> = Vec::new();
    for name in RAMDISKS {
        let file = read_member(host, zip, name)?;
        let data = img3::data(&file).map_err(|e| SetupError::Image(e.0.into()))?;
        ramdisks.push(Arc::new(Bytes(data.to_vec())));
    }
    let (committing, stopped) = (AtomicBool::new(false), AtomicBool::new(false));
    let part = |start, len| {
        let disk = Arc::new(SubRange::new(disk.clone(), start, len).map_err(Change::Refused)?);
        Ok::<_, Change>(Arc::new(Patient { host, disk, committing: &committing, stopped: &stopped }))
    };
    let (system, data) = (part(l.system_start, l.system_len)?, part(l.data_start, l.data_len)?);
    let mut prepared = prepare(system, data, kernel, &ramdisks, options)
        .map_err(|e| if stopped.load(Relaxed) { Change::Failed(SetupError::Stopped) } else { Change::Refused(e) })?;
    for change in &prepared.changes { host.note(&format!("prepared {change}")) }
    for note in &prepared.notes { host.note(note) }

    if used { append(host, log, &record(State::Again, key, &log_len.to_le_bytes()))? }
    committing.store(true, Relaxed);
    prepared.commit().map_err(of_storage)?;
    Patient { host, disk: disk.clone(), committing: &committing, stopped: &stopped }.flush().map_err(of_storage)?;
    let made_for = if prepared.notes.is_empty() { key } else { INCOMPLETE };
    append(host, log, &record(State::Done, made_for, &prepared.trust.to_bytes()))?;
    Ok(prepared.trust)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_last_complete_record_counts() {
        let first = record(State::First, 0, &[]);
        let done = record(State::Done, 7, b"plan");
        let plan = (State::Done, 7, &b"plan"[..]);
        let mut log = [first.clone(), done].concat();
        assert_eq!(last_records(&log), (Some(plan), Some(plan), log.len()));
        let (whole, again) = (log.len(), record(State::Again, 8, &5u64.to_le_bytes()));
        log.extend(&again[..again.len() - 1]);
        assert_eq!(last_records(&log), (Some(plan), Some(plan), whole), "a torn record does not count");
        log.extend(&again);
        assert_eq!(last_records(&log), (Some((State::Again, 8, &5u64.to_le_bytes()[..])), Some(plan), log.len()), "but the ones after it do");
        log.truncate(whole);
        log[first.len() + RECORD_HEAD] ^= 1;
        assert_eq!(last_records(&log), (Some((State::First, 0, &[][..])), None, first.len()));
    }
    #[test]
    fn only_phones_with_cydia_follow_its_version() {
        let key = |cydia| key_of(&GuestFiles { cydia, ..Default::default() }, false);
        let labels = prepare::DISABLED.iter().map(|l| l.as_bytes());
        let plain = [&[][..], &[]].into_iter().chain(labels).fold(crc32(0, &5u32.to_le_bytes()), |c, d| crc32(crc32(c, &(d.len() as u64).to_le_bytes()), d));
        assert_eq!(key(None), plain, "as in the versions before");
        assert_ne!(key(Some(&b"archive"[..])), crc32(crc32(plain, b"cydia"), b"archive"));
    }

    #[derive(Default)]
    struct Memory(std::sync::Mutex<Vec<u8>>);
    impl LogHost for Memory {
        fn len(&self) -> u64 { self.0.lock().unwrap().len() as u64 }
        fn read_at(&self, at: u64, out: &mut [u8]) -> Result<(), IoError> {
            out.copy_from_slice(self.0.lock().unwrap().get(at as usize..at as usize + out.len()).ok_or(IoError::OutOfRange)?);
            Ok(())
        }
        fn append(&self, data: &[u8]) -> Result<(), IoError> { self.0.lock().unwrap().extend(data); Ok(()) }
        fn truncate(&self, len: u64) -> Result<(), IoError> { self.0.lock().unwrap().truncate(len as usize); Ok(()) }
        fn flush(&self) -> Result<(), IoError> { Ok(()) }
    }
    #[derive(Default)]
    struct Notes(std::sync::Mutex<Vec<String>>);
    impl Host for Notes {
        fn wait(&self, _: u32) {}
        fn progress(&self, _: Step, _: u32) {}
        fn note(&self, line: &str) { self.0.lock().unwrap().push(line.into()) }
    }

    /// `N42_IPSW=... N42_CYDIA=web/pkg/guest/Cydia.tar cargo test --release -p n42-core cydia_comes_and_goes -- --ignored`
    #[test]
    #[ignore = "needs the user's restore image in N42_IPSW and the archive in N42_CYDIA"]
    fn cydia_comes_and_goes_on_one_saved_phone() {
        let read = |name: &str| std::fs::read(std::env::var(name).expect(name)).unwrap();
        let (image, cydia) = (Arc::new(Bytes(read("N42_IPSW"))), read("N42_CYDIA"));
        let plan = Arc::<Memory>::default();
        let saved = Logs { disk: Arc::<Memory>::default(), flash: Arc::<Memory>::default(), index: Arc::<Memory>::default(), plan: plan.clone() };
        let start = |logs: &Logs, cydia: Option<&[u8]>| {
            let host = Notes::default();
            let o = open(image.clone(), logs, &GuestFiles { cydia, ..Default::default() }, *b"abcdefgh", 1_700_000_000, &host).unwrap();
            let writable = saved_writable(&host, &o.disk, o.layout, 1_700_000_000).unwrap();
            let original = patches::apply(&mut o.kernel.clone()).is_ok();
            o.disk.flush().unwrap();
            (o.kernel, original, writable, host.0.into_inner().unwrap())
        };
        // The trust cache lists the programs that are on the disk, so it is compared separately.
        let rest = |mut kernel: Vec<u8>| { prepare::clear_trust_cache(&mut kernel); kernel };
        let zip = Zip::open(image.clone()).unwrap();
        let shipped = rest(boot::unpack_kernel(&read_member(&Notes::default(), &zip, KERNEL).unwrap()).unwrap());
        let (never, original, writable, _) = start(&saved, None);
        assert!(original && !writable && rest(never) == shipped);
        let trust = TrustPlan::from_bytes(last_records(&plan.0.lock().unwrap()).0.unwrap().2).unwrap();
        assert_eq!(trust.add.len(), 1, "without Cydia only the changed libraries' cache is trusted in addition");
        for _ in 0..2 {
            let (_, original, writable, notes) = start(&saved, Some(&cydia));
            assert!(!original && writable && !notes.is_empty(), "patched {}, writable {writable}, {notes:#?}", !original);
            let (_, original, writable, notes) = start(&saved, Some(&cydia));
            assert!(!original && writable);
            assert_eq!(notes, [""; 0], "the second start prepares nothing");
            let (kernel, original, writable, _) = start(&saved, None);
            assert!(original && !writable);
            assert!(rest(kernel) == shipped, "only the trust cache still knows about the installed programs");
        }
    }

    /// A saved log with new bytes in memory after it. Storage ends once `left` bytes were added to any of
    /// the logs that share it: that write is cut short, and everything after it fails.
    struct Cut { base: Arc<dyn LogHost>, new: Memory, left: Arc<std::sync::Mutex<usize>>, sizes: std::sync::Mutex<Vec<usize>> }
    impl LogHost for Cut {
        fn len(&self) -> u64 { self.base.len() + self.new.len() }
        fn read_at(&self, at: u64, out: &mut [u8]) -> Result<(), IoError> {
            let old = self.base.len().saturating_sub(at).min(out.len() as u64) as usize;
            let (head, tail) = out.split_at_mut(old);
            if old != 0 { self.base.read_at(at, head)? }
            if tail.is_empty() { Ok(()) } else { self.new.read_at(at + old as u64 - self.base.len(), tail) }
        }
        fn append(&self, data: &[u8]) -> Result<(), IoError> {
            let mut left = self.left.lock().unwrap();
            let n = data.len().min(*left);
            *left -= n;
            self.new.append(&data[..n])?;
            self.sizes.lock().unwrap().push(data.len());
            if n == data.len() { Ok(()) } else { *left = 0; Err(IoError::Host("full".into())) }
        }
        fn truncate(&self, len: u64) -> Result<(), IoError> {
            self.new.truncate(len.checked_sub(self.base.len()).expect("the saved phone was cut"))
        }
        fn flush(&self) -> Result<(), IoError> { Ok(()) }
    }
    /// `N42_PHONE` is a copy of the saved data of a phone without Cydia that was in use:
    /// `N42_IPSW=... N42_CYDIA=... N42_PHONE=... cargo test --release -p n42-core interrupted -- --ignored`
    #[test]
    #[ignore = "needs the restore image, the archive and a saved phone"]
    fn an_interrupted_change_of_a_used_phone_is_repeated() {
        use super::super::overlay::FileLog;
        let read = |name: &str| std::fs::read(std::env::var(name).expect(name)).unwrap();
        let (image, cydia) = (Arc::new(Bytes(read("N42_IPSW"))), read("N42_CYDIA"));
        let folder = std::path::PathBuf::from(std::env::var("N42_PHONE").expect("N42_PHONE"));
        let phone = |left: usize| {
            let left = Arc::new(std::sync::Mutex::new(left));
            ["disk", "nand", "index", "plan"].map(|n| Arc::new(Cut {
                base: Arc::new(FileLog::open(&folder.join(format!("{n}.log"))).unwrap()),
                new: Memory::default(), left: left.clone(), sizes: Default::default(),
            }))
        };
        let start = |[disk, flash, index, plan]: &[Arc<Cut>; 4]| {
            let logs = Logs { disk: disk.clone(), flash: flash.clone(), index: index.clone(), plan: plan.clone() };
            open(image.clone(), &logs, &GuestFiles { cydia: Some(&cydia), activated: true, ..Default::default() }, *b"abcdefgh", 1_800_000_000, &Notes::default()).map(|o| o.kernel)
        };
        let added = |c: &Cut| c.new.0.lock().unwrap().clone();
        let whole = phone(usize::MAX);
        let kernel = start(&whole).unwrap();
        let expected = added(&whole[0]);
        let plan = added(&whole[3]);
        // In the order of writing: one record for the start, the disk, one for the end.
        let (disk, records) = (whole[0].sizes.lock().unwrap().clone(), whole[3].sizes.lock().unwrap().clone());
        assert!(disk.len() > 20 && records.len() == 2, "{} and {records:?}", disk.len());
        let sizes: Vec<usize> = [&records[..1], &disk, &records[1..]].concat();
        let mut cuts = Vec::new();
        for i in [0, 1, 2, sizes.len() / 2, sizes.len() - 2, sizes.len() - 1] {
            let before: usize = sizes[..i].iter().sum();
            cuts.extend([before, before + sizes[i] / 2]);
        }
        std::thread::scope(|s| for cuts in cuts.chunks(cuts.len().div_ceil(4)) {
            let (phone, start, added, expected, kernel, plan) = (&phone, &start, &added, &expected, &kernel, &plan);
            s.spawn(move || for cut in cuts {
                let p = phone(*cut);
                assert!(start(&p).is_err(), "{cut}");
                *p[0].left.lock().unwrap() = usize::MAX;
                assert!(start(&p).unwrap() == *kernel, "{cut}");
                assert!(added(&p[0]) == *expected, "{cut}: the disk is not as after a change without interruption");
                let (log, want) = (added(&p[3]), last_records(plan).0);
                assert_eq!(last_records(&log).0, want, "{cut}");
                let len = p[0].len();
                start(&p).unwrap();
                assert_eq!(p[0].len(), len, "{cut}: nothing is cut or repeated after that");
            });
        });
    }
}
