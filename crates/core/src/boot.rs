//! What iBoot hands to the kernel: loaded segments, the completed device tree and `boot_args`.
//!
//! The kernel is linked at its physical address and is loaded without a slide, so V=P holds for
//! everything written here. DRAM from the top down: panic log, video memory, then `memSize`.
use crate::bus::{DRAM_BASE, Ram};
use crate::cpu::{CpuState, state};
use crate::dev::nand;
use crate::firmware::devicetree::{Node, Property};
use crate::firmware::{Error, Result, img3, lzss, macho};

const PAGE: u32 = 0x1000;
/// Translation tables start at `topOfKernelData`; TTBR1 needs 16 KiB alignment.
const TABLE_ALIGN: u32 = 0x4000;
const MIB: u32 = 1 << 20;
/// What the kernel uses above `topOfKernelData` before its allocator runs, generously rounded.
const EARLY_TABLES: u32 = MIB;

/// The kernel serves the `PurpleGfxMem` IOSurface region from here, the screen included.
const VRAM_SIZE: u32 = 16 * MIB;
const PANIC_SIZE: u32 = 0x1_0000;

pub const DISPLAY_WIDTH: u32 = 640;
pub const DISPLAY_HEIGHT: u32 = 1136;
pub const DISPLAY_STRIDE: u32 = DISPLAY_WIDTH * 4;
const DISPLAY_SCALE: u32 = 2;

const MHZ: u32 = 1_000_000;
const REF_CLOCK: u32 = 24 * MHZ;
const CPU_CLOCK: u32 = 1296 * MHZ;
const MEMORY_CLOCK: u32 = 533 * MHZ;
const BUS_CLOCK: u32 = 200 * MHZ;
const PERIPHERAL_CLOCK: u32 = 100 * MHZ;
/// Reference of the audio NCOs, clock id 0x144.
const NCO_CLOCK: u32 = 342 * MHZ;
const PIXEL_CLOCK: u32 = 54 * MHZ;

const CHIP_ID: u32 = 0x8950;
const BOARD_ID: u32 = 2;
/// "B1". The display driver applies early-silicon workarounds below 0x10.
const CHIP_REVISION: u32 = 0x11;

/// `lcd-panel-id`; the DSI model's panel must report the same. The panel driver does not attach to
/// id 0; bits 3 to 5 being 0 select the first of its two panel classes.
pub const PANEL_ID: u32 = 1;

/// EHCI port of the root disk; the device tree has 1 (dock), 2 (baseband) and 4 (Wi-Fi).
pub const ROOT_DISK_PORT: u32 = 3;
/// EHCI port of the network adapter.
pub const NETWORK_PORT: u32 = 5;
/// Above every handle in the user's device tree.
const USB_PORT_PHANDLES: u32 = 0x7f00_0000;

/// `boot_args` as this kernel copies it (0x13c bytes): revision 2 added `bootFlags`; the later
/// `memSizeActual` field does not exist yet.
const BOOT_ARGS_SIZE: usize = 0x13c;
const BOOT_ARGS_REVISION: u16 = 2;
const BOOT_ARGS_VERSION: u16 = 2;
const COMMAND_LINE: usize = 256;

pub const NVRAM_SIZE: usize = 0x2000;

/// Hardware without a model. Paths are relative to the root of the device tree.
pub const DISABLED_NODES: &[&str] = &[
    "baseband",
    "arm-io/usb-complex/usb-ehci/hsic-baseband",
    "arm-io/usb-complex/usb-ehci/wlan",
    "arm-io/usb-complex/usb-ohci0",
    "arm-io/usb-complex/usb-ohci1",
    "arm-io/uart3/bluetooth",
    "arm-io/pke",
    "arm-io/jpeg0",
    "arm-io/jpeg1",
    "arm-io/vxe",
    "arm-io/vxd",
    "arm-io/sgx",
    "arm-io/isp",
];

/// Matches the first partition of the root disk, whatever its partition type is called.
const ROOT_MATCHING: &str = "<dict><key>IOProviderClass</key><string>IOMedia</string>\
    <key>IOPropertyMatch</key><dict><key>Partition ID</key><integer>1</integer></dict></dict>";

#[derive(Clone, Debug)]
pub struct Config {
    pub command_line: String,
    /// Fresh entropy for every boot; the kernel refuses to start from an all-zero seed.
    pub random_seed: [u8; 64],
    pub boot_nonce: u64,
    pub ecid: u64,
    pub serial_number: String,
    pub board_serial_number: String,
    pub wifi_mac: [u8; 6],
    pub bluetooth_mac: [u8; 6],
    pub ethernet_mac: [u8; 6],
    /// `/chosen/debug-enabled`. It makes `PE_i_can_has_debugger` true, which also turns on the
    /// development-firmware word of the commpage (0xffff4084) and kernel debugging boot-args.
    pub development_firmware: bool,
    /// `/defaults/no-effaceable-storage`. The flash model starts blank, so the system keybag has to
    /// live on the data volume instead of in effaceable storage.
    pub no_effaceable_storage: bool,
    /// Nodes marked `AAPL,ignore`, so that no driver is matched against them or their children.
    pub disabled_nodes: Vec<String>,
    /// `/chosen/root-matching`; `None` leaves the kernel's own default.
    pub root_matching: Option<String>,
    /// NVRAM saved by an earlier boot. `None` is an erased one.
    pub nvram: Option<Vec<u8>>,
}

impl Config {
    pub fn new(random_seed: [u8; 64], boot_nonce: u64) -> Self {
        Self {
            command_line: "debug=0x8 serial=3 -v".into(),
            random_seed,
            boot_nonce,
            ecid: 0x0000_03a1_4e42_0001,
            serial_number: "F2LK0N42F38W".into(),
            board_serial_number: "F2L300N42EMU00001".into(),
            wifi_mac: [0x02, 0x4e, 0x42, 0, 0, 1],
            bluetooth_mac: [0x02, 0x4e, 0x42, 0, 0, 2],
            ethernet_mac: [0x02, 0x4e, 0x42, 0, 0, 3],
            development_firmware: true,
            no_effaceable_storage: true,
            disabled_nodes: DISABLED_NODES.iter().map(|s| s.to_string()).collect(),
            root_matching: Some(ROOT_MATCHING.into()),
            nvram: None,
        }
    }

    /// The factory's syscfg record for `key`, where this machine has one.
    fn syscfg(&self, key: &str) -> Option<&[u8]> {
        Some(match key {
            "SrNm" => self.serial_number.as_bytes(),
            "MLB#" => self.board_serial_number.as_bytes(),
            "Mod#" => b"MD297",
            "RMd#" => b"A1429",
            "Regn" => b"B/A",
            "WMac" => &self.wifi_mac,
            "BMac" => &self.bluetooth_mac,
            "EMac" => &self.ethernet_mac,
            // The motion sensors' drivers do not start with a matrix they cannot invert.
            "ASCl" | "GSCl" => &UNCALIBRATED,
            _ => return None,
        })
    }
}

/// Calibration of a motion sensor without errors: a 3x3 unit matrix in 16.16 fixed point and one unused word.
const UNCALIBRATED: [u8; 40] = {
    let mut m = [0; 40];
    m[2] = 1;
    m[4 * 4 + 2] = 1;
    m[8 * 4 + 2] = 1;
    m
};

/// Where everything ended up. All addresses are physical.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handoff {
    pub entry: u32,
    pub boot_args: u32,
    pub top_of_kernel_data: u32,
    /// First pixel of the boot screen: 32-bit pixels, `DISPLAY_STRIDE` bytes per row.
    pub framebuffer: u32,
    pub vram_size: u32,
    pub panic_log: u32,
    pub panic_size: u32,
}

impl Handoff {
    /// Puts the boot CPU, already in its reset state, at the kernel's entry point.
    pub fn enter(&self, cpu: &mut CpuState) {
        cpu.cpsr = 0x13 | state::CPSR_A | state::CPSR_I | state::CPSR_F;
        cpu.cp15.sctlr &= !1;
        cpu.r = [0; 16];
        cpu.r[0] = self.boot_args;
        cpu.r[15] = self.entry & !1;
        cpu.branch_exchange(self.entry);
    }
}

/// Unpacks a kernelcache as it is stored in the restore image.
pub fn unpack_kernel(image: &[u8]) -> Result<Vec<u8>> {
    if img3::tag(image, b"KBAG")?.is_some() { return Err(Error("the kernelcache is encrypted")) }
    lzss::decompress(img3::data(image)?)
}

/// Unpacks a device tree as it is stored in the restore image.
pub fn unpack_device_tree(image: &[u8]) -> Result<Node> {
    if img3::tag(image, b"KBAG")?.is_some() { return Err(Error("the device tree is encrypted")) }
    Node::parse(img3::data(image)?)
}

/// Loads `kernel` (a Mach-O) and `tree` into `ram` and prepares the kernel's entry state.
pub fn load(ram: &Ram, kernel: &[u8], mut tree: Node, config: &Config) -> Result<Handoff> {
    if config.random_seed == [0; 64] { return Err(Error("the random seed is all zero")) }
    let memory = Memory::split(ram.size())?;
    let image = macho::parse(kernel)?;
    let end = load_segments(ram, kernel, &image, memory.usable_end)?;

    fill(&mut tree, config, &memory, ram.size())?;
    let map = node(&mut tree, "chosen/memory-map").ok_or(Error("device tree has no memory map"))?;
    for s in image.segments.iter().filter(|s| s.vmsize != 0) {
        reserve(map, &format!("Kernel-{}", s.name), s.vmaddr, s.vmsize);
    }
    let tree_at = align(end, PAGE)?;
    // The kernel frees the tree's pages after copying it, so nothing else may share them.
    reserve(map, "DeviceTree", tree_at, 0);
    reserve(map, "BootArgs", 0, BOOT_ARGS_SIZE as u32);
    let mut flat = Vec::new();
    tree.serialize(&mut flat);
    let tree_len = u32::try_from(flat.len()).map_err(|_| Error("device tree too large"))?;
    let args_at = align(tree_at.checked_add(tree_len).ok_or(Error("device tree too large"))?, PAGE)?;
    let top = align(args_at + BOOT_ARGS_SIZE as u32, TABLE_ALIGN)?;
    if top.checked_add(EARLY_TABLES).is_none_or(|t| t > memory.usable_end) {
        return Err(Error("the kernel does not fit in memory"));
    }
    // Same lengths as above, so the layout stands.
    let map = node(&mut tree, "chosen/memory-map").ok_or(Error("device tree has no memory map"))?;
    put(map, "DeviceTree", words(&[tree_at, tree_len]));
    put(map, "BootArgs", words(&[args_at, BOOT_ARGS_SIZE as u32]));
    flat.clear();
    tree.serialize(&mut flat);

    let args = boot_args(config, &memory, top, tree_at, tree_len)?;
    zero(ram, end, top + EARLY_TABLES - end)?;
    zero(ram, memory.vram, memory.dram_end - memory.vram)?;
    copy(ram, tree_at, &flat)?;
    copy(ram, args_at, &args)?;
    Ok(Handoff {
        entry: image.entry,
        boot_args: args_at,
        top_of_kernel_data: top,
        framebuffer: memory.vram,
        vram_size: VRAM_SIZE,
        panic_log: memory.panic,
        panic_size: PANIC_SIZE,
    })
}

struct Memory { usable_end: u32, vram: u32, panic: u32, dram_end: u32 }
impl Memory {
    fn split(size: u32) -> Result<Self> {
        // The kernel maps memory in 1 MiB sections before it can handle a partial one.
        if size % MIB != 0 || size < 64 * MIB { return Err(Error("unsupported memory size")) }
        let dram_end = DRAM_BASE.checked_add(size).ok_or(Error("unsupported memory size"))?;
        let panic = dram_end - MIB;
        let vram = panic - VRAM_SIZE;
        Ok(Self { usable_end: vram, vram, panic, dram_end })
    }
}

/// Copies every segment to its address; returns the end of the highest one.
fn load_segments(ram: &Ram, kernel: &[u8], image: &macho::MachO, limit: u32) -> Result<u32> {
    let mut end = 0;
    let mut entry_loaded = false;
    for s in image.segments.iter().filter(|s| s.vmsize != 0) {
        let top = s.vmaddr.checked_add(s.vmsize).ok_or(Error("bad segment address"))?;
        if s.vmaddr < DRAM_BASE || top > limit { return Err(Error("segment outside memory")) }
        // `macho::parse` has checked that the file range exists and fits in the segment.
        let from = s.fileoff as usize;
        copy(ram, s.vmaddr, &kernel[from..from + s.filesize as usize])?;
        zero(ram, s.vmaddr + s.filesize, s.vmsize - s.filesize)?;
        entry_loaded |= (s.vmaddr..s.vmaddr + s.filesize).contains(&image.entry);
        end = end.max(top);
    }
    if !entry_loaded { return Err(Error("the entry point is outside the kernel")) }
    Ok(end)
}

fn boot_args(config: &Config, memory: &Memory, top: u32, tree: u32, tree_len: u32) -> Result<Vec<u8>> {
    let line = config.command_line.as_bytes();
    if line.len() >= COMMAND_LINE || line.contains(&0) { return Err(Error("bad kernel command line")) }
    // A verbose boot draws text; otherwise the console leaves the boot picture alone.
    let graphics = !config.command_line.split_whitespace().any(|a| a == "-v");
    let mut out = Vec::with_capacity(BOOT_ARGS_SIZE);
    out.extend(BOOT_ARGS_REVISION.to_le_bytes());
    out.extend(BOOT_ARGS_VERSION.to_le_bytes());
    out.extend(words(&[
        DRAM_BASE,                       // virtBase
        DRAM_BASE,                       // physBase
        memory.usable_end - DRAM_BASE,   // memSize
        top,                             // topOfKernelData
        memory.vram,                     // Video.v_baseAddr
        graphics as u32,                 // Video.v_display
        DISPLAY_STRIDE,                  // Video.v_rowBytes
        DISPLAY_WIDTH,                   // Video.v_width
        DISPLAY_HEIGHT,                  // Video.v_height
        (DISPLAY_SCALE - 1) << 16 | 32,  // Video.v_depth: scale, rotation, bits per pixel
        0,                               // machineType
        tree,                            // deviceTreeP
        tree_len,                        // deviceTreeLength
    ]));
    out.extend(padded(line, COMMAND_LINE));
    out.extend(words(&[0]));             // bootFlags
    debug_assert_eq!(out.len(), BOOT_ARGS_SIZE);
    Ok(out)
}

/// Completes the tree. Nodes the kernel cannot start without are required, the rest optional.
fn fill(tree: &mut Node, config: &Config, memory: &Memory, dram: u32) -> Result<()> {
    resolve_placeholders(tree, config);
    put(tree, "platform-name", padded(b"s5l8950x", 32));
    put(tree, "clock-frequency", words(&[BUS_CLOCK]));

    let nvram = match &config.nvram {
        Some(saved) => { check_nvram(saved)?; saved.clone() }
        None => empty_nvram(),
    };
    let chosen = node(tree, "chosen").ok_or(Error("device tree has no chosen node"))?;
    let ecid = config.ecid.to_le_bytes();
    put(chosen, "random-seed", config.random_seed.to_vec());
    put(chosen, "boot-nonce", config.boot_nonce.to_le_bytes().to_vec());
    put(chosen, "nvram-proxy-data", nvram);
    put(chosen, "unique-chip-id", ecid.to_vec());
    put(chosen, "die-id", ecid.to_vec());
    put(chosen, "chip-id", words(&[CHIP_ID]));
    put(chosen, "board-id", words(&[BOARD_ID]));
    put(chosen, "firmware-version", padded(b"iBoot-3406.60.10", 256));
    put(chosen, "dram-vendor", padded(b"Elpida", 16));
    put(chosen, "dram-vendor-id", words(&[3]));
    put(chosen, "display-scale", words(&[DISPLAY_SCALE]));
    put(chosen, "display-rotation", words(&[0]));
    put(chosen, "debug-enabled", words(&[config.development_firmware as u32]));
    for (name, value) in [
        ("production-cert", 1), ("development-cert", 0), ("secure-boot", 1), ("system-trusted", 1),
        ("certificate-production-status", 1), ("certificate-security-mode", 1),
        ("effective-production-status-ap", 1), ("effective-security-mode-ap", 1),
        ("uid-aes-key", 1), ("gid-aes-key", 0),
    ] {
        put(chosen, name, words(&[value]));
    }
    if let Some(m) = &config.root_matching {
        if m.len() >= 256 || m.contains('\0') { return Err(Error("bad root matching dictionary")) }
        put(chosen, "root-matching", padded(m.as_bytes(), 256));
    }

    let cpu = node(tree, "cpus/cpu0").ok_or(Error("device tree has no boot CPU"))?;
    for (name, hz) in [
        ("clock-frequency", CPU_CLOCK), ("memory-frequency", MEMORY_CLOCK), ("bus-frequency", BUS_CLOCK),
        ("peripheral-frequency", PERIPHERAL_CLOCK), ("fixed-frequency", REF_CLOCK),
        ("timebase-frequency", REF_CLOCK),
    ] {
        put(cpu, name, words(&[hz]));
    }
    for (name, range) in [
        ("memory", [DRAM_BASE, dram]), ("vram", [memory.vram, VRAM_SIZE]), ("pram", [memory.panic, PANIC_SIZE]),
    ] {
        put(node(tree, name).ok_or(Error("device tree has no memory nodes"))?, "reg", words(&range));
    }

    let io = node(tree, "arm-io").ok_or(Error("device tree has no arm-io node"))?;
    let slots = io.get("clock-frequencies").map_or(0, |v| v.len() / 4) as u32;
    put(io, "clock-frequencies", (0..slots).flat_map(|i| clock(i).to_le_bytes()).collect());
    put(io, "chip-revision", words(&[CHIP_REVISION]));
    put(io, "usbphy-frequency", words(&[REF_CLOCK]));

    if let Some(pmgr) = node(tree, "arm-io/pmgr") {
        // Fractions of the full clock (16.16) and millivolts, fastest first, zero terminated.
        let mut states = Vec::new();
        for (mhz, millivolts) in [(1296u64, 1200), (1104, 1100), (840, 1000), (600, 900)] {
            states.extend([((mhz * MHZ as u64) << 16).div_ceil(CPU_CLOCK as u64) as u32, millivolts]);
        }
        states.resize(16, 0);
        put(pmgr, "voltage-states1", words(&states));
        // PMGR performance-state slots, slowest first.
        put(pmgr, "firmware-v-perf-states", words(&[0, 1]));
        put(pmgr, "firmware-p-perf-state", words(&[0]));
        put(pmgr, "firmware-m-perf-states", words(&[2, 3, 4, 5]));
    }
    if let Some(n) = node(tree, "arm-io/clcd") { put(n, "dot-pitch", words(&[326])) }
    if let Some(n) = node(tree, "arm-io/mipi-dsim/lcd") {
        put(n, "lcd-panel-id", words(&[PANEL_ID]));
        put(n, "raw-panel-id", words(&[PANEL_ID, 0, 0, 0]));
    }
    if let Some(n) = node(tree, "arm-io/flash-controller0/disk") {
        for (name, value) in nand::DISK_PROPERTIES { put(n, name, words(value)) }
    }
    if let Some(ehci) = node(tree, "arm-io/usb-complex/usb-ehci") {
        // The driver creates a port only for a child node (0x80f83b04). Type 0 is a plain port,
        // without the dock connector's cable detection or an HSIC handshake.
        for number in [ROOT_DISK_PORT, NETWORK_PORT] {
            let name = format!("usb-ehci-port{number}\0").into_bytes();
            let mut port = Node::default();
            put(&mut port, "name", name.clone());
            put(&mut port, "device_type", name);
            put(&mut port, "AAPL,phandle", words(&[USB_PORT_PHANDLES + number - ROOT_DISK_PORT]));
            put(&mut port, "port", words(&[number]));
            put(&mut port, "port-type", words(&[0]));
            put(&mut port, "port-current-limit", words(&[500]));
            ehci.children.push(port);
        }
    }
    if let Some(n) = node(tree, "charger") { put(n, "boot-voltage", words(&[4100])) }
    if config.no_effaceable_storage && let Some(n) = node(tree, "defaults") {
        put(n, "no-effaceable-storage", Vec::new());
    }
    for path in &config.disabled_nodes {
        if let Some(n) = node(tree, path) { put(n, "AAPL,ignore", Vec::new()) }
    }
    Ok(())
}

/// Rate of clock id `0x100 + slot`. Drivers give up without a message when theirs is 0.
fn clock(slot: u32) -> u32 {
    match slot {
        0x18..=0x1a => 325 * MHZ,          // graphics
        0x1b | 0x1c => BUS_CLOCK,          // display pipes; must not be below the pixel clock
        0x1d | 0x1e => PIXEL_CLOCK,
        0x1f => REF_CLOCK,                 // DSI PLL reference
        0x20..=0x27 => BUS_CLOCK,          // media, IOP
        0x30 | 0x3a..=0x3e => REF_CLOCK,   // I2C, SPI bit clocks
        0x31 | 0x32 | 0x36 | 0x37 => BUS_CLOCK, // audio engine, USB
        0x44 | 0x45 => NCO_CLOCK,
        _ => PERIPHERAL_CLOCK,
    }
}

/// Replaces every value the bootloader is expected to supply. The top bit of a property's length
/// marks them, and the kernel would take it as part of the length, so none may be left.
fn resolve_placeholders(n: &mut Node, config: &Config) {
    n.properties.retain_mut(|p| {
        if !p.placeholder { return true }
        let Some(value) = resolve(&p.value, config) else { return false };
        p.value = value;
        p.placeholder = false;
        true
    });
    for c in &mut n.children { resolve_placeholders(c, config) }
}

/// Evaluates a recipe such as `macaddr/wifiaddr,syscfg/WMac/6,zeroes/6`: the first source that
/// exists wins. `None` when no source has a value.
fn resolve(recipe: &[u8], config: &Config) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(recipe).ok()?.trim_end_matches('\0');
    text.split(',').find_map(|source| {
        let mut parts = source.split('/');
        let (kind, second, third) = (parts.next()?, parts.next()?, parts.next());
        match kind {
            "macaddr" => Some(match second {
                "wifiaddr" => config.wifi_mac,
                "btaddr" => config.bluetooth_mac,
                "ethaddr" => config.ethernet_mac,
                _ => return None,
            }.to_vec()),
            "syscfg" => {
                let value = config.syscfg(second)?;
                Some(match third { Some(len) => padded(value, length(len)?), None => value.to_vec() })
            }
            "zeroes" => Some(vec![0; length(second)?]),
            _ => None,
        }
    })
}
fn length(text: &str) -> Option<usize> {
    let n = match text.strip_prefix("0x") {
        Some(hex) => usize::from_str_radix(hex, 16),
        None => text.parse(),
    };
    n.ok().filter(|n| *n <= 0x1_0000)
}

/// An erased NVRAM: Apple's checksummed header, the variables' partition and free space.
pub fn empty_nvram() -> Vec<u8> {
    let mut image = vec![0; NVRAM_SIZE];
    partition(&mut image[..0x20], 0x5a, b"nvram");
    partition(&mut image[0x20..0x820], 0x70, b"common");
    partition(&mut image[0x820..], 0x7f, b"wwwwwwwwwwww");
    image[0x14] = 1; // generation
    let sum = adler32(&image[0x14..]);
    image[0x10..0x14].copy_from_slice(&sum.to_le_bytes());
    image
}
fn adler32(d: &[u8]) -> u32 {
    let (a, b) = d.iter().fold((1, 0), |(a, b), x| { let a = (a + *x as u32) % 65521; (a, (b + a) % 65521) });
    b << 16 | a
}
/// Writes the 16-byte header of a partition that covers all of `p`.
fn partition(p: &mut [u8], signature: u8, name: &[u8]) {
    let units = (p.len() / 16) as u16;
    p[0] = signature;
    p[2..4].copy_from_slice(&units.to_le_bytes());
    p[4..4 + name.len()].copy_from_slice(name);
    p[1] = partition_sum(p);
}
fn partition_sum(header: &[u8]) -> u8 {
    let mut sum = header[0] as u32 + header[2..16].iter().map(|b| *b as u32).sum::<u32>();
    while sum > 0xff { sum = (sum & 0xff) + (sum >> 8) }
    sum as u8
}
/// The kernel walks the partition list without checks and never returns from a zero length.
fn check_nvram(image: &[u8]) -> Result<()> {
    if image.len() != NVRAM_SIZE { return Err(Error("bad NVRAM size")) }
    let mut at = 0;
    while at < NVRAM_SIZE {
        let len = u16::from_le_bytes([image[at + 2], image[at + 3]]) as usize * 16;
        if len == 0 || at + len > NVRAM_SIZE { return Err(Error("bad NVRAM partition")) }
        at += len;
    }
    Ok(())
}

fn node<'a>(tree: &'a mut Node, path: &str) -> Option<&'a mut Node> {
    path.split('/').try_fold(tree, |n, name| n.children.iter_mut().find(|c| c.name() == name))
}
fn put(n: &mut Node, name: &str, value: Vec<u8>) {
    match n.properties.iter_mut().find(|p| p.name == name) {
        Some(p) => { p.value = value; p.placeholder = false }
        None => n.properties.push(Property { name: name.into(), placeholder: false, value }),
    }
}
/// Adds a range to the memory map, in one of the slots the tree provides while there are any.
fn reserve(map: &mut Node, name: &str, at: u32, len: u32) {
    if let Some(p) = map.properties.iter_mut().find(|p| p.name.starts_with("MemoryMapReserved-")) {
        p.name = name.into();
    }
    put(map, name, words(&[at, len]));
}
fn words(w: &[u32]) -> Vec<u8> { w.iter().flat_map(|w| w.to_le_bytes()).collect() }
fn padded(v: &[u8], len: usize) -> Vec<u8> {
    let mut out = v[..v.len().min(len)].to_vec();
    out.resize(len, 0);
    out
}
fn align(at: u32, to: u32) -> Result<u32> { at.checked_next_multiple_of(to).ok_or(Error("address overflow")) }
fn copy(ram: &Ram, at: u32, data: &[u8]) -> Result<()> {
    if ram.write(at, data) { Ok(()) } else { Err(Error("write outside memory")) }
}
fn zero(ram: &Ram, at: u32, len: u32) -> Result<()> {
    const ZEROS: [u8; 4096] = [0; 4096];
    let (mut at, mut left) = (at, len as usize);
    while left != 0 {
        let n = left.min(ZEROS.len());
        copy(ram, at, &ZEROS[..n])?;
        at += n as u32;
        left -= n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAM: u32 = 64 * MIB;
    const TEXT: u32 = DRAM_BASE + 0x1000;
    const ENTRY: u32 = TEXT + 0x84;

    fn prop(name: &str, value: &[u8], placeholder: bool) -> Property {
        Property { name: name.into(), placeholder, value: value.to_vec() }
    }
    fn branch(name: &str, properties: Vec<Property>, children: Vec<Node>) -> Node {
        let mut n = Node { properties, children };
        n.properties.push(prop("name", format!("{name}\0").as_bytes(), false));
        n
    }
    fn tree() -> Node {
        let slots = (0..3).map(|i| prop(&format!("MemoryMapReserved-{i}"), &[0; 8], false)).collect();
        branch("device-tree", vec![prop("serial-number", b"syscfg/SrNm/0x20,zeroes/0x20\0", true)], vec![
            branch("chosen", vec![
                prop("mac-address-wifi0", b"macaddr/wifiaddr,syscfg/WMac/6\0", true),
                prop("housing-color", b"syscfg/CLHS\0", true),
            ], vec![branch("memory-map", slots, vec![])]),
            branch("cpus", vec![], vec![branch("cpu0", vec![prop("timebase-frequency", &[0; 4], false)], vec![])]),
            branch("memory", vec![prop("reg", &[0; 8], false)], vec![]),
            branch("vram", vec![prop("reg", &[0; 8], false)], vec![]),
            branch("pram", vec![prop("reg", &[0; 8], false)], vec![]),
            branch("arm-io", vec![prop("clock-frequencies", &[0; 384], false)], vec![
                branch("gyro", vec![prop("offset", b"syscfg/LTGO/0x14,zeroes/0x14\0", true)], vec![]),
                branch("jpeg0", vec![], vec![]),
            ]),
            branch("baseband", vec![], vec![]),
        ])
    }
    /// One segment of `vmsize` bytes at `vmaddr` with 0x100 bytes of file data after the headers.
    fn kernel(vmaddr: u32, vmsize: u32, entry: u32) -> Vec<u8> {
        let mut k = words(&[0xfeed_face, 12, 11, 2, 2, 56 + 84, 0]);
        k.extend(words(&[1, 56]));
        k.extend(padded(b"__TEXT", 16));
        k.extend(words(&[vmaddr, vmsize, 0x100, 0x100, 7, 7, 0, 0]));
        let mut thread = [0; 21];
        thread[..4].copy_from_slice(&[5, 84, 1, 17]);
        thread[4 + 15] = entry;
        k.extend(words(&thread));
        k.resize(0x100, 0);
        k.resize(0x200, 0xab);
        k
    }
    fn config() -> Config { Config::new([7; 64], 1) }
    fn word(ram: &Ram, at: u32) -> u32 { ram.read_u32(at).unwrap() }

    #[test]
    fn boot_args_describe_what_was_loaded() {
        let ram = Ram::new(RAM);
        let bss = TEXT + 0x100;
        assert!(ram.write_u32(bss, 0xdead_beef));
        let h = load(&ram, &kernel(TEXT, 0x3000, ENTRY), tree(), &config()).unwrap();
        assert_eq!((word(&ram, TEXT), word(&ram, bss)), (0xabab_abab, 0));

        let at = |offset| word(&ram, h.boot_args + offset);
        assert_eq!(at(0), 0x0002_0002);
        assert_eq!((at(4), at(8)), (DRAM_BASE, DRAM_BASE));
        assert_eq!(DRAM_BASE + at(12), h.framebuffer);
        assert_eq!(at(16), h.top_of_kernel_data);
        assert_eq!(h.top_of_kernel_data % TABLE_ALIGN, 0);
        assert_eq!([at(20), at(28), at(32), at(36), at(40)], [h.framebuffer, 2560, 640, 1136, 0x1_0020]);
        let mut line = [0; 6];
        assert!(ram.read(h.boot_args + 56, &mut line));
        assert_eq!(&line, b"debug=");

        let (dt, len) = (at(48), at(52));
        assert!(dt >= TEXT + 0x3000 && dt % PAGE == 0);
        assert!((dt + len).next_multiple_of(PAGE) <= h.boot_args);
        let mut flat = vec![0; len as usize];
        assert!(ram.read(dt, &mut flat));
        let mut parsed = Node::parse(&flat).unwrap();
        let map = node(&mut parsed, "chosen/memory-map").unwrap();
        assert_eq!(map.get("Kernel-__TEXT"), Some(&words(&[TEXT, 0x3000])[..]));
        assert_eq!(map.get("DeviceTree"), Some(&words(&[dt, len])[..]));
        assert_eq!(map.get("BootArgs"), Some(&words(&[h.boot_args, 0x13c])[..]));
    }
    #[test]
    fn placeholders_take_the_first_source_that_exists() {
        let mut t = tree();
        let c = config();
        fill(&mut t, &c, &Memory::split(RAM).unwrap(), RAM).unwrap();
        assert_eq!(t.get("serial-number"), Some(&padded(b"F2LK0N42F38W", 32)[..]));
        let chosen = node(&mut t, "chosen").unwrap();
        assert_eq!(chosen.get("mac-address-wifi0"), Some(&c.wifi_mac[..]));
        assert_eq!(chosen.get("housing-color"), None);
        assert_eq!(node(&mut t, "arm-io/gyro").unwrap().get("offset"), Some(&[0; 20][..]));
        fn none_left(n: &Node) -> bool { n.properties.iter().all(|p| !p.placeholder) && n.children.iter().all(none_left) }
        assert!(none_left(&t));
    }
    #[test]
    fn motion_sensors_have_a_calibration_that_can_be_inverted() {
        for r in [&b"syscfg/ASCl/0x28,zeroes/0x28"[..], b"syscfg/GSCl/0x28,zeroes/0x28"] {
            let words: Vec<u32> = resolve(r, &config()).unwrap().chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
            assert_eq!(words, [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x10000, 0]);
        }
    }
    #[test]
    fn hostile_recipes_have_no_value() {
        for r in [&b"zeroes/0xffffffff"[..], b"zeroes/", b"zeroes", b"", b"\xff", b"syscfg/SrNm/x"] {
            assert_eq!(resolve(r, &config()), None);
        }
    }
    #[test]
    fn unmodelled_nodes_are_hidden_and_clocks_are_never_zero() {
        let mut t = tree();
        fill(&mut t, &config(), &Memory::split(RAM).unwrap(), RAM).unwrap();
        assert!(node(&mut t, "baseband").unwrap().get("AAPL,ignore").is_some());
        assert!(node(&mut t, "arm-io/jpeg0").unwrap().get("AAPL,ignore").is_some());
        let io = node(&mut t, "arm-io").unwrap();
        assert!(io.get("AAPL,ignore").is_none());
        let table = io.get("clock-frequencies").unwrap();
        assert_eq!(table.len(), 384);
        assert!(table.chunks(4).all(|c| c != [0; 4]));
        assert_eq!(node(&mut t, "cpus/cpu0").unwrap().get("timebase-frequency"), Some(&words(&[24_000_000])[..]));
    }
    #[test]
    fn nvram_partitions_cover_the_image() {
        let image = empty_nvram();
        check_nvram(&image).unwrap();
        for at in [0, 0x20, 0x820] {
            // The checksum as the kernel verifies it: byte by byte with an end-around carry.
            let sum = (0..16).filter(|i| *i != 1).fold(0u8, |s, i| {
                let (n, carry) = s.overflowing_add(image[at + i]);
                n + carry as u8
            });
            assert_eq!(image[at + 1], sum);
        }
        assert_eq!(check_nvram(&vec![0; NVRAM_SIZE]), Err(Error("bad NVRAM partition")));
        assert!(check_nvram(&image[..100]).is_err());
    }
    #[test]
    fn unusable_input_is_rejected() {
        let ram = Ram::new(RAM);
        let good = kernel(TEXT, 0x3000, ENTRY);
        let try_load = |k: &[u8], c: &Config| load(&ram, k, tree(), c).is_err();
        assert!(try_load(&kernel(0x1000, 0x3000, 0x1084), &config()));
        assert!(try_load(&kernel(TEXT, RAM, ENTRY), &config()));
        assert!(try_load(&kernel(0xffff_f000, 0x3000, 0xffff_f084), &config()));
        assert!(try_load(&kernel(TEXT, 0x3000, TEXT + 0x2000), &config()));
        assert!(try_load(&good, &Config { random_seed: [0; 64], ..config() }));
        assert!(try_load(&good, &Config { command_line: "x".repeat(256), ..config() }));
        assert!(load(&ram, &good, Node::default(), &config()).is_err());
        assert!(!try_load(&good, &config()));
    }
    #[test]
    fn the_boot_cpu_starts_masked_in_supervisor_mode() {
        let ram = Ram::new(RAM);
        let h = load(&ram, &kernel(TEXT, 0x3000, ENTRY), tree(), &config()).unwrap();
        let mut cpu = CpuState::new(0);
        cpu.cp15.sctlr = 0x00c5_0079;
        h.enter(&mut cpu);
        assert_eq!((cpu.r[0], cpu.next_pc, cpu.cpsr), (h.boot_args, ENTRY, 0x1d3));
        assert_eq!(cpu.cp15.sctlr & 1, 0);
    }
}
