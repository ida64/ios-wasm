#!/usr/bin/env node
// Builds the optional Cydia archive from Saurik's Debian packages.
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const packages = join(root, "cydia-packages");
const output = join(root, "web/pkg/guest/Cydia.tar");
const bootHooks = join(root, "target/guest/BootHooks");
const MAX_OUTPUT = 256 << 20;
// Substrate is left to Cydia: it only works once its install script has run, on the phone itself.
const LEFT_OUT = ["mobilesubstrate", "com.saurik.substrate.safemode"];
mkdirSync(packages, { recursive: true });
mkdirSync(dirname(output), { recursive: true });

function run(command, args, input) {
  return execFileSync(command, args, { input, maxBuffer: MAX_OUTPUT });
}
function ar(file, member) {
  return run("ar", ["p", file, member]);
}
function members(file) {
  return run("ar", ["t", file]).toString().trim().split("\n");
}
function controlText(file, member) {
  const archive = ar(file, member);
  try {
    return run("bsdtar", ["-xOf", "-", "./control"], archive).toString();
  } catch {
    return run("bsdtar", ["-xOf", "-", "control"], archive).toString();
  }
}
function plainUstar(archive) {
  return run("bsdtar", ["-cf", "-", "--format", "ustar", "@-"], archive);
}
function stripEnd(archive) {
  let end = archive.length;
  while (end >= 512 && archive.subarray(end - 512, end).every((b) => b === 0)) end -= 512;
  if (archive.length - end < 1024) throw new Error("converted tar has no end marker");
  return archive.subarray(0, end);
}
function expandHardlinks(archive) {
  const records = [];
  const files = new Map();
  for (let at = 0; at < archive.length;) {
    const header = Buffer.from(archive.subarray(at, at + 512));
    if (header.every((b) => b === 0)) break;
    const text = (start, length) => header.subarray(start, start + length).toString().replace(/\0.*$/s, "");
    const name = text(345, 155) ? `${text(345, 155)}/${text(0, 100)}` : text(0, 100);
    const size = Number.parseInt(text(124, 12).trim() || "0", 8);
    const data = archive.subarray(at + 512, at + 512 + size);
    const record = { header, data, name, type: header[156], link: text(157, 100) };
    records.push(record);
    if (record.type === 48 || record.type === 0) files.set(name, data);
    at += 512 + Math.ceil(size / 512) * 512;
  }
  const output = [];
  for (const record of records) {
    let { header, data } = record;
    if (record.type === 49) {
      data = files.get(record.link);
      if (!data) throw new Error(`hard link target is missing: ${record.name} -> ${record.link}`);
      header[156] = 48;
      header.fill(0, 124, 136);
      header.write(data.length.toString(8).padStart(11, "0"), 124, "ascii");
      header.fill(0, 157, 257);
      header.fill(0x20, 148, 156);
      header.write(header.reduce((sum, b) => sum + b, 0).toString(8).padStart(6, "0") + "\0 ", 148, "ascii");
    } else if (![0, 48, 50, 53].includes(record.type)) {
      throw new Error(`unsupported tar entry type ${record.type}: ${record.name}`);
    }
    output.push(header, data, Buffer.alloc((512 - data.length % 512) % 512));
  }
  return Buffer.concat([...output, Buffer.alloc(1024)]);
}
function field(text, length) {
  const out = Buffer.alloc(length);
  out.write(text, 0, length, "utf8");
  if (Buffer.byteLength(text) > length) throw new Error(`tar field is too long: ${text}`);
  return out;
}
function octal(value, length) {
  const text = value.toString(8);
  if (text.length + 1 > length) throw new Error(`tar number is too large: ${value}`);
  return field(text.padStart(length - 1, "0"), length);
}
function databaseEntry(name, data = Buffer.alloc(0), directory = false, link = "", mode = 0o644) {
  if (name.length > 256 || name.includes("..") || name.startsWith("/")) throw new Error(`unsafe database path: ${name}`);
  let prefix = "";
  let leaf = name;
  if (Buffer.byteLength(name) > 100) {
    const slash = name.slice(0, 156).lastIndexOf("/");
    if (slash < 0 || Buffer.byteLength(name.slice(slash + 1)) > 100) throw new Error(`database path does not fit ustar: ${name}`);
    prefix = name.slice(0, slash);
    leaf = name.slice(slash + 1);
  }
  const header = Buffer.alloc(512);
  field(leaf, 100).copy(header, 0);
  octal(link ? 0o777 : directory ? 0o755 : mode, 8).copy(header, 100);
  octal(0, 8).copy(header, 108);
  octal(0, 8).copy(header, 116);
  octal(data.length, 12).copy(header, 124);
  octal(0, 12).copy(header, 136);
  header.fill(0x20, 148, 156);
  header[156] = link ? 50 : directory ? 53 : 48;
  field(link, 100).copy(header, 157);
  header.write("ustar", 257, "ascii");
  header.write("00", 263, "ascii");
  header.write("root", 265, "ascii");
  header.write("wheel", 297, "ascii");
  field(prefix, 155).copy(header, 345);
  header.write(header.reduce((sum, b) => sum + b, 0).toString(8).padStart(6, "0") + "\0 ", 148, "ascii");
  const padding = Buffer.alloc((512 - data.length % 512) % 512);
  return Buffer.concat([header, data, padding]);
}

const manifest = readFileSync(join(packages, "list.txt"), "utf8").trim().split("\n");
if (manifest.length !== 30) throw new Error(`expected 30 packages, found ${manifest.length}`);
const streams = [];
const database = [];
const status = [];
for (const line of manifest) {
  const [remote, expected, expectedSize] = line.trim().split(/\s+/);
  const name = basename(remote);
  const file = join(packages, name);
  let data;
  try {
    data = readFileSync(file);
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
    console.log(`downloading ${name}`);
    const response = await fetch(`http://apt.saurik.com/debs/${name}`);
    if (!response.ok) throw new Error(`${name}: download returned HTTP ${response.status}`);
    data = Buffer.from(await response.arrayBuffer());
  }
  const md5 = createHash("md5").update(data).digest("hex");
  if (md5 !== expected || data.length !== Number(expectedSize)) {
    throw new Error(`${name}: MD5 or size mismatch (got ${md5}, ${data.length} bytes)`);
  }
  const archived = members(file);
  const controlMember = archived.find((member) => member.startsWith("control.tar."));
  const dataMember = archived.find((member) => member.startsWith("data.tar."));
  if (!controlMember || !dataMember) throw new Error(`${name}: missing control or data archive`);
  const control = controlText(file, controlMember);
  const packageName = control.match(/^Package:\s*(.+)$/m)?.[1].trim();
  if (!packageName) throw new Error(`${name}: control has no Package field`);
  console.log(`${packageName}: MD5 OK`);
  if (LEFT_OUT.includes(packageName)) continue;
  status.push(`${control.trim()}\nStatus: install ok installed\n`);
  if (packageName !== "firmware-sbin") {
    const converted = expandHardlinks(plainUstar(ar(file, dataMember)));
    streams.push(stripEnd(converted));
    const list = run("bsdtar", ["-tf", "-"], converted).toString().trim().split("\n").map((path) => path === "./" ? "/." : `/${path.replace(/^\.\//, "")}`).join("\n");
    database.push(databaseEntry(`var/lib/dpkg/info/${packageName}.list`, Buffer.from(`${list}\n`)));
  }
}
// What Cydia's firmware.sh writes on this phone (iPhone5,2 with 10.3.4), taken from a run in the guest. Cydia waits
// for that script at its first start, and iOS ends an app that takes 20 seconds to start.
const GSC = `
  720p air-drop-capability allow-you-tube allow-you-tube-plugin battery-current-capacity=100 board-id=2
  cellular-telephony-capability chip-i-d=35152 device-class-number device-supports1080p device-supports3-d-imagery
  device-supports3-d-maps device-supports720p device-supports9-pin device-supports-navigation
  device-supports-simplistic-road-mesh forward-camera-capability has-spring-board panorama-camera-capability
  rear-camera-capability regional-behavior-e-u-volume-limit should-hactivate signing-fuse u-i-parallax-capability
  accelerometer accessibility additional-text-tones all-features ambient-light-sensor any-telephony armv6 armv7
  assistant auto-focus-camera bluetooth bluetooth-le camera-flash dictation display-mirroring displayport
  encode-aac encrypted-data-partition fcc-logos-via-software front-facing-camera gamekit gas-gauge-battery gps
  gyroscope h264-encoder hardware-keyboard hd-video-capture hdr-image-capture hidpi homescreen-wallpaper
  i-tunes-family-i-d=10020 international-settings io-surface-backed-images load-thumbnails-while-scrolling
  location-services magnetometer main-screen-class=5 main-screen-height=1136 main-screen-pitch=326
  main-screen-scale=2 main-screen-width=640 microphone mms multitasking nike-ipod not-green-tea opengles-1
  opengles-2 peer-peer personal-hotspot photo-adjustments photo-stream proximity-sensor ptp-large-files
  rear-facing-camera ringer-switch shoebox sms stand-alone-contacts still-camera telephony tv-out-crossfade
  unified-ipod venice video-camera voice-control voip volume-buttons watch-companion wi-fi wifi youtube
`.trim().split(/\s+/).map((entry) => entry.split("="));
const virtual = [
  ["firmware", "10.3.4", "almost impressive Apple frameworks", "Name: iOS Firmware\n"],
  ...GSC.map(([name, value = "1"]) => [`gsc.${name}`, value, "virtual GraphicsServices dependency"]),
  ["cy+os.ios", "10.3.4", "virtual operating system dependency"],
  ["cy+cpu.arm", "0", "virtual CPU dependency"],
  ["cy+model.iphone", "5.2", "virtual model dependency"],
  ["cy+kernel.darwin", "16.7.0", "virtual kernel dependency"],
  ["cy+lib.corefoundation", "1349.70", "virtual corefoundation dependency"],
];
for (const [name, version, description, more = ""] of virtual) {
  status.push(`Package: ${name}\nEssential: yes\nStatus: install ok installed\nPriority: required\nSection: System\nInstalled-Size: 0\nArchitecture: iphoneos-arm\nVersion: ${version}\nDescription: ${description}\nMaintainer: Jay Freeman (saurik) <saurik@saurik.com>\nTag: role::cydia\n${more}`);
  database.push(databaseEntry(`var/lib/dpkg/info/${name}.list`, Buffer.from("/.\n")));
}
database.push(databaseEntry("var/lib/cydia/firmware.ver", Buffer.from("6\n")));
// uikittools needs com.saurik.patcyh, and otherwise Cydia adds it to the first installation. It changes Apple's
// installd and lsd, so it is only declared, under another name: with its own, Cydia offers the real one as an upgrade.
status.push("Package: n42-patcyh\nVersion: 1\nArchitecture: iphoneos-arm\nStatus: install ok installed\nProvides: com.saurik.patcyh\nSection: System\nDescription: stands in for Patcyh, which is not installed\nMaintainer: n42\n");
database.push(databaseEntry("var/lib/dpkg/info/n42-patcyh.list", Buffer.from("/.\n")));
// Our own program, from guest/boothooks: launchd starts it under this name. dpkg and install scripts expect a
// launchctl, which iOS 10 does not have.
database.push(databaseEntry("usr/libexec/rtbuddyd", readFileSync(bootHooks), false, "", 0o755));
database.push(databaseEntry("bin/launchctl", Buffer.alloc(0), false, "/usr/libexec/rtbuddyd"));
for (const directory of ["etc/rc.d", "Library/LaunchDaemons", "var/lib/dpkg/info", "var/lib/dpkg/updates", "var/lib/dpkg/triggers", "var/lib/dpkg/alternatives", "var/lib/dpkg/parts", "var/cache/apt/archives/partial", "var/lib/apt/lists/partial"]) {
  database.push(databaseEntry(`${directory}/`, Buffer.alloc(0), true));
}
database.push(databaseEntry("var/lib/dpkg/status", Buffer.from(status.join("\n"))));
database.push(databaseEntry("var/lib/dpkg/available"));
database.push(databaseEntry(".cydia_no_stash"));
database.push(databaseEntry("User", Buffer.alloc(0), false, "/var/mobile"));
writeFileSync(`${output}.tmp`, Buffer.concat([...streams, ...database, Buffer.alloc(1024)]));
renameSync(`${output}.tmp`, output);
console.log(`${output}: ${manifest.length} packages verified, ${manifest.length - LEFT_OUT.length} included`);
