//! Changes to the unpacked kernel in memory that let Cydia install software: code that Apple did not
//! sign runs, and the system volume can be written to. They are made only for a phone with Cydia, and
//! never saved.
//!
//! All places were found in the disassembly of one kernel, 14G61 for n42 (xnu-3789.70.16). `apply`
//! compares every one of them first and changes nothing if a single byte differs.
use super::{Error, macho};

struct Patch { name: &'static str, at: u32, old: &'static [u8], new: &'static [u8] }

/// The first two are not changed: other places are pointed at them. The second debugger variable
/// (0x80437ea0) is not here because it has no bytes in the file; the kernel sets it from the boot
/// argument `debug`. The first one is also set at boot, from the device tree's `debug-enabled`.
const PATCHES: [Patch; 17] = [
    Patch { name: "returns 0, unchanged", at: 0x8002970a, old: b"\x00\x20\x70\x47", new: b"\x00\x20\x70\x47" },
    Patch { name: "returns 1, unchanged", at: 0x8025f642, old: b"\x01\x20\x70\x47", new: b"\x01\x20\x70\x47" },
    Patch { name: "AMFI memcmp", at: 0x8080910c, old: b"\x4b\x9e\x0d\x80", new: b"\x0b\x97\x02\x80" },
    Patch { name: "vm_fault_enter", at: 0x800844e2, old: b"\xd7\xf8\x18\xb0", new: b"\x4f\xf0\x01\x0b" },
    Patch { name: "proc_enforce", at: 0x803fe20c, old: b"\x01\x00\x00\x00", new: b"\x00\x00\x00\x00" },
    Patch { name: "PE_i_can_has_debugger", at: 0x80391428, old: b"\x00\x00\x00\x00", new: b"\x01\x00\x00\x00" },
    Patch { name: "mount update check", at: 0x801030e8, old: b"\x3b\xd1", new: b"\x3b\xe0" },
    Patch { name: "nosuid of the root volume", at: 0x80102080, old: b"\x4f\xf6\x01\x31\xce\xf6\x8f\x51\x40\xf2\xf6\x42\xc1\xf2\x70\x22\x08\x40\x04\xea\x02\x01\x08\x43\x40\xf0\x08\x01", new: b"\x40\xf2\xf6\x42\xc1\xf2\x70\x22\x90\x43\x04\xea\x02\x01\x08\x43\x42\x04\x20\xf0\x08\x01\x58\xbf\x40\xf0\x08\x01" },
    Patch { name: "LwVM mapForIO", at: 0x80cca184, old: b"\xdb\xf8\x04\x01\x90\xf8\x20\x00", new: b"\x00\x20\x00\xbf\x00\xbf\x00\xbf" },
    Patch { name: "LwVM kernel configuration", at: 0x80cd204c, old: b"\xe9\xe9\x36\x80", new: b"\x43\xf6\x25\x80" },
    Patch { name: "vm_map_enter", at: 0x8008b8ec, old: b"\x21\xf0\x04\x01", new: b"\xaf\xf3\x00\x80" },
    Patch { name: "vm_map_protect", at: 0x8009199c, old: b"\x21\xf0\x04\x01", new: b"\xaf\xf3\x00\x80" },
    Patch { name: "csops", at: 0x8027f29a, old: b"\x00\xf0\x9f\x80\x00\x20", new: b"\xaf\xf3\x00\x80\x00\xbf" },
    // csops always reports CS_ENFORCEMENT, and dyld then ignores DYLD_INSERT_LIBRARIES (0x5506 in dyld). Only the
    // report changes. The second place adds the flag again for platform programs.
    Patch { name: "csops status", at: 0x8027f07e, old: b"\x46\xf4\x80\x58", new: b"\x4f\xea\x06\x08" },
    Patch { name: "csops status of platform programs", at: 0x8027f0ae, old: b"\x40\xf4\x80\x58", new: b"\x4f\xea\x00\x08" },
    Patch { name: "task_for_pid(0)", at: 0x802d8cd4, old: b"\x4d\xd0", new: b"\x00\xbf" },
    Patch { name: "convert_port_to_locked_task", at: 0x8002a90c, old: b"\x07\xd1", new: b"\x07\xe0" },
];

/// The table of checks that the Sandbox kext registers (`mac_policy_ops`).
const SANDBOX: u32 = 0x8103_a354;
/// Checks that are removed: name, offset in the table and the function that is there. The kernel skips
/// empty entries. `cred_label_update_execve` stays, because it also sets up the sandboxes of apps.
const HOOKS: [(&str, u32, u32); 37] = [
    ("file_check_mmap", 0x090, 0x80fb8165),
    ("mount_check_fsctl", 0x150, 0x80fb824b),
    ("mount_check_mount", 0x15c, 0x80fb82b5),
    ("mount_check_remount", 0x160, 0x80fb835b),
    ("mount_check_umount", 0x16c, 0x80fb83f1),
    ("vnode_check_rename", 0x1e0, 0x80fb8891),
    ("proc_check_fork", 0x278, 0x80fb9569),
    ("vnode_check_getattr", 0x3d4, 0x80fba33d),
    ("vnode_check_clone", 0x3e0, 0x80fba579),
    ("vnode_check_access", 0x3f0, 0x80fba8c1),
    ("vnode_check_chroot", 0x3f8, 0x80fba9a9),
    ("vnode_check_create", 0x3fc, 0x80fbaa19),
    ("vnode_check_deleteextattr", 0x400, 0x80fbabc9),
    ("vnode_check_exchangedata", 0x404, 0x80fbac47),
    ("vnode_check_exec", 0x408, 0x80fbad61),
    ("vnode_check_getattrlist", 0x40c, 0x80fbaf19),
    ("vnode_check_getextattr", 0x410, 0x80fbaf89),
    ("vnode_check_ioctl", 0x414, 0x80fbaffd),
    ("vnode_check_link", 0x420, 0x80fbb0c1),
    ("vnode_check_listextattr", 0x424, 0x80fbb2d9),
    ("vnode_check_open", 0x42c, 0x80fbb349),
    ("vnode_check_readlink", 0x438, 0x80fbb3ff),
    ("vnode_check_revoke", 0x444, 0x80fbb46f),
    ("vnode_check_setattrlist", 0x44c, 0x80fbb4df),
    ("vnode_check_setextattr", 0x450, 0x80fbb54f),
    ("vnode_check_setflags", 0x454, 0x80fbb5cd),
    ("vnode_check_setmode", 0x458, 0x80fbb661),
    ("vnode_check_setowner", 0x45c, 0x80fbb7a1),
    ("vnode_check_setutimes", 0x460, 0x80fbb811),
    ("vnode_check_stat", 0x464, 0x80fbb87d),
    ("vnode_check_truncate", 0x468, 0x80fbb8eb),
    ("vnode_check_unlink", 0x46c, 0x80fbb959),
    ("vnode_check_uipc_bind", 0x4c4, 0x80fbbc31),
    ("vnode_check_uipc_connect", 0x4c8, 0x80fbbca3),
    ("vnode_check_searchfs", 0x4e0, 0x80fbbe19),
    ("vnode_check_fsgetpath", 0x4f0, 0x80fbbf69),
    ("vnode_check_setacl", 0x500, 0x80fbc079),
];

/// Where the bytes of `at` are in the file.
fn offset(image: &macho::MachO, at: u32, len: usize) -> Option<usize> {
    let s = image.segments.iter().find(|s| at >= s.vmaddr && at - s.vmaddr < s.filesize)?;
    let from = at - s.vmaddr;
    (from as usize + len <= s.filesize as usize).then_some((s.fileoff + from) as usize)
}

/// Patches the unpacked kernel, or returns the first place that is not as expected and changes nothing.
pub fn apply(kernel: &mut [u8]) -> std::result::Result<(), String> {
    let image = macho::parse(kernel).map_err(|e: Error| e.to_string())?;
    let mut writes: Vec<(usize, Vec<u8>)> = Vec::with_capacity(PATCHES.len() + HOOKS.len());
    let hooks = HOOKS.iter().map(|(name, slot, function)| (*name, SANDBOX + slot, function.to_le_bytes().to_vec(), vec![0; 4]));
    let patches = PATCHES.iter().map(|p| (p.name, p.at, p.old.to_vec(), p.new.to_vec()));
    for (name, at, old, new) in patches.chain(hooks) {
        let found = offset(&image, at, old.len()).filter(|o| kernel[*o..][..old.len()] == old[..]);
        let Some(o) = found else { return Err(format!("this kernel is not the expected one at {at:#x} ({name})")) };
        writes.push((o, new));
    }
    for (at, new) in writes { kernel[at..][..new.len()].copy_from_slice(&new) }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Mach-O with one segment per place, holding the original bytes.
    fn kernel() -> Vec<u8> {
        let places: Vec<(u32, Vec<u8>)> = PATCHES.iter().map(|p| (p.at, p.old.to_vec()))
            .chain(HOOKS.iter().map(|h| (SANDBOX + h.1, h.2.to_le_bytes().to_vec()))).collect();
        let commands = 56 * places.len() + 84;
        let mut k = vec![0; 28 + commands];
        let put = |k: &mut Vec<u8>, at: usize, v: u32| k[at..at + 4].copy_from_slice(&v.to_le_bytes());
        for (at, v) in [(0, 0xfeed_face), (16, places.len() as u32 + 1), (20, commands as u32)] { put(&mut k, at, v) }
        for (i, (at, old)) in places.iter().enumerate() {
            let (c, file) = (28 + 56 * i, k.len() as u32);
            for (o, v) in [(0, 1), (4, 56), (24, *at), (28, old.len() as u32), (32, file), (36, old.len() as u32)] { put(&mut k, c + o, v) }
            k.extend(old);
        }
        let c = 28 + 56 * places.len();
        for (o, v) in [(0, 5), (4, 84)] { put(&mut k, c + o, v) }
        k
    }

    #[test]
    fn every_place_is_checked_before_anything_changes() {
        let stock = kernel();
        let mut patched = stock.clone();
        apply(&mut patched).unwrap();
        assert_ne!(patched, stock);
        assert!(apply(&mut patched.clone()).is_err(), "a patched kernel is not the expected one");
        let first = 28 + 56 * (PATCHES.len() + HOOKS.len()) + 84;
        for at in first..stock.len() {
            let mut k = stock.clone();
            k[at] ^= 1;
            let wrong = k.clone();
            assert!(apply(&mut k).is_err() && k == wrong, "byte {at}");
        }
        assert!(apply(&mut []).is_err());
    }
    #[test]
    fn replacements_keep_the_size_and_do_not_overlap() {
        let mut places: Vec<(u32, u32)> = PATCHES.iter().map(|p| { assert_eq!(p.old.len(), p.new.len(), "{}", p.name); (p.at, p.old.len() as u32) }).collect();
        places.extend(HOOKS.iter().map(|h| (SANDBOX + h.1, 4)));
        places.sort();
        assert!(places.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0));
    }
    /// `N42_IPSW=... cargo test --release -p n42-core the_users_kernel -- --ignored`
    #[test]
    #[ignore = "needs the user's restore image in N42_IPSW"]
    fn the_users_kernel_has_all_places() {
        use crate::storage::{ReadAt, zip::Zip};
        struct File(Vec<u8>);
        impl ReadAt for File {
            fn len(&self) -> u64 { self.0.len() as u64 }
            fn read_at(&self, at: u64, out: &mut [u8]) -> std::result::Result<(), crate::storage::IoError> { out.copy_from_slice(&self.0[at as usize..][..out.len()]); Ok(()) }
        }
        let zip = Zip::open(std::sync::Arc::new(File(std::fs::read(std::env::var("N42_IPSW").expect("N42_IPSW")).unwrap()))).unwrap();
        let member = zip.open_entry(zip.find("kernelcache.release.iphone5").unwrap()).unwrap().read_all(64 << 20).unwrap();
        let stock = crate::boot::unpack_kernel(&member).unwrap();
        let mut patched = stock.clone();
        apply(&mut patched).unwrap();
        let changed = stock.iter().zip(&patched).filter(|(a, b)| a != b).count();
        let most: usize = PATCHES.iter().map(|p| p.old.len()).sum::<usize>() + 4 * HOOKS.len();
        assert!(changed > 0 && changed <= most, "{changed} bytes changed");
    }
}
