#!/usr/bin/env python3
"""Adds an ad hoc code signature with one SHA-1 code directory, the form the stock system libraries of iOS 10
have, to a thin 32-bit Mach-O file.

usage: sign.py FILE IDENTIFIER
codesign can no longer write SHA-1 on its own. The output depends only on the input.
"""
import hashlib, struct, sys

PAGE = 4096
LC_SEGMENT, LC_CODE_SIGNATURE = 1, 0x1d

def blob(magic, body):
    return struct.pack(">II", magic, 8 + len(body)) + body

def directory(image, ident, requirements):
    ident = ident.encode() + b"\0"
    pages = [hashlib.sha1(image[i:i + PAGE]).digest() for i in range(0, len(image), PAGE)]
    special = [hashlib.sha1(requirements).digest(), bytes(20)]  # slots -2 (requirements), -1 (Info.plist)
    head = 48
    hashes = head + len(ident) + 20 * len(special)
    # version, flags (ad hoc), hash offset, identifier offset, special slots, code slots, code limit,
    # hash size, hash type (SHA-1), platform, log2 page size, spare, scatter offset
    body = struct.pack(">7I4B2I", 0x20100, 2, hashes, head, len(special), len(pages), len(image), 20, 1, 0, 12, 0, 0)
    return blob(0xfade0c02, body + ident + b"".join(special) + b"".join(pages))

def main(path, ident):
    d = bytearray(open(path, "rb").read())
    magic, _, _, _, ncmds, size, _ = struct.unpack_from("<7I", d)
    assert magic == 0xfeedface, "not a thin 32-bit Mach-O file"
    at, linkedit, first = 28, None, len(d)
    for _ in range(ncmds):
        cmd, n = struct.unpack_from("<II", d, at)
        assert cmd != LC_CODE_SIGNATURE, "already signed"
        if cmd == LC_SEGMENT:
            if d[at + 8:at + 24].rstrip(b"\0") == b"__LINKEDIT":
                linkedit = at
            for s in range(struct.unpack_from("<I", d, at + 48)[0]):
                offset = struct.unpack_from("<I", d, at + 56 + 68 * s + 40)[0]
                if offset:
                    first = min(first, offset)
        at += n
    assert linkedit and at + 16 <= first, "no room for the load command"
    d += bytes(-len(d) % 16)
    start = len(d)
    requirements = blob(0xfade0c01, struct.pack(">I", 0))
    cms = blob(0xfade0b01, b"")
    pages = (start + PAGE - 1) // PAGE
    cd_len = 8 + 40 + len(ident) + 1 + 20 * (2 + pages)
    total = 12 + 3 * 8 + cd_len + len(requirements) + len(cms)
    room = total + -total % 16
    struct.pack_into("<4I", d, at, LC_CODE_SIGNATURE, 16, start, room)
    struct.pack_into("<II", d, 16, ncmds + 1, size + 16)
    file_off = struct.unpack_from("<I", d, linkedit + 32)[0]
    length = start + room - file_off
    struct.pack_into("<I", d, linkedit + 28, (length + PAGE - 1) & -PAGE)
    struct.pack_into("<I", d, linkedit + 36, length)
    cd = directory(bytes(d), ident, requirements)
    assert len(cd) == cd_len
    offset, index = 12 + 3 * 8, b""
    for slot, b in ((0, cd), (2, requirements), (0x10000, cms)):
        index += struct.pack(">II", slot, offset)
        offset += len(b)
    d += struct.pack(">3I", 0xfade0cc0, total, 3) + index + cd + requirements + cms
    d += bytes(room - total)
    open(path, "wb").write(d)
    print(f"{path}: cdhash {hashlib.sha1(cd).hexdigest()}")

if __name__ == "__main__":
    main(*sys.argv[1:])
