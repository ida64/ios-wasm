#!/usr/bin/env python3
"""Sets the Thumb bit in function pointers stored in data.

usage: thumb.py FILE
ld from Xcode 27 leaves bit 0 clear in armv7 data pointers to Thumb functions (tables and Objective-C method
lists), so calling through them would switch to ARM state and crash. Code addresses built by instructions are
right. All code of this library is Thumb, so every rebased pointer into __TEXT,__text must be odd.
"""
import struct, sys

def uleb(d, at):
    v = shift = 0
    while True:
        b = d[at]
        at += 1
        v |= (b & 0x7f) << shift
        shift += 7
        if not b & 0x80:
            return v, at

def rebases(d, start, size, segments):
    """File offsets of all rebased pointers, from the LC_DYLD_INFO opcodes."""
    at, end, seg, off = start, start + size, 0, 0
    while at < end:
        op, imm = d[at] & 0xf0, d[at] & 0xf
        at += 1
        count, skip = 0, 0
        if op == 0x00:
            return
        elif op == 0x10:
            assert imm == 1  # pointer
        elif op == 0x20:
            seg = imm
            off, at = uleb(d, at)
        elif op == 0x30:
            n, at = uleb(d, at)
            off += n
        elif op == 0x40:
            off += imm * 4
        elif op == 0x50:
            count = imm
        elif op == 0x60:
            count, at = uleb(d, at)
        elif op == 0x70:
            count = 1
            skip, at = uleb(d, at)
        elif op == 0x80:
            count, at = uleb(d, at)
            skip, at = uleb(d, at)
        else:
            raise ValueError(f"rebase opcode {op:#x}")
        for _ in range(count):
            yield segments[seg] + off
            off += 4 + skip

def code_pointers(d):
    """File offsets of all data pointers into __TEXT,__text."""
    ncmds = struct.unpack_from("<I", d, 16)[0]
    at, segments, text, info = 28, [], None, None
    for _ in range(ncmds):
        cmd, n = struct.unpack_from("<II", d, at)
        if cmd == 1:
            segments.append(struct.unpack_from("<I", d, at + 32)[0])
            for s in range(struct.unpack_from("<I", d, at + 48)[0]):
                q = at + 56 + 68 * s
                if d[q:q + 16].rstrip(b"\0") == b"__text":
                    text = struct.unpack_from("<II", d, q + 32)
        if cmd in (0x22, 0x80000022):
            info = struct.unpack_from("<II", d, at + 8)
        at += n
    for o in rebases(d, *info, segments):
        if 0 <= struct.unpack_from("<I", d, o)[0] - text[0] < text[1]:
            yield o

def main(path):
    d = bytearray(open(path, "rb").read())
    fixed = 0
    for o in list(code_pointers(d)):
        fixed += not d[o] & 1
        d[o] |= 1
    open(path, "wb").write(d)
    print(f"{path}: Thumb bit set in {fixed} pointers")

if __name__ == "__main__":
    main(sys.argv[1])
