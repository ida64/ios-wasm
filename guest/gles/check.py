#!/usr/bin/env python3
"""Checks the built library: file type, install name, versions, signature, code pointers and exports.

usage: check.py LIBRARY EXPORTS [STOCK]
STOCK is an optional list of the stock library's exports, one per line, to compare with.
"""
import subprocess, sys
import thumb

def run(*a):
    return subprocess.run(a, check=True, capture_output=True, text=True).stdout

lib, want = sys.argv[1], set(open(sys.argv[2]).read().split())
errors = []
if "armv7s" not in run("xcrun", "lipo", "-archs", lib).split():
    errors.append("not an armv7s file")
ident = run("xcrun", "otool", "-l", lib).split("cmd LC_ID_DYLIB")[1][:300]
for s in ("name /System/Library/Frameworks/OpenGLES.framework/OpenGLES", "current version 1.0.0",
          "compatibility version 1.0.0"):
    if s not in ident:
        errors.append(f"missing: {s}")
if subprocess.run(["codesign", "--verify", lib]).returncode:
    errors.append("the signature is not valid")
image = open(lib, "rb").read()
pointers = list(thumb.code_pointers(image))
if len(pointers) < 457 or not all(image[o] & 1 for o in pointers):
    errors.append("function pointers without the Thumb bit")
have = {l.split()[-1] for l in run("xcrun", "nm", "-gU", lib).splitlines() if l.strip()}
lists = [("export list", want)]
if len(sys.argv) > 3:
    lists.append(("stock library", set(open(sys.argv[3]).read().split())))
for name, names in lists:
    print(f"{name}: {len(names)} names, {len(names & have)} exported, missing {sorted(names - have)}, "
          f"additional {sorted(have - names)}")
    if names - have:
        errors.append(f"exports missing compared with the {name}")
sys.exit("\n".join(errors) if errors else 0)
