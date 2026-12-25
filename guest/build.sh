#!/bin/sh
# Builds the guest OpenGLES library and its self-test program (armv7s, iOS 10) from guest/gles, signed ad hoc.
# usage: guest/build.sh [OUTDIR]      default OUTDIR: target/guest
# Needs Xcode's command line tools (clang, ld, codesign) and python3. No SDK is used.
# The result is the same, byte for byte, for the same sources and tools.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/../target/guest"}
mkdir -p "$out/obj"
out=$(cd "$out" && pwd)
obj=$out/obj
src=$here/gles
export ZERO_AR_DATE=1 LC_ALL=C PYTHONDONTWRITEBYTECODE=1

python3 "$src/gen.py" "$obj"

clang=$(xcrun -f clang)
flags="-target armv7s-apple-ios10.0 -Os -std=gnu11 -ffreestanding -fbuiltin -nostdlibinc -fvisibility=hidden
       -fno-stack-protector -fno-common -Wall -Wextra -Wno-unused-parameter -Werror
       -I$obj -I$src -ffile-prefix-map=$here=guest -ffile-prefix-map=$out=out"

objects=
for f in encode state draw pixels query surface dispatch; do
    $clang $flags -c "$src/$f.c" -o "$obj/$f.o"
    objects="$objects $obj/$f.o"
done
$clang $flags -c "$obj/entries.c" -o "$obj/entries.o"
$clang $flags -c "$src/probe.S" -o "$obj/probe.o"
$clang $flags -fblocks -Wno-objc-root-class -c "$src/eagl.m" -o "$obj/eagl.o"
objects="$objects $obj/entries.o $obj/probe.o $obj/eagl.o"

install=/System/Library/Frameworks/OpenGLES.framework/OpenGLES
"$(xcrun -f ld)" -arch armv7s -platform_version ios 10.0 10.3 -dylib -install_name $install \
    -current_version 1.0.0 -compatibility_version 1.0.0 -exported_symbols_list "$obj/exports.txt" \
    -dead_strip -S -x -no_encryption -reproducible -o "$out/OpenGLES" $objects "$obj"/*.tbd

python3 "$src/thumb.py" "$out/OpenGLES"
python3 "$src/sign.py" "$out/OpenGLES" com.apple.opengles
python3 "$src/check.py" "$out/OpenGLES" "$obj/exports.txt"

# n42-selftest is run by hand inside the guest; it is not part of the installed system.
$clang $flags -fno-builtin-printf -c "$src/selftest.c" -o "$obj/selftest.o"
"$(xcrun -f ld)" -arch armv7s -platform_version ios 10.0 10.3 -execute -pie -dead_strip -S -x -no_encryption \
    -reproducible -o "$out/n42-selftest" "$obj/selftest.o" "$out/OpenGLES" "$obj"/*.tbd
python3 "$src/thumb.py" "$out/n42-selftest"
python3 "$src/sign.py" "$out/n42-selftest" n42-selftest
