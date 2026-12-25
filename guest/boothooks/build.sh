#!/bin/sh
# Builds the program that runs packages' boot hooks (armv7s, iOS 10).
# usage: guest/boothooks/build.sh [OUTDIR]      default OUTDIR: target/guest
# Works like guest/firstboot/build.sh. scripts/cydia-bundle.mjs puts the result into the Cydia archive,
# and storage::prepare signs it.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/../../target/guest"}
mkdir -p "$out/obj"
export ZERO_AR_DATE=1 LC_ALL=C

"$(xcrun -f clang)" -target armv7s-apple-ios10.0 -marm -Os -std=gnu11 -ffreestanding -nostdlibinc \
    -fno-stack-protector -Wall -Wextra -Werror -c "$here/boothooks.c" -o "$out/obj/boothooks.o"
symbols=$(nm -u "$out/obj/boothooks.o" | tr -s ' \n' ',' | sed 's/^,//; s/,$//')
cat > "$out/obj/boothooks.tbd" <<TBD
--- !tapi-tbd
tbd-version:     4
targets:         [ armv7s-ios ]
install-name:    '/usr/lib/libSystem.B.dylib'
exports:
  - targets:         [ armv7s-ios ]
    symbols:         [ $symbols, dyld_stub_binder ]
...
TBD
"$(xcrun -f ld)" -arch armv7s -platform_version ios 10.0 10.3 -dead_strip -S -x -reproducible \
    -o "$out/BootHooks" "$out/obj/boothooks.o" "$out/obj/boothooks.tbd"
if nm -m "$out/BootHooks" | grep -q '\[Thumb\]'; then
    echo "BootHooks contains Thumb code; its entry point would be entered in the wrong mode" >&2
    exit 1
fi
