#!/bin/sh
# Builds the first-boot helper (armv7s, iOS 10).
# usage: guest/firstboot/build.sh [OUTDIR]      default OUTDIR: target/guest
# Needs Xcode's clang and ld. No SDK is used: the few system functions are declared in the source and
# listed below. The result is the same, byte for byte, for the same source and tools. It is signed
# when storage::prepare installs it.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/../../target/guest"}
mkdir -p "$out/obj"
export ZERO_AR_DATE=1 LC_ALL=C

cat > "$out/obj/firstboot.tbd" <<'TBD'
--- !tapi-tbd
tbd-version:     4
targets:         [ armv7s-ios ]
install-name:    '/usr/lib/libSystem.B.dylib'
exports:
  - targets:         [ armv7s-ios ]
    symbols:         [ ___error, _close, _dlopen, _dlsym, _dprintf, _environ, _open, _posix_spawn,
                       _read, _reboot, _sync, _unmount, _waitpid, dyld_stub_binder ]
...
TBD
# -marm: current versions of ld do not set the Thumb bit of the entry point.
"$(xcrun -f clang)" -target armv7s-apple-ios10.0 -marm -Os -std=gnu11 -ffreestanding -nostdlibinc \
    -fno-stack-protector -Wall -Wextra -Werror -c "$here/firstboot.c" -o "$out/obj/firstboot.o"
"$(xcrun -f ld)" -arch armv7s -platform_version ios 10.0 10.3 -dead_strip -S -x -reproducible \
    -o "$out/HorizonSetup" "$out/obj/firstboot.o" "$out/obj/firstboot.tbd"
if nm -m "$out/HorizonSetup" | grep -q '\[Thumb\]'; then
    echo "HorizonSetup contains Thumb code; its entry point would be entered in the wrong mode" >&2
    exit 1
fi
