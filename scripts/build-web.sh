#!/bin/sh
# Builds web/pkg/n42.wasm. Usage: scripts/build-web.sh [extra cargo arguments]
set -eu
cd "$(dirname "$0")/.."

# Threads need a standard library built with atomics, which only nightly can rebuild.
toolchain="${N42_TOOLCHAIN:-nightly-2026-12-20}"
if ! sysroot="$(rustc "+$toolchain" --print sysroot 2>/dev/null)" || [ ! -d "$sysroot/lib/rustlib/src/rust/library" ]; then
    echo "error: the threaded build needs $toolchain with the standard library source. Install both with:" >&2
    echo "  rustup toolchain install $toolchain --profile minimal --component rust-src" >&2
    exit 1
fi

cargo "+$toolchain" build --release -p n42-web --target wasm32-unknown-unknown -Zbuild-std=std,panic_abort "$@"
mkdir -p web/pkg/guest
cp "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/n42_web.wasm" web/pkg/n42.wasm

# The programs that are installed in the guest. Building them needs Xcode's command line tools.
if command -v xcrun > /dev/null; then
    guest/build.sh > /dev/null
    guest/firstboot/build.sh
    guest/boothooks/build.sh
    cp target/guest/HorizonSetup target/guest/OpenGLES web/pkg/guest/
else
    rm -f web/pkg/guest/*
    echo "warning: no xcrun, so the guest programs are missing: iOS will stop at its keybag and draw nothing" >&2
fi
echo "web/pkg/n42.wasm: $(wc -c < web/pkg/n42.wasm | tr -d ' ') bytes"
