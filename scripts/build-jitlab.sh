#!/bin/sh
# Builds target/jitlab.wasm for scripts/jit-lab.mjs, with the toolchain of scripts/build-web.sh.
set -eu
cd "$(dirname "$0")/.."
toolchain="${N42_TOOLCHAIN:-nightly-2026-12-20}"
cargo "+$toolchain" build --release -p n42-jitlab --target wasm32-unknown-unknown -Zbuild-std=std,panic_abort "$@"
mkdir -p target
lab="${JITLAB_OUT:-target/jitlab.wasm}"
cp "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/n42_jitlab.wasm" "$lab"

# The small programs, beside the module. programs: exclusives, self-modifying code, faults and
# floating point; patch: code changed under a running core; order: data in code pages; remap: TLB
# maintenance; switch: processes that take turns during flushes. Each source says which results are right.
linker=$(echo "$(rustc "+$toolchain" --print sysroot)"/lib/rustlib/*/bin/rust-lld)
for name in programs patch order remap switch; do
  out="$(dirname "$lab")/jit-$name"
  clang -target armv7a-none-eabi -c "scripts/jit-$name.S" -o "$out.o"
  "$linker" -flavor gnu -Ttext=0x80000000 -e 0x80000000 --oformat=binary "$out.o" -o "$out.bin"
  rm "$out.o"
done
