#!/bin/sh
# Host-side tests of the encoder, with the address and undefined behaviour sanitizers.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
src=$here/..
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 "$src/gen.py" "$tmp"
cc -std=gnu11 -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=undefined -Wall -Wextra -DN42_TEST \
    -I"$tmp" -I"$src" -o "$tmp/encode_test" "$here/encode_test.c" "$tmp/entries.c" \
    "$src/encode.c" "$src/state.c" "$src/draw.c" "$src/pixels.c" "$src/query.c" "$src/surface.c" "$src/dispatch.c"
"$tmp/encode_test" "$src/ops.txt"
