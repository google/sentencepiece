#!/usr/bin/env bash

set -u

cli=$1
model=$2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

limited="$tmp/limited.fb"
normal="$tmp/normal.fb"

(
  trap '' XFSZ
  ulimit -f 1
  "$cli" --model="$model" --output="$limited"
) >"$tmp/limited.out" 2>"$tmp/limited.err"
limited_rc=$?

if [ "$limited_rc" -eq 0 ]; then
  echo "Expected the limited write to fail, but the converter exited 0" >&2
  cat "$tmp/limited.out" "$tmp/limited.err" >&2
  exit 1
fi

if ! grep -F "Failed to write output model file: $limited" "$tmp/limited.err" >/dev/null; then
  echo "Missing output write diagnostic" >&2
  cat "$tmp/limited.out" "$tmp/limited.err" >&2
  exit 1
fi

"$cli" --model="$model" --output="$normal" >"$tmp/normal.out" 2>"$tmp/normal.err"
normal_rc=$?
if [ "$normal_rc" -ne 0 ] || [ ! -s "$normal" ]; then
  echo "Normal conversion failed" >&2
  cat "$tmp/normal.out" "$tmp/normal.err" >&2
  exit 1
fi
