#!/usr/bin/env bash
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
cd "$kit/../.."
work=$(mktemp -d "${TMPDIR:-/tmp}/xe-check.XXXXXXXX")
for name in test_b10_eos test_b8_pool test_b8;do
  "${CXX:-g++}" -std=c++20 -pthread -Isrc "tests/$name.cpp" -o "$work/$name"
  "$work/$name"
done
python3 -B "$kit/test9.py"
printf 'CPU checks passed. No inference run. Test binaries: %s\n' "$work"
