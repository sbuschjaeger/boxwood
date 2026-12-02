#!/usr/bin/env bash
# Checks the code style of STYLE.md for every tracked C++ file: the formatting
# (clang-format) and the names (clang-tidy). Exits non-zero on any finding.
#   tools/check_style.sh          check
#   tools/check_style.sh --fix    format and fix names in place (case only)
# The binaries can be chosen with CLANG_FORMAT, CLANG_TIDY and RUN_CLANG_TIDY.
set -euo pipefail
cd "$(dirname "$0")/.."

clang_format=${CLANG_FORMAT:-clang-format}
clang_tidy=${CLANG_TIDY:-clang-tidy}
run_clang_tidy=${RUN_CLANG_TIDY:-run-clang-tidy}
jobs=${JOBS:-8}
fix=0
[[ "${1:-}" == "--fix" ]] && fix=1

mapfile -t files < <(git ls-files '*.cpp' '*.hpp' '*.cu')
echo "$("$clang_format" --version | head -1); $("$clang_tidy" --version | grep -m1 -i version)"

# Formatting.
if ((fix)); then
  "$clang_format" -i "${files[@]}"
  format_ok=1
elif "$clang_format" --dry-run -Werror "${files[@]}"; then
  format_ok=1
else
  format_ok=0
fi

# Names. clang-tidy needs the compile commands; the NEON backend only compiles
# for ARM, and the binding needs Python, so the style preset leaves it out.
cmake --preset style >/dev/null
mapfile -t sources < <(git ls-files 'src/*.cpp' 'tests/*.cpp' | grep -v 'src/kernels/neon.cpp')
log=$(mktemp)
trap 'rm -f "$log"' EXIT
tidy_args=(-p build/style -quiet -j "$jobs" -clang-tidy-binary "$clang_tidy" -extra-arg=-std=c++20)
((fix)) && tidy_args+=(-fix)
"$run_clang_tidy" "${tidy_args[@]}" "${sources[@]/#/$PWD/}" >"$log" 2>&1 || true
findings=$(grep -cE "(warning|error):" "$log" || true)
((findings > 0)) && grep -E "(warning|error):" "$log" | sort -u

if ((fix)); then
  echo "formatted; clang-tidy fixed what it could, $findings finding(s) before the fixes"
  exit 0
fi
((format_ok)) && echo "formatting: ok" || echo "formatting: files differ from clang-format (run tools/check_style.sh --fix)"
((findings == 0)) && echo "names: ok" || echo "names: $findings finding(s)"
((format_ok && findings == 0))
