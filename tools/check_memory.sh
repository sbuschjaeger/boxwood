#!/usr/bin/env bash
# Runs the C++ tests and the C++ example (examples/02-cpp-serving, against the installed library) under
# Valgrind's memcheck and fails on any memory error or leak (definite or indirect). Builds the valgrind
# preset: release with debug info and without the sanitizers, which do not work together with Valgrind.
# Valgrind emulates no AVX-512, so under it the backends are AVX2 and scalar at most.
#   tools/check_memory.sh
# The binary can be chosen with VALGRIND, the build threads with JOBS (default 8).
set -euo pipefail
cd "$(dirname "$0")/.."

valgrind=${VALGRIND:-valgrind}
jobs=${JOBS:-8}
"$valgrind" --version

cmake --preset valgrind >/dev/null
cmake --build build/valgrind -j "$jobs"
cmake --install build/valgrind --prefix build/valgrind/prefix >/dev/null
cmake -S examples/02-cpp-serving -B build/valgrind/example -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_PREFIX_PATH="$PWD/build/valgrind/prefix" >/dev/null
cmake --build build/valgrind/example -j "$jobs"

# nouserintercepts: Valgrind keeps the operator new the test program defines itself (tests/cpp/
# count_allocations.cpp counts the allocations with it) instead of replacing it; it calls malloc, which
# Valgrind still tracks, so every allocation is checked as before.
memcheck=("$valgrind" --tool=memcheck --leak-check=full --show-leak-kinds=definite,indirect
          --errors-for-leak-kinds=definite,indirect --error-exitcode=1 --quiet
          --soname-synonyms=somalloc=nouserintercepts)
echo "memcheck: build/valgrind/boxwood_test"
"${memcheck[@]}" build/valgrind/boxwood_test
echo "memcheck: build/valgrind/example/main examples/models/binary"
"${memcheck[@]}" build/valgrind/example/main examples/models/binary
echo "memcheck: no memory errors, no leaks"
