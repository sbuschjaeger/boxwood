# boxwood code style

The goals, in this order: code that is **easy to understand**, **fast**, and **portable** to every target from a
GPU to an embedded system. The base is the [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/); where
they leave a choice open, this file decides. `.clang-format` and `.clang-tidy` enforce what a tool can check.

## General

- C++20 and the standard library; no other dependencies except nanobind (Python binding only).
- Must build with GCC, Clang and MSVC. No compiler extensions outside the SIMD backend files.
- No undefined behavior: no unaligned pointer casts (use `memcpy`), no signed overflow.
- Write the simplest code that does the task. Make a helper or an abstraction only when two places use it. No dead
  code, no placeholder files for later work.
- One fact in one place: if two functions must agree, they share the code.
- Measure before optimizing for speed; keep the hot path simple enough to measure.

## Naming

| What | Rule | Examples |
|---|---|---|
| Types: classes, structs, enums, aliases, concepts, type template parameters | `PascalCase`: every word starts with a capital letter, no underscores. An abbreviation is a word like any other | `ObliviousTreeEnsemble`, `KernelTables`, `OteView`, `CtrTable`, `Int8Leaves` |
| Functions, variables, parameters, data members, namespaces | `snake_case` | `predict_margin`, `n_trees`, `border_heap` |
| Private data members of a class | `snake_case_` with a trailing underscore, so an accessor can have the member's name | `tables_`, `n_outputs_` (read by `n_outputs()`) |
| Members of a struct (all public) | `snake_case`, no suffix | `Batch::numeric`, `FitResult::objective` |
| Constants (`constexpr`, `const` with static storage) | `snake_case`, like variables: `constexpr` already says it is a constant | `block_size`, `int8_tree_block` |
| Enumerators | `snake_case` (enum classes only) | `LeafType::float32`, `Task::multiclass` |
| Non-type template parameters | `snake_case` | `template <int n_tables>` |
| Macros | `ALL_CAPS` with the prefix `BW_` (or `BOXWOOD_` for build switches) | `BW_CHECK`, `BOXWOOD_AVX512_VBMI` |
| Files | `snake_case`, `.hpp` and `.cpp` | `kernel_tables.hpp` |

- **No Hungarian notation**: a name says what a value is, not its type (`n_trees`, not `iTrees` or `u32_trees`).
- **Counts** are `n_<things>` (`n_trees`, `n_outputs`, `n_obs`).
- **Length grows with scope.** One-letter names are fine for loop indices (`i`, `j`, `t`, `k`, `l`), for `T` as a
  template parameter, where the letter is the established notation (Adam's `m` and `v`, `x` and `y`, the gradient
  `g` and curvature `h`), and for locals that live only a few lines. Names that span a function or more are words:
  `backend`, `view`, `scratch`, not `be`, `v`, `s`.
- **Formula letters** (`K`, `T`, `F`, `J`, `S`, ...) are allowed as **local** names in math-heavy code, defined in
  a comment at the top of the function (`// K = outputs, T = trees`). Never as data members or parameters.
- Abbreviations only if a reader outside the project knows them (`ctr`, `simd`, `json`, `obs`); never by dropping
  letters inside a word.

## Types and data

- **float and double:** what is compared or stored is float32 (features, borders, leaves: CatBoost compares and
  stores in float32); what is summed or fitted is float64 (margins, targets, weights, the bias, all fit arithmetic).
- **Integers:** `size_t` for sizes and indices into memory; fixed-width types (`uint8_t`, `uint32_t`, `int64_t`)
  for stored arrays and the file format, where the width is part of the design; `int` for small counters. No
  signed overflow; avoid mixing signed and unsigned in one expression.
- **struct or class:** a struct for passive data whose fields vary independently (all public); a class when the
  members keep an invariant (private data, member functions).
- **Ownership:** one owner (a value, or `std::unique_ptr`). `std::shared_ptr<const T>` only for immutable data that
  copies share. A raw pointer or reference never owns.
- `const` and `constexpr` by default; initialize every variable where it is declared; `enum class`, not plain enums;
  `nullptr`; no C casts.

## Errors

- Errors are thrown only at the API boundary (import, `from_bytes`, input shapes) and only through
  `BW_CHECK(condition, message)`, which throws `boxwood::Error`.
- Kernels, the encoding and every other hot loop never check and never throw.

## Kernels and the hot path

These rules keep the prediction code portable to CUDA and to microcontrollers:

- Kernels see only raw pointers and plain structs (`OteView`, `BlockScratch`); no `std::vector`, no allocation, no
  exceptions, no virtual functions, no I/O, no threads. They include only `<cstdint>`, `<cstring>` and intrinsics.
- The SIMD files (`src/kernels/avx2.cpp`, `avx512.cpp`, `neon.cpp`) call no inline or template function with
  external linkage (`std::min`, `std::vector`, ...): the linker might keep their SIMD-compiled copy for the whole
  program. Helpers there have internal linkage. A ctest checks the object files.
- A prediction call allocates nothing once its workspace is warm. Dispatch goes through function tables
  (`Backend`), not virtual calls.
- Every backend returns the same bits as the scalar one (see `docs/site/explanations/numerics.md`).

## Files and headers

- `include/boxwood/` holds only the public API; everything else is in `src/` (`kernels/`, `io/`, `fit/`). Includes
  of project headers are paths relative to `src/` or `include/`.
- `#pragma once`. Headers are self-contained and include what they use.
- Include order: the file's own header, a blank line, standard headers, a blank line, project headers; each group
  sorted.
- No `using namespace` in headers.

## Functions

- Inputs before outputs; return values instead of output parameters where that costs no copy in the hot path.
- Cheap types by value, others by `const&`.
- A function over about 40 lines is a candidate for splitting.

## Comments

- Each public function has a `///` comment: what it does, its arguments, its errors. Each class and struct says
  what it is for.
- Comments explain how and why, for a reader who does not know the design documents. Do not repeat the code, and do
  not cite design documents or milestones.

## Style check

`tools/check_style.sh` checks the formatting (`clang-format`, `.clang-format`: Google style, 120 columns,
two-space indent, `Type* name`) and the names (`clang-tidy`, `.clang-tidy`: `readability-identifier-naming`) of every
tracked C++ file, and fails on any finding; CI runs it on every push and pull request. `tools/check_style.sh --fix`
formats the files and fixes the names where `clang-tidy` can (it only changes the case: a formula letter or a
leftover `k` prefix needs a human). The tools are LLVM 23; another major version may format differently
(`CLANG_FORMAT`, `CLANG_TIDY` and `RUN_CLANG_TIDY` select the binaries).

## Python

PEP 8, Google-style docstrings (`Args:`, `Returns:`, `Raises:`) for every public function and class.
