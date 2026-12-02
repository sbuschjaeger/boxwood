# Numerics and int8 leaves

## Bit-exact backends

Floating-point addition is not associative: \((a + b) + c\) and \(a + (b + c)\) can differ in the last bit.
A SIMD kernel that sums the trees in a different order than the plain C++ code would give slightly different
margins on different CPUs. boxwood fixes the order by a rule that every backend follows:

1. the stored values (leaves, borders, CTR values) are float32, as in CatBoost;
2. prediction adds each tree's leaf value to a **float64** margin, in tree order;
3. fit, pruning and update compute in float64 and round to float32 (or int8) only when they write the leaves
   back.

So `predict_margin` gives the same bits on AVX-512, AVX2, NEON, the scalar backend and the CUDA backend, on every
platform and with any number of threads. The tests check this bit-exactly. float64 also keeps the sum of thousands of trees
accurate: the import matches CatBoost within \(10^{-5}\) relative on all 51 test tasks.

## Fits: the same bits everywhere

A CPU fit (`fit`, `prune`, `update`) uses no function of the math library. The logistic and softmax losses compute
`exp`, `log` and `log1p` themselves, with plain float64 operations: a range reduction, a polynomial, and the
exponent set through the bits, accurate to a few ulp. Adam's \(\beta^t\) is a product. These are IEEE
operations, which every CPU rounds the same, so a fit gives the same bits on every system (Linux, macOS, Windows),
compiler and CPU, and with every number of threads. The losses run vectorized with AVX2 where the CPU has it and
give the same bits as without it. CI checks this with the hashes of fitted models in `tests/test_fit_bits.py`.

Compared with the math library's functions, a fit moves by a few ulp: on the reference cases of the tests, at most
\(2 \cdot 10^{-16}\) relative.

!!! note "`predict` uses the system's `exp`"
    The sigmoid and softmax that `predict` applies to the margins call `std::exp`. Linux (glibc), macOS and
    Windows round some of its results differently in the last bit, so the probabilities can differ by about
    \(10^{-16}\) between systems; on one system every backend and thread count gives the same bits.
    `predict_margin` uses only additions and is the same on every system.

## Fused multiply-add

A fused multiply-add computes \(a \cdot b + c\) with one rounding instead of two. GCC and Clang fuse by default
wherever the CPU has the instruction, which is all of 64-bit ARM, but x86-64 only when built with `-mfma` or
`-march=native`. So the same code would give different bits on ARM and on x86-64. boxwood therefore builds with
`-ffp-contract=off` (MSVC doesn't fuse by default), so the arithmetic rounds the same on every platform.

!!! warning "`BOXWOOD_FMA=ON` gives up bit-exactness"
    The CMake option `BOXWOOD_FMA=ON` lets the compiler fuse. The results then depend on the platform and the
    compiler, and `bw.bit_exact()` (`boxwood::bit_exact()` in C++) returns `False`. The tests then accept a
    difference of \(10^{-6}\) to the bit-exact reference instead of requiring the same bits.

    In our tests on x86-64 with `-mfma`, the predictions and the float32 leaves of a fit stayed bit-identical.
    Only the float64 losses and the bias of a fit moved, by at most \(3 \cdot 10^{-16}\) relative. The gain is
    small: a fit of 300 trees on 20,000 observations took the same 44 ms (regression) and 91 instead of 93 ms
    (binary). Prediction only adds, so fusing doesn't change its speed.

    ```bash
    cmake --preset fma -DCMAKE_CXX_FLAGS=-mfma     # x86-64; on ARM the preset alone fuses
    python -m pip install . -C cmake.define.BOXWOOD_FMA=ON
    ```

## Int8 leaves

`set_leaf_type("int8")` stores each leaf value as a signed byte \(q \in [-127, 127]\) times a per-tree
**step** \(s_t\). Small leaves are not only a quarter of the memory; they can be looked up 16 at a time with byte
shuffles and summed as integers. The difficulty is the sum: trees of a boosted ensemble have very different
leaf sizes, so they need different steps, and values with different steps cannot be added as integers.

boxwood groups the trees into **blocks of 64**. Let \(M\) be the largest absolute leaf value of a block and
\(m_t\) that of tree \(t\). The block's coarsest step is \(s = M / 127\), and tree \(t\) gets

\[
s_t = s \cdot 2^{-d_t}, \qquad d_t = \max\{\, d \le 7 : m_t \le M \cdot 2^{-d} \,\},
\qquad q = \operatorname{round}(w / s_t).
\]

So each tree's step is within a factor 2 of its own best step \(m_t / 127\) (unless it is more than 128 times
smaller than the block's largest tree), and all steps of a block are powers of two apart. With
\(u = s / 128\) and the integer factor \(f_t = 2^{7 - d_t} \in \{1, 2, \dots, 128\}\):

\[
\sum_{t \in \text{block}} q_t\, s_t \;=\; u \cdot \underbrace{\sum_{t \in \text{block}} q_t f_t}_{\text{integer}} .
\]

The integer sum is at most \(64 \cdot 127 \cdot 128 < 2^{21}\) in absolute value, so it is exact in int32, and
the product with \(u\) (24 significant bits) needs at most 45 bits, so it is exact in float64. The prediction
adds one exact value per block to the float64 margin, in block order. Every backend gives the same bits by
construction, and the only rounding is one float64 addition per 64 trees.

## How far int8 moves a prediction

Rounding moves each leaf by at most half its step, so a margin moves by at most

\[
|F_{\text{int8}}(x) - F_{\text{float32}}(x)| \;\le\; \tfrac12 \sum_t s_t .
\]

In practice the errors of different trees partly cancel, and the change is far below the bound: for the
100-tree regression model of [the examples](../tutorials/index.md) the largest change of a margin over its 2,000
training observations is 0.019, with a target of standard deviation 2.2.

Int8 is a separate leaf type, not a default: the margins are close to float32 but not equal. `fit`, `update`
and pruning work in float64 also with int8 leaves and quantize the result again.
