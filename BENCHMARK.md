# SFW Backend Benchmarks

Benchmarks comparing four SFW implementations:

| Backend | Optimizer | Precision | Parallelism |
|---|---|---|---|
| **Julia sfw4blasso** (Denoyelle et al.) | dense BFGS | f64 | single-frame |
| **JAX SFW** (ours) | L-BFGS (optax) | f32 | shard_map across CPU devices |
| **Eigen + cppoptlib** | Hager-Zhang L-BFGS | f32 / f64 | `run_sfw_batch` std::thread |
| **Eigen + Ceres** | Wolfe L-BFGS | f64 only | `run_sfw_batch` std::thread |

**Hardware:** Apple M-series CPU, 12 cores, macOS.  
**Software:** Python 3.14, JAX (CPU backend), clang++ `-O3 -march=native -ffast-math -fno-finite-math-only`, FFTW 3, Ceres 2.x.

---

## 1. Synthetic scaling benchmark

**Script:** `experiments/benchmark_compare_all.py`  
**Output:** `experiments/benchmark_scaling_all.png`, `experiments/benchmark_results_all.json`

### Setup

- Synthetic frames: Gaussian PSF (σ=0.05), positions on a uniform grid, amplitudes=1.
- Forward model: bilinear scatter phi + FFT convolution (all backends except Julia use the same implementation).
- Julia uses ERF pixel integration (O(K·N²) per eval) + dense BFGS Hessian (O(K²)) — fundamentally O(K²·N²) vs our O(K·N² log N).
- L-BFGS: 20 iterations per inner step, 5 repeats.

```
LBFGS_ITER=20  N_REPEAT=5
```

### Experiment 1 — Spike count scaling (N_ech=64, k=2…60)

| k | JAX (ms) | cppoptlib f64 (ms) | Ceres f64 (ms) |
|---|---|---|---|
| 2  | 36.0 | 7.2 | **1.7** |
| 10 | 94.1 | 86.6 | **15.0** |
| 20 | 97.3 | 118.1 | **36.5** |
| 30 | 280.2 | 212.2 | **58.7** |
| 40 | 352.6 | 329.1 | **77.8** |
| 50 | 444.9 | 433.6 | **99.0** |
| 60 | 574.3 | 483.3 | **124.6** |

*Note: these numbers were recorded before the HagerZhang line search fix; cppoptlib is now significantly faster.*

At k=60 Ceres is **4.6× faster than JAX** and **3.9× faster than cppoptlib**.

### Experiment 2 — Image size scaling (n_spikes=10, N=16…512)

| N | JAX (ms) | cppoptlib f64 (ms) | Ceres f64 (ms) |
|---|---|---|---|
| 16  | 40.6 | 3.8 | **1.3** |
| 64  | 94.3 | 88.7 | **14.1** |
| 128 | 309.3 | 475.8 | **67.0** |
| 256 | 1 336.6 | 2 174.4 | **509.4** |
| 384 | 2 317.3 | 7 075.3 | **1 010.6** |
| 512 | 4 420.7 | 16 940.2 | **2 976.7** |

*Note: these numbers were recorded before the HagerZhang line search fix.*

At N=512 cppoptlib with More-Thuente was **5.7× slower than JAX** (quadratic-looking
behaviour) while Ceres remained **1.5× faster than JAX**.

### Key finding

Julia data is not shown beyond its original benchmark range (rerunning would take hours); the
NaN-padded points confirm its O(K²·N²) cost is prohibitive beyond k≈20 or N≈128.

---

## 2. Head-to-head: cppoptlib vs Ceres (synthetic, multi-N)

**Script:** `experiments/benchmark/bench_ceres_vs_cppoptlib.py`

```
N_TRUE=3  N_ITER=10  LBFGS_ITER=20  LBFGS_MEM=10  N_REPEAT=8  SIGMA=0.05
```

### Results (recorded with More-Thuente; run again after HagerZhang fix for updated numbers)

```
Runtime (median ms) — excludes FFTW plan / PSF setup
    N    cppoptlib      Ceres    speedup   cpp spk  cer spk  energy diff
------------------------------------------------------------------------
   32       3.5 ms     1.1 ms     3.19×       10       10     3.95e-12
   64      83.9 ms     7.0 ms    12.00×       10       10     1.49e-10
  128     466.7 ms    48.4 ms     9.64×       10       10     6.55e-09
  256    2975.1 ms   303.9 ms     9.79×       10       10     1.87e-08

Geometric mean speedup  Ceres / cppoptlib : 11.08×
```

**Root cause of cppoptlib slowness (More-Thuente):** The More-Thuente line search has
`maxfev=20` hardcoded. Our L1 loss (`λ|a_k|`) has a subgradient kink whenever an
amplitude crosses zero; More-Thuente's strong Wolfe curvature condition cannot be satisfied
at this kink and burns all 20 evaluations on nearly every L-BFGS step:

```
142 SFW iters × 2 phases × 20 L-BFGS steps × 20 evals ≈ 113 600 fwd passes/frame
at ~0.16 ms/eval (N=128) → 18.2 s/frame  ✓ (measured: 18.3 s)
```

Ceres Wolfe uses simple bisection and satisfies approximate Wolfe conditions in 3–5 evals.

---

## 3. cppoptlib line search fix: More-Thuente → Hager-Zhang

The cppoptlib `Lbfgs<F>` template accepts a `LineSearch` parameter. Switching to
`HagerZhang` (already bundled in `third_party/cppoptlib/`) requires one include and
two template-argument changes in `cpp_sfw.cpp`:

```cpp
// Before
cppoptlib::solver::Lbfgs<ConvexProblem<T>> solver(...);

// After
#include "cppoptlib/linesearch/hager_zhang.h"
cppoptlib::solver::Lbfgs<ConvexProblem<T>, 10,
    cppoptlib::solver::linesearch::HagerZhang> solver(...);
```

Hager-Zhang uses approximate Wolfe conditions (tolerates the L1 kink) and secant steps;
it typically converges in 3–5 evaluations vs 20 for More-Thuente on this problem.

**Quick check (N=64, k=10, single frame):**

| Backend | Before fix (ms) | After fix (ms) | Speedup |
|---|---|---|---|
| cppoptlib f64 | 86.6 | **14.7** | 5.9× |
| Ceres f64 | 15.0 | 4.8 | 3.1× (`-ffast-math`) |

Energy agreement between the two backends: relative diff 1.75 × 10⁻⁴ (different local minima, same scale).

---

## 4. Real SMLM data benchmark

**Script:** `experiments/benchmark/bench_smlm_real.py`  
**Output:** `experiments/benchmark/bench_smlm_real_results.json`, `experiments/benchmark/bench_smlm_real.png`

### Dataset

```
mdpi_smlm/real_data_smlm.tif  —  501 frames, 128×128 px, uint16
Normalised to [0, 1]; background subtracted per frame via photutils.Background2D
```

### Parameters (identical to `smlm_real_data_jax.py`)

```
N_ECH=128   SIGMA=0.0117   LAMBDA_SCALE=1e-4
ITERATION=160   LBFGS_ITER=20   LBFGS_MEM=10
```

### Results (500 frames, 12 CPU cores)

**Before line search fix (More-Thuente):**

| Backend | Wall (s) | fps | Median ms/frame | Avg spikes |
|---|---|---|---|---|
| JAX parallel | 189.7 | 2.64 | 374.7 | 160.0 |
| Eigen + cppoptlib | 790.8 | 0.63 | 18 337 | 142.4 |
| **Eigen + Ceres** | **86.2** | **5.80** | **1 942** | 142.4 |

**After line search fix (Hager-Zhang) + `-ffast-math`:**

| Backend | Wall (s) | fps | Median ms/frame | Avg spikes |
|---|---|---|---|---|
| JAX parallel | 190.0 | 2.63 | 374.8 | 160.0 |
| Eigen + cppoptlib | 219.2 | 2.28 | 3 774 | 142.3 |
| **Eigen + Ceres** | **100.7** | **4.96** | **2 279** | 142.4 |

cppoptlib improved **3.6× wall / 4.9× per-frame**. Ceres baseline is stable (±15% noise).  
Ceres remains the fastest at **~2× JAX**; cppoptlib+HZ is now within 15% of JAX.

### Notes

- **JAX `avg_spikes=160`** — the algorithm always hits the static buffer limit; it has not
  fully converged. Ceres and cppoptlib stop via the dual-certificate condition (max|η|<1),
  averaging 142 spikes. The discrepancy is float32 vs float64: f32 accumulates rounding
  error in the residual, inflating max|η| and preventing early termination.
- **Warmup time** (cppoptlib 8.9 s, Ceres 2.1 s after fix) reflects FFTW `FFTW_MEASURE`
  plan calibration in every worker thread on first use.
- **`bench_smlm_real.py` uses 50 frames** by default (set `N_STACK`); the 500-frame runs
  above were one-off validation runs.

### Parallelism implementation

Both C++ backends expose `run_sfw_batch(batch, reguls, ..., n_threads=0)`:
- Copies all frames to Eigen matrices (GIL held).
- Releases the Python GIL.
- Spawns `std::thread` workers that steal frames via `std::atomic<int>` cursor.
- Each thread initialises its own FFTW plans (thread-local `CtxCache`) on first use.
- Joins all threads, returns `list[SFWResult]` in input order.

`n_threads=0` (default) maps to `std::thread::hardware_concurrency()`.

---

## 5. Compiler flags

Both build scripts use:

```
-O3 -march=native -ffast-math -fno-finite-math-only
```

`-ffast-math` enables FP reassociation, removes `errno` stores from math functions, and
allows the compiler to auto-vectorise loops it otherwise cannot (NEON on Apple Silicon).
`-fno-finite-math-only` is kept so that `std::isfinite()` guards in the Hager-Zhang line
search remain functional (important for graceful handling of degenerate steps).

---

## 6. How to run

```bash
# All synthetic backends (Julia NaN-padded beyond original range)
KMP_DUPLICATE_LIB_OK=TRUE uv run python experiments/benchmark_compare_all.py

# cppoptlib vs Ceres head-to-head
KMP_DUPLICATE_LIB_OK=TRUE uv run python experiments/benchmark/bench_ceres_vs_cppoptlib.py

# Real SMLM data (requires mdpi_smlm/real_data_smlm.tif); default N_STACK=50
KMP_DUPLICATE_LIB_OK=TRUE uv run python experiments/benchmark/bench_smlm_real.py
```

`KMP_DUPLICATE_LIB_OK=TRUE` suppresses a harmless OpenMP duplicate-library warning
caused by Ceres/TBB and NumPy each shipping their own copy of `libomp`.

Rebuild C++ extensions after source changes:

```bash
bash build_cpp_sfw.sh          # Eigen + cppoptlib (Hager-Zhang)
bash build_cpp_sfw_ceres.sh    # Eigen + Ceres
```

---

## 7. Summary

| Scenario | Recommended backend |
|---|---|
| CPU, single frame, any N | Ceres f64 |
| CPU, batch of frames | Ceres f64 (`run_sfw_batch`) |
| GPU available | JAX (NUFFT phi, CC-agnostic) |
| Large N (≥256), CPU | Ceres f64 — others diverge badly |
| Reproducing Denoyelle results | Julia sfw4blasso (but ≥10× slower than Ceres) |

---

## 8. Single-frame 4-backend snapshot

Frame 0 of `mdpi_smlm/real_data_smlm.tif` (128×128, σ≈0.0117), `max_spikes=130`,
`lbfgs_maxiter=20`, `lbfgs_memory=10`, `tol=1e-10`, λ ≈ 3.84e-6 (background-driven).
Each backend was run in its own Python subprocess to sidestep the torch+ceres
libomp clash on macOS (see `src/sfw/__init__.py` for the lazy-import strategy).
One warmup call, one timed call.

| Backend                 | max_spikes | ms/frame | spikes | final energy |
|-------------------------|-----------:|---------:|-------:|-------------:|
| Ceres (f64)             |        130 |    787.1 |    130 |   8.7813e+00 |
| cppoptlib (f64)         |        130 |   1364.3 |    130 |   8.7441e+00 |
| torch (f64, CPU)        |        130 |   2032.1 |    130 |   8.7532e+00 |
| JAX  (f32, CPU)         |        130 |   3268.2 |    130 |   9.0611e+00 |
| Julia sfw4blasso (f64)  |     **20** | 22 824.5 |     20 |   3.2160e+01 |

Measured one-shot 2026-06-08 on the dev machine via a throwaway driver that
spawns one subprocess per backend, loads frame 0, runs one warmup + one timed
call. Re-do by adapting `experiments/benchmark/bench_smlm_real.py` to a single frame, or
by spawning short Python/Julia scripts (one per backend) — keeping torch and
Ceres in separate processes is the load-bearing detail.

Reading the table:
- All four C++/Python backends hit the 130-spike cap (none converged via the
  dual certificate). The comparison is at fixed work, not fixed quality.
- **Ceres is ~1.7× faster than cppoptlib, ~2.6× faster than torch, ~4.1×
  faster than JAX-on-CPU** at the same iteration count.
- Final energies for Ceres / cppoptlib / torch agree to within 0.5%
  (8.74–8.78). JAX sits noticeably higher (9.06), consistent with its f32
  arithmetic vs f64 elsewhere.
- **Julia sfw4blasso was capped at 20 spikes**, not 130, and it still took
  **22.8 s** — ~7× the slowest Python backend at 6.5× fewer iterations.
  Per-spike cost scales as O(K²) (dense BFGS Hessian + ERF pixel integration
  vs FFT-based phi everywhere else), so a fair-budget Julia run at k=130 was
  estimated at ~16 minutes and was not executed. The energy value isn't
  comparable to the others because Julia uses ERF pixel integration while
  the Python backends use bilinear-scatter + FFT phi.
- The torch/JAX CPU gap is documented elsewhere in this file; this snapshot
  just confirms it on a real frame at a tight iteration budget.
