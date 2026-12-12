# Benchmarks

## Current results

`examples/bench_epfl_gt.py` scores `sfw.reconstruct_stack` against the ground
truth of the EPFL SMLM challenge dataset
[`MT0.N1.HD`](https://srm.epfl.ch/srm/dataset/challenge-3D-simulation/MT0.N1.HD/index.html):
simulated microtubules imaged with an experimental PSF, 2500 frames of 64×64
pixels of 100 nm. The score uses 500 frames that were not used to choose the
defaults. The PSF width is estimated from the data (1.60 px) and
`lambda_scale` is the default, 3.

| | `cpp` | `ceres` |
|---|---|---|
| Jaccard at 100 nm | 0.473 | 0.480 |
| recall / precision at 100 nm | 0.559 / 0.755 | 0.567 / 0.757 |
| RMSE at 100 nm | 41.3 nm | 40.4 nm |
| Jaccard at 250 nm | 0.566 | 0.572 |
| RMSE at 250 nm | 64.6 nm | 63.1 nm |
| detections per frame | 9.3 | 9.4 |
| iterations per frame | 14.5 | 14.3 |
| frames stopped by `max_iter` | 6 | 2 |
| time for 500 frames | 2.4 s | 2.0 s |

Measured in December 2026 on a 12-core Apple M2 Max with all cores in use. The
time includes background removal. Detections are matched one-to-one to the
true molecules within the given radius, greedily by distance. The challenge's
own assessment tool works differently, so these scores cannot be compared with
its leaderboard.

## Reproducing

The script expects the stack at `data_smlm/MT0.N1.HD-2D-Exp.tif` (use
`--stack` for another path). It downloads the ground truth, `activations.csv`,
on the first run and caches it.

```bash
uv run python examples/bench_epfl_gt.py                  # cpp backend
uv run python examples/bench_epfl_gt.py --backend ceres
uv run python examples/bench_epfl_gt.py --tune           # pick sigma and lambda_scale on 100 other frames first
uv run python examples/bench_epfl_gt.py --json out.json  # also save the numbers
```

Two smaller scripts time the solver itself:

- `experiments/benchmark/bench_cpp_backends.py` runs both backends on one frame
  of `data_smlm/real_data_smlm.tif` with the same settings.
- `experiments/benchmark/bench_fft_vs_eigen.py` and the C++ program
  `bench_fft_vs_eigen.cpp` next to it compare FFTW with the bundled kissfft.

On macOS, set `KMP_DUPLICATE_LIB_OK=TRUE` when Ceres and NumPy each load their
own copy of `libomp`.

## How batches run in parallel

`Runner.run_batch`, which `reconstruct_stack` uses, hands all frames to the
extension's `run_sfw_batch`. It reads the frames in place without copying,
releases the GIL, and starts `n_threads` threads (all cores when it is 0).
Each thread takes the next unsolved frame from a shared atomic counter. Each
thread builds its own FFTW plans with `FFTW_MEASURE` the first time it meets a
frame size, so the first batch is slower than later ones.

## Earlier measurements

The measurements below were made between March and June 2026, before several
changes that affect speed:

- the signed stopping rule and the default `lambda_scale` of 3, which cut the
  iterations per frame on EPFL data from 160 to about 14;
- the linear convolution and the per-atom data term (December 2026), about
  20 % faster on the EPFL run above;
- the current compiler flags (see below).

The repository then also held JAX, PyTorch and Julia implementations, and the
scripts that produced these tables. They are gone, so the numbers cannot be
rerun. They are kept as a record of how the backends compared at the time.

### Synthetic frames, 2 to 60 sources

Synthetic 64×64 frames with a Gaussian PSF (σ = 0.05 in unit coordinates),
sources on a regular grid with amplitude 1, 20 L-BFGS iterations per inner
step, median of 5 runs. Julia `sfw4blasso` is left out above 20 sources or
N = 128: it uses dense BFGS and integrates the PSF over each pixel with `erf`,
which costs O(K²·N²) per evaluation against O(K·N² log N) here.

| sources | JAX (ms) | cppoptlib (ms) | Ceres (ms) |
|---|---|---|---|
| 2 | 36.0 | 7.2 | 1.7 |
| 10 | 94.1 | 86.6 | 15.0 |
| 20 | 97.3 | 118.1 | 36.5 |
| 30 | 280.2 | 212.2 | 58.7 |
| 40 | 352.6 | 329.1 | 77.8 |
| 50 | 444.9 | 433.6 | 99.0 |
| 60 | 574.3 | 483.3 | 124.6 |

With 10 sources and frames from 16×16 to 512×512:

| N | JAX (ms) | cppoptlib (ms) | Ceres (ms) |
|---|---|---|---|
| 16 | 40.6 | 3.8 | 1.3 |
| 64 | 94.3 | 88.7 | 14.1 |
| 128 | 309.3 | 475.8 | 67.0 |
| 256 | 1336.6 | 2174.4 | 509.4 |
| 384 | 2317.3 | 7075.3 | 1010.6 |
| 512 | 4420.7 | 16940.2 | 2976.7 |

cppoptlib used the More–Thuente line search in both tables.

### Why cppoptlib was slow with More–Thuente

On a three-source synthetic frame Ceres was 3 to 12 times faster than
cppoptlib (median over 8 runs, setup excluded):

| N | cppoptlib | Ceres |
|---|---|---|
| 32 | 3.5 ms | 1.1 ms |
| 64 | 83.9 ms | 7.0 ms |
| 128 | 466.7 ms | 48.4 ms |
| 256 | 2975.1 ms | 303.9 ms |

The final energies differed by at most 2e-8. The cost came from the L1 term: the
objective has a kink wherever an amplitude crosses zero, where More–Thuente
cannot meet the strong Wolfe curvature condition. It then used its full
budget of 20 function evaluations on almost every L-BFGS step. At 142 SFW
iterations, two solves per iteration and 20 L-BFGS steps per solve, that is
about 113,600 forward passes per frame. At 0.16 ms each for N = 128 this
predicts 18.2 s per frame; the measured time was 18.3 s. Ceres's line search
accepts an approximate Wolfe point and needed 3 to 5 evaluations.

Switching cppoptlib to the Hager–Zhang line search, which also accepts an
approximate Wolfe point, brought one 64×64 frame with 10 sources from 86.6 ms
to 14.7 ms. A later fix (commit `8f7b6a5`) found that the cppoptlib wrapper had
disabled L-BFGS's own stopping tests, so every inner solve ran to its
iteration cap. With those tests back, More–Thuente took 1.8 s on one real
frame against 14.3 s for Hager–Zhang, which uses about 8 times more function
evaluations per step, for the same reconstruction (commit `833cdf4`). It has
been the `cpp` default since. Hager–Zhang is still available as
`SolverOptions(line_search="hager_zhang")`.

### Real frames, 500 at a time

500 frames of `data_smlm/real_data_smlm.tif` (128×128, uint16), background
removed with `photutils.Background2D`, σ = 0.0117 in unit coordinates, 160 SFW
iterations, 20 L-BFGS iterations, 12 cores.

| backend | line search | wall time | median per frame | sources per frame |
|---|---|---|---|---|
| JAX | | 189.7 s | 375 ms | 160.0 |
| cppoptlib | More–Thuente | 790.8 s | 18,337 ms | 142.4 |
| cppoptlib | Hager–Zhang | 219.2 s | 3,774 ms | 142.3 |
| Ceres | | 86.2 to 100.7 s | 1,942 to 2,279 ms | 142.4 |

JAX always reached the 160-source cap. It ran in float32, and the rounding
error in the residual kept the certificate above 1, so it never stopped early.
The two C++ backends stopped on the certificate at about 142 sources.

### One real frame, five implementations

Frame 0 of the same stack, 130 iterations, 20 L-BFGS iterations, history of
10, one warm-up run then one timed run, each implementation in its own process
(PyTorch and Ceres load conflicting copies of `libomp` on macOS). Measured
2026-06-08.

| implementation | iterations | time | final energy |
|---|---|---|---|
| Ceres (float64) | 130 | 787 ms | 8.7813 |
| cppoptlib (float64) | 130 | 1364 ms | 8.7441 |
| PyTorch (float64, CPU) | 130 | 2032 ms | 8.7532 |
| JAX (float32, CPU) | 130 | 3268 ms | 9.0611 |
| Julia `sfw4blasso` (float64) | 20 | 22,825 ms | 32.160 |

All runs stopped at the iteration cap, so the times are for the same number of
iterations; the reconstructions themselves may differ in quality. The float64
energies agree within 0.5 %; JAX's is higher because of float32. Julia was
stopped at 20 iterations because a run to 130 was estimated at 16 minutes. Its
energy is not comparable, since it integrates the PSF over each pixel.

## Compiler flags

The extensions are built with `-fno-math-errno -fno-signed-zeros
-fno-trapping-math -ffp-contract=fast`, not the full `-ffast-math`. Full
fast-math (reassociation, flush-to-zero) breaks the L1 subgradient at a = 0.
Wheels target `-mcpu=apple-m1`, `-march=armv8-a` or `-march=x86-64-v3`;
configure with `-DSFW_NATIVE_ARCH=ON` to build for the local CPU. Some earlier
measurements used `-O3 -march=native -ffast-math -fno-finite-math-only`.
