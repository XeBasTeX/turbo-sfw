# Benchmarks

## Current results

`examples/bench_epfl_gt.py` scores `sfw.reconstruct_stack` against the ground
truth of the EPFL SMLM challenge dataset
[`MT0.N1.HD`](https://srm.epfl.ch/srm/dataset/challenge-3D-simulation/MT0.N1.HD/index.html):
simulated microtubules imaged with an experimental PSF, 2500 frames of 64×64
pixels of 100 nm. The score uses 500 frames that were not used to choose the
defaults. The PSF width is estimated from the data (1.51 px) and
`lambda_scale` is the default, 3.

| | `cpp` | `ceres` |
|---|---|---|
| Jaccard at 100 nm | 0.565 | 0.564 |
| recall / precision at 100 nm | 0.617 / 0.870 | 0.617 / 0.868 |
| RMSE at 100 nm | 34.1 nm | 34.1 nm |
| Jaccard at 250 nm | 0.630 | 0.627 |
| RMSE at 250 nm | 51.6 nm | 51.5 nm |
| challenge-style Jaccard | 0.788 | 0.784 |
| challenge-style recall / precision | 0.849 / 0.917 | 0.847 / 0.913 |
| detections per frame | 8.9 | 8.9 |
| iterations per frame | 10.6 | 10.7 |
| frames ending `certificate` / `stalled` | 454 / 46 | 379 / 121 |
| time for 500 frames | 1.8 s | 1.6 s |

Measured in December 2026 on a 12-core Apple M2 Max with all cores in use. The
time includes background removal. Detections are matched one-to-one to the
true molecules within the given radius, greedily by distance. The challenge's
own assessment tool works differently, so these scores cannot be compared with
its leaderboard.

The challenge-style score follows the challenge's assessment (Sage et al.,
*Nature Methods* 16, 387–395, 2019, Methods): true emitters and detections
within 450 nm of the border are left out, only the 75 % brightest activations
of the dataset count, and the matching radius is 250 nm. A detection paired to
a dimmer activation counts neither as a true nor as a false positive.

With 500 frames, each Jaccard index has a 95 % interval of about ±0.012
(0.552 to 0.577 at 100 nm for `cpp`), from resampling frames; the script prints
it. Differences smaller than that, such as between the two backends above, are
within noise.

The test frames are every fifth frame from frame 2, and the 100 tuning frames
every 25th from frame 0. A molecule often stays on for several frames: 56 % of
true emitters are still at the same position one frame later, 10 % five frames
later. About 9 % of test emitters therefore also appear in a tuning frame, with
different noise. Only two parameters are tuned, so this leaks little, and the
defaults hold without the test frames: on the 1900 frames in neither set, the
estimated width with `lambda_scale` 3 has the best Jaccard index at 100 nm of 30
settings tried (σ 1.3 to 1.8 px, `lambda_scale` 1.5 to 4), tied with two
neighbours.

The results are the same, bit for bit, on every run and for any number of
threads. Until December 2026 FFTW chose its plans by timing candidates
(`FFTW_MEASURE`), so two runs, or two threads, could get different plans that
rounded differently; frames near the `max_eta = 1` threshold then stopped at a
different iteration, and scores moved by about 0.003 between runs. The plans
are now chosen without timing (`FFTW_ESTIMATE`), which is no slower on these
frames. A different machine, compiler or FFTW build can still round
differently.

## Reproducing

The script expects the stack at `data_smlm/MT0.N1.HD-2D-Exp.tif` (use
`--stack` for another path). It downloads the ground truth, `activations.csv`,
on the first run and caches it.

```bash
uv run python examples/bench_epfl_gt.py                  # cpp backend
uv run python examples/bench_epfl_gt.py --backend ceres
uv run python examples/bench_epfl_gt.py --tune           # try other sigma and lambda_scale on 100 other frames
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
thread builds its own FFTW plans the first time it meets a frame size, with
`FFTW_ESTIMATE` so that every thread gets the same plan.

## What limits the score

On the 500 test frames (6282 true emitters, 12.6 per frame), recall at 100 nm
depends mostly on how far an emitter is from the focal plane, how bright it
is, and how close its nearest neighbour is:

| | recall |
|---|---|
| \|z\| < 150 nm / 300–450 nm / > 450 nm | 0.73 / 0.49 / 0.10 |
| intensity < 1000 / > 5000 photons | 0.05 / 0.84 |
| nearest neighbour < 150 nm / > 450 nm | 0.45 / 0.67 |
| near focus (\|z\| < 300 nm), > 2000 photons, no neighbour within 450 nm (23 % of emitters) | 0.99 |

The images are 2D projections of a sample 1.5 µm deep, so emitters far from
focus are blurred into the background.

A measured PSF does not help. The challenge's bead z-stack for this modality
(`z-stack-Beads-2D-Exp`) fits the data's in-focus spots better than a Gaussian
(relative L2 difference 0.10 against 0.17), with much heavier tails. Used as a
`KernelPSF`, averaged over a range of depths or cut to its core, and with
`lambda_scale` tuned on the 100 tuning frames, it scored at best 0.566 at 100 nm
and 0.780 challenge-style on the test frames, against 0.565 and 0.792 for the
Gaussian with the estimated width, and ran 2.5 to 8 times slower. One 2D model
has to stand in for spots at every depth, and the Gaussian's estimated width
already averages over them.

Splitting atoms after the solve does not help either. Compared with isolated
emitters of the same depth and brightness, neighbours cause about 250 extra
misses at 100–300 nm (4 % of emitters) and 230 under 100 nm, which is less than
a pixel. The typical miss is a dim emitter next to a bright one (a median 32 %
of the pair's photons), with the detection near the bright one. A local
two-atom refit, kept when χ² drops by more than a share of the atom's energy
and when the smaller atom would pass the certificate threshold on its own,
never raised recall above 0.619. Without the second test, precision fell from
0.87 to 0.58. With the PSF mismatch, a bright atom fits better as two
Gaussians whether or not a neighbour is there.

## Earlier measurements

The measurements below were made between March and June 2026, before several
changes that affect speed:

- the signed stopping rule and the default `lambda_scale` of 3, which cut the
  iterations per frame on EPFL data from 160 to about 13;
- the smooth forward model (December 2026), which brought them down to about
  10, each a little more expensive;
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
