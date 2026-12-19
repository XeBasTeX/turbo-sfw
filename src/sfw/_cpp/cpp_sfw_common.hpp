// Umbrella header for the shared SFW C++ backbone.
//
// Individual components live in modular headers under src/sfw/_cpp/ inside
// `namespace sfw`:
//   types.hpp          Eigen RowMajor aliases, SFWResult, parallel_for
//   grid.hpp           GridSpec coordinate geometry
//   fft.hpp            FftEngine concept, FFTW3/kissfft engines, LRU PlanCache
//   atoms.hpp          AtomSet<T> (prune, merge, compact, unit packing)
//   forward_model.hpp  ForwardOperator concept, PSF builders, Parseval, scatter
//   objective.hpp      PenaltyPolicy concept & zero-alloc convex/joint eval
//   sfw.hpp            SFWConfig, InnerSolver concept, SFW loop, batch driver
//   splat.hpp          Separable 2D Gaussian splat renderer

#pragma once

#include "atoms.hpp"         // IWYU pragma: export
#include "fft.hpp"           // IWYU pragma: export
#include "forward_model.hpp" // IWYU pragma: export
#include "grid.hpp"          // IWYU pragma: export
#include "objective.hpp"     // IWYU pragma: export
#include "sfw.hpp"           // IWYU pragma: export
#include "splat.hpp"         // IWYU pragma: export
#include "types.hpp"         // IWYU pragma: export
