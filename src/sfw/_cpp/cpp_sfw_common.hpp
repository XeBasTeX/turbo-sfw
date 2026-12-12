// Umbrella header for the shared SFW C++ backbone.
//
// Individual components live in modular headers under src/sfw/_cpp/ inside
// `namespace sfw`:
//   types.hpp          Eigen RowMajor aliases, SFWResult, parallel_for
//   grid.hpp           GridSpec coordinate geometry & bilinear sampling
//   fft.hpp            FftEngine concept, FFTW3/kissfft engines, LRU PlanCache
//   atoms.hpp          AtomSet<T> (prune, merge, compact, unit packing)
//   forward_model.hpp  ForwardOperator concept, PSF builders, Parseval, scatter
//   objective.hpp      PenaltyPolicy concept & zero-alloc convex/joint eval
//   sfw.hpp            SFWConfig, InnerSolver concept, SFW loop, batch driver
//   splat.hpp          Separable 2D Gaussian splat renderer

#pragma once

#include "atoms.hpp"
#include "fft.hpp"
#include "forward_model.hpp"
#include "grid.hpp"
#include "objective.hpp"
#include "sfw.hpp"
#include "splat.hpp"
#include "types.hpp"
