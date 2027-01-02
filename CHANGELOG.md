# Changelog

## Unreleased

- The refills with `refill_tol` stop on stagnation after more than 20
  refills (was 5): the residual after one PCG iteration is not 2 times below
  that of 20 refills earlier. On one year of data with flags and the orbital
  dipole, it drops by ~20 every 5 refills, by only 6-10 near 1e-15, and 5
  refills stopped runs that were still converging. (#106)
- The C++ SANEPIC has the same rule in `-Y`, and new options: `-o`
  (subtraction of the orbital dipole), `-r` (ECM fit of one gain per
  segment, or per detector with `-R 1`, normalized by the orbital dipole), `-x` (step along the
  degeneracy of the gains and the maps), `-V` (maps subtracted before the
  inpainting of the first iteration), and `-Q` / `-U` (tolerance and maximum
  of iterations of the CG of the inpainting, as `Gaps.fill_tol` and
  `fill_maxiter`; defaults 1e-12 and 1000). (#106)
- ECM calibration of the gains in the refills, as the C++ SANEPIC `-r`:
  `CalibrationParameters(method="ecm")` (one gain per `DetectorData`, normalized by
  the orbital dipole, `lambda_step=True` for the step along the degeneracy of
  the gains and the maps, C++ `-x`; the refills stop when also the gains
  change by less than `gain_tol`, default `0.1 sqrt(tol)`), and `Gaps.first_guess`, the maps m'
  subtracted before the fills of the first solve (C++ `-V`). The refills now
  reuse the GLS of the previous one (only the noise weights change) and the
  preconditioner of the conditional fills uses fast FFT lengths: the same
  maps within the tolerances, faster. (#107)
- New `Gaps.refill_acceleration` (default 5; 0: none, as the C++): from the
  fourth refill, the maps and the gains that start each refill are combined
  with those of the previous ones (Anderson acceleration). The same maps at
  convergence in fewer refills: on one year of 8 detectors with flags and a
  steep 1/f noise (α = 2), 24 instead of 91, and 26 instead of 118 for the ECM
  calibration. (#107)
- Fewer products in the PCG, with the same maps within the tolerance: the
  true residual (float64) is recomputed after 10 iterations, then at intervals
  that double while the residual of the recursion has not drifted from it,
  instead of every 10; a warm start with a
  known norm(b)^2 (the calibration iterations that reuse the GLS, the refills
  of the gaps) and nonzero prior means cost no product of their own. The
  calibration iterations that reuse the GLS keep the preconditioner of the
  template amplitudes (`GLS.set_templates(reuse_diagonal=True)`). (#105)

## 0.7.1 (2026-12-31)

- **Breaking**: `GLSParameters.pol` is replaced by `stokes`, the maps to solve
  for: `pol=True` is `stokes="IQU"` (default), `pol=False` is `stokes="I"`
  (also in lower case). The former name is removed, without an alias. (#103)
- Q/U-only maps for data with a rotating HWP: `GLSParameters(stokes="QU")` with
  the new noise model `HighPassNoise`, whose weights are zero below a cutoff
  between the frequencies of the intensity and those of the polarization. The
  intensity (also its structure below the pixel size), the dipole and the 1/f
  noise are removed without being modelled; I is not solved. After the idea of
  Sohn et al. 2026 (arXiv:2606.31720). Low-level `GLS`: `solve_i=False` and
  `flag_preconditioner="dense"`, the exact inverse of the block of N^-1 of each
  run of up to 1024 flagged samples. (#103)

## 0.7.0 (2026-12-31)

- **Breaking**: the treatment of the missing samples of a chunk (runs of
  flagged samples shorter than `split_gap_s`, padding margins) is one
  setting, `GLSParameters.gaps = Gaps(...)` (new module `pysanepic.gaps`,
  formerly `gapfill`). The former names are removed, without aliases:

  | 0.6.6 | 0.7.0 |
  |---|---|
  | `flag_method="marginalize"` | `Gaps()` (default) |
  | `flag_method="offset"` | `Gaps(unknowns="offset")` |
  | `flag_method=ACTCuts(ncoeff=n)`, `"act"` | `Gaps(unknowns=Polynomial(ncoeff=n))`, `Polynomial()` |
  | `GapFill(mode="local_white")` | `Gaps(unknowns=None, fill="linear")` |
  | `GapFill(mode="conditional_mean")` | `Gaps(unknowns=None, fill="conditional_mean")` |
  | `GapFill(mode="constrained")` | `Gaps(unknowns=None, fill="conditional_draw")` |
  | `GapFill(tol, maxiter, preconditioner, seed)` | `Gaps(fill_tol, fill_maxiter, fill_preconditioner, seed)` |
  | `pad_fill="zeros"`, `"extrapolate"` | `Gaps(margin_fill="zero")`, `"extrapolate"` |
  | `MapResult.gap_fill_iterations` | `MapResult.fill_iterations` |

  With padding, a conditional `fill` needs `margin_fill="conditional_mean"`.
  A misspelt value suggests the closest one, and the combinations that are
  not allowed raise ValueError. (#98)

- **Breaking**, low-level `GLS`: `flag_method`, `act_ncoeff` and
  `flag_sampling_rate_hz` are removed. The runs of samples fitted by
  polynomials are given explicitly (`polynomials`, `(start, stop, ncoeff)`
  per chunk); the new label `NO_UNKNOWNS` marks the samples without unknowns,
  whose TOD is used; the TOD is used as given and must be finite (the flagged
  samples are no longer set to 0 by the GLS). (#96, #98)

- Changes in the results: the random fills have one stream per chunk
  (`default_rng([seed, rank, chunk])`), so the realizations differ from
  0.6.6; the margins of a DetectorGroup are filled jointly with its common
  modes; the samples out of the calibration masks always have one unknown
  each, whatever `gaps` (with `"offset"` they had one per run). (#98)

- New conditional fills. `Gaps(margin_fill="conditional_mean")`: the margins
  of a padded chunk are the mean of the noise conditional on the chunk, with
  the N^-1 of the GLS, solved by the CG of `conditional_gap_fill`.
  `Gaps(unknowns="offset", fill="conditional_mean")`: the runs of flagged
  samples too, in the same CG, with one intensity-only unknown each. The
  fills run in threads, one chunk each. (#96, #97, #98)

- New `Gaps.refill_iterations`: solves after the first, with the samples of
  the conditional fills filled again from the TOD minus the sky of the
  previous maps, without unknowns, each starting from the previous solution.
  They remove the bias of the fill (the sky signal filled as noise) and keep
  its lower large-scale noise: on one year of one LiteBIRD-like detector
  (4 Hz, nside 256, fknee 100 mHz, alpha 2, 4 h margins) two of them bring the
  error of noiseless maps from ~5e-2 µK rms to that of unpadded chunks (~1e-4
  µK), with the noise BB spectrum still ~60 times below that of unpadded
  chunks at l = 2. `MapResult.solve_iterations` has the PCG iterations of
  every solve. Not with calibration, sky_model, templates or subpixel_order.
  (#96, #97, #98)

- New `Gaps.refill_tol`: each refill stops when its residual is this fraction
  of its start, and the refills stop after the first whose residual after one
  PCG iteration is <= `tol`, or, with `MapResult.converged` False, when they
  stagnate (after more than 5 refills, that residual is not 2 times below the
  one of 5 refills earlier; the constants may change, #101). The residuals
  are divided by |b|^2 of the first solve (`GLS.solve(bb=...)`,
  `info["bb"]`; `GLS.solve(rtol=...)`). (#97, #98)

- The C++ SANEPIC (`cpp/`) has the same: `-q 2` (margins filled with the
  conditional mean), `-G <ext>` (the flagged samples too), `-y <n>` (refills)
  and `-Y <f>` (`refill_tol = 1 / f`, without the stop by stagnation). On one
  year of 4 detectors at 0.5 Hz the two codes take the same PCG iterations at
  every refill and give the same maps to 3e-6 µK. Also new: `-W <map prefix>`
  (one refill from maps on disk), `-S <n>` (maps written every n refills),
  `-T` (PCG stop criterion) and `-t` (maximum of PCG iterations). The margin
  pixels are now intensity only, as in pysanepic (113 PCG iterations instead
  of 153 on one year). Fixed: the margin offsets set to 0 (`-q 1`) were the
  wrong pixels when the sky is not fully covered. (#96, #97)

- New `hwpss_templates` and `hwpss_tods`: templates of the HWP synchronous
  signal, cos and sin of the harmonics of the HWP angle, with amplitudes per
  `DetectorData` and period, drifting linearly in each period (`drift`).
  New `Template(unsolved_pol=True)`, which they use: the template is applied
  also to the samples in pixels whose Q/U are not solved, instead of leaving
  its signal in their TOD (for `GLS`, a fourth element True in the entry of
  `templates`). (#99)

- Faster map-making with calibration, templates and `subpixel_order`, with the
  same results within the PCG tolerance:
  - the maps (the binned sky model, the hits, the sub-pixel conversion) are
    made for the last solve only, not at every calibration iteration;
  - the second calibration iteration starts from the first one also when the
    last pixel hit changes (partial sky) and for the flagged samples;
  - in the GLS setup, the coverage in threads also when an accumulator is
    larger than the budget (nside 512 with `subpixel_order=2`: it was one
    thread) and no serial interpolation of N^-1 for each run of flagged samples;
  - in the PCG, no serial copies of the vectors, the sum over the processes of a
    node in shared memory, and P^T without private maps (many threads) on
    lists of the samples of each thread;
  - the sub-pixel terms of the gain template in threads.
  With `verbose`, the time of the maps is printed after the table of the last
  solve. On one node of Leonardo (4 detectors, 48 days, nside 512,
  `subpixel_order=2`, daily gains and 6 templates) the GLS takes 32-48% less
  time. (#100)

- Calibration: the iterations after the first start the PCG from the
  unknowns of the flagged samples of the previous one (`GLS.solve`
  `flags0`, and its `info["flags"]`), not only from its map. In the e2e
  calibration (16 detectors, one year) the second solve takes 32 PCG
  iterations instead of 42. (#92)

- The unknowns of the flagged samples (`Gaps(unknowns="sample")`, and
  the samples out of the gain mask) have a new default preconditioner,
  `GLSParameters.flag_preconditioner="sine"` (and GLS
  `flag_preconditioner`): each run of more than 32 flagged samples gets
  the inverse of its block of N^-1 approximated with the DST-I, as in
  `conditional_gap_fill`; `"diagonal"` is the previous one. Same solutions; in
  the e2e calibration the first solve keeps its 49 iterations (+2.8 s each), the
  second takes 18 instead of 32, 3093 s instead of 3498 s for the two
  (3965 s with neither change). (#92, #94)

## 0.6.6 (2026-11-10)

- With MPI, the ranks of a node can share one copy of the full maps
  (`GLSParameters.full_maps="node"`, and GLS `full_maps`), in MPI-3
  shared-memory windows, instead of one copy per rank (`"rank"`, the
  default, as before): the map summing P^T, and at setup the coverage and
  the blocks of the preconditioner (the largest: 37 columns with
  `subpixel_order=2`). The map read by P (the PCG search direction) is
  shared by the ranks of a node with any `full_maps`. At nside 2048 with
  I/Q/U, 1.2 GB per map per node instead of per rank. The pixels are split
  among the ranks node by node (the same split as before when the ranks
  are placed on the nodes in blocks) and only the node leaders exchange
  maps between nodes. The ranks of a node add their chunks to the shared
  maps in rounds over slabs of pixels, in a fixed order: the maps do not
  depend on the timing, and are the same as before up to rounding. Needs
  only mpi4py, with or without litebird_sim. (#82)

- With `full_maps="node"` the full maps handed out are shared by the ranks
  of a node too: the solution of `GLS.solve`, `GLS.full`, `GLS.binned` and
  the maps, gradient, Hessian and hit map of `MapResult` (`GLS.to_healpix`
  still returns an array of the rank, and is not collective after
  `solve`). These arrays are read-only (copy them to change them); the
  memory is freed when no rank of the node references them, at the next
  allocation of such a map. Before, `make_maps` ended with ~4 full maps
  per rank (~5 GB per rank at nside 2048 with I/Q/U). (#82)

- Which `full_maps` to use depends on the ranks per node: on one G100 node
  at nside 2048, with 48 single-threaded ranks `"node"` took 4.9 s per PCG
  iteration and 44 GB instead of 7.4-8.1 s and 158 GB; with 8 ranks x 6
  threads `"rank"` took 3.3 s and 39 GB instead of 4.9 s and 30 GB. At
  nside 512 (1-year e2e run, 8 x 6) `"node"` was ~25% slower per iteration
  and saved no memory (the TOD dominate). Prefer a few ranks with threads
  and `"rank"`; see the documentation (Performance, full maps per process
  or per node). (#82, #89)

- With MPI and the sub-pixel terms (a result with `gradient`),
  `estimate_noise` builds the TOD model of the maps (the maps and the
  sub-pixel components in the form of the GLS, and the pixel moments) once
  per node, in read-only arrays shared by its ranks, instead of on every
  rank: at nside 2048 with 48 ranks on a G100 node the peak memory of
  `estimate_noise` went from 322 to 32 GB per node, in the same time and
  with the same spectra. (#90)

- With MPI, an exception on one process inside `make_maps`,
  `estimate_noise` or a collective method of `GLS` (`__init__`, `solve`,
  `full`, `binned`, `rhs`, `apply_A`, `set_templates`,
  `shared_covariance`) prints its traceback and aborts all the processes,
  instead of leaving the others waiting forever in a collective call (a
  batch job hung until its time limit). `PYSANEPIC_MPI_ABORT=0` raises it
  as before. (#87)

- `CalibrationParameters.tol` (default `None`: unchanged): the tolerance of
  the PCG in the first calibration iterations, a number or `"adaptive"`
  (`max(GLSParameters.tol, tol_factor * dg^2)`, `tol_factor` 1e-3); the
  calibration stops on `gain_tol` only after a solve at
  `GLSParameters.tol`. It saved 25-45% of the PCG iterations in a
  noiseless test, but not in a 30-day e2e test with noise and calibration
  converged in 3 iterations (1279 s with 1e-6, 1094 s adaptive, 1034 s
  without): the less accurate early gains cost more calibration
  iterations. (#82)

- `make_maps(verbose=True)` prints a table of the time of the phases of
  each GLS solve (rank 0, one line per phase): of the TOD and templates
  (pointing, sky sampling, TOD model, chunks), of the GLS setup (coverage,
  mask, preconditioner blocks, template diagonals, preconditioner, coarse
  level) and of the PCG; also in `GLS.timings` and `GLS.pcg_timings`.
  Each PCG iteration line ends with its wall time, in seconds. (#82)

- Internal clean-ups of the maps per node, with results unchanged (#88).

## 0.6.5 (2026-11-08)

- `estimate_noise` takes the residual of the whole TOD model fitted by
  `make_maps`, d / g - D - F - sum_k a_k B_k - P m, not d - P m: with
  calibration the dipole and the gain drifts, and the fitted and fixed
  templates, were left in the noise spectrum (~10^3 times the noise at
  2.5 mHz in a test with 1% gains and the solar dipole). `MapResult` keeps
  the `calibration` and the `template_definitions` given to `make_maps`;
  `data` must be the data of `make_maps`, in the same order (checked with
  gains or amplitudes per period). The maps at the pixel centers of the
  sub-pixel model are computed once, not per `DetectorData`. (#76)

- Weighted binned maps: `GLS.binned(tod, weights=...)` takes `"equal"`
  (default, as before), `"noise"` (each chunk weighted by its white-noise
  level 1/σ², `GLS.white_weights()`) or one weight per chunk.
  `GLSParameters.binned_weights` sets the weights of the binned sky model
  put back by `make_maps(sky_model=...)`: `"noise"` (new default, consistent
  with the GLS weighting of detectors with different NETs), `"equal"` (the
  behavior of 0.6.4) or `{detector name: weight}`, e.g. one weight per pair
  of detectors in a horn. The maps change only with a sky model and
  detectors of different white-noise levels. (#75)

- `GLSParameters` checks `sample_batch` and `coarse_nside` (None, 0 or a
  power of 2) when it is built, not in `make_maps`; `coarse_nside <= nside`
  is still checked by `make_maps`. The error messages are unchanged. (#79)

- Internal refactors of `make_maps`, with results identical bit for bit:
  one TOD model for the fit and `estimate_noise`, a chunk builder and a
  registry of the fitted amplitudes (#77); the two forms of the sub-pixel
  terms converted in one place, and each flag treatment (`"marginalize"`,
  `"offset"`, `ACTCuts`, `GapFill`) owning its labels, gap filling and GLS
  arguments (#78); the GLS solver settings from `GLSParameters` (#79); the
  synthetic test data shared in `tests/builders.py` (#80).

## 0.6.4 (2026-11-05)

- Sub-pixel terms of I, `GLSParameters(subpixel_order=1 or 2)` (GLS
  `offsets`, `subpixel_order`): the gradient (1), and the Hessian too (2),
  of I per pixel, fitted with the offsets of the samples from the pixel
  centers, so the structure of the sky below the pixel size leaks to second
  (third) order only. I is the mean of the fitted model over each pixel,
  from the geometric moments of the HEALPix pixels: compare with the input
  averaged over each pixel, not through `hp.pixwin`. `MapResult.gradient`
  and `MapResult.hessian` hold the derivatives (hp.UNSEEN where not
  solved). The per-pixel kernels, coverage, block preconditioner and binned
  maps take any set of pointing weights (1, c2, s2, gx, gy and the
  quadratic ones); `_block_circulant` sums each pixel in O(hits^2 ncomp)
  instead of O(hits^2 ncomp^2). (#73)

- Reduce GLS memory: coverage workers share a 512 MiB accumulator budget
  per process (at least one full-sky array), with an in-place reduction;
  chunk-worker workspaces are sized for their own assigned chunks rather
  than the longest chunk of the process. Deterministic chunk assignment
  and accumulation order are retained. Prior shift vectors are allocated
  only for nonzero means and released before PCG, keeping only amplitude
  means during iterations. Public APIs and the statistical model are unchanged.
  (#72)

- Gaussian priors on the fitted systematics: `Prior(sigma=..., mean=...)`,
  passed as `Template(prior=...)` for template amplitudes and
  `CalibrationParameters(prior=...)` for the gains, with one value or one per
  detector (`sigma=inf`: no prior, `mean=None`: 0 for amplitudes, 1 for
  gains). `make_maps` returns the maximum of the posterior and
  `template_covariance` the posterior covariance. Through the calibration
  iterations the prior acts on `g` and `a`, not on their linearized
  corrections. Low level: `GLS(prior=, shared_prior=)` and
  `GLS.set_templates` take `(precision, mean)` arrays, added to the
  operator, the right-hand side and the preconditioner. `solve()` works on
  the deviations from the means, so that with tight priors `precision * mean`
  does not dominate the PCG stopping criterion before the maps converge. (#71)

## 0.6.3 (2026-11-01)

- Fix nondeterministic chunk-worker reductions: a dynamic buffer queue
  changed the grouping of map and template sums with task completion order,
  causing last-bit differences between identical solves. Deterministic
  largest-first assignment balances FFT lengths while preserving a fixed
  sum order per worker, with the same number of private maps. A regression
  test forces different completion orders for RHS/normal products, including
  ACT cuts, templates and both accumulation paths. Existing exact-equality
  tests are retained. (#69)

- `GLSParameters.flag_method` also takes an object with the options of its
  treatment, instead of flat `GLSParameters` fields valid for one method
  only: `ACTCuts(ncoeff=...)` (`"act"` is `ACTCuts()`) and
  `GapFill(mode=..., seed=..., tol=..., maxiter=..., preconditioner=...)`.
  `"marginalize"` and `"offset"` are unchanged. Each class validates its
  own options at construction (CG settings with `mode="local_white"` raise
  ValueError, a seed with `"conditional_mean"` warns). Low-level `GLS`
  calls the gap-filled mode `flag_method="fill"`, and `act_ncoeff` or
  `flag_sampling_rate_hz` without `"act"` raise ValueError. (#69)

- `flag_method=GapFill()`: approximate gap treatment from Patanchon et al.
  (2008), Sect. 3.6. Flagged data are filled, then their pointing/template
  rows are zeroed without auxiliary PCG parameters. The default
  `mode="local_white"` is SANEPIC's fill (a local line plus white noise);
  `seed` (default 0) makes it reproducible for a fixed input order and MPI
  partition. The default `flag_method` remains `"marginalize"`; unlike it,
  `GapFill` can bias the signal. Low-level `GLS(flag_method="fill")` takes
  caller-supplied finite gap-filled TOD. Dense GLS, threaded, gap-filling
  and MPI regression tests cover the new operator. (#69)

- `GapFill(mode="constrained")` / `"conditional_mean"`: Gaussian noise
  conditional on valid residuals after subtracting the required
  `sky_model` (the bias is linear in its error). Includes joint
  DetectorGroup conditioning and unobserved padding, matching GLS precision
  and FFT extension. `tol` and `maxiter` control the solve; nonconvergence
  raises RuntimeError. The solve is a PCG with independent own-noise
  sine-transform blocks for long gaps, diagonal scaling for short gaps, and
  an exact own-noise inverse for long, fully missing FFT rows
  (`preconditioner=None` for ordinary CG); no dense gap matrix or new
  dependency. `MapResult.gap_fill_iterations` has the largest CG iteration
  count. Public `conditional_gap_fill` returns filled residuals and solve
  diagnostics. This freezes a conditional fill, not an exact GLS or Gibbs
  map algorithm. (#69)

- `flag_method=ACTCuts()`: the compressed Legendre cut model of Naess et al.
  (2025), Sect. 3.3.3, with the published coefficient counts. Fits local
  coefficients with zero-filled flags and no random realization; evaluates
  the basis without storing a design matrix. Its own-noise diagonal
  preconditioner is exact. `ncoeff`: None retains the published rule, a
  positive integer sets a fixed count per gap, or a callable
  `(lengths_samples, fs_hz)` chooses positive integer counts. Counts are
  capped at the gap length; 1 recovers offsets, full counts recover exact
  marginalization. High orders use discrete orthonormal Gram polynomials
  instead of ill-conditioned sampled Legendre columns, with the same
  subspace and counts. Low-level `GLS(flag_method="act")` takes
  `flag_sampling_rate_hz` (scalar or per chunk) and `act_ncoeff`. Dense GLS,
  exact-marginalization limits, threading and MPI tests cover the operator.
  The ACT rule is retained at other sampling rates, not tuned for LiteBIRD.
  (#69)

- `estimate_noise` with flags: the periodogram is normalized by the energy
  of the window on the unflagged samples, not by their fraction (as already
  for DetectorGroup). Noise estimated from flagged data changes. (#68)

- Two-level preconditioner: E^-1 is a pseudo-inverse scaled by the summed
  diagonal of A, so that coarse modes with no weight (the I monopole with
  `fmin_hz=0` and no padding) are left to the PCG instead of giving
  LinAlgError or a huge, wrong E^-1. (#68)

- PCG: b = 0 returns x = 0, and no iteration is forced when the starting
  residual is already below `tol`. `shared_covariance` (and so
  `template_covariance`) warns when some of its solves do not converge. (#68)

## 0.6.2 (2026-10-30)

- `Coordinates(str, Enum)` (`Ecliptic = "E"`, `Galactic = "G"`,
  `Equatorial = "C"`): `Pointing.coordinates` and `MapResult.coordinates`
  are `Coordinates`; the strings "E", "G", "C" are still accepted
  everywhere and compare equal to the members. (#65)
- Pointings rotated between coordinates with the rotation matrices of
  astropy (BarycentricMeanEcliptic, Galactic, ICRS), as litebird_sim,
  instead of `healpy.Rotator`; astropy is a new dependency. E <-> G is the
  same matrix as before to 1e-15; C differs from healpy's by ~0.03 arcsec. (#64)
- `make_maps` checks `coordinates` ("E", "G" or "C") instead of failing
  later in healpy. (#63)
- `Template(fixed=True)`: a known signal in the TOD model with amplitude 1
  (times the gain with calibration), not fitted and not put back in the
  maps; not in `MapResult.templates`. (#55)
- `blm_templates` / `blm_tods`: the asymmetries of beams given as alm (as in
  litebird_sim, e.g. `gauss_beam_to_alm` or GRASP), as a fixed template:
  the sky convolved (`ducc0.totalconvolve`, as litebird_sim) with the beam
  minus its symmetric part (T at m = 0, the co-rotating Q/U at m = 2). It
  removes the leakage of I into Q/U of an ellipticity common to the
  detectors, which no fit can separate from Q/U without HWP. No HWP yet.
  New tests `test_blm_tods`, `test_blm_fixed_template`. (#55)
- `blm_tods` / `blm_templates`: `mmax` of the convolution (as litebird_sim's
  `BeamConvolutionParameters.mmax`; default: the largest m where the
  beam asymmetries are above `epsilon` of their largest coefficient, 10-15
  for elliptical Gaussians, instead of all the m of the beam, up to lmax
  with `generate_gauss_beam_alms`) and `epsilon` (default 1e-6, was 1e-10);
  `blm_templates` builds one `Interpolator` per detector for all its
  `DetectorData`. On a laptop (lmax 1024, 30' beams, beam mmax 20, 2M
  samples) 2-25 times faster, 1e-7 off the exact template. New test
  `test_blm_mmax`. (#62)
- `blm_templates` / `blm_tods(model_bl=...)`: the window of the circular
  beam of the sky model (healpy's `gauss_beam(fwhm, pol=True)`); the fixed
  template is then the sky through each beam minus that circular beam, so
  that sky model + template is the sky through the true beams. Without it
  (the default, as before) each beam minus its own symmetric part: the
  symmetric parts beyond a Gaussian (order l^4, ~(e - 1)^2 for an elliptical
  beam) are in no template and bias the absolute calibration, by
  ~-0.08 <(e - 1)^2> in an e2e test (-1e-3 with 16 detectors of ellipticity
  up to 1.19, -4e-6 with model_bl); see docs/validation.md. New tests
  `test_blm_tods_model_bl`, `test_blm_fixed_template_model_bl`. (#66)

## 0.6.1 (2026-10-30)

- `GLSParameters.sample_batch` (default 1): with a sky model or sky
  templates as alm, the number of `DetectorData` interpolated together, one
  `ducc0.sht.synthesis_general` call per field, whose fixed cost (a
  spherical harmonic transform at the lmax of the alm) is then shared. On
  G100 (lmax 1536, 48 threads) 8 `DetectorData` of a day per call take ~3
  times less per day; with `DetectorData` of a week or more the cost is
  amortized already. ~50 bytes per sample of the batch. New docs section
  "Sampling alm models" (performance) and test `test_sample_batch`. (#60)
- Sky model and sky templates given as alm: the polarized part sampled at
  the pointing, gamma (Q cos 2a + U sin 2a), is combined by a numba kernel
  on all the threads (cos and sin from the table of the PCG) instead of ~10
  serial numpy passes with `np.cos` and `np.sin` for each field. On one G100
  node (48 threads, lmax 1536, one day at 37.5 Hz), the 4 fields of the e2e
  run (sky model, bandpass, angle and FWHM templates): 1.14 → 0.44 s per
  day, the rest being `ducc0.sht.synthesis_general`. Once per run with
  `cache_model`, else at each calibration iteration. New test
  `test_sample_alm`. (#59)
- The shared templates of a chunk with one amplitude each (e.g. the sky and
  beam templates, one amplitude per detector) are the columns of one array,
  applied in one pass over the chunk in P and P^T instead of one per
  template; `make_maps` passes them so, and `GLS` takes them as
  `(chunk, values (n, ncol), labels (ncol,))`. On one G100 node (96 chunks
  of a day, 48 threads, 8 templates, the gains, 17% flagged), one PCG
  iteration: 2.57 → 2.14 s (1.85 s without the templates). (#58)
- `CalibrationParameters(covariance_fixed_gains=True)`: `template_covariance`
  with the gains fixed at their fitted values instead of marginalized over.
  The gains couple to the sky templates through the sky signal in the gain
  template and slow down the solves of the covariance (~2x their
  iterations); fixed, the errors were 0.05–0.13% smaller in a test. Default
  `False`. (#58)
- Setup: the coverage of the chunks in parallel (8 private arrays, summed in
  a fixed order); the templates parsed in parallel, without copies when
  their flagged samples are already 0 (e.g. with the mask of the gains). (#58)
- 1-year e2e run on G100 (M1_L, 1 detector per process, 48 threads,
  calibration with a |b| > 10° mask, 3 iterations, 7 templates): GLS 2005 →
  1561 s (PCG 958 → 667 s, setup 392 → 274 s), same iterations, gains and
  amplitudes; with `template_covariance`, `covariance_tol=1e-6` and
  `covariance_fixed_gains=True`, GLS 10683 → 4093 s (the covariance in 324
  PCG iterations instead of 914), the same errors to the digits printed. (#58)
- Steps outside the PCG, measured on a 1-year e2e run on G100 (M1_L, 1
  detector per process, 48 threads, calibration with a |b| > 10° mask, 3
  iterations, 7 templates): GLS 3161 → 2005 s, same iterations, gains and
  amplitudes. Sums over the 4 solves:
  - the setup of the preconditioner sorted the samples of each chunk over
    the labels of all the unknowns of flagged samples of the process (200
    million in a year with the mask), not only those of the chunk: 262 →
    93 s;
  - `GLS.binned` (the binned map of the sky model, at each calibration
    iteration) uses the coverage of the setup, kept (56 bytes per pixel,
    divided among the processes), instead of computing it again serially,
    and one buffer for the flagged samples instead of one per chunk: 427 →
    12 s;
  - the preconditioner of an amplitude spanning more than a quarter of the
    FFT of its chunk (e.g. one per detector) takes one FFT of that length
    instead of two of twice its span, and no sort; exact: 251 → 67 s;
  - the projection of the residual map for the gain template, and the
    known part and calibration of the TOD, are numba kernels on all the
    threads (cos and sin from the table of the PCG) instead of serial
    numpy: 347 → 52 s.
  New tests `test_setup_flagged_exact`, `test_template_diag_exact`
  (the preconditioners against dense matrices) and `test_project_maps`. (#56)
- `GLSParameters.covariance_tol` (default 1e-6): the tolerance of the PCG
  solves of `template_covariance`, one per amplitude, which used `tol`. In a
  test with calibration and bandpass, angle and FWHM templates, sigma to
  4e-5 and correlations to 8e-4 against 1e-10, with 1/3 fewer iterations. (#56)

## 0.6.0 (2026-10-28)

- PCG products and template preconditioner: **one chunk per thread** (FFTs
  single-threaded, $P^T$ in a private map per thread if they fit in 4 GB).
  A single long FFT scales poorly with threads (memory bound: 2–4x on 48
  cores of G100), independent FFTs well (15–25x). On one G100 node (96
  chunks of a day, 48 threads), 10 PCG iterations: 60.4 → 14.6 s with
  float32 FFTs, 89.6 → 16.9 s with float64, same result. Chunks with
  common modes keep the previous scheme. (#53)
- PCG with flagged samples (`flag_method="marginalize"`, e.g. the gain mask
  during the calibration): the chunk threads add $P^T$ to the unknowns of
  the flagged samples in place (each belongs to one chunk) instead of a
  private copy per thread summed serially, and the updates and dot products
  of the PCG vectors run on all the threads (dot products over fixed
  blocks: the same result with any number of threads). With 17% of the
  samples flagged (|b| < 10°), one PCG iteration on one G100 node (96
  chunks of a day, 48 threads, 8 templates and the gains): 7.2 → 2.6 s; in a
  90-day e2e run with 3 calibration iterations, PCG 990 → 370 s, GLS 1470 →
  850 s, same result. (#53)
- With `verbose`, `make_maps` prints the time of each step of each solve:
  TOD and templates, GLS setup, PCG, maps. (#53)
- `_template_diag` no longer fails on a template that is 0 in a whole
  chunk (e.g. a chunk in pixels whose Q/U are not solved). (#53)
- `CalibrationParameters(gain_tol=...)`: stop the calibration iterations
  when the largest gain correction |dg| (all detectors, periods and MPI
  processes) is below it, `n_iter` being the maximum; the number done is in
  `MapResult.calibration_iterations`. With `verbose`, max |dg| is printed
  at each iteration. (#49)
- **Breaking change**: with calibration, a `Template` without a mask has
  that of the gains (`CalibrationParameters.mask`) instead of all pixels,
  so that by default each sample is in all the fits or in none: samples
  out of the gain fit only are calibrated with the gains of the previous
  iteration, which converges much slower (in a 1-year test, gain errors
  up to 1e-3 after 4 iterations, against the noise with equal masks). For
  all pixels, pass a mask of ones. `make_maps` warns when the masks of
  gains and templates differ. Equal masks are kept once in memory, and
  their samples are tested once per mask. (#51)
- Calibration: the samples in pixels whose Q/U are not solved (out of every
  fit) are flagged from the second iteration, like those out of every mask,
  and back in the final maps. They were calibrated with the gains of the
  previous iteration and slowed the iterations down to ~2x each (gain errors
  of 6e-3 after 10 iterations with 3 detectors, 1e-9 after 4 now). One more
  GLS setup, only when there are such pixels. New test
  `test_calibration_unsolved_pol`. (#52)
- **Breaking change**: one interface for the templates fitted with the maps,
  `make_maps(templates={name: Template(...)})`, which replaces
  `bandpass_templates` and `bandpass_common`; `MapResult.templates` replaces
  `MapResult.bandpass`, and `CalibrationParameters.mask` is the mask of the
  gains only (one map, no dict): each template has its own,
  `Template(mask=...)`, also without calibration. The bandpass templates of 0.5 are
  `Template(sky=..., sum_zero=True)` (`sum_zero=False` for
  `bandpass_common=True`), with the same results. (#44)
- `Template`: a sky signal (`sky=`, maps or alm) or a TOD given per detector
  in the new `DetectorData.templates`, with one amplitude per detector
  (default, or summing to zero with `sum_zero`), one common to all
  (`common`), or one per `DetectorData` and period (`period_s`, local
  unknowns like the gains). Fitted in the same PCG as the maps, with
  calibration too. (#44)
- `make_maps(template_covariance=True)`: the covariance of the amplitudes
  per detector and common, marginalized over the maps and the amplitudes
  per period, in `MapResult.template_covariance` (one PCG solve per
  amplitude). Low level: `GLS.shared_covariance`. A Monte Carlo
  (`tools/template_covariance_mc.py`) confirms the errors to ~10%. (#44)
- Docs: polarization angles of the detectors fitted with a sky template,
  $(0, 2U, -2Q)$ from the sky model, with sum-zero amplitudes (the angle
  errors; the common rotation goes into the maps); new test
  `test_pol_angle_template`, also with calibration and with an HWP, where
  the sign is reversed. (#45)
- Docs: beams. Pointing offsets, ellipticities and FWHM of the detectors
  fitted with templates: the FWHM as a sky template (the Laplacian of the
  sky model), offsets and ellipticities as TOD templates from the model
  resampled with the beam moved by ±ε, in a recipe (`docs/usage.md`).
  New test `test_beam_templates`: the sky through elliptical Gaussian beams,
  with and without HWP; the fit is right to second order. (#46)
- Template helpers (`pysanepic.templates`): `pol_angle_template`,
  `fwhm_template`, `beam_templates` / `beam_tods` (pointing offsets and
  ellipticity as TODs, exact derivatives of the sky model from the
  spin-raising and lowering operators with ducc0, with the `sum_zero` the
  HWP needs) and
  `beam_parameters` (offsets and beam axes from the fitted amplitudes, the
  $\rho\rho^T$ of the offsets subtracted); the docs use them instead of the
  recipes. (#47)
- Memory of the templates fitted with the maps (gains included): their TODs
  are stored once, in the new `GLSParameters.template_dtype` (default
  `np.float32`, 4 bytes per sample and template, rounded to a relative
  ~6e-8, far below the noise; `np.float64` for the exact values), with
  int32 labels, or one label per chunk for an amplitude per detector. Before,
  a template took ~28 bytes per sample at the peak of the setup (float64
  values and int64 labels, copied): a one-year e2e run with calibration and 7
  templates ran out of memory on G100 (360 GB per detector). With 4
  templates and calibration, 163 → 47 bytes per sample. Low level:
  `GLS(template_dtype=...)`, and the labels of a template can be one int. (#50)

## 0.5.2 (2026-10-26)

- PCG: two products by $P^T N^{-1} P$ fewer per solve. Without `x0` the
  initial residual is the right-hand side (it was computed as $b - A\,0$),
  and the true residual is recomputed after every `recompute_every`-th step
  instead of also after the first one: ~24 → 21 products in a 20-iteration
  run. Same maps within the tolerance. (#40)
- Common modes: $N^{-1}$ of a `DetectorGroup` keeps the spectra of its
  detectors between the two passes of the Woodbury product instead of
  recomputing them: the same FFTs as uncorrelated noise (1.5 times before),
  for 8 bytes per sample of the group while it is processed. Same maps. (#41)
- The preconditioner of the template amplitudes finds the samples of every
  amplitude in one pass over each chunk (it scanned the chunk once per
  amplitude): `set_templates` 1.49 → 0.43 s with gains every 10 minutes
  (8 detectors × 1 day at 19 Hz), now independent of the gain period. Same
  preconditioner. (#42)

## 0.5.1 (2026-10-24)

- `make_maps` refuses `sky_model` or `bandpass_templates` as alm with a
  `Pointing` in pixels before processing any detector, with a message naming
  them (it failed at the first detector, from `Pointing.angles`). (#37)
- With alm models the angles of each detector are rotated to the coordinates
  of the maps once, for the pixels and for all the models (they were rotated
  again for the sky model and for each bandpass template); same results. (#38)
- Docs: the `coordinates` of a `Pointing` are declared, not inferred;
  litebird_sim passes pixels, or angles with alm models, in the coordinates of
  the maps. (#38)

## 0.5.0 (2026-10-22)

- **Behaviour change**: `GLSParameters.coarse_nside=0` (the default) is now a
  two-level preconditioner on the I monopole alone (one coarse pixel), the
  slowest mode of the PCG, at the cost of one product at setup: 31 → 22
  iterations for maps and 43 → 33 with calibration in a test, 62 → 49 s and
  152 → 125 s on G100. The maps are the same within the tolerance.
  `coarse_nside=None` gives the preconditioner of 0.4 (where 0 meant no coarse
  level); `N ≥ 1` is unchanged. (#35)
- Gain calibration on the dipole: `make_maps(calibration=CalibrationParameters(
  gain_period_s, n_iter, mask, cache_model))` fits one gain per detector and
  period together with the maps, linearizing $d = g\,(P m + D) + n$ around
  the current gains with the template $T = D + P m_\text{prev}$, and returns
  them in `MapResult.gains`. `DetectorData.dipole` is the dipole signal $D$,
  whose orbital part sets the absolute calibration. `n_iter` defaults to 2;
  the GLS setup is reused between the iterations, each of which starts from
  the previous maps; `cache_model` keeps the model TODs in memory between
  them. On G100 (8 days, 8 detectors, nside 256) the calibrated maps equal
  those with the true gains, in 125 s against 49 s for the maps alone.
  (#34, #35)
- `CalibrationParameters.mask` (1 = pixel used, 0 = left out; one map, or
  `{"gain": ..., "bandpass": ...}`): samples left out of every fit are flagged
  in the iterations, then the final maps use all of them. (#34, #35)
- `make_maps(sky_model=...)`: a model of the whole sky, as maps or as alm
  interpolated at the pointing (`ducc0.sht.synthesis_general`), is subtracted
  from the TOD and its binned map put back: with alm its structure below the
  pixel size no longer leaks through the 1/f weights, into the maps and, with
  calibration, into the gains. (#35)
- `make_maps(bandpass_templates={name: template})`: one amplitude per template
  and detector (`DetectorData.name`, shared by its `DetectorData` across MPI
  processes), fitted with the maps (and the gains), in `MapResult.bandpass`;
  with $\partial F/\partial\nu$ as template the amplitudes are the band
  shifts. They sum to zero by default; `bandpass_common=True` (alm templates)
  fits the common part too, which otherwise biases the absolute calibration by
  ~β·(mean shift)/ν (4e-4 on G100, removed in a noiseless run; with noise it
  needs long runs). In the notebook the shifts are recovered within the noise
  and the Q/U error drops from 3.8 to 1.3 µK. (#35)
- Low level: `GLS(templates=..., shared_templates=..., shared_groups=...)`
  (template amplitudes fitted with the map, local to each process or shared
  by all, with sum-zero constraints; `info["amplitudes"]`,
  `info["shared_amplitudes"]`), `GLS.set_templates`, `GLS.binned`,
  `Pointing.angles`. Templates are added and summed with numba kernels, and
  the diagonal of their preconditioner comes from autocorrelations (exact,
  ~2 FFTs per chunk). (#34, #35)
- New notebooks `calibration`, `sky_model` and `validation` (the same noise
  with and without gain variation and bandpass mismatch, each ignored or
  fitted). (#34, #35)

## 0.4.0 (2026-10-17)

- `estimate_noise` estimates common modes: for each `DetectorGroup` the
  cross-spectra of its detectors, averaged over the groups with the same
  detectors (also across MPI processes), are fitted with `n_modes` common
  modes plus the own noise of each detector by expectation-maximization (as
  `sanePS` of the IAS SANEPIC). The result has the own noise under each name
  and the list of `CommonMode` under the tuple of the names. On G100 the
  couplings are found within 0.1% and the map with the estimate equals that
  with the true model within 1% of the noise. (#32)
- Two-level preconditioner, `GLSParameters.coarse_nside` (and `GLS(coarse=...)`):
  the PCG also solves exactly for the I map at a coarse resolution, which
  takes care of the slow large-scale modes. With a common mode `coarse_nside=1`
  halves the iterations (46 → 21) and the GLS time drops by 33% on G100. The
  default stays 0 (off): without common modes the setup costs more than the
  iterations it saves. (#31)
- Correlated noise: `DetectorGroup(detectors, modes=[CommonMode(coupling,
  noise)])` for detectors observed at the same times that share common
  modes, $N = D + U \Lambda U^T$ per frequency, applied with the Woodbury
  identity one detector at a time. `GLS` has a `common_modes` argument. (#30)
- `estimate_noise(data, result)`: the noise spectrum of each detector from the
  residual of a first map, as a `TabulatedNoise` (binned periodogram) or, with
  `fit="toast"`/`"keshner"`, a fitted `OneOverFNoise`. `DetectorData.name`
  groups the `DetectorData` of a detector (also across MPI processes). (#29)
- The FFT work buffers of $N^{-1}$ are allocated once and reused (−9% on the
  FFTs on G100). (#28)
- `GLSParameters.fft_dtype` (and `GLS(fft_dtype=...)`): `np.float32` runs the
  FFTs on the PCG search directions in single precision (~45% faster FFTs,
  15–21% less GLS time on G100), with the right-hand side and the true
  residual in float64. The default stays `np.float64`. (#28)

## 0.3.0 (2026-10-15)

- **Breaking change**: the noise of a detector is an object,
  `DetectorData(noise=...)`, instead of the fields `net_ukrts`, `fknee_hz`,
  `alpha`, `fmin_hz`: `OneOverFNoise(net_ukrts, fknee_hz, alpha, fmin_hz,
  model)` or `TabulatedNoise(freqs_hz, psd)`. Each checks its values and gives
  the inverse PSD of a chunk with `weights(ns, fs)`; one object can serve all
  the time spans of a detector. (#22, #23)
- `OneOverFNoise.model="keshner"` (the spectrum of litebird_sim's noise with
  `engine="ducc"`) besides the default `"toast"`; `TabulatedNoise`, a
  tabulated one-sided PSD in K²/Hz. For `GLS`, `one_over_f_weights` has a
  `model` argument and `psd_weights` computes the weights of a tabulated PSD.
  (#20, #22)
- Flagged samples: `DetectorData.flags` (boolean, `True` = excluded). Their TOD
  is not used (it may be NaN) and they are not hits. `GLSParameters.flag_method`
  chooses `"marginalize"` (default: one unknown per sample, the exact GLS
  without them) or `"offset"` (one offset per run, samples set to 0), and runs
  longer than `GLSParameters.split_gap_s` (default 300 s) split the chunk and
  are dropped, so that long gaps do not slow down the PCG. In `GLS`, negative
  pixels mark flagged samples, fitted by unknowns local to each process.
  (#21, #25)
- FFTs on fast lengths: `make_maps` applies $N^{-1}$ to each chunk with an FFT
  of the smallest even length with small prime factors (`fast_fft_length`),
  zero-extending the chunk. Chunks split at gaps, or observations of awkward
  length, were up to 7 times slower; the maps of chunks that already had a
  fast length (e.g. one day at 75 Hz) do not change. `GLS` has a
  `fft_lengths` argument. (#24)

## 0.2.1

Packaging for PyPI: metadata, source distribution without the C++ code, and
publication from GitHub releases. No code changes. (#19)

## 0.2.0 (2026-10-14)

First release: a standalone Python port of the SANEPIC GLS map-maker for
correlated (1/f) noise, used by litebird_sim (`make_sanepic_maps`).

### Map-making

- GLS solution of $(P^T N^{-1} P)\,m = P^T N^{-1} d$ with a preconditioned
  conjugate gradient; $N^{-1}$ applied per chunk as a Fourier filter (ducc0
  FFTs), I or I/Q/U maps, optional HWP angle.
- Block 3×3 preconditioner (Jacobi still available) and the Q/U
  angle-coverage criterion `min_pol_rcond` (#2).
- Chunk padding, as SANEPIC's `-m`/`-q` options (#4).
- `GLSParameters` collects the solver options (#6).

### Interface

- `Pointing`: either angles (θ, φ, ψ in some coordinates), rotated and
  pixelized by `make_maps` at the output nside and coordinates, or HEALPix
  pixels already computed (RING or NESTED), used as they are; the arrays are
  checked when the object is created. `DetectorData` takes a `Pointing` (#6,
  #7, #12).
- Low-level `GLS` class: `apply_A` and `rhs` work on the pixels of the MPI
  rank, `GLS.full` gathers a per-pixel array (#14).

### Parallelism and memory

- MPI: the PCG state is distributed by pixel; the $P^T$ maps are summed with a
  reduce-scatter and the search direction is rebuilt with an allgather. Maps
  up to nside 4096 with MPI (#14).
- Threads (`nthreads`, default `OMP_NUM_THREADS`) for the FFTs and the numba
  kernels; $P^T$ shares one map among the threads, each owning a range of
  pixels (#3, #5, #15).
- 8 bytes per sample besides the TODs: int32 pixel and 2a in float32;
  γ cos 2a and γ sin 2a recomputed for each chunk (#6, #8, #11).
- Faster setup: counting sort by pixel and one irfft per weights array (#13);
  cos and sin from a table, 10 times faster than libm without SVML (#16).

### Documentation

- Sphinx documentation on Read the Docs, with notebooks, MPI and memory
  notes and benchmarks on G100 (#9, #17).
