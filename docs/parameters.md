# Parameters

All the settings of the map-maker, except the data, the output pixelization
and the parallelization, are in {class}`~pysanepic.GLSParameters`. The same
object is passed by litebird_sim (`Simulation.make_sanepic_gls_map(params=...)`),
so new options need no change on the litebird_sim side.

| Field | Default | Meaning |
|---|---|---|
| `chunk_s` | 3600 | $N^{-1}$ is applied on chunks of this duration [s]; longer chunks capture lower frequencies |
| `pad_s` | 0 | Padding added on both sides of each chunk [s], so that the FFT wrap-around falls outside the data; each margin is fitted by an offset not included in the maps, its TOD is `gaps.margin_fill`. See [padding](#padding) |
| `stokes` | `"IQU"` | The maps to solve for: `"IQU"`, `"I"` or `"QU"` (or lower case), see [Q/U-only maps](usage.md#qu-only-maps) |
| `min_pol_rcond` | 1e-2 | Q/U are solved only in pixels whose polarization-angle coverage has a reciprocal condition number ≥ this (and ≥ 4 hits); elsewhere only I. 0 disables the check, as in SANEPIC |
| `preconditioner` | `"block"` | `"block"`: exact 3×3 I/Q/U block of $P^T N^{-1} P$ per pixel; `"jacobi"`: original SANEPIC |
| `tol`, `maxiter` | 1e-12, 2000 | The PCG stops when $\lvert r\rvert^2/\lvert b\rvert^2 <$ `tol` or after `maxiter` iterations |
| `angle_dtype` | `np.float32` | Storage of 2a: float32 (angle error ~1e-7 rad) or `np.float64` (exact, 4 more bytes per sample) |
| `gaps` | `Gaps()` | What is done with the missing samples of a chunk: the unknowns and the TOD of the runs of flagged samples shorter than `split_gap_s`, the TOD of the padding margins, and the refills from the previous maps. A {class}`~pysanepic.Gaps`; the default, one unknown per flagged sample and zeros, is the exact GLS. See [flagged samples and margins](#flagged-samples-and-margins) |
| `split_gap_s` | 300 | Runs of flagged samples at least this long [s] split the chunk and are dropped; `inf`: never, 0: every run. Disabled for DetectorGroup |
| `flag_preconditioner` | `"sine"` | Preconditioner of the unknowns of the flagged samples (`Gaps(unknowns="sample")`, and the samples out of the gain mask): `"sine"`, each run of more than 32 flagged samples whose unknowns are consecutive and its own gets the inverse of its block of $N^{-1}$ approximated with the DST-I (fewer PCG iterations on long runs of 1/f noise), the other unknowns the diagonal; `"diagonal"`, the diagonal of $P^T N^{-1} P$ for all. Same solutions, except for the unconstrained I offset when $N^{-1}$ is singular (`weights[0] = 0`) |
| `fft_dtype` | `np.float64` | Precision of the FFTs of $N^{-1}$ on the PCG search directions; `np.float32` is faster, see [FFT precision](#fft-precision) |
| `template_dtype` | `np.float32` | Storage of the TODs of the templates fitted with the maps (gains of the calibration, `make_maps(templates=...)`): float32 (4 bytes per sample and template, relative rounding ~6e-8) or `np.float64` (exact, 8 bytes). See [Angle precision](#angle-precision) |
| `full_maps` | `"rank"` | With MPI, where the full maps (the sums of P^T, at setup the coverage and the preconditioner blocks, the output maps) are: `"rank"`, a copy per rank (fastest: each worker thread adds P^T to a private one); `"node"`, one copy shared by the ranks of a node (MPI-3 shared memory: less memory with many ranks per node at large nside, slower, and the output maps are read-only). Prefer a few ranks per node with threads and `"rank"`; choose `"node"` when many single-threaded ranks per node are imposed and their copies would take a large part of its memory (~5 GB per rank at nside 2048 with I/Q/U). See [Full maps per process or per node](performance.md#full-maps-per-process-or-per-node). The map read by P is shared by the ranks of a node in every mode. `make_maps(verbose=True)` prints the choice |
| `coarse_nside` | 0 | Two-level preconditioner: also solve exactly for the I map at a coarse resolution. 0: the I monopole alone (one PCG iteration of setup); N (a power of 2): the I map at nside N, 1 with common modes; `None`: off (the preconditioner of pysanepic 0.4). See [Preconditioner](#preconditioner) |

The sections below explain how to choose them.

## Chunk length

$N^{-1}$ is applied independently on chunks of `chunk_s` seconds of each
`DetectorData` (the last chunk takes the leftover samples): correlations
between different chunks are neglected. A chunk must therefore be long
compared with the time scale of the 1/f noise, $1/f_\text{knee}$.

With litebird_sim the noise of each observation is generated independently,
so **one chunk per observation** (e.g. `chunk_s=86400` with one-day
observations) is the natural choice: it describes the simulated noise exactly,
apart from the edges. A `DetectorData` shorter than `chunk_s` is a single
chunk.

## Padding

An FFT treats each chunk as periodic, so $N^{-1}$ sees a jump between the two
ends of a chunk. With `pad_s > 0` every chunk is extended on both sides and
the wrap-around falls in the padding.

- With the 1/f noise of the LiteBIRD IMO ($f_\text{knee}$ = 20 mHz, α = 1)
  this does not matter: chunks of one hour or more give the same maps with or
  without padding.
- With a steep 1/f noise (e.g. $f_\text{knee}$ = 100 mHz, α = 2) the data
  drift, and padding of about one hour removes most of the edge effects;
  `Gaps(margin_fill="extrapolate")` and `"conditional_mean"` reduce the
  large-scale noise most, but leave a bias: their margins carry a part of the
  sky signal (the conditional mean treats it as noise) that the margin
  offsets do not describe. `"zero"` is unbiased in all cases and is the
  default.
- `Gaps(margin_fill="conditional_mean", refill_iterations=2)` removes that
  bias and keeps the lower noise. On one year of one LiteBIRD-like detector (4 Hz, nside
  256, $f_\text{knee}$ = 100 mHz, α = 2, one-day chunks, 4 h margins), the
  noise BB spectrum at ℓ = 2 is ~60 times below that of unpadded chunks, as
  with the first fill, and the error of noiseless maps falls to that of
  unpadded chunks (from ~5e-2 µK rms with one solve); the two refills take
  ~160 PCG iterations, against ~420 for the first solve. The refills are
  linear in the TOD: the maps of signal + noise are the sum of those of each.

See the [padding notebook](notebooks/padding) for the numbers.

## Tolerance

The PCG stops when $\lvert r\rvert^2/\lvert b\rvert^2 <$ `tol`. The default,
1e-12, is the SANEPIC one and is conservative: on 7 days of 16 LiteBIRD
detectors (nside 512, IMO 1/f noise) the iterations and the change of the map
with respect to `tol=1e-12` (28 iterations) are

| `tol` | iterations | rms map change I / Q / U [µK] |
|---|---|---|
| 1e-6 | 8 | 0.117 / 0.024 / 0.030 |
| 1e-8 | 10 | 0.023 / 0.015 / 0.019 |
| 1e-10 | 13 | 0.002 / 0.009 / 0.011 |

compared with an rms difference between the GLS and the binned maps of
3.5 / 5.3 / 5.3 µK. **`tol=1e-8` is enough for most purposes**; check
`result.residuals` if in doubt. The saving depends on the data: almost three
times fewer iterations here, but 20 instead of 25 on one year of 128 detectors,
where the rms map change was 0.016 / 0.007 / 0.008 µK (GLS − binned:
0.25 / 0.31 / 0.31 µK).

## Polarization-angle coverage

Q and U can be separated in a pixel only if it is observed with enough
different polarization angles. pysanepic solves Q and U only in pixels with at
least 4 polarized hits (γ > 0.5) and a reciprocal condition number of the
angle-coverage matrix $\sum_t w_t w_t^T$, $w = (1, \gamma\cos 2a, \gamma\sin 2a)$,
of at least `min_pol_rcond`; elsewhere only I is solved. With
`min_pol_rcond=0`, as in the original SANEPIC, Q and U are "solved" also in
pixels where they are degenerate, and are pure noise there (see the
[preconditioner notebook](notebooks/preconditioner)).

## Preconditioner

`"block"` uses the inverse of the exact 3×3 I/Q/U block of $P^T N^{-1} P$ in
each pixel, built from the actual angles, polarization efficiency and noise
correlations; `"jacobi"` is the original SANEPIC choice, which assumes a
uniform coverage of polarization angles. With a good coverage (Q-type and
U-type detectors) they converge equally fast; with a single pair of detectors
the block preconditioner needs less than half the iterations. Both converge to
the same map.

`coarse_nside` adds a coarse correction for the large-scale modes of I (see
[two-level preconditioner](algorithm.md#two-level-preconditioner)): its setup
costs about one iteration per coarse pixel, 12 at `coarse_nside=1`. On G100
(16 days, 8 detectors of a wafer, nside 512, half of the noise variance in a
common mode):

| GLS | `coarse_nside` | iterations | setup | total time |
|---|---|---|---|---|
| common mode modelled | off | 46 | – | 285 s |
| | 1 | 21 | 54 s | 191 s |
| | 2 | 22 | 247 s | 403 s |
| | 4 | 22 | 969 s | 1124 s |
| correlation ignored | off | 20 | – | 79 s |
| | 1 | 13 | 31 s | 91 s |

With common modes `coarse_nside=1` is the best choice (−33% time); higher
resolutions only add setup. Without them the 12 products of the setup do not
pay for the iterations they save. (These runs are without a coarse level,
`None`; the monopole level, `0`, did not exist yet.)

Most of what the coarse level gains comes from one mode: the I monopole,
which 1/f weights constrain poorly and which is the last to converge. With
calibration it is worse, as the monopole is coupled to the gain common to all
the detectors: the residual stalls for ~10 iterations until both converge
together. `coarse_nside=0` (the default) is a coarse level of one pixel, the
whole sky: it solves for the monopole alone, and its setup costs a single
product by $P^T N^{-1} P$. In a local test (4 detectors, 1/f noise, nside 16):

| `coarse_nside` | maps | calibration (1st + 2nd solve) | setup |
|---|---|---|---|
| `None` (off) | 31 | 43 + 34 | – |
| `0` (monopole, default) | 22 | 33 + 25 | 1 product |
| `1` | 25 | 33 + 24 | 12 products |

and on G100 (8 days, 8 detectors, nside 256, calibration with one gain per
hour): maps 21 → 12 iterations (62 → 49 s), calibration 44 + 7 → 30 + 7
(152 → 125 s), calibration with a bandpass template 35 + 40 → 35 + 12
(236 → 182 s). Every level, `N ≥ 1` included, contains the monopole: it
changes only the speed of the PCG, the maps are the same within the
tolerance.

## Angle precision

Twice the polarization angle, 2a, is computed in float64, reduced to
[−π, π) and stored in float32 by default, an error of ~1e-7 rad on the angle,
irrelevant for any application; γ cos 2a and γ sin 2a are recomputed for each
chunk when it is used. `angle_dtype=np.float64` stores 2a exactly at the cost
of 4 more bytes per sample.

The same for the templates fitted with the maps (the gains of the calibration
and `make_maps(templates=...)`): their TODs are stored in float32 by default
(`template_dtype`), rounded to a relative ~6e-8. The same rounded templates
are used in $T$ and $T^T$, so the system stays symmetric and the amplitudes
are exactly those of the rounded templates: e.g. for the calibration
template (dipole, ~3 mK) the rounding is ~2e-10 K per sample, uncorrelated,
orders of magnitude below the noise. `template_dtype=np.float64` keeps them
exact at the cost of 4 more bytes per sample and template.

## Flagged samples and margins

`DetectorData.flags` marks samples that must not enter the maps (glitches,
gaps, manoeuvres, ...). Their original TOD is never used, so it may be NaN,
and they are not hits. They cannot simply be removed, because $N^{-1}$ is
applied with FFTs on contiguous chunks. Runs at least `split_gap_s` long
split the chunk and are dropped (DetectorGroup chunks are never split: the
detectors keep the same time grid); the shorter runs, and the padding
margins of `pad_s`, are the **missing samples** of a chunk.
`GLSParameters.gaps`, a {class}`~pysanepic.Gaps`, says what is done with
them, with three independent choices:

- `unknowns`: what the GLS fits on the flagged samples;
- `fill`: what their TOD holds;
- `margin_fill`: what the TOD of the margins holds (each margin always has
  one offset, not in the maps, in the first solve).

and `refill_iterations` / `refill_tol` to fill them again from the previous
maps. The samples left out of the calibration masks are valid data, not
missing: they always have one unknown each, whatever `gaps`.

```python
from pysanepic import Gaps, GLSParameters, Polynomial

GLSParameters()                                          # exact GLS: one unknown per flagged sample, zeros
GLSParameters(gaps=Gaps(unknowns="offset"))              # one offset per run
GLSParameters(gaps=Gaps(unknowns=Polynomial(ncoeff=3)))  # a quadratic per run
GLSParameters(gaps=Gaps(unknowns=None, fill="linear"))   # SANEPIC's fill, no unknowns
# C++ SANEPIC -q 2 -G -y 3 -Y 30: runs and margins filled with the conditional
# mean of the noise, then three refills from the previous maps
GLSParameters(pad_s=4 * 3600, gaps=Gaps(unknowns="offset", fill="conditional_mean",
                                        margin_fill="conditional_mean",
                                        refill_iterations=3, refill_tol=1 / 30))
```

| `unknowns` | allowed `fill` | unknowns | result | memory | PCG |
|---|---|---|---|---|---|
| `"sample"` (default) | `"zero"` | one per flagged sample | exact GLS without them | ~70 bytes per flagged sample | slowed down by long runs |
| `"offset"` | `"zero"`, `"conditional_mean"` | one intensity offset per run | unbiased with `"zero"`, generally not exact; with `"conditional_mean"`, biased by the signal filled as noise, unless refilled | ~70 bytes per run | long runs cost fewer unknowns |
| `Polynomial(ncoeff)` | `"zero"` | the coefficients of a polynomial per run | unbiased, generally not exact | ~70 bytes per coefficient + 32 bytes per nonconstant run | fewer unknowns than per sample for long runs |
| `None` | `"linear"`, `"conditional_mean"`, `"conditional_draw"` | none: the filled TOD is used as data | approximate; a conditional fill is exact only for the supplied sky estimate | no PCG state | no extra unknowns; a conditional fill has an inner CG |
| splitting (`split_gap_s`) | | none: the run is dropped and the chunk split | noise correlations across the gap neglected | less | not slowed down |

Inside a long run the unknowns of `"sample"` are strongly correlated by the
1/f noise and converge slowly: on two days of 4 detectors
($f_\text{knee}$ = 50 mHz) a one-hour gap took the PCG from 25 to 71
iterations, and splitting it (the default, 300 s) brought it back to 25. In
the same test `"sample"`, `"offset"` and splitting gave the same map errors
(see the [flags notebook](notebooks/flags)). Splitting every run
(`split_gap_s=0`) makes many short chunks of any length; their FFTs run on
fast lengths (see [noise model](algorithm.md#noise-model)), so this costs no
extra time either. For isolated flags `"offset"` and `Polynomial` are
identical to `"sample"`, including its memory cost.

Gap filling means assigning numbers to missing samples so that regular FFTs
can be used; it does not necessarily mean adding random noise. With one
unknown per sample any fill would give the same map, since its change is
absorbed by the unknowns; with a restricted basis (`"offset"`,
`Polynomial`) only changes in that basis are, so their fill is zero (or,
for `"offset"`, the conditional mean, the C++ `-G`).

### Linear fill

`Gaps(unknowns=None, fill="linear")` implements the approximate normal
matrix of [Patanchon et al. (2008), Sect. 3.6](https://arxiv.org/abs/0711.3462):
the flagged rows of the pointing and of the fitted templates are zero, with
no unknowns and no Schur-complement correction. Each run is filled with a
line fitted to the valid samples within 20 samples on each side, plus
independent Gaussian white noise whose rms is estimated from the fit
residual (two fitted parameters). At a chunk edge only the available side
is used; with one neighbour the fill is constant, with none it is zero.
The synthetic values affect the right-hand side through the noise
correlations, although they are not hits. This is not a constrained noise
realization and can bias the sky, especially on large scales or for long or
dense gaps; validate the signal transfer and the noise spectra before using
it for science. Without padding only the synthetic values and views of the
original TOD and flags are kept; the filled TOD is materialized one chunk
per worker. With padding the filled, padded chunks are stored as for the
other choices.

### Polynomials

`Gaps(unknowns=Polynomial(ncoeff=None))` implements the compressed cut model
of [Naess et al. (2025), Sect. 3.3.3](https://arxiv.org/abs/2503.14451), with
the sky and fitted templates zero on the flags and a Legendre series fitted
in each run. With `ncoeff=None` a run of up to 1 / 3 / 6 / 20 samples has
1 / 2 / 3 / 4 coefficients; beyond that the count is the nearest integer to
$5 + T/4$, with $T$ the duration in seconds (sample count / sampling rate).
Ties round upward, and the count is capped at the number of samples. These
are the ACT thresholds, kept literally at LiteBIRD sampling rates, not an
optimization for LiteBIRD.

```python
import numpy as np
from pysanepic import Gaps, GLSParameters, Polynomial

# Published ACT rule (default).
params = GLSParameters(gaps=Gaps(unknowns=Polynomial()))

# Fixed coefficient count per run: 1 = offset, 2 = linear, 3 = quadratic.
params = GLSParameters(gaps=Gaps(unknowns=Polynomial(ncoeff=3)))

# One constant plus one coefficient per two seconds, at most eight.
def cut_counts(lengths_samples, fs_hz):
    return np.minimum(8, 1 + np.ceil(lengths_samples / fs_hz / 2).astype(int))

params = GLSParameters(gaps=Gaps(unknowns=Polynomial(ncoeff=cut_counts)))
```

This is a **coefficient count**, not a polynomial degree: degree = count - 1.
The count is always capped at the number of samples of each run, also for
custom rules. A callable receives all the run lengths of one chunk as a 1D
integer array and that chunk's sampling rate in Hz; it must return a positive
integer scalar or a positive integer array of the same shape. It should be
pure and deterministic, since calibration reuses the GLS setup with the same
runs. Invalid counts or shapes raise ValueError. `ncoeff=1` is equivalent
to `"offset"`; a rule returning `lengths_samples` gives `"sample"`.
Custom rules tune the approximation and should be validated against it.
The low-level {class}`~pysanepic.GLS` takes the runs explicitly, as
`polynomials` (one `(start, stop, ncoeff)` array per chunk).

The basis is evaluated by recurrence without storing a design matrix.
For high orders (`ncoeff > 4` and `ncoeff**2 > 4 * run_length`),
sampled Legendre columns are replaced by discrete orthonormal Gram
polynomials, spanning **the same polynomial space of the same dimension**.
Low degrees use the degree recurrence; high degrees use the symmetric Hahn
difference equation on the sample grid, evaluated from the endpoint to the
middle and reflected with parity to avoid endpoint instability. This is a
change of coordinates, not a switch to full sample marginalization.
See the [Hahn difference equations](https://dlmf.nist.gov/18.22.ii).
Coefficients belong to their chunk and MPI process. Their
preconditioner is the exact own-noise diagonal of $C^T N^{-1} C$ (as for the
other local unknowns); long runs use FFT autocorrelations in setup. If the
number of coefficients equals the sample count, an identity basis avoids
an ill-conditioned polynomial representation and gives exact marginalization.
Otherwise the restricted space changes the noise weighting and need not give
minimum-variance maps.

This reproduces the cut parametrization, not ACT's full preprocessing:
their Sect. 3.1 also predicts glitch values using other detectors before
noise estimation and filtering.

### Conditional fills

`fill="conditional_mean"` or `"conditional_draw"` (and
`margin_fill="conditional_mean"`) fill the missing samples with the mean, or
a random draw, of the Gaussian noise conditional on the valid samples of the
chunk:

$$n_f\mid n_u \sim \mathcal N\!\left(
N_{fu}N_{uu}^{-1}n_u,\quad
N_{ff}-N_{fu}N_{uu}^{-1}N_{uf}\right),$$

where $u$ are the valid samples and $f$ the missing ones (flagged samples
and margins, in one CG per chunk), and $n_u$ is the TOD minus a sky
estimate: `make_maps(sky_model=...)`, or the maps of the previous solve in
the refills. With `unknowns=None` a conditional fill needs one of the two:

```python
from pysanepic import Gaps, GLSParameters, make_maps

# data, nside and initial.maps are already available; the model is in the
# output map coordinates ("G" here) and at the output nside, or supplied as alm.
gaps = Gaps(
    unknowns=None,
    fill="conditional_draw",      # or "conditional_mean", without random noise
    seed=42,
    fill_tol=1e-12,
    fill_maxiter=1000,
    fill_preconditioner="sine",   # None: plain CG for comparison
)
result = make_maps(data, nside, params=GLSParameters(gaps=gaps), sky_model=initial.maps)
print(result.fill_iterations)  # the largest fill CG count, against fill_maxiter
```

For noise-only input pass an explicit zero sky model. The model is
subtracted and its binned map restored as usual. The fill contains noise,
not the sky signal in the gap, and its bias is linear in the error of the
sky estimate. A DetectorGroup is filled jointly across detectors, margins
included, with the common-mode precision of the GLS.

The implementation solves $Q_{ff}x=-Q_{fu}n_u+g_f$, with $Q=N^{-1}$ and
$\operatorname{Cov}(g)=Q$; dropping $g_f$ gives the conditional mean.
Products use FFTs without a dense time-domain covariance: one FFT circle per
chunk, rotated so that its two margins are one gap (~30 % fewer CG
iterations). For common modes, a low-rank factor generates $g$ without a
dense detector covariance per frequency. The draw uses the full FFT grid,
before restricting to the observed time range, so its covariance matches
the precision used by the map-maker. The chunks are filled in threads, one
each.

Weights must be finite and positive except for an optional zero DC weight.
With zero DC, a fully missing detector over the complete FFT grid has no
proper conditional distribution and raises ValueError. Failure to converge
raises RuntimeError. `Gaps.fill_tol` and `fill_maxiter` control the fill CG,
whereas `GLSParameters.tol` and `maxiter` control the map PCG. They and
`fill_preconditioner` are for the conditional fills: values other than the
defaults otherwise raise ValueError. `fill_preconditioner="sine"` (default)
uses positive definite blocks for the individual runs: runs longer than 32
samples use an orthonormal DST-I and the detector's own inverse noise
spectrum interpolated at frequencies `j / (2 * (run_length + 1))` in cycles
per sample; short runs use the own-noise diagonal. The blocks ignore the
correlations between runs and detectors, while the **CG operator keeps the
full GLS precision**, including common modes and FFT extension. This
follows the [sine-transform preconditioning approach](https://arxiv.org/abs/1404.5332).
Both stop on the true, unpreconditioned squared relative residual.

A single draw frozen during the map PCG is not exact GLS marginalization or a
Gibbs map sampler. `unknowns="sample"` remains the exact reference.

The public {func}`~pysanepic.conditional_gap_fill` operates directly on
noise residuals, independently of map-making; it returns `(filled, info)`:

```python
from pysanepic import conditional_gap_fill

# residual is noise-only, flags is boolean, and noise/fs/nfft are known.
filled, info = conditional_gap_fill(
    residual, flags, noise.weights(nfft, fs), fft_length=nfft,
    rng=42, draw=True, tol=1e-12, maxiter=1000, preconditioner="sine",
)
```

Residuals may be `(ns,)` or simultaneous `(ndet, ns)` arrays. For the latter,
pass per-detector weights and optionally a coupling array of shape `(ndet, r)`
and mode_psd of shape `(r, nfft//2+1)` for the common modes. Weights are
inverse noise eigenvalues as in GLS, not a one-sided PSD. Good samples are
preserved and inputs are not modified. `info` contains the iterations, the
convergence, and the squared relative residual of the gap solve.

### Refills

The conditional mean treats the sky signal in the valid samples as noise,
and the offsets of the margins and runs absorb only a constant of it: the
maps are biased. `Gaps(refill_iterations=k)` (with `"conditional_mean"` in
`fill` or `margin_fill`) then solves k more times: each refill fills the
same samples from the TOD minus the sky of the previous maps $m'$,
$-[N^{-1}]_{xx}^{-1}[N^{-1}]_{xy}\,(y - P m')$, so that they hold the noise
alone, removes their unknowns, and starts the PCG from the previous
solution. This EM algorithm converges to the GLS without the missing
samples and keeps the lower large-scale noise of the fill; two refills
usually suffice for the margins, the runs of flagged samples need more.
`MapResult.solve_iterations` has the PCG iterations of every solve.

With `refill_tol` (a fraction in (0, 1), the C++ `-Y` is its inverse) each
refill stops when its residual is that fraction of its start, and the
refills stop after the first one whose residual after one PCG iteration is
≤ `tol`. They also stop if they stagnate: after more than 20 refills, when
that residual is not 2 times below the one of 20 refills earlier
(`MapResult.converged` is then `False`). `refill_iterations` is then a
maximum. The residuals of every solve are divided by $\lvert b\rvert^2$ of the first one, as SANEPIC's
`var00`. The refills read the data `refill_iterations + 1` times and are
not available with `sky_model`, templates, sub-pixel terms or calibration,
except the ECM calibration below.

With many refills (runs of flagged samples, a steep 1/f noise) each one
corrects only a few per cent of the remaining error. From the fourth refill,
`refill_acceleration` (default 5) therefore starts each one from a
combination of that number of previous refills (Anderson acceleration) of
the maps, and of the gains of the ECM calibration below. The maps at
convergence are the same. On one year of 8 detectors with
$f_\text{knee}$ = 0.1 Hz, α = 2 and 5 % of flagged samples, 24 refills
instead of 91, and 26 instead of 118, stopped by stagnation, with the ECM. The
memory is about twice that number of maps, shared among the MPI processes;
0 gives the plain refills of the C++.

`Gaps(first_guess=maps)` (C++ `-V`) gives the maps $m'$ of the first solve,
e.g. a dipole: its fills are then from the TOD minus $P m'$, so that they
hold less sky signal; the next refills use the previous maps as before.

`CalibrationParameters(method="ecm")` (C++ `-r`) fits one gain per
`DetectorData` inside the refills, an expectation conditional maximization: each
refill fills the missing samples with the gains of the previous one, solves
the maps of the TOD calibrated by $1/g$, then fits the gains on the filled
TOD, normalized by the orbital dipole (`DetectorData.dipole`, needed). With
`lambda_step=True` (default, C++ `-x`) a step along the degeneracy of a
common scale of the gains and of the maps follows each fit, which makes the
absolute gain converge in far fewer refills. It needs
`Gaps.refill_iterations`, `gain_period_s=np.inf`, and with flagged samples
`Gaps(unknowns="offset", fill="conditional_mean")`; `MapResult.gains` has
the gains (those of the last maps) and `calibration_iterations` the number of
fits. The gains need many more refills than the maps (tens, not two): set
`refill_tol` and a large `refill_iterations`, and check
`MapResult.converged`. The refills stop when the residual after one PCG
iteration is ≤ `tol` and no gain changes by more than
`CalibrationParameters.gain_tol` (relative; default $0.3\sqrt{\texttt{tol}}$; with a steep 1/f noise, a larger one saves
refills that change the gains much less than the noise).
The residual alone is not enough: it hardly depends on the gain common to all
detectors, which only the orbital dipole fixes, and with the acceleration it
reaches `tol` before this gain has converged. Below `tol`, the rule of the
stagnation applies to the change of the gains.

When to use it, on one year of 8 simulated detectors with constant gains:
with α = 1 and $f_\text{knee}$ = 0.1 Hz, in chunks of 24 h, both methods give
the same gains (common error ≤ 3·10⁻⁴) and maps, and `"linear"` is about twice
as fast. With α = 2, the gains of `"linear"` have common errors of up to
several per cent, with margins of zeros or extrapolated, those of `"ecm"`
1.6·10⁻³ rms and at most 4·10⁻³ over 14 noise realizations, without a
significant mean, and its maps much less noise at large scales
(`tools/benchmark_calibration_methods.py`).

```python
gaps = Gaps(unknowns="offset", fill="conditional_mean", margin_fill="conditional_mean",
            refill_iterations=400, refill_tol=1 / 30, fill_tol=1e-16, fill_maxiter=5000,
            first_guess=dipole_maps)
res = make_maps(data, nside, params=GLSParameters(gaps=gaps),
                calibration=CalibrationParameters(method="ecm", gain_period_s=np.inf))
```

### Random seeds and MPI

Pass the **same** non-negative `Gaps.seed` (default 0) on every MPI rank.
Each chunk has its own stream:

```python
rng = np.random.default_rng([seed, rank, chunk])
```

with `chunk` its index on the rank. Consequently:

| Change between runs | Random fill |
|---|---|
| Same inputs, flags, chunking, rank assignment and local order | Repeatable within floating-point precision |
| Only the thread count changes | Same random numbers; small numerical differences may remain |
| Rank count, rank assignment, chunking or input order changes | Generally a different realization |
| `fill="conditional_mean"` | No random draws, no seed |
| `"sample"`, `"offset"` or `Polynomial` with `"zero"` | No random fill, no seed |

Only `"linear"` and `"conditional_draw"` use random numbers; a seed other
than 0 with any other fill raises ValueError. In the calibration passes the
same streams give the same white draws; the filled values can nevertheless
change because the calibrated residual and the noise scale change. The
fills are fixed during each map PCG solve.

## FFT precision

The FFTs that apply $N^{-1}$ take most of the time of an iteration (~60% in
the one-year benchmark). With `fft_dtype=np.float32` those applied to the PCG
search directions run in single precision: on G100 they are ~45% faster
(relative error ~3e-7), while the right-hand side and the true residual
(recomputed every 10 iterations and at convergence) stay in float64, so the
solution is still controlled in double precision. On 14 days of 8 detectors
the iterations were the same and the GLS took 21% less time at `tol=1e-8`
(15% at 1e-12); the maps differed from the float64 ones by ~1e-6 of their
rms, 10⁴ times less than the difference between `tol=1e-8` and 1e-12.

