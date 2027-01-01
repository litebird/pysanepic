# Algorithm

## The GLS problem

The data of a detector are modelled as $d = P m + n$, where $m$ are the I, Q,
U maps, $P$ projects them to the timeline,
$(Pm)_t = I_{p_t} + \gamma\,(Q_{p_t}\cos 2a_t + U_{p_t}\sin 2a_t)$, and $n$ is
Gaussian noise with covariance $N$. The generalized least-squares map

$$
\hat m = (P^T N^{-1} P)^{-1} P^T N^{-1} d
$$

is the minimum-variance unbiased estimate of $m$. pysanepic solves
$(P^T N^{-1} P)\,\hat m = P^T N^{-1} d$ with preconditioned conjugate gradients
(PCG), never building $P^T N^{-1} P$: each iteration applies $P$, $N^{-1}$
and $P^T$ to the whole data set once.

## Noise model

The noise of each detector is assumed stationary within a chunk of `chunk_s`
seconds, with a power spectrum $P(f)$: a 1/f model ("toast" or "keshner", see
[conventions](usage.md#conventions)) or a tabulated spectrum.
$N^{-1}$ is applied as a circulant filter, in Fourier space with ducc0:
$N^{-1} t = \mathrm{irfft}(\mathrm{rfft}(t)/P(f))$, one chunk at a time.
`make_maps` runs the FFT of each chunk on the smallest even length with small
prime factors ({func}`~pysanepic.fast_fft_length`): a chunk of awkward
length, e.g. split at a gap, is zero-extended and the result truncated, so
the weight is the corresponding block of a slightly longer circulant (still
positive definite: no bias). An FFT of 6480001 samples is 7 times slower than
one of 6553600.
With $f_\text{min} = 0$ the zero frequency has zero weight and the mean of each
chunk is not used.

Neglected:

- correlations between different chunks, including two `DetectorData` of the
  same detector;
- the non-periodicity of the noise within a chunk: an FFT joins the end of a
  chunk to its start. `pad_s` moves this junction outside the data, see
  [padding](parameters.md#padding).

The noise parameters or spectra are given by the user (or by litebird_sim,
which uses those of the simulation), or estimated from the residual of a first
map with {func}`~pysanepic.estimate_noise` (see
[estimating the noise](usage.md#estimating-the-noise)).

## Correlated noise

For the chunks of a {class}`~pysanepic.DetectorGroup`, observed at the same
times, $N(f) = D(f) + U\,\Lambda(f)\,U^T$ per frequency, with $D$ the own
noise of the detectors, $U$ the couplings (detectors × modes) and $\Lambda$
the spectra of the $r$ modes. With the Woodbury identity

$$N^{-1} = D^{-1} - D^{-1} U M U^T D^{-1}, \qquad
M = (I + \Lambda\, U^T D^{-1} U)^{-1}\,\Lambda,$$

$N^{-1}$ costs $O(n_\text{det}\, r + r^3)$ per frequency besides the FFTs. It is
applied in two passes over the detectors of the group: the first accumulates
$z = \sum_i U_i D_i^{-1} \tilde t_i$ ($r$ spectra), the second computes
$D_i^{-1}(\tilde t_i - U_i M z)$ for each detector, from the spectra
$\tilde t_i$ of the first pass, kept while the group is processed (8 bytes
per sample of the group): the same FFTs as uncorrelated noise. The block preconditioner uses $D$ only, so the PCG needs
more iterations when the modes are strong, unless the two-level preconditioner
is used (see [below](#two-level-preconditioner)). Q/U signal in pixels where Q/U are not
solved (too few angles) is not modelled, and with correlated noise it leaks
into other pixels.

## Preconditioner

The default preconditioner is the inverse of the exact 3×3 I/Q/U block of
$P^T N^{-1} P$ in each pixel. Since $N^{-1}$ is circulant within a chunk, with
first row $c = \mathrm{irfft}(1/P(f))$, the block of pixel $p$ is

$$
\sum_{\text{chunks}} \sum_{t, t' \in p} c_{(t - t') \bmod n}\; w_t w_{t'}^T,
\qquad w_t = (1, \gamma\cos 2a_t, \gamma\sin 2a_t),
$$

computed at setup over all pairs of samples of a chunk falling in the same
pixel. For white noise it is the inverse covariance of the binned map.
SANEPIC's `"jacobi"` preconditioner keeps the exact I diagonal and uses
$2/\text{diag}_I$ for Q and U.

## Two-level preconditioner

A preconditioner local to each pixel cannot fix the slowest modes of the
PCG, the large-scale modes of I: with common modes between detectors there are
a dozen eigenvalues of the preconditioned system much smaller than the others,
and the iterations double. With `coarse_nside` the preconditioner becomes

$$M_2 = M + Z\,E^{-1} Z^T, \qquad E = Z^T P^T N^{-1} P\, Z,$$

with $Z$ the indicators (in I) of the pixels of a coarse HEALPix map: the
coarse I map is solved exactly at every iteration. $E$ is computed at setup,
one product by $P^T N^{-1} P$ per coarse pixel, about one PCG iteration each;
afterwards $M_2$ costs two sums over the coarse pixels. This is the additive
two-level preconditioner of Grigori, Stompor & Szydlarski (2012), with a
coarse space of piecewise-constant maps instead of eigenvectors. By default
(`coarse_nside=0`) the coarse space is the I monopole alone, $Z$ a single
column (one coarse pixel, the whole sky): $E$ costs one product, and it removes
the slowest mode of the PCG, the monopole, poorly constrained by 1/f weights
and, with calibration, coupled to the common gain. The C++ SANEPIC uses the
Jacobi preconditioner only.

## Iterations

The PCG starts from $m = 0$ and stops when
$\lvert r\rvert^2/\lvert b\rvert^2 <$ `tol`, with $b = P^T N^{-1} d$ (the
SANEPIC criterion). The true residual $b - P^T N^{-1} P m$ is recomputed every
10 iterations to avoid the drift of the recursive one. Pixels without hits,
and Q, U in pixels with a poor angle coverage, are excluded from the
unknowns.

The slowest modes are the I monopole and the largest-scale temperature
harmonics, which 1/f noise constrains least: with the LiteBIRD IMO noise the
PCG needs a few tens of iterations, while a steep 1/f noise
($f_\text{knee}$ = 100 mHz, α = 2) needs hundreds.

## Padding

With `pad_s > 0`, each chunk is extended by `pad_s` seconds on both sides,
filled with zeros, an extrapolation of the data or the conditional mean of
the noise (`Gaps.margin_fill`). Each margin is assigned to its own *virtual
pixel*, an intensity offset solved together with the maps and then
discarded, so the padding does not enter the maps.

## Flagged samples

The runs of flagged samples shorter than `split_gap_s` and the margins are
the missing samples of a chunk; `GLSParameters.gaps` ({class}`~pysanepic.Gaps`)
sets their unknowns and their TOD, see
[flagged samples and margins](parameters.md#flagged-samples-and-margins).

With `Gaps(unknowns="sample")` (default) or `"offset"`, flagged samples point
to *local unknowns*: intensity-only values that are not pixels of the map and
belong to the process holding the samples, so they take no part in the
reduce-scatter and allgather of the PCG; their TOD is set to 0. With one
unknown per sample the solution is the exact GLS without the flagged
samples: each of them is fitted freely, which is the same as removing it
from the data while keeping the noise correlations of the others. With one
unknown per run (`"offset"`) the zeros are exactly described by the offset,
so there is no bias. The preconditioner of a local unknown is its diagonal
element of $P^T N^{-1} P$ (or a sine-transform block for long runs,
`flag_preconditioner`). Long runs can instead split the chunk
(`split_gap_s`).

`Gaps(unknowns=Polynomial(...))` instead fits a small Legendre series in
each run, with the coefficient counts of Naess et al. (2025), Sect. 3.3.3.
For zero-filled flagged TOD, the joint design is [P, C], with P zero on the
runs and C supported only there. C and C^T are evaluated by recurrence
without a stored design matrix, and the coefficients occupy local PCG state
like the other flag unknowns. The preconditioner is the exact diagonal
C^T N^-1 C for each chunk's own noise (direct sums for short runs, FFT
autocorrelations for long ones). This is exact for the restricted model,
generally not equivalent to marginalizing every missing sample; no noise
draw is needed. At high orders a discrete orthonormal Gram basis replaces
the sampled Legendre basis, preserving its span and coefficient count. The
Hahn difference equation gives stable high-degree columns without storing a
design matrix; a full sample count still uses identity.

With `Gaps(unknowns=None)`, flagged samples instead have zero pointing and
template rows, without local unknowns (the label `NO_UNKNOWNS` in
{class}`~pysanepic.GLS`). The operator is the sky/template block of the
extended normal matrix, omitting the Schur correction from marginalization.
Its RHS uses filled data, including the correlations from the filled
samples to the valid ones. With `fill="linear"` (a local line plus white
noise) this is the approximate treatment of Patanchon et al. (2008),
Sect. 3.6, and can bias the signal.

The conditional fills (`fill="conditional_mean"` or `"conditional_draw"`,
`margin_fill="conditional_mean"`) are the mean, or a Gaussian draw, of the
noise in the missing samples conditional on the valid residuals after
subtracting a sky estimate (`sky_model`, or the previous maps in the
refills). They solve Q_ff x = -Q_fu r_u + g_f with Cov(g)=Q; the mean omits
g. FFTs apply Q without dense time matrices, on one circle per chunk
rotated so that its two margins are one gap. DetectorGroup fills use the
joint common-mode model. The fill is fixed during the map solve. The inner
solve uses a CG with independent own-noise sine-transform blocks for long
runs and diagonal scaling for short ones; cross-run and detector
correlations remain in Q_ff. The preconditioner changes convergence, not the
model or the true-residual acceptance criterion; it can be disabled with
`Gaps(fill_preconditioner=None)`.

With `refill_iterations`, the missing samples with a conditional mean are
filled again after each solve from the TOD minus the sky of its maps, with
no unknowns (their offsets removed), and the PCG restarts from the previous
solution: an EM algorithm that converges to the GLS without them. It is a
fixed-point iteration $u \leftarrow F(u)$ of the maps (and of the gains of the
ECM calibration), which Anderson acceleration (`refill_acceleration`) makes
faster: with $f = F(u) - u$ and $\Delta$ the differences between the last
refills, the next $u$ is $F(u) - \Delta F\,c$, with the $c$ that minimizes
$\lvert f - \Delta f\,c\rvert$.

## Calibration

The TOD is modeled as $d = g\,(P m + D) + n$, with $D$ the dipole and one gain
$g$ per detector and period. Around the current gains,
$d/g - D = P m + T\,\delta g + n$ with $T = D + P m_\text{prev}$ (the
template, piecewise in time: one amplitude per period). The template
amplitudes are local unknowns like those of flagged samples, with $T$ as
their column of the pointing matrix, so the PCG solves for map and
$\delta g$ at once, without MPI communication for the gains; their
preconditioner is the exact diagonal of $T^T N^{-1} T$, computed at setup
from the autocorrelation of each amplitude's template (an FFT of twice its
span) and the first row of the circulant $N^{-1}$. Then
$g \leftarrow g\,(1 + \delta g)$, `n_iter` times; the pixels, the
preconditioner and the coarse level are set up once, and each iteration only
replaces the TOD and the templates (`GLS.set_templates`) and starts the PCG
from the maps of the previous one.

Templates are not applied to samples in pixels whose Q/U are not solved: their
polarized signal is not in the model and would bias the amplitudes. Those
samples are then out of every fit, but still in the maps, calibrated with the
gains of the previous iteration, and the iterations would converge slowly
(~2x each with few detectors): after the first iteration they are flagged like
those out of every mask (one more GLS setup, only if there are such pixels).
Likewise the samples out of a `mask` get one unknown each during the
iterations, and one last solve with the final gains makes the maps
with all the samples. A gain common to all periods and detectors is
degenerate with the scale of the map except through the part of $D$ that is
not fixed on the sky, the orbital dipole: it sets the absolute calibration.
In noiseless tests the iterations converge as
$3\times10^{-4} \to 3\times10^{-8} \to 5\times10^{-15}$.
`gain_tol` stops the iterations when the largest $|\delta g|$ (a maximum over
the MPI processes) is below it.

With `method="ecm"`, the gains (one per `DetectorData`) are not unknowns of the
PCG but are fitted between the [refills](parameters.md#refills), an
expectation conditional maximization. Each refill fills the missing samples
with the current gains and maps and solves for the maps of $d/g - D$, with the
weights $g^2 N^{-1}$. Then, with $Y$ the filled TOD in the units of $d$ and
$s = P m + D$ (0 in the missing samples),

$$g = \frac{s^T N^{-1} Y}{s^T N^{-1} s}$$

for each `DetectorData`, and with `lambda_step` a common factor of all of them,

$$\lambda = \frac{\sum g\,D^T N^{-1} (Y - g\,P m)}{\sum g^2\,D^T N^{-1} D},$$

with $g \leftarrow \lambda g$ and $m \leftarrow m / \lambda$: $g\,P m$ does not
change, so only $D$ fixes $\lambda$, along the direction in which the fits
converge slowly.

## Sky model and templates

A sky model $S$ is subtracted from the TOD, $d - S(t) = P\,m_\text{res} + n$,
and the maps are $m_\text{res} + \bar S$, with $\bar S$ the binned map of
$S(t)$, $(P^T W P)^{-1} P^T W S$ with $W$ the white-noise weight $1/\sigma^2$
of each detector (`GLSParameters.binned_weights`: "noise" by default, "equal"
for $W = 1$, or one weight per detector name, e.g. per pair of detectors in a
horn). For a model sampled in the pixel
$S(t) = P\,\bar S$ and nothing changes where Q/U are solved; for alm
interpolated at the pointing, $S(t) - P\,\bar S$ is the structure of the
model below the pixel size, which the GLS would otherwise spread through the
1/f weights. If the model is exact, $m_\text{res}$ is noise only and the maps
are the binned maps of the signal.

Templates $B_k(t)$ (sky signals sampled at the pointing, or TODs given per
detector) enter the model as $\sum_k a_{ik} B_k(t)$. Amplitudes per
`DetectorData` and period are *local* unknowns, like the gains. Amplitudes
per detector or common to all are *shared* unknowns: a detector has
`DetectorData` on several processes, so they are kept on the first process,
broadcast before each product and summed over the processes after it (an
allreduce of a few numbers per PCG iteration). For a sky template the
common part $\sum_i a_{ik}$ is degenerate with the map (exactly for a
template given as maps): with `sum_zero` the constraint $\sum_i a_{ik} = 0$
is imposed by projecting the shared part of the PCG vectors (the operator
becomes $\Pi A \Pi$, with $\Pi$ the projector on the constraint). With
calibration all of it is linearized together: $d/g - D - S - \sum a B =
P\,m_\text{res} + T\,\delta g + \sum B\,\delta a + n$, $T = D + S + \sum a B
+ P\,m_\text{res,prev}$.

The covariance of the shared amplitudes, marginalized over the maps and the
local unknowns, is the shared block of $A^{-1}$ (of the pseudo-inverse of
$\Pi A \Pi$ with constraints): column $j$ is the shared part of the solution
of $A x = e_j$ ($\Pi e_j$), one PCG solve per shared amplitude
(`GLS.shared_covariance`).

## Differences from the C++ SANEPIC

- 3×3 block preconditioner (the C++ code has the Jacobi one, also available);
- Q/U solved only where the angle coverage allows it (`min_pol_rcond`);
- polarization efficiency, ideal HWP and rotation between coordinate systems;
- noise weights computed from (NET, $f_\text{knee}$, α, $f_\text{min}$),
  or from a tabulated spectrum given as arrays rather than read from files;
- zero padding (`Gaps(margin_fill="zero")`) besides SANEPIC's
  extrapolation, margins filled with the conditional mean of the noise
  (`margin_fill="conditional_mean"`, the C++ `-q 2`), and refills from the
  TOD minus the previous maps without margin offsets
  (`refill_iterations`, the C++ `-y`, with `refill_tol`, the inverse of the
  C++ `-Y`) and their acceleration (`refill_acceleration`, not in the C++);
- flagged samples (the C++ code reads the options `-g` and `-M` but does
  not use them; it has `-G` for the runs of flagged samples filled as the
  margins, `Gaps(unknowns="offset", fill="conditional_mean")`);
- calibration on the dipole and template fitting;
- MPI without a master process: each process handles its own data, and the
  PCG state is distributed over the processes by pixel (see
  [MPI](performance.md#mpi-and-threads)); threads within each process;
- a few bugs of the reference code fixed (see the history of `cpp/`).

## Limitations

- No correlations between chunks of time; correlations between detectors only
  through common modes of a `DetectorGroup` (see above).
- No data splits (half-mission, detector subsets) in one call: run
  `make_maps` once per split.
- Every process still holds two full-size maps, the search direction for $P$
  and the map accumulating $P^T$, so the memory per process grows with nside
  (see [memory](performance.md#memory)).
