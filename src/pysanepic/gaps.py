"""The missing samples of the chunks of make_maps: the runs of flagged
samples (DetectorData.flags), the padding margins of the chunks
(GLSParameters.pad_s) and the samples left out of the calibration masks.

GLSParameters.gaps, a :class:`Gaps`, says what the GLS fits on them (their
unknowns) and what their TOD holds (their fill); this module builds the
labels and the TOD of each chunk accordingly, and solves the conditional
Gaussian fills (:func:`conditional_gap_fill`, with Fourier precision
operators).
"""

import contextlib
import difflib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields

import ducc0
import numba
import numpy as np

from .gls import (
    NO_UNKNOWNS,
    _axpy,
    _GapFilledTOD,
    _xpby,
    numba_threads,
    resolve_nthreads,
)

_UNKNOWNS = ("sample", "offset")
_FILLS = ("zero", "linear", "conditional_mean", "conditional_draw")
_MARGIN_FILLS = ("zero", "extrapolate", "conditional_mean")
# the fills of the flagged samples allowed with each kind of unknowns
_ALLOWED_FILLS = {"sample": ("zero",), "offset": ("zero", "conditional_mean"), "Polynomial": ("zero",),
                  None: ("linear", "conditional_mean", "conditional_draw")}


def _one_of(name, value, allowed):
    """Raise ValueError if `value` is not among `allowed`, suggesting the closest name."""
    if any(value is a or (isinstance(value, str) and value == a) for a in allowed):
        return
    names = [a for a in allowed if isinstance(a, str)]
    close = difflib.get_close_matches(value, names, n=1) if isinstance(value, str) else []
    hint = f" (did you mean {close[0]!r}?)" if close else ""
    raise ValueError(f"{name} must be {_listed(allowed)}, not {value!r}{hint}")


def _listed(values):
    names = [repr(v) for v in values]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


def _validate_fill_solve(tol, maxiter, name="conditional_gap_fill"):
    if not np.isscalar(tol) or not np.isfinite(tol) or not 0 < tol < 1:
        raise ValueError(f"{name}: the tolerance must be finite and between 0 and 1")
    if isinstance(maxiter, (bool, np.bool_)) or not isinstance(maxiter, (int, np.integer)) or maxiter < 1:
        raise ValueError(f"{name}: the maximum number of iterations must be a positive integer")


@dataclass(frozen=True, kw_only=True)
class Polynomial:
    """Gaps.unknowns: each run of flagged samples is fitted by the
    coefficients of its own polynomial (the compressed cut model of Naess et
    al. 2025, Sect. 3.3.3), with its TOD set to 0. Exact GLS with these
    extra unknowns: no bias if the flags do not depend on the noise.

    ncoeff : None (default), positive integer, or callable, the number of
        coefficients of each run (its degree plus one). None keeps the
        paper's rule (from the duration of the run, tuned for ACT, not for
        LiteBIRD), an integer fixes it (1: one offset per run, as
        unknowns="offset"; 3: quadratic), and a callable takes (run lengths
        array in samples, sampling rate in Hz) and returns a positive integer
        scalar or one count per run. Counts are capped at the length of the
        run (all of them: one unknown per sample, as unknowns="sample"); high
        orders use discrete orthonormal polynomials spanning the same space.
        Pure, deterministic callables keep the results reproducible.
    """

    ncoeff: int | Callable | None = None

    def __post_init__(self):
        r = self.ncoeff
        if r is not None and not callable(r) and (isinstance(r, (bool, np.bool_)) or not isinstance(r, (int, np.integer)) or r < 1):
            raise ValueError("Polynomial.ncoeff must be None, a positive integer, or a callable (lengths, fs) -> counts")

    def _counts(self, lengths, fs):
        """The number of coefficients of runs of `lengths` samples at `fs` Hz.

        ncoeff None: the counts of Naess et al. (2025), Sect. 3.3.3, from the
        durations length / fs (nearest-integer ties round upward)."""
        lengths = np.asarray(lengths, dtype=np.int64)
        rule = self.ncoeff
        if rule is None:
            # Cap in floating point before casting, also at tiny sampling rates.
            with np.errstate(over="ignore"):
                counts = np.floor(np.minimum(5.5 + lengths / fs / 4.0, lengths)).astype(np.int64)
            counts = np.select([lengths <= 1, lengths <= 3, lengths <= 6, lengths <= 20], [1, 2, 3, 4], default=counts)
        elif callable(rule):
            counts = np.asarray(rule(lengths, float(fs)))
            if counts.dtype.kind not in "iu" or np.any(counts < 1):
                raise ValueError("Polynomial.ncoeff: the callable must return positive integer counts")
            if counts.ndim and counts.shape != lengths.shape:
                raise ValueError("Polynomial.ncoeff: the callable must return a scalar or one count per run")
        else:
            counts = min(int(rule), int(lengths.max(initial=1)))
        return np.minimum(counts, lengths).astype(np.int64)


@dataclass(frozen=True, kw_only=True)
class Gaps:
    """GLSParameters.gaps: what make_maps does with the missing samples of
    each chunk, the runs of flagged samples shorter than split_gap_s (longer
    ones split the chunk and are dropped) and, with pad_s > 0, the padding
    margins of the chunk, which are missing samples outside it.

    Two choices for the flagged samples, what the GLS fits on them
    (`unknowns`) and what their TOD holds (`fill`), and one for the margins
    (`margin_fill`), whose unknowns are one offset per margin (a "virtual
    pixel", not in the maps). After the first solve, `refill_iterations`
    solves fill them again from the TOD minus the sky of the previous maps.
    The samples left out of the calibration masks are not missing (their
    data are valid): they always have one unknown each, whatever `gaps`.

    Attributes
    ----------
    unknowns : the unknowns of the flagged samples. "sample" (default): one
        unknown per sample, the exact GLS without them (marginalization;
        ~70 bytes per flagged sample). "offset": one unknown per run, an
        intensity offset fitted to the TOD of the run. :class:`Polynomial`:
        the coefficients of a polynomial per run. None: no unknowns, their
        filled TOD is used as data (approximate: the fill can bias the maps).
    fill : the TOD of the flagged samples. "zero" (default). "linear": a line
        fitted to the valid samples within 20 samples of each side of the
        run, plus white noise with the rms of the fit residual (SANEPIC's
        fill, Patanchon et al. 2008). "conditional_mean" and
        "conditional_draw": the mean, or a random draw, of the noise in the
        gaps conditional on the valid samples of the chunk minus a sky
        estimate (make_maps' sky_model, or the maps of the previous solve in
        the refills; jointly across a DetectorGroup, with its common modes),
        with the N^-1 of the GLS; their bias is linear in the error of that
        estimate. Allowed: "zero" with "sample" or Polynomial, "zero" or
        "conditional_mean" with "offset" (the offset is fitted to the
        filled TOD), the other three with None (the conditional ones then
        need make_maps' sky_model or refill_iterations).
    margin_fill : the TOD of the margins, with pad_s > 0. "zero" (default:
        exactly described by the margin offsets, no bias). "extrapolate"
        (SANEPIC's choice): a line fitted to the first and last samples of
        the chunk (up to 20000, the missing ones replaced by the mean of the
        valid ones), extended into the margins and tapered to the chunk mean
        with a cosine. "conditional_mean": the mean of the noise in the
        margins conditional on the chunk, -[N^-1]_xx^-1 [N^-1]_xy y, in the
        same conditional fill as the flagged samples (with
        fill="conditional_draw", the margins are drawn too). "extrapolate"
        and "conditional_mean" reduce the edge effects of a steep 1/f noise
        (drifting data) more, but leave a part of the sky signal in the
        margins, which the offsets do not describe: refill_iterations
        removes it. A conditional `fill` with pad_s > 0 needs
        margin_fill="conditional_mean" (one fill for the chunk).
    refill_iterations : the number of solves after the first one (0, the
        default: none), with "conditional_mean" in `fill` or `margin_fill`
        (not "conditional_draw"). Each one fills the samples with a
        conditional mean again from the TOD minus the sky of the previous
        maps m', -[N^-1]_xx^-1 [N^-1]_xy (y - P m'), so that they hold the
        noise alone, removes their unknowns (the offsets of the margins and
        of the runs) and starts the PCG from the previous solution: an EM
        algorithm, which removes the bias of the fill and keeps its lower
        noise at large scales; two refills usually suffice for the margins,
        the runs of flagged samples need more. With refill_tol, the maximum.
        The data are read refill_iterations + 1 times (a generator is turned
        into a list). Not with sky_model, templates, subpixel_order > 0 or
        calibration, except CalibrationParameters(method="ecm"), fitted in
        the refills.
    refill_tol : None (default: every solve to GLSParameters.tol) or a
        fraction in (0, 1): each refill stops when norm(r)^2 is this
        fraction of its value at the start of the refill (or at tol), and
        the refills stop after the first one whose norm(r)^2 / norm(b)^2
        after one PCG iteration is <= tol (the previous maps are then the
        solution), or, after more than 20 refills, is not 2 times below that
        of 20 refills earlier (stagnation: MapResult.converged is False).
        The residuals of every solve are divided by the norm(b)^2 of the
        first one. Fewer PCG iterations for the same maps.
    refill_acceleration : number of previous refills (default 5) combined to
        start each one (Anderson acceleration), from the fourth: the maps m'
        of the fills and the start of the PCG (and the gains of
        CalibrationParameters "ecm") are extrapolated from those of the last
        refills, instead of being those of the last one. The same maps at
        convergence, in fewer refills with runs of flagged samples and a steep
        1/f noise; twice this number of maps in memory, shared among the MPI
        processes. 0: none, as the C++.
    first_guess : with refill_iterations, None (default) or maps m'
        ((npol, npix) or (npix,) for I, RING, at the nside and in the
        coordinates of the output maps), e.g. a dipole: the conditional fills
        of the first solve are from the TOD minus P m' instead of the TOD
        (their unknowns are still fitted), so that the filled samples hold
        less sky signal (C++ -V).
    fill_tol, fill_maxiter : squared relative residual threshold (default
        1e-12) and maximum number of iterations (default 1000) of the CG of
        each conditional fill; failure raises RuntimeError.
        MapResult.fill_iterations has the largest number used.
    fill_preconditioner : of that CG, "sine" (default: own-noise DST-I
        blocks for the runs of more than 32 samples, the diagonal for the
        others) or None (plain CG); the true residual controls convergence
        in either case.
    seed : non-negative integer, default 0, of the random fills ("linear",
        "conditional_draw"), with an independent stream per chunk (from the
        seed, the MPI rank and the chunk): reproducible for the same inputs,
        flags, order, chunking and MPI partition.

    fill_tol, fill_maxiter and fill_preconditioner other than the defaults
    need a conditional fill, and seed a random one.
    """

    unknowns: str | Polynomial | None = "sample"
    fill: str = "zero"
    margin_fill: str = "zero"
    refill_iterations: int = 0
    refill_tol: float | None = None
    refill_acceleration: int = 5
    fill_tol: float = 1e-12
    fill_maxiter: int = 1000
    fill_preconditioner: str | None = "sine"
    seed: int = 0
    first_guess: np.ndarray | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        u = self.unknowns
        if not (u is None or isinstance(u, Polynomial) or (isinstance(u, str) and u in _UNKNOWNS)):
            close = difflib.get_close_matches(u, _UNKNOWNS, n=1) if isinstance(u, str) else []
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            raise ValueError(f"Gaps.unknowns must be 'sample', 'offset', a Polynomial or None, not {u!r}{hint}")
        _one_of("Gaps.fill", self.fill, _FILLS)
        _one_of("Gaps.margin_fill", self.margin_fill, _MARGIN_FILLS)
        kind = "Polynomial" if isinstance(u, Polynomial) else u
        if self.fill not in _ALLOWED_FILLS[kind]:
            what = "Polynomial(...)" if kind == "Polynomial" else repr(u)
            raise ValueError(f"Gaps(unknowns={what}) needs fill {_listed(_ALLOWED_FILLS[kind])}, not {self.fill!r}")
        r = self.refill_iterations
        if isinstance(r, (bool, np.bool_)) or not isinstance(r, (int, np.integer)) or r < 0:
            raise ValueError(f"Gaps.refill_iterations must be an int >= 0, not {r!r}")
        t = self.refill_tol
        if t is not None:
            if isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, float, np.integer, np.floating)) or not 0 < t < 1:
                raise ValueError(f"Gaps.refill_tol must be None or a fraction in (0, 1), not {t!r}")
            if not r:
                raise ValueError("Gaps.refill_tol needs refill_iterations > 0")
        a = self.refill_acceleration
        if isinstance(a, (bool, np.bool_)) or not isinstance(a, (int, np.integer)) or a < 0:
            raise ValueError(f"Gaps.refill_acceleration must be an int >= 0, not {a!r}")
        if not r and a != type(self).refill_acceleration:
            raise ValueError("Gaps.refill_acceleration needs refill_iterations > 0")
        if r and "conditional_mean" not in (self.fill, self.margin_fill):
            raise ValueError("Gaps.refill_iterations needs fill or margin_fill 'conditional_mean'")
        if r and self.fill == "conditional_draw":
            raise ValueError("Gaps.refill_iterations is not possible with fill='conditional_draw' (a new draw at "
                             "each solve does not converge)")
        if self.first_guess is not None and not r:
            raise ValueError("Gaps.first_guess needs refill_iterations > 0")
        _validate_fill_solve(self.fill_tol, self.fill_maxiter, "Gaps.fill_tol, fill_maxiter")
        _one_of("Gaps.fill_preconditioner", self.fill_preconditioner, ("sine", None))
        s = self.seed
        if isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) or s < 0:
            raise ValueError(f"Gaps.seed must be a non-negative integer, not {s!r}")
        default = {f.name: f.default for f in fields(self)}
        if not self._conditional and any(getattr(self, k) != default[k] for k in ("fill_tol", "fill_maxiter", "fill_preconditioner")):
            raise ValueError("Gaps.fill_tol, fill_maxiter and fill_preconditioner are for the conditional fills "
                             "(fill 'conditional_mean' or 'conditional_draw', margin_fill 'conditional_mean')")
        if not self._random and s != default["seed"]:
            raise ValueError("Gaps.seed is for the random fills, 'linear' and 'conditional_draw'")

    @property
    def _conditional(self):
        """Whether some samples have a conditional fill."""
        return self.fill.startswith("conditional") or self.margin_fill == "conditional_mean"

    @property
    def _random(self):
        return self.fill in ("linear", "conditional_draw")

    def _check(self, pad_s, subpixel_order):
        """Raise ValueError if these gaps do not go with the other GLSParameters."""
        if self.margin_fill != "zero" and not pad_s > 0:
            raise ValueError(f"Gaps.margin_fill={self.margin_fill!r} needs GLSParameters.pad_s > 0")
        if self.fill.startswith("conditional") and pad_s > 0 and self.margin_fill != "conditional_mean":
            raise ValueError(f"Gaps.fill={self.fill!r} with GLSParameters.pad_s > 0 needs margin_fill='conditional_mean' "
                             "(the margins are in the same conditional fill)")
        if self.refill_iterations and subpixel_order:
            raise ValueError("Gaps.refill_iterations is not implemented with GLSParameters.subpixel_order > 0")

    def _flag_unknowns(self, refilling):
        """The unknowns of the flagged samples in the first solve (refilling
        False) or in the refills, where their conditional mean has none."""
        return None if refilling and self.fill == "conditional_mean" else self.unknowns

    def _margin_offsets(self, refilling):
        """Whether the margins have their offsets (not in the refills of their conditional mean)."""
        return not (refilling and self.margin_fill == "conditional_mean")


def _flag_runs(f):
    """(start, stop) of the runs of True in a boolean array."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], f, [False]]).astype(np.int8)))
    return edges[0::2], edges[1::2]


def _chunk_labels(gaps, pix, flagged, masked, m, fs, refilling, virtual, margin_samples=False):
    """The GLS labels of a chunk of n samples with m margins on each side
    (n + 2m) and its polynomial runs ((r, 3) array of (start, stop, ncoeff)
    in the padded chunk, or None). `pix`: its int32 pixels (n,), modified;
    `flagged`: its flagged samples, or None; `masked`: its samples out of
    the calibration masks (one unknown each, unless flagged), or None;
    `virtual`: the labels of the offsets of the two margins, or None (no
    unknowns); `margin_samples`: instead, one unknown per sample of the margins."""
    runs = None
    low = 0  # the lowest negative label used
    if flagged is not None and flagged.any():
        unknowns = gaps._flag_unknowns(refilling)
        starts, stops = _flag_runs(flagged)
        if unknowns is None:
            pix[flagged] = NO_UNKNOWNS
        elif isinstance(unknowns, Polynomial):
            pix[flagged] = low = -1  # the runs say which unknowns they have
            runs = np.column_stack([starts + m, stops + m, unknowns._counts(stops - starts, fs)]).astype(np.int64)
        elif unknowns == "sample":
            low = -int(flagged.sum())
            pix[flagged] = np.arange(-1, low - 1, -1, dtype=np.int32)
        else:  # "offset": a label per run
            low = -starts.size
            pix[flagged] = np.repeat(np.arange(-1, low - 1, -1, dtype=np.int32), stops - starts)
    if masked is not None:
        own = masked if flagged is None else masked & ~flagged
        if own.any():
            n = int(own.sum())
            pix[own] = np.arange(low - 1, low - 1 - n, -1, dtype=np.int32)
            low -= n
    if m == 0:
        return pix, runs
    if margin_samples:
        own = np.arange(low - 1, low - 1 - 2 * m, -1, dtype=np.int32)
        return np.concatenate([own[:m], pix, own[m:]]), runs
    left, right = (NO_UNKNOWNS, NO_UNKNOWNS) if virtual is None else virtual
    return np.concatenate([np.full(m, left, np.int32), pix, np.full(m, right, np.int32)]), runs


@numba.njit(nogil=True, cache=True)
def _linear_runs(tod, invalid, starts, stops, white, nfit, out):
    """Two-pass centered line fits, without Python allocations per run: the
    values of the runs [starts, stops), one after the other in `out`."""
    pos = 0
    for start, stop in zip(starts, stops):
        # The windows can contain other gaps: read only the valid TOD.
        windows = ((max(0, start - nfit), start), (stop, min(tod.size, stop + nfit)))
        n, sx, sy = 0, 0.0, 0.0
        for lo, hi in windows:
            for i in range(lo, hi):
                if not invalid[i]:
                    n += 1
                    sx += i - start
                    sy += tod[i]
        mx, my = (sx / n, sy / n) if n else (0.0, 0.0)
        xx, xy = 0.0, 0.0
        for lo, hi in windows:
            for i in range(lo, hi):
                if not invalid[i]:
                    x = i - start - mx
                    xx += x * x
                    xy += x * (tod[i] - my)
        slope = xy / xx if xx > 0 else 0.0
        rss = 0.0
        for lo, hi in windows:
            for i in range(lo, hi):
                if not invalid[i]:
                    residual = tod[i] - my - slope * (i - start - mx)
                    rss += residual * residual
        sigma = np.sqrt(rss / (n - 2)) if n > 2 else 0.0
        for i in range(start, stop):
            out[pos] = my + slope * (i - start - mx) + sigma * white[pos]
            pos += 1


def _linear_fill(tod, flagged, invalid, rng, nfit=20):
    """The "linear" fill of the runs of `flagged` (SANEPIC's, Patanchon et
    al. 2008, Sect. 2.2): a line fitted to the valid samples (not `invalid`)
    in the nfit-sample windows on each side of each run, plus white noise
    with the rms of the fit residual; approximate, not a constrained noise
    realization. At an edge the available side; with one valid neighbor a
    constant, with none zero. Returns the values of the flagged samples."""
    starts, stops = _flag_runs(flagged)
    white = rng.standard_normal(int(np.sum(stops - starts)))
    out = np.empty(white.size)
    _linear_runs(np.asarray(tod, dtype=float), invalid, starts, stops, white, nfit, out)
    return out


def _extrapolate(tod, invalid, m, nfit_max=20000):
    """The two margins of m samples of margin_fill "extrapolate": linear fits
    over the first and last samples of the chunk (its `invalid` samples
    replaced by the mean of the valid ones), extrapolated into the margins
    and tapered with a cosine to the chunk mean, so that the two ends join
    continuously on the FFT circle."""
    if invalid is not None:
        tod = np.where(invalid, tod[~invalid].mean() if not invalid.all() else 0.0, tod)
    nfit = min(nfit_max, tod.size)
    x = np.arange(nfit) - (nfit - 1) / 2

    def fit(seg):
        a = seg.mean()
        return a, np.dot(seg - a, x) / np.dot(x, x)

    a_l, b_l = fit(tod[:nfit])
    a_r, b_r = fit(tod[-nfit:])
    left = a_l + b_l * (np.arange(-m, 0) - (nfit - 1) / 2)
    right = a_r + b_r * (np.arange(nfit, nfit + m) - (nfit - 1) / 2)
    mean = tod.mean()
    taper = (1 - np.cos(np.pi * np.arange(m) / m)) / 2  # 0 far from the data, -> 1 next to it
    return (left - mean) * taper + mean, (right - mean) * taper[::-1] + mean


@dataclass(eq=False)
class _Fill:
    """The conditional fill of a chunk of n samples with m margins on each
    side, run with those of the other chunks (_run_fills): the noise of its
    `missing` samples (of the padded chunk) conditional on the others, the
    chunk TOD minus `prior` (P m' of the refills, or None), on the FFT
    circle of `nfft` samples with the N^-1 `weights`. `write`: the samples
    of the padded chunk whose filled values go into `entry`, the TOD of
    chunk `k` for the GLS; `rng`: the draw of "conditional_draw", or None."""

    k: int
    tod: np.ndarray
    prior: np.ndarray | None
    missing: np.ndarray
    write: np.ndarray
    m: int
    nfft: int
    weights: np.ndarray
    entry: object
    rng: np.random.Generator | None

    def circle(self):
        """The residual and the missing samples on the FFT circle, rotated by
        m so that the chunk comes first: with nfft = n + 2m the two margins
        are one gap, which the preconditioner sees whole (~30% fewer CG
        iterations than two). The samples past the margins are zeros, as in
        the PCG."""
        n, m, nfft = self.tod.size, self.m, self.nfft
        residual, missing = np.zeros(nfft), np.zeros(nfft, bool)
        missing[:n] = self.missing[m : m + n]
        chunk = self.tod if self.prior is None else self.tod - self.prior
        np.copyto(residual[:n], chunk, where=~missing[:n])  # missing values (maybe NaN) are not read
        if m:
            missing[n : n + m] = missing[nfft - m :] = True
        return residual, missing

    def finish(self, filled):
        """`entry` with the filled values (on the circle) written."""
        pos = np.flatnonzero(self.write)
        if pos.size == 0:
            return self.entry
        values = filled[(pos - self.m) % self.nfft]
        if isinstance(self.entry, _GapFilledTOD):  # m = 0: the values of its flagged samples
            self.entry.values[np.searchsorted(np.flatnonzero(self.entry.flags), pos)] = values
        else:
            self.entry[pos] = values
        return self.entry


def _chunk_fill(gaps, k, tod, flagged, masked, m, rng=None, prior=None, nfft=None, weights=None, joint=False):
    """The TOD of chunk k for the GLS and its conditional fill (a _Fill, or
    None). The entry has n + 2m samples, or with m = 0 is `tod` itself or a
    _GapFilledTOD of it (no copy of the TOD). Samples out of the
    calibration masks (`masked`, one unknown each) hold 0; the flagged ones
    0, a line plus white noise ("linear", from `rng`) or their conditional
    mean or draw (in the fill); the margins 0, the extrapolation of the
    chunk or their conditional mean (in the fill). `prior`: P m' of the
    refills; `nfft`, `weights`: the FFT grid and N^-1 of the chunk in the
    GLS; `joint`: a chunk of a DetectorGroup, filled jointly with the others
    at the same times (it has a _Fill whenever a fill is conditional)."""
    n = tod.size
    flagged = flagged if flagged is not None and flagged.any() else None
    masked = masked if masked is not None and masked.any() else None
    gap = flagged if masked is None else masked if flagged is None else flagged | masked
    values = None  # of the missing samples of the chunk
    if gap is not None:
        values = np.zeros(int(gap.sum()))
        if flagged is not None and gaps.fill == "linear":
            values[flagged[gap]] = _linear_fill(tod, flagged, gap, rng)
    if m == 0:
        entry = tod if gap is None else _GapFilledTOD(tod, gap, values)
    else:
        entry = np.empty(n + 2 * m)
        entry[m : m + n] = tod
        if gap is not None:
            entry[m : m + n][gap] = values
        if gaps.margin_fill == "extrapolate":
            entry[:m], entry[m + n :] = _extrapolate(tod, gap, m)
        else:
            entry[:m] = entry[m + n :] = 0.0
    conditional_flags = flagged is not None and gaps.fill.startswith("conditional")
    conditional_margins = m > 0 and gaps.margin_fill == "conditional_mean"
    if not (conditional_flags or conditional_margins or (joint and gaps._conditional)):
        return entry, None
    missing, write = np.zeros(n + 2 * m, bool), np.zeros(n + 2 * m, bool)
    if gap is not None:
        missing[m : m + n] = gap
    if conditional_flags:
        write[m : m + n] = flagged
    if m:
        missing[:m] = missing[m + n :] = True
        write[:m] = write[m + n :] = conditional_margins
    draw = rng if gaps.fill == "conditional_draw" else None
    return entry, _Fill(k, tod, prior, missing, write, m, nfft, weights, entry, draw)


def _run_fills(tasks, gaps, nthreads):
    """Run the conditional fills `tasks`, lists of _Fill (one chunk, or the
    chunks of a DetectorGroup at the same times) with the common modes of
    the group ((coupling, mode_psd), or None): one CG per task, the tasks
    over `nthreads` threads (one task: the threads inside its CG). Returns
    [(k, entry)] and the largest number of CG iterations."""
    def run(task, threads):
        fills, modes = task
        circles = [f.circle() for f in fills]
        missing = np.stack([c[1] for c in circles])
        if not missing.any():
            return [(f.k, f.entry) for f in fills], 0
        coupling, mode_psd = (None, None) if modes is None else modes
        filled, info = conditional_gap_fill(
            np.stack([c[0] for c in circles]), missing, np.stack([f.weights for f in fills]),
            draw=fills[0].rng is not None, rng=fills[0].rng, tol=gaps.fill_tol, maxiter=gaps.fill_maxiter,
            fft_length=fills[0].nfft, coupling=coupling, mode_psd=mode_psd, nthreads=threads,
            preconditioner=gaps.fill_preconditioner,
        )
        return [(f.k, f.finish(row)) for f, row in zip(fills, filled)], info["iterations"]

    if len(tasks) == 1:
        done = [run(tasks[0], nthreads)]
    else:  # ducc0 and numpy release the GIL
        with ThreadPoolExecutor(max_workers=max(1, nthreads)) as pool:
            done = list(pool.map(lambda task: run(task, 1), tasks))
    return [x for out, _ in done for x in out], max((it for _, it in done), default=0)


def _smooth_below(n):
    """The largest integer <= n whose prime factors are all <= 11 (fast FFTs)."""
    while True:
        k = n
        for f in (2, 3, 5, 7, 11):
            while k % f == 0:
                k //= f
        if k == 1:
            return n
        n -= 1


def _gap_preconditioner(missing, weights, m, nthreads):
    """SPD own-noise approximation, with independent blocks for long runs.

    Short runs use the own-noise diagonal. Long runs invert S diag(w(f_j)) S,
    f_j=j/(2*(length+1)), where S is the orthonormal DST-I. This captures
    long-gap low frequencies without dense matrices or a DC inverse. Blocks
    omit correlations between gaps and detectors; the PCG operator retains
    all of them. A long, fully missing FFT row uses its exact own-noise inverse.
    The sine-symbol construction follows the tau-preconditioning approach,
    https://arxiv.org/abs/1404.5332 (no spectral-equivalence claim here for
    arbitrary supplied spectra or detector common modes).
    The DST-I of a run of length L is an FFT of length L + 1: the block is
    cut to the largest L' <= L with L' + 1 a product of primes <= 11 (the
    last L - L' samples of the run keep the diagonal), e.g. 28 799 instead of
    28 800 samples, 3 times faster (28 801 = 83 x 347); only the speed of the CG.
    """
    diagonal = (2 * weights.sum(axis=1) - weights[:, 0]
                - (weights[:, -1] if m % 2 == 0 else 0.0)) / m
    inverse = np.repeat(1.0 / diagonal, missing.sum(axis=1))
    blocks, cache = [], {}
    first = 0
    for row, mask in enumerate(missing):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
        lengths = edges[1::2] - edges[::2]
        positions = first + np.cumsum(lengths) - lengths
        long = lengths > 32
        for length, position in zip(lengths[long], positions[long]):
            length, position = int(length), int(position)
            full = length == m
            if not full:
                length = _smooth_below(length + 1) - 1
            key = row, length
            if key not in cache:
                spectrum = (weights[row] if full else np.interp(
                    np.arange(1, length + 1) * (m / (2.0 * (length + 1))),
                    np.arange(weights.shape[1]), weights[row]))
                cache[key] = 1.0 / spectrum
            blocks.append((slice(position, position + length), cache[key], full))
        first += int(lengths.sum())

    def apply(r, z):
        np.multiply(r, inverse, out=z)
        for sl, spectrum, full in blocks:
            if full:
                f = ducc0.fft.r2c(r[sl], nthreads=nthreads)
                f *= spectrum
                ducc0.fft.c2r(f, lastsize=m, forward=False, inorm=2, out=z[sl], nthreads=nthreads)
            else:
                ducc0.fft.dst(r[sl], type=1, inorm=1, out=z[sl], nthreads=nthreads)
                z[sl] *= spectrum
                ducc0.fft.dst(z[sl], type=1, inorm=1, out=z[sl], nthreads=nthreads)

    return apply


def conditional_gap_fill(residual, flags, weights, *, draw=True, rng=None, tol=1e-12,
                         maxiter=1000, fft_length=None, coupling=None, mode_psd=None, nthreads=None,
                         preconditioner="sine"):
    """Fill missing noise conditional on valid residuals and a fixed noise model.

    Parameters
    ----------
    residual : (ns,) or (ndet, ns) array
        Noise residual after subtracting the sky and other known signals.
        Valid samples must be finite; flagged values are never used.
    flags : boolean array like residual
        True for missing samples, including any unobserved padding.
    weights : (ns//2+1,) or (ndet, ns//2+1) array
        Inverse noise eigenvalues, as in GLS (not one-sided PSD units).
        With fft_length=m, on its rfft grid: Q is the ns x ns principal
        block of the m x m circulant precision. Positive except possibly DC.
    draw : bool
        True: constrained realization; False: conditional mean, without RNG use.
    rng : numpy Generator, seed, or None
        Source of random numbers; a Generator is advanced only with draw=True.
    tol, maxiter : float, int
        CG requires squared relative residual <= tol; nonconvergence raises
        RuntimeError, never returning a silently inaccurate realization.
    fft_length : int or None
        FFT length >= ns; None: ns, including odd lengths.
    coupling, mode_psd : arrays or None
        Optional common-mode noise of the simultaneous rows: N = diag(1/w)
        + U diag(lambda) U^T per frequency. U: (ndet, r), lambda: (r, m//2+1).
        All rows and their flags are conditioned jointly.
    nthreads : int or None
        FFT and vector-operation threads, resolved as for GLS.
    preconditioner : "sine" or None
        Default: independent own-noise DST-I blocks for gaps longer than 32
        samples, diagonal scaling for shorter gaps. None: unpreconditioned CG.
        No change to the conditional distribution or convergence threshold.

    Returns
    -------
    filled : numpy.ndarray
        Filled residual, preserving input shape and valid values. Inputs are
        never mutated.
    info : dict
        iterations, converged and residual (squared relative).

    Notes
    -----
    The conditional precision Q_ff must be positive definite. Zero DC is
    allowed when every detector with that null mode has an anchored sample
    (an FFT extension also anchors it in the principal-block model).

    Solves Q_ff x = -Q_fu residual_u + g_f, with Cov(g)=Q for draw=True.
    No dense time-domain covariance is formed. For common modes, put
    B=U sqrt(lambda), K=(I+B^T W B)^-1. For independent white streams z,y,
    g=W^1/2 z - W B K (B^T W^1/2 z + y), whose covariance is
    W-W B K B^T W. Drawing on the *full FFT grid*, then restricting to ns,
    is essential when fft_length > ns.
    """
    _validate_fill_solve(tol, maxiter)
    _one_of("conditional_gap_fill: preconditioner", preconditioner, ("sine", None))
    residual = np.asarray(residual, dtype=float)
    flags = np.asarray(flags)
    if residual.ndim not in (1, 2) or residual.shape[-1] < 1:
        raise ValueError("residual must be a nonempty 1D or 2D timeline")
    if flags.dtype != bool or flags.shape != residual.shape:
        raise ValueError("flags must be boolean with the same shape as residual")
    if not np.all(np.isfinite(residual[~flags])):
        raise ValueError("valid residual samples must be finite")
    one = residual.ndim == 1
    data, missing = np.atleast_2d(residual), np.atleast_2d(flags)
    ndet, ns = data.shape
    m = ns if fft_length is None else fft_length
    if isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)) or m < ns:
        raise ValueError("fft_length must be an integer >= the timeline length")
    nthreads = resolve_nthreads(nthreads)
    if nthreads < 1:
        raise ValueError("nthreads must be positive")
    w = np.asarray(weights, dtype=float)
    if w.shape not in ((m // 2 + 1,), (ndet, m // 2 + 1)):
        raise ValueError("weights must have one rfft row per detector, or one shared row")
    w = np.broadcast_to(w, (ndet, m // 2 + 1))
    if not np.isfinite(w).all() or np.any(w[:, 0] < 0) or np.any(w[:, 1:] <= 0) or not np.any(w > 0):
        raise ValueError("weights must be finite and positive, except for an optional zero DC weight")
    if m == ns and np.any((w[:, 0] == 0) & missing.all(axis=1)):
        raise ValueError("conditional precision is singular: fully flagged detector with zero DC weight")
    U = root_lam = K = None
    if coupling is not None or mode_psd is not None:
        U, lam = np.asarray(coupling, dtype=float), np.asarray(mode_psd, dtype=float)
        if U.ndim != 2 or U.shape[0] != ndet or U.shape[1] < 1 or not np.isfinite(U).all():
            raise ValueError("coupling must be finite with shape (ndet, n_modes)")
        if lam.shape != (U.shape[1], m // 2 + 1) or not np.isfinite(lam).all() or np.any(lam < 0):
            raise ValueError("mode_psd must be finite and non-negative with shape (n_modes, nfreq)")
        root_lam = np.sqrt(lam)
        S = np.einsum("di,df,dj->fij", U, w, U)
        matrix = np.eye(U.shape[1]) + S * root_lam.T[:, :, None] * root_lam.T[:, None, :]
        K = np.linalg.inv(matrix)
    out = data.copy()
    idx = np.flatnonzero(missing)
    if idx.size == 0:
        return (out[0] if one else out), dict(iterations=0, converged=True, residual=0.0)
    # Reused work arrays. Scatter/gather indices retain detector-major order,
    # including when the FFT grid is longer than the observed timeline.
    rows, times = np.unravel_index(idx, missing.shape)
    fft_idx = rows * m + times
    timeline = np.zeros((ndet, m))
    spectrum = np.empty((ndet, m // 2 + 1), complex)
    filtered = np.empty_like(timeline)

    def filter_timeline(random=False):
        ducc0.fft.r2c(timeline, axes=(-1,), out=spectrum, nthreads=nthreads)
        spectrum[:] *= np.sqrt(w) if random else w
        if U is not None:
            modes = root_lam * (U.T @ spectrum)
            if random:
                white_modes = generator.standard_normal((U.shape[1], m))
                modes += ducc0.fft.r2c(white_modes, axes=(-1,), nthreads=nthreads)
            modes = np.einsum("fij,jf->if", K, modes)
            spectrum[:] -= w * (U @ (root_lam * modes))
        ducc0.fft.c2r(spectrum, axes=(-1,), lastsize=m, forward=False, inorm=2, out=filtered, nthreads=nthreads)

    np.copyto(timeline[:, :ns], data, where=~missing)
    filter_timeline()
    b = -filtered.ravel()[fft_idx]
    if draw:
        generator = np.random.default_rng(rng)
        timeline[:] = generator.standard_normal(timeline.shape)
        filter_timeline(random=True)
        b += filtered.ravel()[fft_idx]

    def apply(v, result):
        timeline[:] = 0.0
        timeline.ravel()[fft_idx] = v
        filter_timeline()
        np.take(filtered.ravel(), fft_idx, out=result)

    precondition = None if preconditioner is None else _gap_preconditioner(missing, w, m, nthreads)
    x, r, z, q = np.zeros_like(b), b.copy(), np.empty_like(b), np.empty_like(b)
    if precondition is None:
        z[:] = r
    else:
        precondition(r, z)
    p = z.copy()
    if nthreads == 1:  # plain numpy: the numba kernels may not be called from several threads at once
        axpy = lambda y, a, v: y.__iadd__(a * v)  # noqa: E731
        xpby = lambda y, v, a: y.__imul__(a).__iadd__(v)  # noqa: E731
    else:
        axpy, xpby = _axpy, _xpby
    rz = float(np.dot(r, z))
    bb = float(np.dot(b, b))
    error, iteration = 0.0 if bb == 0 else 1.0, 0
    with numba_threads(nthreads) if nthreads > 1 else contextlib.nullcontext():
        while error > tol and iteration < maxiter:
            apply(p, q)
            curvature = float(np.dot(p, q))
            if not np.isfinite(curvature) or curvature <= 0:
                raise RuntimeError("conditional gap CG encountered non-positive curvature")
            if not np.isfinite(rz) or rz <= 0:
                raise RuntimeError("conditional gap PCG encountered non-positive preconditioned residual")
            alpha = rz / curvature
            axpy(x, alpha, p)
            axpy(r, -alpha, q)
            iteration += 1
            new_rr = float(np.dot(r, r))
            # Recheck the true residual periodically and before accepting a draw.
            # Replace the recursive residual but keep the search direction:
            # restarting would discard the Krylov space (5-10x more iterations
            # with steep 1/f noise and long gaps).
            if iteration % 10 == 0 or new_rr / bb <= tol:
                apply(x, q)
                r[:] = b - q
                new_rr = float(np.dot(r, r))
                if new_rr / bb <= tol:
                    error = new_rr / bb
                    break
            if precondition is None:
                z[:] = r
            else:
                precondition(r, z)
            new_rz = float(np.dot(r, z))
            xpby(p, z, new_rz / rz)
            rz = new_rz
            error = new_rr / bb
    if not np.isfinite(error) or error > tol:
        raise RuntimeError(f"conditional gap CG did not converge in {maxiter} iterations (squared relative residual {error:.3g})")
    out.ravel()[idx] = x
    return (out[0] if one else out), dict(iterations=iteration, converged=True, residual=error)
