"""High-level map-making: from detector timelines and pointings to maps.

Any pipeline (litebird_sim, files on disk, ...) only needs to provide
:class:`DetectorData` objects, as a list or as a generator (then only one
detector's pointings are in memory at a time), each with a :class:`Pointing`:
either angles, which pysanepic rotates to the output coordinates and
pixelizes at the output resolution, or HEALPix pixels already computed at that
resolution and in those coordinates. pysanepic computes polarization angles,
chunks and noise weights itself, with one set of conventions documented here.
"""

import dataclasses
import functools
import time
import warnings
from types import SimpleNamespace
from dataclasses import dataclass, field, replace
from enum import Enum

import ducc0
import healpy as hp
import numba
import numpy as np

from .gls import GLS, fast_fft_length, numba_threads, one_over_f_weights, psd_weights, resolve_nthreads, two_angle
from .gls import _Timings, _timing_table, _Q2, _UNSEEN, _TRIG_COS, _TRIG_SIN, _add_pol, _axpy, _calibrated, _fill_columns, _project_iqu
from .node import abort_on_error, node_of
from .gaps import Gaps, _chunk_fill, _chunk_labels, _flag_runs, _one_of, _run_fills


class Coordinates(str, Enum):
    """Coordinate system of the pointings and of the maps, with the healpy
    letters as values. It is a str: "E", "G" and "C" can be passed instead,
    and compare equal to the members."""

    Ecliptic = "E"
    Galactic = "G"
    Equatorial = "C"

    def __str__(self):
        return self.value


def _coordinates(x, what):
    """`x` ("E", "G", "C" or a Coordinates) as a Coordinates; ValueError otherwise."""
    try:
        return Coordinates(x)
    except ValueError:
        raise ValueError(f"{what} must be one of {[c.value for c in Coordinates]} (or a pysanepic.Coordinates), "
                         f"not {x!r}") from None


# astropy frames, as litebird_sim (ecliptic: BarycentricMeanEcliptic, equatorial: ICRS)
_ASTROPY_FRAMES = {Coordinates.Ecliptic: "barycentricmeanecliptic", Coordinates.Galactic: "galactic",
                   Coordinates.Equatorial: "icrs"}


@functools.lru_cache
def _rotation_matrix(coord_in, coord_out):
    """3x3 matrix from `coord_in` to `coord_out` ("E", "G" or "C"), with astropy
    as litebird_sim's ECL_TO_GAL_ROT_MATRIX: its columns are the axes of
    `coord_in` expressed in `coord_out`."""
    from astropy.coordinates import CartesianRepresentation, SkyCoord

    axes = SkyCoord(CartesianRepresentation(np.eye(3)), frame=_ASTROPY_FRAMES[coord_in])
    return np.ascontiguousarray(axes.transform_to(_ASTROPY_FRAMES[coord_out]).cartesian.xyz.value)


@dataclass(frozen=True, kw_only=True)
class Pointing:
    """Pointing of one detector over one stretch of time, in one of two forms.

    - Angles: `theta`, `phi` (colatitude and longitude [rad]) in `coordinates`.
      :func:`make_maps` rotates them to the coordinates of the output maps (with
      `psi`) and computes the pixels at the output resolution.
    - Pixels: `pix`, HEALPix pixel indices at resolution `nside` in `ordering`
      ("RING" or "NESTED"), computed in `coordinates`. They are used as they
      are, so `nside` and `coordinates` must be those of the output maps; pass
      them as int32 to avoid a copy.

    `psi` is the orientation angle of the detector frame [rad] in
    `coordinates`; `coordinates` is a :class:`Coordinates` or its value, "E"
    (ecliptic), "G" (galactic) or "C" (equatorial), stored as a
    :class:`Coordinates`, with the astropy frames of litebird_sim
    (BarycentricMeanEcliptic, Galactic, ICRS). The arrays are checked when the object is created.
    """

    psi: np.ndarray
    coordinates: Coordinates
    theta: np.ndarray | None = None
    phi: np.ndarray | None = None
    pix: np.ndarray | None = None
    nside: int | None = None
    ordering: str = "RING"

    def __post_init__(self):
        object.__setattr__(self, "coordinates", _coordinates(self.coordinates, "Pointing.coordinates"))
        n = np.shape(self.psi)
        if len(n) != 1:
            raise ValueError("Pointing.psi must be a 1D array")
        if self.pix is None:
            if self.theta is None or self.phi is None:
                raise ValueError("Pointing needs either theta and phi, or pix and nside")
            if self.nside is not None:
                raise ValueError("Pointing.nside is only for pix: angles are pixelized at the output nside")
            if np.shape(self.theta) != n or np.shape(self.phi) != n:
                raise ValueError("Pointing.theta, phi and psi must have the same length")
            return
        if self.theta is not None or self.phi is not None:
            raise ValueError("Pointing takes either theta and phi, or pix, not both")
        if np.shape(self.pix) != n:
            raise ValueError("Pointing.pix and psi must have the same length")
        if not np.issubdtype(np.asarray(self.pix).dtype, np.integer):
            raise ValueError("Pointing.pix must be an integer array")
        if self.ordering not in ("RING", "NESTED"):
            raise ValueError(f"Unknown ordering {self.ordering!r}: use 'RING' or 'NESTED'")
        if self.nside is None or self.nside < 1 or (self.ordering == "NESTED" and self.nside & (self.nside - 1)):
            raise ValueError(f"Pointing.pix needs a valid nside, not {self.nside!r}")
        pix = np.asarray(self.pix)
        if pix.size and (pix.min() < 0 or pix.max() >= 12 * self.nside**2):
            raise ValueError(f"Pointing.pix outside [0, 12 nside^2) for nside={self.nside}")

    def __len__(self):
        return len(self.psi)

    def angles(self, coordinates, nthreads=1):
        """(theta, phi, psi) in `coordinates`, phi in [0, 2 pi); needs angles, not pixels."""
        if self.pix is not None:
            raise ValueError("this needs a Pointing with angles (theta, phi), not pixels")
        coordinates = _coordinates(coordinates, "coordinates")
        theta, phi, psi = self.theta, self.phi, self.psi
        if self.coordinates != coordinates:
            R = _rotation_matrix(self.coordinates, coordinates)
            out = np.empty((3, len(psi)))
            with numba_threads(nthreads):
                _rotate(np.ascontiguousarray(theta), np.ascontiguousarray(phi), np.ascontiguousarray(psi), R, out)
            theta, phi, psi = out
        return theta, np.mod(phi, 2 * np.pi), psi

    def pixels_and_psi(self, nside, coordinates, nthreads=1):
        """RING pixels at `nside` and psi in `coordinates` (the output maps)."""
        return self._pixels_psi_loc(nside, coordinates, nthreads)[:2]

    def _pixels_psi_loc(self, nside, coordinates, nthreads=1):
        """pixels_and_psi and the (theta, phi) of the samples, (n, 2), in
        `coordinates` (None for pixels): the angles are rotated only once."""
        coordinates = _coordinates(coordinates, "coordinates")
        if self.pix is not None:
            if self.nside != nside or self.coordinates != coordinates:
                raise ValueError(
                    f"Pointing.pix is at nside={self.nside} in coordinates {self.coordinates!r}: "
                    f"the maps need nside={nside} in coordinates {coordinates!r}"
                )
            pix = np.asarray(self.pix)
            if self.ordering == "NESTED":
                pix = ducc0.healpix.Healpix_Base(nside, "NEST").nest2ring(pix, nthreads=nthreads)
            return pix, np.asarray(self.psi), None
        theta, phi, psi = self.angles(coordinates, nthreads)
        loc = np.stack([theta, phi], axis=1)
        return ducc0.healpix.Healpix_Base(nside, "RING").ang2pix(loc, nthreads=nthreads), psi, loc


@dataclass(frozen=True, kw_only=True)
class OneOverFNoise:
    """1/f noise model of a detector, with sigma = net_ukrts * sqrt(fs) * 1e-6
    the white-noise rms per sample [K] at sampling rate fs:

    - `model="toast"` (default): P(f) = sigma^2 (f^alpha + fknee^alpha) /
      (f^alpha + fmin^alpha);
    - `model="keshner"`: P(f) = sigma^2 ((f^2 + fknee^2) / (f^2 +
      fmin^2))^(alpha/2), litebird_sim's noise with engine="ducc".

    fknee_hz = 0 or alpha = 0 is white noise. With fmin_hz = 0 the mean of each chunk is not
    used. One object can be shared by all the stretches of time of a detector.
    """

    net_ukrts: float
    fknee_hz: float = 0.0
    alpha: float = 1.0
    fmin_hz: float = 0.0
    model: str = "toast"

    def __post_init__(self):
        if self.model not in ("toast", "keshner"):
            raise ValueError(f"OneOverFNoise.model must be 'toast' or 'keshner', not {self.model!r}")
        if not (self.net_ukrts > 0 and self.fknee_hz >= 0 and self.fmin_hz >= 0 and self.alpha >= 0):
            raise ValueError("OneOverFNoise: net_ukrts must be > 0, fknee_hz, fmin_hz and alpha >= 0")

    def weights(self, ns, fs):
        """Inverse PSD on the rfft grid of a chunk of ns samples at fs [Hz]."""
        sigma = self.net_ukrts * np.sqrt(fs) * 1e-6
        return one_over_f_weights(ns, fs, sigma, self.fknee_hz, self.alpha, self.fmin_hz, self.model)


@dataclass(frozen=True, kw_only=True)
class HighPassNoise:
    """The noise model `noise` with its weights (the inverse PSD) set to zero
    at low frequency, for the Q/U maps of GLSParameters(stokes="QU"): 0 below
    `cutoff_hz`, those of `noise` above 2 `cutoff_hz`, times 3 x^2 - 2 x^3 in
    between (x = f / cutoff_hz - 1). All the signals below `cutoff_hz` are
    then removed from the maps, whatever they are: 1/f noise, dipole, the
    intensity of the sky, also its structure below the pixel size. The
    polarization is not biased: what the filter removes of it is in the
    model, and costs only noise.

    With a rotating HWP the polarization is around 4 f_hwp and the intensity
    below ~v / (2 pi sigma) (v the scan speed, sigma that of the beam), times
    a few: `cutoff_hz` between the two, e.g. 2/3 f_hwp (0.5 Hz for a HWP at 46
    rpm). The closer to 4 f_hwp, the larger the white noise of the maps.
    Without a HWP the intensity and the polarization have the same
    frequencies: do not use it.
    """

    noise: "OneOverFNoise | TabulatedNoise"
    cutoff_hz: float

    def __post_init__(self):
        if not (np.isfinite(self.cutoff_hz) and self.cutoff_hz > 0):
            raise ValueError(f"HighPassNoise.cutoff_hz must be finite and > 0, not {self.cutoff_hz!r}")

    def weights(self, ns, fs):
        """Inverse PSD of `noise` on the rfft grid of a chunk of ns samples at fs [Hz], high-passed."""
        if 2 * self.cutoff_hz >= fs / 2:
            raise ValueError(f"HighPassNoise: 2 cutoff_hz = {2 * self.cutoff_hz} Hz must be below the Nyquist frequency, {fs / 2} Hz")
        x = np.clip(np.fft.rfftfreq(ns, 1 / fs) / self.cutoff_hz - 1, 0, 1)
        return self.noise.weights(ns, fs) * (x * x * (3 - 2 * x))


@dataclass(frozen=True, kw_only=True, eq=False)
class TabulatedNoise:
    """Noise of a detector given by a tabulated one-sided PSD `psd` [K^2/Hz] at
    `freqs_hz` (increasing, > 0), interpolated linearly in log f - log P and
    held constant outside the table: e.g. a measured or estimated spectrum.
    White noise of rms sigma per sample at sampling rate fs is 2 sigma^2 / fs.
    """

    freqs_hz: np.ndarray
    psd: np.ndarray

    def __post_init__(self):
        f, p = np.asarray(self.freqs_hz, dtype=float), np.asarray(self.psd, dtype=float)
        if f.ndim != 1 or f.shape != p.shape or f.size < 2:
            raise ValueError("TabulatedNoise: freqs_hz and psd must be 1D arrays of the same length >= 2")
        if not (np.all(np.isfinite(f)) and np.all(np.isfinite(p)) and f[0] > 0 and np.all(np.diff(f) > 0) and np.all(p > 0)):
            raise ValueError("TabulatedNoise: frequencies must be > 0 and increasing, the PSD finite and > 0")
        object.__setattr__(self, "freqs_hz", f)
        object.__setattr__(self, "psd", p)

    def weights(self, ns, fs):
        """Inverse PSD on the rfft grid of a chunk of ns samples at fs [Hz]."""
        return psd_weights(ns, fs, self.freqs_hz, self.psd)


@dataclass(frozen=True, kw_only=True)
class DetectorData:
    """One detector over one contiguous stretch of time.

    Polarization conventions (same as litebird_sim): the polarization angle seen by
    the sky is psi + pol_angle_rad without HWP, and
    psi + 2 hwp_angle - pol_angle_rad with an ideal HWP, with psi from `pointing`.
    The TOD model is d = I + pol_efficiency (Q cos 2a + U sin 2a) + noise, with
    `a` that angle; with calibration, d = g (I + pol_efficiency (Q cos 2a +
    U sin 2a) + dipole) + noise (see :class:`CalibrationParameters`).

    noise: the noise model, a :class:`OneOverFNoise`, a
    :class:`TabulatedNoise` or a :class:`HighPassNoise` (any object with a
    `weights(ns, fs)` method giving the inverse PSD on the rfft grid of a
    chunk), with the TOD in K.

    name: the detector, optional: estimate_noise averages the spectrum over
    all the DetectorData with the same name (e.g. the days of a detector).

    flags: boolean array like `tod`, True for samples to exclude (glitches,
    gaps, ...), or None. Flagged samples do not enter the maps and their TOD is
    not read (it may be NaN). By default each one is fitted by an unknown of
    its own; GLSParameters.gaps selects other treatments.

    dipole: the dipole signal in the TOD (K, like `tod`), or None; needed with
    calibration (see :class:`CalibrationParameters`), and then subtracted from
    the calibrated TOD. Ignored without calibration: subtract it from `tod`
    beforehand if it should not be in the maps.

    templates: the TOD of the templates of :func:`make_maps` given per
    detector, {template name: array like `tod`} (e.g. a thermometer reading),
    or None. A DetectorData without a template has no amplitude for it.
    """

    tod: np.ndarray
    pointing: Pointing
    sampling_rate_hz: float
    noise: OneOverFNoise | TabulatedNoise
    pol_angle_rad: float = 0.0
    pol_efficiency: float = 1.0
    hwp_angle: np.ndarray | None = None
    flags: np.ndarray | None = None
    name: str | None = None
    dipole: np.ndarray | None = None
    templates: dict | None = None

    def __post_init__(self):
        if self.dipole is not None and len(self.dipole) != len(self.tod):
            raise ValueError("DetectorData.dipole and tod must have the same length")
        if any(np.shape(t) != (len(self.tod),) for t in (self.templates or {}).values()):
            raise ValueError("DetectorData.templates must have one value per sample, like tod")
        if self.flags is not None:
            if not (isinstance(self.flags, np.ndarray) and self.flags.dtype == bool and self.flags.shape == (len(self.tod),)):
                raise ValueError("DetectorData.flags must be a boolean array with one value per sample (True = flagged)")
        if not callable(getattr(self.noise, "weights", None)):
            raise TypeError("DetectorData.noise must be a OneOverFNoise or a TabulatedNoise")
        if not isinstance(self.pointing, Pointing):
            raise TypeError("DetectorData.pointing must be a pysanepic.Pointing")
        if len(self.tod) != len(self.pointing):
            raise ValueError(f"DetectorData.tod has {len(self.tod)} samples, the pointing {len(self.pointing)}")
        if self.hwp_angle is not None and len(self.hwp_angle) != len(self.tod):
            raise ValueError("DetectorData.hwp_angle and tod must have the same length")


@dataclass(frozen=True, kw_only=True)
class CommonMode:
    """A noise mode shared by the detectors of a DetectorGroup: detector i sees
    coupling[i] * c(t), with c(t) of spectrum `noise` (a OneOverFNoise or a
    TabulatedNoise, in the units of the TOD: K)."""

    coupling: np.ndarray
    noise: "OneOverFNoise | TabulatedNoise"

    def __post_init__(self):
        object.__setattr__(self, "coupling", np.asarray(self.coupling, dtype=float))
        if self.coupling.ndim != 1 or not np.all(np.isfinite(self.coupling)):
            raise ValueError("CommonMode.coupling must be a 1D array, one value per detector of the group")
        if not callable(getattr(self.noise, "weights", None)):
            raise TypeError("CommonMode.noise must be a OneOverFNoise or a TabulatedNoise")


@dataclass(frozen=True, kw_only=True)
class DetectorGroup:
    """Detectors observed at the same times whose noise is correlated through
    common modes: N = D + U Lambda U^T per frequency, with D the own noise of
    each detector (DetectorData.noise), U the couplings and Lambda the spectra
    of the modes. The detectors must have the same number of samples and
    sampling rate; their chunks are not split at gaps (split_gap_s). A group
    must be on one MPI process."""

    detectors: list
    modes: list

    def __post_init__(self):
        d0 = self.detectors[0]
        if any(len(d.tod) != len(d0.tod) or d.sampling_rate_hz != d0.sampling_rate_hz for d in self.detectors):
            raise ValueError("the detectors of a DetectorGroup must have the same samples and sampling rate")
        if any(len(mode.coupling) != len(self.detectors) for mode in self.modes):
            raise ValueError("each CommonMode needs one coupling per detector of the group")


@dataclass
class MapResult:
    """Output of :func:`make_maps`.

    With MPI, maps, hit_map, gradient and hessian are on every rank: a copy
    per rank with full_maps "rank", or shared by the ranks of a node with
    "node" (one copy per node, read-only: copy them to change them).

    Attributes
    ----------
    maps : (3, npix) I/Q/U in K, or (1, npix) with stokes="I"; RING ordering,
        hp.UNSEEN where not solved (I everywhere with stokes="QU"). With
        calibration: from the calibrated TOD, DetectorData.dipole subtracted.
    hit_map : number of samples per pixel.
    nside, coordinates : pixelization of the maps.
    iterations : number of PCG iterations.
    converged : whether norm(r)^2 / norm(b)^2 < tol was reached; False if the
        refills stopped by stagnation (Gaps.refill_tol). With
        CalibrationParameters(method="ecm"), also False if the maps or the
        gains were still changing in the last refill: it started above tol
        (after one PCG iteration), or a gain changed by more than gain_tol.
    residuals : norm(r)^2 / norm(b)^2 at each iteration. With calibration,
        iterations, converged and residuals are those of the last GLS solve.
    gains : with calibration, the gains of the DetectorData of this rank (in
        the order of `data`, groups expanded): one array each, one gain per
        period of gain_period_s from its first sample. None otherwise.
    templates : with templates, the amplitudes of each one, {name:
        amplitudes}: {detector name: amplitude} (on every rank) for one
        amplitude per detector, a float for a common one, and for amplitudes
        per period one array per DetectorData of this rank (in the order of
        `data`, groups expanded; empty where it has no template), as `gains`.
        None otherwise.
    template_covariance : with template_covariance, the covariance of the
        amplitudes per detector and common, marginalized over the maps and the
        amplitudes per period (gains included): {"labels": [(template name,
        detector name or None for a common amplitude), ...], "matrix": (n, n)
        array}, on every rank. With calibration, that of the last iteration.
        The amplitudes summing to zero have the covariance of the
        constrained amplitudes. None otherwise.
    calibration_iterations : with calibration, the number of calibration
        iterations done (n_iter, or fewer with gain_tol). None otherwise.
    solve_iterations : the PCG iterations of the first solve and of each
        refill (Gaps.refill_iterations); one value without refills (with
        calibration, of the last solve). `iterations` and `residuals` are
        those of the last one.
    fill_iterations : with a conditional fill (see :class:`Gaps`), the
        largest number of CG iterations of a fill (over the chunks or
        DetectorGroup chunks of every rank and the solves; with calibration,
        of the last pass), to compare with Gaps.fill_maxiter. None otherwise.
    gradient : with GLSParameters.subpixel_order >= 1, (2, npix) the
        gradient of I in each pixel, in K per pixel side sqrt(4 pi / npix),
        along theta (south) and phi (east) at the center of the pixel;
        hp.UNSEEN where it is not solved (see GLS `offsets`) or I is not.
        Where it is, I is the mean of the sky over the pixel, to first order
        (to second order with the Hessian): compare with the input averaged
        over each pixel (e.g. hp.ud_grade from a finer map); hp.pixwin, the
        window averaged over the pixels, misses the shapes of the HEALPix
        pixels. None otherwise.
    hessian : with GLSParameters.subpixel_order = 2, (3, npix) the second
        derivatives of I (Ixx, Ixy, Iyy), in K per pixel side^2, along the
        axes of `gradient`; hp.UNSEEN where they are not solved (see GLS
        `subpixel_order`) or I is not. None otherwise.
    calibration : the CalibrationParameters of make_maps (gain_period_s
        gives the period of each gain), or None.
    template_definitions : the {name: Template} of make_maps (fixed ones
        included), or None. With `gains` and `templates` they give the TOD
        model fitted by make_maps, d = g (P m + D + F + sum_k a_k B_k) + n,
        whose residual :func:`estimate_noise` uses.
    """

    maps: np.ndarray
    hit_map: np.ndarray
    nside: int
    coordinates: Coordinates
    iterations: int
    converged: bool
    residuals: np.ndarray
    gains: list | None = None
    templates: dict | None = None
    template_covariance: dict | None = None
    calibration_iterations: int | None = None
    solve_iterations: list | None = None
    fill_iterations: int | None = None
    gradient: np.ndarray | None = None
    hessian: np.ndarray | None = None
    calibration: "CalibrationParameters | None" = None
    template_definitions: dict | None = None


@dataclass(kw_only=True)
class GLSParameters:
    """Settings of the GLS map-maker (everything but the data, the output
    pixelization and the parallelization).

    Attributes
    ----------
    chunk_s : N^-1 is applied independently on chunks of this duration [s];
        longer chunks capture lower frequencies but cost more.
    pad_s : each chunk is extended by this duration [s] on both sides before
        applying N^-1, to avoid the wrap-around of the FFT (as SANEPIC's margins).
        Each margin is fitted by one offset ("virtual pixels", not in the
        output maps); gaps.margin_fill is what they hold. 0 disables it.
    gaps : a :class:`Gaps`, the treatment of the missing samples of each
        chunk: the runs of flagged samples shorter than split_gap_s (their
        unknowns and their fill) and the padding margins (their fill), and
        the refills. Default Gaps(): one unknown per flagged sample (the
        exact GLS without them) and zero margins.
    stokes : the maps to solve for, "IQU" (default), "I" or "QU", in upper
        or lower case (stored in upper case). With "QU" the intensity is not in the model and is lost (I is
        hp.UNSEEN): the weights must remove it, so it needs a rotating HWP
        and DetectorData.noise a :class:`HighPassNoise`. Q/U are solved in the
        same pixels as with "IQU". Each sample of the margins has an unknown
        of its own, so that the jump of the intensity between the ends of a
        chunk does not leak into Q/U: pad_s must be > 0, ~4 / cutoff_hz (8 s
        for 0.5 Hz). Needs the default `gaps`, coarse_nside 0 or None (there
        is no coarse level) and subpixel_order 0; not with calibration or
        sky_model (calibrate the TOD first). The runs of flagged samples
        longer than 2 pad_s split the chunk (whatever split_gap_s), and the
        unknowns of the others have the "dense" preconditioner of GLS
        (flag_preconditioner is not used).
    preconditioner : "block" (3x3 I/Q/U block per pixel) or "jacobi" (SANEPIC's).
    min_pol_rcond : Q/U are solved only in pixels whose polarization-angle
        coverage gives a reciprocal condition number >= this value (0: no
        check, as SANEPIC).
    tol, maxiter : PCG stops when norm(r)^2 / norm(b)^2 < tol or after maxiter iterations.
    covariance_tol : tol of the PCG solves of make_maps(template_covariance=True),
        one per amplitude. 1e-6 (default) gives sigma and correlations to
        ~1e-4 (in a test with calibration, bandpass, angle and FWHM templates:
        sigma to 4e-5, correlations to 8e-4 against 1e-10), with ~1/3 fewer
        iterations than 1e-10.
    angle_dtype : storage of twice the polarization angle: np.float32 (4 bytes
        per sample, angle error ~1e-7 rad) or np.float64 (exact).
    fft_dtype : precision of the FFTs applying N^-1 to the PCG search
        directions: np.float64 (default) or np.float32 (~45% faster FFTs; the
        right-hand side and the true residual stay in float64, see GLS).
    template_dtype : storage of the TOD of the templates fitted with the maps
        (the gains of the calibration and those of make_maps' `templates`):
        np.float32 (default, 4 bytes per sample and template, rounded to a
        relative ~6e-8, far below the noise) or np.float64 (exact, 8 bytes).
    split_gap_s : runs of flagged samples (and of samples out of the
        calibration masks) at least this long [s] split the chunk, and their
        samples are dropped: the noise correlations across
        the gap are neglected, but long gaps do not slow down the PCG. inf:
        never; 0: every run.
    coarse_nside : two-level preconditioner: the PCG also solves exactly for
        the I map at a coarse resolution, which takes care of the slow
        large-scale modes. 0 (default): the I monopole alone (one coarse pixel,
        the whole sky), poorly constrained with 1/f weights and the slowest
        mode of the PCG, especially with calibration, where it is coupled to
        the common gain; its setup costs one PCG iteration (in a test it cut
        the iterations from 31 to 22 for maps, from 43 to 33 with
        calibration). N >= 1 (a power of 2, <= nside): the I map at nside N,
        whose setup costs about one PCG iteration per coarse pixel (12 at
        N = 1); with common modes 1 halves the iterations (46 -> 21 on G100,
        -33% time). None: no coarse level (the preconditioner of pysanepic
        0.4, where 0 meant this). The maps are the same within the tolerance.
    sample_batch : with a sky model or sky templates given as alm, the number
        of DetectorData whose samples are interpolated together, one
        ducc0.sht.synthesis_general call per field (once with
        CalibrationParameters.cache_model, else at each calibration
        iteration). Each call has a fixed cost, a spherical harmonic
        transform at the lmax of the alm, comparable at lmax 1536 to
        interpolating one day at 37.5 Hz (G100: 0.04 s spin 0, 0.06 s spin 2,
        48 threads): 8 DetectorData of a day per call take ~3 times less per
        day, 32 ~3.5 times. Useful with short DetectorData (e.g. litebird_sim
        observations of a day); with DetectorData of a week or more the cost
        is amortized already. 1 (default): one call per DetectorData. Costs
        ~50 bytes per sample of the batch, and the batch is read from `data`
        before it is processed (a generator yields `sample_batch` items at
        a time). The samples are the same within the epsilon of the
        interpolation (1e-10, or 1e-6 for complex64 alm).
    subpixel_order : 0, 1 or 2, the sub-pixel terms of I (GLS `offsets`,
        `subpixel_order`). 0 (default): none, each pixel is a constant and the
        maps are means of their samples, which depend on where the samples
        fall in the pixels. 1: the gradient of I per pixel, two more unknowns:
        the error of the structure of the sky below the pixel size, in the
        maps and in the gains, drops to second order (~ the curvature of the
        sky times the pixel size^2). 2: also the Hessian, three more unknowns:
        the error drops to third order. With 1 or 2, I is the mean of the
        fitted model over each pixel, from the geometric moments of the
        HEALPix pixels (compare with the input averaged over each pixel).
        Needs a Pointing with angles. Costs 8 bytes per sample (the offsets
        in angle_dtype) and ~1.3-1.5x the PCG time with 1, ~1.15-1.3x more
        with 2 (no memory per sample); the white noise of I grows by <~1%.
        Polarization has no sub-pixel terms.
    full_maps : with MPI, where the full maps are: "rank" (default: a copy
        per rank, fastest) or "node" (one copy shared by the ranks of a
        node: less memory with many ranks per node at large nside, slower,
        and the output maps are read-only). See GLS `full_maps`.
    flag_preconditioner : preconditioner of the unknowns of the flagged
        samples (Gaps.unknowns "sample", and the samples out of the masks of
        the calibration): "sine" (default: a DST-I block per long
        run, the diagonal for the short ones) or "diagonal". See GLS
        `flag_preconditioner`.
    binned_weights : weights of the binned map of the sky model put back in
        the maps (make_maps' `sky_model`; unused without it): "noise"
        (default) weights each detector by its white-noise level 1 /
        sigma^2 (the high-frequency inverse PSD of DetectorData.noise, see
        GLS.white_weights), as the GLS weights its samples; "equal": every
        sample alike (pysanepic <= 0.6.4); or {detector name: weight > 0}
        for every DetectorData.name, e.g. one weight per pair of detectors
        in a horn, 2 / (sigma_a^2 + sigma_b^2) for both, so that their
        difference cancels the intensity in Q/U as in the pair.
    """

    chunk_s: float = 3600.0
    pad_s: float = 0.0
    gaps: Gaps = field(default_factory=Gaps)
    stokes: str = "IQU"
    preconditioner: str = "block"
    min_pol_rcond: float = 1e-2
    tol: float = 1e-12
    covariance_tol: float = 1e-6
    maxiter: int = 2000
    angle_dtype: type = np.float32
    split_gap_s: float = 300.0
    fft_dtype: type = np.float64
    coarse_nside: int | None = 0
    template_dtype: type = np.float32
    sample_batch: int = 1
    subpixel_order: int = 0
    binned_weights: str | dict = "noise"
    full_maps: str = "rank"
    flag_preconditioner: str = "sine"

    def __post_init__(self):
        if not isinstance(self.gaps, Gaps):
            raise TypeError(f"GLSParameters.gaps must be a Gaps, not {self.gaps!r}")
        if not (np.isfinite(self.pad_s) and self.pad_s >= 0):
            raise ValueError(f"GLSParameters.pad_s must be >= 0, not {self.pad_s!r}")
        self.gaps._check(self.pad_s, self.subpixel_order)
        if isinstance(self.stokes, str):
            self.stokes = self.stokes.upper()
        _one_of("GLSParameters.stokes", self.stokes, ("IQU", "I", "QU"))
        if self.stokes == "QU":
            if not self.pad_s > 0:
                raise ValueError("GLSParameters(stokes='QU') needs pad_s > 0, ~4 / HighPassNoise.cutoff_hz (e.g. 8 s)")
            if self.gaps != Gaps():
                raise ValueError("GLSParameters(stokes='QU') needs the default Gaps(): the intensity in the gaps is not modelled")
            if self.subpixel_order or self.coarse_nside:
                raise ValueError("GLSParameters(stokes='QU') has no I: subpixel_order must be 0 and coarse_nside 0 or None")
        if self.flag_preconditioner not in ("diagonal", "sine"):
            raise ValueError(f"GLSParameters.flag_preconditioner must be 'sine' or 'diagonal', not {self.flag_preconditioner!r}")
        if self.full_maps not in ("node", "rank"):
            raise ValueError(f"GLSParameters.full_maps must be 'node' or 'rank', not {self.full_maps!r}")
        if self.subpixel_order not in (0, 1, 2):
            raise ValueError(f"GLSParameters.subpixel_order must be 0, 1 or 2, not {self.subpixel_order!r}")
        if not (isinstance(self.sample_batch, (int, np.integer)) and self.sample_batch >= 1):
            raise ValueError(f"GLSParameters.sample_batch must be an int >= 1, not {self.sample_batch!r}")
        nc = self.coarse_nside
        if nc is not None and (nc < 0 or nc & (nc - 1)):
            raise ValueError(f"coarse_nside must be None, 0 (the monopole) or a power of 2 <= nside, not {nc}")
        bw = self.binned_weights
        if isinstance(bw, dict):
            if not all(isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v) and v > 0 for v in bw.values()):
                raise ValueError("GLSParameters.binned_weights: the weights must be finite and > 0")
        elif bw not in ("noise", "equal"):
            raise ValueError(f"GLSParameters.binned_weights must be 'noise', 'equal' or {{detector name: weight}}, not {bw!r}")

    def _gls_settings(self, nside):
        """The solver settings among the arguments of GLS, for the maps at `nside`."""
        nc = self.coarse_nside
        if nc is not None and nc > nside:
            raise ValueError(f"coarse_nside must be None, 0 (the monopole) or a power of 2 <= nside, not {nc}")
        return {
            "preconditioner": self.preconditioner,
            "min_pol_rcond": self.min_pol_rcond,
            "angle_dtype": self.angle_dtype,
            "fft_dtype": self.fft_dtype,
            "template_dtype": self.template_dtype,
            "solve_i": self.stokes != "QU",
            "coarse": None if nc is None or self.stokes == "QU" else _coarse_pixels(nside, nc) if nc else _monopole_pixel(nside),
            "subpixel_order": self.subpixel_order,
            "full_maps": self.full_maps,
            "flag_preconditioner": "dense" if self.stokes == "QU" else self.flag_preconditioner,
        }


@dataclass(frozen=True, kw_only=True)
class Prior:
    """An independent Gaussian prior on fitted amplitudes, each one ~ N(mean,
    sigma^2): Template(prior=...) for the amplitudes of a template,
    CalibrationParameters(prior=...) for the gains. make_maps then gives the
    maximum of the posterior, and MapResult.template_covariance its
    covariance. With calibration the prior is on the values after each
    iteration (g, a), not on their linearized corrections. With
    Template.sum_zero the prior acts within the constraint: give means
    summing to zero.

    Attributes
    ----------
    sigma : the standard deviation, one for all the amplitudes, or {detector
        name: value} (DetectorData.name, every detector with amplitudes);
        inf: no prior. Amplitudes per period (Template.period_s, the gains)
        have each the value of their detector.
    mean : None (default): the nominal value, 0 for the amplitudes of a
        template and 1 for the gains; or one value, or {detector name: value}.
    """

    sigma: float | dict
    mean: float | dict | None = None

    def __post_init__(self):
        for attr, x in (("sigma", self.sigma), ("mean", self.mean)):
            values = np.array(list(x.values()) if isinstance(x, dict) else [] if x is None else [x], dtype=float)
            if attr == "sigma" and not np.all(values > 0):
                raise ValueError("Prior.sigma must be > 0 (inf: no prior)")
            if attr == "mean" and not np.all(np.isfinite(values)):
                raise ValueError("Prior.mean must be finite")

    def _terms(self, det, nominal, name):
        """(precision, mean) of the amplitudes of detector `det` (None: a
        common amplitude, or a DetectorData without a name)."""

        def value(x, field):
            if not isinstance(x, dict):
                return float(x)
            if det not in x:
                raise ValueError(f"{name}.{field}: no value for detector {det!r} (one value per detector needs "
                                 "DetectorData.name, and a common amplitude one value)")
            return float(x[det])

        return 1.0 / value(self.sigma, "sigma") ** 2, nominal if self.mean is None else value(self.mean, "mean")


@dataclass(kw_only=True)
class CalibrationParameters:
    """Gain calibration on the dipole, fitted together with the maps.

    The TOD is modeled as d = g (P m + D + S + sum_k a_k B_k) + n, with P m the
    I/Q/U signal (as in :class:`DetectorData`), D = DetectorData.dipole, S and
    B_k the sky model and the templates of :func:`make_maps` (0 if
    not given), and one gain g per detector and period. Linearized around the
    current values (g = 1, a = 0 at the start): d / g - D - S - sum a B =
    P m_res + T dg + sum B da + n, with the template T = D + S + sum a B +
    P m_res,prev (m_res: the maps minus the sky model of the previous
    iteration, polarization included), solved for the maps, dg and da at
    once by the PCG, then g <- g (1 + dg), a <- a + da and again, `n_iter`
    times. Neglected: dg P (m_res - m_res,prev), which vanishes as the
    iterations converge, and the noise rescaled by 1 / g (weights unchanged).

    Only D (and the sky model, put back in the maps) is subtracted: a dipole
    left in the map (e.g. the solar one) must not be in D. A gain common to
    all periods would rescale the map too: it is fixed by the part of D that
    is not a sky signal (the orbital dipole), so D must include it; the
    solar dipole and the sky give the relative gains. Samples in pixels whose
    Q/U are not solved (see GLSParameters.min_pol_rcond) do not enter the
    fits (their polarization is not modelled) but are calibrated; from the
    second iteration they are flagged like those out of every mask (one more
    GLS setup), otherwise the iterations converge much slower. Signal not
    described by one sky map for all detectors biases the gains: structure
    below the pixel size (give the sky model as alm) and foregrounds seen
    through different bandpasses (a template of the foregrounds); mask what is left.
    The gains are unknowns local to the process of their detector (no MPI
    communication). The pol_efficiency and the polarization angles are not
    calibrated.

    Attributes
    ----------
    gain_period_s : one gain per detector and period of this duration [s],
        counted from the first sample of each DetectorData; inf: one gain per
        DetectorData.
    n_iter : calibration iterations (each one a full GLS solve; the setup of
        the GLS is built once and reused, and each solve starts from the
        maps of the previous one). The first one uses T = D + S. 2 (default)
        is enough when the noise dominates the second-order terms; increase
        it for noiseless tests or large gain errors. With gain_tol, the
        maximum number of iterations.
    gain_tol : None (default): always n_iter iterations. A number: stop
        after the first iteration whose largest absolute gain correction dg (all
        detectors and periods, all MPI processes) is below it. The
        iterations converge geometrically but slower where the gains are
        less constrained (periods with a weak dipole), and much slower with
        samples left out of some fits only (see mask): gain_tol stops on the
        worst period. MapResult.calibration_iterations has the number of
        iterations done. With method "ecm", see there.
    mask : HEALPix map (nside and coordinates of the output maps), 1 (True)
        for pixels used and 0 (False) for pixels left out of the gain fit, as
        the usual masks (combine them with a product), or None: all pixels.
        It is also the mask of the templates that have none (Template.mask),
        so that by default every sample is in all the fits or in none.
        Samples left out of all the active fits (gains and templates) are
        marginalized in the n_iter iterations (one unknown per sample,
        whatever GLSParameters.gaps; runs of at least split_gap_s split the
        chunks), then one more GLS solve makes the
        maps with all the samples and the final values; samples left out of
        some fits only keep those templates at 0, and the iterations converge
        slower (they are calibrated with the values of the previous
        iteration: ~5x per iteration in a noiseless test, against ~10^4 with
        the samples flagged). Zeroing a template does not stop signal that is
        not in the model from reaching the fit through the maps and the 1/f
        weights: mask it for every fit (e.g. point sources not in the sky
        model). E.g. galaxy * sources here and sources in the templates
        (make_maps warns when the masks of gains and templates differ).
    cache_model : keep the TOD of the sky model and of the sky templates
        of every detector in memory between the iterations (8 bytes per sample
        each) instead of computing them again (with alm, an interpolation at
        every sample in each iteration).
    covariance_fixed_gains : make_maps(template_covariance=True) with the
        gains fixed at their fitted values instead of marginalized over: the
        gain amplitudes couple to the sky templates through the sky signal in
        the gain template and slow down the PCG solves (~2x their iterations).
        In a test with a gain mask and bandpass, angle and FWHM sky templates,
        the errors were 0.05-0.13% smaller, with 35% fewer iterations.
        False (default): marginalized.
    prior : :class:`Prior` on the gains g (mean None: 1), or None (default).
    tol : tolerance of the PCG in the first calibration iterations (as
        GLSParameters.tol, norm(r)^2 / norm(b)^2): None (default):
        GLSParameters.tol throughout; a number: that one; "adaptive":
        max(GLSParameters.tol, tol_factor * dg^2) with dg the largest
        correction ``max |dg|`` of the previous iteration (1e-6 in the first),
        tighter as the gains converge. Their maps and corrections only feed
        the next iteration, so a looser tolerance (e.g. 1e-6 for 1e-10)
        saves PCG iterations. It is used until an iteration has ``max |dg|`` <
        gain_tol, and never in the last of the n_iter: the iterations go on
        with GLSParameters.tol and stop (gain_tol) only on one of those,
        since a loose solve resolves dg only down to its tolerance
        (warm-started, it can stop at once with dg = 0). The final maps and
        gains are therefore those of a solve at GLSParameters.tol. It pays
        when the calibration needs many iterations; in a 30-day e2e test
        (noise, tol 1e-10, 3 iterations) it was slower (+6% adaptive, +24%
        with 1e-6): the less accurate early gains cost more iterations.
    tol_factor : with tol="adaptive", the factor of dg^2 (default 1e-3).
    method : "linear" (default): the fit described above. "ecm": the
        expectation conditional maximization of the gains with the refills
        (Gaps.refill_iterations, the margins and runs of flagged samples
        filled with their conditional mean), as the C++ -r: each refill i
        fills the gaps from the TOD minus g' (P m' + D) (E step), solves the
        maps with the gains g' (N^-1 of detector d weighted by g'_d^2, the
        TOD calibrated, D subtracted), then fits each gain on the new maps
        m_i with the same filled data Y (y where observed, the noise
        estimate in the gaps): g_d = s^T N^-1 Y / s^T N^-1 s with s = P m_i
        + D where observed, 0 in the gaps. The first solve (unknowns in the
        gaps, g = 1) is followed by an E step with its maps and g = 1, then
        the first gains: it gives the starting point (m', g'). D fixes the
        normalization of the gains (it must contain the orbital dipole; the
        solar dipole stays in the maps). One gain per DetectorData
        (gain_period_s inf); n_iter, mask, prior, tol and
        covariance_fixed_gains are not used (refill_iterations, refill_tol
        and the stopping rules of the refills apply); give refill_tol and a
        large refill_iterations: the gains need many more refills than the
        maps. The refills stop when the residual after one PCG iteration is
        <= GLSParameters.tol and the largest relative change of a gain is
        <= gain_tol (None: 0.1 sqrt(GLSParameters.tol)): that residual hardly
        depends on the gain common to all detectors. MapResult.converged is
        True only if both are met. The gains
        returned are those of the last maps. Not with sky_model,
        templates or DetectorGroup; with flagged samples, needs
        Gaps(unknowns="offset", fill="conditional_mean").
    lambda_step : with method "ecm", after each fit of the gains, rescale
        (g, m') -> (lambda g, m' / lambda) with lambda fitting the dipole
        part, lambda = sum_d g_d D^T N^-1 (Y - g_d P m) / sum_d g_d^2 D^T
        N^-1 D (all detectors, all MPI processes): a further conditional
        maximization along the direction where the gains and the maps are
        degenerate but for D, which the EM iterations follow slowly (C++ -x).
        True (default).
    """

    gain_period_s: float = 3600.0
    n_iter: int = 2
    gain_tol: float | None = None
    mask: np.ndarray | None = None
    cache_model: bool = False
    covariance_fixed_gains: bool = False
    prior: Prior | None = None
    tol: float | str | None = None
    tol_factor: float = 1e-3
    method: str = "linear"
    lambda_step: bool = True

    def __post_init__(self):
        if self.method not in ("linear", "ecm"):
            raise ValueError(f"CalibrationParameters.method must be 'linear' or 'ecm', not {self.method!r}")
        if self.method == "ecm":
            if np.isfinite(self.gain_period_s):
                raise ValueError("CalibrationParameters(method='ecm') has one gain per DetectorData: gain_period_s=np.inf")
            unused = [k for k, v in (("mask", self.mask), ("prior", self.prior), ("tol", self.tol)) if v is not None]
            unused += ["covariance_fixed_gains"] if self.covariance_fixed_gains else []
            unused += ["n_iter"] if self.n_iter != type(self).n_iter else []
            if unused:
                raise ValueError(f"CalibrationParameters(method='ecm') does not use {', '.join(unused)}")
        if self.gain_tol is not None and not self.gain_tol > 0:
            raise ValueError("CalibrationParameters.gain_tol must be None or > 0")
        if isinstance(self.tol, str):
            if self.tol != "adaptive":
                raise ValueError(f"CalibrationParameters.tol must be None, a number > 0 or 'adaptive', not {self.tol!r}")
        elif self.tol is not None and not (np.isfinite(self.tol) and self.tol > 0):
            raise ValueError("CalibrationParameters.tol must be None, a number > 0 or 'adaptive'")
        if not (np.isfinite(self.tol_factor) and self.tol_factor > 0):
            raise ValueError("CalibrationParameters.tol_factor must be > 0")
        if self.prior is not None and not isinstance(self.prior, Prior):
            raise TypeError("CalibrationParameters.prior must be a pysanepic.Prior")
        if isinstance(self.mask, dict):
            raise TypeError("CalibrationParameters.mask is the mask of the gains (one map); "
                            "the templates have their own, Template.mask")


@dataclass(frozen=True, kw_only=True)
class Template:
    """A template fitted with the maps by :func:`make_maps` (templates=):
    the TOD is modeled as P m + sum_k a_k T_k(t) + n, with T_k(t) the
    template and a_k its amplitudes (inside the gain with calibration: the
    amplitudes are in the units of the calibrated TOD, see
    :class:`CalibrationParameters`). Templates nearly proportional to each
    other, or to the sky signal, are not separable: see
    MapResult.template_covariance.

    Attributes
    ----------
    sky : the template as a sky signal (e.g. dF/dnu for bandpass mismatch),
        maps or alm as make_maps' sky_model, sampled for every detector. None
        (default): the TOD given per detector in DetectorData.templates, under
        the name of the template.
    period_s : None (default): one amplitude per detector (DetectorData.name,
        shared by its DetectorData, also across MPI processes). A duration
        [s]: one amplitude per DetectorData and period of this duration,
        counted from its first sample, as the gains (inf: one per
        DetectorData); unknowns local to each process, without MPI
        communication, as many as wanted.
    common : one amplitude for all the detectors (with period_s None).
    sum_zero : the amplitudes of the detectors sum to zero (with period_s
        None): only the differences between detectors are fitted. Needed for
        a sky template as maps, whose common part is the map itself.
    mask : HEALPix map (nside and coordinates of the output maps), 1 (True)
        for pixels where the template is fitted and 0 (False) for pixels left
        out of its fit, or None (default): with calibration, the mask of the
        gains (CalibrationParameters.mask), else all pixels; all pixels with
        calibration: a mask of ones. Equal masks are kept once in memory.
        Samples left out of all the fits (gains included) are flagged in the
        fit and one more GLS solve makes the maps with all the samples and
        the fitted amplitudes;
        samples left out of some fits only keep those templates at 0 (see
        CalibrationParameters.mask).
    fixed : a known signal, not fitted: the template is in the TOD model with
        amplitude 1 (times the gain with calibration) and is not put back in
        the maps, e.g. the beam asymmetries from the beams' alm
        (:func:`~pysanepic.blm_templates`). Not in MapResult.templates; no
        period_s, common, sum_zero, mask or prior.
    prior : :class:`Prior` on the amplitudes (mean None: 0), or None (default).
    unsolved_pol : apply the template also to the samples in pixels whose Q/U
        are not solved (with period_s only). False (default): it is 0 there,
        so that the polarized signal of those samples, not modelled, does not
        bias the amplitudes, but the signal of the template stays in their
        TOD. True for templates much larger than the polarization of the sky,
        e.g. the HWP synchronous signal (:func:`~pysanepic.hwpss_templates`).
    """

    sky: np.ndarray | None = None
    period_s: float | None = None
    common: bool = False
    sum_zero: bool = False
    mask: np.ndarray | None = None
    fixed: bool = False
    prior: Prior | None = None
    unsolved_pol: bool = False

    def __post_init__(self):
        if self.fixed and (self.period_s is not None or self.common or self.sum_zero or self.mask is not None
                           or self.prior is not None):
            raise ValueError("Template: a fixed template has no amplitudes: no period_s, common, sum_zero, mask or prior")
        if self.prior is not None and not isinstance(self.prior, Prior):
            raise TypeError("Template.prior must be a pysanepic.Prior")
        if self.period_s is not None and not self.period_s > 0:
            raise ValueError("Template.period_s must be None or > 0")
        if self.period_s is not None and (self.common or self.sum_zero):
            raise ValueError("Template: common and sum_zero need period_s None (one amplitude per detector)")
        if self.unsolved_pol and self.period_s is None:
            raise ValueError("Template: unsolved_pol needs amplitudes per period (period_s)")
        if self.common and self.sum_zero:
            raise ValueError("Template: a common amplitude summing to zero is 0; use one of common and sum_zero")


@numba.njit(parallel=True, cache=True)
def _rotate(theta, phi, psi, R, out):
    """Rotate pointings by matrix R into out[0]=theta, out[1]=phi, out[2]=psi.

    psi is corrected by the angle between the old and new local meridians
    (same as healpy Rotator.angle_ref and litebird_sim rotate_coordinates_e2g).
    """
    for i in numba.prange(theta.size):
        st = np.sin(theta[i])
        x, y, z = st * np.cos(phi[i]), st * np.sin(phi[i]), np.cos(theta[i])
        vx = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z
        vy = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z
        vz = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z
        out[0, i] = np.arccos(min(1.0, max(-1.0, vz)))
        out[1, i] = np.arctan2(vy, vx) % (2 * np.pi)
        # a: old north (old z-axis = R[:, 2]) and b: new north, projected on the tangent plane at v
        zx, zy, zz = R[0, 2], R[1, 2], R[2, 2]
        d = zx * vx + zy * vy + zz * vz
        ax, ay, az = zx - d * vx, zy - d * vy, zz - d * vz
        bx, by, bz = -vz * vx, -vz * vy, 1.0 - vz * vz
        cx, cy, cz = by * az - bz * ay, bz * ax - bx * az, bx * ay - by * ax
        out[2, i] = psi[i] + np.arctan2(cx * vx + cy * vy + cz * vz, bx * ax + by * ay + bz * az)


@numba.njit(parallel=True, cache=True)
def _offsets(loc, center, scale, gx, gy):
    """Offsets of the samples at loc (n, 2) (theta, phi) from the centers of
    their pixels `center` (n, 2), along e_theta and e_phi at the center,
    times `scale` (1 / pixel side): (v - v_c) . e, v the unit vectors."""
    for i in numba.prange(loc.shape[0]):
        st, ct = np.sin(loc[i, 0]), np.cos(loc[i, 0])
        sc, cc = np.sin(center[i, 0]), np.cos(center[i, 0])
        sp, cp = np.sin(loc[i, 1]), np.cos(loc[i, 1])
        spc, cpc = np.sin(center[i, 1]), np.cos(center[i, 1])
        dx, dy, dz = st * cp - sc * cpc, st * sp - sc * spc, ct - cc
        gx[i] = scale * (cc * cpc * dx + cc * spc * dy - sc * dz)
        gy[i] = scale * (-spc * dx + cpc * dy)


def _pixel_offsets(pix, loc, nside, dtype, nthreads):
    """(gx, gy) of the samples (see _offsets) in pixel sides, as `dtype`."""
    center = ducc0.healpix.Healpix_Base(nside, "RING").pix2ang(np.asarray(pix, dtype=np.int64), nthreads=nthreads)
    gx, gy = np.empty(len(pix)), np.empty(len(pix))
    with numba_threads(nthreads):
        _offsets(np.ascontiguousarray(loc, dtype=float), center, nside * np.sqrt(3.0 / np.pi), gx, gy)
    return gx.astype(dtype, copy=False), gy.astype(dtype, copy=False)


# The sub-pixel terms of I (GLSParameters.subpixel_order) in two forms, for the
# offsets (x, y) of the samples from the pixel center in pixel sides (_offsets):
# - GLS: the solution of GLS, I/Q/U then the components s multiplying
#   (x, y[, x^2 - 1/12, x y, y^2 - 1/12]) in the TOD (gls._project, and
#   _subpixel_tod here): I + s0 x + s1 y [+ s2 (x^2 - 1/12) + s3 x y + s4 (y^2 - 1/12)];
# - MapResult: maps with I the mean of this model over the pixel (geometric
#   moments of the HEALPix pixels), gradient = (s0, s1), hessian = (Ixx, Ixy, Iyy) = (2 s2, s3, 2 s4).
# _subpixel_result converts the first into the second (make_maps), _subpixel_gls back
# (the TOD model of a MapResult, estimate_noise). Inside the fit (e.g. the gain template)
# everything stays in the GLS form.
_HESSIAN = np.array([2.0, 1.0, 2.0])  # MapResult.hessian / GLS components


def _subpixel_tod(sub, pix, gx, gy, nthreads=1):
    """The sub-pixel terms of the TOD from the GLS components `sub` (2 or 5,
    npix) and the offsets (gx, gy) of the samples, UNSEEN as 0: the same
    model as the projection of GLS."""
    tod = np.zeros(len(pix))
    with numba_threads(nthreads):
        _add_subpixel(tod, sub, pix, gx, gy)
    return tod


@numba.njit(parallel=True, cache=True)
def _add_subpixel(tod, sub, pix, gx, gy):
    """tod += the sub-pixel terms (see _subpixel_tod)."""
    n = sub.shape[0]
    for i in numba.prange(pix.size):
        p, x, y = pix[i], np.float64(gx[i]), np.float64(gy[i])
        w = (x, y, x * x - _Q2, x * y, y * y - _Q2)
        for c in range(n):
            if sub[c, p] != _UNSEEN:
                tod[i] += sub[c, p] * w[c]


@functools.lru_cache(maxsize=4)
def _pixel_moments(nside, k=8, nthreads=1):
    """Geometric moments of the pixels in the offsets of _offsets (pixel
    sides): (5, npix) mean of x, y, x^2, x y, y^2 over each pixel, from the
    centres of its k^2 children at nside * k (the second ones divided by 1 -
    1 / k^2, the moments of the children themselves). Computed in one
    quarter of each ring: a rotation by pi / 2 in phi keeps e_theta, e_phi."""
    npix = 12 * nside**2
    base = ducc0.healpix.Healpix_Base(nside, "RING")
    ang = base.pix2ang(np.arange(npix), nthreads=nthreads)
    ang[:, 1] = np.fmod(ang[:, 1], np.pi / 2)
    reps, which = np.unique(base.ang2pix(ang, nthreads=nthreads), return_inverse=True)
    children = ducc0.healpix.Healpix_Base(nside * k, "NEST")
    out = np.empty((5, len(reps)))
    step = max(1, 2**22 // k**2)
    for a in range(0, len(reps), step):
        r = reps[a : a + step]
        loc = children.pix2ang((base.ring2nest(r)[:, None] * k**2 + np.arange(k**2)).ravel(), nthreads=nthreads)
        gx, gy = (g.reshape(len(r), k**2) for g in _pixel_offsets(np.repeat(r, k**2), loc, nside, float, nthreads))
        out[:, a : a + len(r)] = gx.mean(1), gy.mean(1), (gx * gx).mean(1), (gx * gy).mean(1), (gy * gy).mean(1)
    out[2:] /= 1 - 1 / k**2
    return out[:, which]


def _pixel_mean_shift(nside, gradient, hessian, nthreads):
    """I_mean - I_p per pixel (npix,): the geometric centring of the sub-pixel
    terms (MapResult.gradient, .hessian or None), Ix <x> + Iy <y> where the
    gradient is solved, + Ixx (<x^2> - 1/12) / 2 + Ixy <x y> + Iyy (<y^2> -
    1/12) / 2 where the Hessian is, the moments over the pixel (see
    _pixel_moments)."""
    mom = _pixel_moments(nside, nthreads=nthreads)
    shift = np.zeros(gradient.shape[1])
    solved = gradient[0] != hp.UNSEEN
    shift[solved] = (gradient[0] * mom[0] + gradient[1] * mom[1])[solved]
    if hessian is not None:
        solved = hessian[0] != hp.UNSEEN
        shift[solved] += (hessian[0] * (mom[2] - _Q2) / 2 + hessian[1] * mom[3] + hessian[2] * (mom[4] - _Q2) / 2)[solved]
    return shift


def _subpixel_result(maps, npol, order, nside, nthreads, write=True):
    """GLS form -> MapResult form, in place: (maps (npol, npix) with I the
    pixel mean, gradient or None, hessian or None), views of the GLS maps
    `maps` (npol + 0, 2 or 5 components, UNSEEN where not solved) for
    subpixel_order `order`. Only the ranks with `write` change `maps` (one
    per node when the ranks of a node share it)."""
    sub, maps = maps[npol:], maps[:npol]
    if not order:
        return maps, None, None
    gradient = sub[:2]
    hessian = sub[2:] if order > 1 else None
    if write:
        if hessian is not None:
            np.multiply(hessian, _HESSIAN[:, None], out=hessian, where=hessian != hp.UNSEEN)
        maps[0] += _pixel_mean_shift(nside, gradient, hessian, nthreads)
    return maps, gradient, hessian


def _subpixel_gls(maps, gradient, hessian, nside, nthreads, comm=None):
    """MapResult form -> GLS form: (maps with I as in the TOD model of GLS
    (a copy), the GLS sub-pixel components) of MapResult.maps, .gradient (not
    None) and .hessian; the inverse of _subpixel_result. With an MPI `comm`
    of several ranks, read-only arrays shared by the ranks of each node,
    computed by its first rank (with the pixel moments: ~5 GB at nside 2048
    once per node, not per rank). Collective then."""
    nsub = len(gradient) + (0 if hessian is None else len(hessian))
    node = None if comm is None or comm.Get_size() < 2 else node_of(comm)
    if node is None and hessian is None:
        maps = maps.copy()
        maps[0] -= _pixel_mean_shift(nside, gradient, hessian, nthreads)
        return maps, gradient
    if node is None:
        out, sub = maps.copy(), np.empty((nsub, maps.shape[1]))
    else:
        out, sub = node.output(maps.shape, maps.dtype), node.output((nsub, maps.shape[1]), np.float64)
    if node is None or node.leader:
        out[:] = maps
        out[0] -= _pixel_mean_shift(nside, gradient, hessian, nthreads)
        sub[: len(gradient)] = gradient
        if hessian is not None:
            sub[len(gradient) :] = np.where(hessian == hp.UNSEEN, hp.UNSEEN, hessian / _HESSIAN[:, None])
    if node is not None:
        node.freeze(out)
        node.freeze(sub)
    return out, sub


def _pixels_and_angles(d, nside, coordinates, nthreads, loc=False):
    """Pixels and polarization angles; with loc, also the (theta, phi) of the
    samples for alm models (else, or for pixels, None)."""
    pix, psi, xy = d.pointing._pixels_psi_loc(nside, coordinates, nthreads)
    angle = psi + d.pol_angle_rad if d.hwp_angle is None else psi + 2 * d.hwp_angle - d.pol_angle_rad
    return pix, angle, xy if loc else None


def _chunk_bounds(n, ns):
    """Split n samples into chunks of ns; the leftover goes into the last chunk."""
    nchunk = max(1, n // ns)
    starts = np.arange(nchunk) * ns
    return zip(starts, np.append(starts[1:], n))


def _split_at_gaps(a, b, flags, min_len):
    """Pieces of the chunk [a, b) between runs of flagged samples of at least
    min_len samples, which are dropped."""
    if flags is None or not np.isfinite(min_len):
        return [(a, b)]
    starts, stops = _flag_runs(flags[a:b])
    long = stops - starts >= max(min_len, 1)
    cuts = [a] + [x for s0, s1 in zip(starts[long], stops[long]) for x in (a + s0, a + s1)] + [b]
    return [(lo, hi) for lo, hi in zip(cuts[0::2], cuts[1::2]) if hi > lo]


def _monopole_pixel(nside):
    """Pixel labels -> 0 for the pixels of the sky, -1 for virtual pixels: a
    coarse level with the I monopole alone."""
    return lambda labels: np.where(labels < 12 * nside * nside, 0, -1)


def _coarse_pixels(nside, coarse_nside):
    """Pixel labels (RING, nside; virtual pixels beyond) -> coarse pixel (NESTED, coarse_nside), or -1."""
    shift = 2 * (int(nside).bit_length() - int(coarse_nside).bit_length())

    def coarse(labels):
        out = np.full(labels.size, -1, np.int64)
        real = labels < 12 * nside * nside
        out[real] = hp.ring2nest(nside, labels[real]) >> shift
        return out

    return coarse


@abort_on_error
def make_maps(data, nside, coordinates="G", params=None, comm=None, nthreads=None, verbose=False, calibration=None,
              sky_model=None, templates=None, template_covariance=False):
    """GLS maps with 1/f noise from a list of :class:`DetectorData`.

    Parameters
    ----------
    data : iterable of DetectorData
        A list, or a generator to keep the pointings of only one detector in
        memory at a time (the TODs are used without copies). With MPI, the data
        local to this rank (possibly empty).
    nside : int
        HEALPix resolution of the output maps (RING ordering).
    coordinates : Coordinates or str
        Coordinate system of the output maps: a :class:`Coordinates` or "G",
        "E" or "C" (MapResult.coordinates is a Coordinates).
    params : GLSParameters or None
        Settings of the map-maker; None: the defaults.
    comm : mpi4py communicator or None
        Every rank of `comm` must call this function.
    nthreads : int or None
        Threads per process (FFTs, ducc0, numba). None: OMP_NUM_THREADS if set,
        else 1, as in litebird_sim; with MPI, use (cores per node) / (processes
        per node).
    calibration : CalibrationParameters or None
        Fit the gains on the dipole together with the maps (see
        CalibrationParameters); `data` is then read n_iter times (+ 1 with a
        mask, also of a template): a generator is turned into a list first, so the pointings are
        still computed one detector at a time but the DetectorData are all
        kept. The gains are in MapResult.gains.
    sky_model : array or None
        A model of the whole sky seen by all the detectors (e.g. CMB +
        foregrounds at the reference frequency), I or I/Q/U in K in the
        coordinates of the maps: HEALPix maps at `nside` (real array) are
        sampled in the pixel, alm (complex, healpy order, mmax = lmax) are
        interpolated at the pointing (ducc0 synthesis_general; needs Pointing
        angles). Its TOD is
        subtracted and its binned map put back in the maps, so they are still
        those of the whole sky: with alm, the model removes its structure
        below the pixel size, which would otherwise leak through the 1/f
        weights (into the gains with calibration); with maps the maps change
        only in pixels whose Q/U are not solved (the model removes their
        polarization, which would leak too), and the calibration template.
    templates : dict or None
        {name: Template}: templates fitted with the maps (in one solve, or in
        each calibration iteration), e.g. {"fg_deriv1": Template(sky=dF/dnu,
        sum_zero=True)} for the bandpass mismatch of the foregrounds (dF/dnu
        around the frequency of the foreground in sky_model, not part of it:
        the amplitudes are then the shifts of the bands with respect to their
        mean), or {"thermal": Template(period_s=86400.0)} with the TOD of a
        thermometer in DetectorData.templates["thermal"]. See
        :class:`Template` for the amplitudes (per detector, common, summing
        to zero, or per period), and the documentation for the common part
        of sky templates with calibration. The amplitudes are in
        MapResult.templates.
    template_covariance : bool
        Also compute the covariance of the amplitudes per detector and common
        (MapResult.template_covariance), marginalized over the maps and the
        amplitudes per period: one more PCG solve per amplitude (with
        calibration, after the last iteration). False (default).
    """
    coordinates = _coordinates(coordinates, "make_maps: coordinates")
    sky = None if sky_model is None else _model(sky_model, nside, "sky_model")
    tmpls = dict(templates or {})
    if any(not isinstance(t, Template) for t in tmpls.values()):
        raise TypeError("templates must be {name: pysanepic.Template}")
    skies = {k: _model(t.sky, nside, f"templates[{k!r}].sky") for k, t in tmpls.items() if t.sky is not None}
    for k, x in skies.items():
        if not np.iscomplexobj(x) and not tmpls[k].sum_zero and not tmpls[k].fixed:
            raise ValueError(f"templates[{k!r}].sky as maps needs sum_zero=True: the common part of its amplitudes "
                             "is the map itself (pass alm to fit it)")
    params = GLSParameters() if params is None else replace(params)  # checked again: its fields can be reassigned
    if params.stokes == "QU" and (calibration is not None or sky is not None):
        raise ValueError("GLSParameters(stokes='QU') is not implemented with calibration or sky_model")
    gaps = params.gaps
    ecm = calibration is not None and calibration.method == "ecm"
    if ecm and not gaps.refill_iterations:
        raise ValueError("CalibrationParameters(method='ecm') needs Gaps.refill_iterations")
    if gaps.refill_iterations:
        if (calibration is not None and not ecm) or sky is not None or tmpls:
            raise ValueError("Gaps.refill_iterations is not implemented with sky_model, templates or calibration "
                             "other than CalibrationParameters(method='ecm')")
        return _make_maps_refill(data, nside, coordinates, params, comm, nthreads, verbose, calibration)
    if gaps.unknowns is None and gaps.fill.startswith("conditional") and sky is None:
        raise ValueError(f"Gaps(unknowns=None, fill={gaps.fill!r}) needs make_maps' sky_model (subtracted before "
                         "the fill; pass a zero model for noise-only TOD) or refill_iterations")
    if calibration is None and sky is None and not tmpls:
        res = _make_maps(data, nside, coordinates, params, comm, nthreads, verbose).result()
        res.solve_iterations = [res.iterations]
        return res
    data = list(data)
    dets = [d for x in data for d in (x.detectors if isinstance(x, DetectorGroup) else [x])]
    alm = [k for k, x in [("sky_model", sky), *((f"templates[{k!r}].sky", b) for k, b in skies.items())]
           if x is not None and np.iscomplexobj(x)]
    if alm and any(d.pointing.pix is not None for d in dets):
        raise ValueError(f"{', '.join(alm)} as alm are interpolated at the pointing: they need Pointing angles "
                         "(theta, phi), not pixels (or pass them as maps)")
    if calibration is not None and any(d.dipole is None for d in dets):
        raise ValueError("calibration needs DetectorData.dipole")
    bw = params.binned_weights
    if sky is not None and isinstance(bw, dict):  # checked on every rank before the collective GLS
        missing = sorted({str(d.name) for d in dets if d.name not in bw})
        if comm is not None:
            missing = sorted(set().union(*comm.allgather(missing)))
        if missing:
            raise ValueError(f"GLSParameters.binned_weights has no weight for the detectors {missing} (DetectorData.name)")
    amplitudes = _Amplitudes.build(tmpls, calibration, dets, comm)
    fitted = {k: t for k, t in tmpls.items() if not t.fixed}
    mask_gain = _mask(None if calibration is None else calibration.mask, nside, "CalibrationParameters.mask")
    # a template without a mask has that of the gains; equal masks are one array (and one test per sample)
    masks = {k: mask_gain if t.mask is None else _mask(t.mask, nside, f"templates[{k!r}].mask")
             for k, t in fitted.items()}
    distinct = [] if mask_gain is None else [mask_gain]
    for k, mk in masks.items():
        same = None if mk is None else next((u for u in distinct if u is mk or np.array_equal(u, mk)), None)
        if mk is not None and same is None:
            distinct.append(mk)
        masks[k] = mk if same is None else same
    if calibration is not None and any(mk is not mask_gain for mk in masks.values()):
        warnings.warn("templates with a mask different from that of the gains: their samples are calibrated with "
                      "the gains of the previous iteration and the calibration converges slower (see "
                      "CalibrationParameters.mask)", stacklevel=2)
    fit = _Fit(calibration=calibration, sky=sky, templates=tmpls, skies=skies, amplitudes=amplitudes,
               mask_gain=mask_gain, masks=masks,
               cache={} if calibration is not None and calibration.cache_model else None)
    n_cal = 0
    n_iter = 1 if calibration is None else calibration.n_iter
    loose = calibration is not None and calibration.tol is not None
    final_tol = params.tol
    dg = None  # max |dg| of the previous iteration
    for _ in range(n_iter):
        # CalibrationParameters.tol until the corrections are small, and never in the last iteration:
        # a loose solve can stop with dg ~ 0 (a warm start within its tolerance), not a converged calibration
        fit.tol = None
        if loose and n_cal < n_iter - 1:
            tol = calibration.tol
            if tol == "adaptive":
                tol = 1e-6 if dg is None else calibration.tol_factor * dg**2
            fit.tol = tol if tol > final_tol else None
        sol = None  # the TOD of the sky model of the previous iteration, freed before the new one
        sol = _make_maps(data, nside, coordinates, params, comm, nthreads, verbose, fit)
        n_cal += 1
        if calibration is not None:
            dg = amplitudes.dg_max if comm is None else max(comm.allgather(amplitudes.dg_max))
            # small corrections hardly change b: with its norm, the warm start of the next solve costs no product
            fit.bb = sol.info["bb"] if dg < 1e-2 else None
            if verbose and (comm is None or comm.rank == 0):
                tol = "" if fit.tol is None else f" (PCG tol {fit.tol:g})"
                print(f"calibration iteration {n_cal}{tol}: max |dg| = {dg:.3e}")
            if calibration.gain_tol is not None and dg < calibration.gain_tol:
                if fit.tol is None:
                    break
                loose = False  # converged at the loose tolerance: the next iterations at GLSParameters.tol
            if n_cal == 1 and calibration.n_iter > 1:
                _mask_unsolved_pol(fit, sol, verbose and (comm is None or comm.rank == 0))
    # samples may have been left out of the fits by a mask: the maps are then those of one more solve
    refit = fit.mask_gain is not None or any(m is not None for m in fit.masks.values())
    res = None if refit else sol.result()
    sol = cov = None
    if template_covariance and amplitudes.index:
        p = params
        if calibration is not None and calibration.covariance_fixed_gains and fit.no_gains is not None:
            fit.gls.set_templates(*fit.no_gains)  # collective
        cov = {"labels": amplitudes.labels, "matrix": fit.gls.shared_covariance(tol=p.covariance_tol, maxiter=p.maxiter, verbose=verbose)}
    if refit:
        fit.fit, fit.gls, fit.flags0 = False, None, None  # other flags: a new GLS
        res = _make_maps(data, nside, coordinates, params, comm, nthreads, verbose, fit).result()
    res.solve_iterations = [res.iterations]
    res.templates = amplitudes.result_templates()
    res.template_covariance = cov
    res.calibration_iterations = None if calibration is None else n_cal
    res.calibration = calibration
    res.template_definitions = tmpls or None
    return res


_ECM_EXTRA_TOL = 1e-3  # of GLSParameters.tol: the PCG of the refills done only for the gains to converge
_REFILL_STALL_PASSES, _REFILL_STALL_FACTOR = 20, 2.0  # refill_tol: stagnation rule, as the C++ -Y


def _make_maps_refill(data, nside, coordinates, params, comm, nthreads, verbose, calibration=None):
    """make_maps with Gaps.refill_iterations: a first solve with the
    conditional fills from the TOD (m' = 0, or Gaps.first_guess) and their
    unknowns, then up to refill_iterations solves with them filled from the
    TOD minus the sky of the previous maps, without unknowns, each starting
    from the previous solution; with refill_tol, each of these stops at that
    fraction of its starting residual, and the last one is the first whose
    residual after one PCG iteration is <= tol, or, after more than
    _REFILL_STALL_PASSES (20) refills, is not _REFILL_STALL_FACTOR (2) times
    below that of 20 refills earlier (stagnation). From the second refill,
    the GLS of the previous one is reused (the same chunks and pixels), with
    the noise weights of this one. With Gaps.refill_acceleration, the maps,
    the start of the PCG and the gains of each refill are combined with those
    of the previous ones (_Acceleration).

    With `calibration` (method "ecm"), the refills stop only if also the
    gains have converged (CalibrationParameters.gain_tol). Each solve uses the TOD calibrated
    with the current gains g' (D subtracted) and N^-1 weighted by g'^2, and
    comes after the fit of the gains on the previous maps, with their filled
    data (_ecm_gains): the gains returned are those of the last maps. Before
    the first fit, an E step with the first maps and g = 1."""
    data = list(data)
    gaps = params.gaps
    root = comm is None or comm.rank == 0
    ecm = calibration is not None
    if ecm:
        if any(isinstance(d, DetectorGroup) for d in data):
            raise ValueError("CalibrationParameters(method='ecm') is not implemented with DetectorGroup")
        if any(d.dipole is None for d in data):
            raise ValueError("calibration needs DetectorData.dipole")
        if any(d.flags is not None and d.flags.any() for d in data) and not (
                gaps.unknowns == "offset" and gaps.fill == "conditional_mean"):
            raise ValueError("CalibrationParameters(method='ecm') with flagged samples needs "
                             "Gaps(unknowns='offset', fill='conditional_mean')")
    guess = _first_guess(gaps.first_guess, nside, 1 if params.stokes == "I" else 3)
    gains = [1.0] * len(data)
    # the GLS of the refills (not reused with a DetectorGroup) and, for "ecm" only, the filled chunks of the last solve
    state = {"tod": None, "spans": None} if ecm else None if any(isinstance(d, DetectorGroup) for d in data) else {}

    def solve(**kw):
        if ecm:
            state["tod"] = None  # freed before the new ones
        dets = (_ecm_data(d, g) for d, g in zip(data, gains)) if ecm else data  # one calibrated TOD at a time
        return _make_maps(dets, nside, coordinates, params, comm, nthreads, verbose, state=state, **kw)

    def fit_gains(res):
        nonlocal gains
        gains, lam = _ecm_gains(data, gains, state["tod"], state["spans"], res.maps, nside, coordinates, params,
                                comm, nthreads, calibration.lambda_step)
        if verbose and root:
            print("gains: " + " ".join(f"{g:.9f}" for g in gains[:8]) + (" ..." if len(gains) > 8 else "")
                  + (f", lambda - 1 = {lam - 1:.3e}" if calibration.lambda_step else ""), flush=True)
        return lam

    sol = solve(first_guess=guess)
    res, x, info = sol.result(), sol.m, sol.info
    acceleration = _Acceleration(gaps.refill_acceleration, comm) if gaps.refill_acceleration else None
    gls = None  # that of the last refill
    used = gains  # those of the last solve
    stalled, change, changes = False, np.inf, []  # changes: of the gains, in the refills with the residual <= tol
    fitted, pcg = False, None
    gain_tol = calibration.gain_tol if ecm and calibration.gain_tol is not None else 0.1 * np.sqrt(params.tol)
    sol = None
    counts, fills, bb = [res.iterations], [res.fill_iterations], info["bb"]
    lam = 1.0
    if ecm:  # the E step with the first maps and g = 1
        state["tod"] = None
        prior = np.where(res.maps == hp.UNSEEN, 0.0, res.maps)
        state["tod"], state["spans"] = _filled_chunks(data, nside, coordinates, params, comm, nthreads, prior)
    first = []  # with refill_tol, the residual after one PCG iteration of each refill
    for k in range(gaps.refill_iterations):
        if ecm and not fitted:
            lam = fit_gains(res)
        fitted = False
        prev = np.where(res.maps == hp.UNSEEN, 0.0, res.maps) / lam
        if lam != 1.0:
            x = x / lam
        if acceleration is not None and gls is not None:  # not the first solve: it has other unknowns
            mixed = acceleration.step(gls, x, gains)
            if mixed is not None:
                x, gains = mixed
                prev = gls._freeze(gls._healpix(x, nside, 0.0))
        gls = None
        used = gains
        sol = solve(refill_maps=prev, x0=x, bb=bb, pcg=pcg)
        new, x, info, gls = sol.result(), sol.m, sol.info, sol.gls
        sol = None
        counts.append(new.iterations)
        fills.append(new.fill_iterations)
        if verbose and root:
            seen = (new.maps != hp.UNSEEN) & (res.maps != hp.UNSEEN)
            change = [np.sqrt(np.mean((a[s] - b[s]) ** 2)) if s.any() else 0.0
                      for a, b, s in zip(new.maps, res.maps, seen)]
            print(f"refill {k + 1}: {new.iterations} PCG iterations, rms change of the maps "
                  + " / ".join(f"{c:.3e}" for c in change))
        res = new
        start = new.residuals[min(1, len(new.residuals) - 1)]  # after one PCG iteration
        change = 0.0
        if ecm and start <= params.tol:
            # this residual hardly depends on the gain common to all the detectors: also the gains must have
            # converged. If not, more refills, with a PCG beyond tol (it would leave the maps as they are),
            # and a limit to its iterations, as it may be out of reach
            lam, fitted = fit_gains(new), True
            change = max((abs(g / u - 1) for g, u in zip(gains, used)), default=0.0)
            change = change if comm is None else max(comm.allgather(change))
            if verbose and root:
                print(f"refill {k + 1}: largest relative change of the gains {change:.3e} (gain_tol {gain_tol:.1e})")
            if gaps.refill_tol:
                pcg = (_ECM_EXTRA_TOL * params.tol, 10 * max(counts[1:]))
        if gaps.refill_tol and start <= params.tol and change <= gain_tol:
            if verbose and root:
                print(f"refill {k + 1}: residual {start:.3e} "
                      f"after one PCG iteration <= tol: the last one")
            break
        if gaps.refill_tol:
            # with the residual <= tol, only the gains are still converging: the same rule on their change
            what, values = ("residual", first) if start > params.tol else ("change of the gains", changes)
            values.append(start if start > params.tol else change)
            n = _REFILL_STALL_PASSES
            if len(values) > n and values[-1] > values[-1 - n] / _REFILL_STALL_FACTOR:  # the same rule as the C++ -Y
                stalled = True
                res.converged = False  # even if the PCG of this refill reached tol
                if verbose and root:
                    after = " after one PCG iteration" if what == "residual" else ""
                    print(f"refill {k + 1}: {what} {values[-1]:.3e}{after} not {_REFILL_STALL_FACTOR:g} times below "
                          f"that of {n} refills earlier ({values[-1 - n]:.3e}): the last one, not converged")
                break
    res.solve_iterations = counts
    res.fill_iterations = max(fills)
    if ecm:
        # not only the PCG of the last refill: the maps and the gains no longer change
        start = res.residuals[min(1, len(res.residuals) - 1)]
        res.converged = bool(not stalled and res.residuals[-1] <= params.tol and start <= params.tol and change <= gain_tol)
        res.gains = [np.array([g]) for g in used]
        res.calibration = calibration
        res.calibration_iterations = len(counts) - 1
    return res


class _Acceleration:
    """Anderson acceleration of the refills (Gaps.refill_acceleration).

    A refill (with the fit of the gains that follows) is a fixed-point
    iteration u -> F(u) of u = (maps of the fills, gains). The next u is F(u)
    minus the combination of the differences of the last `depth` F(u) for
    which the same combination of those of f = F(u) - u is the closest to f,
    which leaves the fixed point unchanged. If the norm of f doubles, the
    previous refills are forgotten. Each process keeps its share of the
    pixels (gls.lo to gls.hi) and its gains."""

    def __init__(self, depth, comm):
        self.depth, self.comm = depth, comm
        self.u = self.last = None  # the u of the last refill, its (F(u), f)
        self.diffs = []  # the differences of (F(u), f) between consecutive refills
        self.norm = np.inf

    def _sum(self, a):
        return a if self.comm is None else self.comm.allreduce(a)

    def step(self, gls, x, gains):
        """The next (maps, gains) after a refill that gave the solution x and
        `gains`, or None: those themselves. Collective with MPI."""
        new = (x[:, gls.lo : gls.hi].copy(), np.array(gains, dtype=float))
        if self._sum(int(self.u is None or self.u[0].shape != new[0].shape)) > 0:
            self.u, self.last, self.diffs, self.norm = new, None, [], np.inf
            return None
        # a relative change of the gains counts as the same one of the maps
        total = self._sum(np.array([np.vdot(new[0], new[0]), len(gains)]))
        scale = total[0] / total[1]

        def dots(pairs):
            return self._sum(np.array([np.vdot(a[0], b[0]) + scale * np.dot(a[1], b[1]) for a, b in pairs]))

        f = tuple(a - b for a, b in zip(new, self.u))
        norm = np.sqrt(dots([(f, f)])[0])
        if norm > 2 * self.norm:
            self.last, self.diffs = None, []
        self.norm = norm
        if self.last is not None:
            self.diffs.append(tuple(tuple(a - b for a, b in zip(p, q)) for p, q in zip((new, f), self.last)))
            self.diffs = self.diffs[-self.depth :]
        self.last, self.u = (new, f), new
        n = len(self.diffs)
        if n == 0 or norm == 0:
            return None
        df = [d[1] for d in self.diffs]
        d = dots([(a, b) for a in df for b in [*df, f]]).reshape(n, n + 1)
        s = np.diag(d).copy()
        s = np.where(s > 0, 1 / np.sqrt(np.where(s > 0, s, 1.0)), 0.0)
        c = s * np.linalg.lstsq(d[:, :n] * np.outer(s, s), d[:, n] * s, rcond=1e-10)[0]
        if self.comm is not None:
            c = self.comm.bcast(c)  # the same on every process, to the last digit
        self.u = tuple(a - sum(ci * dF[i] for ci, (dF, _) in zip(c, self.diffs)) for i, a in enumerate(new))
        return gls.full(self.u[0]), [float(g) for g in self.u[1]]


def _first_guess(maps, nside, npol):
    """Gaps.first_guess as (npol, npix) maps, 0 where unseen (or None)."""
    if maps is None:
        return None
    guess = np.atleast_2d(np.asarray(maps, dtype=float))
    if guess.ndim != 2 or guess.shape[1] != 12 * nside * nside or guess.shape[0] not in (1, npol):
        raise ValueError(f"Gaps.first_guess must be (npix,) or ({npol}, npix) maps at nside {nside}")
    guess = np.where(guess == hp.UNSEEN, 0.0, guess)
    if guess.shape[0] < npol:
        guess = np.concatenate([guess, np.zeros((npol - 1, guess.shape[1]))])
    return guess


class _ScaledNoise:
    """A noise model with its inverse PSD multiplied by `factor` (the g^2 of
    CalibrationParameters "ecm": the noise of the TOD calibrated by 1 / g)."""

    def __init__(self, noise, factor):
        self.noise, self.factor = noise, factor

    def weights(self, ns, fs):
        return self.noise.weights(ns, fs) * self.factor


def _ecm_data(d, g):
    """DetectorData d calibrated with the gain g, the dipole subtracted: d.tod / g - D, noise weights g^2 N^-1."""
    return dataclasses.replace(d, tod=d.tod / g - d.dipole, noise=_ScaledNoise(d.noise, g * g), dipole=None)


def _filled_chunks(data, nside, coordinates, params, comm, nthreads, prior):
    """The E step of CalibrationParameters "ecm" after the first solve: the
    TOD of the chunks of `data` (gains 1, D subtracted) with the margins and
    flagged samples filled from the TOD minus P prior, without a GLS;
    returns (chunk TODs, spans)."""
    chunks = _ChunkBuilder(nside, coordinates, params, comm, resolve_nthreads(nthreads), None, prior, layout=False)
    for j, d in chunks.items(_ecm_data(d, 1.0) for d in data):
        chunks.add_item(j, d)
    return chunks.tod, chunks.spans


def _ecm_gains(data, gains, tods, spans, maps, nside, coordinates, params, comm, nthreads, lambda_step):
    """The CM steps of the gains of CalibrationParameters "ecm": with Y the
    filled data (the chunks `tods` of the TOD calibrated with `gains`, times
    the gain, plus the dipole where observed: y there, the noise estimate in
    the gaps), s = P m + D where observed and 0 in the gaps, and N^-1 of each
    DetectorData: g = s^T N^-1 Y / s^T N^-1 s for each one, then, with
    lambda_step, lambda = sum g (D^T N^-1 Y - g D^T N^-1 P m) / sum g^2 D^T
    N^-1 D over all detectors and MPI processes. Returns (lambda g, lambda),
    lambda = 1 without lambda_step. The products are those of the GLS: on
    the FFT grid of each chunk, the samples past it 0."""
    nthreads = resolve_nthreads(nthreads)
    m = np.where(maps == hp.UNSEEN, 0.0, maps)
    by_det = {}
    for k, (j, a, b) in enumerate(spans):
        by_det.setdefault(j, []).append((k, a, b))
    new, sums = [], np.zeros(2)  # lambda: numerator, denominator
    weights = {}
    for j, d in enumerate(data):
        g, fs = gains[j], d.sampling_rate_hz
        pad_s = int(round(params.pad_s * fs))
        pix, angle, _ = _pixels_and_angles(d, nside, coordinates, nthreads)
        pm = _project_maps(m, pix, angle, d.pol_efficiency, nthreads)
        del pix, angle
        sy = ss = oy = opm = oo = 0.0
        for k, a, b in by_det.get(j, []):
            z = np.asarray(tods[k], dtype=float)  # a _GapFilledTOD without margins
            n = b - a + 2 * pad_s
            nfft = fast_fft_length(n)
            key = (nfft, fs, d.noise)
            if key not in weights:
                w = d.noise.weights(nfft, fs) / nfft  # irfft(rfft(.) w) as in the GLS
                w[1 : (nfft + 1) // 2] *= 2  # the negative frequencies
                weights[key] = w
            w = weights[key]
            obs = np.zeros(n, bool)
            obs[pad_s : pad_s + b - a] = True if d.flags is None else ~d.flags[a:b]
            o = np.zeros(n)
            o[obs] = d.dipole[a:b][obs[pad_s : pad_s + b - a]]
            p = np.zeros(n)
            p[obs] = pm[a:b][obs[pad_s : pad_s + b - a]]
            fy = np.fft.rfft(g * (z + o), nfft)
            fp, fo = np.fft.rfft(p, nfft), np.fft.rfft(o, nfft)
            fs_ = fp + fo

            def dot(u, v):
                return float(np.sum(w * (u.real * v.real + u.imag * v.imag)))

            sy += dot(fs_, fy)
            ss += dot(fs_, fs_)
            oy += dot(fo, fy)
            opm += dot(fo, fp)
            oo += dot(fo, fo)
        gj = sy / ss if ss > 0 else g
        new.append(gj)
        sums += (gj * (oy - gj * opm), gj * gj * oo)
    if not lambda_step:
        return new, 1.0
    if comm is not None:
        sums = comm.allreduce(sums)
    lam = sums[0] / sums[1] if sums[1] > 0 else 1.0
    return [lam * g for g in new], lam


class _Amplitudes:
    """The fitted amplitudes of make_maps:

    - the gains (calibration), one per DetectorData and gain period;
    - the shared amplitudes of the templates with period_s None, one per
      template and detector name (or one per template with common), the same
      on every MPI process; `labels` [(name, detector name or None)];
    - the local amplitudes of the templates with period_s, one per
      DetectorData and period.

    The DetectorData are those of make_maps, in the same order (groups
    expanded): `j` is the position of one among them. The current values are
    read by _TODModel; in each pass of the GLS, the labels of the local
    amplitudes (gains first) are assigned DetectorData by DetectorData
    (start_pass, add), with the priors linearized around the current values,
    and a solve updates them (update)."""

    def __init__(self, templates, calibration, labels, shared=None, prior=None, groups=(), local=None, gains=None):
        self.templates = templates  # name -> Template
        self.calibration = calibration
        self.labels = labels
        self.index = {x: i for i, x in enumerate(labels)}
        self.shared = np.zeros(len(labels)) if shared is None else shared
        self.prior = prior  # (precision, mean) of the shared amplitudes (2, n), or None
        self.groups = list(groups)  # shared amplitudes summing to zero
        # name -> amplitudes per period, one array per DetectorData (None: zeros)
        self.local = {k: None for k, t in templates.items() if t.period_s is not None} if local is None else local
        self.gains = gains  # one array per DetectorData (None: ones)
        self.dg_max = 0.0  # largest |dg| of the last update on this rank
        self._pass = None

    @classmethod
    def build(cls, templates, calibration, dets, comm):
        """The amplitudes of make_maps for `templates` and `calibration`, all 0
        (gains 1), with the shared labels of the detectors `dets` of all the
        MPI processes; the priors are checked."""
        fitted = {k: t for k, t in templates.items() if not t.fixed}
        per_det = [k for k, t in fitted.items() if t.period_s is None and not t.common]
        if per_det and any(d.name is None for d in dets):
            raise ValueError(f"templates {per_det} have one amplitude per detector: they need DetectorData.name")

        def has(k, d):
            return templates[k].sky is not None or k in (d.templates or {})

        names = {k: sorted({d.name for d in dets if has(k, d)}) for k in per_det}
        if comm is not None:
            names = {k: sorted(set().union(*comm.allgather(v))) for k, v in names.items()}
        labels = [(k, n) for k, t in fitted.items() if t.period_s is None for n in names.get(k, [None])]
        index = {x: i for i, x in enumerate(labels)}
        # the priors: (precision, mean) of the shared amplitudes; those of the local ones checked here
        prior = None
        if any(fitted[k].prior is not None for k, _ in labels):
            prior = np.array([(0.0, 0.0) if fitted[k].prior is None else fitted[k].prior._terms(n, 0.0, f"templates[{k!r}].prior")
                              for k, n in labels]).T
        for k, t in fitted.items():
            if t.period_s is not None and t.prior is not None:
                for d in dets:
                    if has(k, d):
                        t.prior._terms(d.name, 0.0, f"templates[{k!r}].prior")
        if calibration is not None and calibration.prior is not None:
            for d in dets:
                calibration.prior._terms(d.name, 1.0, "CalibrationParameters.prior")
        groups = [[index[k, n] for n in names[k]] for k in per_det if templates[k].sum_zero]
        return cls(templates, calibration, labels, prior=prior, groups=groups)

    @classmethod
    def from_result(cls, result):
        """The final amplitudes of a MapResult of make_maps."""
        templates = dict(result.template_definitions or {})
        amps = result.templates or {}
        labels, shared = [], []
        for k, t in templates.items():
            if t.fixed or t.period_s is not None or k not in amps:
                continue
            a = amps[k] if t.common else None
            for n, v in ([(None, a)] if t.common else amps[k].items()):
                labels.append((k, n))
                shared.append(v)
        local = {k: amps.get(k) for k, t in templates.items() if t.period_s is not None}
        gains = result.gains if result.calibration is not None else None
        return cls(templates, result.calibration, labels, np.array(shared, dtype=float), local=local, gains=gains)

    @property
    def count(self):
        """The number of DetectorData of the gains or amplitudes per period, or None."""
        if self.calibration is not None and self.gains is not None:
            return len(self.gains)
        return next((len(v) for v in self.local.values() if v is not None), None)

    # the current values

    def gain(self, d, j):
        """(gains, period of each sample) of DetectorData d at j, or None without calibration."""
        if self.calibration is None:
            return None
        p = _periods(len(d.tod), d.sampling_rate_hz, self.calibration.gain_period_s)
        return (np.ones(p[-1] + 1) if self.gains is None else self.gains[j]), p

    def shared_label(self, k, d):
        """The label of the shared amplitude of template k for d, or None."""
        return self.index.get((k, None if self.templates[k].common else d.name))

    def shared_value(self, k, d):
        """The shared amplitude of template k for d, or None."""
        i = self.shared_label(k, d)
        return None if i is None else float(self.shared[i])

    def local_value(self, k, d, j):
        """(amplitudes, period of each sample) of template k for d at j (empty: no amplitudes)."""
        p = _periods(len(d.tod), d.sampling_rate_hz, self.templates[k].period_s)
        amps = self.local[k]
        return (np.zeros(p[-1] + 1) if amps is None else amps[j]), p

    # a pass of the GLS

    def start_pass(self, fit):
        """A new pass: labels from 0; with `fit` False the amplitudes are fixed (no priors, no update)."""
        cal = self.calibration
        priors = fit and ((cal is not None and cal.prior is not None)
                          or any(self.templates[k].prior is not None for k in self.local))
        # gains and (current amplitudes, first label) of each DetectorData; (precision, mean) of the
        # local amplitudes in the order of their labels, with a prior on some of them
        self._pass = SimpleNamespace(fit=fit, nlab=0, gains=[], offsets=[], local={k: [] for k in self.local},
                                     priors=[] if priors else None)

    def add(self, d, gain, local):
        """The labels of the local amplitudes of DetectorData d in this pass,
        in the order of `data`: (labels of the gains or None, {name: labels});
        `gain` from gain(), `local` {name: local_value()} of the templates of d."""
        ps, cal = self._pass, self.calibration
        gain_labels, labels = None, {}
        if gain is not None:
            ps.offsets.append(ps.nlab)
            ps.nlab += gain[0].size
            ps.gains.append(gain[0])
            gain_labels = ps.offsets[-1] + gain[1]
            if ps.priors is not None:
                prec, g0 = (0.0, 1.0) if cal.prior is None else cal.prior._terms(d.name, 1.0, "CalibrationParameters.prior")
                # g (1 + dg) ~ N(g0, 1 / prec): dg ~ N((g0 - g) / g, 1 / (prec g^2))
                ps.priors.append((prec * gain[0]**2, (g0 - gain[0]) / gain[0]))
        for k, amps in ps.local.items():
            if k not in local:
                amps.append((np.zeros(0), ps.nlab))
                continue
            amp, p = local[k]
            amps.append((amp, ps.nlab))
            if ps.priors is not None:
                tp = self.templates[k].prior
                prec, a0 = (0.0, 0.0) if tp is None else tp._terms(d.name, 0.0, f"templates[{k!r}].prior")
                ps.priors.append((np.full(amp.size, prec), a0 - amp))  # on a + da
            labels[k] = ps.nlab + p
            ps.nlab += amp.size
        return gain_labels, labels

    def gls_priors(self):
        """(prior of the local amplitudes, prior of the shared ones) of this
        pass for GLS: (precision, mean of the correction), or None."""
        ps = self._pass
        local = None if not ps.priors else tuple(np.concatenate(x) for x in zip(*ps.priors))
        shared = None if not ps.fit or self.prior is None else (self.prior[0], self.prior[1] - self.shared)
        return local, shared

    def update(self, info):
        """After the solve of this pass: g (1 + dg), a + da and A + dA from
        info["amplitudes"] and info["shared_amplitudes"] (or None: fixed
        amplitudes, the gains of the pass are kept)."""
        ps = self._pass
        gains = ps.gains
        if info is not None:
            if self.calibration is not None:
                dg = [info["amplitudes"][o : o + g.size] for g, o in zip(gains, ps.offsets)]
                self.dg_max = max((float(np.abs(x).max()) for x in dg if x.size), default=0.0)
                gains = [g * (1 + x) for g, x in zip(gains, dg)]
            for k, amps in ps.local.items():
                self.local[k] = [a + info["amplitudes"][o : o + a.size] for a, o in amps]
            if self.index:
                self.shared = self.shared + info["shared_amplitudes"]
        self.gains = gains if self.calibration is not None else None

    def result_templates(self):
        """MapResult.templates: name -> one array per DetectorData (period_s),
        a number (common) or {detector name: amplitude}; None without templates."""
        out = {}
        for k, t in self.templates.items():
            if t.fixed:
                continue
            if t.period_s is not None:
                out[k] = self.local[k]
            elif t.common:
                out[k] = float(self.shared[self.index[k, None]])
            else:
                out[k] = {n: float(self.shared[i]) for (kk, n), i in self.index.items() if kk == k}
        return out or None


@dataclass
class _Fit:
    """What _make_maps fits besides the maps, and the current estimates."""

    calibration: "CalibrationParameters | None"  # None: no gains (and no dipole)
    sky: np.ndarray | None  # sky model (maps or alm), subtracted and put back
    templates: dict  # name -> Template
    skies: dict  # name -> map or alm of the templates given as a sky signal
    amplitudes: "_Amplitudes"  # the gains and the amplitudes of the templates: current values, labels, priors
    mask_gain: np.ndarray | None
    masks: dict  # name -> mask of the template, or None
    residual: np.ndarray | None = None  # maps minus sky model of the previous iteration
    x0: np.ndarray | None = None  # the GLS solution of the previous iteration: the start of the next one
    flags0: np.ndarray | None = None  # its unknowns of the flagged samples (this rank), for the reused GLS
    flagged: list | None = None  # the same by sample (_flag_values), for a new GLS with more flagged samples
    bb: float | None = None  # norm(b)^2 of the previous solve, for the residuals of the next one of the same GLS (GLS.solve)
    gls: "GLS | None" = None  # the GLS of the fit iterations, reused (same pixels and flags)
    cache: dict | None = None  # with cache_model: DetectorData index -> (sky model TOD, sky template TODs)
    no_gains: tuple | None = None  # the templates and priors of the GLS but the gain templates (covariance_fixed_gains)
    fit: bool = True  # False: final maps with gains and amplitudes fixed
    tol: float | None = None  # PCG tolerance of the next fit iteration (CalibrationParameters.tol), None: GLSParameters.tol

    @property
    def alm(self):
        """Some model is alm: the samples need (theta, phi)."""
        return any(x is not None and np.iscomplexobj(x) for x in (self.sky, *self.skies.values()))


def _model(x, nside, name):
    """A sky model or template as (ncomp, n): HEALPix maps (real, (npix,) or
    (ncomp, npix)) or alm (complex, (nalm,) or (ncomp, nalm), healpy order,
    mmax = lmax); ncomp is 1 (I) or 3 (I/Q/U)."""
    if isinstance(x, dict):
        raise ValueError(f"{name}: one array (sum the components)")
    x = np.atleast_2d(np.asarray(x))
    if np.iscomplexobj(x):
        lmax = (int(np.sqrt(8 * x.shape[1] + 1)) - 3) // 2
        if (lmax + 1) * (lmax + 2) // 2 != x.shape[1]:
            raise ValueError(f"{name}: alm must have (lmax+1)(lmax+2)/2 coefficients (mmax = lmax)")
    elif x.shape[1] != 12 * nside * nside:
        raise ValueError(f"{name}: maps must have 12 nside^2 = {12 * nside * nside} pixels (alm: complex)")
    if x.shape[0] not in (1, 3):
        raise ValueError(f"{name}: I or I/Q/U, not {x.shape[0]} components")
    return x


def _mask(mask, nside, name):
    """A mask of a fit as an array, checked, or None (also for a mask using
    every pixel)."""
    if mask is None:
        return None
    mask = np.asarray(mask)
    if mask.shape != (12 * nside * nside,):
        raise ValueError(f"{name} must have 12 nside^2 = {12 * nside * nside} pixels")
    return None if np.all(mask != 0) else mask


def _mask_unsolved_pol(fit, sol, verbose):
    """After the first calibration iteration: the samples in pixels whose Q/U
    are not solved are out of every fit (their templates are 0, see
    GLS.set_templates) but in the maps, calibrated with the gains of the
    previous iteration, which slows the iterations down as a mask of the gains
    alone. Leave those pixels out of every mask: the samples are flagged in the
    next iterations (a new GLS) and back in the final maps. The mask of the
    solved components of the GLS is full on every rank, so all of them take
    the same decision. `sol`: the _Solution of that iteration."""
    gls, npix = sol.gls, 12 * sol.nside * sol.nside
    if gls.npol == 1:
        return
    solved = gls._gathered_mask()[:, :npix]  # labels beyond the map: virtual pixels
    out = np.zeros(npix, bool)
    out[: solved.shape[1]] = solved[0] & ~solved[1]  # I is solved in every pixel hit
    if not out.any():
        return
    if verbose:
        print(f"calibration: samples in {out.sum()} pixels without Q/U flagged in the next iterations")
    keep, new = ~out, {}

    def cut(m):  # equal masks stay one array
        if m is None:
            return keep
        if id(m) not in new:
            new[id(m)] = (m != 0) & keep
        return new[id(m)]

    fit.mask_gain = cut(fit.mask_gain)
    fit.masks = {k: cut(m) for k, m in fit.masks.items()}
    fit.flagged = _flag_values(gls, sol.info["flags"])
    fit.gls = fit.flags0 = None


def _flag_values(gls, flags):
    """The unknowns `flags` of the flagged samples of `gls` by sample, per chunk
    (samples, chunk length, values): the start of those of the next GLS (_start)."""
    values = []
    for ip in gls.ip:
        t = np.flatnonzero(ip >= gls.nobs).astype(np.int32) if gls.nflag else np.zeros(0, np.int32)
        values.append((t, ip.size, flags[ip[t] - gls.nobs]))
    return values


def _start(fit, gls, npix):
    """(x0, flags0): the start of the solve of `gls`, a new GLS, from the
    solution of the previous calibration iteration (None: 0). In the fits, the
    map also if the last pixel hit is another one (pixels now left out); the
    flagged samples from their values in fit.flagged, if the chunks are the
    same (0 for the samples flagged now: the unknown, with their TOD taken as
    0, is minus the noise expected from the other samples, mostly white)."""
    x0, flags0 = fit.x0, None
    if x0 is not None and x0.shape[0] != gls.ncomp:
        x0 = None
    elif x0 is not None and x0.shape[1] != gls.nobs:
        # not the virtual pixels, whose labels may have changed; the final maps from 0, as
        # without calibration (it saves them ~1 iteration, and moves them within the tolerance)
        x0 = x0[:, :npix] if fit.fit else None
    old, fit.flagged = fit.flagged, None
    if old is not None and gls.nflag and [n for _, n, _ in old] == [ip.size for ip in gls.ip]:
        flags0 = np.zeros(gls.nflag)
        for ip, (t, n, v) in zip(gls.ip, old):
            x = np.zeros(n)
            x[t] = v
            now = np.flatnonzero(ip >= gls.nobs)
            flags0[ip[now] - gls.nobs] = x[now]
    return x0, flags0


def _sample(x, d, pix, angle, loc, nthreads):
    """The TOD of a sky model (from _model, or None: 0) for one DetectorData:
    maps sampled in the pixel, alm interpolated at the pointing `loc` ((n, 2)
    theta, phi in the coordinates of the maps; ducc0 synthesis_general)."""
    if x is None:
        return np.zeros(len(pix))
    if not np.iscomplexobj(x):
        return _project_maps(x, pix, angle, d.pol_efficiency, nthreads)
    return _combine(_synthesis(x, loc, nthreads), d, angle, nthreads)


def _synthesis(x, loc, nthreads):
    """(I, Q, U) of the alm x (Q, U None for T only) at loc (n, 2)."""
    lmax = (int(np.sqrt(8 * x.shape[1] + 1)) - 3) // 2
    eps = 1e-6 if x.dtype == np.complex64 else 1e-10
    i = ducc0.sht.synthesis_general(alm=x[:1], spin=0, lmax=lmax, loc=loc, epsilon=eps, nthreads=nthreads)[0]
    if x.shape[0] < 3:
        return i, None, None
    q, u = ducc0.sht.synthesis_general(alm=x[1:], spin=2, lmax=lmax, loc=loc, epsilon=eps, nthreads=nthreads)
    return i, q, u


def _combine(iqu, d, angle, nthreads):
    """I + gamma (Q cos 2a + U sin 2a) (a new array)."""
    i, q, u = iqu
    tod = np.array(i, dtype=float)
    if q is not None:
        with numba_threads(nthreads):  # one parallel pass, cos and sin from a table (numpy: ~10 serial passes)
            _add_pol(tod, q, u, np.asarray(angle, dtype=float), float(d.pol_efficiency), _TRIG_COS, _TRIG_SIN)
    return tod


def _sample_batch(fields, dets, nside, coordinates, nthreads):
    """The TODs of the sky model and templates `fields` ({key: maps, alm or
    None}) for several DetectorData, with one synthesis_general call per alm
    field for all of them; returns, per DetectorData, (pix, angle, {key: TOD}, loc)."""
    geo = [_pixels_and_angles(d, nside, coordinates, nthreads, loc=True) for d in dets]
    loc = np.concatenate([g[2] for g in geo]) if len(geo) > 1 else geo[0][2]
    bounds = np.cumsum([0] + [len(g[0]) for g in geo])
    out = [(pix, angle, {}, xy) for pix, angle, xy in geo]
    for key, x in fields.items():
        if x is None or not np.iscomplexobj(x):
            for d, (pix, angle, tods, _) in zip(dets, out):
                tods[key] = _sample(x, d, pix, angle, None, nthreads)
            continue
        i, q, u = _synthesis(x, loc, nthreads)
        for j, (d, (_, angle, tods, _)) in enumerate(zip(dets, out)):
            sl = slice(bounds[j], bounds[j + 1])
            tods[key] = _combine((i[sl], None if q is None else q[sl], None if u is None else u[sl]), d, angle, nthreads)
    return out


@dataclass
class _DetectorTOD:
    """The TOD of one DetectorData for the GLS, from _ChunkBuilder._detector_tod."""

    tod: np.ndarray  # calibrated, minus the known part of the model
    flags: np.ndarray | None  # DetectorData.flags
    sky: np.ndarray | None  # TOD of the sky model (put back in the maps)
    masked: np.ndarray | None = None  # the samples out of every fit (one unknown each)
    gain: np.ndarray | None = None  # template of the gains (T dg)
    gain_labels: np.ndarray | None = None
    templates: dict = field(default_factory=dict)  # name -> TOD of the fitted templates
    labels: dict = field(default_factory=dict)  # name -> labels of the templates with amplitudes per period


class _ChunkBuilder:
    """The chunks of the GLS of _make_maps, built one DetectorData at a time
    (add): their TOD, templates and sky model TOD at every pass, and their
    pixels, angles, noise weights and sub-pixel offsets the first time only
    (in the calibration iterations after the first, `reuse`, the GLS keeps
    them). The DetectorData are indexed by their position `j` among those
    given to make_maps (groups expanded), which picks their gains, amplitudes
    per period, cached sky model TODs and batched samples."""

    def __init__(self, nside, coordinates, params, comm, nthreads, fit, refill_maps=None, first_guess=None, layout=True):
        self.nside, self.coordinates, self.params, self.nthreads, self.fit = nside, coordinates, params, nthreads, fit
        self.gaps = params.gaps
        # the refills (Gaps.refill_iterations): the maps m' of the previous solve ((npol, npix), 0 where
        # unseen), the conditional means filled from the TOD minus P m', without unknowns
        self.refill_maps = refill_maps
        self.refilling = refill_maps is not None
        # the maps subtracted before the conditional fills: m', or Gaps.first_guess in the first solve
        # (whose fills keep their unknowns)
        self.prior_maps = refill_maps if refill_maps is not None else first_guess
        self.layout = layout  # False: the TOD of the chunks only (a reused GLS, or an E step of "ecm")
        self.spans = []  # (j, a, b) of each chunk: its DetectorData and samples (before the margins)
        self.reuse = fit is not None and fit.fit and fit.gls is not None
        self.npix = 12 * nside * nside
        self.rank, self.size = (0, 1) if comm is None else (comm.rank, comm.size)
        self.dtype = params.angle_dtype
        self.npol = 1 if params.stokes == "I" else 3
        self.model = None if fit is None else _TODModel.from_fit(fit, nthreads)  # with the current estimates
        self.cal = None if fit is None else fit.calibration
        # every pass, one entry per chunk (TOD, sky model TOD, detector name) or per template
        self.tod, self.model_tod, self.names = [], [], []
        self.templates, self.shared = [], []  # local and shared templates (chunk, values, labels)
        self.gain_ids = set()  # ids of the gain templates in `templates`
        if fit is not None:  # labels of the local amplitudes from 0
            fit.amplitudes.start_pass(fit.fit)
        self.common_modes = []
        self.fill_iterations = None  # the largest number of CG iterations of the conditional fills
        # first pass only, one entry per chunk
        self.pix, self.a2, self.gamma, self.w, self.nfft, self.polys = [], [], [], [], [], []
        self.gx, self.gy = [], []  # offsets from the pixel centers (subpixel_order >= 1)
        self.weights = {}  # chunks with the same length and noise share one array
        self.n_virtual = 0  # padding margins on this rank; labels are unique across ranks
        self.presampled = {}  # j -> (pix, angle, {None: sky model TOD, key: sky template TOD}, loc)
        self.timings = _Timings()  # seconds of the phases, for verbose
        self.warned = False  # of a noise that leaves the intensity in Q/U

    def items(self, data):
        """(j, item) of `data` (a DetectorData or a DetectorGroup, j of its
        first DetectorData); sample_batch DetectorData at a time when the alm
        models are sampled in this pass (their TODs then in `presampled`)."""
        fit, params = self.fit, self.params
        batching = fit is not None and fit.alm and params.sample_batch > 1 and not (fit.cache is not None and fit.cache)
        it, j = iter(data), 0
        while True:
            items, dets = [], []
            for d in it:
                items.append(d)
                dets += d.detectors if isinstance(d, DetectorGroup) else [d]
                if not batching or len(dets) >= params.sample_batch:
                    break
            if not items:
                return
            if batching:
                fields = {None: fit.sky, **fit.skies}
                with self.timings.phase("pointing + sky sampling (batches)"):
                    for i, r in enumerate(_sample_batch(fields, dets, self.nside, self.coordinates, self.nthreads)):
                        self.presampled[j + i] = r
            for d in items:
                yield j, d
                j += len(d.detectors) if isinstance(d, DetectorGroup) else 1

    def add_item(self, j, d):
        """The chunks of a DetectorData or a DetectorGroup with its first DetectorData at j."""
        if not isinstance(d, DetectorGroup):
            _, fills = self.add(d, j)
            self._fill([([f], None) for f in fills if f is not None])
            return
        # a group: chunks at the same times, not split at gaps (that would break
        # the alignment); one common_modes entry per chunk of time, and their
        # conditional fills together
        added = [self.add(x, j + i, split=False) for i, x in enumerate(d.detectors)]
        if self.reuse and not self.gaps._conditional:
            return
        fs = d.detectors[0].sampling_rate_hz
        U = np.array([mode.coupling for mode in d.modes], dtype=float).T  # (ndet, r)
        tasks = []
        for chunks, fills in zip(zip(*(idx for idx, _ in added)), zip(*(f for _, f in added))):
            nfft = self.fit.gls._nfft[chunks[0]] if self.reuse else self.nfft[chunks[0]]
            lam = np.array([1 / np.maximum(w, w.max() * 1e-12) for w in (mode.noise.weights(nfft, fs) for mode in d.modes)])
            if not self.reuse:
                self.common_modes.append((list(chunks), U, lam))
            if fills[0] is not None:
                tasks.append((list(fills), (U, lam)))
        self._fill(tasks)

    def _fill(self, tasks):
        """Run the conditional fills `tasks` (see gaps._run_fills) and put their chunks in the TOD."""
        if not tasks:
            return
        with self.timings.phase("conditional fills"):
            done, iterations = _run_fills(tasks, self.gaps, self.nthreads)
        for k, entry in done:
            self.tod[k] = entry
        self.fill_iterations = max(iterations, self.fill_iterations or 0)

    def add(self, d, j, split=True):
        """The chunks of DetectorData d, at position j: returns their indices
        and their conditional fills (a _Fill or None each, to run)."""
        fit, params = self.fit, self.params
        sample = fit is not None and (fit.cache is None or j not in fit.cache)
        batch = self.presampled.pop(j, None)  # from _sample_batch (GLSParameters.sample_batch > 1)
        if batch is not None:
            pix, angle, sampled, loc = batch
        else:
            # the (theta, phi) only for alm models or offsets, not to keep them otherwise
            sampled = None
            with self.timings.phase("pointing"):
                pix, angle, loc = _pixels_and_angles(d, self.nside, self.coordinates, self.nthreads,
                                                     loc=(sample and fit.alm) or params.subpixel_order > 0)
        offsets = None
        if params.subpixel_order:
            if loc is None:
                raise ValueError("GLSParameters.subpixel_order needs a Pointing with angles (theta, phi), not pixels")
            with self.timings.phase("pointing"):
                offsets = _pixel_offsets(pix, loc, self.nside, self.dtype, self.nthreads)
        with self.timings.phase("TOD model"):
            det = (_DetectorTOD(d.tod, d.flags, None) if fit is None
                   else self._detector_tod(d, j, pix, angle, loc, offsets, sample, sampled))
        gap = params.split_gap_s * d.sampling_rate_hz if split else np.inf
        if params.stokes == "QU" and split:  # the weights of HighPassNoise couple samples closer than that only
            gap = min(gap, 2 * params.pad_s * d.sampling_rate_hz)
        chunks = _chunk_bounds(len(d.tod), max(1, int(round(params.chunk_s * d.sampling_rate_hz))))
        out = det.flags if det.masked is None else det.masked if det.flags is None else det.flags | det.masked
        pieces = [piece for c in chunks for piece in _split_at_gaps(*c, out, gap)]
        first = len(self.tod)
        prior_tod = None
        if self.prior_maps is not None:
            with self.timings.phase("TOD model"):
                prior_tod = _project_maps(self.prior_maps, pix, angle, d.pol_efficiency, self.nthreads)
        with self.timings.phase("chunks"):
            fills = self._add_tod(d, det, pieces, prior_tod, joint=not split)
            self.spans += [(j, a, b) for a, b in pieces]
            if not self.reuse and self.layout:  # the GLS has pixels, angles and weights already
                self._add_layout(d, det, pix, angle, offsets, pieces)
            elif not self.layout:  # the GLS of the previous refill: new weights only
                for a, b in pieces:
                    self._add_weights(d, b - a + 2 * int(round(self.params.pad_s * d.sampling_rate_hz)))
        return list(range(first, len(self.tod))), fills

    def _detector_tod(self, d, j, pix, angle, loc, offsets, sample, sampled):
        """d = g (P m + D + S + F + sum_k a_k B_k) + n (F: the fixed templates), linearized around the
        current g, a: d / g - D - S - F - sum a B = P m_res + T dg + sum B da + n,
        T = D + S + F + sum a B + P m_res_prev."""
        fit, model, cal, nthreads = self.fit, self.model, self.cal, self.nthreads
        if not sample:
            sky_tod, cached = fit.cache[j]
            ttod = {k: t.copy() for k, t in cached.items()}  # zeroed below in the masks
        else:
            if sampled is not None:
                sky_tod = sampled.pop(None)
                ttod = sampled
            else:
                with self.timings.phase("TOD model: of which sky sampling"):
                    sky_tod, ttod = model.sample(d, pix, angle, loc)
            if fit.cache is not None:
                fit.cache[j] = sky_tod, {k: t.copy() for k, t in ttod.items()}
        ttod = model.tods(d, ttod)
        known, amps_d = model.known(d, j, sky_tod, ttod)
        gain = model.gain(d, j)
        det = _DetectorTOD(None, d.flags, sky_tod, templates=ttod)
        det.gain_labels, det.labels = fit.amplitudes.add(d, gain, amps_d)
        if cal is not None and fit.fit:
            det.gain = d.dipole + known
            if fit.residual is not None:
                with numba_threads(nthreads):
                    _axpy(det.gain, 1.0, _project_maps(fit.residual[:self.npol], pix, angle, d.pol_efficiency, nthreads))
                    if offsets is not None:  # fit.residual is in the GLS form, as _subpixel_tod
                        _add_subpixel(det.gain, fit.residual[self.npol:], pix, *offsets)
        det.tod = model.calibrated(d, known, gain)
        # masks: samples out of every active fit are masked (one unknown each); out of some, their templates are 0
        active = [(det.gain, fit.mask_gain)] if det.gain is not None else []
        active += [(t, fit.masks[k]) for k, t in ttod.items()] if fit.fit else []
        if any(mk is not None for _, mk in active):
            out = {}  # samples out of each distinct mask
            for _, mk in active:
                if mk is not None and id(mk) not in out:
                    out[id(mk)] = mk[pix] == 0
            drop = None if any(mk is None for _, mk in active) else np.logical_and.reduce(list(out.values()))
            for t, mk in active:
                if mk is not None and (drop is None or len(out) > 1):
                    t[out[id(mk)] if drop is None else out[id(mk)] & ~drop] = 0.0
            if drop is not None:
                det.masked = drop
        return det

    def _add_tod(self, d, det, pieces, prior_tod=None, joint=False):
        """The TOD, templates and sky model TOD of the chunks `pieces` of d
        (every pass); returns their conditional fills (a _Fill or None each),
        whose chunks are completed when they run. `prior_tod`: P m' of the
        previous maps (refills); `joint`: d is in a DetectorGroup."""
        fit, params, gaps = self.fit, self.params, self.gaps
        m = int(round(params.pad_s * d.sampling_rate_hz))
        dt = params.template_dtype
        fills = []
        for a, b in pieces:
            k = len(self.tod)
            tod = det.tod[a:b]  # a view: the TOD is not copied
            if fit is not None:
                # values as template_dtype and int32 labels (0 in the margins, where
                # the values are 0), one int for an amplitude in the whole chunk
                if det.gain is not None:
                    self.templates.append((k, _padded(det.gain, a, b, m, dt), _padded(det.gain_labels, a, b, m, np.int32)))
                    self.gain_ids.add(id(self.templates[-1]))
                if fit.fit:
                    cols = []  # the templates with one amplitude in the chunk: one 2D array, one pass in the PCG
                    for name, t in det.templates.items():
                        if name in det.labels:
                            self.templates.append((k, _padded(t, a, b, m, dt), _padded(det.labels[name], a, b, m, np.int32),
                                                   fit.templates[name].unsolved_pol))
                        else:
                            cols.append((t, fit.amplitudes.shared_label(name, d)))
                    if len(cols) == 1:
                        self.shared.append((k, _padded(cols[0][0], a, b, m, dt), cols[0][1]))
                    elif cols:
                        values = np.zeros((b - a + 2 * m, len(cols)), dt)
                        with numba_threads(self.nthreads):
                            _fill_columns(values, tuple(np.asarray(t, dtype=float) for t, _ in cols), a, m)
                        self.shared.append((k, values, np.array([i for _, i in cols])))
                if fit.sky is not None:  # the templates are not put back
                    self.model_tod.append(_padded(det.sky, a, b, m, np.float64))
            nfft = weights = None
            if gaps._conditional:  # the FFT grid and N^-1 of the chunk in the GLS
                nfft = fast_fft_length(b - a + 2 * m)
                key = (nfft, d.sampling_rate_hz, d.noise)
                if key not in self.weights:
                    self.weights[key] = d.noise.weights(nfft, d.sampling_rate_hz)
                weights = self.weights[key]
            # a random stream per chunk: the same fills whatever the order of the chunks and the passes
            rng = np.random.default_rng([gaps.seed, self.rank, k]) if gaps._random else None
            entry, f = _chunk_fill(gaps, k, tod, None if det.flags is None else det.flags[a:b],
                                   None if det.masked is None else det.masked[a:b], m, rng=rng,
                                   prior=None if prior_tod is None else prior_tod[a:b], nfft=nfft, weights=weights,
                                   joint=joint)
            self.tod.append(entry)
            fills.append(f)
            self.names.append(d.name)  # for binned_weights by name
        return fills

    def _add_weights(self, d, n):
        """The FFT length and noise weights of a chunk of n samples of d (with the margins)."""
        nfft = fast_fft_length(n)  # e.g. chunks split at gaps have any length
        key = (nfft, d.sampling_rate_hz, d.noise)  # the dict keeps the noise objects alive: no reused ids
        if key not in self.weights:
            self.weights[key] = d.noise.weights(nfft, d.sampling_rate_hz)
        self.w.append(self.weights[key])
        self.nfft.append(nfft)

    def _add_layout(self, d, det, pix, angle, offsets, pieces):
        """The pixels, angles, noise weights and offsets of the chunks `pieces` of d (first pass)."""
        params, dtype = self.params, self.dtype
        fs = d.sampling_rate_hz
        if params.stokes == "QU" and not isinstance(d.noise, HighPassNoise) and not self.warned:
            self.warned = True
            warnings.warn("GLSParameters(stokes='QU') with a DetectorData.noise that is not a HighPassNoise: the "
                          "intensity left in the TOD leaks into Q/U")
        m = int(round(params.pad_s * fs))
        for a, b in pieces:
            n = b - a + 2 * m
            self._add_weights(d, n)
            # 2a computed in float64, then stored as `dtype`; the margins of a
            # padded chunk carry no polarization (gamma = 0: intensity-only
            # virtual pixels), so only padded chunks need gamma per sample
            if params.stokes != "I":
                a2 = np.zeros(n, dtype)
                a2[m : n - m] = two_angle(angle[a:b])
                self.a2.append(a2)
                if m == 0:
                    self.gamma.append(d.pol_efficiency)
                else:
                    g = np.zeros(n, dtype)
                    g[m : n - m] = d.pol_efficiency
                    self.gamma.append(g)
            if offsets is not None:
                self.gx.append(_padded(offsets[0], a, b, m, dtype))
                self.gy.append(_padded(offsets[1], a, b, m, dtype))
            virtual = None  # the labels of the offsets of the margins (unique across ranks), or no unknowns
            if m and params.stokes != "QU" and self.gaps._margin_offsets(self.refilling):
                left = self.npix + 2 * (self.n_virtual * self.size + self.rank)
                self.n_virtual += 1
                virtual = (left, left + 1)
            p, runs = _chunk_labels(self.gaps, pix[a:b].astype(np.int32), None if det.flags is None else det.flags[a:b],
                                    None if det.masked is None else det.masked[a:b], m, fs, self.refilling, virtual,
                                    margin_samples=params.stokes == "QU")
            self.pix.append(p)
            self.polys.append(runs)


def _make_maps(data, nside, coordinates, params, comm, nthreads, verbose, fit=None, refill_maps=None, x0=None, bb=None,
               first_guess=None, state=None, pcg=None):
    """Solve make_maps with the current estimates in `fit` (a _Fit, or None),
    which are updated; returns a _Solution, whose result() makes the maps. In the
    calibration iterations after the first, the GLS of the first one is
    reused (same pixels, flags and chunks): only the TOD and the templates
    are built. A refill (Gaps.refill_iterations): `refill_maps`, the maps m'
    of the previous solve; `x0`, its solution; `bb`, the norm(b)^2 of the
    first solve. `first_guess`: Gaps.first_guess, in the first solve of the
    refills. `state` (a dict, in the refills): its "gls" is the GLS of the
    previous refill, reused (the same chunks and pixels) with the noise
    weights of this one, its preconditioner kept (only the speed of the
    PCG), and it gets the GLS of this refill and, if it has the key "tod",
    the filled chunks ("tod", "spans"). `pcg`: (tol, maxiter) of the PCG
    instead of those of `params`."""
    settings = params._gls_settings(nside)
    nthreads = resolve_nthreads(nthreads)
    npix = 12 * nside * nside
    t0 = time.perf_counter()  # the time of each step, with verbose
    old_gls = None if state is None else state.get("gls")
    chunks = _ChunkBuilder(nside, coordinates, params, comm, nthreads, fit, refill_maps, first_guess,
                           layout=old_gls is None)
    for j, d in chunks.items(data):  # one detector (or group) at a time: only its pointings are in memory (but a batch)
        chunks.add_item(j, d)
    reuse, cal = chunks.reuse, chunks.cal
    fill_iterations = None
    if params.gaps._conditional:
        fill_iterations = chunks.fill_iterations or 0
        if comm is not None:
            fill_iterations = max(comm.allgather(fill_iterations))
    templates, shared, gain_ids = chunks.templates, chunks.shared, chunks.gain_ids
    tod_c, model_c, common_modes = chunks.tod, chunks.model_tod, chunks.common_modes

    t1 = time.perf_counter()
    prior, shared_prior = (None, None) if fit is None else fit.amplitudes.gls_priors()
    if fit is not None and fit.fit and cal is not None and cal.covariance_fixed_gains:
        # the same arrays: no copies
        fit.no_gains = ([t for t in templates if id(t) not in gain_ids], shared, prior, shared_prior)
    if reuse:
        gls = fit.gls
        gls.timings = _Timings()
        gls.set_templates(templates, shared, prior, shared_prior, reuse_diagonal=True)
    elif old_gls is not None:
        gls = old_gls
        gls.timings = _Timings()
        if chunks.nfft != gls._nfft:
            raise RuntimeError("refills: the chunks changed between two refills")
        gls.weights = chunks.w
        gls._w32 = {}  # by id of the weights
    else:
        gls = GLS(
            chunks.pix,
            None,
            chunks.w,
            pol_angles=(chunks.a2, chunks.gamma) if params.stokes != "I" else None,
            comm=comm,
            nthreads=nthreads,
            overwrite_pix=True,  # chunks.pix holds copies made here
            fft_lengths=chunks.nfft,
            common_modes=common_modes,
            templates=templates,
            shared_templates=shared,
            prior=prior,
            shared_prior=shared_prior,
            shared_groups=fit.amplitudes.groups if fit is not None and fit.fit else None,
            offsets=(chunks.gx, chunks.gy) if params.subpixel_order else None,
            polynomials=chunks.polys if any(r is not None for r in chunks.polys) else None,
            **settings,
        )
        if fit is not None and fit.fit:
            fit.gls = gls
    chunks.pix = chunks.a2 = chunks.gamma = chunks.gx = chunks.gy = chunks.polys = None
    if x0 is not None:  # a refill: the previous solution, without the offsets of the margins (labels >= npix),
        # now without unknowns
        x0 = np.ascontiguousarray(x0[:, : gls.nobs]) if x0.shape[0] == gls.ncomp and x0.shape[1] >= gls.nobs else None
        flags0 = None
    else:  # warm start from the previous calibration iteration: the maps and the flagged samples
        x0, flags0 = (None, None) if fit is None else (fit.x0, fit.flags0) if reuse else _start(fit, gls, npix)
        bb = fit.bb if reuse else None
    t2 = time.perf_counter()
    # a looser tolerance in the first calibration iterations (CalibrationParameters.tol), not in the final maps
    tol = fit.tol if fit is not None and fit.fit and fit.tol is not None else params.tol
    rtol = params.gaps.refill_tol if refill_maps is not None else None  # the refills only
    tol, maxiter = (tol, params.maxiter) if pcg is None else pcg
    m, info = gls.solve(tod_c, x0=x0, tol=tol, maxiter=maxiter, verbose=verbose, flags0=flags0, rtol=rtol, bb=bb)
    t3 = time.perf_counter()
    if state is not None:
        if "tod" in state:  # CalibrationParameters "ecm": the data of the fit of the gains
            state["tod"], state["spans"] = tod_c, chunks.spans
        if refill_maps is not None:
            state["gls"] = gls
    if fit is not None:
        fit.x0 = m
        fit.flags0 = info["flags"] if fit.fit and fit.gls is gls else None
        if fit.fit:
            fit.residual = gls._freeze(gls._healpix(m, nside, hp.UNSEEN))
        fit.amplitudes.update(info if fit.fit else None)  # g (1 + dg), a + da, A + dA
    t4 = time.perf_counter()
    verbose = verbose and chunks.rank == 0
    if verbose:
        tods = "TOD and templates" if fill_iterations is None else f"TOD, templates and fills ({fill_iterations} CG iterations at most)"
        steps = [(tods, t1 - t0, chunks.timings), ("GLS setup", t2 - t1, gls.timings),
                 (f"PCG ({info['iterations']} iterations)", t3 - t2, gls.pcg_timings), ("update of the fit", t4 - t3, None)]
        lines = [f"timings (phases of rank 0; full maps per {gls.full_maps_info}):", *_timing_table(steps)]
        print("\n".join(lines), flush=True)
    return _Solution(gls=gls, m=m, info=info, model_tod=model_c if fit is not None and fit.sky is not None else None,
                     names=chunks.names, gains=None if fit is None else fit.amplitudes.gains,
                     fill_iterations=fill_iterations, nside=nside, coordinates=coordinates, params=params,
                     nthreads=nthreads, verbose=verbose)


@dataclass
class _Solution:
    """A solve of _make_maps, before its maps: the calibration iterations
    need only the updated _Fit and the mask of the GLS, so make_maps calls
    result() for the last solve alone. It keeps the TOD of the sky model."""

    gls: GLS
    m: np.ndarray  # the GLS solution (ncomp, nobs), without the sky model
    info: dict  # of GLS.solve
    model_tod: "list | None"  # TOD of the sky model per chunk, or None
    names: list  # DetectorData.name of each chunk
    gains: "list | None"
    fill_iterations: "int | None"
    nside: int
    coordinates: Coordinates
    params: GLSParameters
    nthreads: int
    verbose: bool  # on this rank

    def result(self):
        """The MapResult, with the sky model put back in the maps. Collective with MPI."""
        t0 = time.perf_counter()
        gls, m, nside, nthreads = self.gls, self.m, self.nside, self.nthreads
        npol, order = 1 if self.params.stokes == "I" else 3, self.params.subpixel_order
        if self.model_tod is not None:  # as binned from its TOD: the maps of the whole sky
            bw = self.params.binned_weights
            if isinstance(bw, dict):  # every name checked in make_maps
                bw = np.array([bw[n] for n in self.names], dtype=float)
            m = gls._sum(m, gls.binned(self.model_tod, weights=bw))
        # with full_maps "node", the ranks of a node share the full maps (read-only)
        hit_map = gls._freeze(gls._healpix(gls.full(gls.hits)[None], nside, 0, masked=False))[0]
        full = gls._healpix(m, nside, hp.UNSEEN)
        _subpixel_result(full, npol, order, nside, nthreads, gls._writer)
        gls._freeze(full)  # before the views: they inherit read-only
        maps, gradient, hessian = _subpixel_result(full, npol, order, nside, nthreads, write=False)
        if self.verbose:
            print("\n".join(_timing_table([("maps", time.perf_counter() - t0, None)])), flush=True)
        return MapResult(
            maps=maps,
            hit_map=hit_map,
            nside=nside,
            coordinates=self.coordinates,
            iterations=self.info["iterations"],
            converged=self.info["converged"],
            residuals=self.info["residuals"],
            gains=self.gains,
            fill_iterations=self.fill_iterations,
            gradient=gradient,
            hessian=hessian,
        )


def _padded(x, a, b, m, dtype):
    """x[a:b] as `dtype` with m zeros on both sides (a view if m = 0 and x is of dtype)."""
    if m == 0:
        return np.asarray(x[a:b], dtype)
    out = np.zeros(b - a + 2 * m, dtype)
    out[m : m + b - a] = x[a:b]
    return out


def _periods(n, fs, seconds):
    """The period of each of n samples, for periods of `seconds` (inf: one)
    counted from the first sample, as the gains and the amplitudes per period."""
    per = int(round(seconds * fs)) if np.isfinite(seconds) else n
    return np.arange(n) // max(1, per)


class _TODModel:
    """The TOD model of make_maps, d = g (P m + D + S + F + sum_k a_k B_k) + n:
    gains g, dipole D, sky model S, fixed templates F and fitted templates
    B_k with amplitudes a_k. Two sources of the estimates: the current ones
    of the fit iterations (from_fit, used by _make_maps) and the final ones
    of a MapResult (from_result, used by estimate_noise; S is then in the
    maps, put back as its binned map).

    The DetectorData are those given to make_maps, in the same order (groups
    expanded): `j` is the position of a DetectorData among them, which picks
    its gains and its amplitudes per period."""

    def __init__(self, templates, skies, sky, amplitudes, nthreads):
        self.templates = templates  # name -> Template
        self.skies = skies  # name -> map or alm (_model) of the templates given as a sky signal
        self.sky = sky  # sky model S (_model) or None
        self.amplitudes = amplitudes  # _Amplitudes: gains, shared and local amplitudes
        self.calibration = amplitudes.calibration
        self.nthreads = nthreads

    @classmethod
    def from_fit(cls, fit, nthreads):
        return cls(fit.templates, fit.skies, fit.sky, fit.amplitudes, nthreads)

    @classmethod
    def from_result(cls, result, nthreads, comm=None):
        templates = dict(result.template_definitions or {})
        skies = {k: _model(t.sky, result.nside, f"templates[{k!r}].sky") for k, t in templates.items() if t.sky is not None}
        model = cls(templates, skies, None, _Amplitudes.from_result(result), nthreads)
        model.result, model.maps = result, result.maps
        if result.gradient is not None:  # back to the GLS form of the sub-pixel terms, once
            model.maps, model.sub = _subpixel_gls(result.maps, result.gradient, result.hessian, result.nside, nthreads,
                                                  comm)
        return model

    @property
    def alm(self):
        """Some model is alm: the samples need (theta, phi)."""
        return any(x is not None and np.iscomplexobj(x) for x in (self.sky, *self.skies.values()))

    def sample(self, d, pix, angle, loc):
        """(S, {name: B_k}) of the sky model and the sky templates for d (S None without a sky model)."""
        nthreads = self.nthreads
        sky = None if self.sky is None else _sample(self.sky, d, pix, angle, loc, nthreads)
        return sky, {k: _sample(b, d, pix, angle, loc, nthreads) for k, b in self.skies.items()}

    def tods(self, d, sampled):
        """{name: B_k} of d: the sky templates `sampled` (from sample, a dict
        that is updated) and the TOD templates of d fitted by make_maps."""
        sampled.update({k: np.array(v, dtype=float) for k, v in (d.templates or {}).items()
                        if k in self.templates and k not in self.skies})
        return sampled

    def gain(self, d, j):
        """(gains, period of each sample) of d, or None without calibration."""
        return self.amplitudes.gain(d, j)

    def known(self, d, j, sky, tods):
        """S + F + sum_k a_k B_k of d (a new array) from the B_k `tods` (from
        tods), of which the fixed ones are removed; returns it and, per template
        with amplitudes per period present in `tods`, (amplitudes, period of each
        sample)."""
        known = np.zeros(len(d.tod)) if sky is None else np.array(sky, dtype=float)
        with numba_threads(self.nthreads):
            for k in [k for k in tods if self.templates[k].fixed]:
                _axpy(known, 1.0, tods.pop(k))
            for k, t in tods.items():
                if self.templates[k].period_s is None:
                    a = self.amplitudes.shared_value(k, d)
                    if a is not None:
                        _axpy(known, a, t)
        local = {}
        for k in self.amplitudes.local:
            if k not in tods:
                continue
            amp, p = self.amplitudes.local_value(k, d, j)
            if amp.size:
                known += amp[p] * tods[k]
            local[k] = amp, p
        return known, local

    def calibrated(self, d, known, gain):
        """d / g - D - known (d - known without calibration: `gain` None, else from gain)."""
        if gain is None:
            return d.tod - known
        out = np.empty(len(d.tod))
        with numba_threads(self.nthreads):
            _calibrated(d.tod, gain[0], gain[1], d.dipole, known, out)
        return out

    def check(self, n):
        """n DetectorData were used: as many as in make_maps."""
        count = self.amplitudes.count
        if count is not None and n != count:
            raise ValueError(f"estimate_noise: {n} DetectorData, but the MapResult has gains or amplitudes per period "
                             f"for {count}: pass the data of make_maps, in the same order")

    def residual(self, d, j):
        """d / g - D - F - sum_k a_k B_k - P m for DetectorData d (a new array;
        from_result only)."""
        r, nthreads = self.result, self.nthreads
        count = self.amplitudes.count
        if count is not None and j >= count:
            self.check(j + 1)
        if self.calibration is not None and d.dipole is None:
            raise ValueError("estimate_noise: the MapResult has gains: the DetectorData need DetectorData.dipole, "
                             "as in make_maps")
        if (self.alm or r.gradient is not None) and d.pointing.pix is not None:
            raise ValueError("estimate_noise: templates as alm and the sub-pixel gradient need Pointing angles "
                             "(theta, phi), as in make_maps, not pixels")
        pix, angle, loc = _pixels_and_angles(d, r.nside, r.coordinates, nthreads,
                                             loc=self.alm or r.gradient is not None)
        tods = self.tods(d, self.sample(d, pix, angle, loc)[1])
        for k, t in self.templates.items():
            # a DetectorData may lack a TOD template; not one with amplitudes of its own
            if k not in tods and not t.fixed and (t.period_s is not None or (not t.common and d.templates is None)):
                a = self.amplitudes.local[k] if t.period_s is not None else self.amplitudes.shared_value(k, d)
                if t.period_s is not None and a is not None:
                    a = a[j]
                if a is not None and np.size(a):
                    raise ValueError(f"estimate_noise: DetectorData {d.name!r} has no template {k!r}, fitted by "
                                     "make_maps: pass the DetectorData.templates given to make_maps")
        res = self.calibrated(d, self.known(d, j, None, tods)[0], self.gain(d, j))
        res -= _project_maps(self.maps, pix, angle, d.pol_efficiency, nthreads)
        if r.gradient is not None:
            res -= _subpixel_tod(self.sub, pix, *_pixel_offsets(pix, loc, r.nside, float, nthreads), nthreads)
        return res


def _project_maps(maps, pix, angle, pol_efficiency, nthreads=1):
    """P m for pixels and polarization angles (UNSEEN taken as 0), in parallel."""
    out = np.empty(len(pix))
    with numba_threads(nthreads):
        _project_iqu(np.ascontiguousarray(maps, dtype=float), np.asarray(pix), np.asarray(angle, dtype=float),
                     float(pol_efficiency), _TRIG_COS, _TRIG_SIN, out)
    return out


def _fit_one_over_f(f, psd, fs, model):
    """Least-squares fit of log P(f) with OneOverFNoise(model): parameters log
    sigma^2, log fknee, alpha, log fmin; a few Levenberg-Marquardt steps."""
    y = np.log(psd)

    def logp(q):
        s2, fk, alpha, fm = np.exp(q[0]), np.exp(q[1]), q[2], np.exp(q[3])
        if model == "toast":
            shape = (f**alpha + fk**alpha) / (f**alpha + fm**alpha)
        else:
            shape = ((f**2 + fk**2) / (f**2 + fm**2)) ** (alpha / 2)
        return np.log(2 * s2 / fs * shape)

    white = np.median(psd[f > f[-1] / 4])
    q = np.array([np.log(white * fs / 2), np.log(max(f[np.argmin(np.abs(psd - 2 * white))], f[0])), 1.0, np.log(f[0])])
    lam = 1e-2
    for _ in range(200):
        r = y - logp(q)
        J = np.empty((f.size, 4))
        for j in range(4):
            dq = np.zeros(4)
            dq[j] = 1e-6
            J[:, j] = (logp(q + dq) - logp(q - dq)) / 2e-6
        # damped least squares; lstsq, as fmin may be unconstrained (below the lowest bin)
        damp = np.sqrt(lam * np.maximum(np.diag(J.T @ J), 1e-12))
        step = np.linalg.lstsq(np.vstack([J, np.diag(damp)]), np.concatenate([r, np.zeros(4)]), rcond=None)[0]
        if np.sum((y - logp(q + step)) ** 2) < np.sum(r**2):
            q, lam = q + step, lam / 3
            if np.abs(step).max() < 1e-8:
                break
        else:
            lam *= 10
    sigma = np.sqrt(np.exp(q[0]))
    return OneOverFNoise(net_ukrts=sigma / np.sqrt(fs) * 1e6, fknee_hz=float(np.exp(q[1])),
                         alpha=float(q[2]), fmin_hz=float(np.exp(q[3])), model=model)


def _group_cross_spectra(g, model, j, chunk_s, nbins, nthreads, acc):
    """Add the binned cross-periodograms of the residuals (_TODModel `model`;
    the first detector is DetectorData j of make_maps) of the detectors of
    DetectorGroup `g` to acc[names] = [fs, R (nbins, n, n), modes, sum of log f]."""
    dets = g.detectors
    if any(d.name is None for d in dets):
        raise ValueError("estimate_noise: the detectors of a DetectorGroup need a name")
    key, n, fs = tuple(d.name for d in dets), len(dets), dets[0].sampling_rate_hz
    res = np.array([model.residual(d, j + i) for i, d in enumerate(dets)])
    good = np.ones(res.shape, bool)
    for i, d in enumerate(dets):
        if d.flags is not None:
            good[i] = ~d.flags
    res[~good] = 0.0
    edges = np.geomspace(1.0 / chunk_s, fs / 2, nbins + 1)
    a_ = acc.setdefault(key, [fs, np.zeros((nbins, n, n)), np.zeros(nbins), np.zeros(nbins)])
    if a_[0] != fs:
        raise ValueError(f"group {key!r}: different sampling rates")
    for a, b in _chunk_bounds(res.shape[1], max(2, int(round(chunk_s * fs)))):
        if good[:, a:b].mean(axis=1).min() < 0.5:
            continue
        win = np.hanning(b - a)
        gw = good[:, a:b] * win
        norm = 2.0 / (fs * (gw @ gw.T))  # flagged samples: normalized by the overlap of each pair
        X = np.array([ducc0.fft.r2c(x * win, nthreads=nthreads) for x in res[:, a:b]])[:, 1:-1]
        f = np.fft.rfftfreq(b - a, 1 / fs)[1:-1]
        lo, hi = np.searchsorted(f, edges[:-1]), np.searchsorted(f, edges[1:])
        for k in np.flatnonzero(hi > lo):
            x = X[:, lo[k] : hi[k]]
            a_[1][k] += norm * (x @ x.conj().T).real
            a_[2][k] += hi[k] - lo[k]
            a_[3][k] += np.log(f[lo[k] : hi[k]]).sum()


def _fit_common_modes(R, w, r, maxiter=2000, tol=1e-10):
    """EM fit of R_b = A diag(P_b) A^T + diag(N_b) to the averaged
    cross-spectra R (nb, n, n), w (nb) modes per bin (the spectral matching
    of SMICA, as in sanePS of the IAS SANEPIC). Returns A (n, r), each column
    with rms 1, P (nb, r), N (nb, n)."""
    nb, n, _ = R.shape
    d = np.einsum("bii->bi", R)
    _, V = np.linalg.eigh(np.einsum("b,bij->ij", w, R / d.mean(1)[:, None, None]))
    A = V[:, ::-1][:, :r] * np.sqrt(n)
    A *= np.where(A.sum(0) < 0, -1.0, 1.0)
    P = np.tile(0.5 * d.mean(1)[:, None] / r, (1, r))
    N = 0.5 * d
    last = None
    for _ in range(maxiter):
        # E step: moments of the modes given the data, per bin
        C = np.linalg.inv(np.einsum("ia,bi,ic->bac", A, 1 / N, A) + np.eye(r) / P[:, :, None])
        W = np.einsum("bac,ic,bi->bai", C, A, 1 / N)
        Rxs = np.einsum("bij,baj->bia", R, W)
        Rss = np.einsum("bai,bij,bcj->bac", W, R, W) + C
        # M step: A row by row (the own noise depends on the bin), then P and N
        for i in range(n):
            A[i] = np.linalg.solve(np.einsum("b,bac->ac", w / N[:, i], Rss), np.einsum("b,ba->a", w / N[:, i], Rxs[:, i]))
        P = np.einsum("baa->ba", Rss)
        AR = np.einsum("ia,bja->bij", A, Rxs)
        N = np.maximum(np.einsum("bii->bi", R - AR - AR.transpose(0, 2, 1) + np.einsum("ia,bac,jc->bij", A, Rss, A)), 1e-6 * d)
        SR = np.linalg.solve(np.einsum("ia,ba,ja->bij", A, P, A) + N[:, :, None] * np.eye(n), R)
        crit = np.sum(w * (np.einsum("bii->b", SR) - np.linalg.slogdet(SR)[1] - n))
        if last is not None and abs(last - crit) <= tol * abs(crit):
            break
        last = crit
    s = np.sqrt(np.mean(A**2, axis=0))
    return A / s, P * s**2, N


@abort_on_error
def estimate_noise(data, result, chunk_s=86400.0, nbins=60, fit=None, comm=None, nthreads=None, n_modes=1):
    """Noise spectrum of each detector from the residual of a map.

    The residual of each DetectorData with respect to the TOD model of
    `result` (a MapResult, e.g. a first make_maps), d - P m with m its maps,
    or with calibration and templates d / g - D - F - sum_k a_k B_k - P m with
    the fitted gains and amplitudes (the noise in the units of the calibrated
    TOD; `data` must then be the data of make_maps, in the same order), is
    cut in chunks of `chunk_s`
    seconds; the periodogram of each chunk (Hann window, flagged samples set
    to 0, normalized by the window energy left) is averaged over all the chunks of the
    DetectorData with the same `name` (on all MPI processes), in `nbins`
    logarithmic bins from 1/chunk_s to fs/2.

    For a DetectorGroup the cross-spectra of its detectors are averaged in the
    same way over all the groups with the same detectors (e.g. the days of a
    wafer), and fitted with `n_modes` common modes plus the own noise of each
    detector, R(f) = A P(f) A^T + diag N(f), by expectation-maximization (as
    sanePS of the IAS SANEPIC). The modes of the group in `data` are not used.

    Returns a dict {name: noise}: a TabulatedNoise with the binned one-sided
    PSD [K^2/Hz], or with `fit="toast"` or `"keshner"` a OneOverFNoise fitted
    to it. DetectorData without a name are keyed by their position in `data`.
    For the detectors of a group the noise is their own noise, and the key
    tuple(names) gives the list of the `n_modes` CommonMode (couplings with
    rms 1), so that ``DetectorGroup(detectors=[replace(d, noise=est[d.name])
    ...], modes=est[names])`` uses the estimate.

    The residual misses the part of the noise that the map absorbs (small
    when there are many more samples than pixels; mostly at the harmonics of
    the scan), so iterating make_maps / estimate_noise once is usually enough.
    """
    nthreads = resolve_nthreads(nthreads)
    if len(result.maps) == 3 and np.all(result.maps[0] == hp.UNSEEN) and np.any(result.maps[1] != hp.UNSEEN):
        raise ValueError("estimate_noise: the maps have no I (GLSParameters.stokes='QU'), which would be taken as noise: "
                         "use I/Q/U maps")
    model = _TODModel.from_result(result, nthreads, comm)
    acc = {}  # name -> [fs, sum of P per bin, count per bin, sum of log f per bin]
    gacc = {}  # names of a group -> [fs, sum of the cross-spectra per bin, count, sum of log f]
    j = 0  # DetectorData so far, groups expanded: the index of their gains and amplitudes per period
    for i, d in enumerate(data):
        if isinstance(d, DetectorGroup):
            _group_cross_spectra(d, model, j, chunk_s, nbins, nthreads, gacc)
            j += len(d.detectors)
            continue
        key = i if d.name is None else d.name
        fs = d.sampling_rate_hz
        res = model.residual(d, j)
        j += 1
        if d.flags is not None:
            res[d.flags] = 0.0
        edges = np.geomspace(1.0 / chunk_s, fs / 2, nbins + 1)
        a_ = acc.setdefault(key, [fs, np.zeros(nbins), np.zeros(nbins), np.zeros(nbins)])
        if a_[0] != fs:
            raise ValueError(f"detector {key!r}: DetectorData with different sampling rates")
        for a, b in _chunk_bounds(res.size, max(2, int(round(chunk_s * fs)))):
            x = res[a:b]
            good = 1.0 if d.flags is None else 1.0 - d.flags[a:b].mean()
            if good < 0.5:
                continue
            win = np.hanning(x.size)
            w2 = win**2 if d.flags is None else np.where(d.flags[a:b], 0.0, win**2)  # flagged: the window energy left
            p = 2 * np.abs(ducc0.fft.r2c(x * win, nthreads=nthreads)) ** 2 / (fs * np.sum(w2))
            f = np.fft.rfftfreq(x.size, 1 / fs)
            k = np.searchsorted(edges, f[1:-1], side="right") - 1
            ok = (k >= 0) & (k < nbins)
            np.add.at(a_[1], k[ok], p[1:-1][ok])
            np.add.at(a_[2], k[ok], 1)
            np.add.at(a_[3], k[ok], np.log(f[1:-1][ok]))
    model.check(j)
    if comm is not None:  # the DetectorData of a detector (or the groups of a wafer) may be on several processes
        merged, gmerged = {}, {}
        for part, gpart in comm.allgather((acc, gacc)):
            for src, dst in ((part, merged), (gpart, gmerged)):
                for key, (fs, s, n, lf) in src.items():
                    m = dst.setdefault(key, [fs, np.zeros_like(s), np.zeros_like(n), np.zeros_like(lf)])
                    m[1] += s
                    m[2] += n
                    m[3] += lf
        acc, gacc = merged, gmerged
    grouped = {name for key in gacc for name in key}
    if grouped & set(acc) or len(grouped) != sum(len(key) for key in gacc):
        raise ValueError("estimate_noise: a detector is in different groups, or both alone and in a group")

    def noise(f, psd, fs):
        return TabulatedNoise(freqs_hz=f, psd=psd) if fit is None else _fit_one_over_f(f, psd, fs, fit)

    out = {}
    for key, (fs, s, n, lf) in acc.items():
        ok = n > 0
        out[key] = noise(np.exp(lf[ok] / n[ok]), s[ok] / n[ok], fs)
    for key, (fs, R, n, lf) in gacc.items():
        if (len(key) - n_modes) ** 2 < len(key) + n_modes:
            raise ValueError(f"estimate_noise: {n_modes} common modes cannot be estimated from {len(key)} detectors")
        ok = n > 0
        f = np.exp(lf[ok] / n[ok])
        A, P, N = _fit_common_modes(R[ok] / n[ok][:, None, None], n[ok], n_modes)
        for i, name in enumerate(key):
            out[name] = noise(f, N[:, i], fs)
        out[key] = [CommonMode(coupling=A[:, k], noise=noise(f, P[:, k], fs)) for k in range(n_modes)]
    return out

