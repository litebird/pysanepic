"""Q/U-only maps (GLSParameters(stokes="QU")) with high-passed weights (HighPassNoise)."""

import dataclasses

import healpy as hp
import numpy as np
import pytest

from pysanepic import (GLS, CalibrationParameters, CommonMode, DetectorData, DetectorGroup, Gaps, GLSParameters, HighPassNoise, OneOverFNoise,
                       Pointing, estimate_noise, hwpss_templates, make_maps)

NSIDE, N, FS, FHWP = 16, 150_000, 19.0, 46 / 60
BASE = OneOverFNoise(net_ukrts=40.0, fknee_hz=0.02, fmin_hz=1e-5)
NOISE = HighPassNoise(noise=BASE, cutoff_hz=0.5)
PARAMS = GLSParameters(stokes="QU", pad_s=8.0, chunk_s=2000.0, min_pol_rcond=0.1)


def rotated(v, axis, x):
    i, j = {"y": (2, 0), "z": (0, 1)}[axis]
    v = v.copy()
    v[i], v[j] = np.cos(x) * v[i] - np.sin(x) * v[j], np.sin(x) * v[i] + np.cos(x) * v[j]
    return v


def pointing():
    """A spin of 20 minutes at 50 deg from an axis precessing in 1.1 h at 45 deg, as LiteBIRD (faster)."""
    t = np.arange(N) / FS

    def axis(v):
        v = rotated(np.repeat(np.array(v)[:, None], N, 1), "y", np.radians(50))
        v = rotated(rotated(v, "z", 2 * np.pi * t / 1200), "y", np.radians(45))
        return rotated(v, "z", 2 * np.pi * t / 4000)

    v, x = axis([0.0, 0.0, 1.0]), axis([1.0, 0.0, 0.0])
    th, ph = np.arccos(np.clip(v[2], -1, 1)), np.arctan2(v[1], v[0]) % (2 * np.pi)
    south = np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)])
    east = np.array([-np.sin(ph), np.cos(ph), 0 * ph])
    return Pointing(theta=th, phi=ph, psi=np.arctan2((x * east).sum(0), (x * south).sum(0)), coordinates="E"), v


def intensity(p, v):
    """The TOD of a smooth sky, not pixelized (a dipole of 3 mK and l = 10 of
    ~0.1 mK), plus a drift of 10 mK."""
    alm = np.zeros(hp.Alm.getsize(10), complex)
    alm[hp.Alm.getidx(10, 10, np.arange(11))] = 1e-4 * np.exp(1j * np.arange(11))
    sky = hp.get_interp_val(hp.alm2map(alm, 256), p.theta, p.phi)
    return 3.36e-3 * np.array([0.3, -0.5, 0.8]) @ v + sky + np.linspace(-5e-3, 5e-3, N)


@pytest.fixture(scope="module")
def sim():
    """(DetectorData without intensity, its intensity, Q/U maps); the polarization is that of the pixels."""
    p, v = pointing()
    chi = (2 * np.pi * FHWP * np.arange(N) / FS) % (2 * np.pi)
    qu = np.random.default_rng(1).normal(0, 1e-6, (2, 12 * NSIDE**2))
    pix, a2 = hp.ang2pix(NSIDE, p.theta, p.phi), 2 * (p.psi + 2 * chi)
    d = DetectorData(tod=qu[0, pix] * np.cos(a2) + qu[1, pix] * np.sin(a2), pointing=p, sampling_rate_hz=FS,
                     noise=NOISE, hwp_angle=chi, name="a")
    return d, intensity(p, v), qu


def error(r, qu):
    seen = r.maps[1] != hp.UNSEEN
    assert seen.sum() > 500
    np.testing.assert_array_equal(seen, r.maps[2] != hp.UNSEEN)
    return np.abs(r.maps[1:, seen] - qu[:, seen]).max()


def make(d, params=PARAMS, **kwargs):
    r = make_maps([d], NSIDE, coordinates="E", params=params, **kwargs)
    assert r.converged
    return r


def test_intensity_removed(sim):
    """An intensity 10^3-10^4 times the polarization, with structure below the
    pixel and jumps between the ends of the chunks, does not change Q/U; it
    does in the I/Q/U maps."""
    d, i, qu = sim
    full = dataclasses.replace(d, tod=d.tod + i)
    r = make(full)
    assert np.all(r.maps[0] == hp.UNSEEN)
    assert r.maps.shape == (3, 12 * NSIDE**2)
    assert error(r, qu) < 5e-9  # 3e-7 with pad_s = 4
    assert r.iterations < 30
    # the usual maps: the same pixels, a much larger error (here without the drift)
    sky = dataclasses.replace(d, tod=d.tod + i - np.linspace(-5e-3, 5e-3, N), noise=BASE)
    iqu = make(sky, dataclasses.replace(PARAMS, stokes="IQU", pad_s=0.0))
    np.testing.assert_array_equal(iqu.maps[1] == hp.UNSEEN, r.maps[1] == hp.UNSEEN)
    assert error(iqu, qu) > 1e-6


@pytest.mark.parametrize("options", [{}, {"fft_dtype": np.float32}, {"preconditioner": "jacobi"}])
def test_flags(sim, options):
    """Flagged samples: not read (NaN), short runs with one unknown per
    sample, long ones splitting the chunk; no leakage of the intensity."""
    d, i, qu = sim
    rng = np.random.default_rng(2)
    flags = np.zeros(N, bool)
    flags[rng.integers(0, N, 300)] = True
    for s, n in zip(rng.integers(0, N, 40), rng.integers(2, 400, 40)):
        flags[s : s + n] = True
    r = make(dataclasses.replace(d, tod=np.where(flags, np.nan, d.tod + i), flags=flags),
             dataclasses.replace(PARAMS, **options))
    assert error(r, qu) < 2e-8  # 3e-9 with tol = 1e-14, also with fft_dtype float32
    assert r.iterations < 200


def test_hwpss(sim):
    """The HWP synchronous signal is fitted together with Q/U."""
    d, i, qu = sim
    s = 1e-2 * (np.cos(2 * d.hwp_angle + 0.3) + 0.1 * np.cos(4 * d.hwp_angle + 1.0))
    data, templates = hwpss_templates([dataclasses.replace(d, tod=d.tod + i + s)], harmonics=(2, 4), drift=False)
    params = dataclasses.replace(PARAMS, template_dtype=np.float64, tol=1e-18)
    r = make(data[0], params, templates=templates)
    assert error(r, qu) < 1e-8
    assert abs(r.templates["hwpss2_cos"][0][0] - 1e-2 * np.cos(0.3)) < 1e-8
    assert abs(r.templates["hwpss4_sin"][0][0] + 1e-3 * np.sin(1.0)) < 1e-8


def test_common_mode(sim):
    """A DetectorGroup: the intensity is removed also with correlated noise in the model."""
    d, i, qu = sim
    pix, a2 = hp.ang2pix(NSIDE, d.pointing.theta, d.pointing.phi), 2 * (d.pointing.psi + 2 * d.hwp_angle - 0.5)
    other = dataclasses.replace(d, name="b", pol_angle_rad=0.5, tod=qu[0, pix] * np.cos(a2) + qu[1, pix] * np.sin(a2) + i)
    mode = CommonMode(coupling=np.ones(2), noise=OneOverFNoise(net_ukrts=20.0, fknee_hz=1.0, alpha=2.0, fmin_hz=1e-3))
    group = DetectorGroup(detectors=[dataclasses.replace(d, tod=d.tod + i), other], modes=[mode])
    assert error(make(group), qu) < 1e-8


def test_noise_level(sim):
    """White noise: the Q/U maps are as noisy as those of the optimal I/Q/U solution (within a few %)."""
    d, i, _ = sim
    w = np.random.default_rng(3).normal(0, 40e-6 * np.sqrt(FS), N)
    white = OneOverFNoise(net_ukrts=40.0)
    a = make(dataclasses.replace(d, tod=w + i, noise=HighPassNoise(noise=white, cutoff_hz=0.5))).maps
    b = make(dataclasses.replace(d, tod=w, noise=white), dataclasses.replace(PARAMS, stokes="IQU", pad_s=0.0)).maps
    seen = a[1] != hp.UNSEEN
    assert 0.9 < a[1:, seen].std() / b[1:, seen].std() < 1.05


@pytest.mark.parametrize("preconditioner", ["block", "jacobi"])
def test_gls_against_dense(preconditioner):
    """GLS(solve_i=False) with flagged samples, against the explicit solution
    for Q, U and one unknown per flagged sample."""
    rng = np.random.default_rng(4)
    n, npix = 400, 6
    pix, a2 = np.sort(rng.integers(0, npix, n)), 2 * np.pi * 0.21 * np.arange(n) + rng.uniform(0, 6, 1)
    tod = rng.normal(size=n)
    pix[50:90], pix[-20:] = np.arange(-1, -41, -1), np.arange(-41, -61, -1)
    f = np.fft.rfftfreq(n)
    w = np.clip((f - 0.02) / 0.03, 0, 1) + 1e-3
    gls = GLS([pix], None, [w], pol_angles=([a2], [0.9]), angle_dtype=np.float64, solve_i=False, min_pol_rcond=0,
              preconditioner=preconditioner, flag_preconditioner="dense")
    m, info = gls.solve([tod], tol=1e-28)
    assert info["converged"]
    F = np.fft.irfft(np.fft.rfft(np.eye(n), axis=0) * w[:, None], n, axis=0)
    A = np.zeros((n, 2 * npix + 60))
    t = np.arange(n)
    good = pix >= 0
    A[t[good], 2 * pix[good]] = 0.9 * np.cos(a2[good])
    A[t[good], 2 * pix[good] + 1] = 0.9 * np.sin(a2[good])
    A[t[~good], 2 * npix - 1 - pix[~good]] = 1.0
    x = np.linalg.solve(A.T @ F @ A, A.T @ F @ tod)
    np.testing.assert_allclose(m[1:].T.ravel(), x[: 2 * npix], rtol=0, atol=1e-10)
    np.testing.assert_allclose(info["flags"], x[2 * npix :][::-1], rtol=0, atol=1e-9)
    assert np.all(m[0] == 0) and not gls.mask[0].any()
    # the binned map: Q/U of the I/Q/U fit
    both = GLS([pix], None, [w], pol_angles=([a2], [0.9]), angle_dtype=np.float64, min_pol_rcond=0)
    b = gls.binned([tod])
    np.testing.assert_allclose(b[1:], both.binned([tod])[1:], rtol=1e-12)
    assert np.all(b[0] == 0)


def test_high_pass_weights():
    f = np.fft.rfftfreq(1000, 1 / FS)
    w, w0 = NOISE.weights(1000, FS), BASE.weights(1000, FS)
    assert np.all(w[f <= 0.5] == 0)
    np.testing.assert_array_equal(w[f >= 1.0], w0[f >= 1.0])
    assert np.all((w >= 0) & (w <= w0))
    with pytest.raises(ValueError, match="cutoff_hz"):
        HighPassNoise(noise=BASE, cutoff_hz=0.0)
    with pytest.raises(ValueError, match="Nyquist"):
        HighPassNoise(noise=BASE, cutoff_hz=5.0).weights(1000, FS)


def test_stokes_case(sim):
    """Lower case is accepted, also when reassigned."""
    for name in ("IQU", "I", "QU"):
        assert dataclasses.replace(PARAMS, stokes=name.lower()).stokes == name
    params = dataclasses.replace(PARAMS)
    params.stokes = "qu"
    np.testing.assert_array_equal(make(sim[0], params).maps, make(sim[0]).maps)
    params.stokes = "i"
    assert len(make(sim[0], params).maps) == 1


def test_errors(sim):
    d, i, _ = sim
    for bad in ({"stokes": "UQ"}, {"stokes": True}, {"pad_s": 0.0}, {"gaps": Gaps(unknowns="offset")}, {"subpixel_order": 1}, {"coarse_nside": 1}):
        with pytest.raises(ValueError, match="stokes"):
            dataclasses.replace(PARAMS, **bad)
    with pytest.raises(ValueError, match="calibration or sky_model"):
        make_maps([d], NSIDE, params=PARAMS, sky_model=np.zeros((3, 12 * NSIDE**2)))
    with pytest.raises(ValueError, match="calibration or sky_model"):
        make_maps([d], NSIDE, params=PARAMS, calibration=CalibrationParameters())
    with pytest.raises(ValueError, match="solve_i"):
        GLS([np.zeros(10, int)], None, [np.ones(6)], solve_i=False)
    with pytest.raises(TypeError, match="pol"):  # the former name
        GLSParameters(pol=True)
    with pytest.warns(UserWarning, match="HighPassNoise"):
        make_maps([dataclasses.replace(d, noise=BASE)], NSIDE, params=PARAMS)
    r = make(d)
    with pytest.raises(ValueError, match="no I"):
        estimate_noise([d], r)
