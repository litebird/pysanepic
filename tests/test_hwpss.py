"""Templates of the HWP synchronous signal (hwpss_templates, hwpss_tods)."""

import dataclasses

import healpy as hp
import numpy as np
import pytest
from builders import calibration_data, iqu_tod, random_sky, scan

from pysanepic import (CalibrationParameters, DetectorData, GLSParameters, OneOverFNoise, Pointing, Template,
                       hwpss_templates, hwpss_tods, make_maps)

NSIDE, N, FS, PER = 16, 60_000, 10.0, 20_000
PARAMS = GLSParameters(chunk_s=1000.0, tol=1e-24, min_pol_rcond=0.0, angle_dtype=np.float64, template_dtype=np.float64)


def hwp_data(rng, sky):
    """Two detectors with a HWP (0.77 rad per sample, one shared array), noiseless."""
    chi = (0.77 * np.arange(N)) % (2 * np.pi)
    data = []
    for i, pol in enumerate((0.0, np.pi / 4)):
        th, ph, psi = scan(N, rng)
        tod = iqu_tod(sky, hp.ang2pix(NSIDE, th, ph), psi + 2 * chi - pol)
        data.append(DetectorData(tod=tod, pointing=Pointing(theta=th, phi=ph, psi=psi, coordinates="E"),
                                 sampling_rate_hz=FS, noise=OneOverFNoise(net_ukrts=40.0, fknee_hz=0.05, fmin_hz=1e-4),
                                 pol_angle_rad=pol, hwp_angle=chi, name=f"d{i}"))
    return data


def flag_few_hits(data):
    """Flag the samples in pixels with < 4 hits (GLSParameters.min_pol_hits): Q/U
    are not solved there, and their polarization is not in the model."""
    pix = [hp.ang2pix(NSIDE, d.pointing.theta, d.pointing.phi) for d in data]
    few = np.bincount(np.concatenate(pix), minlength=12 * NSIDE**2) < 4
    return [dataclasses.replace(d, flags=few[p]) for d, p in zip(data, pix)]


def add_hwpss(data, amps, harmonics, gains=None):
    """The HWPSS written out from its definition: amps[i, period, harmonic, (A, B, C, D)]."""
    out = []
    for i, d in enumerate(data):
        s = np.zeros(N)
        for q in range(N // PER):
            sl = slice(q * PER, (q + 1) * PER)
            x, chi = np.linspace(-1, 1, PER), d.hwp_angle[sl]
            for h, n in enumerate(harmonics):
                A, B, C, D = amps[i, q, h]
                s[sl] += (A + C * x) * np.cos(n * chi) + (B + D * x) * np.sin(n * chi)
        out.append(dataclasses.replace(d, tod=d.tod + (1 if gains is None else gains[i]) * s))
    return out


def check(r, amps, harmonics, tol):
    for i in range(len(amps)):
        for h, n in enumerate(harmonics):
            for j, k in enumerate(("cos", "sin", "cos_drift", "sin_drift")):
                assert np.abs(r.templates[f"hwpss{n}_{k}"][i] - amps[i, :, h, j]).max() < tol


def check_maps(r, sky, tol):
    seen = r.maps[1] != hp.UNSEEN
    err = r.maps[:, seen] - sky[:, seen]
    err[0] -= err[0].mean()  # I monopole unconstrained with 1/f weights
    assert np.abs(err).max() < tol


def test_hwpss_recovered():
    """A drifting HWPSS 100 times the sky: amplitudes and maps are recovered,
    also with harmonic 4, that of the polarization; without the drift the
    maps are wrong."""
    rng = np.random.default_rng(3)
    sky, harmonics = random_sky(rng, NSIDE), (1, 2, 4)
    amps = rng.normal(0, 1e-2, (2, N // PER, 3, 4))
    data = flag_few_hits(add_hwpss(hwp_data(rng, sky), amps, harmonics))
    fit, templates = hwpss_templates(data, harmonics=harmonics, period_s=PER / FS)
    r = make_maps(fit, NSIDE, coordinates="E", params=PARAMS, templates=templates)
    assert r.converged
    check(r, amps, harmonics, 1e-10)
    check_maps(r, sky, 1e-9)
    fit, templates = hwpss_templates(data, harmonics=harmonics, period_s=PER / FS, drift=False)
    assert len(templates) == 6
    r = make_maps(fit, NSIDE, coordinates="E", params=PARAMS, templates=templates)
    seen = r.maps[1] != hp.UNSEEN
    assert np.abs(r.maps[1:, seen] - sky[1:, seen]).max() > 1e-6


def test_hwpss_unsolved_pol():
    """Samples in pixels without Q/U: the HWPSS is removed there too, so the
    errors, from the polarization of those samples, do not depend on its
    amplitude; with unsolved_pol=False they do."""
    rng = np.random.default_rng(3)
    sky = random_sky(rng, NSIDE)
    base = hwp_data(rng, sky)
    amps = rng.normal(0, 1, (2, N // PER, 1, 4))
    ref = make_maps(base, NSIDE, coordinates="E", params=PARAMS)  # no HWPSS
    unsolved = (ref.maps[1] == hp.UNSEEN) & (ref.hit_map > 0)
    assert unsolved.any()
    maps = {}
    for scale, keep in ((1e-4, True), (1e-1, True), (1e-1, False)):
        fit, templates = hwpss_templates(add_hwpss(base, scale * amps, (2,)), harmonics=(2,), period_s=PER / FS)
        assert all(t.unsolved_pol for t in templates.values())
        templates = {k: dataclasses.replace(t, unsolved_pol=keep) for k, t in templates.items()}
        maps[scale, keep] = make_maps(fit, NSIDE, coordinates="E", params=PARAMS, templates=templates).maps
    seen = ref.maps[1] != hp.UNSEEN

    def diff(a, b):
        return max(np.abs(a[:, seen] - b[:, seen]).max(), np.abs(a[0, unsolved] - b[0, unsolved]).max())

    assert diff(maps[1e-1, True], maps[1e-4, True]) < 1e-9
    assert diff(maps[1e-1, True], ref.maps) < 5e-6
    assert diff(maps[1e-1, False], ref.maps) > 1e-3
    with pytest.raises(ValueError, match="unsolved_pol"):
        Template(unsolved_pol=True)


def test_hwpss_calibration():
    """With calibration the HWPSS is inside the gain: both are recovered."""
    per = 12_000
    data, true, sky = calibration_data(NSIDE, N, FS, per)
    chi = (0.77 * np.arange(N)) % (2 * np.pi)
    t, out = np.arange(N), []
    for d, g in zip(data, true):
        pix = hp.ang2pix(NSIDE, d.pointing.theta, d.pointing.phi)
        s = iqu_tod(sky, pix, d.pointing.psi + 2 * chi - d.pol_angle_rad) + d.dipole
        out.append(dataclasses.replace(d, tod=g[t // per] * s, hwp_angle=chi))
    amps = np.random.default_rng(4).normal(0, 1e-3, (4, N // PER, 2, 4))
    out = add_hwpss(out, amps, (2, 4), gains=[g[t // per] for g in true])
    fit, templates = hwpss_templates(flag_few_hits(out), harmonics=(2, 4), period_s=PER / FS)
    r = make_maps(fit, NSIDE, coordinates="E", params=PARAMS, templates=templates,
                  calibration=CalibrationParameters(gain_period_s=per / FS, n_iter=5))
    assert max(np.abs(g - g0).max() for g, g0 in zip(r.gains, true)) < 1e-9
    check(r, amps, (2, 4), 1e-11)
    check_maps(r, sky, 1e-10)
    # nothing flagged: the samples without Q/U are left out of the fits after the first iteration
    fit, templates = hwpss_templates(out, harmonics=(2, 4), period_s=PER / FS)
    r = make_maps(fit, NSIDE, coordinates="E", params=PARAMS, templates=templates,
                  calibration=CalibrationParameters(gain_period_s=per / FS, n_iter=5))
    assert max(np.abs(g - g0).max() for g, g0 in zip(r.gains, true)) < 1e-9
    check(r, amps, (2, 4), 1e-11)
    check_maps(r, sky, 1e-6)


def test_hwpss_tods():
    """Names, the drift from -1 to 1 in each period (the last one shorter),
    arrays shared by the detectors of one HWP, and the errors."""
    rng = np.random.default_rng(5)
    data = hwp_data(rng, random_sky(rng, NSIDE))
    flat = dataclasses.replace(data[0], hwp_angle=np.zeros(N))  # cos = 1: the drift itself
    x = hwpss_tods(flat, harmonics=(2,), period_s=2500.0)["hwpss2_cos_drift"]
    assert np.allclose(x[:25_000], np.linspace(-1, 1, 25_000)) and np.allclose(x[50_000:], np.linspace(-1, 1, 10_000))
    assert np.allclose(hwpss_tods(flat, harmonics=(2,))["hwpss2_cos_drift"], np.linspace(-1, 1, N))
    # a last period of one sample: its drift is 0
    assert hwpss_tods(flat, harmonics=(1,), period_s=(N - 1) / FS)["hwpss1_cos_drift"][-1] == 0
    assert list(hwpss_tods(data[0], harmonics=(1,))) == ["hwpss1_cos", "hwpss1_sin", "hwpss1_cos_drift", "hwpss1_sin_drift"]
    old = [dataclasses.replace(d, templates={"hk": np.ones(N)}) for d in data]
    out, templates = hwpss_templates(old)
    assert set(out[0].templates) == {"hk", *templates} and len(templates) == 16
    assert out[0].templates["hwpss4_sin"] is out[1].templates["hwpss4_sin"]
    assert set(hwpss_templates([])[1]) == set(templates)  # a process without data
    with pytest.raises(ValueError, match="already has"):
        hwpss_templates(out)
    with pytest.raises(ValueError, match="no hwp_angle"):
        hwpss_templates([dataclasses.replace(data[0], hwp_angle=None)])
    for bad in ((), (0,), (2, 2), (1.5,)):
        with pytest.raises(ValueError, match="harmonics"):
            hwpss_templates(data, harmonics=bad)
    with pytest.raises(ValueError, match="period_s"):
        hwpss_tods(data[0], period_s=0.0)
