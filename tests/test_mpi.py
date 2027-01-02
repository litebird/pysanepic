"""MPI run must give the same maps as the serial run.

Run with: mpirun -n 4 python tests/test_mpi.py  (under pytest it runs on 1 rank)
"""

import dataclasses
import tempfile

import healpy as hp
import numpy as np
import pytest
from builders import random_sky
from mpi4py import MPI

from pysanepic import GLS, one_over_f_weights
from pysanepic.sanepic_io import read_inputs
from test_vs_sanepic import DETS, NS, NSEG, NSIDE, _simulate


def test_mpi_matches_serial():
    comm = MPI.COMM_WORLD
    d = comm.bcast(tempfile.mkdtemp() if comm.rank == 0 else None)
    if comm.rank == 0:
        _simulate(d)
    comm.Barrier()

    inp = read_inputs(d, f"{d}/pointings_", f"{d}/bolometer_info.txt", DETS, f"{d}/iSpf_", NS, NS, NSEG, NSIDE)
    mine = slice(comm.rank, None, comm.size)  # round-robin chunks; a rank may get none
    g = GLS(inp["pix"][mine], inp["psi"][mine], inp["weights"][mine], comm=comm)
    m, info = g.solve(inp["tod"][mine])
    # each rank keeps the PCG state only on its own pixels
    assert g.precond.shape[0] == g.nloc and comm.allreduce(g.nloc) == g.nobs
    mask = g.full(g.mask.astype(np.uint8)).astype(bool)  # collective

    if comm.rank == 0:
        g.to_healpix(m, NSIDE)  # not collective after solve: must not hang
        gs = GLS(inp["pix"], inp["psi"], inp["weights"])
        ms, infos = gs.solve(inp["tod"])
        assert np.array_equal(mask, gs.mask)
        rel = np.abs(m - ms).max() / np.abs(ms).max()
        print(f"ranks={comm.size} iters mpi/serial={info['iterations']}/{infos['iterations']} max rel diff={rel:.1e}")
        assert rel < 1e-8


def test_make_maps_mpi_padding():
    """make_maps with padding: data split across ranks gives the serial result."""
    import healpy as hp

    from pysanepic import GLSParameters, make_maps
    from builders import four_detectors

    comm = MPI.COMM_WORLD
    nside, n, fs = 16, 60_000, 10.0
    rng = np.random.default_rng(0)
    sky = random_sky(rng, nside)
    data = four_detectors(n, fs, rng, sky, nside)
    kw = dict(coordinates="E", params=GLSParameters(chunk_s=1200.0, pad_s=300.0, tol=1e-20))
    res = make_maps(data[comm.rank :: comm.size], nside, comm=comm, **kw)
    if comm.rank == 0:
        ref = make_maps(data, nside, **kw)
        assert np.array_equal(res.hit_map, ref.hit_map)
        seen = ref.maps != hp.UNSEEN
        assert np.array_equal(res.maps != hp.UNSEEN, seen)
        assert np.abs(res.maps[seen] - ref.maps[seen]).max() < 1e-8 * np.abs(ref.maps[seen]).max()


def test_qu_only_mpi():
    """Q/U-only maps with flagged samples, thirds of the TOD on different ranks: the serial result."""
    import healpy as hp

    from pysanepic import DetectorData, make_maps
    from test_qu_only import NOISE, NSIDE as nside, PARAMS, FHWP, FS, N, intensity, pointing

    comm = MPI.COMM_WORLD
    p, v = pointing()
    flags = np.zeros(N, bool)
    flags[5000:5100] = flags[90_000:90_020] = True
    chi, tod = 2 * np.pi * FHWP * np.arange(N) / FS, np.where(flags, np.nan, intensity(p, v))
    tod += 1e-6 * np.cos(2 * p.psi + 4 * chi)
    data = [DetectorData(tod=tod[sl], flags=flags[sl], hwp_angle=chi[sl], sampling_rate_hz=FS, noise=NOISE, name="a",
                         pointing=dataclasses.replace(p, theta=p.theta[sl], phi=p.phi[sl], psi=p.psi[sl]))
            for sl in (slice(q, q + N // 3) for q in range(0, N, N // 3))]
    for full_maps in ("rank", "node"):
        kw = dict(coordinates="E", params=dataclasses.replace(PARAMS, tol=1e-18, full_maps=full_maps))
        res = make_maps(data[comm.rank :: comm.size], nside, comm=comm, **kw)
        ref = make_maps(data, nside, **kw)
        assert np.array_equal(res.hit_map, ref.hit_map)
        seen = ref.maps != hp.UNSEEN
        assert np.array_equal(res.maps != hp.UNSEEN, seen) and not seen[0].any() and seen[1].any()
        assert np.abs(res.maps[seen] - ref.maps[seen]).max() < 1e-12


def test_flag_refills_mpi():
    """Runs of flagged samples and margins filled with their conditional mean,
    with refills (refill_iterations, then refill_tol), halves of each
    detector on different ranks (each half two whole chunks): the serial
    result, the same PCG iterations at every solve to 2 % (the sums in
    another order; with refill_tol, the refills may stop one apart), on
    every rank."""
    import healpy as hp

    from pysanepic import Gaps, GLSParameters, make_maps
    from builders import four_detectors
    from test_mapmaker import _flagged

    comm = MPI.COMM_WORLD
    nside, n, fs = 16, 48_000, 10.0
    rng = np.random.default_rng(0)
    sky = random_sky(rng, nside)
    data = _flagged(four_detectors(n, fs, rng, sky, nside)[:3], rng)
    halves = [dataclasses.replace(d, tod=d.tod[sl], flags=d.flags[sl], pointing=dataclasses.replace(
        d.pointing, theta=d.pointing.theta[sl], phi=d.pointing.phi[sl], psi=d.pointing.psi[sl]))
        for d in data for sl in (slice(0, n // 2), slice(n // 2, n))]
    fills = dict(unknowns="offset", fill="conditional_mean", margin_fill="conditional_mean")
    for extra, tol, exact in ((dict(refill_iterations=3), 1e-15, True), (dict(refill_iterations=30, refill_tol=1 / 30), 1e-9, False)):
        # default min_pol_rcond: well-conditioned Q/U
        kw = dict(coordinates="E", params=GLSParameters(chunk_s=1200.0, pad_s=300.0, gaps=Gaps(**fills, **extra), tol=tol))
        res = make_maps(halves[comm.rank :: comm.size], nside, comm=comm, **kw)
        ref = make_maps(halves, nside, **kw)  # on every rank: the serial result
        assert np.array_equal(res.hit_map, ref.hit_map)
        if exact:
            assert len(res.solve_iterations) == len(ref.solve_iterations)
            assert all(abs(a - b) <= max(2, 0.02 * b) for a, b in zip(res.solve_iterations, ref.solve_iterations)), (res.solve_iterations, ref.solve_iterations)
        else:  # stopped by tol (collective decision), on every rank
            assert len(res.solve_iterations) < 31 and res.converged, res.solve_iterations
            assert abs(len(res.solve_iterations) - len(ref.solve_iterations)) <= 1, (res.solve_iterations, ref.solve_iterations)
        seen = ref.maps != hp.UNSEEN
        assert np.array_equal(res.maps != hp.UNSEEN, seen)
        diff = np.abs(res.maps[seen] - ref.maps[seen]).max() / np.abs(ref.maps[seen]).max()
        assert diff < (1e-6 if exact else 1e-4), diff
        if comm.rank == 0:
            print(f"flag refills MPI {comm.size} ranks: PCG {res.solve_iterations} (serial {ref.solve_iterations}), max rel diff {diff:.1e}")


def test_make_maps_mpi_subpixel_sky_model():
    """make_maps with the Hessian (the pixel means written once per node) and a
    sky model (its binned map added back): the serial result; with several
    ranks on a node its maps are shared and read-only."""
    import healpy as hp

    from pysanepic import GLSParameters, make_maps
    from builders import four_detectors

    comm = MPI.COMM_WORLD
    nside, n, fs = 16, 60_000, 10.0
    rng = np.random.default_rng(2)
    sky = random_sky(rng, nside)
    data = four_detectors(n, fs, rng, sky, nside)
    params = GLSParameters(chunk_s=1200.0, tol=1e-20, angle_dtype=np.float64, subpixel_order=2)
    ref = make_maps(data, nside, coordinates="E", sky_model=0.9 * sky, params=params) if comm.rank == 0 else None
    several = comm.Split_type(MPI.COMM_TYPE_SHARED).size > 1
    for full_maps in ("node", "rank"):
        kw = dict(coordinates="E", sky_model=0.9 * sky, params=dataclasses.replace(params, full_maps=full_maps))
        res = make_maps(data[comm.rank :: comm.size], nside, comm=comm, **kw)
        shared = several and full_maps == "node"
        assert all(x.flags.writeable != shared for x in (res.maps, res.hit_map, res.gradient, res.hessian))
        if comm.rank == 0:
            assert np.array_equal(res.hit_map, ref.hit_map)
            for a, b in ((res.maps, ref.maps), (res.gradient, ref.gradient), (res.hessian, ref.hessian)):
                seen = b != hp.UNSEEN
                assert np.array_equal(a != hp.UNSEEN, seen)
                # ~850 iterations, ill-conditioned: MPI and serial differ by ~3e-6 (as on 0.6.5)
                assert np.abs(a[seen] - b[seen]).max() < 1e-5 * np.abs(b[seen]).max()


def test_calibration_mpi():
    """Calibration with the detectors split across ranks gives the serial gains
    (amplitudes local to each rank; default min_pol_rcond, which drops the
    templates in pixels without Q/U, a collective step), and gain_tol stops
    every rank at the serial iteration (the rank without data too)."""
    from pysanepic import CalibrationParameters, GLSParameters, make_maps
    from builders import calibration_data

    comm = MPI.COMM_WORLD
    data, _, _ = calibration_data(16, 60_000, 10.0, 12_000)
    data = data[:3]  # with 4 ranks, one has no data (and no templates)
    kw = dict(coordinates="E", params=GLSParameters(chunk_s=1200.0, tol=1e-20),
              calibration=CalibrationParameters(gain_period_s=1200.0, n_iter=10, gain_tol=1e-3))
    res = make_maps(data[comm.rank :: comm.size], 16, comm=comm, **kw)
    gains = comm.gather(res.gains)
    if comm.rank == 0:
        ref = make_maps(data, 16, **kw)
        assert res.calibration_iterations == ref.calibration_iterations < 10
        ref = ref.gains
        for r in range(comm.size):
            for g, g0 in zip(gains[r], ref[r :: comm.size]):
                assert np.abs(g - g0).max() < 1e-9


def test_calibration_ecm_mpi():
    """CalibrationParameters(method="ecm") with the detectors split across ranks (one rank without data):
    the serial gains and maps (the lambda step sums over all the ranks), with flags and margins filled
    with the conditional mean. The default min_pol_rcond: with 0, the few nearly degenerate pixels of
    these short data converge slowly, at different rates in the serial and MPI runs."""
    from pysanepic import CalibrationParameters, Gaps, GLSParameters, make_maps
    from test_mapmaker import _ecm_data

    comm = MPI.COMM_WORLD
    nside = 16
    data, _ = _ecm_data(nside, 60_000, 10.0, [1.01, 0.99, 1.005, 0.995])
    data = data[:3]  # with 4 ranks, one has no data
    gaps = Gaps(unknowns="offset", fill="conditional_mean", margin_fill="conditional_mean", refill_iterations=6)
    kw = dict(coordinates="E", calibration=CalibrationParameters(method="ecm", gain_period_s=np.inf),
              params=GLSParameters(chunk_s=1200.0, pad_s=300.0, gaps=gaps, tol=1e-20))
    res = make_maps(data[comm.rank :: comm.size], nside, comm=comm, **kw)
    gains = comm.gather(res.gains)
    if comm.rank == 0:
        ref = make_maps(data, nside, **kw)
        assert res.calibration_iterations == ref.calibration_iterations == 6
        for r in range(comm.size):
            for g, g0 in zip(gains[r], ref.gains[r :: comm.size]):
                assert np.abs(g - g0).max() < 1e-9, (g, g0)
        seen = ref.maps != hp.UNSEEN
        assert np.array_equal(res.maps != hp.UNSEEN, seen)
        diff = np.abs(res.maps[seen] - ref.maps[seen]).max() / np.abs(ref.maps[seen]).max()
        assert diff < 1e-10, diff
        print(f"ecm MPI {comm.size} ranks: gains {[float(g[0]) for g in ref.gains]}, max rel diff of the maps {diff:.1e}")


def test_bandpass_mpi():
    """Bandpass amplitudes shared by the two halves of each detector, on
    different ranks: the serial result, on every rank."""
    import dataclasses

    from pysanepic import GLSParameters, Template, make_maps
    from builders import bandpass_data

    comm = MPI.COMM_WORLD
    n, per = 60_000, 12_000
    data, true, _, fg = bandpass_data(16, n, 10.0, per, np.array([0.05, -0.02, 0.03, 0.01]))
    t = np.arange(n)
    halves = []
    for d, g in zip(data, true):
        flat = d.tod / g[t // per] - d.dipole
        for sl in (slice(0, n // 2), slice(n // 2, n)):
            p = d.pointing
            halves.append(dataclasses.replace(d, tod=flat[sl], dipole=None, pointing=dataclasses.replace(
                p, theta=p.theta[sl], phi=p.phi[sl], psi=p.psi[sl])))
    kw = dict(coordinates="E", params=GLSParameters(chunk_s=1200.0, tol=1e-20),
              templates={"fg": Template(sky=fg, sum_zero=True)})
    res = make_maps(halves[comm.rank :: comm.size], 16, comm=comm, **kw).templates["fg"]
    ref = make_maps(halves, 16, **kw).templates["fg"]
    assert set(res) == set(ref) and all(abs(res[k] - ref[k]) < 1e-9 for k in ref)


def test_tod_templates_mpi():
    """TOD templates with amplitudes per detector, common and per period, the
    halves of each detector on different ranks, and the covariance of the
    shared amplitudes: the serial result, on every rank."""
    import dataclasses

    from pysanepic import GLSParameters, Template, make_maps
    from builders import calibration_data

    comm = MPI.COMM_WORLD
    n, per = 60_000, 12_000
    data, true, _ = calibration_data(16, n, 10.0, per)
    rng = np.random.default_rng(47)
    t = np.arange(n)
    halves = []
    for i, (d, g) in enumerate(zip(data, true)):
        tt = {"thermal": rng.normal(size=n), "hk": rng.normal(size=n), "drift": (t % 6000) / 6000.0}
        flat = d.tod / g[t // per] - d.dipole + 1e-3 * (i - 1.5) * tt["thermal"] + 2e-4 * tt["hk"] + 1e-4 * tt["drift"]
        for sl in (slice(0, n // 2), slice(n // 2, n)):
            p = d.pointing
            halves.append(dataclasses.replace(d, tod=flat[sl], dipole=None, name=f"d{i}",
                                              templates={k: v[sl] for k, v in tt.items()},
                                              pointing=dataclasses.replace(p, theta=p.theta[sl], phi=p.phi[sl],
                                                                           psi=p.psi[sl])))
    kw = dict(coordinates="E", params=GLSParameters(chunk_s=1200.0, tol=1e-20, covariance_tol=1e-20), template_covariance=True,
              templates={"thermal": Template(), "hk": Template(common=True), "drift": Template(period_s=600.0)})
    res = make_maps(halves[comm.rank :: comm.size], 16, comm=comm, **kw)
    ref = make_maps(halves, 16, **kw)
    assert set(res.templates["thermal"]) == set(ref.templates["thermal"])
    assert all(abs(res.templates["thermal"][k] - v) < 1e-9 for k, v in ref.templates["thermal"].items())
    assert abs(res.templates["hk"] - ref.templates["hk"]) < 1e-9
    for a, b in zip(res.templates["drift"], ref.templates["drift"][comm.rank :: comm.size]):
        assert np.abs(a - b).max() < 1e-9
    assert res.template_covariance["labels"] == ref.template_covariance["labels"]
    c, c0 = res.template_covariance["matrix"], ref.template_covariance["matrix"]
    assert np.abs(c - c0).max() < 1e-6 * np.abs(c0).max()


def test_priors_mpi():
    """Priors on shared amplitudes (sum_zero with means not summing to zero, a
    tight common prior with a non-zero mean: the shift of solve() on rank 0),
    on amplitudes per period and on the gains (a rank without data): the
    serial result, also for the posterior covariance."""
    import dataclasses

    import healpy as hp

    from pysanepic import CalibrationParameters, GLSParameters, Prior, Template, make_maps
    from builders import calibration_data

    comm = MPI.COMM_WORLD
    n, per = 60_000, 12_000
    data, true, _ = calibration_data(16, n, 10.0, per)
    rng = np.random.default_rng(53)
    t = np.arange(n)
    halves = []
    for i, (d, g) in enumerate(zip(data, true)):
        tt = {"thermal": rng.normal(size=n), "hk": rng.normal(size=n), "drift": (t % 6000) / 6000.0}
        flat = d.tod / g[t // per] - d.dipole + 1e-3 * (i - 1.5) * tt["thermal"] + 2e-4 * tt["hk"] + 1e-4 * tt["drift"]
        for sl in (slice(0, n // 2), slice(n // 2, n)):
            p = d.pointing
            halves.append(dataclasses.replace(d, tod=flat[sl], dipole=None, name=f"d{i}",
                                              templates={k: v[sl] for k, v in tt.items()},
                                              pointing=dataclasses.replace(p, theta=p.theta[sl], phi=p.phi[sl],
                                                                           psi=p.psi[sl])))
    templates = {"thermal": Template(sum_zero=True, prior=Prior(sigma={f"d{i}": 1e-4 * (i + 1) for i in range(4)},
                                                                mean={f"d{i}": 1e-3 * i for i in range(4)})),
                 "hk": Template(common=True, prior=Prior(sigma=1e-10, mean=2e-4)),
                 "drift": Template(period_s=600.0, prior=Prior(sigma=5e-5, mean=1e-4))}
    kw = dict(coordinates="E", params=GLSParameters(chunk_s=1200.0, tol=1e-20, covariance_tol=1e-20),
              template_covariance=True, templates=templates)
    res = make_maps(halves[comm.rank :: comm.size], 16, comm=comm, **kw)
    ref = make_maps(halves, 16, **kw)
    assert all(abs(res.templates["thermal"][k] - v) < 1e-9 for k, v in ref.templates["thermal"].items())
    assert abs(res.templates["hk"] - ref.templates["hk"]) < 1e-12 and abs(ref.templates["hk"] - 2e-4) < 1e-12
    for a, b in zip(res.templates["drift"], ref.templates["drift"][comm.rank :: comm.size]):
        assert np.abs(a - b).max() < 1e-9
    seen = ref.maps != hp.UNSEEN
    assert np.abs(res.maps[seen] - ref.maps[seen]).max() < 1e-8 * np.abs(ref.maps[seen]).max()
    c, c0 = res.template_covariance["matrix"], ref.template_covariance["matrix"]
    assert np.abs(c - c0).max() < 1e-6 * np.abs(c0).max()

    cal_data = data[:3]  # with 4 ranks, one has no data
    kw = dict(coordinates="E", params=GLSParameters(chunk_s=1200.0, tol=1e-20),
              calibration=CalibrationParameters(gain_period_s=1200.0, n_iter=4,
                                                prior=Prior(sigma=1e-3, mean={"d0": 1.01, "d1": 0.99, "d2": 1.0})))
    cal_data = [dataclasses.replace(d, name=f"d{i}") for i, d in enumerate(cal_data)]
    res = make_maps(cal_data[comm.rank :: comm.size], 16, comm=comm, **kw)
    gains = comm.gather(res.gains)
    if comm.rank == 0:
        ref = make_maps(cal_data, 16, **kw).gains
        for r in range(comm.size):
            for g, g0 in zip(gains[r], ref[r :: comm.size]):
                assert np.abs(g - g0).max() < 1e-9


def test_more_ranks_than_pixels():
    """With MPI some ranks may own no pixels at all: same result as serial."""
    comm = MPI.COMM_WORLD
    rng = np.random.default_rng(0)
    ns, nchunk = 256, 2 * comm.size
    pix = rng.integers(0, 3, (nchunk, ns))  # 3 pixels: with 4+ ranks some own none
    psi = rng.uniform(0, np.pi, (nchunk, ns))
    w = np.tile(one_over_f_weights(ns, 10.0, 1.0, 0.0, 1.0), (nchunk, 1))
    tod = rng.normal(size=(nchunk, ns))
    mine = slice(comm.rank, None, comm.size)
    g = GLS(pix[mine], psi[mine], w[mine], comm=comm, min_pol_rcond=0.0)
    m, _ = g.solve(tod[mine], tol=1e-20)
    if comm.rank == 0:
        ms, _ = GLS(pix, psi, w, min_pol_rcond=0.0).solve(tod, tol=1e-20)
        assert np.allclose(m, ms, rtol=1e-10, atol=0)


def test_mpi_count_check():
    from pysanepic.gls import _check_mpi_count

    _check_mpi_count(12 * 4096**2 * 7)  # nside 4096: fine
    with pytest.raises(ValueError, match="nside 4096"):
        _check_mpi_count(12 * 8192**2 * 7)


def test_flags_mpi():
    """Flagged samples spread over the ranks: same maps as serial."""
    comm = MPI.COMM_WORLD
    rng = np.random.default_rng(2)
    ns, nchunk, npix = 512, 3 * comm.size, 40
    pix = rng.integers(0, npix, (nchunk, ns))
    psi = rng.uniform(0, np.pi, (nchunk, ns))
    w = np.tile(one_over_f_weights(ns, 10.0, 1.0, 0.5, 1.0, 0.01), (nchunk, 1))
    tod = rng.normal(size=(nchunk, ns))
    flags = rng.random((nchunk, ns)) < 0.05
    flags[0, 20:26] = flags[1, 80:120] = True
    pix[flags] = (-1 - np.arange(ns))[None].repeat(nchunk, 0)[flags]  # one unknown per sample
    mine = slice(comm.rank, None, comm.size)
    from pysanepic import NO_UNKNOWNS, Polynomial
    from pysanepic.gaps import _flag_runs

    def polynomials(rule):
        runs = [_flag_runs(f) for f in flags]
        return [np.column_stack([a, b, Polynomial(ncoeff=rule)._counts(b - a, 10.0)]) for a, b in runs]

    rules = [("sample", None), ("polynomial", None), ("polynomial", 3),
             ("polynomial", lambda n, fs: 1 + np.ceil(n / fs / 2).astype(int)),
             ("polynomial", lambda n, fs: np.maximum(1, n - 1)), ("none", None)]
    for unknowns, rule in rules:
        # "none": the same finite TOD (filled) on every partition, no unknowns.
        labels = np.where(flags, NO_UNKNOWNS, pix) if unknowns == "none" else pix
        polys = polynomials(rule) if unknowns == "polynomial" else None
        g = GLS(labels[mine], psi[mine], w[mine], comm=comm, min_pol_rcond=0.0,
                polynomials=None if polys is None else polys[mine])
        m, info = g.solve(tod[mine], tol=1e-24)
        assert info["converged"]
        if unknowns == "none":
            assert g.nflag == 0
        if comm.rank == 0:
            ms, _ = GLS(labels, psi, w, min_pol_rcond=0.0, polynomials=polys).solve(tod, tol=1e-24)
            assert np.allclose(m, ms, rtol=1e-9, atol=1e-12 * np.abs(ms).max())


def test_flags0_rank_without_flags_mpi():
    """flags0 given, x0=None, only rank 0 has flagged samples, verbose only on
    rank 0: the collective steps of the PCG stay in step (no hang), same maps
    as serial."""
    comm = MPI.COMM_WORLD
    rng = np.random.default_rng(4)
    ns, nchunk, npix = 512, 2 * comm.size, 40
    pix = rng.integers(0, npix, (nchunk, ns))
    psi = rng.uniform(0, np.pi, (nchunk, ns))
    w = np.tile(one_over_f_weights(ns, 10.0, 1.0, 0.5, 1.0, 0.01), (nchunk, 1))
    tod = rng.normal(size=(nchunk, ns))
    pix[0, 100:160] = -1 - np.arange(60)  # chunk 0 only: rank 0
    mine = slice(comm.rank, None, comm.size)
    kw = {"min_pol_rcond": 0.0, "flag_preconditioner": "sine"}
    g = GLS(pix[mine], psi[mine], w[mine], comm=comm, **kw)
    assert (g.nflag > 0) == (comm.rank == 0)
    m, info = g.solve(tod[mine], tol=1e-24, flags0=np.ones(g.nflag), verbose=comm.rank == 0)
    assert info["converged"]
    if comm.rank == 0:
        ms, _ = GLS(pix, psi, w, **kw).solve(tod, tol=1e-24)
        assert np.allclose(m, ms, rtol=1e-9, atol=1e-12 * np.abs(ms).max())


def test_conditional_fill_mpi():
    """Conditional means, also for groups and padding, are partition invariant."""
    from pysanepic import (CommonMode, DetectorData, DetectorGroup, Gaps, GLSParameters,
                          OneOverFNoise, Pointing, make_maps)

    comm = MPI.COMM_WORLD
    rng = np.random.default_rng(37)
    ns, fs = 300, 10.
    sky = rng.normal(size=(3, 12))
    groups = []
    for _ in range(comm.size + 1):
        dets = []
        for _ in range(2):
            pix = rng.integers(12, size=ns)
            psi = rng.uniform(-np.pi, np.pi, size=ns)
            tod = sky[0, pix] + sky[1, pix] * np.cos(2 * psi) + sky[2, pix] * np.sin(2 * psi)
            tod += rng.normal(0, 1e-4, ns)
            flags = np.zeros(ns, bool)
            flags[3:8] = flags[100:120] = True
            dets.append(DetectorData(tod=np.where(flags, np.nan, tod), flags=flags,
                                    pointing=Pointing(pix=pix, psi=psi, nside=1, coordinates="E"),
                                    sampling_rate_hz=fs, noise=OneOverFNoise(net_ukrts=40., fknee_hz=0.5, fmin_hz=0.05)))
        groups.append(DetectorGroup(detectors=dets, modes=[CommonMode(coupling=np.array([1., 0.8]),
                      noise=OneOverFNoise(net_ukrts=60., fknee_hz=0.8, fmin_hz=0.05))]))
    params = GLSParameters(gaps=Gaps(unknowns=None, fill="conditional_mean", margin_fill="conditional_mean"), pad_s=0.5,
                           angle_dtype=np.float64, tol=1e-20)
    for grouped in (False, True):
        data = groups if grouped else [d for g in groups for d in g.detectors]
        result = make_maps(data[comm.rank::comm.size], 1, coordinates="E", params=params, sky_model=sky, comm=comm)
        assert result.converged
        if comm.rank == 0:
            ref = make_maps(data, 1, coordinates="E", params=params, sky_model=sky)
            assert np.array_equal(result.hit_map, ref.hit_map)
            assert np.allclose(result.maps, ref.maps, rtol=1e-10, atol=1e-10)
            assert result.fill_iterations == ref.fill_iterations > 0  # maximum over the ranks



def test_estimate_noise_mpi():
    """The spectrum of a detector whose DetectorData are spread over the ranks
    is the same as in serial."""
    from pysanepic import estimate_noise
    from pysanepic.mapmaker import MapResult
    from builders import noise_data

    comm = MPI.COMM_WORLD
    nside, fs, chunk = 8, 10.0, 2000
    rng = np.random.default_rng(16)
    sky = random_sky(rng, nside)
    data = noise_data(rng, nside, sky, fs, chunk, 8, lambda f: 1 + (0.1 / f) ** 1.5, 1e-4)
    truth = MapResult(maps=sky, hit_map=None, nside=nside, coordinates="E", iterations=0, converged=True, residuals=None)
    mine = estimate_noise(data[comm.rank :: comm.size], truth, chunk_s=chunk / fs, comm=comm)
    if comm.rank == 0:
        ref = estimate_noise(data, truth, chunk_s=chunk / fs)
        assert sorted(mine) == sorted(ref)
        for k in ref:
            assert np.allclose(mine[k].psd, ref[k].psd, rtol=1e-12) and np.allclose(mine[k].freqs_hz, ref[k].freqs_hz)


def test_estimate_noise_subpixel_mpi():
    """With the gradient and the Hessian in the result, the TOD model of
    estimate_noise is computed once per node, in read-only arrays shared by
    its ranks, and the spectra are the serial ones."""
    from pysanepic import estimate_noise
    from pysanepic.mapmaker import MapResult, _TODModel
    from builders import noise_data

    comm = MPI.COMM_WORLD
    nside, fs, chunk = 8, 10.0, 2000
    rng = np.random.default_rng(17)
    sky = random_sky(rng, nside)
    npix = 12 * nside**2
    gradient, hessian = 0.1 * rng.normal(size=(2, npix)), 0.01 * rng.normal(size=(3, npix))
    data = noise_data(rng, nside, sky, fs, chunk, 8, lambda f: 1 + (0.1 / f) ** 1.5, 1e-4)
    truth = MapResult(maps=sky, hit_map=None, nside=nside, coordinates="E", iterations=0, converged=True,
                      residuals=None, gradient=gradient, hessian=hessian)
    serial = _TODModel.from_result(truth, 1)
    model = _TODModel.from_result(truth, 1, comm)
    assert np.array_equal(model.maps, serial.maps) and np.array_equal(model.sub, serial.sub)
    assert model.maps.flags.writeable == model.sub.flags.writeable == (comm.size == 1)
    mine = estimate_noise(data[comm.rank :: comm.size], truth, chunk_s=chunk / fs, comm=comm)
    if comm.rank == 0:
        ref = estimate_noise(data, truth, chunk_s=chunk / fs)
        assert sorted(mine) == sorted(ref)
        for k in ref:
            assert np.allclose(mine[k].psd, ref[k].psd, rtol=1e-12)


def test_detector_groups_mpi():
    """DetectorGroups on different ranks (each group on one rank) = serial."""
    import healpy as hp

    from pysanepic import CommonMode, DetectorGroup, GLSParameters, OneOverFNoise, make_maps
    from builders import group_data

    comm = MPI.COMM_WORLD
    nside, fs, chunk = 8, 10.0, 2000
    rng = np.random.default_rng(19)
    sky = random_sky(rng, nside)
    own = OneOverFNoise(net_ukrts=50.0, fknee_hz=0.05, alpha=1.0, fmin_hz=1e-3)
    mode = OneOverFNoise(net_ukrts=20.0, fknee_hz=0.5, alpha=2.0, fmin_hz=1e-3)
    groups = []
    for _ in range(3):
        coupling = rng.uniform(0.8, 1.2, 3)
        dets = group_data(rng, nside, sky, fs, chunk, 3, own, mode, coupling)
        groups.append(DetectorGroup(detectors=dets, modes=[CommonMode(coupling=coupling, noise=mode)]))
    for nc in (0, 2):  # also with the two-level preconditioner
        kw = dict(coordinates="E", params=GLSParameters(chunk_s=chunk / fs, tol=1e-20, coarse_nside=nc))
        res = make_maps(groups[comm.rank :: comm.size], nside, comm=comm, **kw)
        if comm.rank == 0:
            ref = make_maps(groups, nside, **kw)
            seen = ref.maps != hp.UNSEEN
            assert np.abs(res.maps[seen] - ref.maps[seen]).max() < 1e-8 * np.abs(ref.maps[seen]).max()
            assert abs(res.iterations - ref.iterations) <= 1


def test_estimate_common_modes_mpi():
    """Groups of the same detectors on different ranks: same estimate as serial."""
    from pysanepic import CommonMode, DetectorGroup, GLSParameters, OneOverFNoise, estimate_noise, make_maps
    from builders import group_data

    comm = MPI.COMM_WORLD
    nside, fs, chunk = 8, 10.0, 4000
    rng = np.random.default_rng(23)
    sky = random_sky(rng, nside)
    own = OneOverFNoise(net_ukrts=50.0, fknee_hz=0.05, alpha=1.0, fmin_hz=1e-3)
    mode = OneOverFNoise(net_ukrts=30.0, fknee_hz=0.2, alpha=1.5, fmin_hz=1e-3)
    coupling = rng.uniform(0.6, 0.9, 4)
    groups = [DetectorGroup(detectors=group_data(rng, nside, sky, fs, chunk, 2, own, mode, coupling), modes=[CommonMode(coupling=coupling, noise=mode)])
              for _ in range(3)]
    kw = dict(chunk_s=chunk / fs, nbins=12)
    first = make_maps(groups, nside, coordinates="E", params=GLSParameters(chunk_s=chunk / fs, tol=1e-10))
    est = estimate_noise(groups[comm.rank :: comm.size], first, comm=comm, **kw)
    if comm.rank == 0:
        ref = estimate_noise(groups, first, **kw)
        names = tuple(d.name for d in groups[0].detectors)
        assert np.allclose(est[names][0].coupling, ref[names][0].coupling, rtol=1e-8)
        assert np.allclose(est[names][0].noise.psd, ref[names][0].noise.psd, rtol=1e-8)
        assert all(np.allclose(est[n].psd, ref[n].psd, rtol=1e-8) for n in names)

def test_estimate_noise_calibrated_mpi():
    """estimate_noise of a calibrated make_maps with templates per period,
    the DetectorData spread over the ranks (gains and amplitudes of this rank):
    the serial spectra."""
    from pysanepic import CalibrationParameters, GLSParameters, Template, estimate_noise, make_maps
    from builders import CHUNK, FS, NSIDE, PERIOD, estimate_noise_data

    comm = MPI.COMM_WORLD
    data = estimate_noise_data(True, "period")
    kw = dict(coordinates="E", params=GLSParameters(chunk_s=CHUNK / FS, tol=1e-14),
              calibration=CalibrationParameters(gain_period_s=CHUNK / FS, n_iter=3),
              templates={"thermal": Template(period_s=PERIOD / FS)})
    mine = data[comm.rank :: comm.size]
    est = estimate_noise(mine, make_maps(mine, NSIDE, comm=comm, **kw), chunk_s=CHUNK / FS, nbins=30, comm=comm)
    if comm.rank == 0:
        ref = estimate_noise(data, make_maps(data, NSIDE, **kw), chunk_s=CHUNK / FS, nbins=30)
        assert sorted(est) == sorted(ref)
        for k in ref:
            assert np.allclose(est[k].psd, ref[k].psd, rtol=1e-6)


def test_node_shared_map():
    """Ranks on fake nodes: placed cyclically on two nodes (rank r on node
    r % 2, nodes of different sizes with an odd number of ranks), or one node
    per rank. Each node owns a contiguous pixel range, its ranks share one map
    (the same memory), and with a different number of chunks per rank (some
    with none: empty rounds) and flagged samples the solution is the serial one."""
    from pysanepic import node as nodemod

    world = MPI.COMM_WORLD
    rng = np.random.default_rng(1)
    ns, nchunk = 512, max(world.size * (world.size - 1) // 2, 1)
    pix = rng.integers(0, 200, (nchunk, ns))
    pix[::3, 100:110] = -1  # flagged samples: unknowns local to the rank
    psi = rng.uniform(0, np.pi, (nchunk, ns))
    w = np.tile(one_over_f_weights(ns, 10.0, 1.0, 0.0, 1.0), (nchunk, 1))
    tod = rng.normal(size=(nchunk, ns))
    first = world.rank * (world.rank - 1) // 2
    mine = slice(first, first + max(world.rank, world.size == 1))  # rank r has r chunks: rank 0 none
    ms = GLS(pix, psi, w, min_pol_rcond=0.0).solve(tod, tol=1e-20)[0] if world.rank == 0 else None
    # full_maps "rank": the maps of the ranks of a node summed in shared memory, then those of the nodes
    for fake, full_maps in ((lambda r: r % 2, "node"), (lambda r: r, "node"), (lambda r: r % 2, "rank"), (lambda r: 0, "rank")):
        comm = world.Dup()  # a new communicator: not the cached Node of COMM_WORLD
        nodemod._TEST_NODE = fake
        try:
            g = GLS(pix[mine], psi[mine], w[mine], comm=comm, min_pol_rcond=0.0, full_maps=full_maps)
            m, _ = g.solve(tod[mine], tol=1e-20)
            nd = g._node
            assert "ranks" not in nd._wins  # freed after the solve
            # the node's ranks own consecutive slots of pixels
            assert nd.comm.allgather(nd.pixels.rank) == list(range(nd.first, nd.first + nd.comm.size))
            # one map per node: what its rank 0 writes, the others read
            work = nd.work("test", 1)
            nd.barrier()
            if nd.comm.rank == 0:
                work[0] = 1000.0 + nd.first
            nd.barrier()
            assert work[0] == 1000.0 + nd.first
            if g._node_maps:
                # the solution is one read-only map per node, freed by a later
                # output once no rank of the node references it
                wins = [win for win, ref in nd._outs if ref() is m]
                assert len(wins) == 1 and not m.flags.writeable
                if world.rank == 0:
                    assert np.allclose(m, ms, rtol=1e-10, atol=0)
                del m
                hits = g.full(g.hits)
                assert wins[0] not in [win for win, _ in nd._outs]
                assert np.array_equal(hits[g.lo : g.hi], g.hits) and not hits.flags.writeable
            elif world.rank == 0:
                assert np.allclose(m, ms, rtol=1e-10, atol=0)
        finally:
            nodemod._TEST_NODE = None
    # P^T in one set of rounds per group of chunks: one thread per rank (all the
    # chunks of a rank in one group, or groups of 2: a different number of sets
    # of rounds per rank), or the batches of the worker threads
    from pysanepic import gls as glsmod

    budget = glsmod._ROUND_BYTES
    nodemod._TEST_NODE = lambda r: r % 2
    try:
        for nthreads, rb in ((1, budget), (1, 16 * ns * 2), (2, budget)):
            glsmod._ROUND_BYTES = rb
            g = GLS(pix[mine], psi[mine], w[mine], comm=world.Dup(), min_pol_rcond=0.0, nthreads=nthreads, full_maps="node")
            m, _ = g.solve(tod[mine], tol=1e-20)
            if world.rank == 0:
                assert np.allclose(m, ms, rtol=1e-10, atol=0)
    finally:
        nodemod._TEST_NODE = None
        glsmod._ROUND_BYTES = budget


if __name__ == "__main__":
    test_mpi_matches_serial()
    test_make_maps_mpi_padding()
    test_qu_only_mpi()
    test_flag_refills_mpi()
    test_make_maps_mpi_subpixel_sky_model()
    test_more_ranks_than_pixels()
    test_mpi_count_check()
    test_flags_mpi()
    test_flags0_rank_without_flags_mpi()
    test_conditional_fill_mpi()
    test_estimate_noise_mpi()
    test_estimate_noise_subpixel_mpi()
    test_detector_groups_mpi()
    test_estimate_common_modes_mpi()
    test_calibration_mpi()
    test_calibration_ecm_mpi()
    test_bandpass_mpi()
    test_tod_templates_mpi()
    test_priors_mpi()
    test_estimate_noise_calibrated_mpi()
    test_node_shared_map()
    if MPI.COMM_WORLD.rank == 0:
        print("ok")
