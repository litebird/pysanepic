"""Thread control: OMP_NUM_THREADS / nthreads, same result for any thread count."""

import healpy as hp
import numba
import numpy as np
import pytest
from builders import iqu_tod, random_sky, scan

from pysanepic import DetectorData, GLSParameters, OneOverFNoise, Pointing, TabulatedNoise, make_maps, resolve_nthreads
from pysanepic.gls import numba_threads


@pytest.mark.parametrize("private", [True, False])
@pytest.mark.parametrize("nthreads", [2, 4])
def test_chunk_workers_repeat_with_different_completion_order(monkeypatch, private, nthreads):
    """Repeated RHS/A products must not depend on which worker finishes first.

    Exercise maps, shared/local templates and disjoint high-order ACT cuts,
    including both private-map and pixel-range accumulation paths.
    """
    import threading
    import time

    import pysanepic.gls as kernels
    from pysanepic import GLS

    rng = np.random.default_rng(91)
    nc, ns, npix = 12, 128, 6
    pix = rng.integers(npix, size=(nc, ns))
    pix[:, 20:40] = -1
    tod = rng.normal(size=(nc, ns)) * np.logspace(-3, 3, nc)[:, None]
    templates = rng.normal(size=(nc, ns, 2))
    monkeypatch.setattr(kernels, "_PRIVATE_MAPS_BYTES", 4e9 if private else 0)
    g = GLS(pix, None, np.ones((nc, ns // 2 + 1)), nthreads=nthreads,
            flag_method="act", flag_sampling_rate_hz=10., act_ncoeff=19,
            templates=[(k, templates[k, :, 0], 0) for k in range(nc)],
            shared_templates=[(k, templates[k, :, 1], 0) for k in range(nc)])
    v = rng.normal(size=g._nsky + g.nflag + g.namp + g._nsh_loc)
    # Compile and allocate before controlling the completion order.
    g._apply(tod=tod)
    g._apply(v)
    original = g._chunk_tod
    delayed = 0
    barrier = threading.Barrier(nthreads)

    def chunk_tod(k, *args, **kwargs):
        if k < nthreads:
            barrier.wait(timeout=10)
            if k == delayed:
                time.sleep(.025)
        return original(k, *args, **kwargs)

    monkeypatch.setattr(g, "_chunk_tod", chunk_tod)
    for kw in ({"tod": tod}, {"v": v}):
        delayed = 0
        barrier = threading.Barrier(nthreads)
        ref = g._apply(**kw)
        delayed = 1
        barrier = threading.Barrier(nthreads)
        repeated = g._apply(**kw)
        np.testing.assert_array_equal(repeated, ref)


@pytest.mark.parametrize("order", [0, 2])
def test_samples_shared_by_threads(monkeypatch, order):
    """Without private accumulators (over their budgets) the threads share the
    samples of each chunk by pixels: the coverage and P^T are those of one
    thread bit by bit, with flagged and excluded samples."""
    import pysanepic.gls as kernels
    from pysanepic import GLS
    from pysanepic.gls import EXCLUDED

    rng = np.random.default_rng(17)
    nc, ns, npix = 5, 70_000, 500  # chunks long enough for a sort in parallel
    pix = (npix * rng.random((nc, ns)) ** 3).astype(np.int32)  # uneven hits
    pix[:, 1000:1500] = -1 - np.arange(500)
    pix[:, 30_000:30_100] = EXCLUDED
    psi = rng.uniform(0, np.pi, (nc, ns))
    offsets = tuple(rng.uniform(-0.5, 0.5, (nc, ns)) for _ in range(2)) if order else None
    monkeypatch.setattr(kernels, "_PRIVATE_MAPS_BYTES", 0)
    monkeypatch.setattr(kernels, "_COVERAGE_BYTES", 0)
    res = []
    for n in (1, 2, 3):
        g = GLS(pix, psi, np.ones((nc, ns // 2 + 1)), nthreads=n, offsets=offsets, subpixel_order=order)
        v = np.random.default_rng(3).normal(size=g._nsky + g.nflag)
        res.append((g._cov, g._apply(v, exact=True)))
        assert bool(g._orders) == (n > 1)
        g._free()
        assert not g._orders
    for cov, x in res[1:]:
        np.testing.assert_array_equal(cov, res[0][0])
        np.testing.assert_array_equal(x, res[0][1])


@pytest.mark.parametrize("fft_dtype", [np.float64, np.float32])
@pytest.mark.parametrize("one_unknown_per_run", [False, True])
def test_last_chunks_split_among_threads(monkeypatch, fft_dtype, one_unknown_per_run):
    """7 chunks on 4 threads: the last 3 are split among all the threads, with
    the products of whole chunks; not if several samples share an unknown."""
    import pysanepic.gls as kernels
    from pysanepic import GLS

    rng = np.random.default_rng(17)
    nc, ns, npix = 7, 1000, 200
    pix = rng.integers(npix, size=(nc, ns))
    pix[:, 240:560] = -1 if one_unknown_per_run else -1 - np.arange(320)  # across the bounds of the parts
    pix[2, 700:720] = kernels.EXCLUDED
    psi, gamma = rng.uniform(0, np.pi, (nc, ns)), rng.uniform(0.6, 1, (nc, ns))
    values, columns = rng.normal(size=(nc, ns)), rng.normal(size=(nc, ns, 2))
    labels = np.arange(ns) // 300

    def gls(share):
        monkeypatch.setattr(kernels, "_FFT_SHARE", share)
        g = GLS(pix, psi, np.tile(1 / (1 + 1 / (1.0 + np.arange(ns // 2 + 1))), (nc, 1)),
                pol_efficiency=gamma, nthreads=4, fft_dtype=fft_dtype, offsets=(values, columns[..., 0]), subpixel_order=2,
                templates=[(k, values[k], labels + 4 * k) for k in range(nc)] + [(k, columns[k, :, 1], 28) for k in range(nc)],
                shared_templates=[(k, columns[k], np.arange(2)) for k in range(nc)])
        v = np.random.default_rng(3).normal(size=g._nsky + g.nflag + g.namp + g._nsh_loc)
        return g, [g._apply(v), g._apply(tod=list(values)), g._apply(v)]

    g, ref = gls(10.0)
    assert g._plan[1] == []
    g, out = gls(0.4)
    assert len(g._plan[1]) == (0 if one_unknown_per_run else 3)
    assert np.array_equal(out[0], out[2])
    for a, b in zip(out, ref):
        assert np.abs(a - b).max() < 1e-13 * np.abs(b).max()


def test_worker_batches():
    """Every chunk once; a tail only when the chunks do not fill the workers."""
    from pysanepic.gls import _worker_batches

    for sizes, nw, ntail in (([5] * 12, 7, 5), ([5] * 14, 7, 0), ([5] * 4, 7, 0), ([5] * 12, 1, 0), ([5] * 13, 7, 6),
                             ([9, 1, 1, 1, 1, 1], 2, 0)):
        batches, tail = _worker_batches(sizes, nw, True)
        assert len(tail) == ntail and sorted(sum(batches, tail)) == list(range(len(sizes)))
        assert _worker_batches(sizes, nw, False)[1] == []


def test_resolve_nthreads(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert resolve_nthreads() == 1  # default: one thread per process, as litebird_sim
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    assert resolve_nthreads() == 3
    assert resolve_nthreads(2) == 2  # explicit value wins


def test_numba_threads_restores():
    before = numba.get_num_threads()
    with numba_threads(1):
        assert numba.get_num_threads() == 1
    assert numba.get_num_threads() == before


def test_same_result_any_thread_count():
    nside, n, fs = 16, 60_000, 10.0
    rng = np.random.default_rng(0)
    sky = random_sky(rng, nside)
    data = []
    for pol_angle in [0.0, np.pi / 4, np.pi / 8]:
        theta, phi, psi = scan(n, rng)
        p = hp.ang2pix(nside, theta, phi)
        a = psi + pol_angle
        tod = iqu_tod(sky, p, a) + rng.normal(0, 1e-4, n)
        data.append(
            DetectorData(
                tod=tod, pointing=Pointing(theta=theta, phi=phi, psi=psi, coordinates="E"), sampling_rate_hz=fs,
                noise=OneOverFNoise(net_ukrts=40.0, fknee_hz=0.05, alpha=1.0, fmin_hz=1e-4), pol_angle_rad=pol_angle,
            )
        )
    # coordinates="G" exercises the numba rotation kernel and ducc0 with threads
    one = make_maps(data, nside, coordinates="G", params=GLSParameters(chunk_s=1200.0), nthreads=1)
    four = make_maps(data, nside, coordinates="G", params=GLSParameters(chunk_s=1200.0), nthreads=4)
    assert one.iterations == four.iterations
    seen = one.maps != hp.UNSEEN
    assert np.array_equal(four.maps != hp.UNSEEN, seen)
    assert np.allclose(one.maps[seen], four.maps[seen], rtol=0, atol=1e-10 * np.abs(one.maps[seen]).max())
