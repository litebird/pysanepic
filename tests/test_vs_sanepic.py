"""Validation of pysanepic.

test_noiseless_recovers_sky: always runs; noiseless data must give back the
input sky (up to the I monopole, which SANEPIC's DC weighting leaves free).

test_matches_cpp_sanepic: runs if the C++ code is built (make -C cpp ARCH=mac)
or SANEPIC_BIN points to a sanepic executable; maps must agree with the C++ ones.

Run with: pytest tests/   (or: python tests/test_vs_sanepic.py)
"""

import dataclasses
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import healpy as hp
import numpy as np
import pytest

from pysanepic import GLS, DetectorData, Gaps, GLSParameters, Pointing, make_maps
from pysanepic.sanepic_io import noise_weights, pointingshift, read_bolometer_info, read_inputs, read_map

ROOT = Path(__file__).parents[1]
NS, NSEG, NSIDE, DETS = 4096, 16, 16, ["det0", "det1"]


def _simulate(outdir, *extra):
    subprocess.run(
        [sys.executable, ROOT / "tools/simulate_sanepic_inputs.py", outdir, *extra],
        check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def _clean_mpi_env():
    """Environment for launching mpirun from a process that may already have
    initialized MPI (e.g. test_mpi.py in the same pytest run): OpenMPI refuses to
    start a nested mpirun if the runtime variables of the parent are inherited."""
    return {
        k: v for k, v in os.environ.items()
        if not k.startswith(("OMPI_", "PMIX_", "PRTE_")) or "_MCA_rmaps" in k
    }


def _solve(d, **kwargs):
    inp = read_inputs(d, f"{d}/pointings_", f"{d}/bolometer_info.txt", DETS, f"{d}/iSpf_", NS, NS, NSEG, NSIDE)
    tol = kwargs.pop("tol", 1e-15)
    g = GLS(inp["pix"], inp["psi"], inp["weights"], **kwargs)
    m, info = g.solve(inp["tod"], tol=tol)
    return g.to_healpix(m, NSIDE, fill=0.0), info


def test_noiseless_recovers_sky():
    with tempfile.TemporaryDirectory() as d:
        _simulate(d, "--noiseless")
        # Solve Q/U everywhere: with noiseless data even poorly covered pixels are
        # exact, while pixels solved for I only would leave unmodelled signal
        maps, _ = _solve(d, min_pol_rcond=0.0)
        sky = np.load(f"{d}/truth.npz")["sky"]
    for i in range(3):
        seen = maps[i] != 0
        err = maps[i][seen] - sky[i][seen]
        assert np.abs(err - err.mean()).max() < 5e-4, i  # CG tol limits a few ill-conditioned pixels
        if i > 0:
            assert abs(err.mean()) < 1e-4, i


def test_matches_cpp_sanepic():
    exe = os.environ.get("SANEPIC_BIN", ROOT / "cpp/sanepic")
    if not Path(exe).exists():
        print(f"{exe} not found, skipping C++ comparison")
        return
    with tempfile.TemporaryDirectory() as d:
        _simulate(d)
        run = subprocess.run(
            ["mpirun", "-n", "5", exe, "-F", d, "-Z", f"{d}/pointings_", "-X", f"{d}/bolometer_info.txt",
             "-d", "2", "-C", "det0", "-C", "det1", "-k", f"{d}/iSpf_", "-u", str(NS), "-l", str(NS),
             "-n", str(NSEG), "-N", str(NSIDE), "-p", "1", "-E", "0", "-h", "0", "-i", "0",
             "-e", "ref", "-O", f"{d}/map"],
            capture_output=True, text=True, env=_clean_mpi_env(),
        )
        assert run.returncode == 0, f"SANEPIC failed:\n{run.stdout[-2000:]}\n{run.stderr[-2000:]}"
        # Same preconditioner and stopping rule as SANEPIC, so the PCG path is the same
        maps, _ = _solve(d, preconditioner="jacobi", min_pol_rcond=0.0)
        ref = np.array([read_map(f"{d}/map_{c}_ref_1", NSIDE) for c in "IQU"])
    assert np.array_equal(maps != 0, ref != 0), (
        f"solved pixels I/Q/U: python {(maps != 0).sum(axis=1)}, C++ {(ref != 0).sum(axis=1)}\n"
        f"C++ log tail:\n{run.stdout[-2000:]}\n{run.stderr[-1000:]}"
    )
    for i in range(3):
        scale = np.abs(ref[i]).max()
        assert np.abs(maps[i] - ref[i]).max() < 1e-5 * scale, i


def test_solve_bb():
    """GLS.solve(bb=...): the residuals divided by that norm(b)^2 instead of
    this b's (SANEPIC's var00 of the first solve, for the global iterations);
    info["bb"] is the one used."""
    with tempfile.TemporaryDirectory() as d:
        _simulate(d)
        inp = read_inputs(d, f"{d}/pointings_", f"{d}/bolometer_info.txt", DETS, f"{d}/iSpf_", NS, NS, NSEG, NSIDE)
    g = GLS(inp["pix"], inp["psi"], inp["weights"], preconditioner="jacobi")
    m, info = g.solve(inp["tod"], tol=1e-15)
    assert info["bb"] > 0 and info["residuals"][0] == 1.0
    m4, info4 = g.solve(inp["tod"], tol=1e-15, bb=4 * info["bb"])
    assert info4["bb"] == 4 * info["bb"]
    k = min(len(info["residuals"]), len(info4["residuals"]))
    np.testing.assert_allclose(info4["residuals"][:k], info["residuals"][:k] / 4, rtol=1e-6)
    assert info4["iterations"] <= info["iterations"]  # stops when norm(r)^2 <= 4 tol norm(b)^2


class _SanepicNoise:
    """The inverse noise spectrum of the C++ code on the FFT grid of a chunk."""

    def __init__(self, path):
        self.path = path

    def weights(self, ns, fs):
        return noise_weights(self.path, NS, ns)


def _detectors(d, flag_ext):
    """The DetectorData of the simulation, read as SANEPIC reads it, with the flags of flag_<det><flag_ext>.bi."""
    n, fs = NS * NSEG, 19.0  # simulate_sanepic_inputs.py --fsamp
    ra, dec, psib = (np.fromfile(f"{d}/pointings_{c}.bi") for c in ("ra", "dec", "psi"))
    offx, offy, psidet = read_bolometer_info(f"{d}/bolometer_info.txt", DETS)
    out = []
    for k, det in enumerate(DETS):
        theta, phi, psi = pointingshift(offx[k], offy[k], np.pi / 2 - dec, ra, psib)
        pix = hp.ang2pix(NSIDE, theta, np.fmod(phi + 2 * np.pi, 2 * np.pi))
        flags = np.fromfile(f"{d}/flag_{det}{flag_ext}.bi", np.uint8, count=n) != 0
        out.append(DetectorData(tod=np.fromfile(f"{d}/data_{det}.bi", count=n), flags=flags, name=det,
                                pointing=Pointing(pix=pix, psi=psi + psidet[k], nside=NSIDE, coordinates="E"),
                                sampling_rate_hz=fs, noise=_SanepicNoise(f"{d}/iSpf_{det}")))
    return out


def _add_flags(d):
    """flag_<det>_f.bi: runs of 1 to 60 samples, some across segment boundaries, with glitches in the TOD."""
    rng = np.random.default_rng(7)
    for det in DETS:
        flags = np.zeros(NS * NSEG, np.uint8)
        for s0 in np.r_[rng.integers(0, NS * NSEG - 60, 80), np.arange(1, NSEG) * NS - 10]:
            flags[s0 : s0 + rng.integers(1, 61)] = 1
        flags.tofile(f"{d}/flag_{det}_f.bi")
        tod = np.fromfile(f"{d}/data_{det}.bi")
        tod[flags != 0] += 1e5
        tod.tofile(f"{d}/data_{det}.bi")


def _run_cpp_refills(exe, d, margin, niter, *extra):
    """C++ -q 2 -G -y niter: the PCG iterations of each global iteration, as printed, and the output."""
    cmd = ["mpirun", "-n", "4", exe, "-F", d, "-Z", f"{d}/pointings_", "-X", f"{d}/bolometer_info.txt",
           "-d", "2", "-C", "det0", "-C", "det1", "-k", f"{d}/iSpf_", "-u", str(NS), "-l", str(NS),
           "-n", str(NSEG), "-N", str(NSIDE), "-p", "1", "-E", "0", "-h", "0", "-i", "0",
           "-e", "ref", "-O", f"{d}/map", "-m", str(margin), "-q", "2", "-G", "_f", "-y", str(niter), *extra]
    run = subprocess.run(cmd, capture_output=True, text=True, env=_clean_mpi_env())
    assert run.returncode == 0, f"SANEPIC failed:\n{run.stdout[-2000:]}\n{run.stderr[-2000:]}"
    counts = []
    for line in run.stdout.splitlines():
        if line.startswith("iter = 0,"):
            counts.append(0)
        elif line.startswith("iter =") and counts:
            counts[-1] += 1
    return counts, run.stdout


@pytest.mark.parametrize("reduce", [0.0, 30.0])
def test_matches_cpp_flags_inpaint_iterations(reduce):
    """Runs of flagged samples and margins inpainted, then global iterations on
    the previous maps (C++ -q 2 -G -y [-Y]; Gaps(unknowns="offset",
    fill="conditional_mean", margin_fill="conditional_mean",
    refill_iterations[, refill_tol=1/Y])): the same PCG iterations at every
    global iteration and the same maps. -S 2: only the maps of the global
    iterations 0, 2 and the last are written."""
    exe = os.environ.get("SANEPIC_BIN", ROOT / "cpp/sanepic")
    if not Path(exe).exists():
        pytest.skip(f"{exe} not found")
    niter, margin, fs = (3 if not reduce else 12), 512, 19.0
    with tempfile.TemporaryDirectory() as d:
        _simulate(d)
        _add_flags(d)
        extra = ["-S", "2"] + (["-Y", f"{reduce:g}"] if reduce else [])
        counts, _ = _run_cpp_refills(exe, d, margin, niter, *extra)
        gaps = Gaps(unknowns="offset", fill="conditional_mean", margin_fill="conditional_mean",
                    refill_iterations=niter, refill_tol=1 / reduce if reduce else None,
                    refill_acceleration=0)
        params = GLSParameters(chunk_s=NS / fs, pad_s=margin / fs, gaps=gaps, preconditioner="jacobi", min_pol_rcond=0.0, tol=1e-15)
        res = make_maps(_detectors(d, "_f"), NSIDE, coordinates="E", params=params)
        last = len(counts) - 1
        written = sorted(int(f.name.rsplit("_", 1)[1]) - 1 for f in Path(d).glob("map_I_ref_*"))
        ref = np.array([read_map(f"{d}/map_{c}_ref_{last + 1}", NSIDE) for c in "IQU"])
    assert written == sorted({*range(0, last + 1, 2), last}), (written, counts)
    if reduce:
        assert last < niter, counts  # stopped by the criterion at the start of a global iteration
    assert len(res.solve_iterations) == len(counts), (res.solve_iterations, counts)
    # the same path, the sums in another order (FFTW / ducc0, MPI / threads): ~350 iterations agree to 1-2
    assert all(abs(a - b) <= max(2, 0.02 * b) for a, b in zip(res.solve_iterations, counts)), (res.solve_iterations, counts)
    maps = np.where(res.maps == hp.UNSEEN, 0.0, res.maps)
    assert np.array_equal(maps != 0, ref != 0)
    seen = ref[0] != 0
    diff = maps - ref
    diff[0][seen] -= diff[0][seen].mean()  # the I monopole is (almost) unconstrained
    print(f"PCG iterations python {res.solve_iterations}, C++ {counts}, max |diff| / max |ref| {np.abs(diff).max() / np.abs(ref).max():.1e}")
    # ~5e-7 here: Q/U solved in every pixel as in the C++ (no min_pol_rcond), some with few hits
    assert np.abs(diff).max() < 1e-5 * np.abs(ref).max(), np.abs(diff).max(axis=1)


def test_matches_cpp_refill_stagnation():
    """With a tol that is never reached, both codes stop on stagnation at the
    same refill (C++ -Y, Gaps.refill_tol) with the same maps. The loose
    fill_tol (C++ -Q) sets the floor of the residual, ~4e-18, above the
    rounding errors: there 2 r[k] / r[k - 20] goes from ~0.4 to ~1.4 in one
    refill, so the refill of the stop does not depend on the rounding."""
    exe = os.environ.get("SANEPIC_BIN", ROOT / "cpp/sanepic")
    if not Path(exe).exists():
        pytest.skip(f"{exe} not found")
    niter, margin, fs, tol, maxiter, fill_tol = 60, 512, 19.0, 1e-40, 400, 1e-7
    with tempfile.TemporaryDirectory() as d:
        _simulate(d)
        _add_flags(d)
        counts, out = _run_cpp_refills(exe, d, margin, niter, "-S", str(niter), "-Y", "30", "-T", str(tol),
                                       "-t", str(maxiter), "-Q", str(fill_tol))
        gaps = Gaps(unknowns="offset", fill="conditional_mean", margin_fill="conditional_mean",
                    refill_iterations=niter, refill_tol=1 / 30, refill_acceleration=0, fill_tol=fill_tol)
        params = GLSParameters(chunk_s=NS / fs, pad_s=margin / fs, gaps=gaps, preconditioner="jacobi",
                               min_pol_rcond=0.0, tol=tol, maxiter=maxiter)
        res = make_maps(_detectors(d, "_f"), NSIDE, coordinates="E", params=params)
        ref = np.array([read_map(f"{d}/map_{c}_ref_{len(counts)}", NSIDE) for c in "IQU"])
    print(f"PCG iterations python {res.solve_iterations}, C++ {counts}")
    assert "not 2 times below its value 20 global iterations before" in out
    assert 20 < len(counts) - 1 < niter and not res.converged, counts
    assert len(res.solve_iterations) == len(counts), (res.solve_iterations, counts)
    maps = np.where(res.maps == hp.UNSEEN, 0.0, res.maps)
    assert np.array_equal(maps != 0, ref != 0)
    seen = ref[0] != 0
    diff = maps - ref
    diff[0][seen] -= diff[0][seen].mean()  # the I monopole is (almost) unconstrained
    assert np.abs(diff).max() < 1e-5 * np.abs(ref).max(), np.abs(diff).max(axis=1)


def _add_gains_and_orbital_dipole(d, gains):
    """data_<det>.bi becomes g (data + o), with o an orbital-like dipole (the
    direction of each sample on a velocity turning 3 times over the run, not
    fixed on the sky), written to orbdip_<det> as the C++ -r reads it; the
    first guess guess_<I|Q|U> (C++ -V, Gaps.first_guess) is the input I, 0 in
    Q and U. Returns the dipole of each detector."""
    n = NS * NSEG
    ra, dec = (np.fromfile(f"{d}/pointings_{c}.bi") for c in ("ra", "dec"))
    b = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    # a velocity turning 3 times over the run in the plane of the spin axis (which turns once), tilted: along
    # the spin axis it would give a constant, degenerate with the I monopole
    turn = 2 * np.pi * 3 * np.arange(n) / n
    o = 3.0 * (b[0] * np.cos(turn) + b[1] * np.sin(turn) + 0.5 * b[2])  # co-pointed detectors: the same dipole
    dipoles = []
    for det, g in zip(DETS, gains):
        o.tofile(f"{d}/orbdip_{det}")
        tod = np.fromfile(f"{d}/data_{det}.bi")
        (g * (tod + o)).tofile(f"{d}/data_{det}.bi")
        dipoles.append(o)
    sky = np.load(f"{d}/truth.npz")["sky"]
    for c, m in zip("IQU", (sky[0], np.zeros_like(sky[1]), np.zeros_like(sky[2]))):
        m.astype(np.float64).tofile(f"{d}/guess_{c}")
    return dipoles


def test_matches_cpp_ecm_gains():
    """The gains fitted in the global iterations (C++ -r 1 -R 1 -x 1 -V,
    CalibrationParameters(method="ecm", lambda_step=True), Gaps.first_guess),
    with flags and margins inpainted: both codes stop at the same global
    iteration with the same gains and maps."""
    from pysanepic import CalibrationParameters

    exe = os.environ.get("SANEPIC_BIN", ROOT / "cpp/sanepic")
    if not Path(exe).exists():
        pytest.skip(f"{exe} not found")
    niter, margin, fs, gains = 60, 512, 19.0, [1.01, 0.99]
    with tempfile.TemporaryDirectory() as d:
        _simulate(d)
        dipoles = _add_gains_and_orbital_dipole(d, gains)
        _add_flags(d)
        counts, out = _run_cpp_refills(exe, d, margin, niter, "-S", str(niter), "-Y", "30", "-r", "1", "-R", "1",
                                       "-x", "1", "-V", f"{d}/guess_%s")
        gaps = Gaps(unknowns="offset", fill="conditional_mean", margin_fill="conditional_mean",
                    refill_iterations=niter, refill_tol=1 / 30, refill_acceleration=0, first_guess=np.fromfile(f"{d}/guess_I"))
        params = GLSParameters(chunk_s=NS / fs, pad_s=margin / fs, gaps=gaps, preconditioner="jacobi",
                               min_pol_rcond=0.0, tol=1e-15)
        dets = [dataclasses.replace(x, dipole=o) for x, o in zip(_detectors(d, "_f"), dipoles)]
        res = make_maps(dets, NSIDE, coordinates="E", params=params,
                        calibration=CalibrationParameters(method="ecm", gain_period_s=np.inf, gain_tol=np.inf))  # the stop of the C++
        ref = np.array([read_map(f"{d}/map_{c}_ref_{len(counts)}", NSIDE) for c in "IQU"])
    cpp_gains = {}
    for line in out.splitlines():
        if line.startswith("Gain det ") and " after lambda: " in line:
            cpp_gains[int(line.split()[2])] = float(line.rsplit(" ", 1)[1])
    fitted = np.array([g[0] for g in res.gains])
    cpp = np.array([cpp_gains[k] for k in range(len(DETS))])
    print(f"PCG iterations python {res.solve_iterations}, C++ {counts}; gains python {fitted}, C++ {cpp}")
    assert len(counts) - 1 < niter and res.converged, counts  # stopped by the criterion, not the limit
    assert len(res.solve_iterations) == len(counts), (res.solve_iterations, counts)
    assert np.abs(fitted - cpp).max() < 1e-7, (fitted, cpp)
    maps = np.where(res.maps == hp.UNSEEN, 0.0, res.maps)
    assert np.array_equal(maps != 0, ref != 0)
    seen = ref[0] != 0
    diff = maps - ref
    diff[0][seen] -= diff[0][seen].mean()  # the I monopole is (almost) unconstrained
    # ~1.4e-5: after ~20 global iterations the PCG paths part in a few nearly degenerate pixels (Q/U solved
    # everywhere, as in the C++); the gains still agree to ~3e-8
    assert np.abs(diff).max() < 3e-5 * np.abs(ref).max(), np.abs(diff).max(axis=1)


def test_block_preconditioner():
    """Block and Jacobi preconditioners converge to the same map; block is much faster."""
    with tempfile.TemporaryDirectory() as d:
        _simulate(d)
        block, info_b = _solve(d, preconditioner="block", tol=1e-20)
        jacobi, info_j = _solve(d, preconditioner="jacobi", tol=1e-20)
    assert info_b["iterations"] < info_j["iterations"] / 3, (info_b["iterations"], info_j["iterations"])
    diff = block - jacobi
    seen = block[0] != 0
    diff[0][seen] -= diff[0][seen].mean()  # the I monopole is (almost) unconstrained
    assert np.abs(diff).max() < 1e-6 * np.abs(jacobi).max()


if __name__ == "__main__":
    test_noiseless_recovers_sky()
    test_matches_cpp_sanepic()
    test_block_preconditioner()
    print("ok")
