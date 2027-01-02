"""Gains and maps of CalibrationParameters(method="linear") and "ecm" on the same simulated data.

LiteBIRD-like scan without HWP, constant gains (1 % rms), a pixelized sky (CMB-like, with the solar
dipole), the orbital dipole as DetectorData.dipole, runs of flagged samples with glitches, and 1/f
noise generated over the whole run (continuous across the chunks, not circular in them: the case where the
margins matter). Runs:

- known_zero, known_refill: true gains, margins of zeros (Gaps()) or refills with conditional means;
- linear: margins of zeros, the flagged samples marginalized;
- known_extrapolate, linear_extrapolate (not in the default --runs): as known_zero and linear, with
  Gaps(margin_fill="extrapolate"), without refills;
- ecm: the gains fitted in the refills.

known_* separate what the margins change in the maps from what the calibration does. Rank 0 prints
and writes to --out the gain errors, the spectra of map - truth and the times; the detectors are split
across the MPI processes.

mpirun -n 8 python tools/benchmark_calibration_methods.py --days 365 --out results.json
"""

import argparse
import dataclasses
import json
import time

import healpy as hp
import numpy as np

from pysanepic import CalibrationParameters, DetectorData, Gaps, GLSParameters, OneOverFNoise, Pointing, make_maps

try:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD if MPI.COMM_WORLD.size > 1 else None
except ImportError:
    comm = None
rank, size = (0, 1) if comm is None else (comm.rank, comm.size)

DAY = 86400.0


def scan(t, beta):
    """(theta, phi, psi) and unit vectors of a boresight at `beta` from the spin axis (45 deg from the
    anti-Sun axis, precession 192.348 min, spin 20 min), in Ecliptic; psi: the scan direction."""
    lam, prec, spin = 2 * np.pi * t / (365.25 * DAY), 2 * np.pi * t / (192.348 * 60), 2 * np.pi * t / 1200.0
    al = np.radians(45.0)
    a = np.array([-np.cos(lam), -np.sin(lam), 0 * t])
    w = np.array([np.sin(lam), -np.cos(lam), 0 * t])
    z = np.array([0 * t, 0 * t, 1 + 0 * t])
    r = np.cos(prec) * z + np.sin(prec) * w
    axis = np.cos(al) * a + np.sin(al) * r
    e1, e2 = -np.sin(al) * a + np.cos(al) * r, -np.sin(prec) * z + np.cos(prec) * w
    b = np.cos(beta) * axis + np.sin(beta) * (np.cos(spin) * e1 + np.sin(spin) * e2)
    s = -np.sin(spin) * e1 + np.cos(spin) * e2
    theta, phi = np.arccos(np.clip(b[2], -1, 1)), np.arctan2(b[1], b[0]) % (2 * np.pi)
    th = s[0] * np.cos(theta) * np.cos(phi) + s[1] * np.cos(theta) * np.sin(phi) - s[2] * np.sin(theta)
    return theta, phi, np.arctan2(-s[0] * np.sin(phi) + s[1] * np.cos(phi), th), b


def noise_tod(n, fs, net, fknee, alpha, fmin, rng):
    """Noise with the PSD of OneOverFNoise (toast), generated over n samples at once."""
    f = np.fft.rfftfreq(n, 1 / fs)
    f[0] = f[1]
    shape = (f**alpha + fknee**alpha) / (f**alpha + fmin**alpha)
    return np.fft.irfft(np.fft.rfft(rng.normal(size=n)) * np.sqrt(shape), n) * net * np.sqrt(fs) * 1e-6


def sky_maps(nside, rng_seed):
    """CMB-like I/Q/U [K]: D_l = 1000 (I) and 1 (E) uK^2."""
    ell = np.arange(3 * nside)
    flat = np.where(ell >= 2, 2 * np.pi / np.maximum(ell * (ell + 1.0), 1), 0.0) * 1e-12
    np.random.seed(rng_seed)
    return np.array(hp.synfast([1000 * flat, flat, 0 * flat, 0 * flat], nside, new=True))


def build(args):
    """The DetectorData of this rank, the true gains of all the detectors, the true maps and the solar dipole."""
    n = int(round(args.days * DAY * args.fs))
    sky = sky_maps(args.nside, args.seed)
    solar = 3.36e-3 * np.array([-0.97, 0.21, -0.11]) / np.linalg.norm([-0.97, 0.21, -0.11])
    dipole = solar @ np.array(hp.pix2vec(args.nside, np.arange(12 * args.nside**2)))
    truth = sky.copy()
    truth[0] += dipole
    gains = 1 + (0.0 if args.unit_gains else 0.01) * np.random.default_rng([args.seed, 999]).normal(size=args.detectors)
    model = OneOverFNoise(net_ukrts=args.net, fknee_hz=args.fknee, alpha=args.alpha, fmin_hz=args.fmin)
    data = []
    t = np.arange(n) / args.fs
    lam = 2 * np.pi * t / (365.25 * DAY)
    for k in range(rank, args.detectors, size):
        rng = np.random.default_rng([args.seed, k])
        theta, phi, psi, b = scan(t, np.radians(50.0 + 0.5 * (k // 2 - args.detectors // 4)))
        orb = 2.7e-4 * (b[0] * np.sin(lam) - b[1] * np.cos(lam))
        pix = hp.ang2pix(args.nside, theta, phi)
        pol = np.radians(45.0 * (k // 2 % 2) + 90.0 * (k % 2))  # pairs at 0/90 and 45/135 deg
        angle = psi + pol
        tod = truth[0, pix] + truth[1, pix] * np.cos(2 * angle) + truth[2, pix] * np.sin(2 * angle) + orb
        noise = noise_tod(n, args.fs, args.net, args.fknee, args.alpha, args.fmin, rng)
        tod = gains[k] * tod + (0 if args.noiseless else noise)
        flags = np.zeros(n, bool)
        for s0 in rng.integers(0, n - 60, int(args.flagged * n / 30.5)):
            flags[s0 : s0 + rng.integers(1, 61)] = True
        tod[flags] += 1.0
        data.append(DetectorData(tod=tod, flags=flags, name=f"det{k}", pointing=Pointing(pix=pix.astype(np.int32), psi=psi, nside=args.nside, coordinates="E"),
                                 sampling_rate_hz=args.fs, noise=model, pol_angle_rad=pol, dipole=orb))
    return data, gains, truth, dipole


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, default in dict(days=365.0, fs=1.0, net=40.0, fknee=0.02, alpha=1.0, fmin=1e-5, chunk_s=DAY, pad_s=4 * 3600.0,
                              flagged=0.05, tol=1e-12).items():
        p.add_argument(f"--{name}", type=float, default=default)
    for name, default in dict(nside=128, detectors=8, seed=0, refills=400, acceleration=5).items():
        p.add_argument(f"--{name}", type=int, default=default)
    p.add_argument("--runs", nargs="+", choices=["known_zero", "known_extrapolate", "known_refill", "linear", "linear_extrapolate", "ecm"],
                   default=["known_zero", "known_refill", "linear", "ecm"])
    p.add_argument("--out", required=True)
    p.add_argument("--unit_gains", action="store_true", help="true gains of 1, the starting point of the fits")
    p.add_argument("--noiseless", action="store_true", help="signal only, with the same noise weights")
    p.add_argument("--gain_tol", type=float, help="of the ecm (default: that of CalibrationParameters)")
    p.add_argument("--fill_tol", type=float, default=1e-12)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    data, gains, truth, dipole = build(args)
    mine = gains[rank :: size]
    zero = Gaps()
    refill = Gaps(unknowns="offset", fill="conditional_mean", margin_fill="conditional_mean", refill_iterations=args.refills,
                  refill_tol=1 / 30, refill_acceleration=args.acceleration, first_guess=dipole,
                  fill_tol=args.fill_tol, fill_maxiter=5000)
    results = {"args": vars(args), "ranks": size}
    for run in args.runs:
        known = run.startswith("known")
        gaps = (Gaps(margin_fill="extrapolate") if run.endswith("_extrapolate") else
                zero if run in ("known_zero", "linear") else refill)
        cal = None if known else CalibrationParameters(gain_period_s=np.inf, **(
            dict(method="ecm", gain_tol=args.gain_tol) if run == "ecm" else dict(n_iter=10, gain_tol=1e-8)))
        dets = [dataclasses.replace(d, tod=d.tod / g - d.dipole, dipole=None) for d, g in zip(data, mine)] if known else data
        if comm is not None:
            comm.Barrier()
        t0 = time.perf_counter()
        res = make_maps(dets, args.nside, coordinates="E", comm=comm, calibration=cal, verbose=args.verbose,
                        params=GLSParameters(chunk_s=args.chunk_s, pad_s=args.pad_s, gaps=gaps, tol=args.tol))
        seconds = time.perf_counter() - t0
        del dets
        g = None
        if not known:
            parts = [[float(x[0]) for x in res.gains]] if comm is None else comm.gather([float(x[0]) for x in res.gains])
            if rank == 0:
                g = np.empty(args.detectors)
                for r, x in enumerate(parts):
                    g[r::size] = x
        if rank:
            continue
        seen = (res.maps != hp.UNSEEN).all(axis=0)
        diff = np.where(seen, res.maps - truth, 0.0)
        diff[:, seen] -= diff[:, seen].mean(axis=1, keepdims=True)
        cl = hp.anafast(diff, lmax=2 * args.nside, iter=1)[:3] / seen.mean() * 1e12  # noise + calibration [uK^2]
        out = dict(seconds=seconds, converged=bool(res.converged), iterations=res.iterations, solves=getattr(res, "solve_iterations", None),
                   calibration_iterations=res.calibration_iterations, fsky=float(seen.mean()), cl=cl.tolist(),
                   rms_uk=(diff[:, seen].std(axis=1) * 1e6).tolist())
        line = f"{run:18s} {seconds:7.1f} s converged {res.converged}"
        if g is not None:
            e = g / gains - 1
            out.update(gains=g.tolist(), gain_error=e.tolist())
            line += f" gains: common {e.mean():+.2e} relative rms {(e - e.mean()).std():.2e} max {np.abs(e).max():.2e} ({res.calibration_iterations} it.)"
        line += " | C_l of map - truth, l 2-10, 11-30, 31-100 [uK^2]:"
        for name, c in zip(("TT", "EE", "BB"), cl):
            line += f" {name} " + " ".join(f"{c[a : b + 1].mean():.3e}" for a, b in ((2, 10), (11, 30), (31, 100)) if a < c.size)
        print(line, flush=True)
        results[run] = out
        with open(args.out, "w") as f:  # after each run: a job out of time keeps the others
            json.dump(results, f)


if __name__ == "__main__":
    main()
