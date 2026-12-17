#ifndef SANEPIC_INPAINT_H
#define SANEPIC_INPAINT_H

#include <cmath>
#include <fftw3.h>
#include <map>

/*  inpaint_gaps  (options -q 2 and -G)

    Fill the gaps of a data segment of n samples with the mean of the noise
    conditional on the other samples y (expectation step of the EM
    map-making, Eq. 12 of the note, on data from which m' was subtracted):

        x = -[N^-1]_xx^-1 [N^-1]_xy y

    N^-1 is the one of compute_Nm1d: circulant on the n samples, applied as
    rfft, times Sp[k] (k = 0 .. n/2), inverse rfft. The gaps are ngap runs of
    consecutive samples on the circle: run g has the samples
    (start[g] + j) % n, j = 0 .. len[g] - 1 (the two margins are one run of
    2 marge samples: right margin, then left one; a run of flagged samples is
    another one). The values of data on the gaps are not used.

    Solved by PCG; preconditioner: for each run, the inverse of its block
    approximated with the orthonormal DST-I, S diag(1 / lambda_k) S,
    lambda_k the eigenvalue of N^-1 at the frequency k / (2 (len + 1)) (as in
    pysanepic's conditional_gap_fill). Stops when |r|^2 <= tol |b|^2.

    Returns the number of iterations, or -1 if not converged after maxiter
    (the gaps then hold the last iterate).
*/
inline long inpaint_gaps(double *data, long n, const long *start, const long *len, long ngap,
                         const double *Sp, double tol = 1e-12, long maxiter = 1000)
{
  long L = 0, Lmax = 0, g, j, k;
  for (g = 0; g < ngap; g++) {
    L += len[g];
    if (len[g] > Lmax)
      Lmax = len[g];
  }
  if (L <= 0)
    return 0;
  const long nf = n / 2 + 1;

  double *t = fftw_alloc_real(n);
  fftw_complex *f = fftw_alloc_complex(nf);
  double *s = fftw_alloc_real(Lmax);
  fftw_plan fwd = fftw_plan_dft_r2c_1d(n, t, f, FFTW_ESTIMATE);
  fftw_plan bwd = fftw_plan_dft_c2r_1d(n, f, t, FFTW_ESTIMATE);
  std::map<long, fftw_plan> dst;  // one DST-I plan per run length
  for (g = 0; g < ngap; g++)
    if (dst.find(len[g]) == dst.end())
      dst[len[g]] = fftw_plan_r2r_1d(len[g], s, s, FFTW_RODFT00, FFTW_ESTIMATE);

  long *pos = new long[L];  // position on the gaps -> sample
  for (g = 0, j = 0; g < ngap; g++)
    for (k = 0; k < len[g]; k++)
      pos[j++] = (start[g] + k) % n;

  double *x = new double[L], *b = new double[L], *r = new double[L];
  double *z = new double[L], *p = new double[L], *q = new double[L];
  double *inv = new double[L];

  // t -> N^-1 t (unnormalized FFTW: eigenvalues n Sp[k])
  auto filter = [&]() {
    fftw_execute(fwd);
    for (k = 0; k < nf; k++) {
      f[k][0] *= Sp[k];
      f[k][1] *= Sp[k];
    }
    fftw_execute(bwd);
  };
  // out = [N^-1]_xx v
  auto apply = [&](const double *v, double *out) {
    for (k = 0; k < n; k++)
      t[k] = 0.0;
    for (j = 0; j < L; j++)
      t[pos[j]] = v[j];
    filter();
    for (j = 0; j < L; j++)
      out[j] = t[pos[j]];
  };
  // out = S diag(inv) S v on each run, with S = RODFT00 / sqrt(2 (len + 1))
  auto precondition = [&](const double *v, double *out) {
    long o = 0;
    for (long gg = 0; gg < ngap; gg++) {
      long l = len[gg];
      for (j = 0; j < l; j++)
        s[j] = v[o + j];
      fftw_execute(dst[l]);
      for (j = 0; j < l; j++)
        s[j] *= inv[o + j];
      fftw_execute(dst[l]);
      for (j = 0; j < l; j++)
        out[o + j] = s[j] / (2.0 * (l + 1));
      o += l;
    }
  };
  auto dot = [&](const double *u, const double *v) {
    double sum = 0.0;
    for (j = 0; j < L; j++)
      sum += u[j] * v[j];
    return sum;
  };

  // b = -[N^-1]_xy y
  for (k = 0; k < n; k++)
    t[k] = data[k];
  for (j = 0; j < L; j++)
    t[pos[j]] = 0.0;
  filter();
  for (j = 0; j < L; j++)
    b[j] = -t[pos[j]];

  // DST-I mode k + 1 of a run of length l has the frequency (k + 1) / (2 (l + 1)): rfft bin (k + 1) n / (2 (l + 1))
  for (g = 0, j = 0; g < ngap; g++)
    for (k = 0; k < len[g]; k++, j++) {
      double fp = double(k + 1) * double(n) / (2.0 * (len[g] + 1));
      long i0 = long(fp);
      double w = fp - i0;
      double sp = (i0 + 1 < nf) ? (1.0 - w) * Sp[i0] + w * Sp[i0 + 1] : Sp[nf - 1];
      inv[j] = 1.0 / (double(n) * sp);
    }

  double bb = dot(b, b), rr = bb, rz;
  long iter = 0;
  for (j = 0; j < L; j++) {
    x[j] = 0.0;
    r[j] = b[j];
  }
  if (bb > 0) {
    precondition(r, z);
    for (j = 0; j < L; j++)
      p[j] = z[j];
    rz = dot(r, z);
    while (iter < maxiter) {
      apply(p, q);
      double alpha = rz / dot(p, q);
      for (j = 0; j < L; j++) {
        x[j] += alpha * p[j];
        r[j] -= alpha * q[j];
      }
      iter++;
      rr = dot(r, r);
      if (iter % 10 == 0 || rr <= tol * bb) {  // the true residual, before stopping
        apply(x, q);
        for (j = 0; j < L; j++)
          r[j] = b[j] - q[j];
        rr = dot(r, r);
        if (rr <= tol * bb)
          break;
      }
      precondition(r, z);
      double rz_new = dot(r, z);
      for (j = 0; j < L; j++)
        p[j] = z[j] + rz_new / rz * p[j];
      rz = rz_new;
    }
  }
  for (j = 0; j < L; j++)
    data[pos[j]] = x[j];

  fftw_destroy_plan(fwd);
  fftw_destroy_plan(bwd);
  for (auto &pl : dst)
    fftw_destroy_plan(pl.second);
  fftw_free(t);
  fftw_free(f);
  fftw_free(s);
  delete[] pos;
  delete[] x;
  delete[] b;
  delete[] r;
  delete[] z;
  delete[] p;
  delete[] q;
  delete[] inv;
  return rr <= tol * bb ? iter : -1;
}

/*  inpaint_margins  (option -q 2)

    The margins of a data segment, data[0 .. ns + 2 marge - 1] =
    (marge generated samples, ns data samples, marge generated samples): on
    the circle one gap of 2 marge samples (right margin, then left one).
*/
inline long inpaint_margins(double *data, long ns, long marge, const double *Sp,
                            double tol = 1e-12, long maxiter = 1000)
{
  if (marge <= 0)
    return 0;
  long start = ns + marge, len = 2 * marge;
  return inpaint_gaps(data, ns + 2 * marge, &start, &len, 1, Sp, tol, maxiter);
}

#endif
