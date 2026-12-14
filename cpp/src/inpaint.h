#ifndef SANEPIC_INPAINT_H
#define SANEPIC_INPAINT_H

#include <cmath>
#include <fftw3.h>

/*  inpaint_margins  (option -q 2)

    Fill the margins of a data segment, data[0 .. ns + 2 marge - 1] =
    (marge generated samples, ns data samples, marge generated samples), with
    the mean of the noise conditional on the data samples y:

        x = -[N^-1]_xx^-1 [N^-1]_xy y

    (expectation step of the EM map-making, no signal estimate: m' = 0).
    N^-1 is the one of compute_Nm1d: circulant on the nsmarg samples, applied
    as rfft, times Sp[k] (k = 0 .. nsmarg/2), inverse rfft. On the circle the
    two margins are one gap of 2 marge samples (right margin, then left one).

    Solved by PCG; preconditioner: the inverse of the gap block approximated
    with the orthonormal DST-I, S diag(1 / lambda_k) S, lambda_k the eigenvalue
    of N^-1 at the frequency k / (2 (2 marge + 1)) (as in pysanepic's
    conditional_gap_fill). Stops when |r|^2 <= tol |b|^2.

    Returns the number of iterations, or -1 if not converged after maxiter
    (the margins then hold the last iterate).
*/
inline long inpaint_margins(double *data, long ns, long marge, const double *Sp,
                            double tol = 1e-12, long maxiter = 1000)
{
  if (marge <= 0)
    return 0;
  const long n = ns + 2 * marge, nf = n / 2 + 1, L = 2 * marge;

  double *t = fftw_alloc_real(n);
  fftw_complex *f = fftw_alloc_complex(nf);
  double *s = fftw_alloc_real(L);
  fftw_plan fwd = fftw_plan_dft_r2c_1d(n, t, f, FFTW_ESTIMATE);
  fftw_plan bwd = fftw_plan_dft_c2r_1d(n, f, t, FFTW_ESTIMATE);
  fftw_plan dst = fftw_plan_r2r_1d(L, s, s, FFTW_RODFT00, FFTW_ESTIMATE);

  double *x = new double[L], *b = new double[L], *r = new double[L];
  double *z = new double[L], *p = new double[L], *q = new double[L];
  double *inv = new double[L];
  long j, k;

  // position on the gap -> sample: right margin, then left margin
#define GAP(j) ((j) < marge ? ns + marge + (j) : (j) - marge)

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
      t[GAP(j)] = v[j];
    filter();
    for (j = 0; j < L; j++)
      out[j] = t[GAP(j)];
  };
  // out = S diag(inv) S v, with S = RODFT00 / sqrt(2 (L + 1))
  auto precondition = [&](const double *v, double *out) {
    for (j = 0; j < L; j++)
      s[j] = v[j];
    fftw_execute(dst);
    for (j = 0; j < L; j++)
      s[j] *= inv[j];
    fftw_execute(dst);
    for (j = 0; j < L; j++)
      out[j] = s[j] / (2.0 * (L + 1));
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
    t[GAP(j)] = 0.0;
  filter();
  for (j = 0; j < L; j++)
    b[j] = -t[GAP(j)];

  // DST-I mode k + 1 has the frequency (k + 1) / (2 (L + 1)): rfft bin (k + 1) n / (2 (L + 1))
  for (k = 0; k < L; k++) {
    double pos = double(k + 1) * double(n) / (2.0 * (L + 1));
    long i0 = long(pos);
    double w = pos - i0;
    double sp = (i0 + 1 < nf) ? (1.0 - w) * Sp[i0] + w * Sp[i0 + 1] : Sp[nf - 1];
    inv[k] = 1.0 / (double(n) * sp);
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
    data[GAP(j)] = x[j];
#undef GAP

  fftw_destroy_plan(fwd);
  fftw_destroy_plan(bwd);
  fftw_destroy_plan(dst);
  fftw_free(t);
  fftw_free(f);
  fftw_free(s);
  delete[] x;
  delete[] b;
  delete[] r;
  delete[] z;
  delete[] p;
  delete[] q;
  delete[] inv;
  return rr <= tol * bb ? iter : -1;
}

#endif
