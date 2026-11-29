from __future__ import annotations

import math

import numba as nb
import numpy as np

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


@nb.njit(cache=True)
def _t_logpdf(e, h, nu):
    return (
        math.lgamma(0.5 * (nu + 1.0))
        - math.lgamma(0.5 * nu)
        - 0.5 * math.log(math.pi * (nu - 2.0))
        - 0.5 * math.log(h)
        - 0.5 * (nu + 1.0) * math.log(1.0 + e * e / ((nu - 2.0) * h))
    )


@nb.njit(cache=True)
def _posterior(u, pi, m, sj):
    a = math.log(1.0 - pi) - 0.5 * u * u
    z = (u - m) / sj
    b = math.log(pi) - 0.5 * z * z - math.log(sj)
    top = max(a, b)
    lse = top + math.log(math.exp(a - top) + math.exp(b - top))
    return lse, math.exp(b - lse)


@nb.njit(cache=True)
def run(r, mu, omega, alpha, gamma, beta, nu, pbar, m, s, rho, aj, gj, prho, pg, student, h0):
    n = r.shape[0]
    ll = np.empty(n)
    h = np.empty(n)
    w = np.zeros(n)
    pis = np.zeros(n)
    eps = np.empty(n)
    hc = h0
    hj = 0.0
    pi = pbar
    sj = math.sqrt(1.0 + s * s)
    for t in range(n):
        ht = hc + hj
        if ht < 1e-12:
            ht = 1e-12
        h[t] = ht
        pis[t] = pi
        sd = math.sqrt(ht)
        e = r[t] - mu
        if pbar > 0.0:
            u = e / sd + pi * m
            lse, wt = _posterior(u, pi, m, sj)
            ll[t] = lse - LOG_SQRT_2PI - 0.5 * math.log(ht)
            et = e - pi * m * sd
        elif student:
            ll[t] = _t_logpdf(e, ht, nu)
            wt = 0.0
            et = e
        else:
            ll[t] = -LOG_SQRT_2PI - 0.5 * math.log(ht) - 0.5 * e * e / ht
            wt = 0.0
            et = e
        w[t] = wt
        eps[t] = et
        neg = 1.0 if et < 0.0 else 0.0
        e2 = et * et
        hc = omega + beta * hc + (alpha + gamma * neg) * (1.0 - wt) * e2
        hj = rho * hj + (aj + gj * neg) * wt * e2
        if pbar > 0.0:
            pi = (1.0 - prho) * pbar + (prho - pg) * pi + pg * wt
    return ll, h, w, eps, pis


@nb.njit(cache=True)
def simulate(n, mu, omega, alpha, gamma, beta, nu, pbar, m, s, rho, aj, gj, prho, pg, student, h0, burn, seed):
    np.random.seed(seed)
    total = n + burn
    out = np.empty(total)
    jumps = np.zeros(total)
    hc = h0
    hj = 0.0
    pi = pbar
    sj = math.sqrt(1.0 + s * s)
    for t in range(total):
        ht = hc + hj
        sd = math.sqrt(ht)
        if pbar > 0.0:
            if np.random.random() < pi:
                x = m + sj * np.random.standard_normal()
                jumps[t] = 1.0
            else:
                x = np.random.standard_normal()
            et = sd * (x - pi * m)
            _, wt = _posterior(x, pi, m, sj)
        elif student:
            x = np.random.standard_t(nu) * math.sqrt((nu - 2.0) / nu)
            et = sd * x
            wt = 0.0
        else:
            et = sd * np.random.standard_normal()
            wt = 0.0
        out[t] = mu + et
        neg = 1.0 if et < 0.0 else 0.0
        e2 = et * et
        hc = omega + beta * hc + (alpha + gamma * neg) * (1.0 - wt) * e2
        hj = rho * hj + (aj + gj * neg) * wt * e2
        if pbar > 0.0:
            pi = (1.0 - prho) * pbar + (prho - pg) * pi + pg * wt
    return out[burn:], jumps[burn:]
