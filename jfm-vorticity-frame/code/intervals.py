"""Paired ratio confidence sets with independent cubes as sampling units."""

import numpy as np
from scipy.stats import t


def cluster(x, y, g):
    ix, ids = np.unique(g, return_inverse=True)
    scale = len(ix) / len(x)
    return np.bincount(ids, weights=x) * scale, np.bincount(ids, weights=y) * scale


def fieller(x, y, q, one=False):
    m = len(x)
    mx, my = x.mean(), y.mean()
    vx, cxy, vy = np.cov(x, y, ddof=1)[[0, 0, 1], [0, 1, 1]] / m
    a = my * my - q * q * vy
    b = mx * my - q * q * cxy
    c = mx * mx - q * q * vx
    if one and a <= 0:
        return [[None, None]]
    disc = b * b - a * c
    if a == 0:
        if b == 0:
            return [[None, None]] if c <= 0 else []
        return [[c / (2 * b), None]] if b > 0 else [[None, c / (2 * b)]]
    if disc < 0:
        return [[None, None]] if a < 0 else []
    lo, hi = sorted(((b - np.sqrt(disc)) / a, (b + np.sqrt(disc)) / a))
    if a < 0:
        return [[None, lo], [hi, None]]
    return [[lo, None if one else hi]]


def critical(p, df):
    return float(t.ppf(p, df))


def estimate(x, y, g=None, one=False, fieller_always=False):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if not len(x):
        return dict(n=0, units=0, estimate=None, interval=[], method="no support")
    if g is None:
        g = np.arange(len(x))
    xx, yy = cluster(x, y, g)
    m = len(xx)
    R = float(x.mean() / y.mean()) if y.mean() != 0 else None
    res = dict(
        n=len(x),
        units=m,
        estimate=R,
        median_x=float(np.median(x)),
        interval=[],
        method="insufficient units",
    )
    if R is None or m < 2:
        return res
    q = critical(0.95 if one else 0.975, m - 1)
    cv = yy.std(ddof=1) / abs(yy.mean())
    sd = (xx - R * yy).std(ddof=1) / abs(yy.mean())
    se = sd / np.sqrt(m)
    use = fieller_always or cv > 1 / 3
    interval = fieller(xx, yy, q, one) if use else [[R - q * se, None if one else R + q * se]]
    res.update(
        method="Fieller" if use else "delta",
        df=m - 1,
        quantile=q,
        cv_y=cv,
        se=se,
        unit_sd=sd,
        interval=interval,
    )
    return res


def three(interval, ref, tol):
    if len(interval) == 1:
        l, h = interval[0]
        if l is not None and h is not None and l >= ref - tol and h <= ref + tol:
            return "equals"
    if interval and all(
        (h is not None and h < ref - tol) or (l is not None and l > ref + tol) for l, h in interval
    ):
        return "differs"
    return "not_decided"
