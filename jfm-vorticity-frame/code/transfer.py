"""Two-sample comparison at matched spatial resolution."""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import t, ttest_ind


def ratio(x, y, coverage=0.95, invert=False):
    x, y = x[np.isfinite(x) & np.isfinite(y)], y[np.isfinite(x) & np.isfinite(y)]
    r = x.mean() / y.mean()
    n = len(x)
    crit = t.ppf((1 + coverage) / 2, n - 1)
    influence = r + (x - r * y) / y.mean()
    cv = y.std(ddof=1) / abs(y.mean())
    if cv > 1 / 3 or invert:

        def f(s):
            z = x - s * y
            return abs(z.mean()) - crit * z.std(ddof=1) / np.sqrt(n)

        if abs(y.mean()) <= crit * y.std(ddof=1) / np.sqrt(n):
            raise ValueError("unbounded Fieller branch reached on released comparison")
        roots = []
        for sign in (-1, 1):
            width = 0.01
            while f(r + sign * width) <= 0:
                width *= 2
            roots.append(brentq(f, *sorted([r, r + sign * width]), xtol=5.0e-15))
        ci = roots
    else:
        delta = crit * influence.std(ddof=1) / np.sqrt(n)
        ci = [r - delta, r + delta]
    return r, ci, influence, cv


def result(obs, ref, margins):
    status = []
    res = []
    for c, margin in enumerate(margins):
        a, h, y = obs[:, c, :].T
        b, k, w = ref[:, c, :].T
        one = ratio(a, y)
        two = ratio(b, w)
        if max(one[3], two[3]) <= 1 / 3:
            ci = list(ttest_ind(one[2], two[2], equal_var=False).confidence_interval())
        else:
            u = ratio(a, y, 0.975, True)[1]
            v = ratio(b, w, 0.975, True)[1]
            ci = [u[0] - v[1], u[1] - v[0]]
        exc = ratio(h, y)
        mx = ratio(k, w)
        stop = (-0.1 <= exc[1][0] and exc[1][1] <= 0.1 or exc[1][1] < 0) and mx[1][0] > 0.1
        eq = ci[0] >= -margin and ci[1] <= margin
        status.append((stop, eq))
        res.append(
            dict(
                cell=c + 18,
                contrast=one[0] - two[0],
                ci=ci,
                target_excess=exc[1],
                matched_excess=mx[1],
                eq=eq,
                stop=stop,
            )
        )
    return (
        "fail"
        if all(v[0] for v in status)
        else "pass"
        if all(v[1] for v in status)
        else "not_decided"
    ), res
