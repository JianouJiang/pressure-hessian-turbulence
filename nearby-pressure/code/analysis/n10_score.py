#!/usr/bin/env python3
"""The test of section 6: is the pressure term generated near a point opposed by the viscous and forcing terms?  Uses the per-window sums of m5_mech.py.
  n10_score.py <folder of window files> <out.json> [--rules [closure.json]]
A: forecast built from the later evolution of each part of f and the stretching damping only, against the fitted forecast, by source distance.
B: the same with the later viscous and forcing terms added.   C: later terms integrated over 0-2 tau_eta, regressed on the initial parts from disjoint shells.
Intervals: delete-one-window jackknife, 95 %."""
import sys, glob, os, json, numpy as np
from scipy.stats import t as tdist
GN = ["low", "mid", "high"]; BAND = ["in4", "b4_8", "b8_16", "b16_40", "out40", "near8", "far8"]; DISJ = ["in4", "b4_8", "b8_16", "b16_40", "out40"]
def jk(fun, n):
    full = np.asarray(fun(np.arange(n)), float); reps = np.array([fun(np.delete(np.arange(n), i)) for i in range(n)], float)
    hw = tdist.ppf(0.975, n - 1) * np.sqrt((n - 1) / n * ((reps - reps.mean(0)) ** 2).sum(0)); return full, full - hw, full + hw
def main(d, outp, rules=False):
    Z = [np.load(f) for f in sorted(glob.glob(d + "/w*.npz")) if ".part" not in f]; n = len(Z); z0 = Z[0]; PRED = [str(x) for x in z0["pred"]]; HOR = list(z0["hor"]); dt = float(z0["dt"]); ix = PRED.index
    A = {k: np.array([z[k] for z in Z]) for k in ("GR", "XY", "YY", "XF", "XD", "XV", "GAL", "n")}
    def fit(ig, ih, cols, idx): ii = [ix(c) for c in cols]; return np.linalg.lstsq(A["GR"][idx][:, ig][:, ii][:, :, ii].sum(0), A["XY"][idx][:, ig, ih][:, ii].sum(0), rcond=None)[0]
    def nofit(ig, h, cols, idx, withV):
        ii = [ix(c) for c in cols]; Gm = A["GR"][idx][:, ig][:, ii][:, :, ii].sum(0); reg = lambda K: np.linalg.lstsq(Gm, A[K][idx][:, ig][:, :, ii].sum(0).T, rcond=None)[0].T
        Bf = reg("XF") + (reg("XV") if withV else 0); Bd = reg("XD"); Gb = A["GAL"][idx][:, ig].sum(0) / A["n"][idx][:, ig].sum(); nh = int(round(h / dt)); I = np.zeros((nh + 1, len(ii)))
        for i in range(1, nh + 1): w = np.full(i + 1, dt); w[0] = w[-1] = dt / 2; I[i] = (w[:, None] * Gb[i - np.arange(i + 1)][:, None] * Bf[:i + 1]).sum(0)
        wo = np.full(nh + 1, dt); wo[0] = wo[-1] = dt / 2; b = (wo[:, None] * (I + Bd[:nh + 1])).sum(0); b[cols.index("u")] += h; b[cols.index("au")] += -h * h; return b
    def gain(ig, ih, cols, bfun, idx):
        """R^2 gain of the band push over [u, au], pooled over the windows idx, coefficients from the other windows (leave-one-out inside idx)."""
        ii = [ix(c) for c in cols]; i0 = ii[:2]; num = den = num0 = 0.0
        for w in idx:
            o = np.array([x for x in idx if x != w]); b = bfun(cols, o); b0 = bfun(cols[:2], o); G = A["GR"][w, ig]; X = A["XY"][w, ig, ih]
            num += 2 * b @ X[ii] - b @ G[np.ix_(ii, ii)] @ b; num0 += 2 * b0 @ X[i0] - b0 @ G[np.ix_(i0, i0)] @ b0; den += A["YY"][w, ig, ih]
        return (num - num0) / den
    R = dict(windows=n, dir=d); ih = HOR.index(2.0)
    for ig, g in enumerate(GN):
        for k in BAND:
            cols = ["u", "au", k]
            c = lambda idx, V: nofit(ig, 2.0, cols, idx, V)[2] / fit(ig, ih, cols, idx)[2]
            cn = jk(lambda idx: c(idx, False), n); cv = jk(lambda idx: c(idx, True), n); allw = np.arange(n)
            gf = gain(ig, ih, cols, lambda cc, o: fit(ig, ih, cc, o), allw); g0 = gain(ig, ih, cols, lambda cc, o: nofit(ig, 2.0, cc, o, False), allw); g1 = gain(ig, ih, cols, lambda cc, o: nofit(ig, 2.0, cc, o, True), allw)
            R["%s %s" % (g, k)] = dict(c_noV=cn, c_V=cv, gain_fit=gf, ratio_noV=g0 / gf, ratio_V=g1 / gf)
            print("%-4s %-6s coefficient no-fit/fitted: without V %.2f [%.2f, %.2f], with V %.2f [%.2f, %.2f] | gain no-fit/fitted: without V %.2f, with V %.2f (fitted gain %.3f)" % (g, k, *cn, *cv, g0 / gf, g1 / gf, gf))
        cols = ["u", "au", "d"] + DISJ; ii = [ix(c) for c in cols]; k2 = int(round(2.0 / dt)); w = np.ones(k2 + 1) * dt; w[0] = w[-1] = dt / 2
        def resp(idx, K):
            Gm = A["GR"][idx][:, ig][:, ii][:, :, ii].sum(0); X = (w[:, None] * A[K][idx][:, ig, :k2 + 1][:, :, ii].sum(0)).sum(0); return np.linalg.solve(Gm, X)[3:]
        def at(idx, K, i): Gm = A["GR"][idx][:, ig][:, ii][:, :, ii].sum(0); return np.linalg.solve(Gm, A[K][idx][:, ig, i][:, ii].sum(0))[3:]
        prof = {t: at(np.arange(n), "XV", int(round(t / dt)))[0] for t in (0.0, 0.5, 1.0, 2.0)}; R["%s viscous response profile" % g] = {str(t): float(v) for t, v in prof.items()}
        print("%-4s viscous drive's response to the push within 4 eta at t = 0, 0.5, 1, 2 tau: %s (rate, not integrated)" % (g, " ".join("%+.3f" % v for v in prof.values())))
        rv = jk(lambda idx: resp(idx, "XV"), n); rf = jk(lambda idx: resp(idx, "XF"), n); R["%s viscous response" % g] = dict(bands=DISJ, V=[list(map(float, x)) for x in rv], push=[list(map(float, x)) for x in rf])
        print("%-4s response over 0-2 tau to the push of each band: viscous drive " % g + "  ".join("%s %+.2f [%+.2f,%+.2f]" % (b, rv[0][j], rv[1][j], rv[2][j]) for j, b in enumerate(DISJ)) + " | push itself " + "  ".join("%s %+.2f" % (b, rf[0][j]) for j, b in enumerate(DISJ)))
    # ---- shares cancelled by the viscous (+ forcing) drive, persistence, lag; all groups (low, mid, high scored; ctrl and unselected reported)
    GA = ["low", "mid", "high", "ctrl", "all"]; R["shares"] = {}
    for ig, g in enumerate(GA):
        cols = ["u", "au", "d"] + DISJ; ii = [ix(c) for c in cols]; k2 = int(round(2.0 / dt)); w = np.ones(k2 + 1) * dt; w[0] = w[-1] = dt / 2
        def coef(idx, K, i=None):
            Gm = A["GR"][idx][:, ig][:, ii][:, :, ii].sum(0)
            X = (w[:, None] * A[K][idx][:, ig, :k2 + 1][:, :, ii].sum(0)).sum(0) if i is None else A[K][idx][:, ig, i][:, ii].sum(0)
            return np.linalg.solve(Gm, X)[3:]
        sh = jk(lambda idx: -coef(idx, "XV") / coef(idx, "XF"), n)
        lag = jk(lambda idx: np.array([coef(idx, "XV", int(round(.5 / dt)))[0] / coef(idx, "XV", 0)[0]]), n)
        per = coef(np.arange(n), "XF", int(round(1 / dt))) / coef(np.arange(n), "XF", 0)
        R["shares"][g] = dict(bands=DISJ, share=[list(map(float, x)) for x in sh], lag=[float(x[0]) for x in lag], persistence_1tau=list(map(float, per)))
        print("%-4s share of each band's push (0-2 tau) cancelled by the viscous drive: " % g + "  ".join("%s %.2f [%.2f,%.2f]" % (b, sh[0][j], sh[1][j], sh[2][j]) for j, b in enumerate(DISJ))
              + " | lag ratio (0.5 tau / 0) within 4 eta %.2f [%.2f,%.2f] | push at 1 tau over push at 0: " % (lag[0][0], lag[1][0], lag[2][0]) + " ".join("%s %.2f" % (b, per[j]) for j, b in enumerate(DISJ)))
    for g in GN:
        cn = R["%s near8" % g]["c_V"]; cf = R["%s far8" % g]["c_V"]; R["%s with V near/far" % g] = cn[0] / cf[0]
    if rules:
        ok = {}; bud = json.load(open(rules)) if isinstance(rules, str) else None
        if bud is not None:
            R["budget"] = bud; print("budget prerequisite: residual %.3f of the mean-square rate (bin tracers, 0-2 tau, windows %s)" % (bud["residual"], bud["windows"]))
        for g in GN:
            q = R["shares"][g]; s0, lo, hi = q["share"]; r = R["%s near8" % g]
            ok[g + " 1 (replication): null fails for the near push, coefficient without V lower limit >= 1.30"] = bool(r["c_noV"][1] >= 1.30)
            ok[g + " 2 selectivity: share within 4 eta cancelled, lower limit >= 0.50"] = bool(lo[0] >= 0.50)
            ok[g + " 3 selectivity: share 16-40 eta cancelled, upper limit <= 0.15"] = bool(hi[3] <= 0.15)
            ok[g + " 4 persistence-matched control: share within 4 eta >= 1.5 x share 4-8 eta, and >= 3 x share 8-16 eta"] = bool(s0[0] >= 1.5 * s0[1] and s0[0] >= 3 * s0[2])
            ok[g + " 5 reaction: response at 0.5 tau over response at 0, lower limit >= 1.5"] = bool(q["lag"][1] >= 1.5)
            ok[g + " 6 (consistency): with V, near/far coefficient ratio <= 1.10"] = bool(R["%s with V near/far" % g] <= 1.10)
        R["conditions"] = ok; f = lambda k: all(x for kk, x in ok.items() if (" %s " % k) in kk)
        if bud is not None and bud["residual"] >= 0.10: R["verdict"] = "void: the equation of v does not close"
        elif not f("1"): R["verdict"] = "the near part lasts as its persistence implies"
        elif all(f(k) for k in ("2", "3", "4", "5")): R["verdict"] = "all predicted bounds held"
        elif all(f(k) for k in ("2", "3", "4")): R["verdict"] = "bounds on the shares held, growth not shown"
        else: R["verdict"] = "bounds not held"
        for k, x in ok.items(): print("  %-100s %s" % (k, "pass" if x else "FAIL"))
        print("outcome:", R["verdict"])
    if os.path.exists(outp): print("output exists, not overwritten"); sys.exit(8)
    json.dump(R, open(outp, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
if __name__ == "__main__": main(sys.argv[1], sys.argv[2], (sys.argv[sys.argv.index("--rules") + 1] if len(sys.argv) > sys.argv.index("--rules") + 1 else True) if "--rules" in sys.argv else False)
