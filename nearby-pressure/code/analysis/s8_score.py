#!/usr/bin/env python3
"""The quantities of section 6 from the per-window sums of s8_mech.py, by group and shell variant.

  s8_score.py <dir with w*.npz> <out.json> [--rules RULES.json]

Per group and variant (formulas of n10_score.py): shares opposed in the five shells, growth b_V(0.5)/b_V(0) and b_V(0)
for the innermost shell, B_p and B_V, persistence of the later f, coefficient ratio (forecast with no coefficient fitted to the
later direction over the fitted one) without and with V for the parts within and beyond 8 eta, and the ratio of increases in R^2.
For the question of the local length: contrast C = share(innermost) - share(second), its difference from the fixed shells and
from the shuffled control, the variance of the integrated V explained by the five parts beyond v, alpha v, d, and, for the common
reference, the spread of the innermost and second shares across the bins of Z at the same r.
Intervals: 95 %, delete-one-window jackknife with Student quantiles; differences are formed inside the jackknife.
--rules: the predicted bounds (data/section64_bounds.json) are evaluated and printed."""
import sys, glob, os, json, numpy as np
from scipy.stats import t as tdist
DISJ = ["in4", "b4_8", "b8_16", "b16_40", "out40"]
def jk(fun, n):
    full = np.atleast_1d(np.asarray(fun(np.arange(n)), float)); reps = np.array([np.atleast_1d(fun(np.delete(np.arange(n), i))) for i in range(n)], float)
    hw = tdist.ppf(0.975, n - 1) * np.sqrt((n - 1) / n * ((reps - reps.mean(0)) ** 2).sum(0)); return full, full - hw, full + hw
L3 = lambda x: [list(map(float, y)) for y in x]

class Sums:
    def __init__(s, d):
        Z = [np.load(f) for f in sorted(glob.glob(d + "/w*.npz")) if ".part" not in f]; s.n = len(Z); z0 = Z[0]; assert s.n >= 3, "too few windows"
        s.G = [str(x) for x in z0["groups"]]; s.V = [str(x) for x in z0["variants"]]; s.PRED = [str(x) for x in z0["pred"]]; s.HOR = list(z0["hor"]); s.dt = float(z0["dt"]); s.ix = s.PRED.index
        for z in Z: assert [str(x) for x in z["groups"]] == s.G and [str(x) for x in z["variants"]] == s.V
        s.A = {k: np.array([z[k] for z in Z]) for k in ("GR", "XY", "YY", "XF", "XD", "XV", "XIV", "GAL", "RES", "IV2", "IF2", "n", "ZQ")}; s.Z = Z
        if "RES25" in z0.files: s.A["RES25"] = np.array([z["RES25"] for z in Z])
        s.loc = "XFs" in z0.files
        if s.loc:
            for k in ("XFs", "XVs", "GRs", "ns"): s.A[k] = np.array([z[k] for z in Z])
            s.sg = z0["sgrid"]; s.ds = float(s.sg[1] - s.sg[0])
        s.k2 = int(round(2.0 / s.dt)); s.w2 = np.full(s.k2 + 1, s.dt); s.w2[0] = s.w2[-1] = s.dt / 2; s.aux = "LQ" in z0.files
    def gram(s, g, v, ii, idx): return s.A["GR"][idx, g, v][:, ii][:, :, ii].sum(0)
    def coef(s, g, v, idx, K, i=None):
        """Coefficients of the five disjoint parts (after v, alpha v, d) in K integrated over 0-2 (i None) or at sample i."""
        ii = [s.ix(c) for c in ["u", "au", "d"] + DISJ]
        X = (s.w2[:, None] * s.A[K][idx, g, v, :s.k2 + 1][:, :, ii].sum(0)).sum(0) if i is None else s.A[K][idx, g, v, i][:, ii].sum(0)
        return np.linalg.solve(s.gram(g, v, ii, idx), X)[3:]
    def fit(s, g, v, ih, cols, idx): ii = [s.ix(c) for c in cols]; return np.linalg.lstsq(s.gram(g, v, ii, idx), s.A["XY"][idx, g, v, ih][:, ii].sum(0), rcond=None)[0]
    def nofit(s, g, v, h, cols, idx, withV):
        ii = [s.ix(c) for c in cols]; Gm = s.gram(g, v, ii, idx); reg = lambda K: np.linalg.lstsq(Gm, s.A[K][idx, g, v][:, :, ii].sum(0).T, rcond=None)[0].T
        Bf = reg("XF") + (reg("XV") if withV else 0); Bd = reg("XD"); Gb = s.A["GAL"][idx, g].sum(0) / s.A["n"][idx, g].sum(); nh = int(round(h / s.dt)); I = np.zeros((nh + 1, len(ii)))
        for i in range(1, nh + 1): w = np.full(i + 1, s.dt); w[0] = w[-1] = s.dt / 2; I[i] = (w[:, None] * Gb[i - np.arange(i + 1)][:, None] * Bf[:i + 1]).sum(0)
        wo = np.full(nh + 1, s.dt); wo[0] = wo[-1] = s.dt / 2; b = (wo[:, None] * (I + Bd[:nh + 1])).sum(0); b[cols.index("u")] += h; b[cols.index("au")] += -h * h; return b
    def gain(s, g, v, ih, cols, bfun, idx):
        ii = [s.ix(c) for c in cols]; i0 = ii[:2]; num = den = num0 = 0.0
        for w in idx:
            o = np.array([x for x in idx if x != w]); b = bfun(cols, o); b0 = bfun(cols[:2], o); G = s.A["GR"][w, g, v]; X = s.A["XY"][w, g, v, ih]
            num += 2 * b @ X[ii] - b @ G[np.ix_(ii, ii)] @ b; num0 += 2 * b0 @ X[i0] - b0 @ G[np.ix_(i0, i0)] @ b0; den += s.A["YY"][w, g, ih]
        return (num - num0) / den
    def share(s, g, v, idx): return -s.coef(g, v, idx, "XV") / s.coef(g, v, idx, "XF")
    def coef_s(s, g, v, idx, K, k=None, S=None):
        """Local time: coefficients of the five parts in K at local time index k, or integrated over local time 0-S."""
        ii = [s.ix(c) for c in ["u", "au", "d"] + DISJ]; Gm = s.A["GRs"][idx, g, v][:, ii][:, :, ii].sum(0)
        if k is not None: X = s.A[K][idx, g, v, k][:, ii].sum(0)
        else: kk = int(round(S / s.ds)); w = np.full(kk + 1, s.ds); w[0] = w[-1] = s.ds / 2; X = (w[:, None] * s.A[K][idx, g, v, :kk + 1][:, :, ii].sum(0)).sum(0)
        return np.linalg.solve(Gm, X)[3:]
    def peak_s(s, g, v, idx):
        """Local time of the largest opposition to the innermost part (parabola through the lowest point and its neighbours), and its size."""
        b = np.array([s.coef_s(g, v, idx, "XVs", k)[0] for k in range(len(s.sg))]); k = int(np.clip(np.argmin(b), 1, len(b) - 2)); d = b[k - 1] - 2 * b[k] + b[k + 1]
        x = 0.5 * (b[k - 1] - b[k + 1]) / d if d > 0 else 0.0; return np.array([s.sg[k] + x * s.ds, b[k] - 0.25 * (b[k - 1] - b[k + 1]) * x])
    def peak_t(s, g, v, idx):
        """Kolmogorov time of the largest opposition to the innermost part (parabola through the lowest sample and its neighbours)."""
        b = np.array([s.coef(g, v, idx, "XV", i)[0] for i in range(s.A["XV"].shape[3])]); k = int(np.clip(np.argmin(b), 1, len(b) - 2)); d = b[k - 1] - 2 * b[k] + b[k + 1]
        return (k + (0.5 * (b[k - 1] - b[k + 1]) / d if d > 0 else 0.0)) * s.dt
    def half_s(s, g, v, idx):
        """Local time at which the later f that goes with the innermost part has fallen to half of its value at s = 0."""
        f = np.array([s.coef_s(g, v, idx, "XFs", k)[0] for k in range(len(s.sg))]); k = next((i for i in range(1, len(f)) if f[i] <= 0.5 * f[0]), None)
        return np.nan if k is None else s.sg[k - 1] + (f[k - 1] - 0.5 * f[0]) / (f[k - 1] - f[k]) * s.ds
    def zmed(s, g, idx): return float(np.nanmean(s.A["ZQ"][idx, g, 1]))
    def exponent(s, gs, idx):
        """a in (time of the largest opposition, Kolmogorov times) ~ Z^(-a) over the cells gs (medians of the recorded Z)."""
        x = np.log([s.zmed(g, idx) for g in gs]); y = np.log([s.peak_t(g, s.V.index("fix"), idx) for g in gs]); return -np.polyfit(x, y, 1)[0]
    def exponent_pair(s, ga, gb, idx):
        """The same between the lower and the upper half of one cell."""
        fx = s.V.index("fix"); return -np.log(s.peak_t(gb, fx, idx) / s.peak_t(ga, fx, idx)) / np.log(s.zmed(gb, idx) / s.zmed(ga, idx))
    def exponent_pair_local(s, ga, gb, idx):
        """The same from the local times of the largest opposition of the two halves: s ~ Z^(1/2 - a)."""
        fx = s.V.index("fix"); return 0.5 - np.log(s.peak_s(gb, fx, idx)[0] / s.peak_s(ga, fx, idx)[0]) / np.log(s.zmed(gb, idx) / s.zmed(ga, idx))
    def share_T(s, g, v, idx, T):
        """Shares with the integration taken over 0-T instead of 0-2."""
        ii = [s.ix(c) for c in ["u", "au", "d"] + DISJ]; k = int(round(T / s.dt)); w = np.full(k + 1, s.dt); w[0] = w[-1] = s.dt / 2; Gm = s.gram(g, v, ii, idx)
        c = lambda K: np.linalg.solve(Gm, (w[:, None] * s.A[K][idx, g, v, :k + 1][:, :, ii].sum(0)).sum(0))[3:]
        return -c("XV") / c("XF")
    def r2v(s, g, v, idx):
        """Share of the variance of the integrated V explained by the five parts beyond v, alpha v, d."""
        out = []
        for cols in (["u", "au", "d"], ["u", "au", "d"] + DISJ):
            ii = [s.ix(c) for c in cols]; x = s.A["XIV"][idx, g, v][:, ii].sum(0); out.append(x @ np.linalg.solve(s.gram(g, v, ii, idx), x) / s.A["IV2"][idx, g].sum())
        return out[1] - out[0]

def main(d, outp, rules=None, dry=False):
    S = Sums(d); n = S.n; allw = np.arange(n); ih = S.HOR.index(2.0); R = dict(windows=n, dir=d, groups=S.G, variants=S.V, tracers={g: float(S.A["n"][:, i].sum()) for i, g in enumerate(S.G)})
    i05, i10 = int(round(0.5 / S.dt)), int(round(1.0 / S.dt)); fx = S.V.index("fix")
    for g, gn in enumerate(S.G):
        if S.A["n"][:, g].min() < 50: continue
        Rg = R[gn] = dict(residual=float(S.A["RES"][:, g, 0].sum() / S.A["RES"][:, g, 1].sum()))
        for v, vn in enumerate(S.V):
            if v != fx and not np.any(S.A["GR"][:, g, v]): continue          # the halves of the cells carry the fixed shells only
            sh = jk(lambda idx: S.share(g, v, idx), n); lag = jk(lambda idx: S.coef(g, v, idx, "XV", i05)[0] / S.coef(g, v, idx, "XV", 0)[0], n)
            q = Rg[vn] = dict(share=L3(sh), growth=[float(x[0]) for x in lag], bV0=float(S.coef(g, v, allw, "XV", 0)[0]), Bp=S.coef(g, v, allw, "XF").tolist(), BV=S.coef(g, v, allw, "XV").tolist(),
                              persistence_1tau=(S.coef(g, v, allw, "XF", i10) / S.coef(g, v, allw, "XF", 0)).tolist(), r2v=[float(x[0]) for x in jk(lambda idx: S.r2v(g, v, idx), n)],
                              contrast=[float(x[0]) for x in jk(lambda idx: (lambda a: a[0] - a[1])(S.share(g, v, idx)), n)])
            if vn in ("fix", "lad") or vn.endswith("o"):
                for k in ("near8", "far8", "in4"):
                    cols = ["u", "au", k]; c = lambda idx, V: S.nofit(g, v, 2.0, cols, idx, V)[2] / S.fit(g, v, ih, cols, idx)[2]
                    gf = S.gain(g, v, ih, cols, lambda cc, o: S.fit(g, v, ih, cc, o), allw); g0 = S.gain(g, v, ih, cols, lambda cc, o: S.nofit(g, v, 2.0, cc, o, False), allw)
                    q[k] = dict(c_noV=[float(x[0]) for x in jk(lambda idx: c(idx, False), n)], c_V=[float(x[0]) for x in jk(lambda idx: c(idx, True), n)], increase_fit=float(gf), ratio_noV=float(g0 / gf))
                q["withV_near_over_far"] = q["near8"]["c_V"][0] / q["far8"]["c_V"][0]
            if v != fx:
                C = lambda vv, idx: (lambda a: a[0] - a[1])(S.share(g, vv, idx))
                q["dC_fix"] = [float(x[0]) for x in jk(lambda idx: C(v, idx) - C(fx, idx), n)]; q["dR2V_fix"] = [float(x[0]) for x in jk(lambda idx: S.r2v(g, v, idx) - S.r2v(g, fx, idx), n)]
                q["dshare_fix"] = L3(jk(lambda idx: S.share(g, v, idx) - S.share(g, fx, idx), n))
                if vn.endswith("o") and vn[:-1] + "s" in S.V:
                    vs = S.V.index(vn[:-1] + "s"); q["dC_shuffled"] = [float(x[0]) for x in jk(lambda idx: C(v, idx) - C(vs, idx), n)]; q["dR2V_shuffled"] = [float(x[0]) for x in jk(lambda idx: S.r2v(g, v, idx) - S.r2v(g, vs, idx), n)]
        f = Rg["fix"]; s0, lo, hi = f["share"]
        if "RES25" in S.A: Rg["residual25"] = float(S.A["RES25"][:, g, 0].sum() / S.A["RES25"][:, g, 1].sum())
        f["Bp_over_2"] = [float(x[0]) for x in jk(lambda idx: S.coef(g, fx, idx, "XF")[0] / 2.0, n)]; f["peak_t"] = [float(x[0]) for x in jk(lambda idx: S.peak_t(g, fx, idx), n)]; Rg["Zmed"] = S.zmed(g, allw)
        f["share_by_horizon"] = {str(T): S.share_T(g, fx, allw, T).tolist() for T in (0.5, 1.0, 1.5, 2.0, 3.0)}; f["bV_profile"] = {str(t): float(S.coef(g, fx, allw, "XV", int(round(t / S.dt)))[0]) for t in (0.0, 0.2, 0.5, 1.0, 1.5, 2.0)}
        f["bp_profile"] = {str(t): S.coef(g, fx, allw, "XF", int(round(t / S.dt))).tolist() for t in (0.0, 0.2, 0.5, 1.0, 1.5, 2.0)}
        print("%-5s n %7d resid %.3f | fix shares %s | growth %.2f [%.2f,%.2f] bV0 %+.2f | c_noV near8 %s far8 %s | persistence %s" % (gn, S.A["n"][:, g].sum(), Rg["residual"],
              " ".join("%.2f[%.2f,%.2f]" % (s0[j], lo[j], hi[j]) for j in range(5)), *f["growth"], f["bV0"], "%.2f[%.2f,%.2f]" % tuple(f["near8"]["c_noV"]), "%.2f" % f["far8"]["c_noV"][0], " ".join("%.2f" % x for x in f["persistence_1tau"])))
    print("shares within 4 eta and at 4-8 eta for integration over 0-T, T = 0.5, 1, 1.5, 2, 3:")
    for gn in S.G:
        if gn in R: h = R[gn]["fix"]["share_by_horizon"]; print("  %-5s inner %s | second %s | b_V(t) inner at 0, 0.2, 0.5, 1, 1.5, 2: %s" % (gn, " ".join("%.2f" % h[k][0] for k in h), " ".join("%.2f" % h[k][1] for k in h), " ".join("%+.2f" % x for x in R[gn]["fix"]["bV_profile"].values())))
    if S.loc:
        print("local time s = |omega(t0)| t: opposition to the innermost part, b_V at s = 0, 0.5, 1, 1.5, 2, 3, 4; its peak; shares for integration over 0-S, S = 1, 2, 3, 4")
        for g, gn in enumerate(S.G):
            if gn not in R or S.A["ns"][:, g].min() < 50: continue
            pk = jk(lambda idx: S.peak_s(g, fx, idx), n); prof = [float(S.coef_s(g, fx, allw, "XVs", int(round(x / S.ds)))[0]) for x in (0, 0.5, 1, 1.5, 2, 3, 4)]
            shS = {str(x): L3(jk(lambda idx: -S.coef_s(g, fx, idx, "XVs", S=x) / S.coef_s(g, fx, idx, "XFs", S=x), n)) for x in (1.0, 2.0, 3.0, 3.25, 4.0)}; hf = jk(lambda idx: S.half_s(g, fx, idx), n)
            k1 = int(round(1.0 / S.ds)); gs = jk(lambda idx: S.coef_s(g, fx, idx, "XVs", k1)[0] / S.coef_s(g, fx, idx, "XVs", 0)[0], n)
            R[gn]["local_time"] = dict(tracers=float(S.A["ns"][:, g].sum()), bV=prof, peak_s=[float(x[0]) for x in pk], peak_bV=[float(x[1]) for x in pk], share=shS, growth_s1=[float(x[0]) for x in gs], half_f=[float(x[0]) for x in hf],
                                       fprofile=[S.coef_s(g, fx, allw, "XFs", int(round(x / S.ds))).tolist() for x in (0, 0.5, 1, 1.5, 2, 3, 4)])
            print("  %-5s n %7d | b_V %s | peak at s = %.2f [%.2f,%.2f], b_V %.3f [%.3f,%.3f] | growth(s=1) %.2f [%.2f,%.2f] | later f halved at s = %.2f [%.2f,%.2f] | inner share S=1,2,3,3.25,4: %s | second: %s | 16-40: %s" % (gn, S.A["ns"][:, g].sum(), " ".join("%+.2f" % x for x in prof), *[x[0] for x in pk], *[x[1] for x in pk], *[float(x[0]) for x in gs], *[float(x[0]) for x in hf],
                  " ".join("%.2f[%.2f,%.2f]" % (shS[k][0][0], shS[k][1][0], shS[k][2][0]) for k in shS), " ".join("%.2f" % shS[k][0][1] for k in shS), " ".join("%.2f" % shS[k][0][3] for k in shS)))
    # ---- how the time of the largest opposition falls with enstrophy: between cells of the same r, and between the halves of one cell
    R["exponent"] = {}; R["halves"] = {}
    for ir, rn in enumerate(("low", "mid", "high", "control")):
        names = ["c%d" % (c + ir) for c in (18, 24, 30)]
        if all(x in R for x in names):
            gs = [S.G.index(x) for x in names]; e = jk(lambda idx: S.exponent(gs, idx), n); R["exponent"][rn] = dict(cells=names, a=[float(x[0]) for x in e], Zmed=[S.zmed(g, allw) for g in gs], peak_t=[S.peak_t(g, fx, allw) for g in gs])
            print("time of the largest opposition ~ Z^-a, r %-7s cells %s: a = %.2f [%.2f,%.2f] (Kolmogorov times %s at median Z %s)" % (rn, ",".join(names), *R["exponent"][rn]["a"], " ".join("%.2f" % x for x in R["exponent"][rn]["peak_t"]), " ".join("%.1f" % x for x in R["exponent"][rn]["Zmed"])))
    for g, gn in enumerate(S.G):
        if gn + "a" in S.G and gn in R and gn + "a" in R and gn + "b" in R:
            ga, gb = S.G.index(gn + "a"), S.G.index(gn + "b"); e = jk(lambda idx: S.exponent_pair(ga, gb, idx), n); q = dict(a_within=[float(x[0]) for x in e], Zmed=[S.zmed(ga, allw), S.zmed(gb, allw)], peak_t=[S.peak_t(ga, fx, allw), S.peak_t(gb, fx, allw)])
            if S.loc: d = jk(lambda idx: S.peak_s(gb, fx, idx)[0] - S.peak_s(ga, fx, idx)[0], n); q.update(dpeak_s=[float(x[0]) for x in d], peak_s=[float(S.peak_s(ga, fx, allw)[0]), float(S.peak_s(gb, fx, allw)[0])])
            R["halves"][gn] = q
            print("halves of %-4s median Z %.2f, %.2f: peak at %.2f, %.2f Kolmogorov times, a within the cell = %.2f [%.2f,%.2f]%s" % (gn, *q["Zmed"], *q["peak_t"], *q["a_within"], ("; local time %.2f, %.2f, difference %+.2f [%+.2f,%+.2f]" % (*q["peak_s"], *q["dpeak_s"])) if S.loc else ""))
    for nm, cells in (("Z2-16", ["c18", "c19", "c20", "c24", "c25", "c26", "c30", "c31", "c32"]), ("Z4-16", ["c24", "c25", "c26", "c30", "c31", "c32"])):
        if all(c in R["halves"] for c in cells):
            pr = [(S.G.index(c + "a"), S.G.index(c + "b")) for c in cells]; e = jk(lambda idx: float(np.mean([S.exponent_pair(a_, b_, idx) for a_, b_ in pr])), n)
            R["halves"]["pooled_" + nm] = dict(cells=cells, a_within=[float(x[0]) for x in e]); out = "a between the halves, mean over the cells %s: from the Kolmogorov-time peaks %.2f [%.2f,%.2f]" % (nm, *R["halves"]["pooled_" + nm]["a_within"])
            if S.loc:
                e2 = jk(lambda idx: float(np.mean([S.exponent_pair_local(a_, b_, idx) for a_, b_ in pr])), n); R["halves"]["pooled_" + nm]["a_within_local"] = [float(x[0]) for x in e2]; out += "; from the local-time peaks %.2f [%.2f,%.2f]" % tuple(R["halves"]["pooled_" + nm]["a_within_local"])
            print(out)
    # ---- local lengths: per group, each variant against the fixed shells
    if S.aux:
        z0 = S.Z[0]; lens = [str(x) for x in z0["lens"]]; R["lengths"] = dict(lens=lens, qs=z0["qs"].tolist(), err40=[float(z["err40"]) for z in S.Z], r40=float(z0["r40"]), step=float(z0["step"]),
                                                                                LREF=np.mean([z["LREF"] for z in S.Z], 0).tolist(), LQ={gn: np.nanmean([z["LQ"][g] for z in S.Z], 0).tolist() for g, gn in enumerate(S.G)},
                                                                                CLIP={gn: np.nanmean([z["CLIP"][g] for z in S.Z], 0).tolist() for g, gn in enumerate(S.G)}, LCOR={gn: np.nanmean([z["LCOR"][g] for z in S.Z], 0).tolist() for g, gn in enumerate(S.G)})
        print("ladder: radii in steps of a factor %.3f; the outer edge of the ladder variants is %.1f eta (recorded average at 40 eta differs by %.3f rms)" % (R["lengths"]["step"], R["lengths"]["r40"], np.mean(R["lengths"]["err40"])))
        for gn in S.G:
            if gn not in R: continue
            print("%-5s lengths (median, eta) %s | 5-95 %% %s" % (gn, " ".join("%s %.2f" % (l, R["lengths"]["LQ"][gn][i][2]) for i, l in enumerate(lens)), " ".join("%.2f-%.2f" % (R["lengths"]["LQ"][gn][i][0], R["lengths"]["LQ"][gn][i][4]) for i in range(len(lens)))))
            for vn in S.V:
                if vn == "fix" or vn not in R[gn]: continue
                q = R[gn][vn]; s0 = q["share"][0]
                print("      %-5s shares %s | C %.3f dC_fix %+.3f [%+.3f,%+.3f]%s | r2v %.3f d %+.4f [%+.4f,%+.4f]" % (vn, " ".join("%.2f" % x for x in s0), q["contrast"][0], *q["dC_fix"],
                      (" dC_shuf %+.3f [%+.3f,%+.3f]" % tuple(q["dC_shuffled"])) if "dC_shuffled" in q else "", q["r2v"][0], *q["dR2V_fix"]))
        # the same in local time (integration over local time 0-3.25, the paper's horizon in local units): contrast, its difference from fixed and shuffled
        if S.loc:
            SL = 3.25; shs = lambda g, v, idx: -S.coef_s(g, v, idx, "XVs", S=SL) / S.coef_s(g, v, idx, "XFs", S=SL); Cs = lambda g, v, idx: (lambda a: a[0] - a[1])(shs(g, v, idx))
            print("local time, integration over 0-%g: contrast C_s = share(within 4 eta) - share(4-8 eta) by variant; difference from the fixed shells and from the shuffled control" % SL)
            for g, gn in enumerate(S.G):
                if gn not in R or S.A["ns"][:, g].min() < 50: continue
                cf = jk(lambda idx: Cs(g, fx, idx), n); R[gn]["fix"]["contrast_local"] = [float(x[0]) for x in cf]; out = "  %-5s fixed C_s %.3f [%.3f,%.3f]" % (gn, *[float(x[0]) for x in cf])
                for v, vn in enumerate(S.V):
                    if v == fx or vn not in R[gn]: continue
                    q = R[gn][vn]; q["share_local"] = shs(g, v, allw).tolist(); q["dCs_fix"] = [float(x[0]) for x in jk(lambda idx: Cs(g, v, idx) - Cs(g, fx, idx), n)]
                    if vn.endswith("o") and vn[:-1] + "s" in S.V:
                        vs = S.V.index(vn[:-1] + "s"); q["dCs_shuffled"] = [float(x[0]) for x in jk(lambda idx: Cs(g, v, idx) - Cs(g, vs, idx), n)]
                        out += " | %s: vs fixed %+.3f [%+.3f,%+.3f], vs shuffled %+.3f [%+.3f,%+.3f]" % (vn, *q["dCs_fix"], *q["dCs_shuffled"])
                print(out)
            R["spread_local"] = {}
            for ir, rn in enumerate(("low", "mid", "high")):
                gs = [S.G.index("c%d" % (c + ir)) for c in (18, 24, 30) if "c%d" % (c + ir) in S.G and "c%d" % (c + ir) in R]
                if len(gs) < 3: continue
                def spr(vv, idx, j): x = [shs(g, vv, idx)[j] for g in gs]; return max(x) - min(x)
                R["spread_local"][rn] = {}
                for vn in S.V:
                    if not (vn == "fix" or vn.endswith("c")): continue
                    v = S.V.index(vn); e = {}
                    for j, nm in ((0, "inner"), (1, "second")):
                        e[nm] = [float(x[0]) for x in jk(lambda idx: spr(v, idx, j), n)]
                        if vn != "fix": e["d_" + nm] = [float(x[0]) for x in jk(lambda idx: spr(v, idx, j) - spr(fx, idx, j), n)]
                    R["spread_local"][rn][vn] = e
                    print("spread across Z in local time, r %-4s %-5s inner %.3f second %.3f%s" % (rn, vn, e["inner"][0], e["second"][0], (" | minus fixed: inner %+.3f [%+.3f,%+.3f] second %+.3f [%+.3f,%+.3f]" % (*e["d_inner"], *e["d_second"])) if vn != "fix" else ""))
        # spread across the bins of Z at the same r, common reference against fixed
        R["spread"] = {}
        for ir, rn in enumerate(("low", "mid", "high")):
            gs = [S.G.index("c%d" % (c + ir)) for c in (18, 24, 30) if "c%d" % (c + ir) in S.G and "c%d" % (c + ir) in R]
            if len(gs) < 3: continue
            def spread(vv, idx, j): x = [S.share(g, vv, idx)[j] for g in gs]; return max(x) - min(x)
            R["spread"][rn] = {}
            for vn in S.V:
                if not (vn == "fix" or vn.endswith("c")): continue
                v = S.V.index(vn); e = {}
                for j, nm in ((0, "inner"), (1, "second")):
                    e[nm] = [float(x[0]) for x in jk(lambda idx: spread(v, idx, j), n)]
                    if vn != "fix": e["d_" + nm] = [float(x[0]) for x in jk(lambda idx: spread(v, idx, j) - spread(fx, idx, j), n)]
                R["spread"][rn][vn] = e
                print("spread across Z (2-4, 4-8, 8-16), r %-4s %-5s inner %.3f second %.3f%s" % (rn, vn, e["inner"][0], e["second"][0], (" | minus fixed: inner %+.3f [%+.3f,%+.3f] second %+.3f [%+.3f,%+.3f]" % (*e["d_inner"], *e["d_second"])) if vn != "fix" else ""))
    if rules:
        RU = json.load(open(rules)); R["rules"] = RU; fmt = lambda d: [print("  %-112s %s" % (k, x if isinstance(x, str) else ("held" if x else "FAILED"))) for k, x in d.items()]
        # A. the six bounds of paper section 6, in Kolmogorov times, as stated there for 2 <= Z < 4; a cell whose residual is too large is void
        b = RU["kolmogorov"]; ok = {}; R["A_notes"] = {}
        for gn in b["groups"]:
            f = R[gn]["fix"]; s0, lo, hi = f["share"]
            if R[gn]["residual"] >= b["residual"]: R["A_notes"][gn] = "void: residual %.3f" % R[gn]["residual"]; print("  %s VOID: residual %.3f of the equation of v" % (gn, R[gn]["residual"])); continue
            if f["Bp_over_2"][0] < b["bp_min"]: R["A_notes"][gn] = "the later term that goes with the innermost part averages %.3f of its initial size over 0-2: the shares are poorly conditioned" % f["Bp_over_2"][0]
            ok[gn + " coefficient ratio within 8 eta, lower limit >= %.2f" % b["c_noV"]] = bool(f["near8"]["c_noV"][1] >= b["c_noV"])
            ok[gn + " share within 4 eta, lower limit >= %.2f" % b["share_in4"]] = bool(lo[0] >= b["share_in4"])
            ok[gn + " share 16-40 eta, upper limit <= %.2f" % b["share_16_40"]] = bool(hi[3] <= b["share_16_40"])
            ok[gn + " share within 4 eta >= %.1f x share 4-8 eta" % b["x_4_8"]] = bool(s0[0] >= b["x_4_8"] * s0[1])
            ok[gn + " share within 4 eta >= %.1f x share 8-16 eta" % b["x_8_16"]] = bool(s0[0] >= b["x_8_16"] * s0[2])
            ok[gn + " growth b_V(tau/2)/b_V(0), lower limit >= %.2f" % b["growth"]] = bool(f["growth"][1] >= b["growth"])
        R["bounds_A"] = ok; print("A. the six bounds of section 6 in Kolmogorov times:"); fmt(ok); print("   held: %d of %d (predicted: %d, with the shortfalls in %s)" % (sum(ok.values()), len(ok), b["predicted_held"], ", ".join(b["predicted_failures"]))); [print("   note %s: %s" % kv) for kv in R["A_notes"].items()]
        R["A_prediction_met"] = bool(sum(ok.values()) == b["predicted_held"] and all(not ok.get(k, True) for k in b["predicted_failures"])); print("   prediction of the count met: %s" % R["A_prediction_met"])
        # B. how the time of the largest opposition falls with enstrophy: between cells and inside cells
        b = RU["timing"]; tb = {}
        for rn in b["ranges"]:
            e = R["exponent"][rn]["a"]; tb["r %s: a between the cells, whole interval within (%.2f, %.2f)" % (rn, b["a_lo"], b["a_hi"])] = bool(e[1] > b["a_lo"] and e[2] < b["a_hi"])
        e = R["halves"]["pooled_" + b["pooled"]]; tb["a between the two halves of a cell, mean over the cells %s: lower limit above zero by both routes (Kolmogorov-time and local-time peaks)" % b["pooled"]] = bool(e["a_within"][1] > 0 and e["a_within_local"][1] > 0)
        R["halves_positive"] = int(sum(R["halves"][gn]["a_within"][0] > 0 for gn in b["cells"])); print("   a between the halves is positive in %d of %d cells (reported)" % (R["halves_positive"], len(b["cells"])))
        R["bounds_B"] = tb; print("B. the response is faster at stronger vorticity, time ~ Z^-a:"); fmt(tb); print("   held: %d of %d" % (sum(tb.values()), len(tb)))
        # C. the statements of section 6 in local time, over the paper's own horizon in local units
        b = RU["local"]; lo_ = {}; Sk = str(float(b["S"])); R["C_notes"] = {}
        for gn in b["groups"]:
            q = R[gn]["local_time"]; sh = q["share"][Sk]
            if R[gn].get("residual25", 0.0) >= b["residual25"]: R["C_notes"][gn] = "void: residual over 0-2.5 %.3f" % R[gn]["residual25"]; print("  %s VOID: residual %.3f over 0-2.5" % (gn, R[gn]["residual25"])); continue
            lo_[gn + " largest opposition at local time within [%.2f, %.2f] (whole interval)" % (b["peak_lo"], b["peak_hi"])] = bool(q["peak_s"][1] >= b["peak_lo"] and q["peak_s"][2] <= b["peak_hi"])
            lo_[gn + " share within 4 eta over local time 0-%g, lower limit >= %.2f" % (b["S"], b["share_in4"])] = bool(sh[1][0] >= b["share_in4"])
            lo_[gn + " share 16-40 eta over local time 0-%g, upper limit <= %.2f" % (b["S"], b["share_16_40"])] = bool(sh[2][3] <= b["share_16_40"])
            lo_[gn + " share within 4 eta >= %.1f x share 4-8 eta over local time 0-%g" % (b["x_4_8"], b["S"])] = bool(sh[0][0] >= b["x_4_8"] * sh[0][1])
        R["bounds_C"] = lo_; print("C. the statements of section 6 in local time:"); fmt(lo_); print("   held: %d of %d" % (sum(lo_.values()), len(lo_)))
        # D. shells scaled by the local length: classification, in Kolmogorov times (the quantity of the definitions) and in local time
        b = RU["length"]; R["length_class"] = dict(variant=b["primary"])
        for nm, kf, ks in (("kolmogorov", "dC_fix", "dC_shuffled"), ("local", "dCs_fix", "dCs_shuffled")):
            up = dn = 0; per = {}
            for gn in b["groups"]:
                q = R[gn][b["primary"]]; u = q[kf][1] > 0 and q[ks][1] > 0; d_ = q[kf][2] < 0 and q[ks][2] < 0; up += u; dn += d_; per[gn] = dict(d_fix=q[kf], d_shuffled=q[ks], sharper=bool(u), blurred=bool(d_))
            med = float(np.median([per[g_]["d_fix"][0] for g_ in b["groups"]]))
            cls = ("SHARPER" if med >= b["min_diff"] else "SLIGHTLY SHARPER") if up >= b["need"] else (("BLURRED" if med <= -b["min_diff"] else "SLIGHTLY BLURRED") if dn >= b["need"] else "NO CLEAR DIFFERENCE")
            R["length_class"][nm] = dict(per_group=per, sharper=int(up), blurred=int(dn), median_difference=med, outcome=cls)
            print("D. shells scaled by %s, %s times: sharper in %d and blurred in %d of %d cells (needed %d), median difference from fixed shells %+.3f: %s" % (b["primary"], nm, up, dn, len(b["groups"]), b["need"], med, cls))
    if os.path.exists(outp): print("output exists, not overwritten"); sys.exit(8)
    json.dump(R, open(outp, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[sys.argv.index("--rules") + 1] if "--rules" in sys.argv else None, dry="--dry" in sys.argv)
