#!/usr/bin/env python3
"""Forecast test on a run made after the prediction was stated.  Regression coefficients are frozen from the fit run (Kolmogorov units).
Usage: r4_predict_score.py <fit dir> <fit first> <fit last> <score dir> <score first> <score last> <out.json>
Conditions P1-P7 per group (low, mid, high); P8 all points; P9, P10 delayed alignment."""
import sys, glob, json, os, numpy as np
from scipy.stats import t as tdist
BINS = ["low", "mid", "high"]; GN = ["low", "mid", "high", "ctrl", "all"]
def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(0); hw = tdist.ppf(0.975, n - 1) * x.std(0, ddof=1) / np.sqrt(n); return [float(m), float(m - hw), float(m + hw)]
def jk(fun, keys):
    n = len(keys); full = float(fun(keys)); reps = np.array([fun([k for k in keys if k != d]) for d in keys]); hw = tdist.ppf(0.975, n - 1) * np.sqrt((n - 1) / n * ((reps - reps.mean()) ** 2).sum()); return [full, full - hw, full + hw]
def load(d, a, b):
    out = {}
    for f in sorted(glob.glob(d + "/w*.npz")):
        i = int(os.path.basename(f)[1:4])
        if a <= i <= b: out[i] = np.load(f)
    return out
def main(fd, f0, f1, sd, s0, s1, outp):
    ZF = load(fd, int(f0), int(f1)); ZS = load(sd, int(s0), int(s1)); fit = sorted(ZF); sc = sorted(ZS); assert len(fit) >= 5 and len(sc) >= 5
    z0 = ZS[sc[0]]; pred = list(z0["pred"]); types = list(z0["types"]); hor = list(z0["hor"]); st = list(z0["st"]); pn = list(z0["per_names"]); axes = list(z0["axes"]); tau = float(z0["tau"]); dts = float(z0["dts"])
    assert pred == list(ZF[fit[0]]["pred"]) and hor == list(ZF[fit[0]]["hor"])
    L = z0["PER"].shape[-1]; t0 = L // 2; lag = (np.arange(L) - t0) * dts / tau; win = np.abs(lag) <= 3; it = types.index("vort")
    def r2(model, ig, ih):
        ii = [pred.index(p) for p in model]; G = sum(ZF[i]["GR"][it, ig][np.ix_(ii, ii)] for i in fit); X = sum(ZF[i]["XY"][it, ig, ih][ii] for i in fit); b = np.linalg.lstsq(G, X, rcond=None)[0]
        return np.array([(2 * b @ ZS[i]["XY"][it, ig, ih][ii] - b @ ZS[i]["GR"][it, ig][np.ix_(ii, ii)] @ b) / ZS[i]["YY"][it, ig, ih] for i in sc])
    base = ["u", "au", "d"]; res = dict(fit_dir=fd, fit=fit, score_dir=sd, score=sc, tau=tau, bins={}); names = ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]; ok = {k: True for k in names}
    def forecast(ig):
        r = {}
        for s in (0.5, 1.0, 2.0, 3.0, 4.0):
            ih = hor.index(s); b0 = r2(base, ig, ih); far = r2(base + ["ffar8"], ig, ih); near = r2(base + ["fnear8"], ig, ih); prm = r2(base + ["ffar8_perm"], ig, ih); fo = r2(["ffar8"], ig, ih); so = r2(["u"], ig, ih)
            r["s=%g" % s] = dict(base=ci(b0), plus_far=ci(far), plus_near=ci(near), gain_far=ci(far - b0), gain_near=ci(near - b0), gain_other_tracer=ci(prm - b0), far_only=ci(fo), strain_only=ci(so), far_minus_strain=ci(fo - so))
        return r
    def show(g, r):
        for s in ("s=1", "s=2", "s=3", "s=4"):
            q = r[s]; print("  %s  base %.3f  +far %.3f  +near %.3f | gain far %.3f [%.3f,%.3f]  gain near %.3f  other tracer %+.4f | far only %.3f  strain only %.3f  diff [%.3f,%.3f]" % (s, q["base"][0], q["plus_far"][0], q["plus_near"][0], q["gain_far"][0], q["gain_far"][1], q["gain_far"][2], q["gain_near"][0], q["gain_other_tracer"][0], q["far_only"][0], q["strain_only"][0], q["far_minus_strain"][1], q["far_minus_strain"][2]))
    for ig, g in enumerate(BINS):
        r = forecast(ig); need = {2.0: 0.10, 3.0: 0.09}
        c = [all(r["s=%g" % s]["gain_far"][1] >= need[s] for s in need), all(r["s=%g" % s]["gain_far"][0] >= 2 * r["s=%g" % s]["gain_near"][0] for s in need),
             all(abs(r["s=%g" % s]["gain_other_tracer"][0]) < 0.005 for s in (0.5, 1.0, 2.0, 3.0, 4.0)), r["s=3"]["far_minus_strain"][1] > 0]
        PER = sum(ZS[i]["PER"] for i in sc); chi2 = sum(ZS[i]["chi0_2"] for i in sc); ht = {}
        for k, name in enumerate(pn):
            ff = PER[0, k, ig]; y = ff / ff[t0]; j = t0 + np.nonzero(y[t0:] < 0.5)[0][0]; ht[name] = float(lag[j - 1] + (y[j - 1] - 0.5) / (y[j - 1] - y[j]) * (lag[j] - lag[j - 1]))
        c.append(ht["far8"] > ht["near8"] and ht["far16"] > ht["far8"])
        k = pn.index("full"); rr = PER[1, k, ig] / np.sqrt(PER[0, k, ig][t0] * chi2[ig]); i = int(np.argmax(rr[win])); sp, pk, c0, cm = float(lag[win][i]), float(rr[win][i]), float(rr[t0]), float(rr[t0 - 10])
        c.append(0.4 <= sp <= 1.3 and pk >= 1.5 * c0 and cm < c0)
        def frac(ty): S = sum(ZS[i]["STS"][types.index(ty), ig] for i in sc); return float(S[st.index("T>0")] / S[st.index("n")])
        pv, pl, pr = frac("vort"), frac("line_hist"), frac("line_rand"); c.append(abs(pl - pv) <= 0.05 and pr <= 0.60)
        r.update(half_time=ht, response=dict(s_peak=sp, peak=pk, at0=c0, at_minus1=cm), Tpos=dict(vorticity=pv, line_carried=pl, line_no_history=pr), **{n: bool(v) for n, v in zip(names, c)}); res["bins"][g] = r
        for n, v in zip(names, c): ok[n] = ok[n] and bool(v)
        print("== %s" % g); show(g, r)
        print("  half-times: near8 %.2f  far8 %.2f  far16 %.2f | response: peak at %.1f, height %.3f, at 0 %.3f, at -1 %.3f | T>0: vorticity %.3f, carried lines %.3f, lines without history %.3f" % (ht["near8"], ht["far8"], ht["far16"], sp, pk, c0, cm, pv, pl, pr))
        print("  " + "  ".join("%s %s" % (n, "pass" if v else "FAIL") for n, v in zip(names, c)))
    ig = GN.index("all"); r = forecast(ig); p8 = r["s=2"]["gain_far"][1] >= 0.035 and r["s=3"]["gain_far"][1] >= 0.030 and all(r[s]["gain_far"][0] >= 2 * r[s]["gain_near"][0] for s in ("s=2", "s=3"))
    print("== all points"); show("all", r); print("  P8 %s" % ("pass" if p8 else "FAIL")); res["all"] = r; ok["P8"] = bool(p8)
    k3 = int(np.argmin(abs(lag - 3.0)))
    def gain(ty, ax):
        a, b = types.index(ty), axes.index(ax)
        return jk(lambda ks: (sum(ZS[i]["CURV"][a, b, ig, k3] for i in ks) - sum(ZS[i]["CURV"][a, b, ig, t0] for i in ks)) / sum(ZS[i]["n"][ig] for i in ks), sc)
    gv = {ax: gain("vort", ax) for ax in ("b", "bout8", "bin8", "a1", "s1")}; gl = {ty: gain(ty, "b") for ty in ("line_hist", "line_rand", "line_e")}
    p9 = gv["bout8"][1] >= 0.12 and gv["bin8"][0] <= 0.6 * gv["bout8"][0] and gv["bout8"][0] > gv["b"][0]; p10 = gl["line_rand"][1] >= 0.05 and gl["line_hist"][0] >= gv["b"][0]
    res["delayed_alignment"] = dict(vorticity=gv, lines_with_b=gl); ok["P9"] = bool(p9); ok["P10"] = bool(p10)
    print("== delayed alignment over all points, gain of the mean squared cosine between s = 0 and s = 3 tau_eta")
    print("  vorticity with: " + "  ".join("%s %.3f [%.3f,%.3f]" % ((a,) + tuple(v)) for a, v in gv.items())); print("  with the softest axis b: " + "  ".join("%s %.3f [%.3f,%.3f]" % ((a,) + tuple(v)) for a, v in gl.items()))
    print("  P9 %s  P10 %s" % ("pass" if p9 else "FAIL", "pass" if p10 else "FAIL"))
    res["conditions"] = ok; res["confirmed"] = all(ok[k] for k in ("P1", "P2", "P3", "P4", "P5", "P6")); print("\nconditions:", ok, "\nP1-P6:", "CONFIRMED" if res["confirmed"] else "NOT CONFIRMED")
    json.dump(res, open(outp, "w"), indent=1)
if __name__ == "__main__": main(*sys.argv[1:8])
