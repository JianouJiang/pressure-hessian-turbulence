#!/usr/bin/env python3
"""Normal equations for the pressure push f = -PHe as a local (L1) and two-scale (L2) form.
Usage: n6_local.py reduce <windows dir> <w index> <out.npz> --N <grid>      |      n6_local.py score <fit prefix> <nfit> <out.json> <score prefix:n> ..."""
import sys, os, json, argparse, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from t5_tracers import *
from scipy.stats import t as tdist
def monos(x, deg):
    """All monomials up to total degree deg of the columns of x (n, k)."""
    out = [np.ones(len(x))]
    for d in range(1, deg + 1):
        for c in itertools.combinations_with_replacement(range(x.shape[1]), d): out.append(np.prod(x[:, c], axis=1))
    return np.stack(out, 1)
def wcross(w): W = np.zeros((len(w), 3, 3)); W[:, 0, 1], W[:, 0, 2], W[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]; return (W - W.swapaxes(1, 2)) / 2      # W a = w x a / 2
def basis(G, GB, tau):
    """Local vectors (the five of the seven general tensors that act across e: S, S^2, SW-WS, SW^2+W^2S, S^2W-WS^2) and invariants, and the additional two-scale ones;
    everything in Kolmogorov units and normal to e.  v and e x v (from SW-WS) span the plane, so the local form is general."""
    G, GB = G * tau, GB * tau; S = sym0(G); w = curl(G); wn = np.sqrt(np.maximum(dot(w, w), 1e-300)); e = w / wn[:, None]; W = wcross(w); Pe = lambda x: perp(x, e); Se = mv(S, e); al = dot(Se, e); v = Pe(Se)
    sn = np.sqrt(np.maximum(np.einsum('nij,nij->n', S, S), 1e-300)); Sv = mv(S, v); loc = [v, Pe(Sv), Pe(mv(W, mv(S, Se))), (wn ** 2)[:, None] * v, -Pe(mv(W, Se))]
    inv = np.stack([wn ** 2 / (wn ** 2 + 2), sn ** 2 / (sn ** 2 + 1), al / sn, np.sqrt(6) * np.einsum('nij,njk,nki->n', S, S, S) / sn ** 3, dot(v, v) / sn ** 2 * 2, dot(e, np.cross(v, Sv)) / sn ** 3 * 4], 1)
    Sb = sym0(GB); wb = curl(GB); wbn = np.sqrt(np.maximum(dot(wb, wb), 1e-300)); Wb = wcross(wb); sb = np.sqrt(np.maximum(np.einsum('nij,nij->n', Sb, Sb), 1e-300)); Sbe = mv(Sb, e); Wbe = mv(Wb, e); vb = Pe(Sbe)
    two = [vb, Pe(mv(Sb, Sbe)), Pe(mv(Wb, Wbe)), Pe(mv(Sb, Wbe) - mv(Wb, Sbe)), Pe(mv(S, Sbe) + mv(Sb, Se)), Pe(mv(W, Wbe)), Pe(mv(S, Wbe) - mv(Wb, Se)), Pe(-mv(W, Sbe))]
    vn = np.sqrt(np.maximum(dot(v, v) * dot(vb, vb), 1e-300)); inv2 = np.concatenate([inv, np.stack([sb ** 2 / (sb ** 2 + .25), wbn / (wn + wbn), dot(wb, e) / wbn, dot(e, Sbe) / sb, dot(vb, vb) / sb ** 2 * 2, dot(v, vb) / vn], 1)], 1)
    return e, loc, inv, two, inv2
SETS = ("L1d2", "L1d3", "L1d4", "L2")
def features(loc, inv, two, inv2, which):
    if which.startswith("L1"): p = monos(inv, int(which[-1])); return np.concatenate([p[:, :, None] * b[:, None, :] for b in loc], 1)
    p = monos(inv, 3); p2 = monos(inv2, 2); return np.concatenate([p[:, :, None] * b[:, None, :] for b in loc] + [p2[:, :, None] * b[:, None, :] for b in two], 1)
def reduce(wdir, w, out, N):
    if os.path.exists(out): print("exists"); return
    eta = 2.0 / (N / 3.0); nu = (eta ** 4 * EPS) ** (1.0 / 3.0); tau = np.sqrt(nu / EPS); rec = np.load(os.path.join(wdir, "w%03d_rec.npy" % w), mmap_mode="r"); meta = np.load(os.path.join(wdir, "w%03d_meta.npz" % w)); cols = [str(x) for x in meta["cols"]]; ci = {k: i for i, k in enumerate(cols)}
    r0 = np.asarray(rec[rec.shape[0] // 2]).astype(np.float64); lab = meta["label"].astype(int); six = lambda p: sym6(r0[:, [ci[p + "%d%d" % q] for q in PAIR]]); nine = lambda p: r0[:, [ci[p + "%d%d" % (i, j)] for i in range(3) for j in range(3)]].reshape(-1, 3, 3)
    G = nine("G"); GB = nine("GB8_"); H = six("H"); HB = six("HB8_"); S = sym0(G); om = curl(G); KM = EPS / (4 * nu); Z = dot(om, om) / 2 / (2 * KM); r = 0.5 * np.einsum('nij,nij->n', S, S) / KM / np.maximum(Z, 1e-300); e, loc, inv, two, inv2 = basis(G, GB, tau)
    f = -perp(mv(H, e), e) * tau ** 2; ff = -perp(mv(HB, e), e) * tau ** 2; Y = np.stack([f, f - ff, ff], 1); d = {}
    for ib, (g, r0_, r1_) in enumerate(((18, 0, .25), (19, .25, .5), (20, .5, 1))):
        m = (lab == g) & (Z >= 2) & (Z < 4) & (r >= r0_) & (r < r1_); d["YY%d" % ib] = np.einsum('nki,nki->k', Y[m], Y[m]); d["n%d" % ib] = m.sum()
        for s in SETS:
            F = features([b[m] for b in loc], inv[m], [b[m] for b in two], inv2[m], s); nf = F.shape[1]; F = F.transpose(0, 2, 1).reshape(-1, nf); d["A%d_%s" % (ib, s)] = F.T @ F; d["B%d_%s" % (ib, s)] = F.T @ Y[m].transpose(0, 2, 1).reshape(-1, 3)
    np.savez(out + ".part.npz", **d); os.replace(out + ".part.npz", out); print("done", out, flush=True)
def solve(A, B, lam): s = np.sqrt(np.maximum(np.diag(A), 1e-300)); return np.linalg.solve(A / s[:, None] / s[None] + lam * np.eye(len(A)), B / s[:, None]) / s[:, None]
def jk(num, den):
    """Ratio of sums over windows with a delete-one jackknife: num, den (n, k) -> [estimate, low, high] per column."""
    n = len(num); full = num.sum(0) / den.sum(0); r = (num.sum(0) - num) / (den.sum(0) - den); hw = tdist.ppf(.975, n - 1) * np.sqrt((n - 1) / n * ((r - r.mean(0)) ** 2).sum(0)); return np.stack([full, full - hw, full + hw], -1)
def explained(b, z, ib, s): return 2 * np.einsum('fk,fk->k', b, z["B%d_%s" % (ib, s)]) - np.einsum('fk,fg,gk->k', b, z["A%d_%s" % (ib, s)], b)
def score(fit, nfit, out, runs):
    """Coefficients from the fitting run only (penalty chosen on its second half); every other run is scored as a ratio of sums over windows."""
    path = lambda p, i: "%s/w%03d.npz" % (p, i); res = {}; nfit = int(nfit); h = nfit // 2; lams = [1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    for ib, bn in enumerate(("low", "mid", "high")):
        ex = {}
        for s in SETS:
            a, b = "A%d_%s" % (ib, s), "B%d_%s" % (ib, s); H = [0, 0]; 
            for half, ids in enumerate((range(h), range(h, nfit))):
                A = B = V = 0
                for i in ids: z = np.load(path(fit, i)); A = A + z[a]; B = B + z[b]; V = V + z["YY%d" % ib]
                H[half] = (A, B, V)
            (A1, B1, _), (A2, B2, V2) = H; val = [float(np.einsum('f,f->', 2 * B2[:, 0], c) - c @ A2 @ c) / V2[0] for c in (solve(A1, B1, l)[:, 0] for l in lams)]; lam = lams[int(np.argmax(val))]; c = solve(A1 + A2, B1 + B2, lam); d = res.setdefault(s, {}).setdefault(bn, dict(lam=lam, validation=max(val), nfeat=len(c)))
            for rr in runs:
                p, n = rr.split(":"); nm = os.path.basename(p); Z = [np.load(path(p, i)) for i in range(int(n))]; e = np.array([explained(c, z, ib, s) for z in Z]); v = np.array([z["YY%d" % ib] for z in Z]); ex[s, nm] = (e, v); d[nm] = dict(zip(("f", "near8", "far8"), jk(e, v).tolist()))
                print("%-5s %-4s %s lam %g  R2 f %.3f  near %.3f  far %.3f" % (s, bn, nm, lam, *[x[0] for x in d[nm].values()]), flush=True)
        for rr in runs:
            nm = os.path.basename(rr.split(":")[0])
            for base in ("L1d3", "L1d4"): q = jk(ex["L2", nm][0] - ex[base, nm][0], ex["L2", nm][1]); res.setdefault("L2-" + base, {}).setdefault(bn, {})[nm] = dict(zip(("f", "near8", "far8"), q.tolist())); print("L2-%s %-4s %s  f %+.3f [%.3f, %.3f]" % (base, bn, nm, *q[0]), flush=True)
    json.dump(res, open(out, "w"), indent=1)
if __name__ == "__main__":
    if sys.argv[1] == "reduce": ap = argparse.ArgumentParser(); ap.add_argument("m"); ap.add_argument("wdir"); ap.add_argument("w", type=int); ap.add_argument("out"); ap.add_argument("--N", type=int); a = ap.parse_args(); reduce(a.wdir, a.w, a.out, a.N)
    else: score(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
