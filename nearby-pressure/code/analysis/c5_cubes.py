#!/usr/bin/env python3
"""Sums over each stored subvolume, by bands of Q and Z, strain-axis class and vortex-line curvature.
Usage: c5_cubes.py <dataset> <cube.npz> <out.npz> [--coarsen f]      (f = 2, 3, 4: low-pass and resample the stored field first)
Every sum is over interior sites; a site needs the full eighth-order stencils (4 steps; 8 for the curvature of vortex lines).  numpy/scipy only."""
import sys, os, json, argparse, numpy as np
from scipy.ndimage import correlate1d
from scipy.signal import firwin
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3_common as c
QB = np.array([0, .1, .25, .5, 1, 2.5, 5, 10, 20, 40, np.inf]); ZB = np.array([0, .5, 1, 2, 4, 8, 16, 32, 64, 128, np.inf]); GAPS = (0.05, 0.1, 0.2)
NQ, NZ = len(QB) - 1, len(ZB) - 1; KB = np.concatenate([[0], np.logspace(-3.5, 1.5, 201), [np.inf]]); NK = len(KB) - 1
dot = c.dot; mv = c.mv
def lowpass_resample(a, f):
    """Filter to a coarser resolution: windowed-sinc low-pass per axis (0.92 at 0.85, 0.50 at 0.94, 0.18 at 1.0 of the new Nyquist wavenumber), then every f-th point; valid part only.
    This is a filtered field, not a coarser simulation; the pressure is filtered too, not recomputed."""
    n = 12 * f; h = firwin(2 * n + 1, 0.94 / f, window=("kaiser", 6.0)).astype(np.float64)
    for ax in range(3): a = correlate1d(a, h, axis=ax, mode="nearest", output=np.float64)
    s = slice(n, a.shape[0] - n, f); return a[s, s, s].astype(np.float32)
def site_quantities(G, H, nu, eps):
    """Everything at a site from G (n,3,3) and H (n,3,3), in Kolmogorov units where a rate appears."""
    q = c.frame(G, H, nu, eps); tau = np.sqrt(nu / eps); e, v, al, w2 = q["e"], q["v"], q["al"], q["w2"]
    f = -(q["He"] - dot(e, q["He"])[:, None] * e); v2 = dot(v, v); f2 = dot(f, f); q["f"] = f; q["v2"] = v2
    q["cosfv"] = dot(f, v) / np.sqrt(np.maximum(v2 * f2, 1e-300)); q["eHe"] = dot(e, q["He"]); q["trH"] = np.trace(H, axis1=1, axis2=2); q["Qt"] = q["Q"] * tau ** 2; q["tau"] = tau
    L, V = np.linalg.eigh(q["S"]); L = L[:, ::-1]; V = V[:, :, ::-1]                    # L1 >= L2 >= L3
    ci = np.einsum("nij,ni->nj", V, e); HL = np.einsum("nki,nkl,nlj->nij", V, H, V); q["L"], q["c"], q["HL"] = L, ci, HL
    sn = np.sqrt(np.maximum(np.einsum("nij,nij->n", q["S"], q["S"]), 1e-300)); q["gap"] = np.minimum(L[:, 0] - L[:, 1], L[:, 1] - L[:, 2]) / sn
    c2 = ci[:, 1]; d21, d23 = L[:, 1] - L[:, 0], L[:, 1] - L[:, 2]; s21 = np.where(d21 == 0, np.nan, d21); s23 = np.where(d23 == 0, np.nan, d23)
    q["R_tilt"] = tau * 2 * c2 ** 2 * (L[:, 1] - al)
    q["R_vort"] = -tau * 0.5 * w2 * c2 ** 2 * (ci[:, 0] ** 2 / s21 + ci[:, 2] ** 2 / s23)
    q["R_pres"] = -tau * 2 * c2 * (ci[:, 0] * HL[:, 1, 0] / s21 + ci[:, 2] * HL[:, 1, 2] / s23)
    return q
def band(x, edges): return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
SUMS = ("n", "T", "I", "A", "y", "Tpos", "cosfv", "v2", "al2", "w2v2", "w2a2", "w2eHe", "w2aeHe", "w2T", "trH", "twoQ", "res2", "twoQ2")
def accumulate(q, out):
    """Sums by band of Q tau^2 (Q > 0), by band of Z for r < 1 and r >= 1, and the strain-axis classes."""
    w2 = q["w2"]; n1 = np.ones(len(w2)); x = dict(n=n1, T=q["T"], I=q["I"], A=q["A"], y=q["y"], Tpos=(q["T"] > 0) * 1., cosfv=q["cosfv"], v2=q["v2"], al2=q["al"] ** 2, w2v2=w2 * q["v2"], w2a2=w2 * q["al"] ** 2,
        w2eHe=w2 * q["eHe"], w2aeHe=w2 * q["al"] * q["eHe"], w2T=w2 * q["T"], trH=q["trH"], twoQ=2 * q["Q"], res2=(q["trH"] - 2 * q["Q"]) ** 2, twoQ2=4 * q["Q"] ** 2)
    iz = band(q["Z"], ZB); pos = q["Q"] > 0; iq = band(q["Qt"], QB); r1 = (q["r"] >= 1).astype(int)
    for j, k in enumerate(SUMS):
        out["byQ"][j] += np.bincount(iq[pos], weights=x[k][pos], minlength=NQ); out["byZ"][j] += np.bincount(iz * 2 + r1, weights=x[k], minlength=2 * NZ).reshape(NZ, 2)
    # strain-axis classes: sets 0 = 2<=Z<4, 1 = Z>=4, both r < 1; classes 0,1,2 = axes 1,2,3; 3 = none; 4 = the whole set
    cs = q["c"] ** 2; cl = np.where(cs.max(1) >= 0.7, cs.argmax(1), 3)
    for si, m in enumerate(((q["Z"] >= 2) & (q["Z"] < 4) & (q["r"] < 1), (q["Z"] >= 4) & (q["r"] < 1))):
        for k in range(5):
            s = m if k == 4 else m & (cl == k)
            out["cls"][si, k] += [s.sum(), q["cosfv"][s].sum(), q["T"][s].sum(), q["v2"][s].sum(), q["y"][s].sum(), (q["T"][s] > 0).sum(), (q["al"][s]).sum(), q["eHe"][s].sum(), (q["al"][s] ** 2).sum()]
            for ig, g in enumerate(GAPS):
                t = s & (q["gap"] >= g); out["rot"][si, k, ig] += [t.sum(), q["R_tilt"][t].sum(), q["R_vort"][t].sum(), q["R_pres"][t].sum(), (q["R_pres"][t] > 0).sum()]
def lines(u, h, sl):
    """Curvature and twist of vortex lines on the block sl of grid points (needs 8 points around)."""
    ex = tuple(slice(s.start - 8, s.stop + 8) for s in sl); U = u[ex].astype(np.float64); D = np.stack([np.stack([c.fd(U[..., i], j, h) for j in range(3)], -1) for i in range(3)], -2)
    w = np.stack([D[..., 2, 1] - D[..., 1, 2], D[..., 0, 2] - D[..., 2, 0], D[..., 1, 0] - D[..., 0, 1]], -1); del D
    g = np.stack([np.stack([c.fd(w[..., i], j, h) for j in range(3)], -1) for i in range(3)], -2); cr = (slice(8, -8),) * 3; w = w[cr].reshape(-1, 3); g = g[cr].reshape(-1, 3, 3)   # g_ij = d w_i / d x_j
    wn = np.sqrt(np.maximum(dot(w, w), 1e-300)); e = w / wn[:, None]; a = mv(g, e); a -= dot(a, e)[:, None] * e
    cw = np.stack([g[:, 2, 1] - g[:, 1, 2], g[:, 0, 2] - g[:, 2, 0], g[:, 1, 0] - g[:, 0, 1]], -1); return np.sqrt(dot(a, a)) / wn, dot(e, cw) / wn
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ds"); ap.add_argument("cube"); ap.add_argument("out"); ap.add_argument("--coarsen", type=int, default=1); a = ap.parse_args()
    if os.path.exists(a.out): print("exists"); return
    K = c.DATASETS[a.ds]; nu, eps, eta = K["NU"], K["EPS"], K["ETA"]; h = 2 * np.pi / K["NG"]; z = np.load(a.cube); u = z["u"]; p = z["p"]
    new = lambda: dict(byQ=np.zeros((len(SUMS), NQ)), byZ=np.zeros((len(SUMS), NZ, 2)), cls=np.zeros((2, 5, 9)), rot=np.zeros((2, 5, 3, 5)), lin=np.zeros((2, 3, NK, 5)))
    u1, p1, h1, N1 = u, p, h, p.shape[0]
    if a.coarsen > 1: u = np.stack([lowpass_resample(u[..., i], a.coarsen) for i in range(3)], -1); p = lowpass_resample(p, a.coarsen); h *= a.coarsen
    N = p.shape[0]; G, Hs = c.grad_hess(u, p, h); dolines = a.coarsen == 1 and a.ds == "c613"; m = 8 if a.coarsen == 1 else 4
    out = new(); zmax = 0.0; B = 8
    for x0 in range(m, N - m, B):
        sl = (slice(x0, min(x0 + B, N - m)), slice(m, N - m), slice(m, N - m)); q = site_quantities(G[sl].reshape(-1, 3, 3), c.unpack(Hs[sl].reshape(-1, 6)), nu, eps); accumulate(q, out); zmax = max(zmax, float(q["Z"].max()))
        if dolines:
            kap, tw = lines(u, h, sl); b = (q["Z"] >= 2) & (q["Z"] < 4) & (q["r"] < 1); ir = np.where(q["r"] < .25, 0, np.where(q["r"] < .5, 1, 2))
            for il, val in enumerate((kap * eta, np.abs(tw) * eta)):
                ik = band(val, KB)
                for j, x in enumerate((np.ones(len(val)), q["T"], q["y"], q["cosfv"], q["v2"])): out["lin"][il, :, :, j] += np.bincount((ir * NK + ik)[b], weights=x[b], minlength=3 * NK).reshape(3, NK)
    if a.coarsen > 1:                                      # the stored resolution on exactly the same volume, for a paired comparison
        del G, Hs; G, Hs = c.grad_hess(u1, p1, h1); o2 = new(); s0 = 12 * a.coarsen + a.coarsen * m; s1 = 12 * a.coarsen + a.coarsen * (N - m - 1) + 1
        for x0 in range(s0, s1, B):
            sl = (slice(x0, min(x0 + B, s1)), slice(s0, s1), slice(s0, s1)); accumulate(site_quantities(G[sl].reshape(-1, 3, 3), c.unpack(Hs[sl].reshape(-1, 6)), nu, eps), o2)
        out.update({"nat_" + k: v for k, v in o2.items() if k != "lin"})
    np.savez_compressed(a.out + ".part.npz", meta=json.dumps(dict(dataset=a.ds, cube=a.cube, coarsen=a.coarsen, side=N, h_over_eta=h / eta, zmax=zmax, sums=SUMS)), QB=QB, ZB=ZB, KB=KB, GAPS=np.array(GAPS), **out); os.replace(a.out + ".part.npz", a.out)
    print("done", a.out, "side", N, "zmax %.0f" % zmax, flush=True)
if __name__ == "__main__": main()
