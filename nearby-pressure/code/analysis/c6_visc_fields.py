#!/usr/bin/env python3
"""The viscous part of the rate of (e.e2)^2 on the public fields at R_lambda 613 (figure 3d).

Same sites, classes and gap cuts as c5_cubes.py: interior sites 8 or more grid steps from a face; sets 2 <= Z < 4 and
Z >= 4 with r < 1; classes c_i^2 >= 0.7 (axes 1, 2, 3), none, all; eigenvalue-gap cuts 0.05, 0.1, 0.2.
The viscous rate of the velocity gradient is D = nu lap(G), from eighth-order second differences of the gradient field (reach 4 grid
steps, so G is used only 4 or more steps from a face, where it is itself exact). The forcing of the public simulation is not stored and
is left out. Construction as t5_tracers.rates() (there D = VG + FG) without FG:
    R_visc = tau [ 2 c2 (c1 DL_21 / (l2 - l1) + c3 DL_23 / (l2 - l3)) + 2 c2 e2 . P(curl D) / |omega| ],  DL = V^T sym0(D) V.
R_tilt, R_vort and R_pres are recomputed with c5_cubes.site_quantities, so the stored sums can be checked to agree exactly.

Usage: c6_visc_fields.py c613 <cube.npz> <out.npz>
Output: rot[set, class, gap] = [sites, sum R_visc, sum R_tilt, sum R_vort, sum R_pres]; numpy/scipy only."""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c5_cubes as C5
c = C5.c; GAPS = C5.GAPS; dot = c.dot


def curl(A):
    return np.stack([A[:, 2, 1] - A[:, 1, 2], A[:, 0, 2] - A[:, 2, 0], A[:, 1, 0] - A[:, 0, 1]], -1)


def sym0(A):
    S = (A + A.swapaxes(1, 2)) / 2
    return S - np.trace(S, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3


def visc_rate(S, G, D, tau):
    """tau x the part of D_t (e.e2)^2 due to the rate D of the gradient G (S its traceless symmetric part, as in c5)."""
    w = curl(G); wn = np.sqrt(np.maximum(dot(w, w), 1e-300)); e = w / wn[:, None]
    L, V = np.linalg.eigh(S); L = L[:, ::-1]; V = V[:, :, ::-1]                        # as c5_cubes.site_quantities: l1 >= l2 >= l3
    ci = np.einsum("nij,ni->nj", V, e); DL = np.einsum("nki,nkl,nlj->nij", V, sym0(D), V)
    s21 = L[:, 1] - L[:, 0]; s23 = L[:, 1] - L[:, 2]; s21 = np.where(s21 == 0, np.nan, s21); s23 = np.where(s23 == 0, np.nan, s23)
    cD = curl(D); dw = (cD - dot(cD, e)[:, None] * e) / wn[:, None]; c2 = ci[:, 1]
    return tau * (2 * c2 * (ci[:, 0] * DL[:, 1, 0] / s21 + ci[:, 2] * DL[:, 1, 2] / s23) + 2 * c2 * dot(V[:, :, 1], dw))


def lap_grad(G, h):
    """nu-free Laplacian of every component of G (N,N,N,3,3), eighth order, float32 out."""
    LG = np.empty_like(G)
    for i in range(3):
        for j in range(3):
            g = G[..., i, j].astype(np.float64); LG[..., i, j] = sum(c.fd(g, ax, h, 2) for ax in range(3))
    return LG


def main():
    ds, cube, out = sys.argv[1:4]
    if os.path.exists(out): print("exists"); return
    K = c.DATASETS[ds]; nu, eps = K["NU"], K["EPS"]; tau = np.sqrt(nu / eps); h = 2 * np.pi / K["NG"]
    z = np.load(cube); u = z["u"]; p = z["p"]; N = p.shape[0]; m = 8; B = 8
    G, Hs = c.grad_hess(u, p, h); Dv = lap_grad(G, h); Dv *= nu
    rot = np.zeros((2, 5, 3, 5))
    for x0 in range(m, N - m, B):
        sl = (slice(x0, min(x0 + B, N - m)), slice(m, N - m), slice(m, N - m))
        g = G[sl].reshape(-1, 3, 3).astype(np.float64); q = C5.site_quantities(g, c.unpack(Hs[sl].reshape(-1, 6)), nu, eps)
        Rv = visc_rate(q["S"], g, Dv[sl].reshape(-1, 3, 3).astype(np.float64), tau)
        cs = q["c"] ** 2; cl = np.where(cs.max(1) >= 0.7, cs.argmax(1), 3)
        for si, mk in enumerate(((q["Z"] >= 2) & (q["Z"] < 4) & (q["r"] < 1), (q["Z"] >= 4) & (q["r"] < 1))):
            for k in range(5):
                s = mk if k == 4 else mk & (cl == k)
                for ig, gg in enumerate(GAPS):
                    t = s & (q["gap"] >= gg)
                    rot[si, k, ig] += [t.sum(), Rv[t].sum(), q["R_tilt"][t].sum(), q["R_vort"][t].sum(), q["R_pres"][t].sum()]
    np.savez_compressed(out + ".part.npz", meta=json.dumps(dict(dataset=ds, cube=cube, side=N, columns=["n", "R_visc", "R_tilt", "R_vort", "R_pres"])),
                        GAPS=np.array(GAPS), rot=rot)
    os.replace(out + ".part.npz", out); print("done", out, "side", N, flush=True)


if __name__ == "__main__":
    main()
