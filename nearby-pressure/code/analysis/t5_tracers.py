#!/usr/bin/env python3
"""Per-window sums from the tracer records: forecast by enstrophy, strain-axis budget, viscous tilting.
Usage: t5_tracers.py <windows dir> <w index> <out.npz> --N <grid>.   Conventions (units, predictors, target) are those of a2_forecast.py."""
import sys, os, argparse, numpy as np
EPS = 0.103; EYE = np.eye(3); PAIR = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)); HOR = (0.5, 1.0, 2.0, 3.0, 4.0)
PRED = ["u", "au", "fnear8", "ffar8", "d", "ffar8_perm"]; GAPS = (0.05, 0.1, 0.2)
GRP = ["low", "mid", "high", "all", "Z0-1", "Z1-2", "Z2-4", "Z4-8", "Z8-16", "Z16+", "Z8+"]
ZG = {"Z0-1": (0, 1), "Z1-2": (1, 2), "Z2-4": (2, 4), "Z4-8": (4, 8), "Z8-16": (8, 16), "Z16+": (16, np.inf), "Z8+": (8, np.inf)}
TB = np.linspace(-8, 4, 121)                                                                                  # log10 of squared tilting rates times tau^2
def dot(a, b): return np.einsum('...i,...i->...', a, b)
def mv(A, b): return np.einsum('...ij,...j->...i', A, b)
def unit(x): return x / np.sqrt(np.maximum(dot(x, x), 1e-300))[..., None]
def perp(x, m): return x - dot(x, m)[..., None] * m
def sym6(h):
    H = np.empty(h.shape[:-1] + (3, 3))
    for k, (i, j) in enumerate(PAIR): H[..., i, j] = H[..., j, i] = h[..., k]
    return H
def curl(G): return np.stack([G[..., 2, 1] - G[..., 1, 2], G[..., 0, 2] - G[..., 2, 0], G[..., 1, 0] - G[..., 0, 1]], -1)
def sym0(G): S = (G + G.swapaxes(-1, -2)) / 2; return S - np.trace(S, axis1=-2, axis2=-1)[..., None, None] * EYE / 3
def eig3(S): L, V = np.linalg.eigh(S); return L[:, ::-1], V[:, :, ::-1]                                          # L1 >= L2 >= L3
def rates(G, H, VG, FG, tau):
    """Parts of D c_2^2/Dt (times tau) and D alpha/Dt (times tau^2), with the viscous and force parts."""
    S = sym0(G); w = curl(G); wn = np.sqrt(np.maximum(dot(w, w), 1e-300)); e = w / wn[:, None]; Se = mv(S, e); al = dot(Se, e); v = Se - al[:, None] * e
    L, V = eig3(S); ci = np.einsum('nij,ni->nj', V, e); D = VG + FG; DS = sym0(D); dw = perp(curl(D), e) / wn[:, None]
    HL = np.einsum('nki,nkl,nlj->nij', V, H, V); DL = np.einsum('nki,nkl,nlj->nij', V, DS, V); c2 = ci[:, 1]; s21, s23 = L[:, 1] - L[:, 0], L[:, 1] - L[:, 2]
    s21 = np.where(s21 == 0, np.nan, s21); s23 = np.where(s23 == 0, np.nan, s23); w2 = wn ** 2
    R = [2 * c2 ** 2 * (L[:, 1] - al), -0.5 * w2 * c2 ** 2 * (ci[:, 0] ** 2 / s21 + ci[:, 2] ** 2 / s23), -2 * c2 * (ci[:, 0] * HL[:, 1, 0] / s21 + ci[:, 2] * HL[:, 1, 2] / s23),
         2 * c2 * (ci[:, 0] * DL[:, 1, 0] / s21 + ci[:, 2] * DL[:, 1, 2] / s23) + 2 * c2 * dot(V[:, :, 1], dw)]
    A = [dot(v, v), -al ** 2, -dot(e, mv(H, e)), dot(e, mv(DS, e)) + 2 * dot(v, dw)]
    sn = np.sqrt(np.maximum(np.einsum('nij,nij->n', S, S), 1e-300)); gap = np.minimum(L[:, 0] - L[:, 1], L[:, 1] - L[:, 2]) / sn
    return dict(R=np.stack(R, 1) * tau, A=np.stack(A, 1) * tau ** 2, gap=gap, c=ci, al=al * tau, v=v * tau, d=dw * tau, e=e, S=S, w2=w2, Ks=0.5 * sn ** 2, V=V, L=L)
def partner(n, rng):
    """Index of another element for each of n elements: one cyclic shift of a random order, so nobody is paired with itself."""
    p = rng.permutation(n); q = np.empty(n, int); q[p] = np.roll(p, 1); return q
def projected(dG, q0):
    """Total rate of c_2^2 and of alpha from the measured dG/dt (per Kolmogorov time), projected with the axes at the conditioning time."""
    V, ci, e, S = q0["V"], q0["c"], q0["e"], q0["S"]; L = q0["L"]; DS = sym0(dG); dw = perp(curl(dG), e) / np.sqrt(q0["w2"])[:, None]; DL = np.einsum('nki,nkl,nlj->nij', V, DS, V); c2 = ci[:, 1]
    s21, s23 = L[:, 1] - L[:, 0], L[:, 1] - L[:, 2]; s21 = np.where(s21 == 0, np.nan, s21); s23 = np.where(s23 == 0, np.nan, s23)
    return 2 * c2 * (ci[:, 0] * DL[:, 1, 0] / s21 + ci[:, 2] * DL[:, 1, 2] / s23) + 2 * c2 * dot(V[:, :, 1], dw), dot(e, mv(DS, e)) + 2 * dot(e, mv(S, dw))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("wdir"); ap.add_argument("w", type=int); ap.add_argument("out"); ap.add_argument("--N", type=int, required=True); a = ap.parse_args()
    if os.path.exists(a.out): print("exists"); return
    eta = 2.0 / (a.N / 3.0); nu = (eta ** 4 * EPS) ** (1.0 / 3.0); tau = np.sqrt(nu / EPS); rec = np.load(os.path.join(a.wdir, "w%03d_rec.npy" % a.w), mmap_mode="r"); meta = np.load(os.path.join(a.wdir, "w%03d_meta.npz" % a.w))
    cols = [str(x) for x in meta["cols"]]; ci = {k: i for i, k in enumerate(cols)}; lab = meta["label"].astype(int); L, M = rec.shape[:2]; t0 = L // 2; dts = float(meta["dt"]) * int(meta["nsub"]); assert abs(dts / (0.1 * tau) - 1) < 1e-6
    six = lambda r, p: sym6(r[:, [ci[p + "%d%d" % q] for q in PAIR]]); nine = lambda r, p: r[:, [ci[p + "%d%d" % (i, j)] for i in range(3) for j in range(3)]].reshape(-1, 3, 3); row = lambda s: np.asarray(rec[s]).astype(np.float64)
    r0 = row(t0); G = nine(r0, "G"); H = six(r0, "H"); HB = six(r0, "HB8_"); VG = nine(r0, "VG"); FG = nine(r0, "FG"); q = rates(G, H, VG, FG, tau); e0 = q["e"]; KM = EPS / (4 * nu); Z = q["w2"] / 2 / (2 * KM); r = q["Ks"] / KM / np.maximum(Z, 1e-300)
    dv = perp(curl(VG), e0) / np.sqrt(q["w2"])[:, None] * tau; f = -perp(mv(H, e0), e0) * tau ** 2; ff = -perp(mv(HB, e0), e0) * tau ** 2; masks = []
    for g in GRP: masks.append(np.flatnonzero(lab == dict(low=18, mid=19, high=20, all=-1)[g]) if g not in ZG else np.flatnonzero((lab == -1) & (Z >= ZG[g][0]) & (Z < ZG[g][1]) & (r < 1)))
    rng = np.random.default_rng(9000 + a.w); X0 = dict(u=q["v"], au=q["al"][:, None] * q["v"], fnear8=f - ff, ffar8=ff, d=dv); GR = np.zeros((len(GRP), 6, 6)); XY = np.zeros((len(GRP), len(HOR), 6)); YY = np.zeros((len(GRP), len(HOR))); X = {}
    for ig, m in enumerate(masks):
        if len(m) < 2: continue
        pm = m[partner(len(m), rng)]; X[ig] = np.stack([X0[k][m] for k in PRED[:5]] + [perp(ff[pm], e0[m])], 1); GR[ig] = np.einsum('npi,nqi->pq', X[ig], X[ig])
    for ih, hz in enumerate(HOR):
        y = perp(unit(curl(nine(row(t0 + int(round(hz / 0.1))), "G"))), e0)
        for ig, m in enumerate(masks):
            if ig in X: XY[ig, ih] = np.einsum('npi,ni->p', X[ig], y[m]); YY[ig, ih] = dot(y[m], y[m]).sum()
    cc = meta["cellcount"].astype(float); wt = np.zeros(M); sets = (lab >= 18) & (lab <= 20) & (Z >= 2) & (Z < 4) & (r < 1)
    for g in (18, 19, 20): wt[lab == g] = cc[g] / max((lab == g).sum(), 1)
    Gt = {}
    for s in (-2, -1, 1, 2): Gt[s] = nine(row(t0 + s), "G")
    mc, ma = projected((8 * (Gt[1] - Gt[-1]) - (Gt[2] - Gt[-2])) / (12 * 0.1), q); ma = ma * tau; cs = q["c"] ** 2; cl = np.where(cs.max(1) >= 0.7, cs.argmax(1), 3); ROT = np.zeros((5, 3, 7)); ALP = np.zeros((5, 7))
    for k in range(5):
        s = sets if k == 4 else sets & (cl == k)
        for ig, g in enumerate(GAPS): t = s & (q["gap"] >= g); ww = wt[t]; ROT[k, ig] = [ww.sum(), *(ww[:, None] * q["R"][t]).sum(0), (ww * mc[t]).sum(), t.sum()]
        ww = wt[s]; ALP[k] = [ww.sum(), *(ww[:, None] * q["A"][s]).sum(0), (ww * ma[s]).sum(), s.sum()]
    m = lab == -1; v2 = dot(q["v"], q["v"])[m]; d2 = dot(dv, dv)[m]; tt = q["v"][m] + dv[m]; t2 = dot(tt, tt); lg = lambda x: np.log10(np.maximum(x, 1e-300)); HT = np.stack([np.histogram(lg(x), TB)[0] for x in (v2, d2, t2)])
    ib = np.clip(np.digitize(lg(t2), TB) - 1, 0, len(TB) - 2); TS = np.stack([np.bincount(ib, weights=x, minlength=len(TB) - 1) for x in (np.ones(len(t2)), v2, d2, t2)])
    np.savez(a.out + ".part.npz", groups=np.array(GRP), pred=np.array(PRED), hor=np.array(HOR), n=np.array([len(m_) for m_ in masks], float), GR=GR, XY=XY, YY=YY, ROT=ROT, ALP=ALP, GAPS=np.array(GAPS), TB=TB, HT=HT, TS=TS, tilt=np.array([v2.sum(), d2.sum(), t2.sum(), len(t2)]), tau=tau); os.replace(a.out + ".part.npz", a.out); print("done", a.out, flush=True)
if __name__ == "__main__": main()
