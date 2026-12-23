#!/usr/bin/env python3
"""Later response of the pressure and viscous terms, sums per window; numpy only; Kolmogorov units.
Vorticity: e = omega/|omega|, chi = P S e, delta = P (nu Lap omega + curl F)/|omega| (viscous d plus forcing dF), de/dt = chi + delta.
Exact turning-rate equation:  D chi/Dt = f - 2 alpha chi + V - (chi.(chi + delta)) e,
    f = -P H e,   V = P (nu Lap S + F_S) e + (P S - alpha) delta.
closure part: residual of this equation along the path (central differences), sums per group of |res|^2, |Dchi/Dt|^2 and of each term.
forecast part: forecast normal equations (GR, XY, YY) for y(h) = P(t0) e(t0+h), and regressions of the later push XF, later delta XD and later
      viscous/forcing drive XV on the predictors at t0, plus the stretching kernel GAL.
precession part:  precession: signed angle theta(u) of x(t0+u) (transported to the plane normal to m(t0)) about m(t0), for x = push (full, near8, far8)
      and the turning rate chi; m = vorticity e and a carried line element (random at the first sample); w = (omega(t0).m(t0))/2.
      Stores per group sums of theta*w, w^2, theta, w, log size ratio, and per tercile of |w| the sums of theta and w.
Usage: m5_mech.py <windows dir> <w index> <out.npz> [--N 768]"""
import os, argparse, numpy as np
EPS = 0.103; GROUPS = (18, 19, 20, 21, -1); EYE = np.eye(3); PAIR = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
BANDS = {"full": (0, None), "near8": (0, 8), "far8": (8, None), "in4": (0, 4), "b4_8": (4, 8), "b8_16": (8, 16), "b16_40": (16, 40), "out40": (40, None)}
PRED = ["u", "au", "d"] + list(BANDS); HOR = (1.0, 2.0, 3.0); NS = 31; US = (0.1, 0.2, 0.3, 0.5, 1.0); XS = ("full", "near8", "far8", "chi")
def dot(a, b): return np.einsum('...i,...i->...', a, b)
def mv(A, b): return np.einsum('...ij,...j->...i', A, b)
def unit(x): return x / np.sqrt(np.maximum(dot(x, x), 1e-300))[..., None]
def perp(x, m): return x - dot(x, m)[..., None] * m
def curl(G): return np.stack([G[..., 2, 1] - G[..., 1, 2], G[..., 0, 2] - G[..., 2, 0], G[..., 1, 0] - G[..., 0, 1]], -1)
def expm4(A): A2 = A @ A; return EYE + A + A2 / 2 + A2 @ A / 6 + A2 @ A2 / 24
def sym6(h):
    H = np.empty(h.shape[:-1] + (3, 3))
    for k, (i, j) in enumerate(PAIR): H[..., i, j] = H[..., j, i] = h[..., k]
    return H
def sym(A): return (A + A.swapaxes(-1, -2)) / 2
def Sof(G): S = sym(G); return S - np.trace(S, axis1=-2, axis2=-1)[..., None, None] * EYE / 3
def transport(v, a, b):
    c = dot(a, b); k = np.cross(a, b); return v * c[:, None] + np.cross(k, v) + k * (dot(k, v) / np.maximum(1 + c, 1e-12))[:, None]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("wdir"); ap.add_argument("w", type=int); ap.add_argument("out"); ap.add_argument("--N", type=int, default=768)
    a = ap.parse_args(); kmax = a.N / 3.0; eta = 2.0 / kmax; nu = (eta ** 4 * EPS) ** (1.0 / 3.0); tau = np.sqrt(nu / EPS)
    rec = np.load(os.path.join(a.wdir, "w%03d_rec.npy" % a.w), mmap_mode="r"); meta = np.load(os.path.join(a.wdir, "w%03d_meta.npz" % a.w))
    cols = [str(c) for c in meta["cols"]]; ci = {c: i for i, c in enumerate(cols)}
    lab = meta["label"].astype(int); L, M = rec.shape[:2]; t0 = L // 2; dts = float(meta["dt"]) * int(meta["nsub"]); assert abs(dts / (0.1 * tau) - 1) < 1e-6
    dt = dts / tau; gm = [np.nonzero(lab == g)[0] for g in GROUPS]; NG = len(GROUPS); rng = np.random.default_rng(9500 + a.w)
    def gsum(q): return np.array([q[m].sum() for m in gm])
    nine = lambda pre: [ci[pre + "%d%d" % (i, j)] for i in range(3) for j in range(3)]
    gi, vi, fi = nine("G"), nine("VG"), nine("FG"); hi = {0: [ci["H%d%d" % p] for p in PAIR]}
    for R in (4, 8, 16, 40): hi[R] = [ci["HB%d_%d%d" % ((R,) + p)] for p in PAIR]
    Gt = np.empty((L, M, 3, 3), np.float32); VG = np.empty((L, M, 3, 3), np.float32); FG = np.empty((L, M, 3, 3), np.float32); Hs = {R: np.empty((L, M, 6), np.float32) for R in hi}
    for s in range(L):
        r = np.asarray(rec[s]); Gt[s] = (r[:, gi].astype(np.float64) * tau).reshape(M, 3, 3)
        VG[s] = (r[:, vi].astype(np.float64) * tau ** 2).reshape(M, 3, 3); FG[s] = (r[:, fi].astype(np.float64) * tau ** 2).reshape(M, 3, 3)
        for R, ii in hi.items(): Hs[R][s] = r[:, ii].astype(np.float64) * tau ** 2
    def hb(s, R): return sym6(Hs[R][s].astype(np.float64))
    def Hk(s, k): a_, b_ = BANDS[k]; H = hb(s, a_); return H if b_ is None else H - hb(s, b_)
    # ---- vorticity path quantities
    E = np.empty((L, M, 3)); CHI = np.empty((L, M, 3)); DEL = np.empty((L, M, 3)); DV = np.empty((L, M, 3)); VV = np.empty((L, M, 3)); AL = np.empty((L, M)); W2 = np.empty((L, M))
    for s in range(L):
        G = Gt[s].astype(np.float64); w = curl(G); wn = np.sqrt(dot(w, w)); e = w / wn[:, None]; S = Sof(G); al = dot(e, mv(S, e))
        dv = perp(curl(VG[s].astype(np.float64)), e) / wn[:, None]; df = perp(curl(FG[s].astype(np.float64)), e) / wn[:, None]; de = dv + df
        E[s] = e; CHI[s] = perp(mv(S, e), e); DEL[s] = de; DV[s] = dv; AL[s] = al; W2[s] = wn
        VV[s] = perp(mv(sym(VG[s].astype(np.float64) + FG[s].astype(np.float64)), e), e) + perp(mv(S, de), e) - al[:, None] * de
    # ---- closure part: budget residual
    BUD = np.zeros((NG, 6))      # sums: |Dchi|^2, |res|^2, |f|^2, |2 alpha chi|^2, |V|^2, |res without V|^2
    for s in range(1, L - 1):
        e = E[s]; Dchi = (CHI[s + 1] - CHI[s - 1]) / (2 * dt); f = -perp(mv(hb(s, 0), e), e)
        rhs0 = f - 2 * AL[s][:, None] * CHI[s] - dot(CHI[s], CHI[s] + DEL[s])[:, None] * e; res = Dchi - rhs0 - VV[s]; res0 = Dchi - rhs0
        BUD += np.stack([gsum(dot(Dchi, Dchi)), gsum(dot(res, res)), gsum(dot(f, f)), gsum(4 * AL[s] ** 2 * dot(CHI[s], CHI[s])), gsum(dot(VV[s], VV[s])), gsum(dot(res0, res0))], 1)
    # ---- forecast part: forecast sums and regressions of the later drives
    e0 = E[t0]; X = {"u": CHI[t0], "au": AL[t0][:, None] * CHI[t0], "d": DV[t0]}
    F0 = {k: -perp(mv(Hk(t0, k), e0), e0) for k in BANDS}; X.update(F0); XA = np.stack([X[p] for p in PRED], 1); NP = len(PRED)
    GR = np.zeros((NG, NP, NP)); XY = np.zeros((NG, len(HOR), NP)); YY = np.zeros((NG, len(HOR)))
    for ig, m in enumerate(gm):
        GR[ig] = np.einsum('npi,nqi->pq', XA[m], XA[m])
        for ih, h in enumerate(HOR):
            y = perp(E[t0 + int(round(h / dt))], e0); XY[ig, ih] = np.einsum('npi,ni->p', XA[m], y[m]); YY[ig, ih] = dot(y[m], y[m]).sum()
    XF = np.zeros((NG, NS, NP)); XD = np.zeros((NG, NS, NP)); XV = np.zeros((NG, NS, NP)); GAL = np.zeros((NG, NS)); cum = np.zeros(M)
    for i in range(NS):
        s = t0 + i
        if i > 0: cum += 0.5 * (AL[s] + AL[s - 1]) * dt
        GAL[:, i] = gsum(np.exp(-2 * cum)); fp = perp(-perp(mv(hb(s, 0), E[s]), E[s]), e0); dp = perp(DEL[s], e0); vp = perp(VV[s], e0)
        for ig, m in enumerate(gm):
            XF[ig, i] = np.einsum('npi,ni->p', XA[m], fp[m]); XD[ig, i] = np.einsum('npi,ni->p', XA[m], dp[m]); XV[ig, i] = np.einsum('npi,ni->p', XA[m], vp[m])
    # ---- precession part: precession about the direction
    l = unit(rng.normal(size=(M, 3))); LT = np.empty((L, M, 3)); LT[0] = l
    for s in range(L - 1): l = unit(mv(expm4(0.5 * dt * (Gt[s].astype(np.float64) + Gt[s + 1])), l)); LT[s + 1] = l
    PRE = np.zeros((2, len(XS), len(US), NG, 5)); TER = np.zeros((2, len(XS), len(US), NG, 3, 3))
    for it, Mt in enumerate((E, LT)):
        m0 = Mt[t0]; w0 = dot(curl(Gt[t0].astype(np.float64)), m0) / 2
        def xs(s):
            m = Mt[s]; G = Gt[s].astype(np.float64); o = {k: -perp(mv(Hk(s, k), m), m) for k in ("full", "near8", "far8")}
            o["chi"] = perp(mv(Sof(G) if it == 0 else G, m), m); return o
        X0 = xs(t0)
        aw = np.abs(w0); ter = np.zeros(M, int)
        for ig, m in enumerate(gm):
            if len(m) > 3: q1, q2 = np.quantile(aw[m], [1 / 3, 2 / 3]); ter[m] = (aw[m] > q1).astype(int) + (aw[m] > q2).astype(int)
        for iu, u in enumerate(US):
            s = t0 + int(round(u / dt)); XU = xs(s)
            for ix, k in enumerate(XS):
                x0 = X0[k]; xu = perp(transport(XU[k], Mt[s], m0), m0)
                th = np.arctan2(dot(m0, np.cross(x0, xu)), dot(x0, xu)); lr = 0.5 * np.log(np.maximum(dot(xu, xu), 1e-300) / np.maximum(dot(x0, x0), 1e-300))
                PRE[it, ix, iu] = np.stack([gsum(th * w0), gsum(w0 * w0), gsum(th), gsum(w0), gsum(lr)], 1)
                for t in range(3):
                    sel = (ter == t).astype(float); TER[it, ix, iu, :, t] = np.stack([gsum(th * sel), gsum(w0 * sel), gsum(sel)], 1)
    np.savez(a.out, groups=np.array(GROUPS), pred=np.array(PRED), hor=np.array(HOR), us=np.array(US), xs=np.array(XS), dt=dt, n=np.array([len(m) for m in gm], float),
             BUD=BUD, GR=GR, XY=XY, YY=YY, XF=XF, XD=XD, XV=XV, GAL=GAL, PRE=PRE, TER=TER)

if __name__ == "__main__": main()
