#!/usr/bin/env python3
"""Per-window sums for the test of paper section 6, by group of tracers and by
variant of the shells of source distance.  Numpy only; Kolmogorov units.  The physics is that of m5_mech.py (its part
forecast part and the residual of b10_window.py), which this program reproduces for the earlier groups and the fixed shells.

  e = omega/|omega|,  v = P S e,  delta = P (nu Lap omega + curl F)/|omega|,  f = -P H e,
  V = P (nu Lap S + F_S) e + (P S - alpha) delta,      D v/Dt = f - 2 alpha v + V - (v.(v + delta)) e .
Predictors at the selection time t0: u = v, au = alpha v, d = viscous part of delta, and the parts of f from sources in a range of
distance (full, near8, far8, in4, b4_8, b8_16, b16_40, out40), all normal to e(t0).  Sums per group and variant:
  GR  predictor Gram matrix;  XY, YY  forecast of P0 e(t0 + h), h = 1, 2, 3;  XF, XD, XV  predictors against the later total f,
  delta and V (projected normal to e(t0)) at 0, 0.1, ..., 3.0;  GAL  sum of exp(-2 int alpha dt);  RES  residual and rate of
  change of the equation of v over 0-2;  IV2, IF2  sums of the squared integrals of V and f over 0-2.
Local time : with w0 = |omega| tau_eta = sqrt(Z) of the tracer at t0, the later f and V are also taken at the times s / w0, s = 0, 0.25, ..., 4
(linear interpolation between samples), for the tracers with 4 / w0 <= 3 (Z >= 16/9): sums XFs, XVs against the predictors, GRs their Gram
matrix, ns their number.
Variants: "fix" (edges 4, 8, 16, 40 eta from the recorded ball averages);  and, where the auxiliary columns exist, "lad" (the same
edges at the nearest ladder radius), and for each length L in K8, K16, W8, W16 the edges times rho = clip(L / L_ref, 1/2, 2), each
taken at the nearest ladder radius (exact ball averages), with L_ref the median over the group ("o"), over cells
18-20 ("c"), and the own factors permuted within the group ("s").
Groups: every selected cell ("c18", ...), all tracers taken at random ("all"), those sorted by their recorded state at t0 with
r < 1 ("rZ2": 2 <= Z < 4, "rZ4", "rZ8", "rZ16": Z >= 16), and the cells of 8 <= Z < 16 and of Z >= 16 pooled ("pZ8", "pZ16").

Every selected cell is also split at the median recorded Z of its tracers into a
lower half ("c24a") and an upper half ("c24b"), fixed shells only; RES25 is the residual over 0-2.5.

Usage: s8_mech.py <windows dir> <w> <out.npz> --N 768 [--old]      (--old: a window of the earlier runs, 101 samples, no auxiliary columns)"""
import os, argparse, numpy as np
EPS = 0.103; EYE = np.eye(3); PAIR = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
BANDS = {"full": (0, None), "near8": (0, 8), "far8": (8, None), "in4": (0, 4), "b4_8": (4, 8), "b8_16": (8, 16), "b16_40": (16, 40), "out40": (40, None)}
SGRID = tuple(0.25 * k for k in range(17))          # local times s = |omega(t0)| t
PRED = ["u", "au", "d"] + list(BANDS); HOR = (1.0, 2.0, 3.0); NS = 31; EDGES = (4.0, 8.0, 16.0, 40.0); LENS = ("K8", "K16", "W8", "W16"); QS = (0.05, 0.25, 0.5, 0.75, 0.95)
def dot(a, b): return np.einsum('...i,...i->...', a, b)
def mv(A, b): return np.einsum('...ij,...j->...i', A, b)
def perp(x, m): return x - dot(x, m)[..., None] * m
def curl(G): return np.stack([G[..., 2, 1] - G[..., 1, 2], G[..., 0, 2] - G[..., 2, 0], G[..., 1, 0] - G[..., 0, 1]], -1)
def sym6(h):
    H = np.empty(h.shape[:-1] + (3, 3))
    for k, (i, j) in enumerate(PAIR): H[..., i, j] = H[..., j, i] = h[..., k]
    return H
def sym(A): return (A + A.swapaxes(-1, -2)) / 2
def Sof(G): S = sym(G); return S - np.trace(S, axis1=-2, axis2=-1)[..., None, None] * EYE / 3

def ladder_nearest(HL, lad, R):
    """Ball-averaged Hessian (n, 6) at the ladder radius nearest in log R to each of the radii R (n,): exact averages, no interpolation.  Also returns the index of the radius used."""
    x = np.log(lad); k = np.clip(np.rint((np.log(R) - x[0]) / (x[1] - x[0])).astype(int), 0, len(lad) - 1); return HL[np.arange(len(R)), k], k

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("wdir"); ap.add_argument("w", type=int); ap.add_argument("out"); ap.add_argument("--N", type=int, default=768); ap.add_argument("--old", action="store_true")
    a = ap.parse_args(); kmax = a.N / 3.0; eta = 2.0 / kmax; nu = (eta ** 4 * EPS) ** (1.0 / 3.0); tau = np.sqrt(nu / EPS)
    rec = np.load(os.path.join(a.wdir, "w%03d_rec.npy" % a.w), mmap_mode="r"); meta = np.load(os.path.join(a.wdir, "w%03d_meta.npz" % a.w))
    cols = [str(c) for c in meta["cols"]]; ci = {c: i for i, c in enumerate(cols)}; lab = meta["label"].astype(int); Lr, M = rec.shape[:2]
    t0r = Lr // 2 if a.old else int(meta["pre"]); dts = float(meta["dt"]) * int(meta["nsub"]); assert abs(dts / (0.1 * tau) - 1) < 1e-6; dt = dts / tau
    s_lo = t0r - 1; L = NS + 2; t0 = 1; assert s_lo >= 0 and s_lo + L <= Lr, (Lr, t0r)          # samples t0 - 1 ... t0 + NS
    nine = lambda pre: [ci[pre + "%d%d" % (i, j)] for i in range(3) for j in range(3)]
    gi, vi, fi = nine("G"), nine("VG"), nine("FG"); h0 = [ci["H%d%d" % p] for p in PAIR]; hR = {R: [ci["HB%d_%d%d" % ((int(R),) + p)] for p in PAIR] for R in EDGES}
    Gt = np.empty((L, M, 3, 3), np.float32); VG = np.empty((L, M, 3, 3), np.float32); FG = np.empty((L, M, 3, 3), np.float32); H0 = np.empty((L, M, 6), np.float32); HB = {}
    for s in range(L):
        r = np.asarray(rec[s_lo + s]); Gt[s] = (r[:, gi].astype(np.float64) * tau).reshape(M, 3, 3)
        VG[s] = (r[:, vi].astype(np.float64) * tau ** 2).reshape(M, 3, 3); FG[s] = (r[:, fi].astype(np.float64) * tau ** 2).reshape(M, 3, 3); H0[s] = r[:, h0].astype(np.float64) * tau ** 2
        if s == t0:
            for R, ii in hR.items(): HB[R] = (r[:, ii].astype(np.float64) * tau ** 2).astype(np.float32).astype(np.float64)
    # ---- path quantities
    E = np.empty((L, M, 3)); CHI = np.empty((L, M, 3)); DEL = np.empty((L, M, 3)); DV = np.empty((L, M, 3)); VV = np.empty((L, M, 3)); AL = np.empty((L, M)); FF = np.empty((L, M, 3))
    for s in range(L):
        G = Gt[s].astype(np.float64); w = curl(G); wn = np.sqrt(dot(w, w)); e = w / wn[:, None]; S = Sof(G); al = dot(e, mv(S, e))
        dv = perp(curl(VG[s].astype(np.float64)), e) / wn[:, None]; df = perp(curl(FG[s].astype(np.float64)), e) / wn[:, None]; de = dv + df
        E[s] = e; CHI[s] = perp(mv(S, e), e); DEL[s] = de; DV[s] = dv; AL[s] = al
        VV[s] = perp(mv(sym(VG[s].astype(np.float64) + FG[s].astype(np.float64)), e), e) + perp(mv(S, de), e) - al[:, None] * de
        FF[s] = -perp(mv(sym6(H0[s].astype(np.float64)), e), e)
    e0 = E[t0]; G0 = Gt[t0].astype(np.float64); w0 = curl(G0); Z0 = dot(w0, w0); S0 = Sof(G0); K0 = 2 * np.einsum('nij,nij->n', S0, S0); r0 = K0 / np.maximum(Z0, 1e-300)
    # residual of the equation of v over 0-2 (samples t0 ... t0 + 20, second-order differences), per tracer
    res2 = np.zeros(M); nrm2 = np.zeros(M); res25 = np.zeros(M); nrm25 = np.zeros(M)
    for s in range(t0, t0 + 26):
        Dv = (CHI[s + 1] - CHI[s - 1]) / (2 * dt); rr = Dv - (FF[s] - 2 * AL[s][:, None] * CHI[s] - dot(CHI[s], CHI[s] + DEL[s])[:, None] * E[s] + VV[s]); res25 += dot(rr, rr); nrm25 += dot(Dv, Dv)
        if s < t0 + 21: res2 += dot(rr, rr); nrm2 += dot(Dv, Dv)
    # later quantities normal to e(t0)
    FP = np.empty((NS, M, 3)); DP = np.empty((NS, M, 3)); VP = np.empty((NS, M, 3)); GALt = np.empty((NS, M)); cum = np.zeros(M)
    for i in range(NS):
        s = t0 + i
        if i > 0: cum += 0.5 * (AL[s] + AL[s - 1]) * dt
        GALt[i] = np.exp(-2 * cum); FP[i] = perp(FF[s], e0); DP[i] = perp(DEL[s], e0); VP[i] = perp(VV[s], e0)
    Yh = [perp(E[t0 + int(round(h / dt))], e0) for h in HOR]
    # the same at local times s / w0 (w0 = sqrt(Z0) in Kolmogorov units), for the tracers whose last local time lies within the record
    w0n = np.sqrt(Z0); okS = SGRID[-1] / np.maximum(w0n, 1e-30) <= (NS - 1) * dt + 1e-9; FPs = np.zeros((len(SGRID), M, 3)); VPs = np.zeros((len(SGRID), M, 3)); ar = np.arange(M)
    for k, sv in enumerate(SGRID):
        q = np.where(okS, sv / np.maximum(w0n, 1e-30) / dt, 0.0); j = np.minimum(np.floor(q).astype(int), NS - 2); al_ = (q - j)[:, None]
        FPs[k] = FP[j, ar] * (1 - al_) + FP[j + 1, ar] * al_; VPs[k] = VP[j, ar] * (1 - al_) + VP[j + 1, ar] * al_
    k2 = int(round(2.0 / dt)); wt = np.full(k2 + 1, dt); wt[0] = wt[-1] = dt / 2; IV = np.einsum('s,sni->ni', wt, VP[:k2 + 1]); IF = np.einsum('s,sni->ni', wt, FP[:k2 + 1])
    Hfull = sym6(H0[t0].astype(np.float64)); base = {"u": CHI[t0], "au": AL[t0][:, None] * CHI[t0], "d": DV[t0]}
    def parts(m, Hedge):
        """Predictor array (n, NP, 3) for the tracers m, with Hedge[R] the ball-averaged Hessian (n, 3, 3) at the (scaled) edge R."""
        em = e0[m]; Hk = {"full": Hfull[m], "near8": Hfull[m] - Hedge[8.0], "far8": Hedge[8.0], "in4": Hfull[m] - Hedge[4.0], "b4_8": Hedge[4.0] - Hedge[8.0],
                          "b8_16": Hedge[8.0] - Hedge[16.0], "b16_40": Hedge[16.0] - Hedge[40.0], "out40": Hedge[40.0]}
        X = {k: base[k][m] for k in ("u", "au", "d")}; X.update({k: -perp(mv(Hk[k], em), em) for k in BANDS}); return np.stack([X[p] for p in PRED], 1)
    # ---- auxiliary columns: ladder and local lengths (eta units)
    new = not a.old
    if new:
        aux = meta["aux"].astype(np.float64); ai = {str(c): i for i, c in enumerate(meta["aux_cols"])}; lad = meta["ladder"].astype(np.float64); KL = len(lad)
        HL = np.stack([np.stack([aux[:, ai["HL%d_%d%d" % ((k,) + p)]] for p in PAIR], 1) for k in range(KL)], 1) * tau ** 2        # (M, K, 6)
        LEN = {}
        for R in (8, 16):
            LEN["K%d" % R] = (EPS / (2 * nu * np.maximum(aux[:, ai["S2B%d" % R]], 1e-300))) ** 0.25
            LEN["W%d" % R] = np.sqrt(np.maximum(aux[:, ai["W2B%d" % R]], 1e-300) / np.maximum(aux[:, ai["GW2B%d" % R]], 1e-300)) / eta
        LENA = np.stack([LEN[k] for k in LENS], 1); ref = (lab >= 18) & (lab <= 20); LREF = np.median(LENA[ref], 0) if ref.any() else np.full(len(LENS), np.nan)
        # checks: the ladder against the recorded ball averages at 4, 8 and 16 eta (the same radii) and at 40 eta (nearest ladder radius)
        rms = lambda x: np.sqrt((x ** 2).mean()); step = float(lad[1] / lad[0]); H40, k40 = ladder_nearest(HL, lad, np.full(M, 40.0))
        CHK = dict(err40=rms(H40 - HB[40.0]) / rms(HB[40.0]), r40=float(lad[k40[0]]), step=step, err_nodes=np.array([rms(HL[:, int(np.argmin(np.abs(lad - R)))] - HB[R]) / rms(HB[R]) for R in (4.0, 8.0, 16.0)]))
        VARS = ["fix", "lad"] + [l + s for l in LENS for s in "ocs"]
    else: VARS = ["fix"]
    # ---- groups
    GN = []; GM = []
    for c in ([int(x) for x in meta["cells"]] if new else [18, 19, 20, 21]): GN.append("c%d" % c); GM.append(np.nonzero(lab == c)[0])          # the same list in every window
    rnd = lab == -1; GN.append("all"); GM.append(np.nonzero(rnd)[0])
    for nm, lo, hi in (("rZ2", 2, 4), ("rZ4", 4, 8), ("rZ8", 8, 16), ("rZ16", 16, np.inf)): GN.append(nm); GM.append(np.nonzero(rnd & (r0 < 1) & (Z0 >= lo) & (Z0 < hi))[0])
    if new:
        GN.append("pZ8"); GM.append(np.nonzero((lab >= 30) & (lab <= 32))[0]); GN.append("pZ16"); GM.append(np.nonzero((lab >= 36) & (lab <= 38))[0])
    HALF = set()
    for c in ([int(x) for x in meta["cells"]] if new else [18, 19, 20, 21]):          # lower and upper half of each cell by the recorded Z at t0
        m = np.nonzero(lab == c)[0]; zm = np.median(Z0[m]) if len(m) else 0.0
        for tag, mm in (("a", m[Z0[m] < zm]), ("b", m[Z0[m] >= zm])): GN.append("c%d%s" % (c, tag)); GM.append(mm); HALF.add(len(GN) - 1)
    NG, NV, NP = len(GN), len(VARS), len(PRED); rng = np.random.default_rng(9800 + a.w); RES25 = np.zeros((NG, 2))
    GR = np.zeros((NG, NV, NP, NP)); XY = np.zeros((NG, NV, len(HOR), NP)); YY = np.zeros((NG, len(HOR))); XF = np.zeros((NG, NV, NS, NP)); XD = np.zeros((NG, NV, NS, NP)); XV = np.zeros((NG, NV, NS, NP))
    NK = len(SGRID); XFs = np.zeros((NG, NV, NK, NP)); XVs = np.zeros((NG, NV, NK, NP)); GRs = np.zeros((NG, NV, NP, NP)); ns = np.zeros(NG)
    XIV = np.zeros((NG, NV, NP)); GAL = np.zeros((NG, NS)); RES = np.zeros((NG, 2)); IV2 = np.zeros(NG); IF2 = np.zeros(NG); n = np.zeros(NG)
    LQ = np.full((NG, len(LENS), len(QS)), np.nan); CLIP = np.full((NG, len(LENS), 2), np.nan); LCOR = np.full((NG, len(LENS), len(LENS)), np.nan); ZQ = np.full((NG, 3), np.nan)
    for ig, m in enumerate(GM):
        n[ig] = len(m)
        if len(m) < 20: continue
        GAL[ig] = GALt[:, m].sum(1); RES[ig] = (res2[m].sum(), nrm2[m].sum()); RES25[ig] = (res25[m].sum(), nrm25[m].sum()); IV2[ig] = dot(IV[m], IV[m]).sum(); IF2[ig] = dot(IF[m], IF[m]).sum(); ZQ[ig] = np.quantile(Z0[m], [0.25, 0.5, 0.75])
        for ih in range(len(HOR)): YY[ig, ih] = dot(Yh[ih][m], Yh[ih][m]).sum()
        if new:
            Lm = LENA[m]; LQ[ig] = np.quantile(Lm, QS, axis=0).T; LCOR[ig] = np.corrcoef(np.log(Lm).T); own = Lm / np.median(Lm, 0); perm = rng.permutation(len(m))
        for iv, v in enumerate(VARS):
            if ig in HALF and v != "fix": continue                       # the halves: fixed shells only
            if v == "fix": Hedge = {R: sym6(HB[R][m]) for R in EDGES}
            else:
                if v == "lad": rho = np.ones(len(m))
                else:
                    il = LENS.index(v[:-1]); raw = own[:, il] if v[-1] in "os" else Lm[:, il] / LREF[il]; rho = np.clip(raw, 0.5, 2.0)
                    if v[-1] == "o": CLIP[ig, il] = ((raw < 0.5).mean(), (raw > 2.0).mean())
                    if v[-1] == "s": rho = rho[perm]
                Hedge = {R: sym6(ladder_nearest(HL[m], lad, R * rho)[0]) for R in EDGES}
            XA = parts(m, Hedge); GR[ig, iv] = np.einsum('npi,nqi->pq', XA, XA)
            for ih in range(len(HOR)): XY[ig, iv, ih] = np.einsum('npi,ni->p', XA, Yh[ih][m])
            ms = okS[m]; ns[ig] = ms.sum(); XS = XA[ms]; mm = m[ms]; GRs[ig, iv] = np.einsum('npi,nqi->pq', XS, XS); XFs[ig, iv] = np.einsum('npi,sni->sp', XS, FPs[:, mm]); XVs[ig, iv] = np.einsum('npi,sni->sp', XS, VPs[:, mm])
            XF[ig, iv] = np.einsum('npi,sni->sp', XA, FP[:, m]); XD[ig, iv] = np.einsum('npi,sni->sp', XA, DP[:, m]); XV[ig, iv] = np.einsum('npi,sni->sp', XA, VP[:, m]); XIV[ig, iv] = np.einsum('npi,ni->p', XA, IV[m])
    out = dict(groups=np.array(GN), variants=np.array(VARS), pred=np.array(PRED), hor=np.array(HOR), dt=dt, n=n, GR=GR, XY=XY, YY=YY, XF=XF, XD=XD, XV=XV, XIV=XIV, GAL=GAL, RES=RES, IV2=IV2, IF2=IF2, ZQ=ZQ, w=a.w, XFs=XFs, XVs=XVs, GRs=GRs, ns=ns, sgrid=np.array(SGRID), RES25=RES25)
    if new: out.update(LQ=LQ, CLIP=CLIP, LCOR=LCOR, LREF=LREF, lens=np.array(LENS), qs=np.array(QS), err40=CHK["err40"], r40=CHK["r40"], step=CHK["step"], err_nodes=CHK["err_nodes"], cellcount=meta["cellcount"])
    np.savez(a.out, **out)
    print("window", a.w, "groups", dict(zip(GN, n.astype(int).tolist())), "variants", len(VARS), ("ladder step %.3f; 40 eta taken at %.1f, difference from the record %.3f" % (CHK["step"], CHK["r40"], CHK["err40"])) if new else "")

if __name__ == "__main__": main()
