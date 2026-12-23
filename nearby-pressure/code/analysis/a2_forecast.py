#!/usr/bin/env python3
"""Forecast of the turning of a direction from quantities at time t0, by source
distance of the pressure, for the vorticity and for fluid line elements.  numpy only; columns are looked up by name.
For a unit direction m carried by the flow (vorticity e, or a line element l with D l/Dt = G l):
    u = P G m   (turning rate; for e it is chi = P S e),   a = m.S m,   push  f = -P H m,
    D u/Dt = -2 a u - |u|^2 m + f + (viscous and force terms)            [exact; for a line there is no viscous term in D^2 l/Dt^2 = -H l + ...]
Target  y(s) = P(t0) m(t0+s)  for horizons s; predictors at t0 (vectors perpendicular to m): u, a u, f_near_R = -P (H - HB_R) m,
f_far_R = -P HB_R m (R = 8, 16), the viscous turning d (vorticity only), and f_far_8 of another tracer of the same bin (null).
Outputs the normal-equation sums (Gram matrix, cross products with y, y.y) per group, horizon and direction type, so that any
nested regression can be solved and scored out of sample when windows are pooled.
Direction types: 'vort' (e), 'line_hist' (line element started at random at the first sample of the window, 5 tau_eta before t0),
'line_e' (line started along e at t0: equals the vorticity but for viscosity), 'line_rand' (random at t0; no history).
Also: single-time statistics at t0 for each type (mean forcing 2 u.f and its near/far parts, sign fractions, push-turning cosine),
persistence of the near and far pushes, and, if the ball-averaged velocity gradient GB_R is stored, the 2 x 2 split of the forcing
by the source distance of the strain and of the pressure.
Usage: a2_forecast.py <windows dir> <w index> <out.npz> [--N 768]"""
import sys, os, argparse, numpy as np
EPS = 0.103; GROUPS = (18, 19, 20, 21, -1); EYE = np.eye(3); PAIR = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
HOR = (-4.0, -3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0, 4.0); RS = ("8", "16"); TYPES = ("vort", "line_hist", "line_e", "line_rand")
PRED = ["u", "au", "fnear8", "ffar8", "fnear16", "ffar16", "d", "ffar8_perm"]
ST = ["n", "T", "Tnear8", "Tfar8", "Tnear16", "Tfar16", "T>0", "Tnear8>0", "Tfar8>0", "Tfar16>0", "cos_fu", "cos_fnear8_u", "cos_ffar8_u", "cos_ffar16_u", "u2", "f2", "fnear8_2", "ffar8_2", "ffar16_2", "a", "a>0",
      "cos2_mb", "toward_b", "cos_near_far8", "mdot_e2"]
def dot(a, b): return np.einsum('...i,...i->...', a, b)
def mv(A, b): return np.einsum('...ij,...j->...i', A, b)
def unit(x): return x / np.sqrt(np.maximum(dot(x, x), 1e-300))[..., None]
def perp(x, m): return x - dot(x, m)[..., None] * m
def sym6(h):
    H = np.empty(h.shape[:-1] + (3, 3))
    for k, (i, j) in enumerate(PAIR): H[..., i, j] = H[..., j, i] = h[..., k]
    return H
def curl(G): return np.stack([G[..., 2, 1] - G[..., 1, 2], G[..., 0, 2] - G[..., 2, 0], G[..., 1, 0] - G[..., 0, 1]], -1)
def expm4(A): A2 = A @ A; return EYE + A + A2 / 2 + A2 @ A / 6 + A2 @ A2 / 24

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("wdir"); ap.add_argument("w", type=int); ap.add_argument("out"); ap.add_argument("--N", type=int, default=768)
    a = ap.parse_args(); kmax = a.N / 3.0; eta = 2.0 / kmax; nu = (eta ** 4 * EPS) ** (1.0 / 3.0); tau = np.sqrt(nu / EPS)
    rec = np.load(os.path.join(a.wdir, "w%03d_rec.npy" % a.w), mmap_mode="r"); meta = np.load(os.path.join(a.wdir, "w%03d_meta.npz" % a.w))
    cols = [str(c) for c in meta["cols"]]; ci = {c: i for i, c in enumerate(cols)}
    def six(row, pre): return sym6(row[:, [ci[pre + "%d%d" % p] for p in PAIR]])
    def nine(row, pre): return row[:, [ci[pre + "%d%d" % (i, j)] for i in range(3) for j in range(3)]].reshape(-1, 3, 3)
    hasGB = ("GB8_00" in ci)
    lab = meta["label"].astype(int); L, M = rec.shape[:2]; t0 = L // 2; dts = float(meta["dt"]) * int(meta["nsub"]); assert abs(dts / (0.1 * tau) - 1) < 1e-6
    gm = [np.nonzero(lab == g)[0] for g in GROUPS]; rng = np.random.default_rng(7000 + a.w); perm = np.arange(M)
    for m in gm: perm[m] = m[rng.permutation(len(m))]
    # ---- pass 1: velocity gradient and vorticity direction at every sample
    Gt = np.empty((L, M, 3, 3), np.float32); Et = np.empty((L, M, 3), np.float32)
    for s in range(L):
        G = nine(np.asarray(rec[s]).astype(np.float64), "G"); Gt[s] = G; Et[s] = unit(curl(G))
    # ---- line elements: exponential midpoint rule between samples, renormalised
    def integrate(l0, s0):
        out = np.empty((L, M, 3), np.float32); out[s0] = l0; l = l0.copy()
        for s in range(s0, L - 1):
            l = unit(mv(expm4(0.5 * dts * (Gt[s].astype(np.float64) + Gt[s + 1])), l)); out[s + 1] = l
        l = l0.copy()
        for s in range(s0, 0, -1):
            l = unit(mv(expm4(-0.5 * dts * (Gt[s].astype(np.float64) + Gt[s - 1])), l)); out[s - 1] = l
        return out
    D = {"vort": Et, "line_hist": integrate(unit(rng.normal(size=(M, 3))), 0), "line_e": integrate(Et[t0].astype(np.float64), t0), "line_rand": integrate(unit(rng.normal(size=(M, 3))), t0)}
    # ---- quantities at t0
    row = np.asarray(rec[t0]).astype(np.float64); G = nine(row, "G"); H = six(row, "H"); HB = {R: six(row, "HB%s_" % R) for R in RS}; VG = nine(row, "VG")
    S = (G + G.swapaxes(1, 2)) / 2; S = S - np.trace(S, axis1=1, axis2=2)[:, None, None] * EYE / 3; w = curl(G); wn = np.sqrt(np.maximum(dot(w, w), 1e-300)); e0 = w / wn[:, None]
    lw = curl(VG); dvis = perp(lw, e0) / wn[:, None]; bax = np.linalg.eigh(H)[1][..., 0]
    hs = [int(round(h * tau / dts)) for h in HOR]; hs = [int(round(h / 0.1)) for h in HOR]
    out = dict(groups=np.array(GROUPS), hor=np.array(HOR), pred=np.array(PRED), types=np.array(TYPES), st=np.array(ST), tau=tau, dts=dts, hasGB=hasGB)
    NP = len(PRED); GR = np.zeros((len(TYPES), len(GROUPS), NP, NP)); XY = np.zeros((len(TYPES), len(GROUPS), len(HOR), NP)); YY = np.zeros((len(TYPES), len(GROUPS), len(HOR))); STS = np.zeros((len(TYPES), len(GROUPS), len(ST)))
    PERS = np.zeros((len(TYPES), len(GROUPS), 4, L)); push = {}
    for it, ty in enumerate(TYPES):
        m0 = D[ty][t0].astype(np.float64); Gm = mv(G, m0); u = perp(Gm, m0); aa = dot(m0, mv(S, m0)); Hm = mv(H, m0); f = -perp(Hm, m0)
        P = {"u": u * tau, "au": aa[:, None] * u * tau ** 2, "d": (dvis * tau if ty == "vort" else np.zeros_like(u))}
        for R in RS:
            ffar = -perp(mv(HB[R], m0), m0); P["ffar" + R] = ffar * tau ** 2; P["fnear" + R] = (f - ffar) * tau ** 2
        P["ffar8_perm"] = perp(P["ffar8"][perm], m0)
        X = np.stack([P[k] for k in PRED], 1)                                              # (M, NP, 3), Kolmogorov units
        for ig, m in enumerate(gm):
            GR[it, ig] = np.einsum('npi,nqi->pq', X[m], X[m])
            for ih, h in enumerate(hs):
                y = perp(D[ty][t0 + h].astype(np.float64), m0); XY[it, ig, ih] = np.einsum('npi,ni->p', X[m], y[m]); YY[it, ig, ih] = dot(y[m], y[m]).sum()
        def cosv(x, y): return dot(x, y) / np.sqrt(np.maximum(dot(x, x) * dot(y, y), 1e-300))
        us = u * tau; fk = f * tau ** 2; T = 2 * dot(us, fk); Tn = {R: 2 * dot(us, P["fnear" + R]) for R in RS}; Tf = {R: 2 * dot(us, P["ffar" + R]) for R in RS}; cb = dot(m0, bax)
        q = {"n": np.ones(M), "T": T, "Tnear8": Tn["8"], "Tfar8": Tf["8"], "Tnear16": Tn["16"], "Tfar16": Tf["16"], "T>0": T > 0, "Tnear8>0": Tn["8"] > 0, "Tfar8>0": Tf["8"] > 0, "Tfar16>0": Tf["16"] > 0,
             "cos_fu": cosv(fk, us), "cos_fnear8_u": cosv(P["fnear8"], us), "cos_ffar8_u": cosv(P["ffar8"], us), "cos_ffar16_u": cosv(P["ffar16"], us), "u2": dot(us, us), "f2": dot(fk, fk),
             "fnear8_2": dot(P["fnear8"], P["fnear8"]), "ffar8_2": dot(P["ffar8"], P["ffar8"]), "ffar16_2": dot(P["ffar16"], P["ffar16"]), "a": aa * tau, "a>0": aa > 0, "cos2_mb": cb * cb,
             "toward_b": cb * dot(perp(mv(S, m0), m0), bax) > 0, "cos_near_far8": cosv(P["fnear8"], P["ffar8"]), "mdot_e2": dot(m0, e0) ** 2}
        for ig, m in enumerate(gm): STS[it, ig] = [np.asarray(q[k], float)[m].sum() for k in ST]
        push[ty] = (m0, P)
    out.update(GR=GR, XY=XY, YY=YY, STS=STS)
    # ---- delayed alignment of each direction type with axes fixed at t0:  CURV[type, axis, group, s] = sum (m(t0+s).Y(t0))^2 ; 1/3 if unrelated
    sv = np.linalg.eigh(S)[1]; hv = np.linalg.eigh(H)[1]
    AX = {"b": hv[..., 0], "a1": hv[..., 2], "bout8": np.linalg.eigh(HB["8"])[1][..., 0], "bout16": np.linalg.eigh(HB["16"])[1][..., 0], "bin8": np.linalg.eigh(H - HB["8"])[1][..., 0],
          "s1": sv[..., 2], "s2": sv[..., 1], "s3": sv[..., 0], "e0": e0}
    AX["bout8_perm"] = AX["bout8"][perm]
    CURV = np.zeros((len(TYPES), len(AX), len(GROUPS), L))
    for it, ty in enumerate(TYPES):
        for ia, (an, Y) in enumerate(AX.items()):
            for s in range(L):
                q = dot(D[ty][s].astype(np.float64), Y) ** 2
                for ig, m in enumerate(gm): CURV[it, ia, ig, s] = q[m].sum()
    out["CURV"] = CURV; out["axes"] = np.array(list(AX))
    # ---- persistence of the pushes along the path (vorticity only): <f_x(t0+s).f_x(t0)> in the fixed frame, x = full, near8, far8, far16; and <chi(t0+s).f_x(t0)>
    PER = np.zeros((2, 4, len(GROUPS), L)); f0 = None
    def pushes(s):
        r = np.asarray(rec[s]).astype(np.float64); e = Et[s].astype(np.float64); Hs = six(r, "H"); Gs_ = Gt[s].astype(np.float64); Ss = (Gs_ + Gs_.swapaxes(1, 2)) / 2
        f = -perp(mv(Hs, e), e); ff8 = -perp(mv(six(r, "HB8_"), e), e); ff16 = -perp(mv(six(r, "HB16_"), e), e); chi = perp(mv(Ss, e), e)
        return [f, f - ff8, ff8, ff16], chi
    F0, chi0 = pushes(t0)
    for s in range(L):
        Fs, chis = pushes(s)
        for k in range(4):
            q0 = dot(Fs[k], F0[k]); q1 = dot(chis, F0[k])
            for ig, m in enumerate(gm): PER[0, k, ig, s] = q0[m].sum(); PER[1, k, ig, s] = q1[m].sum()
    out["PER"] = PER; out["per_names"] = np.array(["full", "near8", "far8", "far16"]); out["chi0_2"] = np.array([dot(chi0, chi0)[m].sum() for m in gm]); out["n"] = np.array([len(m) for m in gm], float)
    # ---- 2 x 2 split of the forcing by source distance of strain and pressure (needs the ball-averaged velocity gradient)
    if hasGB:
        X22 = np.zeros((len(RS), len(GROUPS), 6))
        for iR, R in enumerate(RS):
            GBr = nine(row, "GB%s_" % R); Sf = (GBr + GBr.swapaxes(1, 2)) / 2; Sf = Sf - np.trace(Sf, axis1=1, axis2=2)[:, None, None] * EYE / 3; Sn = S - Sf
            un, uf = perp(mv(Sn, e0), e0), perp(mv(Sf, e0), e0); fn = -perp(mv(H - HB[R], e0), e0); ff = -perp(mv(HB[R], e0), e0)
            parts = [2 * dot(un, fn), 2 * dot(un, ff), 2 * dot(uf, fn), 2 * dot(uf, ff), dot(un, un), dot(uf, uf)]
            for ig, m in enumerate(gm): X22[iR, ig] = [p[m].sum() * (tau ** 3 if k < 4 else tau ** 2) for k, p in enumerate(parts)]
        out["X22"] = X22; out["x22_names"] = np.array(["T_nn", "T_nf(strain near, pressure far)", "T_fn", "T_ff", "chi_near2", "chi_far2"])
    np.savez(a.out, **out)

if __name__ == "__main__": main()
