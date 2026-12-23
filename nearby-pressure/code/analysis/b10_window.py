#!/usr/bin/env python3
"""Closure of the equation of v, one window: sums over the bin tracers (labels 18, 19, 20) and the samples 0 to 2 tau after selection of |residual|^2 and |Dv/Dt|^2 for the
turning-velocity equation (second-order differences of samples 0.1 tau apart).  Usage: b10_window.py <windows dir> <w> <out.npz> --N <grid>"""
import sys, os, argparse, numpy as np
EPS = 0.103; PAIR = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)); EYE = np.eye(3)
def dot(a, b): return np.einsum('...i,...i->...', a, b)
def mv(A, b): return np.einsum('...ij,...j->...i', A, b)
def perp(x, m): return x - dot(x, m)[..., None] * m
def curl(G): return np.stack([G[..., 2, 1] - G[..., 1, 2], G[..., 0, 2] - G[..., 2, 0], G[..., 1, 0] - G[..., 0, 1]], -1)
def sym(A): return (A + A.swapaxes(-1, -2)) / 2
def sym6(h):
    H = np.empty(h.shape[:-1] + (3, 3))
    for k, (i, j) in enumerate(PAIR): H[..., i, j] = H[..., j, i] = h[..., k]
    return H
ap = argparse.ArgumentParser(); ap.add_argument("wdir"); ap.add_argument("w", type=int); ap.add_argument("out"); ap.add_argument("--N", type=int); a = ap.parse_args()
eta = 2.0 / (a.N / 3.0); nu = (eta ** 4 * EPS) ** (1 / 3.); tau = np.sqrt(nu / EPS)
rec = np.load(os.path.join(a.wdir, "w%03d_rec.npy" % a.w), mmap_mode="r"); meta = np.load(os.path.join(a.wdir, "w%03d_meta.npz" % a.w)); cols = [str(c) for c in meta["cols"]]; ci = {c: i for i, c in enumerate(cols)}
lab = meta["label"].astype(int); L, M = rec.shape[:2]; t0 = L // 2; dt = float(meta["dt"]) * int(meta["nsub"]) / tau; bins = (lab >= 18) & (lab <= 20)
nine = lambda r, p: (r[:, [ci[p + "%d%d" % (i, j)] for i in range(3) for j in range(3)]].astype(np.float64)).reshape(-1, 3, 3)
def tq(s):
    r = np.asarray(rec[s]); G = nine(r, "G") * tau; H = sym6(r[:, [ci["H%d%d" % q] for q in PAIR]].astype(np.float64)) * tau ** 2; VF = (nine(r, "VG") + nine(r, "FG")) * tau ** 2
    S = sym(G); S = S - np.trace(S, axis1=1, axis2=2)[:, None, None] * EYE / 3; w = curl(G); wn = np.sqrt(dot(w, w)); e = w / wn[:, None]; al = dot(e, mv(S, e)); v = perp(mv(S, e), e)
    de = perp(curl(VF), e) / wn[:, None]; V = perp(mv(sym(VF), e), e) + perp(mv(S, de), e) - al[:, None] * de; f = -perp(mv(H, e), e)
    return v, f - 2 * al[:, None] * v - dot(v, v + de)[:, None] * e + V
T = {s: tq(s) for s in range(t0 - 1, t0 + 22)}; res = nrm = 0.0
for s in range(t0, t0 + 21):
    Dv = (T[s + 1][0] - T[s - 1][0]) / (2 * dt); r = Dv - T[s][1]; res += dot(r, r)[bins].sum(); nrm += dot(Dv, Dv)[bins].sum()
np.savez(a.out, res=res, nrm=nrm, w=a.w); print("window", a.w, "residual %.4f" % (res / nrm))
