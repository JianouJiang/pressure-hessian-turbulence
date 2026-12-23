#!/usr/bin/env python3
"""Known-answer tests for c5_cubes.py (no simulation data)."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
import c5_cubes as m; c = m.c; rng = np.random.default_rng(3); ok = {}
# 1. rate of change of c_2^2: the split against a direct step of the inviscid equations D G/Dt = -G^2 - H
n = 4000; G = rng.normal(size=(n, 3, 3)); G -= np.trace(G, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3; H = rng.normal(size=(n, 3, 3)); H = (H + H.swapaxes(1, 2)) / 2
tr = -np.einsum("nij,nji->n", G, G); H += ((tr - np.trace(H, axis1=1, axis2=2)) / 3)[:, None, None] * np.eye(3)          # tr H = -tr G^2 keeps tr G = 0
nu, eps = 1.0, 1.0; q = m.site_quantities(G, H, nu, eps)
def c22(G):
    S = (G + G.swapaxes(1, 2)) / 2; w = np.stack([G[:, 2, 1] - G[:, 1, 2], G[:, 0, 2] - G[:, 2, 0], G[:, 1, 0] - G[:, 0, 1]], -1); V = np.linalg.eigh(S)[1][:, :, 1]; return np.einsum("ni,ni->n", V, w) ** 2 / (w * w).sum(1)
F = lambda G: -np.einsum("nij,njk->nik", G, G) - H; d = 1e-5; num = (c22(G + d * F(G)) - c22(G - d * F(G))) / (2 * d); s = q["R_tilt"] + q["R_vort"] + q["R_pres"]; g = q["gap"] > 0.05
ok["rate of c2^2, max abs error (gap > 0.05)"] = (np.abs(num - s)[g].max(), 1e-3)
# 2. T = 2 v.f, cosine, projections
ok["T = 2 v.f"] = (np.abs(q["T"] - 2 * (q["v"] * q["f"]).sum(1)).max(), 1e-10); w2 = q["w2"]; W = np.einsum("nij,nj->ni", q["S"], q["w"])
ok["|W|^2 identity"] = (np.abs((W * W).sum(1) - w2 * (q["al"] ** 2 + q["v2"])).max() / w2.max(), 1e-10); HW = np.einsum("nij,nj->ni", H, q["w"])
ok["-W.H omega identity"] = (np.abs(-(W * HW).sum(1) - (-w2 * q["al"] * q["eHe"] + w2 * q["T"] / 2)).max() / w2.max(), 1e-10)
# 3. vortex lines: ABC flow has curl omega = omega, so the twist is 1 everywhere; curvature against a direct difference of the analytic direction
N = 64; h = 2 * np.pi / N; x = np.arange(N) * h; X, Y, Z = np.meshgrid(x, x, x, indexing="ij"); A, B, C = 1.0, 0.7, 0.4
U = lambda X, Y, Z: np.stack([A * np.sin(Z) + C * np.cos(Y), B * np.sin(X) + A * np.cos(Z), C * np.sin(Y) + B * np.cos(X)], -1)
sl = (slice(20, 28), slice(8, 56), slice(8, 56)); kap, tw = m.lines(U(X, Y, Z), h, sl); E = lambda p: (lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True))(U(p[..., 0], p[..., 1], p[..., 2]))
p = np.stack([X, Y, Z], -1)[sl].reshape(-1, 3); e = E(p); d = 1e-4; k2 = np.linalg.norm((E(p + d * e) - E(p - d * e)) / (2 * d), axis=-1); sp = np.linalg.norm(U(p[:, 0], p[:, 1], p[:, 2]), axis=-1) > 0.2
ok["twist of a Beltrami flow"] = (np.abs(tw - 1)[sp].max(), 1e-6); ok["curvature of vortex lines"] = (np.abs(kap - k2)[sp].max(), 1e-4)
# 4. low-pass and resample: passes k well below the new Nyquist, removes k above it
N = 192; x = np.arange(N); f = 3; keep = np.cos(2 * np.pi * x / 14.0)[:, None, None] * np.ones((N, 9 * f + 2 * 12 * f, 9 * f + 2 * 12 * f)); kill = np.cos(2 * np.pi * x / 5.0)[:, None, None] * np.ones_like(keep)
r = lambda a: np.stack([a[12 * f:N - 12 * f:f, 0, 0]], 0); cut = lambda a: m.lowpass_resample(np.pad(a, 0), f)
def oned(a):
    from scipy.ndimage import correlate1d; from scipy.signal import firwin; n = 12 * f; hh = firwin(2 * n + 1, 0.94 / f, window=("kaiser", 6.0)); return correlate1d(a[:, 0, 0], hh, mode="nearest")[n:N - n:f]
ok["pass band error"] = (np.abs(oned(keep) - keep[12 * f:N - 12 * f:f, 0, 0]).max(), 5e-3); ok["stop band residue"] = (np.abs(oned(kill)).max(), 5e-3)
a = rng.normal(size=(96, 96, 96)); L = m.lowpass_resample(a, 2); ok["resampled shape"] = (abs(L.shape[0] - len(range(24, 72, 2))), 0.5)
# 5. frame() signs on the stretched column: local-vorticity-like Hessian H = Q (1 - ee^T) gives T = 0
S = np.diag([-.5, -.5, 1.0]); W = np.array([[0, -3, 0], [3, 0, 0], [0, 0, 0.]]); G1 = (S + W)[None]; H1 = np.diag([4., 4., 0.])[None]; q1 = m.site_quantities(G1, H1, 1., 1.); ok["column: T = 0"] = (abs(q1["T"][0]), 1e-12); ok["column: omega_z = 6"] = (abs(q1["w"][0, 2] - 6), 1e-12)
bad = 0
for k, (v, t) in ok.items(): bad += not v < t; print("%-46s %.2e  (limit %.0e)  %s" % (k, v, t, "ok" if v < t else "FAIL"))
sys.exit(bad)
