"""Projections in the frame of the vorticity, NumPy only."""
import numpy as np
EYE = np.eye(3); ZE = np.array([0, .5, 1, 2, 4, 8, 16, np.inf]); RE = np.array([0, .25, .5, 1, 2, 4, np.inf])
def dot(a, b): return np.einsum('...i,...i->...', a, b)
def mv(A, b): return np.einsum('...ij,...j->...i', A, b)
def frame(G, H, nu, eps):
    S = (G + G.swapaxes(-1, -2)) / 2; S = S - np.trace(S, axis1=-2, axis2=-1)[..., None, None] * EYE / 3
    w = np.stack([G[..., 2, 1] - G[..., 1, 2], G[..., 0, 2] - G[..., 2, 0], G[..., 1, 0] - G[..., 0, 1]], -1)
    w2 = dot(w, w); e = w / np.sqrt(np.maximum(w2, 1e-300))[..., None]
    Se = mv(S, e); al = dot(Se, e); He = mv(H, e); eHe = dot(e, He); trH = np.trace(H, axis1=-2, axis2=-1)
    SH = np.einsum('...ij,...ij->...', S, H)
    T = -2 * (dot(Se, He) - al * eHe); I = -(SH - 2 * dot(Se, He) + al * eHe + al * (trH - eHe) / 2); A = -1.5 * al * (eHe - trH / 3)
    Ks = 0.5 * np.einsum('...ij,...ij->...', S, S); KSM = eps / (4 * nu); Z = (w2 / 2) / (2 * KSM); r = (Ks / KSM) / np.maximum(Z, 1e-300)
    return dict(al=al, T=T, I=I, A=A, Bp=-SH, y=al * w2 / 4, Z=Z, r=r)
def cell_index(Z, r):
    return np.clip(np.searchsorted(ZE, Z, side='right') - 1, 0, 6) * 6 + np.clip(np.searchsorted(RE, r, side='right') - 1, 0, 5)
def cell_sums(G, H, nu, eps):
    f = frame(G, H, nu, eps); ci = cell_index(f["Z"], f["r"]); out = {"n": np.bincount(ci, minlength=42).astype(float)}
    for k in ("T", "I", "A", "Bp", "y"): out[k] = np.bincount(ci, weights=f[k], minlength=42)
    out["Tpos"] = np.bincount(ci, weights=(f["T"] > 0) * 1.0, minlength=42)
    return out
