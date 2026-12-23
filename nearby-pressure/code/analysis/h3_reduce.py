#!/usr/bin/env python3
"""Reduction of one window of tracer records.  numpy only.
Input : <windows dir>/wNNN_rec.npy (samples, tracers, 75 columns), wNNN_meta.npz.   Output: one small npz.
Budget equations (the paper's eq. 2.x):
  D_t alpha   = |chi|^2 - alpha^2 - e.H e + V_alpha + F_alpha
  D_t |chi|^2 = -4 alpha |chi|^2 + T + V_chi + F_chi,     chi = P S e, T = -2 chi.H e
  V_alpha = e.(nu lap S) e + 2 d_nu.chi,   V_chi = 2 chi.(nu lap S) e + 2 (S chi - alpha chi).d_nu,   d_nu = P (nu lap omega)/|omega|
  (F the same with the force gradient).
Usage: h3_reduce.py <windows dir> <w index> <out.npz> [--N 768]"""
import sys, os, json, argparse, numpy as np
EPS = 0.103; PRIMARY = (18, 19, 20, 21); EYE = np.eye(3)
ZE = np.array([0, .5, 1, 2, 4, 8, 16, np.inf]); RE = np.array([0, .25, .5, 1, 2, 4, np.inf])
PAIR = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)); BALL = ("4", "8", "16", "40"); SIG = ("2", "4", "8")

def dot(a, b): return np.einsum('...i,...i->...', a, b)
def mv(A, b): return np.einsum('...ij,...j->...i', A, b)
def unit(x): return x / np.sqrt(np.maximum(dot(x, x), 1e-300))[..., None]
def sym6(h):
    H = np.empty(h.shape[:-1] + (3, 3))
    for k, (i, j) in enumerate(PAIR): H[..., i, j] = H[..., j, i] = h[..., k]
    return H
def curl(G): return np.stack([G[..., 2, 1] - G[..., 1, 2], G[..., 0, 2] - G[..., 2, 0], G[..., 1, 0] - G[..., 0, 1]], -1)
def rank(x): return np.argsort(np.argsort(x, axis=-1), axis=-1).astype(np.float64)
def corr_rows(x0, Y):
    """Pearson correlation of the vector x0 (M) with every row of Y (L, M)."""
    a = x0 - x0.mean(); B = Y - Y.mean(1, keepdims=True)
    return (B @ a) / np.sqrt(np.maximum((a @ a) * (B * B).sum(1), 1e-300))
def fd4(F, dts):
    """Fourth-order central time derivative along axis 0; rows 0,1 and the last two are NaN."""
    D = np.full(F.shape, np.nan, np.float64)
    D[2:-2] = (F[:-4].astype(np.float64) - 8.0 * F[1:-3] + 8.0 * F[3:-1] - F[4:]) / (12.0 * dts)
    return D

def sample(row, P):
    """All site-wise quantities of one time sample: row (M, 75) float32 -> dict of (M,) float64."""
    nu, tau = P["nu"], P["tau"]; x = row.astype(np.float64); M = len(x); o = {}
    G = x[:, 0:9].reshape(M, 3, 3); H = sym6(x[:, 9:15]); HB = [sym6(x[:, 15 + 6 * k:21 + 6 * k]) for k in range(4)]
    VG = x[:, 39:48].reshape(M, 3, 3); FG = x[:, 48:57].reshape(M, 3, 3)
    wb = [x[:, 57 + 3 * k:60 + 3 * k] for k in range(3)]; gO = [x[:, 66 + 3 * k:69 + 3 * k] for k in range(3)]
    S = (G + G.swapaxes(1, 2)) / 2; S = S - np.trace(S, axis1=1, axis2=2)[:, None, None] * EYE / 3
    w = curl(G); w2 = dot(w, w); wn = np.sqrt(np.maximum(w2, 1e-300)); e = w / wn[:, None]
    Se = mv(S, e); al = dot(Se, e); v = Se - al[:, None] * e; chi2 = dot(v, v); vn = np.sqrt(np.maximum(chi2, 1e-300)); vh = v / vn[:, None]; nh = np.cross(e, vh)
    He = mv(H, e); eHe = dot(e, He); trH = np.trace(H, axis1=1, axis2=2); SH = np.einsum('nij,nij->n', S, H)
    T = -2 * dot(v, He); I = -(SH - 2 * dot(Se, He) + al * eHe + al * (trH - eHe) / 2); A = -1.5 * al * (eHe - trH / 3)
    Ks = 0.5 * np.einsum('nij,nij->n', S, S); KSM = EPS / (4 * nu); Z = (w2 / 2) / (2 * KSM); r = (Ks / KSM) / np.maximum(Z, 1e-300)
    cell = (np.clip(np.searchsorted(ZE, Z, side='right') - 1, 0, 6) * 6 + np.clip(np.searchsorted(RE, r, side='right') - 1, 0, 5)).astype(np.int8)
    Q = w2 / 4 - Ks; y = al * w2 / 4
    o.update(al=al, chi2=chi2, T=T, I=I, A=A, y=y, Z=Z, r=r, Q=Q, cell=cell)
    for k, R in enumerate(BALL): o["Tin" + R] = T + 2 * dot(v, mv(HB[k], e))          # part of T from sources within R
    # viscous and force terms
    VS = (VG + VG.swapaxes(1, 2)) / 2; FS = (FG + FG.swapaxes(1, 2)) / 2; Sv = mv(S, v)
    for nm, XS, XG in (("V", VS, VG), ("F", FS, FG)):
        lw = curl(XG); d = (lw - dot(lw, e)[:, None] * e) / wn[:, None]; XSe = mv(XS, e)
        o[nm + "al"] = dot(e, XSe) + 2 * dot(d, v); o[nm + "chi"] = 2 * dot(v, XSe) + 2 * dot(Sv - al[:, None] * v, d)
        if nm == "V": o["dv"] = dot(d, vh); o["dn"] = dot(d, nh); o["wlapw"] = dot(lw, e) / wn          # viscous turning along v_hat and n_hat; nu e.lap(omega)/|omega|
    o["al_loc"] = chi2 - al * al; o["al_p"] = -eHe; o["chi_loc"] = -4 * al * chi2
    o["rhs_al"] = o["al_loc"] + o["al_p"] + o["Val"] + o["Fal"]; o["rhs_chi"] = o["chi_loc"] + T + o["Vchi"] + o["Fchi"]
    # low-pressure axis b and the core relations
    lam, vec = np.linalg.eigh(H); b = vec[..., 0]; b = b * np.where(dot(b, e) < 0, -1.0, 1.0)[:, None]; eb = dot(e, b)
    o["cos2eb"] = eb * eb; o["angeb"] = np.degrees(np.arccos(np.clip(eb, -1, 1))); o["bv"] = dot(b, vh); o["bn"] = dot(b, nh)
    bSb = np.einsum('ni,nij,nj->n', b, S, b); o["bSb"] = bSb; o["Tcore"] = 2 * Q * eb * dot(v, b); o["Tstr"] = 3 * bSb * Q * (1 - eb * eb) * eb * eb
    o["turn_b"] = 2 * eb * dot(v, b)                                                  # strain part of d cos^2(e,b)/dt
    for k in range(3): o["lam%d" % k] = lam[:, k]
    for k, sg in enumerate(SIG):
        a = unit(wb[k]); a = a * np.where(dot(a, e) < 0, -1.0, 1.0)[:, None]; ea = dot(e, a)
        o["cos2ea" + sg] = ea * ea; o["av" + sg] = dot(a, vh); o["an" + sg] = dot(a, nh)
        if sg == "4": o["angea4"] = np.degrees(np.arccos(np.clip(ea, -1, 1))); o["cos2ab4"] = dot(a, b) ** 2
        g = gO[k] - dot(gO[k], a)[:, None] * a; rho = -unit(g); phi = np.cross(a, rho)
        o["flank" + sg] = (dot(vh, phi) * dot(e, rho) < 0) * 1.0
    return o

SER = ["al", "chi2", "T", "I", "A", "y", "Z", "r", "Q", "Tin4", "Tin8", "Tin16", "Tin40", "Val", "Vchi", "Fal", "Fchi", "al_loc", "al_p", "chi_loc", "rhs_al", "rhs_chi",
       "dv", "dn", "wlapw", "cos2eb", "angeb", "bv", "bn", "bSb", "Tcore", "Tstr", "turn_b", "lam0", "lam1", "lam2",
       "cos2ea2", "cos2ea4", "cos2ea8", "av2", "av4", "av8", "an2", "an4", "an8", "angea4", "cos2ab4", "flank2", "flank4", "flank8"]
HIST = ["al", "chi2", "T", "I", "A", "y", "Z", "r", "Q", "Tin4", "Tin8", "Tin16", "Tin40", "Val", "Vchi", "Fal", "Fchi", "al_loc", "al_p", "chi_loc", "rhs_al", "rhs_chi",
        "dv", "dn", "cos2eb", "angeb", "bv", "bn", "bSb", "Tcore", "Tstr", "turn_b", "cos2ea4", "angea4", "av4", "an4", "cos2ab4"]
LAGY = ["rhs_chi", "chi2", "T", "al", "cos2eb", "cos2ea4", "Tin8", "bSb"]

def runs(pos, s_lo, s_hi, cap):
    """Durations (samples, capped) of runs of True that begin (False -> True) at a sample in [s_lo, s_hi]; pos (L, M) bool."""
    L, M = pos.shape; out = np.zeros(cap + 1)
    for s in range(s_lo, s_hi + 1):
        st = pos[s] & ~pos[s - 1]
        if not st.any(): continue
        seg = pos[s:s + cap, st]; alive = np.cumprod(seg, 0).sum(0)        # number of consecutive True samples from s (<= cap)
        out += np.bincount(alive, minlength=cap + 1)[:cap + 1]
    return out                                                              # out[cap] = censored (still running after cap samples)

def survival_from(pos, s0, cap, sel):
    """Fraction of the selected tracers continuously True from s0 forward (and backward) for k samples, k = 0..cap."""
    f = np.cumprod(pos[s0:s0 + cap + 1, sel], 0).mean(1); b = np.cumprod(pos[s0 - cap:s0 + 1, sel][::-1], 0).mean(1)
    return f, b

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("wdir"); ap.add_argument("w", type=int); ap.add_argument("out"); ap.add_argument("--N", type=int, default=768)
    a = ap.parse_args(); kmax = a.N / 3.0; eta = 2.0 / kmax; nu = (eta ** 4 * EPS) ** (1.0 / 3.0); P = dict(nu=nu, tau=np.sqrt(nu / EPS), eta=eta)
    rec = np.load(os.path.join(a.wdir, "w%03d_rec.npy" % a.w), mmap_mode="r"); meta = np.load(os.path.join(a.wdir, "w%03d_meta.npz" % a.w))
    L, M, C = rec.shape; assert C == 75, C; lab = meta["label"].astype(int); s0 = (L - 1) // 2; dts = float(meta["dt"]) * int(meta["nsub"]); tau = P["tau"]
    assert abs(dts / (0.1 * tau) - 1) < 1e-6, (dts, tau)
    X = {k: np.empty((L, M), np.float32) for k in SER}; cell = np.empty((L, M), np.int8)
    for s in range(L):
        o = sample(np.asarray(rec[s]), P)
        for k in SER: X[k][s] = o[k]
        cell[s] = o["cell"]
    res = dict(w=a.w, L=L, M=M, s0=s0, dts=dts, tau=tau, nu=nu, t0=float(meta["t0"]), ts=meta["ts"], cellcount=meta["cellcount"], ser=np.array(SER), hist_names=np.array(HIST), lag_names=np.array(LAGY))
    for k in meta.files:
        if k.startswith("eul_"): res[k] = meta[k]
    uni = lab == -1; res["n_uniform"] = int(uni.sum())
    res["ybar_uniform"] = float(X["y"][:, uni].astype(np.float64).mean()); res["ybar_uniform_s0"] = float(X["y"][s0, uni].astype(np.float64).mean())
    dal = fd4(X["al"], dts); dchi = fd4(X["chi2"], dts); dcb = fd4(X["cos2eb"], dts); dca = fd4(X["cos2ea4"], dts); dab = fd4(X["angeb"], dts); daa = fd4(X["angea4"], dts)
    DER = dict(d_al=dal, d_chi2=dchi, d_cos2eb=dcb, d_cos2ea4=dca, d_angeb=dab, d_angea4=daa); res["der_names"] = np.array(list(DER))
    # ---- groups at the conditioning time (analysis 1, 2, 6) ----
    lags = np.arange(-s0, L - s0); res["lags_tau"] = lags * dts / tau
    for gi, g in enumerate(PRIMARY):
        m = (lab == g) & (cell[s0] == g); n = int(m.sum()); res["g%d_n" % gi] = n; res["g%d_labelled" % gi] = int((lab == g).sum())
        if n < 50: continue
        pos0 = X["T"][s0, m] > 0
        for tag, sel in (("", np.ones(n, bool)), ("_Tpos", pos0), ("_Tneg", ~pos0)):
            H_ = np.stack([X[k][:, m][:, sel].astype(np.float64).mean(1) for k in HIST]); res["g%d_hist%s" % (gi, tag)] = H_
            res["g%d_der%s" % (gi, tag)] = np.stack([np.nanmean(D[:, m][:, sel], 1) for D in DER.values()]); res["g%d_n%s" % (gi, tag)] = int(sel.sum())
            res["g%d_Tposfrac%s" % (gi, tag)] = (X["T"][:, m][:, sel] > 0).mean(1); res["g%d_ingroup%s" % (gi, tag)] = (cell[:, m][:, sel] == g).mean(1)
            res["g%d_towardb%s" % (gi, tag)] = (X["bv"][:, m][:, sel] > 0).mean(1)
        # census at the conditioning time
        cz = {}
        for k in ("bv", "bn", "av2", "av4", "av8", "an2", "an4", "an8", "dv", "dn", "al", "bSb", "T"): cz["P_" + k + "_pos"] = float((X[k][s0, m] > 0).mean())
        for k in ("flank2", "flank4", "flank8", "cos2eb", "cos2ea2", "cos2ea4", "cos2ea8", "cos2ab4"): cz["mean_" + k] = float(X[k][s0, m].astype(np.float64).mean())
        Tm = X["T"][s0, m].astype(np.float64); Q = X["Q"][s0, m].astype(np.float64)
        cz["Tcore_over_T"] = float(X["Tcore"][s0, m].astype(np.float64).sum() / Tm.sum()); cz["Tstr_over_T"] = float(X["Tstr"][s0, m].astype(np.float64).sum() / Tm.sum())
        cz["Tcore_sign_agree"] = float((np.sign(X["Tcore"][s0, m]) == np.sign(Tm)).mean()); cz["Tstr_sign_agree"] = float((np.sign(X["Tstr"][s0, m]) == np.sign(Tm)).mean())
        cz["median_angeb"] = float(np.median(X["angeb"][s0, m])); qp = Q > 0
        for k in range(3): cz["median_lam%d_over_Q" % k] = float(np.median(X["lam%d" % k][s0, m][qp] / Q[qp])) if qp.any() else np.nan
        bs = X["bSb"][s0, m] > 0; cz["Tpos_given_bSb_pos"] = float((Tm[bs] > 0).mean()); cz["Tpos_given_bSb_neg"] = float((Tm[~bs] > 0).mean()) if (~bs).any() else np.nan
        tb = X["bv"][s0, m] > 0; cz["Tpos_given_toward_b"] = float((Tm[tb] > 0).mean()); cz["Tpos_given_away_b"] = float((Tm[~tb] > 0).mean())
        cz["strain_turn_cancelled"] = float((X["dv"][s0, m].astype(np.float64) * np.sqrt(X["chi2"][s0, m])).sum() / X["chi2"][s0, m].astype(np.float64).sum())   # <d_nu.chi>/<|chi|^2>
        res["g%d_census" % gi] = json.dumps(cz)
        # lagged correlations of T at the conditioning time with later / earlier quantities
        x0 = X["T"][s0, m].astype(np.float64); r0 = rank(x0)
        PC = []; SC = []
        for k in LAGY:
            Y = X[k][:, m].astype(np.float64); PC.append(corr_rows(x0, Y)); SC.append(corr_rows(r0, rank(Y)))
        for D in (dab, daa, dcb, dchi):
            Y = D[:, m]; ok = np.isfinite(Y).all(1); p = np.full(L, np.nan); q = np.full(L, np.nan)
            p[ok] = corr_rows(x0, Y[ok]); q[ok] = corr_rows(r0, rank(Y[ok])); PC.append(p); SC.append(q)
        res["g%d_lag_pearson" % gi] = np.stack(PC); res["g%d_lag_spearman" % gi] = np.stack(SC)
        # persistence from the conditioning time
        f, b = survival_from(cell[:, m] == g, s0, s0, np.ones(n, bool)); res["g%d_res_fwd" % gi] = f; res["g%d_res_bwd" % gi] = b
        if pos0.sum() > 20:
            f, b = survival_from(X["T"][:, m] > 0, s0, s0, pos0); res["g%d_Tpos_fwd" % gi] = f; res["g%d_Tpos_bwd" % gi] = b
        if (~pos0).sum() > 20:
            f, b = survival_from(X["T"][:, m] <= 0, s0, s0, ~pos0); res["g%d_Tneg_fwd" % gi] = f; res["g%d_Tneg_bwd" % gi] = b
    res["lag_rows"] = np.array(LAGY + ["d_angeb", "d_angea4", "d_cos2eb", "d_chi2"])
    # ---- uniform tracers: stationary cell statistics pooled over the window (analysis 5 and budgets by current cell) ----
    U = {k: X[k][:, uni].astype(np.float64) for k in SER}; cu = cell[:, uni].astype(np.int64)
    names = []; sums = []
    def add(nm, val, sl=slice(None)):
        names.append(nm); sums.append(np.bincount(cu[sl].ravel(), weights=np.asarray(val, np.float64).ravel(), minlength=42)[:42])
    add("n", np.ones(cu.shape))
    for k in ("T", "I", "A", "y", "al", "chi2", "Q", "Val", "Vchi", "Fal", "Fchi", "al_loc", "al_p", "chi_loc", "rhs_al", "rhs_chi", "Tin4", "Tin8", "Tin16", "Tin40", "Tcore", "Tstr", "turn_b", "cos2eb", "angeb",
              "cos2ea2", "cos2ea4", "cos2ea8", "flank2", "flank4", "flank8", "wlapw"): add(k, U[k])
    for k in ("T", "al", "bv", "bn", "av2", "av4", "av8", "an2", "an4", "an8", "dv", "dn", "bSb"): add("pos_" + k, U[k] > 0)
    add("TIneg", U["T"] * U["I"] < 0); add("dv_chi", U["dv"] * np.sqrt(U["chi2"])); add("Tcore_agree", np.sign(U["Tcore"]) == np.sign(U["T"])); add("Tstr_agree", np.sign(U["Tstr"]) == np.sign(U["T"]))
    add("Tpos_bSbpos", (U["T"] > 0) & (U["bSb"] > 0)); add("Tpos_bvpos", (U["T"] > 0) & (U["bv"] > 0))
    inner = slice(2, L - 2); add("n_inner", np.ones(cu[inner].shape), inner)
    for nm, D in (("d_al", dal), ("d_chi2", dchi), ("d_cos2eb", dcb), ("d_cos2ea4", dca)): add(nm, D[inner][:, uni], inner)
    for k in ("rhs_al", "rhs_chi", "turn_b"): add(k + "_inner", U[k][inner], inner)
    res["cell_names"] = np.array(names); res["cell_sums"] = np.stack(sums)
    # medians that sums cannot give (uniform tracers by current cell, conditioning sample only)
    med = {}
    for gi, g in enumerate(PRIMARY):
        mm = cu[s0] == g
        if mm.sum() > 20: med["g%d" % gi] = dict(n=int(mm.sum()), angeb=float(np.median(U["angeb"][s0][mm])), lam=[float(np.median(U["lam%d" % k][s0][mm] / U["Q"][s0][mm])) for k in range(3)])
    res["uniform_medians"] = json.dumps(med)
    # ---- events (analysis 3): local maxima of T above the 90th percentile on the uniform tracers ----
    Tu = U["T"]; p90 = float(np.percentile(Tu, 90)); hw = int(round(3.0 * tau / dts)); res["p90_T"] = p90; res["event_halfwidth"] = hw
    ev_names = ["T", "chi2", "al", "y", "Z", "r", "Q", "Tin4", "Tin8", "Tin16", "Tin40", "rhs_chi", "chi_loc", "Vchi", "cos2eb", "angeb", "cos2ea4", "angea4", "bSb", "bv", "Tcore"]
    acc = np.zeros((len(ev_names), 2 * hw + 1)); nev = 0; evcell = np.zeros(42)
    for s in range(hw, L - hw):
        mx = (Tu[s] > p90) & (Tu[s] > Tu[s - 1]) & (Tu[s] >= Tu[s + 1])
        if not mx.any(): continue
        nev += int(mx.sum()); evcell += np.bincount(cu[s][mx], minlength=42)[:42]
        for i, k in enumerate(ev_names): acc[i] += U[k][s - hw:s + hw + 1][:, mx].sum(1)
    res["event_names"] = np.array(ev_names); res["event_mean"] = acc / max(nev, 1); res["event_n"] = nev; res["event_cell"] = evcell
    res["uniform_mean"] = np.array([U[k].mean() for k in ev_names])
    # ---- persistence (analysis 4), uniform tracers; runs that begin in the first half, capped at half a window ----
    cap = s0; pos = Tu > 0
    res["run_Tpos"] = runs(pos, 1, s0, cap); res["run_Tneg"] = runs(~pos, 1, s0, cap); res["frac_Tpos_uniform"] = float(pos.mean())
    for gi, g in enumerate(PRIMARY): res["run_cell%d" % gi] = runs(cu == g, 1, s0, cap)
    res["run_Qpos"] = runs(U["Q"] > 0, 1, s0, cap)
    np.savez_compressed(a.out, **res); print("done", a.out, "groups", [res.get("g%d_n" % i) for i in range(4)], "events", nev, flush=True)

if __name__ == "__main__": main()
