"""Recorded fields of the continuation runs. Records, at every stored sample, the columns of the earlier runs that the test of section 6
uses (same names and definitions: the first 57 columns of diag.COLS, produced by diag.field_list itself), and, once per window at
the selection time, auxiliary columns: the pressure Hessian averaged over balls of a ladder of radii, and ball averages of the
squared vorticity, the squared strain and the squared vorticity gradient, from which local lengths are formed afterwards."""
import math, torch
from hit import PAIR
import diag
NCOL = 9 + 6 + 6 * len(diag.BALL_R) + 9 + 9
COLS8 = list(diag.COLS[:NCOL]); assert COLS8[-1] == "FG22" and COLS8[9 + 6 + 6 * len(diag.BALL_R)] == "VG00"
LADDER = tuple(2.0 ** (k / 8.0) for k in range(8, 53))
LEN_R = (8.0, 16.0)                                          # balls over which the fields for the local lengths are averaged
AUX = (["HL%d_%d%d" % ((k,) + p) for k in range(len(LADDER)) for p in PAIR]
       + ["W2B%g" % R for R in LEN_R] + ["S2B%g" % R for R in LEN_R] + ["GW2B%g" % R for R in LEN_R] + ["W2", "S2", "GW2"])

def record8(sol, uh, tr, eta):
    """The columns COLS8 at the tracer positions, float32 (M, len(COLS8)); identical to the same columns of diag.record."""
    cols = {}; sol.A = sol.force_coeff(uh)
    for name, F in diag.field_list(sol, uh, eta):
        if name.startswith("wbar"): break                    # the later fields of diag.field_list are not used here
        cols[name] = tr.interp([F])[:, 0].float(); del F
    fg = diag.force_gradient(sol, uh, tr.x).float(); k = 0
    for i in range(3):
        for j in range(3): cols["FG%d%d" % (i, j)] = fg[:, k]; k += 1
    return torch.stack([cols[c] for c in COLS8], 1)

def squares(sol, uh):
    """Fields omega^2, S:S and |grad omega|^2 on the grid."""
    w2 = None; g2 = None; gw2 = None
    for c in range(3):
        wh = sol.curl_c(uh, c); w = sol.to_phys(wh); w2 = w * w if w2 is None else w2.add_(w * w); del w
        for j in range(3):
            a = sol.to_phys(1j * sol.k[j] * wh); gw2 = a * a if gw2 is None else gw2.add_(a * a); del a
        del wh
    for i in range(3):
        for j in range(3):
            a = sol.to_phys(1j * sol.k[j] * uh[i]); g2 = a * a if g2 is None else g2.add_(a * a); del a
    g2.sub_(w2, alpha=0.5)                                   # S:S = G_ij G_ij - omega^2 / 2
    return w2, g2, gw2

def ball_average(sol, F, R_len):
    """Average of the real field F over balls of radius R_len (length units); the product field is truncated like the velocity,
    which removes its aliased part, and its mean is kept."""
    Fh = sol.to_spec(F); Fh *= (sol.k2 <= (sol.N / 3.0) ** 2)
    Fh *= diag.ball_transfer(torch.sqrt(sol.k2) * R_len)
    return sol.to_phys(Fh)

def aux0(sol, uh, tr, eta):
    """The auxiliary columns AUX at the tracer positions, float32 (M, len(AUX))."""
    out = {}; ph = diag.pressure_hat(sol, uh); kk = torch.sqrt(sol.k2)
    for k, R in enumerate(LADDER):
        pf = ph * diag.ball_transfer(kk * (R * eta))
        for (i, j) in PAIR: out["HL%d_%d%d" % (k, i, j)] = tr.interp([sol.to_phys(-sol.k[i] * sol.k[j] * pf)])[:, 0].float()
        del pf
    del ph
    w2, s2, gw2 = squares(sol, uh)
    for name, F in (("W2", w2), ("S2", s2), ("GW2", gw2)):
        out[name] = tr.interp([F])[:, 0].float()
        for R in LEN_R: out["%sB%g" % (name, R)] = tr.interp([ball_average(sol, F, R * eta)])[:, 0].float()
    del w2, s2, gw2
    return torch.stack([out[c] for c in AUX], 1)
