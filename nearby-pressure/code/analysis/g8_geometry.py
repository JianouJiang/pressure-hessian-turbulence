#!/usr/bin/env python3
"""Where the selected points of the paper lie in the flow, measured on the stored subvolumes at
R_lambda = 613 (data/ensemble_cubes/cube_NN, 192^3 points, the "main" sample of sections 4 and 7).  Z and r as in the analysis
(r3_common.py: eighth-order differences; Z = omega^2 nu/eps, r = (2 nu S:S/eps)/Z), on the 176^3 interior.

Per subvolume, for the selected points (2 <= Z < 4, r < 1; all three groups together and each group) lying at least 20 eta from a
face, and for comparison for the weakly rotating fluid (Z < 1) in the same interior:
  d4, d8   median distance to the nearest point with Z >= 4 and with Z >= 8 (eta)
  joined   fraction lying in a connected region of {Z >= 2, r < 1} that also holds vorticity with Z >= 4
  long40   fraction lying in such a region whose longest extent along an axis exceeds 40 eta (a lower limit: the subvolume cuts regions)
  width    4 x volume / surface of the region of each point (the diameter of a long tube, twice the thickness of a sheet), median (eta)
Means over subvolumes with 95 % intervals (Student, the subvolume as the unit).
Usage: g8_geometry.py <out.json> [first] [last]"""
import sys, json, numpy as np
from pathlib import Path
from scipy import ndimage as ndi
from scipy.stats import t as tdist
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import r3_common as rc
K = rc.DATASETS['c613']; nu, eps, eta = K['NU'], K['EPS'], K['ETA']; h = 2 * np.pi / K['NG']; he = h / eta; MARG = int(np.ceil(20 / he))
def faces(m): return sum((np.diff(m.astype(np.int8), axis=a) != 0).sum() for a in range(3))
def one(k):
    z = np.load(ROOT / ('data/ensemble_cubes/cube_%02d/data/subcube_s5_192.npz' % k)); G, _ = rc.grad_hess(z['u'], z['p'], h); G = G[8:-8, 8:-8, 8:-8].astype(np.float64)
    om2 = (G[..., 2, 1] - G[..., 1, 2]) ** 2 + (G[..., 0, 2] - G[..., 2, 0]) ** 2 + (G[..., 1, 0] - G[..., 0, 1]) ** 2; S = 0.5 * (G + np.swapaxes(G, -1, -2)); del G
    Z = om2 * nu / eps; r = (S ** 2).sum((-1, -2)) * 2 * nu / eps / np.maximum(Z, 1e-30); del S
    inner = np.zeros(Z.shape, bool); inner[MARG:-MARG, MARG:-MARG, MARG:-MARG] = True
    d4 = ndi.distance_transform_edt(Z < 4) * he; d8 = ndi.distance_transform_edt(Z < 8) * he
    M = (Z >= 2) & (r < 1); lab, n = ndi.label(M); core = np.zeros(n + 1, bool); core[np.unique(lab[Z >= 4])] = True; core[0] = False
    obj = ndi.find_objects(lab); ext = np.zeros(n + 1); wid = np.zeros(n + 1); size = np.bincount(lab.ravel(), minlength=n + 1)
    for i, sl in enumerate(obj, 1):
        ext[i] = max(s.stop - s.start for s in sl) * he
        if size[i] >= 30:
            g = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl); m = lab[g] == i; wid[i] = 4 * m.sum() * he ** 3 / max(faces(np.pad(m, 1)) * he ** 2, 1e-30)
    out = dict(cube=k, vol_sel=float(((Z >= 2) & (Z < 4) & (r < 1)).mean()), vol_Z4=float((Z >= 4).mean()), vol_Z8=float((Z >= 8).mean()), vol_weak=float((Z < 1).mean()))
    sets = {"sel": (Z >= 2) & (Z < 4) & (r < 1), "low": (Z >= 2) & (Z < 4) & (r < .25), "mid": (Z >= 2) & (Z < 4) & (r >= .25) & (r < .5), "high": (Z >= 2) & (Z < 4) & (r >= .5) & (r < 1), "weak": Z < 1}
    for nm, s in sets.items():
        s = s & inner; q = dict(n=int(s.sum()), h4=np.histogram(np.minimum(d4[s], 99.9), DB)[0].tolist(), h8=np.histogram(np.minimum(d8[s], 99.9), DB)[0].tolist(), near5=int((d4[s] <= 5).sum()))
        if nm != "weak":
            L = lab[s]; q.update(joined=int(core[L].sum()), long40=int((ext[L] > 40).sum()), long20=int((ext[L] > 20).sum()), hw=np.histogram(np.minimum(wid[L], 39.9), WB)[0].tolist())
        out[nm] = q
    return out
DB = np.arange(0, 100.01, 0.25); WB = np.arange(0, 40.01, 0.25)
def med(hist, edges):
    c = np.cumsum(hist); k = int(np.searchsorted(c, 0.5 * c[-1])); lo = c[k - 1] if k else 0; return float(edges[k] + (0.5 * c[-1] - lo) / max(hist[k], 1) * (edges[k + 1] - edges[k]))
def main():
    outp = sys.argv[1]; a = int(sys.argv[2]) if len(sys.argv) > 2 else 0; b = int(sys.argv[3]) if len(sys.argv) > 3 else 39; R = []
    for k in range(a, b + 1):
        if not (ROOT / ('data/ensemble_cubes/cube_%02d/data/subcube_s5_192.npz' % k)).exists(): continue
        R.append(one(k)); print(k, 'selected interior points', R[-1]['sel']['n'], flush=True)
    n = len(R); S = dict(cubes=n, h_over_eta=he, margin_eta=MARG * he, cubes_with_selected_points=int(sum(q['sel']['n'] > 0 for q in R)))
    def jk(f):
        """Pooled statistic and its 95 % interval, deleting one subvolume at a time."""
        idx = np.arange(n); v = f(idx); reps = np.array([f(np.delete(idx, i)) for i in idx]); hw = tdist.ppf(.975, n - 1) * np.sqrt((n - 1) / n * ((reps - reps.mean()) ** 2).sum()); return [float(v), float(v - hw), float(v + hw)]
    for nm in ("sel", "low", "mid", "high", "weak"):
        tot = lambda key, idx: sum(R[i][nm][key] for i in idx); hs = lambda key, idx: np.sum([R[i][nm][key] for i in idx], 0)
        q = dict(points=int(tot('n', range(n))), d4=jk(lambda idx: med(hs('h4', idx), DB)), d8=jk(lambda idx: med(hs('h8', idx), DB)), within5_of_Z4=jk(lambda idx: tot('near5', idx) / tot('n', idx)))
        if nm != "weak": q.update(joined=jk(lambda idx: tot('joined', idx) / tot('n', idx)), long40=jk(lambda idx: tot('long40', idx) / tot('n', idx)), long20=jk(lambda idx: tot('long20', idx) / tot('n', idx)), width=jk(lambda idx: med(hs('hw', idx), WB)))
        S[nm] = q
    for key in ("vol_sel", "vol_Z4", "vol_Z8", "vol_weak"): S[key] = jk(lambda idx: float(np.mean([R[i][key] for i in idx])))
    json.dump(dict(summary=S, cubes=R), open(outp, 'w'), indent=1); print(json.dumps(S, indent=1))
if __name__ == '__main__': main()
