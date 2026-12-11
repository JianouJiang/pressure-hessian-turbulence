"""Assemble downloaded blocks into cube.npz with x, y, z axes."""

import json, argparse
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--design", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
Dz = json.loads(Path(args.design).read_text())
OUT = Path(args.out)
side = Dz["side_points"]
B = Dz["block_points"]
nb = side // B
p = np.full((side, side, side), np.nan, np.float32)
u = np.full((side, side, side, 3), np.nan, np.float32)
n = 0
for i in range(nb):
    for j in range(nb):
        for k in range(nb):
            f = OUT / f"blocks/b_{i:02d}_{j:02d}_{k:02d}.npz"
            if not f.exists():
                continue
            with np.load(f) as z:
                pb, ub = z["p"], z["u"]  # served (z, y, x[, c])
            p[i * B : (i + 1) * B, j * B : (j + 1) * B, k * B : (k + 1) * B] = (
                np.transpose(pb, (2, 1, 0))
            )
            u[i * B : (i + 1) * B, j * B : (j + 1) * B, k * B : (k + 1) * B] = (
                np.transpose(ub, (2, 1, 0, 3))
            )
            n += 1
np.savez(
    OUT / "cube.npz", p=p, u=u, lo=np.array(Dz["origin_native_0based"]), order="xyz"
)
print(
    json.dumps(dict(blocks=n, of=nb**3, finite_fraction=float(np.isfinite(p).mean())))
)
