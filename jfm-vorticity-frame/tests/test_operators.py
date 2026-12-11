"""Numerical controls independent of the archived DNS benchmarks."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from reduce_cube import FIELDS, accumulate, reduce, tensors
from score_cube import prediction, weights
from local_basis import features


class Operators(unittest.TestCase):
    def test_manufactured_field(self):
        spacing = 0.1
        xyz = np.indices((22, 23, 24)).transpose(1, 2, 3, 0) * spacing
        g = np.array([[1.0, -2.0, 0.25], [3.0, -0.5, 1.5], [-1.0, 2.75, -0.5]])
        h = np.array([[2.0, -1.0, 0.5], [-1.0, 4.0, 1.5], [0.5, 1.5, -3.0]])
        u = xyz @ g.T
        p = 0.5 * np.einsum("...i,ij,...j->...", xyz, h, xyz)
        grad, hess = tensors(u, p, spacing)
        np.testing.assert_allclose(grad, np.broadcast_to(g, grad.shape), atol=1e-12)
        np.testing.assert_allclose(hess, np.broadcast_to(h, hess.shape), atol=4e-12)
        values = reduce(u, p, slab=2, spacing=spacing)
        count = 6 * 7 * 8
        self.assertEqual(values[0].sum(), count)
        bp, axial, plane, swing = values[1:5].sum(axis=1)
        self.assertAlmostEqual(bp, axial + plane + swing, places=8)
        e = np.array([g[2, 1] - g[1, 2], g[0, 2] - g[2, 0], g[1, 0] - g[0, 1]])
        e /= np.linalg.norm(e)
        se = (g + g.T) @ e / 2
        self.assertAlmostEqual(swing / count, -2 * (se - (se @ e) * e) @ h @ e, places=10)

    def test_rotating_frame_and_models(self):
        rng = np.random.default_rng(12)
        g = rng.normal(size=(20, 3, 3))
        g -= g.trace(axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
        h = rng.normal(size=g.shape)
        h = (h + h.swapaxes(1, 2)) / 2
        vals = accumulate(g, h)
        self.assertEqual(vals.shape, (len(FIELDS), 42))
        for sign in (-1, 1):
            rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            rotation[:, 0] *= sign * np.sign(np.linalg.det(rotation))
            rotated = rotation @ g @ rotation.T
            np.testing.assert_allclose(
                accumulate(rotated, rotation @ h @ rotation.T), vals, atol=1e-10
            )
            inv, basis = features(g)
            new_inv, new_basis = features(rotated)
            for ck in weights():
                np.testing.assert_allclose(
                    prediction(new_inv, new_basis, ck),
                    rotation @ prediction(inv, basis, ck) @ rotation.T,
                    rtol=1e-9,
                    atol=1e-9,
                )

    def test_public_cutout_indices(self):
        script = ROOT / "code/cutout_design.py"
        for unit, dataset, time, origin in [
            ("cube_00", "isotropic8192", 6, [3360, 5696, 5376]),
            ("acq_cube_00", "isotropic32768", 1, [13248, 29824, 28864]),
        ]:
            d = json.loads(subprocess.check_output([sys.executable, str(script), unit]))
            self.assertEqual(
                (d["dataset"], d["time_index"], d["origin_native_0based"]), (dataset, time, origin)
            )
            self.assertEqual(d["side_points"], 192)


if __name__ == "__main__":
    unittest.main()
