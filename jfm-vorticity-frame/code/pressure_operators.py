"""Grid operators for the native Reλ = 613 pressure reconstruction."""

import os
import numpy as np
from scipy import fft as sfft
from scipy.special import spherical_jn

H = 2 * np.pi / 8192
W = int(os.environ.get("SUBCUBE_WORKERS", "1"))
C1 = np.array([4 / 5, -1 / 5, 4 / 105, -1 / 280])
C2 = np.array([8 / 5, -1 / 5, 8 / 315, -1 / 560])
C20 = -205 / 72
C1_6 = np.array([3 / 4, -3 / 20, 1 / 60])
C2_6 = np.array([3 / 2, -3 / 20, 1 / 90])
C20_6 = -49 / 18


def d1(f, ax, order=8):
    c = C1 if order == 8 else C1_6
    return (
        sum(
            c[k - 1] * (np.roll(f, -k, ax) - np.roll(f, k, ax))
            for k in range(1, len(c) + 1)
        )
        / H
    )


def d2(f, ax, order=8):
    c, c0 = (C2, C20) if order == 8 else (C2_6, C20_6)
    return (
        c0 * f
        + sum(
            c[k - 1] * (np.roll(f, -k, ax) + np.roll(f, k, ax))
            for k in range(1, len(c) + 1)
        )
    ) / H**2


def ball_kernel_hat(N, R_pts, analytic=False):
    """FFT (rfftn) of the normalised ball indicator of radius R_pts grid steps on the periodic N^3 grid."""
    n = np.fft.fftfreq(N, 1 / N)
    if analytic:
        k = (
            np.sqrt(
                n[:, None, None] ** 2
                + n[None, :, None] ** 2
                + np.fft.rfftfreq(N, 1 / N)[None, None, :] ** 2
            )
            * 2
            * np.pi
            / N
        )
        z = k * R_pts
        m = np.ones_like(z)
        nz = z > 0
        m[nz] = 3 * spherical_jn(1, z[nz]) / z[nz]
        return m
    r2 = n[:, None, None] ** 2 + n[None, :, None] ** 2 + n[None, None, :] ** 2
    ker = (r2 <= R_pts**2 + 1e-9).astype(np.float64)
    ker /= ker.sum()
    return sfft.rfftn(ker, workers=W)
