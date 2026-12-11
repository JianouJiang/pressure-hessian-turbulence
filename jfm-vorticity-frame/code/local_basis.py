"""Pope tensors adapted from C. Hyett, LATN 25a2f49b029c, src/utils.py.
See LATN-LICENSE.txt. Add the signed sixth invariant and preserve full Frobenius weight.
The backend is NumPy for scoring and PyTorch for the registered training.
"""

import numpy as np

PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
FROB = np.array([1, 2, 2, 1, 2, 1.0])


def features(G, tensors=True, xp=np):
    torch_backend = xp is not np
    tr = lambda a: a[..., 0, 0] + a[..., 1, 1] + a[..., 2, 2]
    S = (G + G.swapaxes(-1, -2)) * 0.5
    W = (G - G.swapaxes(-1, -2)) * 0.5
    S2 = S @ S
    W2 = W @ W
    x = xp.stack((tr(S2), tr(W2), tr(S2 @ S), tr(W2 @ S), tr(W2 @ S2), tr(S2 @ W2 @ S @ W)), -1)
    if not tensors:
        return x
    eye = xp.eye(3, dtype=G.dtype, device=G.device) if torch_backend else np.eye(3, dtype=G.dtype)

    def dev(M):
        return M - tr(M)[..., None, None] * eye / 3

    b = (
        S,
        S @ W - W @ S,
        dev(S2),
        dev(W2),
        W @ S2 - S2 @ W,
        dev(W2 @ S + S @ W2),
        W @ S @ W2 - W2 @ S @ W,
        S @ W @ S2 - S2 @ W @ S,
        dev(W2 @ S2 + S2 @ W2),
        W @ S2 @ W2 - W2 @ S2 @ W,
    )
    upper = xp.stack([m[..., [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]] for m in b], -1)
    return x, upper


def verify_backend(xp, device=None):
    rng = np.random.default_rng(104120)
    G = rng.normal(size=(24, 3, 3))
    G -= np.trace(G, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    Q[:, 0] *= -1
    x, b = features(G)
    xr, br = features(Q @ G @ Q.T)

    def transform(upper):
        full = np.zeros((len(G), 3, 3, 10))
        for a, (i, j) in enumerate(PAIRS):
            full[:, i, j] = full[:, j, i] = upper[:, a]
        r = np.einsum("ik,nklb,jl->nijb", Q, full, Q)
        return np.stack([r[:, i, j] for i, j in PAIRS], axis=1)

    assert np.allclose(x, xr, atol=1e-12) and np.allclose(transform(b), br, atol=1e-12)
    if xp is not np:
        y, c = features(xp.as_tensor(G, device=device), xp=xp)
        assert np.allclose(x, y.cpu().numpy(), atol=1e-12) and np.allclose(
            b, c.cpu().numpy(), atol=1e-12
        )
    return float(np.max(np.abs(transform(b) - br)))
