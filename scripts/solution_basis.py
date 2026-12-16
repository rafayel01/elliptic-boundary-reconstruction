import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def basis(z, g, u, v, d=8):
    b = z.conj()
    one = np.ones_like(z)
    zero = np.zeros_like(z)
    E = [one]
    Dz = [zero]
    Db = [zero]
    for n in range(1, d + 1):
        w = z + g * b
        a = z - g * b
        t = b + u * z
        s = b + v * z
        der = (n - 1) * w ** max(0, n - 2)
        E.extend([w**n, 1j * a * w ** (n - 1), t**n, s**n])
        Dz.extend(
            [
                n * w ** (n - 1),
                1j * (w ** (n - 1) + a * der),
                n * u * t ** (n - 1),
                n * v * s ** (n - 1),
            ]
        )
        Db.extend(
            [
                n * g * w ** (n - 1),
                1j * (-g * w ** (n - 1) + g * a * der),
                n * t ** (n - 1),
                n * s ** (n - 1),
            ]
        )
    return np.stack(E, -1), np.stack(Dz, -1), np.stack(Db, -1)


def boundary(theta, g, u, v, Q, m=0.2):
    z = np.exp(1j * theta)
    E, Dz, Db = basis(z, g, u, v)
    nx = z.real / (1 + m)
    ny = z.imag / (1 - m)
    norm = np.sqrt(nx**2 + ny**2)
    nx /= norm
    ny /= norm
    N = nx[:, None] / (1 + m) * (Dz + Db) + 1j * ny[:, None] / (1 - m) * (Dz - Db)
    return np.concatenate([E, N]) @ Q


def build(m=0.2, width=0.35, write=True):
    mu = 0.15
    n1 = -0.30
    n2 = 0.25
    g = (mu + m) / (1 + mu * m)
    u = (n1 + m) / (1 + n1 * m)
    v = (n2 + m) / (1 + n2 * m)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    theta = np.arange(64) * 2 * np.pi / 64
    z = (np.sqrt((nodes[:, None] + 1) / 2) * np.exp(1j * theta)[None, :]).flatten()
    wt = np.repeat(weights / 2 / 64, 64)
    E = basis(z, g, u, v)[0]
    U, s, Vh = np.linalg.svd(np.sqrt(wt[:, None]) * E, full_matrices=False)
    rank = int(np.sum(s > s[0] * 1e-11))
    Q = Vh[:rank].conj().T / s[:rank]
    F = E @ Q
    gramerr = np.linalg.norm(F.conj().T @ (wt[:, None] * F) - np.eye(rank))
    assert gramerr < 1e-9
    B = boundary(theta, g, u, v, Q, m)
    atoms = []
    for kind in [0, 1]:
        for center in np.arange(32) * 2 * np.pi / 32:
            y = np.zeros(128)
            y[kind * 64 : (kind + 1) * 64] = np.exp(
                (np.cos(theta - center) - 1) / (width**2)
            )
            c = np.linalg.lstsq(B, y, rcond=1e-12)[0]
            c /= np.linalg.norm(c)
            atoms.append(np.r_[c.real, c.imag])
    D = np.stack(atoms, 1)
    C = D @ D.T / D.shape[1]
    arrays = {
        "dictionary": D,
        "covariance": C,
        "Q": Q,
        "field": F,
        "quad_weights": wt,
        "points": z,
    }
    for n in [4, 8]:
        H = boundary(0.17 + np.arange(n) * 2 * np.pi / n, g, u, v, Q, m)
        A = np.block([[H.real, -H.imag], [H.imag, H.real]])
        scale = np.sqrt(np.mean((A @ D) ** 2, axis=1))
        scale = np.maximum(scale, 0.05 * np.sqrt(np.mean(scale**2)))
        A = A / scale[:, None]
        arrays[f"A{n}"] = A
        arrays[f"scale{n}"] = scale
    if write:
        np.savez_compressed(ROOT / "results/problem.npz", **arrays)
    checks = {
        "complex_dimension": rank,
        "real_dimension": 2 * rank,
        "area_gram_error": float(gramerr),
        "max_alpha_beta": max(abs(g * u), abs(g * v)),
        "expected_field_energy": float(np.trace(C)),
        "dictionary_atoms": D.shape[1],
        "measurement_ranks": {
            str(n): int(np.linalg.matrix_rank(arrays[f"A{n}"])) for n in [4, 8]
        },
    }
    if write:
        (ROOT / "results/problem_checks.json").write_text(json.dumps(checks, indent=2))
        print(checks)
    return arrays


def fields(D, n, seed, family):
    rng = np.random.default_rng(seed)
    p = D.shape[1]
    if family == "sparse":
        idx = np.stack([rng.choice(p, 2, replace=False) for _ in range(n)])
        amps = rng.normal(size=(n, 2)) / np.sqrt(2)
        return np.einsum("dnj,nj->nd", D[:, idx], amps)
    return rng.normal(size=(n, p)) @ D.T / np.sqrt(p)


def generate(m=0.2, width=0.35):
    a = build(m, width)
    D = a["dictionary"]
    for fi, fam in enumerate(["sparse", "gaussian"]):
        data = {
            split: fields(D, n, seed + 10000 * fi, fam)
            for split, n, seed in [
                ("train", 4096, 1001),
                ("val", 1024, 2002),
                ("test", 2048, 3003),
            ]
        }
        np.savez_compressed(ROOT / "results" / f"{fam}_fields.npz", **data)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ellipse", type=float, default=0.2)
    ap.add_argument("--width", type=float, default=0.35)
    a = ap.parse_args()
    generate(a.ellipse, a.width)
