import argparse, concurrent.futures, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

from reconstruction import (
    ROOT,
    RESULTS,
    parameters,
    boundary,
    sample,
    dictionary,
    load,
    dump,
)

CONFIRMATORY_settingS = ["eight_rep", "gaussian_quad", "noise_matched"]


def population_covariance(Q, m, nt=256, nh=40, angular_shift=0):
    theta = np.arange(64) * 2 * np.pi / 64
    inverse = np.linalg.pinv(boundary(theta, *parameters(m), Q, m), rcond=1e-12)
    z, w = np.polynomial.legendre.leggauss(nh)
    hs = 0.35 + 0.1 * z
    centers = (np.arange(nt) + angular_shift) * 2 * np.pi / nt
    C = np.zeros((60, 60))
    for h, wh in zip(hs, w / 2):
        pulse = np.exp((np.cos(theta[None, :] - centers[:, None]) - 1) / h**2)
        for kind in [0, 1]:
            c = pulse @ inverse[:, 64 * kind : 64 * (kind + 1)].T
            c /= np.linalg.norm(c, axis=1, keepdims=True)
            atom = np.concatenate([c.real, c.imag], axis=1)
            C += wh / (2 * nt) * (atom.T @ atom)
    return (C + C.T) / 2


def linear_risk(C, A, sigma):
    return float(
        np.trace(
            C
            - C
            @ A.T
            @ np.linalg.solve(A @ C @ A.T + sigma * sigma * np.eye(len(A)), A @ C)
        )
        / np.trace(C)
    )


def prepare():
    p = np.load(RESULTS / "geometry_0.20.npz")
    Q = p["Q"]
    C = population_covariance(Q, 0.2)
    refine = population_covariance(Q, 0.2, 512, 80)
    offset = population_covariance(Q, 0.2, 384, 60, 0.37)
    errors = [
        float(np.linalg.norm(C - c) / np.linalg.norm(C)) for c in [refine, offset]
    ]
    assert max(errors) < 1e-11, errors
    np.save(RESULTS / "population_covariance_quad.npy", C)
    eigen, v = np.linalg.eigh(C)
    factor = v * np.sqrt(np.maximum(eigen, 0))
    diagnostics = {
        "covariance_refinement_relative_errors": errors,
        "covariance_trace": float(np.trace(C)),
        "minimum_eigenvalue": float(eigen.min()),
        "sampling_factor_relative_error": float(
            np.linalg.norm(factor @ factor.T - C) / np.linalg.norm(C)
        ),
        "original_mc_relative_error": float(
            np.linalg.norm(C - p["continuous_covariance"]) / np.linalg.norm(C)
        ),
    }
    for family, seed_base in [("continuous_rep", 1810001), ("gaussian_quad", 1910001)]:
        data = {}
        for si, (split, n) in enumerate(
            [("train", 4096), ("val", 1024), ("test", 4096), ("shift", 4096)]
        ):
            seed = seed_base + 1000 * si
            data[split] = (
                sample(
                    Q, 0.2, n, seed, (0.50, 0.65) if split == "shift" else (0.25, 0.45)
                )
                if family == "continuous_rep"
                else np.random.default_rng(seed).normal(size=(n, 60)) @ factor.T
            )
        data["D"] = dictionary(data["train"])
        np.savez_compressed(RESULTS / f"data_0.20_{family}.npz", **data)
    _, A, _ = load("main")
    _, B, _ = load("noise")
    targets = [linear_risk(C, A, s) for s in [0.05, 0.15]]
    matched = [
        float(brentq(lambda s: linear_risk(C, B, s) - t, 1e-6, 1, xtol=1e-14))
        for t in targets
    ]
    diagnostics.update(
        {
            "primary_linear_risks": targets,
            "matched_noise": matched,
            "matched_linear_risks": [linear_risk(C, B, s) for s in matched],
            "old_alternative_linear_risks": [
                linear_risk(C, B, s) for s in [0.05, 0.15]
            ],
            "primary_condition": float(np.linalg.cond(A)),
            "alternative_condition": float(np.linalg.cond(B)),
        }
    )
    dump(RESULTS / "confirmatory_calibration.json", diagnostics)
    dump(
        RESULTS / "new_data_manifest.json",
        {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in RESULTS.glob("data_0.20_*")
        },
    )
    print(json.dumps(diagnostics, indent=2), flush=True)


def run(args):
    name = "_".join(args).replace("--", "")
    folder = ROOT / "logs"
    folder.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    with (folder / (name + ".log")).open("w") as out:
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/reconstruction.py"), *args],
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(f"Failed {name}; inspect its log.")
    print("Finished", name, flush=True)


def run_all():
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = []
        for setting in CONFIRMATORY_settingS:
            for stage, artifact in [
                ("classical", "classical.npz"),
                ("gmm", "gmm_predictions.npz"),
            ]:
                if not (RESULTS / setting / artifact).exists():
                    jobs.append(pool.submit(run, [stage, "--setting", setting]))
        for f in concurrent.futures.as_completed(jobs):
            f.result()
        jobs = [
            pool.submit(
                run, ["neural", "--setting", r, "--method", m, "--seed", str(s)]
            )
            for r in CONFIRMATORY_settingS
            for m in ["mlp", "lista"]
            for s in [17, 29, 43, 71, 101]
        ]
        for f in concurrent.futures.as_completed(jobs):
            f.result()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "run"])
    args = ap.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        run_all()
