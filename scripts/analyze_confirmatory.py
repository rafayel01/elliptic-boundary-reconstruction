import json
import numpy as np
from reconstruction import RESULTS, SEEDS, load, noise_levels, dump
from run_confirmatory import CONFIRMATORY_settingS, linear_risk


def bootstrap(errors, energy, seed, repetitions):
    rng = np.random.default_rng(seed)
    n = len(energy)
    boot = {key: [] for key in errors}
    for start in range(0, repetitions, 100):
        indices = rng.integers(n, size=(100, n))
        den = energy[indices].mean(1)
        for method, err in errors.items():
            if err.ndim == 1:
                sample = err[indices].mean(1)
            else:
                counts = rng.multinomial(
                    len(err), np.ones(len(err)) / len(err), size=100
                )
                average = counts @ err / len(err)
                sample = np.take_along_axis(average, indices, axis=1).mean(1)
            boot[method].extend(sample / den)
    return {k: np.array(v) for k, v in boot.items()}


def analyze():
    rows = []
    gains = []
    checks = {}
    G = np.load(RESULTS / "gradient_gram_0.20.npy")
    for ri, setting in enumerate(CONFIRMATORY_settingS):
        data, A, p = load(setting)
        folder = RESULTS / setting
        classic = np.load(folder / "classical.npz")
        gmm = np.load(folder / "gmm_predictions.npz")
        methods = ["ridge", "tsvd", "linear", "lasso", "gmm", "mlp", "lista"] + (
            ["oracle_gaussian"] if setting == "gaussian_quad" else []
        )
        selection = json.loads((folder / "gmm_selection.json").read_text())
        checks[setting] = {
            "mixture_selection": selection["selected"],
            "mlp_epochs": [
                json.loads((folder / f"mlp_{s}.json").read_text())["best_epoch"]
                for s in SEEDS
            ],
            "lista_epochs": [
                json.loads((folder / f"lista_{s}.json").read_text())["best_epoch"]
                for s in SEEDS
            ],
        }
        for split in ["test", "shift"]:
            if setting == "gaussian_quad" and split == "shift":
                continue
            x = data[split]
            energy = np.sum(x * x, 1)
            gradient_energy = np.einsum("nd,df,nf->", x, G, x) / len(x)
            for i, sigma in enumerate(noise_levels(setting)):
                errors = {}
                extra = {}
                for method in methods:
                    predictions = (
                        np.stack(
                            [
                                np.load(folder / f"{method}_{s}.npz")[f"{split}_{i}"]
                                for s in SEEDS
                            ]
                        )
                        if method in ["mlp", "lista"]
                        else (
                            gmm[f"{split}_{i}"]
                            if method == "gmm"
                            else classic[f"{method}_{split}_{i}"]
                        )[None, :, :]
                    )
                    diff = predictions - x[None, :, :]
                    err = np.sum(diff**2, 2)
                    errors[method] = err if method in ["mlp", "lista"] else err[0]
                    extra[method] = {
                        "gradient_nmse": float(
                            np.einsum("snd,df,snf->", diff, G, diff)
                            / (len(diff) * len(x) * gradient_energy)
                        ),
                        "squared_error_q90": float(np.quantile(err, 0.90)),
                        "squared_error_q99": float(np.quantile(err, 0.99)),
                        "seed_nmse": [float(v) for v in err.mean(1) / energy.mean()],
                    }
                confirmatory = setting == "eight_rep" and split == "test"
                boot = bootstrap(
                    errors,
                    energy,
                    2765000 + ri * 1000 + i + (split == "shift") * 100,
                    20000 if confirmatory else 10000,
                )
                for method in methods:
                    rows.append(
                        {
                            "setting": setting,
                            "split": split,
                            "sigma": sigma,
                            "noise_index": i,
                            "method": method,
                            "nmse": float(errors[method].mean() / energy.mean()),
                            "nmse_ci95": np.percentile(
                                boot[method], [2.5, 97.5]
                            ).tolist(),
                            **extra[method],
                        }
                    )
                for method in ["mlp", "lista"]:
                    for comparator in ["linear", "gmm", "lasso"]:
                        samples = 100 * (1 - boot[method] / boot[comparator])
                        mean = 100 * (
                            1 - errors[method].mean() / errors[comparator].mean()
                        )
                        entry = {
                            "setting": setting,
                            "split": split,
                            "sigma": sigma,
                            "noise_index": i,
                            "method": method,
                            "comparator": comparator,
                            "gain_percent": float(mean),
                            "ci95": np.percentile(samples, [2.5, 97.5]).tolist(),
                            "confirmatory": confirmatory,
                        }
                        if confirmatory:
                            entry["familywise_ci95"] = np.percentile(
                                samples, [100 * 0.05 / 24, 100 * (1 - 0.05 / 24)]
                            ).tolist()
                            entry["familywise_lower_positive"] = (
                                entry["familywise_ci95"][0] > 0
                            )
                            entry["point_gain_at_least_5_percent"] = bool(mean >= 5)
                        gains.append(entry)
                print(
                    setting,
                    split,
                    sigma,
                    {
                        m: round(float(errors[m].mean() / energy.mean()), 6)
                        for m in methods
                    },
                    flush=True,
                )
        if setting == "gaussian_quad":
            C = p["continuous_covariance"]
            audits = []
            for i, sigma in enumerate(noise_levels(setting)):
                post = C - C @ A.T @ np.linalg.solve(
                    A @ C @ A.T + sigma * sigma * np.eye(len(A)), A @ C
                )
                theory = float(np.trace(post))
                mse = float(
                    np.mean(
                        np.sum(
                            (classic[f"oracle_gaussian_test_{i}"] - data["test"]) ** 2,
                            1,
                        )
                    )
                )
                se = float(np.sqrt(2 * np.trace(post @ post) / len(data["test"])))
                audits.append(
                    {
                        "sigma": sigma,
                        "theoretical_nmse": linear_risk(C, A, sigma),
                        "absolute_test_mse": mse,
                        "theoretical_mse": theory,
                        "mse_standard_error": se,
                        "standardized_deviation": (mse - theory) / se,
                    }
                )
            checks["gaussian_theory"] = audits
    family = [g for g in gains if g["confirmatory"]]
    assert len(family) == 12
    dump(
        RESULTS / "confirmatory_summary.json",
        {
            "rows": rows,
            "gains": gains,
            "checks": checks,
            "confirmatory_family_size": 12,
            "simultaneous_intervals": "Bonferroni percentile bootstrap, nominal approximate familywise 95%, 20000 draws",
            "conditioning": "new replication training set fixed; paired test fields and optimization seeds resampled",
        },
    )
    print("CONFIRMATORY FAMILY", json.dumps(family, indent=2), flush=True)
    print("CHECKS", json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    analyze()
