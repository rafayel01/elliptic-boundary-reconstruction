import numpy as np
from reconstruction import RESULTS, settingS, SEEDS, NOISE, load, dump

settingS = {
    k: v
    for k, v in settingS.items()
    if k in ["main", "eight", "geometry", "gaussian", "noise"]
}


def interval(v):
    return [float(vv) for vv in np.percentile(v, [2.5, 97.5])]


def bootstrap(errors, energy, seed):
    """Cross seeds with paired fields, preserving shared observations across methods."""
    rng = np.random.default_rng(seed)
    n = len(energy)
    boot = {key: [] for key in errors}
    for start in range(0, 10000, 100):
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


def main():
    rows = []
    gains = []
    details = []
    for ri, setting in enumerate(settingS):
        data, A, p = load(setting)
        m = settingS[setting][0]
        folder = RESULTS / setting
        classic = np.load(folder / "classical.npz")
        gmm = np.load(folder / "gmm_predictions.npz")
        G = np.load(RESULTS / f"gradient_gram_{m:.2f}.npy")
        methods = ["ridge", "tsvd", "linear", "lasso", "gmm", "mlp", "lista"] + (
            ["oracle_gaussian"] if setting == "gaussian" else []
        )
        eigen = np.linalg.eigvalsh(np.cov(data["train"], rowvar=False, bias=True))
        C = np.cov(data["train"], rowvar=False, bias=True)
        D = data["D"]
        Dnorm = D / np.linalg.norm(D, axis=0)
        coherence = abs(Dnorm.T @ Dnorm)
        np.fill_diagonal(coherence, 0)
        details.append(
            {
                "setting": setting,
                "sensing_rank": int(np.linalg.matrix_rank(A)),
                "training_covariance_effective_rank": float(
                    np.trace(C) ** 2 / np.trace(C @ C)
                ),
                "top16_energy": float(eigen[-16:].sum() / eigen.sum()),
                "training_dictionary_max_coherence": float(coherence.max()),
                "training_prior_rowspace_energy": float(
                    np.trace(np.linalg.pinv(A) @ A @ C) / np.trace(C)
                ),
            }
        )
        for split in ["test", "shift"]:
            if setting == "gaussian" and split == "shift":
                continue
            x = data[split]
            energy = np.sum(x * x, 1)
            gradient_energy = float(np.einsum("nd,df,nf->", x, G, x) / len(x))
            for i, sigma in enumerate(NOISE):
                errors = {}
                extra = {}
                for method in methods:
                    if method in ["mlp", "lista"]:
                        predictions = np.stack(
                            [
                                np.load(folder / f"{method}_{seed}.npz")[f"{split}_{i}"]
                                for seed in SEEDS
                            ]
                        )
                    else:
                        predictions = (
                            gmm[f"{split}_{i}"]
                            if method == "gmm"
                            else classic[f"{method}_{split}_{i}"]
                        )[None, :, :]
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
                boot = bootstrap(
                    errors, energy, 765000 + ri * 1000 + i + (split == "shift") * 100
                )
                for method in methods:
                    rows.append(
                        {
                            "setting": setting,
                            "split": split,
                            "sigma": sigma,
                            "method": method,
                            "nmse": float(errors[method].mean() / energy.mean()),
                            "nmse_ci95": interval(boot[method]),
                            **extra[method],
                        }
                    )
                for method in ["mlp", "lista"]:
                    for comparator in ["linear", "gmm", "lasso"]:
                        mean = 100 * (
                            1 - errors[method].mean() / errors[comparator].mean()
                        )
                        ci = interval(100 * (1 - boot[method] / boot[comparator]))
                        gains.append(
                            {
                                "setting": setting,
                                "split": split,
                                "sigma": sigma,
                                "method": method,
                                "comparator": comparator,
                                "gain_percent": float(mean),
                                "ci95": ci,
                                "point_gain_at_least_5_percent": bool(mean >= 5),
                                "interval_excludes_zero_in_favor": bool(ci[0] > 0),
                            }
                        )
                print(
                    setting,
                    split,
                    sigma,
                    {
                        method: round(float(errors[method].mean() / energy.mean()), 5)
                        for method in methods
                    },
                    flush=True,
                )
    dump(
        RESULTS / "exploratory_summary.json",
        {
            "rows": rows,
            "gains": gains,
            "diagnostics": details,
            "bootstrap": "10000 paired-field and independent method-specific seed resamples; conditional on training data",
        },
    )


if __name__ == "__main__":
    main()
