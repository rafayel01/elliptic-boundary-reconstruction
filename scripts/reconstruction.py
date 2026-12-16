import argparse, copy, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.special import logsumexp

from solution_basis import boundary, build

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NOISE = [0.05, 0.15]
SEEDS = [17, 29, 43, 71, 101]
settingS = {
    "main": (0.20, 4, "continuous", False),
    "eight": (0.20, 8, "continuous", False),
    "geometry": (0.25, 4, "continuous", False),
    "gaussian": (0.20, 4, "gaussian", False),
    "noise": (0.20, 4, "continuous", True),
    "eight_rep": (0.20, 8, "continuous_rep", False),
    "gaussian_quad": (0.20, 4, "gaussian_quad", False),
    "noise_matched": (0.20, 4, "continuous", True),
}


def noise_levels(setting):
    if setting == "noise_matched":
        return json.loads((RESULTS / "confirmatory_calibration.json").read_text())[
            "matched_noise"
        ]
    return NOISE


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2))


def parameters(m):
    return tuple((a + m) / (1 + a * m) for a in [0.15, -0.30, 0.25])


def atoms(Q, m, n, seed, widths=(0.25, 0.45)):
    """Continuous pulse parameters; callers never give these to estimators."""
    rng = np.random.default_rng(seed)
    theta = np.arange(64) * 2 * np.pi / 64
    inverse = np.linalg.pinv(boundary(theta, *parameters(m), Q, m), rcond=1e-12)
    centers = rng.uniform(0, 2 * np.pi, n)
    hs = rng.uniform(*widths, n)
    kinds = rng.integers(0, 2, n)
    out = []
    for start in range(0, n, 1024):
        stop = min(start + 1024, n)
        pulses = np.exp(
            (np.cos(theta[None, :] - centers[start:stop, None]) - 1)
            / hs[start:stop, None] ** 2
        )
        target = np.zeros((stop - start, 128))
        for kind in [0, 1]:
            sel = kinds[start:stop] == kind
            target[sel, kind * 64 : (kind + 1) * 64] = pulses[sel]
        c = target @ inverse.T
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        out.append(np.concatenate([c.real, c.imag], axis=1))
    return np.concatenate(out)


def sample(Q, m, n, seed, widths=(0.25, 0.45)):
    d = atoms(Q, m, 2 * n, seed, widths).reshape(n, 2, -1)
    amplitudes = np.random.default_rng(seed + 1000000).normal(size=(n, 2)) / np.sqrt(2)
    return np.einsum("nkd,nk->nd", d, amplitudes)


def dictionary(x, seed=816):
    """64 sign-invariant spherical cluster centers, learned from fields only."""
    z = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)
    rng = np.random.default_rng(seed)
    d = z[rng.choice(len(z), 64, replace=False)].copy()
    for _ in range(60):
        sim = z @ d.T
        labels = np.argmax(abs(sim), axis=1)
        signs = np.sign(sim[np.arange(len(z)), labels])
        for k in range(64):
            sel = labels == k
            v = (
                (z[sel] * signs[sel, None]).sum(0)
                if sel.any()
                else z[rng.integers(len(z))]
            )
            d[k] = v / max(np.linalg.norm(v), 1e-15)
    return d.T


def prepare():
    RESULTS.mkdir(exist_ok=True)
    for gi, m in enumerate([0.20, 0.25]):
        b = build(m=m, write=False)
        population = atoms(b["Q"], m, 32768, 890001 + gi * 100000)
        C = population.T @ population / len(population)
        second = atoms(b["Q"], m, 32768, 891001 + gi * 100000)
        diagnostics = {
            "m": m,
            "g_u_v": parameters(m),
            "max_alpha_beta": max(abs(parameters(m)[0] * p) for p in parameters(m)[1:]),
            "covariance_mc_relative_discrepancy": float(
                np.linalg.norm(C - second.T @ second / len(second)) / np.linalg.norm(C)
            ),
        }
        eigen, vectors = np.linalg.eigh(C)
        factor = vectors * np.sqrt(np.maximum(eigen, 0))
        for family in ["continuous", "gaussian"] if gi == 0 else ["continuous"]:
            data = {}
            for si, (split, n) in enumerate(
                [("train", 4096), ("val", 1024), ("test", 4096), ("shift", 4096)]
            ):
                seed = 710001 + gi * 100000 + si * 1000 + (family == "gaussian") * 10000
                data[split] = (
                    sample(
                        b["Q"],
                        m,
                        n,
                        seed,
                        (0.50, 0.65) if split == "shift" else (0.25, 0.45),
                    )
                    if family == "continuous"
                    else np.random.default_rng(seed).normal(size=(n, 60)) @ factor.T
                )
            data["D"] = dictionary(data["train"])
            np.savez_compressed(RESULTS / f"data_{m:.2f}_{family}.npz", **data)
        np.savez_compressed(
            RESULTS / f"geometry_{m:.2f}.npz", **b, continuous_covariance=C
        )
        dump(RESULTS / f"geometry_{m:.2f}.json", diagnostics)
    print("Data prepared; all revised test seeds are fresh.", flush=True)


def load(setting):
    m, n, family, alternative = settingS[setting]
    data = np.load(RESULTS / f"data_{m:.2f}_{family}.npz")
    p = np.load(RESULTS / f"geometry_{m:.2f}.npz")
    H = p[f"A{n}"] * p[f"scale{n}"][:, None]
    if alternative:
        scale = np.linalg.norm(H, axis=1)
    else:
        # Shared instrument calibration for the Gaussian control and source prior.
        calibration_family = (
            "continuous_rep" if setting == "eight_rep" else "continuous"
        )
        train = np.load(RESULTS / f"data_{m:.2f}_{calibration_family}.npz")["train"]
        scale = (train @ H.T).std(0)
        scale = np.maximum(scale, 0.05 * np.sqrt(np.mean(scale**2)))
    if setting == "gaussian_quad":
        p = dict(p)
        p["continuous_covariance"] = np.load(RESULTS / "population_covariance_quad.npy")
    return data, H / scale[:, None], p


def observation(data, A, setting, split, i):
    # Same fields/noise across alternative calibration; separate geometry/family seeds.
    group = {
        "main": 0,
        "noise": 0,
        "eight": 1,
        "geometry": 2,
        "gaussian": 3,
        "eight_rep": 5,
        "gaussian_quad": 6,
        "noise_matched": 7,
    }[setting]
    seed = 920000 + 10000 * group + 100 * {"val": 1, "test": 2, "shift": 3}[split] + i
    return data[split] @ A.T + noise_levels(setting)[i] * np.random.default_rng(
        seed
    ).normal(size=(len(data[split]), len(A)))


def fit_gmm(x, k, floor, seed):
    """Regularized EM with full covariance in 16 train-whitened PCA coordinates."""
    rng = np.random.default_rng(seed)
    n, r = x.shape
    mu = x[rng.choice(n, k, replace=False)].copy()
    for _ in range(15):
        labels = np.argmin(((x[:, None, :] - mu[None, :, :]) ** 2).sum(2), axis=1)
        for j in range(k):
            mu[j] = (
                x[labels == j].mean(0) if np.any(labels == j) else x[rng.integers(n)]
            )
    cov = np.tile(np.eye(r), (k, 1, 1))
    weight = np.ones(k) / k
    last = -np.inf
    history = []
    for iteration in range(150):
        logs = np.empty((n, k))
        for j in range(k):
            chol = np.linalg.cholesky(cov[j])
            z = np.linalg.solve(chol, (x - mu[j]).T).T
            logs[:, j] = (
                np.log(max(weight[j], 1e-300))
                - np.log(np.diag(chol)).sum()
                - 0.5 * np.sum(z * z, 1)
                - r / 2 * np.log(2 * np.pi)
            )
        ll = logsumexp(logs, axis=1)
        score = float(ll.mean())
        history.append(score)
        resp = np.exp(logs - ll[:, None])
        counts = resp.sum(0) + 1e-12
        weight = counts / counts.sum()
        mu = resp.T @ x / counts[:, None]
        for j in range(k):
            delta = x - mu[j]
            cov[j] = (delta.T * resp[:, j]) @ delta / counts[j] + floor * np.eye(r)
        if iteration > 5 and abs(score - last) < 1e-6:
            break
        last = score
    return weight, mu, cov, history


def mixture_predict(y, A, sigma, weights, means, covs):
    logs = []
    estimates = []
    for weight, mu, C in zip(weights, means, covs):
        S = A @ C @ A.T + sigma * sigma * np.eye(len(A))
        chol = np.linalg.cholesky(S)
        delta = y - mu @ A.T
        whiten = np.linalg.solve(chol, delta.T).T
        logs.append(
            np.log(max(weight, 1e-300))
            - np.log(np.diag(chol)).sum()
            - 0.5 * np.sum(whiten**2, 1)
        )
        gain = np.linalg.solve(S, A @ C).T
        estimates.append(mu + delta @ gain.T)
    logs = np.stack(logs, 1)
    w = np.exp(logs - logsumexp(logs, axis=1, keepdims=True))
    return np.einsum("nk,knd->nd", w, np.stack(estimates))


def empirical_bayes(setting):
    data, A, _ = load(setting)
    x = data["train"]
    mean = x.mean(0)
    C = np.cov(x, rowvar=False, bias=True)
    eigen, V = np.linalg.eigh(C)
    order = np.argsort(eigen)[::-1]
    eigen = eigen[order]
    V = V[:, order]
    T = V[:, :16] * np.sqrt(np.maximum(eigen[:16], 1e-12))
    z = (x - mean) @ V[:, :16] / np.sqrt(np.maximum(eigen[:16], 1e-12))
    residual = (V[:, 16:] * np.maximum(eigen[16:], 0)) @ V[:, 16:].T + 1e-10 * np.eye(
        60
    )
    folder = RESULTS / setting
    folder.mkdir(exist_ok=True)
    path = folder / "gmm_models.npz"
    all_models = {}
    trials = []
    for k in [1, 4, 16, 32]:
        for floor in [0.001, 0.01]:
            best = None
            for seed in ([600] if k == 1 else [600, 601]):
                w, mu, covs, history = fit_gmm(z, k, floor, seed)
                if best is None or history[-1] > best[-1][-1]:
                    best = (w, mu, covs, history)
            w, mu, covs, history = best
            means = mean + mu @ T.T
            physical = np.stack([T @ c @ T.T + residual for c in covs])
            key = f"k{k}_f{floor}"
            all_models[key + "_w"] = w
            all_models[key + "_m"] = means
            all_models[key + "_c"] = physical
            scores = [
                float(
                    np.mean(
                        np.sum(
                            (
                                mixture_predict(
                                    observation(data, A, setting, "val", i),
                                    A,
                                    s,
                                    w,
                                    means,
                                    physical,
                                )
                                - data["val"]
                            )
                            ** 2,
                            1,
                        )
                    )
                )
                for i, s in enumerate(noise_levels(setting))
            ]
            trials.append(
                {
                    "key": key,
                    "components": k,
                    "floor": floor,
                    "validation_mse": scores,
                    "em_history": history,
                }
            )
            print("GMM", setting, key, scores, flush=True)
    np.savez_compressed(path, **all_models)
    selected = [
        min(trials, key=lambda t: t["validation_mse"][i])["key"] for i in range(2)
    ]
    dump(
        folder / "gmm_selection.json",
        {
            "selected": selected,
            "trials": trials,
            "pca_energy": float(eigen[:16].sum() / eigen.sum()),
        },
    )
    preds = {}
    for split in ["test", "shift"]:
        for i, s in enumerate(noise_levels(setting)):
            key = selected[i]
            preds[f"{split}_{i}"] = mixture_predict(
                observation(data, A, setting, split, i),
                A,
                s,
                all_models[key + "_w"],
                all_models[key + "_m"],
                all_models[key + "_c"],
            )
    np.savez_compressed(folder / "gmm_predictions.npz", **preds)


def lasso(y, H, lam, maxiter=100000):
    G = H.T @ H
    L = np.linalg.norm(G, 2)
    q = y @ H
    c = np.zeros((len(y), H.shape[1]))
    z = c.copy()
    t = 1.0
    den = max(np.mean(np.sum(y * y, 1)) * 0.5, 1e-12)
    for it in range(maxiter):
        h = z - (z @ G - q) / L
        new = np.sign(h) * np.maximum(abs(h) - lam / L, 0)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = new + (t - 1) / tn * (new - c)
        c = new
        t = tn
        if it % 100 == 0 or it == maxiter - 1:
            r = y - c @ H.T
            f = np.minimum(1, lam / (np.max(abs(r @ H), axis=1) + 1e-30))
            dual = r * f[:, None]
            primal = 0.5 * np.sum(r * r, 1) + lam * np.sum(abs(c), 1)
            gap = float(
                np.mean(
                    np.maximum(
                        0, primal - np.sum(y * dual, 1) + 0.5 * np.sum(dual * dual, 1)
                    )
                )
                / den
            )
            if gap < 1e-7:
                break
    if gap >= 1e-7:
        raise RuntimeError(f"LASSO did not converge: {gap}")
    return c, {"iterations": it + 1, "gap": gap}


def classical(setting):
    data, A, p = load(setting)
    x = data["train"]
    mu = x.mean(0)
    C = np.cov(x, rowvar=False, bias=True)
    D = data["D"]
    H = A @ D
    U, s, Vh = np.linalg.svd(A, full_matrices=False)
    folder = RESULTS / setting
    folder.mkdir(exist_ok=True)
    saved = {"A": A, "D": D}
    records = []
    for i, sigma in enumerate(noise_levels(setting)):
        yv = observation(data, A, setting, "val", i)
        options = {
            "ridge": [
                (float(l), (Vh.T * (s / (s * s + l))) @ U.T, np.zeros(60))
                for l in s[0] ** 2 * np.logspace(-10, 2, 31)
            ],
            "tsvd": [
                (k, (Vh[:k].T / s[:k]) @ U[:, :k].T, np.zeros(60))
                for k in range(1, len(s) + 1)
            ],
            "linear": [],
        }
        for beta in [0, 0.001, 0.01, 0.1, 1]:
            cov = (1 - beta) * C + beta * np.trace(C) / 60 * np.eye(60)
            W = np.linalg.solve(
                A @ cov @ A.T + sigma * sigma * np.eye(len(A)), A @ cov
            ).T
            options["linear"].append((beta, W, mu - W @ A @ mu))
        if setting in ["gaussian", "gaussian_quad"]:
            cov = p["continuous_covariance"]
            W = np.linalg.solve(
                A @ cov @ A.T + sigma * sigma * np.eye(len(A)), A @ cov
            ).T
            options["oracle_gaussian"] = [(0, W, np.zeros(60))]
        for method, opts in options.items():
            scores = [
                float(np.mean(np.sum((yv @ W.T + b - data["val"]) ** 2, 1)))
                for _, W, b in opts
            ]
            j = int(np.argmin(scores))
            param, W, b = opts[j]
            saved[f"{method}_W_{i}"] = W
            saved[f"{method}_b_{i}"] = b
            for split in ["test", "shift"]:
                saved[f"{method}_{split}_{i}"] = (
                    observation(data, A, setting, split, i) @ W.T + b
                )
            records.append(
                {
                    "method": method,
                    "noise": sigma,
                    "selected": param,
                    "validation_mse": scores,
                }
            )
        trials = []
        for lam in np.logspace(-4, 0, 9) * np.median(np.linalg.norm(H, axis=0)):
            coeff, info = lasso(yv, H, lam)
            score = float(np.mean(np.sum((coeff @ D.T - data["val"]) ** 2, 1)))
            trials.append({"lambda": float(lam), "validation_mse": score, **info})
        selected = min(trials, key=lambda t: t["validation_mse"])["lambda"]
        infos = {}
        for split in ["test", "shift"]:
            coeff, info = lasso(observation(data, A, setting, split, i), H, selected)
            saved[f"lasso_{split}_{i}"] = coeff @ D.T
            infos[split] = info
        records.append(
            {
                "method": "lasso",
                "noise": sigma,
                "selected": selected,
                "trials": trials,
                "solver": infos,
            }
        )
        print(
            "classical",
            setting,
            sigma,
            {
                method: float(
                    np.mean(
                        np.sum((saved[f"{method}_test_{i}"] - data["test"]) ** 2, 1)
                    )
                )
                for method in list(options) + ["lasso"]
            },
            flush=True,
        )
    np.savez_compressed(folder / "classical.npz", **saved)
    dump(folder / "classical.json", records)


class Residual(nn.Module):
    def __init__(self, A, D):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(len(A) + 61, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 60),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, y, base, sigma):
        return base + self.net(torch.cat([y, base, (sigma.log() + 3) / 2], 1))


class LISTA(nn.Module):
    def __init__(self, A, D):
        super().__init__()
        H = A @ D
        L = np.linalg.norm(H, 2) ** 2
        self.input = nn.Parameter(torch.tensor(H.T / L, dtype=torch.float32))
        self.recurrent = nn.Parameter(
            torch.tensor(np.eye(D.shape[1]) - H.T @ H / L, dtype=torch.float32)
        )
        self.log_threshold = nn.Parameter(
            torch.full((12, D.shape[1]), float(np.log(np.expm1(0.1 / np.sqrt(L)))))
        )
        self.register_buffer("dictionary", torch.tensor(D, dtype=torch.float32))

    def forward(self, y, base, sigma):
        drive = y @ self.input.T
        a = torch.zeros_like(drive)
        for j in range(12):
            z = drive + a @ self.recurrent.T
            threshold = torch.nn.functional.softplus(self.log_threshold[j]) * sigma
            a = torch.sign(z) * torch.relu(abs(z) - threshold)
        return a @ self.dictionary.T


def neural(setting, method, seed, force=False):
    folder = RESULTS / setting
    path = folder / f"{method}_{seed}"
    if not force and all(
        path.with_suffix(s).exists() for s in [".json", ".pt", ".npz"]
    ):
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    data, A, _ = load(setting)
    classics = np.load(folder / "classical.npz")
    W = torch.tensor(
        np.stack([classics[f"linear_W_{i}"] for i in range(2)]), dtype=torch.float32
    )
    b = torch.tensor(
        np.stack([classics[f"linear_b_{i}"] for i in range(2)]), dtype=torch.float32
    )
    train = torch.tensor(data["train"], dtype=torch.float32)
    At = torch.tensor(A, dtype=torch.float32)
    net = (Residual if method == "mlp" else LISTA)(A, data["D"])
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    history = []
    datasets = {
        split: [
            torch.tensor(observation(data, A, setting, split, i), dtype=torch.float32)
            for i in range(2)
        ]
        for split in ["val", "test", "shift"]
    }

    def evaluate(split):
        net.eval()
        pred = []
        with torch.no_grad():
            for i, y in enumerate(datasets[split]):
                pred.append(
                    net(
                        y,
                        y @ W[i].T + b[i],
                        torch.full((len(y), 1), noise_levels(setting)[i]),
                    ).numpy()
                )
        return pred

    best = np.inf
    best_epoch = 0
    best_state = None
    for epoch in range(301):
        if epoch:
            net.train()
            for indices in np.array_split(rng.permutation(len(train)), 32):
                x = train[indices]
                ids = torch.randint(0, 2, (len(x),))
                sigma = torch.tensor(noise_levels(setting))[ids, None]
                y = x @ At.T + sigma * torch.randn(len(x), len(A))
                base = torch.bmm(W[ids], y[:, :, None]).squeeze(-1) + b[ids]
                opt.zero_grad()
                estimate = net(y, base, sigma)
                loss = ((estimate - x) ** 2).sum(1).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss: {setting}/{method}/{seed}")
                loss.backward()
                opt.step()
        pred = evaluate("val")
        scores = [float(np.mean(np.sum((v - data["val"]) ** 2, 1))) for v in pred]
        score = float(np.mean(scores))
        history.append({"epoch": epoch, "validation_mse": score, "by_noise": scores})
        if score < best:
            best = score
            best_epoch = epoch
            best_state = copy.deepcopy(net.state_dict())
        if epoch % 100 == 0:
            print(
                setting,
                method,
                seed,
                epoch,
                round(score, 6),
                "seconds",
                round(time.perf_counter() - start),
                flush=True,
            )
    net.load_state_dict(best_state)
    predictions = {}
    for split in ["test", "shift"]:
        for i, pred in enumerate(evaluate(split)):
            predictions[f"{split}_{i}"] = pred
    torch.save(best_state, path.with_suffix(".pt"))
    np.savez_compressed(path.with_suffix(".npz"), **predictions)
    dump(
        path.with_suffix(".json"),
        {
            "setting": setting,
            "method": method,
            "seed": seed,
            "best_epoch": best_epoch,
            "validation_mse": best,
            "history": history,
            "seconds": time.perf_counter() - start,
            "parameters": sum(p.numel() for p in net.parameters()),
            "protocol_sha256": hashlib.sha256(
                (ROOT / "PROTOCOL_CONFIRMATORY.md").read_bytes()
            ).hexdigest(),
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "classical", "gmm", "neural"])
    ap.add_argument("--setting", choices=list(settingS), default="main")
    ap.add_argument("--method", choices=["mlp", "lista"], default="mlp")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "classical":
        classical(args.setting)
    elif args.stage == "gmm":
        empirical_bayes(args.setting)
    else:
        neural(args.setting, args.method, args.seed, args.force)
