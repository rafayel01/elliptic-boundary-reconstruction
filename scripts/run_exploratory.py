import argparse, concurrent.futures, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/reconstruction.py"
settingS = ["main", "eight", "geometry", "gaussian", "noise"]
SEEDS = [17, 29, 43, 71, 101]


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
            [sys.executable, str(SCRIPT), *args],
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(f"Failed {name}; inspect its log.")
    print("Finished", name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = []
        for setting in settingS:
            folder = ROOT / "results" / setting
            for stage, artifact in [
                ("classical", "classical.npz"),
                ("gmm", "gmm_predictions.npz"),
            ]:
                if a.force or not (folder / artifact).exists():
                    jobs.append(pool.submit(run, [stage, "--setting", setting]))
        for f in concurrent.futures.as_completed(jobs):
            f.result()
        jobs = [
            pool.submit(
                run,
                ["neural", "--setting", r, "--method", m, "--seed", str(s)]
                + (["--force"] if a.force else []),
            )
            for r in settingS
            for m in ["mlp", "lista"]
            for s in SEEDS
        ]
        for f in concurrent.futures.as_completed(jobs):
            f.result()
