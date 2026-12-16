"""Compare a rerun of the pipeline with reference results"""

import json, sys
from pathlib import Path

DETERMINISTIC_TOL = 1e-8  # absolute tolerance on NMSE-type metrics
METRICS = ["nmse", "gradient_nmse", "squared_error_q90", "squared_error_q99"]


def key(r):
    noise = r.get("noise_index", None)
    return (
        r["setting"],
        r["split"],
        noise if noise is not None else round(r["sigma"], 6),
        r["method"],
    )


def compare(name, ref_dir, new_dir):
    ref = json.loads((ref_dir / name).read_text())
    new = json.loads((new_dir / name).read_text())
    ref_rows = {key(r): r for r in ref["rows"]}
    new_rows = {key(r): r for r in new["rows"]}
    missing = set(ref_rows) ^ set(new_rows)
    if missing:
        print(f"  {name}: rows present in only one file: {sorted(missing)[:5]}")
    worst = {"deterministic": (0.0, None), "neural": (0.0, None)}
    for k in sorted(set(ref_rows) & set(new_rows)):
        kind = "neural" if k[3] in ("mlp", "lista") else "deterministic"
        for m in METRICS:
            d = abs(ref_rows[k][m] - new_rows[k][m])
            if d > worst[kind][0]:
                worst[kind] = (d, (k, m, ref_rows[k][m], new_rows[k][m]))
    gref = {
        (
            g["setting"],
            g["split"],
            g.get("noise_index", g["sigma"]),
            g["method"],
            g["comparator"],
        ): g
        for g in ref["gains"]
    }
    gnew = {
        (
            g["setting"],
            g["split"],
            g.get("noise_index", g["sigma"]),
            g["method"],
            g["comparator"],
        ): g
        for g in new["gains"]
    }
    gain_worst = max(
        (
            (abs(gref[k]["gain_percent"] - gnew[k]["gain_percent"]), k)
            for k in gref
            if k in gnew
        ),
        default=(0.0, None),
    )
    if gain_worst[0] == 0:
        gain_worst = (0.0, None)
    print(f"  {name}: {len(ref_rows)} rows, {len(gref)} gains")
    for kind, (d, where) in worst.items():
        print(f"    max |diff| {kind:13s} {d:.3e}  at {where}")
    print(f"    max |diff| gain (pct pts) {gain_worst[0]:.3e}  at {gain_worst[1]}")
    return worst["deterministic"][0] <= DETERMINISTIC_TOL


if __name__ == "__main__":
    ref_dir, new_dir = Path(sys.argv[1]), Path(sys.argv[2])
    ok = True
    for name in ["exploratory_summary.json", "confirmatory_summary.json"]:
        if (ref_dir / name).exists() and (new_dir / name).exists():
            ok &= compare(name, ref_dir, new_dir)
    sys.exit(0 if ok else 1)
