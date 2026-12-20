"""A bootstrap interval over the test drivers of the pooled accuracy (docs/PLAN.md section 5).
With two tables, it also gives a paired bootstrap of the difference: the first run minus the second.
Reads saved driver tables only. It reads no test image, so it does not open the test lock."""
import argparse
import csv
import json
from pathlib import Path

from ddd.metrics import bootstrap_accuracy, paired_bootstrap_difference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables", nargs="+", help="files <run>_test_drivers.csv")
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("--out", default="results/final/bootstrap.json")
    a = p.parse_args()
    out = {"reps": a.reps, "seed": 0, "level": 0.95, "runs": []}
    tables = []
    for path in a.tables:
        with open(path, newline="", encoding="utf-8") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: r["driver"])
        tables.append(rows)
        acc, n = [float(r["accuracy"]) for r in rows], [int(r["images"]) for r in rows]
        lo, hi = bootstrap_accuracy(acc, n, a.reps)
        pooled = sum(x * k for x, k in zip(acc, n)) / sum(n)
        out["runs"].append({"table": Path(path).as_posix(), "drivers": len(rows), "accuracy": pooled,
                            "interval_low": lo, "interval_high": hi})
    if len(tables) == 2:
        x, y = tables
        if [r["driver"] for r in x] != [r["driver"] for r in y]:
            raise SystemExit("A paired bootstrap needs the same drivers in both tables.")
        out["paired"] = {"a": Path(a.tables[0]).as_posix(), "b": Path(a.tables[1]).as_posix(),
                         "drivers_a_higher": sum(float(p["accuracy"]) > float(q["accuracy"]) for p, q in zip(x, y)),
                         **paired_bootstrap_difference([float(r["accuracy"]) for r in x],
                                                       [float(r["accuracy"]) for r in y],
                                                       [int(r["images"]) for r in x], a.reps)}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
