"""Scores of an own recording from the log of app/live.py, for a check only. Decision D26: the report
gives no score of the own recording, so the output goes to runs/ and not to results/.
Run the app first with --no-show and --truth, so that the log has the true class of each frame.
The class of each frame is the smoothed class of the app. Use --window 1 in the app for the raw class."""
import argparse
import csv
import json
from pathlib import Path

from ddd.data import CODES
from ddd.metrics import binary_scores, class_scores, confusion, live_scores, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", help="CSV log of app/live.py with the column true")
    p.add_argument("--out", default=None, help="JSON file (default: runs/own_scores/<log name>.json)")
    a = p.parse_args()
    with open(a.log, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["true"]]
    if not rows:
        raise SystemExit(f"{a.log} has no true class. Run app/live.py with --truth.")
    m = confusion([CODES.index(r["true"]) for r in rows], [CODES.index(r["class"]) for r in rows])
    out = {"log": Path(a.log).as_posix(), "frames": len(rows), **scores(m), **binary_scores(m),
           **live_scores([float(r["time"]) for r in rows], [r["true"] for r in rows],
                         [r["alert"] == "1" for r in rows]),
           "per_class": dict(zip(CODES, class_scores(m))), "confusion": m.tolist()}
    path = Path(a.out or f"runs/own_scores/{Path(a.log).stem}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_class", "confusion")}, indent=2))
    print(f"written: {path}")


if __name__ == "__main__":
    main()
