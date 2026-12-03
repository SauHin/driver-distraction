import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_check_numbers_lists_only_numbers_with_no_source(tmp_path):
    results = tmp_path / "results"
    (results / "run").mkdir(parents=True)
    (results / "run" / "metrics.json").write_text('{"accuracy": 0.9196934865900384, "lr": 0.0003}', encoding="utf-8")
    (results / "run" / "history.csv").write_text("epoch,val_accuracy\n7,0.899\n", encoding="utf-8")
    plan = tmp_path / "PLAN.md"
    plan.write_text("The alert starts after 2.0 seconds.\n", encoding="utf-8")
    report = tmp_path / "report.md"
    report.write_text(
        "## 6.4 Test results\n"
        "Accuracy 91.97, learning rate 0.0003, alert 2.0 s, and 91.98 (section 6.4).\n"
        "Epoch 7 has 89.90. timm 1.0.31 on 127.0.0.1, arXiv:2010.11929, <https://doi.org/10.1214/x>.\n",
        encoding="utf-8")
    out = subprocess.run([sys.executable, "scripts/check_numbers.py", str(report), "--results", str(results),
                          "--plan", str(plan)], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    lines = out.splitlines()
    assert lines[:2] == [f"{report}:2: 91.98", f"{report}:3: 89.90  (only in a history.csv file)"]
    assert lines[2].startswith("2 numbers with no source")
