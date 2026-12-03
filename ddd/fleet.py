"""The trip report of the fleet monitor (decision D27), from the log rows of one driver."""
from ddd.data import CODES


def trip_report(rows):
    """The trip report of one driver. `rows` are in time order. Each row has `time` (seconds), `class`
    (a code c0 to c9), `distracted`, and `alert`. The time from one row to the next counts for the first
    row. The times in the report start at 0, so a camera clock and a video position give the same form."""
    report = {"seconds": 0.0, "distracted_seconds": 0.0, "class_seconds": dict.fromkeys(CODES, 0.0),
              "segments": [], "alerts": []}
    if not rows:
        return report
    t0 = rows[0]["time"]
    for i, r in enumerate(rows):
        start = r["time"] - t0
        end = (rows[i + 1]["time"] if i + 1 < len(rows) else r["time"]) - t0
        report["class_seconds"][r["class"]] += end - start
        report["distracted_seconds"] += (end - start) if r["distracted"] else 0.0
        if report["segments"] and report["segments"][-1][2] == r["class"]:
            report["segments"][-1][1] = end
        else:
            report["segments"].append([start, end, r["class"]])
        if r["alert"] and i > 0 and rows[i - 1]["alert"]:
            report["alerts"][-1][1] = end
        elif r["alert"]:
            report["alerts"].append([start, end, r["class"]])  # the class at the start of the alert
    report["seconds"] = rows[-1]["time"] - t0
    return report


class AlertBook:
    """The alerts of a fleet session. An alert stays open until the supervisor marks it as handled.
    The response time is the clock time from the start of the alert to the mark."""

    def __init__(self):
        self.alerts = []

    def add(self, driver, index, code, video_seconds, clock):
        """A new open alert. `index` is the number of the alert in the trip report of the driver."""
        self.alerts.append({"id": len(self.alerts), "driver": driver, "index": index, "class": code,
                            "video_seconds": video_seconds, "start": clock, "handled": None, "response": None})
        return self.alerts[-1]

    def handle(self, alert_id, clock):
        """Mark an open alert as handled. Returns the alert, or None for an unknown or handled alert."""
        if not 0 <= alert_id < len(self.alerts) or self.alerts[alert_id]["handled"] is not None:
            return None
        a = self.alerts[alert_id]
        a["handled"], a["response"] = clock, clock - a["start"]
        return a


# The experiments of docs/PLAN.md section 8 for the model panel of the fleet monitor. Each row names the
# config of a `_folds.json` file in results/development. The texts are labels only. Every number comes from a file.
EXPERIMENTS = [
    ("B0", "Baseline", "The R1 recipe on the 3 development folds.", [("b0", "DeiT-III Base, R1 recipe")]),
    ("E1", "Model size", "Which model fits live use?",
     [("e1_mobilenetv3_large", "MobileNetV3-Large"), ("e1_efficientnet_b0", "EfficientNet-B0"),
      ("e1_resnet50", "ResNet-50"), ("e1_deit3_small", "DeiT-III Small"), ("e1_deit3_base", "DeiT-III Base")]),
    ("E2", "Start weights", "Do ImageNet weights help?",
     [("e1_deit3_small", "DeiT-III Small, ImageNet"), ("e2_deit3_small_random", "DeiT-III Small, random"),
      ("e1_mobilenetv3_large", "MobileNetV3-Large, ImageNet"),
      ("e2_mobilenetv3_large_random", "MobileNetV3-Large, random")]),
    ("E3", "Augmentation", "Does augmentation help? Does the flip hurt?",
     [("e3_deit3_small_noaug", "No augmentation"), ("e1_deit3_small", "Paper set"),
      ("e3_deit3_small_noflip", "Paper set, no flip")]),
    ("E4", "Learning rate", "How much does the learning rate change the score?",
     [("e4_deit3_small_lr1e-4", "0.0001"), ("e3_deit3_small_noflip", "0.0003"), ("e4_deit3_small_lr9e-4", "0.0009")]),
    ("E5", "Training drivers", "How many training drivers does the model need?",
     [("e5_deit3_small_4drivers", "4 drivers"), ("e5_deit3_small_8drivers", "8 drivers"),
      ("e3_deit3_small_noflip", "12 drivers")]),
]
SELECTED = "e3_deit3_small_noflip"  # decision D19: the recipe of the final model
FINAL = "final_deit3_small_noflip"


def model_summary(root="results"):
    """The model panel of the fleet monitor: the final model, its test scores, its cost, R1, and the mean
    validation scores of each experiment. It reads the saved result files only."""
    import csv
    import json
    from pathlib import Path

    root = Path(root)

    def read(path):
        return json.loads((root / path).read_text(encoding="utf-8"))

    cpu_fps = {r["config"]: r["frames_per_second"] for r in read("development/speed_laptop.json")["rows"]
               if r["device"] == "cpu"}
    experiments = []
    for code, title, question, rows in EXPERIMENTS:
        out = []
        for config, label in rows:
            mean = read(f"development/{config}_folds.json")["mean"]
            out.append({"config": config, "label": label, "macro_f1": mean["val_macro_f1"],
                        "accuracy": mean["val_accuracy"], "cpu_fps": cpu_fps.get(config),
                        "selected": config == SELECTED})
        experiments.append({"id": code, "title": title, "question": question, "rows": out})
    with open(root / f"final/{FINAL}/history.csv", newline="", encoding="utf-8") as f:
        train_seconds = sum(float(r["epoch_seconds"]) for r in csv.DictReader(f))
    speed = {r["device"]: r for r in read("final/speed_laptop.json")["rows"]}
    return {"config": read(f"final/{FINAL}/config.json"), "test": read(f"final/{FINAL}_test_metrics.json"),
            "r1_test": read("replication/r1_vit_s42_test_metrics.json"), "speed": speed,
            "speed_gpu_name": read("final/speed_laptop.json")["environment"]["gpu"],
            "train_seconds": train_seconds, "experiments": experiments}
