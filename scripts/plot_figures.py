"""Figures for the report from the saved result files. Writes PNG files to results/figures/.
The figures show scores only. They hold no dataset image."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from ddd.classes import CLASSES  # noqa: E402

DEV = Path("results/development")
FINAL = Path("results/final")
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]


def data_drivers(out):
    """Images of each StateFarm driver, grouped by the part of the split: test, or validation in fold 0, 1, or 2."""
    counts = json.loads(Path("results/data_audit/statefarm.json").read_text())["images_per_driver"]
    split = json.loads(Path("splits/statefarm_v2.json").read_text())
    groups = [("test", split["test"], "#4d4d4d")] + [
        (f"validation in fold {k}", f["val"], COLORS[k]) for k, f in enumerate(split["folds"])]
    assert sorted(d for _, ds, _ in groups for d in ds) == sorted(counts), "each driver in one group"
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    ticks, names, x = [], [], 0
    for label, drivers, color in groups:
        xs = list(range(x, x + len(drivers)))
        ax.bar(xs, [counts[d] for d in drivers], color=color, label=f"{label}: {len(drivers)} drivers")
        ticks += xs
        names += drivers
        x += len(drivers) + 1  # a gap between the groups
    ax.set_xticks(ticks, names, rotation=90, fontsize=8)
    ax.set_ylim(0, 1.45 * max(counts.values()))
    ax.set(ylabel="Images", title="Images of each driver, by part of the split")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="upper center")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def history(run):
    with open(DEV / run / "history.csv", newline="", encoding="utf-8") as f:
        return [{k: float(v) for k, v in r.items() if v != ""} for r in csv.DictReader(f)]


def curves(config, title, out):
    """Training and validation accuracy and loss of the 3 folds of one config."""
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(11, 4))
    for k in range(3):
        h = history(f"{config}_f{k}")
        ep = [r["epoch"] for r in h]
        ax_acc.plot(ep, [100 * r["train_accuracy"] for r in h], "--", color=COLORS[k], label=f"fold {k} train")
        ax_acc.plot(ep, [100 * r["val_accuracy"] for r in h], "-o", ms=3, color=COLORS[k], label=f"fold {k} validation")
        ax_loss.plot(ep, [r["train_loss"] for r in h], "--", color=COLORS[k])
        ax_loss.plot(ep, [r["val_loss"] for r in h], "-o", ms=3, color=COLORS[k])
    ax_acc.set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy")
    ax_loss.set(xlabel="Epoch", ylabel="Loss", title="Loss")
    for ax in (ax_acc, ax_loss):
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_acc.legend(fontsize=8, ncol=2)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def tradeoff(out):
    """Mean validation macro F1 against the CPU speed on the laptop, for the E1 models."""
    speed = {r["config"]: r for r in json.loads((DEV / "speed_laptop.json").read_text())["rows"] if r["device"] == "cpu"}
    names = {"e1_mobilenetv3_large": "MobileNetV3-Large", "e1_efficientnet_b0": "EfficientNet-B0",
             "e1_resnet50": "ResNet-50", "e1_deit3_small": "DeiT-III Small", "e1_deit3_base": "DeiT-III Base"}
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for cfg, name in names.items():
        f1 = 100 * json.loads((DEV / f"{cfg}_folds.json").read_text())["mean"]["val_macro_f1"]
        s = speed[cfg]
        ax.scatter(s["frames_per_second"], f1, s=20 + s["weights_mb"], color="#2a78d6", alpha=0.7)
        ax.annotate(f"{name}\n{s['weights_mb']:.0f} MB", (s["frames_per_second"], f1), fontsize=8,
                    xytext=(6, -4), textcoords="offset points")
    ax.axvline(5, color="#e34948", ls=":", label="live target, 5 FPS (P8)")
    ax.set(xlabel="CPU frames per second on the laptop", ylabel="Mean validation macro F1 (%)",
           title="E1: score against speed")
    ax.set_ylim(74, 90.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def robustness(out):
    """Test macro F1 of the final model for each change and strength."""
    rows = json.loads((FINAL / "final_deit3_small_noflip_test_changes.json").read_text())["changes"]
    base = 100 * rows[0]["macro_f1"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, kind in enumerate(["brightness", "contrast", "blur", "noise", "cover"]):
        r = [x for x in rows if x["change"] == kind]
        ax.plot([0, 1, 2, 3], [base] + [100 * x["macro_f1"] for x in r], "-o", label=kind,
                color=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948"][i])
    ax.set_xticks([0, 1, 2, 3], ["none", "level 1", "level 2", "level 3"])
    ax.set(ylabel="Test macro F1 (%)", title="Final model on changed test images (P20)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def drivers(out):
    """E5: mean validation macro F1 against the number of training drivers, with the value of each fold."""
    runs = {4: "e5_deit3_small_4drivers", 8: "e5_deit3_small_8drivers", 12: "e3_deit3_small_noflip"}
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    means = []
    for n, cfg in runs.items():
        s = json.loads((DEV / f"{cfg}_folds.json").read_text())
        means.append(100 * s["mean"]["val_macro_f1"])
        for k, f in enumerate(s["folds"]):
            ax.scatter(n, 100 * f["val_macro_f1"], color=COLORS[k], s=18, label=f"fold {k}" if n == 4 else None)
    ax.plot(list(runs), means, "-o", color="#1a1a1a", label="mean of the folds")
    ax.set_xticks(list(runs))
    ax.set(xlabel="Training drivers in each fold", ylabel="Validation macro F1 (%)",
           title="E5: number of training drivers")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fold_mean(run, key):
    """The mean of one history column over the 3 folds of a config, epoch by epoch."""
    hs = [history(f"{run}_f{k}") for k in range(3)]
    assert len({len(h) for h in hs}) == 1, f"{run}: the folds have different epoch counts"
    return [100 * np.mean([h[e][key] for h in hs]) for e in range(len(hs[0]))]


def pretraining(out):
    """E2: training accuracy and validation macro F1 by epoch, mean of the 3 folds, ImageNet against random weights."""
    pairs = [("DeiT-III Small", "e1_deit3_small", "e2_deit3_small_random"),
             ("MobileNetV3-Large", "e1_mobilenetv3_large", "e2_mobilenetv3_large_random")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (name, imagenet, random) in zip(axes, pairs):
        for run, label, color in [(imagenet, "ImageNet weights", "#2a78d6"), (random, "random weights", "#e34948")]:
            train, val = fold_mean(run, "train_accuracy"), fold_mean(run, "val_macro_f1")
            ax.plot(range(len(train)), train, "--", color=color, label=f"{label}, training accuracy")
            ax.plot(range(len(val)), val, "-o", ms=3, color=color, label=f"{label}, validation macro F1")
        ax.set(xlabel="Epoch", title=name)
        ax.set_ylim(0, 102)
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel("Mean of the 3 folds (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, ncol=2, loc="lower center", frameon=False)
    fig.suptitle("E2: start weights")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fold_bars(title, items, out, chosen="e3_deit3_small_noflip"):
    """Validation macro F1 of a few runs: the mean of the 3 folds as a bar and each fold as a dot."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for x, (label, run) in enumerate(items):
        s = json.loads((DEV / f"{run}_folds.json").read_text())
        mean = 100 * s["mean"]["val_macro_f1"]
        ax.bar(x, mean, width=0.6, color="#7f8fa6" if run == chosen else "#c9d3e0")
        for k, f in enumerate(s["folds"]):
            ax.scatter(x, 100 * f["val_macro_f1"], color=COLORS[k], s=18, zorder=3, label=f"fold {k}" if x == 0 else None)
        ax.text(x, mean / 2, f"{mean:.2f}", ha="center", fontsize=11, fontweight="bold" if run == chosen else "normal")
    ax.set_xticks(range(len(items)), [label for label, _ in items])
    ax.set_ylim(0, 112)
    ax.set(ylabel="Validation macro F1 (%)", title=title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def status_errors(out):
    """The two status errors of the final model on the test drivers. Left: distracted images predicted as safe
    (a missed alert), by true class. Right: safe images predicted as distracted (a false alert), by predicted class."""
    with open(FINAL / "final_deit3_small_noflip_test_confusion.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    codes = rows[0][1:]
    m = np.array([[int(v) for v in r[1:]] for r in rows[1:]])
    safe = codes.index("c0")
    names = {code: name.replace("_", " ") for name, code, _ in CLASSES}
    others = [i for i, c in enumerate(codes) if i != safe]
    panels = [([m[i, safe] for i in others], "Distracted, predicted safe", "test images, by true class"),
              ([m[safe, i] for i in others], "Safe, predicted distracted", "test images, by predicted class")]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    y = np.arange(len(others))
    for ax, (values, title, xlabel) in zip(axes, panels):
        top = max(values)
        ax.barh(y, values, color=["#e34948" if v == top else "#2a78d6" for v in values])
        for yi, v in zip(y, values):
            ax.text(v + top * 0.01, yi, str(v), va="center", fontsize=9)
        ax.set_xlim(0, top * 1.12)
        ax.set(title=f"{title}: {sum(values)} images", xlabel=xlabel)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(y, [f"{codes[i]} {names[codes[i]]}" for i in others])
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# The development runs in the order of the figure: (experiment, label, run).
SCENARIOS = [
    ("B0", "DeiT-III Base, R1 recipe", "b0"),
    ("E1", "MobileNetV3-Large", "e1_mobilenetv3_large"),
    ("E1", "EfficientNet-B0", "e1_efficientnet_b0"),
    ("E1", "ResNet-50", "e1_resnet50"),
    ("E1", "DeiT-III Small", "e1_deit3_small"),
    ("E1", "DeiT-III Base", "e1_deit3_base"),
    ("E2", "DeiT-III Small, random weights", "e2_deit3_small_random"),
    ("E2", "MobileNetV3-Large, random weights", "e2_mobilenetv3_large_random"),
    ("E3", "no augmentation", "e3_deit3_small_noaug"),
    ("E3", "no flip (final recipe)", "e3_deit3_small_noflip"),
    ("E4", "no flip, learning rate 0.0001", "e4_deit3_small_lr1e-4"),
    ("E4", "no flip, learning rate 0.0009", "e4_deit3_small_lr9e-4"),
    ("E5", "no flip, 4 training drivers", "e5_deit3_small_4drivers"),
    ("E5", "no flip, 8 training drivers", "e5_deit3_small_8drivers"),
]


def scenarios(out):
    """Validation macro F1 of each development run: the mean of the 3 folds as a bar and each fold as a dot."""
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    for y, (group, label, run) in enumerate(SCENARIOS):
        s = json.loads((DEV / f"{run}_folds.json").read_text())
        mean = 100 * s["mean"]["val_macro_f1"]
        final = run == "e3_deit3_small_noflip"
        ax.barh(y, mean, height=0.65, color="#7f8fa6" if final else "#c9d3e0")
        for k, f in enumerate(s["folds"]):
            ax.scatter(100 * f["val_macro_f1"], y, color=COLORS[k], s=16, zorder=3, label=f"fold {k}" if y == 0 else None)
        ax.text(102, y, f"{mean:.2f}", va="center", fontsize=9, fontweight="bold" if final else "normal")
        if y and group != SCENARIOS[y - 1][0]:
            ax.axhline(y - 0.5, color="#9a9a9a", lw=0.6)
    ax.set_yticks(range(len(SCENARIOS)), [f"{g}: {label}" for g, label, _ in SCENARIOS])
    ax.invert_yaxis()
    ax.set_xlim(0, 113)
    ax.set(xlabel="Validation macro F1 (%)", title="Development runs")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def confusion(out):
    """Confusion matrices of the final recipe: the 3 validation folds together, and the test drivers.
    The color is the share of the true class. The number is the count of images. An empty cell is 0."""
    files = {"Validation drivers, 3 fold models": DEV / "e3_deit3_small_noflip_val_confusion_color.csv",
             "Test drivers, final model": FINAL / "final_deit3_small_noflip_test_confusion.csv"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, (title, path) in zip(axes, files.items()):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        codes = rows[0][1:]
        m = np.array([[int(v) for v in r[1:]] for r in rows[1:]])
        share = m / m.sum(1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i, j in zip(*np.nonzero(m)):
            ax.text(j, i, m[i, j], ha="center", va="center", fontsize=7,
                    color="white" if share[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(codes)), codes)
        ax.set_yticks(range(len(codes)), codes)
        ax.set(xlabel="Prediction", ylabel="True class", title=f"{title}, {m.sum()} images")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results/figures")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data_drivers(out / "data_drivers.png")
    curves("b0", "B0: DeiT-III Base, R1 recipe, 3 folds", out / "b0_curves.png")
    curves("e3_deit3_small_noflip", "Final recipe: DeiT-III Small, no flip, 3 folds", out / "final_recipe_curves.png")
    tradeoff(out / "e1_tradeoff.png")
    robustness(out / "robustness.png")
    drivers(out / "e5_drivers.png")
    confusion(out / "confusion.png")
    status_errors(out / "status_errors.png")
    scenarios(out / "scenarios.png")
    pretraining(out / "e2_pretraining.png")
    fold_bars("E3: augmentation, DeiT-III Small", [("no augmentation", "e3_deit3_small_noaug"),
              ("paper set", "e1_deit3_small"), ("paper set, no flip", "e3_deit3_small_noflip")], out / "e3_augmentation.png")
    fold_bars("E4: learning rate, paper set with no flip", [("0.0001", "e4_deit3_small_lr1e-4"),
              ("0.0003", "e3_deit3_small_noflip"), ("0.0009", "e4_deit3_small_lr9e-4")], out / "e4_learning_rate.png")
    print(sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
