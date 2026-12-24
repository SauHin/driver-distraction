"""The notebooks of docs/PLAN.md section 17 train in the same way as the package `ddd`.

Each test runs the cells of one notebook on small synthetic images, up to the end of its first training run. Then `ddd`
trains with the config of the first runs. The scores of each epoch and the final weights must be equal.
With the environment variable FULL_NOTEBOOKS=1, a test runs all cells and compares all runs of the notebook. This is slow.
"""
import csv
import json
import os
import re

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")
matplotlib = pytest.importorskip("matplotlib")

from ddd import REPO_ROOT  # noqa: E402
from ddd.live import load_model  # noqa: E402
from ddd.splits import driver_subset  # noqa: E402
from ddd.train import run  # noqa: E402

FULL = os.environ.get("FULL_NOTEBOOKS") == "1"
SPLIT = REPO_ROOT / "splits" / "statefarm_v2.json"
CONFIGS = {p.stem: p for p in (REPO_ROOT / "configs").glob("*.json")}
CONFIGS["r1_vit_s42"] = CONFIGS.pop("r1_vit")
TRAINING = ["02_replikasi_r1", "03_baseline_b0", "04_e1_cnn", "05_e1_transformer", "06_e2_pretrained_weights", "07_e3_augmentasi",
            "08_e4_learning_rate", "09_e5_jumlah_driver", "10_uji_seed_flip", "10b_uji_seed_driver", "11_uji_seed_model", "12_model_final"]

# Smaller values for the test. The training steps stay the same.
CHANGES = {"EPOCHS = 20": "EPOCHS = 3", "BATCH_SIZE = 128": "BATCH_SIZE = 8", 'DEVICE = "cuda"': 'DEVICE = "cpu"',
           "num_workers=4": "num_workers=0", "persistent_workers=training": "persistent_workers=False",
           "pin_memory=True": "pin_memory=False", "torch.cuda.get_device_name(0)": '"test"'}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A StateFarm folder with the 26 drivers and 5 small images for each driver."""
    root = tmp_path_factory.mktemp("statefarm")
    split = json.loads(SPLIT.read_text())
    rng, rows = np.random.default_rng(0), []
    for n, driver in enumerate(sorted(split["dev"] + split["test"])):
        for c in range(n % 2, 10, 2):
            folder = root / "imgs" / "train" / f"c{c}"
            folder.mkdir(parents=True, exist_ok=True)
            pixels = rng.integers(0, 60, (48, 64, 3)) + 15 * c + rng.integers(0, 40, 3)
            Image.fromarray(pixels.astype(np.uint8)).save(folder / f"img_{len(rows)}.jpg")
            rows.append((driver, f"c{c}", f"img_{len(rows)}.jpg"))
    with open(root / "driver_imgs_list.csv", "w", newline="") as f:
        csv.writer(f).writerows([("subject", "classname", "img"), *rows])
    return root


@pytest.fixture(autouse=True)
def small_models(monkeypatch):
    """One transformer block in place of each DeiT-III, and a test model in place of each CNN."""
    from matplotlib import pyplot

    real = timm.create_model

    def create(name, num_classes=10, **_):
        if name.startswith("deit"):
            return real("vit_tiny_patch16_224", num_classes=num_classes, depth=1)
        return real("test_efficientnet", num_classes=num_classes)

    monkeypatch.setattr(timm, "create_model", create)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # `ddd` then uses the CPU too
    monkeypatch.setattr("ddd.train.driver_subset", lambda drivers, k, seed: driver_subset(drivers, k, 42))  # decision P36
    matplotlib.use("Agg")
    yield
    torch.use_deterministic_algorithms(False)  # the notebooks turn this on
    matplotlib.rcdefaults()
    pyplot.close("all")


def _earlier_runs(runs):
    """Small result files of all other runs, for the cells that compare with an earlier notebook."""
    names = [f"{n}{s}_f{k}" for n in CONFIGS for s in ("", "_s43", "_s44") for k in range(3)]
    history = "epoch,lr,train_loss,train_accuracy,val_loss,val_accuracy,val_class_mean_accuracy,val_macro_f1,epoch_seconds\n"
    for i, name in enumerate([*names, "r1_vit_s42"]):
        (runs / name).mkdir(parents=True)
        rows = "".join(f"{e},0.001,1.0,0.9,1.0,0.8,0.8,{0.7 + 0.001 * (i % 7)},9.0\n" for e in range(3))
        (runs / name / "history.csv").write_text(history + rows)
        table = "driver,code,image,target,prediction\n" + "".join(f"p0{i:02d},c{i},x.jpg,{i},{(i + 1) % 10}\n" for i in range(10))
        (runs / name / "predictions.csv").write_text(table)
        (runs / name / "config.json").write_text(json.dumps({"model": "deit3_small_patch16_224.fb_in1k"}))
    split = json.loads(SPLIT.read_text())
    table = "driver,code,image,target,prediction\n" + "".join(f"{d},c1,x.jpg,1,{i % 2}\n" for d in split["test"] for i in range(3))
    (runs / "r1_vit_s42" / "test_predictions.csv").write_text(table)
    (runs / "split.json").write_text(SPLIT.read_text())
    (runs / "speed_laptop.json").write_text((REPO_ROOT / "results/development/speed_laptop.json").read_text())


def _run_cells(name, data, runs):
    """Run the code cells of a notebook in one namespace. Cells for Colab only do not run."""
    book = json.loads((REPO_ROOT / "notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))
    changes = {**CHANGES, "/content/drive/MyDrive/driver-distraction/runs_notebook": runs.as_posix(),
               "/content/statefarm": data.as_posix()}
    space = {"__name__": "notebook"}
    for number, cell in enumerate(book["cells"]):
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or source.startswith("!") or "google.colab" in source:
            continue
        for old, new in changes.items():
            source = source.replace(old, new)
        exec(compile(source, f"{name}, cell {number}", "exec"), space)
        if not FULL and list(runs.glob("*/last.pt")):
            break
    return space


def _config(run_name, data):
    """The config of the first runs for a run of a notebook, with the small values of this test."""
    name = re.sub(r"_f\d$", "", run_name)
    seed = re.search(r"_s(43|44)$", name)
    cfg = json.loads(CONFIGS[re.sub(r"_s4[34]$", "", name)].read_text())
    if cfg["fold"] is not None:
        cfg["fold"] = int(run_name[-1])
    return {**cfg, "seed": int(seed[1]) if seed else cfg["seed"], "data_root": str(data), "split": str(SPLIT),
            "weights": None, "epochs": 3, "batch_size": 8, "num_workers": 0}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", TRAINING)
def test_notebook_trains_like_ddd(name, data, tmp_path):
    runs = tmp_path / "runs_notebook"
    _earlier_runs(runs)
    _run_cells(name, data, runs)
    done = sorted(p.parent for p in runs.glob("*/last.pt"))
    assert done, "the notebook trained no run"
    for new in done:
        cfg = _config(new.name, data)
        old = run(cfg, tmp_path / "ddd" / new.name)
        a, b = [list(csv.DictReader(open(p / "history.csv", newline=""))) for p in (new, old)]
        assert len(a) == len(b) == 3
        for x, y in zip(a, b):
            for key in set(x) - {"epoch_seconds"}:
                assert float(x[key]) == pytest.approx(float(y[key]), rel=1e-12), (new.name, x["epoch"], key)
        a, b = [torch.load(p / "last.pt", weights_only=False)["model"] for p in (new, old)]
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), new.name
        load_model(new, torch.device("cpu"))  # the application reads the same folder


def test_learning_rate_follows_the_scheduler_of_the_first_runs(data, tmp_path):
    """All 20 epochs of the curve, against the scheduler of timm with the step order of the paper code."""
    from timm.scheduler import CosineLRScheduler

    book = json.loads((REPO_ROOT / "notebooks" / "08_e4_learning_rate.ipynb").read_text(encoding="utf-8"))
    source = next("".join(c["source"]) for c in book["cells"] if "def learning_rate" in "".join(c["source"]))
    space = {"math": __import__("math")}
    exec(source.split("plt.figure")[0], space)
    for peak in (1e-4, 3e-4, 9e-4, 1e-3):
        opt = torch.optim.AdamW([torch.zeros(1, requires_grad=True)], lr=peak)
        sched = CosineLRScheduler(opt, t_initial=20, lr_min=0.0, warmup_t=5, warmup_lr_init=1e-6)
        for epoch in range(20):
            if epoch:
                sched.step(epoch - 1)
            assert space["learning_rate"](epoch, peak) == opt.param_groups[0]["lr"], (peak, epoch)


def test_changed_images_match_the_first_runs():
    """Notebook 12 changes the test images in the same way as `ddd.robust`."""
    from PIL import ImageEnhance, ImageFilter

    from ddd.robust import CHANGES as OLD
    from ddd.robust import change_image

    book = json.loads((REPO_ROOT / "notebooks" / "12_model_final.ipynb").read_text(encoding="utf-8"))
    source = next("".join(c["source"]) for c in book["cells"] if "def change_image" in "".join(c["source"]))
    space = {"np": np, "Image": Image, "ImageEnhance": ImageEnhance, "ImageFilter": ImageFilter}
    exec(source, space)
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8))
    for (old_kind, strengths), (kind, levels) in zip(OLD.items(), space["CHANGES"].items()):
        assert strengths == levels
        for level in levels:
            a, b = change_image(image, old_kind, level, np.random.default_rng(3)), space["change_image"](image, kind, level, 3)
            assert np.array_equal(np.asarray(a), np.asarray(b)), (kind, level)
