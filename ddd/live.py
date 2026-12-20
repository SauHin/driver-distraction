"""Live prediction for the application of docs/PLAN.md section 10. A frame goes through the
steps of `eval_transform`. The class scores are smoothed over the last frames."""
import bisect
import collections
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ddd.data import CODES
from ddd.models import create

# The class names of docs/PLAN.md section 3.4, in the order of the StateFarm codes c0 to c9.
NAMES = ["safe driving", "texting, right hand", "phone call, right hand", "texting, left hand",
         "phone call, left hand", "radio", "drinking", "reaching behind", "hair and makeup",
         "talking to passenger"]


# Decision D21: in a right-hand-drive car, the app flips each frame. A flip turns the right hand of the
# driver into a left hand in the image, so the scores of c1 and c3, and of c2 and c4, change places.
HAND_SWAP = [0, 3, 4, 1, 2, 5, 6, 7, 8, 9]


def prepare(frame_bgr, tf, mirror=False):
    """An OpenCV frame (BGR, uint8) to the input of the model. OpenCV gives BGR, the model takes RGB.
    `mirror` flips the frame left to right first (decision D21)."""
    rgb = frame_bgr[:, ::-1, ::-1] if mirror else frame_bgr[:, :, ::-1]
    return tf(Image.fromarray(np.ascontiguousarray(rgb)))


def load_model(run_dir, device):
    """The model of the last checkpoint of a run folder, and the config of the run."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    ck = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
    model = create({**cfg, "weights": None})  # the checkpoint holds all weights
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg


@torch.inference_mode()
def class_scores(model, x, device):
    """The softmax scores of the 10 classes for one prepared frame."""
    return torch.softmax(model(x.unsqueeze(0).to(device)), 1)[0].cpu().numpy()


def score_image(data, model, tf, device, mirror=False):
    """The class scores of an encoded image (JPEG or PNG bytes), for the page "Try the model".
    None if the bytes are not an image. With `mirror`, the scores of the hand classes change places."""
    import cv2  # only the app needs OpenCV

    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None
    p = class_scores(model, prepare(frame, tf, mirror), device)
    return p[HAND_SWAP] if mirror else p


class Smoother:
    """The mean class scores of the last `window` frames. The alert starts when the smoothed
    status stays "distracted" for `alert_seconds`."""

    def __init__(self, window=5, alert_seconds=2.0):
        self.scores = collections.deque(maxlen=window)
        self.alert_seconds = alert_seconds
        self.since = None

    def update(self, scores, now):
        """(mean scores, class index, distracted, alert) after the scores of a frame at time `now`."""
        self.scores.append(np.asarray(scores, dtype=np.float64))
        mean = np.mean(self.scores, axis=0)
        k = int(mean.argmax())
        distracted = k != 0  # decision P3: c0 is safe, c1 to c9 are distracted
        if not distracted:
            self.since = None
        elif self.since is None:
            self.since = now
        return mean, k, distracted, distracted and now - self.since >= self.alert_seconds


def demo_rows(rows, driver, per_class):
    """Up to `per_class` label rows of each class c0 to c9 of one driver, in class order."""
    out = []
    for code in CODES:
        out += [r for r in rows if r["subject"] == driver and r["classname"] == code][:per_class]
    return out


def demo_run(split, driver, final_run="runs/final_deit3_small_noflip"):
    """The run folder of the model for the demo video of a driver. A development driver gets the fold
    model that did not train on that driver. A test driver gets the final model (decision D23)."""
    for k, fold in enumerate(split["folds"]):
        if driver in fold["val"]:
            return f"runs/e3_deit3_small_noflip_f{k}"
    return final_run


def true_class(schedule, t):
    """The class of a demo video at second `t`. `schedule` is a sorted list of (start second, class)."""
    i = bisect.bisect_right([s for s, _ in schedule], t) - 1
    return schedule[i][1] if i >= 0 else None


def _merge(schedule):
    """Drop each start that has the same class as the action before it."""
    out = []
    for s, c in sorted(schedule):
        if not out or out[-1][1] != c:
            out.append((s, c))
    return out


def set_label(schedule, t, code):
    """A new action of class `code` starts at second `t`. A start at the same time is replaced.
    The time goes down to whole milliseconds, so the frame at `t` gets the new class."""
    t = math.floor(t * 1000) / 1000
    return _merge([(s, c) for s, c in schedule if s != t] + [(t, code)])


def remove_label(schedule, t):
    """Delete the start of the action at second `t`. The action before it then goes on."""
    i = bisect.bisect_right([s for s, _ in schedule], t) - 1
    return _merge(schedule[:i] + schedule[i + 1:]) if i >= 0 else schedule


def label_rows(schedule, end):
    """(start, end, class) of each action. The last action ends at the end of the video."""
    starts = [s for s, _ in schedule[1:]] + [end]
    return [(s, e, c) for (s, c), e in zip(schedule, starts)]


class Recorder:
    """Writes the raw camera frames to an MP4 file, from one press of the record key to the next.
    The file has the frames without the overlay of the app, so the app can score it again later.
    The file has a fixed frame rate. `write` repeats or drops frames so that the video time follows
    the clock time `t`, also when the app runs slower or faster than `fps`."""

    def __init__(self, folder, fps=15.0):
        self.folder, self.fps, self.writer, self.path = Path(folder), fps, None, None

    def toggle(self, frame, t):
        """Start a new file at the clock time `t`, or close the open file.
        Returns the path of the closed file, else None."""
        import cv2  # only the app needs OpenCV

        if self.writer is not None:
            self.writer.release()
            self.writer = None
            return self.path
        self.folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%S")
        self.path, i = self.folder / f"rec_{stamp}.mp4", 1
        while self.path.exists():  # two recordings in one second
            self.path, i = self.folder / f"rec_{stamp}_{i}.mp4", i + 1
        h, w = frame.shape[:2]
        self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        if not self.writer.isOpened():
            self.writer = None
            raise RuntimeError(f"cannot write {self.path}")
        self.start, self.count = t, 0
        return None

    def write(self, frame, t):
        if self.writer is None:
            return
        while self.count < int((t - self.start) * self.fps) + 1:
            self.writer.write(frame)
            self.count += 1

    def close(self):
        return self.toggle(None, 0) if self.writer is not None else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()  # a stop with ctrl+c still closes the file, so the video stays readable
