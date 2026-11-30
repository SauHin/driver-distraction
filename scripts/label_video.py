"""Label tool for an own recording. It plays the video and writes the label file of
docs/recording/GUIDE.md: one row with start_seconds, end_seconds, and class for each action.

Keys:
  space          play and pause
  left, right    1 second back or forward (also a and d)
  , and .        1 frame back or forward
  0 to 9         an action of class c0 to c9 starts at this frame
  x              delete the start of the action at this frame
  s              save
  q              save and stop (closing the window also saves)

Label the real hand of the person. The tool shows the video as it is, with no flip."""
import argparse
import csv
from pathlib import Path

import cv2

from ddd.data import CODES
from ddd.live import NAMES, label_rows, remove_label, set_label, true_class

WINDOW = "Label tool (space play, 0-9 class, x delete, q save and stop)"
# One BGR color for each class on the time bar. c0 is green, the distracted classes are other colors.
COLORS = [(0, 170, 0), (0, 0, 220), (0, 120, 255), (200, 0, 200), (255, 0, 120), (255, 160, 0),
          (0, 220, 220), (140, 70, 0), (180, 180, 255), (120, 120, 120)]
LEFT, RIGHT = (2424832, 65361), (2555904, 65363)  # arrow key codes of waitKeyEx on Windows and Linux


def read_labels(path):
    with open(path, newline="", encoding="utf-8") as f:
        return sorted((float(r["start_seconds"]), r["class"]) for r in csv.DictReader(f))


def write_labels(path, schedule, end):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["start_seconds", "end_seconds", "class"])
        for s, e, c in label_rows(schedule, end):
            w.writerow([f"{s:.3f}", f"{e:.3f}", c])


def draw(frame, t, end, schedule, playing, note):
    out = frame.copy()
    h, w = out.shape[:2]
    cur = true_class(schedule, t) if schedule else None
    cv2.rectangle(out, (0, 0), (w, 40), (0, 0, 0), -1)
    label = f"{cur} {NAMES[CODES.index(cur)]}" if cur else "no label"
    cv2.putText(out, f"{t:7.2f} / {end:.2f} s   {'PLAY ' if playing else 'PAUSE'}   label: {label}   {note}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    x0 = w - 300
    cv2.rectangle(out, (x0, 46), (w, 46 + 22 * 10 + 8), (0, 0, 0), -1)
    for i, code in enumerate(CODES):
        y = 64 + 22 * i
        cv2.rectangle(out, (x0 + 6, y - 12), (x0 + 20, y + 2), COLORS[i], -1)
        cv2.putText(out, f"{i}  {code} {NAMES[i]}", (x0 + 28, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)
    # The time bar: one color for each action, and a white line at this frame.
    y0 = h - 30
    cv2.rectangle(out, (0, y0), (w, h), (40, 40, 40), -1)
    for s, e, c in label_rows(schedule, end):
        cv2.rectangle(out, (int(w * s / end), y0), (int(w * e / end), h), COLORS[CODES.index(c)], -1)
    cv2.line(out, (int(w * t / end), y0 - 6), (int(w * t / end), h), (255, 255, 255), 2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", default=None, help="label file (default: <video name>_labels.csv next to the video)")
    a = p.parse_args()
    video = Path(a.video)
    out = Path(a.out) if a.out else video.with_name(f"{video.stem}_labels.csv")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n / fps
    schedule = read_labels(out) if out.exists() else []  # go on with an earlier label file

    def frame_at(k):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, f = cap.read()
        return f if ok else None

    step = {ord("a"): -round(fps), ord("d"): round(fps), ord(","): -1, ord("."): 1,
            **{k: -round(fps) for k in LEFT}, **{k: round(fps) for k in RIGHT}}
    i, playing, note = 0, False, f"labels: {out.name}"
    frame = frame_at(0)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    while True:
        t = i / fps  # the same time as app/live.py gives a frame of a video file
        cv2.imshow(WINDOW, draw(frame, t, end, schedule, playing, note))
        key = cv2.waitKeyEx(max(1, int(1000 / fps)) if playing else 50)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == -1:
            if playing:
                f = cap.read()[1]
                if f is None:
                    playing = False
                else:
                    i, frame = i + 1, f
            continue
        if key == ord(" "):
            playing = not playing
        elif key in step:
            i = min(max(0, i + step[key]), n - 1)
            f = frame_at(i)
            frame = f if f is not None else frame
        elif ord("0") <= key <= ord("9"):
            schedule = set_label(schedule, t, CODES[key - ord("0")])
            note = "not saved"
        elif key == ord("x"):
            schedule = remove_label(schedule, t)
            note = "not saved"
        elif key == ord("s"):
            write_labels(out, schedule, end)
            note = "saved"
        elif key == ord("q"):
            break
    if schedule or out.exists():
        write_labels(out, schedule, end)
    cap.release()
    cv2.destroyAllWindows()
    print(f"labels: {out}")
    for s, e, c in label_rows(schedule, end):
        print(f"{s:8.2f} {e:8.2f}  {c} {NAMES[CODES.index(c)]}")


if __name__ == "__main__":
    main()
