"""Fleet monitor with a trip report (decision D27). A local web page shows a video wall of all drivers.
An alert stays open until the supervisor marks it as handled. A click on a driver opens the detail page.
With no source, the monitor plays the demo videos of the 8 test drivers with the final model (decision D23).
A demonstration only. It is not a safety system for the road (docs/PLAN.md section 10)."""
import argparse
import csv
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import torch

from ddd.data import CODES, eval_transform
from ddd.fleet import AlertBook, model_summary, trip_report
from ddd.live import HAND_SWAP, NAMES, Smoother, demo_run, load_model, prepare, true_class
from ddd.splits import load_split
from live import DEMO, FINAL_RUN, frames  # app/live.py

PAGE = Path(__file__).with_name("fleet.html")
LOG_COLUMNS = ["time", "frame", "class", "name", "score", "distracted", "alert", "fps", "true"] + CODES
ALERT_COLUMNS = ["id", "driver", "index", "class", "video_seconds", "start", "handled", "response"]


def read_truth(path):
    """(start second, class) of each action, from a truth file of make_demo_video.py or a label file of
    label_video.py. None if the file does not exist."""
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return [(float(r["start_seconds"]), r["class"]) for r in csv.DictReader(f)]


def make_sources(args, split):
    """One dict for each source. A driver code plays its demo video with its true classes.
    A camera number, a stream address, or a video file uses the final model or `--run`.
    "NAME=SOURCE" gives a source a short name. The demo videos of the test drivers come first, unless `--no-demo`."""
    demo = [] if args.no_demo else [v.stem for v in sorted(DEMO.glob("p*.mp4")) if demo_run(split, v.stem) == FINAL_RUN]
    out = {}
    for src in demo + args.sources:
        name, _, src = src.partition("=") if "=" in src else ("", "", src)
        # The empty state before the first trip, while the models load. start_trip resets it for each trip.
        s = {"source": src, "truth": None, "mirror": False, "run": args.run or FINAL_RUN, "realtime": False, "rows": [],
             "frame": None, "mean": None, "done": False, "error": None, "events": 0}
        if (DEMO / f"{src}.mp4").exists():
            s["truth"] = read_truth(DEMO / f"{src}_truth.csv")
            s["source"], s["run"] = str(DEMO / f"{src}.mp4"), demo_run(split, src, FINAL_RUN)
            name = name or src
        else:
            s["mirror"] = args.mirror  # decision D21 is for own cameras, not for the StateFarm videos
            if Path(src).is_file():
                # An own recording plays at its real speed. The worker skips the frames between two ticks.
                s["realtime"], s["truth"] = True, read_truth(Path(src).with_name(f"{Path(src).stem}_labels.csv"))
            name = name or (f"camera{src}" if src.isdigit() else Path(src).stem)
        s["name"] = name
        out[name] = s
    return out


class Fleet:
    """The shared state of the worker thread and the web server."""

    def __init__(self, sources):
        self.sources, self.session, self.trip = sources, None, 0
        self.lock, self.book, self.replay = threading.Lock(), AlertBook(), threading.Event()

    def start_trip(self, args):
        """Start all sources from the beginning, with a new session folder for the logs and the alerts."""
        with self.lock:
            self.trip += 1
            self.session = Path(f"runs/fleet/{time.strftime('%Y%m%dT%H%M%S')}")
            self.session.mkdir(parents=True, exist_ok=True)
            self.book = AlertBook()
            for s in self.sources.values():
                s.update(rows=[], frame=None, mean=None, done=False, error=None, events=0, start=time.perf_counter(),
                         frames=frames(s["source"]), smoother=Smoother(args.window, args.alert_seconds))
                # line buffering: the log stays complete when ctrl+c stops the server and this thread
                s["log"] = open(self.session / f"{s['name']}.csv", "w", newline="", encoding="utf-8", buffering=1)
                s["writer"] = csv.writer(s["log"])
                s["writer"].writerow(LOG_COLUMNS)
        print(f"trip {self.trip}: logs in {self.session}")

    def save_alerts(self):
        """Write all alerts to alerts.csv of the session. Call it with the lock."""
        with open(self.session / "alerts.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ALERT_COLUMNS)
            w.writeheader()
            w.writerows(self.book.alerts)

    def run(self, args):
        """Read one frame of each source, score the frames of each model in one batch, and update each driver.
        Then wait until `--frame-seconds` passed. The alert uses the time of each source, as in app/live.py."""
        device = torch.device(args.device)
        models = {}
        for run in {s["run"] for s in self.sources.values()}:
            model, cfg = load_model(run, device)
            models[run] = model, eval_transform(cfg.get("input_size", 224))
        while True:
            self.replay.clear()
            self.start_trip(args)
            try:
                self.run_trip(args, device, models)
            finally:
                for s in self.sources.values():
                    s["log"].close()
            self.replay.wait()  # the button "Replay" of the page

    def run_trip(self, args, device, models):
        """Run until all sources end or the page asks for a replay."""
        while not all(s["done"] for s in self.sources.values()) and not self.replay.is_set():
            tick = time.perf_counter()
            batch = {}
            for s in self.sources.values():
                if s["done"]:
                    continue
                try:
                    frame, t = next(s["frames"])
                    while s["realtime"] and t < tick - s["start"]:
                        frame, t = next(s["frames"])
                    batch.setdefault(s["run"], []).append((s, frame, t))
                except (StopIteration, SystemExit) as e:  # the end of a video, or a source that does not open
                    s["done"], s["error"] = True, str(e) or None
            n = sum(len(v) for v in batch.values())
            for run, items in batch.items():
                model, tf = models[run]
                x = torch.stack([prepare(frame, tf, s["mirror"]) for s, frame, _ in items]).to(device)
                with torch.inference_mode():
                    scores = torch.softmax(model(x), 1).cpu().numpy()
                fps = n / (time.perf_counter() - tick)  # frames of all drivers per second, model and reads only
                for (s, frame, t), p in zip(items, scores):
                    self.update(s, frame, t, p[HAND_SWAP] if s["mirror"] else p, fps)
            time.sleep(max(0.0, args.frame_seconds - (time.perf_counter() - tick)))

    def update(self, s, frame, t, scores, fps):
        mean, k, distracted, alert = s["smoother"].update(scores, t)
        truth = true_class(s["truth"], t) if s["truth"] else None
        rows = s["rows"]
        new_alert = alert and not (rows and rows[-1]["alert"])
        if new_alert:
            cv2.imwrite(str(self.session / f"{s['name']}_alert{s['events']}.jpg"), frame)
        s["writer"].writerow([f"{t:.3f}", len(rows), CODES[k], NAMES[k], f"{mean[k]:.4f}", int(distracted),
                              int(alert), f"{fps:.2f}", truth or ""] + [f"{v:.4f}" for v in mean])
        jpg = cv2.imencode(".jpg", frame)[1].tobytes()
        with self.lock:
            rows.append({"time": t, "class": CODES[k], "distracted": distracted, "alert": alert,
                         "score": float(mean[k]), "truth": truth, "fps": fps})
            s["frame"], s["mean"] = jpg, [round(float(v), 4) for v in mean]
            if new_alert:
                self.book.add(s["name"], s["events"], CODES[k], round(t, 3), time.time())
                s["events"] += 1
                self.save_alerts()

    def state(self):
        """The live state of each driver and all alerts, for the page."""
        drivers = []
        with self.lock:
            for name, s in self.sources.items():
                last = s["rows"][-1] if s["rows"] else None
                rep = trip_report(s["rows"])
                drivers.append({"name": name, "done": s["done"], "error": s["error"],
                                "class": last and last["class"], "score": last and last["score"],
                                "distracted": bool(last and last["distracted"]), "alert": bool(last and last["alert"]),
                                "truth": last and last["truth"], "fps": last and last["fps"], "mean": s["mean"],
                                "seconds": rep["seconds"], "distracted_seconds": rep["distracted_seconds"]})
            alerts = [dict(a) for a in self.book.alerts]
        return {"drivers": drivers, "alerts": alerts, "names": NAMES, "now": time.time(), "trip": self.trip}

    def handle(self, alert_id):
        with self.lock:
            a = self.book.handle(alert_id, time.time())
            if a:
                self.save_alerts()
            return dict(a) if a else None


def handler(fleet, port):
    origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind, code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parts = self.path.split("?")[0].strip("/").split("/")
            name = parts[1] if len(parts) > 1 else None
            if parts == [""]:
                return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if parts == ["api", "state"]:
                return self.send(json.dumps(fleet.state()).encode(), "application/json")
            if parts == ["api", "model"]:
                return self.send(json.dumps(model_summary()).encode(), "application/json")
            if name not in fleet.sources:  # only names of this session, so a path never leaves the session folder
                return self.send(b"not found", "text/plain", 404)
            s = fleet.sources[name]
            if parts[0] == "frame" and s["frame"]:
                return self.send(s["frame"], "image/jpeg")
            if parts[0] == "report":
                with fleet.lock:
                    rep = trip_report(s["rows"])
                return self.send(json.dumps(rep).encode(), "application/json")
            if parts[0] == "alert" and len(parts) == 3 and parts[2].isdigit():
                path = fleet.session / f"{name}_alert{int(parts[2])}.jpg"
                if path.exists():
                    return self.send(path.read_bytes(), "image/jpeg")
            self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            # Another web site in the same browser can send a POST to 127.0.0.1. The Origin header stops it.
            if self.headers.get("Origin") not in origins:
                return self.send(b"forbidden", "text/plain", 403)
            parts = self.path.strip("/").split("/")
            if len(parts) == 4 and parts[:2] == ["api", "alerts"] and parts[2].isdigit() and parts[3] == "handle":
                a = fleet.handle(int(parts[2]))
                return self.send(json.dumps(a).encode(), "application/json", 200 if a else 409)
            if parts == ["api", "replay"]:
                fleet.replay.set()
                return self.send(b"{}", "application/json")
            self.send(b"not found", "text/plain", 404)

        def log_message(self, *args):  # no line for each request of the page
            pass

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="*",
                   help="driver codes of data/demo (for example p002), camera numbers, stream addresses, or video files "
                        "(default: the demo videos of the test drivers)")
    p.add_argument("--run", default=None, help=f"model for cameras and video files (default: {FINAL_RUN})")
    p.add_argument("--frame-seconds", type=float, default=0.5,
                   help="seconds between two frames of each source (default: 0.5, as app/live.py --driver)")
    p.add_argument("--window", type=int, default=5, help="number of frames in the mean of the class scores")
    p.add_argument("--alert-seconds", type=float, default=2.0, help="seconds of a distracted status before the alert")
    p.add_argument("--mirror", action="store_true",
                   help="right-hand-drive car: flip the frames of cameras and video files (decision D21)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-demo", action="store_true", help="no demo videos of the test drivers, only the given sources")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()

    fleet = Fleet(make_sources(a, load_split("splits/statefarm_v2.json")))
    # 127.0.0.1 only: the page shows the camera images, so it stays on this laptop.
    # The server opens first, so a port in use stops the program before it makes a session folder.
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(fleet, a.port))
    threading.Thread(target=fleet.run, args=(a,), daemon=True).start()
    print(f"fleet monitor: http://127.0.0.1:{a.port}   press ctrl+c to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
