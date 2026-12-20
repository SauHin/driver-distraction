import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from ddd.data import eval_transform  # noqa: E402
from ddd.live import HAND_SWAP, Smoother, demo_rows, demo_run, prepare, true_class  # noqa: E402


def test_prepare_equals_eval_transform_of_the_rgb_image():
    bgr = np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    tf = eval_transform(32)
    assert torch.equal(prepare(bgr, tf), tf(Image.fromarray(bgr[:, :, ::-1].copy())))
    assert not torch.equal(prepare(bgr, tf), tf(Image.fromarray(bgr)))


def _scores(k):
    s = np.zeros(10)
    s[k] = 1.0
    return s


def test_smoother_alerts_after_a_continuous_distraction():
    sm = Smoother(window=1, alert_seconds=2.0)
    assert sm.update(_scores(6), 0.0)[2:] == (True, False)
    assert sm.update(_scores(6), 1.0)[2:] == (True, False)
    assert sm.update(_scores(6), 2.0)[2:] == (True, True)
    # A safe frame resets the time of the distraction.
    assert sm.update(_scores(0), 3.0)[2:] == (False, False)
    assert sm.update(_scores(6), 4.0)[2:] == (True, False)


def test_smoother_takes_the_mean_of_the_window():
    sm = Smoother(window=3, alert_seconds=2.0)
    for k in (9, 0, 0):
        mean, k_out, _, _ = sm.update(_scores(k), 0.0)
    assert mean[0] == pytest.approx(2 / 3) and k_out == 0
    mean, k_out, _, _ = sm.update(_scores(9), 0.0)
    assert mean[9] == pytest.approx(1 / 3) and k_out == 0


def test_demo_rows_keep_the_class_order_of_one_driver():
    rows = [{"subject": d, "classname": c, "img": f"{d}_{c}_{i}"}
            for d in ("p001", "p002") for c in ("c9", "c0", "c1") for i in range(3)]
    out = demo_rows(rows, "p001", 2)
    assert [r["classname"] for r in out] == ["c0", "c0", "c1", "c1", "c9", "c9"]
    assert {r["subject"] for r in out} == {"p001"}


def test_true_class_follows_the_schedule():
    schedule = [(0.0, "c0"), (3.0, "c1"), (6.0, "c2")]
    assert [true_class(schedule, t) for t in (0.0, 2.9, 3.0, 9.0)] == ["c0", "c0", "c1", "c2"]
    assert true_class(schedule, -1.0) is None


def test_mirror_flips_the_frame_and_swaps_only_the_hand_classes():
    bgr = np.random.default_rng(1).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    tf = eval_transform(32)
    assert torch.equal(prepare(bgr, tf, mirror=True), tf(Image.fromarray(bgr[:, ::-1, ::-1].copy())))
    # The model sees "texting, right hand" in the flipped frame: the driver uses the left hand.
    assert int(_scores(1)[HAND_SWAP].argmax()) == 3
    assert int(_scores(4)[HAND_SWAP].argmax()) == 2
    assert [int(_scores(k)[HAND_SWAP].argmax()) for k in (0, 5, 6, 7, 8, 9)] == [0, 5, 6, 7, 8, 9]
    # A second swap gives the first order back.
    assert [HAND_SWAP[i] for i in HAND_SWAP] == list(range(10))


def test_demo_run_gives_a_test_driver_the_final_model():
    split = {"folds": [{"val": ["p014"]}, {"val": ["p015"]}]}
    assert demo_run(split, "p015") == "runs/e3_deit3_small_noflip_f1"
    assert demo_run(split, "p002", "runs/final") == "runs/final"


def test_recorder_follows_the_clock_between_two_toggles(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from ddd.live import Recorder

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    with Recorder(tmp_path, fps=10.0) as rec:
        rec.write(frame, 0.0)  # no file is open yet, so the recorder drops this frame
        assert rec.toggle(frame, 0.0) is None
        # A slow app: 3 frames in 1 second still give 1 second of video.
        for t in (0.0, 0.5, 0.99):
            rec.write(frame, t)
        first = rec.toggle(frame, 1.0)
        rec.toggle(frame, 1.0)
        rec.write(frame, 1.0)
    # The exit closes the second file. Two files in one second get two names.
    files = sorted(tmp_path.glob("rec_*.mp4"))
    assert len(files) == 2 and first in files
    cap = cv2.VideoCapture(str(first))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 10
    cap.release()


def test_live_scores_count_false_alarms_and_alert_delays():
    from ddd.metrics import live_scores

    times = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    truth = ["c0", "c0", "c6", "c6", "c6", "c0", "c0", "c1", "c1", "c0"]
    alerts = [0, 1, 0, 0, 1, 1, 0, 0, 0, 0]
    s = live_scores(times, truth, alerts)
    # The alert at second 1 starts in safe driving. The alert at second 4 goes on into second 5,
    # but it started in the event, so it is no false alarm.
    assert s["false_alarms"] == 1 and s["safe_minutes"] == pytest.approx(4 / 60)
    assert s["events"] == 2 and s["missed_events"] == 1
    assert s["alert_delays_seconds"] == [2.0]


def test_label_edits_merge_and_end_at_the_video_end():
    from ddd.live import label_rows, remove_label, set_label, true_class

    s = set_label([], 0.0, "c0")
    s = set_label(s, 10.0, "c1")
    s = set_label(s, 10.0, "c2")  # a start at the same time is replaced
    s = set_label(s, 15.0, "c2")  # the same class as the action before it adds no start
    s = set_label(s, 20.0, "c0")
    assert s == [(0.0, "c0"), (10.0, "c2"), (20.0, "c0")]
    t = 1 / 14.843 * 149  # a frame time: the start goes down, so this frame gets the new class
    assert true_class(set_label(s, t, "c6"), t) == "c6"
    # Delete c2: c0 goes on from 0 to the end, as one action.
    assert remove_label(s, 12.0) == [(0.0, "c0")]
    assert label_rows(s, 30.0) == [(0.0, 10.0, "c0"), (10.0, 20.0, "c2"), (20.0, 30.0, "c0")]


def test_score_image_decodes_an_image_and_swaps_the_hands_with_mirror():
    cv2 = pytest.importorskip("cv2")
    from ddd.live import score_image

    class Fixed(torch.nn.Module):  # a model that always gives class c1 the highest score
        def forward(self, x):
            return torch.tensor([[0.0, 5.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]).repeat(len(x), 1)

    jpg = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1].tobytes()
    tf, device = eval_transform(32), torch.device("cpu")
    assert score_image(jpg, Fixed(), tf, device).argmax() == 1
    assert score_image(jpg, Fixed(), tf, device, mirror=True).argmax() == 3
    assert score_image(b"not an image", Fixed(), tf, device) is None
