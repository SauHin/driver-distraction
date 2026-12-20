"""Metrics of docs/PLAN.md section 5, from a confusion matrix."""
import numpy as np


def confusion(targets, preds, n=10):
    m = np.zeros((n, n), dtype=np.int64)
    np.add.at(m, (np.asarray(targets), np.asarray(preds)), 1)
    return m


def scores(m):
    """Accuracy, class-mean accuracy, and macro F1. A class with no images is left out of
    the class mean. A class with no images and no predictions is left out of macro F1."""
    m = np.asarray(m, dtype=np.float64)
    tp = np.diag(m)
    true_n, pred_n = m.sum(axis=1), m.sum(axis=0)
    has = true_n > 0
    recall = tp[has] / true_n[has]
    seen = (true_n + pred_n) > 0
    f1 = 2 * tp[seen] / (true_n[seen] + pred_n[seen])
    return {"accuracy": float(tp.sum() / m.sum()),
            "class_mean_accuracy": float(recall.mean()),
            "macro_f1": float(f1.mean())}


def class_scores(m):
    """Precision, recall, and F1 of each class. A class with no predictions has precision 0."""
    m = np.asarray(m, dtype=np.float64)
    tp, true_n, pred_n = np.diag(m), m.sum(axis=1), m.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred_n > 0, tp / pred_n, 0.0)
        recall = np.where(true_n > 0, tp / true_n, 0.0)
        f1 = np.where(true_n + pred_n > 0, 2 * tp / (true_n + pred_n), 0.0)
    return [{"precision": float(p), "recall": float(r), "f1": float(f)}
            for p, r, f in zip(precision, recall, f1)]


def bootstrap_accuracy(accuracy, images, reps=10000, seed=0, level=0.95):
    """A percentile interval of the pooled accuracy over drivers. Each repeat draws the drivers
    with replacement and pools their correct images. `accuracy` and `images` hold one value per driver."""
    acc, n = np.asarray(accuracy, dtype=np.float64), np.asarray(images, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, len(acc), (reps, len(acc)))
    pooled = (acc[idx] * n[idx]).sum(axis=1) / n[idx].sum(axis=1)
    lo, hi = np.quantile(pooled, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def paired_bootstrap_difference(acc_a, acc_b, images, reps=10000, seed=0, level=0.95):
    """A paired bootstrap of the pooled accuracy of model A minus model B on the same drivers.
    Each repeat draws one set of drivers with replacement and scores both models on it.
    Returns the difference with no draw, the interval, and the share of repeats where A is higher."""
    a, b = np.asarray(acc_a, dtype=np.float64), np.asarray(acc_b, dtype=np.float64)
    n = np.asarray(images, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, len(n), (reps, len(n)))
    diff = ((a[idx] - b[idx]) * n[idx]).sum(axis=1) / n[idx].sum(axis=1)
    lo, hi = np.quantile(diff, [(1 - level) / 2, (1 + level) / 2])
    return {"difference": float(((a - b) * n).sum() / n.sum()), "interval_low": float(lo),
            "interval_high": float(hi), "share_a_higher": float((diff > 0).mean())}


def binary_scores(m):
    """Precision, recall, and F1 of the status "distracted": classes c1 to c9 against c0.
    A distracted image with the wrong distracted class still has the correct status."""
    m = np.asarray(m, dtype=np.float64)
    tp, fp, fn = m[1:, 1:].sum(), m[0, 1:].sum(), m[1:, 0].sum()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"distracted_precision": float(precision), "distracted_recall": float(recall),
            "distracted_f1": float(f1)}


def live_scores(times, truth, alerts, safe="c0"):
    """Live scores of docs/PLAN.md section 5 on one continuous video, from the log of the app.
    A false alarm is an alert that starts in a frame of safe driving. An event is one run of
    frames with a distracted true class. Its delay is the time from its first frame to its first alert."""
    t = np.asarray(times, dtype=np.float64)
    is_safe = np.asarray([c == safe for c in truth])
    on = np.asarray(alerts, dtype=bool)
    dt = np.append(np.diff(t), 0.0)  # the time of each frame, up to the next frame
    safe_minutes = float(dt[is_safe].sum() / 60)
    starts = on & ~np.append(False, on[:-1])
    false_alarms = int((starts & is_safe).sum())
    delays, missed, i = [], 0, 0
    while i < len(t):
        if is_safe[i]:
            i += 1
            continue
        j = i
        while j < len(t) and not is_safe[j]:
            j += 1
        hit = np.flatnonzero(on[i:j])
        if len(hit):
            delays.append(float(t[i + hit[0]] - t[i]))
        else:
            missed += 1
        i = j
    return {"safe_minutes": safe_minutes, "false_alarms": false_alarms,
            "false_alarms_per_minute": false_alarms / safe_minutes if safe_minutes else None,
            "events": len(delays) + missed, "missed_events": missed,
            "mean_alert_delay_seconds": float(np.mean(delays)) if delays else None,
            "alert_delays_seconds": delays}
