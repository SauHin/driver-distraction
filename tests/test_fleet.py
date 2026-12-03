import pytest

from ddd.fleet import trip_report


def _row(t, code, alert=False):
    return {"time": t, "class": code, "distracted": code != "c0", "alert": alert}


def test_trip_report_counts_the_time_of_each_class_and_each_alert():
    rows = [_row(10, "c0"), _row(11, "c0"), _row(12, "c6"), _row(13, "c6", True), _row(14, "c6", True),
            _row(15, "c0"), _row(16, "c9", True), _row(17, "c0")]
    r = trip_report(rows)
    assert r["seconds"] == 7
    assert r["class_seconds"]["c0"] == 3 and r["class_seconds"]["c6"] == 3 and r["class_seconds"]["c9"] == 1
    assert r["distracted_seconds"] == 4
    assert r["segments"] == [[0, 2, "c0"], [2, 5, "c6"], [5, 6, "c0"], [6, 7, "c9"], [7, 7, "c0"]]
    # Two separate alerts. The times start at 0.
    assert r["alerts"] == [[3, 5, "c6"], [6, 7, "c9"]]


def test_trip_report_of_no_rows():
    r = trip_report([])
    assert r["seconds"] == 0 and r["alerts"] == [] and sum(r["class_seconds"].values()) == pytest.approx(0)


def test_alert_book_records_the_response_time_one_time():
    from ddd.fleet import AlertBook

    book = AlertBook()
    a = book.add("p002", 0, "c6", 3.0, clock=100.0)
    book.add("p012", 0, "c1", 5.0, clock=101.0)
    assert book.handle(a["id"], clock=107.5)["response"] == 7.5
    assert book.handle(a["id"], clock=110.0) is None  # a second mark does not change the time
    assert book.handle(99, clock=110.0) is None
    assert [x["handled"] is None for x in book.alerts] == [False, True]


def test_model_summary_reads_the_saved_result_files():
    import json

    from ddd.fleet import model_summary

    m = model_summary()
    saved = json.load(open("results/final/final_deit3_small_noflip_test_metrics.json", encoding="utf-8"))
    assert m["test"]["macro_f1"] == saved["macro_f1"]
    rows = [r for e in m["experiments"] for r in e["rows"]]
    assert all(0 < r["macro_f1"] < 1 for r in rows)
    assert any(r["selected"] for r in rows) and m["train_seconds"] > 0
