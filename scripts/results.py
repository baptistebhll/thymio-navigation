"""Recompute the numbers of the README from the files in data/ (no robot, no camera needed; about 10 s).

    python scripts/results.py

- Camera accuracy: the taped points of data/vision/accuracy.csv (report 2.8).
- Camera hidden: the longest hidden window of the runs of the test arena (report 5.8).
- Consistency of the filter: share of the errors within 3 sigma while the camera is hidden (report 5.9 and 5.10).
- Rate of the main loop: the logs of main.py (report 8.2).
"""
import csv
import glob
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import tune_filter as tf  # noqa: E402
from src.filtering import load_calibration, wrap_angle  # noqa: E402
from src.filtering import tracker as tracker_module  # noqa: E402
from src.filtering.demo import _errors, load_log, replay  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
TUNING_RUNS = sorted(glob.glob(os.path.join(DATA, "tracker_logs", "run_*.csv")))      # test arena, 18 November
FINAL_RUNS = sorted(glob.glob(os.path.join(DATA, "tracker_logs", "fsm_*.csv")))       # final arena, main.py
MIN_HIDDEN_S = 5.0                 # shorter losses of the camera are not counted as "hidden"


def camera_accuracy():
    """Vision - tape at the two taped points. At the second one the mean of the 30 readings still contains one
    reading of the first point, taken before the marker was moved: it is removed (report 2.8)."""
    print("Camera accuracy (goal marker at taped points, final arena)")
    with open(os.path.join(DATA, "vision", "accuracy.csv")) as fp:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fp)]
    tape = np.array([(r["tape_x"], r["tape_y"]) for r in rows])
    vision = np.array([(r["vision_x"], r["vision_y"]) for r in rows])
    corrected = (30 * vision[1] - vision[0]) / 29
    print(f"  near corner 0: {np.hypot(*(vision[0] - tape[0])):.1f} mm")
    print(f"  near corner 2: {np.hypot(*(corrected - tape[1])):.1f} mm "
          f"({np.hypot(*(vision[1] - tape[1])):.1f} mm with the stale reading)")


def longest_hidden_window(log):
    """(first row, last row) of the longest stretch without the camera, or None if it is shorter than MIN_HIDDEN_S."""
    hidden = (log["camera_hidden"] == 1) | np.isnan(log["cam_x"])
    edges = np.flatnonzero(np.diff(np.r_[0, hidden.astype(int), 0]))
    windows = [(a, b - 1) for a, b in zip(edges[::2], edges[1::2])]
    a, b = max(windows, key=lambda w: log["time"][w[1]] - log["time"][w[0]], default=(0, 0))
    return (a, b) if log["time"][b] - log["time"][a] >= MIN_HIDDEN_S else None


def camera_hidden():
    print("\nCamera hidden (test arena): error of the filter at the end of the hidden window")
    for path in TUNING_RUNS:
        log = load_log(path)
        window = longest_hidden_window(log)
        if window is None:
            continue
        a, b = window
        r = replay(log)
        rows = np.arange(a, b + 1)
        if np.isnan(r.camera[rows, 0]).all():            # hidden by hand: the first pose after is the reference
            back = next(i for i in range(b + 1, len(r.time)) if r.given[i])
            _, error, std = _errors(r, [back])
        else:                                            # hidden from the filter only: the camera is still recorded
            _, error, std = _errors(r, rows)
        odometry = r.odometry[rows]
        drove = np.sum(np.hypot(*np.diff(odometry[:, :2], axis=0).T))
        turned = np.degrees(np.sum(np.abs(wrap_angle(np.diff(odometry[:, 2])))))
        print(f"  {log['name']}: {log['time'][b] - log['time'][a]:4.1f} s, {drove:3.0f} mm, {turned:3.0f} deg -> "
              f"{np.hypot(*error[-1, :2]):2.0f} mm, at most {np.max(np.abs(error[-1]) / std[-1]):.1f} sigma")


def consistency():
    print("\nConsistency of the filter (camera hidden 6 s every 15 s)")
    calib = load_calibration(robot="baptiste")
    for name, paths, by_place in (("6 runs used to tune the filter", TUNING_RUNS, False),
                                  ("final arena, not used to tune", FINAL_RUNS, True)):
        logs = [d for d in map(tf.load_log, paths) if tf.frozen_speeds_s(d) <= 10.0]
        masks = [tf.hidden_mask(d, 15.0, 6.0) for d in logs]
        args = SimpleNamespace(camera_by_place=by_place, camera_std=(5.0, 3.0),
                               camera_delay=tracker_module.CAMERA_EXTRA_DELAY)
        s, events, _ = tf.evaluate(logs, masks, calib, args, (1, 1, 1), tracker_module.MIN_STD, None)
        minutes = sum(d["t"][-1] - d["t"][0] for d in logs) / 60
        print(f"  {name}: {len(logs)} runs, {minutes:.0f} min; within 3 sigma (x / y / theta) "
              f"{s['in3'][0]:.0f} / {s['in3'][1]:.0f} / {s['in3'][2]:.0f} %; rms error {s['err'][0]:.0f} mm, "
              f"{s['err'][1]:.0f} mm, {np.degrees(s['err'][2]):.1f} deg; restarts {events['reset']}")


def loop_rate():
    logs = [d for d in map(load_log, FINAL_RUNS) if tf.frozen_speeds_s(d) <= 10.0]
    hz = np.array([(len(d["t"]) - 1) / d["time"][-1] for d in logs])
    print(f"\nMain loop, {len(hz)} runs: median {np.median(hz):.1f} Hz, from {hz.min():.1f} to {hz.max():.1f} Hz")


if __name__ == "__main__":
    camera_accuracy()
    camera_hidden()
    consistency()
    loop_rate()
