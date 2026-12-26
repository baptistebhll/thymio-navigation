"""demo.py: runs replayed from their logs and drawn, without a window.

Run from the repository root:   python -m pytest tests/test_demo.py -q
"""

import numpy as np
import pytest
from PIL import Image

import demo
from src.filtering.demo import DEFAULT_LOG, REAL_KIDNAPPING_LOG, load_log, replay
from src.replay_animation import H, W, RunAnimation

README_LOG = DEFAULT_LOG.replace("fsm_20261201_160333", "fsm_20261124_151640")        # run of docs/figures/demo.gif


def test_the_run_of_the_readme_follows_its_path_while_the_odometry_drifts():
    run = RunAnimation(README_LOG)
    assert run.distance_to_goal() < 30                                   # main.py stops within 30 mm
    assert run.odometry_gap(run.end_time) == pytest.approx(154, abs=2)   # mm, given in the README
    assert run.object_at(run.end_time) is None                           # nothing to go around in this run
    assert len(run.paths) == 1


def test_the_animation_shows_the_filter_of_the_project():
    log = load_log(DEFAULT_LOG)
    assert np.allclose(RunAnimation(DEFAULT_LOG).replay.pose, replay(log).pose, equal_nan=True)


def test_hidden_camera():
    run = RunAnimation(DEFAULT_LOG, hide=(20.0, 15.0))
    assert run.status(25.0)[0] == "Camera hidden: odometry only"
    assert run.status(10.0)[0] == run.status(40.0)[0] == "Camera + odometry"
    row = run._row(34.5)
    assert run.replay.std[row, :2].max() > 5 * run.replay.std[run._row(19.0), :2].max()        # the ellipse grows
    assert "Camera hidden 15.0 s" in demo.summary(run)


def test_kidnapping_is_shown_and_the_path_planned_again():
    run = RunAnimation(REAL_KIDNAPPING_LOG)
    texts = {run.status(t)[0] for t in np.arange(37.0, 46.0, 0.2)}
    assert {"Robot picked up by hand", "Filter restarted on the camera", "Camera + odometry"} <= texts
    assert len(run.paths) == 2 and np.allclose(run.paths[1][1][-1], run.goal)
    assert run.object_at(5.0) is None and run.object_at(14.0) is not None


@pytest.mark.parametrize("log", [README_LOG, DEFAULT_LOG, REAL_KIDNAPPING_LOG])
def test_every_part_of_a_run_can_be_drawn(log):
    run = RunAnimation(log)
    for t in np.linspace(run.start_time - 1, run.end_time + 1, 12):
        image = run.draw(t)
        assert image.shape == (H, W, 3) and image.std() > 10


def test_gif(tmp_path):
    path = tmp_path / "run.gif"
    demo.main(["--log", README_LOG, "--gif", str(path), "--duration", "1"])
    with Image.open(path) as gif:
        assert gif.size == (W, H) and gif.n_frames == 16


@pytest.mark.parametrize("argv, hide", [([], None), (["--hide-camera"], demo.HIDE), (["--hide-camera", "50", "10"], (50, 10))])
def test_arguments(argv, hide):
    assert demo.parse_arguments(argv).hide_camera == hide


@pytest.mark.parametrize("argv", [["--hide-camera", "5"], ["--kidnapping", "--log", "x.csv"]])
def test_wrong_arguments(argv):
    with pytest.raises(SystemExit):
        demo.parse_arguments(argv)
