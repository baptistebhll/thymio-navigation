"""Replay a real run of the robot from its log. No robot, no camera needed.

    python demo.py                       # a run around a cylinder: the odometry drifts, the filter does not
    python demo.py --hide-camera         # same run, camera hidden from the filter for 15 s
    python demo.py --hide-camera 50 10   # ... from t = 50 s, for 10 s
    python demo.py --kidnapping          # the robot is picked up and put down 0.5 m away
    python demo.py --gif run.gif         # write a GIF instead of opening a window

In the window: space to pause, q to quit.
"""
import argparse
import os
import sys

from src.filtering.demo import DEFAULT_LOG, REAL_KIDNAPPING_LOG, _summary_hidden
from src.replay_animation import RunAnimation

HIDE = (20.0, 15.0)            # s, default window of --hide-camera: start, duration


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hide-camera", nargs="*", type=float, metavar=("START", "DURATION"),
                        help=f"hide the camera from the filter, in seconds (default: {HIDE[0]:.0f} {HIDE[1]:.0f})")
    parser.add_argument("--kidnapping", action="store_true", help="replay the run with a real kidnapping")
    parser.add_argument("--log", help="another run: data/tracker_logs/fsm_<date>_<time>.csv, with its _map.json")
    parser.add_argument("--duration", type=float, default=12.0, help="s, length of the animation (default: 12)")
    parser.add_argument("--gif", metavar="FILE", help="write a GIF instead of opening a window")
    args = parser.parse_args(argv)
    if args.hide_camera is not None:
        if len(args.hide_camera) not in (0, 2):
            parser.error("--hide-camera takes no value, or START and DURATION")
        args.hide_camera = tuple(args.hide_camera) or HIDE
    if args.kidnapping and args.log:
        parser.error("--kidnapping and --log both choose the run: give only one")
    return args


def has_display():
    """False on a Linux machine without a screen, where OpenCV cannot open a window."""
    return not sys.platform.startswith("linux") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def summary(run):
    """What happened in the run, in words."""
    events = run.replay.event
    lines = [f"{run.log['name']}: {run.end_time - run.start_time:.0f} s, stopped {run.distance_to_goal():.0f} mm from "
             "the goal (filtered pose).",
             f"Odometry only ends {run.odometry_gap(run.end_time):.0f} mm away from the filter."]
    if "reset" in events:
        lines.append(f"The filter restarted on the camera {events.count('reset')} time(s).")
    if run.hide:
        start, duration = run.hide
        lines.append(_summary_hidden(run.replay, start, start + duration))
    return "\n".join(lines)


def main(argv=None):
    args = parse_arguments(argv)
    log = args.log or (REAL_KIDNAPPING_LOG if args.kidnapping else DEFAULT_LOG)
    run = RunAnimation(log, hide=args.hide_camera)
    print(summary(run))
    gif = args.gif
    if gif is None and not has_display():
        gif = "demo.gif"
        print("No screen found.")
    if gif is not None:
        print("Writing the GIF, a few seconds...")
        run.save_gif(gif, args.duration)
        print(f"Saved {gif}")
    else:
        run.show(args.duration)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")         # Greek letters, when the output goes to a file on Windows
    main()
