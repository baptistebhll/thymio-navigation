"""Animation of a trial of main.py, replayed from its log (used by demo.py; no robot, no camera needed).

The log holds what the robot measured: wheel speeds, camera poses, proximity and ground sensors. The filter runs
again on it (filtering/demo.py) and the path is planned again (run_replay.py). On the map seen from above:
- the path planned at the start, and again after a kidnapping (the new paths after an avoidance are not drawn);
- the camera poses, hollow while the camera is hidden from the filter;
- the odometry only: the wheels, never corrected by the camera;
- the filter with its 2-sigma ellipse;
- the physical object the robot goes around, where its proximity sensors saw it (approximate: within a few cm).

    animation = RunAnimation(DEFAULT_LOG)
    image = animation.draw(12.0)               # BGR image of the run at t = 12 s
    animation.save_gif("run.gif", duration=10)
    animation.show(duration=10)                # window: space to pause, q to quit
"""
import cv2
import numpy as np

from .filtering.demo import load_log, replay
from .fsm.fsm import RESET_REPLAN_MM
from .local_navigation import LocalNavigator
from .local_navigation import config as local_config
from .local_navigation.sensors import PROX_MIN_READING
from .run_replay import _ellipse, load_map, planned_path

# Colours (BGR)
WHITE, INK, SOFT, FRAME = (255, 255, 255), (25, 25, 25), (102, 102, 102), (194, 194, 194)
FILTER_C, FILTER_FILL = (48, 114, 244), (198, 217, 251)          # orange
ODOMETRY_C, CAMERA_C, OBJECT_C = (224, 125, 37), (120, 150, 0), (226, 76, 106)     # blue, green, violet
OBSTACLE, GROWN = (58, 58, 58), (241, 241, 241)
CHIP = {"camera": (0, 108, 0), "none": (90, 90, 90), "alert": (60, 60, 220), "reset": (226, 76, 106)}

W, H = 800, 940                    # pixels
MARGIN, TOP = 30, 104              # left and right of the map, and above it
FONT = cv2.FONT_HERSHEY_SIMPLEX
SHIFT, SUB = 4, 16                 # drawing with 1/16 pixel precision

# Outline of the Thymio, mm from the middle of the wheel axle (x forward)
BODY = np.array([(-30, -56), (55, -56), (72, -35), (80, 0), (72, 35), (55, 56), (-30, 56)], float)
FLOOR = local_config.GROUND_THRESHOLD      # both ground sensors below it: the robot is in the air
OBJECT_GAP_S = 3.0                 # s without seeing the object: the next readings start a new estimate
OBJECT_MIN_READINGS = 3
RESTART_SHOWN_S = 3.0              # s of the run during which a restart of the filter stays written
ELLIPSE_EVERY_S = 2.0              # s between the ellipses left on the map while the camera is not used


class RunAnimation:
    """A logged trial, ready to be drawn at any time t [s]."""

    def __init__(self, log_path, hide=None, robot="baptiste"):
        """hide: (start [s], duration [s]) during which the camera is hidden from the filter, or None."""
        self.log = load_log(log_path)
        self.world, self.goal = load_map(log_path)
        self.hide = hide
        self.replay = r = replay(self.log, hide=[hide] if hide else (), robot=robot)
        self.first = int(np.argmax(~np.isnan(r.pose[:, 0])))            # row of the first camera pose
        self.start_time, self.end_time = float(r.time[self.first]), float(r.time[-1])
        self.grown = None
        self.paths = self._plan_paths()                                 # [(time, path)]
        self.object_readings = self._object_readings()                  # rows (time, x, y, weight)
        self.scale = (W - 2 * MARGIN) / self.world.width_mm
        self._background = self._draw_background()

    # ------------------------------------------------------------------ data
    def _plan_paths(self):
        """The path from the start, and from every place where the filter restarted far from its last pose."""
        r, rows = self.replay, [self.first]
        for i in range(self.first + 1, len(r.time)):
            if r.event[i] == "reset" and np.hypot(*(r.pose[i, :2] - r.pose[i - 1, :2])) > RESET_REPLAN_MM:
                rows.append(i)
        paths = []
        for i in rows:
            self.grown, _, path = planned_path(self.world, r.pose[i, :2], self.goal)
            paths.append((r.time[i], path))
        return paths

    def _object_readings(self):
        """Centre of the object seen by each front sensor, with the formula of the local navigation."""
        navigator, out = LocalNavigator(), []
        if "prox_0" not in self.log:
            return np.zeros((0, 4))
        for i in range(self.first, len(self.replay.time)):
            if self._lifted(i):
                continue
            for k in range(5):
                value = self.log[f"prox_{k}"][i]
                if value >= PROX_MIN_READING:
                    x, y = navigator.surface_point(k, value, self.replay.pose[i], local_config.OBSTACLE_RADIUS)
                    out.append((self.replay.time[i], x, y, value))
        return np.array(out, float).reshape(-1, 4)

    def object_at(self, t):
        """Centre (x, y) of the last object seen before t, averaged over the readings of that encounter, or None."""
        seen = self.object_readings[self.object_readings[:, 0] <= t]
        encounters = np.split(seen, np.flatnonzero(np.diff(seen[:, 0]) > OBJECT_GAP_S) + 1)
        for readings in reversed(encounters):
            if len(readings) >= OBJECT_MIN_READINGS:
                return np.average(readings[:, 1:3], axis=0, weights=readings[:, 3])
        return None

    def _lifted(self, i):
        return "ground_0" in self.log and max(self.log["ground_0"][i], self.log["ground_1"][i]) < FLOOR

    def _row(self, t):
        return max(self.first, int(np.searchsorted(self.replay.time, t, side="right")) - 1)

    def _pose_at(self, poses, t):
        """Pose between two iterations of the log (the robot is drawn more smoothly than it was logged)."""
        i = self._row(t)
        j = min(i + 1, len(poses) - 1)
        t0, t1 = self.replay.time[i], self.replay.time[j]
        if j == i or t <= t0 or self.replay.event[j] == "reset":
            return poses[i]
        a = (t - t0) / (t1 - t0)
        turn = (poses[j, 2] - poses[i, 2] + np.pi) % (2 * np.pi) - np.pi
        return np.array([*(poses[i, :2] + a * (poses[j, :2] - poses[i, :2])), poses[i, 2] + a * turn])

    def odometry_gap(self, t):
        """Distance [mm] between the odometry only and the filter."""
        return float(np.hypot(*(self._pose_at(self.replay.odometry, t) - self._pose_at(self.replay.pose, t))[:2]))

    def distance_to_goal(self):
        """Distance [mm] from the filtered pose to the goal at the end of the run."""
        return float(np.hypot(*(self.replay.pose[-1, :2] - np.asarray(self.goal))))

    def status(self, t):
        """(text, colour) of what the filter does at time t."""
        r, i = self.replay, self._row(t)
        if self._lifted(i):
            return "Robot picked up by hand", CHIP["alert"]
        recent = [k for k in range(self.first, i + 1) if r.event[k] == "reset" and r.time[k] > t - RESTART_SHOWN_S]
        if recent:
            return "Filter restarted on the camera", CHIP["reset"]
        if r.event[i] == "rejected":
            return "Camera pose rejected", CHIP["alert"]
        if r.event[i] == "no camera":
            if r.hidden[i]:
                return "Camera hidden: odometry only", CHIP["none"]
            around = r.event[max(self.first, i - 2):i + 3]
            if around.count("no camera") >= 3:                          # not for a single missed image
                return "Camera lost: odometry only", CHIP["none"]
        return "Camera + odometry", CHIP["camera"]

    # ------------------------------------------------------------------ drawing
    def _px(self, points):
        """mm -> pixels (float)."""
        p = np.atleast_2d(np.asarray(points, float))[:, :2]
        return np.stack([MARGIN + p[:, 0] * self.scale, TOP + (self.world.height_mm - p[:, 1]) * self.scale], axis=1)

    def _line(self, img, points, colour, width, closed=False, pixels=False):
        p = np.asarray(points, float) if pixels else self._px(points)
        cv2.polylines(img, [np.round(p * SUB).astype(np.int32)], closed, colour, width, cv2.LINE_AA, SHIFT)

    def _fill(self, img, points, colour):
        cv2.fillPoly(img, [np.round(self._px(points) * SUB).astype(np.int32)], colour, cv2.LINE_AA, SHIFT)

    def _dashed(self, img, points, colour, width, on=11.0, off=8.0, pixels=False):
        p = np.asarray(points, float) if pixels else self._px(points)
        length = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        for start in np.arange(0, length[-1], on + off):
            inside = length[(length > start) & (length < start + on)]
            at = np.r_[start, inside, min(start + on, length[-1])]
            self._line(img, np.stack([np.interp(at, length, p[:, k]) for k in (0, 1)], axis=1), colour, width,
                       pixels=True)

    def _robot(self, img, pose, colour, width, fill=None):
        c, s = np.cos(pose[2]), np.sin(pose[2])
        body = pose[:2] + BODY @ np.array([[c, s], [-s, c]])
        if fill is not None:
            self._fill(img, body, fill)
        self._line(img, body, colour, width, closed=True)
        self._line(img, [pose[:2], pose[:2] + 55 * np.array([c, s])], colour, width)

    def _trail(self, img, poses, t, colour, width):
        """The poses up to t, broken where the filter restarted (the robot was moved by hand)."""
        i = self._row(t)
        rows = np.arange(self.first, i + 1)
        breaks = [k for k, row in enumerate(rows) if self.replay.event[row] == "reset"]
        parts = np.split(poses[rows, :2], breaks)
        parts[-1] = np.vstack([parts[-1], self._pose_at(poses, t)[:2]])
        for part in parts:
            if len(part) >= 2:
                self._line(img, part, colour, width)

    @staticmethod
    def _text(img, text, x, y, scale=0.8, colour=INK, bold=False, right=False):
        thick = 2 if bold else 1
        if right:
            x -= cv2.getTextSize(text, FONT, scale, thick)[0][0]
        cv2.putText(img, text, (int(x), int(y)), FONT, scale, colour, thick, cv2.LINE_AA)

    def _draw_background(self):
        """What does not move: title, arena, obstacles, legend."""
        img = np.full((H, W, 3), 255, np.uint8)
        w, h = self.world.width_mm, self.world.height_mm
        for polygon in self.grown:
            self._fill(img, polygon, GROWN)
        for polygon in self.world.obstacles:
            self._fill(img, polygon, OBSTACLE)
        bottom = int(self._px([(0, 0)])[0, 1])
        img[:TOP], img[bottom + 1:] = 255, 255                          # grown obstacles stop at the arena
        img[:, :MARGIN], img[:, W - MARGIN + 1:] = 255, 255
        self._line(img, [(0, 0), (w, 0), (w, h), (0, h)], FRAME, 2, closed=True)
        title = "Real Thymio run, replayed from its log"
        self._text(img, title, MARGIN, 40, 0.95, bold=True)

        y, x2 = bottom + 34, MARGIN + 370
        self._line(img, [(MARGIN, y - 8), (MARGIN + 44, y - 8)], FILTER_C, 7, pixels=True)
        self._text(img, "Kalman filter", MARGIN + 58, y)
        self._line(img, [(x2, y - 8), (x2 + 44, y - 8)], ODOMETRY_C, 5, pixels=True)
        self._text(img, "Odometry only", x2 + 58, y)
        y += 34
        self._dashed(img, [(MARGIN, y - 8), (MARGIN + 44, y - 8)], SOFT, 4, pixels=True)
        self._text(img, "Planned path (A*)", MARGIN + 58, y)
        for k in range(3):
            cv2.circle(img, (x2 + 6 + 16 * k, y - 8), 4, CAMERA_C, -1, cv2.LINE_AA)
        self._text(img, "Camera poses", x2 + 58, y)
        return img

    def draw(self, t):
        """BGR image of the run at time t [s]."""
        t = float(np.clip(t, self.start_time, self.end_time))
        r, img, i = self.replay, self._background.copy(), self._row(t)
        pose, odometry = self._pose_at(r.pose, t), self._pose_at(r.odometry, t)

        path = [p for t_plan, p in self.paths if t_plan <= t][-1]
        if path is not None:
            self._dashed(img, path, SOFT, 4)
        found = self.object_at(t)
        if found is not None:
            a = np.linspace(0, 2 * np.pi, 49)
            circle = found + local_config.OBSTACLE_RADIUS * np.stack([np.cos(a), np.sin(a)], axis=1)
            self._dashed(img, circle, OBJECT_C, 3, on=9, off=6)

        self._trail(img, r.odometry, t, ODOMETRY_C, 5)
        self._trail(img, r.pose, t, FILTER_C, 7)
        for k in range(self.first, i + 1):
            if not np.isnan(r.camera[k, 0]):
                x, y = np.round(self._px(r.camera[k:k + 1])[0] * SUB).astype(int)
                hidden = r.hidden[k]
                cv2.circle(img, (x, y), int((3.5 if hidden else 2.2) * SUB), CAMERA_C, 1 if hidden else -1,
                           cv2.LINE_AA, SHIFT)
        self._ellipses_left(img, i)

        gx, gy = np.round(self._px([self.goal])[0]).astype(int)
        self._robot(img, odometry, ODOMETRY_C, 3)
        self._robot(img, pose, FILTER_C, 4, fill=FILTER_FILL)
        cv2.circle(img, (gx, gy), 16, INK, 3, cv2.LINE_AA)
        cv2.circle(img, (gx, gy), 6, INK, -1, cv2.LINE_AA)
        self._line(img, _ellipse(pose[:2], r.cov[i, :2, :2]), INK, 2, closed=True)

        text, colour = self.status(t)
        (tw, _), _ = cv2.getTextSize(text, FONT, 0.75, 2)
        cv2.rectangle(img, (MARGIN, 56), (MARGIN + tw + 28, 94), colour, -1)
        self._text(img, text, MARGIN + 14, 83, 0.75, WHITE, bold=True)
        self._text(img, f"{t - self.start_time:.0f} s", W - MARGIN, 83, 0.8, SOFT, right=True)
        self._text(img, f"Odometry only: {self.odometry_gap(t) / 10:.0f} cm off", MARGIN, H - 20, 0.95, bold=True)
        notes = ["camera hidden in the replay"] if self.hide else []
        if found is not None:
            notes.append("dashed circle: object (approx.)")
        for k, note in enumerate(reversed(notes)):
            self._text(img, note, W - MARGIN, H - 20 - 24 * k, 0.6, SOFT, right=True)
        return img

    def _ellipses_left(self, img, last):
        """The 2-sigma ellipses of the filter while it did not use the camera: they grow until it is back."""
        r, t_next = self.replay, None
        for k in range(self.first, last + 1):
            if r.event[k] != "no camera":
                t_next = None
            elif t_next is None:
                t_next = r.time[k] + ELLIPSE_EVERY_S
            elif r.time[k] >= t_next:
                self._line(img, _ellipse(r.pose[k, :2], r.cov[k, :2, :2]), INK, 1, closed=True)
                t_next = r.time[k] + ELLIPSE_EVERY_S

    # ------------------------------------------------------------------ output
    def times(self, duration, fps):
        """Times [s] of the frames that play the whole run in `duration` s."""
        return np.linspace(self.start_time, self.end_time, max(2, int(round(duration * fps)) + 1))

    def save_gif(self, path, duration=10.0, fps=15, hold=2.5):
        """Write the run as a GIF that lasts `duration` s, then stays `hold` s on the last image."""
        from PIL import Image

        frames = [Image.fromarray(cv2.cvtColor(self.draw(t), cv2.COLOR_BGR2RGB)) for t in self.times(duration, fps)]
        # One palette for all the frames (no flicker), from a few of them side by side
        sample = Image.new("RGB", (W, 4 * H))
        for k in range(4):
            sample.paste(frames[k * (len(frames) - 1) // 3], (0, k * H))
        palette = sample.quantize(96, dither=Image.Dither.NONE)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
        colours = np.array(palette.getpalette()).reshape(-1, 3)
        colours[colours.min(axis=1) >= 248] = 255                       # the background stays pure white
        for frame in frames:
            frame.putpalette(colours.ravel().tolist())
        durations = [round(1000 / fps)] * (len(frames) - 1) + [round(1000 * hold)]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, disposal=1)

    def show(self, duration=10.0, fps=25, window="Thymio run (space: pause, q: quit)"):
        """Play the run in a window; the last image stays until a key is pressed or the window is closed."""
        times, k, paused = self.times(duration, fps), 0, False
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        while True:
            cv2.imshow(window, self.draw(times[k]))
            key = cv2.waitKey(max(1, round(1000 / fps))) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
            if not paused and k < len(times) - 1:
                k += 1
        cv2.destroyAllWindows()
