# Thymio navigation

A small robot drives to a goal around obstacles, and knows where it is by fusing its wheel odometry with an overhead
camera in an extended Kalman filter.

<img src="docs/figures/demo.gif" width="480" alt="Map of a real run: the filtered pose follows the planned path to the goal, while the odometry only ends 15 cm away">

*A real run, replayed from its log (29 s, shown about 3 times faster). The robot stops 25 mm from the goal; the odometry
only ends 15 cm away from the filter.*

Team project of 4 students at EPFL. **My part: the Kalman filter, the odometry and its calibration, and the live view**
([details](#team-and-contributions)).

**[Read the full report](https://baptistebhll.github.io/thymio-navigation/report.html)** ·
[Interactive simulation of the filter](https://baptistebhll.github.io/thymio-navigation/)

## What the robot does

- **Sees the arena**: a webcam above it finds the obstacles, the goal and the robot, with ArUco markers.
- **Plans the shortest path** around the obstacles of the map, with A* on a visibility graph.
- **Keeps track of its pose** when the camera is hidden, and recovers when someone picks it up and moves it.
- **Goes around objects that are not on the map**, seen by its proximity sensors, then returns to its path.

## Try it without the robot

With Python 3.12 (3.9 to 3.12 work):

```bash
git clone https://github.com/baptistebhll/thymio-navigation.git
python -m pip install -r thymio-navigation/requirements.txt
python thymio-navigation/demo.py
```

A window replays a real run in which the robot also goes around a cylinder. Two options show the filter at work:

```bash
python thymio-navigation/demo.py --hide-camera   # the camera is hidden from the filter: its uncertainty grows
python thymio-navigation/demo.py --kidnapping    # the robot is picked up and put down 0.5 m away
```

The cylinder is drawn where the proximity sensors saw it, within a few centimetres. There is also an
[interactive simulation of the filter](https://baptistebhll.github.io/thymio-navigation/) in the browser; its noise is
simulated.

## Architecture

```mermaid
flowchart LR
    CAM["Overhead camera<br/>ArUco markers"]
    WHEELS["Wheel speeds"]
    PROX["Proximity and<br/>ground sensors"]
    EKF["Odometry + EKF"]
    ASTAR["Global navigation<br/>visibility graph, A*"]
    FSM["State machine (FSM)"]
    MOTION["Motion control"]
    LOCAL["Local navigation"]
    MOTORS["Motors"]
    VIEW["Live view"]

    CAM -->|robot pose| EKF
    WHEELS --> EKF
    CAM -->|"map (once), goal"| ASTAR
    EKF -->|"pose, covariance"| FSM
    PROX --> FSM
    ASTAR <-->|path| FSM
    FSM -->|follow the path| MOTION
    FSM -->|object in front| LOCAL
    MOTION --> MOTORS
    LOCAL --> MOTORS
    EKF --> VIEW
    CAM --> VIEW

    classDef mine fill:#fbd9c6,stroke:#f47230,color:#191919
    class EKF,VIEW mine
```

Orange: my part. `main.py` runs this loop; each block is a folder or a file of `src/`. The
[report](https://baptistebhll.github.io/thymio-navigation/report.html) explains and measures every module
([notebook](docs/report.ipynb)).

## Technical choices

- **Markers instead of colours.** The detection does not depend on the light, and one marker gives both the position and
  the heading.
- **Visibility graph and A\*.** Around polygons, the shortest path only bends at their corners, so a graph of about fifty
  nodes is enough.
- **Local navigation made for one object.** The object is always the same 65 mm cylinder, so the robot computes three
  straight lines around it instead of exploring its outline.
- **Extended Kalman filter.** The odometry is always available but drifts; the camera does not drift but can be hidden.
  The filter uses both, and skipping the correction is enough when the camera sees nothing.
- **Noise that grows with the motion.** The odometry errors come from slip and from turns, so the uncertainty grows with
  the distance and the angle, and stays constant when the robot is still.
- **Delay compensation.** A camera pose describes the past: it is moved by the odometry measured since the image was
  taken.
- **Gate and restart.** A camera pose too far from the prediction is ignored; three in a row mean that the robot was
  moved, and the filter restarts on the camera.

<details>
<summary><b>Equations of the filter</b></summary>

<!-- No inline math in this section: GitHub then shows the equation blocks as code. -->

The state is the pose (x, y, θ), in mm and rad, with its covariance *P*.

**Prediction**, at every iteration. The wheel speeds *v*<sub>L</sub> and *v*<sub>R</sub>, the wheelbase *L* and the
measured time step Δt give the distance *d* and the rotation Δθ:

```math
d = \frac{v_L + v_R}{2}\,\Delta t, \qquad \Delta\theta = \frac{v_R - v_L}{L}\,\Delta t
```

```math
\begin{pmatrix} x \\ y \\ \theta \end{pmatrix} \leftarrow \begin{pmatrix} x + d\cos\theta \\ y + d\sin\theta \\ \theta + \Delta\theta \end{pmatrix}, \qquad P \leftarrow F P F^\top + G M G^\top
```

*F* and *G* are the Jacobians of this motion, and *M* is the noise of the odometry, which grows with the motion:

```math
F = \begin{pmatrix} 1 & 0 & -d\sin\theta \\ 0 & 1 & d\cos\theta \\ 0 & 0 & 1 \end{pmatrix}, \quad
G = \begin{pmatrix} \cos\theta & 0 \\ \sin\theta & 0 \\ 0 & 1 \end{pmatrix}, \quad
M = \begin{pmatrix} k_d\,|d| & 0 \\ 0 & k_t\,|\Delta\theta| + k_r\,|d| \end{pmatrix}
```

**Correction**, when the camera gives a pose *z* with noise *R*. The camera measures the state directly, so the
measurement matrix is the identity:

```math
\tilde y = z - \begin{pmatrix} x \\ y \\ \theta \end{pmatrix}, \qquad S = P + R, \qquad K = P S^{-1}
```

```math
\begin{pmatrix} x \\ y \\ \theta \end{pmatrix} \leftarrow \begin{pmatrix} x \\ y \\ \theta \end{pmatrix} + K \tilde y, \qquad P \leftarrow (I - K)\,P\,(I - K)^\top + K R K^\top
```

The angle of the difference is wrapped to [−π, π]. **Gate**: the camera pose is rejected when

```math
\tilde y^\top S^{-1} \tilde y \gt 16.3 \qquad (\chi^2,\ 3\ \text{degrees of freedom},\ 99.9\,\%)
```

Code: [`src/filtering/ekf.py`](src/filtering/ekf.py) and [`src/filtering/tracker.py`](src/filtering/tracker.py).

</details>

## Results

| Measure | Result | Conditions |
|---|---|---|
| Camera position error | 4.6 mm and 6.6 mm | Final arena (872 × 821 mm), marker at 2 points measured with a tape, 30 images each ¹ |
| Position error with the camera hidden | 9 to 48 mm, at most 1.7 σ | 5 runs on a smaller test arena (690 × 460 mm); error after 8 to 38 s without the camera and 18 to 64 cm of driving |
| Errors within 3 σ, runs used for the tuning | 99 / 99 / 100 % (x / y / θ) | 6 runs on the test arena, loop at 14 to 22 Hz |
| Errors within 3 σ, final arena | 93 / 97 / 97 % (x / y / θ) | 50 runs, 39 minutes, loop at about 4 Hz |

¹ At the second point, one reading out of 30 was most likely taken before the marker was moved (report, section 2.8). It
is removed; with it, the error is 27 mm. The heading error was not measured.

**Why two values for the consistency?** A well-tuned filter keeps nearly all its errors within 3 σ of what it announces.
The noise of the filter was tuned on the first 6 runs, so 99 / 99 / 100 % shows the quality of the fit, not how the filter
does on new data. The 50 runs of the final arena were not used for the tuning: 93 / 97 / 97 % is the value to remember.
There the filter is slightly over-confident, mostly in fast turns. In both cases the camera is hidden from the filter for
6 s every 15 s in the replay, and its recorded poses are the reference.

`python scripts/results.py`, run from the `thymio-navigation` folder, recomputes these numbers from the data of the
repository.

## Limits and next steps

- **The main loop runs at about 4 Hz** (3.1 to 4.4 Hz over the 50 runs), because the image processing and the window share
  its thread. Next: move the vision to its own process.
- **The odometry overestimates short turns in place by 7.5 %**: the measured wheel speed keeps reporting motion for a
  moment after a stop. The filter covers this with more noise. Next: estimate the wheelbase and the speed factor online,
  as extra states of the filter.
- **The camera lens is not calibrated.** Next: correct its distortion, which causes part of the error of a few
  millimetres.
- **The local navigation only knows one object**, a 65 mm cylinder with about 20 cm of free space on one side.

## Run it with the robot

The commands below are run from the `thymio-navigation` folder.

**Hardware.** A [Thymio](https://www.thymio.org/), a computer with Thymio Suite, a 1080p USB webcam about 1.1 m above the
arena, 6 white A3 sheets, black cardboard for the obstacles of the map and a white cylinder of 65 mm diameter.

1. **Markers.** Print [`docs/markers_A4.pdf`](docs/markers_A4.pdf) at 100 %. Put markers 0 to 3 on the corners of the
   arena, 4 on the robot above the wheel axle and 5 on the goal. Measure the printed squares and the arena, and write the
   sizes in [`src/vision/config.py`](src/vision/config.py).
2. **Camera.** `python scripts/webcam_check.py --list` gives the camera number: set `CAMERA_INDEX` in the same file.
3. **Calibration.** Run [`notebooks/robot_calibration.ipynb`](notebooks/robot_calibration.ipynb) once per robot
   (about 40 minutes, with a ruler and a protractor; needs `requirements-notebooks.txt`).
4. **Run.** Open Thymio Suite, connect the robot, then `python main.py`. Build the map with the arena empty (M), place the
   robot and the goal, and start (Space).

The tests need neither the robot nor the camera, and take a few minutes: `python -m pytest`.

## Team and contributions

**Baptiste Bouilhol** ([@baptistebhll](https://github.com/baptistebhll)):

- odometry: characterisation of the wheel speeds, calibration, open-loop tests
  ([notebook](notebooks/robot_calibration.ipynb), [code](src/filtering/odometry.py));
- extended Kalman filter: model, tuning on logged runs, camera delay, rejection of bad poses, kidnapping
  ([code](src/filtering), [tuning](scripts/tune_filter.py));
- live view: session window and filter panel ([code](src/live_view.py));
- project organisation and testing.

| Team | Main contributions |
|---|---|
| Alexandre Mattheus Sampaio ([@alexsampm](https://github.com/alexsampm)) | Vision, testing |
| Amine Ben Salem ([@Amine-Ben-Salem](https://github.com/Amine-Ben-Salem)) | Local navigation, robot communication |
| Gabin Mayer ([@gmyrrrr](https://github.com/gmyrrrr)) | Global navigation, FSM, motion control |

Project of the course MICRO-452 *Basics of Mobile Robotics* (EPFL, autumn 2026).

AI tools: parts of the code and of the documentation were written with Claude (Anthropic), which also helped prepare this
public version.

## License

[MIT](LICENSE)
