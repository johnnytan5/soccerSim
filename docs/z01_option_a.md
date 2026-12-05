# Z01 3v3 in simulation (Option A)

Goal: play GameController-driven Z01 3v3 matches on this machine, so we can test our brain and our trap/kick
policies during the competition. We run Zoomlion's own stack rather than re-creating the Z01 in soccerSim's MuJoCo:
their walking, get-up and kick policies only ship inside their closed control runtime, and that runtime only runs on
ROS 2 Humble.

## What runs where

```
host (Ubuntu 24.04, no system ROS)
├── soccerSim (pixi, ROS Kilted)        launcher, GC logic, stats, replays
└── docker: ros:humble  (--network host, headless by default)
    ├── zl_robocup_sim                  MuJoCo 3.1.1, 6 x Z01, ground-truth relay, domain bridge (DDS domain 10 ↔ 100)
    ├── zl_robot 1.2.26 (/opt/zl_robot) control stack per robot: walk, recovery, t4_kicking, external commands
    ├── zl_robocup_brain_demo (or fork) brain_node x 6 (their tree); team A may be a team's fork
    ├── brain/game_controller_node      the brain's own receiver on :3838 (v20 or v12) ← soccerSim's GC (v20)
    └── z01_policy_bridge (ours)        our trap / kick ONNX → /<robot>/external/desired_commands
```

Inputs we already have:
- Repos in `~/GitHub/Robotedge/`: `zl_robocup_sim`, `zl_robocup_brain_demo`, `zl_robot_lite_public`.
- Runtime 1.2.26 extracted at `~/.cache/zl_robot/1.2.26/x/zl_robot-1.2.26-linux-amd64` (checksum verified).
- Docker 29, 16 cores, 29 GB RAM, RTX 4070 Ti.

## Milestones

**M0: GC version (settled by Zoomlion).** We first wrote a v20 → v12 translator for their v12-only brain. Their
2026-12-05 update (`114ce43`) gave the brain its own receiver for both versions and v20 messages, so the translator
was dropped: soccerSim's GC sends v20 straight to `brain/game_controller_node`.

**M1: container + 1v1.**
- `docker/z01/Dockerfile` from `ros:humble`. It needs:
  - ROS packages: `rmw-cyclonedds-cpp`, `domain-bridge`, `eigen3-cmake-module`, `cv-bridge`, `behaviortree-cpp`,
    `backward-ros`, `image-transport` and `tf2`.
  - System libraries: OpenCV, PCL, yaml-cpp, Eigen and Boost.
  - Python: `numpy<2` (1.2.26 needs it for `cv_bridge`), PyYAML, `onnxruntime`.
  - The bundled ONNX Runtime C++ tarball for the brain's `build_no_cuda.sh`.
- Bind mounts: the three repos read-write, so they build in place into their own `install/`; the runtime at
  `/opt/zl_robot`, read-only. `--network host`, `--memory 20g` (the OOM killer has taken Claude Code down before).
- Exit criterion: `./robocup_sim doctor` is clean, and their default 1v1 roster stands up, walks and kicks under
  their own referee UI.

**M2: 3v3 under their referee.** `roster.local.yaml` with all six robots enabled (A = 29, B = 30; goalkeeper and
2 strikers each). Run headless, then check:
- real-time factor and CPU with 6 control stacks + 6 brains (their docs say 8 cores is not enough);
- that a whole game plays out through kickoff, goals, out-of-bounds restarts and both halves.

**M3: modern GC path.**
- Feed their brain v20 on 3838, through the brain's own `game_controller_node` (their sim's v12 node is left off):
  - A small node in the container runs soccerSim's `GameController` (`soccer_sim/game_controller.py`, pure
    Python) on their ground-truth ball topic (`/sim/ball_pose`). It emits v20 UDP, so soccerSim's referee rules,
    clock and restarts drive the match.
  - Their `match_manager` linesman and their own GC are switched off.
- Try the official GameController app too, if it runs here.

**M4: our policies.** A spike on one robot first. Open questions to settle by reading their docs and running it:
- does the router accept a full-body `TYPE_EXTERNAL` command while the walk model is active, or do we switch the
  RL model away first;
- how hand-over back to walking works (`rl_manager/finish_loop`, `switch_model`);
- latency at 50 Hz through DDS.

The bridge rebuilds our observation from `imu/nav_all`, `control/hardware_states` and the ground-truth ball, using
the layout in each export's `.meta.json`. It then publishes position targets (default + 0.25·a) with our PD gains.
The brain triggers it the way their brain triggers `t4_kicking` (an intent, then wait for the model to switch back).

**M5: soccerSim front end.**
- A "Z01 (docker)" backend in `soccer_launcher`: start/stop the container stack and pick the roster and GC mode.
- Record ground-truth ball and robot poses into the trace format `game_stats.py` / `render_replay.py` already read.
- Batch matches like `batch_matches.py`.

## Decisions still open
- **GC version at the competition.** Unknown, and no longer blocking: the brain's receiver takes v20 and v12.
- **Which brain we field.** Either their brain plus our trap/pass behaviours, or our RCAP brain ported onto their
  `zl_io` topics. To decide after M2, once we have seen their brain play 3v3.
- **Licence.** The runtime's EULA forbids modifying or reverse-engineering it and using its weights for training.
  The plan only uses its documented interfaces.
