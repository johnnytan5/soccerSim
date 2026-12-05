# Z01 matches in docker (Zoomlion's stack, soccerSim's referee and analysis)

Zoomlion's Z01 RoboCup stack runs here unchanged:
- their MuJoCo sim, `zl_robocup_sim`;
- their closed control runtime, `zl_robot` 1.2.26 (walk, recovery and kick policies);
- their public brain, `zl_robocup_brain_demo`, or any fork of it (such as your team's own brain).

It runs in a ROS 2 Humble container next to soccerSim. soccerSim adds three things on top:
- a **referee**: its GameController, speaking GameController **v20** UDP to the brain's own receiver (`brain/game_controller_node`);
- **recording** in soccerSim's trace format;
- **analysis** with `game_stats.py` and `render_replay.py`.

The plan and milestones are in [z01_option_a.md](z01_option_a.md).

**Brains.** Both teams run the public `zl_robocup_brain_demo` by default, and team B (away) always does unless told otherwise. Team A (home) can be any fork of it (`--brain-a`, or the launcher's home brain folder), e.g. our robots' code. Brains from before Zoomlion's 2026-12-05 update (`114ce43`: the v20 GameController receiver and messages) are refused: pull them.

## From scratch

The steps below are the whole setup on a fresh Ubuntu x86_64 machine. They use the default layout, everything under `~/GitHub/Robotedge`, which is where the scripts look.

### 0. Prerequisites
- **Docker**, usable without sudo: your user must be in the `docker` group.
- **[pixi](https://pixi.sh)**, for soccerSim's environment.
- **Optional:** an NVIDIA GPU with the normal host driver, for a smooth MuJoCo window. No NVIDIA container toolkit is needed. Without a GPU, use `Z01_GPU=0 docker/z01/z01.sh start` in step 4 for software rendering.
- **Disk and memory:** about 10 GB of disk (the image is about 5 GB); a 3v3 match uses about 10 CPU cores and 2 GB of RAM.
- No ROS install on the host: the ROS side runs in the container.

### 1. Clone the repos
```bash
mkdir -p ~/GitHub/Robotedge && cd ~/GitHub/Robotedge
git clone https://github.com/johnnytan5/soccerSim.git
git clone https://github.com/Zvalley-Robotics/zl_robocup_sim.git
git clone https://github.com/Zvalley-Robotics/zl_robocup_brain_demo.git   # the public brain (team B; team A by default)
git clone https://github.com/Zvalley-Robotics/zl_robot_lite_public.git     # the runtime's signing key
# optional: your team's fork of the brain for team A (see "Your team's fork")
```

### 2. Download Zoomlion's control runtime
This is a closed, signed release.
```bash
mkdir -p ~/.cache/zl_robot/1.2.26 && cd ~/.cache/zl_robot/1.2.26
gh release download v1.2.26 -R Zvalley-Robotics/zl_robot_lite_public -p 'zl_robot-1.2.26-linux-amd64.tar.gz*'
sha256sum -c zl_robot-1.2.26-linux-amd64.tar.gz.sha256
mkdir x && tar -xzf zl_robot-1.2.26-linux-amd64.tar.gz -C x
```
- Without `gh`, download the same three files by hand from the [v1.2.26 release page](https://github.com/Zvalley-Robotics/zl_robot_lite_public/releases).
- Their README also shows an Ed25519 signature check, using `signing/public_key.key` from `zl_robot_lite_public`.
- Their licence forbids modifying or reverse-engineering this runtime and training on its model weights. This setup only runs it as shipped.

### 3. soccerSim environment
```bash
cd ~/GitHub/Robotedge/soccerSim
pixi install
```

### 4. Container and workspaces (one time)
```bash
docker/z01/z01.sh image       # ROS 2 Humble image with their dependencies, a few minutes
docker/z01/z01.sh start       # run from the desktop session that should show the MuJoCo window
docker/z01/z01.sh build-ws    # builds the demo brain, applies our robot-placement patch to their sim, builds the sim
docker/z01/z01.sh sim doctor  # should report 0 errors
```
`build-ws` leaves our patch as uncommitted changes in your `zl_robocup_sim` checkout (see "One-time setup").

### 5. Run a match from the launcher
```bash
pixi run launch               # opens the Control Centre in the browser
```
1. On the **Launch** tab, click the preset **"Z01 3v3 (Zoomlion stack, docker)"** (the demo on both teams) or **"Z01 3v3 fork vs the demo"** (a fork at home, the demo away; set the home brain folder to your fork).
2. Click **Launch**. The first launch takes about a minute while the brains build and the robots stand up, then their MuJoCo window opens.
3. On the **Control** tab:
   - the map is live;
   - the Ball, Shot and Robot tools place things by clicking or dragging on the map;
   - "Robot to a sideline spot" resets a robot;
   - the referee buttons control the match (see "Launcher: Control tab").
4. Click **Stop** when done. The match recording is saved in `results/z01/` (see "Analysis").

The same match without the launcher:
```bash
python3 docker/z01/z01_match.py --brain-a ~/GitHub/Robotedge/my_brain_fork --half-minutes 5 --matches 3 --viewer --tag ab
pixi run python scripts/game_stats.py results/z01/ab_*.trace.jsonl
```

### 6. Test your own brain changes
- Edit your fork (team A), ideally on a branch, and keep `zl_robocup_brain_demo` as the unchanged baseline (team B). Then play head-to-heads.
- XML and YAML edits need no rebuild; C++ changes are rebuilt automatically at the next launch.
- Home has dominated every match so far with identical brains, so also play the swapped pairing before concluding anything (see "Testing brain changes").

### If something goes wrong
- **Black or missing MuJoCo window:** the display and GPU settings are only applied when the container is created. Run `docker/z01/z01.sh stop && docker/z01/z01.sh start` from the desktop session that should show it (see "Watching in 3D").
- **A brain folder somewhere else:** it must sit under `~/GitHub/Robotedge`, or move that folder with `Z01_ROBOTEDGE=/other/path` (set it for both `start` and the launcher).
- **A brain moved from another path:** the build cache is tied to the old path, so `build-brain` rebuilds it from scratch, which takes a few minutes.
- **"Permission denied" on `docker/z01/z01.sh`:** an old checkout lost the executable bit. Run `chmod +x docker/z01/*.sh docker/z01/*.py`.

## One-time setup

```
docker/z01/z01.sh image      # ros:humble + their apt/pip deps + ONNX Runtime C++ (about 5 GB)
docker/z01/z01.sh start      # long-lived container: host network, 20 GB memory cap, repos bind-mounted
docker/z01/z01.sh build-ws   # colcon-builds the demo brain (no CUDA, vision skipped), patches and builds the sim
docker/z01/z01.sh sim doctor # should report 0 errors
```

`build-ws` builds `zl_robocup_brain_demo`; `z01_match.py` builds any other brain before its first match. It also applies `docker/z01/patches/zl_robocup_sim-set-robot-pose.patch` to their sim, once. The patch is additive: a `/sim/set_robot_pose_0N` (Pose2D, world frame) topic built on their own `ResetBase`, so the launcher can put a robot at a chosen spot. Their sim only offers a reset to a random sideline spot (`/reset_robot_0N`).

The mounts are fixed. Override any of them with the env var shown:

| Host | Container | Mode | Env override |
|---|---|---|---|
| `~/GitHub/Robotedge/zl_robocup_sim` | `/ws/zl_robocup_sim` | read-write | `ZL_SIM` |
| `~/GitHub/Robotedge` (brain checkouts) | the same path | read-write | `Z01_ROBOTEDGE` |
| `~/.cache/zl_robot/1.2.26/x/zl_robot-1.2.26-linux-amd64` | `/opt/zl_robot` | read-only | `ZL_RUNTIME` |
| this repo | `/ws/soccerSim` | read-only | — |
| this repo's `results/` | `/ws/results` | read-write | — |

Two more details:
- The container user has the host user's uid, so the build trees in the repos stay owned by you.
- `z01.sh` writes `inventory.local.yaml` (container paths) into their sim repo. Their `.gitignore` covers it, and also `roster.local.yaml`.
- `z01_match.py` writes the container's `~/agents/soccer/brain.yaml` (see "Field" below). It lives in the container only, never in a brain checkout.

## Play matches

```
python3 docker/z01/z01_match.py --players 3 --half-minutes 10 --matches 3 --tag z01_3v3
```

Each match runs these steps:
1. **Roster.** Writes `roster.local.yaml` for 1v1, 2v2 or 3v3. Team A is 29 and team B is 39; their launcher renumbers B to 39 whenever both teams play.
2. **Their stack.** Brings it up without their referee: `up --role control`, then `--role sim --no-match`, then `--role brain`. With two different brains, the brains come up in two passes (see "Head-to-head").
3. **The GC chain.** Starts these processes:
   ```
   docker/z01/z01_gc.py ──v20 UDP :3838──> brain A's game_controller_node ──> /soccer/game_controller ──> brains
   ```
   - The receiver is the brain's own `brain/game_controller_node` (it accepts v20 and v12) from team A's workspace, on domain 100. It publishes the brain's `game_controller_interface` messages, so both teams must define the same ones; `z01_match.py` and the launcher's preflight refuse a pairing that doesn't.
   - `z01_gc.py` runs `soccer_sim.game_controller` on the ground-truth ball and poses, on domain 10:
     - clock, two halves, kickoffs and goals;
     - throw-ins, goal kicks and corners.
   - It places the ball through `/sim/set_ball_pose`, the way their `match_manager` does.
4. **Stand-up and recording.** Runs `standup`, then starts the recorder (`z01_recorder.py`, which decodes the score with the brain's messages), starts the match, waits for full time and tears everything down.

**Field.** The brain's `config.yaml` defaults to `field_type: rcap_large` (22 × 14 m), so it would aim at goals 11 m out. Their sim pitch is 14 × 9, so every match writes the container's `~/agents/soccer/brain.yaml`, the brain's last parameter layer (after `config.yaml` and `config_local.yaml`):
```
brain_node:
  ros__parameters:
    game:
      field_type: "adult_size"   # 14 x 8.5, goal line at x = 7
```
Nothing in a brain checkout changes, so the same checkout can be built for the robots.

Outputs go to `results/z01/`:

| File | Contents |
|---|---|
| `<tag>_<n>.trace.jsonl` | 10 Hz rows during PLAYING, in the same schema `match_node` writes |
| `<tag>_<n>.json` | `meta` (goals, play time, field dims, team numbers) |
| `<tag>_<n>.gc.log` | referee events |
| `<tag>_<n>.receiver.log` | the brain's GameController receiver |
| `z01_matches.csv` | one row per match |

## Analysis

```
pixi run python scripts/game_stats.py results/z01/*.trace.jsonl
pixi run python scripts/render_replay.py --left results/z01/z01_3v3_1.trace.jsonl --t0 0 --t1 60 --out clip.mp4
```

**Trace frame.** soccerSim's convention is that home defends −x. Home is team A, which attacks −x in their world. Rows are therefore team A's frame, the world rotated by 180°: x′ = −x, y′ = −y, θ′ = θ + π. That frame is fixed for the whole match, because their sim and brain never swap ends.

**Robot fields.**
- Each robot's `decision` and `player_role` come from their brain's `/soccer/brain_strategy/<robot>` JSON.
- soccerSim-only telemetry is present but empty: team links, fused ball and lead.

**Pitch.** `render_replay.py` takes the pitch from `meta.field`: 14 × 9 m, AdultSize markings.

## Manual control

Their referee UI drives their own HL v12 `game_controller_node`, whose messages current brains no longer read, so use this to bring the stack up and stand robots up, not to referee.

```
docker/z01/z01.sh sim up --role all --headless   # their full stack incl. referee UI (http://127.0.0.1:8090)
docker/z01/z01.sh sim standup
docker/z01/z01.sh record --out /ws/results/z01/manual --duration 120
docker/z01/z01.sh sim down
```

## Watching in 3D

`docker/z01/z01.sh start` forwards `$DISPLAY` (and the Xwayland cookie) to the container. `z01_match.py --viewer`, the launcher's "MuJoCo viewer window" switch, or `sim up` without `--headless` opens their MuJoCo window on your screen.

The window renders on the NVIDIA GPU:
- `start` passes `/dev/nvidia*` and mounts the host driver's GLX/EGL libraries. That is what the NVIDIA container toolkit would do, without installing it and restarting dockerd.
- Check with `docker/z01/z01.sh exec 'glxinfo -B | grep renderer'`, which should print the RTX card rather than llvmpipe.
- Their viewer renders uncapped unless `ZL_ROBOT_UI_FPS` is set. Uncapped measured 100% GPU at about 190 W; `start` sets 60 FPS, which measured about 24 W.
- Overrides, applied at `start`: `Z01_UI_FPS=30`; `Z01_GPU=0` for software GL; `Z01_GUI=0` for no display.

- It also needs `/dev/dri` and the GBM allocator (`nvidia-drm_gbm.so`), plus the host's `render` and `video` groups. Under Xwayland, NVIDIA GLX hands each frame to the compositor as a dma-buf allocated on the render node. Without them `glxinfo` still reports the RTX, but every window stays black.

The display settings only apply when the container is created, so after changing them run `docker/z01/z01.sh stop` and then `start`. To show the window on another X display, pass `DISPLAY=… XAUTHORITY=…` to `start`.

## Launcher: Control tab

A Z01 match started from the launcher passes `--control-port`. `z01_gc.py` then serves the RCAP sim's Control-tab API, so the tab works the same way:
- the live map, on the 14 × 9 m pitch, in team A's frame (home attacks →);
- the ball tool: click to place the ball at rest;
- the shot tool: press, drag and release, using `/sim/set_ball_pose` + `/sim/set_ball_twist`;
- the robot tool: pick a robot, click and drag to place it with a heading, using the patched `/sim/set_robot_pose_0N`;
- "Robot to a sideline spot", which is their `/reset_robot_0N`;
- the referee buttons (states, set plays, kickoff, next half, finish).

There is no manual driving: their control runtime only takes walk commands from the brain, so the Drive card says so.

## Head-to-head: a different brain per team

```
python3 docker/z01/z01_match.py --brain-a ~/GitHub/Robotedge/my_fork --half-minutes 5 --matches 3 --tag ab
```

The launcher equivalent mirrors T2's per-team folders: set the "home"/"away" brain folder of a Z01 match, or pick the preset "Z01 3v3 fork vs the demo".
- `--brain-a` (home, team A) and `--brain-b` (away, team B) both default to the public `~/GitHub/Robotedge/zl_robocup_brain_demo`.
- Each must be `zl_robocup_brain_demo` or a fork of it, under `~/GitHub/Robotedge`, the folder that is mounted at the same path in the container.
- Before the first match each distinct brain is built incrementally (`z01.sh build-brain DIR`); `--no-build` skips that.

How it starts two brains without touching their launcher:
1. Their `robocup_sim` starts one host's brains from one workspace: the inventory's `brain_ws`, or the `BRAIN_WS` env var.
2. The roster puts team B on another `brain_host`, so `BRAIN_WS=<brain A> robocup_sim up --role brain` starts only team A. Team A needs `BRAIN_WS` too: the inventory's `brain_ws` is only `z01.sh`'s default (`$ZL_BRAIN`).
3. A second roster, `roster_b.local.yaml`, puts only team B on this host. `BRAIN_WS=<brain B> robocup_sim up --role brain --roster roster_b.local.yaml` then adds team B's brains to the same run, so `down` stops them too.

Checked: robots 01–03 run from the fork's `install/` and 04–06 from `zl_robocup_brain_demo/install`.

The trace meta, the CSV and game_stats label each team `folder@sha`, with `*` when the checkout has uncommitted changes. Example: `home(my_brain_fork@1a2b3c4) … away(zl_robocup_brain_demo@11b5c8f)`.

## Your team's fork

A team's own brain (the code on its robots) is usually a fork of `zl_robocup_brain_demo`, and plays team A against the public demo. A fork taken from or rebased on Zoomlion's 2026-12-05 update (`114ce43` or later) shares the demo's GameController messages, so the two can play each other.

```
git clone <your fork's URL> ~/GitHub/Robotedge/my_brain_fork
python3 docker/z01/z01_match.py --brain-a ~/GitHub/Robotedge/my_brain_fork --half-minutes 5
```

In the launcher, pick the preset "Z01 3v3 fork vs the demo" and set the home brain folder to your fork. No local edits are needed: the field comes from the container's `brain.yaml` (see "Field"). Another fork works the same way. If its GameController messages ever diverge from the public demo's, it can only play a fork with the same messages (`--brain-b`).

## Testing brain changes

By default both teams run `~/GitHub/Robotedge/zl_robocup_brain_demo`. For new-against-old, put the change in your fork (team A) and keep the public demo as the baseline (team B; see "Head-to-head").

| What to change | Where |
|---|---|
| Behaviour trees (role logic, kickoff, free kicks) | `src/brain/behavior_trees/game.xml` and `subtrees/*.xml` |
| BT node implementations, decisions, the `brain_strategy` JSON | `src/brain/src/brain_tree.cpp`, `brain.cpp`; `include/brain_tree.h` |
| Parameters (`field_type`, thresholds) | `src/brain/config/config.yaml`; sim overrides in `zl_robocup_sim/configs/brain/sim_profile.yaml` |

The loop:
```
# edit your fork (the challenger, team A); team B keeps the public demo as the baseline.
# z01_match.py rebuilds both incrementally. XML/YAML edits need no rebuild at all: the brains are built with
# --symlink-install, so install/ points at src/.
python3 docker/z01/z01_match.py --brain-a ~/GitHub/Robotedge/my_brain_fork --half-minutes 3 --matches 3 --viewer --tag mychange
pixi run python scripts/game_stats.py results/z01/mychange_*.trace.jsonl
```
Use a branch in the brain repo for each experiment. A new XML or YAML file, rather than an edit to an existing one, does need the build so that it gets a symlink.

Home (A) and away (B) are not symmetric (see below). For a fair comparison, also play the swapped pairing, `--brain-a <baseline> --brain-b <challenger>`.

**Baseline caveat.** With identical brains, home (team A) has won or dominated every match so far: 1-1, 4-0, 2-0, and territory of 0.94 against 0.0 in a 0-0. Away robot_06 sits in "assist" about 92% of the time. Their brain never swaps ends, so A always plays the same direction. Compare changes against this asymmetry, not against an even 50/50.

## Load

Their sim runs locked to wall-clock time: there is no `/clock`, and the ball topic holds 200 Hz.

| Match | CPU | Memory | Biggest consumers |
|---|---|---|---|
| 1v1 | about 3 cores | 1.2 GB | `rl_manager` (about 0.75 core per robot) |
| 3v3 | about 10 cores | 1.9 GB | — |

This machine has 16 cores, so one 3v3 at a time.
