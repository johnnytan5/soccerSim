#!/usr/bin/env python3
"""Play recorded Zoomlion Z01 matches (their sim, control runtime and brain) in the docker container.

Host side, stdlib only; drives docker/z01/z01.sh. One match:
  1. write roster.local.yaml (1v1, 2v2 or 3v3) and bring their stack up headless, without their referee;
  2. the brains' own GameController receiver (`brain/game_controller_node`, HSL v20 and HL v12) on UDP 3838 in
     domain 100, built from team A's brain workspace: it publishes /soccer/game_controller with that workspace's
     messages, so both teams must define the same ones;
  3. soccerSim's GameController (docker/z01/z01_gc.py) refereeing on ground truth, sending v20 to 3838;
  4. stand the robots up, record (docker/z01/z01_recorder.py), start, wait for full time, tear down.

The brain is Zoomlion's public zl_robocup_brain_demo (~/GitHub/Robotedge/zl_robocup_brain_demo): both teams by
default, and team B unless --brain-b says otherwise. --brain-a puts any fork of it on team A, e.g. your team's:

  python3 docker/z01/z01_match.py --players 3 --half-minutes 5 --matches 2 --tag z01_3v3
  python3 docker/z01/z01_match.py --brain-a ~/GitHub/Robotedge/my_brain_fork      # your fork vs the demo

Field. Their pitch is 14 x 9 m; the brain's default field is RCAP's 22 x 14. Every match writes the container's
~/agents/soccer/brain.yaml (game.field_type: adult_size, 14 x 8.5), a parameter layer the brain loads after
config.yaml and config_local.yaml: no checkout is touched, and it never reaches a robot.

Outputs per match, in --out-dir (default results/z01): <tag>.trace.jsonl + <tag>.json (game_stats.py /
render_replay.py format), <tag>.gc.log, and a row in <out-dir>/z01_matches.csv.

Per-team brains. --brain-a / --brain-b are zl_robocup_brain_demo checkouts or forks (under ~/GitHub/Robotedge, which
the container mounts at the same path); each is built incrementally before the first match (--no-build skips it).
Their robocup_sim starts a host's brains from one workspace, so when the two differ the brains come up in two passes,
with their own knobs only: the roster gives team B another brain_host, `BRAIN_WS=<A> up --role brain` starts team A,
then a second roster (team B on this host) plus `BRAIN_WS=<B>` starts team B.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOCCERSIM = HERE.parent.parent
Z01 = str(HERE / "z01.sh")
ZL_SIM = Path(os.environ.get("ZL_SIM", Path.home() / "GitHub/Robotedge/zl_robocup_sim"))
ZL_BRAIN = Path(os.environ.get("ZL_BRAIN", Path.home() / "GitHub/Robotedge/zl_robocup_brain_demo"))
GC_MSGS = ("GameControlData.msg", "TeamInfo.msg", "RobotInfo.msg")
GC_MSG_DIR = "src/interface/game_controller_interface/msg"
GC_NODE = "install/brain/lib/brain/game_controller_node"
# the sim pitch (14 x 9): the brain's adult_size preset is 14 x 8.5 with the goal line at x = 7
SIM_BRAIN_YAML = """# Written by soccerSim docker/z01/z01_match.py: the Z01 sim's pitch, for every brain in this container.
brain_node:
  ros__parameters:
    game:
      field_type: "adult_size"
"""
OTHER_HOST = "team-b-brains"  # a brain_host that no inventory host has: `up --role brain` on sim-host skips them

ROSTERS = {
    1: [("robot_02", "A", 2, "striker"), ("robot_05", "B", 2, "striker")],
    2: [("robot_01", "A", 1, "goal_keeper"), ("robot_02", "A", 2, "striker"),
        ("robot_04", "B", 1, "goal_keeper"), ("robot_05", "B", 2, "striker")],
    3: [("robot_01", "A", 1, "goal_keeper"), ("robot_02", "A", 2, "striker"), ("robot_03", "A", 3, "striker"),
        ("robot_04", "B", 1, "goal_keeper"), ("robot_05", "B", 2, "striker"), ("robot_06", "B", 3, "striker")],
}

# shell prefix (inside the container) for a process on the active run's DDS setup, domain {dom}
RUN_ENV = ("source /ws/zl_robocup_sim/install/setup.bash; "
           "RUN=/ws/zl_robocup_sim/runtime/$(python3 -c 'import json;print(json.load(open(\"/ws/zl_robocup_sim/runtime/active.json\"))[\"run_id\"])'); "
           "export ROS_DOMAIN_ID={dom} RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$RUN/dds/dds.xml "
           "ROS_HOME=$RUN/ros_home ROS_LOG_DIR=$RUN/ros_log PYTHONPATH=/ws/soccerSim:$PYTHONPATH; unset ROS_LOCALHOST_ONLY; ")
# processes this script starts outside robocup_sim's own bookkeeping (killed by pattern at teardown)
EXTRA_PATTERNS = ("z01_gc.py", "z01_recorder.py", "game_controller_node")


def log(msg: str) -> None:
    print(f"[z01_match] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def z01(*args: str, check: bool = True, quiet: bool = False) -> str:
    p = subprocess.run([Z01, *args], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if not quiet and p.stdout.strip():
        for line in p.stdout.strip().splitlines()[-4:]:
            print(f"    {line}", flush=True)
    if check and p.returncode != 0:
        raise SystemExit(f"z01.sh {' '.join(args)} failed ({p.returncode}):\n{p.stdout[-2000:]}")
    return p.stdout


def ctr_bg(cmd: str, logfile: str, dom: int) -> None:
    """Start a detached process in the container on the active run's DDS setup."""
    full = ("source /opt/ros/humble/setup.bash; " + RUN_ENV.format(dom=dom) + f"exec {cmd} > {logfile} 2>&1")
    subprocess.run(["docker", "exec", "-d", "-w", "/ws", os.environ.get("Z01_CONTAINER", "soccersim-z01"),
                    "bash", "-lc", full], check=True)


def gc_layout(msg_dir: Path) -> tuple[str, ...]:
    """The game_controller_interface message definitions in msg_dir, comments and blank lines dropped."""
    def fields(name: str) -> str:
        f = msg_dir / name
        lines = (ln.split("#", 1)[0].strip() for ln in f.read_text().splitlines()) if f.is_file() else ()
        return "\n".join(ln for ln in lines if ln)
    return tuple(fields(n) for n in GC_MSGS)


def check_brains(brain_a: Path, brain_b: Path, built: bool = True) -> None:
    """Both teams read the one /soccer/game_controller topic, published by brain A's game_controller_node, so both
    must define the same GameController messages; raises SystemExit otherwise. built: also require that node."""
    la, lb = (gc_layout(b / GC_MSG_DIR) for b in (brain_a, brain_b))
    if not any(la):
        raise SystemExit(f"{brain_a.name} has no {GC_MSG_DIR}: not a zl_robocup_brain_demo checkout")
    if la != lb:
        raise SystemExit(f"{brain_a.name} and {brain_b.name} define different GameController messages ({GC_MSG_DIR}): "
                         f"both teams read one /soccer/game_controller topic, so pull the older one first")
    if built and not (brain_a / GC_NODE).is_file():
        raise SystemExit(f"{brain_a.name} builds no brain/game_controller_node (the GameController receiver): it "
                         f"predates zl_robocup_brain_demo 114ce43 (2026-12-05); pull it")


def ctr(cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", "exec", os.environ.get("Z01_CONTAINER", "soccersim-z01"), "bash", "-lc", cmd],
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def kill_extras(sig: str = "INT") -> None:
    for pat in EXTRA_PATTERNS:
        ctr(f"pkill -{sig} -f '[{pat[0]}]{pat[1:]}' || true")  # [x]yz: never match this shell itself


def write_roster(players: int, path: Path, brain_hosts: dict[str, str] | None = None) -> None:
    """brain_hosts: {"A": host, "B": host}; default both on sim-host (one brain workspace for everyone)."""
    hosts = brain_hosts or {"A": "sim-host", "B": "sim-host"}
    lines = ["# Written by soccerSim docker/z01/z01_match.py (gitignored here).",
             "match:", "  team_a_id: 29", "  team_b_id: 30", "  players_per_team: 3", "", "robots:"]
    for name, team, pid, role in ROSTERS[players]:
        lines.append(f"  - {{name: {name}, team: {team}, player_id: {pid}, role: {role}, enabled: true, "
                     f"control_host: sim-host, brain_host: {hosts[team]}}}")
    path.write_text("\n".join(lines) + "\n")


def brain_label(path: Path) -> str:
    """folder@sha (+ '*' when dirty), for the trace meta and game_stats."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(path), *args], text=True, capture_output=True).stdout.strip()
    sha = git("rev-parse", "--short", "HEAD")
    dirty = "*" if git("status", "--porcelain", "--untracked-files=no") else ""
    return f"{path.name}@{sha}{dirty}" if sha else path.name


def read_status(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def play_one(a, n: int) -> dict:
    tag = f"{a.tag}_{n}"
    out_dir = Path(a.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rel = out_dir.relative_to((SOCCERSIM / "results").resolve())  # the container sees results/ at /ws/results
    cdir = f"/ws/results/{rel}" if str(rel) != "." else "/ws/results"
    status = out_dir / f"{tag}.status.json"
    start_flag = out_dir / f"{tag}.start"
    for p in (status, start_flag):
        p.unlink(missing_ok=True)

    split = a.brain_a != a.brain_b
    write_roster(a.players, ZL_SIM / "roster.local.yaml", {"A": "sim-host", "B": OTHER_HOST} if split else None)
    z01("sim", "down", check=False, quiet=True)
    kill_extras("TERM")
    t_wall = time.monotonic()
    head = [] if a.viewer else ["--headless"]  # --viewer: their MuJoCo window on the host display (GPU)
    log(f"match {tag}: {a.players}v{a.players}, half={a.half_minutes} min, "
        f"A={brain_label(a.brain_a)} B={brain_label(a.brain_b)}")
    # `--role all` would start every brain from one workspace (it ignores brain_host), so start the roles one by one;
    # --no-match leaves out their referee_ui, match_manager and HL v12 game_controller_node.
    z01("sim", "up", "--role", "control", *head, quiet=True)
    z01("sim", "up", "--role", "sim", "--no-match", *head, quiet=True)
    p = ctr(f"mkdir -p ~/agents/soccer && printf %s {shlex.quote(SIM_BRAIN_YAML)} > ~/agents/soccer/brain.yaml")
    if p.returncode != 0:
        raise SystemExit(f"could not write the sim's brain.yaml:\n{p.stdout[-2000:]}")
    # team A (or everyone): their BRAIN_WS override, since the inventory's brain_ws is only z01.sh's default ($ZL_BRAIN)
    p = ctr(f"cd /ws/zl_robocup_sim && BRAIN_WS={a.brain_a} ./robocup_sim up --role brain")
    if p.returncode != 0:
        raise SystemExit(f"team A brains failed to start:\n{p.stdout[-2000:]}")
    if split:  # team B: a roster that puts only B on this host, and their BRAIN_WS override for its workspace
        write_roster(a.players, ZL_SIM / "roster_b.local.yaml", {"A": OTHER_HOST, "B": "sim-host"})
        p = ctr(f"cd /ws/zl_robocup_sim && BRAIN_WS={a.brain_b} ./robocup_sim up --role brain "
                f"--roster /ws/zl_robocup_sim/roster_b.local.yaml")
        if p.returncode != 0:
            raise SystemExit(f"team B brains failed to start:\n{p.stdout[-2000:]}")
    # the brains' GameController receiver (v20 or v12 on 3838) publishes /soccer/game_controller with their messages
    ctr_bg(f"bash -c {shlex.quote(f'source {a.brain_a}/install/setup.bash && exec ros2 run brain game_controller_node '
                                  f'--ros-args -p port:=3838 -p enable_ip_white_list:=false')}",
           f"{cdir}/{tag}.receiver.log", 100)
    ctr_bg(f"python3 /ws/soccerSim/docker/z01/z01_gc.py --half-minutes {a.half_minutes} "
           f"--ready-secs {a.ready_secs} --hold --start-file {cdir}/{tag}.start --gc-port 3838 "
           f"--status {cdir}/{tag}.status.json --exit-when-finished"
           + (f" --control-port {a.control_port}" if a.control_port else ""), f"{cdir}/{tag}.gc.log", 10)
    time.sleep(a.boot_secs)
    if "全部机器人已站立" not in z01("sim", "standup", check=False):  # "all robots standing"
        log("standup incomplete; retrying once")
        time.sleep(5)
        z01("sim", "standup", check=False)
    meta = {"profile": "z01", "match": n, "seed": n, "half_minutes": a.half_minutes, "players": a.players,
            "home_brain": brain_label(a.brain_a), "away_brain": brain_label(a.brain_b),
            "home_brain_path": str(a.brain_a), "away_brain_path": str(a.brain_b)}
    # the recorder reads the score off /soccer/game_controller: decode it with the brains' messages
    overlay = f"source {a.brain_a}/install/setup.bash && "
    ctr_bg(f"bash -c {shlex.quote(overlay + f'exec python3 /ws/soccerSim/docker/z01/z01_recorder.py --out {cdir}/{tag} --meta {shlex.quote(json.dumps(meta))}')}",
           f"{cdir}/{tag}.rec.log", 10)
    time.sleep(2.0)
    start_flag.touch()
    limit = 2 * (a.half_minutes * 60 + a.ready_secs + 30) + a.timeout_extra
    deadline = time.monotonic() + limit
    last = ""
    while time.monotonic() < deadline:
        st = read_status(status)
        if st.get("finished"):
            break
        line = f"H{2 - st.get('first_half', 1)} {st.get('secs_remaining')}s left {st.get('score')} {st.get('last_event')}"
        if line != last and st:
            log(line)
            last = line
        time.sleep(5)
    else:
        log(f"timeout after {limit:.0f} s")
    kill_extras("INT")   # recorder writes its .json on SIGINT
    time.sleep(3)
    z01("sim", "down", check=False, quiet=True)
    kill_extras("KILL")
    js = out_dir / f"{tag}.json"
    doc = json.loads(js.read_text()) if js.exists() else {"meta": {}}
    m = doc.get("meta", {})
    row = {"tag": tag, "players": a.players,
           "brain_a": brain_label(a.brain_a), "brain_b": brain_label(a.brain_b),
           "half_minutes": a.half_minutes, "goals_home": m.get("goals_home"), "goals_away": m.get("goals_away"),
           "play_s": m.get("play_s"), "wall_s": round(time.monotonic() - t_wall, 1)}
    log(f"match {tag} done: {row}")
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--players", type=int, choices=sorted(ROSTERS), default=3, help="per team")
    ap.add_argument("--half-minutes", type=float, default=10.0)
    ap.add_argument("--matches", type=int, default=1)
    ap.add_argument("--viewer", action="store_true",
                    help="open their MuJoCo window (needs the container started with a display; z01.sh does that)")
    ap.add_argument("--brain-a", type=Path, default=ZL_BRAIN,
                    help="team A (home) brain: zl_robocup_brain_demo or a fork of it (default: the public demo)")
    ap.add_argument("--brain-b", type=Path, default=ZL_BRAIN, help="team B (away) brain (default: the public demo)")
    ap.add_argument("--no-build", action="store_true", help="don't (incrementally) build the brains first")
    ap.add_argument("--control-port", type=int, default=0,
                    help="serve the launcher Control-tab API on 127.0.0.1:PORT during the match (0 = off)")
    ap.add_argument("--ready-secs", type=float, default=20.0)
    ap.add_argument("--boot-secs", type=float, default=8.0, help="wait after up before standup")
    ap.add_argument("--timeout-extra", type=float, default=180.0)
    ap.add_argument("--tag", default="z01")
    ap.add_argument("--out-dir", default=str(SOCCERSIM / "results/z01"))
    a = ap.parse_args()
    if subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", os.environ.get("Z01_CONTAINER", "soccersim-z01")],
                      text=True, capture_output=True).stdout.strip() != "true":
        z01("start")
    if (Path(a.out_dir) / f"{a.tag}_1.trace.jsonl").exists():  # never overwrite an earlier run's traces
        a.tag = f"{a.tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    a.brain_a = a.brain_a.expanduser().resolve()
    a.brain_b = a.brain_b.expanduser().resolve()
    for b in dict.fromkeys((a.brain_a, a.brain_b)):  # each distinct brain once
        if not (b / "build.sh").is_file() or not (b / "src/brain").is_dir():
            raise SystemExit(f"{b} is not a zl_robocup_brain_demo checkout")
    check_brains(a.brain_a, a.brain_b, built=False)  # before spending a build on a pairing that can't play
    for b in dict.fromkeys((a.brain_a, a.brain_b)):
        if not a.no_build:
            log(f"building brain {b} (incremental)")
            z01("build-brain", str(b), quiet=True)
    check_brains(a.brain_a, a.brain_b)
    def on_term(*_):  # the launcher's stop escalates SIGINT -> SIGTERM: tear down either way
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    rows = []
    try:
        for n in range(1, a.matches + 1):
            rows.append(play_one(a, n))
    except KeyboardInterrupt:
        log("interrupted: tearing down")
        kill_extras("INT"); time.sleep(2)
        z01("sim", "down", check=False, quiet=True); kill_extras("KILL")
        sys.exit(130)
    csv_path = Path(a.out_dir) / "z01_matches.csv"
    if csv_path.exists():  # columns changed since that file was started: keep it aside rather than misalign rows
        with csv_path.open() as f:
            if next(csv.reader(f), None) != list(rows[0]):
                csv_path.rename(csv_path.with_name(f"z01_matches.{time.strftime('%Y%m%d_%H%M%S')}.csv"))
    new = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    log(f"{len(rows)} match(es) -> {csv_path}")


if __name__ == "__main__":
    main()
