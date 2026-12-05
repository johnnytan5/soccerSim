"""Checks shown before launch. Each is (level, text); level is "ok", "warn" or "fail" (fail blocks launch)."""
from __future__ import annotations

import importlib.util
import os
import shutil
import socket
from dataclasses import dataclass
from pathlib import Path

from . import brains
from .config import LaunchConfig
from .rcap import RcapInfo
from .store import project_root

MODEL = Path("vendor/models/sim_data_det_0126.onnx")
Z01_MATCH = Path("docker/z01/z01_match.py")


@dataclass(frozen=True)
class Check:
    level: str
    text: str
    fix: str = ""  # Tools task that fixes it, e.g. "fetch-models"


def port_free(port: int) -> bool:
    if port <= 0:
        return True
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def run(cfg: LaunchConfig, info: RcapInfo, stale: bool, root: Path | None = None,
        env: dict[str, str] | None = None, platform: str | None = None) -> list[Check]:
    root = root or project_root()
    env = os.environ if env is None else env
    platform = platform or os.uname().sysname
    out: list[Check] = []
    for problem in cfg.validate():
        out.append(Check("fail", problem))
    if cfg.simulator == "z01":  # Zoomlion's stack in docker: no RCAP clone, build, YOLO model or brain folders
        return out + _z01_checks(cfg, root)
    if info.valid:
        where = info.branch or ("detached " + info.sha)
        out.append(Check("ok", f"rcap: {info.root} ({where}{' +local changes' if info.dirty else ''})"))
    else:
        out.append(Check("fail", f"rcap clone not found at {info.root} (no src/brain); set the path in Advanced"))
    if (root / MODEL).is_file():
        out.append(Check("ok", "YOLO ball model present"))
    elif cfg.ball_detector == "yolo":
        out.append(Check("fail", f"missing {MODEL}", fix="fetch-models"))
    else:
        out.append(Check("warn", f"missing {MODEL} (not needed for ground_truth)"))
    for team, folder in brains.team_folders(cfg).items():
        if Path(folder, "src", "brain").is_dir():
            out.append(Check("ok", f"{team} brain: {folder} (built into ros_ws_brains/{brains.sanitize(folder)} if stale)"))
        else:
            out.append(Check("fail", f"{team} brain folder {folder} has no src/brain"))
    out.append(Check("warn", "build is stale: it will be rebuilt first") if stale else Check("ok", "build is up to date"))
    if cfg.viewer and platform == "Linux" and not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")) \
            and not Path("/tmp/.X11-unix/X0").exists():
        out.append(Check("warn", "viewer is on but no display found (DISPLAY/WSLg)"))
    if cfg.viewer and cfg.graphics == "cpu":
        if platform == "Darwin":
            out.append(Check("warn", "graphics: CPU only applies on Linux; the viewer on macOS always uses the system's graphics"))
        else:
            out.append(Check("warn", "the viewer is drawn by the CPU (software rendering) and will be slow with several robots; "
                                     "GPU is the default"))
    if cfg.is_match:
        out += _match_checks(cfg, platform)
    elif cfg.ros_domain_id is None and not env.get("ROS_DOMAIN_ID"):
        out.append(Check("warn", "default ROS domain: two sims at once would cross-talk (set a ROS_DOMAIN_ID)"))
    return out


def _z01_checks(cfg: LaunchConfig, root: Path) -> list[Check]:
    out = [Check("ok", "docker found") if shutil.which("docker") else
           Check("fail", "docker not found on PATH (the Z01 stack runs in a ROS 2 Humble container)")]
    if (root / Z01_MATCH).is_file():
        out.append(Check("ok", f"Z01 match script: {Z01_MATCH} (image built on first run by docker/z01/z01.sh)"))
    else:
        out.append(Check("fail", f"missing {Z01_MATCH}"))
    folders = brains.team_folders(cfg)
    if folders:
        mount = Path(os.environ.get("Z01_ROBOTEDGE") or "~/GitHub/Robotedge").expanduser().resolve()
        for team, folder in folders.items():
            path = Path(folder)
            if not (path / "build.sh").is_file() or not (path / "src" / "brain").is_dir():
                out.append(Check("fail", f"{team} brain folder {folder} is not a zl_robocup_brain_demo checkout "
                                         "(needs build.sh and src/brain)"))
            elif not path.resolve().is_relative_to(mount):
                out.append(Check("fail", f"{team} brain folder {folder} is outside {mount}, the folder mounted into "
                                         "the Z01 container: move it there or set Z01_ROBOTEDGE"))
            else:
                out.append(Check("ok", f"{team} brain: {folder}"))
        out.append(Check("ok", "Z01 brains are built (incrementally) by z01_match.py at launch"))
    gc = _z01_gc_check(root, folders)
    if gc is not None:
        out.append(gc)
    return out


def _z01_gc_check(root: Path, folders: dict[str, str]) -> Check | None:
    """Both teams read one /soccer/game_controller topic, published by the home brain's game_controller_node, so
    their GameController messages must match (z01_match.py checks again at launch, once the brains are built)."""
    try:
        spec = importlib.util.spec_from_file_location("_z01_match", root / Z01_MATCH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        home = Path(folders.get("home", str(mod.ZL_BRAIN)))
        away = Path(folders.get("away", str(mod.ZL_BRAIN)))  # z01_match.py: both default to the public demo
        if not folders or not all(any(mod.gc_layout(b / mod.GC_MSG_DIR)) for b in (home, away)):
            return None  # the defaults, or a folder that isn't a checkout (reported above)
        mod.check_brains(home, away, built=False)
    except SystemExit as e:
        return Check("fail", str(e))
    except Exception:  # noqa: BLE001 - a missing clone is reported elsewhere; z01_match.py checks again at launch
        return None
    return Check("ok", f"{home.name} and {away.name} share their GameController messages")


def _has_default_route(route_file: str = "/proc/net/route") -> bool:
    try:
        with open(route_file) as f:
            return any(line.split()[1] == "00000000" for line in list(f)[1:] if len(line.split()) > 1)
    except OSError:
        return True  # cannot tell (not Linux): do not nag


def _match_checks(cfg: LaunchConfig, platform: str) -> list[Check]:
    n = len(cfg.players)
    out = [Check("ok", f"match: {sum(p.get('team') == 'home' for p in cfg.players)} home, "
                       f"{sum(p.get('team') == 'away' for p in cfg.players)} away ({n} robot{'s' if n != 1 else ''}, one ROS domain each)")]
    if cfg.ball_detector == "yolo" and n > 1:
        total = 25 if n <= 5 else 12.5  # camera frames the sim can render per second while holding 50 Hz
        out.append(Check("warn", f"YOLO with {n} robots: the sim can render about {total:g} camera frames a second in "
                                 f"total, so each robot's camera updates only {total / n:.1f} times a second. "
                                 "Ground truth ball gives every robot full-rate perception"))
    if cfg.detailed_bodies and cfg.viewer and n > 2:
        out.append(Check("warn", f"detailed robot bodies: {n} robots are about {n} million triangles, so the viewer "
                                 "will trail the sim. The simple team-coloured bodies stay smooth"))
    if platform == "Linux" and not _has_default_route():
        out.append(Check("warn", "no network route: teammates find each other over UDP and may not connect "
                                 "(connect to any network, even without internet)"))
    return out


def blocking(checks: list[Check]) -> list[Check]:
    return [c for c in checks if c.level == "fail"]
