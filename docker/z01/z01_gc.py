#!/usr/bin/env python3
"""soccerSim's GameController refereeing a Zoomlion Z01 match, as a modern (v20) GameController over UDP.

Replaces their referee_ui (a v12 GC emulator) and match_manager (linesman):

    z01_gc.py --(v20 UDP :3838)--> the brain's game_controller_node --> /soccer/game_controller --> brains

It reads the ground-truth ball and robot poses on the zl internal domain (10), runs soccer_sim.game_controller
(clock, halves, kickoffs, goals, throw-ins, goal kicks, corners) and carries out its PlaceBall events on
/sim/set_ball_pose + /sim/set_ball_twist the way their match_manager does.

Frames. The GameController works in the "home frame of the current half": home defends -x in the first half and
+x in the second. Home is team A. Team A always attacks world -x in their sim (their brains ignore firstHalf and the
sim never swaps ends), so team A's frame is the world rotated 180 deg, and the GC frame is that in the first half and
the plain world in the second: world = -gc in half 1, world = gc in half 2.

With --control-port it also serves the launcher's Control tab (the RCAP sim's ControlServer API: GET /api/status,
POST /api/shoot, /api/reset_robot, /api/referee, /api/select) on 127.0.0.1. That API speaks team A's frame (home
defends -x, the trace frame): world = (-x, -y, yaw + pi). Robots are placed through /sim/set_robot_pose_0N, which
our sim patch adds (docker/z01/patches); {} resets a robot to their own sideline spawn (/reset_robot_0N).

Runs with the container's ROS 2 Humble Python (3.10). Needs /ws/soccerSim on PYTHONPATH for soccer_sim.
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import rclpy
from geometry_msgs.msg import Point, Pose2D, Vector3
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_srvs.srv import Trigger

from soccer_sim.config import FieldDims
from soccer_sim.game_controller import HOME, AWAY, SET_PLAYS, GameController, Goal, MatchCfg, PlaceBall, SwapSides
from soccer_sim.gc_v20 import SUBSTITUTE, GcV20, RobotV20, TeamV20
from soccer_sim.placement import robot_pose_from_dict
from soccer_sim.referee import STATES, name_of
from soccer_sim.shots import shot_from_dict

REFEREE_KEYS = {"state", "set_play", "kicking", "stopped", "action"}
CAPABILITIES = {"joystick": False, "shots": True, "place_robot": True, "reset_robot": True}

# Their sim's pitch (match_manager.py: goal lines |x| = 7.0, touch lines |y| = 4.5; brain FD_ADULTSIZE for the rest).
FIELD_Z01 = FieldDims(length=14.0, width=9.0, penalty_dist=2.1, goal_width=2.6, circle_radius=1.5,
                      penalty_area_length=3.0, penalty_area_width=5.8, goal_area_length=1.0, goal_area_width=4.0)
TOUCH_DIST_M = 0.70     # their linesman's touch radius (robot centre to ball; the Z01 is larger than the T2)
TOUCH_MAX_Z = 0.4
BALL_Z = 0.11
SPAWN_RESEND, SPAWN_INTERVAL = 4, 0.15
SEND_HZ = 2.0           # a real GameController broadcasts at 2 Hz


def load_roster(path: Path) -> tuple[list[dict], dict[str, int]]:
    import yaml
    doc = yaml.safe_load(path.read_text())
    robots = [r for r in doc.get("robots", []) if r.get("enabled")]
    m = doc.get("match") or {}
    mixed = {str(r.get("team", "A")).upper() for r in robots} == {"A", "B"}
    b = int(m.get("mixed_b_team_id", 39)) if mixed else int(m.get("team_b_id", 30))
    return robots, {"A": int(m.get("team_a_id", 29)), "B": b}


class Z01Referee(Node):
    def __init__(self, a, roster: list[dict], team_ids: dict[str, int]):
        super().__init__("z01_gc")
        self.roster, self.team_ids = roster, team_ids
        teams = tuple(t for t in (HOME, AWAY) if any((r["team"] == "A") == (t == HOME) for r in roster))
        self.cfg = MatchCfg(half_secs=a.half_minutes * 60.0, ready_secs=a.ready_secs, set_secs=a.set_secs,
                            hold_initial=a.hold, teams=teams, continuous=a.continuous)
        self.gc = GameController(self.cfg, time.monotonic(), field_dims=FIELD_Z01)
        self.lock = threading.Lock()
        self.ball: tuple[float, float, float] | None = None   # world frame
        self.pose: dict[str, tuple[float, float, float]] = {}  # world frame x, y, yaw
        self.selected = 0
        self.actions: list = []   # Control-tab requests, carried out on the ROS thread in _tick
        self.spawn: tuple[float, float, float, int] | None = None
        self._touch: str | None = None
        self.packet = 0
        self.events: list[str] = []
        self.dest = (a.gc_host, a.gc_port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.status_path = Path(a.status) if a.status else None

        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Point, "/sim/ball_pose", self._on_ball, be)
        for r in roster:
            self.create_subscription(Pose2D, f"/soccer/ground_truth_pose/{r['name']}",
                                     lambda m, n=r["name"], ta=(r["team"] == "A"): self._on_pose(n, ta, m), 10)
        # placement must be reliable: the sim's set_ball_pose subscription uses the default reliable QoS
        self.pub_ball = self.create_publisher(Point, "/sim/set_ball_pose", 10)
        self.pub_twist = self.create_publisher(Vector3, "/sim/set_ball_twist", 10)
        self.pub_robot = {r["name"]: self.create_publisher(Pose2D, f"/sim/set_robot_pose_{r['name'][-2:]}", 10)
                          for r in roster}
        self.reset_cli = {r["name"]: self.create_client(Trigger, f"/reset_robot_{r['name'][-2:]}") for r in roster}
        self.create_timer(0.01, self._tick)
        self.create_timer(1.0 / SEND_HZ, self._send)

    # ---- frames ------------------------------------------------------------------------------------------------
    def _sign(self) -> float:
        """world = sign * gc_frame."""
        return -1.0 if self.gc.first_half else 1.0

    def _on_ball(self, m: Point) -> None:
        with self.lock:
            self.ball = (m.x, m.y, m.z)

    def _on_pose(self, name: str, team_a: bool, m: Pose2D) -> None:
        # their relay publishes team A rotated 180 deg; store world xy
        with self.lock:
            self.pose[name] = (-m.x, -m.y, m.theta + math.pi) if team_a else (m.x, m.y, m.theta)

    # ---- referee loop ------------------------------------------------------------------------------------------
    def _last_touch(self) -> str | None:
        bx, by, bz = self.ball
        if bz > TOUCH_MAX_Z:
            return None
        best = None
        for r in self.roster:
            p = self.pose.get(r["name"])
            if p is None:
                continue
            d = math.hypot(p[0] - bx, p[1] - by)  # p = (x, y, yaw)
            if d < TOUCH_DIST_M and (best is None or d < best[0]):
                best = (d, HOME if r["team"] == "A" else AWAY)
        return best[1] if best else None

    def _tick(self) -> None:
        now = time.monotonic()
        with self.lock:
            actions, self.actions = self.actions, []
        for act in actions:  # outside the lock: publishing and service calls only
            act()
        with self.lock:
            if self.ball is None:
                return
            touch = self._last_touch()
            if touch is not None:
                self._touch = touch
            s = self._sign()
            ball_gc = (s * self.ball[0], s * self.ball[1], self.ball[2])
            events = self.gc.update(now, ball_gc, getattr(self, "_touch", None))
            for e in events:
                if isinstance(e, PlaceBall):
                    s = self._sign()  # after a SwapSides in the same update the frame has already flipped
                    self.spawn = (s * e.x, s * e.y, 0.0, SPAWN_RESEND)
                    self._touch = None
                    self._log(f"place ball ({s * e.x:+.2f}, {s * e.y:+.2f}) world: {e.why}")
                elif isinstance(e, Goal):
                    self._log(f"GOAL {e.team}  score {self.gc.score[HOME]}-{self.gc.score[AWAY]}")
                elif isinstance(e, SwapSides):
                    self._log("half time: GC frame flips (robots keep their ends)")
            self._service_spawn(now)

    def _service_spawn(self, now: float) -> None:
        if not self.spawn:
            return
        sx, sy, nt, left = self.spawn
        if left <= 0 or (abs(self.ball[0] - sx) < 0.08 and abs(self.ball[1] - sy) < 0.08):
            self.spawn = None
            return
        if now >= nt:
            self.pub_ball.publish(Point(x=sx, y=sy, z=BALL_Z))
            self.pub_twist.publish(Vector3())
            self.spawn = (sx, sy, now + SPAWN_INTERVAL, left - 1)

    def _log(self, msg: str) -> None:
        line = f"[z01_gc] t={self.gc.play_elapsed:7.1f} {'H1' if self.gc.first_half else 'H2'} {msg}"
        print(line, flush=True)
        self.events.append(line)

    # ---- v20 output --------------------------------------------------------------------------------------------
    def packet_v20(self, now: float) -> GcV20:
        snap = self.gc.snapshot(now)
        nums = {HOME: self.team_ids["A"], AWAY: self.team_ids["B"]}
        teams = []
        for side, letter in ((HOME, "A"), (AWAY, "B")):
            present = {int(r["player_id"]) for r in self.roster if r["team"] == letter}
            players = [RobotV20(penalty=0 if i + 1 in present else SUBSTITUTE) for i in range(20)]
            gk = next((int(r["player_id"]) for r in self.roster if r["team"] == letter and r.get("role") == "goal_keeper"), 1)
            teams.append(TeamV20(teamNumber=nums[side], fieldPlayerColour=0 if side == HOME else 1,
                                 goalkeeperColour=0 if side == HOME else 1, goalkeeper=gk,
                                 score=snap.score[side], players=players))
        self.packet = (self.packet + 1) & 0xFF
        return GcV20(packetNumber=self.packet, playersPerTeam=3, stopped=int(snap.stopped), gamePhase=0,
                     state=snap.state, setPlay=snap.set_play, firstHalf=int(snap.first_half),
                     kickingTeam=nums[snap.kicking_team], secsRemaining=snap.secs_remaining,
                     secondaryTime=snap.secondary_time, teams=teams)

    def _send(self) -> None:
        now = time.monotonic()
        with self.lock:
            pkt = self.packet_v20(now)
            status = {"state": pkt.state, "set_play": pkt.setPlay, "stopped": pkt.stopped, "first_half": pkt.firstHalf,
                      "secs_remaining": pkt.secsRemaining, "score": dict(self.gc.score),
                      "play_elapsed": round(self.gc.play_elapsed, 1), "last_event": self.gc.last_event,
                      "finished": self.finished()}
        self.sock.sendto(pkt.pack(), self.dest)
        if self.status_path:
            self.status_path.write_text(json.dumps(status))

    # ---- launcher Control tab (team A frame: world = (-x, -y, yaw + pi)) ----------------------------------------
    def _robot_idx(self, payload: dict) -> int:
        idx = int(payload.pop("robot", self.selected))
        if not 0 <= idx < len(self.roster):
            raise ValueError(f"robot must be 0-{len(self.roster) - 1}")
        return idx

    def on_select(self, payload: dict) -> None:
        self.selected = self._robot_idx(dict(payload))

    def on_joystick(self, _payload: dict) -> None:
        raise ValueError("z01: no manual driving (their control runtime takes walk commands from the brain only)")

    def on_shoot(self, payload: dict) -> None:
        if not payload:
            raise ValueError("z01: no shot panel; send x, y, speed, direction_deg, elevation_deg")
        s = shot_from_dict(payload)
        d, e = math.radians(s.direction_deg + 180.0), math.radians(s.elevation_deg)
        pos = Point(x=-s.x, y=-s.y, z=BALL_Z)
        vel = Vector3(x=s.speed * math.cos(e) * math.cos(d), y=s.speed * math.cos(e) * math.sin(d),
                      z=s.speed * math.sin(e))

        def act():
            self.pub_ball.publish(pos)
            self.pub_twist.publish(vel)
        with self.lock:
            self.spawn = None  # a manual placement wins over a pending referee placement
            self._touch = None
            self.actions.append(act)
        self._log(f"control: ball to ({pos.x:+.2f}, {pos.y:+.2f}) world at {s.speed:.1f} m/s")

    def on_reset_robot(self, payload: dict) -> None:
        payload = dict(payload)
        name = self.roster[self._robot_idx(payload)]["name"]
        if not payload:  # {} = their own reset: back to a sideline spawn spot
            cli = self.reset_cli[name]
            act = lambda: cli.call_async(Trigger.Request())  # noqa: E731
            self._log(f"control: reset {name} to a sideline spawn")
        else:
            x, y, yaw = robot_pose_from_dict(payload, FIELD_Z01)
            msg = Pose2D(x=-x, y=-y, theta=math.atan2(math.sin(yaw + math.pi), math.cos(yaw + math.pi)))
            pub = self.pub_robot[name]
            act = lambda: pub.publish(msg)  # noqa: E731
            self._log(f"control: place {name} at ({msg.x:+.2f}, {msg.y:+.2f}) world")
        with self.lock:
            self.actions.append(act)

    def on_referee(self, payload: dict) -> None:
        unknown = set(payload) - REFEREE_KEYS
        if unknown:
            raise ValueError(f"unknown referee fields: {sorted(unknown)}")
        payload = dict(payload)
        action = payload.pop("action", None)
        now = time.monotonic()
        with self.lock:
            if action == "kickoff":
                self.spawn = (0.0, 0.0, 0.0, SPAWN_RESEND)
                self.gc.override(now, state="READY")
            elif action == "next_half":
                self.gc.finish_half(now)
            elif action == "finish":
                self.gc.override(now, state="FINISHED")
            elif action is not None:
                raise ValueError(f"unknown referee action {action!r}")
            if payload:
                self.gc.override(now, **payload)

    def status(self) -> dict:
        now = time.monotonic()
        with self.lock:
            snap = self.gc.snapshot(now)
            robots = []
            for i, r in enumerate(self.roster):
                wx, wy, wyaw = self.pose.get(r["name"], (0.0, 0.0, 0.0))
                home = r["team"] == "A"
                robots.append({"index": i, "team": HOME if home else AWAY, "player_id": int(r["player_id"]),
                               "role": r.get("role", ""), "label": f"{'H' if home else 'A'}{r['player_id']}",
                               "x": -wx, "y": -wy, "yaw": math.atan2(math.sin(wyaw + math.pi), math.cos(wyaw + math.pi)),
                               "mode": "", "decision": "", "kicking": False, "manual": False, "fallen": False,
                               "posture": "standing", "name": r["name"]})
            ball = self.ball or (0.0, 0.0, 0.0)
            sel = robots[min(self.selected, len(robots) - 1)]
            return {
                "match": True, "sim": "z01", "capabilities": CAPABILITIES, "field": asdict(FIELD_Z01),
                "state": name_of(STATES, snap.state),
                "set_play": next((k for k, v in SET_PLAYS.items() if v == snap.set_play), "NONE"),
                "kicking_team": snap.kicking_team, "kicking": "us" if snap.kicking_team == HOME else "opponent",
                "stopped": snap.stopped, "set_play_secs_left": snap.secondary_time,
                "score": dict(snap.score), "raw_score": dict(snap.score), "packets": {},
                "first_half": snap.first_half, "secs_remaining": snap.secs_remaining,
                "continuous": self.cfg.continuous, "awaiting_start": snap.awaiting_start,
                "play_secs": self.gc.play_elapsed, "event": self.gc.last_event,
                "ball": {"x": -ball[0], "y": -ball[1]}, "robots": robots, "selected": sel["index"],
                "robot": {"x": sel["x"], "y": sel["y"], "yaw": sel["yaw"]}, "robot_mode": "",
                "visual_kick": False, "manual_drive": False, "decision": "",
                "shots": {"goal": 0, "no_goal": 0}, "last_shot": "", "hz": 100.0, "seed": 0,
                "worldmodel": {"available": False, "robots": []},
            }

    def finished(self) -> bool:
        return (not self.gc.first_half) and self.gc.state == 4

    def start(self) -> None:
        """READY now (with --hold the GC waits in INITIAL until this is called)."""
        with self.lock:
            self.gc.override(time.monotonic(), state="READY")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--roster", type=Path, default=Path("/ws/zl_robocup_sim/roster.local.yaml"))
    ap.add_argument("--half-minutes", type=float, default=10.0)
    ap.add_argument("--continuous", action="store_true", help="no halves: play until stopped")
    ap.add_argument("--ready-secs", type=float, default=20.0)
    ap.add_argument("--set-secs", type=float, default=3.0)
    ap.add_argument("--hold", action="store_true", help="stay in INITIAL until --start-file appears")
    ap.add_argument("--start-file", default="", help="with --hold: start the match once this file exists")
    ap.add_argument("--gc-host", default="127.0.0.1", help="where to send v20 (the brain's game_controller_node)")
    ap.add_argument("--gc-port", type=int, default=3838)
    ap.add_argument("--status", default="", help="write a JSON status line here every packet")
    ap.add_argument("--exit-when-finished", action="store_true")
    ap.add_argument("--control-port", type=int, default=0, help="serve the launcher Control-tab API here (0 = off)")
    a = ap.parse_args()
    roster_path = a.roster if a.roster.exists() else Path("/ws/zl_robocup_sim/roster.yaml")
    roster, team_ids = load_roster(roster_path)
    rclpy.init()
    node = Z01Referee(a, roster, team_ids)
    server = None
    if a.control_port:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros_ws/src/soccer_sim_bridge"))
        from soccer_sim_bridge.web import ControlServer  # stdlib only; its package __init__ pulls in nothing
        server = ControlServer(a.control_port, node.on_joystick, node.on_referee, node.on_shoot, node.status,
                               on_reset_robot=node.on_reset_robot, extra_routes={"/api/select": node.on_select})
        server.start()
        node._log(f"control API on 127.0.0.1:{server.port}")
    node._log(f"teams A={team_ids['A']} B={team_ids['B']} robots={[r['name'] for r in roster]} "
              f"half={a.half_minutes} min -> v20 {a.gc_host}:{a.gc_port}")
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if a.hold and a.start_file and node.gc.awaiting_start and Path(a.start_file).exists():
                node.start()
                node._log("start")
            if a.exit_when_finished and node.finished():
                node._send()
                break
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
