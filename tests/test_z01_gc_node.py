"""Z01 brains: both teams must share the GameController messages that brain A's game_controller_node publishes."""
import dataclasses
import importlib.util
import shutil
from pathlib import Path

import pytest

from soccer_launcher import preflight, rcap
from soccer_launcher.config import PRESETS

SRC = Path(__file__).resolve().parent.parent / "docker" / "z01" / "z01_match.py"
V12_TEAM = "uint8 team_number  # unique\nuint8 score\nRobotInfo[] players\n"
V20_TEAM = V12_TEAM + "\n# HSL v20\nuint8 goalkeeper_colour\nuint16 message_budget\n"
DATA = "uint8 state\nTeamInfo[2] teams\n"
ROBOT = "uint8 penalty\n"


def _brain(root: Path, team: str = V20_TEAM, gc_node: bool = True) -> Path:
    d = root / "src/interface/game_controller_interface/msg"
    d.mkdir(parents=True)
    (d / "GameControlData.msg").write_text(DATA)
    (d / "TeamInfo.msg").write_text(team)
    (d / "RobotInfo.msg").write_text(ROBOT)
    (root / "src/brain").mkdir(parents=True)
    (root / "build.sh").write_text("")
    if gc_node:
        node = root / "install/brain/lib/brain/game_controller_node"
        node.parent.mkdir(parents=True)
        node.write_text("")
    return root


@pytest.fixture
def z01():
    spec = importlib.util.spec_from_file_location("z01_match_under_test", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_defaults_are_the_public_demo(z01):
    assert z01.ZL_BRAIN.name == "zl_robocup_brain_demo"


def test_same_messages_play(z01, tmp_path):
    demo = _brain(tmp_path / "demo")
    # comments and blank lines don't count: only the fields do
    fork = _brain(tmp_path / "fork", team="# header\n" + V20_TEAM.replace("  # unique", "") + "\n\n", gc_node=False)
    z01.check_brains(fork, demo, built=False)
    z01.check_brains(demo, fork)  # brain A provides the node


def test_brain_a_without_the_receiver_is_refused(z01, tmp_path):
    old = _brain(tmp_path / "old", gc_node=False)
    z01.check_brains(old, old, built=False)
    with pytest.raises(SystemExit, match="builds no brain/game_controller_node"):
        z01.check_brains(old, old)


def test_mixed_messages_are_refused(z01, tmp_path):
    old = _brain(tmp_path / "old", team=V12_TEAM)
    demo = _brain(tmp_path / "demo")
    with pytest.raises(SystemExit, match="different GameController messages"):
        z01.check_brains(demo, old, built=False)


def test_not_a_checkout_is_refused(z01, tmp_path):
    (tmp_path / "bare").mkdir()
    with pytest.raises(SystemExit, match="not a zl_robocup_brain_demo checkout"):
        z01.check_brains(tmp_path / "bare", _brain(tmp_path / "demo"), built=False)


def test_sim_brain_yaml_sets_the_sim_field(z01):
    import yaml
    doc = yaml.safe_load(z01.SIM_BRAIN_YAML)
    assert doc["brain_node"]["ros__parameters"]["game"]["field_type"] == "adult_size"


FORK = next(p for p in PRESETS if "fork vs the demo" in p.name).config


def test_fork_preset_is_valid():
    assert FORK.simulator == "z01" and FORK.validate() == []
    assert FORK.home_brain_root.endswith("my_brain_fork") and FORK.away_brain_root == ""


def _preflight(cfg, root, monkeypatch):
    (root / "docker" / "z01").mkdir(parents=True, exist_ok=True)
    shutil.copy(SRC, root / "docker" / "z01" / "z01_match.py")
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "/usr/bin/docker")
    return preflight.run(cfg, rcap.inspect(root), True, root, env={}, platform="Linux")


def test_preflight_gc_messages(tmp_path, monkeypatch):
    monkeypatch.setenv("Z01_ROBOTEDGE", str(tmp_path))
    demo, fork, old = _brain(tmp_path / "demo"), _brain(tmp_path / "fork"), _brain(tmp_path / "old", team=V12_TEAM)
    root = tmp_path / "soccerSim"

    same = dataclasses.replace(FORK, home_brain_root=str(fork), away_brain_root=str(demo))
    checks = _preflight(same, root, monkeypatch)
    assert preflight.blocking(checks) == []
    assert any("share their GameController messages" in c.text for c in checks)

    mixed = dataclasses.replace(FORK, home_brain_root=str(fork), away_brain_root=str(old))
    assert any("different GameController messages" in c.text
               for c in preflight.blocking(_preflight(mixed, root, monkeypatch)))
