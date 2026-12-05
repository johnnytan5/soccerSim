import os
import dataclasses

import pytest

from soccer_launcher import command, preflight, rcap
from soccer_launcher.config import PRESETS, LaunchConfig, _match, _players

PRESET = next(p for p in PRESETS if p.name.startswith("Z01 3v3")).config


def test_preset_is_valid():
    assert PRESET.simulator == "z01" and PRESET.validate() == []


@pytest.mark.parametrize("cfg, fragment", [
    (_match(_players((1, 2, 3), (1, 2)), simulator="z01"), "1v1, 2v2 or 3v3"),
    (_match(_players((1, 2, 3, 4), (1, 2, 3, 4)), simulator="z01"), "1v1, 2v2 or 3v3"),
    (_match(_players((1, 2, 3)), simulator="z01"), "1v1, 2v2 or 3v3"),
    (_match(_players((1, 2, 3), (1, 2, 3)), simulator="z01", continuous=True), "two halves"),
    (LaunchConfig(simulator="z01"), "runs matches"),
])
def test_invalid(cfg, fragment):
    assert any(fragment in e for e in cfg.validate())


def test_one_vs_one_is_valid():
    assert _match(_players((1,), (1,)), simulator="z01").validate() == []


def test_build_command():
    argv, env = command.build_command(PRESET)
    assert argv == ["python3", "docker/z01/z01_match.py", "--players", "3", "--half-minutes", "10", "--matches", "1",
                    "--tag", "launcher", "--viewer"]
    assert env == {}
    assert "z01_match.py" in command.render(PRESET)


def test_build_command_headless():
    argv, _ = command.build_command(dataclasses.replace(PRESET, viewer=False))
    assert "--viewer" not in argv


def test_from_dict_round_trip():
    cfg = dataclasses.replace(PRESET, home_brain_root="~/GitHub/Robotedge/my_brain_fork")
    back = LaunchConfig.from_dict(cfg.to_dict())
    assert (back.simulator, back.home_brain_root) == ("z01", cfg.home_brain_root)
    # configs saved before the GC translator was dropped still load
    assert LaunchConfig.from_dict({**cfg.to_dict(), "z01_referee": "zl", "z01_gc_version": "v12"}) == cfg


def test_preflight_needs_docker_not_rcap(tmp_path, monkeypatch):
    info = rcap.inspect(tmp_path)  # no rcap clone here
    (tmp_path / "docker" / "z01").mkdir(parents=True)
    script = tmp_path / "docker" / "z01" / "z01_match.py"
    script.write_text("")
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "/usr/bin/docker")
    checks = preflight.run(PRESET, info, True, tmp_path, env={}, platform="Linux")
    assert preflight.blocking(checks) == []
    assert not any("rcap" in c.text or "build" in c.text for c in checks)
    monkeypatch.setattr(preflight.shutil, "which", lambda name: None)
    assert any("docker" in c.text for c in preflight.blocking(preflight.run(PRESET, info, True, tmp_path, env={})))
    script.unlink()
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "/usr/bin/docker")
    assert any("z01_match.py" in c.text for c in preflight.blocking(preflight.run(PRESET, info, True, tmp_path, env={})))


def test_no_preset_uses_the_old_demo_copy():
    assert not any("demo_b" in p.config.home_brain_root + p.config.away_brain_root for p in PRESETS)


def test_build_command_brains_and_control_port(tmp_path):
    base, _ = command.build_command(PRESET)
    assert "--brain-a" not in base and "--brain-b" not in base and "--control-port" not in base
    cfg = dataclasses.replace(PRESET, home_brain_root="~/a", away_brain_root=str(tmp_path / "b"))
    argv, env = command.build_command(cfg, web_port=4567)
    assert argv[:len(base)] == base and env == {}
    assert argv[len(base):] == ["--brain-a", os.path.expanduser("~/a"), "--brain-b", str(tmp_path / "b"),
                                "--control-port", "4567"]
    only_b, _ = command.build_command(dataclasses.replace(PRESET, away_brain_root="~/b"))
    assert "--brain-a" not in only_b and only_b[-2:] == ["--brain-b", os.path.expanduser("~/b")]


def _checkout(path):
    (path / "src" / "brain").mkdir(parents=True)
    (path / "build.sh").write_text("")
    return path


def _z01_preflight(cfg, tmp_path, monkeypatch):
    (tmp_path / "docker" / "z01").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docker" / "z01" / "z01_match.py").write_text("")
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "/usr/bin/docker")
    return preflight.run(cfg, rcap.inspect(tmp_path), True, tmp_path, env={}, platform="Linux")


def test_preflight_brain_folders(tmp_path, monkeypatch):
    mount = tmp_path / "mount"
    monkeypatch.setenv("Z01_ROBOTEDGE", str(mount))
    good = _checkout(mount / "brain_a")
    cfg = dataclasses.replace(PRESET, home_brain_root=str(good), away_brain_root=str(good))
    checks = _z01_preflight(cfg, tmp_path, monkeypatch)
    assert preflight.blocking(checks) == []
    assert any("incrementally" in c.text for c in checks)

    missing = dataclasses.replace(cfg, away_brain_root=str(mount / "nope"))
    assert any("away" in c.text and "zl_robocup_brain_demo" in c.text
               for c in preflight.blocking(_z01_preflight(missing, tmp_path, monkeypatch)))

    (mount / "bare").mkdir()
    bare = dataclasses.replace(cfg, home_brain_root=str(mount / "bare"))
    assert any("home" in c.text for c in preflight.blocking(_z01_preflight(bare, tmp_path, monkeypatch)))

    outside = _checkout(tmp_path / "elsewhere")
    out_cfg = dataclasses.replace(cfg, home_brain_root=str(outside))
    blocked = preflight.blocking(_z01_preflight(out_cfg, tmp_path, monkeypatch))
    assert any("Z01_ROBOTEDGE" in c.text and "outside" in c.text for c in blocked)


def test_preflight_no_brain_checks_without_folders(tmp_path, monkeypatch):
    checks = _z01_preflight(PRESET, tmp_path, monkeypatch)
    assert not any("brain" in c.text for c in checks)
