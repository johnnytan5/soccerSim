"""RoboCup GameController v20 packets (``RoboCupGameControlData`` version 20, 158 bytes, little-endian).

Standard library only. docker/z01/z01_gc.py sends these to the brain's GameController receiver
(zl_robocup_brain_demo's ``brain/game_controller_node``).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

HEADER = b"RGme"
VERSION = 20
NO_TEAM = 255
# v20 penalties used here
SUBSTITUTE = 13

_ROBOT20 = struct.Struct("<BBB")
_TEAM20_HEAD = struct.Struct("<6BHH")
_GC20_HEAD = struct.Struct("<4s10Bhh")
V20_TEAM_SIZE = _TEAM20_HEAD.size + 20 * _ROBOT20.size
V20_SIZE = _GC20_HEAD.size + 2 * V20_TEAM_SIZE
assert V20_TEAM_SIZE == 70 and V20_SIZE == 158 and _GC20_HEAD.size == 18


def _u8(v: int) -> int:
    return int(v) & 0xFF


@dataclass
class RobotV20:
    penalty: int = 0
    secsTillUnpenalised: int = 0
    cautions: int = 0


def _default_players20() -> list:
    return [RobotV20() for _ in range(20)]


@dataclass
class TeamV20:
    teamNumber: int = 0
    fieldPlayerColour: int = 0
    goalkeeperColour: int = 0
    goalkeeper: int = 1
    score: int = 0
    penaltyShot: int = 0
    singleShots: int = 0
    messageBudget: int = 0
    players: list = field(default_factory=_default_players20)

    def pack(self) -> bytes:
        out = [_TEAM20_HEAD.pack(_u8(self.teamNumber), _u8(self.fieldPlayerColour),
                                 _u8(self.goalkeeperColour), _u8(self.goalkeeper), _u8(self.score),
                                 _u8(self.penaltyShot), self.singleShots & 0xFFFF,
                                 self.messageBudget & 0xFFFF)]
        players = list(self.players)[:20]
        players += [RobotV20() for _ in range(20 - len(players))]
        for p in players:
            out.append(_ROBOT20.pack(_u8(p.penalty), _u8(p.secsTillUnpenalised), _u8(p.cautions)))
        return b"".join(out)

    @classmethod
    def unpack(cls, data: bytes) -> "TeamV20":
        if len(data) != V20_TEAM_SIZE:
            raise ValueError(f"TeamV20: expected {V20_TEAM_SIZE} bytes, got {len(data)}")
        tn, fc, gc, gk, sc, ps, ss, mb = _TEAM20_HEAD.unpack_from(data, 0)
        players = [RobotV20(*_ROBOT20.unpack_from(data, _TEAM20_HEAD.size + i * 3)) for i in range(20)]
        return cls(tn, fc, gc, gk, sc, ps, ss, mb, players)


def _default_teams20() -> list:
    return [TeamV20(), TeamV20()]


@dataclass
class GcV20:
    packetNumber: int = 0
    playersPerTeam: int = 0
    competitionType: int = 0
    stopped: int = 0
    gamePhase: int = 0
    state: int = 0
    setPlay: int = 0
    firstHalf: int = 1
    kickingTeam: int = NO_TEAM
    secsRemaining: int = 0
    secondaryTime: int = 0
    teams: list = field(default_factory=_default_teams20)

    def pack(self) -> bytes:
        head = _GC20_HEAD.pack(
            HEADER, VERSION, _u8(self.packetNumber), _u8(self.playersPerTeam), _u8(self.competitionType),
            _u8(self.stopped), _u8(self.gamePhase), _u8(self.state), _u8(self.setPlay),
            _u8(self.firstHalf), _u8(self.kickingTeam),
            max(-32768, min(32767, int(self.secsRemaining))),
            max(-32768, min(32767, int(self.secondaryTime))))
        teams = list(self.teams)[:2]
        teams += [TeamV20() for _ in range(2 - len(teams))]
        return head + b"".join(t.pack() for t in teams)

    @classmethod
    def unpack(cls, data: bytes) -> "GcV20":
        data = bytes(data)
        if len(data) != V20_SIZE or data[:4] != HEADER or data[4] != VERSION:
            raise ValueError(f"GcV20: not a {V20_SIZE}-byte v{VERSION} packet ({len(data)} bytes, {bytes(data[:5])!r})")
        (_, _ver, pn, ppt, ct, stopped, phase, state, sp, fh, kt, secs, sect) = _GC20_HEAD.unpack_from(data, 0)
        teams = [TeamV20.unpack(data[18 + i * V20_TEAM_SIZE: 18 + (i + 1) * V20_TEAM_SIZE]) for i in range(2)]
        return cls(pn, ppt, ct, stopped, phase, state, sp, fh, kt, secs, sect, teams)

