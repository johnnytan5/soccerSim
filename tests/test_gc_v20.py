import pytest

from soccer_sim.gc_v20 import NO_TEAM, SUBSTITUTE, V20_SIZE, GcV20, RobotV20, TeamV20


def test_round_trip_and_layout():
    teams = [TeamV20(teamNumber=29, score=2, players=[RobotV20(penalty=SUBSTITUTE)]), TeamV20(teamNumber=39)]
    pkt = GcV20(packetNumber=300, playersPerTeam=3, state=3, secsRemaining=-5, secondaryTime=40000, teams=teams)
    data = pkt.pack()
    assert len(data) == V20_SIZE == 158 and data[:5] == b"RGme\x14"
    back = GcV20.unpack(data)
    assert back.packetNumber == 300 & 0xFF and back.secsRemaining == -5 and back.secondaryTime == 32767
    assert back.kickingTeam == NO_TEAM and back.teams[0].score == 2 and back.teams[0].players[0].penalty == SUBSTITUTE
    assert len(back.teams[0].players) == 20 and back.teams[1].teamNumber == 39


@pytest.mark.parametrize("data", [b"", b"RGme\x0c" + bytes(153), b"XXXX\x14" + bytes(153)])
def test_unpack_rejects_other_packets(data):
    with pytest.raises(ValueError):
        GcV20.unpack(data)
