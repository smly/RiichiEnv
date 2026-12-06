"""Round-end scores in event mode. Replay evidence uses zero-based hand indices."""

import json
from pathlib import Path

import pytest

from riichienv import GameRule, RiichiEnv


def start_hand(scores, preset, kyotaku=0):
    rule = GameRule.default_tenhou() if preset == "tenhou" else GameRule.default_mjsoul()
    env = RiichiEnv(f"{len(scores)}p-red-half", rule=rule)
    env.apply_event({"type": "start_game"})
    env.apply_event(
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": kyotaku,
            "oya": 0,
            "dora_marker": "1p",
            "scores": scores,
            "tehais": [["?"] * 13 for _ in scores],
        }
    )
    return env


# The 22 wins that disagreed with apply_event() while verifying issue #278. Tenhou AGARI.sc
# gives the pre-payment scores and deltas in hundreds. Mahjong Soul RecordHule
# supplies delta_scores and scores directly. Only the scoring events are needed.
WIN_CASES = [
    json.loads(line) for line in (Path(__file__).parents[1] / "data/mjai_win_scores.jsonl").read_text().splitlines()
]


@pytest.mark.parametrize("case", WIN_CASES, ids=lambda c: f"{c['game']}-hand{c['hand']}")
@pytest.mark.parametrize("field", ["scores", "deltas"])
def test_recorded_win_scores(case, field):
    env = start_hand(case["start"], case["preset"], case["kyotaku"])
    for actor in case["accepted"]:
        env.apply_event({"type": "reach_accepted", "actor": actor})

    env.apply_event({"type": "hora", "actor": case["actor"], "target": case["target"], field: case[field]})
    assert env.scores() == case["scores"]
    assert env.score_deltas == case["deltas"]
    assert env.riichi_sticks == 0


def test_double_ron_with_individual_deltas():
    # Tenhou 2025032705gm-00a9-0000-bc27d1b8, hand 7. Seat 2 receives the deposit.
    env = start_hand([28100, 26500, 13200, 32200], "tenhou")
    env.apply_event({"type": "reach_accepted", "actor": 2})
    env.apply_event({"type": "hora", "actor": 2, "target": 1, "deltas": [0, -5200, 6200, 0]})
    assert env.scores() == [28100, 21300, 18400, 32200]

    env.apply_event({"type": "hora", "actor": 0, "target": 1, "delta": [1500, -1500, 0, 0]})
    assert env.scores() == [29600, 19800, 18400, 32200]
    assert env.score_deltas == [1500, -6700, 6200, 0]
    env.apply_event({"type": "end_kyoku"})
    assert env.scores() == [29600, 19800, 18400, 32200]


def test_double_ron_with_shared_final_scores():
    # Mahjong Soul 250627-647cbc00-9890-4541-acee-0f18c2e73844, hand 1.
    # RecordHule has one final scoreboard and one combined delta for both winners.
    env = start_hand([37500, 33500, 34000], "mjsoul")
    for actor in [1, 2, 0]:
        env.apply_event({"type": "reach_accepted", "actor": actor})
    for winner in [2, 0]:
        env.observe_event(
            {
                "type": "hora",
                "actor": winner,
                "target": 1,
                "scores": [54500, 6300, 44200],
                "deltas": [18000, -26200, 11200],
            },
            0,
        )
        assert env.scores() == [54500, 6300, 44200]
        assert env.score_deltas == [18000, -26200, 11200]
        assert env.riichi_sticks == 0


@pytest.mark.parametrize(
    ("preset", "start", "accepted", "deltas", "scores"),
    [
        # Tenhou 2025091523gm-00a9-0000-6317986c, hand 0.
        ("tenhou", [25000] * 4, [3], [-1000, -1000, -1000, 3000], [24000, 24000, 24000, 27000]),
        # Mahjong Soul 250627-77eebb60-33c5-4aeb-ae7b-2d5711dc84bc, hand 8.
        ("mjsoul", [55400, 26800, 22800], [2, 1], [-2000, 1000, 1000], [53400, 26800, 22800]),
    ],
)
@pytest.mark.parametrize("field", ["delta", "scores"])
def test_exhaustive_draw_with_riichi(preset, start, accepted, deltas, scores, field):
    env = start_hand(start, preset)
    for actor in accepted:
        env.apply_event({"type": "reach_accepted", "actor": actor})
    env.apply_event({"type": "ryukyoku", field: scores if field == "scores" else deltas})
    assert env.scores() == scores
    assert env.score_deltas == deltas
    assert env.riichi_sticks == len(accepted)


@pytest.mark.parametrize("n", [3, 4])
def test_ron_on_riichi_declaration_discard(n):
    env = start_hand([25000] * n, "tenhou")
    env.apply_event({"type": "reach", "actor": 0})
    env.apply_event({"type": "dahai", "actor": 0, "pai": "1s", "tsumogiri": True})
    env.apply_event({"type": "hora", "actor": 1, "target": 0, "deltas": [-8000, 8000, 0, 0][:n]})
    assert env.scores() == [17000, 33000, 25000, 25000][:n]


@pytest.mark.parametrize("event", [{"type": "hora", "actor": 1, "target": 2}, {"type": "ryukyoku"}])
@pytest.mark.parametrize("n", [3, 4])
def test_terminal_event_without_scores(n, event):
    env = start_hand([25000] * n, "mjsoul")
    env.apply_event({"type": "reach_accepted", "actor": 0})
    env.apply_event(event)
    assert env.done()
    assert env.scores() == [24000] + [25000] * (n - 1)
    assert env.riichi_sticks == 1


def test_sanma_ignores_the_unused_fourth_seat():
    env = start_hand([35000] * 3, "tenhou")
    env.apply_event({"type": "ryukyoku", "deltas": [-2000, 1000, 1000, 0]})
    assert env.scores() == [33000, 36000, 36000]


@pytest.mark.parametrize("deltas", [[8000, -8000], [8000, -8000, 2**31 - 1]])
def test_incomplete_or_overflowing_settlement_keeps_all_balances(deltas):
    env = start_hand([35000] * 3, "mjsoul", kyotaku=1)
    env.apply_event({"type": "hora", "actor": 0, "target": 1, "deltas": deltas})
    assert env.scores() == [35000] * 3
    assert env.score_deltas == [0] * 3
    assert env.riichi_sticks == 1
