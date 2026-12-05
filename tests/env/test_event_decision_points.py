"""Decision points for robbing a kan and for multiple ron, in both modes.

Each position is an mjai script with every hand visible. Event mode feeds it through
``apply_event`` and checks which seats are offered a win, with and without
``validate_actions``; with it on, every action must be legal (``last_error`` stays
``None``). Self-play mode replays the script up to the decision, then lets ``step()``
play the kan or discard and the wins, and checks the ``hora`` events it logs.
"""

import json
from typing import Any

import pytest

from riichienv import Action, ActionType, GameRule, RiichiEnv

Event = dict[str, Any]
Case = tuple[list[Event], Event, list[int]]


def _kyoku(tehais: list[str]) -> list[Event]:
    return [
        {"type": "start_game", "id": 0},
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000] * 4,
            "dora_marker": "F",
            "tehais": [hand.split() for hand in tehais],
        },
    ]


def _tsumo(actor: int, pai: str) -> Event:
    return {"type": "tsumo", "actor": actor, "pai": pai}


def _dahai(actor: int, pai: str, tsumogiri: bool = False) -> Event:
    return {"type": "dahai", "actor": actor, "pai": pai, "tsumogiri": tsumogiri}


def _hora(actor: int, target: int) -> Event:
    return {"type": "hora", "actor": actor, "target": target}


# Seat 1 pons the dealer's 6p, then draws the fourth 6p and adds it to the pon. Seat 3
# waits on 3p/6p with tanyao; it let the first 6p go when seat 1 called, but discarding
# afterwards cleared that furiten, so it may rob the kan.
CHANKAN = [
    *_kyoku(
        [
            "1m 9m 1p 9p 1s 9s E S W N P 2p 6p",
            "6p 6p 2m 2m 2m 7s 7s 7s 3p 3p 3p 8m 8m",
            "1m 9m 1p 9p 1s 9s E E S S W W N",
            "4p 5p 3m 4m 5m 6m 7m 8m 2s 3s 4s 5s 5s",
        ]
    ),
    _tsumo(0, "C"),
    _dahai(0, "6p"),
    {"type": "pon", "actor": 1, "target": 0, "pai": "6p", "consumed": ["6p", "6p"]},
    _dahai(1, "8m"),
    _tsumo(2, "P"),
    _dahai(2, "P", tsumogiri=True),
    _tsumo(3, "9s"),
    _dahai(3, "9s", tsumogiri=True),
    _tsumo(0, "F"),
    _dahai(0, "F", tsumogiri=True),
    _tsumo(1, "6p"),
]
CHANKAN_KAN = {"type": "kakan", "actor": 1, "pai": "6p"}

# The dealer declares a closed kan of North; seat 3 waits on North for kokushi musou.
KOKUSHI_ANKAN = [
    *_kyoku(
        [
            "N N N 2m 3m 5m 6m 8m 2p 4p 6p 7s 8s",
            "3p 3p 3p 4s 4s 4s 6m 6m 6m 2s 2s 7p 7p",
            "5s 5s 5s 8p 8p 8p 4m 4m 4m 3s 3s 6s 6s",
            "1m 9m 1p 9p 1s 9s E S W P F C C",
        ]
    ),
    _tsumo(0, "N"),
]
KOKUSHI_KAN = {"type": "ankan", "actor": 0, "consumed": ["N", "N", "N", "N"]}

# The dealer's first discard is 5p. Seats 1, 2 and 3 all wait on it with tanyao; in the
# double-ron position seat 3 holds 9p 1s instead of 6p 7p and cannot win.
_RON_HANDS = [
    "1m 9m 1p 9p 1s 9s E E S S W W 5p",
    "2m 3m 4m 5m 6m 7m 2s 3s 4s 6s 7s 8s 5p",
    "3p 4p 6p 7p 8p 3m 4m 5m 6m 7m 8m 8s 8s",
]
TRIPLE_RON = [
    *_kyoku([*_RON_HANDS, "6p 7p 2p 3p 4p 4m 5m 6m 5s 5s 5s 3s 3s"]),
    _tsumo(0, "N"),
]
DOUBLE_RON = [
    *_kyoku([*_RON_HANDS, "9p 1s 2p 3p 4p 4m 5m 6m 5s 5s 5s 3s 3s"]),
    _tsumo(0, "N"),
]
RON_DISCARD = _dahai(0, "5p")

CASES: dict[str, Case] = {
    "chankan": (CHANKAN, CHANKAN_KAN, [3]),
    "kokushi_ankan": (KOKUSHI_ANKAN, KOKUSHI_KAN, [3]),
    "double_ron": (DOUBLE_RON, RON_DISCARD, [1, 2]),
    "triple_ron": (TRIPLE_RON, RON_DISCARD, [1, 2, 3]),
}


def _replay(events: list[Event], validate: bool = True) -> RiichiEnv:
    env = RiichiEnv(game_mode="4p-red-east", rule=GameRule.default_mjsoul(), validate_actions=validate)
    for i, event in enumerate(events):
        env.apply_event(event)
        assert env.last_error is None, f"event {i} {json.dumps(event)}: {env.last_error}"
    return env


def _offered(env: RiichiEnv, seat: int) -> list[Action]:
    return env.get_observations([seat])[seat].legal_actions()


def _legal(env: RiichiEnv, seat: int, event: Event) -> Action:
    """The legal action of `seat` that the table's `event` is."""
    for action in _offered(env, seat):
        offered = json.loads(action.to_mjai())
        if offered["type"] == event["type"] and all(
            offered.get(key) == event[key] for key in ("pai", "target") if key in event
        ):
            return action
    raise AssertionError(f"seat {seat} was not offered {json.dumps(event)}")


@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_event_mode_offers_the_win_and_accepts_every_winner(case: str, validate: bool) -> None:
    script, decision, winners = CASES[case]
    actor: int = decision["actor"]
    env = _replay([*script, decision], validate)
    for seat in range(4):
        offered = {a.action_type for a in _offered(env, seat)}
        if seat in winners:
            assert ActionType.RON in offered, f"seat {seat} may rob or ron"
        else:
            assert offered == set(), f"seat {seat} has nothing to decide"
    # The winners answer one after another; each later winner's decision point
    # survives the earlier `hora`.
    _replay([*script, decision, *(_hora(w, actor) for w in winners), {"type": "end_kyoku"}], validate)


def test_validate_actions_reports_an_illegal_action() -> None:
    illegal = [*DOUBLE_RON, RON_DISCARD, _hora(3, 0)]  # seat 3 cannot win on 5p
    env = _replay(illegal[:-1])
    assert env.validate_actions
    env.apply_event(illegal[-1])
    assert env.last_error is not None and "seat 3" in env.last_error

    env = _replay(illegal, validate=False)
    assert not env.validate_actions


def test_a_call_must_claim_the_last_discard() -> None:
    pon = CHANKAN[4]
    assert pon["type"] == "pon" and pon["target"] == 0
    env = _replay(CHANKAN[:4])
    env.apply_event(dict(pon, target=2))  # seat 0 discarded the 6p, not seat 2
    assert env.last_error is not None and "seat 1" in env.last_error


@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize("game_mode, seat", [("4p-red-half", 4), ("3p-red-half", 3)])
def test_a_win_by_an_unknown_seat_does_not_panic(game_mode: str, seat: int, validate: bool) -> None:
    env = RiichiEnv(game_mode=game_mode, validate_actions=validate)
    env.apply_event(_hora(seat, 0))
    env = RiichiEnv(game_mode=game_mode, validate_actions=validate)
    env.observe_event(_hora(seat, 0), 0)


@pytest.mark.parametrize("case", CASES)
def test_self_play_scores_every_winner(case: str) -> None:
    script, decision, winners = CASES[case]
    actor: int = decision["actor"]
    env = _replay(script)
    env.step({actor: _legal(env, actor, decision)})
    assert sorted(env.active_players) == winners
    logged = len(env.mjai_log)
    env.step({w: _legal(env, w, _hora(w, actor)) for w in winners})
    horas = [e for e in env.mjai_log[logged:] if e["type"] == "hora"]
    assert [(h["actor"], h["target"]) for h in horas] == [(w, actor) for w in winners]
    for hora in horas:
        assert hora["deltas"][hora["actor"]] > 0
        assert hora["deltas"][actor] < 0


def test_kakan_nobody_can_rob_goes_on_to_the_replacement_draw() -> None:
    # Seat 3 breaks its 3p/6p wait by discarding 4p, so no one may rob the kan.
    script = [_dahai(3, "4p") if e == _dahai(3, "9s", tsumogiri=True) else e for e in CHANKAN if e != _tsumo(3, "9s")]
    script.insert(script.index(_dahai(3, "4p")), _tsumo(3, "1m"))
    env = _replay([*script, CHANKAN_KAN])
    assert all(not _offered(env, seat) for seat in range(4))
    # The kan player is asked again only after the replacement draw.
    env = _replay([*script, CHANKAN_KAN, _tsumo(1, "2s")])
    assert _offered(env, 1)


def test_hidden_hands_get_no_decision_points() -> None:
    hidden = " ".join(["?"] * 13)
    env = _replay([*_kyoku([_RON_HANDS[0], hidden, hidden, hidden]), _tsumo(0, "N"), RON_DISCARD])
    assert all(not _offered(env, seat) for seat in (1, 2, 3))


def test_start_game_id_may_be_an_integer() -> None:
    _replay([{"type": "start_game", "id": 2}, {"type": "start_game", "id": "2"}])


def test_win_actions_carry_their_target() -> None:
    env = _replay([*TRIPLE_RON, RON_DISCARD])
    rons = [a for a in _offered(env, 1) if a.action_type == ActionType.RON]
    assert [a.target for a in rons] == [0]
    assert json.loads(rons[0].to_mjai()) == {"type": "hora", "actor": 1, "target": 0}
    assert Action(ActionType.TSUMO, actor=2, target=2).to_dict()["target"] == 2
