import json
from pathlib import Path

import pytest

from riichienv import ActionType, GameRule, MjaiReplay, MjSoulReplay, RiichiEnv
from riichienv.convert import mjai_to_mpsz, mjai_to_mpsz_list, tid_to_mjai


def read_hand(tmp_path, events, preset="tenhou"):
    path = tmp_path / "hand.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return next(iter(MjaiReplay.from_jsonl(str(path), rule=preset).take_kyokus()))


def discards(obs):
    return {json.loads(a.to_mjai())["pai"] for a in obs.legal_actions() if a.action_type == ActionType.DISCARD}


def kuikae_events(players, call, consumed):
    hands = [
        "1s 2s 3s 5s 7s 8s 9s E S W P C F".split(),
        [*consumed, *"1p 4p 7p 9p 1m 9m 2s 3s 5s 6s P".split()],
        "1s 1s 3s 4s 5s 6s 8s 9s E S W P C".split(),
        "1m 9m 2p 3p 7p 8p 2s 4s 6s E S F C".split(),
    ][:players]
    events = [
        dict(
            type="start_kyoku",
            bakaze="E",
            kyoku=1,
            oya=0,
            honba=0,
            kyotaku=0,
            dora_marker="N",
            scores=[25000 if players == 4 else 35000] * players,
            tehais=hands,
        ),
        dict(type="tsumo", actor=0, pai="4p"),
        dict(type="dahai", actor=0, pai="4p", tsumogiri=True),
        dict(type=call, actor=1, target=0, pai="4p", consumed=consumed),
        dict(type="dahai", actor=1, pai="9p", tsumogiri=False),
    ]
    for seat in [*range(2, players), 0, 1]:
        events.extend(
            [dict(type="tsumo", actor=seat, pai="8p"), dict(type="dahai", actor=seat, pai="8p", tsumogiri=True)]
        )
    events.extend([dict(type="ryukyoku"), dict(type="end_kyoku")])
    return events


@pytest.mark.parametrize("preset", ["tenhou", "mjsoul"])
@pytest.mark.parametrize("forbidden", [True, False])
@pytest.mark.parametrize(
    ("players", "call", "consumed", "restricted"),
    [
        (4, "chi", ["2p", "3p"], {"1p", "4p"}),
        (4, "chi", ["5pr", "6p"], {"4p", "7p"}),
        (4, "chi", ["3p", "5pr"], {"4p"}),
        (4, "pon", ["4p", "4p"], {"4p"}),
        (3, "pon", ["4p", "4p"], {"4p"}),
    ],
)
def test_kuikae_ends_after_callers_first_discard(tmp_path, preset, forbidden, players, call, consumed, restricted):
    # Replay evidence: 251115-3121a605-6821-4b97-958f-01d1ef10d8ed (4p chi);
    # 2009093000gm-00a9-0000-1b256aab (chi using a red five).
    rule = getattr(GameRule, f"default_{preset}")()
    rule.kuikae_forbidden = forbidden
    events = kuikae_events(players, call, consumed)
    hand = read_hand(tmp_path, events, preset)
    steps = [
        discards(obs)
        for obs, act in hand.steps(1, rule=rule, skip_single_action=False)
        if act.action_type == ActionType.DISCARD
    ]
    env = RiichiEnv(game_mode=f"{players}p-red-single", rule=rule, validate_actions=True)
    offered = []
    for event in events:
        if event["type"] == "dahai" and event["actor"] == 1:
            offered.append(discards(env.get_observation(1)))
        env.apply_event(event)
        assert env.last_error is None
    assert steps == offered
    after_call, next_turn = steps
    assert {"1p", "4p", "7p"} & after_call == {"1p", "4p", "7p"} - (restricted if forbidden else set())
    assert {"1p", "4p", "7p"} <= next_turn


@pytest.mark.parametrize(
    ("players", "call", "consumed"),
    [
        (3, "pon", ["4p", "4p"]),
        (4, "pon", ["4p", "4p"]),
        (4, "chi", ["2p", "3p"]),
    ],
)
@pytest.mark.parametrize("forbidden", [True, False])
def test_step_honors_kuikae_setting(players, call, consumed, forbidden):
    start, draw, discard, meld, *_ = kuikae_events(players, call, consumed)
    rule = GameRule.default_tenhou()
    rule.kuikae_forbidden = forbidden
    env = RiichiEnv(game_mode=f"{players}p-red-single", rule=rule, validate_actions=True)
    env.apply_event(start)
    env.apply_event(draw)

    offers = env.step({0: env.get_observation(0).select_action_from_mjai(discard)})
    replies = {s: obs.select_action_from_mjai(meld if s == 1 else {"type": "none"}) for s, obs in offers.items()}
    assert replies[1] is not None
    obs = env.step(replies)[1]
    assert env.last_error is None
    offered_discards = discards(obs)
    assert ("4p" in offered_discards) == (not forbidden)
    if call == "chi":
        assert ("1p" in offered_discards) == (not forbidden)

    tile = "9p" if forbidden else "4p"
    env.step({1: obs.select_action_from_mjai({"type": "dahai", "actor": 1, "pai": tile})})
    assert env.last_error is None
    last_discard = next(e for e in reversed(env.mjai_log) if e["type"] == "dahai")
    assert (last_discard["actor"], last_discard["pai"]) == (1, tile)


def nine_terminals_hand(players):
    if players == 4:
        path = Path(__file__).resolve().parents[1] / "riichienv-core/tests/fixtures/issue_229_south_4.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]
    # Mahjong Soul 250608-2bfc2c13-6252-45ba-bb0e-8cc14928573f, hand 9.
    hands = [
        "4s 9m 1m N 5p 5s C S W 5p 9p 1s 1p".split(),
        "N 6s W 5s 7p 1s 4s 4p F 3s 8s E P".split(),
        "9m 8p 9p 5p 7p 9p 8p E 3s 1m 9s F 4p".split(),
    ]
    return [
        dict(
            type="start_kyoku",
            oya=0,
            bakaze="S",
            kyoku=1,
            honba=2,
            kyotaku=1,
            tehais=hands,
            scores=[33200, 26600, 44200],
            dora_marker="7s",
        ),
        dict(type="tsumo", actor=0, pai="1s"),
        dict(type="ryukyoku", reason="kyushu_kyuhai"),
        dict(type="end_kyoku"),
    ]


@pytest.mark.parametrize("players", [3, 4])
@pytest.mark.parametrize("explicit_actor", [False, True])
@pytest.mark.parametrize("revealed", [False, True])
def test_nine_terminals_is_the_drawers_decision(tmp_path, players, explicit_actor, revealed):
    events = nine_terminals_hand(players)
    seat = events[1]["actor"]
    if explicit_actor:
        events[2]["actor"] = seat
    tiles = []
    if revealed:
        hands = [h.copy() for h in events[0]["tehais"]]
        hands[seat].append(events[1]["pai"])
        events[2]["tehais"] = hands
        tiles = mjai_to_mpsz_list(hands[seat])
    hand = read_hand(tmp_path, events)
    assert hand.events()[-1] == {"name": "LiuJu", "data": {"type": 1, "seat": seat, "tiles": tiles}}
    [(observed_seat, obs, act)] = hand.steps(skip_single_action=False)
    assert observed_seat == seat
    assert act.action_type == ActionType.KYUSHU_KYUHAI
    assert json.loads(act.to_mjai()) == {"type": "ryukyoku", "reason": "kyushu_kyuhai", "actor": seat}
    assert {ActionType.DISCARD, act.action_type} <= {a.action_type for a in obs.legal_actions()}
    assert not list(hand.steps((seat + 1) % players, skip_single_action=False))

    env = RiichiEnv(game_mode=f"{players}p-red-single", validate_actions=True)
    for event in events[:2]:
        env.apply_event(event)
    env.apply_event({**events[2], "actor": (seat + 1) % players})
    assert env.last_error is not None
    for event in events[:3]:
        env.apply_event(event)
        assert env.last_error is None


@pytest.mark.parametrize("players", [3, 4])
def test_native_nine_terminals_yields_the_declaring_seat(players):
    start, draw, *_ = nine_terminals_hand(players)
    seat = draw["actor"]
    hands = [mjai_to_mpsz_list(h) for h in start["tehais"]]
    hands[seat].append(mjai_to_mpsz(draw["pai"]))
    new_round = dict(
        chang=1,
        ju=seat,
        ben=start["honba"],
        liqibang=start["kyotaku"],
        scores=start["scores"],
        doras=[mjai_to_mpsz(start["dora_marker"])],
        tiles3=[],
    )
    new_round.update({f"tiles{i}": h for i, h in enumerate(hands)})
    native = [
        dict(name="NewRound", data=new_round),
        dict(name="LiuJu", data=dict(type=1, seat=seat, tiles=hands[seat])),
    ]
    hand = next(iter(MjSoulReplay.from_dict({"data": [native]}).take_kyokus()))
    [(actor, obs, chosen)] = hand.steps(skip_single_action=False)
    assert actor == seat
    assert chosen.action_type == ActionType.KYUSHU_KYUHAI
    assert chosen.action_type in [action.action_type for action in obs.legal_actions()]


@pytest.mark.parametrize(
    ("reason", "code"),
    [
        ("sufuurenta", 2),
        ("suukansanra", 3),
        ("suukansansen", 3),
        ("suucha_riichi", 4),
        ("sanchaho", 5),
        ("exhaustive_draw", None),
    ],
)
def test_automatic_draw_keeps_reason_without_a_player_decision(tmp_path, reason, code):
    # Four winds: 240510-3db4ddea-fc1b-46c6-a062-04c676105f63, hand 1.
    events = nine_terminals_hand(4)
    events[2]["reason"] = reason
    events[2]["tehais"] = events[0]["tehais"]
    hand = read_hand(tmp_path, events)
    last = hand.events()[-1]
    assert (last["name"], last["data"].get("type")) == (("LiuJu", code) if code else ("NoTile", None))
    if code is not None:
        assert last["data"]["tiles"] == []
    assert not list(hand.steps(skip_single_action=False))


@pytest.mark.parametrize("players", [3, 4])
@pytest.mark.parametrize("actor", [None, 9])
def test_nine_terminals_reports_missing_or_out_of_range_seat(tmp_path, players, actor):
    start, draw, declaration, *_ = nine_terminals_hand(players)
    events = [start]
    if actor is None:
        message = "requires a declaring seat or preceding draw"
    else:
        events.append(draw)
        declaration["actor"] = actor
        message = f"seat {actor} is out of range for a {players}-player game"
    events.append(declaration)
    with pytest.raises(ValueError, match=message):
        read_hand(tmp_path, events)
    env = RiichiEnv(game_mode=f"{players}p-red-single", validate_actions=True)
    for event in events:
        env.apply_event(event)
    assert message in env.last_error


def test_triple_ron_cancels_only_the_unaccepted_riichi(tmp_path):
    start, *_ = nine_terminals_hand(4)
    hand = read_hand(
        tmp_path,
        [
            start,
            dict(type="reach", actor=0),
            dict(type="reach_accepted", actor=0),
            dict(type="reach", actor=1),
            dict(type="ryukyoku", reason="sanchaho", deltas=[0] * 4),
            dict(type="end_kyoku"),
        ],
    )
    scores = start["scores"].copy()
    scores[0] -= 1000
    assert hand.end_scores == scores


@pytest.mark.parametrize(
    ("preset", "fixture", "outcome", "scores", "sticks", "tile"),
    [
        # Replay evidence: Tenhou 2012032602gm-00a9-0000-7593d6dd, South 2, 0 honba.
        # Seat 0 declares riichi on the losing discard. The XML records zero point transfers.
        ("tenhou", "tenhou_sanchaho_riichi", "LiuJu", [20700, 36500, 21100, 21700], 0, "8m"),
        # Tenhou 2012072600gm-00a9-0000-fb8e03bb, East 1, 1 honba. Seat 3 discards.
        ("tenhou", "tenhou_sanchaho", "LiuJu", [38000, 24000, 13000, 24000], 1, "6s"),
        # Mahjong Soul 251216-ff625e84-33b6-42a2-b738-65b766809d1e, East 1, 0 honba.
        ("mjsoul", "mjsoul_triple_ron", "Hule", [22000, 26000, 26000, 26000], 0, "3s"),
    ],
)
def test_triple_ron_replays_all_three_responses(preset, fixture, outcome, scores, sticks, tile):
    path = Path(__file__).parent / "data" / f"{fixture}.jsonl"
    (hand,) = MjaiReplay.from_jsonl(str(path), rule=preset).take_kyokus()
    last = hand.events()[-1]
    assert last["name"] == outcome
    if outcome == "LiuJu":
        assert last["data"]["type"] == 5
    assert hand.end_scores == scores

    events = [json.loads(line) for line in path.read_text().splitlines()]
    discard = max(i for i, event in enumerate(events) if event["type"] == "dahai")
    rule = getattr(GameRule, f"default_{preset}")()
    env = RiichiEnv("4p-red-single", rule=rule, validate_actions=True)
    for event in events[:discard]:
        env.apply_event(event)
        assert env.last_error is None
    event_env = env.clone()
    event_env.apply_event(events[discard])
    assert event_env.last_error is None
    # Play the discard and its replies without feeding the recorded settlement into the environment.
    target = events[discard]["actor"]
    discard_action = env.get_observation(target).select_action_from_mjai(events[discard])
    assert discard_action is not None
    offers = env.step({target: discard_action})
    assert env.last_error is None

    steps = list(hand.steps(skip_single_action=False))
    last_discard = max(i for i, (_, _, act) in enumerate(steps) if act.action_type == ActionType.DISCARD)
    replies = steps[last_discard + 1 :]
    assert [(seat, a.action_type) for seat, _, a in replies] == [((target + n) % 4, ActionType.RON) for n in (1, 2, 3)]
    live_claims = {}
    for seat, obs, action in replies:
        assert json.loads(action.to_mjai()) == {"type": "hora", "actor": seat, "target": target}
        assert tid_to_mjai(action.tile) == tile
        assert action.to_dict() in [a.to_dict() for a in obs.legal_actions()]
        legal = offers[seat].legal_actions()
        expected_actions = {a.to_mjai() for a in legal}
        assert {a.to_mjai() for a in obs.legal_actions()} == expected_actions
        assert {a.to_mjai() for a in event_env.get_observation(seat).legal_actions()} == expected_actions
        (ron,) = [a for a in legal if a.action_type == ActionType.RON]
        assert ron.target == target and tid_to_mjai(ron.tile) == tile
        live_claims[seat] = ron
        _, filtered = list(hand.steps(seat))[-1]
        assert filtered.to_dict() == action.to_dict()

    env.step(live_claims)
    assert env.last_error is None and env.done()
    assert (env.scores(), env.riichi_sticks) == (scores, sticks)
    for event in events[discard + 1 :]:
        event_env.apply_event(event)
        assert event_env.last_error is None
    assert (event_env.scores(), event_env.riichi_sticks) == (scores, sticks)
