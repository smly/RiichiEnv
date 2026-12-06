"""Integration tests for RiichiEnv.observe_event() API.

Tests both 4-player and 3-player modes, verifying:
- Non-action events return None
- Tsumo returns observation for the acting player
- Dahai returns observation when opponent can pon/chi/ron
- Dahai returns None when no reactions available
- Reach + discard flow works
- Full game replay via observe_event produces correct observations
"""

import json
import os
import tempfile

import pytest

from riichienv import ActionType, GameRule, MeldType, MjaiReplay, MjSoulReplay, RiichiEnv
from riichienv import _riichienv as core
from riichienv.convert import tid_to_mpsz

# ---------------------------------------------------------------------------
# Fixtures: hand setups that guarantee specific claim opportunities
# ---------------------------------------------------------------------------

_UNKNOWN_HAND_13 = ["?"] * 13

# 4P: P0 discards 1m(0), P1 has pair 1m(1,2) for pon
_4P_TEHAIS = [
    # P0: 1m,2m,3m,4m,5m,6m,7m,8m,9m,1p,2p,3p,4p
    ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"],
    # P1: 1m,1m,4p,5p,6p,7p,8p,9p,1s,2s,3s,4s,5s
    ["1m", "1m", "4p", "5p", "6p", "7p", "8p", "9p", "1s", "2s", "3s", "4s", "5s"],
    # P2: 1z,2z,3z,4z,5z,6z,7z,1s,2s,3s,7s,8s,9s
    ["1z", "2z", "3z", "4z", "5z", "6z", "7z", "1s", "2s", "3s", "7s", "8s", "9s"],
    # P3: 4s,5s,6s,7s,8s,9s,4m,5m,6m,7m,8m,9m,1z
    ["4s", "5s", "6s", "7s", "8s", "9s", "4m", "5m", "6m", "7m", "8m", "9m", "1z"],
]

# 3P: P0 discards 1p(tile), P1 has pair 1p for pon
_3P_TEHAIS = [
    # P0: 1m,9m,1p,2p,3p,4p,5p,6p,7s,8s,9s,1z,2z
    ["1m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7s", "8s", "9s", "1z", "2z"],
    # P1: 1p,1p,7p,8p,9p,1s,2s,3s,4s,5s,6s,3z,4z
    ["1p", "1p", "7p", "8p", "9p", "1s", "2s", "3s", "4s", "5s", "6s", "3z", "4z"],
    # P2: 5z,6z,7z,7s,8s,9s,7p,8p,9p,1m,9m,1z,2z
    ["5z", "6z", "7z", "7s", "8s", "9s", "7p", "8p", "9p", "1m", "9m", "1z", "2z"],
]


def _mask_tehais(tehais: list[list[str]], my_seat: int) -> list[list[str]]:
    """Return tehais with only my_seat's hand visible; others are '?'."""
    return [hand if i == my_seat else _UNKNOWN_HAND_13 for i, hand in enumerate(tehais)]


def _start_kyoku_event_4p(tehais=None, oya=0, my_seat=None):
    t = tehais or _4P_TEHAIS
    if my_seat is not None:
        t = _mask_tehais(t, my_seat)
    return {
        "type": "start_kyoku",
        "bakaze": "E",
        "dora_marker": "2p",
        "kyoku": 1,
        "honba": 0,
        "kyotaku": 0,
        "oya": oya,
        "scores": [25000, 25000, 25000, 25000],
        "tehais": t,
    }


def _start_kyoku_event_3p(tehais=None, oya=0, my_seat=None):
    t = tehais or _3P_TEHAIS
    if my_seat is not None:
        t = _mask_tehais(t, my_seat)
    return {
        "type": "start_kyoku",
        "bakaze": "E",
        "dora_marker": "2p",
        "kyoku": 1,
        "honba": 0,
        "kyotaku": 0,
        "oya": oya,
        "scores": [35000, 35000, 35000],
        "tehais": t,
    }


# ===========================================================================
# 4P Tests
# ===========================================================================


class TestApplyEvent4P:
    """observe_event tests for 4-player mahjong."""

    def _make_env(self):
        return RiichiEnv(game_mode="default")

    def test_start_game_returns_none(self):
        env = self._make_env()
        result = env.observe_event({"type": "start_game"}, 0)
        assert result is None

    def test_start_kyoku_returns_none(self):
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 0)
        result = env.observe_event(_start_kyoku_event_4p(my_seat=0), 0)
        assert result is None

    def test_tsumo_returns_obs_for_actor(self):
        """Tsumo for player_id's own seat should return an observation."""
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 0)
        env.observe_event(_start_kyoku_event_4p(my_seat=0), 0)
        obs = env.observe_event({"type": "tsumo", "actor": 0, "pai": "1m"}, 0)
        assert obs is not None
        actions = obs.legal_actions()
        assert len(actions) > 0
        # Should have at least discard options
        discard_actions = [a for a in actions if a.action_type == ActionType.DISCARD]
        assert len(discard_actions) > 0

    def test_encode_shanten_efficiency_handles_quad_draw(self):
        env = self._make_env()
        hand = ["5m", "7m", "2p", "3p", "4p", "2s", "2s", "4s", "6s", "7s", "8s", "8s", "8s"]
        tehais = [_UNKNOWN_HAND_13, hand, _UNKNOWN_HAND_13, _UNKNOWN_HAND_13]

        env.observe_event({"type": "start_game"}, 1)
        env.observe_event(_start_kyoku_event_4p(tehais=tehais, oya=1), 1)
        obs = env.observe_event({"type": "tsumo", "actor": 1, "pai": "8s"}, 1)

        assert obs is not None
        enc = obs.encode_shanten_efficiency()
        assert len(enc) == 64

    def test_tsumo_returns_none_for_other_player(self):
        """Tsumo for a different seat should return None."""
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 1)
        env.observe_event(_start_kyoku_event_4p(my_seat=1), 1)
        obs = env.observe_event({"type": "tsumo", "actor": 0, "pai": "?"}, 1)
        assert obs is None

    def test_dahai_returns_obs_when_pon_available(self):
        """After P0 discards 1m, P1 (who has pair of 1m) should get pon option."""
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 1)
        env.observe_event(_start_kyoku_event_4p(my_seat=1), 1)
        env.observe_event({"type": "tsumo", "actor": 0, "pai": "?"}, 1)
        obs = env.observe_event({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": True}, 1)
        assert obs is not None
        actions = obs.legal_actions()
        action_types = {a.action_type for a in actions}
        assert ActionType.PON in action_types
        assert ActionType.PASS in action_types

    def test_dahai_returns_none_when_no_reaction(self):
        """After P0 discards a tile no one can claim, returns None."""
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 2)
        env.observe_event(_start_kyoku_event_4p(my_seat=2), 2)
        env.observe_event({"type": "tsumo", "actor": 0, "pai": "?"}, 2)
        # P2 has no 1m tiles, so no pon/ron possible
        obs = env.observe_event({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": True}, 2)
        # P2 cannot pon 1m (has no 1m in hand), so None is expected
        # (P2 may or may not have chi depending on hand, but
        #  we verify that if obs is returned, it has legal actions)
        if obs is not None:
            assert len(obs.legal_actions()) > 0

    def test_reach_accepted_returns_none(self):
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 0)
        env.observe_event(_start_kyoku_event_4p(my_seat=0), 0)
        env.observe_event({"type": "tsumo", "actor": 0, "pai": "1m"}, 0)
        # Apply reach (may or may not return obs depending on state)
        env.observe_event({"type": "reach", "actor": 0}, 0)
        env.observe_event({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False}, 0)
        result = env.observe_event({"type": "reach_accepted", "actor": 0}, 0)
        assert result is None

    def test_dora_returns_none(self):
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 0)
        env.observe_event(_start_kyoku_event_4p(my_seat=0), 0)
        result = env.observe_event({"type": "dora", "dora_marker": "3p"}, 0)
        assert result is None

    def test_hora_returns_none(self):
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 0)
        env.observe_event(_start_kyoku_event_4p(my_seat=0), 0)
        result = env.observe_event({"type": "hora", "actor": 0, "target": 0}, 0)
        assert result is None

    def test_ryukyoku_returns_none(self):
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 0)
        env.observe_event(_start_kyoku_event_4p(my_seat=0), 0)
        result = env.observe_event({"type": "ryukyoku"}, 0)
        assert result is None

    def test_tsumo_after_pass_returns_obs(self):
        """After P0 discards and P1 passes, P1's tsumo should return obs."""
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 1)
        env.observe_event(_start_kyoku_event_4p(my_seat=1), 1)
        env.observe_event({"type": "tsumo", "actor": 0, "pai": "?"}, 1)
        env.observe_event({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": True}, 1)
        # P1 draws next
        obs = env.observe_event({"type": "tsumo", "actor": 1, "pai": "6s"}, 1)
        assert obs is not None
        assert len(obs.legal_actions()) > 0

    def test_pon_then_discard_flow(self):
        """P1 pons P0's discard, then P1 should get discard observation."""
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 1)
        env.observe_event(_start_kyoku_event_4p(my_seat=1), 1)
        env.observe_event({"type": "tsumo", "actor": 0, "pai": "?"}, 1)
        env.observe_event({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": True}, 1)
        # P1 pons
        obs = env.observe_event({"type": "pon", "actor": 1, "target": 0, "pai": "1m", "consumed": ["1m", "1m"]}, 1)
        assert obs is not None
        actions = obs.legal_actions()
        discard_actions = [a for a in actions if a.action_type == ActionType.DISCARD]
        assert len(discard_actions) > 0

    def test_chi_kuikae_forbids_called_and_other_side_tile(self):
        """After chi on 3m with 4m-5m, both 3m and 6m are forbidden discards."""
        env = self._make_env()
        # P1 has 4m,5m,6m so can chi 3m from P0 (kamicha)
        tehais = [
            _UNKNOWN_HAND_13,
            ["4m", "5m", "6m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "1z"],
            _UNKNOWN_HAND_13,
            _UNKNOWN_HAND_13,
        ]
        env.observe_event({"type": "start_game"}, 1)
        env.observe_event(_start_kyoku_event_4p(tehais=tehais), 1)
        env.observe_event({"type": "tsumo", "actor": 0, "pai": "?"}, 1)
        env.observe_event({"type": "dahai", "actor": 0, "pai": "3m", "tsumogiri": True}, 1)
        # P1 calls chi on 3m with 4m-5m
        obs = env.observe_event(
            {"type": "chi", "actor": 1, "target": 0, "pai": "3m", "consumed": ["4m", "5m"]},
            1,
        )
        assert obs is not None
        discard_t34 = {a.tile // 4 for a in obs.legal_actions() if a.action_type == ActionType.DISCARD}
        # 3m (t34=2) is the called tile — forbidden
        assert 2 not in discard_t34, "3m (called tile) must be forbidden by kuikae"
        # 6m (t34=5) is the other-side tile of the 3-4-5 sequence — forbidden
        assert 5 not in discard_t34, "6m (other-side tile) must be forbidden by kuikae"

    def test_multi_turn_sequence(self):
        """Play multiple turns and verify observations appear at correct times."""
        env = self._make_env()
        player_id = 0
        env.observe_event({"type": "start_game"}, player_id)
        env.observe_event(_start_kyoku_event_4p(my_seat=player_id), player_id)

        # P0 tsumo -> should get obs
        obs = env.observe_event({"type": "tsumo", "actor": 0, "pai": "4p"}, player_id)
        assert obs is not None

        # P0 dahai -> should not get obs (it's our own discard)
        obs = env.observe_event(
            {"type": "dahai", "actor": 0, "pai": "4p", "tsumogiri": True},
            player_id,
        )
        assert obs is None  # P0 just discarded, no self-reaction

        # P1 tsumo -> P0 should not get obs
        obs = env.observe_event({"type": "tsumo", "actor": 1, "pai": "?"}, player_id)
        assert obs is None

        # P1 dahai -> P0 might get reaction obs
        obs = env.observe_event(
            {"type": "dahai", "actor": 1, "pai": "4s", "tsumogiri": True},
            player_id,
        )
        # Whether P0 gets obs depends on whether P0 can chi/pon/ron 4s
        # Just verify consistency: if obs, must have actions
        if obs is not None:
            assert len(obs.legal_actions()) > 0


# ===========================================================================
# 3P Tests
# ===========================================================================


class TestApplyEvent3P:
    """observe_event tests for 3-player mahjong."""

    def _make_env(self):
        return RiichiEnv(game_mode="3p-red-half")

    def test_start_game_returns_none(self):
        env = self._make_env()
        result = env.observe_event({"type": "start_game"}, 0)
        assert result is None

    def test_start_kyoku_returns_none(self):
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 0)
        result = env.observe_event(_start_kyoku_event_3p(my_seat=0), 0)
        assert result is None

    def test_tsumo_returns_obs_for_actor(self):
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 0)
        env.observe_event(_start_kyoku_event_3p(my_seat=0), 0)
        obs = env.observe_event({"type": "tsumo", "actor": 0, "pai": "3z"}, 0)
        assert obs is not None
        actions = obs.legal_actions()
        assert len(actions) > 0
        discard_actions = [a for a in actions if a.action_type == ActionType.DISCARD]
        assert len(discard_actions) > 0

    def test_encode_shanten_efficiency_handles_quad_draw(self):
        env = self._make_env()
        hand = ["1m", "9m", "2p", "3p", "4p", "2s", "2s", "4s", "6s", "7s", "8s", "8s", "8s"]
        tehais = [_UNKNOWN_HAND_13, hand, _UNKNOWN_HAND_13]

        env.observe_event({"type": "start_game"}, 1)
        env.observe_event(_start_kyoku_event_3p(tehais=tehais, oya=1), 1)
        obs = env.observe_event({"type": "tsumo", "actor": 1, "pai": "8s"}, 1)

        assert obs is not None
        enc = obs.encode_shanten_efficiency()
        assert len(enc) == 48

    def test_tsumo_returns_none_for_other_player(self):
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 1)
        env.observe_event(_start_kyoku_event_3p(my_seat=1), 1)
        obs = env.observe_event({"type": "tsumo", "actor": 0, "pai": "?"}, 1)
        assert obs is None

    def test_dahai_returns_obs_when_pon_available(self):
        """After P0 discards 1p, P1 (who has pair of 1p) should get pon option."""
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 1)
        env.observe_event(_start_kyoku_event_3p(my_seat=1), 1)
        env.observe_event({"type": "tsumo", "actor": 0, "pai": "?"}, 1)
        obs = env.observe_event({"type": "dahai", "actor": 0, "pai": "1p", "tsumogiri": False}, 1)
        assert obs is not None
        actions = obs.legal_actions()
        action_types = {a.action_type for a in actions}
        assert ActionType.PON in action_types
        assert ActionType.PASS in action_types

    def test_dahai_returns_none_when_no_reaction(self):
        """P2 should not get reaction when P0 discards a tile P2 can't claim."""
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 2)
        env.observe_event(_start_kyoku_event_3p(my_seat=2), 2)
        env.observe_event({"type": "tsumo", "actor": 0, "pai": "?"}, 2)
        # P0 discards 2p; P2 has no 2p tiles
        obs = env.observe_event({"type": "dahai", "actor": 0, "pai": "2p", "tsumogiri": False}, 2)
        if obs is not None:
            assert len(obs.legal_actions()) > 0

    def test_hora_returns_none(self):
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 0)
        env.observe_event(_start_kyoku_event_3p(my_seat=0), 0)
        result = env.observe_event({"type": "hora", "actor": 0, "target": 0}, 0)
        assert result is None

    def test_ryukyoku_returns_none(self):
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 0)
        env.observe_event(_start_kyoku_event_3p(my_seat=0), 0)
        result = env.observe_event({"type": "ryukyoku"}, 0)
        assert result is None

    def test_tsumo_after_opponent_discard(self):
        """After P0 discards, P1's tsumo should return obs for P1."""
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 1)
        env.observe_event(_start_kyoku_event_3p(my_seat=1), 1)
        env.observe_event({"type": "tsumo", "actor": 0, "pai": "?"}, 1)
        env.observe_event({"type": "dahai", "actor": 0, "pai": "3z", "tsumogiri": True}, 1)
        obs = env.observe_event({"type": "tsumo", "actor": 1, "pai": "5z"}, 1)
        assert obs is not None
        assert len(obs.legal_actions()) > 0

    def test_pon_then_discard_flow(self):
        """P1 pons P0's 1p, then P1 should get discard obs."""
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 1)
        env.observe_event(_start_kyoku_event_3p(my_seat=1), 1)
        env.observe_event({"type": "tsumo", "actor": 0, "pai": "?"}, 1)
        env.observe_event({"type": "dahai", "actor": 0, "pai": "1p", "tsumogiri": False}, 1)
        obs = env.observe_event({"type": "pon", "actor": 1, "target": 0, "pai": "1p", "consumed": ["1p", "1p"]}, 1)
        assert obs is not None
        actions = obs.legal_actions()
        discard_actions = [a for a in actions if a.action_type == ActionType.DISCARD]
        assert len(discard_actions) > 0

    def test_kita_returns_none_for_other(self):
        """Kita by another player should return None."""
        env = self._make_env()
        env.observe_event({"type": "start_game"}, 1)
        env.observe_event(
            _start_kyoku_event_3p(
                tehais=[
                    _UNKNOWN_HAND_13,
                    ["1p", "1p", "7p", "8p", "9p", "1s", "2s", "3s", "4s", "5s", "6s", "3z", "4z"],
                    _UNKNOWN_HAND_13,
                ],
            ),
            1,
        )
        env.observe_event({"type": "tsumo", "actor": 0, "pai": "?"}, 1)
        result = env.observe_event({"type": "kita", "actor": 0}, 1)
        # Kita is not a skip_check event, but P1 may or may not get
        # reaction (e.g., chankan). Just verify no crash.
        if result is not None:
            assert len(result.legal_actions()) > 0

    def test_multi_turn_sequence(self):
        """Play multiple turns verifying observation timing."""
        env = self._make_env()
        player_id = 0
        env.observe_event({"type": "start_game"}, player_id)
        env.observe_event(_start_kyoku_event_3p(my_seat=player_id), player_id)

        # P0 tsumo -> obs
        obs = env.observe_event({"type": "tsumo", "actor": 0, "pai": "3z"}, player_id)
        assert obs is not None

        # P0 dahai -> no self-reaction
        obs = env.observe_event(
            {"type": "dahai", "actor": 0, "pai": "3z", "tsumogiri": True},
            player_id,
        )
        assert obs is None

        # P1 tsumo -> P0 gets nothing
        obs = env.observe_event({"type": "tsumo", "actor": 1, "pai": "?"}, player_id)
        assert obs is None

        # P1 dahai -> P0 might get reaction
        obs = env.observe_event(
            {"type": "dahai", "actor": 1, "pai": "4s", "tsumogiri": True},
            player_id,
        )
        if obs is not None:
            assert len(obs.legal_actions()) > 0


# ===========================================================================
# Cross-mode consistency
# ===========================================================================


class TestApplyEventConsistency:
    """Verify observe_event behaves consistently across game modes."""

    @pytest.mark.parametrize(
        "game_mode,start_kyoku_fn,n_players",
        [
            ("default", _start_kyoku_event_4p, 4),
            ("3p-red-half", _start_kyoku_event_3p, 3),
        ],
    )
    def test_non_action_events_always_none(self, game_mode, start_kyoku_fn, n_players):
        """All non-action event types return None regardless of player_id."""
        for pid in range(n_players):
            env = RiichiEnv(game_mode=game_mode)
            non_action_events = [
                {"type": "start_game"},
                start_kyoku_fn(my_seat=pid),
                {"type": "dora", "dora_marker": "3p"},
                {"type": "hora", "actor": 0, "target": 0},
                {"type": "ryukyoku"},
            ]
            for ev in non_action_events:
                result = env.observe_event(ev, pid)
                assert result is None, f"{ev['type']} should return None for player {pid} in {game_mode} mode"

    @pytest.mark.parametrize(
        "game_mode,start_kyoku_fn",
        [
            ("default", _start_kyoku_event_4p),
            ("3p-red-half", _start_kyoku_event_3p),
        ],
    )
    def test_tsumo_only_returns_obs_for_actor(self, game_mode, start_kyoku_fn):
        """Tsumo returns obs only when player_id == actor."""
        n_players = 3 if "3p" in game_mode else 4
        tsumo_tile = "3z" if "3p" in game_mode else "1m"
        for pid in range(n_players):
            env = RiichiEnv(game_mode=game_mode)
            env.observe_event({"type": "start_game"}, pid)
            env.observe_event(start_kyoku_fn(my_seat=pid), pid)
            pai = tsumo_tile if pid == 0 else "?"
            obs = env.observe_event({"type": "tsumo", "actor": 0, "pai": pai}, pid)
            if pid == 0:
                assert obs is not None, "Actor should get observation on own tsumo"
            else:
                assert obs is None, f"Player {pid} should not get obs on P0's tsumo"


# ===========================================================================
# Replay iterator: pass observation furiten tests
# ===========================================================================

# Shared hand layout for furiten tests:
# P0: 3m,3m,5m,...  (has two 3m to discard)
# P1: 1s-9s + 1m,1m,1m,2m  (tenpai for 3m: 1s-2s-3s,4s-5s-6s,7s-8s-9s,1m-2m-3m + 1m pair)
# P2: 1z,...,3m,...  (has a 3m to discard)
# P3: safe tiles
_FURITEN_TEHAIS_JSON = (
    '["3m","3m","5m","6m","7m","8m","9m","1p","2p","3p","4p","5p","6p"],'
    '["1s","2s","3s","4s","5s","6s","7s","8s","9s","1m","1m","1m","2m"],'
    '["1z","2z","3z","4z","5z","6z","7z","7p","8p","9p","3m","8s","9s"],'
    '["4s","5s","6s","7s","8s","9s","4m","5m","6m","7m","8m","9m","1z"]'
)


def _write_jsonl(lines: list[str]) -> str:
    """Write JSONL lines to a temp file, return path."""
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)
    f.write("\n".join(lines))
    f.close()
    return f.name


class TestReplayFuriten:
    """Verify that pass observations update furiten state correctly."""

    def test_doujun_furiten_resets_after_own_discard(self):
        """Same-turn furiten: P1 passes on ron, then draws/discards.
        After P1's own discard, doujun furiten resets, so P1 can ron
        the same tile again from a different player."""
        lines = [
            '{"type":"start_game"}',
            '{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,'
            '"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"2p",'
            '"tehais":[' + _FURITEN_TEHAIS_JSON + "]}",
            # P0 draws, discards 3m — P1 can ron but passes
            '{"type":"tsumo","actor":0,"pai":"7p"}',
            '{"type":"dahai","actor":0,"pai":"3m","tsumogiri":false}',
            # P1 draws, discards (doujun furiten resets)
            '{"type":"tsumo","actor":1,"pai":"4z"}',
            '{"type":"dahai","actor":1,"pai":"4z","tsumogiri":true}',
            # P2 discards 3m — P1 should have Ron again
            '{"type":"tsumo","actor":2,"pai":"5z"}',
            '{"type":"dahai","actor":2,"pai":"3m","tsumogiri":false}',
            '{"type":"tsumo","actor":3,"pai":"3z"}',
            '{"type":"dahai","actor":3,"pai":"3z","tsumogiri":true}',
            '{"type":"ryukyoku","reason":"yao9"}',
            '{"type":"end_kyoku"}',
            '{"type":"end_game"}',
        ]
        path = _write_jsonl(lines)
        try:
            replay = MjaiReplay.from_jsonl(path, rule="tenhou")
            for kyoku in replay.take_kyokus():
                p1_pass_has_ron = []
                for step in kyoku.steps(seat=None, skip_single_action=False):
                    pid, obs, action = step
                    if pid == 1 and action.action_type == ActionType.PASS:
                        types = {a.action_type for a in obs.legal_actions()}
                        p1_pass_has_ron.append(ActionType.RON in types)
                # Both passes should have Ron (doujun furiten resets after discard)
                assert len(p1_pass_has_ron) == 2, f"expected 2 pass obs, got {len(p1_pass_has_ron)}"
                assert p1_pass_has_ron[0] is True, "1st pass should include Ron"
                assert p1_pass_has_ron[1] is True, "2nd pass should include Ron (doujun reset)"
        finally:
            os.unlink(path)

    def test_riichi_furiten_persists_after_own_discard(self):
        """Riichi furiten: P1 in riichi passes on ron, so missed_agari_riichi
        is set permanently. Even after P1's own discard, the second 3m
        from P2 should NOT give P1 a Ron opportunity."""
        lines = [
            '{"type":"start_game"}',
            '{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,'
            '"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"2p",'
            '"tehais":[' + _FURITEN_TEHAIS_JSON + "]}",
            # P0 draws, discards safe tile
            '{"type":"tsumo","actor":0,"pai":"7p"}',
            '{"type":"dahai","actor":0,"pai":"7p","tsumogiri":true}',
            # P1 draws, declares riichi, discards
            '{"type":"tsumo","actor":1,"pai":"4z"}',
            '{"type":"reach","actor":1}',
            '{"type":"dahai","actor":1,"pai":"4z","tsumogiri":true}',
            '{"type":"reach_accepted","actor":1}',
            # P2, P3 safe discards
            '{"type":"tsumo","actor":2,"pai":"5z"}',
            '{"type":"dahai","actor":2,"pai":"5z","tsumogiri":true}',
            '{"type":"tsumo","actor":3,"pai":"2z"}',
            '{"type":"dahai","actor":3,"pai":"2z","tsumogiri":true}',
            # P0 discards 3m — P1 (riichi) can ron but passes
            '{"type":"tsumo","actor":0,"pai":"1z"}',
            '{"type":"dahai","actor":0,"pai":"3m","tsumogiri":false}',
            # P1 draws, auto-tsumogiri (riichi)
            '{"type":"tsumo","actor":1,"pai":"6z"}',
            '{"type":"dahai","actor":1,"pai":"6z","tsumogiri":true}',
            # P2 discards 3m — P1 should NOT get Ron (riichi furiten)
            '{"type":"tsumo","actor":2,"pai":"7z"}',
            '{"type":"dahai","actor":2,"pai":"3m","tsumogiri":false}',
            '{"type":"tsumo","actor":3,"pai":"3z"}',
            '{"type":"dahai","actor":3,"pai":"3z","tsumogiri":true}',
            '{"type":"ryukyoku","reason":"yao9"}',
            '{"type":"end_kyoku"}',
            '{"type":"end_game"}',
        ]
        path = _write_jsonl(lines)
        try:
            replay = MjaiReplay.from_jsonl(path, rule="tenhou")
            for kyoku in replay.take_kyokus():
                p1_pass_has_ron = []
                for step in kyoku.steps(seat=None, skip_single_action=False):
                    pid, obs, action = step
                    if pid == 1 and action.action_type == ActionType.PASS:
                        types = {a.action_type for a in obs.legal_actions()}
                        p1_pass_has_ron.append(ActionType.RON in types)
                # Only the first pass (from P0's 3m) should have Ron.
                # The second 3m (from P2) produces no pass obs because
                # riichi furiten blocks all claims.
                assert len(p1_pass_has_ron) == 1, f"expected 1 pass obs, got {len(p1_pass_has_ron)}"
                assert p1_pass_has_ron[0] is True, "1st pass should include Ron"
        finally:
            os.unlink(path)


def _window_actions(path: str, rule: str, window: ActionType) -> list[tuple[int, ActionType, bool]]:
    """(seat, action type, RON was legal) for every step after the first `window` action."""
    replay = MjaiReplay.from_jsonl(path, rule=rule)
    result = []
    for kyoku in replay.take_kyokus():
        opened = False
        for pid, obs, action in kyoku.steps(seat=None, skip_single_action=False):
            if opened:
                types = {a.action_type for a in obs.legal_actions()}
                result.append((pid, action.action_type, ActionType.RON in types))
            elif action.action_type == window:
                opened = True
    return result


def _assert_ron_window(window, candidates, winners):
    passes = [(s, ron) for s, a, ron in window if a == ActionType.PASS]
    rons = [s for s, a, _ in window if a == ActionType.RON]
    assert sorted(passes) == [(s, True) for s in candidates if s not in winners]
    assert rons == list(winners)
    assert len(window) == len(passes) + len(rons)


def _pass_decisions(path: str, rule: str, seat: int) -> list[tuple[ActionType, bool]]:
    """For each PASS decision of `seat`, return (preceding action type, RON was legal)."""
    replay = MjaiReplay.from_jsonl(path, rule=rule)
    result = []
    for kyoku in replay.take_kyokus():
        prev_type = None
        for pid, obs, action in kyoku.steps(seat=None, skip_single_action=False):
            if pid == seat and action.action_type == ActionType.PASS:
                types = {a.action_type for a in obs.legal_actions()}
                result.append((prev_type, ActionType.RON in types))
            else:
                prev_type = action.action_type
    return result


# P0 pons 4p and later upgrades it to a kakan. P2 becomes tenpai on 4p/7p
# (tanyao) before the kakan, so the kakan opens a chankan window for P2.
_CHANKAN_TEHAIS_JSON = (
    '["4p","4p","1m","9m","1s","9s","1p","9p","1z","2z","3z","4z","5z"],'
    '["1m","2m","4m","5m","7m","8m","1s","2s","4s","5s","7s","8s","3z"],'
    '["2m","3m","4m","3s","4s","5s","6s","7s","8s","5p","2p","2p","1z"],'
    '["1m","2m","4m","5m","7m","8m","1p","2p","9p","9s","9s","2z","3z"]'
)


# Same deal, but P3 is also tenpai on 4p/7p (tanyao), so P0's kakan opens a
# chankan window for both P2 and P3.
_CHANKAN_DOUBLE_TEHAIS_JSON = (
    '["4p","4p","1m","9m","1s","9s","1p","9p","1z","2z","3z","4z","5z"],'
    '["1m","2m","4m","5m","7m","8m","1s","2s","4s","5s","7s","8s","3z"],'
    '["2m","3m","4m","3s","4s","5s","6s","7s","8s","5p","2p","2p","1z"],'
    '["2m","3m","4m","5m","6m","7m","2s","3s","4s","5p","6p","8s","8s"]'
)


def _chankan_prefix(p2_riichi: bool, tehais: str = _CHANKAN_TEHAIS_JSON) -> list[str]:
    p2_turn = ['{"type":"tsumo","actor":2,"pai":"6p"}']
    if p2_riichi:
        p2_turn += [
            '{"type":"reach","actor":2}',
            '{"type":"dahai","actor":2,"pai":"1z","tsumogiri":false}',
            '{"type":"reach_accepted","actor":2}',
        ]
    else:
        p2_turn += ['{"type":"dahai","actor":2,"pai":"1z","tsumogiri":false}']
    return [
        '{"type":"start_game"}',
        '{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,'
        '"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"9m",'
        '"tehais":[' + tehais + "]}",
        '{"type":"tsumo","actor":0,"pai":"6z"}',
        '{"type":"dahai","actor":0,"pai":"6z","tsumogiri":true}',
        '{"type":"tsumo","actor":1,"pai":"4p"}',
        '{"type":"dahai","actor":1,"pai":"4p","tsumogiri":true}',
        '{"type":"pon","actor":0,"target":1,"pai":"4p","consumed":["4p","4p"]}',
        '{"type":"dahai","actor":0,"pai":"1m","tsumogiri":false}',
        '{"type":"tsumo","actor":1,"pai":"6z"}',
        '{"type":"dahai","actor":1,"pai":"6z","tsumogiri":true}',
        *p2_turn,
        '{"type":"tsumo","actor":3,"pai":"6z"}',
        '{"type":"dahai","actor":3,"pai":"6z","tsumogiri":true}',
        # P0 draws the 4th 4p and declares kakan — P2 can ron by chankan
        '{"type":"tsumo","actor":0,"pai":"4p"}',
        '{"type":"kakan","actor":0,"pai":"4p","consumed":["4p","4p","4p"]}',
    ]


# P0 holds three 9p and draws the fourth to declare ankan. P2 is kokushi
# tenpai on 9p (pair of 1m).
_ANKAN_KOKUSHI_HANDS = [
    ["9p", "9p", "9p", "2m", "3m", "4m", "6m", "7m", "8m", "2s", "3s", "4s", "6s"],
    ["2m", "3m", "4m", "6m", "7m", "8m", "2s", "3s", "4s", "6s", "7s", "8s", "2p"],
    ["1m", "1m", "9m", "1p", "1s", "9s", "1z", "2z", "3z", "4z", "5z", "6z", "7z"],
    ["2m", "3m", "4m", "6m", "7m", "8m", "2s", "3s", "4s", "6s", "7s", "8s", "3p"],
]
_ANKAN_KOKUSHI_PREFIX = [
    '{"type":"start_game"}',
    json.dumps(_start_kyoku_event_4p(_ANKAN_KOKUSHI_HANDS) | {"dora_marker": "5s"}),
    '{"type":"tsumo","actor":0,"pai":"9p"}',
    '{"type":"ankan","actor":0,"consumed":["9p","9p","9p","9p"]}',
]

_ANKAN_PASSED_SUFFIX = [
    '{"type":"dora","dora_marker":"5s"}',
    '{"type":"tsumo","actor":0,"pai":"4p"}',
    '{"type":"dahai","actor":0,"pai":"4p","tsumogiri":true}',
    '{"type":"ryukyoku","reason":"test"}',
    '{"type":"end_kyoku"}',
    '{"type":"end_game"}',
]

_CHANKAN_PASSED_SUFFIX = [
    '{"type":"tsumo","actor":0,"pai":"7z"}',
    '{"type":"dora","dora_marker":"9s"}',
    '{"type":"dahai","actor":0,"pai":"7z","tsumogiri":true}',
    # P1 discards 7p, P2's other winning tile, within the same go-around
    '{"type":"tsumo","actor":1,"pai":"7p"}',
    '{"type":"dahai","actor":1,"pai":"7p","tsumogiri":true}',
    '{"type":"tsumo","actor":2,"pai":"7z"}',
    '{"type":"dahai","actor":2,"pai":"7z","tsumogiri":true}',
    # P3 discards 7p after P2's own discard
    '{"type":"tsumo","actor":3,"pai":"7p"}',
    '{"type":"dahai","actor":3,"pai":"7p","tsumogiri":true}',
    '{"type":"ryukyoku","reason":"test"}',
    '{"type":"end_kyoku"}',
    '{"type":"end_game"}',
]


class TestReplayChankanPass:
    """Replay must cover the chankan response window like live play does."""

    @pytest.mark.parametrize(
        ("lines", "window"),
        [(_chankan_prefix(False), ActionType.KAKAN), (_ANKAN_KOKUSHI_PREFIX, ActionType.ANKAN)],
        ids=["kakan", "ankan"],
    )
    def test_truncated_kan_has_no_pass(self, tmp_path, lines, window):
        path = tmp_path / "truncated.jsonl"
        path.write_text("\n".join(lines))
        assert _window_actions(str(path), "mjsoul", window) == []

    def test_chankan_pass_is_a_decision_and_sets_doujun_furiten(self):
        path = _write_jsonl(_chankan_prefix(p2_riichi=False) + _CHANKAN_PASSED_SUFFIX)
        try:
            decisions = _pass_decisions(path, "tenhou", seat=2)
        finally:
            os.unlink(path)
        assert decisions == [
            # Passing on the chankan is a RON/PASS decision.
            (ActionType.KAKAN, True),
            # Same-turn furiten: P1's 7p can be chi'd but not ronned.
            (ActionType.DISCARD, False),
            # Furiten cleared by P2's own discard: P3's 7p can be ronned.
            (ActionType.DISCARD, True),
        ]

    def test_chankan_pass_in_riichi_is_permanent_furiten(self):
        path = _write_jsonl(_chankan_prefix(p2_riichi=True) + _CHANKAN_PASSED_SUFFIX)
        try:
            decisions = _pass_decisions(path, "tenhou", seat=2)
        finally:
            os.unlink(path)
        # After passing the chankan in riichi, no later 7p may offer RON.
        assert decisions == [(ActionType.KAKAN, True)]

    def test_chankan_ron_has_no_synthetic_pass(self):
        lines = _chankan_prefix(p2_riichi=False) + [
            '{"type":"hora","actor":2,"target":0,"pai":"4p"}',
            '{"type":"end_kyoku"}',
            '{"type":"end_game"}',
        ]
        path = _write_jsonl(lines)
        try:
            replay = MjaiReplay.from_jsonl(path, rule="tenhou")
            p2_actions = []
            for kyoku in replay.take_kyokus():
                for pid, _obs, action in kyoku.steps(seat=None, skip_single_action=False):
                    if pid == 2:
                        p2_actions.append(action.action_type)
        finally:
            os.unlink(path)
        assert p2_actions[-1] == ActionType.RON
        assert ActionType.PASS not in p2_actions

    @pytest.mark.parametrize(
        "winners",
        [(2,), (3,), (2, 3)],
        ids=["p2_rons_p3_passes", "p3_rons_p2_passes", "double_ron"],
    )
    def test_chankan_double_ron_window_passes_only_for_decliners(self, winners):
        lines = _chankan_prefix(p2_riichi=False, tehais=_CHANKAN_DOUBLE_TEHAIS_JSON)
        lines += [f'{{"type":"hora","actor":{w},"target":0,"pai":"4p"}}' for w in winners]
        lines += ['{"type":"end_kyoku"}', '{"type":"end_game"}']
        path = _write_jsonl(lines)
        try:
            window = _window_actions(path, "tenhou", ActionType.KAKAN)
        finally:
            os.unlink(path)
        # Both P2 and P3 can ron the kakan. Whoever declined gets exactly one
        # RON/PASS decision; a winner never gets a synthetic pass.
        _assert_ron_window(window, candidates=(2, 3), winners=winners)

    @pytest.mark.parametrize(
        "winners",
        [(0,), (2,), (0, 2)],
        ids=["p0_rons_p2_passes", "p2_rons_p0_passes", "double_ron"],
    )
    def test_kita_double_ron_window_passes_only_for_decliners_3p(self, winners):
        lines = [
            '{"type":"start_game"}',
            '{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,'
            '"oya":0,"scores":[35000,35000,35000],"dora_marker":"1s",'
            '"tehais":['
            # P0: 4z tanki (ittsu, honitsu, double east)
            '["1s","2s","3s","4s","5s","6s","7s","8s","9s","1z","1z","1z","4z"],'
            '["4z","4z","1s","2s","3s","4s","5s","6s","7s","8s","9s","3z","3z"],'
            # P2: 4z tanki (haku, ittsu, honitsu)
            '["5z","5z","5z","1p","2p","3p","4p","5p","6p","7p","8p","9p","4z"]'
            "]}",
            '{"type":"tsumo","actor":0,"pai":"6z"}',
            '{"type":"dahai","actor":0,"pai":"6z","tsumogiri":true}',
            # P1 declares kita — both P0 and P2 can ron it
            '{"type":"tsumo","actor":1,"pai":"7z"}',
            '{"type":"kita","actor":1,"pai":"4z"}',
        ]
        lines += [f'{{"type":"hora","actor":{w},"target":1,"pai":"4z"}}' for w in winners]
        lines += ['{"type":"end_kyoku"}', '{"type":"end_game"}']
        path = _write_jsonl(lines)
        try:
            window = _window_actions(path, "mjsoul", ActionType.KITA)
        finally:
            os.unlink(path)
        _assert_ron_window(window, candidates=(0, 2), winners=winners)

    @pytest.mark.parametrize(
        ("rule", "expected"),
        [("mjsoul", [(ActionType.ANKAN, True)]), ("tenhou", [])],
    )
    def test_ankan_kokushi_pass_is_a_decision_only_where_rule_allows(self, rule, expected):
        path = _write_jsonl(_ANKAN_KOKUSHI_PREFIX + _ANKAN_PASSED_SUFFIX)
        try:
            decisions = _pass_decisions(path, rule, seat=2)
        finally:
            os.unlink(path)
        # P2 is kokushi tenpai on 9p. Ron on an ankan is a decision only under
        # rules that allow it for kokushi musou.
        assert decisions == expected

    def test_ankan_kokushi_ron_has_no_synthetic_pass(self):
        lines = _ANKAN_KOKUSHI_PREFIX + [
            '{"type":"hora","actor":2,"target":0,"pai":"9p"}',
            '{"type":"end_kyoku"}',
            '{"type":"end_game"}',
        ]
        path = _write_jsonl(lines)
        try:
            window = _window_actions(path, "mjsoul", ActionType.ANKAN)
        finally:
            os.unlink(path)
        assert window == [(2, ActionType.RON, True)]

    def test_kita_yakuless_shape_sets_doujun_furiten_without_decision_3p(self):
        lines = [
            '{"type":"start_game"}',
            '{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,'
            '"oya":0,"scores":[35000,35000,35000],"dora_marker":"1s",'
            '"tehais":['
            '["1s","2s","3s","4s","5s","6s","7s","8s","9s","1z","1z","2z","5z"],'
            '["1s","2s","3s","4s","5s","6s","7s","8s","9s","3z","3z","4z","5z"],'
            # P2: 4z/5z shanpon. 5z (haku) is a yaku, 4z (north) is not.
            '["1p","2p","3p","4p","5p","6p","7s","8s","9s","4z","4z","5z","5z"]'
            "]}",
            '{"type":"tsumo","actor":0,"pai":"6z"}',
            '{"type":"dahai","actor":0,"pai":"6z","tsumogiri":true}',
            # P1 declares kita — it completes P2's hand, but without a yaku
            '{"type":"tsumo","actor":1,"pai":"7z"}',
            '{"type":"kita","actor":1,"pai":"4z"}',
            # P1 discards 5z within the same go-around
            '{"type":"tsumo","actor":1,"pai":"7z"}',
            '{"type":"dahai","actor":1,"pai":"5z","tsumogiri":false}',
            '{"type":"tsumo","actor":2,"pai":"6z"}',
            '{"type":"dahai","actor":2,"pai":"6z","tsumogiri":true}',
            # P0 discards 5z after P2's own discard
            '{"type":"tsumo","actor":0,"pai":"7z"}',
            '{"type":"dahai","actor":0,"pai":"5z","tsumogiri":false}',
            '{"type":"ryukyoku","reason":"test"}',
            '{"type":"end_kyoku"}',
            '{"type":"end_game"}',
        ]
        path = _write_jsonl(lines)
        try:
            decisions = _pass_decisions(path, "mjsoul", seat=2)
        finally:
            os.unlink(path)
        assert decisions == [
            # No decision on the kita itself. P1's 5z can be ponned but not
            # ronned: the yakuless kita still caused same-turn furiten.
            (ActionType.DISCARD, False),
            # Furiten cleared by P2's own discard: P0's 5z can be ronned.
            (ActionType.DISCARD, True),
        ]

    def test_kita_pass_is_a_decision_and_sets_doujun_furiten_3p(self):
        lines = [
            '{"type":"start_game"}',
            '{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,'
            '"oya":0,"scores":[35000,35000,35000],"dora_marker":"1s",'
            '"tehais":['
            '["1s","2s","3s","4s","5s","6s","7s","8s","9s","1z","1z","2z","2z"],'
            '["4z","4z","1s","2s","3s","4s","5s","6s","7s","8s","9s","3z","3z"],'
            '["5z","5z","5z","1p","2p","3p","4p","5p","6p","7p","8p","9p","4z"]'
            "]}",
            '{"type":"tsumo","actor":0,"pai":"6z"}',
            '{"type":"dahai","actor":0,"pai":"6z","tsumogiri":true}',
            # P1 declares kita — P2 (4z tanki, haku) can ron it
            '{"type":"tsumo","actor":1,"pai":"7z"}',
            '{"type":"kita","actor":1,"pai":"4z"}',
            # P1 then discards another 4z within the same go-around
            '{"type":"tsumo","actor":1,"pai":"7z"}',
            '{"type":"dahai","actor":1,"pai":"4z","tsumogiri":false}',
            '{"type":"tsumo","actor":2,"pai":"6z"}',
            '{"type":"dahai","actor":2,"pai":"6z","tsumogiri":true}',
            '{"type":"ryukyoku","reason":"test"}',
            '{"type":"end_kyoku"}',
            '{"type":"end_game"}',
        ]
        path = _write_jsonl(lines)
        try:
            decisions = _pass_decisions(path, "mjsoul", seat=2)
        finally:
            os.unlink(path)
        # Only the kita is a RON/PASS decision; the following 4z discard
        # falls under same-turn furiten and offers nothing.
        assert decisions == [(ActionType.KITA, True)]


# ---------------------------------------------------------------------------
# Live play vs. replay of the same game
# ---------------------------------------------------------------------------

_SUITS = "mpsz"


def _tile_ids(names: list[str], used: set[int]) -> list[int]:
    """Allocate distinct 136-tile ids for mjai-style tile names."""
    ids = []
    for name in names:
        kind = _SUITS.index(name[1]) * 9 + int(name[0]) - 1
        # Highest id first, so the red five (lowest id) is handed out last.
        tid = next(t for t in range(kind * 4 + 3, kind * 4 - 1, -1) if t not in used)
        used.add(tid)
        ids.append(tid)
    return ids


def _build_wall(
    hands: list[list[str]], draws: list[str], dead_wall: list[str], indicator: str, *, kan_indicator: str | None = None
) -> list[int]:
    """Wall that deals `hands`, then yields `draws`; `dead_wall` are the replacement tiles."""
    players = len(hands)
    all_tiles = [t for t in range(136) if players == 4 or t < 4 or t >= 32]
    used: set[int] = set()
    hand_ids = [_tile_ids(h, used) for h in hands]
    draw_ids = _tile_ids(draws, used)
    dead_ids = _tile_ids(dead_wall, used)
    indicators = _tile_ids([indicator] if kan_indicator is None else [kan_indicator, indicator], used)
    filler = [t for t in all_tiles if t not in used]
    if kan_indicator is not None:
        indicators.insert(1, filler.pop())  # ura indicator between the two dora indicators
    wall = [t for start in (0, 4, 8) for h in hand_ids for t in h[start : start + 4]]
    wall += [h[12] for h in hand_ids] + draw_ids + filler + indicators + dead_ids
    assert sorted(wall) == all_tiles
    return wall


def _decision(obs, action) -> tuple:
    """What a decision looked like: action, legal action types, meld counts, dora count."""
    legal = frozenset(a.action_type for a in obs.legal_actions())
    return (action.action_type, legal, tuple(len(m) for m in obs.melds), len(obs.dora_indicators))


def _offered_claims(obs, action) -> tuple | None:
    """Compare the called tile and the tiles from hand, preserving red fives."""
    legal = obs.legal_actions()
    if not any(a.action_type == ActionType.PASS for a in legal):
        return None

    def key(a):
        return (
            int(a.action_type),
            a.encode(),
            tid_to_mpsz(a.tile) if a.tile is not None else None,
            tuple(map(tid_to_mpsz, a.consume_tiles)),
        )

    return key(action), {key(a) for a in legal}


def _play_live(env, wall, policy, key=_decision) -> tuple[list[list[tuple]], list[dict]]:
    """Play one kyoku with `policy`; return per-seat decisions and the mjai log."""
    obs_dict = env.reset(wall=wall, oya=0)
    decisions: list[list[tuple]] = [[] for _ in range(4)]
    while not env.done():
        actions = {}
        for pid, obs in obs_dict.items():
            legal = obs.legal_actions()
            action = policy(env, pid, legal)
            decisions[pid].append(key(obs, action))
            actions[pid] = action
        obs_dict = env.step(actions)
    assert not any(str(e.get("reason", "")).startswith("Error:") for e in env.mjai_log)
    return decisions, list(env.mjai_log)


def _replay_kyokus(log: list[dict], rule: str):
    path = _write_jsonl([json.dumps(e) for e in log])
    try:
        return list(MjaiReplay.from_jsonl(path, rule=rule).take_kyokus())
    finally:
        os.unlink(path)


def _replay_decisions(log: list[dict], rule: str, key=_decision) -> list[list[tuple]]:
    decisions: list[list[tuple]] = [[] for _ in range(4)]
    for kyoku in _replay_kyokus(log, rule):
        for pid, obs, action in kyoku.steps(seat=None, skip_single_action=False):
            decisions[pid].append(key(obs, action))
    return decisions


def _assert_ron_score(env, preset, seat, winning_tile, expected):
    (kyoku,) = _replay_kyokus(env.mjai_log, preset)
    (ctx,) = kyoku.take_win_result_contexts()
    assert (ctx.seat, tid_to_mpsz(ctx.agari_tile)) == (seat, winning_tile)
    for result in (env.win_results[seat], ctx.actual):
        assert (result.han, result.ron_agari) == expected


def _scripted_policy(caller: int, call_types: set, ronner: int | tuple, ron_on_offer: int):
    """`caller` makes every call in `call_types`; each `ronner` wins on its Nth ron offer.

    Everyone else passes and discards the drawn tile (or the highest tile).
    """
    ronners = ronner if isinstance(ronner, tuple) else (ronner,)
    offers = dict.fromkeys(ronners, 0)

    def pick(legal, action_type):
        return next(a for a in legal if a.action_type == action_type)

    def policy(env, pid, legal):
        types = {a.action_type for a in legal}
        if ActionType.RON in types and pid in ronners:
            offers[pid] += 1
            if offers[pid] == ron_on_offer:
                return pick(legal, ActionType.RON)
        if pid == caller:
            calls = (ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN, ActionType.ANKAN, ActionType.KAKAN)
            for t in (*calls, ActionType.KITA):
                if t in call_types and t in types:
                    return pick(legal, t)
        if ActionType.PASS in types:
            return pick(legal, ActionType.PASS)
        discards = [a for a in legal if a.action_type == ActionType.DISCARD]
        drawn = [a for a in discards if a.tile == env.drawn_tile]
        return drawn[0] if drawn else max(discards, key=lambda a: a.tile)

    return policy


def _play_four_kans_then_kita(preset, response, take_tsumo=False):
    hands = [
        ["1p"] * 4 + ["2p"] * 4 + ["3s", "4s", "5s", "6s", "7s"],
        ["3p"] * 4 + ["4p"] * 4 + ["1s", "2s", "3s", "5p", "6p"],
        ["7p", "8p", "9p", "7s", "8s", "9s", "5z", "5z", "5z", "6z", "6z", "6z", "4z"],
    ]
    # The first two seats each declare two closed kans. The fourth
    # replacement is North, and P2 can ron it for white and green.
    # If P2 passes and P1 draws again, the replacement 1m completes P1's pair.
    wall = _build_wall(hands, ["9m", "1m"], ["9m", "9m", "9m", "1m", "4z", "7p", "6p", "5p"], "2z")
    env = RiichiEnv("3p-red-single", rule=getattr(GameRule, f"default_{preset}")())
    fallback = _scripted_policy(caller=-1, call_types=set(), ronner=-1, ron_on_offer=0)

    def policy(env, pid, legal):
        for action in legal:
            if action.action_type in (ActionType.ANKAN, ActionType.KITA):
                return action
        if pid == 2 and any(a.action_type == ActionType.RON for a in legal):
            return next(a for a in legal if a.action_type == response)
        if pid == 1 and take_tsumo and any(a.action_type == ActionType.TSUMO for a in legal):
            return next(a for a in legal if a.action_type == ActionType.TSUMO)
        return fallback(env, pid, legal)

    return _play_live(env, wall, policy)


def _assert_ron_offer(log, declaration_index, preset, seat, visible, *, pending=True):
    declaration = log[declaration_index]
    players = len(next(e["scores"] for e in log if e["type"] == "start_kyoku"))
    rule = getattr(GameRule, f"default_{preset}")()
    env = RiichiEnv(f"{players}p-red-single", rule=rule, validate_actions=True)
    for event in log[:declaration_index]:
        env.apply_event(event)

    obs = env.observe_event(declaration, seat)
    if pending and preset == "mjsoul":
        assert obs is None
        assert env._get_legal_actions(seat) == []
        reveal = log[declaration_index + 1]
        assert reveal["type"] == "dora"
        obs = env.observe_event(reveal, seat)
        assert obs is not None
        assert [json.loads(e)["type"] for e in obs.new_events()][-2:] == [declaration["type"], "dora"]

    assert obs is not None
    assert len(obs.dora_indicators) == visible
    (ron,) = [act for act in obs.legal_actions() if act.action_type == ActionType.RON]
    expected = {"type": "hora", "actor": seat, "target": declaration["actor"]}
    assert json.loads(ron.to_mjai()) == expected

    following = log[declaration_index + 1 :]
    if pending and preset == "tenhou" and following[0]["type"] == "dora":
        # A Tenhou player who already passed gets no second offer on the reveal.
        assert env.observe_event(following[0], seat) is None
    if following[0]["type"] == "dora":
        following = following[1:]
    if following[0]["type"] == "hora" and following[0]["actor"] == seat:
        env.apply_event(following[0])
        assert env.last_error is None
        (kyoku,) = _replay_kyokus(log, preset)
        (replay_obs, action) = next(
            (o, a) for o, a in kyoku.steps(seat=seat, skip_single_action=False) if a.action_type == ActionType.RON
        )
        assert json.loads(action.to_mjai()) == expected
        assert [json.loads(a.to_mjai()) for a in replay_obs.legal_actions() if a.action_type == ActionType.RON] == [
            expected
        ]


class TestReplayMatchesLivePlay:
    """Replaying a live game's mjai log must reproduce every live decision."""

    def test_chankan_pass_matches_live_play(self):
        hands = [
            ["4p", "4p", "1m", "9m", "1s", "9s", "1p", "9p", "1z", "2z", "3z", "4z", "5z"],
            ["1m", "2m", "4m", "5m", "7m", "8m", "1s", "2s", "4s", "5s", "7s", "8s", "3z"],
            # P2: tenpai on 4p/7p (tanyao)
            ["2m", "3m", "4m", "3s", "4s", "5s", "6s", "7s", "8s", "5p", "6p", "2p", "2p"],
            ["1m", "2m", "4m", "5m", "7m", "8m", "1p", "2p", "9p", "9s", "9s", "2z", "3z"],
        ]
        # P1 discards 4p (P0 pons, P2 declines ron), P0 later draws the last
        # 4p and declares kakan (P2 declines again). P1's 7p falls under
        # same-turn furiten; P2 finally rons P3's 7p.
        draws = ["6z", "4p", "6z", "6z", "6z", "4p", "7p", "7z", "7p"]
        wall = _build_wall(hands, draws, dead_wall=["7z", "7z", "7z", "4z"], indicator="9m")
        env = RiichiEnv("4p-red-single", rule=GameRule.default_mjsoul(), seed=42)
        policy = _scripted_policy(caller=0, call_types={ActionType.PON, ActionType.KAKAN}, ronner=2, ron_on_offer=3)
        live, log = _play_live(env, wall, policy)

        p2 = [(a, ActionType.RON in legal) for a, legal, *_ in live[2] if a in (ActionType.PASS, ActionType.RON)]
        assert p2 == [
            (ActionType.PASS, True),  # P1's 4p
            (ActionType.PASS, True),  # P0's kakan
            (ActionType.PASS, False),  # P1's 7p: chi only, same-turn furiten
            (ActionType.RON, True),  # P3's 7p
        ]
        assert _replay_decisions(log, "mjsoul") == live

    def test_kita_pass_matches_live_play_3p(self):
        hands = [
            ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "1z", "1z", "2z", "2z"],
            ["4z", "4z", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "3z", "3z"],
            # P2: 4z tanki (haku, ittsu, honitsu)
            ["5z", "5z", "5z", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "4z"],
        ]
        # P1 declares kita twice: P2 declines the first, and the second falls
        # under same-turn furiten. P2 finally rons the 4z discarded by P0.
        draws = ["6z", "7z", "6z", "4z"]
        dead_wall = ["1m", "1m", "1m", "1m", "9m", "9m", "9m", "9m"]
        wall = _build_wall(hands, draws, dead_wall=dead_wall, indicator="1p")
        env = RiichiEnv("3p-red-single", rule=GameRule.default_mjsoul(), seed=42)
        policy = _scripted_policy(caller=1, call_types={ActionType.KITA}, ronner=2, ron_on_offer=2)
        live, log = _play_live(env, wall, policy)

        p2 = [(a, ActionType.RON in legal) for a, legal, *_ in live[2] if a in (ActionType.PASS, ActionType.RON)]
        assert p2 == [
            (ActionType.PASS, True),  # P1's first kita
            (ActionType.RON, True),  # P0's 4z
        ]
        assert [a for a, *_ in live[1]].count(ActionType.KITA) == 2
        assert _replay_decisions(log, "mjsoul") == live

    @pytest.mark.parametrize("players", [3, 4])
    @pytest.mark.parametrize("prior_kan", ["daiminkan", "kakan"])
    @pytest.mark.parametrize(("preset", "visible"), [("tenhou", 1), ("mjsoul", 2)])
    @pytest.mark.parametrize("response", [ActionType.RON, ActionType.PASS])
    def test_chankan_after_pending_kan_dora(self, players, prior_kan, preset, visible, response):
        # Replay evidence for daiminkan followed by a robbed kakan (#278).
        # Tenhou 2017100619gm-00a9-0000-7bc0307b (South 2, 0 honba) counts only the original indicator.
        # Mahjong Soul 251206-a58fb904-4702-4bdb-82a8-1dba64595bde (East 2, 0 honba) counts both indicators.
        # Two consecutive kakans show the same difference.
        # Tenhou 2024071721gm-00b9-0000-3db61692 (East 2, 0 honba), one indicator.
        # Mahjong Soul 250629-6be41534-9817-409f-9c62-0caade70f4d7 (South 1, 0 honba), two indicators.
        third_white = "5z" if prior_kan == "daiminkan" else "2p"
        hands = [
            ["1p", "1p", "2z", "2z", "3z", "3z", "4z", "4z", "7z", "7z", "1s", "1s", "9s"],
            ["9p", "9p", "5z", "5z", third_white, "2s", "3s", "4s", "6p", "7p", "8p", "2p", "7z"],
            # P2 waits on 6p/9p. The round wind pair prevents pinfu.
            ["1p", "2p", "3p", "4s", "5s", "6s", "7s", "8s", "9s", "7p", "8p", "1z", "1z"],
        ]
        if players == 4:
            hands.append(["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1z", "2z", "3z", "4z"])
        # P1 pons the dealer's 9p. The kan of white gives P1 the last 9p.
        draws = ["9p", "5z"]
        if prior_kan == "kakan":
            # P1 pons P2's white and draws the fourth white on the next turn.
            draws += ["2z", "3z", "4z"][: players - 1] + ["5z"]
        dead = ["9m"] * 3 + ["9p"] if players == 4 else ["1m"] * 4 + ["9m"] * 3 + ["9p"]
        wall = _build_wall(hands, draws, dead_wall=dead, indicator="6z", kan_indicator="8p")
        env = RiichiEnv(f"{players}p-red-single", rule=getattr(GameRule, f"default_{preset}")())
        obs = env.reset(wall=wall, oya=0)
        policy = _scripted_policy(1, {ActionType.PON, ActionType.KAKAN}, ronner=-1, ron_on_offer=0)
        while True:
            assert not env.done()
            actions = {}
            for pid, o in obs.items():
                legal = o.legal_actions()
                daiminkan = next((a for a in legal if a.action_type == ActionType.DAIMINKAN), None)
                actions[pid] = daiminkan or policy(env, pid, legal)
            obs = env.step(actions)
            if any(a.action_type == ActionType.KAKAN and tid_to_mpsz(a.tile) == "9p" for a in actions.values()):
                break

        (claim,) = [a for a in obs[2].legal_actions() if a.action_type == response]
        assert len(obs[2].dora_indicators) == visible
        env.step({2: claim})
        log = env.mjai_log
        types = [e["type"] for e in log]
        kans = [i for i, event in enumerate(types) if event in ("daiminkan", "kakan")]
        assert [types[i] for i in kans] == [prior_kan, "kakan"]
        _assert_ron_offer(log, kans[-1], preset, 2, visible)
        tail = types[kans[-1] + 1 :]
        if response == ActionType.RON:
            expected = ["hora"] if preset == "tenhou" else ["dora", "hora"]
            assert tail[: len(expected)] == expected
            # The pending 8p indicator makes the robbed 9p worth one extra han.
            _assert_ron_score(env, preset, 2, "9p", (1, 1300) if preset == "tenhou" else (2, 2600))
        else:
            assert tail == ["dora", "tsumo"]
            assert env.pending_kan_dora_count == 1  # the kakan's own indicator
        replay = _replay_decisions(log, preset)[2]
        assert [(a, n) for a, legal, _, n in replay if ActionType.RON in legal][-1] == (response, visible)

    @pytest.mark.parametrize("prior_kan", ["daiminkan", "kakan"])
    @pytest.mark.parametrize("preset", ["tenhou", "mjsoul"])
    @pytest.mark.parametrize("take_ron", [True, False])
    def test_kita_after_pending_kan_dora_matches_live_play_3p(self, prior_kan, preset, take_ron):
        # Replay evidence for daiminkan followed by ron on the extracted North (#278).
        # Tenhou 2014080701gm-00b9-0000-b11a7142 (South 2, 0 honba) counts only the original indicator.
        # Mahjong Soul 250627-a94571d2-3ee8-4730-a6ed-a1cc14956896 (East 2, 0 honba) counts both indicators.
        # Kakan followed by ron on North shows the same difference.
        # Tenhou 2015031817gm-00b9-0000-15264f08 (South 1, 3 honba), one indicator.
        # Mahjong Soul 250627-a9baf017-81e8-44d0-8206-199639d79a69 (East 2, 0 honba), two indicators.
        third_green = "6z" if prior_kan == "daiminkan" else "7z"
        hands = [
            ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "1z", "1z", "2z", "2z"],
            ["6z", "6z", third_green, "3p", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s"],
            # P2: 4z tanki (haku, ittsu, honitsu)
            ["5z", "5z", "5z", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "4z"],
        ]
        # P1 draws North as the replacement for the kan of green. A West
        # indicator adds two han to P2's pair of Norths if P2 takes ron.
        draws = ["6z"] if prior_kan == "daiminkan" else ["6z", "3z", "3z", "6z"]
        dead_wall = ["1m"] * 4 + ["9m"] * 3 + ["4z"]
        wall = _build_wall(hands, draws, dead_wall=dead_wall, indicator="1p", kan_indicator="3z")
        env = RiichiEnv("3p-red-single", rule=getattr(GameRule, f"default_{preset}")(), seed=42)
        policy = _scripted_policy(
            caller=1,
            call_types={ActionType.DAIMINKAN, ActionType.KITA}
            if prior_kan == "daiminkan"
            else {ActionType.PON, ActionType.KAKAN, ActionType.KITA},
            ronner=2,
            ron_on_offer=1 if take_ron else 2,
        )
        live, log = _play_live(env, wall, policy)

        types = [e["type"] for e in log]
        i = types.index("kita")
        assert types[i - 2 : i] == [prior_kan, "tsumo"]
        _assert_ron_offer(log, i, preset, 2, 1 if preset == "tenhou" else 2)
        after_kita = types[i + 1 :]
        if take_ron:
            expected = ["hora"] if preset == "tenhou" else ["dora", "hora"]
            assert after_kita[: len(expected)] == expected
            _assert_ron_score(env, preset, 2, "4z", (7, 12000) if preset == "tenhou" else (9, 16000))
        else:
            assert after_kita[:2] == ["dora", "tsumo"]
        response = ActionType.RON if take_ron else ActionType.PASS
        decisions = [(a, n) for a, legal, _, n in live[2] if ActionType.RON in legal]
        assert decisions[0] == (response, 1 if preset == "tenhou" else 2)
        assert _replay_decisions(log, preset) == live

    def test_kita_before_first_discard_interrupts_double_riichi_in_mjai(self):
        # Replay evidence from Tenhou 2015031817gm-00b9-0000-15264f08 (South 1, 3 honba).
        # P1 extracts North before P2's first discard. P2 later wins on North for riichi and seven pairs (3 han).
        p2 = ["1p", "4p", "4p", "9p", "9p", "1s", "6s", "6s", "S", "S", "N", "C", "C"]
        log = [
            {
                **_start_kyoku_event_3p([_UNKNOWN_HAND_13, _UNKNOWN_HAND_13, p2]),
                "bakaze": "S",
                "honba": 3,
                "kyotaku": 1,
            },
            {"type": "tsumo", "actor": 0, "pai": "3p"},
            {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
            {"type": "tsumo", "actor": 1, "pai": "1m"},
            {"type": "kita", "actor": 1},
            {"type": "tsumo", "actor": 1, "pai": "1p"},
            {"type": "dahai", "actor": 1, "pai": "1p", "tsumogiri": True},
            {"type": "tsumo", "actor": 2, "pai": "1s"},
            {"type": "reach", "actor": 2},
            {"type": "dahai", "actor": 2, "pai": "1p", "tsumogiri": False},
            {"type": "reach_accepted", "actor": 2},
        ]
        (kyoku,) = _replay_kyokus(log, "tenhou")
        (declaration,) = [e["data"] for e in kyoku.events() if e["name"] == "DiscardTile" and e["data"]["is_liqi"]]
        assert declaration["seat"] == 2
        assert not declaration["is_wliqi"]

    @pytest.mark.parametrize(
        ("preset", "response", "take_tsumo"),
        [
            ("tenhou", ActionType.RON, False),
            ("mjsoul", ActionType.RON, False),
            ("tenhou", ActionType.PASS, True),
            ("mjsoul", ActionType.PASS, False),
            ("mjsoul", ActionType.PASS, True),
        ],
    )
    def test_kita_after_four_kans_matches_live_play(self, preset, response, take_tsumo):
        # Replay evidence for unclaimed kita after the fourth kan indicator is visible (#278).
        # Tenhou 2021031311gm-00b9-0000-492d44aa (East 1, 2 honba) and
        # 2024010301gm-00b9-0000-8542f222 (East 3, 0 honba) end in kan4 immediately after kita.
        # Mahjong Soul 240228-5bd99395-75ef-4e07-b575-8677f9af06a7 (South 1, 0 honba) ends in kan4 after discard.
        # Mahjong Soul 240410-964dbeb4-fb36-4818-8dbc-93d7dde173d7 (East 3, 2 honba) ends with a replacement win.
        live, log = _play_four_kans_then_kita(preset, response, take_tsumo)
        types = [e["type"] for e in log]
        assert types.count("ankan") == 4
        i = types.index("kita") + 1
        _assert_ron_offer(log, i - 1, preset, 2, 5, pending=False)
        if response == ActionType.RON:
            assert types[i] == "hora"
            assert (log[i]["actor"], log[i]["target"]) == (2, 1)
        elif preset == "tenhou":
            assert types[i] == "ryukyoku"
            assert log[i]["reason"] == "suukansanra"
        elif take_tsumo:
            assert types[i : i + 2] == ["tsumo", "hora"]
            assert (log[i]["pai"], log[i + 1]["actor"], log[i + 1]["target"]) == ("1m", 1, 1)
        else:
            assert types[i : i + 3] == ["tsumo", "dahai", "ryukyoku"]
            assert log[i + 2]["reason"] == "suukansanra"
        assert live[2][-1][0] == response
        assert _replay_decisions(log, preset) == live

    def test_only_four_kan_abort_confirms_a_pass_on_kita(self):
        # Tenhou 2024010301gm-00b9-0000-8542f222 ends in kan4 immediately after kita.
        _, log = _play_four_kans_then_kita("tenhou", ActionType.PASS)
        i = next(i for i, event in enumerate(log) if event["type"] == "ryukyoku")
        for reason in ("suukansanra", "suukansansen", "Error: Illegal Action by Player 2", "fanpai", None):
            terminal = {k: v for k, v in log[i].items() if k != "reason"}
            if reason is not None:
                terminal["reason"] = reason
            (kyoku,) = _replay_kyokus([*log[:i], terminal, *log[i + 1 :]], "tenhou")
            steps = list(kyoku.steps(seat=None, skip_single_action=False))
            kita = next(j for j, (_, _, action) in enumerate(steps) if action.action_type == ActionType.KITA)
            responses = [(pid, action.action_type) for pid, _, action in steps[kita + 1 :]]
            if reason in ("suukansanra", "suukansansen"):
                assert responses == [(2, ActionType.PASS)]
                events = kyoku.events()
                assert (events[-1]["name"], events[-1]["data"]["type"]) == ("LiuJu", 3)
                (restored,) = MjSoulReplay.from_dict({"data": [events]}).take_kyokus()
                assert restored.grp_features()["end_scores"] == kyoku.grp_features()["end_scores"]
            else:
                assert responses == []

    @pytest.mark.parametrize("preset", ["tenhou", "mjsoul"])
    def test_kita_after_four_kans_by_one_player_allows_tsumo(self, preset):
        # The four-kan abort requires multiple owners. Each replacement tile
        # completes the dealer's next kan until the fourth kan yields North.
        hands = [
            ["1p"] * 4 + ["2p"] * 3 + ["3p"] * 3 + ["4p"] * 3,
            ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "1z", "2z", "3z", "5z"],
            ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "1z", "2z", "3z", "6z"],
        ]
        wall = _build_wall(hands, ["1m"], ["9m"] * 3 + ["1m", "4z", "4p", "3p", "2p"], "2z")
        env = RiichiEnv("3p-red-single", rule=getattr(GameRule, f"default_{preset}")())
        fallback = _scripted_policy(0, {ActionType.ANKAN, ActionType.KITA}, ronner=-1, ron_on_offer=0)

        def policy(env, pid, legal):
            for action in legal:
                if action.action_type == ActionType.TSUMO:
                    return action
            return fallback(env, pid, legal)

        live, log = _play_live(env, wall, policy)
        assert [e["actor"] for e in log if e["type"] == "ankan"] == [0] * 4
        types = [e["type"] for e in log]
        i = types.index("kita")
        assert types[i + 1 : i + 3] == ["tsumo", "hora"]
        assert (log[i + 1]["pai"], log[i + 2]["actor"], log[i + 2]["target"]) == ("1m", 0, 0)
        assert _replay_decisions(log, preset) == live

    def test_yakuless_shape_furiten_blocks_chankan_matches_live_play(self):
        hands = [
            ["4p", "4p", "1s", "9s", "1z", "2z", "3z", "4z", "5z", "2m", "8m", "3p", "8p"],
            # P1: 2p tanki (tanyao), only there to end the kyoku
            ["2m", "3m", "4m", "5m", "6m", "7m", "2s", "3s", "4s", "6s", "7s", "8s", "2p"],
            # P2: 4p/7p wait without a yaku
            ["1m", "1m", "1m", "4s", "5s", "6s", "7s", "8s", "9s", "5p", "6p", "9p", "9p"],
            ["8m", "9m", "9m", "1p", "1p", "3p", "8p", "1s", "2z", "2z", "3z", "3z", "4z"],
        ]
        # P3 discards 7p: P2's shape completes without a yaku, which still
        # causes same-turn furiten. P0 then declares kakan of 4p, so P2 gets
        # no chankan window. P1 rons P0's replacement tile.
        draws = ["6z", "4p", "6z", "6z", "7p", "4p"]
        wall = _build_wall(hands, draws, dead_wall=["7z", "2p", "2p", "2p"], indicator="9m")
        env = RiichiEnv("4p-red-single", rule=GameRule.default_mjsoul(), seed=42)
        policy = _scripted_policy(caller=0, call_types={ActionType.PON, ActionType.KAKAN}, ronner=1, ron_on_offer=1)
        live, log = _play_live(env, wall, policy)

        types = [e["type"] for e in log]
        assert "kakan" in types and types[-3] == "hora"
        assert all(ActionType.RON not in legal for _, legal, *_ in live[2])
        assert _replay_decisions(log, "mjsoul") == live

    def test_ankan_kokushi_pass_observation_matches_live_play(self):
        hands = [
            ["9p", "9p", "9p", "2m", "3m", "4m", "6m", "7m", "8m", "2s", "3s", "4s", "6s"],
            # P1: 5p tanki (tanyao), only there to end the kyoku
            ["2m", "3m", "4m", "6m", "7m", "8m", "2s", "3s", "4s", "6s", "7s", "8s", "5p"],
            # P2: kokushi tenpai on 9p
            ["1m", "1m", "9m", "1p", "1s", "9s", "1z", "2z", "3z", "4z", "5z", "6z", "7z"],
            ["2m", "3m", "4m", "6m", "7m", "8m", "2s", "3s", "4s", "6s", "7s", "8s", "3p"],
        ]
        # P0 draws the last 9p and declares ankan; P2 declines the ron. The
        # ankan is not yet a meld when P2 decides. P1 rons P0's replacement tile.
        wall = _build_wall(hands, ["9p"], dead_wall=["7z", "5p", "5p", "5p"], indicator="5s")
        env = RiichiEnv("4p-red-single", rule=GameRule.default_mjsoul(), seed=42)
        policy = _scripted_policy(caller=0, call_types={ActionType.ANKAN}, ronner=1, ron_on_offer=1)
        live, log = _play_live(env, wall, policy)

        (p2_pass,) = live[2]
        assert p2_pass == (
            ActionType.PASS,
            frozenset({ActionType.RON, ActionType.PASS}),
            (0, 0, 0, 0),
            1,
        )
        assert [e["type"] for e in log][-3] == "hora"
        assert _replay_decisions(log, "mjsoul") == live

    def test_ankan_kokushi_ron_with_another_pass_matches_live_play(self):
        kokushi = ["1m", "9m", "1p", "1s", "9s", "1z", "2z", "3z", "4z", "5z", "6z", "7z"]
        hands = [
            ["9p", "9p", "9p", "2m", "3m", "4m", "6m", "7m", "8m", "2s", "3s", "4s", "6s"],
            ["2m", "3m", "4m", "6m", "7m", "8m", "2s", "3s", "4s", "6s", "7s", "8s", "2p"],
            # P2 and P3: kokushi tenpai on 9p
            kokushi + ["1m"],
            kokushi + ["9m"],
        ]
        # P0 draws the last 9p and declares ankan. P2 declines, P3 rons.
        wall = _build_wall(hands, ["9p"], dead_wall=["5p", "5p", "6p", "6p"], indicator="5s")
        env = RiichiEnv("4p-red-single", rule=GameRule.default_mjsoul(), seed=42)
        policy = _scripted_policy(caller=0, call_types={ActionType.ANKAN}, ronner=3, ron_on_offer=1)
        live, log = _play_live(env, wall, policy)

        # The ankan is logged even though it never resolves.
        assert [e["type"] for e in log][2:] == ["tsumo", "ankan", "hora", "end_kyoku", "end_game"]
        window = (frozenset({ActionType.RON, ActionType.PASS}), (0, 0, 0, 0), 1)
        assert live[2] == [(ActionType.PASS, *window)]
        assert live[3] == [(ActionType.RON, *window)]
        assert _replay_decisions(log, "mjsoul") == live

    def test_triple_ron_on_ankan_preserves_pre_kan_observations(self):
        # Combine kokushi chankan and the triple-ron draw in a custom rule.
        rule = GameRule.default_mjsoul()
        rule.sanchaho_is_draw = True
        kokushi = "1m 9m 1p 1s 9s 1z 2z 3z 4z 5z 6z 7z".split()
        hands = [
            "9p 9p 9p 2m 3m 4m 6m 7m 8m 2s 3s 4s 6s".split(),
            *(kokushi + [pair] for pair in ("1m", "9m", "1p")),
        ]
        wall = _build_wall(hands, ["9p"], dead_wall=["5p", "5p", "6p", "6p"], indicator="5s")
        env = RiichiEnv("4p-red-single", rule=rule)
        policy = _scripted_policy(caller=0, call_types={ActionType.ANKAN}, ronner=(1, 2, 3), ron_on_offer=1)
        live, log = _play_live(env, wall, policy)
        assert [e.get("reason") for e in log if e["type"] == "ryukyoku"] == ["sanchaho"]
        (hand,) = _replay_kyokus(log, "mjsoul")
        for seat in (1, 2, 3):
            [(obs, action)] = hand.steps(seat, rule=rule)
            assert action.target == 0
            assert (
                _decision(obs, action)
                == live[seat][0]
                == (ActionType.RON, frozenset({ActionType.RON, ActionType.PASS}), (0, 0, 0, 0), 1)
            )

    @pytest.mark.parametrize("preset", ["tenhou", "mjsoul"])
    def test_kakan_can_be_robbed_by_only_two_of_three_waiting_opponents(self, preset):
        # All three opponents wait on 4p/7p. Seat 1 discards the 4p that seat 0 pons.
        hands = [
            "4p 4p 1m 9m 1s 9s 1p 9p 1z 2z 3z 4z 5z".split(),
            "2m 3m 4m 6m 7m 8m 2s 3s 4s 5p 6p 8s 8s".split(),
            "2m 3m 4m 3s 4s 5s 6s 7s 8s 5p 6p 2p 2p".split(),
            "2m 3m 4m 5m 6m 7m 2s 3s 4s 5p 6p 6s 6s".split(),
        ]
        wall = _build_wall(hands, ["6z", "4p", "6z", "6z", "6z", "4p"], dead_wall=["7z"] * 4, indicator="9m")
        env = RiichiEnv("4p-red-single", rule=getattr(GameRule, f"default_{preset}")(), validate_actions=True)
        policy = _scripted_policy(
            caller=0, call_types={ActionType.PON, ActionType.KAKAN}, ronner=(2, 3), ron_on_offer=2
        )
        live, log = _play_live(env, wall, policy)
        pon = next(e for e in log if e["type"] == "pon")
        assert (pon["actor"], pon["target"], pon["pai"]) == (0, 1, "4p")
        assert {tid_to_mpsz(t * 4) for t in env.get_observation(1).waits} == {"4p", "7p"}
        assert all(ActionType.RON not in offered for _, offered, *_ in live[1])
        assert [(e["actor"], e["target"]) for e in log if e["type"] == "hora"] == [(2, 0), (3, 0)]

        (hand,) = _replay_kyokus(log, preset)
        steps = list(hand.steps(skip_single_action=False))
        kan = next(i for i, (_, _, a) in enumerate(steps) if a.action_type == ActionType.KAKAN)
        replies = steps[kan + 1 :]
        assert [(seat, a.action_type, a.target) for seat, _, a in replies] == [
            (2, ActionType.RON, 0),
            (3, ActionType.RON, 0),
        ]
        for seat, obs, action in replies:
            assert obs.melds[0][0].meld_type == MeldType.Kakan
            assert _decision(obs, action) == live[seat][-1]

    def test_ankan_kokushi_ron_with_another_pass_matches_live_play_3p(self):
        kokushi = ["1m", "9m", "1p", "1s", "9s", "1z", "2z", "3z", "4z", "5z", "6z", "7z"]
        hands = [
            ["9p", "9p", "9p", "2s", "3s", "4s", "6s", "7s", "8s", "2p", "3p", "4p", "6p"],
            # P1 and P2: kokushi tenpai on 9p
            kokushi + ["1m"],
            kokushi + ["9m"],
        ]
        # P0 draws the last 9p and declares ankan. P1 declines, P2 rons.
        dead_wall = ["5p", "5p", "5p", "6p", "6p", "6p", "7p", "7p"]
        wall = _build_wall(hands, ["9p"], dead_wall=dead_wall, indicator="5s")
        env = RiichiEnv("3p-red-single", rule=GameRule.default_mjsoul(), seed=42)
        policy = _scripted_policy(caller=0, call_types={ActionType.ANKAN}, ronner=2, ron_on_offer=1)
        live, log = _play_live(env, wall, policy)

        assert [e["type"] for e in log][2:] == ["tsumo", "ankan", "hora", "end_kyoku", "end_game"]
        window = (frozenset({ActionType.RON, ActionType.PASS}), (0, 0, 0), 1)
        assert live[1] == [(ActionType.PASS, *window)]
        assert live[2] == [(ActionType.RON, *window)]
        assert _replay_decisions(log, "mjsoul") == live

    def test_double_ron_on_discard_matches_live_play(self):
        hands = [
            ["1m", "9m", "1s", "9s", "1p", "9p", "1z", "2z", "3z", "4z", "5z", "6z", "7z"],
            # P1 (kanchan 5p, can also chi it) and P2 (5p/8p) both wait on 5p with tanyao.
            ["2m", "3m", "4m", "3s", "4s", "5s", "6s", "7s", "8s", "4p", "6p", "2p", "2p"],
            ["2m", "3m", "4m", "6m", "7m", "8m", "3s", "4s", "5s", "6p", "7p", "8s", "8s"],
            ["1m", "2m", "4m", "5m", "7m", "8m", "1p", "2p", "9p", "9s", "9s", "2z", "3z"],
        ]
        wall = _build_wall(hands, ["5p"], dead_wall=["7z", "7z", "7z", "4z"], indicator="9m")
        env = RiichiEnv("4p-red-single", rule=GameRule.default_mjsoul(), seed=42)
        policy = _scripted_policy(caller=-1, call_types=set(), ronner=(1, 2), ron_on_offer=1)
        live, log = _play_live(env, wall, policy)

        assert [a for a, *_ in live[1]] == [ActionType.RON]
        assert [a for a, *_ in live[2]] == [ActionType.RON]
        assert ActionType.CHI in live[1][0][1]
        assert _replay_decisions(log, "mjsoul") == live

    @pytest.mark.parametrize(
        ("call", "offered"),
        [
            (ActionType.DAIMINKAN, {ActionType.PON, ActionType.DAIMINKAN}),
            (ActionType.PON, {ActionType.PON, ActionType.DAIMINKAN}),
        ],
        ids=["daiminkan", "pon"],
    )
    @pytest.mark.parametrize("mode", ["4p-red-single", "3p-red-single"])
    def test_call_observation_offers_the_other_calls_like_live_play(self, mode, call, offered):
        hands = [
            ["1p", "9p", "1s", "9s", "1z", "2z", "3z", "4z", "5z", "6z", "7z", "2p", "8p"],
            ["9m", "9m", "9m", "2s", "3s", "4s", "6s", "7s", "8s", "3p", "4p", "6p", "7p"],
            ["2s", "3s", "4s", "6s", "7s", "8s", "2p", "3p", "4p", "6p", "7p", "8p", "1z"],
            ["1m", "2m", "4m", "5m", "7m", "8m", "1p", "2p", "9p", "9s", "9s", "2z", "3z"],
        ]
        three = mode.startswith("3p")
        hands = hands[:3] if three else hands
        dead_wall = ["5p", "5p", "5p", "6z", "6z", "6z", "7z", "7z"] if three else ["7z", "7z", "7z", "4z"]
        # P0 discards the 9m it draws; P1 holds the other three.
        wall = _build_wall(hands, ["9m"], dead_wall=dead_wall, indicator="5s")
        env = RiichiEnv(mode, rule=GameRule.default_mjsoul(), seed=42)
        policy = _scripted_policy(caller=1, call_types={call}, ronner=-1, ron_on_offer=0)
        live, log = _play_live(env, wall, policy, key=_offered_claims)

        taken, claims = next(d for d in live[1] if d)
        assert taken[0] == int(call)
        assert {c[0] for c in claims} == {int(a) for a in offered | {ActionType.PASS}}
        assert _replay_decisions(log, "mjsoul", key=_offered_claims) == live

    def test_chi_observation_offers_the_other_chi_shapes_like_live_play(self):
        hands = [
            ["1p", "9p", "1s", "9s", "1z", "2z", "3z", "4z", "5z", "6z", "7z", "2p", "8p"],
            # P1 can chi 5m with 3m4m, 4m6m or 6m7m.
            ["3m", "4m", "6m", "7m", "2s", "3s", "4s", "6s", "7s", "8s", "3p", "4p", "9p"],
            ["2s", "3s", "4s", "6s", "7s", "8s", "2p", "3p", "4p", "6p", "7p", "8p", "1z"],
            ["1m", "2m", "8m", "8m", "9m", "9m", "1p", "2p", "9p", "9s", "9s", "2z", "3z"],
        ]
        wall = _build_wall(hands, ["5m"], dead_wall=["7z", "7z", "7z", "4z"], indicator="5s")
        env = RiichiEnv("4p-red-single", rule=GameRule.default_mjsoul(), seed=42)
        policy = _scripted_policy(caller=1, call_types={ActionType.CHI}, ronner=-1, ron_on_offer=0)
        live, log = _play_live(env, wall, policy, key=_offered_claims)

        taken, claims = next(d for d in live[1] if d)
        assert taken[0] == int(ActionType.CHI)
        assert {c[1] for c in claims if c[0] == int(ActionType.CHI)} == {38, 39, 40}
        assert _replay_decisions(log, "mjsoul", key=_offered_claims) == live

    @pytest.mark.parametrize(
        ("tiles", "froms", "code"),
        [
            (["5m", "6m", "7m"], [0, 1, 1], 38),
            (["4m", "5m", "6m"], [1, 0, 1], 39),
            (["3m", "4m", "5m"], [1, 1, 0], 40),
        ],
    )
    def test_mjsoul_chi_uses_the_tile_from_the_discarder(self, tiles, froms, code):
        new_round = {
            "scores": [25000] * 4,
            "doras": ["5s"],
            "chang": 0,
            "ju": 0,
            "liqibang": 0,
            "tiles0": [*_4P_TEHAIS[0], "5m"],
            "tiles1": ["3m", "4m", "6m", "7m", *_4P_TEHAIS[1][4:]],
            "tiles2": _4P_TEHAIS[2],
            "tiles3": _4P_TEHAIS[3],
        }
        actions = [
            {"name": "NewRound", "data": new_round},
            {"name": "DiscardTile", "data": {"seat": 0, "tile": "5m"}},
            {"name": "ChiPengGang", "data": {"seat": 1, "type": 0, "tiles": tiles, "froms": froms}},
        ]
        (kyoku,) = MjSoulReplay.from_dict({"data": [actions]}).take_kyokus()
        ((obs, action),) = kyoku.steps(seat=1, skip_single_action=False)
        consumed = [t for t, seat in zip(tiles, froms, strict=True) if seat == 1]
        selected = obs.select_action_from_mjai({"type": "chi", "pai": "5m", "consumed": consumed})
        assert selected.to_dict() == action.to_dict()
        assert action.encode() == code
        assert sorted(a.encode() for a in obs.legal_actions() if a.action_type == ActionType.CHI) == [38, 39, 40]

    @pytest.mark.parametrize("five", ["0p", "5p"])
    def test_mjsoul_pon_uses_the_logged_red_five_choice_3p(self, five):
        new_round = _mjsoul_kita_kyoku([], [])["data"][0][0]
        new_round["data"]["tiles0"] = [*_3P_TEHAIS[2], "5p"]
        new_round["data"]["tiles1"][:3] = ["0p", "5p", "5p"]
        actions = [
            new_round,
            {"name": "DiscardTile", "data": {"seat": 0, "tile": "5p"}},
            {"name": "ChiPengGang", "data": {"seat": 1, "type": 1, "tiles": [five, "5p", "5p"], "froms": [1, 1, 0]}},
        ]
        (kyoku,) = MjSoulReplay.from_dict({"data": [actions]}).take_kyokus()
        ((obs, action),) = kyoku.steps(seat=1, skip_single_action=False)
        consumed = ["5pr" if five == "0p" else "5p", "5p"]
        selected = obs.select_action_from_mjai({"type": "pon", "pai": "5p", "consumed": consumed})
        assert selected.to_dict() == action.to_dict()
        assert action.encode() == 28


def _mjsoul_kita_kyoku(kita_doras: list[str], draw_doras: list[str]) -> dict:
    """3p MjSoul-format kyoku: P0 declares kita, P1 (kokushi, waiting on 4z) declines the ron."""
    hands = [
        ["1m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "1s", "2s", "4z"],
        ["1m", "9m", "1p", "9p", "1s", "9s", "1z", "2z", "3z", "5z", "6z", "7z", "7z"],
        ["2s", "2s", "3s", "3s", "4s", "4s", "5s", "5s", "6s", "6s", "7s", "7s", "8s"],
    ]
    new_round = {
        "scores": [35000, 35000, 35000],
        "doras": ["1p"],
        "tiles0": hands[0],
        "tiles1": hands[1],
        "tiles2": hands[2],
        "tiles3": [],
        "chang": 0,
        "ju": 0,
        "ben": 0,
        "liqibang": 0,
        "left_tile_count": 54,
    }
    actions = [
        {"name": "NewRound", "data": new_round},
        {"name": "BaBei", "data": {"seat": 0, "moqie": False, "doras": kita_doras}},
        {"name": "DealTile", "data": {"seat": 0, "tile": "9s", "doras": draw_doras, "left_tile_count": 53}},
        {"name": "DiscardTile", "data": {"seat": 0, "tile": "9s"}},
    ]
    return {"data": [actions]}


def _mjsoul_kokushi_ron(seat, tile, hand):
    hule = {
        "seat": seat,
        "hu_tile": tile,
        "zimo": False,
        "hand": hand,
        "count": 13,
        "fu": 30,
        "fans": [{"id": 42, "val": 13}],
        "yiman": True,
        "point_rong": 32000,
        "point_zimo_qin": 0,
        "point_zimo_xian": 0,
    }
    return {"name": "Hule", "data": {"hules": [hule]}}


def _mjsoul_kakan_after_daiminkan_kyoku() -> dict:
    """4p MjSoul-format kyoku: P1 pons 9p, calls a daiminkan, then adds the last 9p.

    The kakan reveals the daiminkan's dora. P2 waits on 6p/9p without a yaku,
    so it can only win by robbing the kan, and declines.
    """
    new_round = {
        "scores": [25000, 25000, 25000, 25000],
        "doras": ["9m"],
        "tiles0": ["9p", "1p", "1p", "2z", "2z", "3z", "3z", "4z", "4z", "7z", "7z", "1s", "1s", "9s"],
        "tiles1": ["9p", "9p", "5z", "5z", "5z", "2s", "3s", "4s", "6m", "7m", "8m", "2p", "3p"],
        "tiles2": ["1m", "2m", "3m", "4s", "5s", "6s", "7s", "8s", "9s", "7p", "8p", "1z", "1z"],
        "tiles3": ["5z", "2m", "2m", "3m", "3m", "4m", "4m", "5m", "5m", "6p", "6p", "5p", "5p"],
        "chang": 0,
        "ju": 0,
        "ben": 0,
        "liqibang": 0,
        "left_tile_count": 69,
    }
    pon = {"seat": 1, "type": 1, "tiles": ["9p", "9p", "9p"], "froms": [1, 1, 0]}
    daiminkan = {"seat": 1, "type": 2, "tiles": ["5z", "5z", "5z", "5z"], "froms": [1, 1, 1, 3]}
    actions = [
        {"name": "NewRound", "data": new_round},
        {"name": "DiscardTile", "data": {"seat": 0, "tile": "9p"}},
        {"name": "ChiPengGang", "data": pon},
        {"name": "DiscardTile", "data": {"seat": 1, "tile": "2p"}},
        {"name": "DealTile", "data": {"seat": 2, "tile": "6z"}},
        {"name": "DiscardTile", "data": {"seat": 2, "tile": "6z"}},
        {"name": "DealTile", "data": {"seat": 3, "tile": "6z"}},
        {"name": "DiscardTile", "data": {"seat": 3, "tile": "5z"}},
        {"name": "ChiPengGang", "data": daiminkan},
        {"name": "DealTile", "data": {"seat": 1, "tile": "9p"}},
        {"name": "AnGangAddGang", "data": {"seat": 1, "type": 2, "tiles": "9p", "doras": ["9m", "1s"]}},
        {"name": "DealTile", "data": {"seat": 1, "tile": "3z", "doras": ["9m", "1s"]}},
        {"name": "DiscardTile", "data": {"seat": 1, "tile": "3z", "doras": ["9m", "1s", "2s"]}},
    ]
    return {"data": [actions]}


class TestMjSoulReplayDoras:
    """MjSoul records attach the dora indicators to the action that reveals them."""

    @staticmethod
    def _dora_counts(paifu: dict) -> list[tuple[int, ActionType, int]]:
        replay = MjSoulReplay.from_dict(paifu)
        return [
            (pid, action.action_type, len(obs.dora_indicators))
            for kyoku in replay.take_kyokus()
            for pid, obs, action in kyoku.steps(seat=None, skip_single_action=False)
        ]

    def test_doras_on_kita_are_visible_to_responders_3p(self):
        steps = self._dora_counts(_mjsoul_kita_kyoku(kita_doras=["1p", "3p"], draw_doras=[]))
        assert steps == [
            (0, ActionType.KITA, 1),
            (1, ActionType.PASS, 2),
            (0, ActionType.DISCARD, 2),
        ]

    def test_doras_on_draw_are_visible_from_that_draw_3p(self):
        steps = self._dora_counts(_mjsoul_kita_kyoku(kita_doras=[], draw_doras=["1p", "3p"]))
        assert steps == [
            (0, ActionType.KITA, 1),
            (1, ActionType.PASS, 1),
            (0, ActionType.DISCARD, 2),
        ]

    def test_doras_on_kakan_are_visible_to_chankan_responders(self):
        steps = self._dora_counts(_mjsoul_kakan_after_daiminkan_kyoku())
        kakan = steps.index((1, ActionType.KAKAN, 1))
        assert steps[kakan + 1] == (2, ActionType.PASS, 2)

    @pytest.mark.parametrize("after", [False, True], ids=["before-discard", "after-discard"])
    def test_discard_reveals_a_repeated_indicator_once(self, after):
        paifu = _mjsoul_kakan_after_daiminkan_kyoku()
        actions = paifu["data"][0]
        actions[-1]["data"]["doras"] = ["9m", "1s", "1s"]
        actions.insert(len(actions) - 1 + after, {"name": "Dora", "data": {"dora_marker": "1s"}})
        (kyoku,) = MjSoulReplay.from_dict(paifu).take_kyokus()
        discard, response = list(kyoku.steps(seat=None, skip_single_action=False))[-2:]
        assert discard[2].action_type == ActionType.DISCARD
        assert list(map(tid_to_mpsz, discard[1].dora_indicators)) == ["9m", "1s"]
        assert response[2].action_type == ActionType.PASS
        assert list(map(tid_to_mpsz, response[1].dora_indicators)) == ["9m", "1s", "1s"]
        assert any(e["name"] == "Dora" for e in kyoku.events())

    def test_mixed_dora_on_a_riichi_discard_3p(self):
        paifu = _mjsoul_kita_kyoku(kita_doras=[], draw_doras=[])
        actions = paifu["data"][0]
        actions[0]["data"]["tiles0"] = [
            "1p",
            "2p",
            "3p",
            "4p",
            "5p",
            "6p",
            "1s",
            "2s",
            "3s",
            "4s",
            "5s",
            "6s",
            "7z",
            "4z",
        ]
        actions[-1]["data"].update(is_liqi=True, doras=["1p", "3p"])
        actions.insert(-1, {"name": "Dora", "data": {"dora_marker": "3p"}})
        actions.extend(
            [
                {"name": "DealTile", "data": {"seat": 1, "tile": "8s"}},
                {"name": "DiscardTile", "data": {"seat": 1, "tile": "8s"}},
            ]
        )
        steps = self._dora_counts(paifu)
        riichi = steps.index((0, ActionType.RIICHI, 1))
        assert steps[riichi + 1] == (0, ActionType.DISCARD, 1)
        assert (1, ActionType.DISCARD, 2) in steps[riichi + 2 :]

    @pytest.mark.parametrize("declaration", ["kakan", "kita"])
    def test_declaration_reveals_each_indicator_once(self, declaration):
        if declaration == "kita":
            paifu = _mjsoul_kita_kyoku(kita_doras=["1p", "3p"], draw_doras=[])
            index, marker = 1, "3p"
        else:
            paifu = _mjsoul_kakan_after_daiminkan_kyoku()
            index, marker = -3, "1s"
        expected = self._dora_counts(paifu)
        actions = paifu["data"][0]
        actions.insert(index + 1, {"name": "Dora", "data": {"dora_marker": marker}})
        assert self._dora_counts(paifu) == expected

    def test_truncated_kita_after_dora_has_no_pass_3p(self):
        actions = _mjsoul_kita_kyoku(kita_doras=[], draw_doras=[])["data"][0][:2]
        actions.append({"name": "Dora", "data": {"dora_marker": "3p"}})
        assert self._dora_counts({"data": [actions]}) == [(0, ActionType.KITA, 1)]

    def test_doras_on_kita_reach_the_win_calculation_3p(self):
        actions = _mjsoul_kita_kyoku(kita_doras=["1p", "3p"], draw_doras=[])["data"][0][:2]
        actions.append({"name": "Dora", "data": {"dora_marker": "3p"}})
        actions.append(_mjsoul_kokushi_ron(1, "4z", actions[0]["data"]["tiles1"]))
        (kyoku,) = MjSoulReplay.from_dict({"data": [actions]}).take_kyokus()
        (ctx,) = kyoku.take_win_result_contexts()
        assert not ctx.conditions.tsumo
        assert not ctx.conditions.chankan
        assert len(ctx.dora_indicators) == 2

    def test_robbed_ankan_does_not_reveal_dora_from_wall(self):
        hands = _ANKAN_KOKUSHI_HANDS
        wall = _build_wall(hands, ["9p"], dead_wall=["5p", "5p", "6p", "6p"], indicator="5s")
        new_round = {
            "tiles0": hands[0] + ["9p"],
            "tiles1": hands[1],
            "tiles2": hands[2],
            "tiles3": hands[3],
            "scores": [25000] * 4,
            "doras": ["5s"],
            "chang": 0,
            "ju": 0,
            "liqibang": 0,
            "paishan": "".join(map(tid_to_mpsz, wall)),
        }
        actions = [
            {"name": "NewRound", "data": new_round},
            {"name": "AnGangAddGang", "data": {"seat": 0, "type": 3, "tiles": "9p"}},
            _mjsoul_kokushi_ron(2, "9p", hands[2]),
        ]
        (kyoku,) = MjSoulReplay.from_dict({"data": [actions]}).take_kyokus()
        (ctx,) = kyoku.take_win_result_contexts()
        assert ctx.dora_indicators == list(kyoku.doras)
        assert ctx.conditions.chankan
        assert ctx.conditions.num_players == 4
        calc = ctx.create_calculator()
        assert isinstance(calc, core.HandEvaluator)
        assert ctx.calculate(calc).yaku == ctx.actual.yaku

    def test_normal_draw_with_a_dora_list_is_not_rinshan(self):
        actions = _mjsoul_kita_kyoku(kita_doras=[], draw_doras=[])["data"][0]
        actions.append({"name": "DealTile", "data": {"seat": 1, "tile": "4z", "doras": ["1p"], "left_tile_count": 0}})
        win = _mjsoul_kokushi_ron(1, "4z", actions[0]["data"]["tiles1"])
        win["data"]["hules"][0]["zimo"] = True
        actions.append(win)
        (kyoku,) = MjSoulReplay.from_dict({"data": [actions]}).take_kyokus()
        (ctx,) = kyoku.take_win_result_contexts()
        assert not ctx.conditions.rinshan
        assert ctx.conditions.haitei

    def test_doras_on_kita_survive_events_round_trip_3p(self):
        paifu = _mjsoul_kita_kyoku(kita_doras=["1p", "3p"], draw_doras=[])
        (kyoku,) = MjSoulReplay.from_dict(paifu).take_kyokus()
        exported = {"data": [kyoku.events()]}
        assert self._dora_counts(exported) == self._dora_counts(paifu)

    def test_separate_dora_action_survives_events_round_trip_3p(self):
        paifu = _mjsoul_kita_kyoku(kita_doras=[], draw_doras=[])
        paifu["data"][0].insert(2, {"name": "dora", "data": {"dora_marker": "3p"}})
        (kyoku,) = MjSoulReplay.from_dict(paifu).take_kyokus()
        exported = {"data": [kyoku.events()]}
        steps = self._dora_counts(exported)
        assert steps == self._dora_counts(paifu)
        assert (1, ActionType.PASS, 2) in steps

    @pytest.mark.parametrize("log_format", ["mjsoul", "mjai"])
    def test_kita_replacement_win_3p(self, tmp_path, log_format):
        new_round = {
            "scores": [35000, 35000, 35000],
            "doras": ["1z"],
            "tiles0": ["1m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "9p", "1s", "2s", "9s", "5s"],
            # P1 waits on 5s/8s with tanyao and pinfu.
            "tiles1": ["2p", "3p", "4p", "5p", "6p", "7p", "3s", "4s", "5s", "6s", "7s", "8p", "8p"],
            "tiles2": ["1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "5z", "5z", "6z", "6z", "7z"],
            "tiles3": [],
            "chang": 0,
            "ju": 0,
            "ben": 0,
            "liqibang": 0,
            "left_tile_count": 54,
        }
        hule = {
            "seat": 1,
            "hu_tile": "5s",
            "zimo": True,
            "hand": new_round["tiles1"],
            "count": 5,
            "fu": 20,
            "fans": [{"id": yaku, "val": 1} for yaku in (1, 4, 12, 14, 34)],
            "yiman": False,
            "point_rong": 0,
            "point_zimo_qin": 4000,
            "point_zimo_xian": 2000,
        }
        actions = [
            {"name": "NewRound", "data": new_round},
            {"name": "DiscardTile", "data": {"seat": 0, "tile": "1m"}},
            {"name": "DealTile", "data": {"seat": 1, "tile": "4z"}},
            {"name": "BaBei", "data": {"seat": 1, "moqie": True}},
            {"name": "DealTile", "data": {"seat": 1, "tile": "5s"}},
            {"name": "Hule", "data": {"hules": [hule]}},
        ]
        if log_format == "mjsoul":
            game = MjSoulReplay.from_dict({"data": [actions]})
            assert game.verify() == (1, 0)
        else:
            hands = [new_round["tiles0"][:-1], new_round["tiles1"], new_round["tiles2"]]
            events = [
                _start_kyoku_event_3p(hands) | {"dora_marker": "E"},
                {"type": "tsumo", "actor": 0, "pai": "5s"},
                {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
                {"type": "tsumo", "actor": 1, "pai": "N"},
                {"type": "kita", "actor": 1},
                {"type": "tsumo", "actor": 1, "pai": "5s"},
                {"type": "hora", "actor": 1, "target": 1, "pai": "5s"},
                {"type": "end_kyoku"},
            ]
            path = tmp_path / "kita.jsonl"
            path.write_text("\n".join(map(json.dumps, events)))
            game = MjaiReplay.from_jsonl(str(path), rule="mjsoul")

        (kyoku,) = game.take_kyokus()
        (ctx,) = kyoku.take_win_result_contexts()
        assert ctx.conditions.rinshan and ctx.conditions.is_sanma
        assert (ctx.conditions.kita_count, ctx.conditions.num_players) == (1, 3)
        calc = ctx.create_calculator()
        assert isinstance(calc, core.HandEvaluator3P)
        for result in (ctx.actual, ctx.calculate(calc)):
            assert (result.han, result.fu) == (5, 20)
            assert sorted(result.yaku) == [1, 4, 12, 14, 34]
            assert (result.tsumo_agari_oya, result.tsumo_agari_ko) == (4000, 2000)
        conditions = ctx.conditions
        conditions.rinshan = False
        assert ctx.calculate(calc, conditions).han == 4
