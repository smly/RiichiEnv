"""Regression tests: env.reset() must start a fresh game."""

import pytest

from riichienv import Action, ActionType, RiichiEnv


class TestResetGame:
    @pytest.mark.parametrize("mode", ["4p-red-half", "3p-red-half"])
    def test_adjacent_seeds_have_distinct_walls_across_resets(self, mode):
        seen = set()
        for seed in range(4):
            env = RiichiEnv(mode, seed=seed)
            for _ in range(4):
                env.reset()
                wall = tuple(env.wall)
                assert wall not in seen
                seen.add(wall)

    @pytest.mark.parametrize("mode", ["4p-red-half", "3p-red-half"])
    def test_explicit_seed_restarts_wall_sequence(self, mode):
        env = RiichiEnv(mode, seed=0)
        for seed in (1, 2, 2):
            fresh = RiichiEnv(mode, seed=seed)
            initial_deal = fresh.wall, fresh.hands
            fresh.reset()
            env.reset(seed=seed)
            assert (env.wall, env.hands) == (fresh.wall, fresh.hands) == initial_deal

            env.reset()
            fresh.reset()
            assert (env.wall, env.hands) == (fresh.wall, fresh.hands)

    @pytest.mark.parametrize("mode", ["4p-red-half", "3p-red-half"])
    def test_playing_constructor_deal_consumes_first_wall(self, mode):
        env = RiichiEnv(mode, seed=42)
        fresh = env.clone()
        env.step({0: Action(ActionType.DISCARD, tile=env.drawn_tile)})
        env.reset()

        fresh.reset()
        assert env.wall != fresh.wall
        fresh.reset()
        assert (env.wall, env.hands) == (fresh.wall, fresh.hands)

    @pytest.mark.parametrize("mode", ["4p-red-half", "3p-red-half"])
    def test_explicit_wall_does_not_consume_seeded_shuffle(self, mode):
        wall = [tile for tile in range(136) if mode.startswith("4p") or not 4 <= tile < 32]
        env = RiichiEnv(mode, seed=42)
        env.reset(wall=wall)
        deal = env.hands, env.wall
        env.reset()
        fresh = RiichiEnv(mode, seed=42)
        assert (env.hands, env.wall) == (fresh.hands, fresh.wall)

        env.reset(wall=wall, seed=1)
        assert (env.hands, env.wall) == deal

        env.reset()
        fresh = RiichiEnv(mode, seed=1)
        assert (env.hands, env.wall) == (fresh.hands, fresh.wall)

    def test_scores_reset_to_defaults_4p(self):
        env = RiichiEnv(seed=42)
        env.reset(scores=[30000, 20000, 40000, 10000])
        assert env.scores() == [30000, 20000, 40000, 10000]

        # reset() with no args should restore starting scores
        env.reset()
        assert env.scores() == [25000, 25000, 25000, 25000]

    def test_scores_reset_to_defaults_3p(self):
        env = RiichiEnv(seed=42, game_mode="3p-red-east")
        env.reset(scores=[40000, 30000, 35000])
        assert env.scores() == [40000, 30000, 35000]

        env.reset()
        assert env.scores() == [35000, 35000, 35000]

    def test_round_state_reset_to_defaults(self):
        env = RiichiEnv(seed=42)
        env.reset(round_wind=1, oya=2, honba=3, kyotaku=5)
        assert env.round_wind == 1
        assert env.oya == 2
        assert env.honba == 3
        assert env.riichi_sticks == 5

        env.reset()
        assert env.round_wind == 0
        assert env.oya == 0
        assert env.honba == 0
        assert env.riichi_sticks == 0

    def test_scores_length_validation_4p(self):
        env = RiichiEnv(seed=42)
        with pytest.raises(ValueError, match="does not match"):
            env.reset(scores=[25000, 25000, 25000])

    def test_scores_length_validation_3p(self):
        env = RiichiEnv(seed=42, game_mode="3p-red-east")
        with pytest.raises(ValueError, match="does not match"):
            env.reset(scores=[35000, 35000, 35000, 35000])

    def test_scores_empty_list_rejected(self):
        env = RiichiEnv(seed=42)
        with pytest.raises(ValueError, match="does not match"):
            env.reset(scores=[])
