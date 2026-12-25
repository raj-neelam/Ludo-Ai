"""Rules: every Ludo King rule the engine claims to follow."""

import pytest

from ludo_env import LudoGame, Rules
from ludo_env.constants import HOME, SAFE_SQUARES, track_index


def game(tokens, current=0, players=4, **rules):
    g = LudoGame(players, Rules(**rules), seed=0)
    g.tokens = [list(t) for t in tokens]
    g.current = current
    return g


EMPTY = [0, 0, 0, 0]


def test_only_a_six_leaves_base():
    for value in range(1, 6):
        assert game([EMPTY] * 4).roll(value) == []
    g = game([EMPTY] * 4)
    assert g.roll(6) == [0, 1, 2, 3]
    move = g.play(2)
    assert g.tokens[0] == [0, 0, 1, 0]
    assert move.left_base and move.extra_roll and g.current == 0


def test_turn_passes_after_an_ordinary_move_or_no_move():
    g = game([[5, 0, 0, 0], EMPTY, EMPTY, EMPTY])
    g.roll(3)
    g.play(0)
    assert g.tokens[0][0] == 8 and g.current == 1
    assert g.roll(2) == []
    g.skip()
    assert g.current == 2


def test_two_player_game_uses_opposite_seats():
    g = game([[5, 0, 0, 0], EMPTY, EMPTY, EMPTY], players=2)
    g.roll(3)
    g.play(0)
    assert g.current == 2


def test_capture_sends_token_to_base_and_gives_a_roll():
    # Red at 14 and green at 3 are two apart: green's start is red's square 14.
    g = game([[14, 0, 0, 0], [3, 0, 0, 0], EMPTY, EMPTY])
    g.roll(2)
    move = g.play(0)
    assert move.captured == ((1, 0, 3),)
    assert g.tokens[1][0] == 0 and g.current == 0 and move.extra_roll


def test_safe_squares_can_be_shared():
    assert len(SAFE_SQUARES) == 8
    # Red's 22 is the star eight squares after green's start, green's 9.
    assert track_index(0, 22) == track_index(1, 9) and track_index(0, 22) in SAFE_SQUARES
    g = game([[20, 0, 0, 0], [9, 0, 0, 0], EMPTY, EMPTY])
    g.roll(2)
    assert g.play(0).captured == ()
    assert g.tokens[1][0] == 9 and g.current == 1


def test_home_needs_the_exact_number_and_gives_a_roll():
    g = game([[54, 57, 0, 0], EMPTY, EMPTY, EMPTY])
    assert g.roll(4) == []
    g = game([[54, 57, 0, 0], EMPTY, EMPTY, EMPTY])
    assert g.roll(3) == [0]
    move = g.play(0)
    assert move.end == HOME and move.extra_roll and g.current == 0


def test_third_six_in_a_row_loses_the_turn():
    g = game([[1, 1, 0, 0], EMPTY, EMPTY, EMPTY])
    for _ in range(2):
        g.roll(6)
        g.play(0)
        assert g.current == 0
    assert g.roll(6) == []
    g.skip()
    assert g.tokens[0][0] == 13 and g.current == 1 and g.sixes == 0


def test_a_six_without_a_move_still_rolls_again():
    g = game([[55, 55, 57, 57], EMPTY, EMPTY, EMPTY])
    assert g.roll(6) == []
    g.skip()
    assert g.current == 0


def test_block_cannot_be_landed_on_or_passed():
    tokens = [[14, 0, 0, 0], [3, 3, 0, 0], EMPTY, EMPTY]
    assert game(tokens).roll(1) == [0]
    assert game(tokens).roll(2) == []
    assert game(tokens).roll(5) == []
    g = game(tokens, blocks=False)
    assert g.roll(2) == [0]
    assert len(g.play(0).captured) == 2


def test_own_block_does_not_stop_you():
    assert game([[3, 5, 5, 0], EMPTY, EMPTY, EMPTY]).roll(4) == [0, 1, 2]


def test_two_tokens_on_a_safe_square_do_not_block():
    assert game([[20, 0, 0, 0], [9, 9, 0, 0], EMPTY, EMPTY]).roll(4) == [0]


def test_opponents_never_enter_another_home_column():
    assert track_index(0, 51) == 50 and track_index(0, 52) == -1
    g = game([[50, 0, 0, 0], EMPTY, EMPTY, EMPTY])
    g.roll(4)
    g.play(0)
    assert g.tokens[0][0] == 54


def test_all_four_home_wins():
    g = game([[56, 57, 57, 57], EMPTY, EMPTY, EMPTY])
    g.roll(1)
    move = g.play(0)
    assert g.winner == 0 and not move.extra_roll and g.current == 1


def test_illegal_play_is_rejected():
    g = game([[5, 0, 0, 0], EMPTY, EMPTY, EMPTY])
    g.roll(3)
    with pytest.raises(ValueError):
        g.play(1)
