"""Tests for image2fen.fen. Only the standard library and pytest are needed."""
import pytest

from image2fen.fen import board_to_grid, extract_board, grid_to_board, label_from_filename, score

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
EMPTY = "8/8/8/8/8/8/8/8"


@pytest.mark.parametrize("name", [
    "1B1B2K1-1B6-5N2-6k1-8-8-8-4nq2.jpeg",
    "/data/raw/test/1B1B2K1-1B6-5N2-6k1-8-8-8-4nq2.jpeg",
    "C:\\data\\test\\1B1B2K1-1B6-5N2-6k1-8-8-8-4nq2.jpeg",
])
def test_label_from_filename(name):
    assert label_from_filename(name) == "1B1B2K1/1B6/5N2/6k1/8/8/8/4nq2"


def test_board_to_grid_gives_64_squares():
    grid = board_to_grid(START)
    assert len(grid) == 8 and all(len(row) == 8 for row in grid)
    assert grid[0] == list("rnbqkbnr")
    assert grid[4] == ["."] * 8
    assert grid[7] == list("RNBQKBNR")


def test_board_to_grid_expands_digits_in_place():
    assert board_to_grid("2p2K2/8/8/8/8/8/8/8")[0] == list("..p..K..")


@pytest.mark.parametrize("board", [
    "",
    "8/8/8/8/8/8/8",           # 7 ranks
    "8/8/8/8/8/8/8/8/8",       # 9 ranks
    "7/8/8/8/8/8/8/8",         # rank too short
    "ppppppppp/8/8/8/8/8/8/8",  # rank too long
    "x7/8/8/8/8/8/8/8",        # unknown piece
])
def test_board_to_grid_rejects_malformed_boards(board):
    assert board_to_grid(board) is None


@pytest.mark.parametrize("board", [START, EMPTY, "1B1B2K1/1B6/5N2/6k1/8/8/8/4nq2"])
def test_grid_round_trip(board):
    assert grid_to_board(board_to_grid(board)) == board


def test_grid_to_board_merges_split_empty_runs():
    assert grid_to_board(board_to_grid("1111p111/44/8/8/8/8/8/8")) == "4p3/8/8/8/8/8/8/8"


@pytest.mark.parametrize("text", [
    START,
    f"  {START}\n",
    f"```{START}```",
    f"The FEN is {START}.",
    f"{START} w KQkq - 0 1",
])
def test_extract_board_cleans_model_output(text):
    assert extract_board(text) == START


@pytest.mark.parametrize("text, expected", [("", ""), ("   ", ""), ("sorry, no board", "sorry,")])
def test_extract_board_without_a_board(text, expected):
    assert extract_board(text) == expected


def test_score_exact_board():
    assert score(f"{START} w KQkq - 0 1", START) == {"exact": 1.0, "squares": 1.0, "valid": 1.0}


def test_score_normalises_the_prediction_before_comparing():
    assert score("44/8/8/8/8/8/8/8", EMPTY) == {"exact": 1.0, "squares": 1.0, "valid": 1.0}


def test_score_normalises_the_target_before_comparing():
    assert score(EMPTY, "44/8/8/8/8/8/8/8") == {"exact": 1.0, "squares": 1.0, "valid": 1.0}


def test_score_counts_each_wrong_square():
    one_wrong = score("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNq", START)
    assert one_wrong == {"exact": 0.0, "squares": 63 / 64, "valid": 1.0}
    # The 32 empty squares in the middle of the starting position still count as right.
    assert score(EMPTY, START) == {"exact": 0.0, "squares": 0.5, "valid": 1.0}


@pytest.mark.parametrize("pred, target", [
    # Real SmolVLM Q8_0 errors: an extra pawn, then a missing last character.
    ("1rK5/6B1/2RPPPr1p/1Q6/8/1PR4p/4kB2/6r1", "1rK5/6B1/2RPPr1p/1Q6/8/1PR4p/4kB2/6r1"),
    ("8/6r1/8/1R6/8/8/4K3/3r2k", "8/6r1/8/1R6/8/8/4K3/3r2k1"),
    ("", START),
    ("no idea", START),
])
def test_score_is_zero_when_the_prediction_is_invalid(pred, target):
    assert score(pred, target) == {"exact": 0.0, "squares": 0.0, "valid": 0.0}


def test_score_rejects_a_bad_target():
    with pytest.raises(AssertionError):
        score(START, "not a board")
