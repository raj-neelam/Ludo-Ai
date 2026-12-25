"""Board geometry in game terms. Nothing here knows about pixels.

A token's position is its *progress* along its own path:

    0        in base
    1..51    on the shared circular track (1 is the player's start square)
    52..56   in the player's private home column
    57       home

Every player uses the same numbers, so the same network can play any seat.
"""

NUM_TOKENS = 4
MAX_PLAYERS = 4
TRACK_LEN = 52

BASE = 0
START = 1
LAST_TRACK = 51
HOME = 57

COLORS = ("red", "green", "yellow", "blue")

# Track index of each seat's start square, clockwise from red.
START_INDEX = (0, 13, 26, 39)

# The four start squares and the four stars, eight squares after each start.
SAFE_SQUARES = frozenset(s + o for s in START_INDEX for o in (0, 8))

# Two players sit opposite each other, as in Ludo King.
SEATS = {2: (0, 2), 3: (0, 1, 2), 4: (0, 1, 2, 3)}


def track_index(seat: int, progress: int) -> int:
    """Shared track square for a progress value, or -1 when off the track."""
    if START <= progress <= LAST_TRACK:
        return (START_INDEX[seat] + progress - 1) % TRACK_LEN
    return -1


def is_safe(seat: int, progress: int) -> bool:
    """True when a token there cannot be captured."""
    square = track_index(seat, progress)
    return square < 0 or square in SAFE_SQUARES
