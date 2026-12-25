"""Where each token's numbers sit inside the observation."""

import numpy as np

from ludo_env.constants import NUM_TOKENS
from ludo_env.observation import BASIC_SIZE, OBS_SIZE, OUTLOOK_FEATURES, OWN_FEATURES

_own, _look = len(OWN_FEATURES), len(OUTLOOK_FEATURES)

# Row t holds the positions of everything about own token t.
TOKENS = np.array([
    [*range(t * _own, (t + 1) * _own), *range(BASIC_SIZE + t * _look, BASIC_SIZE + (t + 1) * _look)]
    for t in range(NUM_TOKENS)
])
# Everything else: opponents, dice, the team's expected loss.
CONTEXT = np.setdiff1d(np.arange(OBS_SIZE), TOKENS)
