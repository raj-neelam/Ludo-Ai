# Environment design

Status: rules, board, env, tests, self-play training, backend and web page are built. The Balanced rewards (section 5) were chosen on 2026-12-24.

## 1. Rules

| Rule | Behaviour |
| --- | --- |
| Leaving base | Only on a 6, onto the start square |
| Extra roll | After a 6, a capture, or a token reaching home |
| Three sixes in a row | The third six is not played and the turn passes |
| Safe squares | 4 start squares and 4 stars; tokens of any colour can share them |
| Capture | Landing on an opponent on any other track square sends it to base |
| Block | Two tokens of one colour on an ordinary square cannot be landed on or passed |
| Home | Needs the exact number |
| Winner | First player with all four tokens home; the episode ends there |
| Two players | Sit in opposite corners |

Sources disagree about blocks in Ludo King, so it is a switch: `Rules(blocks=False)`. Letting safe squares never block is our own choice, because otherwise a pair could lock a player's start square.

## 2. Position numbers

Every token has a progress value counted along its own path: `0` base, `1..51` shared track, `52..56` home column, `57` home. All four seats use the same numbers, so one network can play any colour.

## 3. Gymnasium interface

- **Action:** `Discrete(4)`, which token to move.
- **Action mask:** `env.action_masks()` and `info["action_mask"]`. An illegal action costs a small penalty and a random legal move is played instead.
- **Step:** one decision by the agent. The env then plays everyone else until the agent has to decide again. Turns with no move, or only one real choice, are played automatically (`auto_forced`).
- **Seat:** random each episode unless `reset(options={"seat": n})`.
- **Self-play:** opponents live inside the env. `ModelAgent(model)` puts a trained model in a seat and `set_opponents()` swaps them between episodes, so the learner can face itself and its older versions.

## 4. What the agent sees: 208 numbers

**How the circular track is handled**

1. The agent's own path is a straight line. Each seat counts from its own start, so its own tokens never cross a seam.
2. Opponents are given as relative distance around the circle, `(enemy - me) mod 52`. A chaser two squares behind reads as 2 wherever it happens.
3. Track positions are also given as (sin, cos), so squares 51 and 0 are neighbours.

**Each own token (4 x 20)**

- Where it is: progress, in base, in home column, home, sin, cos, on a safe square, in a block
- Distances: next safe square, home, nearest enemy ahead, nearest enemy behind
- Danger: how many enemy tokens could capture it with one roll
- If moved with this dice: allowed, captures, value of the capture, lands safe, reaches home, makes a block, danger afterwards

**Each opponent token (12 x 7):** present, progress, in base, home, safe, sin, cos. Opponents are listed in turn order after the agent.

**Global (7):** the dice as six flags, and sixes in a row.

**Outlook (4 x 9, plus 1), added for the second model** (`ludo_env/outlook.py`)

- Each own token now: chance of being captured before the next turn, squares expected to be lost, squares it threatens to take
- If moved with this dice: new progress, new risk, new expected loss, new threat, expected loss of the whole team, and whether it earns another roll
- Expected loss of the whole team now

These come last, so the first model still runs: it reads only the first 171.

## 5. Rewards (Balanced)

| Event | Reward |
| --- | --- |
| Win / lose | +1.00 / -1.00 |
| Capture | +0.05, plus up to +0.15 for how far the victim had come |
| Getting captured | -0.05, minus up to 0.15 for how far the token had come |
| Token reaches home | +0.10 |
| Token leaves base | +0.03 |
| Landing on a safe square | +0.01 |
| Each square moved | +0.0005 |
| Illegal action | -0.05 |

Why this shape: losing a token two squares from home costs a whole lap, losing one at the start costs almost nothing, so captures are priced by distance. The small rewards only guide early learning.

Check: over 1,500 four-player games between heuristic bots, the small rewards added up to a median of 1.07 in wins and 0.59 in losses. The lowest total for a win (1.55) was still above the highest total for a loss (0.74), so winning always paid best. If the trained agent still hunts captures at the cost of games, shrink the small rewards as training goes on.

All values are in `RewardConfig` in `ludo_env/rewards.py`.

## 6. Training the best model

The best model is a **value network** trained by self-play with TD(lambda), the method behind strong backgammon programs (`rl/td.py`). For every legal move it estimates the chance of winning from the position after that move, and takes the highest.

- **Speed:** the rules and inputs are compiled with numba (`rl/fast.py`, checked against the engine by `tests/test_fast.py`).
- **Inputs:** 311 numbers: each player's token positions, risk, threats and blocks, whose turn is next, and sixes in a row.
- **Network:** two hidden layers of 160 and 96.
- **Training:** about 1.17 million self-play games in 100 minutes on 4 CPU cores.
- **Command:** `python -m rl.td --minutes 100`

The earlier PPO trainer (`scripts/train.py`) is still included. The rewards in section 5 and the 208 inputs in section 4 belong to it. The value model learns only from who wins.

## 7. Results

8,000 fresh games per cell, within about 1 point. An equal player wins 25% with four players and 50% one on one.

| Opponent | Best model, 4 players / 1v1 | Best PPO model, 4 players / 1v1 |
| --- | --- | --- |
| Random bot | 87.2% / 95.0% | not re-measured |
| Heuristic bot | 40.8% / 66.6% | 31.9% / 60.3% |
| Advanced heuristic | 35.0% / 62.2% | 26.9% / 55.4% |
| Best PPO model | 33.2% / 58.2% | |

How it plays: [STRATEGY.md](../STRATEGY.md). A stronger player built on the same network: [SEARCH_AI.md](SEARCH_AI.md).
