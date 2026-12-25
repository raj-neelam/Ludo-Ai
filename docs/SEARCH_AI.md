# Search AI: looking ahead before moving

The Search AI is the AI's value network plus look-ahead (`rl/search.py`).

## How it decides

1. List the legal moves. Drop any the network rates more than 8 points of win chance below the best (pruning).
2. For each remaining move, try all six dice rolls for whoever plays next.
3. For each roll, that player takes the move that is best for itself.
4. Do this for the next two rolls, then let the network score every position reached.
5. Play the move with the best average.

A six rolls again, and a third six in a row is lost, as in the game. The dice have no memory: after a six, the chance of another is still 1 in 6.

This is called **expectimax**. Alpha-beta pruning needs two players who take turns without chance, so it does not fit dice. Weak moves are pruned before searching instead.

It adds to TD(lambda) rather than replacing it: TD learning trained the network that judges positions, and the search looks ahead with that judgement. Strong backgammon programs work this way.

## What the tuning showed

All one on one against the plain AI unless stated. 50% is equal.

| Setting | Win rate |
| --- | --- |
| Look 1 roll ahead | 53.6% |
| Look 2 rolls ahead (chosen) | 56.1% |
| 2 rolls against 1 roll | 52.0% |
| 3 rolls against 2 rolls | 50.6% (within luck, about 8 times slower) |
| Extra reward for captures (-0.03, +0.03, +0.08) | 49.3 to 49.5% |
| Extra penalty for risk (-0.05, +0.05, +0.15) | 49.2 to 49.8% |

The extra capture and risk weights added nothing: the network had already learned how much a capture is worth. They stay at zero.

## Against the other players

| Opponent | Search AI, 1v1 | AI, 1v1 | Search AI, 4 players | AI, 4 players |
| --- | --- | --- | --- | --- |
| The plain AI | 56.1% | 50% | 27.7% | 25% |
| Random | 96.0% | 94.7% | 88.4% | 87.7% |
| Heuristic | 70.7% | 66.5% | 43.5% | 41.7% |
| Advanced heuristic | 68.7% | 62.5% | 39.4% | 35.3% |

The plain-AI row is 12,000 games per figure (within 1 point). The others are 4,000 games (within about 1.5 points).

Against the plain AI: `python -m rl.tournament --games 4000`.
