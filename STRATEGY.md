# How the best model plays

These notes come from watching the best model (`models/ludo_best.npz`) for 3,000 four-player and 3,000 two-player games against the advanced heuristic bot. Reproduce them with `python scripts/strategy.py`.

## Rules of thumb

When you have a choice, take the first of these that you can:

1. **Capture.**
2. **Bring a new token out** on a six.
3. **Rescue a threatened token.**
4. **Move onto a safe square.**
5. **Bring a token home.**

And two things to avoid:

- **Do not step into range** of an opponent (1 to 6 squares ahead of their token) unless you gain something real, such as a capture.
- **Do not rush into the home column.** A token there is finished with danger. Moving your other tokens is usually worth more.

If none of these apply, moving the leading token or the rearmost one matters much less than safety. The model has no fixed habit of always pushing one of them.

## How much each choice matters

"Picks it" is how often the model takes that kind of move when another kind is also possible. "Random" is how often a blind guess would. "Worth" is the model's own estimate of the change in your chance of winning (best move of that kind against the best other move).

| Kind of move | 4 players: picks it | random | worth | 2 players: picks it | random | worth |
| --- | --- | --- | --- | --- | --- | --- |
| Capture | 85% | 36% | +3.0 points | 94% | 33% | +9.6 points |
| Bring a new token out | 94% | 38% | +1.8 | 90% | 36% | +3.7 |
| Rescue a threatened token | 79% | 38% | +1.9 | 78% | 36% | +2.2 |
| Move onto a safe square | 69% | 38% | +0.8 | 59% | 36% | +0.1 |
| Bring a token home | 36% | 37% | -0.5 | 52% | 37% | -0.3 |
| Enter the home column | 28% | 38% | -2.8 | 22% | 38% | -6.8 |
| Move into danger | 10% | 46% | -2.7 | 8% | 40% | -5.1 |

## What this teaches

- **Capturing is the strongest move, above all one on one.** Against a single opponent, every square they lose is your gain. With three opponents it helps you against only one of them, so it is worth less.
- **Tokens on the board give you options.** The model nearly always brings a token out on a six.
- **Safety comes before speed.** It gives up progress to avoid being hit.
- **A token in the home column can wait.** It is safe there. Its spare moves are useful later, when your other tokens would otherwise have to walk into danger.
- **Getting a token home is not urgent** by itself, although it earns an extra roll.

## How far the rules take you

A player that follows only the rules of thumb wins about **21%** of four-player games and **44%** of one-on-one games against the advanced heuristic bot. An equal player wins 25% and 50%. The model wins **35%** and **62%**. So the rules bring you close to a strong hand-written bot. The rest of the model's edge comes from judging the whole board: how exposed each token is, what the opponents can do next, and when to break a rule.

In the desktop lab you can play against it. On the web page, tick "Show the AI's advice" to see which move it prefers in your own games.

## Limits

- This is the strongest model found so far, not a proven perfect strategy.
- The rules assume Ludo King classic rules as built here, including blocks by two tokens of one colour.
- Ludo depends heavily on dice, so even perfect play loses often.
