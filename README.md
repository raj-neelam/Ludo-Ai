# LUDO AI

### A REINFORCEMENT LEARNING AGENT THAT TAUGHT ITSELF LUDO BY LEARNING FROM ITS OWN MISTAKES

This AI was given the rules of Ludo and never told which moves are good. It began by playing at random, played about **1.17 million games against itself**, and corrected its judgement after its mistakes. The goal is an AI that masters the game so well that no human can outplay it.

![Highlights of a real game that the Search AI, in red, wins against three other bots](docs/images/game.gif)

*Highlights of one real game. Red is the Search AI, the strongest player here. Green, yellow and blue are the other bots.*

**Do you think you can beat it?** There are two ways to play, and the trained AI is included in both.

| | In your browser | Python version |
| --- | --- | --- |
| **How to start** | **[Open the game](https://raj-neelam.github.io/Ludo-Ai/)**, or download the project and double-click `index.html` | Download the project and double-click `run.bat` ([full steps](#run-the-python-version)) |
| **You need** | A browser | Windows, macOS or Linux with Python 3.10 or newer |
| **Best for** | Playing right away, on a computer or phone | Big experiments, training and changing the code |

[![The browser version, showing the AI's win chance for each move](docs/images/browser.png)](https://raj-neelam.github.io/Ludo-Ai/)

## How it learns

The method is **TD(λ) self-play**, a form of reinforcement learning made famous by strong backgammon programs.

```mermaid
flowchart LR
    A[Play a game<br>against itself] --> B[Estimate the chance<br>of winning after<br>every move]
    B --> C[Compare each estimate<br>with what<br>happened next]
    C --> D[The gap is<br>the mistake]
    D --> E[Adjust the network<br>to shrink it]
    E --> A
```

1. **It guesses.** A small neural network looks at the board and estimates the chance of winning.
2. **It finds out.** The game moves on, and the later positions and the final result show how good the guess was.
3. **It corrects itself.** If it felt safe and then lost a token, positions like that one are marked down. If a move led to a win, they are marked up.
4. **It repeats.** The improved network plays the next games. Now and then it tries a random move, so it keeps discovering new ideas.

Its only reward is winning. Nobody told it that capturing is good or that danger is bad. It worked out how much each is worth.

![Win rate against the Advanced heuristic bot during training, rising from 9% to 63% one on one and from 2% to 35% with four players](docs/images/learning-curve.png)

*Each training point is 4,000 games. The starting point is the average of five untrained networks, 1,000 games each. Training took about 100 minutes on 4 CPU cores, with no graphics card.*

## How it chooses a move

![The Search AI showing its estimated chance of winning for each token it could move](docs/images/ai-choosing.gif)

*The numbers are the AI's own estimates of its chance to win after each move. Gold is the move it plays. "Skipped" moves looked too weak to study further.*

The **AI** scores the position after each legal move and plays the best one. The **Search AI** goes further. It imagines the next two dice rolls, every number that could come up and the best reply to each, and then plays the move with the best average. The details are in [docs/SEARCH_AI.md](docs/SEARCH_AI.md).

## Meet the players

You can put any of these in any seat.

| Player | How it thinks | Speciality |
| --- | --- | --- |
| **Search AI** | The trained network, plus looking two dice rolls ahead | The strongest. Sees danger and chances before they arrive |
| **AI** | The trained network alone | Learned everything from self-play. Balances attack and safety, and answers instantly |
| **Advanced heuristic** | Hand-written: counts the squares a move gains and may lose | Careful with risk. The best bot written by hand |
| **Heuristic** | Hand-written: capture, reach home, stay safe, run from danger | Plays like a sensible casual player |
| **Random** | Picks any legal move | The baseline. Shows what luck alone can do |
| **Human** | You | The challenge |

## How strong it is

**All four at one table.** 5,000 games with colours shuffled. An equal player would win 25%.

| Player | Games won |
| --- | --- |
| **Search AI** | **34.7%** |
| AI | 31.1% |
| Advanced heuristic | 18.3% |
| Heuristic | 15.9% |

**One on one.** An equal player would win 50%.

| Opponent | Search AI wins | AI wins |
| --- | --- | --- |
| Random | 96.0% | 94.7% |
| Heuristic | 70.7% | 66.5% |
| Advanced heuristic | 68.7% | 62.5% |
| AI | 56.1% | 50% |

**Can a human beat it?** In a single game, yes: Ludo runs on dice, and even perfect play loses sometimes. Skill shows over many games. It has not yet been measured against people, so play a series and see how you do.

### What it discovered

After training, we watched which moves it prefers. The habits it found by itself:

- **Capture whenever you can.** This matters most one on one.
- **Bring a new token out on a six.** More tokens mean more options.
- **Safety before speed.** It gives up progress to avoid being hit.
- **Do not rush into the home column.** A token there is already safe, so other tokens usually need the move more.

The numbers behind these are in [STRATEGY.md](STRATEGY.md).

## Play in your browser

Open [raj-neelam.github.io/Ludo-Ai](https://raj-neelam.github.io/Ludo-Ai/). To play without the internet, download the project, extract it and double-click `index.html`. There is nothing to install.

- **Play or watch:** choose who sits in each seat. You can swap a player at any time, even in the middle of a game.
- **See what the AI thinks:** tick "Show the AI's win chance for each move". On your own turn it becomes advice from the Search AI.
- **Compare the players:** let the bots play up to 5,000 games against each other and watch the win rates settle.

The page is plain HTML, CSS and JavaScript. The network and the look-ahead search run on your own device, and a test checks that they make the same decisions as the Python code.

## Run the Python version

### Windows

1. Install [Python](https://www.python.org/downloads/) 3.10 or newer (64-bit). Tick **Add python.exe to PATH** during setup.
2. On this page, choose **Code**, then **Download ZIP**, and extract the ZIP file.
3. Double-click **`run.bat`**.

The first run downloads the packages it needs, about 70 MB, so it needs the internet once. After that it opens directly and works offline. You do not need to train or download a model.

If Windows shows a blue "Windows protected your PC" box, choose **More info**, then **Run anyway**. It appears because the file came from the internet.

### macOS and Linux

```bash
git clone https://github.com/raj-neelam/Ludo-Ai.git
cd Ludo-Ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m lab
```

## Experiment in the lab

![The Ludo AI Lab setup window, where you choose who sits in each seat](docs/images/lab-setup.png)

`run.bat` opens the **Ludo AI Lab**.

- **Play:** set one seat to Human and the others to any bot. Click ROLL, then click the token you want to move. Esc returns to the setup.
- **Watch:** fill every seat with bots, choose a speed from 0.5x to 8x, and see how each one plays.
- **Run an experiment:** play 100 to 20,000 games without drawing the board and compare the results in charts.

![Charts from a 5,000-game experiment between the four bots](docs/images/lab-experiment.png)

Some questions to try:

- How often does the Search AI beat three copies of the Advanced heuristic?
- Does the gap between the AI and the Heuristic grow with two players instead of four?
- Does the player who rolls first have an edge? The results show "Starter wins".

Dice make short runs misleading. Use a few thousand games before trusting a small difference.

## What is included

| Path | What it holds |
| --- | --- |
| `index.html`, `assets/` | The browser version: page, styles, fonts, game code and the trained AI |
| `run.bat` | Sets up the Python version and opens the lab |
| `training/best_model/` | **The trained AI that the lab uses** (0.26 MB) |
| `models/`, `backend/best_model/` | Copies of the same model, for your own code and for the server version |
| `lab/` | The setup window, games on the board, experiments and charts |
| `ludo_env/` | The rules, the board and the hand-written bots, as a Gymnasium environment |
| `rl/` | Self-play training, the network and the look-ahead search |
| `scripts/`, `tests/` | Command-line tools and tests |
| `backend/`, `frontend/` | An optional web version that runs the AI on a server |
| `docs/` | Design notes and images |

The Python packages are not included. `run.bat` installs them into a `.venv` folder inside the project.

## For developers

Activate the environment first: `.venv\Scripts\activate` on Windows, `source .venv/bin/activate` elsewhere.

<details>
<summary><b>Train your own model</b></summary>

```bash
pip install -r requirements-train.txt
python -m rl.td --minutes 100                               # trains by self-play
python -m rl.publish training/checkpoints/td/best.npz       # the lab and the browser use it if it beats the current one
```

Other tools:

```bash
python scripts/strategy.py                 # which moves the model prefers
python scripts/analyze.py                  # win rates and playing habits
python -m rl.tournament --games 4000       # Search AI against the plain AI
python scripts/train.py --steps 4000000    # the earlier PPO trainer, which was weaker
python scripts/benchmark.py                # speed without drawing
python -m pytest                           # tests
```

</details>

<details>
<summary><b>Use the environment in code</b></summary>

```python
from ludo_env import LudoEnv, HeuristicAgent

env = LudoEnv(render_mode=None, num_players=4, opponents=HeuristicAgent())
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(info["action_mask"].argmax())
```

`render_mode` is `None` (fast, never loads pygame), `"human"` (animated window) or `"rgb_array"`.

</details>

<details>
<summary><b>Run the server version</b></summary>

Most people do not need this: `index.html` plays the same AI without a server.

Set `LOCAL = True` at the top of `backend/main.py`, then:

```bash
pip install -r backend/requirements.txt
uvicorn backend.main:app --port 8000
```

Open http://127.0.0.1:8000.

To publish it, keep `LOCAL = False` and:

1. Run the backend from the repository root with the same `uvicorn` command, adding `--host 0.0.0.0` and your host's port. Set the environment variable `ALLOWED_ORIGINS` to the address of your page, for example `https://name.github.io`. It needs `backend/`, `ludo_env/` and `rl/`, but not PyTorch.
2. Put the backend's address in `frontend/config.js` and publish the `frontend/` folder on any static host.

| Endpoint | What it does |
| --- | --- |
| `GET /api/health` | Mode, and which model is loaded |
| `POST /api/new` | Starts a game and plays until a person must choose |
| `POST /api/play` | Takes the position and the chosen token, plays on, returns the events to animate |

The server stores no games. A new best model is picked up when the backend restarts.

</details>

Rules, network inputs and full results: [docs/ENV_DESIGN.md](docs/ENV_DESIGN.md)
