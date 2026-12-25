// The game at the top of the page: people and bots around one board.

(() => {
  const { Board, Cancelled, COLORS, NAMES, YARD } = LudoBoard;
  const $ = (id) => document.getElementById(id);
  const engine = createEngine(LUDO_MODEL);
  const { HOME, SEATS } = engine;
  const board = new Board($("board"));
  const CHANGED = Symbol("a seat got a new player");

  const seats = ["human", "search", "ai", "advanced"]; // who sits where, by colour
  let game = null;
  let round = 0; // goes up with every new game, so an old one knows to stop
  let waiting = null; // the click or key the game is waiting for
  let counted = false; // whether a person played this whole game

  const say = (text) => { $("status").textContent = text; };
  const isHuman = (seat) => seats[seat] === "human";
  const alone = () => game.seats.filter(isHuman).length === 1;
  const nameOf = (seat) => (isHuman(seat) && alone() ? "You" : NAMES[seat]);

  // -- your record, kept in this browser ---------------------------------

  const KEY = "ludo-ai-record";
  let record = { played: 0, won: 0 };
  try {
    const saved = JSON.parse(localStorage.getItem(KEY));
    if (saved && saved.played >= saved.won) record = saved;
  } catch { /* storage is blocked: count for this visit only */ }

  function showRecord() {
    $("record").textContent = record.played
      ? `Your record: ${record.won} won of ${record.played} played` : "Your record: no finished games yet";
  }

  function addResult(won) {
    record.played++;
    if (won) record.won++;
    try { localStorage.setItem(KEY, JSON.stringify(record)); } catch { /* see above */ }
    showRecord();
  }

  // -- the seats ----------------------------------------------------------

  function buildSeats() {
    $("seats").replaceChildren(...[0, 1, 2, 3].map((seat) => {
      const card = document.createElement("div");
      card.className = "seat";
      card.style.setProperty("--color", COLORS[seat]);
      const select = document.createElement("select");
      select.setAttribute("aria-label", `Who plays ${NAMES[seat]}`);
      for (const [kind, { name, short }] of Object.entries(LUDO_PLAYERS)) {
        select.add(new Option(short ?? name, kind, false, kind === seats[seat]));
      }
      select.addEventListener("change", () => {
        seats[seat] = select.value;
        counted = false; // the players changed during the game
        showSeats();
        if (waiting) settle(CHANGED);
      });
      const label = document.createElement("b");
      label.textContent = NAMES[seat];
      const home = document.createElement("span");
      const bar = document.createElement("div");
      bar.className = "bar";
      bar.append(document.createElement("i"));
      card.append(label, select, home, bar);
      return card;
    }));
  }

  function showSeats() {
    [...$("seats").children].forEach((card, seat) => {
      const row = board.tokens[seat];
      card.hidden = !game.seats.includes(seat);
      card.classList.toggle("active", seat === board.active);
      card.querySelector("select").value = seats[seat];
      card.querySelector("span").textContent = `${row.filter((p) => p === HOME).length}/4 home`;
      card.querySelector("i").style.width = `${(row.reduce((a, b) => a + b, 0) / (4 * HOME)) * 100}%`;
    });
  }

  // -- waiting for a person ------------------------------------------------

  const ask = (kind, seat) => new Promise((resolve) => {
    waiting = { kind, seat, resolve };
    $("roll").disabled = kind !== "roll";
  });

  function settle(value) {
    const { resolve } = waiting;
    waiting = null;
    $("roll").disabled = true;
    resolve(value);
  }

  // Shows the win chance over each token that can move, when that is wanted.
  function showChoices(seat, { moves, scores, token }, chances) {
    board.choices = Object.fromEntries(game.legal.map((t) => [`${seat}-${t}`, null]));
    if (!chances) return;
    moves.forEach((t, i) => { board.choices[`${seat}-${t}`] = scores[i]; });
    board.picked = `${seat}-${token}`;
  }

  function hideChoices() {
    board.choices = {};
    board.picked = null;
  }

  // -- one game ------------------------------------------------------------

  async function rollTurn(seat) {
    while (isHuman(seat)) {
      board.dice = { seat, face: 1, angle: 0, scale: 1, invite: true };
      say(alone() ? "Your turn. Roll the dice." : `${NAMES[seat]}, roll the dice.`);
      if (await ask("roll", seat) !== CHANGED) break;
    }
    const legal = game.roll();
    await board.roll(seat, game.dice);
    const lost = game.sixes === 3;
    say(lost ? `${nameOf(seat)} rolled a third six and lost the turn.`
      : `${nameOf(seat)} rolled ${game.dice}${legal.length ? "." : ", no move."}`);
    await board.wait(legal.length ? 0.15 : 0.45);
    return legal.length > 0;
  }

  async function chooseToken(seat) {
    const moves = engine.choices(game);
    if (moves.length === 1) return moves[0];
    while (true) {
      const kind = seats[seat];
      const person = kind === "human";
      const thinks = kind === "ai" || kind === "search";
      const chances = $("chances").checked;
      // People get the advice of the strongest player.
      const plan = person && !chances ? { moves } : engine.decide(person ? "search" : kind, game);
      if (person) {
        showChoices(seat, plan, chances);
        say(`${nameOf(seat)} rolled ${game.dice}. Choose a token.`);
        const answer = await ask("token", seat);
        hideChoices();
        if (answer === CHANGED) continue;
        say(`${nameOf(seat)} rolled ${game.dice}.`);
        return answer;
      }
      if (thinks && chances) {
        showChoices(seat, plan, true);
        await board.wait(0.9);
        hideChoices();
      }
      return plan.token;
    }
  }

  async function playMove(seat, token) {
    const move = game.play(token);
    if (move.captured.length) {
      const victim = move.captured[0][0];
      say(`${nameOf(seat)} captured ${isHuman(victim) && alone() ? "your token" : NAMES[victim]}!`);
    } else if (move.end === HOME) {
      say(`${nameOf(seat)} brought a token home.`);
    }
    await board.move(move);
    showSeats();
  }

  async function newGame() {
    const mine = ++round;
    waiting = null;
    $("roll").disabled = true;
    game = new engine.Game(Number($("count").value));
    counted = game.seats.filter(isHuman).length === 1;
    board.reset(game.seats, game.tokens);
    showSeats();
    try {
      while (game.winner === null) {
        const seat = game.current;
        board.active = seat;
        showSeats();
        if (await rollTurn(seat)) {
          const token = await chooseToken(seat);
          if (mine !== round) return;
          await playMove(seat, token);
        } else {
          game.skip();
        }
        if (mine !== round) return;
      }
      const { winner } = game;
      const you = isHuman(winner) && alone();
      if (counted) addResult(you);
      say(you ? "You win! Well played." : `${NAMES[winner]} wins (${LUDO_PLAYERS[seats[winner]].name}).`);
      await board.celebrate(winner);
    } catch (error) {
      if (!(error instanceof Cancelled)) throw error;
    }
  }

  // Sets the table for a one-on-one game, from the player cards.
  function challenge(kind) {
    $("count").value = "2";
    seats[0] = "human";
    seats[2] = kind;
    newGame();
    $("play").scrollIntoView({ behavior: "smooth" });
  }

  // -- input ----------------------------------------------------------------

  $("board").addEventListener("pointerdown", (event) => {
    if (!waiting) return;
    const at = board.toCell(event);
    if (waiting.kind === "roll") {
      const [x, y] = YARD[waiting.seat];
      if (at[0] >= x && at[0] <= x + 6 && at[1] >= y && at[1] <= y + 6) settle();
    } else {
      const key = board.tokenAt(at);
      if (key) settle(Number(key.split("-")[1]));
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.target.closest("select, button, input, a")) return;
    // Space must not scroll the board away while someone else is moving.
    if (event.code === "Space" && $("board").getBoundingClientRect().bottom > 0) event.preventDefault();
    if (!waiting) return;
    const token = Number(event.key) - 1;
    if (waiting.kind === "roll" && event.code === "Space") {
      settle();
    } else if (waiting.kind === "token" && `${waiting.seat}-${token}` in board.choices) {
      settle(token);
    }
  });

  $("roll").addEventListener("click", () => {
    if (waiting?.kind !== "roll") return;
    settle();
    $("board").focus({ preventScroll: true }); // so 1 to 4 and Space work next
  });
  $("new").addEventListener("click", (event) => {
    event.currentTarget.blur();
    newGame();
  });
  $("count").addEventListener("change", newGame);
  $("speed").addEventListener("change", (event) => { board.speed = Number(event.target.value); });
  $("chances").addEventListener("change", () => {
    if (waiting?.kind === "token") settle(CHANGED); // draw the choices again
  });

  // -- the player cards --------------------------------------------------------

  $("cards").replaceChildren(...LUDO_BOTS.map((kind) => {
    const { name, color, level, how, good } = LUDO_PLAYERS[kind];
    const card = document.createElement("article");
    card.style.setProperty("--color", color);
    const add = (tag, text, className = "") => {
      const node = document.createElement(tag);
      node.textContent = text;
      node.className = className;
      card.append(node);
      return node;
    };
    add("p", level, "level");
    add("h3", name);
    add("p", how);
    add("p", good, "good");
    add("button", "Play one on one").addEventListener("click", () => challenge(kind));
    return card;
  }));

  buildSeats();
  showRecord();
  newGame();
})();
