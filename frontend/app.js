// Runs the game: asks the API what happens next and lets the board show it.

import { API } from "./config.js";
import { Board, Cancelled } from "./board.js";
import { COLORS, HOME, NAMES, SEATS, YARD } from "./layout.js";

const $ = (id) => document.getElementById(id);
const board = new Board($("board"));
let round = 0; // goes up with every new game, so an old one knows to stop
let human = 0;
let answer = null; // resolves the click or key the game is waiting for
let advice = {};

const say = (text) => { $("status").textContent = text; };

async function ask(path, body) {
  let response;
  try {
    response = await fetch(API + path, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  } catch {
    throw new Error(`Cannot reach the game server at ${API}. Check that it is running and allows this page.`);
  }
  if (!response.ok) throw new Error(`The game server answered with an error (${response.status}).`);
  return response.json();
}

function showPlayers() {
  $("players").replaceChildren(...board.seats.map((seat) => {
    const row = board.tokens[seat];
    const card = document.createElement("div");
    card.className = `player${seat === board.active ? " active" : ""}`;
    card.style.setProperty("--color", COLORS[seat]);
    const line = document.createElement("div");
    const name = document.createElement("b");
    name.textContent = `${NAMES[seat]} (${seat === human ? "you" : "AI"})`;
    const home = document.createElement("span");
    home.textContent = `${row.filter((p) => p === HOME).length}/4 home`;
    line.append(name, home);
    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("i");
    fill.style.width = `${(row.reduce((a, b) => a + b, 0) / (4 * HOME)) * 100}%`;
    bar.append(fill);
    card.append(line, bar);
    return card;
  }));
}

const choice = (kind) => new Promise((resolve) => { answer = { kind, resolve }; });

function settle(value) {
  const waiting = answer;
  answer = null;
  waiting.resolve(value);
}

// Tokens on the same square, or all in base, are one choice: label only the first.
function showAdvice() {
  const first = {};
  for (const key of Object.keys(board.choices)) {
    const token = key.split("-")[1];
    const owner = (first[board.tokens[human][token]] ??= key);
    board.choices[key] = null;
    if ($("advice").checked) board.choices[owner] += advice[token];
  }
}

async function show(event) {
  const { seat } = event;
  const who = seat === human ? "You" : NAMES[seat];
  if (event.type === "roll") {
    board.active = seat;
    showPlayers();
    if (seat === human) {
      board.dice = { seat, face: 1, angle: 0, scale: 1, invite: true };
      say("Your turn. Roll the dice.");
      await choice("roll");
    }
    await board.roll(seat, event.value);
    say(event.third_six ? `${who} rolled a third six and lost the turn.`
      : `${who} rolled ${event.value}${event.can_move ? "." : ", no move."}`);
    await board.wait(event.can_move ? 0.15 : 0.45);
    return;
  }
  if (event.captured.length) {
    const victim = event.captured[0][0];
    say(`${who} captured ${victim === human ? "your token" : NAMES[victim]}!`);
  } else if (event.end === HOME) {
    say(`${who} brought a token home.`);
  }
  await board.move(event);
  showPlayers();
}

async function newGame() {
  const mine = ++round;
  answer = null;
  human = $("mode").value === "play" ? 0 : null;
  const players = Number($("count").value);
  const empty = [0, 1, 2, 3].map(() => [0, 0, 0, 0]);
  board.reset(SEATS[players], empty);
  showPlayers();
  say("Starting");
  try {
    let reply = await ask("/api/new", { players, human });
    while (mine === round) {
      for (const event of reply.events) {
        await show(event);
        if (mine !== round) return;
      }
      const { state } = reply;
      if (state.winner !== null) {
        say(state.winner === human ? "You win! Well played." : `${NAMES[state.winner]} wins the game.`);
        await board.celebrate(state.winner);
        return;
      }
      let token = null;
      if (state.waiting) {
        advice = reply.advice;
        board.choices = Object.fromEntries(reply.legal.map((t) => [`${human}-${t}`, null]));
        showAdvice();
        say(`You rolled ${state.dice}. Choose a token.`);
        token = await choice("token");
        board.choices = {};
        say(`You rolled ${state.dice}.`);
      }
      reply = await ask("/api/play", { state, human, token });
    }
  } catch (error) {
    if (mine === round && !(error instanceof Cancelled)) say(error.message);
  }
}

$("board").addEventListener("pointerdown", (event) => {
  if (!answer) return;
  const at = board.toCell(event);
  if (answer.kind === "roll") {
    const [x, y] = YARD[human];
    if (at[0] >= x && at[0] <= x + 6 && at[1] >= y && at[1] <= y + 6) settle();
  } else {
    const key = board.tokenAt(at);
    if (key) settle(Number(key.split("-")[1]));
  }
});

document.addEventListener("keydown", (event) => {
  if (!answer || event.target.closest("select, button, input")) return;
  if (answer.kind === "roll" && event.code === "Space") {
    event.preventDefault();
    settle();
  } else if (answer.kind === "token" && `${human}-${Number(event.key) - 1}` in board.choices) {
    settle(Number(event.key) - 1);
  }
});

$("setup").addEventListener("submit", (event) => {
  event.preventDefault();
  document.activeElement.blur(); // so Space rolls the dice, not this button
  newGame();
});
$("speed").addEventListener("change", (event) => { board.speed = Number(event.target.value); });
$("advice").addEventListener("change", showAdvice);
newGame();
