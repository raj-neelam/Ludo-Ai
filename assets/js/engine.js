// The rules, the trained network and the bots.
//
// The same logic as ludo_env/engine.py, ludo_env/agents.py, rl/fast.py and rl/search.py.
// tests/test_web.py checks that both make the same decisions.
//
// Everything sits inside one function so that experiments can hand its source to
// background workers, which also works when the page is opened from a folder.

function createEngine(model) {
  const BASE = 0, LAST_TRACK = 51, HOME = 57, TRACK_LEN = 52;
  const START = [0, 13, 26, 39];
  const SAFE = new Uint8Array(TRACK_LEN);
  for (const s of START) SAFE[s] = SAFE[s + 8] = 1;
  const SEATS = { 2: [0, 2], 3: [0, 1, 2], 4: [0, 1, 2, 3] };
  const mod = (a, n) => ((a % n) + n) % n;

  // -- rules -------------------------------------------------------------

  const squareOf = (seat, p) => (p >= 1 && p <= LAST_TRACK ? (START[seat] + p - 1) % TRACK_LEN : -1);
  const allHome = (row) => row[0] === HOME && row[1] === HOME && row[2] === HOME && row[3] === HOME;
  const copy = (tokens) => tokens.map((row) => row.slice());
  const count = (row, p) => (row[0] === p) + (row[1] === p) + (row[2] === p) + (row[3] === p);

  // Two tokens of one colour on an ordinary square stop everyone else.
  function hasBlock(tokens, seats, seat, square) {
    if (SAFE[square]) return false;
    for (const other of seats) {
      if (other === seat) continue;
      const progress = mod(square - START[other], TRACK_LEN) + 1;
      if (progress <= LAST_TRACK && count(tokens[other], progress) >= 2) return true;
    }
    return false;
  }

  function canMove(tokens, seats, seat, token, dice) {
    const start = tokens[seat][token];
    if (start === BASE) return dice === 6;
    const end = start + dice;
    if (end > HOME) return false;
    for (let p = start + 1; p <= Math.min(end, LAST_TRACK); p++) {
      if (hasBlock(tokens, seats, seat, squareOf(seat, p))) return false;
    }
    return true;
  }

  function legalMoves(tokens, seats, seat, dice) {
    return [0, 1, 2, 3].filter((t) => canMove(tokens, seats, seat, t, dice));
  }

  // Tokens on the same square are the same choice, so only the first is kept.
  function distinctMoves(tokens, seats, seat, dice) {
    const row = tokens[seat];
    return legalMoves(tokens, seats, seat, dice).filter((t, i, all) => all.findIndex((u) => row[u] === row[t]) === i);
  }

  // Moves in place. captured holds [seat, token, old progress].
  function applyMove(tokens, seats, seat, token, dice) {
    const start = tokens[seat][token];
    const end = start === BASE ? 1 : start + dice;
    const square = squareOf(seat, end);
    const captured = [];
    if (square >= 0 && !SAFE[square]) {
      for (const other of seats) {
        if (other === seat) continue;
        for (let t = 0; t < 4; t++) {
          if (squareOf(other, tokens[other][t]) === square) {
            captured.push([other, t, tokens[other][t]]);
            tokens[other][t] = BASE;
          }
        }
      }
    }
    tokens[seat][token] = end;
    return { seat, token, start, end, captured };
  }

  const nextSeat = (seats, seat) => seats[(seats.indexOf(seat) + 1) % seats.length];
  const rollDice = () => 1 + Math.floor(Math.random() * 6);

  // One game. The caller loops: roll(), then play(token) or skip().
  class Game {
    constructor(players) {
      this.seats = SEATS[players];
      this.tokens = [0, 1, 2, 3].map(() => [0, 0, 0, 0]);
      this.current = this.seats[Math.floor(Math.random() * this.seats.length)];
      this.dice = this.sixes = this.rolls = 0;
      this.legal = [];
      this.winner = null;
    }

    roll(value = rollDice()) {
      this.dice = value;
      this.rolls++;
      this.sixes = value === 6 ? this.sixes + 1 : 0;
      this.legal = this.sixes === 3 ? [] : legalMoves(this.tokens, this.seats, this.current, value);
      return this.legal;
    }

    play(token) {
      const move = applyMove(this.tokens, this.seats, this.current, token, this.dice);
      this.legal = [];
      if (allHome(this.tokens[this.current])) this.winner = this.current;
      else if (!(this.dice === 6 || move.captured.length || move.end === HOME)) this.pass();
      return move;
    }

    // No legal move. A six still earns another roll, a third six does not.
    skip() {
      if (this.dice !== 6 || this.sixes === 3) this.pass();
    }

    pass() {
      this.sixes = 0;
      this.current = nextSeat(this.seats, this.current);
    }
  }

  // -- odds for the next turn -------------------------------------------

  // Chance of moving exactly this many squares: directly, or after a six.
  const REACH = [0, ...Array(6).fill(1 / 6), ...Array(6).fill(1 / 36)];
  const FROM_BASE = 1 / 36;

  function hitChance(tokens, seats, seat, square) {
    let escape = 1;
    for (const other of seats) {
      if (other === seat) continue;
      const ahead = mod(square - START[other], TRACK_LEN) + 1;
      if (ahead > LAST_TRACK) continue;
      const row = tokens[other];
      let chance = 0;
      for (let t = 0; t < 4; t++) {
        const p = row[t];
        if (p >= ahead || row.indexOf(p) < t) continue;
        if (p === BASE) {
          if (ahead > 1 && ahead - 1 <= 6) chance += FROM_BASE;
        } else if (ahead - p <= 12) {
          chance += REACH[ahead - p];
        }
      }
      escape *= 1 - Math.min(chance, 1);
    }
    return 1 - escape;
  }

  // -- the trained network ----------------------------------------------

  const HIST = 56, BLOCK = 2 + HIST + 12 + 5, FEATURES = 4 * BLOCK + 7;
  const [H1, H2] = [model.b1.length, model.b2.length];
  const h1 = new Float32Array(H1), h2 = new Float32Array(H2);
  const x = new Float32Array(FEATURES);

  // What one player's position looks like in numbers.
  function describe(tokens, seats, seat, at) {
    const order = tokens[seat].slice().sort((a, b) => b - a);
    let total = 0, loss = 0, threat = 0, safeCount = 0, blocks = 0;
    for (let i = 0; i < 4; i++) {
      const p = order[i], square = squareOf(seat, p);
      const open = square >= 0 && !SAFE[square];
      const paired = count(order, p) >= 2;
      const risk = open && !paired ? hitChance(tokens, seats, seat, square) : 0;
      const safe = p > 0 && !open;
      if (open && paired && (i === 0 || order[i - 1] !== p)) blocks++;
      if (p === BASE) x[at] += 0.25;
      else if (p === HOME) x[at + 1] += 0.25;
      else x[at + 1 + p] += 0.5;
      const base = at + 2 + HIST + 3 * i;
      x[base] = p / HOME;
      x[base + 1] = risk;
      x[base + 2] = safe ? 1 : 0;
      total += p;
      loss += risk * p;
      if (safe) safeCount++;
      if (square < 0) continue;
      for (const other of seats) {
        if (other === seat) continue;
        for (let t = 0; t < 4; t++) {
          const q = tokens[other][t], target = squareOf(other, q);
          if (target < 0 || SAFE[target]) continue;
          const gap = mod(target - square, TRACK_LEN);
          if (gap >= 1 && gap <= 12 && p + gap <= LAST_TRACK) threat += REACH[gap] * q;
        }
      }
    }
    const tail = at + 2 + HIST + 12;
    x[tail] = total / 228;
    x[tail + 1] = loss / HOME;
    x[tail + 2] = threat / HOME;
    x[tail + 3] = safeCount / 4;
    x[tail + 4] = blocks / 2;
  }

  // Chance that `me` wins when `mover` is about to roll.
  function winChance(tokens, seats, me, mover, sixes) {
    x.fill(0);
    for (const seat of seats) describe(tokens, seats, seat, mod(seat - me, 4) * BLOCK);
    x[4 * BLOCK + mod(mover - me, 4)] = 1;
    if (sixes) x[4 * BLOCK + 4 + Math.min(sixes, 2) - 1] = 1;
    x[4 * BLOCK + 6] = seats.length === 2 ? 1 : 0;

    const { w1, b1, w2, b2, w3, b3 } = model;
    h1.set(b1);
    for (let j = 0; j < FEATURES; j++) {
      const v = x[j];
      if (v !== 0) for (let k = 0, at = j * H1; k < H1; k++) h1[k] += v * w1[at + k];
    }
    h2.set(b2);
    for (let j = 0; j < H1; j++) {
      const v = h1[j];
      if (v > 0) for (let k = 0, at = j * H2; k < H2; k++) h2[k] += v * w2[at + k];
    }
    let z = b3[0];
    for (let j = 0; j < H2; j++) if (h2[j] > 0) z += h2[j] * w3[j];
    return 1 / (1 + Math.exp(-z));
  }

  // The network's win chance for `seat` after each move.
  function moveValues(tokens, seats, seat, dice, sixes, moves) {
    return moves.map((token) => {
      const after = copy(tokens);
      const { captured, end } = applyMove(after, seats, seat, token, dice);
      if (allHome(after[seat])) return 1;
      const again = dice === 6 || captured.length > 0 || end === HOME;
      return winChance(after, seats, seat, again ? seat : nextSeat(seats, seat), again ? sixes : 0);
    });
  }

  const argmax = (values) => values.reduce((best, v, i) => (v > values[best] ? i : best), 0);

  // -- looking ahead (expectimax) ---------------------------------------

  const DEPTH = 2; // dice rolls
  const MARGIN = 0.08; // moves this far below the favourite are not studied

  // Win chance for `me`, averaged over the next `depth` rolls. Each player
  // answers with the move that is best for itself.
  function expect(tokens, seats, me, mover, sixes, depth) {
    if (depth === 0) return winChance(tokens, seats, me, mover, sixes);
    let total = 0;
    for (let dice = 1; dice <= 6; dice++) {
      const run = dice === 6 ? sixes + 1 : 0;
      const moves = run < 3 ? distinctMoves(tokens, seats, mover, dice) : [];
      let after = tokens, again = run === 1 || run === 2;
      if (moves.length) {
        const pick = moves.length > 1 ? argmax(moveValues(tokens, seats, mover, dice, run, moves)) : 0;
        after = copy(tokens);
        const { captured, end } = applyMove(after, seats, mover, moves[pick], dice);
        if (allHome(after[mover])) {
          total += mover === me ? 1 : 0;
          continue;
        }
        again = dice === 6 || captured.length > 0 || end === HOME;
      }
      total += expect(after, seats, me, again ? mover : nextSeat(seats, mover), again ? run : 0, depth - 1);
    }
    return total / 6;
  }

  // A win chance for each move, or null for moves too weak to study.
  function searchValues(tokens, seats, seat, dice, sixes, moves) {
    const quick = moveValues(tokens, seats, seat, dice, sixes, moves);
    const best = Math.max(...quick);
    return moves.map((token, i) => {
      if (quick[i] < best - MARGIN) return null;
      const after = copy(tokens);
      const { captured, end } = applyMove(after, seats, seat, token, dice);
      if (allHome(after[seat])) return 1;
      const again = dice === 6 || captured.length > 0 || end === HOME;
      return expect(after, seats, seat, again ? seat : nextSeat(seats, seat), again ? sixes : 0, DEPTH);
    });
  }

  // -- hand-written bots ------------------------------------------------

  // How many opponent tokens could land on this square with one roll.
  function danger(tokens, seats, seat, square, gone = -1) {
    if (square < 0 || SAFE[square]) return 0;
    let n = 0;
    for (const other of seats) {
      if (other === seat) continue;
      for (const p of tokens[other]) {
        const from = squareOf(other, p);
        if (from < 0 || from === gone) continue;
        const gap = mod(square - from, TRACK_LEN);
        if (gap >= 1 && gap <= 6 && p + gap <= LAST_TRACK) n++;
      }
    }
    return n;
  }

  // Capture, get home, stay safe, run from danger.
  function heuristicScore(tokens, seats, seat, dice, token) {
    const p = tokens[seat][token];
    const { captured, end } = applyMove(copy(tokens), seats, seat, token, dice);
    const target = squareOf(seat, end);
    let score = end / HOME;
    score += captured.reduce((sum, v) => sum + (4 + (6 * v[2]) / HOME), 0);
    if (end === HOME) score += 4;
    if (p === BASE) score += 3;
    if ((target >= 0 && SAFE[target]) || (p <= LAST_TRACK && end > LAST_TRACK)) score += 2;
    score += danger(tokens, seats, seat, squareOf(seat, p)) * (1 + (3 * p) / HOME);
    score -= danger(tokens, seats, seat, target, captured.length ? target : -1) * (1 + (3 * end) / HOME);
    return score;
  }

  // Squares a move gains, minus the squares it is likely to lose.
  function advancedScore(tokens, seats, seat, dice, token) {
    const start = tokens[seat][token];
    const after = copy(tokens);
    const { captured, end } = applyMove(after, seats, seat, token, dice);
    const row = after[seat];
    const open = (who, p) => {
      const square = squareOf(who, p);
      return square >= 0 && !SAFE[square] && count(after[who], p) < 2;
    };
    let score = end - start + captured.reduce((sum, v) => sum + v[2], 0);
    if (captured.length || end === HOME) score += 8;
    if (start === BASE) score += 8;
    if (end === HOME) score += 4;
    let lost = 0, hunt = 0;
    for (const p of row) {
      const square = squareOf(seat, p);
      if (p > LAST_TRACK || (square >= 0 && SAFE[square])) score += 2;
      if (open(seat, p)) lost += hitChance(after, seats, seat, square) * p;
      if (square < 0) continue;
      let threat = 0;
      for (const other of seats) {
        if (other === seat) continue;
        for (const q of after[other]) {
          if (!open(other, q)) continue;
          const gap = mod(squareOf(other, q) - square, TRACK_LEN);
          if (gap >= 1 && gap <= 12 && p + gap <= LAST_TRACK) threat += REACH[gap] * q;
        }
      }
      hunt += threat;
    }
    return score - lost + 0.5 * hunt;
  }

  // -- players -----------------------------------------------------------

  // Each scores the given moves of the current position. The highest is played.
  const SCORERS = {
    random: (g, moves) => moves.map(() => Math.random()),
    heuristic: (g, moves) => moves.map((t) => heuristicScore(g.tokens, g.seats, g.current, g.dice, t)),
    advanced: (g, moves) => moves.map((t) => advancedScore(g.tokens, g.seats, g.current, g.dice, t)),
    ai: (g, moves) => moveValues(g.tokens, g.seats, g.current, g.dice, g.sixes, moves),
    search: (g, moves) => searchValues(g.tokens, g.seats, g.current, g.dice, g.sixes, moves),
  };

  const choices = (game) => distinctMoves(game.tokens, game.seats, game.current, game.dice);

  // The bot's choice, with a win chance per move when it is one of the AIs.
  function decide(kind, game) {
    const moves = choices(game);
    const scores = moves.length > 1 || kind === "ai" || kind === "search" ? SCORERS[kind](game, moves) : [0];
    const token = moves[argmax(scores.map((v) => (v === null ? -Infinity : v)))];
    return { token, moves, scores };
  }

  // A whole game without drawing. `kinds` maps seat to bot. Returns the winning seat.
  function simulate(kinds, players) {
    const game = new Game(players);
    while (game.winner === null && game.rolls < 5000) {
      if (!game.roll().length) {
        game.skip();
        continue;
      }
      const moves = choices(game);
      game.play(moves.length === 1 ? moves[0] : decide(kinds[game.current], game).token);
    }
    return game.winner;
  }

  return { BASE, HOME, SEATS, Game, choices, decide, simulate, SCORERS };
}

if (typeof module !== "undefined") module.exports = { createEngine };
