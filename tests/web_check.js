// Reads positions as JSON lines and prints what the browser engine decides.
const { createEngine } = require("../assets/js/engine.js");
const { LUDO_MODEL } = require("../assets/js/model.js");

const engine = createEngine(LUDO_MODEL);
const lines = require("fs").readFileSync(0, "utf8").trim().split("\n");
console.log(JSON.stringify(lines.map((line) => {
  const { players, tokens, seat, sixes, dice } = JSON.parse(line);
  const game = new engine.Game(players);
  Object.assign(game, { tokens, current: seat, sixes });
  const legal = [...game.roll(dice)];
  const bots = {};
  if (legal.length) {
    for (const kind of ["heuristic", "advanced", "ai", "search"]) {
      const { moves } = engine.decide(kind, game);
      bots[kind] = { moves, scores: engine.SCORERS[kind](game, moves) };
    }
    const move = game.play(engine.choices(game)[0]);
    return { legal, bots, captured: move.captured, end: move.end, tokens: game.tokens, next: game.current };
  }
  game.skip();
  return { legal, next: game.current };
})));
