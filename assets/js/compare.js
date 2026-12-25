// Bots against bots: many games without a board, spread over the computer's cores.

(() => {
  const $ = (id) => document.getElementById(id);
  const SEATS = { 2: [0, 2], 3: [0, 1, 2], 4: [0, 1, 2, 3] };
  const line = ["search", "ai", "advanced", "heuristic"];
  let run = null;

  // Runs inside a worker. The players change seats from game to game.
  function serve(createEngine) {
    let engine;
    onmessage = ({ data }) => {
      if (data.model) engine = createEngine(data.model);
      const kinds = {};
      data.seats.forEach((seat, i) => { kinds[seat] = data.players[(i + data.shift) % data.players.length]; });
      const winner = engine.simulate(kinds, data.seats.length);
      postMessage(winner === null ? null : kinds[winner]);
    };
  }
  const source = URL.createObjectURL(new Blob(
    [`(${serve})(${createEngine})`], { type: "text/javascript" }));

  function buildLine() {
    $("line").replaceChildren(...line.map((kind, i) => {
      const label = document.createElement("label");
      label.textContent = `Player ${i + 1}`;
      const select = document.createElement("select");
      for (const bot of LUDO_BOTS) select.add(new Option(LUDO_PLAYERS[bot].short ?? LUDO_PLAYERS[bot].name, bot, false, bot === kind));
      select.addEventListener("change", () => { line[i] = select.value; });
      label.append(select);
      return label;
    }));
  }

  function showLine() {
    [...$("line").children].forEach((label, i) => { label.hidden = i >= Number($("table").value); });
  }

  function show() {
    const { wins, done, goal, players } = run;
    const kinds = [...new Set(players)];
    $("progress").textContent = `${done.toLocaleString("en")} of ${goal.toLocaleString("en")} games`
      + (run.workers.length ? "" : done < goal ? ", stopped" : ", finished");
    $("results").replaceChildren(...kinds.map((kind) => {
      const { name, color } = LUDO_PLAYERS[kind];
      const copies = players.filter((p) => p === kind).length;
      const rate = done ? wins[kind] / done : 0;
      const luck = done ? 1.96 * Math.sqrt((rate * (1 - rate)) / done) : 0;
      const row = document.createElement("div");
      row.className = "result";
      row.style.setProperty("--color", color);
      const label = document.createElement("b");
      label.textContent = copies > 1 ? `${name} x${copies}` : name;
      const track = document.createElement("div");
      track.className = "track";
      const fill = document.createElement("i");
      fill.style.width = `${rate * 100}%`;
      const mark = document.createElement("u");
      mark.style.left = `${(copies / players.length) * 100}%`;
      track.append(fill, mark);
      const value = document.createElement("span");
      value.textContent = `${(rate * 100).toFixed(1)}% ± ${(luck * 100).toFixed(1)}`;
      row.append(label, track, value);
      return row;
    }));
  }

  function stop() {
    run.workers.forEach((worker) => worker.terminate());
    run.workers = [];
    $("compare-start").textContent = "Run";
    show();
  }

  function start() {
    const players = line.slice(0, Number($("table").value));
    const goal = Number($("games").value);
    const mine = run = {
      players, goal, done: 0, sent: 0, workers: [],
      wins: Object.fromEntries(players.map((kind) => [kind, 0])),
    };
    const next = (worker, first) => {
      if (mine.sent >= goal) return;
      worker.postMessage({
        ...(first && { model: LUDO_MODEL }), players, seats: SEATS[players.length], shift: mine.sent++,
      });
    };
    const cores = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2) - 1));
    for (let i = 0; i < Math.min(cores, goal); i++) {
      const worker = new Worker(source);
      worker.onmessage = ({ data }) => {
        mine.done++;
        if (data) mine.wins[data]++;
        next(worker);
        if (mine.done === goal) stop();
        else show();
      };
      worker.onerror = () => {
        stop();
        $("progress").textContent = "This browser could not run the games in the background.";
      };
      mine.workers.push(worker);
      next(worker, true);
    }
    $("compare-start").textContent = "Stop";
    $("results-box").hidden = false;
    show();
  }

  $("compare-start").addEventListener("click", () => (run?.workers.length ? stop() : start()));
  $("table").addEventListener("change", showLine);
  buildLine();
  showLine();
})();
