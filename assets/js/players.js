// Who can sit in a seat, and what the page says about them.

const LUDO_PLAYERS = {
  human: { name: "You" },
  search: {
    name: "Search AI", color: "#1A98C3", level: "Strongest",
    how: "Uses the trained network, then imagines the next two dice rolls and the best reply to each.",
    good: "Sees danger and chances before they arrive.",
  },
  ai: {
    name: "AI", color: "#D3A40E", level: "Very strong",
    how: "Uses the trained network alone. Everything it knows came from playing itself.",
    good: "Balances attack and safety, and answers instantly.",
  },
  advanced: {
    name: "Advanced heuristic", short: "Advanced", color: "#F08B4A", level: "Strong",
    how: "Hand-written. Counts the squares a move gains and the squares it may lose.",
    good: "Careful with risk. The best bot written by hand.",
  },
  heuristic: {
    name: "Heuristic", color: "#B088F0", level: "Medium",
    how: "Hand-written. Captures, reaches home, stays safe and runs from danger.",
    good: "Plays like a sensible casual player.",
  },
  random: {
    name: "Random", color: "#8B8B8F", level: "Easy",
    how: "Picks any legal move.",
    good: "Shows what luck alone can do.",
  },
};
const LUDO_BOTS = Object.keys(LUDO_PLAYERS).filter((kind) => kind !== "human");
