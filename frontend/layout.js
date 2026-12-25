// Where everything sits, in board cells. The same geometry as ludo_env/render/layout.py.

export const HOME = 57;
export const COLORS = ["#E54D52", "#3EB07A", "#DEAC14", "#1A98C3"];
export const NAMES = ["Red", "Green", "Yellow", "Blue"];
export const SEATS = { 2: [0, 2], 3: [0, 1, 2], 4: [0, 1, 2, 3] };
export const YARD = [[0, 0], [9, 0], [9, 9], [0, 9]];
export const START = [0, 13, 26, 39];
export const SAFE = new Set(START.flatMap((s) => [s, s + 8]));

const range = (a, b) => Array.from({ length: Math.abs(b - a) }, (_, i) => a + (b > a ? i : -i));

export const TRACK = [
  ...range(1, 6).map((c) => [c, 6]), ...range(5, -1).map((r) => [6, r]), [7, 0],
  ...range(0, 6).map((r) => [8, r]), ...range(9, 15).map((c) => [c, 6]), [14, 7],
  ...range(14, 8).map((c) => [c, 8]), ...range(9, 15).map((r) => [8, r]), [7, 14],
  ...range(14, 8).map((r) => [6, r]), ...range(5, -1).map((c) => [c, 8]), [0, 7], [0, 6],
];
export const HOME_COLUMN = [
  range(1, 6).map((c) => [c, 7]), range(1, 6).map((r) => [7, r]),
  range(13, 8).map((c) => [c, 7]), range(13, 8).map((r) => [7, r]),
];
const OUTWARD = [[-1, 0], [0, -1], [1, 0], [0, 1]];
const HOME_SPOTS = [[0, 0.34], [-0.7, 0.34], [0.7, 0.34], [0, 0.92]];

export const yardCenter = (seat) => [YARD[seat][0] + 3, YARD[seat][1] + 3];

export function nest(seat, token) {
  const [x, y] = yardCenter(seat);
  return [x + (token % 2 ? 1.3 : -1.3), y + (token > 1 ? 1.3 : -1.3)];
}

function cellOf(seat, progress) {
  return progress <= 51 ? TRACK[(START[seat] + progress - 1) % 52] : HOME_COLUMN[seat][progress - 52];
}

// Split one cell between n tokens: smaller, side by side, never overlapping.
export function shareCell(n) {
  if (n === 1) return [[0, 0, 0.36]];
  const cols = Math.ceil(Math.sqrt(n));
  const rows = Math.ceil(n / cols);
  const pitch = 0.92 / cols;
  return Array.from({ length: n }, (_, i) => {
    const row = Math.floor(i / cols);
    const inRow = Math.min(cols, n - row * cols);
    return [((i % cols) - (inRow - 1) / 2) * pitch, (row - (rows - 1) / 2) * pitch, pitch * 0.46];
  });
}

// Resting place [x, y, radius] of every token, by "seat-token".
export function arrange(tokens, seats) {
  const spots = {};
  const cells = {};
  for (const seat of seats) {
    let home = 0;
    tokens[seat].forEach((progress, token) => {
      const key = `${seat}-${token}`;
      if (progress === 0) {
        spots[key] = [...nest(seat, token), 0.36];
      } else if (progress === HOME) {
        const [along, depth] = HOME_SPOTS[home++];
        const [ox, oy] = OUTWARD[seat];
        spots[key] = [7.5 + ox * (1.5 - depth) - oy * along, 7.5 + oy * (1.5 - depth) + ox * along, 0.26];
      } else {
        (cells[cellOf(seat, progress)] ??= []).push(key);
      }
    });
  }
  for (const [cell, keys] of Object.entries(cells)) {
    const [col, row] = cell.split(",").map(Number);
    shareCell(keys.length).forEach(([dx, dy, r], i) => {
      spots[keys[i]] = [col + 0.5 + dx, row + 0.5 + dy, r];
    });
  }
  return spots;
}
