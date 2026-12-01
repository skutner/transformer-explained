// A grid of "round" learning rates (1, 1.5, 2, 3, 4, 5 and 7 times a power of ten) for sliders. A slider over the index
// of the grid shows and returns exactly the round values the page talks about (0.005, 0.04, 0.15, ...), where a slider
// over log10(lr) would land between them.

export function makeGrid(kLow, kHigh) {
  const grid = [];
  for (let k = kLow; k <= kHigh; k++) for (const m of [1, 1.5, 2, 3, 4, 5, 7]) grid.push(Number((m * 10 ** k).toPrecision(2)));
  return grid;
}

/** Index of the grid value closest to x on a log scale. */
export const nearestIndex = (grid, x) => grid.reduce((best, v, i) => (Math.abs(Math.log(v / x)) < Math.abs(Math.log(grid[best] / x)) ? i : best), 0);
