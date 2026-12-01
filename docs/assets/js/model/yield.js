// Cooperative yielding for long computations on the page's main thread (DOM-free; Node runs it too).
// A loop that would block taps and scrolling calls `await tick()` often, and the browser handles input in between.
// `tick` only really yields when the budget (default 8 ms of work since the last yield) is used up, so calling it
// once per token or once per few windows costs almost nothing.

/** A promise that settles after the browser has had a chance to run other tasks (a timer tick). */
export function yieldToBrowser() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/** Returns an async function `tick()` that yields when more than `budgetMs` of work has passed since the last yield. */
export function makeTicker(budgetMs = 8) {
  let last = performance.now();
  return async function tick() {
    if (performance.now() - last < budgetMs) return;
    await yieldToBrowser();
    last = performance.now();
  };
}
