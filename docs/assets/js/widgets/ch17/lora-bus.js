// Chapter 17: the last fine-tune result, shared by the LoRA widget and the DPO numbers below it.
// Plain module state with listeners (both widgets live on one page).

const state = { result: null, base: null, listeners: new Set() };

export const bus = {
  get result() { return state.result; },
  get base() { return state.base; },
  /** result: the view of a finished fine-tune, or null after a reset; base: the untouched demo model's view. */
  set({ result, base }) {
    if (result !== undefined) state.result = result;
    if (base !== undefined) state.base = base;
    for (const fn of state.listeners) fn(state);
  },
  on(fn) { state.listeners.add(fn); return () => state.listeners.delete(fn); },
};
