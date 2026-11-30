// The demo model that ships with the site (docs/assets/models/demo.json + .bin):
// a small modern-style transformer trained by tools/train-demo-model.mjs on the
// generated English and Romanian sentences of corpus.js.
//
//   const { model, tokenizer, manifest } = await getDemoModel();
//
// Loaded once per page and shared by all widgets.

import { loadModel } from './modelfile.js';

let pending = null;

export function getDemoModel() {
  if (!pending) {
    pending = loadModel(new URL('../../models/demo', import.meta.url).href).catch((err) => {
      pending = null; // allow a retry after a network error
      throw err;
    });
  }
  return pending;
}
