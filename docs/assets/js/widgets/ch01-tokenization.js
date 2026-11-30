// Chapter 1: Tokenization. Widgets: the BPE trainer, the tokenizer comparison, the bytes of a character and the
// "text -> tokens -> ids" diagram. The page's numbers (vocabulary size, ratios, ids, merge counts) are computed here
// from the real tokenizers and filled into the prose with fillValues; none is typed in the HTML.

import { fillValues } from '../ui/values.js';
import { getDemoModel } from '../model/demo.js';
import { mountTrainer, learnMerges, DEFAULT_TRAINING_TEXT } from './ch01/trainer.js';
import { mountCompare, mountBytes, EXAMPLE_EN, EXAMPLE_RO } from './ch01/compare.js';
import { mountFlow, FLOW_TEXT } from './ch01/flow.js';
import { buildLexicon, splitWords } from './ch01/lexicon.js';
import { show } from './ch01/pairs.js';

const utf8 = new TextEncoder();
const fixed = (r, d = 2) => r.toFixed(d);
const thousands = (n) => n.toLocaleString('en-US');

/** The numbers and strings of the prose that need no model files. */
function textValues() {
  const merges = learnMerges(DEFAULT_TRAINING_TEXT);
  const first = merges[0], second = merges[1];
  const chars = Array.from(DEFAULT_TRAINING_TEXT).length;
  const values = {
    'ch01-n-chars': Array.from(FLOW_TEXT).length,
    'ch01-n-words': splitWords(FLOW_TEXT).length,
    'ch01-bytes-ascii': utf8.encode('a').length,
    'ch01-bytes-ro': utf8.encode('ă').length,
    'ch01-bytes-euro': utf8.encode('€').length,
    'ch01-bytes-cat': utf8.encode('🐈').length,
    'ch01-train-chars': chars,
    'ch01-train-merges': merges.length,
  };
  if (first) Object.assign(values, {
    'ch01-m1-left': show(first.left), 'ch01-m1-right': show(first.right), 'ch01-m1-token': show(first.token),
    'ch01-m1-count': first.count, 'ch01-m1-id': first.newId,
  });
  if (second) Object.assign(values, {
    'ch01-m2-left': show(second.left), 'ch01-m2-right': show(second.right), 'ch01-m2-token': show(second.token),
    'ch01-m2-count': second.count, 'ch01-m2-id': second.newId,
  });
  return values;
}

/** The numbers and strings that come from the demo tokenizer and the demo model's settings. */
function demoValues(lex, manifest) {
  const bpe = lex.bpe;
  const ids = Array.from(bpe.encode(FLOW_TEXT));
  const chars = Array.from(FLOW_TEXT).length;
  const bytes = utf8.encode(FLOW_TEXT).length;
  const idOf = (s) => Array.from(bpe.encode(s));
  const tokensOf = (s) => bpe.tokenize(s).map(show).join(' / ');
  const ro = EXAMPLE_RO, rare = 'Țara însorită', word = 'unbelievable', year = '2026';
  const dModel = manifest.config.dModel;
  return {
    'ch01-v': bpe.vocabSize,
    'ch01-v-merges': bpe.vocabSize - 256,
    'ch01-id-max': bpe.vocabSize - 1,
    'ch01-n-tokens': ids.length,
    'ch01-ratio': fixed(chars / ids.length),
    'ch01-ratio-bytes': fixed(bytes / ids.length),
    'ch01-ids': ids.join(', '),
    'ch01-tokens': bpe.tokenize(FLOW_TEXT).map(show).join(' / '),
    'ch01-demo-256': show(bpe.vocab[256]),
    'ch01-dmodel': dModel,
    'ch01-ctx': manifest.config.contextLength,
    'ch01-embed-params': thousands(bpe.vocabSize * dModel),
    'ch01-id-a': idOf('ă').join(', '),
    'ch01-id-The': idOf('The').join(', '),
    'ch01-id-sp-the': idOf(' the').join(', '),
    'ch01-bare-the': tokensOf('the'),
    'ch01-bare-the-ids': idOf('the').join(', '),
    'ch01-year-n': idOf(year).length,
    'ch01-word-n': idOf(word).length,
    'ch01-word-chars': Array.from(word).length,
    'ch01-ro-n': idOf(ro).length,
    'ch01-ro-chars': Array.from(ro).length,
    'ch01-rare-n': idOf(rare).length,
    'ch01-rare-chars': Array.from(rare).length,
    'ch01-chars-vocab': lex.vocabSizes.chars,
    'ch01-words-vocab': lex.vocabSizes.words,
    'ch01-words-unk': lex.encodeWords(EXAMPLE_EN.replace('mat', 'mattress')).filter((w) => w.unk).length,
  };
}

function init() {
  const find = (name) => document.querySelector(`.widget[data-widget="${name}"]`);

  // The model files are fetched after the first paint, so the page shows at once.
  let resolveLex, rejectLex;
  const lexicon = new Promise((res, rej) => { resolveLex = res; rejectLex = rej; });
  lexicon.catch(() => {}); // each widget handles a failure; this keeps the browser from also reporting it

  const trainerHost = find('ch01-bpe-trainer');
  const trainer = trainerHost ? mountTrainer(trainerHost) : null;
  const compareHost = find('ch01-compare');
  const compare = compareHost ? mountCompare(compareHost, lexicon) : null;
  const bytesHost = find('ch01-bytes');
  const bytesW = bytesHost ? mountBytes(bytesHost, lexicon) : null;
  const flowHost = find('ch01-flow');
  if (flowHost) mountFlow(flowHost, lexicon);

  const article = document.querySelector('article');
  const later = window.requestIdleCallback ? (fn) => window.requestIdleCallback(fn, { timeout: 500 }) : (fn) => setTimeout(fn, 50);
  later(async () => {
    const base = textValues();
    try {
      const { tokenizer, manifest } = await getDemoModel();
      const lex = buildLexicon({ tokenizer, manifest });
      fillValues(article, { ...base, ...demoValues(lex, manifest) });
      resolveLex(lex);
      window.__ch01 = { lex, trainer, compare, bytes: bytesW };
    } catch (err) {
      fillValues(article, base);
      rejectLex(err);
      console.error('chapter 1: the demo tokenizer could not be loaded', err);
    }
  });

  // Self-check for tools/check-pages.mjs: the trainer must agree with the engine, the tokenizer must round-trip.
  window.__check = {
    async run() {
      const lex = await lexicon;
      const problems = [];
      const tr = trainer;
      for (let k = 0; k < tr.merges.length; k++) {
        const top = tr.stateAt(k).pairs[0];
        const m = tr.merges[k];
        if (!top || top.a !== m.pair[0] || top.b !== m.pair[1] || top.count !== m.count) problems.push(`step ${k}: bars disagree with the engine`);
      }
      for (const s of [EXAMPLE_EN, EXAMPLE_RO, 'Țara însorită 🐈 2026', '']) {
        const ids = lex.bpe.encode(s);
        if (lex.bpe.decode(ids) !== s) problems.push(`round trip failed for ${JSON.stringify(s)}`);
        for (const id of ids) if (!(Number.isInteger(id) && id >= 0 && id < lex.bpe.vocabSize)) problems.push(`id ${id} outside [0, V)`);
      }
      const missing = [...article.querySelectorAll('span[data-value].missing')].map((e) => e.dataset.value);
      if (missing.length) problems.push(`values missing: ${missing.join(', ')}`);
      return { ok: problems.length === 0, details: problems.length ? problems.join('; ') : `${tr.merges.length} trainer steps agree with the engine` };
    },
  };
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
else init();
