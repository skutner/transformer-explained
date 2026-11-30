// Everything the chapter's widgets and its prose numbers need, computed once from the demo model and the engine.

import { getDemoModel } from '../../model/demo.js';
import { GPT, crossEntropy, Tensor, noGrad } from '../../engine/index.js';
import { DEFAULTS } from '../../worker/trainer.js';
import { generateCorpus } from '../../model/corpus.js';
import { analyse, pushRows, corpusFacts, surprise, toBits, sci, show, RUNNING, EXAMPLES, GRAD_K } from './core.js';

/**
 * Numbers measured outside this page. They are typed here, once, with their source:
 *  - the playground's text, Tiny Shakespeare, has 65 different characters (counted in Node on docs/assets/data/en-shakespeare.txt);
 *  - five 5-minute runs of the tiny GPT on that text at character level ended with a validation loss of 1.74, 1.69,
 *    1.75, 1.78 and 1.82 nats per character (widths 32 to 96, 2 or 3 layers; PLAN.md section 16, entry "M0 speed measurement").
 */
export const CHAR = { vocab: 65, lossLow: 1.69, lossHigh: 1.82 };

/** The position whose push the prose works through: the token after "The ␣cat". */
export const GRAD_POSITION = 1;

const idle = () => new Promise((r) => (window.requestIdleCallback ? window.requestIdleCallback(() => r(), { timeout: 300 }) : setTimeout(r, 30)));
const fx = (v, d = 2) => v.toFixed(d).replace('-', '−');

export async function buildContext() {
  const { model, tokenizer: tok, manifest } = await getDemoModel();
  await idle();
  const running = analyse(model, tok, RUNNING);
  const untrainedModel = new GPT({ ...model.config });
  const untrained = analyse(untrainedModel, tok, RUNNING);
  const valLoss = manifest.meta.valLoss;
  const ctx = { model, tok, manifest, running, valLoss, untrained };
  ctx.ruler = {
    V: model.config.vocabSize, lnV: Math.log(model.config.vocabSize),
    val: valLoss, running: running.mean, untrained: untrained.mean,
    charV: CHAR.vocab, charLnV: Math.log(CHAR.vocab), charLow: CHAR.lossLow, charHigh: CHAR.lossHigh,
  };
  ctx.values = proseValues(ctx);
  return ctx;
}

/** Every number of the prose. The page marks the place with <span data-value="key">; ui/values.js fills it. */
function proseValues(ctx) {
  const { model, tok, running: a, valLoss, untrained } = ctx;
  const V = {};
  const nats = (p) => surprise(p);
  const lnV = Math.log(model.config.vocabSize);
  const sci2 = (x) => sci(x, 1);

  Object.assign(V, {
    'ch09-V': String(model.config.vocabSize),
    'ch09-lnV': fx(lnV, 2),
    'ch09-n-tokens': String(a.n),
    'ch09-n-pred': String(a.N),
    'ch09-ln2': fx(Math.LN2, 3),
    'ch09-text': RUNNING,
  });

  // positions of the running example by name
  const at = (label) => a.rows.find((r) => show(r.token) === label);
  const cat = at('␣cat'), sat = at('␣sat'), mat = at('␣mat');
  Object.assign(V, {
    'ch09-p-cat': fx(cat.p, 3), 'ch09-p-sat': fx(sat.p, 3), 'ch09-p-mat': fx(mat.p, 3),
  });

  // the surprise curve
  Object.assign(V, {
    'ch09-s-1': fx(nats(1) + 0, 0),
    'ch09-s-05': fx(nats(0.5), 2), 'ch09-s-01': fx(nats(0.1), 2), 'ch09-s-001': fx(nats(0.01), 2), 
    'ch09-s-gap': fx(nats(0.01) - nats(0.1), 2),
    'ch09-b-05': fx(toBits(nats(0.5)), 0), 'ch09-b-01': fx(toBits(nats(0.1)), 2), 'ch09-b-001': fx(toBits(nats(0.01)), 2),
    'ch09-nat-bits': fx(1 / Math.LN2, 2),
    'ch09-1mp-001': fx(1 - 0.01, 2), 'ch09-1mp-0001': fx(1 - 0.001, 3),
    'ch09-half-100': sci2(0.5 ** 100), 'ch09-half-1000': sci2(0.5 ** 1000),
    'ch09-half-1000-f32': String(Math.fround(0.5 ** 1000)),
    'ch09-half-1000-sum': fx(1000 * Math.LN2, 0),
  });

  // the whole sequence
  const sumLoss = a.sum;
  Object.assign(V, {
    'ch09-sum': fx(sumLoss, 3), 'ch09-mean': fx(a.mean, 3), 'ch09-mean-4': fx(a.mean, 4), 'ch09-bits': fx(a.bits, 3),
    'ch09-ppl': fx(a.perplexity, 3), 'ch09-ppl-2': fx(a.perplexity, 2),
    'ch09-prod': fx(a.product, 3), 'ch09-exp-neg-sum': fx(Math.exp(-sumLoss), 3),
    'ch09-worst-tok': show(a.rows.reduce((w, r) => (r.loss > w.loss ? r : w)).token),
    'ch09-worst-loss': fx(a.rows.reduce((w, r) => (r.loss > w.loss ? r : w)).loss, 2),
  });
  a.rows.forEach((r, i) => {
    V[`ch09-w${i}-ctx`] = show(r.context[r.context.length - 1]);
    V[`ch09-w${i}-tok`] = show(r.token);
    V[`ch09-w${i}-p`] = fx(r.p, 3);
    V[`ch09-w${i}-loss`] = fx(r.loss, 3);
  });
  // the same example when a line break stands in front (the first token gets predicted too)
  const lb = analyse(model, tok, RUNNING, { lineBreak: true });
  Object.assign(V, { 'ch09-lb-n': String(lb.N), 'ch09-lb-p-first': fx(lb.rows[0].p, 3) });

  // the push of one position, with the engine's backward
  const g = pushRows(a, GRAD_POSITION, tok, GRAD_K);
  const t = GRAD_POSITION;
  const row = a.scores.data.subarray(t * a.V, (t + 1) * a.V);
  const right = g.shown[0];
  const eps = 1e-3;
  const bumped = Float32Array.from(row); bumped[right.id] += eps;
  const lossAt = (r) => noGrad(() => crossEntropy(new Tensor(Float32Array.from(r), [1, a.V]), Int32Array.of(right.id))).item();
  const fd = (lossAt(bumped) - lossAt(row)) / eps;
  Object.assign(V, {
    'ch09-g-ctx': a.pieces.slice(0, t + 1).map(show).join(' '),
    'ch09-g-tok': show(right.token), 'ch09-g-p': fx(right.p, 3), 'ch09-g-push': fx(right.push, 3),
    'ch09-g-push-mean': fx(right.push / a.N, 3),
    'ch09-g-w1-tok': show(g.shown[1].token), 'ch09-g-w1-p': fx(g.shown[1].p, 3), 'ch09-g-w1-push': fx(g.shown[1].push, 3),
    'ch09-g-rest-n': String(g.rest.n), 'ch09-g-rest-p': fx(g.rest.p, 3),
    'ch09-g-sum': sci2(Math.abs(g.total)),
    'ch09-g-eps': String(eps), 'ch09-g-fd': fx(fd, 3),
    'ch09-g-loss': fx(g.loss, 3),
  });

  // facts about the generated text (what follows "The"; how much of the held-out tenth was seen in training)
  const facts = corpusFacts(generateCorpus(ctx.manifest.meta.settings.corpus), tok);
  const scrambled = analyse(model, tok, EXAMPLES.find((e) => e.id === 'scrambled').text);
  Object.assign(V, {
    'ch09-the-n': String(facts.theWords), 'ch09-the-top': facts.topWord, 'ch09-the-share': `${(100 * facts.topShare).toFixed(1)}%`,
    'ch09-val-sentences': facts.valSentences.toLocaleString('en-US'), 'ch09-val-seen': facts.valSeen.toLocaleString('en-US'),
    'ch09-ppl-scrambled': Math.round(scrambled.perplexity).toLocaleString('en-US'),
  });

  // what a good loss looks like
  Object.assign(V, {
    'ch09-val': fx(valLoss, 4), 'ch09-val-ppl': fx(Math.exp(valLoss), 2), 
    'ch09-untrained': fx(untrained.mean, 2),
    'ch09-C': String(CHAR.vocab), 'ch09-lnC': fx(Math.log(CHAR.vocab), 2),
    'ch09-char-lo': fx(CHAR.lossLow, 2), 'ch09-char-hi': fx(CHAR.lossHigh, 2),
    'ch09-char-ppl-lo': fx(Math.exp(CHAR.lossLow), 1), 'ch09-char-ppl-hi': fx(Math.exp(CHAR.lossHigh), 1),
    'ch09-ctxlen': String(model.config.contextLength),
    // Trainer.evalVal averages the loss of valBatches batches of `batch` windows each (see worker/trainer.js)
    'ch09-val-windows': String(DEFAULTS.valBatches * ctx.manifest.meta.settings.model.batch),
  });
  return V;
}
