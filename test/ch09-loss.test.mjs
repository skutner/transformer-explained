// Chapter 9 (Loss): the numbers the page states that come from outside the page, and the page's own arithmetic.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { decodeModel } from '../docs/assets/js/model/modelfile.js';
import { generateCorpus } from '../docs/assets/js/model/corpus.js';
import { Trainer } from '../docs/assets/js/worker/trainer.js';
import { CHAR } from '../docs/assets/js/widgets/ch09/context.js';
import { analyse, pushAt, pushByFormula, rowScores, corpusFacts, RUNNING } from '../docs/assets/js/widgets/ch09/core.js';

const base = new URL('../docs/assets/models/demo', import.meta.url);
const manifest = JSON.parse(readFileSync(`${base.pathname}.json`, 'utf8'));
const { model, tokenizer } = decodeModel(manifest, new Uint8Array(readFileSync(`${base.pathname}.bin`)));
const corpus = generateCorpus(manifest.meta.settings.corpus);

test('Tiny Shakespeare has the 65 different characters the page states', () => {
  const text = readFileSync(new URL('../docs/assets/data/en-shakespeare.txt', import.meta.url), 'utf8');
  assert.equal(new Set(text).size, CHAR.vocab);
  assert.ok(CHAR.lossLow < CHAR.lossHigh && CHAR.lossHigh < Math.log(CHAR.vocab));
});

test('the validation loss stored in the demo model is what the shipped weights give on the trainer’s split', () => {
  const s = manifest.meta.settings;
  const trainer = new Trainer({ text: corpus, tokenizer, ...s.model, seed: s.train.seed, model, totalSteps: 1 });
  assert.ok(Math.abs(trainer.evalVal() - manifest.meta.valLoss) < 1e-3, `${trainer.evalVal()} against ${manifest.meta.valLoss}`);
});

test('facts about the generated text quoted on the page', () => {
  const f = corpusFacts(corpus, tokenizer);
  assert.equal(f.theWords, 13);
  assert.equal(f.topWord, 'cat');
  assert.ok(f.topShare > 0.2 && f.topShare < 0.25, String(f.topShare));
  assert.ok(f.valSentences >= 1900 && f.valSentences <= 2100, String(f.valSentences));
  assert.ok(f.valSeen >= 0.99 * f.valSentences, `${f.valSeen} of ${f.valSentences}`);
});

test('the sequence loss is the mean of −ln p, the product of p is exp(−sum), and the gradient is p − y', () => {
  const a = analyse(model, tokenizer, RUNNING);
  assert.equal(a.rows.length, a.n - 1);
  const mean = a.rows.reduce((s, r) => s - Math.log(r.p), 0) / a.N;
  assert.ok(Math.abs(a.mean - mean) < 1e-5);
  assert.ok(Math.abs(a.product - Math.exp(-a.sum)) < 1e-6);
  for (let t = 0; t < a.N; t++) {
    const { grad } = pushAt(rowScores(a, t), a.targets[t]);
    const f = pushByFormula(rowScores(a, t), a.targets[t]);
    let sum = 0;
    for (let j = 0; j < grad.length; j++) { assert.ok(Math.abs(grad[j] - f[j]) < 1e-6); sum += grad[j]; }
    assert.ok(Math.abs(sum) < 1e-5);
  }
});
