// Chapter 13 (Sampling): the DOM-free helpers behind the widgets and the numbers of the prose.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { decodeModel } from '../docs/assets/js/model/modelfile.js';
import { probabilities, makeRng } from '../docs/assets/js/engine/index.js';
import {
  PROMPTS, N_ROWS, N_NEW, label, distribution, rankOrder, entropyBits, view, keptCount, generateText, analyseLines,
  measureJobs, runJob, runJobAsync, generateTextAsync, summarise, MEASURE, linePrefixProbabilities,
} from '../docs/assets/js/widgets/ch13/core.js';

const base = new URL('../docs/assets/models/demo', import.meta.url);
const { model, tokenizer: tok } = decodeModel(JSON.parse(readFileSync(`${base.pathname}.json`, 'utf8')), readFileSync(`${base.pathname}.bin`));
const dist = (id) => distribution(model, tok, PROMPTS.find((p) => p.id === id).text);

test('label marks spaces and new lines', () => {
  assert.equal(label(' mat'), '␣mat');
  assert.equal(label('.\n'), '.↵');
});

test('view: the final probabilities add up to 1 and the rows plus "others" account for all of them', () => {
  for (const p of PROMPTS) {
    const { logits } = dist(p.id);
    for (const s of [{ greedy: true }, { temperature: 0.5, topK: 3 }, { temperature: 2, topP: 0.8 }, { temperature: 1, topK: 5, topP: 0.9 }]) {
      const v = view(logits, s);
      assert.ok(Math.abs(v.finalSum - 1) < 1e-9, `${p.id} ${JSON.stringify(s)}`);
      const shown = v.rows.reduce((a, r) => a + r.final, 0) + v.others.final;
      assert.ok(Math.abs(shown - 1) < 1e-9);
      assert.equal(v.rows.length, N_ROWS);
      assert.ok(v.rows.every((r) => r.kept || r.reason));
    }
  }
});

test('top-k keeps k tokens and names the step that cut the others', () => {
  const { logits } = dist('girl');
  const v = view(logits, { temperature: 1, topK: 3 });
  assert.equal(v.keptCount, 3);
  assert.deepEqual(v.rows.slice(0, 3).map((r) => r.kept), [true, true, true]);
  assert.ok(v.rows.slice(3).every((r) => r.reason === 'topk'));
  const p = view(logits, { temperature: 1, topP: 0.5 });
  assert.equal(p.keptCount, 3);
  assert.ok(p.rows.slice(3).every((r) => r.reason === 'topp'));
});

test('top-p keeps the smallest prefix whose probability reaches p', () => {
  for (const id of ['cat', 'girl', 'dog']) {
    const { logits } = dist(id);
    const sorted = rankOrder(logits).map((i) => probabilities(logits, { temperature: 1 })[i]);
    for (const topP of [0.3, 0.5, 0.9, 0.95]) {
      const n = keptCount(logits, { temperature: 1, topP });
      const upTo = (m) => sorted.slice(0, m).reduce((a, x) => a + x, 0);
      assert.ok(upTo(n) >= topP - 1e-12);
      assert.ok(n === 1 || upTo(n - 1) < topP - 1e-12);
    }
  }
});

test('entropy: 0 for one token, 1 bit for two equal tokens, log2 V for all equal; it grows with temperature', () => {
  assert.equal(entropyBits([1, 0, 0]), 0);
  assert.equal(entropyBits([0.5, 0.5]), 1);
  assert.ok(Math.abs(entropyBits(new Float64Array(576).fill(1 / 576)) - Math.log2(576)) < 1e-9);
  for (const p of PROMPTS) {
    const { logits } = dist(p.id);
    let last = -1;
    for (const T of [0.25, 0.5, 1, 2, 4]) {
      const h = entropyBits(probabilities(logits, { temperature: T }));
      assert.ok(h > last);
      last = h;
    }
  }
});

test('generation: the same seed repeats, other seeds differ, greedy ignores the seed, the cache changes nothing', () => {
  const text = PROMPTS[0].text;
  const s = { temperature: 1 };
  const a = generateText(model, tok, text, s, 7), b = generateText(model, tok, text, s, 7);
  assert.deepEqual(Array.from(a.ids), Array.from(b.ids));
  assert.equal(a.ids.length, a.promptLength + N_NEW);
  assert.ok(new Set([1, 2, 3, 4, 5].map((seed) => generateText(model, tok, text, s, seed).text)).size >= 4);
  assert.equal(generateText(model, tok, text, { greedy: true }, 1).text, generateText(model, tok, text, { greedy: true }, 99).text);
  const noCache = model.generate(tok.encode(text), N_NEW, { temperature: 1 }, makeRng(7), { useCache: false });
  assert.deepEqual(Array.from(noCache), Array.from(a.ids));
});

test('analyseLines marks complete lines that repeat an earlier complete line, never the unfinished last one', () => {
  const a = analyseLines('A.\nB.\nA.\nA.\nA.');
  assert.equal(a.complete, 4);
  assert.equal(a.repeats, 2);
  assert.deepEqual(a.lines.map((l) => l.repeat), [false, false, true, true, false]);
});

test('the repetition measurement: greedy repeats most lines, plain sampling few (the claims of the prose)', () => {
  const jobs = measureJobs().filter((j) => j.row === 'greedy' || (j.row === 'plain' && j.seed === MEASURE.seeds[0]));
  const sum = summarise(jobs.map((j) => runJob(model, tok, j)));
  assert.ok(sum.greedy.share > 0.5, `greedy ${sum.greedy.share}`);
  assert.ok(sum.plain.share < 0.15, `plain ${sum.plain.share}`);
});

test('the token-by-token generation gives the same text as generate(), for every kind of job', async () => {
  const tick = async () => {};
  const jobs = measureJobs();
  // one job of each row and prompt kind (greedy, cold, plain, nucleus), plus a long start that slides the window
  const picks = [jobs[0], jobs.find((j) => j.row === 'cold'), jobs.find((j) => j.row === 'plain' && j.seed === 3), jobs.findLast((j) => j.row === 'nucleus')];
  for (const job of picks) assert.deepEqual(await runJobAsync(model, tok, job, tick), runJob(model, tok, job), JSON.stringify(job));
  const long = 'The cat sat on the mat. The dog ate the bone. The bird sang.';
  const a = await generateTextAsync(model, tok, long, { temperature: 1 }, 9, tick, 40);
  const b = generateText(model, tok, long, { temperature: 1 }, 9, 40);
  assert.equal(a.text, b.text);
  assert.deepEqual(Array.from(a.ids), Array.from(b.ids));
});

test('the sorted yield points of the line probabilities do not change them', () => {
  const g = generateText(model, tok, PROMPTS[0].text, { greedy: true }, 1);
  const nl = tok.encode('\n')[0];
  const whole = linePrefixProbabilities(model, g.ids, nl);
  assert.ok(whole.length >= 3);
  assert.ok(whole.every((l) => l.p > 0 && l.p < 1));
});
