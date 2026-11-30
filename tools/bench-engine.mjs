#!/usr/bin/env node
// Training speed of the engine in Node.
//
//   node tools/bench-engine.mjs [--seconds 10] [--quick]
//
// For every configuration a fresh model trains with AdamW for a fixed
// wall-clock time on generated English-like text (character-level tokens), and
// one table row is printed. --quick runs 2 seconds per configuration.

import { performance } from 'node:perf_hooks';
import {
  GPT, ARCH, AdamW, CharTokenizer, makeRng, makeBatches, clipGradNorm,
} from '../docs/assets/js/engine/index.js';

const args = process.argv.slice(2);
const argValue = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 ? Number(args[i + 1]) : fallback;
};
const SECONDS = args.includes('--quick') ? 2 : argValue('--seconds', 10);

// --- A small grammar that makes English-like sentences ----------------------
function makeText(sentences, seed) {
  const rng = makeRng(seed);
  const pick = (list) => list[rng.int(list.length)];
  const determiners = ['the', 'a', 'every', 'this', 'that'];
  const adjectives = ['small', 'old', 'quiet', 'bright', 'green', 'happy', 'tired', 'clever'];
  const nouns = ['cat', 'dog', 'bird', 'child', 'farmer', 'river', 'house', 'garden', 'teacher', 'mat'];
  const verbs = ['sees', 'follows', 'likes', 'finds', 'watches', 'helps', 'carries'];
  const places = ['in the garden', 'near the river', 'on the mat', 'under the old tree', 'at home'];
  const phrase = () => `${pick(determiners)} ${rng.next() < 0.5 ? `${pick(adjectives)} ` : ''}${pick(nouns)}`;
  const out = [];
  for (let i = 0; i < sentences; i++) {
    let s = `${phrase()} ${pick(verbs)} ${phrase()}`;
    if (rng.next() < 0.5) s += ` ${pick(places)}`;
    out.push(`${s[0].toUpperCase()}${s.slice(1)}.`);
  }
  return out.join(' ');
}

const text = makeText(1500, 1);
const tokenizer = CharTokenizer.fromText(text);
const ids = tokenizer.encode(text);

const T = 64, B = 16;
const configs = [
  { preset: 'modern', dModel: 32, nLayers: 2, nHeads: 4 },
  { preset: 'modern', dModel: 48, nLayers: 2, nHeads: 4 },
  { preset: 'modern', dModel: 64, nLayers: 2, nHeads: 4 },
  { preset: 'modern', dModel: 96, nLayers: 2, nHeads: 4 },
  { preset: 'modern', dModel: 64, nLayers: 3, nHeads: 4 },
  { preset: 'modern', dModel: 64, nLayers: 4, nHeads: 4 },
  { preset: 'gpt2', dModel: 64, nLayers: 2, nHeads: 4 },
  { preset: 'original2017', dModel: 64, nLayers: 2, nHeads: 4 },
];

function bench({ preset, dModel, nLayers, nHeads }) {
  const model = new GPT({
    ...ARCH[preset], vocabSize: tokenizer.vocabSize, contextLength: T, dModel, nLayers, nHeads, seed: 1,
  });
  const opt = new AdamW({ lr: 0.003, weightDecay: 0.01 });
  const rng = makeRng(2);
  const losses = [];
  const start = performance.now();
  while (performance.now() - start < SECONDS * 1000) {
    const { x, y } = makeBatches(ids, B, T, rng);
    model.zeroGrad();
    const loss = model.loss(x, y, B, T);
    loss.backward();
    clipGradNorm(model.parameters(), 1);
    opt.step(model.parameters());
    losses.push(loss.item());
  }
  const elapsed = (performance.now() - start) / 1000;
  const tail = losses.slice(-5);
  return {
    preset, dModel, nLayers, nHeads, contextLength: T, batch: B,
    params: model.paramCount(),
    steps: losses.length,
    stepsPerSecond: losses.length / elapsed,
    msPerStep: (elapsed * 1000) / losses.length,
    lossStart: losses[0],
    lossEnd: tail.reduce((a, b) => a + b, 0) / tail.length,
  };
}

const columns = [
  ['preset', 12, (r) => r.preset],
  ['dModel', 6, (r) => r.dModel],
  ['layers', 6, (r) => r.nLayers],
  ['heads', 5, (r) => r.nHeads],
  ['context', 7, (r) => r.contextLength],
  ['batch', 5, (r) => r.batch],
  ['params', 8, (r) => r.params],
  ['steps/s', 8, (r) => r.stepsPerSecond.toFixed(2)],
  ['ms/step', 8, (r) => r.msPerStep.toFixed(1)],
  ['steps', 6, (r) => r.steps],
  ['loss start', 10, (r) => r.lossStart.toFixed(3)],
  ['loss end', 8, (r) => r.lossEnd.toFixed(3)],
];
const line = (cells) => cells.map((c, i) => String(c).padStart(columns[i][1])).join(' | ');

console.log(`engine benchmark: Node ${process.version}, ${SECONDS} s per configuration, ${ids.length} characters of text, vocab ${tokenizer.vocabSize}`);
console.log(line(columns.map((c) => c[0])));
console.log(columns.map((c) => '-'.repeat(c[1])).join('-+-'));
for (const config of configs) {
  const result = bench(config);
  console.log(line(columns.map((c) => c[2](result))));
}
