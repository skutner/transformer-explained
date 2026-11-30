#!/usr/bin/env node
// Train the tiny GPT for a fixed wall-clock time and record validation loss over time.
// Used to choose the playground's size presets (PLAN.md section 8, milestone 0):
// the target is validation loss below 2.0 nats per character within 5 minutes.
//
//   node tools/train-curve.mjs --d 64 --layers 2 --heads 4 --ctx 64 --batch 16 --lr 3e-3 --seconds 300
//
// Prints one JSON line per evaluation and a summary line at the end.

import { readFileSync } from 'node:fs';
import { performance } from 'node:perf_hooks';
import { Trainer } from '../docs/assets/js/worker/trainer.js';

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
  if (a.startsWith('--')) acc.push([a.slice(2), all[i + 1]]);
  return acc;
}, []));
const num = (k, d) => (args[k] !== undefined ? Number(args[k]) : d);

const textPath = args.text || new URL('../docs/assets/data/en-shakespeare.txt', import.meta.url);
const text = readFileSync(textPath, 'utf8');
const seconds = num('seconds', 300);
const evalEvery = num('eval-every', 15);
const target = num('target', 2.0);

const opts = {
  text,
  arch: args.arch || 'modern',
  dModel: num('d', 64), nLayers: num('layers', 2), nHeads: num('heads', 4),
  contextLength: num('ctx', 64), batch: num('batch', 16),
  lr: num('lr', 3e-3), minLr: num('min-lr', 3e-4), warmupSteps: num('warmup', 50),
  totalSteps: num('total', 3000), weightDecay: num('wd', 0.1), seed: num('seed', 1),
};
if (args.kv !== undefined) opts.nKVHeads = Number(args.kv);

const trainer = new Trainer(opts);
const label = `${opts.arch} d${opts.dModel} L${opts.nLayers} H${opts.nHeads} T${opts.contextLength} B${opts.batch} lr${opts.lr}`;
const t0 = performance.now();
let nextEval = 0;
let reached = null;
let last = null;
const evalNow = () => {
  const t = (performance.now() - t0) / 1000;
  const val = trainer.evalVal();
  last = { label, t: +t.toFixed(1), step: trainer.stepCount, val: +val.toFixed(4) };
  if (reached === null && val < target) reached = last;
  console.log(JSON.stringify(last));
};
evalNow();
while ((performance.now() - t0) / 1000 < seconds) {
  trainer.step();
  if ((performance.now() - t0) / 1000 >= nextEval + evalEvery) { nextEval += evalEvery; evalNow(); }
}
evalNow();
const elapsed = (performance.now() - t0) / 1000;
console.log(JSON.stringify({
  summary: label, params: trainer.model.paramCount(), steps: trainer.stepCount,
  stepsPerSec: +(trainer.stepCount / elapsed).toFixed(2), finalVal: last.val,
  reachedTargetAt: reached && { t: reached.t, step: reached.step }, target,
  sample: trainer.sample('ROMEO:', 160),
}));
