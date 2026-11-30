#!/usr/bin/env node
// Trains the small demo model that ships with the site (docs/assets/models/demo.*)
// on the generated English + Romanian sentences (docs/assets/js/model/corpus.js),
// with the site's own byte-level BPE. Fixed seeds, so a re-run gives the same model.
//
//   node tools/train-demo-model.mjs [--steps 4000] [--merges 320] [--out docs/assets/models/demo]
//
// The pages use this model for next-token probabilities, attention maps,
// embeddings, sampling, quantization and the LoRA demo.

import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import { BPETokenizer, noGrad } from '../docs/assets/js/engine/index.js';
import { generateCorpus } from '../docs/assets/js/model/corpus.js';
import { encodeModel } from '../docs/assets/js/model/modelfile.js';
import { Trainer } from '../docs/assets/js/worker/trainer.js';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const arg = (k, d) => { const i = argv.indexOf('--' + k); return i >= 0 ? argv[i + 1] : d; };

export const DEMO = {
  corpus: { sentences: 20000, seed: 2026 },
  merges: Number(arg('merges', 320)),
  model: { arch: 'modern', dModel: 64, nLayers: 2, nHeads: 4, contextLength: 32, batch: 16 },
  train: { steps: Number(arg('steps', 4000)), lr: 3e-3, minLr: 3e-4, warmupSteps: 100, seed: 1 },
};

const out = resolve(root, arg('out', 'docs/assets/models/demo'));
const t0 = performance.now();
const text = generateCorpus(DEMO.corpus);
const tokenizer = BPETokenizer.train(text, DEMO.merges, { byteLevel: true });
console.log(`corpus ${text.length} chars, ${text.split('\n').length - 1} sentences; BPE vocab ${tokenizer.vocabSize} (${((performance.now() - t0) / 1000).toFixed(1)} s)`);

const trainer = new Trainer({
  text, tokenizer, ...DEMO.model,
  lr: DEMO.train.lr, minLr: DEMO.train.minLr, warmupSteps: DEMO.train.warmupSteps,
  totalSteps: DEMO.train.steps, seed: DEMO.train.seed, weightDecay: 0.1,
});
console.log(`tokens: train ${trainer.train.length}, val ${trainer.val.length}; params ${trainer.model.paramCount()}`);
for (let s = 1; s <= DEMO.train.steps; s++) {
  const r = trainer.step();
  if (s % 500 === 0 || s === DEMO.train.steps) {
    console.log(`step ${s}  loss ${r.loss.toFixed(3)}  val ${trainer.evalVal().toFixed(3)}  (${((performance.now() - t0) / 1000).toFixed(0)} s)`);
  }
}

/** Top next tokens after a prompt. */
export function topNext(model, tok, prompt, k = 5) {
  const ids = tok.encode(prompt);
  return noGrad(() => {
    const logits = model.forward(ids, 1, ids.length);
    const V = tok.vocabSize;
    const last = logits.data.subarray((ids.length - 1) * V, ids.length * V);
    let max = -Infinity;
    for (const v of last) if (v > max) max = v;
    const e = Array.from(last, (v) => Math.exp(v - max));
    const sum = e.reduce((s, v) => s + v, 0);
    const p = e.map((v) => v / sum);
    return p.map((pr, id) => ({ id, token: tok.decode(Int32Array.of(id)), p: pr }))
      .sort((a, b) => b.p - a.p).slice(0, k);
  });
}

for (const prompt of ['The cat sat on the', 'Pisica stă pe', 'The dog ate the', 'The mouse ate the']) {
  const top = topNext(trainer.model, tokenizer, prompt);
  console.log(`${JSON.stringify(prompt)} → ` + top.map((t) => `${JSON.stringify(t.token)} ${(t.p * 100).toFixed(1)}%`).join(', '));
}
console.log('sample:', JSON.stringify(trainer.sample('The', 120, { temperature: 0.7 })));

const { manifest, bin } = encodeModel(trainer.model, tokenizer, {
  name: 'demo', trainedOn: 'generated English and Romanian sentences (docs/assets/js/model/corpus.js)',
  settings: DEMO, steps: trainer.stepCount, valLoss: +trainer.evalVal().toFixed(4),
});
mkdirSync(dirname(out), { recursive: true });
writeFileSync(`${out}.json`, JSON.stringify(manifest));
writeFileSync(`${out}.bin`, bin);
console.log(`wrote ${out}.json (${JSON.stringify(manifest).length} bytes) and ${out}.bin (${bin.length} bytes)`);
