// Chapter 8: the parameter-count formulas of the page equal the engine's own count, and the two real models of the prose
// count what the page says.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GPT, ARCH } from '../docs/assets/js/engine/index.js';
import { countParams, engineCount, problem, GPT2_SMALL, LLAMA_7B, headOptions, kvOptions } from '../docs/assets/js/widgets/ch08/params-core.js';

const SIZES = [
  { vocabSize: 6, contextLength: 4, dModel: 4, nLayers: 1, nHeads: 2 },
  { vocabSize: 40, contextLength: 8, dModel: 16, nLayers: 2, nHeads: 4 },
  { vocabSize: 100, contextLength: 12, dModel: 24, nLayers: 3, nHeads: 6, nKVHeads: 3, mlpHidden: 50 },
  { vocabSize: 33, contextLength: 7, dModel: 32, nLayers: 1, nHeads: 8, nKVHeads: 1 },
];

test('the formulas equal the engine for every combination of the design choices', () => {
  let tested = 0;
  for (const size of SIZES) {
    for (const mlp of ['relu', 'gelu', 'swiglu']) for (const positions of ['learned', 'sinusoidal', 'rope', 'none']) {
      for (const [norm, normPlacement] of [['layernorm', 'pre'], ['layernorm', 'post'], ['rmsnorm', 'pre'], ['rmsnorm', 'post']]) {
        for (const [tieEmbeddings, bias] of [[false, false], [true, true], [true, false], [false, true]]) {
          const cfg = { ...size, mlp, positions, norm, normPlacement, tieEmbeddings, bias };
          if (problem(cfg)) continue;
          assert.equal(countParams(cfg).total, engineCount(GPT, cfg), JSON.stringify(cfg));
          tested++;
        }
      }
    }
  }
  assert.ok(tested > 500, `only ${tested} settings`);
});

test('the three presets and every size agree with the engine', () => {
  for (const preset of Object.values(ARCH)) {
    for (const size of SIZES) {
      const cfg = { ...preset, ...size };
      if (problem(cfg)) continue;
      assert.equal(countParams(cfg).total, engineCount(GPT, cfg));
    }
  }
});

test('the parts add up to the total, and sinusoidal and RoPE positions add no numbers', () => {
  const base = { ...SIZES[1], mlp: 'gelu', norm: 'layernorm', normPlacement: 'pre', tieEmbeddings: false, bias: true };
  const r = countParams({ ...base, positions: 'learned' });
  assert.equal(Object.values(r.parts).reduce((a, b) => a + b, 0), r.total);
  assert.equal(countParams({ ...base, positions: 'sinusoidal' }).total, r.total - base.contextLength * base.dModel);
  assert.equal(countParams({ ...base, positions: 'rope' }).total, countParams({ ...base, positions: 'none' }).total);
});

test('GPT-2 small and LLaMA 7B count what the chapter says', () => {
  assert.equal(countParams(GPT2_SMALL).total, 124439808);
  assert.equal(countParams(LLAMA_7B).total, 6738415616);
  assert.equal(countParams(GPT2_SMALL).parts.output, 0); // tied
  assert.equal(countParams(LLAMA_7B).perBlock.attention, 4 * 4096 * 4096);
});

test('the head choices of the counter always build', () => {
  for (const d of [4, 16, 64, 768, 4096]) for (const positions of ['rope', 'learned']) {
    for (const h of headOptions(d, positions)) for (const kv of kvOptions(h)) {
      assert.equal(problem({ vocabSize: 10, contextLength: 4, dModel: d, nLayers: 1, nHeads: h, nKVHeads: kv, mlp: 'gelu', norm: 'rmsnorm', normPlacement: 'pre', positions }), null);
    }
  }
});
