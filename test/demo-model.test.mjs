// The demo model file format, and the claims the pages make about the shipped model.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync, statSync } from 'node:fs';
import { toHalfBits, fromHalfBits, encodeModel, decodeModel } from '../docs/assets/js/model/modelfile.js';
import { nextToken, attentionMaps, embeddingMap, tokens } from '../docs/assets/js/model/inspect.js';
import { generateCorpus } from '../docs/assets/js/model/corpus.js';
import { GPT, ARCH, BPETokenizer, makeRng } from '../docs/assets/js/engine/index.js';

test('float16 encode/decode matches Math.f16round, including edge cases', () => {
  const rng = makeRng(3);
  const values = [0, -0, 1, -1, 1 / 3, 65504, 65520, 1e-8, 5.96e-8, 6.1e-5, 1e5, Infinity, -Infinity, 0.1, -2.5e-7];
  for (let i = 0; i < 5000; i++) values.push((rng.next() - 0.5) * 10 ** (rng.int(12) - 6));
  for (const v of values) {
    const expected = Math.f16round(v);
    assert.equal(fromHalfBits(toHalfBits(v)), expected, `value ${v}`);
  }
  assert.ok(Number.isNaN(fromHalfBits(toHalfBits(NaN))));
});

test('encodeModel/decodeModel round trip gives float16-rounded weights and the same tokenizer', () => {
  const text = generateCorpus({ sentences: 300, seed: 5 });
  const tok = BPETokenizer.train(text, 40, { byteLevel: true });
  const model = new GPT({ ...ARCH.modern, vocabSize: tok.vocabSize, contextLength: 16, dModel: 16, nLayers: 1, nHeads: 2, seed: 4 });
  const { manifest, bin } = encodeModel(model, tok);
  const back = decodeModel(JSON.parse(JSON.stringify(manifest)), bin);
  for (const { name, tensor } of model.parameters()) {
    const other = back.model.parameters().find((p) => p.name === name).tensor;
    for (let i = 0; i < tensor.data.length; i++) assert.equal(other.data[i], Math.f16round(tensor.data[i]));
  }
  assert.deepEqual(Array.from(back.tokenizer.encode('Pisica stă pe covor.')), Array.from(tok.encode('Pisica stă pe covor.')));
});

test('corpus is deterministic and contains the running examples', () => {
  const a = generateCorpus({ sentences: 2000 });
  assert.equal(a, generateCorpus({ sentences: 2000 }));
  assert.ok(a.includes('The cat sat on the mat.\n'));
  assert.ok(a.includes('Pisica stă pe covor.\n'));
});

const base = new URL('../docs/assets/models/demo', import.meta.url);
const shipped = existsSync(new URL(base.href + '.json')) && existsSync(new URL(base.href + '.bin'));

test('shipped demo model: size budget and the claims the pages make', { skip: !shipped && 'demo model not built yet' }, () => {
  const manifest = JSON.parse(readFileSync(new URL(base.href + '.json'), 'utf8'));
  const bin = readFileSync(new URL(base.href + '.bin'));
  const bytes = statSync(new URL(base.href + '.bin')).size + statSync(new URL(base.href + '.json')).size;
  assert.ok(bytes < 400 * 1024, `demo model is ${bytes} bytes (budget 400 KB)`);
  const { model, tokenizer } = decodeModel(manifest, bin);

  // Home page and chapter 9: "mat" gets the highest probability after "The cat sat on the".
  const en = nextToken(model, tokenizer, 'The cat sat on the');
  assert.equal(en.top[0].token, ' mat');
  assert.ok(en.top[0].p > 0.5, `p(mat) = ${en.top[0].p}`);
  // Romanian running example.
  const ro = nextToken(model, tokenizer, 'Pisica stă pe');
  assert.equal(ro.top[0].token, ' covor');
  assert.ok(ro.top[0].p > 0.5, `p(covor) = ${ro.top[0].p}`);
  // Probabilities sum to 1.
  assert.ok(Math.abs(en.probs.reduce((s, p) => s + p, 0) - 1) < 1e-9);

  // Attention maps: one per layer and head, causal, rows sum to 1.
  const { maps, pieces } = attentionMaps(model, tokenizer, 'The cat sat on the mat.');
  assert.equal(maps.length, model.config.nLayers);
  for (const heads of maps) for (const rows of heads) rows.forEach((row, i) => {
    assert.ok(Math.abs(row.reduce((s, v) => s + v, 0) - 1) < 1e-5);
    for (let j = i + 1; j < row.length; j++) assert.equal(row[j], 0);
  });
  assert.equal(pieces.join(''), 'The cat sat on the mat.');

  // The running example's words are whole tokens (the pages count on it).
  assert.deepEqual(tokens(tokenizer, 'The cat sat on the mat.').pieces, ['The', ' cat', ' sat', ' on', ' the', ' mat', '.']);

  // Embedding map is deterministic.
  const ids = tokens(tokenizer, ' cat dog mouse mat rug').ids;
  assert.deepEqual(embeddingMap(model, tokenizer, ids), embeddingMap(model, tokenizer, ids));
});
