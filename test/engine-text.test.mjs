// Tokenizers, sampling, data batching.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as E from '../docs/assets/js/engine/index.js';

E.setArrayType(Float64Array);

const ENGLISH = 'The cat sat on the mat. The dog, however, did not sit; it ran around the park twice!';
const ROMANIAN = 'Pisica stă pe covor. Într-o zi, țânțarul și-a făcut un cuib în șura din sat. ÎNTÂI, ȘI ȚARA Ăsta.';

test('CharTokenizer: round trip on English and Romanian, sorted vocabulary', () => {
  for (const text of [ENGLISH, ROMANIAN, `${ENGLISH}\n${ROMANIAN}`]) {
    const tok = E.CharTokenizer.fromText(text);
    const ids = tok.encode(text);
    assert.ok(ids instanceof Int32Array);
    assert.equal(ids.length, Array.from(text).length);
    assert.equal(tok.decode(ids), text);
  }
  const tok = E.CharTokenizer.fromText('banana');
  assert.deepEqual(tok.vocab, ['a', 'b', 'n']);
  assert.equal(tok.vocabSize, 3);
  assert.deepEqual(Array.from(tok.encode('banana')), [1, 0, 2, 0, 2, 0]);
  assert.equal(tok.decode(tok.encode('abxn')), 'abn'); // unknown characters are skipped
  for (const ch of 'ăâîșț') assert.ok(E.CharTokenizer.fromText(ROMANIAN).vocab.includes(ch));
  const again = E.CharTokenizer.fromJSON(JSON.stringify(tok.toJSON()));
  assert.deepEqual(Array.from(again.encode('nab')), Array.from(tok.encode('nab')));
});

test('BPE: the first merges on a fixed text are the ones worked out by hand', () => {
  // Text "low low low lower lowest". The text is cut into pieces that keep the
  // space in front of a word: "low", " low", " low", " lower", " lowest".
  // Pair counts (a pair is counted once per place it occurs):
  //   l,o = 5   o,w = 5   ' ',l = 4   w,e = 2   e,r = 1   e,s = 1   s,t = 1
  // The best count is 5, tied between (l,o) and (o,w): the smaller byte pair
  // (l = 108 against o = 111) wins, so merge 1 is l+o -> id 256 with count 5.
  // Then (lo,w) = 5 -> id 257 "low". Then (' ', low) = 4 -> id 258 " low".
  // Then (" low", e) = 2 -> id 259 " lowe". Then everything left occurs once;
  // the smallest byte pair is (s = 115, t = 116) -> id 260 "st".
  const merges = [];
  const tok = E.BPETokenizer.train('low low low lower lowest', 5, { byteLevel: true, onMerge: (m) => merges.push(m) });
  assert.deepEqual(tok.merges.map((m) => ({ pair: m.pair, newId: m.newId, count: m.count })), [
    { pair: [108, 111], newId: 256, count: 5 },
    { pair: [256, 119], newId: 257, count: 5 },
    { pair: [32, 257], newId: 258, count: 4 },
    { pair: [258, 101], newId: 259, count: 2 },
    { pair: [115, 116], newId: 260, count: 1 },
  ]);
  assert.deepEqual(merges.map((m) => m.token), ['lo', 'low', ' low', ' lowe', 'st']);
  assert.deepEqual(merges.map((m) => [m.left, m.right]), [['l', 'o'], ['lo', 'w'], [' ', 'low'], [' low', 'e'], ['s', 't']]);
  assert.equal(tok.vocabSize, 261);
  assert.deepEqual(tok.tokenize('low lowest'), ['low', ' lowe', 'st']);
  assert.deepEqual(Array.from(tok.encode(' lowest')), [259, 260]);
  assert.equal(tok.decode(tok.encode('low lowest lower')), 'low lowest lower');
});

test('BPE character-level (byteLevel: false): the same hand-worked merges, ids start after the characters', () => {
  const tok = E.BPETokenizer.train('low low low lower lowest', 3, { byteLevel: false });
  // Characters sorted by code point: ' ' e l o r s t w -> ids 0..7
  assert.deepEqual(tok.vocab.slice(0, 8), [' ', 'e', 'l', 'o', 'r', 's', 't', 'w']);
  assert.deepEqual(tok.merges.map((m) => m.pair), [[2, 3], [8, 7], [0, 9]]); // l+o, lo+w, ' '+low
  assert.deepEqual(tok.vocab.slice(8), ['lo', 'low', ' low']);
  assert.equal(tok.decode(tok.encode('low lower')), 'low lower');
});

test('BPE round trip on English and Romanian (byte-level and character-level), also for unseen text', () => {
  const corpus = `${ENGLISH}\n${ROMANIAN}\n${ENGLISH} ${ROMANIAN}`;
  for (const byteLevel of [true, false]) {
    const tok = E.BPETokenizer.train(corpus, 60, { byteLevel });
    for (const text of [ENGLISH, ROMANIAN, 'Țara și șoseaua; într-o zi în Ștefan, Ăsta Â î.', '  two  spaces\ttab\nline  ']) {
      const ids = tok.encode(text);
      if (byteLevel || Array.from(text).every((ch) => tok.chars.includes(ch))) {
        assert.equal(tok.decode(ids), text, `byteLevel=${byteLevel}`);
      }
    }
    assert.ok(tok.encode(corpus).length < Array.from(corpus).length, 'merges shorten the text');
    const copy = E.BPETokenizer.fromJSON(JSON.stringify(tok.toJSON()));
    assert.deepEqual(Array.from(copy.encode(ROMANIAN)), Array.from(tok.encode(ROMANIAN)));
  }
  // Byte-level BPE can encode anything, even characters it never saw.
  const tok = E.BPETokenizer.train(ENGLISH, 20);
  const odd = 'naïve 日本語 ✓ 😀';
  assert.equal(tok.decode(tok.encode(odd)), odd);
  // A diacritic is two bytes; merges can join them into one token.
  const ro = E.BPETokenizer.train('ă ă ă ă ă', 5);
  assert.ok(ro.vocab.includes('ă'));
});

test('BPE stops when no pair is left', () => {
  const tok = E.BPETokenizer.train('ab', 50);
  assert.equal(tok.merges.length, 1);
  assert.equal(tok.decode(tok.encode('ab')), 'ab');
});

const handMade = [0.5, 0.3, 0.15, 0.05];
const logitsOf = (probs) => Float64Array.from(probs, Math.log);

test('sampling: greedy, topK=1 equals greedy, ties go to the lowest index', () => {
  assert.equal(E.greedy(Float32Array.of(1, 3, 2)), 1);
  assert.equal(E.greedy(Float32Array.of(2, 2, 1)), 0);
  const rng = E.makeRng(4);
  const data = E.makeRng(9);
  for (let trial = 0; trial < 200; trial++) {
    const logits = Float32Array.from({ length: 12 }, () => data.normal() * 2);
    assert.equal(E.sample(logits, { topK: 1, temperature: 1.3 }, rng), E.greedy(logits));
  }
  assert.equal(E.sample(Float32Array.of(1, 1, 1), { topK: 1 }, rng), 0);
});

test('sampling: topP keeps the smallest set reaching P, then renormalises', () => {
  const logits = logitsOf(handMade);
  const near = (arr, expected) => expected.forEach((v, i) => assert.ok(Math.abs(arr[i] - v) < 1e-12, `${i}: ${arr[i]} vs ${v}`));
  near(E.probabilities(logits, {}), handMade);
  near(E.probabilities(logits, { topP: 0.8 }), [0.625, 0.375, 0, 0]); // 0.5 + 0.3 = 0.8
  near(E.probabilities(logits, { topP: 0.81 }), [0.5 / 0.95, 0.3 / 0.95, 0.15 / 0.95, 0]);
  near(E.probabilities(logits, { topP: 0.5 }), [1, 0, 0, 0]);
  near(E.probabilities(logits, { topP: 0.01 }), [1, 0, 0, 0]); // at least one token always stays
  near(E.probabilities(logits, { topK: 2 }), [0.625, 0.375, 0, 0]);
  near(E.probabilities(logits, { topK: 3, topP: 0.7 }), [0.5 / 0.8, 0.3 / 0.8, 0, 0]);
  // Never draws a filtered-out token.
  const rng = E.makeRng(1);
  for (let i = 0; i < 500; i++) assert.ok(E.sample(logits, { topP: 0.8 }, rng) < 2);
  // Draw frequencies follow the distribution.
  const counts = [0, 0, 0, 0];
  for (let i = 0; i < 20000; i++) counts[E.sample(logits, {}, rng)]++;
  handMade.forEach((p, i) => assert.ok(Math.abs(counts[i] / 20000 - p) < 0.015, `token ${i}`));
});

test('sampling: temperature -> 0 approaches greedy; high temperature flattens', () => {
  const logits = logitsOf(handMade);
  const entropy = (p) => -Array.from(p).reduce((s, v) => (v > 0 ? s + v * Math.log(v) : s), 0);
  assert.equal(E.probabilities(logits, { temperature: 0 })[0], 1);
  let previousTop = 0, previousEntropy = Infinity;
  for (const temperature of [2, 1, 0.5, 0.2, 0.05, 0.01]) {
    const p = E.probabilities(logits, { temperature });
    assert.ok(p[0] >= previousTop && entropy(p) <= previousEntropy);
    previousTop = p[0];
    previousEntropy = entropy(p);
  }
  assert.ok(E.probabilities(logits, { temperature: 0.01 })[0] > 0.999999);
  const rng = E.makeRng(8);
  for (let i = 0; i < 300; i++) assert.equal(E.sample(logits, { temperature: 0.001 }, rng), 0);
  const flat = E.probabilities(logits, { temperature: 100 });
  assert.ok(flat[3] > 0.2);
  const sum = flat.reduce((s, v) => s + v, 0);
  assert.ok(Math.abs(sum - 1) < 1e-12);
});

test('data: batches are shifted by one; the split keeps order', () => {
  const ids = Int32Array.from({ length: 50 }, (_, i) => i);
  const { x, y } = E.makeBatches(ids, 6, 8, E.makeRng(3));
  assert.ok(x instanceof Int32Array && y instanceof Int32Array);
  assert.equal(x.length, 48);
  for (let b = 0; b < 6; b++) {
    for (let t = 0; t < 8; t++) assert.equal(y[b * 8 + t], x[b * 8 + t] + 1);
    for (let t = 1; t < 8; t++) assert.equal(x[b * 8 + t], x[b * 8 + t - 1] + 1);
  }
  const maxStart = Math.max(...Array.from({ length: 6 }, (_, b) => x[b * 8]));
  assert.ok(maxStart + 8 <= 49);
  assert.deepEqual(Array.from(E.makeBatches(ids, 6, 8, E.makeRng(3)).x), Array.from(x)); // same seed, same batch
  // Smallest legal text: T + 1 tokens.
  assert.deepEqual(Array.from(E.makeBatches(Int32Array.of(5, 6, 7), 2, 2, E.makeRng(1)).y), [6, 7, 6, 7]);
  assert.throws(() => E.makeBatches(Int32Array.of(1, 2), 1, 2, E.makeRng(1)));
  const { train, val } = E.splitTrainVal(ids, 0.9);
  assert.equal(train.length, 45);
  assert.equal(val.length, 5);
  assert.equal(val[0], 45);
});

test('byte-level BPE keeps a leading byte order mark; sampling edge cases', () => {
  const tok = E.BPETokenizer.train('hello hello world', 5);
  for (const text of ['\ufeffhello', 'a\ufeffb', '\ufeff']) assert.equal(tok.decode(tok.encode(text)), text);
  assert.equal(tok.decode(tok.encode('\ufeffhello')).codePointAt(0), 0xfeff);
  // Partial UTF-8 shown for display must not throw either.
  assert.ok(typeof tok.vocab[0xc4] === 'string');
  // NaN or non-positive temperature means greedy; an all -Infinity row is a clear error.
  const logits = Float64Array.of(0.1, 2, 0.5);
  for (const temperature of [NaN, 0, -1]) {
    assert.deepEqual(Array.from(E.probabilities(logits, { temperature })), [0, 1, 0]);
    assert.equal(E.sample(logits, { temperature }, E.makeRng(1)), 1);
  }
  const masked = Float64Array.of(-Infinity, -Infinity);
  assert.throws(() => E.probabilities(masked, {}), /no token can be chosen/);
  assert.throws(() => E.sample(masked, { temperature: 0 }, E.makeRng(1)), /no token can be chosen/);
  assert.throws(() => E.probabilities(Float64Array.of(NaN, NaN), {}), /no token can be chosen/);
  // A masked entry among finite ones is never chosen.
  const some = Float64Array.of(-Infinity, 1, 1);
  assert.equal(E.probabilities(some, {})[0], 0);
});
