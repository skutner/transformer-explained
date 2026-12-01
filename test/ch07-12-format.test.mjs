// Chapters 7 to 12: the number format and the words inside computed prose values (DEVELOPMENT.md section 8).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { NNBSP } from '../docs/assets/js/ui/util.js';
import { parseNumber, rounding } from '../docs/assets/js/widgets/ch12/formats.js';
import { approx, int } from '../docs/assets/js/widgets/ch08/params-core.js';
import { computeFacts, wordFacts } from '../docs/assets/js/widgets/ch11/facts.js';
import { FdBench } from '../docs/assets/js/widgets/ch10/core-fd.js';
import { wordValues } from '../docs/assets/js/widgets/ch10/values.js';

test('ch12 parseNumber reads a lone comma as a decimal separator and keeps the 1/3 and 2^-24 forms', () => {
  assert.equal(parseNumber('0,1'), 0.1);
  assert.equal(parseNumber('1,5'), 1.5);
  assert.equal(parseNumber('1,5/3'), 0.5);
  assert.equal(parseNumber('1/3'), 1 / 3);
  assert.equal(parseNumber('2^-24'), 2 ** -24);
  assert.equal(parseNumber('1e-8'), 1e-8);
  assert.equal(parseNumber(`65${NNBSP}504`), 65504);
  assert.equal(parseNumber('−0.5'), -0.5);
  assert.equal(parseNumber('abc'), null);
  assert.equal(parseNumber('1/0'), null);
  assert.equal(parseNumber(''), null);
  assert.ok(rounding(parseNumber('0,1'), 'fp16').kind); // and the result goes on to the rounding
});

test('ch08 counts use the site format and approx builds its scale word in the language asked for', () => {
  assert.equal(int(6738415616), `6${NNBSP}738${NNBSP}415${NNBSP}616`);
  assert.equal(int(2048), '2048');
  assert.equal(approx(6.74e9), '6.74 billion');
  assert.equal(approx(6.74e9, 'ro'), '6.74 miliarde');
  assert.equal(approx(124.4e6, 'ro'), '124 de milioane');
  assert.equal(approx(164e3, 'en'), '164 thousand');
  assert.equal(approx(6000), '6000');
});

test('ch11 wordFacts builds "(first) and (second)" again for another language', () => {
  const facts = computeFacts();
  assert.match(facts['ch11-v-l2-reg'], /\(first\) and .*\(second\)$/);
  assert.equal(facts['ch11-v-nweights'].includes(','), false);
  const ro = wordFacts({ first: 'primul', second: 'al doilea' }, 'ro');
  assert.match(ro['ch11-v-l2-reg'], /\(primul\) și .*\(al doilea\)$/);
  assert.match(ro['ch11-v-l2-w'], / și /);
});

test('ch10 wordValues joins the best step range with the word of the language', () => {
  const bench = new FdBench();
  assert.match(wordValues(bench, 'en')['ch10-fd-best-32'], / and /);
  assert.match(wordValues(bench, 'ro')['ch10-fd-best-32'], / și /);
});
