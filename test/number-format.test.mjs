// The site's one number format (DEVELOPMENT.md section 8) and the word helpers for computed prose values.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fmtInt, fmtFixed, groupDigits, parseTypedNumber, formatNumber, NNBSP } from '../docs/assets/js/ui/util.js';
import { joinList, bigNumber } from '../docs/assets/js/ui/words.js';

const g = (s) => s.replaceAll('·', NNBSP);

test('whole parts of 5 or more digits are grouped with a narrow no-break space; 4 digits are not', () => {
  assert.equal(fmtInt(83410), g('83·410'));
  assert.equal(fmtInt(1232000), g('1·232·000'));
  assert.equal(fmtInt(2048), '2048');
  assert.equal(fmtInt(2017), '2017');
  assert.equal(fmtInt(-2606), '−2606');
  assert.equal(fmtInt(-50257), g('−50·257'));
  assert.equal(groupDigits('1234.56789'), '1234.56789');
  assert.equal(groupDigits('12345.6789'), g('12·345.6789'));
  assert.equal(formatNumber(123456), g('123·456'));
  assert.equal(formatNumber(0.1234), '0.123');
});

test('fmtFixed uses the minus sign and never prints a negative zero', () => {
  assert.equal(fmtFixed(-12345.678, 1), g('−12·345.7'));
  assert.equal(fmtFixed(-0.001, 2), '0.00');
  assert.equal(fmtFixed(0.5, 3), '0.500');
  assert.equal(fmtFixed(NaN), '–');
  assert.equal(fmtFixed(-Infinity), '−∞');
});

test('parseTypedNumber reads both languages\' habits and rejects the rest', () => {
  assert.equal(parseTypedNumber('0,1'), 0.1);
  assert.equal(parseTypedNumber('1,5'), 1.5);
  assert.equal(parseTypedNumber('−3.5'), -3.5);
  assert.equal(parseTypedNumber('65 504'), 65504);
  assert.equal(parseTypedNumber(`65${NNBSP}504`), 65504);
  assert.equal(parseTypedNumber('1e-8'), 1e-8);
  assert.equal(parseTypedNumber('.5'), 0.5);
  for (const bad of ['', 'abc', '1,2,3', '1.2.3', '--1']) assert.equal(parseTypedNumber(bad), null, bad);
});

test('joinList and bigNumber in both languages', () => {
  assert.equal(joinList(['a', 'b', 'c']), 'a, b and c');
  assert.equal(joinList(['a', 'b', 'c'], 'and', 'ro'), 'a, b și c');
  assert.equal(joinList(['x', 'y'], 'or', 'ro'), 'x sau y');
  assert.equal(joinList(['x']), 'x');
  assert.equal(bigNumber('400', 'million'), '400 million');
  assert.equal(bigNumber('400', 'million', 'ro'), '400 de milioane');
  assert.equal(bigNumber('19', 'million', 'ro'), '19 milioane');
  assert.equal(bigNumber('101', 'billion', 'ro'), '101 miliarde');
  assert.equal(bigNumber('1', 'billion', 'ro'), '1 miliard');
  assert.equal(bigNumber('1.4', 'trillion', 'ro'), '1.4 mii de miliarde');
  assert.equal(bigNumber('1', 'trillion', 'ro'), '1 mie de miliarde');
  assert.equal(bigNumber('20', 'trillion', 'ro'), '20 de mii de miliarde');
  assert.throws(() => bigNumber('3', 'zillion'));
});

test('rounding and signs agree between the formatters', () => {
  assert.equal(fmtInt(-2.5), '−3');
  assert.equal(fmtInt(2.5), '3');
  assert.equal(fmtInt(-0.4), '0');
  assert.equal(fmtFixed(-2.5, 0), '−3');
  assert.equal(formatNumber(-0.001, 2), '0');
  assert.equal(formatNumber(-0.004, 2), '0');
  assert.equal(formatNumber(-0.0004), '−4.00e−4');
  assert.equal(formatNumber(-0.04, 1), '0');
});

test('needsDe follows the Romanian rule for counts', async () => {
  const { needsDe } = await import('../docs/assets/js/ui/words.js');
  for (const [v, want] of [['1', false], ['19', false], ['20', true], ['23', true], ['100', true], ['101', false], ['119', false], ['120', true], [`1${NNBSP}232`, true], ['1.5', false], ['—', false], ['0', false]]) {
    assert.equal(needsDe(v), want, v);
  }
});
