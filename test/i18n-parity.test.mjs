// Tests for tools/i18n-parity.mjs
//   node --test test/i18n-parity.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { analyze, scanHtml } from '../tools/i18n-parity.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const FIX = join(here, 'fixtures', 'i18n');
const TOOL = join(here, '..', 'tools', 'i18n-parity.mjs');
const fx = (name) => join(FIX, name);
const keys = (r) => r.missing.map((m) => m.key).sort();

function cli(args) {
  const p = spawnSync(process.execPath, [TOOL, ...args], { encoding: 'utf8' });
  return { code: p.status, out: p.stdout, err: p.stderr };
}

test('complete pair and complete JS table: nothing missing', async () => {
  const r = await analyze({ docs: fx('complete') });
  assert.deepEqual(r.totals, { missing: 0, duplicates: 0, warnings: 0, errors: 0 });
  assert.equal(r.files.length, 1);
  assert.equal(r.tables.length, 1);
});

test('script bodies and comments are ignored', async () => {
  const r = await analyze({ docs: fx('complete') });
  assert.ok(!keys(r).includes('in-script'));
  assert.ok(!keys(r).includes('in-comment'));
});

test('missing ro is reported with file and line; orphan ro is only a warning', async () => {
  const r = await analyze({ docs: fx('missing-ro') });
  assert.deepEqual(keys(r), ['m-b', 'm-c']);
  assert.deepEqual(r.missing.map((m) => [m.file, m.line]), [['page.html', 4], ['page.html', 5]]);
  assert.equal(r.totals.warnings, 1);
  assert.equal(r.warnings[0].key, 'm-d');
});

test('duplicate English key across files is an error', async () => {
  const r = await analyze({ docs: fx('duplicate') });
  const en = r.duplicates.find((d) => d.key === 'd-x' && d.lang === 'en');
  assert.ok(en);
  assert.deepEqual(en.where.map((w) => w.file).sort(), ['one.html', 'two.html']);
  assert.equal(r.totals.missing, 0);
});

test('attribute order, quote style, case, multi-line tags, self-closing', async () => {
  const r = await analyze({ docs: fx('attr-order') });
  // o-1 (single/double quotes, other order), o-2 (uppercase, en-US, unquoted ro),
  // o-3 (self-closing) are paired; o-4 has ">" inside a quoted attribute and no ro.
  assert.deepEqual(keys(r), ['o-4']);
  assert.equal(r.missing[0].line, 12);
  const items = scanHtml('<p data-note="a>b" lang="en" data-i18n="z">x</p>');
  assert.deepEqual(items.map((i) => [i.key, i.lang]), [['z', 'en']]);
});

test('JS table entries with missing or blank ro are reported', async () => {
  const r = await analyze({ docs: fx('js-missing-ro') });
  assert.deepEqual(keys(r), ['j-empty', 'j-missing']);
  assert.ok(r.missing.every((m) => m.kind === 'js' && m.file === 'assets/js/i18n/j.js'));
});

test('docs/dev is skipped unless --include-dev', async () => {
  const skipped = await analyze({ docs: fx('dev-excluded') });
  assert.equal(skipped.totals.missing, 0);
  assert.deepEqual(skipped.files, ['page.html']);
  const included = await analyze({ docs: fx('dev-excluded'), includeDev: true });
  assert.deepEqual(keys(included), ['dev-only']);
  assert.deepEqual(included.files, ['dev/components.html', 'page.html']);
});

test('CLI: text output, totals and exit codes', () => {
  const ok = cli(['--docs', fx('complete'), '--strict']);
  assert.equal(ok.code, 0);
  assert.match(ok.out, /0 missing Romanian/);

  const miss = cli(['--docs', fx('missing-ro')]);
  assert.equal(miss.code, 0, 'missing without --strict does not fail');
  assert.match(miss.out, /page\.html: 2 missing/);
  assert.match(miss.out, /2 missing Romanian/);

  const strict = cli(['--docs', fx('missing-ro'), '--strict']);
  assert.equal(strict.code, 1);

  const dup = cli(['--docs', fx('duplicate')]);
  assert.equal(dup.code, 1, 'duplicate keys always fail');
  assert.match(dup.out, /duplicate keys \(errors\)/);

  assert.equal(cli(['--docs', fx('js-missing-ro'), '--strict']).code, 1);
  assert.equal(cli(['--bogus']).code, 2);
});

test('CLI: --json is machine readable and --include-dev works', () => {
  const r = cli(['--docs', fx('dev-excluded'), '--json', '--include-dev']);
  const data = JSON.parse(r.out);
  assert.equal(data.totals.missing, 1);
  assert.equal(data.missing[0].key, 'dev-only');
  assert.equal(r.code, 0);
});
