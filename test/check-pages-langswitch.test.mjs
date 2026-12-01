// The "lang-switch" row of tools/check-pages.mjs: pure parts, plus a stand-in site where one page's widget
// follows a live language switch and the other captures its label once. Needs the installed Chrome.
import { strict as assert } from 'node:assert';
import { fileURLToPath } from 'node:url';
import { rmSync } from 'node:fs';
import { describe, test } from 'node:test';
import { compareValues, staleStrings } from '../tools/lib/page-probe.mjs';
import { runChecks } from '../tools/check-pages.mjs';

const FIXTURES = fileURLToPath(new URL('./fixtures/langswitch', import.meta.url));

describe('staleStrings (pure)', () => {
  const tables = {
    'a.js': {
      'a-one': { en: 'Show numbers', ro: 'Arata numerele' },
      'a-same': { en: 'Token', ro: 'Token' },
      'a-count': { en: 'row {row}', ro: 'randul {row}' },
      'a-missing': { en: 'Only English' },
      'a-ws': { en: '  Spaced   out ', ro: 'Cu spatii' },
    },
    'b.js': { 'b-dup': { en: 'Reset', ro: 'Resetare' }, 'b-untr': { en: 'Resetare' } },
  };
  test('en to ro keeps only changed strings without placeholders, whitespace normalised', () => {
    assert.deepEqual(staleStrings(tables, 'en', 'ro'), ['Reset', 'Show numbers', 'Spaced out']);
  });
  test('skips equal strings, placeholders and untranslated entries', () => {
    const out = staleStrings(tables, 'en', 'ro');
    for (const bad of ['Token', 'row {row}', 'Only English']) assert.ok(!out.includes(bad), bad);
  });
  test('ro to en lists the Romanian texts; a string that is legitimate English elsewhere is dropped', () => {
    const out = staleStrings(tables, 'ro', 'en');
    assert.deepEqual(out, ['Arata numerele', 'Cu spatii']);
    assert.ok(!out.includes('Resetare'), 'b-untr makes "Resetare" the English text of another entry');
  });
  test('tolerates empty and malformed input', () => {
    assert.deepEqual(staleStrings({}, 'en', 'ro'), []);
    assert.deepEqual(staleStrings({ x: null, y: { k: null, j: 3 } }, 'en', 'ro'), []);
  });
});

describe('compareValues (pure)', () => {
  test('counts compared and skipped keys and names the differing ones', () => {
    const r = compareValues({ 'a#1': 'x', 'b#1': 'y', 'c#1': '1' }, { 'a#1': 'x', 'b#1': 'z', 'c#1': '2' }, new Set(['c#1']));
    assert.equal(r.compared, 2);
    assert.equal(r.skipped, 1);
    assert.equal(r.bad.length, 1);
    assert.match(r.bad[0], /^b#1: "y" after the switch vs "z" on a fresh load/);
  });
  test('a key that exists on one side only is a difference', () => {
    assert.equal(compareValues({ 'a#1': 'x' }, {}).bad.length, 1);
  });
});

describe('lang-switch row on a stand-in site', () => {
  const TMP = fileURLToPath(new URL('./fixtures/.tmp-langswitch', import.meta.url));
  const run = (pages) => runChecks({
    base: 'local', root: FIXTURES, log: () => {}, noProgress: true, pages, sizes: '1440x900',
    theme: 'light', lang: 'en', quiet: 0, noResize: true, noMotion: true, noScreens: true, screens: TMP,
  }).finally(() => rmSync(TMP, { recursive: true, force: true }));
  const row = (res, id) => res.rows.find((r) => r.page === id && r.group === 'langswitch');
  const failed = (res, id) => row(res, id).assertions.filter((a) => !a.ok).map((a) => a.name);

  test('a widget that relabels passes; one that captured its label once fails the stale-string check', async () => {
    const res = await run(['live.html', 'stale.html']);
    assert.deepEqual(failed(res, 'live'), []);
    assert.ok(row(res, 'live').assertions.some((a) => a.name === 'lang-ro-prose' && /1 data-i18n keys/.test(a.info)), 'the prose pair is exercised');
    assert.deepEqual(failed(res, 'stale'), ['lang-ro-stale-strings']);
    const detail = row(res, 'stale').assertions.find((a) => a.name === 'lang-ro-stale-strings').detail;
    assert.match(detail, /"Reset the demo" at .*button#reset/);
  });

  test('a stale widget inside a closed <details> is found; one that relabels passes', async () => {
    const res = await run(['details-live.html', 'details-stale.html']);
    assert.deepEqual(failed(res, 'details-live'), []);
    assert.deepEqual(failed(res, 'details-stale'), ['lang-ro-stale-strings']);
  });

  test('computed prose values: a word not recomputed on the switch fails, a recomputed one passes, unstable keys are skipped', async () => {
    const res = await run(['values-live.html', 'values-stale.html']);
    assert.deepEqual(failed(res, 'values-live'), []);
    assert.deepEqual(failed(res, 'values-stale'), ['lang-values']);
    const bad = res.rows.find((r) => r.page === 'values-stale' && r.group === 'langswitch').assertions.find((a) => a.name === 'lang-values').detail;
    assert.match(bad, /list#1: "a, b and c" after the switch vs "a, b si c" on a fresh load/);
    const ok = res.rows.find((r) => r.page === 'values-live' && r.group === 'langswitch').assertions.find((a) => a.name === 'lang-values').info;
    assert.match(ok, /1 data-value keys compared with a fresh \?lang=ro load, 1 with the first en load, 1 skipped/);
  });

  test('only tables the page loaded count: the fixture page loads demo.js and its text is looked for', async () => {
    const res = await run(['stale.html']);
    const a = res.rows.find((r) => r.group === 'langswitch').assertions.find((x) => x.name === 'lang-ro-stale-strings');
    assert.match(a.detail, /Reset the demo/);
  });

  test('awaits deferred prose on each load and rejects a placeholder even when preparation resolves', async () => {
    const res = await run(['values-pending.html']);
    const lang = row(res, 'values-pending');
    assert.ok(lang.assertions.some((a) => a.name === 'lang-ro-errors' && a.ok), 'the prepared English load switched to Romanian');
    assert.ok(lang.assertions.some((a) => a.name === 'lang-en-errors' && a.ok), 'the page switched back to English');
    assert.deepEqual(failed(res, 'values-pending'), ['runner']);
    assert.match(lang.assertions.find((a) => !a.ok).detail, /computed values still missing on fresh ro load 1: deferred#1/);
  });
});
