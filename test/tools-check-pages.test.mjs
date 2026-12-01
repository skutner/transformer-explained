// Proves the page checker passes a good page and fails each bad fixture with
// the right assertion. Needs the installed Chrome (see tools/lib/cdp.mjs).
import { strict as assert } from 'node:assert';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { pngSize } from '../tools/lib/cdp.mjs';
import { runChecks } from '../tools/check-pages.mjs';

const FIXTURES = fileURLToPath(new URL('./fixtures/site', import.meta.url));
const CLI = fileURLToPath(new URL('../tools/check-pages.mjs', import.meta.url));
const failedNames = (rows) => [...new Set(rows.flatMap((r) => r.assertions.filter((a) => !a.ok).map((a) => a.name)))].sort();
const quiet = () => {};

describe('tools/check-pages.mjs', () => {
  let tmp; let good; let bad; let tall; let dark; let late; let play; let crash; let narrow;
  const BAD = {
    'overflow.html': ['no-hscroll', 'resize-hscroll'],
    'console-error.html': ['console-errors'],
    'exception.html': ['exceptions'],
    'missing-resource.html': ['failed-requests'],
    'small-button.html': ['touch-targets'],
    'small-text.html': ['min-font-size'],
    'menu-broken.html': ['menu-opens'],
    'no-focus-ring.html': ['focus-ring'],
    'unreachable.html': ['keyboard-reach'],
    'wrong-layout.html': ['layout', 'resize-to-phone'],
    'check-fails.html': ['page-check'],
    'no-sidebar.html': ['regions'],
    'overlap.html': ['no-overlap'],
    'small-menu.html': ['menu-open-touch-targets'],
    'small-menu-text.html': ['menu-open-font-size', 'min-font-size'],
    'short-link.html': ['touch-targets'],
    'lone-link.html': ['touch-targets'],
    'lone-term.html': ['touch-targets'],
    'short-sidebar-link.html': ['menu-open-touch-targets'],
    'empty-widget.html': ['widgets'],
    'motion-error.html': ['console-errors'],
    'clip-content.html': ['clipped-overflow'],
    'clip-details.html': ['clipped-overflow'],
    'details-closed-small.html': ['min-font-size'],
    'transform-text.html': ['min-font-size'],
    'foreign-text.html': ['min-font-size'],
    'pseudo-text.html': ['min-font-size'],
    'shadow-text.html': ['min-font-size'],
    'input-text.html': ['input-font-size', 'min-font-size'],
    'outline-overlap.html': ['no-overlap'],
    'panel-overlap.html': ['no-overlap'],
    'tex-fallback.html': ['tex-rendered'],
    'summary-small.html': ['touch-targets'],
    'tabindex-div.html': ['touch-targets'],
    'transparent-ring.html': ['focus-ring'],
  };
  // Defects that only show after the page has been loaded for a while (default quiet period) or in workers.
  const LATE = {
    'late-throw.html': ['exceptions'],
    'late-dom.html': ['min-font-size', 'no-hscroll'],
    'late-check.html': ['page-check'],
    'worker-missing.html': ['failed-requests'],
    'worker-fetch.html': ['failed-requests'],
    'worker-modimport.html': ['console-errors', 'exceptions', 'failed-requests'],
    'worker-nested.html': ['console-errors', 'exceptions'],
    'worker-nested-fetch.html': ['failed-requests'],
    'late-ro-desktop.html': ['exceptions'],
  };
  const base = { base: 'local', root: FIXTURES, log: quiet, noProgress: true, jobs: 6, noLangswitch: true }; // the lang-switch row has its own test file

  before(async () => {
    tmp = mkdtempSync(join(tmpdir(), 'tx-check-'));
    // Several browsers in parallel keep the suite short.
    [good, bad, tall, dark, late, play, crash, narrow] = await Promise.all([
      runChecks({ ...base, pages: ['good.html'], sizes: 'all', lang: 'all', darkSizes: 'key', screens: join(tmp, 'good') }),
      runChecks({ ...base, pages: Object.keys(BAD), sizes: '440x956,1440x900', theme: 'light', lang: 'en', quiet: 0, screens: join(tmp, 'bad'), noScreens: true }),
      runChecks({ ...base, pages: ['tall.html'], sizes: '440x956', lang: 'en', noResize: true, noMotion: true, theme: 'light', quiet: 0, screens: join(tmp, 'tall') }),
      runChecks({ ...base, pages: ['good.html', 'inline-link.html', 'inline-term.html', 'dark-small-text.html', 'ignores-lang.html'], sizes: '440x956', lang: 'all', noResize: true, noMotion: true, quiet: 0, noScreens: true, screens: join(tmp, 'dark') }),
      runChecks({ ...base, pages: [...Object.keys(LATE), 'worker-nested-alive.html'], sizes: '440x956,1440x900', theme: 'light', lang: 'all', noResize: true, noMotion: true, noScreens: true, screens: join(tmp, 'late') }),
      runChecks({ ...base, pages: ['good.html', 'playground-no-check.html'], playgroundPages: ['playground-no-check.html'], playgroundWaitMs: 1500, sizes: '1440x900', theme: 'light', lang: 'en', quiet: 0, noResize: true, noMotion: true, noScreens: true, screens: join(tmp, 'play') }),
      runChecks({ ...base, pages: ['good.html'], sizes: '440x956', theme: 'light', lang: 'en', noResize: true, noMotion: true, noScreens: true, screens: join(tmp, 'crash'), _crashAfterLoad: true }),
      runChecks({ ...base, pages: ['good.html', 'details-375.html', 'inline-switch.html'], sizes: '375x812,440x956,1440x900', theme: 'light', lang: 'en', quiet: 0, noResize: true, noMotion: true, noScreens: true, screens: join(tmp, 'narrow') }),
    ]);
  });
  after(() => rmSync(tmp, { recursive: true, force: true }));

  test('the good page passes every assertion at every size, in both languages, plus the resize check', () => {
    assert.equal(good.rows.length, 2 * (8 + 2) + 2); // light x 8 sizes + dark x 2 key sizes, two languages, resize, reduced motion
    const failures = good.rows.flatMap((r) => r.assertions.filter((a) => !a.ok).map((a) => `${r.size} ${r.lang} ${a.name}: ${a.detail}`));
    assert.deepEqual(failures, []);
    assert.equal(good.ok, true);
  });

  test('the good page exercises the assertions that apply at each size (not vacuous passes)', () => {
    const names = (size) => good.rows.find((r) => r.size === size && r.lang === 'en' && r.theme === 'light').assertions.map((a) => a.name);
    for (const n of ['layout', 'regions', 'no-overlap', 'min-font-size', 'no-hscroll', 'console-errors', 'exceptions', 'failed-requests']) {
      assert.ok(names('375x812').includes(n), `phone has ${n}`);
      assert.ok(names('1440x900').includes(n), `desktop has ${n}`);
    }
    assert.ok(names('375x812').includes('touch-targets'));
    assert.ok(names('375x812').includes('widgets'));
    assert.ok(names('375x812').includes('menu-opens'));
    assert.ok(names('820x1180').includes('menu-opens'));
    assert.ok(names('1440x900').includes('keyboard-reach'));
    assert.ok(names('1440x900').includes('focus-ring'));
    assert.ok(names('1440x900').includes('page-check'), 'window.__check.run() is called once');
    assert.ok(!names('1440x900').includes('touch-targets'));
    const reach = good.rows.find((r) => r.size === '1440x900' && r.theme === 'light').assertions.find((a) => a.name === 'keyboard-reach');
    assert.match(reach.info, /^[1-9]\d* of [1-9]\d* controls reached/);
    const resize = good.rows.find((r) => r.group === 'resize').assertions.map((a) => a.name);
    assert.deepEqual(resize.filter((n) => n.startsWith('resize-')), ['resize-start', 'resize-to-phone', 'resize-hscroll', 'resize-to-desktop']);
  });

  test('layout follows the width (data-layout) at the boundary sizes', () => {
    const m = (size) => good.rows.find((r) => r.size === size && r.lang === 'en' && r.theme === 'light').measure;
    assert.equal(m('375x812').layout, 'phone');
    assert.equal(m('956x440').layout, 'tablet');
    assert.equal(m('1180x820').layout, 'desktop');
    assert.equal(m('1920x1080').layout, 'desktop');
  });

  test('screenshots are written per page, language and size, at the device pixel ratio', () => {
    const dir = join(tmp, 'good');
    assert.equal(good.rows.filter((r) => r.screenshot).length, 20);
    const png = readFileSync(join(dir, 'good_en_light_440x956.png'));
    assert.deepEqual(pngSize(png), { width: 440 * 3, height: 956 * 3 });
    assert.ok(existsSync(join(dir, 'good_ro_light_1920x1080.png')));
    assert.deepEqual(pngSize(readFileSync(join(dir, 'good_ro_light_1920x1080.png'))), { width: 1920, height: 1080 });
  });

  test('a very tall page is scaled to fit the screenshot limit, not cropped', () => {
    assert.equal(tall.ok, true);
    const row = tall.rows[0];
    assert.ok(row.screenshotScale > 0 && row.screenshotScale < 1, `scale ${row.screenshotScale}`);
    const { width, height } = pngSize(readFileSync(row.screenshot));
    assert.ok(height <= 16000 && height > 15000, `height ${height}`); // whole 9000+ css px page at 3x, scaled
    assert.ok(Math.abs(width - 440 * 3 * row.screenshotScale) < 12, `width ${width}`);
  });

  test('keyboard walk reaches the widget controls behind 40+ plain links', () => {
    const r = good.rows.find((x) => x.size === '1440x900' && x.lang === 'en' && x.theme === 'light').assertions.find((a) => a.name === 'keyboard-reach');
    assert.equal(r.ok, true);
    assert.match(r.info, /^(\d+) of \1 controls reached/);
  });

  test('dark theme: runs at the key sizes only, with its own screenshots', () => {
    const darkRows = good.rows.filter((r) => r.theme === 'dark');
    assert.deepEqual([...new Set(darkRows.map((r) => r.size))].sort(), ['1440x900', '440x956']);
    assert.ok(existsSync(join(tmp, 'good', 'good_en_dark_1440x900.png')));
    assert.equal(good.rows.find((r) => r.group === 'motion').size, 'reduced-motion 1440x900');
    assert.ok(good.rows.find((r) => r.group === 'motion').assertions.some((a) => a.name === 'reduced-motion-applied' && a.ok));
  });

  test('a defect that exists only in dark mode fails only the dark row', () => {
    const rows = (p) => dark.rows.filter((r) => r.page === p && r.lang === 'en');
    assert.deepEqual(rows('dark-small-text').map((r) => `${r.theme}:${r.ok}`).sort(), ['dark:false', 'light:true']);
    assert.deepEqual(failedNames(rows('dark-small-text')), ['min-font-size']);
    assert.ok(rows('good').every((r) => r.ok));
  });

  test('an inline prose link passes the 44 px rule; a link that is the only content of its paragraph does not', () => {
    assert.ok(dark.rows.filter((r) => r.page === 'inline-link').every((r) => r.ok));
    assert.ok(dark.rows.filter((r) => r.page === 'inline-term').every((r) => r.ok), 'an inline span[tabindex=0] term in a sentence is exempt');
    assert.deepEqual(failedNames(bad.rows.filter((r) => r.page === 'lone-term')), ['touch-targets']);
    assert.deepEqual(failedNames(bad.rows.filter((r) => r.page === 'lone-link')), ['touch-targets']);
  });

  test('a page that ignores ?lang= fails the language assertion in Romanian only', () => {
    const rows = dark.rows.filter((r) => r.page === 'ignores-lang');
    assert.deepEqual(rows.filter((r) => !r.ok).map((r) => r.lang), ['ro', 'ro']); // light and dark
    assert.deepEqual(failedNames(rows), ['language']);
    assert.ok(dark.rows.filter((r) => r.page === 'good' && r.lang === 'ro').every((r) => r.ok), 'good page passes in Romanian');
  });

  for (const [file, expected] of Object.entries(LATE)) {
    test(`${file} (late or in a worker) fails with exactly: ${expected.join(', ')}`, () => {
      assert.deepEqual(failedNames(late.rows.filter((r) => r.page === file.replace('.html', ''))), expected.slice().sort());
    });
  }

  test('a nested worker is not left paused: its errors show, and a healthy one runs', () => {
    assert.ok(late.rows.filter((r) => r.page === 'worker-nested-alive').every((r) => r.ok), 'inner worker ran and posted its message');
  });

  test('details are opened at 375x812 too: a table clipped only there fails only that row, and the page is restored', () => {
    const rows = narrow.rows.filter((r) => r.page === 'details-375');
    assert.deepEqual(rows.filter((r) => !r.ok).map((r) => r.size), ['375x812']);
    assert.deepEqual(failedNames(rows), ['clipped-overflow']);
    assert.ok(rows.every((r) => r.detailsOpened === 1));
    assert.ok(narrow.rows.filter((r) => r.page === 'good').every((r) => r.ok));
  });

  test('an inline control with an interactive role (switch) is never exempt from 44x44', () => {
    const rows = narrow.rows.filter((r) => r.page === 'inline-switch' && r.group === 'phone');
    assert.equal(rows.length, 2);
    assert.deepEqual(failedNames(rows), ['touch-targets']);
    assert.match(rows[0].assertions.find((a) => a.name === 'touch-targets').detail, /2 of \d+ controls/);
  });

  test('the full quiet wait runs at the first size of each group, in every language', () => {
    const rows = late.rows.filter((r) => r.page === 'late-ro-desktop');
    assert.deepEqual(rows.filter((r) => !r.ok).map((r) => `${r.lang} ${r.size}`), ['ro 1440x900']);
  });

  test('a playground without window.__check fails page-check; one that defines it passes', () => {
    assert.deepEqual(failedNames(play.rows.filter((r) => r.page === 'playground-no-check')), ['page-check']);
    assert.ok(play.rows.filter((r) => r.page === 'good').every((r) => r.ok));
  });

  test('a renderer crash fails the row at once with page-crashed', () => {
    const row = crash.rows[0];
    assert.equal(row.ok, false);
    assert.deepEqual(failedNames([row]), ['page-crashed']);
    assert.ok(row.ms < 20000, `took ${row.ms} ms`);
  });

  test('the JSON report is written and lists what is not checked', () => {
    const rep = JSON.parse(readFileSync(join(tmp, 'good', 'report.json'), 'utf8'));
    assert.equal(rep.ok, true);
    assert.equal(rep.rows.length, 22);
    assert.deepEqual(rep.themes, ['light', 'dark']);
    assert.ok(rep.rows.every((r) => r.theme));
    assert.ok(rep.notChecked.some((s) => /safe-area/.test(s)));
  });

  for (const [file, expected] of Object.entries(BAD)) {
    test(`${file} fails with exactly: ${expected.join(', ')}`, () => {
      const rows = bad.rows.filter((r) => r.page === file.replace('.html', ''));
      assert.ok(rows.length >= 3, 'two sizes plus the resize row');
      assert.deepEqual(failedNames(rows), expected.slice().sort());
    });
  }

  test('the bad fixtures fail only on the sizes where the defect applies', () => {
    const rows = (p) => bad.rows.filter((r) => r.page === p);
    assert.deepEqual(rows('small-button').filter((r) => !r.ok).map((r) => r.size), ['440x956']);
    assert.deepEqual(rows('menu-broken').filter((r) => !r.ok).map((r) => r.size), ['440x956']);
    assert.deepEqual(rows('no-focus-ring').filter((r) => !r.ok).map((r) => r.size), ['1440x900']);
    assert.deepEqual(rows('check-fails').filter((r) => !r.ok).map((r) => r.size), ['1440x900']);
    assert.deepEqual(rows('motion-error').filter((r) => !r.ok).map((r) => r.size), ['reduced-motion 1440x900']);
    assert.deepEqual(rows('empty-widget').filter((r) => !r.ok).map((r) => r.size).sort(), ['1440x900', '440x956']);
  });

  test('failure details name the culprit', () => {
    const detail = (page, name) => bad.rows.filter((r) => r.page === page).flatMap((r) => r.assertions).find((a) => a.name === name && !a.ok).detail;
    assert.match(detail('small-button', 'touch-targets'), /30x30/);
    assert.match(detail('small-text', 'min-font-size'), /9px/);
    assert.match(detail('missing-resource', 'failed-requests'), /404.*missing-image\.png/);
    assert.match(detail('console-error', 'console-errors'), /fixture console error/);
    assert.match(detail('unreachable', 'keyboard-reach'), /span "go"/);
    assert.equal(bad.ok, false);
  });

  test('CLI exit codes: 0 for a good page, 1 for a bad one, 2 for no matching page', () => {
    const run = (...args) => spawnSync(process.execPath, [CLI, 'local', '--root', FIXTURES, '--sizes', '440x956', '--lang', 'en', '--no-screens', '--no-resize', '--no-motion', '--no-langswitch', '--theme', 'light', '--quiet', '0', '--screens', join(tmp, 'cli'), ...args], { encoding: 'utf8', timeout: 60000 });
    const ok = run('--pages', 'good.html');
    assert.equal(ok.status, 0, ok.stdout + ok.stderr);
    assert.match(ok.stdout, /PASS +good +en +light +440x956/);
    const fail = run('--pages', 'small-button.html');
    assert.equal(fail.status, 1);
    assert.match(fail.stdout, /FAIL +small-button/);
    assert.match(fail.stdout, /- touch-targets:/);
    const none = run('--pages', 'good.html', '--only', 'nothing');
    assert.equal(none.status, 2);
    assert.match(none.stderr, /unknown page id nothing/);
    for (const bad of ['abc', '-5', '1.5']) {
      const q = run('--pages', 'good.html', '--quiet', bad);
      assert.equal(q.status, 2, `--quiet ${bad}`);
      assert.match(q.stderr, /non-negative integer/);
    }
    const mixed = run('--pages', 'good.html,overflow.html', '--only', 'good,typo');
    assert.equal(mixed.status, 2, 'an unknown id is an error even when another id matches');
    assert.match(mixed.stderr, /unknown page id typo/);
  });
});
