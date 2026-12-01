// tools/check-webkit.mjs without WebKit: CLI parsing and the guards that run before Playwright is loaded.
import { strict as assert } from 'node:assert';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { describe, test } from 'node:test';
import { parseCli, runWebkit } from '../tools/check-webkit.mjs';

const CLI = fileURLToPath(new URL('../tools/check-webkit.mjs', import.meta.url));

describe('tools/check-webkit.mjs', () => {
  test('parseCli reads the options', () => {
    const o = parseCli(['local', '--only', 'ch01,home', '--lang', 'ro', '--sizes', 'phone', '--no-screens', '--no-page-check', '--quiet', '0']);
    assert.deepEqual(o, { base: 'local', only: ['ch01', 'home'], lang: 'ro', sizes: ['phone'], noScreens: true, noPageCheck: true, quiet: 0 });
  });
  test('parseCli rejects an unknown option, a missing value, a bad --quiet and a missing or second base URL', () => {
    assert.throws(() => parseCli(['local', '--nope']), /unknown option --nope/);
    assert.throws(() => parseCli(['local', '--lang']), /--lang needs a value/);
    assert.throws(() => parseCli(['local', '--quiet', 'x']), /--quiet needs milliseconds/);
    assert.throws(() => parseCli([]), /give one base URL/);
    assert.throws(() => parseCli(['a', 'b']), /give one base URL/);
  });
  test('an empty --sizes is an error, not a run of zero rows (checked before Playwright is needed)', async () => {
    assert.deepEqual(parseCli(['local', '--sizes', ',']).sizes, []);
    await assert.rejects(runWebkit({ base: 'local', sizes: [] }), /--sizes is empty/);
    await assert.rejects(runWebkit({ base: 'local', sizes: ['tablet'] }), /unknown size "tablet"/);
  });
  test('the CLI exits 2 with a message for an empty --sizes and for a bad option', () => {
    const empty = spawnSync(process.execPath, [CLI, 'local', '--sizes', ','], { encoding: 'utf8', timeout: 30000 });
    assert.equal(empty.status, 2);
    assert.match(empty.stderr, /check-webkit: --sizes is empty/);
    const bad = spawnSync(process.execPath, [CLI, 'local', '--bogus'], { encoding: 'utf8', timeout: 30000 });
    assert.equal(bad.status, 2);
    assert.match(bad.stderr, /unknown option --bogus/);
  });
});
