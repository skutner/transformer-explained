import { strict as assert } from 'node:assert';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { pngSize } from '../tools/lib/cdp.mjs';

const TOOL = fileURLToPath(new URL('../tools/make-icons.mjs', import.meta.url));
const SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><circle cx="50" cy="50" r="30" fill="#c33"/></svg>';

// PNG colour type lives at byte 25 of the file: 2 = RGB (no alpha), 6 = RGBA.
const colourType = (buf) => buf[25];

test('make-icons renders 180/192/512 PNGs, opaque only for the 180', () => {
  const dir = mkdtempSync(join(tmpdir(), 'tx-icons-'));
  try {
    const src = join(dir, 'icon.svg');
    writeFileSync(src, SVG);
    const out = join(dir, 'out');
    const r = spawnSync(process.execPath, [TOOL, '--src', src, '--out', out, '--bg', '#102030'], { encoding: 'utf8', timeout: 60000 });
    assert.equal(r.status, 0, r.stderr + r.stdout);
    for (const size of [180, 192, 512]) {
      const png = readFileSync(join(out, `icon-${size}.png`));
      assert.deepEqual(pngSize(png), { width: size, height: size });
      assert.equal(colourType(png), size === 180 ? 2 : 6, `icon-${size} colour type`);
    }
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('make-icons exits with a clear message and writes nothing when the SVG is missing', () => {
  const dir = mkdtempSync(join(tmpdir(), 'tx-icons-'));
  try {
    const out = join(dir, 'out');
    const r = spawnSync(process.execPath, [TOOL, '--src', join(dir, 'missing.svg'), '--out', out], { encoding: 'utf8', timeout: 30000 });
    assert.equal(r.status, 1);
    assert.match(r.stderr, /source SVG not found/);
    assert.equal(existsSync(out), false);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
