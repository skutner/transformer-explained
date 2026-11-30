#!/usr/bin/env node
// Measures tiny-GPT training speed inside a real browser module Web Worker
// (headless Chrome), using docs/dev/bench.html. Compare with tools/bench-engine.mjs (Node).
//
//   node tools/bench-browser.mjs [--seconds 15] [--configs "64x2,48x2,32x2"] [--arch modern]

import { startServer } from './serve.mjs';
import { launchChrome, CdpClient } from './lib/cdp.mjs';

const argv = process.argv.slice(2);
const arg = (k, d) => { const i = argv.indexOf('--' + k); return i >= 0 ? argv[i + 1] : d; };
const seconds = Number(arg('seconds', 15));
const arch = arg('arch', 'modern');
const configs = arg('configs', '32x2,48x2,64x2,96x2,64x3').split(',').map((s) => s.split('x').map(Number));

const server = await startServer({ port: 0 });
const chrome = await launchChrome();
const client = await CdpClient.connect(chrome.wsUrl);
const rows = [];
try {
  for (const [d, layers] of configs) {
    const page = await client.newPage();
    await page.send('Page.enable');
    await page.send('Runtime.enable');
    const url = `${server.url}dev/bench.html?auto=1&arch=${arch}&d=${d}&layers=${layers}&heads=4&ctx=64&batch=16&seconds=${seconds}`;
    await page.send('Page.navigate', { url });
    const deadline = Date.now() + (seconds + 60) * 1000;
    let res = null;
    while (Date.now() < deadline) {
      res = await page.evaluate('window.__bench || null').catch(() => null);
      if (res) break;
      await new Promise((r) => setTimeout(r, 500));
    }
    await page.close();
    if (!res) throw new Error(`no result for d${d} L${layers}`);
    if (!res.ok) throw new Error(`worker failed for d${d} L${layers}: ${res.error}`);
    rows.push({ arch, d, layers, params: res.params, stepsPerSec: +res.stepsPerSec.toFixed(2), steps: res.steps, val: +res.val.toFixed(3) });
    console.log(JSON.stringify(rows[rows.length - 1]));
  }
  console.table(rows);
} finally {
  await client.close();
  await chrome.close();
  await server.close();
}
