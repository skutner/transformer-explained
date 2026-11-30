#!/usr/bin/env node
// Render docs/icons/icon.svg to icon-180.png (opaque, apple-touch-icon),
// icon-192.png and icon-512.png with headless Chrome.
//
//   node tools/make-icons.mjs [--src docs/icons/icon.svg] [--out docs/icons] [--bg #ffffff]
//
// The 180 px icon gets an opaque background (iOS fills transparency with
// black). Colour: --bg, else background_color from docs/manifest.webmanifest,
// else white. The 192 and 512 icons keep the SVG's own transparency.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { CdpClient, launchChrome, pngSize } from './lib/cdp.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const DOCS = resolve(here, '..', 'docs');

export const ICONS = [
  { name: 'icon-180.png', size: 180, opaque: true },
  { name: 'icon-192.png', size: 192, opaque: false },
  { name: 'icon-512.png', size: 512, opaque: false },
];

function parseHex(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex || '') || /^#?([0-9a-f]{3})$/i.exec(hex || '');
  if (!m) return null;
  let h = m[1];
  if (h.length === 3) h = [...h].map((c) => c + c).join('');
  return { r: parseInt(h.slice(0, 2), 16), g: parseInt(h.slice(2, 4), 16), b: parseInt(h.slice(4, 6), 16) };
}

function defaultBackground() {
  try {
    const mf = JSON.parse(readFileSync(join(DOCS, 'manifest.webmanifest'), 'utf8'));
    return mf.background_color || '#ffffff';
  } catch { return '#ffffff'; }
}

/** Render the SVG text at each size; returns [{name, png: Buffer}]. */
export async function renderIcons({ svgText, bg }) {
  const color = parseHex(bg);
  if (!color) throw new Error(`bad background colour "${bg}" (use #rrggbb)`);
  const chrome = await launchChrome();
  let client;
  try {
    client = await CdpClient.connect(chrome.wsUrl);
    const out = [];
    for (const icon of ICONS) {
      const page = await client.newPage();
      try {
        await page.send('Page.enable');
        await page.send('Emulation.setDeviceMetricsOverride', { width: icon.size, height: icon.size, deviceScaleFactor: 1, mobile: false });
        await page.send('Emulation.setDefaultBackgroundColorOverride', {
          color: icon.opaque ? { ...color, a: 1 } : { r: 0, g: 0, b: 0, a: 0 },
        });
        // The SVG is inlined as an <img> data URL, because a data: page cannot load file:// resources.
        const svgUrl = `data:image/svg+xml;base64,${Buffer.from(svgText).toString('base64')}`;
        const doc = `<!doctype html><meta charset="utf-8"><style>html,body{margin:0;width:${icon.size}px;height:${icon.size}px;overflow:hidden}` +
          `img{display:block;width:${icon.size}px;height:${icon.size}px}</style><img alt="" src="${svgUrl}">`;
        const loaded = page.waitFor('Page.loadEventFired', { timeoutMs: 20000 });
        loaded.catch(() => {});
        await page.send('Page.navigate', { url: `data:text/html;base64,${Buffer.from(doc).toString('base64')}` });
        await loaded;
        const ok = await page.evaluate('new Promise((r) => { const i = document.images[0]; i.decode().then(() => r(i.naturalWidth > 0), () => r(false)); })');
        if (!ok) throw new Error('Chrome could not decode the SVG');
        const shot = await page.send('Page.captureScreenshot', {
          format: 'png', fromSurface: true, clip: { x: 0, y: 0, width: icon.size, height: icon.size, scale: 1 },
        });
        const png = Buffer.from(shot.data, 'base64');
        const { width, height } = pngSize(png);
        if (width !== icon.size || height !== icon.size) throw new Error(`${icon.name}: rendered ${width}x${height}, expected ${icon.size}`);
        out.push({ name: icon.name, png });
      } finally { await page.close(); }
    }
    return out;
  } finally {
    if (client) await client.close();
    await chrome.close();
  }
}

function parseArgs(argv) {
  const o = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const val = () => { if (i + 1 >= argv.length) throw new Error(`${a} needs a value`); return argv[++i]; };
    if (a === '--src') o.src = resolve(val());
    else if (a === '--out') o.out = resolve(val());
    else if (a === '--bg') o.bg = val();
    else if (a === '-h' || a === '--help') o.help = true;
    else throw new Error(`unknown argument ${a}`);
  }
  return o;
}

async function main() {
  let o;
  try { o = parseArgs(process.argv.slice(2)); } catch (e) {
    console.error(e.message);
    process.exit(2);
  }
  if (o.help) {
    console.log('Usage: node tools/make-icons.mjs [--src docs/icons/icon.svg] [--out docs/icons] [--bg #rrggbb]');
    return;
  }
  const src = o.src || join(DOCS, 'icons', 'icon.svg');
  const out = o.out || join(DOCS, 'icons');
  if (!existsSync(src)) {
    console.error(`make-icons: source SVG not found: ${src}\nWrite docs/icons/icon.svg first (or pass --src), then run this again. Nothing was written.`);
    process.exit(1);
  }
  const svgText = readFileSync(src, 'utf8');
  if (!/<svg[\s>]/.test(svgText)) {
    console.error(`make-icons: ${src} does not look like an SVG. Nothing was written.`);
    process.exit(1);
  }
  const bg = o.bg || defaultBackground();
  let icons;
  try { icons = await renderIcons({ svgText, bg }); } catch (e) {
    console.error(`make-icons: ${e.message}`);
    process.exit(1);
  }
  mkdirSync(out, { recursive: true });
  for (const { name, png } of icons) {
    writeFileSync(join(out, name), png);
    console.log(`wrote ${join(out, name)} (${png.length} bytes)`);
  }
  console.log(`opaque background for icon-180.png: ${bg}`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
