#!/usr/bin/env node
// Turns the downloaded public-domain sources into the plain-text training files
// the playground loads. Run once after downloading (see docs/assets/data/SOURCES.md):
//
//   node tools/prepare-texts.mjs --shakespeare <path/to/input.txt> --creanga <path/to/page.wiki>
//
// The inputs are read as data only; nothing in them is executed.

import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const outDir = join(root, 'docs', 'assets', 'data');

function arg(name) {
  const i = process.argv.indexOf(name);
  return i > 0 ? process.argv[i + 1] : undefined;
}

// Wikitext → plain text, for the small set of markup the Creangă page uses.
export function wikitextToPlain(src) {
  let s = src.replace(/\r\n/g, '\n');
  // Templates, possibly spanning lines: {{...}} (not nested on this page; loop to be safe).
  for (let prev = ''; prev !== s; ) { prev = s; s = s.replace(/\{\{[^{}]*\}\}/g, ''); }
  s = s.replace(/<ref[^>]*>[\s\S]*?<\/ref>/g, '');      // footnotes
  s = s.replace(/<references\s*\/>/g, '');
  s = s.replace(/\[\[(?:Categorie|Category):[^\]]*\]\]/g, ''); // category links
  s = s.replace(/\[\[[^\]|]*\|([^\]]*)\]\]/g, '$1');       // [[target|label]] → label
  s = s.replace(/\[\[([^\]]*)\]\]/g, '$1');                // [[target]] → target
  s = s.replace(/'''?/g, '');                              // bold / italic quotes
  s = s.replace(/^==+\s*Note\s*==+\s*$/gm, '');            // empty notes heading
  s = s.replace(/^==+\s*([^=]+?)\s*==+\s*$/gm, '$1.');     // part headings "I" → "I."
  s = s.replace(/^:+\s*/gm, '');                           // indentation colons
  // Romanian: use the correct comma-below letters instead of the old cedilla forms.
  s = s.replace(/ş/g, 'ș').replace(/Ş/g, 'Ș').replace(/ţ/g, 'ț').replace(/Ţ/g, 'Ț');
  s = s.replace(/[ \t]+$/gm, '').replace(/\n{3,}/g, '\n\n').trim() + '\n';
  return s;
}

function sha256(buf) { return createHash('sha256').update(buf).digest('hex'); }

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const sp = arg('--shakespeare');
  const cr = arg('--creanga');
  if (!sp && !cr) {
    console.error('usage: node tools/prepare-texts.mjs --shakespeare <input.txt> --creanga <page.wiki>');
    process.exit(2);
  }
  if (sp) {
    const buf = readFileSync(sp);
    const text = buf.toString('utf8');
    if (!/^[\x09\x0a\x0d\x20-\x7e]*$/.test(text)) throw new Error('Shakespeare file is not plain ASCII text');
    writeFileSync(join(outDir, 'en-shakespeare.txt'), text);
    console.log(`en-shakespeare.txt  ${buf.length} bytes  source sha256 ${sha256(buf)}`);
  }
  if (cr) {
    const buf = readFileSync(cr);
    const plain = wikitextToPlain(buf.toString('utf8'));
    if (/[{}<>[\]|]/.test(plain)) throw new Error('markup left in the Creangă text: ' + plain.match(/.{0,40}[{}<>[\]|].{0,40}/)[0]);
    writeFileSync(join(outDir, 'ro-creanga.txt'), plain);
    console.log(`ro-creanga.txt  ${Buffer.byteLength(plain)} bytes  source sha256 ${sha256(buf)}`);
  }
}
