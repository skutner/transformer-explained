// Tests for docs/assets/js/ui/tex2mathml.js
//   node --test test/tex2mathml.test.mjs
// Regenerate the stored expected outputs after an intended change:
//   node test/tex2mathml.test.mjs --update      (or  UPDATE_FIXTURES=1 node --test ...)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync, existsSync, mkdirSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { texToMathML } from '../docs/assets/js/ui/tex2mathml.js';

const here = dirname(fileURLToPath(import.meta.url));
const FIX = join(here, 'fixtures', 'tex');
const EXPECTED = join(FIX, 'expected');
const corpus = JSON.parse(readFileSync(join(FIX, 'corpus.json'), 'utf8'));
const UPDATE = process.argv.includes('--update') || process.env.UPDATE_FIXTURES === '1';

const MATHML_TAGS = new Set([
  'math', 'mrow', 'mi', 'mn', 'mo', 'mfrac', 'msqrt', 'mroot', 'msub', 'msup', 'msubsup', 'munder',
  'mover', 'munderover', 'mtext', 'mspace', 'mtable', 'mtr', 'mtd', 'merror',
]);

// One tag per line, indented by depth, so fixtures are readable and diffs are small.
function pretty(xml) {
  const parts = xml.replace(/></g, '>\n<').split('\n');
  let depth = 0;
  const out = [];
  for (const p of parts) {
    const closing = /^<\//.test(p);
    const selfClosing = /\/>$/.test(p);
    const leaf = /^<([a-z]+)[^>]*>[^<]*<\/\1>$/.test(p);
    if (closing) depth--;
    out.push('  '.repeat(Math.max(depth, 0)) + p);
    if (!closing && !selfClosing && !leaf && /^<[a-z]/.test(p)) depth++;
  }
  return out.join('\n') + '\n';
}

// Tiny well-formedness checker: balanced tags, quoted attributes, only the
// three predefined entities, only MathML tag names, a single <math> root.
function checkWellFormed(xml) {
  const stack = [];
  const tagRe = /<(\/?)([A-Za-z][A-Za-z0-9]*)((?:\s+[A-Za-z:][\w:.-]*="[^"<]*")*)\s*(\/?)>/y;
  let i = 0, roots = 0;
  while (i < xml.length) {
    if (xml[i] === '<') {
      tagRe.lastIndex = i;
      const m = tagRe.exec(xml);
      if (!m) return `bad tag at ${i}: ${xml.slice(i, i + 30)}`;
      const [whole, close, name, , selfClose] = m;
      if (!MATHML_TAGS.has(name)) return `unknown element <${name}>`;
      if (close) {
        if (stack.pop() !== name) return `mismatched </${name}> at ${i}`;
      } else {
        if (!stack.length) roots++;
        if (!selfClose) stack.push(name);
      }
      i += whole.length;
    } else {
      const next = xml.indexOf('<', i);
      const text = xml.slice(i, next < 0 ? xml.length : next);
      if (/>/.test(text)) return `raw > in text: ${text}`;
      if (/&(?!(amp|lt|gt);)/.test(text)) return `bad entity in text: ${text}`;
      if (!stack.length) return `text outside root: ${text}`;
      i += text.length;
    }
  }
  if (stack.length) return `unclosed <${stack.at(-1)}>`;
  if (roots !== 1) return `expected one root, found ${roots}`;
  return null;
}

if (UPDATE) {
  mkdirSync(EXPECTED, { recursive: true });
  for (const f of readdirSync(EXPECTED)) if (f.endsWith('.mml')) writeFileSync(join(EXPECTED, f), '');
  for (const e of corpus) {
    writeFileSync(join(EXPECTED, `${e.id}.mml`), pretty(texToMathML(e.tex, { display: e.display })));
  }
  console.log(`updated ${corpus.length} fixtures in ${EXPECTED}`);
}

test('corpus has at least 40 unique expressions', () => {
  assert.ok(corpus.length >= 40, `only ${corpus.length}`);
  assert.equal(new Set(corpus.map((e) => e.id)).size, corpus.length, 'duplicate ids');
});

for (const e of corpus) {
  test(`corpus ${e.id}: matches stored output and is well-formed`, () => {
    const actual = texToMathML(e.tex, { display: e.display });
    assert.equal(checkWellFormed(actual), null, actual);
    const file = join(EXPECTED, `${e.id}.mml`);
    assert.ok(existsSync(file), `missing fixture ${file}; run with --update`);
    assert.equal(pretty(actual), readFileSync(file, 'utf8'));
  });
}

test('no stale fixture files', () => {
  const ids = new Set(corpus.map((e) => `${e.id}.mml`));
  const stale = readdirSync(EXPECTED).filter((f) => f.endsWith('.mml') && !ids.has(f));
  assert.deepEqual(stale, []);
});

test('display flag sets display attribute', () => {
  assert.match(texToMathML('x', { display: true }), /^<math xmlns="http:\/\/www\.w3\.org\/1998\/Math\/MathML" display="block">/);
  assert.match(texToMathML('x', { display: false }), /display="inline"/);
  assert.match(texToMathML('x'), /display="inline"/);
  assert.ok(texToMathML('x').endsWith('</math>'));
});

test('sum limits: munderover in display, msubsup inline', () => {
  assert.match(texToMathML('\\sum_{i=1}^{n} x_i', { display: true }), /<munderover><mo[^>]*>∑<\/mo>/);
  assert.match(texToMathML('\\sum_{i=1}^{n} x_i', { display: false }), /<msubsup><mo[^>]*>∑<\/mo>/);
  assert.match(texToMathML('\\sum_i x_i', { display: true }), /<munder><mo[^>]*>∑<\/mo>/);
  assert.match(texToMathML('\\int_0^1 f', { display: true }), /<msubsup><mo[^>]*>∫<\/mo>/);
});

test('identifiers: multi-letter runs are separate mi, numbers are mn', () => {
  assert.equal(texToMathML('xy'), '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mi>x</mi><mi>y</mi></math>');
  assert.match(texToMathML('3.14'), /<mn>3\.14<\/mn>/);
  assert.match(texToMathML('\\mathrm{softmax}'), /<mi>softmax<\/mi>/);
  assert.match(texToMathML('\\mathbb{R}'), /<mi>ℝ<\/mi>/);
});

test('unary minus gets the prefix form, binary minus does not', () => {
  assert.match(texToMathML('-x'), /<mo form="prefix">−<\/mo>/);
  assert.match(texToMathML('a=-x'), /<mo form="prefix">−<\/mo>/);
  assert.doesNotMatch(texToMathML('a-x'), /form="prefix"/);
});

test('left/right produce stretchy fences; \\left. omits one side', () => {
  const x = texToMathML('\\left(\\frac{a}{b}\\right)');
  assert.match(x, /<mo fence="true" stretchy="true" form="prefix">\(<\/mo>/);
  assert.match(x, /<mo fence="true" stretchy="true" form="postfix">\)<\/mo>/);
  const y = texToMathML('\\left. a \\right|');
  assert.doesNotMatch(y, /form="prefix"/);
  assert.match(y, /form="postfix">\|<\/mo>/);
});

test('unknown commands become merror and never throw', () => {
  assert.match(texToMathML('\\nope'), /<merror><mtext>\\nope<\/mtext><\/merror>/);
  for (const bad of ['\\', '{', '}', '^', '_', '\\frac', '\\frac{', '\\left', '\\right)', '&', '\\\\',
    '\\begin{bmatrix} a', '\\end{x}', '\\sqrt[', 'x^^2', '\\text{abc', '\\begin{nope} a \\end{nope}', '']) {
    let out;
    assert.doesNotThrow(() => { out = texToMathML(bad); }, bad);
    assert.equal(checkWellFormed(out), null, `${JSON.stringify(bad)} -> ${out}`);
  }
  assert.match(texToMathML('\\begin{nope} a \\end{nope}'), /<merror><mtext>\\begin\{nope\}<\/mtext>/);
});

test('non-string and deeply nested input do not throw', () => {
  assert.doesNotThrow(() => texToMathML(undefined));
  assert.doesNotThrow(() => texToMathML(null));
  const deep = '{'.repeat(5000) + 'x' + '}'.repeat(5000);
  let out;
  assert.doesNotThrow(() => { out = texToMathML(deep); });
  assert.equal(checkWellFormed(out), null);
});

test('text is escaped', () => {
  const out = texToMathML('a<b>c \\& \\text{x < y & z}');
  assert.equal(checkWellFormed(out), null);
  assert.match(out, /<mtext>x &lt; y &amp; z<\/mtext>/);
  assert.match(texToMathML('\\<'), /<merror><mtext>\\&lt;<\/mtext><\/merror>/);
});

test('matrix environments: cells, rows, delimiters', () => {
  const b = texToMathML('\\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}');
  assert.equal((b.match(/<mtr>/g) || []).length, 2);
  assert.equal((b.match(/<mtd/g) || []).length, 4);
  assert.match(b, />\[<\/mo>/);
  assert.match(b, />\]<\/mo>/);
  const p = texToMathML('\\begin{pmatrix} 1 \\\\ 2 \\\\ \\end{pmatrix}');
  assert.equal((p.match(/<mtr>/g) || []).length, 2, 'trailing \\\\ must not add a row');
  const c = texToMathML('\\begin{cases} 1 & x \\\\ 0 & y \\end{cases}');
  assert.match(c, />\{<\/mo>/);
  assert.doesNotMatch(c, />\}<\/mo>/);
  assert.doesNotMatch(texToMathML('\\begin{matrix} 1 \\end{matrix}'), /fence/);
});

test('named operators get a thin space only before an operand', () => {
  assert.match(texToMathML('\\log p'), /<mi>log<\/mi><mspace width="0.1667em"\/><mi>p<\/mi>/);
  assert.doesNotMatch(texToMathML('\\log(p)'), /<mspace/);
  assert.doesNotMatch(texToMathML('\\log\\left(p\\right)'), /<mspace/);
});

test('primes and scripts combine', () => {
  assert.match(texToMathML("x'"), /<msup><mi>x<\/mi><mo>′<\/mo><\/msup>/);
  assert.match(texToMathML("x'^2"), /<msup><mi>x<\/mi><mrow><mo>′<\/mo><mn>2<\/mn><\/mrow><\/msup>/);
  assert.match(texToMathML('x_i^2'), /<msubsup><mi>x<\/mi><mi>i<\/mi><mn>2<\/mn><\/msubsup>/);
  assert.match(texToMathML('x^2_i'), /<msubsup><mi>x<\/mi><mi>i<\/mi><mn>2<\/mn><\/msubsup>/);
});

if (UPDATE) console.log('fixtures regenerated; review the diff before committing');
