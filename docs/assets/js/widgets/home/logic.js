// Pure logic for the Home page widgets (no DOM, so Node can test it):
// text -> tokens, vectors and next-token bars, and the numbers the prose quotes.

import { nextToken, embeddingRows } from '../../model/inspect.js';
import { fmtInt } from '../../ui/util.js';

export const DEFAULT_TEXT = 'The cat sat on the';
export const TOP_K = 8;
export const MAX_CHARS = 200;   // longest text the box accepts (a text grows past this only by adding tokens)
const KEEP_CHARS = 400;         // longer running text is cut from the front (the model reads at most 32 tokens)
const NEWLINE_MARK = '↵';

/**
 * A token as the page shows it: { dots, text }. Each leading space becomes ␣, a new line becomes ↵,
 * and other control characters are written as <0x..> so that no chip looks empty.
 */
export function displayPiece(piece) {
  let dots = 0;
  while (dots < piece.length && piece[dots] === ' ') dots++;
  let text = piece.slice(dots);
  text = text.replace(/\n/g, NEWLINE_MARK).replace(/[\u0000-\u001f\u007f]/g, (c) => `<0x${c.charCodeAt(0).toString(16).toUpperCase().padStart(2, '0')}>`);
  return { dots, text };
}

/** Plain-string form of displayPiece, for labels and announcements. */
export function pieceLabel(piece) {
  const { dots, text } = displayPiece(piece);
  return '␣'.repeat(dots) + text;
}

/** "75.7%", "0.3%", "<0.1%", ">99.9%". */
export function fmtPercent(p) {
  if (p < 0.001) return '<0.1%';
  if (p > 0.9995) return '>99.9%';
  return `${(p * 100).toFixed(1)}%`;
}

/** Heat levels 0..6 for a vector: 3 is gray (near zero), 0 strongest negative, 6 strongest positive. */
export function heatLevels(values, scale) {
  const s = scale > 0 ? scale : 1;
  return Array.from(values, (v) => Math.max(0, Math.min(6, Math.round(3 + (3 * v) / s))));
}

/** CSS background for a one-row heat strip (hard color stops, one per number; equal neighbours merge). */
export function heatGradient(levels) {
  const n = levels.length;
  const stops = [];
  let i = 0;
  while (i < n) {
    let j = i;
    while (j < n && levels[j] === levels[i]) j++;
    stops.push(`var(--div-${levels[i]}) ${((i / n) * 100).toFixed(3)}% ${((j / n) * 100).toFixed(3)}%`);
    i = j;
  }
  return `linear-gradient(to right, ${stops.join(', ')})`;
}

/** The top rows of a distribution plus one row for everything else. */
export function barRows(top, vocabSize) {
  const rows = top.map((t, i) => ({ id: t.id, token: t.token, p: t.p, kind: i === 0 ? 'top' : 'next' }));
  const rest = Math.max(0, 1 - rows.reduce((s, r) => s + r.p, 0));
  rows.push({ id: -1, token: null, p: rest, kind: 'rest', count: vocabSize - top.length });
  return rows;
}

/**
 * Everything the pipeline shows for one text.
 * Returns { empty: true } when the text has no tokens, otherwise
 * { ids, pieces, total, truncated, vectors, scale, top, rows }.
 */
const scaleCache = new WeakMap();
/** One color scale for the whole embedding table (99th percentile of |w|), so a token's strip never changes with the text. */
export function heatScale(model) {
  if (!scaleCache.has(model)) {
    const abs = Float64Array.from(model.wte.weight.data, Math.abs).sort();
    scaleCache.set(model, abs[Math.floor(0.99 * (abs.length - 1))] || 1);
  }
  return scaleCache.get(model);
}

export function analyze(model, tokenizer, text) {
  const total = tokenizer.encode(text).length;
  if (total === 0) return { empty: true };
  const r = nextToken(model, tokenizer, text, { k: TOP_K });
  const vectors = embeddingRows(model, r.ids);
  return {
    empty: false,
    ids: Array.from(r.ids),
    pieces: r.pieces,
    total,
    truncated: total > r.ids.length,
    vectors,
    scale: heatScale(model),
    top: r.top,
    rows: barRows(r.top, model.config.vocabSize),
  };
}

/** The text with one more token at the end. Long running text is cut from the front. */
export function appendToken(tokenizer, text, id) {
  const ids = Array.from(tokenizer.encode(text));
  ids.push(id);
  const out = tokenizer.decode(Int32Array.from(ids));
  return out.length > KEEP_CHARS ? out.slice(out.length - KEEP_CHARS) : out;
}

/** The loss for a correct token that got probability p: −ln p. */
export const lossOf = (p) => -Math.log(p);

const pct0 = (p) => `${Math.round(p * 100)}%`;
const thousands = fmtInt;

/** Every engine number the Home prose quotes, as strings for fillValues. All come from the model and the fixed example text. */
export function proseValues(model, tokenizer) {
  const cfg = model.config;
  const r = nextToken(model, tokenizer, DEFAULT_TEXT, { k: TOP_K });
  const mat = r.top.find((t) => t.token === ' mat') || r.top[0];
  const lowP = 0.01;
  return {
    'home-params': thousands(Math.round(model.paramCount() / 1000) * 1000),
    'home-vocab': thousands(cfg.vocabSize),
    'home-dmodel': String(cfg.dModel),
    'home-layers': String(cfg.nLayers),
    'home-ctx': String(cfg.contextLength),
    'home-topk': String(TOP_K),
    'home-p-mat': pct0(mat.p),
    'home-p-mat1': `${(mat.p * 100).toFixed(1)}%`,
    'home-loss-mat': lossOf(mat.p).toFixed(2),
    'home-p-low': pct0(lowP),
    'home-loss-low': lossOf(lowP).toFixed(1),
  };
}
