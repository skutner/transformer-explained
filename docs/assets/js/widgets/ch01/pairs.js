// Pair counting for the BPE trainer widget, and the helpers that make tokens readable.
//
// BPETokenizer.train() reports only the winning pair of each step (onMerge). The widget also shows the
// runners-up, so it counts every pair itself, the same way the engine does: the text is cut into pieces
// (a word keeps the space in front of it), each distinct piece is encoded with the merges learned so far,
// and the neighbouring pairs inside each piece are counted once per occurrence of the piece.
// Ties go to the pair with the smaller (first id, second id). The test in the page check compares the top
// pair of every step with the engine's own merge record.

// PIECE is the pattern BPETokenizer.train() cuts the text into pieces with.
import { BPETokenizer, PIECE } from '../../engine/index.js';
const PAIR_KEY = 65536;

/** Distinct pieces of the text with how often each occurs: Map(piece -> count). */
export function pieceCounts(text) {
  const counts = new Map();
  for (const piece of text.match(PIECE) || []) counts.set(piece, (counts.get(piece) || 0) + 1);
  return counts;
}

/** The tokenizer after the first k merges of a training run. `merges` are the records from onMerge. */
export function tokenizerAt(merges, k) {
  return new BPETokenizer({ byteLevel: true, merges: merges.slice(0, k).map((m) => ({ pair: m.pair, newId: m.newId, count: m.count })) });
}

/**
 * Every adjacent pair of tokens after k merges, sorted by count (largest first), then by smaller ids.
 * Returns [{ a, b, count, left, right }] where left/right are printable token strings.
 */
export function pairCountsAt(pieces, tok) {
  const counts = new Map();
  for (const [piece, n] of pieces) {
    const ids = tok.encode(piece);
    for (let i = 0; i + 1 < ids.length; i++) {
      const key = ids[i] * PAIR_KEY + ids[i + 1];
      counts.set(key, (counts.get(key) || 0) + n);
    }
  }
  const out = [];
  for (const [key, count] of counts) {
    const a = Math.floor(key / PAIR_KEY), b = key % PAIR_KEY;
    out.push({ a, b, key, count, left: tok.vocab[a], right: tok.vocab[b] });
  }
  out.sort((x, y) => y.count - x.count || x.key - y.key);
  return out;
}

/** Printable form of a token: a space becomes ␣, a line break ↵, a tab →. */
export function show(token) {
  return String(token).replace(/ /g, '␣').replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/\r/g, '⏎');
}

const utf8 = new TextEncoder();
export const byteCount = (text) => utf8.encode(text).length;
export const hex = (b) => b.toString(16).toUpperCase().padStart(2, '0');
