// Tokenizers: one id per character, and byte-pair encoding (BPE).

// ---------------------------------------------------------------------------
// Characters
// ---------------------------------------------------------------------------

export class CharTokenizer {
  /** chars: array of single characters; the id of a character is its index. */
  constructor(chars) {
    this.vocab = chars.slice();
    this.index = new Map(this.vocab.map((ch, i) => [ch, i]));
    this.vocabSize = this.vocab.length;
  }

  /** One id per distinct character of the text, in code point order. */
  static fromText(text) {
    const chars = Array.from(new Set(Array.from(text)));
    chars.sort((a, b) => a.codePointAt(0) - b.codePointAt(0));
    return new CharTokenizer(chars);
  }

  /** Characters that are not in the vocabulary are skipped. */
  encode(text) {
    const ids = [];
    for (const ch of text) {
      const id = this.index.get(ch);
      if (id !== undefined) ids.push(id);
    }
    return Int32Array.from(ids);
  }

  decode(ids) {
    let out = '';
    for (const id of ids) out += this.vocab[id];
    return out;
  }

  toJSON() {
    return { type: 'char', chars: this.vocab };
  }

  static fromJSON(json) {
    const obj = typeof json === 'string' ? JSON.parse(json) : json;
    return new CharTokenizer(obj.chars);
  }
}

// ---------------------------------------------------------------------------
// Byte-pair encoding
// ---------------------------------------------------------------------------
//
// Training starts from single symbols (the 256 bytes of the UTF-8 text, or
// single characters) and repeats: count how often each neighbouring pair of
// tokens occurs, pick the most frequent pair, and give it a new id. Pairs are
// counted inside "words" only: the text is first cut into pieces such as
// " cat", "," or "  " (a word keeps the space in front of it), so no merge
// ever crosses a word boundary.
//
// Tie rule (so training is deterministic): when two pairs are equally
// frequent, the pair with the smaller (first id, second id) wins.

export const PIECE = /\p{L}+| \p{L}+|\p{N}+| \p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
const PAIR_KEY = 65536; // pair (a, b) is counted under the number a * PAIR_KEY + b

const utf8Encoder = new TextEncoder();
const utf8Decoder = new TextDecoder('utf-8', { ignoreBOM: true }); // keep a leading U+FEFF: it is a character of the text
const strictDecoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });

function bytesToDisplay(bytes) {
  try {
    return strictDecoder.decode(bytes);
  } catch {
    // A piece that cuts a multi-byte character in half cannot be shown as text.
    return Array.from(bytes, (b) => (b < 128 ? String.fromCharCode(b) : `<0x${b.toString(16).toUpperCase()}>`)).join('');
  }
}

// Replace every non-overlapping occurrence of (a, b) in ids, left to right.
function mergePair(ids, a, b, newId) {
  const out = [];
  for (let i = 0; i < ids.length; i++) {
    if (i + 1 < ids.length && ids[i] === a && ids[i + 1] === b) {
      out.push(newId);
      i++;
    } else {
      out.push(ids[i]);
    }
  }
  return out;
}

export class BPETokenizer {
  /**
   * @param {{byteLevel: boolean, chars?: string[], merges: Array<{pair: number[], newId: number, count?: number}>}} spec
   */
  constructor({ byteLevel, chars = [], merges }) {
    this.byteLevel = byteLevel;
    this.chars = chars.slice(); // base symbols when not byte-level
    this.merges = merges.map((m) => ({ pair: m.pair.slice(), newId: m.newId, count: m.count }));
    // pieces[id] = the bytes (byte-level) or the string (character-level) of token id.
    this.pieces = [];
    if (byteLevel) for (let b = 0; b < 256; b++) this.pieces.push(Uint8Array.of(b));
    else for (const ch of this.chars) this.pieces.push(ch);
    this.baseSize = this.pieces.length;
    this.rank = new Map(); // pair key -> index in merges (earlier = applied first)
    this.merges.forEach((m, index) => {
      const [a, b] = m.pair;
      if (m.newId !== this.pieces.length) throw new Error('BPETokenizer: merge ids must be consecutive');
      this.rank.set(a * PAIR_KEY + b, index);
      this.pieces.push(this._join(this.pieces[a], this.pieces[b]));
    });
    /** Printable form of every token (partial UTF-8 bytes show as <0xNN>). */
    this.vocab = this.pieces.map((p) => (this.byteLevel ? bytesToDisplay(p) : p));
    this.vocabSize = this.pieces.length;
    this.charIndex = new Map(this.chars.map((ch, i) => [ch, i]));
    this._wordCache = new Map();
  }

  _join(a, b) {
    if (!this.byteLevel) return a + b;
    const out = new Uint8Array(a.length + b.length);
    out.set(a);
    out.set(b, a.length);
    return out;
  }

  /**
   * Learn numMerges merges from the text.
   * @param {string} text
   * @param {number} numMerges
   * @param {{byteLevel?: boolean, onMerge?: (merge: object) => void}} [options]
   *   onMerge gets each merge as it is learned: { pair, newId, count, step,
   *   left, right, token } where left/right/token are printable strings.
   */
  static train(text, numMerges, { byteLevel = true, onMerge } = {}) {
    // 1. Count the distinct pieces ("words") of the text.
    const wordCounts = new Map();
    for (const piece of text.match(PIECE) || []) wordCounts.set(piece, (wordCounts.get(piece) || 0) + 1);

    // 2. Base symbols.
    let chars = [];
    if (!byteLevel) {
      chars = Array.from(new Set(Array.from(text)));
      chars.sort((a, b) => a.codePointAt(0) - b.codePointAt(0));
    }
    const charIndex = new Map(chars.map((ch, i) => [ch, i]));
    const words = [];
    for (const [piece, count] of wordCounts) {
      const ids = byteLevel ? Array.from(utf8Encoder.encode(piece)) : Array.from(piece, (ch) => charIndex.get(ch));
      words.push({ ids, count });
    }

    // 3. Repeatedly merge the most frequent pair.
    const merges = [];
    const probe = new BPETokenizer({ byteLevel, chars, merges: [] });
    let nextId = probe.baseSize;
    for (let step = 0; step < numMerges; step++) {
      const pairCounts = new Map();
      for (const word of words) {
        for (let i = 0; i + 1 < word.ids.length; i++) {
          const key = word.ids[i] * PAIR_KEY + word.ids[i + 1];
          pairCounts.set(key, (pairCounts.get(key) || 0) + word.count);
        }
      }
      let bestKey = -1, bestCount = 0;
      for (const [key, count] of pairCounts) {
        if (count > bestCount || (count === bestCount && key < bestKey)) { bestKey = key; bestCount = count; }
      }
      if (bestCount === 0) break; // nothing left to merge
      const a = Math.floor(bestKey / PAIR_KEY), b = bestKey % PAIR_KEY;
      const merge = { pair: [a, b], newId: nextId, count: bestCount };
      for (const word of words) word.ids = mergePair(word.ids, a, b, nextId);
      merges.push(merge);
      nextId++;
      if (onMerge) {
        const soFar = new BPETokenizer({ byteLevel, chars, merges });
        onMerge({ ...merge, step, left: soFar.vocab[a], right: soFar.vocab[b], token: soFar.vocab[merge.newId] });
      }
    }
    return new BPETokenizer({ byteLevel, chars, merges });
  }

  // Token ids of one piece of text, merges applied in the order they were learned.
  _encodePiece(piece) {
    const cached = this._wordCache.get(piece);
    if (cached) return cached;
    let ids = this.byteLevel
      ? Array.from(utf8Encoder.encode(piece))
      : Array.from(piece).filter((ch) => this.charIndex.has(ch)).map((ch) => this.charIndex.get(ch));
    while (ids.length > 1) {
      // Find the neighbouring pair that was merged earliest in training.
      let bestRank = Infinity, bestAt = -1;
      for (let i = 0; i + 1 < ids.length; i++) {
        const rank = this.rank.get(ids[i] * PAIR_KEY + ids[i + 1]);
        if (rank !== undefined && rank < bestRank) { bestRank = rank; bestAt = i; }
      }
      if (bestAt < 0) break;
      const merge = this.merges[bestRank];
      ids = mergePair(ids, merge.pair[0], merge.pair[1], merge.newId);
    }
    this._wordCache.set(piece, ids);
    return ids;
  }

  /** Text -> Int32Array of token ids (character-level BPE skips unknown characters). */
  encode(text) {
    const ids = [];
    for (const piece of text.match(PIECE) || []) for (const id of this._encodePiece(piece)) ids.push(id);
    return Int32Array.from(ids);
  }

  /** Token ids -> text. */
  decode(ids) {
    if (!this.byteLevel) {
      let out = '';
      for (const id of ids) out += this.pieces[id];
      return out;
    }
    let total = 0;
    for (const id of ids) total += this.pieces[id].length;
    const bytes = new Uint8Array(total);
    let at = 0;
    for (const id of ids) { bytes.set(this.pieces[id], at); at += this.pieces[id].length; }
    return utf8Decoder.decode(bytes);
  }

  /** The tokens of a text as printable strings (handy for showing colours). */
  tokenize(text) {
    return Array.from(this.encode(text), (id) => this.vocab[id]);
  }

  toJSON() {
    return { type: 'bpe', byteLevel: this.byteLevel, chars: this.chars, merges: this.merges };
  }

  static fromJSON(json) {
    const obj = typeof json === 'string' ? JSON.parse(json) : json;
    return new BPETokenizer({ byteLevel: obj.byteLevel, chars: obj.chars, merges: obj.merges });
  }
}
