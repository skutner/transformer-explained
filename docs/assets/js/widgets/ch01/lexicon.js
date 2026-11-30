// The three ways of cutting text that the chapter compares, all built from the demo model's own training text:
//   characters  - one id per character that occurs in that text
//   words       - one id per word (or number, or punctuation mark) that occurs in that text
//   bpe         - the demo model's byte-level BPE tokenizer (576 tokens)
// A character or word the lists have never seen becomes the placeholder <unk> (id 0), the way a fixed list must
// handle it. The byte-level BPE has no unknowns: every text is made of bytes.
// Everything here is computed from the real tokenizers; the page never types these numbers.

import { CharTokenizer } from '../../engine/index.js';
import { generateCorpus } from '../../model/corpus.js';

export const UNK = '<unk>';
const WORD = /\p{L}+|\p{N}+|[^\s\p{L}\p{N}]/gu; // a word, a run of digits, or one punctuation mark

const utf8 = new TextEncoder();

/** Split text into words for the word-level tokenizer. */
export const splitWords = (text) => text.match(WORD) || [];

/** manifest.meta.settings.corpus tells how the demo model's training text was generated. */
export function buildLexicon({ tokenizer: bpe, manifest }) {
  const corpus = generateCorpus(manifest.meta?.settings?.corpus || {});
  const chars = CharTokenizer.fromText(corpus);
  const wordList = [...new Set(splitWords(corpus))].sort();
  const wordIndex = new Map(wordList.map((w, i) => [w, i + 1]));
  return {
    bpe,
    chars,
    wordList,
    corpusChars: Array.from(corpus).length,
    vocabSizes: { chars: chars.vocabSize + 1, words: wordList.length + 1, bpe: bpe.vocabSize },
    /** [{ text, id, unk }] one per character. Ids are 1..n, and 0 is <unk>. */
    encodeChars(text) {
      return Array.from(text, (ch) => {
        const i = chars.index.get(ch);
        return i === undefined ? { text: UNK, id: 0, unk: true, shown: ch } : { text: ch, id: i + 1, unk: false };
      });
    },
    /** [{ text, id, unk }] one per word. */
    encodeWords(text) {
      return splitWords(text).map((w) => {
        const id = wordIndex.get(w);
        return id === undefined ? { text: UNK, id: 0, unk: true, shown: w } : { text: w, id, unk: false };
      });
    },
    /** [{ text, id, bytes }] one per BPE token (bytes: the UTF-8 bytes the token stands for). */
    encodeBpe(text) {
      return Array.from(bpe.encode(text), (id) => ({ text: bpe.vocab[id], id, bytes: Array.from(bpe.pieces[id]) }));
    },
  };
}

/** UTF-8 bytes of each character of the text: [{ ch, bytes }]. */
export function byteCards(text) {
  return Array.from(text, (ch) => ({ ch, bytes: Array.from(utf8.encode(ch)) }));
}
