// Site map. DOM-free, so Node tools can import it.
// A chapter is switched from 'planned' to 'ready' only when its page exists and passes the checks.

export const HOME = {
  id: 'home',
  file: 'index.html',
  title: { en: 'Home', ro: 'Acasă' },
  status: 'ready',
};

export const PARTS = [
  { n: 1, numeral: 'I', title: { en: 'From text to numbers', ro: 'De la text la numere' } },
  { n: 2, numeral: 'II', title: { en: 'The forward pass', ro: 'Trecerea înainte' } },
  { n: 3, numeral: 'III', title: { en: 'Learning', ro: 'Învățarea' } },
  { n: 4, numeral: 'IV', title: { en: 'Generating text', ro: 'Generarea textului' } },
  { n: 5, numeral: 'V', title: { en: 'Training at scale', ro: 'Antrenarea la scară mare' } },
  { n: 6, numeral: 'VI', title: { en: 'After pretraining', ro: 'După preantrenare' } },
];

// Chapters whose pages exist and pass the checks. The coordinator adds an id
// here when a chapter is done; every other chapter shows as "coming soon".
export const READY = new Set(['ch01', 'ch02', 'ch03', 'ch04', 'ch05', 'ch06', 'ch07', 'ch08', 'ch09', 'ch10', 'ch11', 'ch12', 'ch13', 'ch14', 'ch15', 'ch16', 'ch17']);

const c = (num, part, slug, en, ro) => ({
  id: 'ch' + String(num).padStart(2, '0'),
  num,
  file: `chapters/${String(num).padStart(2, '0')}-${slug}.html`,
  part,
  title: { en, ro },
  status: READY.has('ch' + String(num).padStart(2, '0')) ? 'ready' : 'planned',
});

export const CHAPTERS = [
  c(1, 1, 'tokenization', 'Tokenization', 'Tokenizarea'),
  c(2, 1, 'embeddings', 'Embeddings', 'Embedding-urile'),
  c(3, 2, 'attention', 'Attention', 'Atenția'),
  c(4, 2, 'multi-head-gqa', 'Multi-head and grouped-query attention', 'Atenția cu mai multe capete și cu interogări grupate'),
  c(5, 2, 'position', 'Position', 'Poziția'),
  c(6, 2, 'mlp', 'The MLP block', 'Blocul MLP'),
  c(7, 2, 'residuals-normalization', 'Residuals and normalization', 'Conexiuni reziduale și normalizare'),
  c(8, 2, 'whole-model', 'The whole model', 'Modelul întreg'),
  c(9, 3, 'loss', 'Loss', 'Pierderea'),
  c(10, 3, 'backward-pass', 'The backward pass', 'Trecerea înapoi'),
  c(11, 3, 'optimizer', 'The optimizer and the update', 'Optimizatorul și actualizarea'),
  c(12, 3, 'training-loop', 'The training loop', 'Bucla de antrenare'),
  c(13, 4, 'sampling', 'Sampling', 'Eșantionarea'),
  c(14, 4, 'kv-cache', 'The KV cache', 'Cache-ul KV'),
  c(15, 4, 'faster-smaller', 'Faster and smaller', 'Mai rapid și mai mic'),
  c(16, 5, 'scale', 'Training at scale', 'Antrenarea la scară mare'),
  c(17, 6, 'chat-models', 'Making a chat model', 'Cum se face un model de chat'),
];

export const PLAYGROUNDS = [
  { id: 'toy', file: 'playground/toy.html', title: { en: 'Toy step-through', ro: 'Modelul-jucărie, pas cu pas' }, status: 'ready' },
  { id: 'gpt', file: 'playground/gpt.html', title: { en: 'Tiny GPT', ro: 'GPT în miniatură' }, status: 'ready' },
];

// Never linked from the site; the checker includes them with --include-dev.
export const DEV_PAGES = [{ id: 'dev-components', file: 'dev/components.html' }];

/** Every page that can be read, in reading order. */
export const READING_ORDER = [HOME, ...CHAPTERS, ...PLAYGROUNDS];

export function findPage(id) {
  return READING_ORDER.find((p) => p.id === id) || DEV_PAGES.find((p) => p.id === id) || null;
}
