// A small made-up text of simple English and Romanian sentences, generated from
// a few templates. The site's demo model is trained on it (tools/train-demo-model.mjs),
// and the playground offers it as a built-in training text.
//
// It has deliberate, easy-to-learn habits, so the pages can show a model that
// has clearly learned something: cats usually sit on the mat and drink milk,
// dogs like bones and rugs, mice eat cheese, birds eat seeds. The pages say so
// openly: these are patterns of this little text, not facts about the world.
//
// Deterministic: the same seed always gives the same text, in Node and browsers.

import { makeRng } from '../engine/rng.js';

function pick(rng, arr) { return arr[rng.int(arr.length)]; }
function weighted(rng, pairs) {
  let total = 0;
  for (const [, w] of pairs) total += w;
  let r = rng.next() * total;
  for (const [v, w] of pairs) { r -= w; if (r < 0) return v; }
  return pairs[pairs.length - 1][0];
}

// ---------- English ----------
const EN = {
  animals: ['cat', 'dog', 'bird', 'fox', 'mouse', 'horse', 'duck'],
  people: ['boy', 'girl', 'man', 'woman', 'child', 'teacher'],
  surfaces: ['mat', 'rug', 'bed', 'chair', 'sofa', 'floor', 'table', 'box', 'roof', 'wall'],
  restVerbs: ['sat', 'slept', 'lay', 'stood'],
  places: ['park', 'house', 'river', 'school', 'garden', 'market', 'forest'],
  moveVerbs: ['ran', 'walked', 'went'],
  adjectives: ['small', 'big', 'happy', 'tired', 'hungry', 'quiet', 'old', 'fast'],
  things: ['book', 'letter', 'story', 'poem'],
  readVerbs: ['read', 'wrote', 'liked'],
  favouriteSurface: { cat: 'mat', dog: 'rug', bird: 'roof', mouse: 'box' },
  food: { cat: 'milk', dog: 'bone', mouse: 'cheese', bird: 'seeds', fox: 'apple', horse: 'apple', duck: 'bread' },
};

function enSentence(rng) {
  const kind = weighted(rng, [['rest', 5], ['move', 2], ['eat', 2], ['read', 1], ['is', 1]]);
  if (kind === 'rest') {
    const a = weighted(rng, [['cat', 4], ...EN.animals.filter((x) => x !== 'cat').map((x) => [x, 1])]);
    const fav = EN.favouriteSurface[a];
    const s = fav && rng.next() < 0.75 ? fav : pick(rng, EN.surfaces);
    const v = a === 'cat' && rng.next() < 0.6 ? 'sat' : pick(rng, EN.restVerbs);
    return `The ${a} ${v} on the ${s}.`;
  }
  if (kind === 'move') {
    const who = rng.next() < 0.5 ? pick(rng, EN.animals) : pick(rng, EN.people);
    return `The ${who} ${pick(rng, EN.moveVerbs)} to the ${pick(rng, EN.places)}.`;
  }
  if (kind === 'eat') {
    const a = pick(rng, EN.animals);
    const food = rng.next() < 0.8 ? EN.food[a] : pick(rng, Object.values(EN.food));
    const verb = food === 'milk' ? 'drank' : 'ate';
    return `The ${a} ${verb} the ${food}.`;
  }
  if (kind === 'read') {
    return `The ${pick(rng, EN.people)} ${pick(rng, EN.readVerbs)} a ${pick(rng, EN.things)}.`;
  }
  const who = rng.next() < 0.6 ? pick(rng, EN.animals) : pick(rng, EN.people);
  return `The ${who} is ${pick(rng, EN.adjectives)}.`;
}

// ---------- Romanian ----------
// Nouns carry their definite article as a suffix (pisica = the cat), and
// adjectives agree in gender (m/f), so each noun records its gender.
const RO = {
  animals: [
    { w: 'Pisica', g: 'f', key: 'cat' }, { w: 'Câinele', g: 'm', key: 'dog' },
    { w: 'Pasărea', g: 'f', key: 'bird' }, { w: 'Vulpea', g: 'f', key: 'fox' },
    { w: 'Șoarecele', g: 'm', key: 'mouse' }, { w: 'Calul', g: 'm', key: 'horse' },
    { w: 'Rața', g: 'f', key: 'duck' },
  ],
  people: [
    { w: 'Băiatul', g: 'm' }, { w: 'Fata', g: 'f' }, { w: 'Omul', g: 'm' },
    { w: 'Femeia', g: 'f' }, { w: 'Copilul', g: 'm' }, { w: 'Profesorul', g: 'm' },
  ],
  // After "pe" (on) Romanian uses the noun without an article.
  surfaces: ['covor', 'pat', 'scaun', 'canapea', 'podea', 'masă', 'cutie', 'acoperiș', 'zid'],
  restVerbs: ['stă', 'doarme'],
  places: ['parc', 'râu', 'școală', 'grădină', 'piață', 'pădure'],
  moveVerbs: ['merge', 'aleargă', 'fuge'],
  adjectives: [['mic', 'mică'], ['mare', 'mare'], ['fericit', 'fericită'], ['obosit', 'obosită'],
    ['flămând', 'flămândă'], ['liniștit', 'liniștită'], ['bătrân', 'bătrână'], ['rapid', 'rapidă']],
  things: ['o carte', 'o scrisoare', 'o poveste', 'o poezie'],
  readVerbs: ['citește', 'scrie'],
  favouriteSurface: { cat: 'covor', dog: 'pat', bird: 'acoperiș', mouse: 'cutie' },
  food: { cat: 'lapte', dog: 'un os', mouse: 'brânză', bird: 'semințe', fox: 'un măr', horse: 'un măr', duck: 'pâine' },
};

function roSentence(rng) {
  const kind = weighted(rng, [['rest', 5], ['move', 2], ['eat', 2], ['read', 1], ['is', 1]]);
  if (kind === 'rest') {
    const a = weighted(rng, [[RO.animals[0], 4], ...RO.animals.slice(1).map((x) => [x, 1])]);
    const fav = RO.favouriteSurface[a.key];
    const s = fav && rng.next() < 0.75 ? fav : pick(rng, RO.surfaces);
    const v = a.key === 'cat' && rng.next() < 0.6 ? 'stă' : pick(rng, RO.restVerbs);
    return `${a.w} ${v} pe ${s}.`;
  }
  if (kind === 'move') {
    const who = rng.next() < 0.5 ? pick(rng, RO.animals) : pick(rng, RO.people);
    return `${who.w} ${pick(rng, RO.moveVerbs)} la ${pick(rng, RO.places)}.`;
  }
  if (kind === 'eat') {
    const a = pick(rng, RO.animals);
    const food = rng.next() < 0.8 ? RO.food[a.key] : pick(rng, Object.values(RO.food));
    const verb = food === 'lapte' ? 'bea' : 'mănâncă';
    return `${a.w} ${verb} ${food}.`;
  }
  if (kind === 'read') {
    return `${pick(rng, RO.people).w} ${pick(rng, RO.readVerbs)} ${pick(rng, RO.things)}.`;
  }
  const who = rng.next() < 0.6 ? pick(rng, RO.animals) : pick(rng, RO.people);
  const [m, f] = pick(rng, RO.adjectives);
  return `${who.w} este ${who.g === 'f' ? f : m}.`;
}

/**
 * Generate the corpus: one sentence per line.
 * @param {{sentences?: number, seed?: number, languages?: ('en'|'ro')[]}} opts
 */
export function generateCorpus({ sentences = 20000, seed = 2026, languages = ['en', 'ro'] } = {}) {
  const rng = makeRng(seed);
  const lines = [];
  for (let i = 0; i < sentences; i++) {
    const lang = languages[rng.int(languages.length)];
    lines.push(lang === 'ro' ? roSentence(rng) : enSentence(rng));
  }
  return lines.join('\n') + '\n';
}

/** Small structured texts for the playground (names, additions). */
export function generateAdditions({ count = 20000, max = 50, seed = 7 } = {}) {
  const rng = makeRng(seed);
  const lines = [];
  for (let i = 0; i < count; i++) {
    const a = rng.int(max), b = rng.int(max);
    lines.push(`${a}+${b}=${a + b}`);
  }
  return lines.join('\n') + '\n';
}
