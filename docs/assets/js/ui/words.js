// Words that computed prose values need (lists, large numbers), in both languages. DOM-free, so chapter cores that
// Node tests import can use it; in the page, i18n.js re-exports joinList and bigNumber with the current language.
// Widgets must build such values with these helpers and build them again in their onLangChange listener: a value
// computed once keeps the language it was made in.

const WORDS = {
  en: { and: 'and', or: 'or' },
  ro: { and: 'și', or: 'sau' },
};

/** joinList(['a', 'b', 'c']) -> "a, b and c" (ro: "a, b și c"); word is 'and' or 'or'. */
export function joinList(items, word = 'and', lang = 'en') {
  const list = Array.from(items, String);
  if (list.length < 2) return list.join('');
  const w = (WORDS[lang] || WORDS.en)[word] || word;
  return `${list.slice(0, -1).join(', ')} ${w} ${list[list.length - 1]}`;
}

/**
 * Romanian puts "de" between a count and its noun when the whole number ends in 00 or 20 to 99 ("23 de caractere",
 * "100 de tokenuri", but "19 caractere", "101 caractere", "1.5 milioane"). needsDe("1\u202F232") -> true.
 */
export function needsDe(value) {
  const plain = String(value).replace(/[\s\u00A0\u202F\u2009]/g, '');
  if (!/^\d+$/.test(plain)) return false;
  const n = Number(plain);
  return n >= 20 && (n % 100 === 0 || n % 100 >= 20);
}

const SCALE = {
  thousand: { en: ['thousand', 'thousand'], ro: ['mie', 'mii'] },
  million: { en: ['million', 'million'], ro: ['milion', 'milioane'] },
  billion: { en: ['billion', 'billion'], ro: ['miliard', 'miliarde'] },
  // Romanian counts in the long scale: a trilion is 10^18, so the English trillion (10^12) is „mii de miliarde”.
  trillion: { en: ['trillion', 'trillion'], ro: ['mie de miliarde', 'mii de miliarde'] },
};

/**
 * A number with a scale word, as prose writes it: bigNumber('400', 'million') -> "400 million" (ro: "400 de milioane"),
 * bigNumber('1.4', 'trillion') -> "1.4 trillion" (ro: "1.4 mii de miliarde"), bigNumber('1', 'billion') -> ro "1 miliard".
 * `n` is the already formatted number. Romanian puts "de" after whole numbers whose last two digits are 0 or 20 to 99.
 */
export function bigNumber(n, unit, lang = 'en') {
  const words = SCALE[unit];
  if (!words) throw new Error(`bigNumber: unknown unit ${unit}`);
  const s = String(n);
  if (lang !== 'ro') return `${s} ${words.en[0]}`;
  if (s.replace(/[\s\u202F]/g, '') === '1') return `1 ${words.ro[0]}`;
  return `${s} ${needsDe(s) ? 'de ' : ''}${words.ro[1]}`;
}

