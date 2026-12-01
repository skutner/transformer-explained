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

const SCALE = {
  thousand: { en: ['thousand', 'thousand'], ro: ['mie', 'mii'] },
  million: { en: ['million', 'million'], ro: ['milion', 'milioane'] },
  billion: { en: ['billion', 'billion'], ro: ['miliard', 'miliarde'] },
  trillion: { en: ['trillion', 'trillion'], ro: ['trilion', 'trilioane'] },
};

/**
 * A number with a scale word, as prose writes it: bigNumber('400', 'million') -> "400 million" (ro: "400 de milioane"),
 * bigNumber('1.4', 'trillion') -> "1.4 trillion" (ro: "1.4 trilioane"), bigNumber('1', 'billion') -> ro "1 miliard".
 * `n` is the already formatted number. Romanian puts "de" after whole numbers whose last two digits are 0 or 20 to 99.
 */
export function bigNumber(n, unit, lang = 'en') {
  const words = SCALE[unit];
  if (!words) throw new Error(`bigNumber: unknown unit ${unit}`);
  const s = String(n);
  if (lang !== 'ro') return `${s} ${words.en[0]}`;
  const plain = s.replace(/[\s\u202F]/g, '');
  if (plain === '1') return `1 ${words.ro[0]}`;
  const whole = /^\d+$/.test(plain) ? Number(plain) : null;
  const de = whole !== null && whole >= 20 && (whole % 100 === 0 || whole % 100 >= 20);
  return `${s} ${de ? 'de ' : ''}${words.ro[1]}`;
}

