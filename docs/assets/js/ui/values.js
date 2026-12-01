// The one mechanism for engine-computed numbers in prose. Text never hand-types a number that the engine produces:
// (Only <span> elements are filled.)
//   <p>The score is <span data-value="score"></span> and the vector is <span data-value="q"></span>.</p>
// A widget runs the engine with a fixed seed and then calls
//   fillValues(chapterElement, { score: 0.8123, q: [0.12, -0.4, 0.07, 0.3] });
// Numbers use formatNumber (a minus sign is "−"); arrays become a compact vector "[0.12, −0.40, 0.07, …]"; strings
// are used as they are. A span with no value shows an em dash, gets the class "missing" and logs console.warn.
// In a Romanian block, <span data-value="n" data-de></span> caractere gets " de" after the number when Romanian needs it
// ("23 de caractere", "19 caractere"; see needsDe in words.js), so a changed value never breaks the grammar.

import { formatNumber } from './util.js';
import { needsDe } from './words.js';

const warned = new Set();

function vectorString(arr, { maxItems, digits }) {
  const items = Array.from(arr).slice(0, maxItems).map((v) => (typeof v === 'number' ? fixed(v, digits) : String(v)));
  return `[${items.join(', ')}${arr.length > maxItems ? ', …' : ''}]`;
}

function fixed(v, digits) {
  if (!Number.isFinite(v)) return formatNumber(v);
  return v.toFixed(digits).replace('-', '−');
}

/**
 * fillValues(root, values, { format, maxItems = 3, digits = 2 }) -> string[] (keys that were missing)
 * `format(value, key)` replaces the default number formatting (for scalars and for each vector element).
 */
export function fillValues(root, values, { format, maxItems = 3, digits = 2 } = {}) {
  const missing = [];
  for (const el of root.querySelectorAll('span[data-value]')) {
    const key = el.dataset.value;
    const v = values ? values[key] : undefined;
    const have = v !== undefined && v !== null;
    el.classList.toggle('missing', !have);
    if (!have) {
      el.textContent = '—';
      missing.push(key);
      if (!warned.has(key)) { warned.add(key); console.warn(`fillValues: no value for data-value="${key}"`); }
      continue;
    }
    if (typeof v === 'string') el.textContent = v;
    else if (typeof v === 'number') el.textContent = format ? format(v, key) : formatNumber(v);
    else if (Array.isArray(v) || ArrayBuffer.isView(v)) {
      el.textContent = format
        ? `[${Array.from(v).slice(0, maxItems).map((x) => format(x, key)).join(', ')}${v.length > maxItems ? ', …' : ''}]`
        : vectorString(v, { maxItems, digits });
    } else el.textContent = String(v);
    if (el.hasAttribute('data-de') && el.closest('[lang]')?.getAttribute('lang') === 'ro' && needsDe(el.textContent)) el.textContent += ' de';
  }
  return missing;
}
