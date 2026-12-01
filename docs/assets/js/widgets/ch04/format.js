// Small text helpers shared by the chapter 4 widgets and prose values.

import { joinList } from '../../ui/i18n.js';

/** A token piece for display: the space that belongs to a token is shown as "␣" (DEVELOPMENT.md section 8). */
export function pieceLabel(piece) {
  const s = String(piece).replace(/\n/g, '↵');
  return s.startsWith(' ') ? `␣${s.slice(1)}` : s;
}

/** Two-decimals number with the typographic minus. */
export function fx(v, digits = 2) {
  if (!Number.isFinite(v)) return '–';
  const s = Math.abs(v).toFixed(digits);
  return v < 0 && Number(s) !== 0 ? `−${s}` : s;
}

/** Head name: layer 0, head 2 -> "L0H2" (counting starts at 0). */
export const headName = (layer, head) => `L${layer}H${head}`;

/** "A", "A and B", "A, B and C" in the current language (build it again when the language changes). */
export const joinAnd = (items) => joinList(items, 'and');
