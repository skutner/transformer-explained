// Number formatting for the chapter 10 widgets and prose. DOM-free.

/** A number with the typographic minus. "−0.00" is shown as "0.00". */
export function fx(v, digits = 2) {
  if (!Number.isFinite(v)) return '–';
  const s = Math.abs(v).toFixed(digits);
  return v < 0 && Number(s) !== 0 ? `−${s}` : s;
}

/** Like fx, but trailing zeros are dropped: 2.50 -> 2.5, −3.00 -> −3. */
export function fxTrim(v, digits = 2) {
  const s = fx(v, digits);
  return s.includes('.') ? s.replace(/0+$/, '').replace(/\.$/, '') : s;
}

const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };

/** 0.000032 -> "3.2×10⁻⁵". Zero is "0". */
export function sci(v, digits = 1) {
  if (!Number.isFinite(v)) return '–';
  if (v === 0) return '0';
  const [m, e] = Math.abs(v).toExponential(digits).split('e');
  const exp = String(Number(e)).split('').map((c) => SUP[c]).join('');
  return `${v < 0 ? '−' : ''}${m}×10${exp}`;
}

/** A number in plain notation when that is short and in powers of ten when it is very small or large. */
export function nice(v, digits = 3) {
  if (!Number.isFinite(v)) return '–';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e-3 && a < 1e4) return fx(v, a >= 100 ? 1 : digits);
  return sci(v, 1);
}

export const maxAbsDiff = (a, b) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};
