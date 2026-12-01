// Number formatting shared by the widgets and the prose values: 3 significant digits, a real minus sign.

const minus = (s) => s.replace('-', '−');
const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };

/** 1.38 × 10⁷ */
export const sci = (v, d = 3) => {
  const [m, e] = v.toExponential(d - 1).split('e');
  const exp = String(Number(e)).split('').map((c) => SUP[c]).join('');
  return `${minus(m.replace(/\.?0+$/, ''))} × 10${exp}`;
};

/** 3 significant digits, no trailing zeros, real minus sign: 0.0952, −0.905, 12.4; powers of ten beyond 10⁵ and below 10⁻⁴ */
export const sig = (v, d = 3) => {
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-4) return sci(v, d);
  return minus(String(Number(v.toPrecision(d))));
};
