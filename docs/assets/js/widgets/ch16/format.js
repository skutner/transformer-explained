// Number formatting for the chapter 16 widgets and prose. DOM-free.

/** 1234567 -> "1,234,567" (rounded to a whole number; the minus sign is "−"). */
export function fmtInt(v) {
  const r = Math.round(v);
  const s = String(Math.abs(r)).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  return r < 0 ? `−${s}` : s;
}

/** Gigabytes (decimal: 1 GB = 10^9 bytes) with about three significant digits: 120, 31.4, 16.6, 1.88, 0.469. */
export function fmtGB(v) {
  if (v >= 100) return fmtInt(v);
  if (v >= 10) return v.toFixed(1);
  if (v >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

/** Small numbers in scientific form: 1.2e-7 (a "×10" form is not needed in widget text). */
export function sci(v) {
  if (v === 0) return '0';
  return v.toExponential(1).replace('e-', 'e−').replace('e+', 'e');
}

/** Bytes in the unit people read: decimal MB or GB, with about three significant digits. */
export function sizeText(bytes) {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(bytes >= 1e11 ? 0 : 1)} GB`;
  return `${(bytes / 1e6).toFixed(bytes >= 1e8 ? 0 : 1)} MB`;
}
