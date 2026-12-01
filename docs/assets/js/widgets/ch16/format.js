// Number formatting for the chapter 16 widgets and prose. DOM-free.

import { fmtInt, groupDigits } from '../../ui/util.js';

/** fmtInt(1232000) -> "1 232 000" (rounded; the minus sign is "−"; digits grouped by narrow spaces from 5 digits on; see ui/util.js). */
export { fmtInt };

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
  if (bytes >= 1e9) return `${groupDigits((bytes / 1e9).toFixed(bytes >= 1e11 ? 0 : 1))} GB`;
  return `${groupDigits((bytes / 1e6).toFixed(bytes >= 1e8 ? 0 : 1))} MB`;
}
