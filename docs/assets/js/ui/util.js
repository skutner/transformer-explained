// Small DOM, color and observer helpers shared by the UI modules.

let uidCounter = 0;
export const uid = (prefix = 'te') => `${prefix}-${++uidCounter}`;

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

/** Build an HTML element. attrs: class, text, dataset, style (object), on* handlers, aria-*, others as attributes. */
export function h(tag, attrs, ...children) {
  const node = document.createElement(tag);
  applyAttrs(node, attrs);
  appendChildren(node, children);
  return node;
}

export function applyAttrs(node, attrs) {
  if (!attrs) return node;
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') node.setAttribute('class', Array.isArray(v) ? v.filter(Boolean).join(' ') : v);
    else if (k === 'text') node.textContent = v;
    else if (k === 'dataset') Object.assign(node.dataset, v);
    else if (k === 'style' && typeof v === 'object') {
      for (const [p, val] of Object.entries(v)) {
        if (p.startsWith('--')) node.style.setProperty(p, val);
        else node.style[p] = val;
      }
    } else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2).toLowerCase(), v);
    else node.setAttribute(k, v === true ? '' : String(v));
  }
  return node;
}

export function appendChildren(node, children) {
  for (const c of children.flat(Infinity)) {
    if (c == null || c === false) continue;
    node.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return node;
}

export function cssVar(name, el = document.documentElement) {
  return getComputedStyle(el).getPropertyValue(name).trim();
}

/** Calls fn when the color scheme changes (canvases must redraw). Returns an unsubscribe function. */
export function onThemeChange(fn) {
  const mq = window.matchMedia('(prefers-color-scheme: dark)');
  mq.addEventListener('change', fn);
  return () => mq.removeEventListener('change', fn);
}

/** ResizeObserver wrapper: calls fn(width, height) now and on every change. Returns a stop function. */
export function onResize(el, fn) {
  let last = '';
  let frame = 0;
  let stopped = false;
  // fn usually redraws el, which can change its size again; running it in the next frame (not inside the
  // observer callback) avoids "ResizeObserver loop completed with undelivered notifications" (Safari reports it as an error).
  const run = () => {
    frame = 0;
    if (stopped) return;
    const r = el.getBoundingClientRect();
    const key = `${Math.round(r.width)}x${Math.round(r.height)}`;
    if (key === last) return;
    last = key;
    fn(r.width, r.height);
  };
  const ro = new ResizeObserver(() => { if (!frame) frame = requestAnimationFrame(run); });
  ro.observe(el);
  return () => { stopped = true; if (frame) cancelAnimationFrame(frame); ro.disconnect(); };
}

/** Calls fn when devicePixelRatio changes (zooming, moving a window between screens). */
export function onDprChange(fn) {
  let stopped = false;
  let mq;
  const handler = () => {
    if (stopped) return;
    fn();
    arm();
  };
  const arm = () => {
    mq?.removeEventListener('change', handler);
    mq = window.matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
    mq.addEventListener('change', handler);
  };
  arm();
  return () => { stopped = true; mq?.removeEventListener('change', handler); };
}

export const isCoarse = () => window.matchMedia('(pointer: coarse), (any-pointer: coarse)').matches;
export const prefersReducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

export function layoutName() {
  return window.matchMedia('(min-width: 1100px)').matches ? 'desktop'
    : window.matchMedia('(min-width: 700px)').matches ? 'tablet' : 'phone';
}

/** Trap Tab inside `root` while it is open. Returns a release function. */
export function trapFocus(root) {
  const sel = 'a[href], button:not([disabled]), input:not([disabled]), select, textarea, [tabindex]:not([tabindex="-1"])';
  const onKey = (e) => {
    if (e.key !== 'Tab') return;
    const items = [...root.querySelectorAll(sel)].filter((n) => n.offsetParent !== null || n === document.activeElement);
    if (!items.length) { e.preventDefault(); return; }
    const first = items[0];
    const last = items[items.length - 1];
    if (e.shiftKey && (document.activeElement === first || !root.contains(document.activeElement))) {
      e.preventDefault(); last.focus();
    } else if (!e.shiftKey && (document.activeElement === last || !root.contains(document.activeElement))) {
      e.preventDefault(); first.focus();
    }
  };
  document.addEventListener('keydown', onKey, true);
  return () => document.removeEventListener('keydown', onKey, true);
}

// ---------- Color math for canvases (hex colors only) ----------

export function parseHex(hex) {
  let s = hex.trim().replace(/^#/, '');
  if (s.length === 3) s = s.split('').map((c) => c + c).join('');
  const n = parseInt(s.slice(0, 6), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
const toLin = (c) => { c /= 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
const fromLin = (c) => { c = clamp(c, 0, 1); return Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055)); };
export function toOklab([r, g, b]) {
  const R = toLin(r), G = toLin(g), B = toLin(b);
  const l = Math.cbrt(0.4122214708 * R + 0.5363325363 * G + 0.0514459929 * B);
  const m = Math.cbrt(0.2119034982 * R + 0.6806995451 * G + 0.1073969566 * B);
  const s = Math.cbrt(0.0883024619 * R + 0.2817188376 * G + 0.6299787005 * B);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}
export function fromOklab([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    fromLin(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
    fromLin(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
    fromLin(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s),
  ];
}
/** Builds a function t in [0,1] -> [r,g,b] that interpolates in OKLab across the given hex stops. */
export function makeRamp(hexStops) {
  const labs = hexStops.map((hx) => toOklab(parseHex(hx)));
  const n = labs.length - 1;
  return (t) => {
    t = clamp(t, 0, 1) * n;
    const i = Math.min(n - 1, Math.floor(t));
    const f = t - i;
    const A = labs[i], B = labs[i + 1];
    return fromOklab([A[0] + (B[0] - A[0]) * f, A[1] + (B[1] - A[1]) * f, A[2] + (B[2] - A[2]) * f]);
  };
}
const relLum = ([r, g, b]) => 0.2126 * toLin(r) + 0.7152 * toLin(g) + 0.0722 * toLin(b);
export const contrastRatio = (a, b) => {
  const [hi, lo] = [relLum(a), relLum(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
};
export const rgbCss = ([r, g, b], a = 1) => (a === 1 ? `rgb(${r} ${g} ${b})` : `rgb(${r} ${g} ${b} / ${a})`);

/** Ticks on round numbers: returns {ticks, min, max} covering [lo, hi]. */
export function niceTicks(lo, hi, count = 5) {
  if (!isFinite(lo) || !isFinite(hi)) return { ticks: [0, 1], min: 0, max: 1 };
  if (lo === hi) { lo -= 1; hi += 1; }
  const span = hi - lo;
  const raw = span / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const min = Math.floor(lo / step) * step;
  const max = Math.ceil(hi / step) * step;
  const ticks = [];
  for (let v = min; v <= max + step * 1e-6; v += step) ticks.push(+v.toPrecision(12));
  return { ticks, min, max, step };
}

// Numbers are written the same way in both languages (DEVELOPMENT.md section 8): a decimal point, the minus sign
// "−", and for whole parts of 5 or more digits a narrow no-break space (U+202F) every three digits, so 12 345 and
// 1 232 000 but 2048 and 2017. Nothing about a number changes when the language changes.
export const NNBSP = '\u202F';

/** Groups the digits of a string's whole part: "1232000.5" -> "1 232 000.5" (5 or more digits only). */
export function groupDigits(str) {
  return String(str).replace(/\d+/, (whole) => (whole.length >= 5 ? whole.replace(/\B(?=(\d{3})+$)/g, NNBSP) : whole));
}

/** A whole number, rounded: fmtInt(83410) -> "83 410", fmtInt(-2606) -> "−2606". */
export function fmtInt(v) {
  if (v == null || Number.isNaN(v)) return '–';
  if (!Number.isFinite(v)) return v > 0 ? '∞' : '−∞';
  const r = Math.round(Math.abs(v)); // halves away from zero, as toFixed does: −2.5 -> "−3"
  return (v < 0 && r !== 0 ? '−' : '') + groupDigits(String(r));
}

/** v.toFixed(digits) with the site's minus sign and digit grouping: fmtFixed(-12345.678, 1) -> "−12 345.7". */
export function fmtFixed(v, digits = 2) {
  if (v == null || Number.isNaN(v)) return '–';
  if (!Number.isFinite(v)) return v > 0 ? '∞' : '−∞';
  const s = Math.abs(v).toFixed(digits);
  const neg = v < 0 && Number(s) !== 0;
  return (neg ? '−' : '') + groupDigits(s);
}

/**
 * Reads a number a person typed, in either language's habit: spaces (any kind) and underscores are ignored, "−"
 * and "–" are minus signs, and a comma is a decimal separator when there is no point ("0,1" -> 0.1). Returns a
 * finite number or null. ("1,000" is read as 1.000, so the site never groups digits with commas.)
 */
export function parseTypedNumber(text) {
  let s = String(text).trim().replace(/[\s\u00A0\u202F\u2009_]/g, '').replace(/[−–]/g, '-');
  if (!s) return null;
  if (!s.includes('.') && (s.match(/,/g) || []).length === 1) s = s.replace(',', '.');
  if (!/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(s)) return null;
  const v = Number(s);
  return Number.isFinite(v) ? v : null;
}

/** Compact number formatting for tooltips and ticks. */
export function formatNumber(v, digits = 3) {
  if (v == null || Number.isNaN(v)) return '–';
  if (v === Infinity) return '∞';
  if (v === -Infinity) return '−∞';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e6 || a < 1e-3) return v.toExponential(2).replaceAll('-', '−');
  const s = (a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : v.toFixed(digits)).replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '');
  if (Number(s) === 0) return '0'; // never "−0"
  return groupDigits(s.replace('-', '−'));
}
