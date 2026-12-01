// Small helpers to build SVG diagrams. Colors come from CSS classes named after the semantic roles
// (k-query, k-key, ...), so diagrams look the same everywhere and follow light and dark mode.
// Rules for diagrams: every colored thing has a direct text label (color is never the only cue), text never
// wears the data color (labels use ink), and the smallest text is 12 px.

export const SVG_NS = 'http://www.w3.org/2000/svg';

/** Semantic roles. Same meaning on every page. */
export const KINDS = ['token', 'embed', 'query', 'key', 'value', 'attn', 'mlp', 'norm', 'residual', 'forward', 'backward', 'param'];

/** el('rect', { x: 1, class: 'a' }, children) -> SVG element. `text` attr sets textContent; values containing var() go to style. */
export function el(tag, attrs, children = []) {
  const node = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === 'text') { node.textContent = v; if (String(v).includes('\u2423')) node.classList.add('has-space-mark'); }
      else if (k === 'class') node.setAttribute('class', Array.isArray(v) ? v.filter(Boolean).join(' ') : v);
      else if (typeof v === 'string' && v.includes('var(')) node.style.setProperty(k, v);
      else node.setAttribute(k, v === true ? '' : String(v));
    }
  }
  for (const c of [children].flat(Infinity)) {
    if (c == null || c === false) continue;
    node.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return node;
}

/** Root <svg>. Pass `label` for an accessible name (role="img"); decorative diagrams pass none. */
export function svg(width, height, { label, desc, cls = 'diagram', responsive = true } = {}) {
  const root = el('svg', {
    viewBox: `0 0 ${width} ${height}`,
    class: cls,
    role: label ? 'img' : null,
    'aria-label': label || null,
    'aria-hidden': label ? null : 'true',
    focusable: 'false',
    ...(responsive ? {} : { width, height }),
  });
  if (desc) root.append(el('desc', { text: desc }));
  return root;
}

export const g = (attrs, ...children) => el('g', attrs, children);
export const line = (x1, y1, x2, y2, attrs) => el('line', { x1, y1, x2, y2, ...attrs });
export const rect = (x, y, w, h2, attrs) => el('rect', { x, y, width: w, height: h2, ...attrs });
export const circle = (cx, cy, r, attrs) => el('circle', { cx, cy, r, ...attrs });
export const path = (d, attrs) => el('path', { d, ...attrs });

/** Text label. `text` may contain \n for several lines. anchor: start | middle | end. size >= 12. */
export function label(x, y, text, { anchor = 'middle', size = 14, weight = 500, cls = '', baseline = 'central', lineHeight = 1.25 } = {}) {
  const lines = String(text).split('\n');
  const node = el('text', {
    x, y, 'text-anchor': anchor, class: ['dtext', cls], 'font-size': Math.max(12, size), 'font-weight': weight,
    'dominant-baseline': lines.length === 1 ? baseline : null,
  });
  if (String(text).includes('\u2423')) node.classList.add('has-space-mark'); // ␣ is drawn in the mono font (see viz.css)
  if (lines.length === 1) node.textContent = lines[0];
  else {
    const fs = Math.max(12, size);
    const first = y - ((lines.length - 1) * fs * lineHeight) / 2;
    lines.forEach((ln, i) => node.append(el('tspan', { x, y: first + i * fs * lineHeight, 'dominant-baseline': baseline, text: ln })));
  }
  return node;
}

/**
 * Box with a centered label. kind is a semantic role (query, key, mlp, ...): a tinted fill, a colored border
 * and an ink label. `param` boxes get a second inner border so they differ from other neutral boxes by form.
 */
export function box(x, y, w, h2, { kind = 'token', text, sub, rx = 10, size = 14, cls = '' } = {}) {
  const grp = el('g', { class: ['dbox', `k-${kind}`, cls] });
  grp.append(rect(x, y, w, h2, { class: 'dshape', rx }));
  if (kind === 'param') grp.append(rect(x + 4, y + 4, w - 8, h2 - 8, { class: 'dshape-inner', rx: Math.max(2, rx - 4) }));
  if (text != null) {
    const lines = sub ? 2 : 1;
    if (lines === 1) grp.append(label(x + w / 2, y + h2 / 2, text, { size, weight: 600 }));
    else {
      grp.append(label(x + w / 2, y + h2 / 2 - size * 0.55, text, { size, weight: 600 }));
      grp.append(label(x + w / 2, y + h2 / 2 + size * 0.75, sub, { size: Math.max(12, size - 2), weight: 400, cls: 'dtext-sub' }));
    }
  }
  return grp;
}

/** A small round token/dot with a letter or number inside. */
export function dot(cx, cy, r, { kind = 'token', text, size = 12 } = {}) {
  const grp = el('g', { class: ['dbox', `k-${kind}`] });
  grp.append(circle(cx, cy, r, { class: 'dshape' }));
  if (text != null) grp.append(label(cx, cy, text, { size, weight: 600 }));
  return grp;
}

/** Straight arrow from (x1,y1) to (x2,y2). The head is a polygon (no <marker>, so it takes any color and prints well). */
export function arrow(x1, y1, x2, y2, { kind = 'forward', width, head = 9, cls = '' } = {}) {
  const grp = el('g', { class: ['darrow', `k-${kind}`, cls] });
  const a = Math.atan2(y2 - y1, x2 - x1);
  const bx = x2 - Math.cos(a) * head * 0.8, by = y2 - Math.sin(a) * head * 0.8;
  grp.append(line(x1, y1, bx, by, { class: 'dline', 'stroke-width': width }));
  grp.append(headPolygon(x2, y2, a, head));
  return grp;
}

/** Curved arrow through a control point (quadratic). */
export function curve(x1, y1, cx, cy, x2, y2, { kind = 'forward', width, head = 9, cls = '' } = {}) {
  const grp = el('g', { class: ['darrow', `k-${kind}`, cls] });
  const a = Math.atan2(y2 - cy, x2 - cx);
  const bx = x2 - Math.cos(a) * head * 0.8, by = y2 - Math.sin(a) * head * 0.8;
  grp.append(path(`M${x1} ${y1} Q${cx} ${cy} ${bx} ${by}`, { class: 'dline', 'stroke-width': width }));
  grp.append(headPolygon(x2, y2, a, head));
  return grp;
}

function headPolygon(x, y, angle, size) {
  const w = size * 0.55;
  const bx = x - Math.cos(angle) * size, by = y - Math.sin(angle) * size;
  const px = -Math.sin(angle) * w, py = Math.cos(angle) * w;
  return el('polygon', { class: 'dhead', points: `${x},${y} ${bx + px},${by + py} ${bx - px},${by - py}` });
}

/** Plain line in a semantic color (for example the residual stream). */
export function stream(x1, y1, x2, y2, { kind = 'residual', width, cls = '' } = {}) {
  return el('g', { class: ['darrow', `k-${kind}`, cls] }, [line(x1, y1, x2, y2, { class: 'dline', 'stroke-width': width })]);
}

/** Legend row of swatch + text, for diagrams: returns <g>. Items: [{kind, text}]. */
export function legend(x, y, items, { gap = 16, size = 12 } = {}) {
  const grp = el('g', { class: 'dlegend' });
  let cx = x;
  for (const it of items) {
    grp.append(rect(cx, y - 6, 12, 12, { class: `dshape k-${it.kind}`, rx: 3 }));
    const lab = label(cx + 18, y, it.text, { anchor: 'start', size });
    grp.append(lab);
    cx += 18 + it.text.length * size * 0.56 + gap;
  }
  return grp;
}

/**
 * Mounts a diagram that re-lays itself out for the width it is given, so text is never scaled below its drawn size.
 *   mountDiagram(host, (width) => svgElement)
 * `build(width)` must return an <svg> whose viewBox width is at most `width` (draw a compact layout for narrow
 * widths: stack boxes, use fewer columns). The svg is shown at exactly its viewBox size (scale 1), so a 12 px label stays
 * 12 px. A console.warn names any label that would end up smaller than 12 px. Returns { rebuild(), stop() }.
 */
export function mountDiagram(host, build, { minTextPx = 12 } = {}) {
  let last = -1;
  const draw = (w) => {
    const root = build(w);
    const vb = root.viewBox.baseVal;
    root.style.width = `${vb.width}px`;
    root.style.maxWidth = '100%';
    root.style.height = 'auto';
    root.style.margin = '0 auto';
    host.replaceChildren(root);
    const scale = root.getBoundingClientRect().width / vb.width || 1;
    for (const t of root.querySelectorAll('text')) {
      const px = parseFloat(t.getAttribute('font-size')) * scale;
      if (px < minTextPx - 0.01) console.warn(`mountDiagram: label "${t.textContent}" is ${px.toFixed(1)}px (< ${minTextPx}px) at width ${w}`);
    }
  };
  // draw() replaces the host's content and so its height: run it in the next frame, not inside the observer callback.
  let frame = 0;
  const ro = new ResizeObserver(() => {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      const w = Math.floor(host.getBoundingClientRect().width);
      if (w <= 0 || w === last) return;
      last = w;
      draw(w);
    });
  });
  ro.observe(host);
  // Draw at once when the host already has a width, so the diagram is there as soon as mountDiagram returns.
  const w0 = Math.floor(host.getBoundingClientRect().width);
  if (w0 > 0) { last = w0; draw(w0); }
  return { rebuild() { if (last > 0) draw(last); }, stop() { if (frame) cancelAnimationFrame(frame); frame = 0; ro.disconnect(); } };
}
