// Draws a 2-D loss surface as grey bands (a canvas) with the optimizers' paths on top (SVG, so text and lines stay
// sharp). Used by the race and by the learning-rate widget. The bands are the contours of the surface: the colour
// changes where the loss crosses a level, and lower loss is lighter in the light theme and darker in the dark theme.

import { el, path, circle, rect, line } from '../../ui/svg.js';
import { h, cssVar, makeRamp, clamp, formatNumber, onThemeChange, onDprChange } from '../../ui/util.js';

/** How each optimizer is drawn: colour, dash pattern and marker shape (colour is never the only cue). */
export const LOOK = {
  sgd: { color: 'var(--series-2)', dash: null, shape: 'circle' },
  momentum: { color: 'var(--series-4)', dash: '9 5', shape: 'square' },
  adam: { color: 'var(--series-5)', dash: '2 5', shape: 'diamond' },
  adamw: { color: 'var(--series-7)', dash: '12 4 2 4', shape: 'triangle' },
};

const BANDS = 12;
const MAX_PIXELS = 1.4e6;

function marker(shape, cx, cy, r, attrs) {
  if (shape === 'circle') return circle(cx, cy, r, attrs);
  if (shape === 'square') return rect(cx - r, cy - r, 2 * r, 2 * r, attrs);
  if (shape === 'triangle') return el('path', { d: `M${cx} ${cy - r * 1.25}L${cx + r * 1.2} ${cy + r * 0.85}L${cx - r * 1.2} ${cy + r * 0.85}Z`, ...attrs });
  return el('path', { d: `M${cx} ${cy - r * 1.35}L${cx + r * 1.35} ${cy}L${cx} ${cy + r * 1.35}L${cx - r * 1.35} ${cy}Z`, ...attrs });
}

const star = (cx, cy, r, attrs) => {
  let d = '';
  for (let i = 0; i < 10; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    const rr = i % 2 ? r * 0.45 : r;
    d += `${i ? 'L' : 'M'}${(cx + rr * Math.cos(a)).toFixed(1)} ${(cy + rr * Math.sin(a)).toFixed(1)}`;
  }
  return el('path', { d: `${d}Z`, ...attrs });
};

export class SurfaceView {
  /**
   * @param {HTMLElement} host
   * @param {{ surface: object, mini?: boolean, label?: string, maxHeight?: number, ticks?: boolean }} o
   */
  constructor(host, { surface, mini = false, label = '', maxHeight = mini ? 300 : 460, ticks = !mini } = {}) {
    this.host = host;
    this.surface = surface;
    this.mini = mini;
    this.maxHeight = maxHeight;
    this.ticks = ticks;
    this.label = label;
    this.paths = [];
    this.startPoint = null;
    this.stage = h('div', { class: ['ch11-stage', mini && 'is-mini'] });
    this.canvas = h('canvas', { class: 'ch11-canvas', 'aria-hidden': 'true' });
    this.svg = el('svg', { class: 'ch11-overlay', role: 'img', 'aria-label': label, focusable: 'false' });
    this.stage.append(this.canvas, this.svg);
    host.replaceChildren(this.stage);
    this.layout = null;
    this.stops = [
      onThemeChange(() => this.redraw()),
      onDprChange(() => this.redraw()),
    ];
    this.resizeObserver = new ResizeObserver(() => this.fit());
    this.resizeObserver.observe(host);
    this.fit();
  }

  destroy() {
    this.resizeObserver.disconnect();
    for (const s of this.stops) s();
  }

  setLabel(text) { this.label = text; this.svg.setAttribute('aria-label', text); }

  setSurface(surface) {
    this.surface = surface;
    this.paths = [];
    this.startPoint = null;
    this.fit(true);
  }

  /** Map between surface coordinates and CSS pixels inside the stage. */
  toPx(x, y) {
    const { l, t, w, h: ph } = this.layout;
    const [x0, x1] = this.surface.domain.x, [y0, y1] = this.surface.domain.y;
    return [l + ((x - x0) / (x1 - x0)) * w, t + ph - ((y - y0) / (y1 - y0)) * ph];
  }

  /** From a clientX/clientY to surface coordinates, clamped to the domain. */
  fromClient(clientX, clientY) {
    const r = this.svg.getBoundingClientRect();
    const { l, t, w, h: ph } = this.layout;
    const [x0, x1] = this.surface.domain.x, [y0, y1] = this.surface.domain.y;
    const fx = clamp((clientX - r.left - l) / w, 0, 1);
    const fy = clamp((clientY - r.top - t) / ph, 0, 1);
    return [x0 + fx * (x1 - x0), y1 - fy * (y1 - y0)];
  }

  fit(force = false) {
    const availW = Math.max(120, Math.floor(this.host.clientWidth || 300));
    const [x0, x1] = this.surface.domain.x, [y0, y1] = this.surface.domain.y;
    const aspect = (x1 - x0) / (y1 - y0);
    const left = this.ticks ? 40 : 2, bottom = this.ticks ? 26 : 2, top = 6, right = 8;
    let ph = Math.min(this.maxHeight, (availW - left - right) / aspect);
    ph = Math.max(80, Math.round(ph));
    const pw = Math.round(ph * aspect);
    const width = pw + left + right, height = ph + top + bottom;
    const key = `${width}x${height}:${this.surface.id}`;
    if (!force && this.layout && this.layout.key === key) return;
    this.layout = { key, l: left, t: top, w: pw, h: ph, width, height };
    this.stage.style.width = `${width}px`;
    this.stage.style.height = `${height}px`;
    this.svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    this.svg.setAttribute('width', width);
    this.svg.setAttribute('height', height);
    this.redraw();
  }

  redraw() {
    this.paintHeat();
    this.buildOverlay();
    this.renderPaths();
  }

  paintHeat() {
    const { l, t, w, h: ph, width, height } = this.layout;
    const dpr = window.devicePixelRatio || 1;
    let q = dpr;
    if (width * height * q * q > MAX_PIXELS) q = Math.sqrt(MAX_PIXELS / (width * height));
    const cv = this.canvas;
    cv.width = Math.round(width * q);
    cv.height = Math.round(height * q);
    cv.style.width = `${width}px`;
    cv.style.height = `${height}px`;
    const ctx = cv.getContext('2d');
    ctx.clearRect(0, 0, cv.width, cv.height);
    const sw = Math.max(1, Math.round(w * q)), sh = Math.max(1, Math.round(ph * q));
    const { surface } = this;
    const [x0, x1] = surface.domain.x, [y0, y1] = surface.domain.y;
    // the largest f on a coarse grid sets the scale of the bands
    let fmax = 0;
    for (let j = 0; j <= 40; j++) for (let i = 0; i <= 40; i++) fmax = Math.max(fmax, surface.f(x0 + ((x1 - x0) * i) / 40, y0 + ((y1 - y0) * j) / 40));
    const denom = Math.log1p(fmax / surface.bandScale);
    const ramp = makeRamp([cssVar('--surface'), cssVar('--axis'), cssVar('--muted')]);
    const table = Array.from({ length: BANDS }, (_, k) => ramp((k + 0.5) / BANDS));
    const img = ctx.createImageData(sw, sh);
    const d = img.data;
    const used = new Uint8Array(BANDS);
    for (let j = 0; j < sh; j++) {
      const y = y1 - ((j + 0.5) / sh) * (y1 - y0);
      for (let i = 0; i < sw; i++) {
        const x = x0 + ((i + 0.5) / sw) * (x1 - x0);
        const band = Math.min(BANDS - 1, Math.floor((Math.log1p(surface.f(x, y) / surface.bandScale) / denom) * BANDS));
        const c = table[band];
        used[band] = 1;
        const o = (j * sw + i) * 4;
        d[o] = c[0]; d[o + 1] = c[1]; d[o + 2] = c[2]; d[o + 3] = 255;
      }
    }
    ctx.putImageData(img, Math.round(l * q), Math.round(t * q));
    this.heatInfo = { bands: used.reduce((a, b) => a + b, 0), width: sw, height: sh }; // for the page's self-check: how many contour bands were painted
    ctx.strokeStyle = cssVar('--border-strong') || '#888';
    ctx.lineWidth = Math.max(1, q);
    ctx.strokeRect(Math.round(l * q) + 0.5, Math.round(t * q) + 0.5, sw - 1, sh - 1);
  }

  buildOverlay() {
    const { l, t, w, h: ph } = this.layout;
    const [x0, x1] = this.surface.domain.x, [y0, y1] = this.surface.domain.y;
    this.svg.replaceChildren();
    const clipId = `ch11-clip-${Math.random().toString(36).slice(2, 8)}`;
    this.svg.append(el('clipPath', { id: clipId }, [rect(l, t, w, ph)]));
    if (this.ticks) {
      const tickStep = (lo, hi) => ((hi - lo) / 4 <= 1 ? 1 : (hi - lo) / 4 <= 2 ? 2 : 5);
      const sx = tickStep(x0, x1), sy = tickStep(y0, y1);
      const grid = el('g', { class: 'ch11-axis' });
      for (let v = Math.ceil(x0 / sx) * sx; v <= x1 + 1e-9; v += sx) {
        const [px] = this.toPx(v, y0);
        grid.append(line(px, t + ph, px, t + ph + 4, { class: 'ch11-tick-line' }));
        grid.append(el('text', { x: px, y: t + ph + 18, 'text-anchor': 'middle', class: 'ch11-tick', text: formatNumber(v, 2) }));
      }
      for (let v = Math.ceil(y0 / sy) * sy; v <= y1 + 1e-9; v += sy) {
        const [, py] = this.toPx(x0, v);
        grid.append(line(l - 4, py, l, py, { class: 'ch11-tick-line' }));
        grid.append(el('text', { x: l - 7, y: py, 'text-anchor': 'end', 'dominant-baseline': 'central', class: 'ch11-tick', text: formatNumber(v, 2) }));
      }
      this.svg.append(grid);
    }
    this.layer = el('g', { 'clip-path': `url(#${clipId})` });
    this.minimaLayer = el('g', { class: 'ch11-minima' });
    for (const [mx, my] of this.surface.minima) {
      const [px, py] = this.toPx(mx, my);
      this.minimaLayer.append(star(px, py, this.mini ? 7 : 9, { class: 'ch11-min-mark' }));
    }
    this.pathLayer = el('g');
    this.startLayer = el('g');
    this.layer.append(this.minimaLayer, this.pathLayer, this.startLayer);
    this.svg.append(this.layer);
    this.pathEls = new Map();
  }

  /** @param {Array<{id: string, points: number[][], diverged?: boolean, look?: {color: string, dash: ?string, shape: string}}>} paths  `look` replaces the optimizer's own colour, dash and marker */
  setPaths(paths) {
    this.paths = paths;
    this.renderPaths();
  }

  setStart(point) {
    this.startPoint = point;
    this.renderPaths();
  }

  renderPaths() {
    if (!this.layout || !this.pathLayer) return;
    const pxClamp = (v) => clamp(v, -4000, 4000);
    const seen = new Set();
    for (const p of this.paths) {
      seen.add(p.id);
      let g = this.pathEls.get(p.id);
      const look = p.look || LOOK[p.id] || LOOK.sgd;
      if (!g) {
        g = {
          casing: el('path', { class: 'ch11-path-casing', fill: 'none' }),
          line: el('path', { class: 'ch11-path', fill: 'none', stroke: look.color, 'stroke-dasharray': look.dash }),
          head: marker(look.shape, 0, 0, this.mini ? 5 : 6.5, { class: 'ch11-head', fill: look.color }),
        };
        this.pathLayer.append(g.casing, g.line, g.head);
        this.pathEls.set(p.id, g);
      }
      let d = '';
      for (let i = 0; i < p.points.length; i++) {
        const [px, py] = this.toPx(p.points[i][0], p.points[i][1]);
        d += `${i ? 'L' : 'M'}${pxClamp(px).toFixed(1)} ${pxClamp(py).toFixed(1)}`;
      }
      g.casing.setAttribute('d', d);
      g.line.setAttribute('d', d);
      const last = p.points[p.points.length - 1];
      const [hx, hy] = this.toPx(last[0], last[1]);
      const look2 = look;
      const ox = pxClamp(hx), oy = pxClamp(hy);
      g.head.remove();
      g.head = marker(look2.shape, ox, oy, this.mini ? 5 : 6.5, { class: 'ch11-head', fill: look2.color });
      this.pathLayer.append(g.head);
    }
    for (const [id, g] of [...this.pathEls]) {
      if (!seen.has(id)) { g.casing.remove(); g.line.remove(); g.head.remove(); this.pathEls.delete(id); }
    }
    this.startLayer.replaceChildren();
    if (this.startPoint) {
      const [sx, sy] = this.toPx(this.startPoint[0], this.startPoint[1]);
      const r = this.mini ? 5 : 7;
      this.startLayer.append(
        circle(sx, sy, r + 2, { class: 'ch11-start-halo' }),
        line(sx - r, sy, sx + r, sy, { class: 'ch11-start' }),
        line(sx, sy - r, sx, sy + r, { class: 'ch11-start' }));
    }
  }
}
