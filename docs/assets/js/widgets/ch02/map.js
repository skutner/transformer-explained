// Widget 2: a 2-D map of word embeddings. Tap, click or use the arrow keys to choose a point; the panel lists its
// nearest tokens by cosine. A group-by-group table of average cosines shows the numbers behind the picture.

import { segmented, toggle } from '../../ui/controls.js';
import { h, clamp, onResize, isCoarse, uid } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { el, svg as svgRoot, line, circle, label as svgLabel } from '../../ui/svg.js';
import { showTooltipAt, hideTooltip } from '../../ui/tooltip.js';
import { Heatmap } from '../../ui/heatmap.js';
import S from '../../i18n/ch02.js';
import { KINDS, neighbours, pieceLabel } from './data.js';
import { GROUPS } from './context.js';
import { fx } from './strip.js';
import { keepFocus } from '../ch01/a11y.js';

const tr = (k, v) => t(S, k, v);
const NS = 'http://www.w3.org/2000/svg';

export function mountMap(host, ctx, prev) {
  const state = prev?.state ?? {
    table: 'learned', words: 'both', pool: 'map', selected: ctx.byId.get(ctx.tok.encode(' cat')[0]).id,
    focus: new Set(), labels: false,
  };
  const tipKey = {};
  let stopResize = null;
  let matrixMap = null;

  const groupName = (it) => tr(`ch02-group-${it.group}`);
  const mapOf = () => ctx.maps[state.table];

  // ---------- geometry ----------
  const geo = { w: 0, h: 0, pts: [] };
  function layout(w) {
    const pts = mapOf().points;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of pts) { minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x); minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); }
    const rx = maxX - minX || 1, ry = maxY - minY || 1;
    const pad = 26;
    const hgt = Math.round(Math.max(300, w * clamp(ry / rx, 0.7, 1) + 8));
    const k = Math.min((w - 2 * pad) / rx, (hgt - 2 * pad - 14) / ry);
    const ox = (w - rx * k) / 2 - minX * k;
    const oy = (hgt - 14 - ry * k) / 2 + maxY * k; // y grows upwards in the data, downwards on screen
    geo.w = w; geo.h = hgt;
    geo.pts = pts.map((p) => ({ ...p, px: ox + p.x * k, py: oy - p.y * k }));
  }
  const pt = (id) => geo.pts.find((p) => p.id === id);
  const visible = (p) => (state.words === 'both' || p.lang === state.words) && (state.focus.size === 0 || state.focus.has(p.kind));

  // ---------- DOM ----------
  const mapSvg = svgRoot(300, 300, { label: tr('ch02-map-aria', { n: ctx.items.length }), cls: 'diagram ch02-map-svg', responsive: false });
  mapSvg.setAttribute('tabindex', '0');
  mapSvg.style.maxWidth = '100%';
  const live = h('div', { class: 'visually-hidden', 'aria-live': 'polite' });
  const mapBox = h('div', { class: 'ch02-map-box' }, mapSvg);
  const shareNote = h('p', { class: 'widget-caption ch02-share' });

  const selectEl = h('select', { class: 'ch02-select', id: uid('ch02-sel') });
  for (const g of GROUPS) {
    const og = h('optgroup', { label: tr(`ch02-group-${g}`) });
    for (const it of ctx.items.filter((x) => x.group === g)) og.append(h('option', { value: String(it.id), text: it.label }));
    selectEl.append(og);
  }
  selectEl.value = String(state.selected);
  selectEl.addEventListener('change', () => select(Number(selectEl.value), { announce: true }));

  const tableSeg = segmented({
    label: tr('ch02-map-table'),
    options: [{ value: 'learned', label: tr('ch02-map-table-learned') }, { value: 'start', label: tr('ch02-map-table-start') }],
    value: state.table,
    onChange: (v) => { state.table = v; relayout(); updatePanel(); updateMatrix(); },
  });
  const wordsSeg = segmented({
    label: tr('ch02-map-words'),
    options: [{ value: 'both', label: tr('ch02-map-words-both') }, { value: 'en', label: tr('ch02-map-words-en') }, { value: 'ro', label: tr('ch02-map-words-ro') }],
    value: state.words,
    onChange: (v) => { state.words = v; draw(); },
  });
  const labelsToggle = toggle({ label: tr('ch02-map-labels'), checked: state.labels, onChange: (v) => { state.labels = v; draw(); } });
  const selectField = h('div', { class: 'ctl ch02-field' }, h('label', { class: 'ctl-label', for: selectEl.id, text: tr('ch02-map-pick') }), selectEl);

  // legend: color chips are buttons that focus a group
  const kindButtons = KINDS.map((k) => {
    const b = h('button', { type: 'button', class: `chip ch02-chip-btn ch02-k-${k}`, 'aria-pressed': String(state.focus.has(k)) }, h('span', { text: tr(`ch02-kind-${k}`) }));
    b.addEventListener('click', () => {
      if (state.focus.has(k)) state.focus.delete(k); else state.focus.add(k);
      b.setAttribute('aria-pressed', String(state.focus.has(k)));
      draw();
    });
    return b;
  });
  const shapeKey = h('div', { class: 'ch02-shapekey' },
    h('span', { class: 'ch02-shapekey-title', text: tr('ch02-map-shapes') + ':' }),
    h('span', { class: 'ch02-shapekey-item' }, shapeIcon('circle'), tr('ch02-map-circle')),
    h('span', { class: 'ch02-shapekey-item' }, shapeIcon('diamond'), tr('ch02-map-diamond')));

  // panel
  const panelTitle = h('h4', { class: 'ch02-nb-title' });
  const panelSub = h('p', { class: 'ch02-nb-sub' });
  const poolNote = h('p', { class: 'widget-caption ch02-pool-note' });
  const list = h('ol', { class: 'ch02-nb-list' });
  const chanceNote = h('p', { class: 'widget-caption' });
  const poolSeg = segmented({
    label: tr('ch02-nb-pool'),
    options: [{ value: 'map', label: tr('ch02-nb-pool-map') }, { value: 'seen', label: tr('ch02-nb-pool-seen') }, { value: 'all', label: tr('ch02-nb-pool-all') }],
    value: state.pool,
    onChange: (v) => { state.pool = v; updatePanel(); draw(); },
  });
  const panel = h('div', { class: 'ch02-panel' }, panelTitle, panelSub, poolSeg.el, poolNote, list, chanceNote);

  const matrixHost = h('div', { class: 'ch02-matrix' });

  host.replaceChildren(
    h('h3', { class: 'widget-title', text: tr('ch02-map-title', { n: ctx.items.length }) }),
    h('div', { class: 'ch02-map-controls' }, tableSeg.el, wordsSeg.el, selectField, labelsToggle.el),
    h('div', { class: 'ch02-legend' },
      h('div', { class: 'ch02-legend-title ctl-label', text: tr('ch02-map-legend') }),
      h('div', { class: 'chips ch02-chips' }, kindButtons),
      shapeKey),
    h('div', { class: 'ch02-map-grid' }, h('div', { class: 'ch02-map-left' }, mapBox, shareNote), panel),
    live,
    h('hr', { class: 'ch02-sep' }),
    h('h3', { class: 'widget-title', text: tr('ch02-gm-title') }),
    matrixHost,
    h('p', { class: 'widget-caption', text: tr('ch02-gm-cap') }));

  // ---------- drawing ----------
  function shapeIcon(kind) {
    const s = document.createElementNS(NS, 'svg');
    s.setAttribute('viewBox', '0 0 16 16'); s.setAttribute('width', '16'); s.setAttribute('height', '16'); s.setAttribute('aria-hidden', 'true');
    s.setAttribute('class', 'ch02-shapeicon');
    s.append(kind === 'circle' ? circle(8, 8, 5.5, { class: 'ch02-mk' }) : el('polygon', { points: '8,1.5 14.5,8 8,14.5 1.5,8', class: 'ch02-mk' }));
    return s;
  }

  function marker(p, r) {
    const cls = `ch02-mk ch02-k-${p.kind}`;
    return p.lang === 'en'
      ? circle(p.px, p.py, r, { class: cls })
      : el('polygon', { points: `${p.px},${p.py - r * 1.3} ${p.px + r * 1.3},${p.py} ${p.px},${p.py + r * 1.3} ${p.px - r * 1.3},${p.py}`, class: cls });
  }

  function neighbourList() {
    const k = 6;
    const pool = state.pool === 'map' ? ctx.mapPool : state.pool === 'seen' ? ctx.seen : null;
    return neighbours(ctx.tables[state.table], ctx.tok, state.selected, k, pool);
  }

  // Labels are placed one after the other (the chosen word first, then the nearest words, then the "show every word"
  // labels). Each takes the first of several places around its point that overlaps no label placed before it and no
  // marker of the chosen word or its neighbours; a far place gets a thin leader line back to the point.
  let measureCtx = null;
  function textWidth(text) {
    try {
      measureCtx ??= document.createElement('canvas').getContext('2d');
      measureCtx.font = `650 13px ${getComputedStyle(mapSvg).fontFamily || 'sans-serif'}`;
      const w = measureCtx.measureText(text).width;
      if (w > 0) return w;
    } catch { /* fall back to an estimate */ }
    return text.length * 8.4;
  }

  function placeLabels(items) {
    const placed = [];
    const rects = [];
    const hits = items.filter((it) => it.solid).map((it) => ({ x: it.p.px - 12, y: it.p.py - 12, w: 24, h: 24, owner: it.p }));
    // every other marker is an obstacle too (a label's halo would hide half of it); a small box, weighed higher than a label overlap
    const solidIds = new Set(items.filter((it) => it.solid).map((it) => it.p.id));
    const dots = geo.pts.filter((q) => !solidIds.has(q.id)).map((q) => ({ x: q.px - 8, y: q.py - 8, w: 16, h: 16, owner: q }));
    const overlap = (a, b) => Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) * Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
    const dirs = [[1, -1], [-1, -1], [1, 1], [-1, 1], [0, -1], [0, 1], [1, 0], [-1, 0]];
    for (const it of items) {
      const { p } = it;
      const w = textWidth(p.label) + 4, hgt = 17;
      let best = null;
      for (const dist of [10, 24, 40]) {
        for (const [dx, dy] of dirs) {
          const ax = p.px + dx * dist, ay = p.py + dy * (dist * 0.9);
          const x = dx > 0 ? ax : dx < 0 ? ax - w : ax - w / 2;
          const y = dy > 0 ? ay : dy < 0 ? ay - hgt : ay - hgt / 2;
          const r = { x, y, w, h: hgt };
          const outside = Math.max(0, -x) + Math.max(0, x + w - geo.w) + Math.max(0, -y) + Math.max(0, y + hgt - geo.h);
          const cost = outside * 100 + rects.reduce((s, q) => s + overlap(r, q), 0) + hits.reduce((s, q) => s + (q.owner === p ? 0 : overlap(r, q)), 0) * 2 + dots.reduce((s, q) => s + (q.owner === p ? 0 : overlap(r, q)), 0) * 3;
          if (!best || cost < best.cost) best = { cost, r, dx, dy, dist, ax, ay };
          if (cost === 0) break;
        }
        if (best && best.cost === 0) break;
      }
      rects.push(best.r);
      const anchor = best.dx > 0 ? 'start' : best.dx < 0 ? 'end' : 'middle';
      const node = svgLabel(best.ax, best.r.y + hgt / 2, p.label, { anchor, size: 13, weight: 650, cls: `dtext-on-line ${it.cls || ''}` });
      if (best.dist > 10) placed.push(line(p.px, p.py, best.ax, best.r.y + (best.dy === 0 ? hgt / 2 : best.dy > 0 ? 0 : hgt), { class: 'ch02-leader' }));
      placed.push(node);
    }
    return placed;
  }

  function draw() {
    mapSvg.replaceChildren();
    const sel = pt(state.selected);
    const nbs = neighbourList().filter((n) => ctx.byId.has(n.id)).map((n) => ({ ...n, p: pt(n.id) }));
    mapSvg.append(el('rect', { x: 0, y: 0, width: geo.w, height: geo.h, class: 'ch02-bg', fill: 'transparent' }));
    mapSvg.append(svgLabel(geo.w - 8, geo.h - 8, tr('ch02-axis-1'), { anchor: 'end', size: 13, weight: 500, cls: 'dtext-sub' }));
    mapSvg.append(svgLabel(8, 12, tr('ch02-axis-2'), { anchor: 'start', size: 13, weight: 500, cls: 'dtext-sub' }));
    for (const n of nbs) mapSvg.append(line(sel.px, sel.py, n.p.px, n.p.py, { class: 'ch02-link' }));
    const nbIds = new Set(nbs.map((n) => n.id));
    const r = isCoarse() ? 6.5 : 5.5;
    for (const p of geo.pts) {
      const g = el('g', { class: ['ch02-pt', !visible(p) && 'is-dim', nbIds.has(p.id) && 'is-nb', p.id === state.selected && 'is-sel'] });
      g.append(marker(p, r));
      mapSvg.append(g);
    }
    // rings and labels above the points
    for (const n of nbs) mapSvg.append(circle(n.p.px, n.p.py, r + 4, { class: 'ch02-ring' }));
    mapSvg.append(circle(sel.px, sel.py, r + 7, { class: 'ch02-ring is-sel' }));
    const items = [{ p: sel, cls: 'is-sel', solid: true }, ...nbs.map((n) => ({ p: n.p, solid: true }))];
    if (state.labels) {
      for (const p of geo.pts) if (visible(p) && p.id !== state.selected && !nbIds.has(p.id)) items.push({ p, cls: 'ch02-all-label' });
    }
    mapSvg.append(...placeLabels(items));
  }

  function relayout() {
    const w = Math.floor(mapBox.clientWidth) || 320;
    layout(w);
    mapSvg.setAttribute('viewBox', `0 0 ${geo.w} ${geo.h}`);
    mapSvg.setAttribute('width', geo.w);
    mapSvg.setAttribute('height', geo.h);
    const m = mapOf();
    shareNote.textContent = state.table === 'learned'
      ? tr('ch02-map-share', { share: `${Math.round((m.shareX + m.shareY) * 100)}%`, x: `${Math.round(m.shareX * 100)}%`, y: `${Math.round(m.shareY * 100)}%` })
      : tr('ch02-map-share-start', { share: `${Math.round((m.shareX + m.shareY) * 100)}%` });
    draw();
  }

  // ---------- panel ----------
  function updatePanel() {
    const it = ctx.byId.get(state.selected);
    panelTitle.replaceChildren(tr('ch02-nb-title', { token: '' }), h('code', { class: 'ch02-chip', text: it.label }));
    panelSub.textContent = tr('ch02-nb-sub', { group: groupName(it), id: it.id });
    poolNote.textContent = tr(`ch02-nb-pool-note-${state.pool}`, { n: state.pool === 'map' ? ctx.items.length : state.pool === 'seen' ? ctx.seen.size : ctx.V, unseen: ctx.V - ctx.seen.size });
    const nbs = neighbourList();
    // Choosing a neighbour redraws this list: keyboard focus goes to the row at the same place in the new list.
    const focusedAt = Array.from(list.children).findIndex((li) => li.contains(document.activeElement));
    list.replaceChildren(...nbs.map((n) => {
      const info = ctx.byId.get(n.id);
      const name = pieceLabel(n.token);
      const never = !ctx.seen.has(n.id);
      const sub = info ? groupName(info) : never ? tr('ch02-nb-unseen') : tr('ch02-nb-notmap');
      const body = [
        h('span', { class: ['ch02-nb-swatch', info && `ch02-k-${info.kind}`, !info && 'is-none'] }),
        h('span', { class: 'ch02-nb-name' }, h('span', { class: 'ch02-nb-token', text: name }), h('span', { class: 'ch02-nb-group', text: sub })),
        h('span', { class: 'ch02-nb-val' }, h('span', { class: 'ch02-nb-cos', text: fx(n.sim) }), h('span', { class: 'ch02-nb-bar', 'aria-hidden': 'true' }, h('i', { style: { width: `${clamp(n.sim, 0, 1) * 100}%` } }))),
      ];
      const row = info
        ? h('button', { type: 'button', class: 'ch02-nb-row', 'aria-label': `${tr('ch02-nb-go', { token: name })}, ${tr('ch02-nb-cos', { v: fx(n.sim) })}` }, body)
        : h('div', { class: 'ch02-nb-row is-plain' }, body);
      if (info) row.addEventListener('click', () => select(n.id, { announce: true }));
      return h('li', {}, row);
    }));
    if (focusedAt >= 0) list.children[focusedAt]?.querySelector('button')?.focus({ preventScroll: true });
    const c = ctx.chance;
    chanceNote.textContent = state.table === 'start'
      ? tr('ch02-nb-chance-start', { mean: fx(c.mean), max: fx(c.max) })
      : tr('ch02-nb-chance-learned', { mean: fx(c.mean), max: fx(c.max), trained: fx(c.trained) });
  }

  function select(id, { announce = false } = {}) {
    if (!ctx.byId.has(id)) return;
    state.selected = id;
    selectEl.value = String(id);
    draw();
    updatePanel();
    if (announce) {
      const it = ctx.byId.get(id);
      const closest = neighbourList().slice(0, 3).map((n) => `${pieceLabel(n.token)} ${fx(n.sim)}`).join(', ');
      live.textContent = tr('ch02-map-announce', { token: it.label, group: groupName(it), closest });
    }
  }

  // ---------- pointer and keyboard ----------
  function nearest(clientX, clientY, radius) {
    const r = mapSvg.getBoundingClientRect();
    const x = clientX - r.left, y = clientY - r.top;
    let best = null, bd = radius * radius;
    for (const p of geo.pts) {
      if (!visible(p)) continue;
      const d2 = (p.px - x) ** 2 + (p.py - y) ** 2;
      if (d2 <= bd) { bd = d2; best = p; }
    }
    return best;
  }
  mapSvg.addEventListener('click', (e) => {
    const p = nearest(e.clientX, e.clientY, isCoarse() ? 30 : 18);
    if (p) { hideTooltip(tipKey); select(p.id, { announce: true }); }
  });
  mapSvg.addEventListener('pointermove', (e) => {
    if (e.pointerType === 'touch') return;
    const p = nearest(e.clientX, e.clientY, 14);
    mapSvg.classList.toggle('is-over', !!p);
    if (p) {
      showTooltipAt(e.clientX, e.clientY - 6, h('div', { class: 'tt' }, h('div', { class: 'tt-value', text: p.label }), h('div', { class: 'tt-sub', text: tr('ch02-tip-sub', { group: groupName(p), id: p.id }) })), tipKey);
    } else hideTooltip(tipKey);
  });
  mapSvg.addEventListener('pointerleave', () => { mapSvg.classList.remove('is-over'); hideTooltip(tipKey); });
  mapSvg.addEventListener('keydown', (e) => {
    const dir = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!dir) return;
    e.preventDefault();
    const cur = pt(state.selected);
    let best = null, bs = Infinity;
    for (const p of geo.pts) {
      if (p.id === cur.id || !visible(p)) continue;
      const vx = p.px - cur.px, vy = p.py - cur.py;
      const along = vx * dir[0] + vy * dir[1];
      if (along <= 0) continue;
      const perp = Math.abs(vx * dir[1] - vy * dir[0]);
      const score = along + 2 * perp;
      if (score < bs) { bs = score; best = p; }
    }
    if (best) select(best.id, { announce: true });
  });

  // ---------- group table ----------
  function updateMatrix() {
    const values = ctx.matrices[state.table];
    if (matrixMap) matrixMap.update(values, { min: -0.6, max: 0.6 });
  }
  function buildMatrix() {
    matrixMap?.destroy();
    const names = GROUPS.map((g) => tr(`ch02-short-${g}`));
    matrixMap = new Heatmap(matrixHost, {
      rows: GROUPS.length, cols: GROUPS.length, values: ctx.matrices[state.table], diverging: true, min: -0.6, max: 0.6,
      rowLabels: names, colLabels: names, format: fx, showNumbers: true, minCell: 22, maxCell: 46, ariaLabel: tr('ch02-gm-aria'),
    });
  }

  // ---------- start ----------
  buildMatrix();
  updatePanel();
  relayout();
  stopResize = onResize(mapBox, () => { if (Math.floor(mapBox.clientWidth) !== geo.w) relayout(); });
  const off = onLangChange(() => {
    off();
    stopResize?.();
    matrixMap?.destroy();
    hideTooltip(tipKey);
    keepFocus(host, () => mountMap(host, ctx, { state }));
  });
  return { select, state };
}
