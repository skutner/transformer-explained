// Widget 3: RoPE. The query and the key of one head are cut into pairs of numbers; each pair is an arrow in a plane.
// Moving the position m of the query's word and n of the key's word turns the arrows (by the engine's rope op), the
// pairs at different speeds. The dot product of the two turned vectors depends only on n - m.

import { slider, toggle, segmented } from '../../ui/controls.js';
import { h, fmtInt } from '../../ui/util.js';
import { keepFocus, liveRegion } from '../ch01/a11y.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { mountDiagram, svg, el, g, line, circle, path, rect, label, arrow } from '../../ui/svg.js';
import S from '../../i18n/ch05.js';
import { ROPE, ropeVectors, ropeState, ropeRelativeDot, fx } from './core.js';

const tr = (k, v) => t(S, k, v);
const MAX = 40;
const DEG = 180 / Math.PI;

const normAngle = (a) => { while (a > Math.PI) a -= 2 * Math.PI; while (a <= -Math.PI) a += 2 * Math.PI; return a; };
const len = (v) => Math.hypot(v[0], v[1]);

export function mountRope(host) {
  const vecs = ropeVectors();
  const state = { m: 2, n: 5, lock: false, base: ROPE.bases[0] };
  let diagram = null;
  let stopDiagram = null;
  const live = liveRegion(); // one persistent live element: its text is set, not recreated, so it is announced

  // the longest arrow on the page sets the scale for every panel, so lengths can be compared between panels
  const maxNorm = (() => {
    let mx = 0;
    for (let i = 0; i < vecs.D / 2; i++) mx = Math.max(mx, len([vecs.q[2 * i], vecs.q[2 * i + 1]]), len([vecs.k[2 * i], vecs.k[2 * i + 1]]));
    return mx || 1;
  })();

  function build(width) {
    const st = ropeState(vecs, state.m, state.n, state.base);
    const P = st.pairs.length;
    const cols = width >= 640 ? P : 2;
    const gap = 10;
    const pw = Math.max(120, Math.min(210, Math.floor((width - gap * (cols - 1)) / cols)));
    const rows = Math.ceil(P / cols);
    const titleH = 38, footH = 38;
    const ph = titleH + pw + footH;
    const W = cols * pw + (cols - 1) * gap;
    const H = rows * ph + (rows - 1) * gap;
    const root = svg(W, H, { label: tr('ch05-rope-svg-label', { pairs: P }), cls: 'diagram ch05-rope-svg' });
    const sc = ((pw / 2 - 18) * 0.95) / maxNorm;

    st.pairs.forEach((p, i) => {
      const x0 = (i % cols) * (pw + gap), y0 = Math.floor(i / cols) * (ph + gap);
      const cx = x0 + pw / 2, cy = y0 + titleH + pw / 2, R = pw / 2 - 14;
      const grp = g({ class: 'ch05-panel-g' });
      grp.append(rect(x0, y0, pw, ph, { class: 'ch05-panel', rx: 10 }));
      grp.append(label(cx, y0 + 12, tr('ch05-rope-pair', { i }), { size: 13, weight: 650 }));
      grp.append(label(cx, y0 + 29, tr('ch05-rope-theta', { theta: fx(p.theta, p.theta < 0.01 ? 4 : 3) }), { size: 12, weight: 500, cls: 'dtext-sub' }));
      grp.append(circle(cx, cy, R, { class: 'ch05-ring' }));
      grp.append(line(cx - R, cy, cx + R, cy, { class: 'ch05-axisline' }));
      grp.append(line(cx, cy - R, cx, cy + R, { class: 'ch05-axisline' }));
      const pt = (v) => [cx + v[0] * sc, cy - v[1] * sc]; // y up, so a turn from the x axis to the y axis is counterclockwise
      const tip = (v, kind, faint) => {
        const [x, y] = pt(v);
        grp.append(arrow(cx, cy, x, y, { kind, width: faint ? 1.6 : 2.6, head: faint ? 7 : 9, cls: faint ? 'ch05-faint' : '' }));
        return [x, y];
      };
      tip(p.q, 'query', true);
      tip(p.k, 'key', true);
      const [qx, qy] = tip(p.rq, 'query', false);
      const [kx, ky] = tip(p.rk, 'key', false);
      // the angle between the turned arrows
      const aq = Math.atan2(p.rq[1], p.rq[0]), ak = Math.atan2(p.rk[1], p.rk[0]);
      const delta = normAngle(ak - aq);
      const r = Math.min(R * 0.42, Math.min(len(p.rq), len(p.rk)) * sc * 0.8);
      if (r > 8 && Math.abs(delta) > 0.02) {
        const a = [cx + r * Math.cos(aq), cy - r * Math.sin(aq)], b = [cx + r * Math.cos(ak), cy - r * Math.sin(ak)];
        grp.append(path(`M${a[0]} ${a[1]} A${r} ${r} 0 0 ${delta >= 0 ? 0 : 1} ${b[0]} ${b[1]}`, { class: 'ch05-arc' }));
      }
      // labels at the tips of the turned arrows, pushed a little outwards
      const push = (v, x, y) => {
        const l = len(v) || 1;
        return [x + (v[0] / l) * 11, y - (v[1] / l) * 11];
      };
      const [lqx, lqy] = push(p.rq, qx, qy), [lkx, lky] = push(p.rk, kx, ky);
      grp.append(label(lqx, lqy, 'q', { size: 14, weight: 700, cls: 'dtext-on-line' }));
      grp.append(label(lkx, lky, 'k', { size: 14, weight: 700, cls: 'dtext-on-line' }));
      grp.append(label(cx, y0 + titleH + pw + 12, tr('ch05-rope-angle', { deg: Math.round(Math.abs(delta) * DEG) }), { size: 12 }));
      grp.append(label(cx, y0 + titleH + pw + 28, tr('ch05-rope-part', { part: fx(p.part, 2) }), { size: 12, cls: 'dtext-sub' }));
      root.append(grp);
    });
    return root;
  }

  function readout() {
    const { m, n, base } = state;
    const st = ropeState(vecs, m, n, base);
    const rel = ropeRelativeDot(vecs, m, n, base);
    const lo = Math.min(m, n);
    const cases = [
      { key: 'ch05-rope-case-now', m, n },
      { key: 'ch05-rope-case-7', m: m + 7, n: n + 7 },
      { key: 'ch05-rope-case-20', m: m + 20, n: n + 20 },
      { key: 'ch05-rope-case-start', m: m - lo, n: n - lo },
      { key: 'ch05-rope-case-key', m, n: n + 3 },
    ].map((c) => ({ ...c, dot: ropeState(vecs, c.m, c.n, base).dot }));
    const sameCases = cases.slice(0, 4);
    const allSame = sameCases.every((c) => Math.abs(c.dot - st.dot) < 1e-5);
    const rows = cases.map((c, i) => h('tr', { class: i === 4 ? 'is-contrast' : null },
      h('th', { scope: 'row', text: tr(c.key) }),
      h('td', { 'data-label': 'm', text: String(c.m) }), h('td', { 'data-label': 'n', text: String(c.n) }),
      h('td', { 'data-label': 'n − m', text: String(c.n - c.m) }),
      h('td', { class: 'ch05-flag', 'data-label': tr('ch05-rope-col-dot'), text: fx(c.dot, 4) })));
    live.say(tr('ch05-rope-live', { m, n, d: n - m, dot: fx(st.dot, 4) }));
    return h('div', { class: 'ch05-rope-read' },
      h('div', { class: 'ch05-rope-cards' },
        h('div', { class: 'ch05-card' },
          h('div', { class: 'ch05-lab', text: tr('ch05-rope-dist') }),
          h('div', { class: 'ch05-num', text: String(n - m) }),
          h('div', { class: 'ch05-pair-small', text: tr('ch05-rope-dist-note', { m, n }) })),
        h('div', { class: 'ch05-card' },
          h('div', { class: 'ch05-lab', text: tr('ch05-rope-dot') }),
          h('div', { class: 'ch05-num', text: fx(st.dot, 4) }),
          h('div', { class: 'ch05-pair-small', text: tr('ch05-rope-dot-rel', { d: n - m, rel: fx(rel, 4) }) }),
          h('div', { class: 'ch05-pair-small', text: tr('ch05-rope-dot-plain', { plain: fx(st.plain, 4) }) }))),
      h('p', { class: 'ch05-pair-read', text: tr(allSame ? 'ch05-rope-same' : 'ch05-rope-differ') }),
      h('div', { class: 'scroll-x', 'aria-label': tr('ch05-rope-table-label') },
        h('table', { class: 'data-table ch05-outtable' },
          h('thead', {}, h('tr', {},
            h('th', { scope: 'col', text: tr('ch05-rope-col-case') }), h('th', { scope: 'col', text: 'm' }), h('th', { scope: 'col', text: 'n' }),
            h('th', { scope: 'col', text: 'n − m' }), h('th', { scope: 'col', text: tr('ch05-rope-col-dot') }))),
          h('tbody', {}, rows))));
  }

  function render() {
    stopDiagram?.();
    const svgHost = h('div', { class: 'ch05-rope-fig' });
    const readHost = h('div');
    const refresh = () => { diagram?.rebuild(); readHost.replaceChildren(readout()); };

    let sM, sN;
    sM = slider({
      label: tr('ch05-rope-m'), min: 0, max: MAX, step: 1, value: state.m,
      onInput: (v) => {
        const delta = v - state.m;
        if (state.lock) {
          const nn = state.n + delta;
          if (nn < 0 || nn > MAX) { sM.set(state.m, { silent: true }); return; }
          state.n = nn; sN.set(nn, { silent: true });
        }
        state.m = v; refresh();
      },
    });
    sN = slider({
      label: tr('ch05-rope-n'), min: 0, max: MAX, step: 1, value: state.n,
      onInput: (v) => {
        const delta = v - state.n;
        if (state.lock) {
          const mm = state.m + delta;
          if (mm < 0 || mm > MAX) { sN.set(state.n, { silent: true }); return; }
          state.m = mm; sM.set(mm, { silent: true });
        }
        state.n = v; refresh();
      },
    });
    const lock = toggle({ label: tr('ch05-rope-lock'), checked: state.lock, onChange: (v) => { state.lock = v; } });
    const baseSeg = segmented({
      label: tr('ch05-rope-base'),
      options: ROPE.bases.map((b) => ({ value: b, label: fmtInt(b) })),
      value: state.base, onChange: (v) => { state.base = v; refresh(); },
    });

    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch05-rope-title') }),
      h('div', { class: 'ch05-rope-controls' }, sM.el, sN.el, lock.el, baseSeg.el),
      h('div', { class: 'ch05-legend' },
        h('span', { class: 'chip k-query', text: tr('ch05-rope-leg-q') }),
        h('span', { class: 'chip k-key', text: tr('ch05-rope-leg-k') }),
        h('span', { class: 'ch05-leg-note', text: tr('ch05-rope-leg-solid') })),
      svgHost,
      h('p', { class: 'widget-caption', text: tr('ch05-rope-fig-cap', { D: vecs.D, P: vecs.D / 2 }) }),
      readHost, live.el,
      h('p', { class: 'widget-caption', text: tr('ch05-rope-cap') }));
    diagram = mountDiagram(svgHost, build);
    stopDiagram = () => diagram?.stop();
    readHost.replaceChildren(readout());
    return { sM, sN, lock, baseSeg, refresh };
  }

  let ctl = render();
  onLangChange(() => { live.quiet(); keepFocus(host, () => { ctl = render(); }); });
  return {
    state, vecs,
    /** For scripts: set positions (and the lock) the way a reader would. */
    set({ m, n, lock, base } = {}) {
      if (lock !== undefined) { state.lock = lock; ctl.lock.set(lock, { silent: true }); }
      if (base !== undefined) { state.base = base; ctl.baseSeg.set(base, { silent: true }); }
      if (m !== undefined) { state.m = m; ctl.sM.set(m, { silent: true }); }
      if (n !== undefined) { state.n = n; ctl.sN.set(n, { silent: true }); }
      ctl.refresh();
    },
    ctl: () => ctl,
    readText: () => host.querySelector('.ch05-rope-read')?.textContent || '',
  };
}
