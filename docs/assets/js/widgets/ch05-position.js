// Chapter 5 (Position): the order-blind demo, the sinusoidal table and RoPE, all built on the engine.
// The widgets are mounted at once (they need no model). The numbers of the prose are filled in one call, after the
// demo model's description has arrived (the page says what the demo model uses).

import { t, onLangChange } from '../ui/i18n.js';
import S from '../i18n/ch05.js';
import { fmtInt } from '../ui/util.js';
import { fillValues } from '../ui/values.js';
import { getDemoModel } from '../model/demo.js';
import {
  makeToy, proseValues, compare, attend, enginePath, ORIGINAL, SWAPPED, NEIGHBOURS, shuffledOrder, WORDS, MODES, SAME,
  sinusoidalTable, peDot, SIN, ropeVectors, ropeState, ropeRelativeDot, rotateAt, theta, ROPE, dot,
} from './ch05/core.js';
import { mountShuffle } from './ch05/shuffle.js';
import { mountSinusoidal } from './ch05/sinusoidal.js';
import { mountRope } from './ch05/rope.js';

const hosts = {
  shuffle: document.querySelector('[data-widget="ch05-shuffle"]'),
  sinusoidal: document.querySelector('[data-widget="ch05-sinusoidal"]'),
  rope: document.querySelector('[data-widget="ch05-rope"]'),
};
for (const host of Object.values(hosts)) host?.classList.add('ch05-widget');

const toy = makeToy();
const handles = {
  shuffle: mountShuffle(hosts.shuffle, toy),
  sinusoidal: mountSinusoidal(hosts.sinusoidal),
  rope: mountRope(hosts.rope),
};
for (const host of Object.values(hosts)) host.dataset.ready = 'true';

// ----- numbers in the prose: one call with every key -----
const values = proseValues(toy);
const fill = () => fillValues(document.querySelector('article'), values, { digits: 3 });
const demoFacts = getDemoModel().then(({ manifest }) => {
  const c = manifest.config;
  const hd = c.dModel / c.nHeads;
  Object.assign(values, {
    'ch05-demo-hd': hd, 'ch05-demo-pairs': hd / 2, 'ch05-demo-base': c.ropeBase, 'ch05-demo-ctx': c.contextLength,
    'ch05-demo-heads': c.nHeads, 'ch05-demo-positions': c.positions,
    'ch05-demo-theta-last': theta(hd / 2 - 1, hd, c.ropeBase).toFixed(8).replace(/0+$/, ''),
    'ch05-demo-turn-last': fmtInt(Math.round((2 * Math.PI) / theta(hd / 2 - 1, hd, c.ropeBase))),
  });
  return c;
}).catch((err) => {
  console.error('ch05: could not read the demo model', err);
  for (const k of ['hd', 'pairs', 'base', 'ctx', 'heads', 'positions', 'theta-last', 'turn-last']) values[`ch05-demo-${k}`] = '—';
  return null;
});
const ready = demoFacts.then(() => {
  fill();
  onLangChange(fill);
  document.documentElement.dataset.ch05Ready = 'true';
  return values;
});

// ----- a script hook for tests -----
const near = (a, b, tol = SAME) => Math.abs(a - b) < tol;
window.__ch05 = { ready, handles, toy, values };
window.__check = {
  async run() {
    await ready;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    const seconds = [SWAPPED, NEIGHBOURS, shuffledOrder(1), shuffledOrder(2), shuffledOrder(3), [5, 4, 3, 2, 1, 0]];

    // 1. no positions, no mask: a word's output follows the word, in every order; the weights are the first ones with rows and columns moved
    for (const second of seconds) {
      const c = compare(toy, ORIGINAL, second, 'none', false);
      ok(c.allSame, `none/no mask: outputs must follow the words (order ${second}; largest difference ${c.maxDiff})`);
      ok(c.maxDiff < SAME, 'none/no mask: the largest difference is rounding');
      const slotB = (w) => ORIGINAL.indexOf(w), slotA = (w) => second.indexOf(w);
      let worst = 0;
      for (const a of ORIGINAL) for (const b of ORIGINAL) worst = Math.max(worst, Math.abs(c.A.weights[slotB(a) * 6 + slotB(b)] - c.B.weights[slotA(a) * 6 + slotA(b)]));
      ok(worst < SAME, `none/no mask: weights must be the same table with rows and columns moved (worst ${worst})`);
    }

    // 2. no positions, causal mask: every pair score is unchanged; a word keeps its output exactly when it sees the same set of words
    let keptSomething = false, changedSomething = false;
    for (const second of seconds) {
      const c = compare(toy, ORIGINAL, second, 'none', true);
      for (let a = 0; a < 6; a++) for (let b = 0; b < 6; b++) {
        const p = c.pair(a, b);
        ok(near(p.scoreBefore, p.scoreAfter), `none/mask: the score of ${WORDS[a]} against ${WORDS[b]} must not change`);
      }
      for (const w of c.words) {
        ok(w.same === w.sameSet, `none/mask: ${WORDS[w.word]} keeps its output exactly when it sees the same set (order ${second})`);
        if (w.same) keptSomething = true; else changedSomething = true;
      }
    }
    ok(keptSomething && changedSomething, 'none/mask: some words keep their output and some do not (the test is not empty)');
    const nb = compare(toy, ORIGINAL, NEIGHBOURS, 'none', true);
    ok(nb.words.filter((w) => w.same).length === 4, 'swapping two neighbours: the words after them and the first word keep their output, the two swapped words do not');

    // 3. the masked composition of engine ops is the engine's own Attention.forward
    for (const mode of ['none', 'rope']) {
      for (const order of [ORIGINAL, SWAPPED, shuffledOrder(2)]) {
        const mine = attend(toy, order, mode, true), engine = enginePath(toy, order, mode);
        ok(mine.out.every((v, i) => near(v, engine.out[i], 1e-6)), `${mode}: the masked composition equals Attention.forward (outputs)`);
        ok(mine.weights.every((v, i) => near(v, engine.weights[i], 1e-6)), `${mode}: the masked composition equals Attention.forward (weights)`);
      }
    }

    // 4. with positions the outputs do depend on the order (the contrast), and RoPE scores depend on distance only
    for (const mode of ['added', 'rope']) {
      const c = compare(toy, ORIGINAL, SWAPPED, mode, false);
      ok(!c.allSame && c.words.filter((w) => !w.same).length >= 5, `${mode}: outputs change when the order changes`);
      ok(c.maxDiff > 1e-2, `${mode}: the change is far above rounding (${c.maxDiff})`);
    }
    {
      // a RoPE score depends on (slot of query) - (slot of key): the same pair of words at the same distance gives the same score, at another distance a different one
      const first = compare(toy, ORIGINAL, [1, 2, 0, 3, 4, 5], 'rope', false); // cat,sat keep their distance (1) when moved by one slot
      const p = first.pair(1, 2);
      ok(p.distBefore === p.distAfter && near(p.scoreBefore, p.scoreAfter), 'rope: same distance, same score');
      const far = compare(toy, ORIGINAL, SWAPPED, 'rope', false).pair(1, 2);
      ok(far.distBefore !== far.distAfter && !near(far.scoreBefore, far.scoreAfter, 1e-3), 'rope: another distance, another score');
      // the offset has a sign: the same two words at the same absolute distance, but with the order of the pair flipped, give another score
      const flip = compare(toy, ORIGINAL, NEIGHBOURS, 'rope', false).pair(1, 2);
      ok(flip.distBefore === -flip.distAfter && Math.abs(flip.distBefore) === 1 && !near(flip.scoreBefore, flip.scoreAfter, 1e-3), 'rope: same distance, flipped sign, another score');
      const added = compare(toy, ORIGINAL, [1, 2, 0, 3, 4, 5], 'added', false).pair(1, 2);
      ok(!near(added.scoreBefore, added.scoreAfter, 1e-3), 'added: the score changes with the absolute slots even at the same distance');
    }
    ok(MODES.length === 3, 'three position modes');

    // 5. sinusoidal table
    {
      const table = sinusoidalTable(SIN.length, SIN.dim);
      ok(near(table.row(1)[0], Math.sin(1), 1e-6) && near(table.row(1)[1], Math.cos(1), 1e-6), 'sinusoidal: position 1 starts with sin(1), cos(1)');
      ok(near(peDot(table, 7, 7), SIN.dim / 2, 1e-4), 'sinusoidal: a position vector with itself gives d/2');
      for (const [p, q, s] of [[5, 9, 10], [3, 3, 20], [12, 40, 7], [0, 30, 33]]) {
        ok(near(peDot(table, p, q), peDot(table, p + s, q + s), 1e-4), `sinusoidal: the dot of ${p} and ${q} equals the dot of ${p + s} and ${q + s}`);
      }
      ok(!near(peDot(table, 5, 9), peDot(table, 5, 45), 1e-2), 'sinusoidal: another distance gives another dot product');
    }

    // 6. RoPE: the dot product is unchanged when m and n move together, and equals <q, R_{n-m} k>
    {
      const vecs = ropeVectors();
      for (const base of ROPE.bases) {
        for (const [m, n] of [[2, 5], [0, 7], [9, 3], [30, 30]]) {
          const d0 = ropeState(vecs, m, n, base).dot;
          for (const s of [1, 7, 20]) {
            ok(near(d0, ropeState(vecs, m + s, n + s, base).dot, 1e-4), `rope base ${base}: (${m},${n}) and (${m + s},${n + s}) give one dot product`);
          }
          ok(near(d0, ropeRelativeDot(vecs, m, n, base), 1e-4), `rope base ${base}: <R_m q, R_n k> = <q, R_(n-m) k> at (${m}, ${n})`);
        }
        ok(!near(ropeState(vecs, 2, 5, base).dot, ropeState(vecs, 2, 8, base).dot, 1e-3), `rope base ${base}: another distance, another dot product`);
        const r = rotateAt(vecs.q, 17, base);
        ok(near(Math.hypot(...r), Math.hypot(...vecs.q), 1e-4), 'rope: a rotation keeps the length');
      }
      ok(near(theta(0, 8, 10000), 1) && near(theta(1, 8, 10000), 0.1) && near(theta(3, 8, 10000), 0.001), 'rope: theta_i = base^(-2i/D)');
      // the speeds on the page are the engine's: rope on a unit vector at position 1 gives (cos theta_i, sin theta_i) in pair i
      for (const base of ROPE.bases) {
        for (let i = 0; i < 4; i++) {
          const e = new Float64Array(8); e[2 * i] = 1;
          const r = rotateAt(e, 1, base);
          ok(near(r[2 * i], Math.cos(theta(i, 8, base)), 1e-6) && near(r[2 * i + 1], Math.sin(theta(i, 8, base)), 1e-6), `rope: the engine's rotation of pair ${i} at position 1 is by theta_${i} (base ${base})`);
        }
      }
      const small = sinusoidalTable(4, 8);
      for (let i = 0; i < 4; i++) ok(near(small.row(1)[2 * i], Math.sin(Math.pow(10000, (-2 * i) / 8)), 1e-6), `sinusoidal: the engine's table gives sin(omega_${i}) at position 1`);
      ok(near(dot(vecs.q, vecs.k), ropeState(vecs, 0, 0, 10000).dot, 1e-5), 'rope: at m = n = 0 nothing is rotated');
    }

    // 7. the widgets themselves, driven the way a reader drives them (texts compared in the page's language)
    {
      // the fixed words of a string, between its {placeholders}
      const fixed = (key) => t(S, key).split(/\{\w+\}/).map((x) => x.trim()).filter((x) => x.length > 1);
      const says = (text, key) => fixed(key).every((part) => text.includes(part));
      const sh = handles.shuffle;
      sh.set({ mode: 'none', mask: false, second: 'swap' });
      ok(says(sh.verdictText(), 'ch05-sh-v-all'), `shuffle widget says the outputs are the same (got "${sh.verdictText()}")`);
      ok(hosts.shuffle.querySelectorAll('.ch05-outtable tbody tr.is-same').length === 6, 'shuffle widget: six rows marked "same"');
      sh.set({ mode: 'rope', mask: false, second: 'swap' });
      ok(!says(sh.verdictText(), 'ch05-sh-v-all') && hosts.shuffle.querySelectorAll('.ch05-outtable tbody tr.is-diff').length >= 5, 'shuffle widget: with RoPE the rows are marked "different"');
      sh.set({ mode: 'none', mask: true, second: 'neighbours' });
      ok(hosts.shuffle.querySelectorAll('.ch05-outtable tbody tr.is-same').length === 4, `shuffle widget: with the mask and two neighbours swapped, four words keep their output (got ${hosts.shuffle.querySelectorAll('.ch05-outtable tbody tr.is-same').length})`);
      sh.set({ mode: 'none', mask: false, second: 'swap' });

      const sn = handles.sinusoidal;
      sn.set(5, 9);
      ok(says(sn.readText(), 'ch05-sin-same'), 'sinusoidal widget reads out equal dot products');
      ok(hosts.sinusoidal.querySelectorAll('canvas').length === 3, 'sinusoidal widget: one table and two strips');

      const rp = handles.rope;
      rp.set({ m: 2, n: 5, lock: false, base: 10000 });
      ok(hosts.rope.querySelectorAll('.ch05-panel').length === 4, 'rope widget: four pair panels');
      ok(/n\s−\sm/.test(rp.readText()), 'rope widget: shows n − m');
      const rows = [...hosts.rope.querySelectorAll('.ch05-rope-read tbody tr')].slice(0, 4).map((r) => r.lastElementChild.textContent);
      ok(rows.length === 4 && rows.every((x) => x === rows[0]), `rope widget: the four same-distance rows show one dot product (${rows.join(' | ')})`);
      // the lock, driven by real input events on the slider
      const drag = (slider, v) => { slider.input.value = String(v); slider.input.dispatchEvent(new Event('input', { bubbles: true })); };
      const dotNow = () => hosts.rope.querySelector('.ch05-rope-cards .ch05-card:nth-child(2) .ch05-num')?.textContent;
      rp.set({ m: 2, n: 5, lock: true });
      const before = dotNow();
      drag(rp.ctl().sM, 10);
      ok(rp.state.m === 10 && rp.state.n === 13 && Number(rp.ctl().sN.input.value) === 13, `rope widget: with the lock, moving m to 10 moves n to 13 (got m=${rp.state.m}, n=${rp.state.n})`);
      ok(dotNow() === before, `rope widget: the dot product is unchanged while both move (${before} then ${dotNow()})`);
      rp.set({ m: 30, n: 33, lock: true });
      drag(rp.ctl().sM, 39); // n would have to go to 42, past the end of its slider
      ok(rp.state.m === 30 && rp.state.n === 33, `rope widget: at the edge the lock refuses a move that would push n out (got m=${rp.state.m}, n=${rp.state.n})`);
      rp.set({ m: 2, n: 5, lock: false });
      drag(rp.ctl().sM, 4);
      ok(rp.state.m === 4 && rp.state.n === 5 && dotNow() !== before, 'rope widget: without the lock only m moves and the dot product changes');

      // the pair readout shows the sign of the offset
      sh.set({ mode: 'rope', mask: false, second: 'neighbours', a: 1, b: 2 });
      const pairText = hosts.shuffle.querySelector('.ch05-pair-out')?.textContent || '';
      ok(says(pairText, 'ch05-sh-rel-after') && says(pairText, 'ch05-sh-rel-before') && says(pairText, 'ch05-sh-score-diff'), `shuffle widget: with RoPE and the neighbours swapped the readout shows the flipped offset and a changed score (got "${pairText}")`);
    }

    // leave the widgets as a reader finds them
    handles.shuffle.set({ mode: 'none', mask: false, second: 'swap', a: 1, b: 2 });
    handles.sinusoidal.set(5, 9);
    handles.rope.set({ m: 2, n: 5, lock: false, base: 10000 });

    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    return { ok: problems.length === 0, details: problems.length ? problems.join('; ') : 'shuffle invariance, engine equality, sinusoidal and RoPE relative-position checks pass' };
  },
};
