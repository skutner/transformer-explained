// Every number in the chapter's prose. The page marks the place with <span data-value="ch03-…">; ui/values.js fills it.
// All values are strings (already rounded), so that fillValues never has to guess the number of digits.

import { attendRow, dotTerms, fx, pieceLabel } from './data.js';
import { fmtInt } from '../../ui/util.js';
import { t } from '../../ui/i18n.js';
import S from '../../i18n/ch03.js';

const vec = (a, digits = 2) => `[${a.map((v) => fx(v, digits)).join(', ')}]`;
const terms = (a, b, digits = 2) => a.map((v, k) => `(${fx(v, digits)} × ${fx(b[k], digits)})`).join(' + ');

/** The values that contain a word ("yes"): built again when the language changes. */
export function wordValues(ex) {
  const row = attendRow(ex, 2, 1);
  return { 'ch03-w-sat-cat-top': t(S, row.weights.indexOf(row.max) === 1 ? 'ch03-yes' : 'ch03-no') };
}

/** Values that come from the small example (the worked example uses the query ␣sat and its keys The, ␣cat, ␣sat). */
export function exampleValues(ex) {
  const q = 2; // ␣sat
  const row = attendRow(ex, q, 1);
  const v = {};
  v['ch03-T'] = String(ex.T);
  v['ch03-d'] = String(ex.d);
  v['ch03-dk'] = String(ex.dk);
  v['ch03-sqrt'] = fx(ex.sqrtDk, 2);
  v['ch03-seed'] = String(ex.seed);
  v['ch03-n-keys'] = String(q + 1);
  v['ch03-T2'] = String(ex.T * ex.T);
  v['ch03-nodiv-mult'] = String(Number(ex.sqrtDk.toFixed(2)));
  v['ch03-x-sat'] = vec(ex.X[q], 1);
  v['ch03-wq-c1'] = vec(ex.Wq.map((r) => r[0]), 1);
  v['ch03-q1-terms'] = terms(ex.X[q], ex.Wq.map((r) => r[0]), 1);
  v['ch03-q1'] = fx(ex.Q[q][0], 2);
  v['ch03-q-sat'] = vec(ex.Q[q]);
  ['The', 'cat', 'sat'].forEach((name, j) => {
    v[`ch03-k-${name}`] = vec(ex.K[j]);
    v[`ch03-v-${name}`] = vec(ex.V[j]);
    v[`ch03-score-${name}`] = fx(row.scores[j], 3);
    v[`ch03-scaled-${name}`] = fx(row.scaled[j], 3);
    v[`ch03-exp-${name}`] = fx(Math.exp(row.scaled[j]), 3);
    v[`ch03-w-${name}`] = fx(row.weights[j], 3);
    v[`ch03-contrib-${name}`] = vec(row.contrib[j], 3);
  });
  v['ch03-score-terms-cat'] = terms(ex.Q[q], ex.K[1]);
  v['ch03-exp-sum'] = fx([0, 1, 2].reduce((s, j) => s + Math.exp(row.scaled[j]), 0), 3);
  v['ch03-out-sat'] = vec(row.out, 3);
  v['ch03-w-sum'] = fx(row.weights.reduce((s, w) => s + w, 0), 3);
  Object.assign(v, wordValues(ex));
  // one entry of the output, term by term
  v['ch03-out1-terms'] = [0, 1, 2].map((j) => `${fx(row.weights[j], 3)} × ${fx(ex.V[j][0], 2)}`).join(' + ');
  v['ch03-out1'] = fx(row.out[0], 3);
  // with the slider at ×2 (what skipping the division would do here)
  const two = attendRow(ex, q, ex.sqrtDk);
  v['ch03-nodiv-w'] = vec(two.weights.slice(0, 3), 3);
  v['ch03-nodiv-max'] = fx(two.max, 3);
  v['ch03-div-w'] = vec(row.weights.slice(0, 3), 3);
  v['ch03-div-max'] = fx(row.max, 3);
  // the same query's raw dot product with itself, to show a sign
  v['ch03-dot-terms'] = dotTerms(ex, q, 1).map((t) => fx(t, 4)).join(' + ');
  return v;
}

/** Values of the measured spread of random dot products (the scale study) and the 1/√d_k argument. */
export function scaleValues(study) {
  const v = {};
  for (const r of study) {
    v[`ch03-std-${r.dk}`] = fx(r.std, 1);
    v[`ch03-std-sc-${r.dk}`] = fx(r.stdScaled, 2);
    v[`ch03-sqrt-${r.dk}`] = fx(Math.sqrt(r.dk), 1);
    v[`ch03-maxraw-${r.dk}`] = fx(r.maxRaw, 2);
    v[`ch03-maxsc-${r.dk}`] = fx(r.maxScaled, 2);
  }
  v['ch03-sc-n'] = fmtInt(Number(study[0].n));
  v['ch03-sc-keys'] = String(study[0].keys);
  return v;
}

/** Values about the demo model: its size, the next-token guess for the running example, and the measured heads. */
export function demoValues(ctx, findings, next) {
  const { model } = ctx;
  const c = model.config;
  const v = {};
  v['ch03-demo-layers'] = String(c.nLayers);
  v['ch03-demo-heads'] = String(c.nHeads);
  v['ch03-demo-kv'] = String(c.nKVHeads);
  v['ch03-demo-d'] = String(c.dModel);
  v['ch03-demo-dk'] = String(c.dModel / c.nHeads);
  v['ch03-demo-ctx'] = String(c.contextLength);
  v['ch03-next-top'] = pieceLabel(next.top[0].token);
  v['ch03-next-p'] = fx(next.top[0].p, 2);
  const { n, stats, evenMax, rowMax } = findings;
  v['ch03-f-n'] = String(n);
  // a mean above 0.99 gets three digits, so that 0.995 does not read as 1.00
  const f2 = (x) => fx(x, x > 0.99 ? 3 : 2);
  const pair = (l, h, what) => ({ mean: f2(stats[l][h][what].mean), min: f2(stats[l][h][what].min) });
  const put = (key, l, h, what) => {
    const s = pair(l, h, what);
    v[`ch03-f-${key}`] = s.mean;
    v[`ch03-f-${key}-min`] = s.min;
  };
  put('l0h2-animal', 0, 2, 'animal'); put('l0h3-animal', 0, 3, 'animal');
  put('l1h2-verb', 1, 2, 'verb'); put('l1h3-verb', 1, 3, 'verb');
  put('l0h1-on', 0, 1, 'on');
  v['ch03-f-even'] = fx(evenMax, 2);
  v['ch03-f-abl-base'] = fx(findings.ablation.base, 2);
  v['ch03-f-abl-l0'] = fx(findings.ablation.l0, 2);
  v['ch03-f-abl-l1'] = fx(findings.ablation.l1, 2);
  v['ch03-f-abl-n'] = String(findings.ablation.n);
  v['ch03-f-rowmax-lo'] = fx(Math.min(...rowMax.flat()), 2);
  v['ch03-f-rowmax-hi'] = fx(Math.max(...rowMax.flat()), 2);
  return v;
}

/** The claims of the "what we measured" paragraph, as checks, so a retrained model cannot silently make the prose wrong. */
export function findingClaims(findings) {
  const { stats } = findings;
  const problems = [];
  const need = (cond, msg) => { if (!cond) problems.push(msg); };
  need(stats[0][2].animal.min > 0.8 && stats[0][3].animal.min > 0.8, 'layer 0 heads 2 and 3 should put at least 0.8 on the animal in every sentence');
  need(stats[1][2].verb.min > 0.8 && stats[1][3].verb.min > 0.8, 'layer 1 heads 2 and 3 should put at least 0.8 on the verb in every sentence');
  const a = findings.ablation;
  need(a.l0 < 0.5 * a.base, 'switching off layer 0 heads 2 and 3 should at least halve the probability of the favourite surface');
  need(a.l1 > 0.9 * a.base, 'switching off layer 1 heads 2 and 3 should not lower the probability of the favourite surface');
  need(stats[0][1].on.min > 0.6, 'layer 0 head 1 should put at least 0.6 on ␣on in every sentence');
  return problems;
}
