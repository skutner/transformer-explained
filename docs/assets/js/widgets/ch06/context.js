// Everything the chapter's widgets and its prose numbers need, computed once from the demo model and the engine.

import { getDemoModel } from '../../model/demo.js';
import { tokens } from '../../model/inspect.js';
import { fx, lineText } from './strip.js';
import { fmtInt } from '../../ui/util.js';
import { t, joinList } from '../../ui/i18n.js';
import S from '../../i18n/ch06.js';
import { ACTS, evalAct, pointAt } from './acts.js';
import { exampleMatrices, matrixRows, exampleRun, EXAMPLE_X0, FIT, Fit, fitData, trainAll } from './fit.js';
import { GPT } from '../../engine/index.js';
import { mlpTape, mlpStages, mlpReference, maxDiff, paramCounts, RUNNING } from './mlp.js';

/** A (token, block) pair is "sparse" when this share of the 171 product numbers is below this share of the largest one. */
const SMALL_OF_MAX = 0.1;
const SPARSE_SHARE = 0.9;

const idle = () => new Promise((r) => (window.requestIdleCallback ? window.requestIdleCallback(() => r(), { timeout: 300 }) : setTimeout(r, 30)));
const int = fmtInt;

/** Printable form of a token piece: a leading space becomes the visible-space mark. */
export function pieceLabel(piece) {
  if (piece === ' ') return '␣';
  return piece.startsWith(' ') ? '␣' + piece.slice(1) : piece;
}

/** Lowest point of an activation between -4 and 0 and the highest slope, from a fine grid (engine values and slopes). */
function extremes(act) {
  const n = 8000;
  const xs = Float64Array.from({ length: n + 1 }, (_, i) => -4 + (8 * i) / n);
  const { value, slope } = evalAct(act, xs);
  let lo = 0, hi = 0;
  for (let i = 0; i <= n; i++) { if (value[i] < value[lo]) lo = i; if (slope[i] > slope[hi]) hi = i; }
  return { minX: xs[lo], minV: value[lo], maxSlopeX: xs[hi], maxSlope: slope[hi] };
}

export async function buildContext() {
  const { model, tokenizer: tok } = await getDemoModel();
  await idle();
  const running = tokens(tok, RUNNING.en);
  const tape = mlpTape(model, running.ids);
  const labels = Array.from(running.ids, (id) => pieceLabel(tok.vocab[id]));
  const d = model.config.dModel, hidden = model.config.mlpHidden;
  const ctx = { model, tok, d, hidden, ids: running.ids, labels, oneToken: { model, labels, tape } };
  const { values, words } = proseValues(ctx, tape);
  ctx.values = values;
  // Values that contain words ("has no", "a and b") are built again when the language changes.
  ctx.refreshWords = () => Object.assign(ctx.values, words());
  return ctx;
}

/** Every number of the prose. The page marks the place with <span data-value="key">; ui/values.js fills it. */
function proseValues(ctx, tape) {
  const { model, tok, d, hidden, labels, ids } = ctx;
  const cfg = model.config;
  const V = {};
  const vec = (a, n = 3, digits = 3) => `[${Array.from(a).slice(0, n).map((v) => fx(v, digits)).join(', ')}${a.length > n ? ', …' : ''}]`;
  const rowText = (rows, digits = 2) => `[${rows.map((r) => `[${r.map((v) => fx(v, digits)).join(', ')}]`).join(', ')}]`;

  // ----- sizes -----
  const counts = paramCounts(model);
  Object.assign(V, {
    'ch06-d': String(d),
    'ch06-hidden': String(hidden),
    'ch06-layers': String(cfg.nLayers),
    'ch06-4d': String(4 * d),
    'ch06-8d3': ((8 * d) / 3).toFixed(2),
    'ch06-n-tokens': String(ids.length),
    'ch06-params-gated': int(3 * d * hidden),
    'ch06-params-plain': int(2 * d * 4 * d),
    'ch06-params-diff': int(3 * d * hidden - 2 * d * 4 * d),
    'ch06-params-mlp': int(counts.mlp),
    'ch06-params-attn': int(counts.attn),
    'ch06-params-block': int(counts.block),
    'ch06-share-block': `${(100 * counts.mlp / counts.block).toFixed(0)}%`,
    'ch06-params-total': int(counts.total),
    'ch06-share-total': `${(100 * (counts.mlp * cfg.nLayers) / counts.total).toFixed(0)}%`,
  });

  // ----- activations -----
  const p1 = pointAt(1), pm1 = pointAt(-1), p0 = pointAt(0);
  const ex = Object.fromEntries(ACTS.map((a) => [a.id, extremes(a)]));
  Object.assign(V, {
    'ch06-relu-1': fx(p1.relu.value), 'ch06-gelu-1': fx(p1.gelu.value, 3), 'ch06-silu-1': fx(p1.silu.value, 3),
    'ch06-relu-m1': fx(pm1.relu.value), 'ch06-gelu-m1': fx(pm1.gelu.value, 3), 'ch06-silu-m1': fx(pm1.silu.value, 3),
    'ch06-relu-s1': fx(p1.relu.slope), 'ch06-gelu-s1': fx(p1.gelu.slope, 3), 'ch06-silu-s1': fx(p1.silu.slope, 3),
    'ch06-relu-sm1': fx(pm1.relu.slope), 'ch06-gelu-sm1': fx(pm1.gelu.slope, 3), 'ch06-silu-sm1': fx(pm1.silu.slope, 3),
    'ch06-relu-s0': fx(p0.relu.slope, 0), 'ch06-gelu-s0': fx(p0.gelu.slope), 'ch06-silu-s0': fx(p0.silu.slope),
    'ch06-gelu-min': fx(ex.gelu.minV, 2), 'ch06-gelu-min-x': fx(ex.gelu.minX, 2),
    'ch06-silu-min': fx(ex.silu.minV, 2), 'ch06-silu-min-x': fx(ex.silu.minX, 2),
    'ch06-gelu-maxslope': fx(ex.gelu.maxSlope, 2), 'ch06-silu-maxslope': fx(ex.silu.maxSlope, 2),
    'ch06-gelu-4': fx(pointAt(-4).gelu.value, 4), 'ch06-silu-4': fx(pointAt(-4).silu.value, 3),
  });

  // ----- collapse example -----
  const m = exampleMatrices();
  const r = exampleRun(m, EXAMPLE_X0);
  Object.assign(V, {
    'ch06-ex-x': `[${EXAMPLE_X0.map((v) => fx(v, 1)).join(', ')}]`,
    'ch06-ex-W1': rowText(matrixRows(m.W1)), 'ch06-ex-W2': rowText(matrixRows(m.W2)), 'ch06-ex-W': rowText(matrixRows(m.W)),
    'ch06-ex-h': vec(r.hidden, 3, 2), 'ch06-ex-y2': vec(r.twoStep, 2, 3), 'ch06-ex-y1': vec(r.oneStep, 2, 3),
    'ch06-ex-hrelu': vec(r.activated, 3, 2), 'ch06-ex-yrelu': vec(r.withRelu, 2, 3),
  });

  // ----- the fit -----
  const fits = Object.fromEntries(trainAll(['none', ...ACTS.map((a) => a.id)]).map((f) => [f.kind, f]));
  const line = fits.none.collapsed();
  // the best straight line through the dots (least squares) and the activated networks from other starting numbers
  const { xs: fx_, ys: fy_ } = fitData();
  const nPts = fx_.length, mx = fx_.reduce((a, b) => a + b) / nPts, my = fy_.reduce((a, b) => a + b) / nPts;
  let sxy = 0, sxx = 0;
  for (let i = 0; i < nPts; i++) { sxy += (fx_[i] - mx) * (fy_[i] - my); sxx += (fx_[i] - mx) ** 2; }
  const slope = sxy / sxx, shift = my - slope * mx;
  const bestLine = fy_.reduce((s2, y, i) => s2 + (y - (slope * fx_[i] + shift)) ** 2, 0) / nPts;
  const others = [];
  for (const seed of [1, 2, 3, 4, 5]) for (const a of ACTS) { const f = new Fit(a.id, { seed }); for (let k = 0; k < FIT.steps; k++) f.step(); others.push(f.loss); }
  Object.assign(V, {
    'ch06-fit-hidden': String(FIT.hidden), 'ch06-fit-steps': String(FIT.steps), 'ch06-fit-points': String(FIT.points),
    'ch06-fit-err-none': fits.none.loss.toFixed(2),
    'ch06-fit-err-relu': fits.relu.loss.toFixed(3), 'ch06-fit-err-gelu': fits.gelu.loss.toFixed(3), 'ch06-fit-err-silu': fits.silu.loss.toFixed(3),
    'ch06-fit-err-line': bestLine.toFixed(2),
    'ch06-fit-line': lineText(line.slope, line.shift),
  });

  // ----- one token -----
  const cat = ids.findIndex((_, i) => labels[i] === '␣cat');
  const blk = model.blocks[0];
  const row = tape[0].input[cat];
  const s = mlpStages(blk, row);
  const ref = mlpReference(blk, row);
  const big = Math.max(...Array.from(s.hidden, Math.abs));
  const small = Array.from(s.hidden).filter((v) => Math.abs(v) < 0.1 * big).length;
  // how often one or a few numbers dominate the product: every token, every block, in the trained and in an untrained model
  const countSparse = (m, tp) => {
    let pairs = 0, sparse = 0;
    for (let b = 0; b < m.blocks.length; b++) {
      for (let i = 0; i < ids.length; i++) {
        const a = Array.from(mlpStages(m.blocks[b], tp[b].input[i]).hidden, Math.abs);
        const top = Math.max(...a);
        pairs += 1;
        if (a.filter((v) => v < SMALL_OF_MAX * top).length >= SPARSE_SHARE * hidden) sparse += 1;
      }
    }
    return { pairs, sparse };
  };
  const { pairs, sparse } = countSparse(model, tape);
  const untrained = new GPT({ ...cfg }); // the same sizes and seed the demo model started from
  const untrainedSparse = countSparse(untrained, mlpTape(untrained, ids)).sparse;
  Object.assign(V, {
    'ch06-pairs': String(pairs),
    'ch06-sparse-pairs': String(sparse),
    'ch06-sparse-pct': `${Math.round(100 * SPARSE_SHARE)}%`,
    'ch06-untrained-sparse': String(untrainedSparse),
    'ch06-cat-pos': String(cat),
    'ch06-cat-x': vec(row, 4, 3),
    'ch06-cat-gate0': fx(s.gate[0], 3), 'ch06-cat-act0': fx(s.act[0], 3), 'ch06-cat-up0': fx(s.up[0], 3), 'ch06-cat-hidden0': fx(s.hidden[0], 3),
    'ch06-cat-hidden': vec(s.hidden, 4, 3),
    'ch06-cat-out0': fx(s.out[0], 3), 'ch06-cat-out': vec(s.out, 4, 3),
    'ch06-cat-small': String(small),
    'ch06-cat-big': fx(big, 2),
  });
  const diff = maxDiff(s.out, ref);
  const lo = Math.min(...others), hi = Math.max(...others);
  const words = () => ({
    'ch06-bias': t(S, cfg.bias ? 'ch06-has' : 'ch06-has-no'),
    'ch06-fit-err-range': joinList([lo.toFixed(3), hi.toFixed(3)]),
    'ch06-cat-diff': diff === 0 ? t(S, 'ch06-exactly-0') : diff.toExponential(1),
  });
  Object.assign(V, words());
  void tok;
  return { values: V, words };
}
