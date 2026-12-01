// Every number of the chapter's prose, computed with the engine. The page marks the place with <span data-value="key">
// and ui/values.js fills it. DOM-free.

import { CHAIN, chainRun } from './core-chain.js';
import { blockExample, softmaxCrossEntropyExample } from './core-blocks.js';
import { engineBackwardOrder, engineGrads, gradsInReverseTapeOrder, matmulCounts } from './core-toy.js';
import { FD_WEIGHTS, FD_TOLERANCE } from './core-fd.js';
import { deepCurves, DEEP } from './core-deep.js';
import { fx, fxTrim, sci, nice } from './format.js';
import { fmtInt } from '../../ui/util.js';
import { joinList } from '../../ui/words.js';
import S from '../../i18n/ch10.js';

const arr = (a, d = 2) => `[${Array.from(a).map((v) => fx(v, d)).join(', ')}]`;
const rows = (data, cols, d = 2) => {
  const out = [];
  for (let i = 0; i < data.length; i += cols) out.push(arr(data.slice(i, i + cols), d));
  return out.join(', ');
};
const softmaxPlain = (x) => { const m = Math.max(...x); const e = x.map((v) => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
const int = fmtInt;

// Prose values that can be 0, as formatted numbers: wordValues writes a 0 in words ('ch10-exactly-zero') in the page's language.
const maybeZero = {};
const zeroable = (key, text) => { maybeZero[key] = text; return text; };
const exactly = (text, lang) => (text === '0' ? S['ch10-exactly-zero'][lang] ?? S['ch10-exactly-zero'].en : text);

/** The prose values that contain a word ("a and b", a 0 in words): built again, in the new language, when the language changes. */
export function wordValues(bench, lang = 'en') {
  const r32 = bench.bestRange('32'), r64 = bench.bestRange('64');
  const out = {
    'ch10-fd-best-32': joinList([sci(r32.lo, 0), sci(r32.hi, 0)], 'and', lang),
    'ch10-fd-best-64': joinList([sci(r64.lo, 0), sci(r64.hi, 0)], 'and', lang),
  };
  for (const [key, text] of Object.entries(maybeZero)) out[key] = exactly(text, lang);
  return out;
}

export function proseValues({ run, bench }) {
  const V = {};
  const facts = {};

  // ----- the chain example at its starting numbers -----
  const c = chainRun(CHAIN.start);
  const { value: v, grad: g } = c;
  Object.assign(V, {
    'ch10-c-x': fxTrim(v.x), 'ch10-c-w': fxTrim(v.w), 'ch10-c-b': fxTrim(v.b), 'ch10-c-y': fxTrim(v.y),
    'ch10-c-p': fxTrim(v.p), 'ch10-c-z': fxTrim(v.z), 'ch10-c-d': fxTrim(v.d), 'ch10-c-L': fxTrim(v.L),
    'ch10-c-gd': fxTrim(g.d), 'ch10-c-gz': fxTrim(g.z), 'ch10-c-gp': fxTrim(g.p),
    'ch10-c-gw': fxTrim(g.w), 'ch10-c-gx': fxTrim(g.x), 'ch10-c-gb': fxTrim(g.b),
  });
  // a step of 0.01 in w, to show what "gradient" means: the loss after and the loss predicted by gradient × step
  const bump = 0.01;
  const after = chainRun({ ...CHAIN.start, w: CHAIN.start.w + bump }).value.L;
  Object.assign(V, {
    'ch10-c-bump': String(bump), 'ch10-c-L-after': fx(after, 4), 'ch10-c-L-pred': fx(v.L + g.w * bump, 4), 'ch10-c-dL': fx(g.w * bump, 3),
  });

  // ----- the toy graph -----
  const mm = matmulCounts(run);
  const order = engineBackwardOrder(run);
  const rev = run.ops.map((n) => n.id).reverse();
  const differ = order.filter((id, i) => id !== rev[i]).length;
  const eg = engineGrads(run), rg = gradsInReverseTapeOrder(run);
  let worst = 0;
  eg.forEach((p, i) => p.grad.forEach((x, j) => { worst = Math.max(worst, Math.abs(x - rg[i].grad[j])); }));
  engineGrads(run); // leave the engine's own gradients on the model
  const nodes = run.tape.nodes;
  facts.orderDiffer = differ; facts.orderGradWorst = worst;
  Object.assign(V, {
    'ch10-toy-ops': String(run.nOps), 'ch10-toy-nodes': String(nodes.length), 'ch10-toy-leaves': String(nodes.length - run.nOps),
    'ch10-toy-tensors': String(run.nParamTensors), 'ch10-toy-numbers': int(run.nParamNumbers),
    'ch10-toy-loss': fx(run.lossValue, 3),
    'ch10-toy-differ': String(differ), 'ch10-toy-worst': zeroable('ch10-toy-worst', sci(worst, 0)),
    'ch10-toy-mm-products': String(mm.products), 'ch10-toy-mm-fwd': int(mm.forward), 'ch10-toy-mm-bwd': int(mm.backward),
    'ch10-toy-mm-ratio': fxTrim(mm.backward / mm.forward, 2),
    'ch10-toy-mm-total': fxTrim(1 + mm.backward / mm.forward, 2),
    'ch10-toy-forward-passes': int(run.nParamNumbers + 1), 'ch10-toy-forward-passes-central': int(2 * run.nParamNumbers),
  });
  // the gradient on the logits of the first position
  const logitsNode = nodes.find((n) => n.op === 'matmul' && n.path === 'lm_head');
  const V0 = 6, T = run.ex.input.length;
  const logits = Array.from(logitsNode.tensor.data);
  const gl = Array.from(logitsNode.tensor.grad);
  const probs = [];
  for (let t = 0; t < T; t++) probs.push(softmaxPlain(logits.slice(t * V0, (t + 1) * V0)));
  let ceWorst = 0;
  for (let t = 0; t < T; t++) for (let j = 0; j < V0; j++) ceWorst = Math.max(ceWorst, Math.abs(gl[t * V0 + j] - (probs[t][j] - (run.ex.target[t] === j ? 1 : 0)) / T));
  facts.ceWorst = ceWorst;
  Object.assign(V, {
    'ch10-toy-T': String(T), 'ch10-toy-V': String(V0),
    'ch10-toy-first-in': run.words[0], 'ch10-toy-first-target': run.targets[0],
    'ch10-toy-p0': arr(probs[0], 3), 'ch10-toy-g0': arr(gl.slice(0, V0), 3),
    'ch10-toy-ce-worst': zeroable('ch10-toy-ce-worst', sci(ceWorst, 0)),
  });

  // ----- building blocks (the first example of each) -----
  const mmEx = blockExample('matmul');
  const [A, B] = mmEx.inputs;
  Object.assign(V, {
    'ch10-mm-A': rows(A.data, 3, 1), 'ch10-mm-B': rows(B.data, 2, 1), 'ch10-mm-C': rows(mmEx.output.data, 2, 2),
    'ch10-mm-dC': rows(mmEx.upstream.data, 2, 1), 'ch10-mm-dA': rows(mmEx.grads[0].data, 3, 2), 'ch10-mm-dB': rows(mmEx.grads[1].data, 2, 2),
    'ch10-mm-dA-first': fx(mmEx.grads[0].data[0], 2),
    'ch10-mm-dA-calc': `${fx(mmEx.upstream.data[0], 1)} × ${fx(B.data[0], 1)} + (${fx(mmEx.upstream.data[1], 1)}) × ${fx(B.data[1], 1)}`,
    'ch10-mm-diff': zeroable('ch10-mm-diff', sci(mmEx.ruleDiff, 0)),
  });
  const smEx = blockExample('softmax');
  Object.assign(V, {
    'ch10-sm-x': arr(smEx.inputs[0].data, 1), 'ch10-sm-y': arr(smEx.output.data, 3), 'ch10-sm-g': arr(smEx.upstream.data, 1),
    'ch10-sm-dx': arr(smEx.grads[0].data, 3), 'ch10-sm-sum': zeroable('ch10-sm-sum', sci(Math.abs(smEx.gradSum), 0)),
  });
  const ce = softmaxCrossEntropyExample();
  Object.assign(V, {
    'ch10-ce-logits': arr(ce.logits, 1), 'ch10-ce-p': arr(ce.p, 3), 'ch10-ce-target': String(ce.target), 'ch10-ce-loss': fx(ce.loss, 3),
    'ch10-ce-grad': arr(ce.grad, 3), 'ch10-ce-rule': arr(ce.rule, 3),
  });
  const nmEx = blockExample('norm');
  Object.assign(V, { 'ch10-nm-dot': fx(nmEx.xDotGrad, 4) });

  // ----- finite differences -----
  const w = FD_WEIGHTS[0];
  const m64 = bench.measure('64', w, 1e-3);
  const m64b = bench.measure('64', w, 1e-5);
  const m32 = bench.measure('32', w, 1e-2);
  Object.assign(V, {
    'ch10-fd-w0': fx(m64.w0, 4), 'ch10-fd-L0': fx(m64.L0, 9), 'ch10-fd-Lp': fx(m64.Lp, 9), 'ch10-fd-Lm': fx(m64.Lm, 9),
    'ch10-fd-central': fx(m64.central, 7), 'ch10-fd-grad': fx(m64.analytic, 7), 'ch10-fd-h': '0.001',
    'ch10-fd-err-64': sci(m64b.errCentral, 0), 'ch10-fd-err-32': sci(m32.errCentral, 0),
    'ch10-fd-tol-64': sci(FD_TOLERANCE['64'].tol, 0), 'ch10-fd-tol-32': sci(FD_TOLERANCE['32'].tol, 0),
    'ch10-fd-cbrt-32': sci(Math.cbrt(2 ** -24), 0), 'ch10-fd-cbrt-64': sci(Math.cbrt(2 ** -53), 0),
  });
  Object.assign(V, wordValues(bench));

  // ----- deep stacks (one random draw each, and the median of other draws) -----
  const DEPTH = 32;
  const d = (gain, residual) => deepCurves({ gain, depth: DEPTH, residual });
  const a = d(0.8, false), b = d(1, false), c12 = d(1.2, false), r = d(0.8, true);
  Object.assign(V, {
    'ch10-deep-width': String(DEEP.width), 'ch10-deep-draws': String(DEEP.draws), 'ch10-deep-depth-p': String(DEPTH),
    'ch10-deep-gain-a': '0.8', 'ch10-deep-gain-b': '1.0', 'ch10-deep-gain-c': '1.2', 'ch10-deep-gain-r': '0.8',
    'ch10-deep-a-ratio': nice(a.ratio), 'ch10-deep-a-typical': nice(a.typicalRatio),
    'ch10-deep-b-ratio': nice(b.ratio), 'ch10-deep-b-typical': nice(b.typicalRatio),
    'ch10-deep-c-ratio': nice(c12.ratio), 'ch10-deep-c-typical': nice(c12.typicalRatio),
    'ch10-deep-r-ratio': nice(r.ratio), 'ch10-deep-r-typical': nice(r.typicalRatio),
  });
  return { values: V, facts };
}
