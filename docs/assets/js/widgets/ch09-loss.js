// Chapter 9 (Loss): the surprise meter, the sequence loss, the push of softmax + cross-entropy and the loss ruler.
// The surprise meter needs only math and is drawn at once; the others need the demo model, so they show a
// loading message until it has arrived.

import { h } from '../ui/util.js';
import { t, onLangChange } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import { Tensor, crossEntropy, noGrad } from '../engine/index.js';
import { nextToken } from '../model/inspect.js';
import S from '../i18n/ch09.js';
import { buildContext } from './ch09/context.js';
import { mountSurprise } from './ch09/surprise.js';
import { mountSequence, LOSS_SCALE } from './ch09/sequence.js';
import { mountGradient } from './ch09/gradient.js';
import { mountRuler } from './ch09/ruler.js';
import { analyse, pushAt, pushByFormula, rowScores, surprise, EXAMPLES, RUNNING } from './ch09/core.js';

const tr = (k, v) => t(S, k, v);
const q = (name) => document.querySelector(`[data-widget="${name}"]`);
const hosts = {
  surprise: q('ch09-surprise'), sequence: q('ch09-sequence'), gradient: q('ch09-gradient'), ruler: q('ch09-ruler'),
};
for (const host of Object.values(hosts)) host?.classList.add('ch09-widget');

const handles = {};
const LATE = ['sequence', 'gradient', 'ruler']; // the widgets that wait for the demo model
let placeholder = 'loading'; // 'loading', 'error', or null once they are mounted
function skeleton() {
  if (!placeholder) return;
  const error = placeholder === 'error';
  for (const k of LATE) hosts[k]?.replaceChildren(h('p', { class: ['widget-caption', error ? 'ch09-error' : ''], role: error ? 'alert' : null, text: tr(error ? 'ch09-error' : 'ch09-loading') }));
}

handles.surprise = hosts.surprise ? mountSurprise(hosts.surprise) : null;
skeleton();
onLangChange(skeleton);

const ready = buildContext().then((ctx) => {
  handles.ctx = ctx;
  placeholder = null;
  handles.sequence = hosts.sequence ? mountSequence(hosts.sequence, ctx) : null;
  handles.gradient = hosts.gradient ? mountGradient(hosts.gradient, ctx) : null;
  handles.ruler = hosts.ruler ? mountRuler(hosts.ruler, ctx) : null;
  const fill = () => fillValues(document.querySelector('article'), ctx.values, { digits: 3 });
  fill();
  onLangChange(fill);
  for (const host of Object.values(hosts)) if (host) host.dataset.ready = 'true';
  document.documentElement.dataset.ch09Ready = 'true';
  return ctx;
}).catch((err) => {
  console.error('ch09: could not start the widgets', err);
  placeholder = 'error';
  skeleton();
  throw err;
});

// A script hook for tests: wait for the widgets, then check the chapter's claims with the engine.
window.__ch09 = { ready, handles };
window.__check = {
  async run() {
    const ctx = await ready;
    const { model, tok } = ctx;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    const near = (a, b, tol) => Math.abs(a - b) <= tol;
    const V = model.config.vocabSize;
    const inSequence = (sel) => hosts.sequence.querySelector(sel);

    // 1. the sequence loss: the engine's crossEntropy against −log of the probabilities, and against nextToken
    const a = analyse(model, tok, RUNNING);
    const fromProbs = a.rows.reduce((s, r) => s - Math.log(r.p), 0) / a.N;
    ok(near(a.mean, fromProbs, 1e-5), `crossEntropy ${a.mean} differs from the mean of −log p ${fromProbs}`);
    ok(a.rows.length === a.n - 1, 'a text of n tokens should have n − 1 predictions');
    ok(near(a.rows.reduce((s, r) => s + r.loss, 0) / a.N, a.mean, 1e-5), 'the per-position losses do not average to the loss');
    let compared = 0, worstNext = 0;
    for (const r of a.rows) {
      const prefix = tok.decode(a.ids.subarray(0, r.t + 1));
      const again = tok.encode(prefix);
      if (again.length !== r.t + 1 || again.some((id, i) => id !== a.ids[i])) continue; // the prefix would be cut into other tokens
      const nt = nextToken(model, tok, prefix);
      worstNext = Math.max(worstNext, Math.abs(nt.probs[r.target] - r.p));
      compared++;
    }
    ok(compared === a.N, `only ${compared} of ${a.N} prefixes re-encode to the same tokens`);
    ok(worstNext < 1e-6, `nextToken and the sequence loss differ by ${worstNext}`);
    ok(near(a.product, Math.exp(-a.sum), 1e-5 * Math.max(1, a.product)), 'the product of the probabilities is not exp(−sum of the losses)');
    ok(near(a.perplexity, Math.exp(a.mean), 1e-9), 'perplexity is not e^L');

    // 2. a uniform guess costs ln V and has perplexity V
    const uniform = noGrad(() => crossEntropy(new Tensor(new Float32Array(V), [1, V]), Int32Array.of(7))).item();
    ok(near(uniform, Math.log(V), 1e-5), `uniform logits give ${uniform}, not ln V`);
    ok(near(Math.exp(uniform), V, 1e-2), 'uniform logits should give perplexity V');
    ok(ctx.ruler.untrained > 0.9 * Math.log(V) && ctx.ruler.untrained < 1.2 * Math.log(V), `the untrained model should start near ln V (${ctx.ruler.untrained})`);
    ok(ctx.valLoss > 0 && ctx.valLoss < Math.log(V) / 2, `the validation loss of the demo model looks wrong (${ctx.valLoss})`);

    // 3. the surprise curve: −ln p equals the engine's cross-entropy of two scores that give the right token probability p
    for (const p of [0.5, 0.1, 0.01]) {
      const z = new Tensor(Float32Array.of(Math.log(p / (1 - p)), 0), [1, 2]);
      ok(near(noGrad(() => crossEntropy(z, Int32Array.of(0))).item(), surprise(p), 1e-4), `crossEntropy of two scores for p = ${p}`);
    }
    handles.surprise.setP(0.1);
    const sr = handles.surprise.readout();
    ok(sr.nats === '2.30' && sr.bits === '3.32' && sr.options === '10', `the surprise readout at p = 0.1 is ${JSON.stringify(sr)}`);
    handles.surprise.setP(1);
    ok(handles.surprise.readout().nats === '0.00', 'p = 1 should cost nothing');
    for (const start of [0.1, 0.01]) { // every press of the slider's + button must change p
      handles.surprise.setP(start);
      const before = handles.surprise.state.p;
      hosts.surprise.querySelectorAll('.btn-step')[1].click();
      ok(handles.surprise.state.p > before, `the + button did not raise p from ${before}`);
    }
    handles.surprise.setP(0.5);

    // 4. the push of one position: the engine's backward equals p − y, sums to 0, and matches a finite difference
    let worstGrad = 0;
    for (let t = 0; t < a.N; t++) {
      const row = rowScores(a, t), target = a.targets[t];
      const { grad } = pushAt(row, target);
      const f = pushByFormula(row, target);
      let sum = 0;
      for (let j = 0; j < V; j++) { worstGrad = Math.max(worstGrad, Math.abs(grad[j] - f[j])); sum += grad[j]; }
      ok(near(sum, 0, 1e-5), `the pushes of position ${t} add up to ${sum}, not 0`);
      ok(grad[target] <= 0 && grad.every((g, j) => j === target || g >= 0), `signs of the pushes at position ${t}`);
    }
    ok(worstGrad < 1e-6, `the gradient differs from p − y by ${worstGrad}`);
    {
      const t = 1, row = rowScores(a, t), target = a.targets[t];
      const eps = 1e-2;
      const loss = (d) => { const r = Float32Array.from(row); r[target] += d; return noGrad(() => crossEntropy(new Tensor(r, [1, V]), Int32Array.of(target))).item(); };
      ok(near((loss(eps) - loss(-eps)) / (2 * eps), pushAt(row, target).grad[target], 2e-3), 'finite difference of the loss against the gradient');
    }
    {
      // the same through the whole model: only position 2 counts (mask), so the gradient of the model's own logits is p − y there and 0 elsewhere
      const t = 2, n = a.n;
      const logits = model.forward(a.ids, 1, n);
      const mask = new Float32Array(n); mask[t] = 1;
      const targets = Int32Array.from({ length: n }, (_, i) => (i < n - 1 ? a.ids[i + 1] : 0));
      crossEntropy(logits, targets, mask).backward();
      const f = pushByFormula(rowScores(a, t), a.targets[t]);
      let worst = 0;
      for (let j = 0; j < V; j++) worst = Math.max(worst, Math.abs(logits.grad[t * V + j] - f[j]));
      for (let i = 0; i < n; i++) if (i !== t) for (let j = 0; j < V; j++) worst = Math.max(worst, Math.abs(logits.grad[i * V + j]));
      model.zeroGrad();
      ok(worst < 1e-4, `through the whole model the gradient of the logits differs from p − y by ${worst}`);
    }

    // 5. the widgets show it
    const seq = handles.sequence;
    seq.setText(RUNNING, { lineBreak: false });
    ok(seq.rows().length === a.N, `the sequence widget should show ${a.N} rows, not ${seq.rows().length}`);
    ok(near(Number(seq.stats().loss), a.mean, 1e-3), 'the widget shows another loss than the engine');
    ok(near(Number(seq.stats().ppl), a.perplexity, 1e-2), 'the widget shows another perplexity');
    seq.setText(RUNNING, { lineBreak: true });
    ok(seq.rows().length === a.N + 1, 'a line break in front should add one prediction');
    seq.setText(EXAMPLES.find((e) => e.id === 'scrambled').text, { lineBreak: false });
    ok(inSequence('.ch09-track.is-over') !== null, `a loss above ${LOSS_SCALE} should be marked as running off the bar`);
    seq.setText('');
    ok(hosts.sequence.dataset.state === 'empty', 'empty text should show the empty message');
    seq.setText('a');
    ok(hosts.sequence.dataset.state === 'short', 'one token should show the short message');
    seq.setText('The cat sat on the mat. '.repeat(12));
    ok(seq.last.cut > 0 && seq.rows().length === model.config.contextLength - 1, 'long text should keep the last context-length tokens');
    seq.setText(RUNNING, { lineBreak: false });

    const gr = handles.gradient;
    gr.select('running', 1);
    ok(gr.rows().length === 1 + 6 + 1, 'the gradient widget should show the real token, six others and the rest');
    ok(Number(hosts.gradient.dataset.maxdiff) < 1e-6, 'the widget gradient differs from p − y');
    ok(gr.view.shown[0].push < 0 && gr.view.shown.slice(1).every((s) => s.push > 0), 'the real token is pushed up, the others down');
    gr.select('running', 4);
    ok(hosts.gradient.dataset.position === '4', 'choosing a position should show it');
    gr.select('running', 1);
    ok(handles.ruler.rows().length === 7, 'the loss ruler should have seven rows');

    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    return {
      ok: problems.length === 0,
      details: problems.length ? problems.join('; ')
        : `loss ${a.mean.toFixed(4)} = engine crossEntropy = mean of −log p (nextToken agrees to ${worstNext.toExponential(1)}); gradient = p − y (largest difference ${worstGrad.toExponential(1)}); uniform guess ln V = ${uniform.toFixed(3)}`,
    };
  },
};
