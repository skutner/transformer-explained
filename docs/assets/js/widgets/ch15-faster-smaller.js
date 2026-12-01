// Chapter 15 (Faster and smaller): the speculative decoding simulation, its numerical check, and the quantization of the real demo model.
// The speculative widgets need only the demo model and counts from the training text; the quantization widget also waits for the
// measurements (loss on held-out text and so on), so it shows a loading message until they are done.

import { h, fmtInt } from '../ui/util.js';
import { t, onLangChange } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import S from '../i18n/ch15.js';
import * as SC from './ch15/spec-core.js';
import * as QC from './ch15/quant-core.js';
import { buildContext, measure, buildValues } from './ch15/context.js';
import { mountSpeculative, mountSpecCheck } from './ch15/speculative.js';
import { mountQuantize } from './ch15/quantize.js';

const tr = (k, v) => t(S, k, v);
const q = (name) => document.querySelector(`[data-widget="${name}"]`);
const hosts = { spec: q('ch15-speculative'), check: q('ch15-spec-check'), quant: q('ch15-quantize') };
for (const host of Object.values(hosts)) host?.classList.add('ch15-widget');

const handles = {};
// The loading and error notes follow a language change until the widgets replace them.
let phase = 'loading';   // 'loading' | 'ready' | 'error'
function skeleton(first = false) {
  if (phase === 'ready') return;
  const failed = phase === 'error';
  // while loading, every widget that has not mounted yet shows the note (the speculative ones replace it as soon as they mount)
  const waiting = [hosts.quant, !handles.spec && hosts.spec, !handles.check && hosts.check].filter(Boolean);
  for (const host of first || failed ? Object.values(hosts) : waiting) {
    host?.replaceChildren(h('p', { class: ['widget-caption', failed && 'ch15-error'], role: failed ? 'alert' : null, text: failed ? tr('ch15-error') : tr('ch15-loading') }));
  }
}
skeleton(true);
onLangChange(() => skeleton());

const ready = buildContext().then(async (ctx) => {
  handles.ctx = ctx;
  if (hosts.spec) handles.spec = mountSpeculative(hosts.spec, ctx);
  if (hosts.check) handles.check = mountSpecCheck(hosts.check, ctx);
  await measure(ctx); // fills ctx.measured and ctx.values, in small pieces
  phase = 'ready';
  if (hosts.quant) handles.quant = mountQuantize(hosts.quant, ctx);
  const fill = () => { ctx.values = buildValues(ctx); fillValues(document.querySelector('article'), ctx.values, { digits: 3 }); };
  fill();
  onLangChange(fill);
  for (const host of Object.values(hosts)) if (host) host.dataset.ready = 'true';
  document.documentElement.dataset.ch15Ready = 'true';
  return ctx;
}).catch((err) => {
  console.error('ch15: could not start the widgets', err);
  phase = 'error';
  skeleton();
  throw err;
});

// A script hook for tests: wait for the widgets, then check the chapter's claims with the engine. Seeds are fixed, so the result is repeatable.
window.__ch15 = { ready, handles };
window.__check = {
  async run() {
    const ctx = await ready;
    const { model, tok, V, measured: m, target, drafts } = ctx;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    const near = (a, b, tol) => Math.abs(a - b) <= tol;
    const notes = [];

    // 1. the acceptance rule on a fixed example, and on the widget's own rounds
    ok(SC.acceptChance(0.5, 0.25) === 1 && SC.acceptChance(0.1, 0.4) === 0.25, 'acceptChance is not min(1, p/q) on the fixed example');
    const p4 = Float64Array.of(0.5, 0.3, 0.2, 0), q4 = Float64Array.of(0.2, 0.4, 0.1, 0.3);
    ok(near(SC.acceptanceMass(p4, q4), 0.6, 1e-12), 'Σ min(p, q) on the fixed example should be 0.6');
    ok(Array.from(SC.residual(p4, q4)).map((x) => +x.toFixed(9)).join() === '0.75,0,0.25,0', 'the residual on the fixed example should be [0.75, 0, 0.25, 0]');
    const spec = handles.spec;
    spec.set({ prompt: 'cat', draft: 'bigram', k: 4 });
    spec.step();
    ok(spec.guesses().length === 4 && spec.state.stage === 1, 'step 1 should show 4 guesses');
    spec.step();
    ok(spec.state.stage === 2, 'step 2 is the target pass');
    spec.step();
    ok(spec.state.stage === 3, 'step 3 decides');
    const round = spec.state.round;
    ok(round.p.length === 5, 'one pass should give k + 1 = 5 lists of probabilities');
    round.steps.forEach((st, i) => {
      if (st.status === 'skipped') return;
      ok(st.chance === Math.min(1, st.p / st.q), `guess ${i}: chance is not min(1, p/q)`);
      ok((st.status === 'accepted') === (st.u < st.chance), `guess ${i}: verdict does not follow u < chance`);
    });
    ok(round.emitted.length >= 1 && round.emitted.length <= 5, 'a round should give 1 to k + 1 tokens');
    ok(spec.statsText().rounds === '1' && spec.statsText().tokens === String(round.emitted.length), 'the counters should show the first round');
    spec.reset();

    // 2. the output follows the target: first-token chi-square at the running example (the page's own run) and through the widget
    const first = m.first.runs;
    ok(first.speculative.chi.pValue > 0.001, `the rule does not fit the target (χ² ${first.speculative.chi.stat.toFixed(1)}, p ${first.speculative.chi.pValue})`);
    ok(first.draft.chi.pValue < 1e-6, 'the draft alone should be far from the target');
    ok(first.wrong.chi.pValue < 1e-6, 'a rejection replaced from p instead of the residual should fail the test');
    for (const draft of ['unigram', 'bigram', 'trigram']) {
      handles.check.state.draft = draft;
      handles.check.runTrials();
      const v = handles.check.verdicts();
      ok(v.speculative === true && v.draft === false && v.wrong === false, `${draft} draft: verdicts ${JSON.stringify(v)} (the rule should fit; the draft alone and the wrong fix should not)`);
    }
    handles.check.reset(); // back to the default start, draft and first run

    // 3. measured acceptance against Σ min(p, q), and the formula
    for (const name of SC.DRAFTS) {
      const r = m.spec[name];
      ok(r.tokensPerPass >= 1 && r.tokensPerPass <= 5, `${name}: tokens per pass ${r.tokensPerPass} is outside [1, k + 1]`);
      ok(near(r.alpha, r.alphaExact, 0.08), `${name}: measured acceptance ${r.alpha.toFixed(3)} against Σ min(p, q) ${r.alphaExact.toFixed(3)}`);
      ok(near(r.tokensPerPass, r.formula, 0.35), `${name}: ${r.tokensPerPass.toFixed(2)} tokens per pass against the formula's ${r.formula.toFixed(2)}`);
    }
    ok(m.spec.unigram.tokensPerPass < m.spec.bigram.tokensPerPass, 'a draft with no context should do worse than one that sees the last token');
    ok(m.spec.bigram.tokensPerPass > 2, `the bigram draft should give clearly more than 2 tokens per pass, not ${m.spec.bigram.tokensPerPass.toFixed(2)}`);
    notes.push(`bigram draft: ${m.spec.bigram.tokensPerPass.toFixed(2)} tokens per pass, acceptance ${m.spec.bigram.alpha.toFixed(3)} (Σ min(p, q): ${m.spec.bigram.alphaExact.toFixed(3)})`);

    // 4. quantization: the sizes agree with the engine (plus the scales), the dequantised weights are q × s, the losses are the engine's
    for (const f of QC.FORMATS.slice(1)) {
      const sz = m.sizes[f.id];
      ok(sz.engineBytes === ctx.models[f.id].quantization.bytesQuantized, `${f.id}: size without scales ${sz.engineBytes} differs from the engine's ${ctx.models[f.id].quantization.bytesQuantized}`);
      ok(sz.bytes === sz.engineBytes + 4 * sz.scales, `${f.id}: the scales are not added correctly`);
    }
    ok(m.sizes.fp32.bytes === 4 * model.paramCount(), 'the float32 size should be 4 bytes per number');
    for (const bits of [8, 4]) {
      for (const name of ['block0.attn.q.weight', 'lm_head.weight', 'wte.weight']) {
        const v = QC.matrixView(model, name, bits);
        let bad = 0;
        for (let i = 0; i < v.q.length; i++) if (v.dequant.data[i] !== Math.fround(v.q[i] * v.scale[v.channelOf(i)])) bad++;
        ok(bad === 0, `${name}, ${bits} bits: ${bad} dequantised weights differ from q × s`);
      }
    }
    const few = ctx.windows.slice(0, 4);
    for (const f of QC.FORMATS) {
      const a = few.reduce((s, w) => s + QC.windowLoss(ctx.models[f.id], w), 0);
      const b = few.reduce((s, w) => s + QC.windowLossFromLogits(ctx.models[f.id], w), 0);
      ok(near(a, b, 1e-5), `${f.id}: loss differs between the engine's loss and the logits route`);
    }
    const dl8 = m.loss.int8 - m.loss.fp32, dl4 = m.loss.int4 - m.loss.fp32;
    ok(Math.abs(dl8) < 0.002, `int8 changes the loss by ${dl8.toFixed(4)}, more than the page says ("hardly changes")`);
    ok(dl4 > 0 && dl4 < 0.03 && dl4 > Math.abs(dl8), `int4 changes the loss by ${dl4.toFixed(4)}; the page says a small rise, larger than int8's`);
    ok(m.next.int8.top[0].id === m.next.fp32.top[0].id && m.next.int4.top[0].id === m.next.fp32.top[0].id, 'the most likely next token should be the same in all three formats');
    ok(m.same.int8 >= m.same.int4, 'int8 should reproduce the float32 text at least as often as int4');
    const cards = handles.quant.formatCards();
    ok(cards.int4.bytes === `${fmtInt(m.sizes.int4.bytes)} B`, 'the int4 card shows another size than the measurement');
    ok(Math.abs(Number(cards.int8.loss) - m.loss.int8) < 6e-6, 'the int8 card shows another loss than the measurement');
    notes.push(`loss ${m.loss.fp32.toFixed(4)} / int8 ${m.loss.int8.toFixed(4)} / int4 ${m.loss.int4.toFixed(4)}; sizes ${m.sizes.fp32.bytes} / ${m.sizes.int8.bytes} / ${m.sizes.int4.bytes} B`);

    // 5. the widget on a changed setting, and the prose values
    handles.quant.set({ matrix: 'wte.weight', bits: 8, view: 'matrix' });
    ok(handles.quant.data.hist.levels.length === 255, 'int8 should have 255 grid positions');
    handles.quant.set({ matrix: 'block0.attn.q.weight', bits: 4, view: 'channel', channel: 3 });
    ok(handles.quant.data.hist.levels.length === 15 && handles.quant.data.hist.n === 64, 'int4 should have 15 grid positions and one channel of this matrix 64 weights');
    handles.quant.set({ matrix: 'block0.attn.q.weight', bits: 4, view: 'channel', channel: 0 });
    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    return { ok: problems.length === 0, details: problems.length ? problems.join('; ') : notes.join('; ') };
  },
};
