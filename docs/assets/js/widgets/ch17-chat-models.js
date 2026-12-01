// Chapter 17 (Making a chat model): the chat template and loss mask, the RLHF and DPO diagrams, the live LoRA
// fine-tune (in a worker) and the DPO numbers. The diagrams need only the width they are given; the others need
// the demo model, so they show a loading message until it has arrived.

import { h, fmtInt } from '../ui/util.js';
import { t, onLangChange } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import { getDemoModel } from '../model/demo.js';
import { nextToken } from '../model/inspect.js';
import { noGrad } from '../engine/index.js';
import S from '../i18n/ch17.js';
import { mountDiagrams } from './ch17/diagrams.js';
import { mountTemplate } from './ch17/template.js';
import { mountLora } from './ch17/lora.js';
import { mountDpo } from './ch17/dpo.js';
import { createLoraClient } from './ch17/lora-client.js';
import { fetchModelFiles } from './ch17/lora-run.js';
import { bus } from './ch17/lora-bus.js';
import { templateFacts, arithmeticFacts, loraFacts, continuesWord } from './ch17/facts.js';
import { EXAMPLES, chatTokens, maskedLoss, gradientShares, counted } from './ch17/template-core.js';
import { LoraSession, TARGET_SETS, DEFAULTS, adapterCount, sequenceLogProb, DPO_PAIRS, PROBES } from './ch17/lora-core.js';
import { dpoTerms, sigmoid } from './ch17/dpo-core.js';

const tr = (k, v) => t(S, k, v);
const q = (name) => document.querySelector(`[data-widget="${name}"]`);
const hosts = {
  rlhf: q('ch17-rlhf'), dpoDiagram: q('ch17-dpo-diagram'), template: q('ch17-template'), lora: q('ch17-lora'), dpo: q('ch17-dpo'),
};
for (const host of Object.values(hosts)) host?.classList.add('ch17-widget');
const MODEL_URL = new URL('../../models/demo', import.meta.url).href;

const skeleton = (host, message, cls = '') => host?.replaceChildren(h('p', { class: ['widget-caption', cls], role: cls ? 'alert' : null, text: message }));
const handles = {};
// The loading and error notes follow a language change until each widget replaces its note.
const phases = { template: 'loading', lora: 'loading', dpo: 'loading' };   // 'loading' | 'ready' | 'error'
const showNotes = () => {
  for (const k of Object.keys(phases)) {
    if (phases[k] === 'ready' || hosts[k]?.dataset.ready) continue;
    skeleton(hosts[k], phases[k] === 'error' ? tr('ch17-error') : tr('ch17-loading'), phases[k] === 'error' ? 'ch17-error' : '');
  }
};
onLangChange(showNotes);

// The diagrams need nothing but the width they are given.
handles.diagrams = mountDiagrams(hosts.rlhf, hosts.dpoDiagram);
for (const k of ['template', 'lora', 'dpo']) skeleton(hosts[k], tr('ch17-loading'));

let values = {};
let filledLora = false;
// words inside values ("writes" / "never writes") are said again in the new language
const languageValues = () => ({ 'ch17-continues': continuesWord(values['ch17-continues-flag'] === '1', (k) => tr(`ch17-v-${k}`)) });
// Until the first fine-tune has finished, the numbers that depend on it show an ellipsis (no warning, no "missing" mark).
const fill = () => {
  const root = document.querySelector('article');
  const shown = { ...values, ...(values['ch17-continues-flag'] ? languageValues() : {}) };
  if (!filledLora) for (const el of root.querySelectorAll('span[data-value]')) if (shown[el.dataset.value] === undefined) shown[el.dataset.value] = '…';
  fillValues(root, shown, { digits: 3 });
};

const ready = getDemoModel().then(({ model, tokenizer }) => {
  const ctx = { model, tok: tokenizer };
  handles.ctx = ctx;
  values = { ...values, ...templateFacts(model, tokenizer, (k) => tr(`ch17-v-${k}`)), ...arithmeticFacts(model) };
  handles.template = hosts.template ? mountTemplate(hosts.template, ctx) : null;

  const client = createLoraClient();
  handles.client = client;
  handles.lora = hosts.lora ? mountLora(hosts.lora, { client, config: model.config }) : null;
  handles.dpo = hosts.dpo ? mountDpo(hosts.dpo) : null;

  // The first fine-tune is the default one, started as soon as the worker has the model: the page's numbers come from it.
  const firstRun = new Promise((resolve, reject) => {
    let started = false;
    client.on((msg) => {
      if (msg.type === 'ready' && !started) { started = true; handles.lora ? handles.lora.start() : client.send({ type: 'train', run: 1, settings: { ...DEFAULTS } }); }
      if (msg.type === 'done' && !filledLora) {
        filledLora = true;
        values = { ...values, ...loraFacts(msg.result) };
        fill();
        resolve(msg.result);
      }
      if (msg.type === 'error' && !filledLora) { filledLora = true; fill(); reject(new Error(msg.message)); }
    });
  });
  client.send({ type: 'init', url: MODEL_URL });
  fill();
  onLangChange(fill);
  for (const k of Object.keys(phases)) phases[k] = 'ready';
  // The widgets are "ready" once the page's own first fine-tune is done: until then the numbers that depend on it show "…".
  const markReady = () => { for (const host of Object.values(hosts)) if (host) host.dataset.ready = 'true'; };
  firstRun.then(markReady, markReady);
  return firstRun.then(() => {
    document.documentElement.dataset.ch17Ready = 'true';
    return ctx;
  });
}).catch((err) => {
  console.error('ch17: could not start the widgets', err);
  for (const k of Object.keys(phases)) if (!hosts[k]?.dataset.ready) phases[k] = 'error';
  showNotes();
  throw err;
});

// ---------------------------------------------------------------------------------------------------------------
// The page's self-check, run by tools/check-pages.mjs.

window.__ch17 = { ready, handles, hosts };
window.__check = {
  async run() {
    const ctx = await ready;
    const { model, tok } = ctx;
    const T = model.config.contextLength, V = model.config.vocabSize;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    const near = (a, b, tol) => Math.abs(a - b) <= tol;
    const notes = [];

    // ---- 1. The masked loss ----
    for (const ex of EXAMPLES) {
      const chat = chatTokens(tok, ex, T);
      ok(chat.cut === 0 && chat.ids.length <= T, `${ex.id}: the chat does not fit the ${T}-token context (${chat.fullLength})`);
      for (const mode of ['all', 'answer']) {
        const m = maskedLoss(model, chat, mode);
        // The same loss by hand: −log of the probability of each counted target, averaged.
        const logits = noGrad(() => model.forward(chat.ids, 1, chat.ids.length));
        const flags = counted(chat.roles, mode);
        let sum = 0, n = 0;
        for (let t = 0; t < chat.ids.length - 1; t++) {
          if (!flags[t + 1]) continue;
          const row = logits.data.subarray(t * V, (t + 1) * V);
          let max = -Infinity;
          for (const v of row) if (v > max) max = v;
          let z = 0;
          for (const v of row) z += Math.exp(v - max);
          sum += max + Math.log(z) - row[chat.ids[t + 1]];
          n++;
        }
        ok(n === m.count, `${ex.id}/${mode}: ${m.count} counted positions, expected ${n}`);
        ok(near(m.loss, sum / n, 1e-4), `${ex.id}/${mode}: the engine's masked loss ${m.loss} differs from the hand sum ${sum / n}`);
        const rowsCounted = m.rows.filter((r) => r.counted);
        ok(near(rowsCounted.reduce((s, r) => s + r.loss, 0) / rowsCounted.length, m.loss, 1e-4), `${ex.id}/${mode}: the counted rows do not average to the loss`);
        if (mode === 'answer') {
          // Only answer positions count: the targets of the counted rows are answer or end tokens, nothing else.
          ok(m.rows.every((r, t) => !r.counted || ['answer', 'end'].includes(chat.roles[t + 1])), `${ex.id}: a counted position predicts a prompt token`);
          ok(m.rows.every((r, t) => r.counted || !['answer', 'end'].includes(chat.roles[t + 1])), `${ex.id}: an answer token was left out`);
          const shares = gradientShares(model, chat, 'answer');
          ok(shares.every((s, t) => (m.rows[t].counted ? s > 0 : s === 0)), `${ex.id}: the gradient does not follow the mask`);
        } else {
          ok(m.count === chat.ids.length - 1, `${ex.id}: "everything" should count all ${chat.ids.length - 1} predictions`);
        }
      }
    }
    // The widget shows it.
    const tw = handles.template;
    tw.setExample('cat');
    tw.setMode('all');
    const chipsAll = tw.chips();
    ok(chipsAll.length === tw.last.chat.ids.length, 'the widget should draw one chip per token');
    ok(chipsAll.filter((c) => c.dataset.counted === 'true').length === tw.last.all.count, 'chips counted with "everything"');
    tw.setMode('answer');
    const chipsAns = tw.chips();
    ok(chipsAns.filter((c) => c.dataset.counted === 'true').length === tw.last.ans.count, 'chips counted with "answer only"');
    ok(chipsAns.filter((c) => c.dataset.counted === 'true').every((c) => ['answer', 'end'].includes(c.dataset.role)), 'a counted chip is not an answer chip');
    ok(chipsAns[0].dataset.counted === 'false', 'the first token has nothing before it, so nothing predicts it');
    ok(near(Number(hosts.template.querySelector('[data-stat=answer]').textContent.replace('−', '-')), tw.last.ans.loss, 0.006), 'the widget shows another answer-only loss than the engine');
    tw.setText({ system: 'Be brief.', user: 'The cat?', answer: 'x '.repeat(30) });
    ok(hosts.template.querySelector('.ch17-msg') !== null, 'a chat longer than the context should say it was cut');
    tw.setText({ system: 'Be brief.', user: 'The cat?', answer: '' });
    ok(hosts.template.querySelector('.ch17-sumline')?.textContent.length > 0, 'an empty answer should still explain itself');
    tw.setExample('cat');

    // ---- 2. LoRA: counts, frozen base, merge, direction (on the main thread, separate from the worker's run) ----
    const files = await fetchModelFiles(MODEL_URL);
    const main = new LoraSession(files.manifest, files.bin);
    for (const targets of Object.keys(TARGET_SETS)) {
      for (const rank of [1, 4, 8]) {
        const b = main.begin({ rank, targets });
        const formula = adapterCount(model.config, TARGET_SETS[targets], rank);
        ok(b.trainable === formula && b.formula === formula, `trainable count ${b.trainable} differs from the formula ${formula} (rank ${rank}, ${targets})`);
        ok(main.model.paramCount({ trainableOnly: true }) === formula, `paramCount(trainableOnly) differs from the formula (rank ${rank}, ${targets})`);
        ok(main.model.paramCount() === main.total + formula, 'adapters should add exactly the trainable numbers to the model');
      }
    }
    const t0 = performance.now();
    main.begin({ ...DEFAULTS });
    const zeroStart = main.snapshot();
    ok(main.before.probs.every((p, i) => p.every((v, j) => v === zeroStart.probs[i][j])), 'B = 0 should leave the model unchanged at the start');
    while (!main.done) main.step();
    const res = main.finish();
    const mainMs = performance.now() - t0;
    ok(res.baseDrift === 0, `the base weights changed by ${res.baseDrift} during the fine-tune`);
    ok(res.trainable === adapterCount(model.config, TARGET_SETS.qv, DEFAULTS.rank), 'trainable count of the default run');
    ok(res.losses.at(-1) < res.losses[0] - 0.3, `the fine-tune loss did not fall (${res.losses[0]} to ${res.losses.at(-1)})`);
    ok(res.probes[0].focusAfter > res.probes[0].focusBefore + 0.5, `p(roof | the cat sat on the) did not rise: ${res.probes[0].focusBefore} to ${res.probes[0].focusAfter}`);
    ok(res.probes[0].oldAfter < res.probes[0].oldBefore - 0.3, 'p(mat) should fall');
    ok(res.mergeCheck.maxLogit < 1e-5, `merged scores differ by ${res.mergeCheck.maxLogit}`);
    ok(res.mergeCheck.maxProb < 1e-5 && res.mergeCheck.samplesSame, 'merged probabilities or samples differ');
    const merged = main.merge();
    ok(merged.maxLogit < 1e-5 && merged.maxProb < 1e-5 && merged.samplesSame, `the real merge moved the outputs (${merged.maxLogit})`);
    ok(merged.countAfter === main.total && main.model.loraConfig === null, 'after the merge the model should have its original size and no adapters');
    const pMerged = nextToken(main.model, main.tok, PROBES[0].prompt).probs[res.probes[0].focusId];
    ok(near(pMerged, res.probes[0].focusAfter, 1e-5), 'the merged model gives another probability than the model with adapters');
    // Mixing in ordinary sentences keeps the dogs' habit.
    main.begin({ ...DEFAULTS, data: 'mixed' });
    while (!main.done) main.step();
    const mixed = main.finish();
    ok(mixed.probes[0].focusAfter > 0.5, 'with ordinary sentences mixed in, the roof habit should still be learned');
    ok(mixed.probes[1].oldAfter > res.probes[1].oldAfter + 0.2, `mixing should keep the dog's rug (${mixed.probes[1].oldAfter}) above the habit-only run (${res.probes[1].oldAfter})`);

    // ---- 3. The widget, through its buttons, in the worker; it must agree with the main-thread run ----
    const lw = handles.lora;
    await lw.waitFor('trained');
    const workerResult = lw.state.result;
    ok(near(workerResult.probes[0].focusAfter, res.probes[0].focusAfter, 1e-4), `worker and page disagree: ${workerResult.probes[0].focusAfter} and ${res.probes[0].focusAfter}`);
    ok(near(workerResult.losses.at(-1), res.losses.at(-1), 1e-4), 'worker and page disagree on the final loss');
    const cell = (stat) => hosts.lora.querySelector(`[data-stat=${stat}]`)?.textContent;
    ok(cell('trainable') === fmtInt(res.trainable), `the widget shows ${cell('trainable')} trainable numbers`);
    lw.set({ rank: 2, targets: 'attn', data: 'mixed' });
    const formula2 = adapterCount(model.config, TARGET_SETS.attn, 2);
    ok(cell('trainable') === fmtInt(formula2), `before a run the widget should show the formula count ${formula2}, not ${cell('trainable')}`);
    lw.start();
    await lw.waitFor('trained');
    main.begin({ ...DEFAULTS, rank: 2, targets: 'attn', data: 'mixed' });
    while (!main.done) main.step();
    const again = main.finish();
    ok(near(lw.state.result.probes[0].focusAfter, again.probes[0].focusAfter, 1e-4), 'a second worker run differs from the same run on the page');
    ok(lw.state.history.length >= 2, 'the runs table should list both fine-tunes');
    hosts.lora.querySelector('.ch17-buttons .btn:nth-child(2)').click(); // merge
    await lw.waitFor('merged');
    ok(lw.state.merged.maxLogit < 1e-5 && lw.state.merged.samplesSame, 'the widget merge changed the outputs');
    ok(hosts.lora.querySelector('[data-stat=merge-samples]')?.textContent === tr('ch17-yes'), 'the widget should report identical samples after merging');
    hosts.lora.querySelector('.ch17-buttons .btn:nth-child(3)').click(); // reset
    await lw.waitFor('idle');
    ok(bus.result === null, 'reset should clear the shared result');
    ok(hosts.lora.querySelectorAll('.ch17-after .ch17-fill').length === 0, 'after a reset no "after" bars should remain');
    lw.set({ rank: DEFAULTS.rank, targets: DEFAULTS.targets, data: DEFAULTS.data });

    // ---- 4. DPO numbers: the formula, against the probabilities the model itself reports ----
    const dw = handles.dpo;
    ok(hosts.dpo.dataset.state === 'untrained', 'after a reset the DPO policy is the reference');
    const loss0 = hosts.dpo.querySelector('[data-pair=cat] [data-stat=loss]').textContent;
    ok(loss0 === Math.LN2.toFixed(3), `policy = reference should give ln 2, not ${loss0}`);
    const beta = 0.1;
    // log p of a continuation, the long way: one forward pass per token, the next-token probabilities multiplied (summed as logs).
    const logP = (m, prompt, cont) => {
      const ids = tok.encode(prompt + cont);
      let total = 0;
      for (let i = tok.encode(prompt).length; i < ids.length; i++) total += Math.log(nextToken(m, tok, tok.decode(ids.subarray(0, i))).probs[ids[i]]);
      return total;
    };
    // The reference is the untouched model; the policy is the default fine-tune, rebuilt here on the page.
    const fresh = new LoraSession(files.manifest, files.bin);
    main.begin({ ...DEFAULTS });
    while (!main.done) main.step();
    main.finish();
    for (const pair of DPO_PAIRS) {
      const ref = { preferred: logP(fresh.model, pair.prompt, pair.preferred), other: logP(fresh.model, pair.prompt, pair.other) };
      const policy = { preferred: logP(main.model, pair.prompt, pair.preferred), other: logP(main.model, pair.prompt, pair.other) };
      const direct = -Math.log(sigmoid(beta * ((policy.preferred - ref.preferred) - (policy.other - ref.other))));
      const viaCore = dpoTerms({ policy, ref, beta }).loss;
      ok(near(direct, viaCore, 1e-9), `DPO loss: ${viaCore} differs from the formula ${direct}`);
      ok(near(sequenceLogProb(fresh.model, tok, pair.prompt, pair.preferred), ref.preferred, 1e-4), 'sequenceLogProb differs from the chain of next-token probabilities');
      ok(near(sequenceLogProb(main.model, tok, pair.prompt, pair.preferred), policy.preferred, 1e-4), 'sequenceLogProb of the policy differs from the chain');
      const wdpo = workerResult.dpo.find((d) => d.id === pair.id);
      ok(near(dpoTerms({ policy: wdpo.policy, ref: wdpo.ref, beta }).loss, direct, 1e-3), `the worker's DPO numbers for the ${pair.id} pair differ from the page's`);
      ok(near(dpoTerms({ policy: ref, ref, beta }).loss, Math.LN2, 1e-12), 'policy = reference should give ln 2');
    }
    // The widget, after a fine-tune, shows the formula's numbers.
    lw.start();
    await lw.waitFor('trained');
    ok(hosts.dpo.dataset.state === 'trained', 'the DPO widget should use the fine-tuned model after a run');
    dw.setBeta(0.1);
    const shown = Number(hosts.dpo.querySelector('[data-pair=cat] [data-stat=loss]').textContent.replace('−', '-'));
    const cat = lw.state.result.dpo.find((d) => d.id === 'cat');
    ok(near(shown, dpoTerms({ policy: cat.policy, ref: cat.ref, beta: 0.1 }).loss, 0.0006), `the widget shows loss ${shown}, not the formula's value`);
    ok(hosts.dpo.querySelector('[data-pair=cat] [data-stat=margin]').textContent.length > 0, 'the DPO widget should show the margin');
    dw.setBeta(0.1);

    // ---- 5. The page ----
    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    ok(hosts.rlhf?.querySelector('svg') && hosts.dpoDiagram?.querySelector('svg'), 'the diagrams are not drawn');
    notes.push(`masked loss = engine crossEntropy with mask = hand sum (3 chats, both masks); LoRA ${res.trainable} trainable = formula, base drift ${res.baseDrift}, ` +
      `p(roof) ${res.probes[0].focusBefore.toFixed(3)} → ${res.probes[0].focusAfter.toFixed(3)}, merged logits differ by ${res.mergeCheck.maxLogit.toExponential(1)}, ` +
      `DPO loss = formula (page run ${(mainMs / 1000).toFixed(1)} s)`);
    return { ok: problems.length === 0, details: problems.length ? problems.join('; ') : notes.join('; ') };
  },
};
