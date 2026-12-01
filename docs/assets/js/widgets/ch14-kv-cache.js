// Chapter 14 (The KV cache): the cache animation, the memory calculator and the prefill-against-decode measurement.
// All three need the demo model, so they show a short "loading" line first and are drawn when it has loaded. Every number in
// the prose comes from ch14/context.js through fillValues. window.__check compares the formulas of the chapter with the engine.

import { h } from '../ui/util.js';
import { t, onLangChange } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import { GPT, ARCH, noGrad, makeRng } from '../engine/index.js';
import S from '../i18n/ch14.js';
import { buildContext } from './ch14/context.js';
import { mountCache, cellKind, EXAMPLES } from './ch14/animation.js';
import { mountMemory, demoPreset, PAPER_PRESETS } from './ch14/memory.js';
import { mountPrefill } from './ch14/prefill.js';
import { measureWork, buildTrace, cacheSize } from './ch14/trace.js';
import { measureModel } from './ch14/timing.js';
import { kvPerToken, kvBytes, passWork, sizesOf, closedForm, cumulativeWork, tokenPasses, bytesText, int, GROUPS } from './ch14/counts.js';

const tr = (k, v) => t(S, k, v);
const q = (name) => document.querySelector(`[data-widget="${name}"]`);
const hosts = { cache: q('ch14-cache'), memory: q('ch14-memory'), prefill: q('ch14-prefill') };
for (const host of Object.values(hosts)) host?.classList.add('c14-widget');

// The loading and error notes follow a language change until the widgets replace them.
let phase = 'loading';   // 'loading' | 'ready' | 'error'
function skeleton() {
  if (phase === 'ready') return;
  const failed = phase === 'error';
  for (const host of Object.values(hosts)) {
    if (!host) continue;
    host.replaceChildren(h('p', { class: ['widget-caption', failed && 'c14-error'], role: failed ? 'alert' : 'status', text: failed ? tr('ch14-error') : tr('ch14-loading') }));
  }
}
skeleton();
onLangChange(skeleton);

const handles = {};
let ctxRef = null;
function fill() {
  if (!ctxRef) return;
  ctxRef.refreshValues();   // the values with the word "bytes" in them are built again in the new language
  fillValues(document.querySelector('article'), ctxRef.values, { digits: 3 });
}
onLangChange(fill);

const ready = buildContext().then((ctx) => {
  ctxRef = ctx;
  handles.ctx = ctx;
  handles.cache = mountCache(hosts.cache, ctx);
  handles.memory = mountMemory(hosts.memory, { demo: ctx.demo });
  handles.prefill = mountPrefill(hosts.prefill, ctx);
  phase = 'ready';
  fill();
  hosts.cache.dataset.ready = 'true';
  hosts.memory.dataset.ready = 'true';
  hosts.prefill.dataset.ready = 'true';
  document.documentElement.dataset.ch14Ready = 'true';
  return ctx;
}).catch((err) => {
  console.error('ch14: could not start the widgets', err);
  phase = 'error';
  skeleton();
  throw err;
});
ready.catch(() => {});

// ----- a self-check for the page checker and for scripts -----
window.__ch14 = { ready, handles };
window.__check = {
  async run() {
    const ctx = await ready;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    const { model, tok, cfg, s } = ctx;
    const V = cfg.vocabSize;
    const notes = [];

    // 1. the logits with and without the cache agree (up to rounding), and the formulas count what the engine does
    const sample = [
      EXAMPLES.cat, EXAMPLES.dog, EXAMPLES.two, EXAMPLES.ro, 'The cat sat on the mat. '.repeat(10), 'a', 'Pisica stă pe covor. The dog ate the bone.',
    ];
    let worst = 0, stepsChecked = 0;
    for (const text of sample) {
      const tr1 = buildTrace(model, tok, text);
      ok(!!tr1, `a trace for "${text.slice(0, 20)}"`);
      if (!tr1) continue;
      ok(tr1.ids.length <= cfg.contextLength, `the trace of "${text.slice(0, 20)}" stays inside the window`);
      ok(tr1.maxDiff < 1e-5, `logits with and without the cache differ by ${tr1.maxDiff} for "${text.slice(0, 20)}"`);
      ok(tr1.mismatches.length === 0, `work counters differ from the formulas: ${tr1.mismatches.slice(0, 2).join('; ')}`);
      worst = Math.max(worst, tr1.maxDiff);
      stepsChecked += tr1.steps.length;
      const l = tr1.cache.length;
      ok(l === tr1.ids.length, `the cache holds ${l} tokens after ${tr1.ids.length} steps`);
    }
    notes.push(`logits differ by at most ${worst.toExponential(1)} over ${stepsChecked} steps`);
    ok(ctx.trace.steps.every((st) => st.sameGuess), 'the top guess is the same with and without the cache at every step of the running example (the prose says so)');
    ok(ctx.trace.maxDiff > 0, 'the logits are not exactly equal (the prose says the difference is rounding, not 0)');
    ok(ctx.measured.stab < 1e-5, `keys and values of the first tokens change by ${ctx.measured.stab} when more tokens follow`);

    // generate() with and without the cache gives the same ids, also past the window
    const ids = tok.encode('The');
    for (const [prompt, n] of [[ids, 6], [tok.encode('The cat'), 45]]) {
      const a = model.generate(prompt, n, null, makeRng(1), { useCache: true });
      const b = model.generate(prompt, n, null, makeRng(1), { useCache: false });
      ok(a.length === b.length && a.every((v, i) => v === b[i]), `generate with and without the cache give the same ids (${n} new tokens)`);
    }

    // 2. the work formulas hold for other shapes too: GELU and ReLU MLPs, biases, tied embeddings, MQA, MHA, a chunk on a non-empty cache
    const shapes = [
      { ...ARCH.modern, dModel: 32, nHeads: 4, nKVHeads: 1, nLayers: 2 },
      { ...ARCH.modern, dModel: 48, nHeads: 6, nKVHeads: 3, nLayers: 1, mlpHidden: 40 },
      { ...ARCH.gpt2, dModel: 32, nHeads: 4, nLayers: 3 },
      { ...ARCH.original2017, dModel: 24, nHeads: 2, nLayers: 2 },
    ];
    for (const base of shapes) {
      const m = new GPT({ vocabSize: 30, contextLength: 16, seed: 5, ...base });
      const ss = sizesOf(m.config);
      const tag = `${m.config.mlp}/${m.config.norm}/kv${m.config.nKVHeads}`;
      const idsX = Int32Array.from({ length: 12 }, (_, i) => (i * 5 + 3) % 30);
      const cache = m.createCache();
      let have = 0;
      for (const chunk of [4, 1, 3, 1, 2, 1]) {
        const { work } = measureWork(() => m.forward(idsX.subarray(have, have + chunk), 1, chunk, { cache }));
        have += chunk;
        const f = passWork(ss, chunk, have);
        for (const g of [...GROUPS, 'total']) ok(work[g] === f[g], `${tag}: ${g} with ${chunk} new tokens on ${have - chunk}: engine ${work[g]}, formula ${f[g]}`);
      }
      const full = measureWork(() => m.forward(idsX, 1, 12)).work;
      ok(full.total === passWork(ss, 12, 12).total, `${tag}: a full pass over 12 tokens counted ${full.total}, formula ${passWork(ss, 12, 12).total}`);
    }
    for (const N of [1, 5, 7, 32]) {
      const cf = closedForm(s, N);
      ok(cf.cache === cumulativeWork(s, N, true).total && cf.noCache === cumulativeWork(s, N, false).total, `the closed forms equal the sum of the steps for N = ${N}`);
    }
    ok(tokenPasses(7, false) === 28 && tokenPasses(7, true) === 7, 'token passes: 1 + 2 + ... + 7 = 28 without the cache, 7 with it');

    // 3. the memory formula equals the arrays of the engine's cache: several shapes, a batch above 1, a cache grown step by step
    const memShapes = [
      { L: 2, H: 4, kv: 2, dh: 8, B: 1, arch: ARCH.modern }, { L: 3, H: 4, kv: 4, dh: 16, B: 2, arch: ARCH.modern }, { L: 1, H: 8, kv: 1, dh: 8, B: 3, arch: ARCH.modern },
      { L: 2, H: 2, kv: 2, dh: 16, B: 2, arch: ARCH.gpt2 }, { L: 4, H: 6, kv: 3, dh: 8, B: 1, arch: ARCH.modern },
    ];
    for (const sh of memShapes) {
      const m = new GPT({ ...sh.arch, vocabSize: 20, contextLength: 16, dModel: sh.H * sh.dh, nLayers: sh.L, nHeads: sh.H, nKVHeads: sh.kv, mlpHidden: 16, seed: 3 });
      const cache = m.createCache();
      let T = 0;
      for (const chunk of [5, 1, 1, 2]) {
        const idsB = Int32Array.from({ length: sh.B * chunk }, (_, i) => (i * 7 + T) % 20);
        noGrad(() => m.forward(idsB, sh.B, chunk, { cache }));
        T += chunk;
        const size = cacheSize(cache);
        const want = kvBytes({ L: sh.L, kv: sh.kv, dh: sh.dh, T, bytes: Float32Array.BYTES_PER_ELEMENT, batch: sh.B });
        ok(size.bytes === want, `cache bytes for ${JSON.stringify(sh).slice(0, 60)} at T=${T}: arrays ${size.bytes}, formula ${want}`);
        ok(size.numbers === kvPerToken({ L: sh.L, kv: sh.kv, dh: sh.dh }) * T * sh.B, `cache numbers for ${JSON.stringify(sh).slice(0, 40)} at T=${T}`);
      }
    }
    const demoCache = model.createCache();
    noGrad(() => model.forward(Int32Array.from({ length: cfg.contextLength }, (_, i) => i % V), 1, cfg.contextLength, { cache: demoCache }));
    ok(cacheSize(demoCache).bytes === kvBytes(ctx.demo), `the demo model's full cache: arrays ${cacheSize(demoCache).bytes} bytes, formula ${kvBytes(ctx.demo)}`);

    // the calculator shows the same numbers
    const mem = handles.memory;
    const row = (key) => hosts.memory.querySelector(`dd[data-row="${key}"]`)?.textContent;
    for (const id of ['demo', 'llama7', 'llama3']) {
      mem.preset(id);
      const p = mem.presets[id];
      ok(mem.currentPreset() === id, `the calculator takes the ${id} preset`);
      ok(row('per-token') === int(kvPerToken(p)), `${id}: numbers per token ${row('per-token')} against ${int(kvPerToken(p))}`);
      ok(row('total') === bytesText(kvBytes(p), tr('ch14-unit-bytes')), `${id}: total ${row('total')} against ${bytesText(kvBytes(p), tr('ch14-unit-bytes'))}`);
    }
    mem.preset('llama3');
    ok(kvPerToken(PAPER_PRESETS.llama3) === 163840 && kvBytes(PAPER_PRESETS.llama3) === 1342177280, 'Llama 3 70B: 163840 numbers per token and 1342177280 bytes for 4096 tokens at 2 bytes');
    ok(kvBytes(PAPER_PRESETS.llama7) === 2147483648, 'LLaMA 7B: 2147483648 bytes for 4096 tokens at 2 bytes');
    mem.set({ kv: 64 });
    ok(mem.currentPreset() === 'custom' && mem.results().total === kvBytes({ ...PAPER_PRESETS.llama3, kv: 64 }), 'Llama 3 70B with 64 key/value heads is 8 times as large');
    mem.set({ batch: 8, T: 32 });
    ok(mem.results().total === kvBytes({ ...PAPER_PRESETS.llama3, kv: 64, batch: 8, T: 32 }), 'the batch multiplies the cache');
    mem.preset('llama3');
    ok(demoPreset(cfg).T === cfg.contextLength && demoPreset(cfg).kv === cfg.nKVHeads, 'the demo preset reads the model');

    // 4. the animation: the squares and the counters match the formulas at every step
    const anim = handles.cache;
    anim.setText(EXAMPLES.cat);
    const tr0 = anim.trace;
    ok(tr0.ids.length === ctx.trace.ids.length, 'the animation traces the running example');
    const L = cfg.nLayers;
    const count = (kind, cls) => hosts.cache.querySelectorAll(`.c14-grid[data-kind="${kind}"] td.${cls}`).length;
    for (const step of [1, 2, Math.ceil(tr0.ids.length / 2), tr0.ids.length]) {
      anim.setStep(step);
      ok(count('cache', 'is-new') === L * 2 && count('nocache', 'is-new') === L * 2, `step ${step}: the newest column is computed in both grids`);
      ok(count('cache', 'is-kept') === L * 2 * (step - 1), `step ${step}: ${count('cache', 'is-kept')} kept squares with the cache`);
      ok(count('cache', 'is-again') === 0 && count('nocache', 'is-kept') === 0, `step ${step}: nothing is recomputed with the cache, nothing is kept without it`);
      ok(count('nocache', 'is-again') === L * 2 * (step - 1), `step ${step}: ${count('nocache', 'is-again')} recomputed squares without the cache`);
      ok(count('cache', 'is-future') === L * 2 * (tr0.ids.length - step), `step ${step}: the columns not yet reached are empty`);
      const cell = (rowKey, col) => hosts.cache.querySelector(`tr[data-row="${rowKey}"] td[data-col="${col}"]`)?.textContent;
      ok(cell('passes', 'cache') === int(tokenPasses(step, true)) && cell('passes', 'nocache') === int(tokenPasses(step, false)), `step ${step}: token passes in the table`);
      ok(cell('total', 'cache') === int(cumulativeWork(s, step, true).total) && cell('total', 'nocache') === int(cumulativeWork(s, step, false).total), `step ${step}: multiply-adds in the table equal the formula`);
      for (const g of GROUPS) ok(cell(`g-${g}`, 'cache') === int(cumulativeWork(s, step, true)[g]) && cell(`g-${g}`, 'nocache') === int(cumulativeWork(s, step, false)[g]), `step ${step}: ${g} row of the table`);
      ok(host_text_has(hosts.cache, '.c14-logits', lead('ch14-an-logits')), `step ${step}: the logits line is shown`);
    }
    ok(cellKind(true, 0, 3) === 'kept' && cellKind(false, 0, 3) === 'again' && cellKind(true, 2, 3) === 'new' && cellKind(true, 3, 3) === 'future', 'cell kinds');
    ok(hosts.cache.querySelector('.c14-checked')?.textContent.includes(lead('ch14-an-formulas-ok')), 'the page says that the formulas agree');
    // a long text is cut at the window; an empty text breaks nothing; the default comes back
    anim.setText('The cat sat on the mat. '.repeat(10));
    ok(anim.trace.ids.length === cfg.contextLength && anim.trace.cut > 0, 'a long text is cut at the window');
    ok(hosts.cache.querySelector('.c14-status')?.textContent.includes(String(cfg.contextLength)), 'the cut is announced');
    anim.setText('');
    ok(anim.trace === null, 'an empty text has no trace');
    anim.setText(EXAMPLES.cat);
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    ok(reduced ? !anim.host.querySelector('.btn-primary') : !!anim.host.querySelector('.btn-primary'), 'the play button exists unless the user asked for less motion');
    if (!reduced) {
      anim.play();
      ok(anim.playing, 'play starts');
      anim.pause();
      ok(!anim.playing, 'pause stops');
    }
    anim.setStep(1);

    // 5. prefill against decode: the timings are finite and positive (their values are not asserted: they depend on the device)
    const quick = await measureModel(model, ctx.trace.ids, { sizes: [1, 4, 8], minMs: 3, rounds: 1 });
    ok(quick.length === 3 && quick.every((r) => [r.prefill, r.oneByOne, r.lastStep].every((v) => Number.isFinite(v) && v > 0)), 'the timings are finite and positive');
    const wr = handles.prefill.rows;
    if (wr) ok(wr.every((r) => [r.prefill, r.oneByOne, r.lastStep].every((v) => Number.isFinite(v) && v > 0)), 'the widget’s timings are finite and positive');
    notes.push(`timing sample (3 ms per point): ${quick.map((r) => `T=${r.T} prefill ${r.prefill.toFixed(3)} ms, decode step ${r.lastStep.toFixed(3)} ms`).join('; ')}`);

    // 6. every number in the prose was filled
    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    const empty = Array.from(document.querySelectorAll('article [data-i18n]:not([hidden]) span[data-value]')).filter((n) => n.textContent.trim() === '').map((n) => n.dataset.value);
    ok(empty.length === 0, `prose values still empty: ${empty.slice(0, 5).join(', ')}`);

    return { ok: problems.length === 0, details: problems.length ? problems.join('; ') : `logits agree, memory formula equals the engine's arrays (${memShapes.length} shapes + demo), work counters equal the formulas; ${notes.join('; ')}` };
  },
};

function host_text_has(host, sel, word) {
  return (host.querySelector(sel)?.textContent ?? '').toLowerCase().includes(word.toLowerCase());
}

// The start of a string in the page's language, up to its first {placeholder}: what a check looks for.
function lead(key) {
  return tr(key).split('{')[0].trim().slice(0, 40);
}
