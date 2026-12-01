// Chapter 16 (Training at scale): the parallelism animations, the FlashAttention tiling picture, the online softmax and the mixture-of-experts router.
// Parallelism, online softmax and tiling mount at once (they need no model). The router needs the demo model's embeddings, so it shows a "loading" line first.
// Every number in the prose comes from ch16/context.js through fillValues. window.__check (defined at once, run later) compares the page's numbers with the formulas.

import { h } from '../ui/util.js';
import { t, onLangChange } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import { getDemoModel } from '../model/demo.js';
import { softmax, tensor, onlineSoftmax } from '../engine/index.js';
import S from '../i18n/ch16.js';
import { buildValues } from './ch16/context.js';
import { mountParallel, zeroTable, PSI_OPTIONS, N_OPTIONS } from './ch16/parallel.js';
import { mountFlash } from './ch16/flash.js';
import { mountOnline } from './ch16/online.js';
import { mountMoe, routerInputs, DEFAULT_TEXT, BALANCE_LR, embeddingScale, LOGIT_STD } from './ch16/moe.js';
import { zeroMemory, bubbleFraction, pipelineSchedule, scheduleCounts, validateSchedule, tensorParallelBlock, scoreEntries } from './ch16/parallel-core.js';
import { runBlocks, mergeBlockSummaries, ordinarySoftmax, ordinaryOutput, makeRow, maxAbsDiff, ROWS } from './ch16/online-core.js';
import { makeRouter, routeAll, routeToken, topK, applyBalancing } from './ch16/moe-core.js';
import { fmtGB } from './ch16/format.js';

const tr = (k, v) => t(S, k, v);
const q = (name) => document.querySelector(`[data-widget="${name}"]`);
const hosts = { online: q('ch16-online-softmax'), flash: q('ch16-flash'), moe: q('ch16-moe') };
const parallelHosts = [...document.querySelectorAll('[data-widget="ch16-parallel"]')];
const handles = {};

// ----- numbers in the prose (all of them exist at once: nothing here waits for the model) -----
const values = buildValues();
const article = document.querySelector('article');
const fill = () => fillValues(article, values, { digits: 3 });
fill();
onLangChange(fill);

// ----- widgets that need no model -----
// one switchable instance in each section, starting in that section's mode (data-mode)
handles.parallel = parallelHosts.map((host) => mountParallel(host, { initial: { mode: host.dataset.mode || 'dp' } }));
if (hosts.flash) handles.flash = mountFlash(hosts.flash);
if (hosts.online) handles.online = mountOnline(hosts.online);

// ----- the router, once the demo model has loaded -----
// The loading and error notes follow a language change until the router widget replaces them.
let phase = 'loading';   // 'loading' | 'ready' | 'error'
function skeleton() {
  if (phase === 'ready') return;
  const failed = phase === 'error';
  hosts.moe?.replaceChildren(h('p', { class: ['widget-caption', failed && 'c16-error'], role: failed ? 'alert' : 'status', text: failed ? tr('ch16-error') : tr('ch16-loading') }));
}
hosts.moe?.classList.add('c16-widget');
skeleton();
onLangChange(skeleton);
const ready = getDemoModel().then(({ model, tokenizer }) => {
  handles.model = { model, tokenizer };
  phase = 'ready';
  if (hosts.moe) handles.moe = mountMoe(hosts.moe, { model, tok: tokenizer });
  document.documentElement.dataset.ch16Ready = 'true';
  return { model, tokenizer };
}).catch((err) => {
  console.error('ch16: could not start the router widget', err);
  phase = 'error';
  skeleton();
  throw err;
});
ready.catch(() => {});

// ----- a self-check for the page checker and for scripts -----
window.__ch16 = { handles, ready, values };
window.__check = {
  async run() {
    const problems = [];
    const notes = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    const near = (a, b, tol = 1e-9) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(a), Math.abs(b));

    // 1. online softmax equals the engine's softmax: ordinary rows, rows with masked entries, extreme rows, every block size
    let rows = 0, worst = 0;
    const extra = [
      ['all masked', { scores: [-Infinity, -Infinity, -Infinity], values: [1, 2, 3] }],
      ['one score', { scores: [-Infinity, 2, -Infinity], values: [1, 2, 3] }],
      ['equal', { scores: [1, 1, 1, 1], values: [1, 2, 3, 4] }],
      ['jump', { scores: [0, 0, 0, 40, 0, -Infinity], values: [1, 2, 3, 4, 5, 6] }],
      ['worked example', { scores: [1, 3, 2, 5], values: [1, 1, 1, 1] }],
    ];
    const all = [...extra];
    for (const kind of ROWS) for (let seed = 1; seed <= 8; seed++) all.push([`${kind} ${seed}`, makeRow(kind, seed)]);
    for (const [name, { scores, values: vals }] of all) {
      const ord = Array.from(softmax(tensor(Array.from(scores), [scores.length])).data);
      for (const bs of [1, 2, 3, 4, 6, 12]) {
        const run = runBlocks(scores, vals, bs);
        const d = maxAbsDiff(run.probs, ord);
        worst = Math.max(worst, d);
        rows++;
        ok(d < 1e-6, `online softmax differs from softmax by ${d} on "${name}" with blocks of ${bs}`);
        ok(run.probs.every(Number.isFinite), `online softmax gave a non-finite value on "${name}"`);
        ok(maxAbsDiff(run.probsEngine, ord) < 1e-6, `the engine's onlineSoftmax differs from softmax on "${name}"`);
        ok(Math.abs(run.output - ordinaryOutput(scores, vals)) < 1e-6, `online attention output differs on "${name}" with blocks of ${bs}`);
        const merged = mergeBlockSummaries(scores, bs);
        ok(merged.max === run.max && near(merged.sum, run.sum, 1e-9), `the FlashAttention merge rule disagrees with the engine on "${name}" (blocks of ${bs})`);
      }
      const whole = Array.from(onlineSoftmax(Float64Array.from(scores)));
      ok(maxAbsDiff(whole, ord) < 1e-6, `engine onlineSoftmax differs from softmax on "${name}"`);
    }
    notes.push(`online softmax: ${rows} row/block-size combinations, largest difference ${worst.toExponential(1)}`);
    ok(maxAbsDiff(ordinarySoftmax([-Infinity, -Infinity]), [0, 0]) === 0, 'an all-masked row should give zeros');

    // 2. the widget itself: finish a run and read the numbers it shows (a detached copy, so the page is not touched)
    {
      const host = document.createElement('div');
      const w = mountOnline(host);
      let shown = 0;
      for (const kind of ROWS) for (const bs of [0, 2, 3, 5]) {
        w.set({ kind, bs, step: 99, seed: 1 });
        const nb = w.data.run.blocks.length;
        ok(w.state.step === nb, `the online widget should be on its last block (${nb}), is on ${w.state.step}`);
        const on = [...host.querySelectorAll('.c16-os-result [data-col="online"]')].map((c) => c.textContent);
        const od = [...host.querySelectorAll('.c16-os-result [data-col="ordinary"]')].map((c) => c.textContent);
        ok(on.length === 12 && on.join() === od.join(), `the online and ordinary columns differ for ${kind}: ${on.join(' ')} against ${od.join(' ')}`);
        ok(Number(host.dataset.maxDiff) < 1e-6, `the widget reports a difference of ${host.dataset.maxDiff} for ${kind}`);
        shown++;
      }
      notes.push(`online widget: ${shown} full runs read from the page`);
      w.stop();
    }

    // 3. ZeRO memory: the formulas, the paper's Table 1, and what the widget's table shows
    {
      const psi = 7.5e9;
      const gb = (n, s) => zeroMemory(psi, n, s).total / 1e9;
      const table = { 4: [52.5, 41.3, 30], 16: [35.6, 21.6, 7.5], 64: [31.4, 16.6, 1.88], 256: [30.4, 15.4, 0.47], 1024: [30.1, 15.1, 0.12] };
      for (const [n, want] of Object.entries(table)) for (let s = 1; s <= 3; s++) ok(Math.abs(gb(+n, s) - want[s - 1]) <= Math.max(0.06, want[s - 1] * 0.006), `ZeRO stage ${s}, N = ${n}: ${gb(+n, s)} against the paper's ${want[s - 1]}`);
      for (const psiB of PSI_OPTIONS) {
        for (const n of N_OPTIONS) {
          const P = psiB * 1e9;
          const f = [16 * P, 4 * P + (12 * P) / n, 2 * P + (14 * P) / n, (16 * P) / n];
          zeroTable(psiB, n).forEach((r, s) => ok(near(r.total, f[s], 1e-12), `ZeRO stage ${s} memory for ${psiB}B on ${n} GPUs: ${r.total} against ${f[s]}`));
        }
      }
      const host = document.createElement('div');
      const w = mountParallel(host, { initial: { mode: 'zero' } });
      const cells = [...host.querySelectorAll('.c16-zero-table tbody tr')].map((tr2) => tr2.querySelector('[data-col="total"]')?.textContent);
      const want = [0, 1, 2, 3].map((s) => fmtGB(gb(64, s)));
      ok(cells.length === 4 && cells.every((c, i) => c === want[i]), `the widget's ZeRO table shows ${cells.join(', ')}; the formula gives ${want.join(', ')}`);
      ok(host.dataset.zeroN === '64' && host.dataset.zeroPsi === '7.5', 'the ZeRO widget should start at 7.5 billion parameters and 64 GPUs, the example of the paper');
      w.stop();
      notes.push(`ZeRO table (7.5B, 64 GPUs): ${want.join(', ')} GB`);
    }

    // 4. the pipeline bubble: counted idle cells against (p-1)/(m+p-1), for every size the sliders allow, and the widget's counters
    {
      let cases = 0;
      for (let p = 2; p <= 6; p++) for (let m = 1; m <= 12; m++) {
        const sched = pipelineSchedule(p, m);
        const c = scheduleCounts(sched);
        cases++;
        ok(validateSchedule(sched).length === 0, `the pipeline schedule for p = ${p}, m = ${m} breaks a dependency`);
        ok(near(c.fraction, bubbleFraction(p, m), 1e-12), `pipeline p = ${p}, m = ${m}: counted ${c.fraction}, formula ${bubbleFraction(p, m)}`);
      }
      const host = document.createElement('div');
      const w = mountParallel(host, { initial: { mode: 'pp' } });
      ok(host.dataset.ppIdle === '24' && host.dataset.ppTotal === '56', `the pipeline widget (p = 4, m = 4) counts ${host.dataset.ppIdle} idle of ${host.dataset.ppTotal} cells; expected 24 of 56`);
      w.stop();
      notes.push(`pipeline: ${cases} sizes, the idle share equals (p-1)/(m+p-1)`);
    }

    // 5. tensor parallelism: the cut block equals the whole block
    for (const n of [1, 2, 4, 8]) {
      const r = tensorParallelBlock({ n, h: 16, seed: 7 });
      ok(r.maxDiff < 1e-4, `tensor-parallel block over ${n} GPUs differs by ${r.maxDiff}`);
    }
    ok(tensorParallelBlock({ n: 2, h: 16, seed: 7 }).rowCutDiff > 0.01, 'cutting before the nonlinearity should change the answer');

    // 6. FlashAttention: the size of the score matrix
    ok(scoreEntries(4096) === 16777216, 'T = 4096 gives 4096 x 4096 scores');

    // 7. the router: top-k, gate sums, and the numbers on the page (needs the demo model)
    let moeNote = 'router: not checked';
    try {
      const { model, tokenizer } = await ready;
      const inp = routerInputs(model, tokenizer, DEFAULT_TEXT);
      const d = model.config.dModel;
      let tokensChecked = 0;
      for (const N of [4, 8]) for (const k of [1, 2]) for (const mode of ['renorm', 'raw']) for (let seed = 1; seed <= 4; seed++) {
        const r = makeRouter(d, N, seed, 0.5);
        const res = routeAll(inp.X, r, k, mode);
        ok(res.counts.reduce((a, c) => a + c, 0) === inp.X.length * k, `routing counts for N=${N}, k=${k} do not add up to tokens x k`);
        for (const tk of res.tokens) {
          tokensChecked++;
          const best = topK(tk.logits, k);
          ok(tk.chosen.join() === best.join(), 'the chosen experts are not the k largest logits');
          ok(tk.chosen.every((e) => tk.logits.every((z, i) => tk.chosen.includes(i) || z <= tk.logits[e] + 1e-12)), 'a chosen expert has a smaller logit than an unchosen one');
          const gsum = tk.gates.reduce((a, g) => a + g, 0);
          if (mode === 'renorm') ok(near(gsum, 1, 1e-12), `renormalised gates sum to ${gsum}`);
          else ok(near(gsum, tk.chosen.reduce((a, e) => a + tk.probs[e], 0), 1e-12) && gsum <= 1 + 1e-12, `raw gates sum to ${gsum}`);
          ok(near(tk.probs.reduce((a, p) => a + p, 0), 1, 1e-12), 'router probabilities do not sum to 1');
        }
      }
      // the balance term N sum f P: exactly 1 when every expert gets the same number of choices, and it can fall below 1 (the page says so)
      {
        const std = LOGIT_STD / (embeddingScale(model) * Math.sqrt(d));
        let below = 0, equal = 0, cases = 0;
        for (const N of [4, 8]) for (const k of [1, 2]) for (let seed = 1; seed <= 30; seed++) {
          const base = makeRouter(d, N, seed, std);
          for (const steps of [0, 20]) {
            const res = routeAll(inp.X, steps ? applyBalancing(inp.X, base, k, 'renorm', steps, BALANCE_LR) : base, k);
            cases++;
            if (res.aux < 1 - 1e-9) below++;
            if (res.counts.every((c) => c === res.counts[0])) { equal++; ok(near(res.aux, 1, 1e-9), `equal counts but the balance term is ${res.aux}`); }
          }
        }
        ok(below > 0, 'no setting gave a balance term below 1, but the page says it can fall below 1');
        notes.push(`balance term below 1 in ${below} of ${cases} settings, exactly 1 in the ${equal} with equal counts`);
      }
      // the same through the widget on the page: k marked cells per token, and the same counts
      const mw = handles.moe;
      ok(!!mw, 'the router widget did not mount');
      if (mw) {
        const rows2 = [...hosts.moe.querySelectorAll('.c16-moe-table tbody tr')];
        ok(rows2.length === mw.result.T && rows2.length > 0, 'one table row per token');
        ok(rows2.every((r2) => r2.querySelectorAll('td.is-chosen').length === mw.state.k), `every token row should mark exactly ${mw.state.k} experts`);
        const shown = [...hosts.moe.querySelectorAll('.c16-load-num')].map((n) => Number.parseInt(n.textContent, 10));
        ok(shown.join() === mw.result.counts.join(), `the load panel shows ${shown.join()} but the router gave ${mw.result.counts.join()}`);
        const one = routeToken(mw.result.tokens[0].logits, mw.state.k, mw.state.mode);
        ok(one.chosen.join() === mw.result.tokens[0].chosen.join(), 'the widget routes differently from the core');
      }
      moeNote = `router: ${tokensChecked} routed tokens checked, top-k and gate sums as stated`;
    } catch (err) {
      ok(false, `the router check could not run: ${err.message}`);
    }
    notes.push(moeNote);

    // 8. every number in the prose was filled
    const missing = [...article.querySelectorAll('span[data-value].missing')].map((el) => el.dataset.value);
    ok(missing.length === 0, `prose numbers missing: ${missing.slice(0, 5).join(', ')}`);

    return { ok: problems.length === 0, details: problems.length ? problems.join('\n') : notes.join('; ') };
  },
};
