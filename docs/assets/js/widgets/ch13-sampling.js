// Chapter 13 (Sampling): the greedy step-through, the temperature picture, the sampling lab and the repetition
// measurement. Every widget needs the demo model, so each shows a loading note until it has arrived. Every number
// in the prose comes from ch13/values.js through fillValues, and window.__check re-tests the claims of the prose.

import { h } from '../ui/util.js';
import { t, onLangChange, getLang } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import { getDemoModel } from '../model/demo.js';
import { generateCorpus } from '../model/corpus.js';
import { makeTicker } from '../model/yield.js';
import { probabilities, makeRng } from '../engine/index.js';
import S from '../i18n/ch13.js';
import {
  PROMPTS, TEMPERATURES, N_NEW, N_ROWS, MEASURE, view, rankOrder, distribution, entropyBits, generateText, analyseLines,
  linePrefixProbabilities, keptCount, logitsAfter,
} from './ch13/core.js';
import { buildContext, staticValues, languageValues, measureValues, lineValues, quoted } from './ch13/values.js';
import { mountGreedy } from './ch13/greedy.js';
import { mountTemperature } from './ch13/temperature.js';
import { mountLab, TOP_K_MAX } from './ch13/lab.js';
import { mountRepeat } from './ch13/repeat.js';

const tr = (k, v) => t(S, k, v);
const hosts = {
  greedy: document.querySelector('[data-widget="ch13-greedy"]'),
  temperature: document.querySelector('[data-widget="ch13-temperature"]'),
  lab: document.querySelector('[data-widget="ch13-lab"]'),
  repeat: document.querySelector('[data-widget="ch13-repeat"]'),
};
for (const host of Object.values(hosts)) host?.classList.add('ch13-widget');

const handles = {};
const values = {};
const article = () => document.querySelector('article');
const fill = () => fillValues(article(), values, { digits: 3 });
const skeleton = (host, message, cls = '') => host?.replaceChildren(h('p', { class: ['widget-caption', cls], role: cls ? 'alert' : null, text: message }));
// The loading and error notes follow a language change until the widgets replace them.
let phase = 'loading';   // 'loading' | 'ready' | 'error'
const showPlaceholder = () => {
  if (phase === 'ready') return;
  for (const host of Object.values(hosts)) skeleton(host, phase === 'error' ? tr('ch13-error') : tr('ch13-loading'), phase === 'error' ? 'ch13-error' : '');
};
showPlaceholder();
onLangChange(showPlaceholder);

let measured = null;   // { values, sentence } once the repetition table is complete
let lines = null;      // whole-line probabilities of the greedy text

const ready = getDemoModel().then(({ model, tokenizer, manifest }) => {
  const ctx = buildContext(model, tokenizer, { distribution, rankOrder });
  handles.ctx = ctx;
  Object.assign(values, staticValues(ctx, getLang()));
  handles.greedy = mountGreedy(hosts.greedy, ctx);
  handles.temperature = mountTemperature(hosts.temperature, ctx);
  handles.lab = mountLab(hosts.lab, ctx);
  handles.repeat = mountRepeat(hosts.repeat, ctx);
  fill();
  // values that contain words ("a, b and c") are built again in the new language, then written into the prose
  onLangChange(() => {
    Object.assign(values, languageValues(ctx, getLang()));
    if (measured) values['ch13-rp-sentence'] = measured['ch13-rp-sentence'] = quoted(measured.sentence, getLang());
    fill();
  });
  phase = 'ready';
  for (const host of Object.values(hosts)) host.dataset.ready = 'true';
  document.documentElement.dataset.ch13Ready = 'true';

  // Work that takes longer than a few milliseconds runs after the first paint, in small steps.
  const later = (fn) => (window.requestIdleCallback ? requestIdleCallback(fn, { timeout: 1500 }) : setTimeout(fn, 50));
  // (lineValues gives the page back to the browser after each line, so no step is one long block)
  handles.lines = new Promise(later).then(async () => {
    lines = await lineValues(model, tokenizer, manifest.meta.settings.corpus, makeTicker(8));
    Object.assign(values, lines.values);
    fill();
  });
  handles.measure = handles.repeat.done.then(() => {
    measured = measureValues(handles.repeat.results(), getLang());
    Object.assign(values, measured);
    fill();
  });
  handles.lines.catch((err) => console.error('ch13: could not compute line values', err));
  handles.measure.catch((err) => console.error('ch13: could not compute repetition values', err));
  return ctx;
}).catch((err) => {
  console.error('ch13: could not start the widgets', err);
  phase = 'error';
  showPlaceholder();
  throw err;
});

window.__ch13 = { ready, handles, values, get measured() { return measured; }, get lines() { return lines; } };

// ---------------------------------------------------------------------------------------------------------------
// The page check: the engine's rules and the prose's claims.

const sameArray = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

/** An independent top-k / top-p / temperature, written out from the definitions (not calling probabilities()). */
function reference(logits, { temperature = 1, topK = 0, topP = 1 }) {
  const V = logits.length;
  const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => logits[b] - logits[a] || a - b);
  const keep = topK > 0 && topK < V ? topK : V;
  const max = logits[order[0]];
  const e = new Float64Array(V);
  let total = 0;
  for (let r = 0; r < keep; r++) { e[order[r]] = Math.exp((logits[order[r]] - max) / temperature); total += e[order[r]]; }
  const p = new Float64Array(V);
  for (let r = 0; r < keep; r++) p[order[r]] = e[order[r]] / total;
  let cumulative = 0, m = keep;
  if (topP < 1) {
    for (let r = 0; r < keep; r++) { cumulative += p[order[r]]; if (cumulative >= topP - 1e-12) { m = r + 1; break; } }
  }
  let kept = 0;
  for (let r = 0; r < m; r++) kept += p[order[r]];
  const out = new Float64Array(V);
  for (let r = 0; r < m; r++) out[order[r]] = p[order[r]] / kept;
  return { probs: out, kept: m, order };
}

async function prepareValues() {
  await ready;
  handles.repeat.start();
  await Promise.all([handles.measure, handles.lines]);
}

window.__check = {
  prepareValues,
  async run() {
    const ctx = await ready;
    const { model, tok } = ctx;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    const near = (a, b, tol = 1e-9) => Math.abs(a - b) <= tol;
    const lab = handles.lab;

    // 1. the engine's filters against an independent version, for every preset prompt and many settings
    let combos = 0;
    for (const p of PROMPTS) {
      const logits = ctx.dists[p.id].logits;
      for (const temperature of [0.25, 0.7, 1, 2, 4]) for (const topK of [0, 1, 3, 10]) for (const topP of [0.3, 0.9, 1]) {
        combos += 1;
        const got = probabilities(logits, { temperature, topK, topP });
        const want = reference(logits, { temperature, topK, topP });
        const sum = got.reduce((s, x) => s + x, 0);
        const nKept = got.reduce((n, x) => n + (x > 0 ? 1 : 0), 0);
        const tag = `${p.id} T=${temperature} k=${topK} p=${topP}`;
        ok(near(sum, 1), `${tag}: probabilities add up to ${sum}`);
        ok(nKept === want.kept, `${tag}: kept ${nKept} tokens, the definition keeps ${want.kept}`);
        ok(got.every((x, i) => near(x, want.probs[i], 1e-9)), `${tag}: probabilities differ from the definition`);
        if (topK > 0 && topP === 1) ok(nKept === Math.min(topK, ctx.V), `${tag}: top-k kept ${nKept}, not ${topK}`);
        if (topP < 1 && topK === 0) {
          // the smallest prefix that reaches p: one token fewer would fall short
          const base = probabilities(logits, { temperature });
          const sorted = want.order.map((i) => base[i]);
          const upTo = (n) => sorted.slice(0, n).reduce((s, x) => s + x, 0);
          ok(upTo(nKept) >= topP - 1e-12 && (nKept === 1 || upTo(nKept - 1) < topP - 1e-12), `${tag}: top-p did not keep the smallest prefix`);
        }
      }
    }
    // the bars use the same numbers: every row of the lab's view adds up, and cut tokens carry a reason
    for (const p of PROMPTS) {
      lab.pick(p.id);
      for (const s of [{ greedy: true }, { greedy: false, temperature: 2, topK: 5, topP: 0.8 }, { greedy: false, temperature: 1, topK: 0, topP: 1 }]) {
        lab.setSettings({ temperature: 1, topK: 0, topP: 1, greedy: false });
        lab.setSettings(s);
        const v = lab.view();
        ok(near(v.finalSum, 1), `lab ${p.id}: the bars add up to ${v.finalSum}`);
        ok(v.rows.every((r) => r.kept || r.reason), `lab ${p.id}: a cut row has no reason`);
        const shown = v.rows.reduce((a, r) => a + r.final, 0) + v.others.final;
        ok(near(shown, 1), `lab ${p.id}: the rows plus "others" add up to ${shown}`);
      }
    }
    lab.pick(PROMPTS[0].id);
    lab.setSettings({ greedy: false, temperature: 1, topK: 0, topP: 1 });

    // 2. a small temperature is greedy: the best token takes (almost) everything, on every preset prompt
    for (const p of PROMPTS) {
      const logits = ctx.dists[p.id].logits;
      const best = rankOrder(logits)[0];
      const cold = probabilities(logits, { temperature: 0.001 });
      ok(cold[best] > 0.999, `${p.id}: at T = 0.001 the best token has ${cold[best]}`);
      ok(probabilities(logits, { temperature: 0 })[best] === 1, `${p.id}: T = 0 is not greedy`);
      let last = 0;
      for (const T of TEMPERATURES) {
        const hh = entropyBits(probabilities(logits, { temperature: T }));
        ok(hh > last, `${p.id}: the entropy does not grow with T (${last} then ${hh} at T=${T})`);
        last = hh;
      }
      ok(Math.abs(entropyBits(probabilities(logits, { temperature: 1e5 })) - Math.log2(ctx.V)) < 0.01, `${p.id}: a huge T is not uniform`);
    }

    // 3. generation: the same seed gives the same text, other seeds give other texts, the cache changes nothing
    const base = { greedy: false, temperature: 1, topK: 0, topP: 1 };
    const a1 = generateText(model, tok, PROMPTS[0].text, base, 7), a2 = generateText(model, tok, PROMPTS[0].text, base, 7);
    ok(sameArray(Array.from(a1.ids), Array.from(a2.ids)), 'the same seed gave two different texts');
    const distinct = new Set([1, 2, 3, 4, 5].map((s) => generateText(model, tok, PROMPTS[0].text, base, s).text));
    ok(distinct.size >= 4, `seeds 1 to 5 gave only ${distinct.size} different texts`);
    ok(a1.ids.length === a1.promptLength + N_NEW, `generate returned ${a1.ids.length} ids, expected ${a1.promptLength + N_NEW}`);
    const noCache = model.generate(tok.encode(PROMPTS[0].text), N_NEW, { temperature: 1 }, makeRng(7), { useCache: false });
    ok(sameArray(Array.from(noCache), Array.from(a1.ids)), 'generation with the KV cache differs from generation without it');
    const g1 = generateText(model, tok, PROMPTS[0].text, { greedy: true }, 1), g2 = generateText(model, tok, PROMPTS[0].text, { greedy: true }, 99);
    ok(g1.text === g2.text, 'greedy depends on the seed');

    // 4. the lab, used like a reader would
    lab.pick(PROMPTS[0].id);
    lab.setSettings({ greedy: false, temperature: 1, topK: 0, topP: 1 });
    const ctl = lab.controls();
    ctl.sliders.topK.set(3);
    ok(lab.view().keptCount === 3, `top-k 3 in the lab keeps ${lab.view().keptCount} tokens`);
    ok(lab.rowsText().filter((r) => r.includes(tr('ch13-cut-topk'))).length === Math.min(N_ROWS, ctx.V) - 3, 'the lab does not mark the 7 cut rows');
    ctl.sliders.topK.set(0);
    ctl.sliders.topP.set(0.5);
    ok(lab.view().keptCount === Number(values['ch13-p5-cat']), 'the lab and the prose disagree on top-p 0.5');
    ctl.sliders.topP.set(1);
    ok(TOP_K_MAX >= 10, 'the top-k slider cannot reach 10');
    lab.state.runs.length = 0;
    ctl.seed.value = 5; ctl.seed.dispatchEvent(new Event('input', { bubbles: true }));
    lab.pressGo(); lab.pressGo();
    ok(lab.runs().length === 2 && lab.runs()[0].seed === 5 && lab.runs()[0].text === lab.runs()[1].text, 'pressing "Generate" twice with one seed did not repeat the text');
    lab.pressNext();
    ok(lab.runs().length === 3 && lab.runs()[0].seed === 6 && lab.runs()[0].text !== lab.runs()[1].text, 'the next seed did not change the text');
    ctl.greedyToggle.set(true);
    lab.pressGo();
    const gr = lab.runs()[0];
    ok(gr.greedy && gr.complete >= 4 && gr.repeats >= 3, `a greedy run in the lab repeated only ${gr.repeats} of ${gr.complete} lines`);
    ok(document.querySelectorAll('#ch13-seed')[0].disabled, 'the seed field stays enabled under greedy');
    for (const p of PROMPTS) {   // the first sentence of the "Repetition" section: greedy repeats on every preset prompt
      const r = generateText(model, tok, p.text, { greedy: true }, 1);
      const an = analyseLines(r.prompt + r.text);
      ok(an.repeats >= 3, `greedy from "${p.text}" repeated only ${an.repeats} lines`);
    }
    lab.setSettings({ greedy: false, temperature: 1, topK: 0, topP: 1 });
    lab.pick(PROMPTS[0].id);
    lab.state.runs.length = 0;

    // 5. the other widgets
    handles.greedy.pick('cat');
    handles.greedy.add(1);
    ok(handles.greedy.text() === 'The cat sat on the mat', `the greedy widget wrote "${handles.greedy.text()}"`);
    handles.greedy.add(10);
    ok(handles.greedy.text().length > 30, 'the greedy widget did not grow');
    handles.greedy.reset();
    handles.temperature.pick('cat');
    handles.temperature.setIndex(4);
    ok(handles.temperature.readout().replace(/\s+/g, ' ').includes('T = 4'), // the readout keeps "T = 4" together with no-break spaces
       'the temperature readout does not follow the slider');
    handles.temperature.setIndex(2);

    // 6. the numbers and claims in the prose
    const catHot = view(ctx.dists.cat.logits, { temperature: 4 });
    ok(catHot.others.base > 0.5, `at T = 4 the tail holds only ${catHot.others.base}`);
    const catNow = view(ctx.dists.cat.logits, { temperature: 1 });
    ok(catNow.rows[0].base > 0.5 && catNow.rows[0].base > 10 * catNow.rows[1].base, 'the cat prompt is not dominated by one token');
    const girlNow = view(ctx.dists.girl.logits, { temperature: 1 });
    ok(girlNow.rows[0].base < 0.3 && girlNow.rows[0].base - girlNow.rows[1].base < 0.05, 'the girl prompt is not spread out');
    ok(view(ctx.dists.girl.logits, { temperature: 0.25 }).rows[0].base < 0.5, 'at T = 0.25 "The girl" is not still spread out');
    const kCount = (id, p) => keptCount(ctx.dists[id].logits, { temperature: 1, topP: p });
    ok(kCount('cat', 0.5) === 1 && kCount('girl', 0.5) > kCount('cat', 0.5), 'top-p 0.5 does not keep fewer tokens for the cat prompt than for the girl prompt');
    ok(kCount('dog', 0.9) < kCount('girl', 0.9), 'top-p 0.9 does not keep fewer tokens for the dog prompt than for the girl prompt');
    const dogView = view(ctx.dists.dog.logits, { temperature: 1 });
    ok(dogView.rows.slice(0, 5).reduce((s, r) => s + r.base, 0) > 0.99, 'the dog prompt has more than 1% outside the top 5');
    const girlTop5 = girlNow.rows.slice(0, 5).reduce((s, r) => s + r.base, 0);
    ok(girlTop5 < 0.9, `top-5 of "The girl" holds ${girlTop5}`);
    ok(girlNow.rows[4].base < 1.5 * girlNow.rows[6].base && girlNow.rows[6].base > 0.05, 'the verbs just under k = 5 are not nearly as likely as the last kept one');
    // words of the prose that depend on computed numbers: counts ("1 token", "six tokens"), "almost nothing", "also keeps"
    ok(kCount('girl', 0.9) === Number(values['ch13-md2-n']), `top-p 0.9 keeps ${kCount('girl', 0.9)} tokens for "The girl"; the worked example says ${values['ch13-md2-n']}`);
    ok(Number(values['ch13-md2-cum-prev']) < 0.9 && Number(values['ch13-md2-cum-n']) >= 0.9, 'the worked example: one token fewer does not reach 0.9 and the full group does');
    ok(Number(values['ch13-p9-cat-more']) === kCount('cat', 0.9) - 1 && catNow.rows[1].base < 0.05, 'the cat prompt: the next token after the favourite is not small');
    ok(kCount('cat', 0.9) === kCount('girl', 0.9), 'the prose says "The cat sat on the" keeps as many tokens as "The girl" at p = 0.9');
    ok(kCount('cat', 0.5) === 1 && kCount('dog', 0.9) === 2 && kCount('girl', 0.5) === 3, 'the prose says 1, 2 and 3 tokens for the top-p examples');
    ok(catNow.rows.reduce((a, r) => a + r.base, 0) > 0.99, 'the top ten tokens of the cat prompt hold less than 0.99 at T = 1, so "cuts almost nothing" is wrong');
    ok(dogView.rows.slice(5, 10).every((r) => r.base < 0.001), 'the dog prompt has tokens 6 to 10 above 0.001');
    ok(view(ctx.dists.cat.logits, { temperature: 2 }).rows.reduce((a, r) => a + r.base, 0) < 0.8, 'the top ten tokens of the cat prompt hold 0.8 or more at T = 2');
    ok(girlNow.rows.filter((r) => r.base >= 0.01).length === 7 && Array.from(girlNow.base).filter((x) => x >= 0.01).length === Number(values['ch13-girl-n']), 'the count of girl tokens with at least 0.01 differs from the prose');
    // greedy switches the lab's three sliders off, step buttons included
    lab.setSettings({ greedy: true });
    ok(Object.values(lab.controls().sliders).every((sl) => sl.input.disabled && Array.from(sl.el.querySelectorAll('button')).every((b) => b.disabled)), 'under greedy a slider or its step button is still enabled');
    lab.setSettings({ greedy: false });
    ok(Object.values(lab.controls().sliders).every((sl) => !sl.input.disabled), 'a slider stays disabled after greedy is switched off');
    // the 11th token of the cat prompt, which the prose calls "a word from the Romanian part of the training text"
    const r11 = tok.vocab[catNow.order[10]].trim();
    const corpusLines = generateCorpus({ sentences: 3000 }).split('\n');
    const words = (l) => l.split(/[ .]/);
    ok(corpusLines.some((l) => !l.startsWith('The ') && words(l).includes(r11)), `"${r11}" is not a word of the Romanian lines of the training text`);
    ok(!corpusLines.some((l) => l.startsWith('The ') && words(l).includes(r11)), `"${r11}" also occurs in English lines`);
    ok(catNow.base[catNow.order[10]] < 0.001, 'the 11th token of the cat prompt is not very unlikely at T = 1');
    ok(values['ch13-V'] === '576' || Number(values['ch13-V']) === ctx.V, 'the vocabulary size differs from the prose value');

    // 7. the repetition measurement and the whole-line probabilities that the prose quotes
    await prepareValues();
    const sum = handles.repeat.summary();
    ok(sum.greedy.share > 0.5, `greedy repeated only ${sum.greedy.share} of its lines`);
    ok(sum.plain.share < 0.15, `plain sampling repeated ${sum.plain.share} of its lines`);
    ok(sum.greedy.share > 4 * sum.plain.share, 'greedy does not repeat clearly more than plain sampling');
    ok(sum.cold.share > 3 * sum.plain.share, `a low temperature repeats ${sum.cold.share}, not clearly more than plain sampling ${sum.plain.share}`);
    ok(sum.cold.share < sum.greedy.share + 0.15, 'a low temperature repeats clearly more than greedy');
    ok(sum.nucleus.share < 0.15, `top-p 0.9 repeated ${sum.nucleus.share} of its lines`);
    ok(Math.abs(sum.nucleus.share - sum.plain.share) < 0.1, 'top-p 0.9 and plain sampling differ clearly in repetition');
    ok(measured && measured.sentence.length > 0, 'the loop sentence was not found');
    const loopRuns = handles.repeat.results().filter((r) => r.row === 'greedy');
    const loopN = loopRuns.filter((r) => { const l = r.text.split('\n').slice(0, -1); return l[l.length - 1] === measured.sentence; }).length;
    ok(loopN >= loopRuns.length - 1, `only ${loopN} of ${loopRuns.length} greedy texts end in the loop sentence`);
    const lp = lines.lines;
    ok(lp.length >= 3, 'fewer than three complete lines after the first');
    const ids3 = lp.slice(0, 3).map((l) => tok.decode(lines.ids.slice(l.start, l.end)).replace(/\n$/, ''));
    ok(ids3.every((x) => x === measured.sentence), `the first three lines are not the loop sentence: ${ids3.join(' | ')}`);
    const pr = lp.slice(0, 3).map((l) => l.p);
    ok(pr.every((x) => x > 0.02 && x < 0.2), `the sentence probability is ${pr.join(', ')}`);
    ok(Math.max(...pr) / Math.min(...pr) < 1.1, `the sentence probability changes with repetition: ${pr.join(', ')}`);
    ok(pr[0] < 0.2 && pr[0] > 0, 'the sentence is not unlikely as a whole');
    ok(lines.corpus.sentence === measured.sentence, 'the corpus count is for a different sentence than the loop sentence');
    ok(Math.abs(lines.corpus.n / lines.corpus.total - pr[0]) < 0.02, `the sentence is ${lines.corpus.n} of ${lines.corpus.total} corpus lines, not close to the model's ${pr[0]}`);
    // every token of that sentence was the best one at its step (greedy took it)
    for (const l of lp.slice(0, 3)) {
      for (let tpos = l.start; tpos < l.end; tpos++) {
        const lg = logitsAfter(model, lines.ids.slice(0, tpos));
        ok(rankOrder(lg)[0] === lines.ids[tpos], `token ${tpos} of the greedy text is not the best token`);
      }
    }
    // the same line probabilities again, computed in one go, equal the ones on the page
    const again = linePrefixProbabilities(model, lines.ids, tok.encode('\n')[0]);
    ok(near(again[0].p, lp[0].p, 1e-12), 'line probabilities are not reproducible');

    // 8. no number is missing
    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    const pending = Array.from(document.querySelectorAll('span[data-value]')).filter((n) => n.textContent === '…').map((n) => n.dataset.value);
    ok(pending.length === 0, `prose values still pending: ${pending.join(', ')}`);
    return {
      ok: problems.length === 0,
      details: problems.length ? problems.slice(0, 8).join('; ') : `${combos} filter settings match the definitions; seeds, the cache, the lab and the prose's claims hold`,
    };
  },
};
