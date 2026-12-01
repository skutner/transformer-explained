// Chapter 3 (Attention): the step-through, the "why divide by √d_k" demonstration, the matrix diagram and the heatmap of
// the demo model. The skeletons are drawn at once; the model is fetched, then the widgets replace the skeletons.
// Every number in the prose is computed here (small engine example, scale study, demo model) and filled with fillValues.

import { h } from '../ui/util.js';
import { t, onLangChange } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import S from '../i18n/ch03.js';
import { getDemoModel } from '../model/demo.js';
import { buildExample, scaleStudy, headFindings, nextToken, modelAttention, RUNNING_TEXT } from './ch03/data.js';
import { exampleValues, scaleValues, demoValues, findingClaims, wordValues } from './ch03/values.js';
import { mountSteps, MULTS } from './ch03/steps.js';
import { mountScale } from './ch03/scale.js';
import { mountMap } from './ch03/map.js';
import { mountQkvDiagram } from './ch03/diagram.js';
import { rich } from './ch03/rich.js';

const tr = (k, v) => t(S, k, v);
const hosts = {
  steps: document.querySelector('[data-widget="ch03-attention-steps"]'),
  scale: document.querySelector('[data-widget="ch03-scale"]'),
  map: document.querySelector('[data-widget="ch03-attention-map"]'),
  diagram: document.querySelector('[data-widget="ch03-qkv-diagram"]'),
};

// The loading and error messages follow a language switch for as long as they are on screen.
let shown = null;
function skeleton(key, cls = '') {
  shown = { key, cls };
  for (const [name, host] of Object.entries(hosts)) {
    if (!host || name === 'diagram') continue;
    host.classList.add('ch03-widget');
    host.replaceChildren(h('p', { class: ['widget-caption', cls], role: cls ? 'alert' : null, text: tr(key) }));
  }
}
skeleton('ch03-loading');
onLangChange(() => { if (shown) skeleton(shown.key, shown.cls); });

const idle = () => new Promise((r) => (window.requestIdleCallback ? window.requestIdleCallback(() => r(), { timeout: 300 }) : setTimeout(r, 30)));

const handles = {};

// The diagram needs no model: it draws at once.
if (hosts.diagram) {
  const inner = h('div', { class: 'ch03-diagram-host' });
  hosts.diagram.classList.add('ch03-widget');
  const dgTitle = h('h3', { class: 'widget-title' });
  const dgCaption = h('p', { class: 'widget-caption' });
  const dgText = () => { dgTitle.textContent = tr('ch03-dg-title'); dgCaption.replaceChildren(...rich(tr('ch03-dg-caption'))); };
  dgText();
  onLangChange(dgText);
  hosts.diagram.replaceChildren(dgTitle, inner, dgCaption);
  handles.diagram = mountQkvDiagram(inner);
}

const ready = (async () => {
  const { model, tokenizer: tok, manifest } = await getDemoModel();
  await idle(); // the first paint comes before the work below
  const example = buildExample(tok);
  const study = scaleStudy();
  shown = null;
  const ctx = { model, tok, manifest, example, study };
  handles.ctx = ctx;
  if (hosts.steps) handles.steps = mountSteps(hosts.steps, ctx);
  if (hosts.scale) handles.scale = mountScale(hosts.scale, ctx);
  if (hosts.map) handles.map = mountMap(hosts.map, ctx);
  await idle();
  const findings = headFindings(model, tok);
  const next = nextToken(model, tok, 'The cat sat on the', { k: 3 });
  ctx.findings = findings;
  ctx.values = { ...exampleValues(example), ...scaleValues(study), ...demoValues(ctx, findings, next) };
  const fill = () => { Object.assign(ctx.values, wordValues(example)); fillValues(document.querySelector('article'), ctx.values); };
  fill();
  onLangChange(fill);
  for (const host of Object.values(hosts)) if (host) host.dataset.ready = 'true';
  document.documentElement.dataset.ch03Ready = 'true';
  return ctx;
})().catch((err) => {
  console.error('ch03: could not start the widgets', err);
  skeleton('ch03-error', 'ch03-error');
  throw err;
});

// A script hook for tests and for the page checker.
window.__ch03 = { ready, handles };
window.__check = {
  async run() {
    const ctx = await ready;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    const steps = handles.steps;

    // 1. the step-through: for every query and every slider position the weights sum to 1, the masked weights are 0,
    //    and the output is the weighted sum (data.js and the engine agree)
    problems.push(...steps.selfCheck());
    for (const q of [0, 2, 5]) {
      steps.setQuery(q);
      steps.setStage(5);
      const row = steps.row;
      ok(Math.abs(row.weights.reduce((s, v) => s + v, 0) - 1) < 1e-5, `query ${q}: the shown weights do not sum to 1`);
      ok(row.weights.slice(q + 1).every((w) => w === 0), `query ${q}: a masked weight is not 0`);
      const cells = hosts.steps.querySelectorAll('.ch03-band-w .ch03-wcell .ch03-num');
      ok(cells.length === ctx.example.T, `query ${q}: the weight band has ${cells.length} cells`);
      ok(Math.abs(Array.from(cells).reduce((s, c) => s + Number(c.textContent), 0) - 1) < 0.04, `query ${q}: the displayed weights do not add up to about 1`);
      const sumRow = hosts.steps.querySelector('.ch03-sum-row');
      ok(sumRow && sumRow.querySelectorAll('td').length === ctx.example.dk + 1, `query ${q}: no sum row`);
    }
    for (const m of MULTS) { steps.setMult(m); ok(Math.abs(steps.row.weights.reduce((s, v) => s + v, 0) - 1) < 1e-5, `×${m}: weights do not sum to 1`); }
    steps.setMult(1); steps.setQuery(2); steps.setStage(1);

    // 2. the scale demonstration: the spread of the dot products is √d_k, and the division brings it back to 1
    problems.push(...handles.scale.selfCheck());
    handles.scale.set(1024);
    ok(hosts.scale.querySelectorAll('.ch03-bcol').length === 2 * ctx.example.T, 'the scale widget shows two rows of bars');
    handles.scale.set(64);

    // 3. the heatmap of the demo model: rows sum to 1, future cells are 0, the picker changes the map
    problems.push(...handles.map.selfCheck());
    handles.map.set({ layer: 1, head: 3, text: RUNNING_TEXT });
    ok(hosts.map.querySelector('canvas'), 'the heatmap is drawn');
    ok(handles.map.data?.T === ctx.example.T, 'the running example has the same number of tokens in the demo model');
    handles.map.set({ layer: 0, head: 2 });
    handles.map.set({ text: '' });
    ok(handles.map.data === null, 'empty text shows no map');
    handles.map.set({ text: RUNNING_TEXT });

    // the page says layer 0, head 2 reads other tokens than the animal in these two sentences
    for (const [text, at] of [['The cat drank the milk.', 3], ['The boy ran to the park.', 4]]) {
      const a = modelAttention(ctx.model, ctx.tok, text);
      const rowv = a.maps[0][2][at];
      ok(rowv.indexOf(Math.max(...rowv)) !== 1, `layer 0 head 2 should not read the animal most in "${text}"`);
    }

    // the page says layer 1 heads 2 and 3 read the token two places back, not the verb: in "The dog ate the bone." that is ␣dog
    {
      const a = modelAttention(ctx.model, ctx.tok, 'The dog ate the bone.');
      const rowv = (l, k) => a.maps[l][k][3];
      for (const k of [2, 3]) {
        const r = rowv(1, k);
        ok(r.indexOf(Math.max(...r)) === 1, `layer 1 head ${k} should read ␣dog most at ␣the in "The dog ate the bone."`);
      }
    }

    // 4. the prose claims about the heads still hold, and every value in the prose is filled
    problems.push(...findingClaims(ctx.findings));
    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    return { ok: problems.length === 0, details: problems.length ? problems.slice(0, 8).join('; ') : 'step-through, scale demonstration, diagram and heatmap work' };
  },
};
