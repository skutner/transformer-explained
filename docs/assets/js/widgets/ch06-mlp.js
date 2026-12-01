// Chapter 6 (The MLP block): the activation explorer, the "why a non-linearity" widget and the MLP on one token.
// The first two need only the engine and are drawn at once; the third needs the demo model, so it shows a
// loading message until the model has arrived.

import { h } from '../ui/util.js';
import { t, onLangChange } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import S from '../i18n/ch06.js';
import { buildContext } from './ch06/context.js';
import { mountActivations } from './ch06/activations.js';
import { mountCollapse } from './ch06/collapse.js';
import { mountOneToken } from './ch06/one-token.js';
import { pointAt, ACTS, evalAct } from './ch06/acts.js';
import { trainAll, exampleMatrices, exampleRun } from './ch06/fit.js';
import { mlpStages, mlpReference, maxDiff } from './ch06/mlp.js';

const tr = (k, v) => t(S, k, v);
const hosts = {
  activations: document.querySelector('[data-widget="ch06-activations"]'),
  collapse: document.querySelector('[data-widget="ch06-collapse"]'),
  oneToken: document.querySelector('[data-widget="ch06-one-token"]'),
};
for (const host of Object.values(hosts)) host?.classList.add('ch06-widget');

const handles = {};
// The loading and error messages follow a language switch for as long as they are on screen.
let shown = null;
function skeleton(host, key, cls = '') {
  shown = { host, key, cls };
  host?.replaceChildren(h('p', { class: ['widget-caption', cls], role: cls ? 'alert' : null, text: tr(key) }));
}
onLangChange(() => { if (shown) skeleton(shown.host, shown.key, shown.cls); });

// The two widgets that need only the engine
handles.activations = hosts.activations ? mountActivations(hosts.activations) : null;
handles.collapse = hosts.collapse ? mountCollapse(hosts.collapse) : null;
skeleton(hosts.oneToken, 'ch06-loading');

const ready = buildContext().then((ctx) => {
  shown = null;
  handles.ctx = ctx;
  handles.oneToken = mountOneToken(hosts.oneToken, ctx);
  const fill = () => { ctx.refreshWords(); fillValues(document.querySelector('article'), ctx.values, { digits: 3 }); };
  fill();
  onLangChange(fill);
  for (const host of Object.values(hosts)) if (host) host.dataset.ready = 'true';
  document.documentElement.dataset.ch06Ready = 'true';
  return ctx;
}).catch((err) => {
  console.error('ch06: could not start the widgets', err);
  skeleton(hosts.oneToken, 'ch06-error', 'ch06-error');
  throw err;
});

// A script hook for tests: wait for the widgets, then check the chapter's claims with the engine.
window.__ch06 = { ready, handles };
window.__check = {
  async run() {
    const ctx = await ready;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    const near = (a, b, tol) => Math.abs(a - b) <= tol;

    // 1. the MLP stage by stage equals the model's own MLP, for every token and every block
    let worst = 0;
    for (let b = 0; b < ctx.model.blocks.length; b++) {
      for (let i = 0; i < ctx.labels.length; i++) {
        const x = ctx.oneToken.tape[b].input[i];
        const s = mlpStages(ctx.model.blocks[b], x);
        worst = Math.max(worst, maxDiff(s.out, ctx.oneToken.tape[b].output[i]), maxDiff(s.out, mlpReference(ctx.model.blocks[b], x)));
      }
    }
    ok(worst < 1e-5, `the MLP written out stage by stage differs from the model's MLP by ${worst}`);
    ok(ctx.hidden === ctx.model.blocks[0].mlp.gate.weight.shape[1], 'hidden width of the page differs from the model');

    // 2. the widget shows the chosen token and block
    handles.oneToken.select(1, 1);
    const cur = handles.oneToken.current();
    ok(cur.pos === 1 && cur.block === 1, 'the one-token widget did not take the selection');
    ok(hosts.oneToken.querySelectorAll('.ch06-stage').length === 6, 'the one-token widget should show six stages');
    ok(near(cur.stages.out[0], ctx.oneToken.tape[1].output[1][0], 1e-5), 'the widget output differs from the tape');
    handles.oneToken.select(1, 0);

    // 3. two matrices are one matrix; a ReLU in between breaks it
    const ex = exampleRun(exampleMatrices(), [1, 0.5]);
    ok(ex.gap < 1e-5, `two steps and one step differ by ${ex.gap}`);
    ok(ex.reluGap > 0.1, 'the ReLU should change the output of the example');

    // 4. the fit: without an activation the network stays a line, with one it follows the wave
    const fits = Object.fromEntries(trainAll(['none', 'relu', 'gelu', 'silu']).map((f) => [f.kind, f]));
    ok(fits.none.loss > 0.3, `the network without an activation should not fit (error ${fits.none.loss})`);
    for (const k of ['relu', 'gelu', 'silu']) ok(fits[k].loss < 0.05, `${k}: the network should fit the wave (error ${fits[k].loss})`);
    const c = fits.none.collapsed();
    const xs = [-2, 0, 1.5];
    const pred = fits.none.predict(xs);
    xs.forEach((x, i) => ok(near(pred[i], c.slope * x + c.shift, 1e-4), 'the network without an activation is not the line a·x + b'));

    // 5. the activations: slopes from the backward pass agree with finite differences of the values
    for (const a of ACTS) {
      const eps = 1e-2;
      for (const x of [-2, -0.5, 0.7, 2.5]) {
        const lo = evalAct(a, [x - eps]).value[0], hi = evalAct(a, [x + eps]).value[0];
        ok(near((hi - lo) / (2 * eps), evalAct(a, [x]).slope[0], 2e-3), `${a.id}: slope at ${x} does not match the curve`);
      }
    }
    const p = pointAt(1);
    ok(p.relu.value === 1 && near(p.gelu.value, 0.8412, 1e-3) && near(p.silu.value, 0.7311, 1e-3), 'activation values at x = 1');
    handles.activations.setX(-1);
    const rows = hosts.activations.querySelectorAll('.ch06-table tbody tr');
    ok(rows.length === 3, 'the activation table should have three rows');
    ok(/−0\.159/.test(rows[1]?.textContent || ''), 'the GELU row at x = -1 should show −0.159');

    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    return { ok: problems.length === 0, details: problems.length ? problems.join('; ') : `MLP stages match the model (largest difference ${worst.toExponential(1)}); two matrices equal one; fits and slopes check out` };
  },
};
