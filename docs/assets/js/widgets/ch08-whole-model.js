// Chapter 8 (The whole model): the architecture walk, the output bars, the parameter counter and the comparison of the
// three presets. The counter and the comparison do not need the demo model's weights, so they appear at once; the walk and
// the output bars replace their placeholders when the model has loaded. Every number in the prose comes from here through
// fillValues: from the engine, from the demo model, or from the formulas that __check compares with the engine.

import { h, fmtInt } from '../ui/util.js';
import { t, onLangChange } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import { GPT, ARCH } from '../engine/index.js';
import { softmaxArray } from '../model/inspect.js';
import S from '../i18n/ch08.js';
import { buildContext, show, unembeddingColumn, dot, skipBlocks, massOn, SURFACES, PLACES } from './ch08/context.js';
import { mountArchitecture } from './ch08/arch.js';
import { mountOutput, PROMPTS } from './ch08/output.js';
import { mountParams } from './ch08/params.js';
import { mountCompare, COLUMNS, ROWS } from './ch08/compare.js';
import { countParams, engineCount, problem, int, GPT2_SMALL, LLAMA_7B } from './ch08/params-core.js';
import { TOY_SIZES } from '../model/toy-model.js';

const tr = (k, v) => t(S, k, v);
const hosts = {
  arch: document.querySelector('[data-widget="ch08-architecture"]'),
  output: document.querySelector('[data-widget="ch08-output"]'),
  params: document.querySelector('[data-widget="ch08-params"]'),
  compare: document.querySelector('[data-widget="ch08-compare"]'),
};
for (const host of Object.values(hosts)) host?.classList.add('ch08-widget');

const f2 = (v) => v.toFixed(2).replace('-', '−');
const f3 = (v) => v.toFixed(3).replace('-', '−');
const sci = (v) => v.toExponential(1).replace('-', '−');
const pct = (v) => `${(v * 100).toFixed(1)}%`;
const big = fmtInt;
const article = () => document.querySelector('article');
const values = {};
const fill = () => fillValues(article(), values, { digits: 3 });

// ---- the models the chapter names: counted by formula (checked against the engine in __check) ----
const TOY = { ...ARCH.modern, ...TOY_SIZES, positions: 'rope' };
const DEMO_SIZES_KEYS = ['vocabSize', 'contextLength', 'dModel', 'nLayers', 'nHeads'];

function countValues() {
  const g = countParams(GPT2_SMALL), l = countParams(LLAMA_7B), toy = countParams(TOY);
  const v = {
    'ch08-gpt2-d': GPT2_SMALL.dModel, 'ch08-gpt2-L': GPT2_SMALL.nLayers, 'ch08-gpt2-h': GPT2_SMALL.nHeads,
    'ch08-gpt2-V': int(GPT2_SMALL.vocabSize), 'ch08-gpt2-T': int(GPT2_SMALL.contextLength), 'ch08-gpt2-f': int(GPT2_SMALL.mlpHidden),
    'ch08-gpt2-total': int(g.total),
    'ch08-gpt2-share-emb': pct(g.parts.embeddings / g.total),
    'ch08-gpt2-tok': int(g.tokenTable), 'ch08-gpt2-pos': int(g.positions),
    'ch08-gpt2-A': int(g.perBlock.attention), 'ch08-gpt2-M': int(g.perBlock.mlp), 'ch08-gpt2-n2': int(g.perBlock.norms),
    'ch08-gpt2-block': int(g.perBlock.attention + g.perBlock.mlp + g.perBlock.norms),
    'ch08-gpt2-blocks': int(GPT2_SMALL.nLayers * (g.perBlock.attention + g.perBlock.mlp + g.perBlock.norms)),
    'ch08-gpt2-nf': int(g.finalNorm),
    'ch08-llama-d': int(LLAMA_7B.dModel), 'ch08-llama-L': LLAMA_7B.nLayers, 'ch08-llama-h': LLAMA_7B.nHeads,
    'ch08-llama-V': int(LLAMA_7B.vocabSize), 'ch08-llama-f': int(LLAMA_7B.mlpHidden),
    'ch08-llama-23': int((2 / 3) * 4 * LLAMA_7B.dModel),
    'ch08-llama-total': int(l.total), 'ch08-llama-gb': (l.total * 2 / 1e9).toFixed(1),
    'ch08-llama-share-mlp': pct(l.parts.mlp / l.total), 'ch08-llama-share-attn': pct(l.parts.attention / l.total),
    'ch08-llama-share-emb': pct((l.parts.embeddings + l.parts.output) / l.total),
    'ch08-llama-tok': int(l.tokenTable),
    'ch08-llama-A': int(l.perBlock.attention), 'ch08-llama-M': int(l.perBlock.mlp), 'ch08-llama-n2': int(l.perBlock.norms),
    'ch08-llama-block': int(l.perBlock.attention + l.perBlock.mlp + l.perBlock.norms),
    'ch08-llama-blocks': int(LLAMA_7B.nLayers * (l.perBlock.attention + l.perBlock.mlp + l.perBlock.norms)),
    'ch08-llama-nf': int(l.finalNorm),
    'ch08-toy-total': int(toy.total),
  };
  return v;
}
Object.assign(values, countValues());

/** Numbers that come from the demo model and from its recorded run. */
function modelValues(ctx, arch) {
  const { model, run } = ctx;
  const c = model.config;
  const demo = countParams(c);
  const T = run.T, V = c.vocabSize, d = c.dModel;
  const lastToken = show(run.pieces[T - 1]);
  const embeddingNode = run.tape.nodes.find((n) => n.path === 'wte' && n.op === 'embedding') || run.tape.nodes.find((n) => n.op === 'embedding');
  const probsNode = run.tape.nodes[run.tape.nodes.length - 1];
  const top = run.top;
  const rank = (i) => ({ token: show(top[i].token), p: top[i].p, logit: top[i].logit });
  const first = rank(0), second = rank(1);
  const sum10 = top.slice(0, 10).reduce((s, r) => s + r.p, 0);
  // the hidden vector times the first token's column of the unembedding
  const column = unembeddingColumn(model, top[0].id);
  const products = Array.from(run.hidden, (x, k) => x * column[k]);
  const score = products.reduce((s, x) => s + x, 0);
  let total = 0;
  for (const z of run.logits) total += Math.exp(z);
  // adding the same number to every score changes nothing
  const shifted = softmaxArray(Float64Array.from(run.logits, (z) => z + 5));
  let shiftErr = 0;
  for (let j = 0; j < V; j++) shiftErr = Math.max(shiftErr, Math.abs(shifted[j] - run.probs[j]));
  // the same last token sent straight to the final norm and the unembedding, and a text that should end on a place
  const skipped = skipBlocks(model, ctx.tok, run.text);
  const ran = ctx.analyse('The cat ran to the', 3);
  const girl = ctx.analyse(PROMPTS.find((p) => p.id === 'girl').text, 3);
  return {
    'ch08-d': d, 'ch08-L': c.nLayers, 'ch08-h': c.nHeads, 'ch08-hkv': c.nKVHeads, 'ch08-f': c.mlpHidden,
    'ch08-V': V, 'ch08-T': T, 'ch08-last-token': lastToken,
    'ch08-tape-ops': arch ? arch.gv.ops.length : '—',
    'ch08-shape-stream': embeddingNode ? embeddingNode.shape.join('×') : '—',
    'ch08-shape-probs': `[${probsNode.shape.join(', ')}]`,
    'ch08-n-logits': int(T * V),
    'ch08-shift-err': sci(shiftErr),
    'ch08-top1': first.token, 'ch08-top1-p': f3(first.p), 'ch08-top1-logit': f2(first.logit),
    'ch08-top2': second.token, 'ch08-top2-p': f3(second.p), 'ch08-top2-logit': f2(second.logit),
    'ch08-gap': f2(first.logit - second.logit), 'ch08-gap-ratio': (Math.exp(first.logit - second.logit)).toFixed(1),
    'ch08-top-list': top.slice(0, 5).map((r) => show(r.token)).join(', '),
    'ch08-top10-p': f3(sum10),
    'ch08-skip-surfaces': `${(massOn(ctx.tok, skipped, SURFACES) * 100).toFixed(0)}%`,
    'ch08-ran-top': ran.top.slice(0, 3).map((r) => show(r.token)).join(', '),
    'ch08-girl-top': show(girl.top[0].token), 'ch08-girl-p': f3(girl.top[0].p),
    'ch08-md-products': products.slice(0, 3).map(f2).join(', '),
    'ch08-md-engine-logit': f2(first.logit),
    'ch08-md-logit-err': sci(Math.abs(score - first.logit)),
    'ch08-md-exp': big(Math.exp(first.logit)), 'ch08-md-exp-sum': big(total),
    'ch08-md-prob-sum': run.probs.reduce((s, p) => s + p, 0).toFixed(3),
    'ch08-demo-total': int(demo.total), 'ch08-demo-engine': int(model.paramCount()),
    'ch08-demo-share-emb': pct((demo.parts.embeddings + demo.parts.output) / demo.total),
  };
}

// ---- mounting ----
let placeholder = 'loading'; // 'loading', 'error', or null once the walk and the output bars are mounted
const skeleton = () => {
  if (!placeholder) return;
  const error = placeholder === 'error';
  for (const host of [hosts.arch, hosts.output]) host?.replaceChildren(h('p', { class: ['widget-caption', error ? 'ch08-error' : ''], role: error ? 'alert' : null, text: tr(error ? 'ch08-error' : 'ch08-loading') }));
};
skeleton();
onLangChange(skeleton);

const handles = {};
const demoSizes = () => ({ vocabSize: 576, contextLength: 32, dModel: 64, nLayers: 2, nHeads: 4 });

// the parameter counter and the comparison table need no model weights, so they appear at once; the counter's demo-model preset is enabled when the model has loaded
handles.params = mountParams(hosts.params);
handles.compare = mountCompare(hosts.compare, { sizes: demoSizes() });

const ready = buildContext().then((ctx) => {
  handles.ctx = ctx;
  const c = ctx.model.config;
  placeholder = null;
  handles.arch = mountArchitecture(hosts.arch, ctx);
  handles.output = mountOutput(hosts.output, ctx);
  handles.params.setDemo({ ...c });
  const sizes = {}; for (const k of DEMO_SIZES_KEYS) sizes[k] = c[k];
  if (DEMO_SIZES_KEYS.some((k) => sizes[k] !== demoSizes()[k])) handles.compare.setSizes(sizes); // the table started from the sizes the demo model is trained with
  Object.assign(values, modelValues(ctx, handles.arch));
  fill();
  onLangChange(fill);
  for (const host of Object.values(hosts)) host.dataset.ready = 'true';
  document.documentElement.dataset.ch08Ready = 'true';
  return ctx;
}).catch((err) => {
  console.error('ch08: could not start the widgets', err);
  placeholder = 'error';
  skeleton();
  fill();
  throw err;
});

window.__ch08 = { ready, handles, values };

// A script hook for the page checker and for tests.
window.__check = {
  async run() {
    const ctx = await ready;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    const raf2 = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

    // 1. the parameter formulas equal the engine's own count, for many settings
    const sizes = [
      { vocabSize: 6, contextLength: 4, dModel: 4, nLayers: 1, nHeads: 2 },
      { vocabSize: 40, contextLength: 8, dModel: 16, nLayers: 2, nHeads: 4 },
      { vocabSize: 100, contextLength: 12, dModel: 24, nLayers: 3, nHeads: 6, nKVHeads: 3, mlpHidden: 50 },
      { vocabSize: 33, contextLength: 7, dModel: 32, nLayers: 1, nHeads: 8, nKVHeads: 1 },
    ];
    let tested = 0;
    const configs = [];
    for (const s of sizes) {
      for (const a of Object.values(ARCH)) configs.push({ ...a, ...s });
      for (const mlp of ['relu', 'gelu', 'swiglu']) for (const positions of ['learned', 'sinusoidal', 'rope', 'none']) {
        for (const [norm, normPlacement] of [['layernorm', 'pre'], ['layernorm', 'post'], ['rmsnorm', 'pre'], ['rmsnorm', 'post']]) {
          for (const [tieEmbeddings, bias] of [[false, false], [true, true], [true, false], [false, true]]) {
            configs.push({ ...s, mlp, positions, norm, normPlacement, tieEmbeddings, bias });
          }
        }
      }
    }
    configs.push({ ...ctx.model.config }, { ...TOY });
    for (const cfg of configs) {
      if (problem(cfg)) continue;
      const a = countParams(cfg).total, b = engineCount(GPT, cfg);
      tested++;
      if (a !== b) { ok(false, `the formula counts ${a} but the engine ${b} for ${JSON.stringify(cfg)}`); break; }
    }
    ok(tested > 500, `only ${tested} settings were compared with the engine`);
    ok(countParams(ctx.model.config).total === ctx.model.paramCount(), 'the formula does not match the demo model');
    ok(countParams(TOY).total === 220, `the toy model has ${countParams(TOY).total} numbers, expected 220`);
    // the two real models of the prose
    ok(countParams(GPT2_SMALL).total === 124439808, `GPT-2 small counts ${countParams(GPT2_SMALL).total}`);
    ok(countParams(LLAMA_7B).total === 6738415616, `LLaMA 7B counts ${countParams(LLAMA_7B).total}`);
    // the widget: presets, and its engine check on a small one
    const pw = handles.params;
    pw.preset('llama');
    ok(pw.total() === 6738415616, `the counter shows ${pw.total()} for LLaMA 7B`);
    ok(pw.parts().reduce((s, p) => s + p.n, 0) === pw.total(), 'the parts of the counter do not add up to its total');
    pw.preset('gpt2');
    ok(pw.total() === 124439808, `the counter shows ${pw.total()} for GPT-2 small`);
    pw.preset('demo');
    await new Promise((r) => setTimeout(r, 400));
    ok(pw.total() === ctx.model.paramCount(), 'the counter does not match the demo model');
    ok(pw.engineCheckState() === 'equal', `the counter's engine check says "${pw.engineCheckState()}"`);
    pw.set({ tieEmbeddings: true });
    ok(pw.parts().find((p) => p.id === 'output').n === 0, 'tying the tables should leave the output table with no numbers of its own');
    pw.set({ positions: 'learned', contextLength: 128 });
    await new Promise((r) => setTimeout(r, 400));
    ok(pw.engineCheckState() === 'equal', 'the engine check fails for learned positions');
    pw.preset('gpt2');

    // what the prose says about skipping the blocks: surfaces already lead, and "The cat ran to the" ends on places
    const skipProbs = skipBlocks(ctx.model, ctx.tok, ctx.run.text);
    const skipSurf = massOn(ctx.tok, skipProbs, SURFACES), skipPlaces = massOn(ctx.tok, skipProbs, PLACES);
    ok(skipSurf > skipPlaces && skipSurf > 0.5, `without the blocks the surfaces have ${skipSurf} and the places ${skipPlaces}`);
    const ranTop = ctx.analyse('The cat ran to the', 5).top.slice(0, 5).map((r) => r.token.trim());
    ok(ranTop.every((w) => PLACES.includes(w)), `after "The cat ran to the" the top tokens are ${ranTop.join(', ')}, not all places`);

    // 2. the output: probabilities sum to 1 and match nextToken; scores are dot products
    const run = ctx.run;
    const psum = run.probs.reduce((s, p) => s + p, 0);
    ok(Math.abs(psum - 1) < 1e-5, `the probabilities add up to ${psum}`);
    let worst = 0;
    for (let j = 0; j < run.V; j++) worst = Math.max(worst, Math.abs(run.probs[j] - run.reference.probs[j]));
    ok(worst < 1e-4, `the recorded probabilities differ from nextToken by ${worst}`);
    ok(run.top[0].token === ' mat', `the top token is "${run.top[0].token}", the chapter says ␣mat`);
    // the chapter says the ten most likely tokens are exactly the ten surfaces of the training text (the `surfaces` list of model/corpus.js)
    const topTen = run.top.slice(0, 10).map((r) => r.token.trim()).sort().join(',');
    ok(topTen === [...SURFACES].sort().join(','), `the ten most likely tokens are ${topTen}, not the ten surfaces`);
    const column = unembeddingColumn(ctx.model, run.top[0].id);
    ok(Math.abs(dot(run.hidden, column) - run.top[0].logit) < 1e-3, 'the dot product of the final vector with the token column is not its logit');
    const ow = handles.output;
    const shownSum = Array.from(hosts.output.querySelectorAll('.ch08-out-num')).length;
    ok(shownSum >= 2 * ow.rows().length, 'the output bars are missing numbers');
    ok(Math.abs(Number(hosts.output.querySelector('.ch08-out-sum')?.dataset.sum) - 1) < 1e-4, 'the bars do not add up to 1');
    ow.select(1);
    ok(/chair|sofa|wall|roof|rug|box|floor|bed|table/.test(hosts.output.querySelector('.ch08-out-dot')?.textContent || ''), 'choosing a row does not show its multiplication');
    const d1 = ow.detailOf(1);
    ok(Math.abs(d1.score - ow.rows()[1].logit) < 1e-3, 'the multiplication of the chosen row does not give its logit');
    for (const p of PROMPTS) {
      ow.setPrompt(p.id);
      const s = ow.data.probs.reduce((a, b) => a + b, 0);
      ok(Math.abs(s - 1) < 1e-5, `the probabilities for "${p.text}" add up to ${s}`);
      ok(hosts.output.querySelectorAll('.ch08-out-row[data-i]').length === 8, `the bars for "${p.text}" are missing`);
    }
    ow.setPrompt('running');

    // 3. the architecture: following one token activates a block at every step
    const aw = handles.arch;
    aw.goto(0);
    ok(aw.activeBlock() === null, 'a block is active at the start of the walk');
    let count = 0;
    for (let i = 1; i < aw.steps.length; i++) {
      aw.step(1);
      const active = aw.activeBlock();
      if (active !== aw.steps[i].blockId) { ok(false, `step ${i}: the active block is ${active}, expected ${aw.steps[i].blockId}`); break; }
      count++;
    }
    ok(count === aw.steps.length - 1 && count > 10, `the walk has ${count} active steps`);
    ok(aw.steps.at(-1).kind === 'softmax' && aw.steps.at(-1).blockId === 'softmax', 'the last step should be the softmax');
    ok(/Softmax/.test(hosts.arch.querySelector('.gv-block[data-block="softmax"]')?.textContent || ''), 'the softmax box is not named Softmax');
    aw.goto(3);
    aw.gv.select(aw.steps[3].blockId); // a reader's choice of a block: the computation graph is cut down to it
    await raf2();
    ok(aw.gv.filter === aw.steps[3].blockId, 'choosing a block does not cut the computation graph down to it');
    const shown = aw.gv.panes.comp.items.length, all = run.tape.nodes.length;
    ok(shown > 0 && shown < all, `the cut-down graph shows ${shown} of ${all} nodes`);
    aw.step(1);
    ok(aw.gv.filter === null, 'following the token should show the whole graph again');
    ok([...hosts.arch.querySelectorAll('.ch08-ar-steps .ch08-ar-body a[href]')].some((a) => /\.html$/.test(new URL(a.href).pathname)), 'a step caption has no link to a chapter');
    aw.goto(0);

    // 4. the comparison table is read from the three presets
    const cw = handles.compare;
    ok(cw.columns().length === COLUMNS.length && hosts.compare.querySelectorAll('tbody tr').length === ROWS.length, 'the comparison table has the wrong shape');
    const cell = (row, col) => hosts.compare.querySelector(`tr[data-row="${row}"]`).children[col + 1];
    ok(cell('norm', 0).dataset.key === ARCH.original2017.norm && cell('norm', 2).dataset.key === ARCH.modern.norm, 'the norm row does not follow the presets');
    ok(cell('place', 0).dataset.key === 'post' && cell('place', 1).dataset.key === 'pre', 'the placement row does not follow the presets');
    ok(cell('count', 0).textContent === int(new GPT({ ...ARCH.original2017, ...demoSizes() }).paramCount()), 'the count row does not match the engine');
    const hrefs = Array.from(hosts.compare.querySelectorAll('tbody th a')).map((a) => a.dataset.chapter || a.getAttribute('href'));
    ok(hrefs.length === ROWS.length && hrefs.every((u) => /^(ch0[1-7]|#counting)$/.test(u)), `the row links are wrong: ${hrefs.join(' ')}`);
    ok(Array.from(hosts.compare.querySelectorAll('tbody th a[data-chapter]')).every((a) => a.hasAttribute('href') && /chapters\/\d\d-[a-z-]+\.html$/.test(new URL(a.href).pathname)), 'a ready chapter link has no href');
    ok([...document.querySelectorAll('article :is([data-i18n], .widget) a[href]:not([data-chapter])')].filter((a) => { const u = new URL(a.href); return u.origin === location.origin && u.pathname !== location.pathname && /\.html$/.test(u.pathname); }).length === 0, 'a hard-coded link to another page is left in the chapter');

    // 5. the prose has all its numbers
    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    return { ok: problems.length === 0, details: problems.length ? problems.join('; ') : `${tested} settings: formulas equal the engine; probabilities add up to 1; the walk activates a block at each of ${aw.steps.length - 1} steps` };
  },
};
