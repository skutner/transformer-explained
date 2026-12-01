// Chapter 10 (The backward pass): the chain rule on three numbers, the graph view on the toy model's tape, the local
// rules of the building blocks, the finite-difference checker and the depth experiment. window.__check is defined at
// once; its run() waits for the widgets and then checks the chapter's claims with the engine.

import { h } from '../ui/util.js';
import { t, getLang, onLangChange } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import S from '../i18n/ch10.js';
import { toyRun, engineBackwardOrder, isValidBackwardOrder, sameContributionOrder, contributionOrders, gradsInReverseTapeOrder, engineGrads, matmulCounts } from './ch10/core-toy.js';
import { chainSelfCheck, chainRun, chainLoss, CHAIN } from './ch10/core-chain.js';
import { BLOCKS, blockExample } from './ch10/core-blocks.js';
import { FdBench, FD_WEIGHTS, FD_EXPONENT, FD_PRECISIONS, agrees, bottomOf, rangeOf } from './ch10/core-fd.js';
import { deepCurves } from './ch10/core-deep.js';
import { mountChain } from './ch10/chain.js';
import { mountBlocks } from './ch10/blocks.js';
import { mountGraph } from './ch10/graph.js';
import { mountFd } from './ch10/fd.js';
import { mountDeep } from './ch10/deep.js';
import { proseValues, wordValues } from './ch10/values.js';

const tr = (k, v) => t(S, k, v);
/** Does `text` show the table string `key` in the current language? Every fixed part of the template must appear in it. */
const shows = (text, key, vars) => tr(key, vars).split(/\{\w+\}/).every((part) => text.includes(part));
const q = (name) => document.querySelector(`[data-widget="${name}"]`);
const hosts = { chain: q('ch10-chain'), graph: q('ch10-graph'), blocks: q('ch10-blocks'), fd: q('ch10-fd'), deep: q('ch10-deep') };
for (const host of Object.values(hosts)) host?.classList.add('ch10-widget');

const handles = {};
const idle = () => new Promise((r) => (window.requestIdleCallback ? window.requestIdleCallback(() => r(), { timeout: 300 }) : setTimeout(r, 30)));

const errorLines = []; // the error messages on screen: written again when the language changes
function failed(host, err) {
  console.error('ch10: could not start a widget', err);
  const line = h('p', { class: ['widget-caption', 'ch10-error'], role: 'alert', text: tr('ch10-error') });
  errorLines.push(line);
  host?.replaceChildren(line);
}
onLangChange(() => { for (const line of errorLines) line.textContent = tr('ch10-error'); });
const guard = (name, fn) => { try { handles[name] = hosts[name] ? fn(hosts[name]) : null; } catch (err) { failed(hosts[name], err); throw err; } };

// The cheap widgets are drawn at once; the toy model's graph and the experiments follow once the browser is idle.
const ready = (async () => {
  guard('chain', mountChain);
  guard('blocks', mountBlocks);
  await idle();
  const run = toyRun();
  const bench = new FdBench();
  guard('graph', (host) => mountGraph(host, run));
  guard('fd', (host) => mountFd(host, bench));
  guard('deep', mountDeep);
  const { values, facts } = proseValues({ run, bench });
  Object.assign(values, wordValues(bench, getLang())); // proseValues builds them in English: the page may open in Romanian
  const fill = () => fillValues(document.querySelector('article'), values, { digits: 3 });
  fill();
  onLangChange((lang) => { Object.assign(values, wordValues(bench, lang)); fill(); });
  for (const host of Object.values(hosts)) if (host) host.dataset.ready = 'true';
  document.documentElement.dataset.ch10Ready = 'true';
  return { run, bench, values, facts };
})().catch((err) => { console.error('ch10: start failed', err); throw err; });

window.__ch10 = { ready, handles };

window.__check = {
  async run() {
    const { run, bench, values, facts } = await ready;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    const notes = {};

    // 1. The chain rule: the engine's gradients equal finite differences and the product of the local derivatives
    const chain = chainSelfCheck();
    ok(chain.fdWorst < 1e-5, `chain rule: engine gradients differ from finite differences by ${chain.fdWorst}`);
    ok(chain.pathWorst < 1e-6, `chain rule: gradient differs from the product of local derivatives by ${chain.pathWorst}`);
    const cw = handles.chain;
    cw.set({ x: -1.5, w: 0.75, b: -0.25 });
    const shown = cw.run();
    const h0 = 1e-4;
    const fd = (leaf) => (chainLoss({ ...cw.current(), [leaf]: cw.current()[leaf] + h0 }) - chainLoss({ ...cw.current(), [leaf]: cw.current()[leaf] - h0 })) / (2 * h0);
    for (const leaf of ['w', 'b', 'x']) ok(Math.abs(shown.grad[leaf] - fd(leaf)) < 1e-4, `chain widget: gradient of ${leaf} (${shown.grad[leaf]}) is not the finite difference ${fd(leaf)}`);
    ok(hosts.chain.querySelectorAll('.ch10-node').length === 8, 'the chain diagram should draw eight boxes');
    ok(hosts.chain.querySelectorAll('.darrow.k-backward').length === 6, 'the chain diagram should draw six backward arrows');
    cw.follow('b');
    ok(hosts.chain.querySelectorAll('.ch10-table tbody tr').length === 4, 'the table for b should have a start row and three steps');
    cw.follow('w');
    cw.set(CHAIN.start);
    ok(chainRun(CHAIN.start).grad.w === -6, 'the starting example should have gradient −6 on w');
    notes.chain = `${chain.checked} checks, worst vs finite differences ${chain.fdWorst.toExponential(1)}`;

    // 2. The building blocks: rule written out with plain loops, and finite differences, for six examples of each
    let worstRule = 0, worstFd = 0;
    for (const kind of BLOCKS) for (let v = 0; v < 6; v++) {
      const ex = blockExample(kind, v);
      worstRule = Math.max(worstRule, ex.ruleDiff); worstFd = Math.max(worstFd, ex.fdDiff);
    }
    ok(worstRule < 1e-5, `a block rule differs from the engine by ${worstRule}`);
    ok(worstFd < 1e-5, `a block differs from finite differences by ${worstFd}`);
    const mmx = handles.blocks.select('matmul', 0);
    // matmul against naive loops written here, independent of core-blocks
    {
      const [A, B] = mmx.inputs.map((i) => i.data), dC = mmx.upstream.data;
      let worst = 0;
      for (let i = 0; i < 2; i++) for (let k = 0; k < 3; k++) {
        let s = 0; for (let j = 0; j < 2; j++) s += dC[i * 2 + j] * B[k * 2 + j];
        worst = Math.max(worst, Math.abs(s - mmx.grads[0].data[i * 3 + k]));
      }
      for (let k = 0; k < 3; k++) for (let j = 0; j < 2; j++) {
        let s = 0; for (let i = 0; i < 2; i++) s += A[i * 3 + k] * dC[i * 2 + j];
        worst = Math.max(worst, Math.abs(s - mmx.grads[1].data[k * 2 + j]));
      }
      ok(worst < 1e-6, `matmul: dA = dC·Bᵀ and dB = Aᵀ·dC differ from the engine by ${worst}`);
      ok(hosts.blocks.querySelectorAll('.ch10-mat').length >= 5, 'the matrix-product example should show its five tables');
    }
    const sm = handles.blocks.select('softmax', 0);
    ok(Math.abs(sm.gradSum) < 1e-6, `softmax gradient should add up to 0, got ${sm.gradSum}`);
    ok(sm.jacDiff < 1e-6, `softmax gradient via the Jacobian differs by ${sm.jacDiff}`);
    handles.blocks.select('add', 0);
    notes.blocks = `rules vs engine ${worstRule.toExponential(1)}, vs finite differences ${worstFd.toExponential(1)}`;

    // 3. The graph view: forward progress, backward progress, an active node, the order, the detail panel
    const gw = handles.graph;
    const gv = gw.gv;
    const n = run.nOps;
    gw.reset();
    ok(gv.progress.phase === 'forward' && gv.progress.index === -1, 'the graph should start before the first operation');
    let forwardOk = true;
    for (let i = 0; i < n; i++) {
      gw.stepForward();
      const active = gv.panes.comp.items.filter((it) => it.g.classList.contains('is-active'));
      if (!(gv.progress.phase === 'forward' && gv.progress.index === i && active.length === 1 && gv.tape.nodes[active[0].i].id === run.ops[i].id)) forwardOk = false;
    }
    ok(forwardOk, 'during the forward animation exactly the current operation should be active');
    ok(gw.stepForward() === false, 'there is nothing after the last forward operation');
    let backwardOk = true, sawBwdClass = false;
    for (let i = n - 1; i >= 0; i--) {
      gw.stepBackward();
      const active = gv.panes.comp.items.filter((it) => it.g.classList.contains('is-active'));
      if (!(gv.progress.phase === 'backward' && gv.progress.index === i && active.length === 1 && gv.tape.nodes[active[0].i].id === run.ops[i].id)) backwardOk = false;
      if (active[0]?.g.classList.contains('is-bwd')) sawBwdClass = true;
    }
    ok(backwardOk, 'during the backward animation exactly the current operation should be active');
    ok(sawBwdClass, 'the active node should be coloured as a gradient during the backward pass');
    ok(gv.root.dataset.phase === 'backward', 'the graph should be in its backward phase');
    const done = gv.panes.comp.items.filter((it) => !it.ghost && it.g.classList.contains('is-bwd')).length;
    ok(done >= n, `at the end of the backward pass every operation should show its gradient (${done} of ${n})`);
    // the order of the picture against the engine's, and the gradients either way
    const order = engineBackwardOrder(run);
    ok(isValidBackwardOrder(run.tape, order), 'the engine’s backward order is not valid');
    ok(isValidBackwardOrder(run.tape, run.ops.map((o) => o.id).reverse()), 'the reverse recording order is not valid');
    ok(!isValidBackwardOrder(run.tape, run.ops.map((o) => o.id)), 'the forward order must not be a valid backward order');
    // the two orders differ, yet every node that collects several contributions gets them in the same relative order
    const revOrder = run.ops.map((o) => o.id).reverse();
    const multi = contributionOrders(run, order);
    ok(multi.length >= 2, `the toy graph should have nodes with several users (found ${multi.length})`);
    ok(sameContributionOrder(run, order, revOrder), 'some node collects its contributions in a different order under the two backward orders');
    ok(order.some((id, i) => id !== revOrder[i]), 'the engine order and the reverse recording order should differ on the toy graph');
    const a = engineGrads(run), b = gradsInReverseTapeOrder(run);
    let orderWorst = 0;
    a.forEach((p, i) => p.grad.forEach((x, j) => { orderWorst = Math.max(orderWorst, Math.abs(x - b[i].grad[j])); }));
    engineGrads(run);
    ok(orderWorst < 1e-9, `two valid orders gave gradients that differ by ${orderWorst}`);
    // softmax + cross-entropy: the toy's gradient on the logits is (p − y) / T
    ok(facts.ceWorst < 1e-6, `the toy's logits gradient is not (p − y)/T (largest difference ${facts.ceWorst})`);
    // cost: the matrix products of the backward pass take twice the multiply-adds of the forward pass
    const mm = matmulCounts(run);
    ok(mm.backward === 2 * mm.forward, `matmul work: backward ${mm.backward} is not twice forward ${mm.forward}`);
    // the detail panel opens for a node and shows value and gradient
    const lossNode = run.frozen.nodes.find((x) => x.op === 'crossEntropy');
    gw.openDetail(lossNode.id);
    const panel = document.querySelector('[data-detail-panel]');
    ok(!!panel && /gradient/i.test(panel.textContent), 'the detail panel should open with the node’s gradient');
    gv._detail?.close();
    gw.reset();
    notes.graph = `${n} operations; forward and backward steps checked; engine order differs from the picture's at ${values['ch10-toy-differ']} places, gradients equal (${orderWorst.toExponential(0)})`;

    // 4. Finite differences, every selectable weight, both precisions
    const exps = rangeOf(FD_EXPONENT);
    for (const prec of FD_PRECISIONS) for (const w of FD_WEIGHTS) {
      const sweep = bench.sweep(prec, w, exps);
      const a0 = sweep[0].analytic;
      if (w.id === 'unused') {
        ok(a0 === 0 && sweep.every((p) => p.errCentral === 0 && p.errForward === 0), `${prec}-bit: the unused weight should have gradient 0 and no change in the loss`);
        continue;
      }
      ok(Number.isFinite(a0) && a0 !== 0, `${prec}-bit ${w.id}: gradient should be non-zero`);
      // the U shape: the best h is inside the range, and both ends are far worse
      const best = bottomOf(sweep);
      const first = sweep[0].errCentral, lastE = sweep[sweep.length - 1].errCentral;
      ok(best.index > 2 && best.index < sweep.length - 3, `${prec}-bit ${w.id}: the best h is at the edge of the range (e = ${best.e})`);
      ok(first > 20 * best.err && lastE > 20 * best.err, `${prec}-bit ${w.id}: the error does not rise at both ends (${first}, ${best.err}, ${lastE})`);
      const bestM = bench.measure(prec, w, 10 ** best.e);
      ok(agrees(bestM.analytic, bestM.central, prec), `${prec}-bit ${w.id}: even the best h does not agree within the tolerance`);
      const lost = sweep.filter((p) => p.e <= -8).every((p) => agrees(a0, 0, prec) || p.errCentral > best.err * 20);
      ok(lost, `${prec}-bit ${w.id}: tiny h should be clearly worse than the best h`);
    }
    // the tests' own setting: 64-bit numbers and h = 1e-5 agree to the tolerance for every weight
    for (const w of FD_WEIGHTS) {
      const m = bench.measure('64', w, 1e-5);
      ok(m.okCentral, `64-bit h = 1e-5, ${w.id}: ${m.analytic} against ${m.central}`);
    }
    // the widget shows the same numbers
    const fw = handles.fd;
    const shownFd = fw.set({ weight: 'head', prec: '64', e: -5 });
    const direct = bench.measure('64', FD_WEIGHTS.find((x) => x.id === 'head'), 1e-5);
    ok(Math.abs(shownFd.central - direct.central) < 1e-15 && hosts.fd.querySelectorAll('.ch10-fd-table tr').length === 10, 'the finite-difference widget does not show the measured numbers');
    ok(hosts.fd.querySelector('svg.ch10-plot') !== null, 'the finite-difference plot should be drawn');
    fw.set({ weight: 'embed', prec: '32', e: FD_EXPONENT.start });
    notes.fd = `U-shape in ${FD_WEIGHTS.length - 1} weights x 2 precisions; 64-bit h=1e-5 agrees for all ${FD_WEIGHTS.length}`;

    // 5. The depth experiment
    const dw = handles.deep;
    const fade = deepCurves({ gain: 0.8, depth: 32, residual: false });
    const grow = deepCurves({ gain: 1.2, depth: 32, residual: false });
    const keep = deepCurves({ gain: 0.4, depth: 32, residual: true });
    ok(fade.ratio < 0.01 && fade.typicalRatio < 0.01, `gain 0.8 over 32 layers should fade (${fade.ratio}, ${fade.typicalRatio})`);
    ok(grow.ratio > 10 && grow.typicalRatio > 10, `gain 1.2 over 32 layers should grow (${grow.ratio}, ${grow.typicalRatio})`);
    ok(keep.ratio > 0.5 && keep.typicalRatio > 0.5, `a shortcut with a small branch should not fade (${keep.ratio}, ${keep.typicalRatio})`);
    ok(fade.mine[0] === 1 && fade.mine.length === 33, 'the curve starts at 1 at the top and has one point per layer');
    const c1 = dw.set({ depth: 32, gain: 0.8, residual: false });
    ok(shows(hosts.deep.querySelector('.ch10-readout').textContent, 'ch10-deep-read-fade'), 'the readout should say the gradient faded');
    dw.set({ depth: 32, gain: 1.2, residual: false });
    ok(shows(hosts.deep.querySelector('.ch10-readout').textContent, 'ch10-deep-read-grow'), 'the readout should say the gradient grew');
    dw.set({ depth: 32, gain: 0.8, residual: false });
    notes.deep = `gain 0.8: ${c1.ratio.toExponential(1)}; gain 1.2: ${grow.ratio.toFixed(0)}x; shortcut, gain 0.4: ${keep.ratio.toFixed(1)}x`;

    // 6. The controls, operated the way a reader does: real events on the real elements
    const fire = (el, type) => el.dispatchEvent(new Event(type, { bubbles: true }));
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const until = async (cond, ms = 25000) => { const t0 = performance.now(); while (!cond()) { if (performance.now() - t0 > ms) return false; await sleep(30); } return true; };
    const byText = (root, text) => Array.from(root.querySelectorAll('button')).find((b) => b.textContent.trim() === text);
    const opt = (root, value) => root.querySelector(`.ctl-seg-btn[data-option="${value}"]`);
    {
      // chain: slider events change the picture; the segmented control changes the path
      const [sx, sw, sb] = hosts.chain.querySelectorAll('input[type="range"]');
      sx.value = '1.5'; fire(sx, 'input'); sw.value = '2'; fire(sw, 'input'); sb.value = '-0.5'; fire(sb, 'input');
      const lossNow = (2 * 1.5 - 0.5 - 3) ** 2;
      ok(cw.current().x === 1.5 && cw.current().w === 2 && cw.current().b === -0.5, 'chain sliders did not change the state');
      const readout = hosts.chain.querySelector('.ch10-readout').textContent.replaceAll('\u00a0', ' ');
      ok(readout.endsWith(`= ${lossNow.toFixed(2)}`), 'chain readout does not show the new loss');
      opt(hosts.chain, 'x').click();
      ok(hosts.chain.querySelectorAll('.ch10-table tbody tr').length === 5 && shows(hosts.chain.querySelector('.ch10-verdict').textContent, 'ch10-chain-verdict', { leaf: 'x' }), 'the segmented control did not switch the path to x');
      opt(hosts.chain, 'w').click(); cw.set(CHAIN.start);
      // blocks: the segmented control and the "Other numbers" button
      opt(hosts.blocks, 'matmul').click();
      ok(handles.blocks.current().kind === 'matmul' && hosts.blocks.querySelectorAll('.ch10-mat').length === 6, 'the block selector did not show the matrix product');
      byText(hosts.blocks, tr('ch10-blocks-another')).click();
      ok(handles.blocks.state.variant === 1 && hosts.blocks.querySelector('.ch10-readout').textContent.includes(tr('ch10-blocks-example-n', { n: 2 })), '"Other numbers" did not draw a new example');
      opt(hosts.blocks, 'add').click();
      // finite differences: select, precision, slider, plot
      const sel = hosts.fd.querySelector('select');
      sel.value = 'q'; fire(sel, 'change');
      ok(fw.state.weight === 'q', 'the weight selector did not change the weight');
      opt(hosts.fd, '64').click();
      ok(fw.state.prec === '64', 'the precision switch did not change the precision');
      const hs = hosts.fd.querySelector('input[type="range"]');
      hs.value = '-5'; fire(hs, 'input');
      ok(fw.state.e === -5 && fw.current().okCentral, 'the h slider did not move h or the 64-bit estimate disagrees');
      const svgEl = hosts.fd.querySelector('svg.ch10-plot');
      const r = svgEl.getBoundingClientRect(), vb = svgEl.viewBox.baseVal;
      svgEl.dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: r.left + (svgEl.__geom.sx(-3) / vb.width) * r.width, clientY: r.top + r.height / 2 }));
      ok(fw.state.e === -3, `a click on the plot did not set h (e = ${fw.state.e})`);
      sel.value = 'embed'; fire(sel, 'change'); opt(hosts.fd, '32').click(); hs.value = String(FD_EXPONENT.start); fire(hs, 'input');
      // deep: toggle and sliders
      const [dDepth, dGain] = hosts.deep.querySelectorAll('input[type="range"]');
      dDepth.value = '16'; fire(dDepth, 'input'); dGain.value = '1.2'; fire(dGain, 'input');
      ok(dw.state.depth === 16 && Math.abs(dw.state.gain - 1.2) < 1e-9, 'the deep sliders did not change the state');
      hosts.deep.querySelector('[role="switch"]').click();
      ok(dw.state.residual === true && dw.curves().depth === 16, 'the shortcut switch did not change the experiment');
      hosts.deep.querySelector('[role="switch"]').click();
      dw.set({ depth: 32, gain: 0.8, residual: false });
      // graph: the buttons play the passes, pause keeps the place, and a paused backward pass resumes where it stopped
      opt(hosts.graph, 'fast').click();
      gw.reset();
      byText(hosts.graph, tr('ch10-graph-run-forward')).click();
      ok(gw.state.playing === 'forward', 'Run forward did not start playing');
      ok(await until(() => gw.state.phase === 'forward' && gw.state.index === n - 1 && !gw.state.playing), 'the forward animation did not reach the loss');
      byText(hosts.graph, tr('ch10-graph-run-backward')).click();
      ok(await until(() => gw.state.phase === 'backward' && gw.state.index <= n - 8), 'the backward animation did not start');
      byText(hosts.graph, tr('ch10-graph-pause')).click();
      const stopped = gw.state.index;
      await sleep(500);
      ok(!gw.state.playing && gw.state.index === stopped, 'Pause did not keep the place');
      byText(hosts.graph, tr('ch10-graph-run-backward')).click();
      ok(await until(() => gw.state.index !== stopped), 'the paused backward pass did not continue');
      ok(gw.state.phase === 'backward' && gw.state.index < stopped, `a paused backward pass should resume where it stopped (${stopped} -> ${gw.state.index})`);
      ok(await until(() => gw.state.index === 0 && !gw.state.playing), 'the backward animation did not reach the first operation');
      ok(gv.progress.phase === 'backward' && gv.progress.index === 0, 'the graph does not show the end of the backward pass');
      byText(hosts.graph, tr('ch10-graph-reset')).click();
      ok(gw.state.phase === 'none' && gv.progress.index === -1, 'Reset did not go back to the start');
      opt(hosts.graph, 'normal').click();
    }
    notes.controls = 'sliders, selects, switches, segmented controls, the plot click and the play, pause, resume and reset buttons were operated with real events';

    // 7. The prose
    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((x) => x.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    const unused = Object.keys(values).filter((k) => !document.querySelector(`span[data-value="${k}"]`));
    notes.unusedValues = unused.length;
    return { ok: problems.length === 0, details: problems.length ? { problems, ...notes } : notes };
  },
};
