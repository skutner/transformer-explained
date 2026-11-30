// The "Numbers" panel of the toy page: for the step being shown, the numbers that go in and come out, every one visible.

import { h } from '../../ui/util.js';
import { t } from '../../ui/i18n.js';
import { tensorBlock } from '../../ui/graph/tensor-view.js';
import { leafName, isLeaf, moduleTail, shapeText } from '../../ui/graph/tape.js';
import { tableLabels, VOCAB, words } from '../../model/toy-model.js';
import strings from '../../i18n/toy.js';

const nameOf = (node) => (isLeaf(node) ? leafName(node) : `${node.op}${moduleTail(node) ? ` · ${moduleTail(node)}` : ''}`);

/** Plain table with a header row and rows of strings. */
function simpleTable(head, rows) {
  return h('div', { class: 'scroll-x' }, h('table', { class: 'data-table toy-table' },
    h('thead', {}, h('tr', {}, head.map((c) => h('th', { scope: 'col', text: c })))),
    h('tbody', {}, rows.map((r) => h('tr', {}, r.map((c, i) => (i === 0 ? h('th', { scope: 'row', text: c }) : h('td', { text: c }))))))));
}

/**
 * Fills `host` for one step and returns the Heatmaps it made (the caller destroys them before the next step).
 * @param {HTMLElement} host
 * @param {{ trace: object, step: object | null }} ctx
 */
export function renderNumbers(host, { trace, step }) {
  const maps = [];
  host.replaceChildren();
  if (!step) {
    host.append(h('p', { class: 'toy-empty', text: t(strings, 'toy-ready-numbers') }));
    return maps;
  }
  const byId = new Map(trace.tape.nodes.map((n) => [n.id, n]));
  const ex = trace.example;
  const labelsOf = (node) => tableLabels(node, ex);
  const block = (node, title, { grad = false, note } = {}) => {
    const data = grad ? node.tensor.grad : node.tensor.data;
    const { rowLabels, colLabels } = labelsOf(node);
    const b = tensorBlock({ title, note, data, shape: node.shape, rowLabels, colLabels, diverging: true, ariaLabel: title, tools: false });
    maps.push(b.heatmap);
    return b.el;
  };
  const group = (title, children) => h('section', { class: 'toy-group' }, h('h4', { class: 'toy-group-title', text: title }), h('div', { class: 'toy-tensors' }, children));
  const explain = (text) => h('p', { class: 'toy-explain', text });

  if (step.phase === 'forward') {
    const node = byId.get(step.nodeId);
    host.append(h('h3', { class: 'toy-head', text: t(strings, 'toy-head-forward', { name: `${nameOf(node)}  ${shapeText(node.shape)}` }) }));
    host.append(explain(explainText(node)));
    host.append(group(t(strings, 'toy-in'), node.inputs.map((id) => inputBlock(byId.get(id), block, ex))));
    host.append(group(t(strings, 'toy-out'), [block(node, `${nameOf(node)}  ${shapeText(node.shape)}`)]));
  } else if (step.phase === 'loss') {
    renderLoss(host, trace, byId, block, maps);
  } else if (step.phase === 'backward') {
    const node = byId.get(step.nodeId);
    host.append(h('h3', { class: 'toy-head', text: t(strings, 'toy-head-backward', { name: `${nameOf(node)}  ${shapeText(node.shape)}` }) }));
    host.append(explain(t(strings, 'toy-explain-backward')));
    const special = { matmul: 'toy-back-matmul', add: 'toy-back-add', softmax: 'toy-back-softmax' }[node.op];
    if (special) host.append(explain(t(strings, special)));
    host.append(group(t(strings, 'toy-back-out'), node.tensor.grad ? [block(node, `${nameOf(node)}  ${shapeText(node.shape)}`, { grad: true })] : []));
    const ins = node.inputs.map((id) => byId.get(id));
    const withGrad = ins.filter((n) => n.tensor.grad);
    host.append(group(t(strings, 'toy-in'), [
      ...withGrad.map((n) => block(n, t(strings, 'toy-back-in', { name: nameOf(n) }), { grad: true })),
      ...ins.filter((n) => !n.tensor.grad).map((n) => h('p', { class: 'toy-tensor-note', text: `${nameOf(n)}: ${t(strings, 'toy-back-none')}` })),
    ]));
    if (withGrad.length) host.append(explain(t(strings, 'toy-back-total')));
  } else if (step.phase === 'update') {
    const u = trace.updates[step.update];
    const node = byId.get(step.nodeId);
    const labels = node ? labelsOf(node) : {};
    host.append(h('h3', { class: 'toy-head', text: t(strings, 'toy-head-update', { name: `${u.name}  ${shapeText(u.shape)}` }) }));
    host.append(explain(t(strings, 'toy-update-note', { lr: u.lr })));
    if (u.shape.length < 2) host.append(explain(t(strings, 'toy-update-norm')));
    const mk = (title, data) => {
      const b = tensorBlock({ title, data, shape: u.shape, rowLabels: labels.rowLabels, colLabels: labels.colLabels, diverging: true, ariaLabel: title, tools: false });
      maps.push(b.heatmap);
      return b.el;
    };
    const change = Float64Array.from(u.after, (v, i) => v - u.before[i]);
    host.append(h('div', { class: 'toy-tensors' }, mk(t(strings, 'toy-update-before'), u.before), mk(t(strings, 'toy-update-grad'), u.grad),
      mk(t(strings, 'toy-update-after'), u.after), mk(t(strings, 'toy-update-change'), change)));
    if (step.update === trace.updates.length - 1) host.append(explain(t(strings, 'toy-update-done', { n: trace.updates.length })));
  }
  return maps;
}

function explainText(node) {
  const key = `toy-explain-${node.op}`;
  const text = t(strings, strings[key] ? key : 'toy-explain-default');
  return text;
}

// The token ids as words, because "0 1 2 3" says little.
function inputBlock(node, block, ex) {
  if (node.op === 'input' && node.path === 'wte') {
    const ids = Array.from(node.tensor.data);
    return h('section', { class: 'gv-tensor' },
      h('h3', { class: 'gv-tensor-title', text: t(strings, 'toy-ids') }),
      h('p', { class: 'gv-tensor-note', text: t(strings, 'toy-ids-note') }),
      simpleTable(['', ...ids.map((_, i) => String(i))], [[t(strings, 'toy-ids-id'), ...ids.map(String)], [t(strings, 'toy-ids-word'), ...ids.map((i) => VOCAB[i])]]));
  }
  return block(node, isLeaf(node) && node.op === 'param' ? t(strings, 'toy-weights', { name: leafName(node) }) : `${nameOf(node)}  ${shapeText(node.shape)}`);
}

function renderLoss(host, trace, byId, block, maps) {
  const lossNode = byId.get(trace.lossNodeId);
  const logits = byId.get(trace.logitsNodeId);
  const ex = trace.example;
  host.append(h('h3', { class: 'toy-head', text: t(strings, 'toy-head-loss') }));
  host.append(h('p', { class: 'toy-explain', text: t(strings, 'toy-explain-crossEntropy') }));
  const lab = tableLabels(logits, ex);
  const pb = tensorBlock({ title: t(strings, 'toy-loss-probs'), data: trace.probs, shape: logits.shape, rowLabels: lab.rowLabels, colLabels: lab.colLabels, diverging: false, ariaLabel: t(strings, 'toy-loss-probs'), tools: false });
  maps.push(pb.heatmap);
  host.append(h('div', { class: 'toy-tensors' }, block(logits, t(strings, 'toy-loss-logits')), pb.el));
  const tw = words(ex.target);
  const f4 = (v) => v.toFixed(4);
  host.append(h('section', { class: 'toy-group' }, h('h4', { class: 'toy-group-title', text: t(strings, 'toy-loss-table') }),
    simpleTable([t(strings, 'toy-loss-col-pos'), t(strings, 'toy-loss-col-target'), t(strings, 'toy-loss-col-prob'), t(strings, 'toy-loss-col-nll')],
      trace.targetProb.map((p, i) => [`${i}: ${words(ex.input)[i]}`, tw[i], f4(p), f4(-Math.log(p))])),
    h('p', { class: 'toy-loss-mean', text: t(strings, 'toy-loss-mean', { loss: lossNode.tensor.data[0].toFixed(4) }) }),
    h('p', { class: 'toy-tensor-note', text: t(strings, 'toy-loss-note') })));
}
