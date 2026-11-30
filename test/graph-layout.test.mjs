// The graph view's DOM-free parts: layered layout, block grouping, the tape helpers and the pan/zoom arithmetic.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ToyTrainer } from '../docs/assets/js/model/toy-model.js';
import { GPT, ARCH, record } from '../docs/assets/js/engine/index.js';
import { layoutGraph, isotonic, boxSize } from '../docs/assets/js/ui/graph/layout.js';
import { groupBlocks, subgraph, wholeGraph } from '../docs/assets/js/ui/graph/blocks.js';
import { nodeLines, nodeRoles, tapeOps, matrixDims, rowIndex, tensorStats, shapeText } from '../docs/assets/js/ui/graph/tape.js';
import {
  fitTransform, zoomAt, centerOn, reveal, clampPan, pinch, applyPinch, neighborInDirection,
} from '../docs/assets/js/ui/graph/viewport.js';

const sampleTape = (positions = 'rope') => new ToyTrainer({ positions }).runCycle().tape;
const specOf = (tape) => tape.nodes.map((n) => ({ id: n.id, inputs: n.inputs, ...boxSize(nodeLines(n)) }));

const overlap = (a, b, gap = 0) => a.x < b.x + b.w + gap && b.x < a.x + a.w + gap && a.y < b.y + b.h + gap && b.y < a.y + a.h + gap;

for (const direction of ['lr', 'tb']) {
  test(`layout (${direction}): no two nodes overlap, and nothing is placed outside the reported size`, () => {
    for (const positions of ['rope', 'learned']) {
      const spec = specOf(sampleTape(positions));
      const L = layoutGraph(spec, { direction });
      assert.equal(L.nodes.length, spec.length);
      for (let i = 0; i < L.nodes.length; i++) {
        const a = L.nodes[i];
        assert.ok(a.x >= 0 && a.y >= 0 && a.x + a.w <= L.width + 1e-6 && a.y + a.h <= L.height + 1e-6, `node ${i} inside the canvas`);
        for (let j = i + 1; j < L.nodes.length; j++) {
          assert.ok(!overlap(a, L.nodes[j]), `${positions}: nodes ${i} and ${j} overlap`);
        }
      }
    }
  });

  test(`layout (${direction}): every edge goes from a lower layer to a higher one, and its line moves forward`, () => {
    const tape = sampleTape();
    const L = layoutGraph(specOf(tape), { direction });
    const byId = new Map(L.nodes.map((n) => [n.id, n]));
    let edges = 0;
    for (const e of L.edges) {
      edges++;
      assert.ok(byId.get(e.from).layer < byId.get(e.to).layer, `edge ${e.from}->${e.to}`);
      const axis = direction === 'lr' ? 'x' : 'y';
      for (let i = 1; i < e.points.length; i++) assert.ok(e.points[i][axis] > e.points[i - 1][axis] - 1e-9, `edge ${e.from}->${e.to} point ${i} runs forward`);
    }
    assert.equal(edges, tape.nodes.reduce((s, n) => s + new Set(n.inputs).size, 0), 'one edge per input');
    // an edge that skips layers carries one point per layer it crosses (the residual stream does)
    assert.ok(L.edges.some((e) => e.points.length > 2));
  });
}

test('layout is deterministic: the same graph gives the same numbers, and tb and lr agree on layers and order', () => {
  const spec = specOf(sampleTape());
  const a = layoutGraph(spec, { direction: 'lr' });
  const b = layoutGraph(spec, { direction: 'lr' });
  assert.deepEqual(a, b);
  const c = layoutGraph(spec, { direction: 'tb' });
  assert.deepEqual(a.nodes.map((n) => [n.layer, n.order]), c.nodes.map((n) => [n.layer, n.order]));
  // two separate runs of the model (new ids on the tape) draw the same picture
  const other = layoutGraph(specOf(sampleTape()), { direction: 'lr' });
  assert.deepEqual(a.nodes.map((n) => [n.x, n.y]), other.nodes.map((n) => [n.x, n.y]));
});

test('layers follow the longest path, and weights sit right before the operation that uses them', () => {
  const tape = sampleTape();
  const L = layoutGraph(specOf(tape));
  const layerOf = new Map(L.nodes.map((n) => [n.id, n.layer]));
  for (const n of tape.nodes) {
    if (n.op === 'param') {
      const users = tape.nodes.filter((u) => u.inputs.includes(n.id));
      assert.equal(layerOf.get(n.id), Math.min(...users.map((u) => layerOf.get(u.id))) - 1, `${n.path} is pulled next to its first user`);
    }
  }
  // longest path: a node is exactly one layer after its latest input (leaves excepted)
  for (const n of tape.nodes) {
    if (n.op === 'param' || n.op === 'input') continue;
    assert.equal(layerOf.get(n.id), Math.max(...n.inputs.map((i) => layerOf.get(i))) + 1, `${n.op} ${n.path}`);
  }
});

test('ordering: fewer crossings than the tape order on the real tape', () => {
  for (const positions of ['rope', 'learned']) {
    const L = layoutGraph(specOf(sampleTape(positions)));
    assert.ok(L.crossings < L.naiveCrossings, `${positions}: ${L.crossings} vs naive ${L.naiveCrossings}`);
  }
});

test('ordering: fewer crossings than the naive order on a graph built to cross (6 pairs, fully reversed)', () => {
  const spec = [];
  for (let i = 0; i < 6; i++) spec.push({ id: `s${i}`, inputs: [], w: 60, h: 30 });
  for (let i = 0; i < 6; i++) spec.push({ id: `t${i}`, inputs: [`s${5 - i}`], w: 60, h: 30 });
  const L = layoutGraph(spec);
  assert.equal(L.naiveCrossings, 15);
  assert.equal(L.crossings, 0);
  // a diamond with a long edge: the layout stays valid and acyclic
  const diamond = [
    { id: 'a', inputs: [], w: 50, h: 30 }, { id: 'b', inputs: ['a'], w: 50, h: 30 }, { id: 'c', inputs: ['b'], w: 50, h: 30 },
    { id: 'd', inputs: ['c', 'a'], w: 50, h: 30 },
  ];
  const D = layoutGraph(diamond);
  assert.deepEqual(D.nodes.map((n) => n.layer), [0, 1, 2, 3]);
  assert.equal(D.edges.find((e) => e.from === 'a' && e.to === 'd').points.length, 4);
});

test('layout rejects a cycle and duplicate ids, and ignores inputs that are not in the list', () => {
  assert.throws(() => layoutGraph([{ id: 1, inputs: [2], w: 10, h: 10 }, { id: 2, inputs: [1], w: 10, h: 10 }]), /cycle/);
  assert.throws(() => layoutGraph([{ id: 1, inputs: [], w: 10, h: 10 }, { id: 1, inputs: [], w: 10, h: 10 }]), /unique/);
  const L = layoutGraph([{ id: 1, inputs: [99], w: 10, h: 10 }]);
  assert.equal(L.nodes.length, 1);
  assert.equal(L.edges.length, 0);
  assert.equal(layoutGraph([]).nodes.length, 0);
});

test('isotonic: keeps order and the minimum gap, and stays at the wish when there is room', () => {
  assert.deepEqual(isotonic([0, 100], [10, 10], 5), [0, 100]);
  const tight = isotonic([50, 50, 50], [10, 10, 10], 6);
  assert.ok(tight[1] - tight[0] >= 16 - 1e-9 && tight[2] - tight[1] >= 16 - 1e-9);
  assert.ok(Math.abs((tight[0] + tight[1] + tight[2]) / 3 - 50) < 1e-9, 'the group stays centered on the wish');
  const crossed = isotonic([80, 20], [10, 10], 0);
  assert.ok(crossed[0] <= crossed[1] - 10 + 1e-9);
});

test('block grouping: embedding, norm, attention, residual add, MLP, residual add, final norm, unembedding, loss', () => {
  for (const positions of ['rope', 'learned']) {
    const tape = sampleTape(positions);
    const g = groupBlocks(tape);
    assert.equal(g.blocks.length, 11);
    const ids = new Set(g.blocks.map((b) => b.id));
    for (const id of ['tokens', 'embedding', 'block0.norm1', 'block0.attn', 'block0.res1', 'block0.norm2', 'block0.mlp', 'block0.res2', 'norm_f', 'unembedding', 'loss']) assert.ok(ids.has(id), id);
    // every node belongs to exactly one block
    const all = g.blocks.flatMap((b) => b.nodeIds).sort((a, b) => a - b);
    assert.deepEqual(all, tape.nodes.map((n) => n.id).sort((a, b) => a - b));
    // the learned-position add (path "") is part of the embedding, not the loss
    assert.deepEqual(g.blocks.find((b) => b.id === 'loss').nodeIds, [tape.nodes.at(-1).id]);
    if (positions === 'learned') assert.ok(g.blocks.find((b) => b.id === 'embedding').nodeIds.length === 6);
    // the residual stream skips the norm and the attention: embedding feeds both block0.norm1 and block0.res1
    const has = (from, to) => g.edges.some((e) => e.from === from && e.to === to);
    assert.ok(has('tokens', 'embedding') && has('embedding', 'block0.norm1') && has('embedding', 'block0.res1'));
    assert.ok(has('block0.attn', 'block0.res1') && has('block0.res1', 'block0.res2') && has('block0.mlp', 'block0.res2'));
    assert.ok(has('norm_f', 'unembedding') && has('unembedding', 'loss'));
    assert.equal(g.frames.length, 1);
    assert.equal(g.frames[0].blockIds.length, 6);
    assert.ok(!g.edges.some((e) => e.from === e.to));
  }
});

test('block grouping: attention parts are told apart by ancestry although every inner node shares one path', () => {
  const tape = sampleTape();
  const parts = groupBlocks(tape, { attention: 'parts' });
  const node = (b) => parts.blocks.find((x) => x.id === b);
  const ops = (b) => node(b).opIds.map((id) => tape.nodes.find((n) => n.id === id).op);
  assert.deepEqual(ops('block0.attn.q'), ['matmul', 'reshape', 'permute', 'rope']);
  assert.deepEqual(ops('block0.attn.k'), ['matmul', 'reshape', 'permute', 'rope', 'permute']); // K is transposed on its branch
  assert.deepEqual(ops('block0.attn.v'), ['matmul', 'reshape', 'permute']);
  assert.deepEqual(ops('block0.attn.scores'), ['matmul', 'mulScalar', 'causalMask']);
  assert.deepEqual(ops('block0.attn.softmax'), ['softmax']);
  assert.deepEqual(ops('block0.attn.mix'), ['matmul', 'permute', 'reshape']);
  assert.deepEqual(ops('block0.attn.out'), ['matmul']);
  assert.equal(node('block0.attn.q').role, 'query');
  assert.equal(node('block0.attn.k').role, 'key');
  assert.equal(node('block0.attn.v').role, 'value');
  // merged and parts hold the same attention nodes
  const merged = groupBlocks(tape).blocks.find((b) => b.id === 'block0.attn').nodeIds.sort((a, b) => a - b);
  const union = parts.blocks.filter((b) => b.id.startsWith('block0.attn.')).flatMap((b) => b.nodeIds).sort((a, b) => a - b);
  assert.deepEqual(union, merged);
});

test('block grouping copes with several layers and with paths it has never seen', () => {
  const mk = (id, op, path, inputs = [], shape = [1, 4]) => ({ id, op, path, inputs, shape, meta: {}, tensor: { data: new Float32Array(4), grad: null } });
  const tape = { nodes: [
    mk(1, 'input', 'wte'), mk(2, 'param', 'wte.weight'), mk(3, 'embedding', 'wte', [2, 1]),
    mk(4, 'rmsnorm', 'block0.norm1', [3]), mk(5, 'add', 'block0', [3, 4]), mk(6, 'rmsnorm', 'block1.norm1', [5]),
    mk(7, 'add', 'block1', [5, 6]), mk(8, 'weirdop', 'mystery.thing', [7]), mk(9, 'matmul', 'lm_head', [8]),
  ] };
  const g = groupBlocks(tape);
  assert.deepEqual(g.frames.map((f) => f.layer), [0, 1]);
  assert.ok(g.blocks.some((b) => b.id === 'other.mystery'));
  assert.ok(g.blocks.some((b) => b.id === 'block1.res1'));
  assert.equal(g.blockOf.get(8), 'other.mystery');
});

test('subgraph keeps a block and the nodes that feed it, as ghosts', () => {
  const tape = sampleTape();
  const g = groupBlocks(tape);
  const mlp = g.blocks.find((b) => b.id === 'block0.mlp');
  const sub = subgraph(tape, mlp.nodeIds);
  const real = sub.nodes.filter((n) => !n.ghost).map((n) => n.node.id).sort((a, b) => a - b);
  assert.deepEqual(real, mlp.nodeIds.slice().sort((a, b) => a - b));
  const ghosts = sub.nodes.filter((n) => n.ghost);
  assert.equal(ghosts.length, 1, 'only the output of block0.norm2 comes from outside');
  assert.equal(ghosts[0].node.path, 'block0.norm2');
  assert.deepEqual(ghosts[0].inputs, []);
  const ids = new Set(sub.nodes.map((n) => n.node.id));
  for (const n of sub.nodes) for (const i of n.inputs) assert.ok(ids.has(i));
  assert.equal(wholeGraph(tape).nodes.length, tape.nodes.length);
  // the filtered graph lays out like any other
  const L = layoutGraph(sub.nodes.map((n) => ({ id: n.node.id, inputs: n.inputs, ...boxSize(nodeLines(n.node)) })));
  assert.equal(L.nodes.length, sub.nodes.length);
});

test('roles: parameters, tokens, and the q, k, v branches of attention', () => {
  const tape = sampleTape();
  const roles = nodeRoles(tape);
  const role = (op, path, nth = 0) => roles.get(tape.nodes.filter((n) => n.op === op && n.path === path)[nth].id);
  assert.equal(role('param', 'block0.attn.q.weight'), 'param');
  assert.equal(role('input', 'wte'), 'token');
  assert.equal(role('matmul', 'block0.attn.q'), 'query');
  assert.equal(role('matmul', 'block0.attn.k'), 'key');
  assert.equal(role('matmul', 'block0.attn.v'), 'value');
  assert.equal(role('rope', 'block0.attn', 0), 'query');
  assert.equal(role('rope', 'block0.attn', 1), 'key');
  assert.equal(role('softmax', 'block0.attn'), 'attn');
  assert.equal(role('add', 'block0', 0), 'residual');
  assert.equal(role('rmsnorm', 'block0.norm1'), 'norm');
  assert.equal(role('silu', 'block0.mlp'), 'mlp');
  assert.equal(role('crossEntropy', ''), 'forward');
  for (const r of roles.values()) assert.ok(['token', 'embed', 'query', 'key', 'value', 'attn', 'mlp', 'norm', 'residual', 'forward', 'backward', 'param'].includes(r));
});

test('tape helpers: ops list, shapes as tables, row indexes, statistics, labels', () => {
  const tape = sampleTape();
  assert.equal(tapeOps(tape).length, tape.nodes.filter((n) => n.op !== 'param' && n.op !== 'input').length);
  assert.deepEqual(matrixDims([]), { rows: 1, cols: 1 });
  assert.deepEqual(matrixDims([6]), { rows: 1, cols: 6 });
  assert.deepEqual(matrixDims([1, 2, 4, 4]), { rows: 8, cols: 4 });
  assert.deepEqual(rowIndex([1, 2, 4, 4], 5), [0, 1, 1]);
  assert.deepEqual(rowIndex([4, 4], 3), [3]);
  assert.equal(shapeText([1, 4, 4]), '1×4×4');
  assert.equal(shapeText([]), 'scalar');
  const s = tensorStats([1, -3, 2, NaN, -Infinity]);
  assert.deepEqual([s.min, s.max, s.count, s.absMax], [-3, 2, 3, 3]);
  const q = tape.nodes.find((n) => n.op === 'matmul' && n.path === 'block0.attn.q');
  assert.deepEqual(nodeLines(q), ['matmul · q', '1×4×4']);
  assert.deepEqual(nodeLines(tape.nodes.find((n) => n.op === 'param' && n.path === 'block0.attn.q.weight')), ['q.weight', '4×4']);
  assert.deepEqual(nodeLines(tape.nodes.find((n) => n.op === 'softmax')), ['softmax', '1×2×4×4']);
});

test('viewport: fit centers and respects the limits; zoom keeps the point under the finger fixed', () => {
  const t = fitTransform({ w: 1000, h: 200 }, { w: 500, h: 400 }, { pad: 0 });
  assert.equal(t.k, 0.5);
  assert.equal(t.x, 0);
  assert.equal(t.y, 150);
  assert.equal(fitTransform({ w: 10, h: 10 }, { w: 500, h: 400 }, { maxK: 1 }).k, 1);
  assert.equal(fitTransform({ w: 1e6, h: 10 }, { w: 500, h: 400 }, { minK: 0.05 }).k, 0.05);
  const z = zoomAt({ k: 1, x: 10, y: 20 }, 100, 100, 2);
  assert.equal(z.k, 2);
  // the world point under (100,100) before: ((100-10)/1, (100-20)/1) = (90, 80); after: 90*2+x = 100
  assert.equal(90 * z.k + z.x, 100);
  assert.equal(80 * z.k + z.y, 100);
  assert.equal(zoomAt({ k: 3.9, x: 0, y: 0 }, 0, 0, 10).k, 4, 'clamped to the maximum');
  const c = centerOn({ k: 2, x: 0, y: 0 }, 50, 60, { w: 400, h: 300 });
  assert.deepEqual([50 * c.k + c.x, 60 * c.k + c.y], [200, 150]);
});

test('viewport: reveal pans the least that makes a node visible; clampPan never loses the graph; pinch scales about the midpoint', () => {
  const view = { w: 300, h: 200 };
  const same = reveal({ k: 1, x: 0, y: 0 }, { x: 100, y: 80, w: 50, h: 30 }, view, 20);
  assert.deepEqual([same.x, same.y], [0, 0], 'already visible: no move');
  const right = reveal({ k: 1, x: 0, y: 0 }, { x: 400, y: 80, w: 50, h: 30 }, view, 20);
  assert.equal(right.x, 300 - 20 - 450, 'its right edge ends 20 px inside the view');
  const big = reveal({ k: 1, x: 0, y: 0 }, { x: 0, y: 0, w: 900, h: 30 }, view, 20);
  assert.equal(big.x, 150 - 450, 'wider than the view: centered');
  const lost = clampPan({ k: 1, x: -5000, y: 9000 }, { w: 800, h: 600 }, view, 64);
  assert.deepEqual([lost.x, lost.y], [64 - 800, 200 - 64]);
  const g = pinch({ x: 100, y: 100 }, { x: 200, y: 100 }, { x: 80, y: 100 }, { x: 280, y: 100 });
  assert.equal(g.factor, 2);
  const t1 = applyPinch({ k: 1, x: 0, y: 0 }, g);
  assert.equal(t1.k, 2);
  // the world point that was at the first midpoint (150,100) is now at the second one (180,100)
  assert.equal(150 * t1.k + t1.x, 180);
  assert.equal(100 * t1.k + t1.y, 100);
});

test('arrow keys: the nearest node in the direction, none when there is nothing that way', () => {
  const nodes = [
    { id: 'a', x: 0, y: 0, w: 100, h: 40 }, { id: 'b', x: 200, y: 0, w: 100, h: 40 }, { id: 'c', x: 200, y: 100, w: 100, h: 40 },
    { id: 'd', x: 400, y: 10, w: 100, h: 40 },
  ];
  const at = (id) => nodes.find((n) => n.id === id);
  assert.equal(neighborInDirection(nodes, at('a'), 'right').id, 'b');
  assert.equal(neighborInDirection(nodes, at('b'), 'down').id, 'c');
  assert.equal(neighborInDirection(nodes, at('c'), 'up').id, 'b');
  assert.equal(neighborInDirection(nodes, at('b'), 'left').id, 'a');
  assert.equal(neighborInDirection(nodes, at('b'), 'right').id, 'd');
  assert.equal(neighborInDirection(nodes, at('a'), 'left'), null);
  assert.equal(neighborInDirection(nodes, at('d'), 'down'), null);
});

test('a second tape of the same structure gets its own groups: node ids change with every recorded tape', () => {
  const t1 = sampleTape();
  const t2 = sampleTape(); // same structure, new ids
  const ids1 = new Set(t1.nodes.map((n) => n.id));
  assert.ok(t2.nodes.every((n) => !ids1.has(n.id)), 'the second tape has other ids');
  const g1 = groupBlocks(t1), g2 = groupBlocks(t2);
  assert.deepEqual(g2.blocks.map((b) => b.id), g1.blocks.map((b) => b.id));
  const ids2 = new Set(t2.nodes.map((n) => n.id));
  for (const b of g2.blocks) for (const id of [...b.nodeIds, ...b.opIds]) assert.ok(ids2.has(id), `${b.id} holds a node of the second tape`);
  assert.deepEqual([...g2.blockOf.keys()].sort((a, b) => a - b), [...ids2].sort((a, b) => a - b));
  // every operation of the second tape is in some block (an architecture block can light up), and a block's graph is not empty
  for (const op of tapeOps(t2)) assert.ok(g2.blockOf.has(op.id));
  for (const b of g2.blocks) assert.equal(subgraph(t2, b.nodeIds).nodes.length, subgraph(t1, g1.blocks.find((x) => x.id === b.id).nodeIds).nodes.length, b.id);
  // the old groups against the new tape would find nothing: this is what setTape must not keep
  assert.equal(subgraph(t2, g1.blocks.find((b) => b.id === 'block0.attn').nodeIds).nodes.length, 0);
});

test('all three architecture presets (and an embedding scale) group into blocks and lay out without a cycle', () => {
  const sizes = { vocabSize: 6, contextLength: 4, dModel: 4, nLayers: 2, nHeads: 2, mlpHidden: 8, seed: 1 };
  const variants = [
    ['original2017', { ...ARCH.original2017 }], ['gpt2', { ...ARCH.gpt2 }], ['modern', { ...ARCH.modern }],
    ['gpt2 with embedScale', { ...ARCH.gpt2, embedScale: 'sqrt' }], ['modern with learned positions', { ...ARCH.modern, positions: 'learned' }],
  ];
  for (const [name, cfg] of variants) {
    const model = new GPT({ ...cfg, ...sizes });
    const { tape } = record(() => model.loss(Int32Array.from([0, 1, 2, 3]), Int32Array.from([1, 2, 3, 0]), 1, 4));
    for (const attention of ['merged', 'parts']) {
      const g = groupBlocks(tape, { attention });
      assert.ok(!g.blocks.some((b) => b.id.startsWith('other.')), `${name}/${attention}: nothing is left in "other" (${g.blocks.map((b) => b.id).filter((i) => i.startsWith('other'))})`);
      assert.equal(g.blocks.flatMap((b) => b.nodeIds).length, tape.nodes.length, `${name}: every node is in one block`);
      assert.equal(g.frames.length, 2, `${name}: two transformer blocks`);
      assert.ok(!g.edges.some((e) => e.from === e.to));
      const spec = g.blocks.map((b) => ({ id: b.id, inputs: g.edges.filter((e) => e.to === b.id).map((e) => e.from), w: 150, h: 44 }));
      const L = layoutGraph(spec, { direction: 'tb' }); // throws on a cycle
      assert.equal(L.nodes.length, g.blocks.length);
    }
    const L = layoutGraph(specOf(tape));
    assert.equal(L.nodes.length, tape.nodes.length, `${name}: the whole tape lays out`);
    // embedding scale and the sinusoidal table belong to the embedding
    const g = groupBlocks(tape);
    const emb = g.blocks.find((b) => b.id === 'embedding');
    const byId = new Map(tape.nodes.map((n) => [n.id, n]));
    const embOps = emb.nodeIds.map((id) => byId.get(id));
    if (cfg.embedScale === 'sqrt' || name === 'original2017') assert.ok(embOps.some((n) => n.op === 'mulScalar'), `${name}: the embedding scale is in the embedding`);
    if (name === 'original2017') assert.ok(embOps.some((n) => n.op === 'input' && n.path === ''), 'the sinusoidal table is in the embedding');
  }
});
