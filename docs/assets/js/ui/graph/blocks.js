// Groups the nodes of a tape into the blocks of the architecture view, and cuts a tape down to one block.
// DOM-free (tested in Node). The grouping follows the real module paths and the ancestry of the nodes, so it fits any
// number of layers, with or without learned positions, and tolerates paths it has never seen.
//
//   groupBlocks(tape)  -> { blocks, frames, edges, blockOf }
//   subgraph(tape, ids) -> the nodes to draw when one block is selected: its nodes plus their direct inputs (as "ghosts")

import { isLeaf, attentionPart, nodeRoles, shapeText } from './tape.js';

const ATTN_PARTS = ['q', 'k', 'v', 'scores', 'softmax', 'mix', 'out'];
const PART_ROLE = { q: 'query', k: 'key', v: 'value', scores: 'attn', softmax: 'attn', mix: 'attn', out: 'attn' };

/**
 * @param {{nodes: object[]}} tape
 * @param {{ attention?: 'merged' | 'parts' }} [options] 'merged': attention is one block; 'parts': q, k, v, scores,
 *   softmax, mix and output are separate blocks.
 * @returns {{
 *   blocks: {id: string, kind: string, label: string, layer: number | null, role: string, nodeIds: number[], opIds: number[], outShape: number[] | null}[],
 *   frames: {id: string, layer: number, blockIds: string[]}[],
 *   edges: {from: string, to: string}[],
 *   blockOf: Map<number, string>,
 * }}
 */
export function groupBlocks(tape, { attention = 'merged' } = {}) {
  const parts = new Map(); // node id -> attention part
  const blockOf = new Map();
  const infoOf = new Map(); // block id -> { kind, label, layer, role }
  const order = []; // block ids in order of first appearance
  const addCount = new Map(); // layer -> number of block-level adds seen

  const place = (node, id, kind, layer, role) => {
    if (!infoOf.has(id)) { infoOf.set(id, { kind, layer, role }); order.push(id); }
    blockOf.set(node.id, id);
  };

  const deferredIds = new Set(); // ids of those leaves
  const deferred = []; // leaves with the root path: they join the block of the operation that uses them
  for (const node of tape.nodes) {
    const p = attentionPart(node, parts);
    if (p) parts.set(node.id, p);
    const segs = (node.path || '').split('.');
    const first = segs[0];
    const m = /^block(\d+)$/.exec(first);
    if (node.op === 'crossEntropy') { place(node, 'loss', 'loss', null, 'forward'); continue; }
    // A forward-only tape may end in a bare softmax over the logits (next-token probabilities).
    if (node.op === 'softmax' && !node.path) { place(node, 'softmax', 'softmax', null, 'forward'); continue; }
    if (node.op === 'input' && first === 'wte') { place(node, 'tokens', 'tokens', null, 'token'); continue; }
    if (first === 'wte' || first === 'wpe') { place(node, 'embedding', 'embedding', null, 'embed'); continue; }
    if (first === 'lm_head') { place(node, 'unembedding', 'unembedding', null, 'embed'); continue; }
    if (first === 'norm_f') { place(node, 'norm_f', 'final-norm', null, 'norm'); continue; }
    if (m) {
      const layer = Number(m[1]);
      const sub = segs[1];
      if (sub === 'attn') {
        if (attention === 'parts') place(node, `block${layer}.attn.${p}`, `attn-${p}`, layer, PART_ROLE[p]);
        else place(node, `block${layer}.attn`, 'attention', layer, 'attn');
      } else if (sub === 'mlp') place(node, `block${layer}.mlp`, 'mlp', layer, 'mlp');
      else if (sub && /^norm/.test(sub)) place(node, `block${layer}.${sub}`, 'norm', layer, 'norm');
      else if (sub === undefined && node.op === 'add') {
        const n = (addCount.get(layer) || 0) + 1;
        addCount.set(layer, n);
        place(node, `block${layer}.res${n}`, 'residual', layer, 'residual');
      } else if (sub === undefined) place(node, `block${layer}.other`, 'other', layer, 'forward');
      else place(node, `block${layer}.${sub}`, 'other', layer, 'forward');
      continue;
    }
    // Root-path nodes: a leaf (the sinusoidal position table) joins its user's block, decided after the loop. An
    // operation whose inputs all come from the embedding (the learned-position add, the embedding scale of the 2017
    // preset) is part of the embedding; anything else root-level is "other".
    if (first === '' && isLeaf(node)) { deferred.push(node); deferredIds.add(node.id); continue; }
    if (first === '' && node.inputs.length && node.inputs.some((i) => blockOf.get(i) === 'embedding')
      && node.inputs.every((i) => blockOf.get(i) === 'embedding' || deferredIds.has(i))) {
      place(node, 'embedding', 'embedding', null, 'embed');
      continue;
    }
    place(node, `other.${first || 'root'}`, 'other', null, 'forward');
  }
  for (const leaf of deferred) {
    const user = tape.nodes.find((n) => n.inputs.includes(leaf.id));
    const id = user && blockOf.get(user.id);
    if (id && infoOf.has(id)) blockOf.set(leaf.id, id);
    else place(leaf, 'other.root', 'other', null, 'forward');
  }

  const byId = new Map(tape.nodes.map((n) => [n.id, n]));
  const blocks = order.map((id) => {
    const info = infoOf.get(id);
    const nodeIds = tape.nodes.filter((n) => blockOf.get(n.id) === id).map((n) => n.id);
    const opIds = nodeIds.filter((nid) => !isLeaf(byId.get(nid)));
    const last = opIds.length ? byId.get(opIds[opIds.length - 1]) : byId.get(nodeIds[nodeIds.length - 1]);
    return {
      id,
      kind: info.kind,
      label: blockLabel(info.kind),
      layer: info.layer,
      role: info.role,
      nodeIds,
      opIds,
      outShape: last ? last.shape.slice() : null,
    };
  });

  // Edges between blocks follow the real data flow. Parameters live inside their own block, so they add none.
  const seen = new Set();
  const edges = [];
  for (const node of tape.nodes) {
    const to = blockOf.get(node.id);
    for (const input of node.inputs) {
      const from = blockOf.get(input);
      if (from === undefined || from === to) continue;
      const key = `${from}>${to}`;
      if (seen.has(key)) continue;
      seen.add(key);
      edges.push({ from, to });
    }
  }

  const layers = [...new Set(blocks.filter((b) => b.layer !== null).map((b) => b.layer))].sort((a, b) => a - b);
  const frames = layers.map((layer) => ({
    id: `block${layer}`,
    layer,
    blockIds: blocks.filter((b) => b.layer === layer).map((b) => b.id),
  }));
  return { blocks, frames, edges, blockOf };
}

/** English name of a block kind; the view translates these through its string table. */
function blockLabel(kind) {
  return {
    tokens: 'Tokens', embedding: 'Embedding', norm: 'Norm', attention: 'Attention', mlp: 'MLP', residual: 'Add',
    'final-norm': 'Final norm', unembedding: 'Unembedding', loss: 'Softmax + loss', softmax: 'Softmax', other: 'Other',
    'attn-q': 'Query', 'attn-k': 'Key', 'attn-v': 'Value', 'attn-scores': 'Scores', 'attn-softmax': 'Softmax',
    'attn-mix': 'Mix values', 'attn-out': 'Output',
  }[kind] || kind;
}

export { ATTN_PARTS };

/**
 * The part of a tape to draw when `ids` are selected: those nodes plus every node that feeds one of them, which is
 * drawn as a dimmed "ghost" leaf so the reader sees where the inputs come from. `inputs` of the result only point
 * at nodes inside the result.
 * @returns {{ nodes: {node: object, ghost: boolean, inputs: number[]}[] }}
 */
export function subgraph(tape, ids) {
  const chosen = new Set(ids);
  const byId = new Map(tape.nodes.map((n) => [n.id, n]));
  const ghosts = new Set();
  for (const id of chosen) {
    const n = byId.get(id);
    if (!n) continue;
    for (const input of n.inputs) if (!chosen.has(input)) ghosts.add(input);
  }
  const out = [];
  for (const n of tape.nodes) {
    const isReal = chosen.has(n.id);
    if (!isReal && !ghosts.has(n.id)) continue;
    out.push({ node: n, ghost: !isReal, inputs: isReal ? n.inputs.filter((i) => chosen.has(i) || ghosts.has(i)) : [] });
  }
  return { nodes: out };
}

/** Whole tape as a subgraph (nothing filtered, no ghosts). */
export function wholeGraph(tape) {
  return { nodes: tape.nodes.map((node) => ({ node, ghost: false, inputs: node.inputs.slice() })) };
}

/** Two label lines for a block box: [name, output shape or op count]. */
export function blockSub(block) {
  if (block.outShape) return shapeText(block.outShape);
  return '';
}

export { nodeRoles };
