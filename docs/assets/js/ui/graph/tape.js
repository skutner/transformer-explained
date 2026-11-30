// Helpers that read a tape (the node list from engine record()). DOM-free, so Node tests and the toy model import them.
//
// A tape node is { id, op, inputs: [id], path, shape, meta, tensor }. `tensor` only needs `data` and, after a backward
// pass, `grad` (typed arrays); a snapshot of those two (see snapshotTape) works as well as the live Tensor.

/** Leaves: trainable parameters and plain inputs. Every other node is an operation. */
export const isLeaf = (node) => node.op === 'param' || node.op === 'input';

/**
 * The operations of a tape, in tape order (leaves left out). GraphView's showForward(i) and showBackward(i) and the
 * toy's step list all count in this one list, so their indices cannot drift apart.
 */
export function tapeOps(tape) {
  return tape.nodes.filter((n) => !isLeaf(n));
}

/** Immutable copy of a tape: the numbers (and gradients) as they are now. The engine reuses parameter arrays in place. */
export function snapshotTape(tape) {
  const copy = (a) => (a ? Float64Array.from(a) : null);
  const nodes = tape.nodes.map((n) => Object.freeze({
    id: n.id,
    op: n.op,
    inputs: n.inputs.slice(),
    path: n.path,
    shape: n.shape.slice(),
    meta: { ...n.meta },
    tensor: Object.freeze({ data: copy(n.tensor.data), grad: copy(n.tensor.grad), shape: n.shape.slice() }),
  }));
  return Object.freeze({ nodes: Object.freeze(nodes) });
}

/** "1×4×4"; a scalar is "scalar". */
export function shapeText(shape) {
  return shape.length === 0 ? 'scalar' : shape.join('×');
}

/** How a tensor is shown as a table: every leading dimension is folded into the rows, the last one is the columns. */
export function matrixDims(shape) {
  if (shape.length === 0) return { rows: 1, cols: 1 };
  if (shape.length === 1) return { rows: 1, cols: shape[0] };
  let rows = 1;
  for (let i = 0; i < shape.length - 1; i++) rows *= shape[i];
  return { rows, cols: shape[shape.length - 1] };
}

/** Index tuple of the leading dimensions for table row r of a tensor of this shape, e.g. shape [1,2,4,2], r=5 -> [0,1,1]. */
export function rowIndex(shape, r) {
  const lead = shape.slice(0, -1);
  const out = new Array(lead.length);
  for (let i = lead.length - 1; i >= 0; i--) {
    out[i] = r % lead[i];
    r = Math.floor(r / lead[i]);
  }
  return out;
}

/** min, max, mean, rms and the largest absolute value of the finite entries. */
export function tensorStats(data) {
  let min = Infinity, max = -Infinity, sum = 0, sq = 0, n = 0;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (!Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    sq += v * v;
    n++;
  }
  if (n === 0) return { min: 0, max: 0, mean: 0, rms: 0, absMax: 0, count: 0 };
  return { min, max, mean: sum / n, rms: Math.sqrt(sq / n), absMax: Math.max(Math.abs(min), Math.abs(max)), count: n };
}

/** The last segment(s) of a module path that name a module, or '' when the node sits in a scope only (block0, attn, mlp). */
export function moduleTail(node) {
  if (!node.path) return '';
  const parts = node.path.split('.');
  const last = parts[parts.length - 1];
  if (/^block\d+$/.test(last) || last === 'attn' || last === 'mlp') return '';
  return last;
}

/** Short text for a leaf: its last two path segments, e.g. "q.weight". */
export function leafName(node) {
  if (node.op === 'input') return node.path === 'wpe' ? 'positions' : node.path === 'wte' ? 'token ids' : 'input';
  const parts = (node.path || node.op).split('.');
  return parts.slice(-2).join('.');
}

/** Two label lines for a node box: [name, shape]. */
export function nodeLines(node) {
  if (isLeaf(node)) return [leafName(node), shapeText(node.shape)];
  const tail = moduleTail(node);
  return [tail ? `${node.op} · ${tail}` : node.op, shapeText(node.shape)];
}

// ---------------------------------------------------------------------------------------------------
// Roles (the semantic colors). Attention's inner nodes all share the path "blockN.attn", so queries, keys
// and values are told apart by where they come from: the q/k/v matmuls, then every reshape, permute and
// rope of that branch until the branches meet in the scores.

const SHAPE_OPS = new Set(['reshape', 'permute', 'transpose', 'rope', 'repeatKV', 'slice', 'concat']);
const QKV_ROLE = { q: 'query', k: 'key', v: 'value' };

/**
 * Part of attention a node belongs to: 'q' | 'k' | 'v' | 'scores' | 'softmax' | 'mix' | 'out', or null for nodes
 * that are not inside an attention module. `known` maps ids of earlier nodes to their part.
 */
export function attentionPart(node, known) {
  const parts = (node.path || '').split('.');
  const ai = parts.indexOf('attn');
  if (ai < 0) return null;
  const sub = parts[ai + 1];
  if (sub === 'q' || sub === 'k' || sub === 'v') return sub;
  if (sub === 'o') return 'out';
  if (sub !== undefined) return 'out';
  if (node.op === 'softmax') return 'softmax';
  const labelled = node.inputs.map((id) => known.get(id)).filter(Boolean);
  if (labelled.includes('softmax') || labelled.includes('mix')) return 'mix';
  const set = new Set(labelled);
  if (set.size === 1 && SHAPE_OPS.has(node.op)) {
    const only = [...set][0];
    if (only === 'q' || only === 'k' || only === 'v') return only;
  }
  return 'scores';
}

/** Semantic role (k-<role> class) of every node: a Map id -> role. */
export function nodeRoles(tape) {
  const parts = new Map();
  const roles = new Map();
  for (const n of tape.nodes) {
    const p = attentionPart(n, parts);
    if (p) parts.set(n.id, p);
    roles.set(n.id, roleFor(n, p));
  }
  return roles;
}

function roleFor(node, part) {
  if (node.op === 'param') return 'param';
  if (node.op === 'input') return node.path === 'wpe' ? 'embed' : 'token';
  if (part) return QKV_ROLE[part] || 'attn';
  if (node.op === 'crossEntropy') return 'forward';
  const segs = (node.path || '').split('.');
  const last = segs[segs.length - 1];
  if (/^norm/.test(last)) return 'norm';
  if (segs.includes('mlp')) return 'mlp';
  if (last === 'wte' || last === 'wpe') return 'embed';
  if (last === 'lm_head') return 'embed';
  if (/^block\d+$/.test(last) && node.op === 'add') return 'residual';
  if (node.op === 'add' && node.path === '') return 'embed';
  return 'forward';
}
