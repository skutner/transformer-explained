// Tensor, autograd and the tape.
//
// A Tensor is a flat typed array (row-major) plus a shape. Every operation in
// ops.js builds its output through makeOp() below. makeOp() remembers which
// operation made the tensor, which tensors went in (inputs), the module path
// (such as "block0.attn.q") and a backward closure. Together these form the
// computation graph ("the tape"):
//
//   * backward() walks that graph in reverse and applies the chain rule;
//   * record() collects the same graph as a list of nodes for the graph view,
//     so the picture on the page is the real computation, not a drawing of it.

import { config } from './config.js';

// ---------------------------------------------------------------------------
// Global state: ids, module scope, grad switch, recorder
// ---------------------------------------------------------------------------

let nextId = 1; // every tensor gets a larger id than every tensor made before it
let scopeNames = []; // the stack of names pushed by scope()
let currentPath = ''; // scopeNames joined with '.'
let gradEnabled = true;
let recorder = null; // when not null, the node list being collected by record()

/** Run fn with `name` added to the module path of every tensor it creates. */
export function scope(name, fn) {
  scopeNames.push(name);
  const previous = currentPath;
  currentPath = scopeNames.join('.');
  try {
    return fn();
  } finally {
    scopeNames.pop();
    currentPath = previous;
  }
}

/** The module path in effect right now (for example "block0.attn"). */
export function currentScopePath() {
  return currentPath;
}

/** True while record() is collecting a tape. */
export function isRecording() {
  return recorder !== null;
}

/** Run fn without building a backward graph (used for generation). */
export function noGrad(fn) {
  const previous = gradEnabled;
  gradEnabled = false;
  try {
    return fn();
  } finally {
    gradEnabled = previous;
  }
}

/**
 * Run fn and collect every tensor it creates on a tape.
 * Nesting: a record() inside another one starts its own, separate tape. The
 * tensors made inside the inner call are on the inner tape only; the outer
 * tape gets one of them only if an outer operation later uses it as an input
 * (then it is added together with its inputs, in order). The outer recorder is
 * restored when the inner call ends, also after an exception.
 * @returns {{ result: any, tape: { nodes: Array<{id, op, inputs: number[], tensor, path, shape, meta}> } }}
 */
export function record(fn) {
  const previous = recorder;
  recorder = { nodes: [], seen: new Set() };
  const mine = recorder;
  try {
    const result = fn();
    return { result, tape: { nodes: mine.nodes } };
  } finally {
    recorder = previous;
  }
}

// Put a tensor on the tape. Its inputs go first, so the list is always in an
// order where every input appears before the tensors computed from it.
function addToTape(t) {
  if (recorder.seen.has(t)) return;
  recorder.seen.add(t);
  for (const input of t.inputs) addToTape(input);
  recorder.nodes.push({
    id: t.id,
    op: t.op,
    inputs: t.inputs.map((input) => input.id),
    tensor: t,
    path: t.path,
    shape: t.shape.slice(),
    meta: t.meta,
  });
}

// ---------------------------------------------------------------------------
// Tensor
// ---------------------------------------------------------------------------

export function sizeOf(shape) {
  let n = 1;
  for (let i = 0; i < shape.length; i++) n *= shape[i];
  return n;
}

export class Tensor {
  /**
   * @param {Float32Array|Float64Array} data flat row-major values
   * @param {number[]} shape
   * @param {{requiresGrad?: boolean, op?: string}} [options]
   */
  constructor(data, shape, { requiresGrad = false, op = null } = {}) {
    if (data.length !== sizeOf(shape)) {
      throw new Error(`Tensor: ${data.length} values do not fit shape [${shape}]`);
    }
    this.data = data;
    this.shape = shape;
    this.grad = null; // same-size array, allocated on demand
    this.requiresGrad = requiresGrad;
    // Leaves are 'param' (trainable) or 'input'; op results get their own name.
    this.op = op === null ? (requiresGrad ? 'param' : 'input') : op;
    this.inputs = [];
    this.path = currentPath;
    this.id = nextId++;
    this.meta = {};
    this._backward = null; // closure that pushes this.grad into the inputs' grads
  }

  get size() {
    return this.data.length;
  }

  /** The single number in a one-element tensor. */
  item() {
    if (this.data.length !== 1) throw new Error('item(): tensor has more than one element');
    return this.data[0];
  }

  /** Nested JavaScript arrays following the shape (a scalar gives a number). */
  toArray() {
    const build = (offset, dim) => {
      if (dim === this.shape.length) return this.data[offset];
      const stride = sizeOf(this.shape.slice(dim + 1));
      const out = [];
      for (let i = 0; i < this.shape[dim]; i++) out.push(build(offset + i * stride, dim + 1));
      return out;
    };
    return build(0, 0);
  }

  /** The gradient array, created (filled with zeros) when first needed. */
  ensureGrad() {
    if (this.grad === null) this.grad = new this.data.constructor(this.data.length);
    return this.grad;
  }

  zeroGrad() {
    if (this.grad !== null) this.grad.fill(0);
  }

  /**
   * Reverse-mode autodiff. This tensor must be a scalar (the loss). Its
   * gradient is seeded with 1, then every tensor in the graph passes its
   * gradient to its inputs, last-computed first (reverse topological order).
   * Gradients of leaves (parameters) accumulate across calls until zeroGrad().
   */
  backward() {
    if (this.data.length !== 1) throw new Error('backward() needs a scalar tensor');
    const order = topologicalOrder(this);
    // Results of operations start from zero each time; leaves keep accumulating.
    for (const t of order) if (t._backward !== null) t.grad = null;
    this.ensureGrad().fill(1);
    for (let i = order.length - 1; i >= 0; i--) {
      if (order[i]._backward !== null) order[i]._backward();
    }
  }
}

// Depth-first walk (iterative, so deep graphs cannot overflow the call stack).
// The result lists every input before the tensors that use it.
function topologicalOrder(root) {
  const order = [];
  const visited = new Set();
  const stack = [{ tensor: root, next: 0 }];
  visited.add(root);
  while (stack.length > 0) {
    const frame = stack[stack.length - 1];
    const inputs = frame.tensor.inputs;
    if (frame.next < inputs.length) {
      const child = inputs[frame.next++];
      if (child.requiresGrad && !visited.has(child)) {
        visited.add(child);
        stack.push({ tensor: child, next: 0 });
      }
    } else {
      order.push(frame.tensor);
      stack.pop();
    }
  }
  return order;
}

/**
 * The one helper every operation uses to create its output.
 * @param {string} op name of the operation
 * @param {Float32Array|Float64Array} data output values
 * @param {number[]} shape output shape
 * @param {Tensor[]} inputs tensors the output was computed from
 * @param {(out: Tensor) => (() => void)} makeBackward called only when a
 *   gradient is needed; returns the closure that adds out.grad into the
 *   inputs' grads.
 * @param {object} [meta] extra facts for the graph view (for example nHeads)
 */
export function makeOp(op, data, shape, inputs, makeBackward, meta = {}) {
  const keepGraph = gradEnabled || recorder !== null;
  const needsGrad = gradEnabled && inputs.some((input) => input.requiresGrad);
  const out = new Tensor(data, shape, { requiresGrad: needsGrad, op });
  if (keepGraph) out.inputs = inputs;
  out.meta = meta;
  if (needsGrad) out._backward = makeBackward(out);
  if (recorder !== null) addToTape(out);
  return out;
}

// ---------------------------------------------------------------------------
// Factories
// ---------------------------------------------------------------------------

function inferShape(nested) {
  const shape = [];
  let level = nested;
  while (Array.isArray(level) || ArrayBuffer.isView(level)) {
    shape.push(level.length);
    level = level[0];
  }
  return shape;
}

function flatten(nested, out) {
  if (Array.isArray(nested) || ArrayBuffer.isView(nested)) {
    for (let i = 0; i < nested.length; i++) flatten(nested[i], out);
  } else {
    out.push(nested);
  }
  return out;
}

/** Build a tensor from a typed array (copied) and a shape. */
export function fromArray(values, shape, options = {}) {
  const data = new config.ArrayType(values.length);
  data.set(values);
  return new Tensor(data, shape.slice(), options);
}

/** tensor([[1, 2], [3, 4]]) or tensor([1, 2, 3, 4], [2, 2]). */
export function tensor(arrayOrNested, shape, options = {}) {
  if (typeof arrayOrNested === 'number') return fromArray([arrayOrNested], [], options);
  const flat = flatten(arrayOrNested, []);
  return fromArray(flat, shape || inferShape(arrayOrNested), options);
}

export function zeros(shape, options = {}) {
  return new Tensor(new config.ArrayType(sizeOf(shape)), shape.slice(), options);
}

export function ones(shape, options = {}) {
  const t = zeros(shape, options);
  t.data.fill(1);
  return t;
}

/** Normal random numbers with the given standard deviation. */
export function randn(shape, rng, std = 1, options = {}) {
  const t = zeros(shape, options);
  for (let i = 0; i < t.data.length; i++) t.data[i] = rng.normal() * std;
  return t;
}
