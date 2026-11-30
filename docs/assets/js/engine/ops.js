// Differentiable operations.
//
// Every function takes Tensors and returns a new Tensor made by makeOp().
// The forward pass fills the output array. The backward closure receives the
// gradient of the loss with respect to the output (out.grad) and ADDS the
// gradient with respect to each input into input.grad. Adding (never
// overwriting) matters: a tensor that is used twice receives both
// contributions, which is just the multivariable chain rule.
//
// The comments above each backward pass say which derivative it applies.

import { config } from './config.js';
import { Tensor, isRecording, makeOp, sizeOf } from './tensor.js';

function newData(n) {
  return new config.ArrayType(n);
}

function sameShape(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function normAxis(axis, ndim) {
  const a = axis < 0 ? axis + ndim : axis;
  if (a < 0 || a >= ndim) throw new Error(`axis ${axis} is out of range for ${ndim} dimensions`);
  return a;
}

// ===========================================================================
// Element-wise arithmetic with simple broadcasting
// ===========================================================================
//
// Two tensors may have the same shape, or one of them may have the trailing
// dimensions of the other (a bias [n] added to x [..., n]; a scalar [] too).
// The smaller one is repeated: element i of the big result uses element
// (i % smallSize) of the small input. The gradient of a repeated input is the
// SUM of the output gradients over all the repeats.

function broadcastInfo(a, b, opName) {
  if (sameShape(a.shape, b.shape)) return { shape: a.shape, n: a.size };
  const isTrailing = (small, big) =>
    small.shape.length <= big.shape.length &&
    sameShape(small.shape, big.shape.slice(big.shape.length - small.shape.length));
  if (isTrailing(b, a)) return { shape: a.shape, n: a.size };
  if (isTrailing(a, b)) return { shape: b.shape, n: b.size };
  throw new Error(`${opName}: shapes [${a.shape}] and [${b.shape}] do not broadcast`);
}

export function add(a, b) {
  const { shape, n } = broadcastInfo(a, b, 'add');
  const A = a.data, B = b.data, out = newData(n);
  const na = A.length, nb = B.length;
  if (na === n && nb === n) for (let i = 0; i < n; i++) out[i] = A[i] + B[i];
  else for (let i = 0; i < n; i++) out[i] = A[i % na] + B[i % nb];
  return makeOp('add', out, shape.slice(), [a, b], (o) => () => {
    // d(a+b)/da = 1 and d(a+b)/db = 1: the gradient flows through unchanged.
    const g = o.grad;
    if (a.requiresGrad) { const ga = a.ensureGrad(); for (let i = 0; i < n; i++) ga[i % na] += g[i]; }
    if (b.requiresGrad) { const gb = b.ensureGrad(); for (let i = 0; i < n; i++) gb[i % nb] += g[i]; }
  });
}

export function sub(a, b) {
  const { shape, n } = broadcastInfo(a, b, 'sub');
  const A = a.data, B = b.data, out = newData(n);
  const na = A.length, nb = B.length;
  if (na === n && nb === n) for (let i = 0; i < n; i++) out[i] = A[i] - B[i];
  else for (let i = 0; i < n; i++) out[i] = A[i % na] - B[i % nb];
  return makeOp('sub', out, shape.slice(), [a, b], (o) => () => {
    // d(a-b)/da = 1 and d(a-b)/db = -1.
    const g = o.grad;
    if (a.requiresGrad) { const ga = a.ensureGrad(); for (let i = 0; i < n; i++) ga[i % na] += g[i]; }
    if (b.requiresGrad) { const gb = b.ensureGrad(); for (let i = 0; i < n; i++) gb[i % nb] -= g[i]; }
  });
}

export function mul(a, b) {
  const { shape, n } = broadcastInfo(a, b, 'mul');
  const A = a.data, B = b.data, out = newData(n);
  const na = A.length, nb = B.length;
  if (na === n && nb === n) for (let i = 0; i < n; i++) out[i] = A[i] * B[i];
  else for (let i = 0; i < n; i++) out[i] = A[i % na] * B[i % nb];
  return makeOp('mul', out, shape.slice(), [a, b], (o) => () => {
    // d(a*b)/da = b and d(a*b)/db = a (product rule).
    const g = o.grad;
    if (a.requiresGrad) { const ga = a.ensureGrad(); for (let i = 0; i < n; i++) ga[i % na] += g[i] * B[i % nb]; }
    if (b.requiresGrad) { const gb = b.ensureGrad(); for (let i = 0; i < n; i++) gb[i % nb] += g[i] * A[i % na]; }
  });
}

export function div(a, b) {
  const { shape, n } = broadcastInfo(a, b, 'div');
  const A = a.data, B = b.data, out = newData(n);
  const na = A.length, nb = B.length;
  for (let i = 0; i < n; i++) out[i] = A[i % na] / B[i % nb];
  return makeOp('div', out, shape.slice(), [a, b], (o) => () => {
    // d(a/b)/da = 1/b and d(a/b)/db = -a/b^2 (quotient rule).
    const g = o.grad;
    if (a.requiresGrad) { const ga = a.ensureGrad(); for (let i = 0; i < n; i++) ga[i % na] += g[i] / B[i % nb]; }
    if (b.requiresGrad) {
      const gb = b.ensureGrad();
      for (let i = 0; i < n; i++) { const bv = B[i % nb]; gb[i % nb] -= (g[i] * A[i % na]) / (bv * bv); }
    }
  });
}

export function addScalar(x, c) {
  const X = x.data, n = X.length, out = newData(n);
  for (let i = 0; i < n; i++) out[i] = X[i] + c;
  return makeOp('addScalar', out, x.shape.slice(), [x], (o) => () => {
    const g = o.grad, gx = x.ensureGrad(); // derivative is 1
    for (let i = 0; i < n; i++) gx[i] += g[i];
  }, { value: c });
}

export function mulScalar(x, c) {
  const X = x.data, n = X.length, out = newData(n);
  for (let i = 0; i < n; i++) out[i] = X[i] * c;
  return makeOp('mulScalar', out, x.shape.slice(), [x], (o) => () => {
    const g = o.grad, gx = x.ensureGrad(); // derivative is c
    for (let i = 0; i < n; i++) gx[i] += g[i] * c;
  }, { value: c });
}

export function neg(x) {
  const X = x.data, n = X.length, out = newData(n);
  for (let i = 0; i < n; i++) out[i] = -X[i];
  return makeOp('neg', out, x.shape.slice(), [x], (o) => () => {
    const g = o.grad, gx = x.ensureGrad(); // derivative is -1
    for (let i = 0; i < n; i++) gx[i] -= g[i];
  });
}

// ===========================================================================
// Matrix multiplication
// ===========================================================================
//
// C = A B with A [m,k], B [k,n], C [m,n]. The forward loop order is i-k-j: the
// innermost loop walks along a row of B and a row of C, which are contiguous
// in memory, so the CPU cache is used well.
//
// Backward: dA = dC B^T (dA[i,k] += sum_j dC[i,j] B[k,j]) and
//           dB = A^T dC (dB[k,j] += sum_i A[i,k] dC[i,j]).

// Each kernel handles four rows (or four terms) at a time. That does not change
// the math: it only means every number loaded from memory is used four times
// instead of once, which is what makes the loops fast in JavaScript.

function matmulForward(A, aOff, B, bOff, C, cOff, m, k, n) {
  for (let i = 0; i < m; i++) {
    const cRow = cOff + i * n;
    const aRow = aOff + i * k;
    let p = 0;
    for (; p + 3 < k; p += 4) {
      // C[i,:] += a0 * B[p,:] + a1 * B[p+1,:] + a2 * B[p+2,:] + a3 * B[p+3,:]
      const a0 = A[aRow + p], a1 = A[aRow + p + 1], a2 = A[aRow + p + 2], a3 = A[aRow + p + 3];
      const b0 = bOff + p * n, b1 = b0 + n, b2 = b1 + n, b3 = b2 + n;
      for (let j = 0; j < n; j++) C[cRow + j] += a0 * B[b0 + j] + a1 * B[b1 + j] + a2 * B[b2 + j] + a3 * B[b3 + j];
    }
    for (; p < k; p++) {
      const aip = A[aRow + p];
      const bRow = bOff + p * n;
      for (let j = 0; j < n; j++) C[cRow + j] += aip * B[bRow + j];
    }
  }
}

// dA[i,p] += sum_j dC[i,j] * B[p,j]   (dA = dC B^T): dot products of two rows.
function matmulBackwardA(dC, cOff, B, bOff, dA, aOff, m, k, n) {
  for (let i = 0; i < m; i++) {
    const cRow = cOff + i * n;
    let p = 0;
    for (; p + 3 < k; p += 4) {
      const b0 = bOff + p * n, b1 = b0 + n, b2 = b1 + n, b3 = b2 + n;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let j = 0; j < n; j++) {
        const g = dC[cRow + j];
        s0 += g * B[b0 + j];
        s1 += g * B[b1 + j];
        s2 += g * B[b2 + j];
        s3 += g * B[b3 + j];
      }
      const out = aOff + i * k + p;
      dA[out] += s0; dA[out + 1] += s1; dA[out + 2] += s2; dA[out + 3] += s3;
    }
    for (; p < k; p++) {
      const bRow = bOff + p * n;
      let sum = 0;
      for (let j = 0; j < n; j++) sum += dC[cRow + j] * B[bRow + j];
      dA[aOff + i * k + p] += sum;
    }
  }
}

// dB[p,j] += sum_i A[i,p] * dC[i,j]   (dB = A^T dC)
function matmulBackwardB(A, aOff, dC, cOff, dB, bOff, m, k, n) {
  let i = 0;
  for (; i + 3 < m; i += 4) {
    const c0 = cOff + i * n, c1 = c0 + n, c2 = c1 + n, c3 = c2 + n;
    const a0 = aOff + i * k, a1 = a0 + k, a2 = a1 + k, a3 = a2 + k;
    for (let p = 0; p < k; p++) {
      const w0 = A[a0 + p], w1 = A[a1 + p], w2 = A[a2 + p], w3 = A[a3 + p];
      const bRow = bOff + p * n;
      for (let j = 0; j < n; j++) dB[bRow + j] += w0 * dC[c0 + j] + w1 * dC[c1 + j] + w2 * dC[c2 + j] + w3 * dC[c3 + j];
    }
  }
  for (; i < m; i++) {
    const cRow = cOff + i * n;
    for (let p = 0; p < k; p++) {
      const aip = A[aOff + i * k + p];
      const bRow = bOff + p * n;
      for (let j = 0; j < n; j++) dB[bRow + j] += aip * dC[cRow + j];
    }
  }
}

/**
 * [m,k]@[k,n]; [...,m,k]@[k,n] (the batch is folded into the rows);
 * or batched [...,m,k]@[...,k,n] with identical leading dimensions.
 */
export function matmul(a, b) {
  const na = a.shape.length, nb = b.shape.length;
  if (na < 2 || nb < 2) throw new Error('matmul needs tensors with at least 2 dimensions');
  const k = a.shape[na - 1];
  const n = b.shape[nb - 1];
  if (b.shape[nb - 2] !== k) throw new Error(`matmul: shapes [${a.shape}] and [${b.shape}] do not fit`);

  let batch, m, outShape;
  if (nb === 2) {
    // The weight is shared by every row: fold all leading dims into the rows.
    batch = 1;
    m = a.size / k;
    outShape = [...a.shape.slice(0, na - 1), n];
  } else {
    if (na !== nb || !sameShape(a.shape.slice(0, na - 2), b.shape.slice(0, nb - 2))) {
      throw new Error(`matmul: batch dimensions of [${a.shape}] and [${b.shape}] differ`);
    }
    batch = sizeOf(a.shape.slice(0, na - 2));
    m = a.shape[na - 2];
    outShape = [...a.shape.slice(0, na - 1), n];
  }
  const aStep = m * k;
  const bStep = nb === 2 ? 0 : k * n;
  const cStep = m * n;
  const out = newData(batch * cStep);
  for (let t = 0; t < batch; t++) matmulForward(a.data, t * aStep, b.data, t * bStep, out, t * cStep, m, k, n);

  return makeOp('matmul', out, outShape, [a, b], (o) => () => {
    const g = o.grad;
    if (a.requiresGrad) {
      const ga = a.ensureGrad();
      for (let t = 0; t < batch; t++) matmulBackwardA(g, t * cStep, b.data, t * bStep, ga, t * aStep, m, k, n);
    }
    if (b.requiresGrad) {
      const gb = b.ensureGrad();
      for (let t = 0; t < batch; t++) matmulBackwardB(a.data, t * aStep, g, t * cStep, gb, t * bStep, m, k, n);
    }
  });
}

// ===========================================================================
// Shape operations: permute, transpose, reshape, concat, slice
// ===========================================================================

// Copy `src` (of shape `shape`) into a new array whose dimension i is source
// dimension order[i]. An "odometer" counts through the output index; the
// innermost dimension is a plain loop.
function permuteArray(src, shape, order) {
  const nd = shape.length;
  const out = new src.constructor(src.length);
  if (nd <= 1) { out.set(src); return out; }
  const srcStride = new Array(nd);
  let stride = 1;
  for (let d = nd - 1; d >= 0; d--) { srcStride[d] = stride; stride *= shape[d]; }
  const outShape = order.map((d) => shape[d]);
  const outStride = order.map((d) => srcStride[d]); // source step for each output dim
  const last = nd - 1;
  const innerLen = outShape[last], innerStep = outStride[last];
  const outer = src.length / innerLen;
  const counter = new Int32Array(nd);
  let base = 0, o = 0;
  for (let r = 0; r < outer; r++) {
    for (let j = 0; j < innerLen; j++) out[o++] = src[base + j * innerStep];
    for (let d = nd - 2; d >= 0; d--) {
      counter[d]++;
      base += outStride[d];
      if (counter[d] < outShape[d]) break;
      base -= outStride[d] * outShape[d];
      counter[d] = 0;
    }
  }
  return out;
}

export function permute(x, order) {
  const nd = x.shape.length;
  if (order.length !== nd || new Set(order).size !== nd) throw new Error('permute: bad order');
  const out = permuteArray(x.data, x.shape, order);
  const outShape = order.map((d) => x.shape[d]);
  return makeOp('permute', out, outShape, [x], (o) => () => {
    // The gradient is moved back with the inverse permutation.
    const inverse = new Array(nd);
    for (let i = 0; i < nd; i++) inverse[order[i]] = i;
    const back = permuteArray(o.grad, outShape, inverse);
    const gx = x.ensureGrad();
    for (let i = 0; i < back.length; i++) gx[i] += back[i];
  }, { order });
}

/** Swap two dimensions. */
export function transpose(x, d1, d2) {
  const nd = x.shape.length;
  const order = Array.from({ length: nd }, (_, i) => i);
  const a = normAxis(d1, nd), b = normAxis(d2, nd);
  order[a] = b;
  order[b] = a;
  return permute(x, order);
}

/** Same numbers, new shape. One entry may be -1 (worked out from the size). */
export function reshape(x, shape) {
  const newShape = shape.slice();
  const unknown = newShape.indexOf(-1);
  if (unknown >= 0) {
    const known = sizeOf(newShape.filter((_, i) => i !== unknown));
    newShape[unknown] = x.size / known;
    if (!Number.isInteger(newShape[unknown])) throw new Error(`reshape: [${x.shape}] cannot become [${shape}]`);
  }
  if (sizeOf(newShape) !== x.size) throw new Error(`reshape: [${x.shape}] cannot become [${shape}]`);
  // The output shares x's numbers (it is a view); only the shape differs.
  return makeOp('reshape', x.data, newShape, [x], (o) => () => {
    const g = o.grad, gx = x.ensureGrad();
    for (let i = 0; i < g.length; i++) gx[i] += g[i];
  });
}

// Split a shape around an axis: outer * length * inner.
function splitAround(shape, axis) {
  return {
    outer: sizeOf(shape.slice(0, axis)),
    length: shape[axis],
    inner: sizeOf(shape.slice(axis + 1)),
  };
}

export function concat(tensors, axis = 0) {
  const nd = tensors[0].shape.length;
  const ax = normAxis(axis, nd);
  let total = 0;
  for (const t of tensors) {
    for (let d = 0; d < nd; d++) {
      if (d !== ax && t.shape[d] !== tensors[0].shape[d]) throw new Error('concat: shapes differ off the axis');
    }
    total += t.shape[ax];
  }
  const outShape = tensors[0].shape.slice();
  outShape[ax] = total;
  const { outer, inner } = splitAround(outShape, ax);
  const out = newData(sizeOf(outShape));
  let o = 0;
  for (let r = 0; r < outer; r++) {
    for (const t of tensors) {
      const chunk = t.shape[ax] * inner;
      const from = r * chunk;
      for (let i = 0; i < chunk; i++) out[o++] = t.data[from + i];
    }
  }
  return makeOp('concat', out, outShape, tensors, (res) => () => {
    let p = 0;
    for (let r = 0; r < outer; r++) {
      for (const t of tensors) {
        const chunk = t.shape[ax] * inner;
        if (t.requiresGrad) {
          const gt = t.ensureGrad();
          for (let i = 0; i < chunk; i++) gt[r * chunk + i] += res.grad[p + i];
        }
        p += chunk;
      }
    }
  }, { axis: ax });
}

/** Elements start..end-1 along an axis. */
export function slice(x, axis, start, end) {
  const ax = normAxis(axis, x.shape.length);
  const { outer, length, inner } = splitAround(x.shape, ax);
  if (start < 0 || end > length || start > end) throw new Error('slice: range is outside the axis');
  const outShape = x.shape.slice();
  outShape[ax] = end - start;
  const chunk = (end - start) * inner;
  const out = newData(outer * chunk);
  for (let r = 0; r < outer; r++) {
    const from = (r * length + start) * inner;
    for (let i = 0; i < chunk; i++) out[r * chunk + i] = x.data[from + i];
  }
  return makeOp('slice', out, outShape, [x], (o) => () => {
    const gx = x.ensureGrad();
    for (let r = 0; r < outer; r++) {
      const to = (r * length + start) * inner;
      for (let i = 0; i < chunk; i++) gx[to + i] += o.grad[r * chunk + i];
    }
  }, { axis: ax, start, end });
}

// ===========================================================================
// Reductions
// ===========================================================================

function reduce(x, axis, keepdim, isMean, opName) {
  if (axis === undefined || axis === null) {
    // Reduce everything to a scalar (shape []).
    const n = x.size;
    let total = 0;
    for (let i = 0; i < n; i++) total += x.data[i];
    const out = newData(1);
    out[0] = isMean ? total / n : total;
    return makeOp(opName, out, [], [x], (o) => () => {
      const gx = x.ensureGrad(), g = o.grad[0] * (isMean ? 1 / n : 1);
      for (let i = 0; i < n; i++) gx[i] += g; // every input contributes equally
    });
  }
  const ax = normAxis(axis, x.shape.length);
  const { outer, length, inner } = splitAround(x.shape, ax);
  const out = newData(outer * inner);
  const scale = isMean ? 1 / length : 1;
  for (let r = 0; r < outer; r++) {
    for (let c = 0; c < length; c++) {
      const from = (r * length + c) * inner;
      for (let i = 0; i < inner; i++) out[r * inner + i] += x.data[from + i];
    }
  }
  if (isMean) for (let i = 0; i < out.length; i++) out[i] *= scale;
  const outShape = x.shape.slice();
  if (keepdim) outShape[ax] = 1;
  else outShape.splice(ax, 1);
  return makeOp(opName, out, outShape, [x], (o) => () => {
    const gx = x.ensureGrad();
    for (let r = 0; r < outer; r++) {
      for (let c = 0; c < length; c++) {
        const to = (r * length + c) * inner;
        for (let i = 0; i < inner; i++) gx[to + i] += o.grad[r * inner + i] * scale;
      }
    }
  }, { axis: ax });
}

/** Sum over one axis (or over everything when axis is omitted). */
export function sum(x, axis, keepdim = false) {
  return reduce(x, axis, keepdim, false, 'sum');
}

export function mean(x, axis, keepdim = false) {
  return reduce(x, axis, keepdim, true, 'mean');
}

// ===========================================================================
// Element-wise functions
// ===========================================================================
// Each one has the form y = f(x), and backward adds g * f'(x).

export function exp(x) {
  const X = x.data, n = X.length, out = newData(n);
  for (let i = 0; i < n; i++) out[i] = Math.exp(X[i]);
  return makeOp('exp', out, x.shape.slice(), [x], (o) => () => {
    const g = o.grad, gx = x.ensureGrad();
    for (let i = 0; i < n; i++) gx[i] += g[i] * out[i]; // exp'(x) = exp(x)
  });
}

export function log(x) {
  const X = x.data, n = X.length, out = newData(n);
  for (let i = 0; i < n; i++) out[i] = Math.log(X[i]);
  return makeOp('log', out, x.shape.slice(), [x], (o) => () => {
    const g = o.grad, gx = x.ensureGrad();
    for (let i = 0; i < n; i++) gx[i] += g[i] / X[i]; // log'(x) = 1/x
  });
}

export function sqrt(x) {
  const X = x.data, n = X.length, out = newData(n);
  for (let i = 0; i < n; i++) out[i] = Math.sqrt(X[i]);
  return makeOp('sqrt', out, x.shape.slice(), [x], (o) => () => {
    const g = o.grad, gx = x.ensureGrad();
    for (let i = 0; i < n; i++) gx[i] += (g[i] * 0.5) / out[i]; // sqrt'(x) = 1/(2 sqrt(x))
  });
}

export function tanh(x) {
  const X = x.data, n = X.length, out = newData(n);
  for (let i = 0; i < n; i++) out[i] = Math.tanh(X[i]);
  return makeOp('tanh', out, x.shape.slice(), [x], (o) => () => {
    const g = o.grad, gx = x.ensureGrad();
    for (let i = 0; i < n; i++) gx[i] += g[i] * (1 - out[i] * out[i]); // tanh' = 1 - tanh^2
  });
}

export function relu(x) {
  const X = x.data, n = X.length, out = newData(n);
  for (let i = 0; i < n; i++) out[i] = X[i] > 0 ? X[i] : 0;
  return makeOp('relu', out, x.shape.slice(), [x], (o) => () => {
    const g = o.grad, gx = x.ensureGrad();
    for (let i = 0; i < n; i++) if (X[i] > 0) gx[i] += g[i]; // slope 1 above 0, else 0
  });
}

const GELU_C = Math.sqrt(2 / Math.PI);

/** GELU, tanh approximation: 0.5 x (1 + tanh(c (x + 0.044715 x^3))). */
export function gelu(x) {
  const X = x.data, n = X.length, out = newData(n);
  for (let i = 0; i < n; i++) {
    const v = X[i];
    out[i] = 0.5 * v * (1 + Math.tanh(GELU_C * (v + 0.044715 * v * v * v)));
  }
  return makeOp('gelu', out, x.shape.slice(), [x], (o) => () => {
    // With u = c (x + 0.044715 x^3) and t = tanh(u):
    //   y = 0.5 x (1 + t)
    //   dy/dx = 0.5 (1 + t) + 0.5 x (1 - t^2) c (1 + 3 * 0.044715 x^2)
    const g = o.grad, gx = x.ensureGrad();
    for (let i = 0; i < n; i++) {
      const v = X[i];
      const t = Math.tanh(GELU_C * (v + 0.044715 * v * v * v));
      const dudx = GELU_C * (1 + 3 * 0.044715 * v * v);
      gx[i] += g[i] * (0.5 * (1 + t) + 0.5 * v * (1 - t * t) * dudx);
    }
  });
}

/** SiLU (also called swish): x * sigmoid(x). The gate inside SwiGLU. */
export function silu(x) {
  const X = x.data, n = X.length, out = newData(n);
  for (let i = 0; i < n; i++) out[i] = X[i] / (1 + Math.exp(-X[i]));
  return makeOp('silu', out, x.shape.slice(), [x], (o) => () => {
    // y = x s with s = sigmoid(x), s' = s (1 - s), so dy/dx = s + x s (1 - s).
    const g = o.grad, gx = x.ensureGrad();
    for (let i = 0; i < n; i++) {
      const s = 1 / (1 + Math.exp(-X[i]));
      gx[i] += g[i] * (s + X[i] * s * (1 - s));
    }
  });
}

// ===========================================================================
// Softmax family (over the last dimension)
// ===========================================================================

/** Softmax of one row held in src[off .. off+n-1], written to dst. */
function softmaxRow(src, dst, off, n) {
  let max = -Infinity;
  for (let j = 0; j < n; j++) if (src[off + j] > max) max = src[off + j];
  if (max === -Infinity) { // every entry is masked: no probability anywhere
    for (let j = 0; j < n; j++) dst[off + j] = 0;
    return;
  }
  let total = 0;
  for (let j = 0; j < n; j++) {
    const e = Math.exp(src[off + j] - max); // subtracting the max avoids overflow
    dst[off + j] = e;
    total += e;
  }
  for (let j = 0; j < n; j++) dst[off + j] /= total;
}

export function softmax(x) {
  const n = x.shape[x.shape.length - 1];
  const rows = x.size / n;
  const out = newData(x.size);
  for (let r = 0; r < rows; r++) softmaxRow(x.data, out, r * n, n);
  return makeOp('softmax', out, x.shape.slice(), [x], (o) => () => {
    // y_i = e^{x_i} / sum_j e^{x_j}  gives  dx_i = y_i (g_i - sum_j g_j y_j).
    const g = o.grad, gx = x.ensureGrad();
    for (let r = 0; r < rows; r++) {
      const off = r * n;
      let dot = 0;
      for (let j = 0; j < n; j++) dot += g[off + j] * out[off + j];
      for (let j = 0; j < n; j++) gx[off + j] += out[off + j] * (g[off + j] - dot);
    }
  });
}

export function logSoftmax(x) {
  const n = x.shape[x.shape.length - 1];
  const rows = x.size / n;
  const out = newData(x.size);
  for (let r = 0; r < rows; r++) {
    const off = r * n;
    let max = -Infinity;
    for (let j = 0; j < n; j++) if (x.data[off + j] > max) max = x.data[off + j];
    let total = 0;
    for (let j = 0; j < n; j++) total += Math.exp(x.data[off + j] - max);
    const logTotal = Math.log(total) + max; // log of sum_j e^{x_j}
    for (let j = 0; j < n; j++) out[off + j] = x.data[off + j] - logTotal;
  }
  return makeOp('logSoftmax', out, x.shape.slice(), [x], (o) => () => {
    // y_i = x_i - logsumexp(x) gives dx_i = g_i - softmax_i * sum_j g_j.
    const g = o.grad, gx = x.ensureGrad();
    for (let r = 0; r < rows; r++) {
      const off = r * n;
      let gsum = 0;
      for (let j = 0; j < n; j++) gsum += g[off + j];
      for (let j = 0; j < n; j++) gx[off + j] += g[off + j] - Math.exp(out[off + j]) * gsum;
    }
  });
}

/**
 * Causal mask: set scores[..., i, j] to -Infinity when key j is in the future
 * of query i. scores has shape [..., Tq, Tk]. The queries are the LAST Tq
 * positions of the Tk keys, so query i sits at position (Tk - Tq + i). With a
 * KV cache that makes Tq small and Tk large, and it still masks correctly.
 * Pass `offset` to override Tk - Tq.
 */
export function causalMask(scores, offset) {
  const nd = scores.shape.length;
  const tq = scores.shape[nd - 2], tk = scores.shape[nd - 1];
  const shift = offset === undefined ? tk - tq : offset;
  const planes = scores.size / (tq * tk);
  const out = newData(scores.size);
  for (let p = 0; p < planes; p++) {
    for (let i = 0; i < tq; i++) {
      const row = (p * tq + i) * tk;
      for (let j = 0; j < tk; j++) out[row + j] = j > i + shift ? -Infinity : scores.data[row + j];
    }
  }
  return makeOp('causalMask', out, scores.shape.slice(), [scores], (o) => () => {
    // Visible positions pass the gradient through; masked ones are constants.
    const gx = scores.ensureGrad();
    for (let p = 0; p < planes; p++) {
      for (let i = 0; i < tq; i++) {
        const row = (p * tq + i) * tk;
        for (let j = 0; j <= Math.min(tk - 1, i + shift); j++) gx[row + j] += o.grad[row + j];
      }
    }
  }, { offset: shift });
}

// ===========================================================================
// Lookup, normalisation, positions, attention helpers
// ===========================================================================

/**
 * Pick rows of `weight` [V, D]. ids is an Int32Array; idsShape is the shape of
 * the id grid (default: a flat list). Output shape is [...idsShape, D].
 */
export function embedding(weight, ids, idsShape) {
  const dim = weight.shape[1];
  const shape = idsShape ? idsShape.slice() : [ids.length];
  if (sizeOf(shape) !== ids.length) throw new Error('embedding: ids do not fit idsShape');
  const out = newData(ids.length * dim);
  for (let i = 0; i < ids.length; i++) {
    const row = ids[i];
    if (row < 0 || row >= weight.shape[0]) throw new Error(`embedding: id ${row} is outside 0..${weight.shape[0] - 1}`);
    for (let d = 0; d < dim; d++) out[i * dim + d] = weight.data[row * dim + d];
  }
  // While recording, the token ids appear on the tape as an 'input' node so
  // the graph view can draw them. They never need a gradient.
  const inputs = [weight];
  if (isRecording()) {
    const idData = newData(ids.length);
    idData.set(ids);
    inputs.push(new Tensor(idData, shape, { op: 'input' }));
  }
  return makeOp('embedding', out, [...shape, dim], inputs, (o) => () => {
    // Each output row is a copy of one weight row, so its gradient is added
    // back to that row. A token used twice adds twice.
    const gw = weight.ensureGrad();
    for (let i = 0; i < ids.length; i++) {
      for (let d = 0; d < dim; d++) gw[ids[i] * dim + d] += o.grad[i * dim + d];
    }
  }, { ids });
}

/** RMSNorm: y = x / sqrt(mean(x^2) + eps) * weight, per row of the last dim. */
export function rmsnorm(x, weight, eps = 1e-5) {
  const n = x.shape[x.shape.length - 1];
  const rows = x.size / n;
  const out = newData(x.size);
  const invRms = newData(rows); // kept for the backward pass
  for (let r = 0; r < rows; r++) {
    const off = r * n;
    let sq = 0;
    for (let j = 0; j < n; j++) sq += x.data[off + j] * x.data[off + j];
    const inv = 1 / Math.sqrt(sq / n + eps);
    invRms[r] = inv;
    for (let j = 0; j < n; j++) out[off + j] = x.data[off + j] * inv * weight.data[j];
  }
  return makeOp('rmsnorm', out, x.shape.slice(), [x, weight], (o) => () => {
    // Let xhat = x * inv. Then y = xhat * w. With dxhat = g * w:
    //   dw  = sum over rows of g * xhat
    //   dx  = inv * (dxhat - xhat * mean(dxhat * xhat))
    // (the second term comes from inv itself depending on x).
    const g = o.grad;
    const gx = x.requiresGrad ? x.ensureGrad() : null;
    const gw = weight.requiresGrad ? weight.ensureGrad() : null;
    for (let r = 0; r < rows; r++) {
      const off = r * n, inv = invRms[r];
      let dot = 0; // sum_j dxhat_j * xhat_j
      for (let j = 0; j < n; j++) dot += g[off + j] * weight.data[j] * x.data[off + j] * inv;
      for (let j = 0; j < n; j++) {
        const xhat = x.data[off + j] * inv;
        if (gw) gw[j] += g[off + j] * xhat;
        if (gx) gx[off + j] += inv * (g[off + j] * weight.data[j] - xhat * (dot / n));
      }
    }
  }, { eps });
}

/** LayerNorm: subtract the row mean, divide by the row std, scale and shift. */
export function layernorm(x, weight, bias, eps = 1e-5) {
  const n = x.shape[x.shape.length - 1];
  const rows = x.size / n;
  const out = newData(x.size);
  const invStd = newData(rows);
  const xhat = newData(x.size); // normalised values, kept for the backward pass
  for (let r = 0; r < rows; r++) {
    const off = r * n;
    let mu = 0;
    for (let j = 0; j < n; j++) mu += x.data[off + j];
    mu /= n;
    let variance = 0;
    for (let j = 0; j < n; j++) variance += (x.data[off + j] - mu) * (x.data[off + j] - mu);
    variance /= n;
    const inv = 1 / Math.sqrt(variance + eps);
    invStd[r] = inv;
    for (let j = 0; j < n; j++) {
      const h = (x.data[off + j] - mu) * inv;
      xhat[off + j] = h;
      out[off + j] = h * weight.data[j] + bias.data[j];
    }
  }
  return makeOp('layernorm', out, x.shape.slice(), [x, weight, bias], (o) => () => {
    // y = xhat * w + b, with dxhat = g * w:
    //   dw = sum g * xhat,  db = sum g,
    //   dx = inv * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat))
    // (subtracting the mean and dividing by the std each add one correction).
    const g = o.grad;
    const gx = x.requiresGrad ? x.ensureGrad() : null;
    const gw = weight.requiresGrad ? weight.ensureGrad() : null;
    const gb = bias.requiresGrad ? bias.ensureGrad() : null;
    for (let r = 0; r < rows; r++) {
      const off = r * n, inv = invStd[r];
      let meanD = 0, meanDX = 0;
      for (let j = 0; j < n; j++) {
        const d = g[off + j] * weight.data[j];
        meanD += d;
        meanDX += d * xhat[off + j];
      }
      meanD /= n;
      meanDX /= n;
      for (let j = 0; j < n; j++) {
        const d = g[off + j] * weight.data[j];
        if (gw) gw[j] += g[off + j] * xhat[off + j];
        if (gb) gb[j] += g[off + j];
        if (gx) gx[off + j] += inv * (d - meanD - xhat[off + j] * meanDX);
      }
    }
  }, { eps });
}

/**
 * Rotary position embedding. x is [B, H, T, D] (D even). The pair
 * (x[2i], x[2i+1]) of the vector at position p is rotated by the angle
 * p * base^(-2i/D). positions[t] is the position of time step t.
 */
export function rope(x, positions, base = 10000) {
  const [B, H, T, D] = x.shape;
  if (D % 2 !== 0) throw new Error('rope: head size must be even');
  if (positions.length !== T) throw new Error('rope: need one position per time step');
  const half = D / 2;
  const cos = new Float64Array(T * half), sin = new Float64Array(T * half);
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < half; i++) {
      const angle = positions[t] * Math.pow(base, (-2 * i) / D);
      cos[t * half + i] = Math.cos(angle);
      sin[t * half + i] = Math.sin(angle);
    }
  }
  const out = newData(x.size);
  for (let bh = 0; bh < B * H; bh++) {
    for (let t = 0; t < T; t++) {
      const off = (bh * T + t) * D;
      for (let i = 0; i < half; i++) {
        const c = cos[t * half + i], s = sin[t * half + i];
        const x0 = x.data[off + 2 * i], x1 = x.data[off + 2 * i + 1];
        out[off + 2 * i] = x0 * c - x1 * s;
        out[off + 2 * i + 1] = x0 * s + x1 * c;
      }
    }
  }
  return makeOp('rope', out, x.shape.slice(), [x], (o) => () => {
    // A rotation matrix R has inverse R^T, so the gradient is rotated back by
    // the same angle in the opposite direction.
    const g = o.grad, gx = x.ensureGrad();
    for (let bh = 0; bh < B * H; bh++) {
      for (let t = 0; t < T; t++) {
        const off = (bh * T + t) * D;
        for (let i = 0; i < half; i++) {
          const c = cos[t * half + i], s = sin[t * half + i];
          const g0 = g[off + 2 * i], g1 = g[off + 2 * i + 1];
          gx[off + 2 * i] += g0 * c + g1 * s;
          gx[off + 2 * i + 1] += -g0 * s + g1 * c;
        }
      }
    }
  }, { positions: Array.from(positions), base });
}

/**
 * Grouped-query attention helper. x is [B, Hkv, T, D]; every key/value head is
 * repeated nRep times in a row, giving [B, Hkv * nRep, T, D]. Query head h
 * then uses key/value head floor(h / nRep).
 */
export function repeatKV(x, nRep) {
  const [B, Hkv, T, D] = x.shape;
  const block = T * D;
  const out = newData(B * Hkv * nRep * block);
  for (let b = 0; b < B; b++) {
    for (let h = 0; h < Hkv; h++) {
      const from = (b * Hkv + h) * block;
      for (let r = 0; r < nRep; r++) {
        const to = ((b * Hkv + h) * nRep + r) * block;
        for (let i = 0; i < block; i++) out[to + i] = x.data[from + i];
      }
    }
  }
  return makeOp('repeatKV', out, [B, Hkv * nRep, T, D], [x], (o) => () => {
    // One input head feeds nRep outputs, so its gradient is their sum.
    const gx = x.ensureGrad();
    for (let b = 0; b < B; b++) {
      for (let h = 0; h < Hkv; h++) {
        const to = (b * Hkv + h) * block;
        for (let r = 0; r < nRep; r++) {
          const from = ((b * Hkv + h) * nRep + r) * block;
          for (let i = 0; i < block; i++) gx[to + i] += o.grad[from + i];
        }
      }
    }
  }, { nRep });
}

// ===========================================================================
// Loss
// ===========================================================================

/**
 * Mean negative log-likelihood of the target classes. logits is [..., V];
 * targets has one id per row. mask (optional, one 0/1 per row) removes rows
 * from the average: the result is sum(mask * loss) / sum(mask).
 */
export function crossEntropy(logits, targets, mask) {
  const V = logits.shape[logits.shape.length - 1];
  const rows = logits.size / V;
  if (targets.length !== rows) throw new Error(`crossEntropy: ${rows} rows but ${targets.length} targets`);
  for (let r = 0; r < rows; r++) {
    if (!(targets[r] >= 0 && targets[r] < V) || !Number.isInteger(targets[r])) {
      throw new Error(`crossEntropy: target ${targets[r]} at row ${r} is outside 0..${V - 1}`);
    }
  }
  const probs = newData(logits.size); // softmax of every row, kept for backward
  let total = 0, count = 0;
  for (let r = 0; r < rows; r++) {
    const weight = mask ? mask[r] : 1;
    softmaxRow(logits.data, probs, r * V, V);
    if (weight === 0) continue;
    // -log p(target) = logsumexp(logits) - logit[target]. Written this way (not
    // as -log of the stored probability) so a tiny probability cannot become
    // log(0) = -Infinity.
    const off = r * V;
    let max = -Infinity;
    for (let j = 0; j < V; j++) if (logits.data[off + j] > max) max = logits.data[off + j];
    let expSum = 0;
    for (let j = 0; j < V; j++) expSum += Math.exp(logits.data[off + j] - max);
    total += weight * (max + Math.log(expSum) - logits.data[off + targets[r]]);
    count += weight;
  }
  const divisor = count > 0 ? count : 1;
  const out = newData(1);
  out[0] = total / divisor;
  return makeOp('crossEntropy', out, [], [logits], (o) => () => {
    // For one row, d(-log p_t)/d logit_j = p_j - [j == t]. Each row is
    // weighted by mask / count, then multiplied by the incoming gradient.
    const gl = logits.ensureGrad();
    const upstream = o.grad[0] / divisor;
    for (let r = 0; r < rows; r++) {
      const weight = mask ? mask[r] : 1;
      if (weight === 0) continue;
      const off = r * V;
      for (let j = 0; j < V; j++) gl[off + j] += upstream * weight * (probs[off + j] - (j === targets[r] ? 1 : 0));
    }
  }, { targets, mask: mask || null });
}

// ===========================================================================
// Non-differentiable helpers
// ===========================================================================

/**
 * Online softmax (the trick behind FlashAttention). One pass keeps a running
 * maximum m and a running sum l = sum exp(x_j - m). When a new maximum
 * appears, the old sum is rescaled by exp(m_old - m_new). The result equals
 * the ordinary softmax, but it never needs the whole row at once to get the
 * max and the sum.
 */
export function onlineSoftmax(values) {
  let m = -Infinity, l = 0;
  for (let j = 0; j < values.length; j++) {
    const mNew = values[j] > m ? values[j] : m;
    if (mNew === -Infinity) continue; // nothing but -Infinity so far (masked): exp(-Inf - -Inf) would be NaN
    l = l * Math.exp(m - mNew) + Math.exp(values[j] - mNew);
    m = mNew;
  }
  const out = new values.constructor(values.length);
  if (m === -Infinity) return out; // every entry masked: all zeros, like softmax
  for (let j = 0; j < values.length; j++) out[j] = Math.exp(values[j] - m) / l;
  return out;
}

/**
 * Same computation, but reports the running (max, sum) after each element so
 * a widget can show the rescaling steps.
 */
export function onlineSoftmaxSteps(values) {
  const steps = [];
  let m = -Infinity, l = 0;
  for (let j = 0; j < values.length; j++) {
    const mNew = values[j] > m ? values[j] : m;
    if (mNew === -Infinity) { steps.push({ index: j, value: values[j], max: m, sum: 0, rescale: 1 }); continue; }
    const rescale = Math.exp(m - mNew);
    l = l * rescale + Math.exp(values[j] - mNew);
    m = mNew;
    steps.push({ index: j, value: values[j], max: m, sum: l, rescale });
  }
  return steps;
}

// Round a number to a floating-point format with `mantissaBits` stored
// fraction bits, a smallest normal exponent minExp and a largest finite value
// maxFinite. Ties go to the even neighbour, as the hardware does. Numbers
// below the smallest normal become "subnormal": a fixed spacing, no more
// precision bits.
function roundToFormat(x, mantissaBits, minExp, maxFinite) {
  if (!Number.isFinite(x) || x === 0) return x;
  const a = Math.abs(x);
  let e = Math.floor(Math.log2(a)); // a is in [2^e, 2^(e+1))
  if (Math.pow(2, e) > a) e--; // guard against log2 rounding
  else if (Math.pow(2, e + 1) <= a) e++;
  if (e < minExp) e = minExp; // subnormal range: spacing stays at 2^(minExp - mantissaBits)
  const spacing = Math.pow(2, e - mantissaBits);
  const scaled = a / spacing; // exact: only the exponent changes
  const floor = Math.floor(scaled);
  const rest = scaled - floor;
  let rounded = floor;
  if (rest > 0.5 || (rest === 0.5 && floor % 2 === 1)) rounded = floor + 1;
  const result = rounded * spacing;
  if (result > maxFinite) return x < 0 ? -Infinity : Infinity;
  return x < 0 ? -result : result;
}

function applyRounding(x, roundOne) {
  if (typeof x === 'number') return roundOne(x);
  const out = new x.constructor(x.length);
  for (let i = 0; i < x.length; i++) out[i] = roundOne(x[i]);
  return out;
}

const roundFp16One = (v) => roundToFormat(v, 10, -14, 65504);
const roundBf16One = (v) => roundToFormat(v, 7, -126, 3.3895313892515355e38);

/** Nearest IEEE half-precision (fp16: 10 fraction bits, max 65504) value. */
export function roundToFp16(x) {
  return applyRounding(x, roundFp16One);
}

/** Nearest bfloat16 (7 fraction bits, same exponent range as float32). */
export function roundToBf16(x) {
  return applyRounding(x, roundBf16One);
}
