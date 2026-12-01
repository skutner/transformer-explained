// One real update of the toy model (chapter 11). DOM-free: the page and the Node tests share it.
//
// A ToyTrainer holds the model and an engine AdamW. For the page we run `earlier` ordinary steps (forward, backward,
// optional clipping, AdamW step), then one more step that we take apart: the weights before, the gradient, the
// moments m and v AdamW keeps, the step and the weights after. Everything comes from the engine's own objects; the
// only arithmetic here is the part of the formula that the engine does not store (the bias-corrected moments, which
// are m and v divided by a number), and the self-check compares that with the engine's result.

import { ToyTrainer, TOY_DEFAULTS } from '../../model/toy-model.js';
import { clipGradNorm } from '../../engine/index.js';

export const TOY = Object.freeze({ lr: TOY_DEFAULTS.lr, weightDecay: TOY_DEFAULTS.weightDecay });

/** Length of the gradient of all parameters taken together. */
export function globalNorm(params) {
  let s = 0;
  for (const { tensor } of params) if (tensor.grad) for (let i = 0; i < tensor.grad.length; i++) s += tensor.grad[i] * tensor.grad[i];
  return Math.sqrt(s);
}

const perTensorNorm = (tensor) => {
  let s = 0;
  for (let i = 0; i < tensor.grad.length; i++) s += tensor.grad[i] * tensor.grad[i];
  return Math.sqrt(s);
};

/** One ordinary training step on the trainer's model with the engine's AdamW; clipNorm null means no clipping. Returns the loss. */
function ordinaryStep(trainer, clipNorm) {
  const { loss } = trainer.forward();
  trainer.model.zeroGrad();
  loss.backward();
  const params = trainer.model.parameters();
  if (clipNorm != null) clipGradNorm(params, clipNorm);
  trainer.optimizer.step(params);
  return loss.item();
}

/**
 * @param {{ lr?: number, weightDecay?: number, earlier?: number, clipNorm?: number|null, example?: string }} o
 * `earlier` ordinary steps come first (with the same clipping), then the step that is taken apart.
 * @returns the record described at the top of this file; `tensors` has one entry per parameter, in model order.
 */
export function inspectUpdate({ lr = TOY.lr, weightDecay = TOY.weightDecay, earlier = 0, clipNorm = null, example } = {}) {
  const trainer = new ToyTrainer({ lr, weightDecay, ...(example ? { example } : {}) });
  for (let i = 0; i < earlier; i++) ordinaryStep(trainer, clipNorm);
  const params = trainer.model.parameters();
  const { loss } = trainer.forward();
  trainer.model.zeroGrad();
  loss.backward();
  const rawGrads = params.map(({ tensor }) => Float64Array.from(tensor.grad));
  const normBefore = globalNorm(params);
  const rawNorms = params.map(({ tensor }) => perTensorNorm(tensor));
  let returnedNorm = normBefore;
  if (clipNorm != null) returnedNorm = clipGradNorm(params, clipNorm);
  const normAfter = globalNorm(params);
  const opt = trainer.optimizer;
  const before = params.map(({ tensor }) => Float64Array.from(tensor.data));
  const grads = params.map(({ tensor }) => Float64Array.from(tensor.grad));
  const gradNorms = params.map(({ tensor }) => perTensorNorm(tensor));
  const decayed = params.map(({ name, tensor }) => opt.decayFilter(name, tensor));
  // the running averages as they were before this step (all zero when the parameter has not been updated yet)
  const old = params.map(({ tensor }) => {
    const st = opt.state.get(tensor);
    return st ? { m: Float64Array.from(st.m), v: Float64Array.from(st.v), t: st.t } : { m: new Float64Array(tensor.data.length), v: new Float64Array(tensor.data.length), t: 0 };
  });
  opt.step(params);
  const { betas, eps } = opt;
  const tensors = params.map(({ name, tensor }, i) => {
    const st = opt.state.get(tensor);
    const t = st.t;
    const c1 = 1 - Math.pow(betas[0], t), c2 = 1 - Math.pow(betas[1], t);
    const n = tensor.data.length;
    const m = Float64Array.from(st.m), v = Float64Array.from(st.v);
    const mhat = new Float64Array(n), vhat = new Float64Array(n), step = new Float64Array(n), decay = new Float64Array(n);
    const after = Float64Array.from(tensor.data);
    let gap = 0;
    for (let k = 0; k < n; k++) {
      mhat[k] = m[k] / c1;
      vhat[k] = v[k] / c2;
      step[k] = (opt.lr * mhat[k]) / (Math.sqrt(vhat[k]) + eps);
      decay[k] = decayed[i] ? opt.lr * opt.weightDecay * before[i][k] : 0;
      gap = Math.max(gap, Math.abs(before[i][k] - decay[k] - step[k] - after[k]));
    }
    return {
      name, shape: tensor.shape.slice(), decayed: decayed[i], t,
      before: before[i], rawGrad: rawGrads[i], grad: grads[i], m0: old[i].m, v0: old[i].v, m, v, mhat, vhat, step, decay, after, gap,
      rawNorm: rawNorms[i], gradNorm: gradNorms[i],
    };
  });
  return {
    loss: loss.item(), lr: opt.lr, weightDecay: opt.weightDecay, betas: betas.slice(), eps, earlier, clipNorm,
    normBefore, normAfter, returnedNorm, scale: normBefore > 0 && clipNorm != null && normBefore > clipNorm ? clipNorm / (normBefore + 1e-6) : 1,
    clipped: clipNorm != null && normBefore > clipNorm,
    tensors,
  };
}

/** The largest change any weight gets from a step: |after - before| for AdamW, |lr * g| for plain gradient descent. */
export function largestChange(rec) {
  let adamw = 0, sgd = 0;
  for (const t of rec.tensors) {
    for (let k = 0; k < t.before.length; k++) {
      adamw = Math.max(adamw, Math.abs(t.after[k] - t.before[k]));
      sgd = Math.max(sgd, Math.abs(rec.lr * t.grad[k]));
    }
  }
  return { adamw, sgd };
}
