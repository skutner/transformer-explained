// Optimizers and learning-rate schedules.
//
// step(params) takes the list from model.parameters() ({name, tensor}) or a
// plain list of Tensors, and updates every one that has a gradient.

const tensorOf = (p) => (p.tensor ? p.tensor : p);

function trainable(params) {
  return params.map(tensorOf).filter((t) => t.requiresGrad && t.grad !== null);
}

// [{name, tensor}] for the trainable parameters (name is '' for a bare Tensor).
function trainableNamed(params) {
  return params
    .map((p) => (p.tensor ? { name: p.name || '', tensor: p.tensor } : { name: '', tensor: p }))
    .filter(({ tensor }) => tensor.requiresGrad && tensor.grad !== null);
}

/** Default weight-decay rule (GPT-2 / nanoGPT): decay matrices and embeddings, not biases or norm gains. */
export function defaultDecayFilter(name, tensor) {
  return tensor.shape.length >= 2;
}

export class SGD {
  /** Plain gradient descent, optionally with momentum:  v = mu v + g;  p -= lr v. */
  constructor({ lr = 0.01, momentum = 0 } = {}) {
    this.lr = lr;
    this.momentum = momentum;
    this.state = new Map(); // tensor -> { velocity }
  }
  step(params) {
    for (const p of trainable(params)) {
      if (this.momentum === 0) {
        for (let i = 0; i < p.data.length; i++) p.data[i] -= this.lr * p.grad[i];
        continue;
      }
      let s = this.state.get(p);
      if (!s) { s = { velocity: new p.data.constructor(p.data.length) }; this.state.set(p, s); }
      for (let i = 0; i < p.data.length; i++) {
        s.velocity[i] = this.momentum * s.velocity[i] + p.grad[i];
        p.data[i] -= this.lr * s.velocity[i];
      }
    }
  }
}

export class Adam {
  /**
   * Adam keeps a running average of the gradient (m) and of its square (v):
   *   m = b1 m + (1-b1) g          v = b2 v + (1-b2) g^2
   * and steps by lr * mhat / (sqrt(vhat) + eps), where mhat = m / (1 - b1^t)
   * and vhat = v / (1 - b2^t) undo the start-up bias towards zero.
   */
  constructor({ lr = 0.001, betas = [0.9, 0.999], eps = 1e-8 } = {}) {
    this.lr = lr;
    this.betas = betas;
    this.eps = eps;
    this.weightDecay = 0;
    this.decayFilter = defaultDecayFilter;
    this.t = 0; // number of step() calls (each parameter also counts its own steps)
    this.state = new Map(); // tensor -> { m, v }
  }
  step(params) {
    this.t++;
    const [b1, b2] = this.betas;
    for (const { name, tensor: p } of trainableNamed(params)) {
      let s = this.state.get(p);
      if (!s) {
        s = { m: new p.data.constructor(p.data.length), v: new p.data.constructor(p.data.length), t: 0 };
        this.state.set(p, s);
      }
      // Each parameter counts its own steps, so one that first gets a gradient
      // late is still bias-corrected as if it were at its step 1.
      s.t++;
      const correction1 = 1 - Math.pow(b1, s.t);
      const correction2 = 1 - Math.pow(b2, s.t);
      // AdamW: shrink the weight directly (not through the gradient). With
      // weightDecay 0 this is plain Adam.
      const shrink = this.decayFilter(name, p) ? 1 - this.lr * this.weightDecay : 1;
      for (let i = 0; i < p.data.length; i++) {
        const g = p.grad[i];
        s.m[i] = b1 * s.m[i] + (1 - b1) * g;
        s.v[i] = b2 * s.v[i] + (1 - b2) * g * g;
        const mhat = s.m[i] / correction1;
        const vhat = s.v[i] / correction2;
        p.data[i] = p.data[i] * shrink - (this.lr * mhat) / (Math.sqrt(vhat) + this.eps);
      }
    }
  }
}

/**
 * Adam with decoupled weight decay (Loshchilov & Hutter). By default only
 * parameters with 2 or more dimensions (matrices and embeddings) are decayed,
 * not biases or norm gains (the GPT-2 / nanoGPT convention). Pass
 * decayFilter(name, tensor) => boolean to choose differently, for example
 * () => true to decay everything as PyTorch's AdamW does.
 */
export class AdamW extends Adam {
  constructor({ lr = 0.001, betas = [0.9, 0.999], eps = 1e-8, weightDecay = 0.01, decayFilter = defaultDecayFilter } = {}) {
    super({ lr, betas, eps });
    this.weightDecay = weightDecay;
    this.decayFilter = decayFilter;
  }
}

/**
 * Learning rate for step 0, 1, 2, ...: a linear warm-up to maxLr over
 * warmupSteps steps (the last warm-up step reaches maxLr), then cosine decay
 * from maxLr down to minLr, reached at step totalSteps and kept afterwards.
 */
export function warmupCosine({ warmupSteps, totalSteps, maxLr, minLr = 0 }) {
  return (step) => {
    if (step < warmupSteps) return (maxLr * (step + 1)) / warmupSteps;
    const span = Math.max(1, totalSteps - warmupSteps);
    const progress = Math.min(1, (step - warmupSteps) / span);
    return minLr + 0.5 * (maxLr - minLr) * (1 + Math.cos(Math.PI * progress));
  };
}

/**
 * Global-norm clipping: if the gradient of all parameters taken together has
 * length > maxNorm, scale every gradient so the length becomes maxNorm.
 * Returns the length before clipping.
 */
export function clipGradNorm(params, maxNorm) {
  const list = params.map(tensorOf).filter((t) => t.grad !== null);
  let total = 0;
  for (const p of list) for (let i = 0; i < p.grad.length; i++) total += p.grad[i] * p.grad[i];
  const norm = Math.sqrt(total);
  if (norm > maxNorm) {
    const scale = maxNorm / (norm + 1e-6);
    for (const p of list) for (let i = 0; i < p.grad.length; i++) p.grad[i] *= scale;
  }
  return norm;
}
