// The race: SGD, momentum, Adam and AdamW, each given the same start on one surface. DOM-free.
//
// Every runner is the ENGINE's own optimizer class working on a 2-number tensor (the position). One step is:
// compute the exact gradient of the surface, put it in tensor.grad, call optimizer.step([tensor]). Nothing about
// the update rule is written here. (handStep below writes the rules out again, independently, for the self-check.)

import { SGD, Adam, AdamW, Tensor } from '../../engine/index.js';

export const KINDS = ['sgd', 'momentum', 'adam', 'adamw'];

/** Settings of the race: two learning rates (the units differ, see the page), momentum, Adam's betas and the decay of AdamW. */
export const DEFAULT_SETTINGS = Object.freeze({ lrSgd: 0.04, lrAdam: 0.15, momentum: 0.9, beta1: 0.9, beta2: 0.999, weightDecay: 0.1, eps: 1e-8 });

const DIVERGED_FACTOR = 1e6; // stop a runner whose position leaves this many domain widths, or whose loss is not finite

function makeOptimizer(kind, s) {
  switch (kind) {
    case 'sgd': return new SGD({ lr: s.lrSgd, momentum: 0 });
    case 'momentum': return new SGD({ lr: s.lrSgd, momentum: s.momentum });
    case 'adam': return new Adam({ lr: s.lrAdam, betas: [s.beta1, s.beta2], eps: s.eps });
    // decayFilter: the engine's default skips tensors with fewer than 2 dimensions (a position has 1), so say "decay everything"
    case 'adamw': return new AdamW({ lr: s.lrAdam, betas: [s.beta1, s.beta2], eps: s.eps, weightDecay: s.weightDecay, decayFilter: () => true });
    default: throw new Error(`unknown optimizer ${kind}`);
  }
}

export class Race {
  /** @param surface one of SURFACES  @param {[number, number]} start  @param settings see DEFAULT_SETTINGS */
  constructor(surface, start, settings = {}) {
    this.surface = surface;
    this.settings = { ...DEFAULT_SETTINGS, ...settings };
    this.reset(start);
  }

  reset(start = this.start) {
    this.start = [start[0], start[1]];
    this.stepCount = 0;
    this.runners = KINDS.map((kind) => ({
      kind,
      tensor: new Tensor(Float64Array.from(this.start), [2], { requiresGrad: true }),
      opt: makeOptimizer(kind, this.settings),
      path: [this.start.slice()],
      loss: [this.surface.f(this.start[0], this.start[1])],
      divergedAt: null,
    }));
  }

  /** Change settings (learning rates, betas, decay). The optimizers keep their state (m, v, velocity), so the path bends from here. */
  setSettings(patch) {
    Object.assign(this.settings, patch);
    for (const r of this.runners) {
      const o = r.opt, s = this.settings;
      if (r.kind === 'sgd' || r.kind === 'momentum') { o.lr = s.lrSgd; if (r.kind === 'momentum') o.momentum = s.momentum; }
      else { o.lr = s.lrAdam; o.betas = [s.beta1, s.beta2]; if (r.kind === 'adamw') o.weightDecay = s.weightDecay; }
    }
  }

  /** One step for every runner that has not diverged. */
  step() {
    const { surface } = this;
    const [xa, xb] = surface.domain.x, [ya, yb] = surface.domain.y;
    const limit = DIVERGED_FACTOR * Math.max(xb - xa, yb - ya);
    this.stepCount++;
    for (const r of this.runners) {
      if (r.divergedAt !== null) continue;
      const [x, y] = r.tensor.data;
      r.tensor.grad = Float64Array.from(surface.grad(x, y));
      r.opt.step([r.tensor]);
      const nx = r.tensor.data[0], ny = r.tensor.data[1];
      const f = surface.f(nx, ny);
      if (!Number.isFinite(f) || Math.abs(nx) > limit || Math.abs(ny) > limit) {
        r.divergedAt = this.stepCount;
        continue; // the last finite position stays the end of the path
      }
      r.path.push([nx, ny]);
      r.loss.push(f);
    }
  }

  run(n) { for (let i = 0; i < n; i++) this.step(); }

  get running() { return this.runners.some((r) => r.divergedAt === null); }
}

/**
 * The update rules written out again from scratch (no engine code), one step at a time, for the self-check.
 * state: { x, y, m: [..], v: [..], vel: [..], t } for the kind; returns the new position.
 */
export function handStep(kind, st, grad, s) {
  const pos = [st.x, st.y];
  st.t = (st.t || 0) + 1;
  st.m = st.m || [0, 0]; st.v = st.v || [0, 0]; st.vel = st.vel || [0, 0];
  const out = [0, 0];
  for (let i = 0; i < 2; i++) {
    const g = grad[i];
    if (kind === 'sgd') out[i] = pos[i] - s.lrSgd * g; // theta <- theta - lr g
    else if (kind === 'momentum') {
      st.vel[i] = s.momentum * st.vel[i] + g; // v <- mu v + g
      out[i] = pos[i] - s.lrSgd * st.vel[i]; // theta <- theta - lr v
    } else {
      st.m[i] = s.beta1 * st.m[i] + (1 - s.beta1) * g;
      st.v[i] = s.beta2 * st.v[i] + (1 - s.beta2) * g * g;
      const mhat = st.m[i] / (1 - s.beta1 ** st.t);
      const vhat = st.v[i] / (1 - s.beta2 ** st.t);
      const decay = kind === 'adamw' ? s.lrAdam * s.weightDecay * pos[i] : 0; // decoupled: not through the gradient
      out[i] = pos[i] - decay - (s.lrAdam * mhat) / (Math.sqrt(vhat) + s.eps);
    }
  }
  st.x = out[0]; st.y = out[1];
  return out;
}

/** Largest gap between the engine's runners and the hand-written rules over n steps from the race's start. */
export function compareWithHand(surface, start, settings, n) {
  const race = new Race(surface, start, settings);
  const states = Object.fromEntries(KINDS.map((k) => [k, { x: start[0], y: start[1] }]));
  const gaps = {};
  KINDS.forEach((k) => { gaps[k] = 0; });
  for (let i = 0; i < n; i++) {
    race.step();
    for (const r of race.runners) {
      if (r.divergedAt !== null) continue;
      const st = states[r.kind];
      const g = surface.grad(st.x, st.y);
      const [hx, hy] = handStep(r.kind, st, g, race.settings);
      gaps[r.kind] = Math.max(gaps[r.kind], Math.abs(hx - r.tensor.data[0]), Math.abs(hy - r.tensor.data[1]));
    }
  }
  return gaps;
}

/** Plain gradient descent (the engine's SGD, no momentum) for n steps from start: { path, loss } with n + 1 entries each. */
export function sgdRun(surface, start, lr, n) {
  const p = new Tensor(Float64Array.from(start), [2], { requiresGrad: true });
  const opt = new SGD({ lr, momentum: 0 });
  const path = [start.slice()];
  const loss = [surface.f(start[0], start[1])];
  for (let i = 0; i < n; i++) {
    p.grad = Float64Array.from(surface.grad(p.data[0], p.data[1]));
    opt.step([p]);
    path.push([p.data[0], p.data[1]]);
    loss.push(surface.f(p.data[0], p.data[1]));
  }
  return { path, loss };
}
