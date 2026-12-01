// Every number of the chapter's prose (the data-value keys of chapters/11-optimizer.html). DOM-free: the page fills
// the text with these, and the tests recompute and check them. Nothing here is typed in by hand: each value is
// something the engine computed a moment ago.

import { Adam, AdamW, Tensor, clipGradNorm, warmupCosine } from '../../engine/index.js';
import { ToyTrainer } from '../../model/toy-model.js';
import { SURFACES, VALLEY } from './surfaces.js';
import { Race, DEFAULT_SETTINGS } from './race-core.js';
import { lrCases, lrLimits, LR_STEPS, LR_FACTORS } from './lr-core.js';
import { inspectUpdate, largestChange, TOY } from './update-core.js';
import { presetSchedule, PLAYGROUND_DEFAULT } from './schedule-core.js';
import { sig } from './format.js';
import { fmtInt } from '../../ui/util.js';
import { joinList } from '../../ui/words.js';
import { DEFAULTS as TRAINER } from '../../worker/trainer.js';

export const LR_PROSE_STEPS = 40; // the step at which the prose reads the learning-rate runs
export const RACE_STATIC_STEPS = 60; // keep in step with STATIC_STEPS in race.js

const pair = (a, b, d = 3) => `(${sig(a, d)}, ${sig(b, d)})`;
const pct = (x) => `${sig(x * 100)}%`;

/**
 * How often a path crosses the floor of the valley (the line along it) and passes the minimum's place along the valley.
 * A coordinate that has shrunk to rounding noise (below 1e-6) is ignored: its sign means nothing.
 */
export function valleyCrossings(path) {
  const th = (VALLEY.angleDeg * Math.PI) / 180, c = Math.cos(th), s = Math.sin(th);
  const across = (p) => -s * p[0] + c * p[1], along = (p) => c * p[0] + s * p[1];
  const flips = (f) => path.reduce((n, p, i) => (i > 0 && Math.abs(f(p)) > 1e-6 && Math.abs(f(path[i - 1])) > 1e-6 && Math.sign(f(p)) !== Math.sign(f(path[i - 1])) ? n + 1 : n), 0);
  return { floor: flips(across), star: flips(along) };
}

let regNumbers = null; // the four numbers behind the two prose values that contain words

/** The two prose values with words in them ("0.99 (first) and 1.0 (second)"): built again, in the new language, on a language change. */
export function wordFacts({ first = 'first', second = 'second' } = {}, lang = 'en') {
  const [a0, a1, w0, w1] = regNumbers;
  return {
    'ch11-v-l2-reg': joinList([`${sig(a0, 2)} (${first})`, `${sig(a1, 2)} (${second})`], 'and', lang),
    'ch11-v-l2-w': joinList([`${sig(w0, 2)} (${first})`, `${sig(w1, 2)} (${second})`], 'and', lang),
  };
}

export function computeFacts() {
  const v = {};
  const valley = SURFACES.valley;

  // ----- the toy model's size -----
  const toy = new ToyTrainer();
  v['ch11-v-nweights'] = fmtInt(toy.model.paramCount());

  // ----- gradient descent: the first step of the race's SGD runner -----
  {
    const race = new Race(valley, valley.start, { lrSgd: valley.lrSgd, lrAdam: valley.lrAdam });
    const g = valley.grad(...valley.start);
    race.step();
    const sgd = race.runners[0];
    v['ch11-v-gd-p0'] = pair(...valley.start, 3);
    v['ch11-v-gd-f0'] = sig(valley.f(...valley.start));
    v['ch11-v-gd-g'] = pair(g[0], g[1]);
    v['ch11-v-gd-lr'] = sig(valley.lrSgd);
    v['ch11-v-gd-p1'] = pair(sgd.path[1][0], sgd.path[1][1]);
    v['ch11-v-gd-f1'] = sig(sgd.loss[1]);
  }

  // ----- the learning rate -----
  {
    const cases = lrCases(LR_STEPS);
    const { limit, best } = lrLimits();
    v['ch11-v-lr-a'] = sig(VALLEY.along);
    v['ch11-v-lr-b'] = sig(VALLEY.across);
    v['ch11-v-lr-limit'] = sig(limit);
    v['ch11-v-lr-n'] = String(LR_PROSE_STEPS);
    v['ch11-v-lr-steps'] = String(LR_STEPS);
    for (const k of ['small', 'smooth', 'big']) v[`ch11-v-lr-f-${k}`] = sig(LR_FACTORS[k]);
    v['ch11-v-lr-f0'] = sig(cases[0].loss[0]);
    for (const c of cases) {
      v[`ch11-v-lr-${c.id}`] = sig(c.lr);
      v[`ch11-v-lr-${c.id}-loss`] = sig(c.loss[LR_PROSE_STEPS]);
      v[`ch11-v-lr-${c.id}-across`] = sig(c.rates.across);
      if (c.id === 'small' || c.id === 'best') v[`ch11-v-lr-${c.id}-along`] = sig(c.rates.along); // the prose uses the factor along the valley for two of the four
    }
    void best;
  }

  // ----- momentum: two steps on the valley -----
  {
    const mu = DEFAULT_SETTINGS.momentum;
    const race = new Race(valley, valley.start, { lrSgd: valley.lrSgd, lrAdam: valley.lrAdam, momentum: mu });
    const r = race.runners[1];
    const g1 = valley.grad(...valley.start);
    race.step();
    const p1 = r.path[1];
    const g2 = valley.grad(...p1);
    race.step();
    const vel = r.opt.state.get(r.tensor).velocity;
    v['ch11-v-mom-mu'] = sig(mu);
    v['ch11-v-mom-g1'] = pair(g1[0], g1[1]);
    v['ch11-v-mom-p1'] = pair(p1[0], p1[1]);
    v['ch11-v-mom-g2'] = pair(g2[0], g2[1]);
    v['ch11-v-mom-v2'] = pair(vel[0], vel[1]);
    v['ch11-v-mom-p2'] = pair(r.path[2][0], r.path[2][1]);
  }

  // ----- Adam -----
  {
    const [b1, b2] = [0.9, 0.999];
    v['ch11-v-adam-uncorrected'] = sig((1 - b1) / Math.sqrt(1 - b2));
    const rec = inspectUpdate({ earlier: 0, clipNorm: null });
    const byName = (n) => rec.tensors.find((t) => t.name === n);
    const wte = byName('wte.weight'), q = byName('block0.attn.q.weight');
    v['ch11-v-gn-wte'] = sig(wte.rawNorm);
    v['ch11-v-gn-q'] = sig(q.rawNorm);
    v['ch11-v-gn-ratio'] = sig(wte.rawNorm / q.rawNorm, 2);
    v['ch11-v-ex-lr'] = sig(rec.lr);
    v['ch11-v-ex-g'] = sig(q.grad[0], 4);
    v['ch11-v-ex-m'] = sig(q.m[0], 4);
    v['ch11-v-ex-v'] = sig(q.v[0], 4);
    v['ch11-v-ex-mhat'] = sig(q.mhat[0], 4);
    v['ch11-v-ex-vhat'] = sig(q.vhat[0], 4);
    v['ch11-v-ex-step'] = sig(q.step[0], 4);
  }

  // ----- AdamW against L2 inside Adam: two weights starting at 1, one without a loss gradient, one with a constant one -----
  {
    const lr = 0.01, wd = 0.1, n = 30, g2 = 1;
    const mk = () => new Tensor(Float64Array.of(1, 1), [1, 2], { requiresGrad: true });
    const lossGrad = (i) => (i === 0 ? 0 : g2);
    const a = mk(), aOpt = new Adam({ lr });
    const w = mk(), wOpt = new AdamW({ lr, weightDecay: wd });
    for (let s = 0; s < n; s++) {
      a.grad = Float64Array.from([0, 1].map((i) => lossGrad(i) + wd * a.data[i])); // L2: lambda * theta joins the gradient
      aOpt.step([a]);
      w.grad = Float64Array.from([0, 1].map(lossGrad)); // AdamW: the decay is applied separately by the optimizer
      wOpt.step([w]);
    }
    v['ch11-v-l2-g2'] = sig(g2);
    v['ch11-v-l2-lr'] = sig(lr);
    v['ch11-v-l2-wd'] = sig(wd);
    v['ch11-v-l2-n'] = String(n);
    regNumbers = [a.data[0], a.data[1], w.data[0], w.data[1]];
    Object.assign(v, wordFacts());
  }

  // ----- decay per step, and the race's start -----
  {
    v['ch11-v-decay-toy'] = pct(TOY.lr * TOY.weightDecay);
    const p = presetSchedule(PLAYGROUND_DEFAULT);
    v['ch11-v-decay-gpt'] = pct(p.maxLr * TRAINER.weightDecay); // the playground's weight decay: worker/trainer.js DEFAULTS
    v['ch11-v-race-wd'] = sig(DEFAULT_SETTINGS.weightDecay);
    const race = new Race(valley, valley.start, { lrSgd: valley.lrSgd, lrAdam: valley.lrAdam });
    race.run(RACE_STATIC_STEPS);
    v['ch11-v-race-steps'] = String(RACE_STATIC_STEPS);
    v['ch11-v-race-sgd-lr'] = sig(valley.lrSgd);
    v['ch11-v-race-adam-lr'] = sig(valley.lrAdam);
    for (const r of race.runners) v[`ch11-v-race-loss-${r.kind}`] = sig(r.loss[r.loss.length - 1]);
    v['ch11-v-race-decay'] = pct(valley.lrAdam * DEFAULT_SETTINGS.weightDecay);
    const cross = valleyCrossings(race.runners[1].path);
    v['ch11-v-race-mom-floor'] = String(cross.floor);
    v['ch11-v-race-mom-star'] = String(cross.star);
  }

  // ----- the schedule of the playground's starting size -----
  {
    const p = presetSchedule(PLAYGROUND_DEFAULT);
    const f = warmupCosine(p);
    const mid = p.warmupSteps + Math.round((p.totalSteps - p.warmupSteps) / 2);
    v['ch11-v-sc-name'] = PLAYGROUND_DEFAULT;
    v['ch11-v-sc-W'] = String(p.warmupSteps);
    v['ch11-v-sc-Wm1'] = String(p.warmupSteps - 1);
    v['ch11-v-sc-T'] = String(p.totalSteps);
    v['ch11-v-sc-max'] = sig(p.maxLr);
    v['ch11-v-sc-min'] = sig(p.minLr);
    v['ch11-v-sc-mid'] = String(mid);
    v['ch11-v-sc-lr0'] = sig(f(0));
    v['ch11-v-sc-lrWm1'] = sig(f(p.warmupSteps - 1));
    v['ch11-v-sc-lrW'] = sig(f(p.warmupSteps));
    v['ch11-v-sc-lrmid'] = sig(f(mid));
    v['ch11-v-sc-lrT'] = sig(f(p.totalSteps));
  }

  // ----- clipping, at the first step of the toy model -----
  {
    const c = 1;
    const no = inspectUpdate({ earlier: 0, clipNorm: null });
    const yes = inspectUpdate({ earlier: 0, clipNorm: c });
    const a = largestChange(no), b = largestChange(yes);
    v['ch11-v-cl-norm'] = sig(yes.normBefore, 4);
    v['ch11-v-cl-c'] = sig(c);
    v['ch11-v-cl-scale'] = sig(yes.scale, 4);
    v['ch11-v-cl-after'] = sig(yes.normAfter, 4);
    v['ch11-v-cl-adamw-no'] = sig(a.adamw);
    v['ch11-v-cl-adamw-yes'] = sig(b.adamw);
    v['ch11-v-cl-sgd-no'] = sig(a.sgd);
    v['ch11-v-cl-sgd-yes'] = sig(b.sgd);
  }

  // ----- a made-up spike -----
  {
    const typical = 0.5, big = 50, c = 1, lr = 0.01, longRun = 5000, shortRun = 100, beta2 = 0.999;
    const run = (n, clip, last) => {
      const p = new Tensor(Float64Array.of(0), [1], { requiresGrad: true });
      const opt = new Adam({ lr });
      const one = (g) => { p.grad = Float64Array.of(g); if (clip != null) clipGradNorm([p], clip); opt.step([p]); };
      for (let i = 0; i < n; i++) one(typical);
      const before = p.data[0];
      one(last);
      return (before - p.data[0]) / lr;
    };
    v['ch11-v-spike-typical'] = sig(typical);
    v['ch11-v-spike-big'] = sig(big);
    v['ch11-v-spike-c'] = sig(c);
    v['ch11-v-spike-n'] = fmtInt(longRun);
    v['ch11-v-spike-steady'] = sig(run(longRun, null, typical), 3);
    v['ch11-v-spike-no'] = sig(run(longRun, null, big), 3);
    v['ch11-v-spike-yes'] = sig(run(longRun, c, big), 3);
    v['ch11-v-spike-short-n'] = String(shortRun);
    v['ch11-v-spike-short-no'] = sig(run(shortRun, null, big), 3);
    v['ch11-v-spike-short-yes'] = sig(run(shortRun, c, big), 3);
    // the weight the newest squared gradient gets in the corrected average of squares after shortRun + 1 steps, and in the long run
    v['ch11-v-spike-w'] = sig((1 - beta2) / (1 - beta2 ** (shortRun + 1)), 3);
    v['ch11-v-spike-w-long'] = sig(1 - beta2, 3);
  }
  return v;
}
