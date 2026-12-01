// Chapter 11 (The optimizer and the update): the learning-rate widget, the loss-landscape race, the schedule and the
// one-real-update widget. All of them run on the engine's own optimizers, schedule and clipping; the page fills the
// numbers of its prose from the engine too (ch11/facts.js).

import { fillValues } from '../ui/values.js';
import { t, getLang, onLangChange } from '../ui/i18n.js';
import { h } from '../ui/util.js';
import S from '../i18n/ch11.js';
import { warmupCosine, clipGradNorm, Adam } from '../engine/index.js';
import { DEFAULTS as TRAINER } from '../worker/trainer.js';
import { ToyTrainer } from '../model/toy-model.js';
import { SURFACES, SURFACE_IDS, numericGrad, valleyRates } from './ch11/surfaces.js';
import { compareWithHand, handStep, KINDS } from './ch11/race-core.js';
import { lrCases } from './ch11/lr-core.js';
import { presetSchedule, PRESET_IDS, PLAYGROUND_DEFAULT, sample, byHand } from './ch11/schedule-core.js';
import { inspectUpdate, largestChange, globalNorm } from './ch11/update-core.js';
import { computeFacts, wordFacts, LR_PROSE_STEPS, valleyCrossings } from './ch11/facts.js';
import { sig } from './ch11/format.js';
import { mountRace, LR_GRID, STATIC_STEPS } from './ch11/race.js';
import { mountLr } from './ch11/lr.js';
import { mountSchedule } from './ch11/schedule.js';
import { mountUpdate, fmt, fmtFlat } from './ch11/update.js';

const tr = (k, v) => t(S, k, v);
const hosts = {
  lr: document.querySelector('[data-widget="ch11-lr"]'),
  race: document.querySelector('[data-widget="ch11-race"]'),
  schedule: document.querySelector('[data-widget="ch11-schedule"]'),
  update: document.querySelector('[data-widget="ch11-update"]'),
};
for (const host of Object.values(hosts)) host?.classList.add('ch11-widget');

const handles = {};
let facts = null;

const errorLines = []; // the error messages on screen: written again when the language changes
onLangChange(() => { for (const line of errorLines) line.textContent = tr('ch11-error'); });

function mountAll() {
  // A widget that fails must not take the others (or the page) with it.
  const safely = (name, fn) => {
    try { return fn(); } catch (err) {
      console.error(`ch11: the ${name} widget could not start`, err);
      const line = h('p', { class: ['widget-caption', 'ch11-error'], role: 'alert', text: tr('ch11-error') });
      errorLines.push(line);
      hosts[name]?.replaceChildren(line);
      return null;
    }
  };
  if (hosts.lr) handles.lr = safely('lr', () => mountLr(hosts.lr));
  if (hosts.race) handles.race = safely('race', () => mountRace(hosts.race));
  if (hosts.schedule) handles.schedule = safely('schedule', () => mountSchedule(hosts.schedule));
  if (hosts.update) handles.update = safely('update', () => mountUpdate(hosts.update));
}

mountAll();

// The prose numbers: computed by the engine a moment after the first paint (the toy model and a few short runs).
const ready = new Promise((resolve, reject) => {
  const go = () => {
    try {
      facts = computeFacts();
      const words = (lang) => Object.assign(facts, wordFacts({ first: tr('ch11-w-first'), second: tr('ch11-w-second') }, lang), { 'ch11-v-sc-name': tr(`ch11-size-${PLAYGROUND_DEFAULT}`) });
      words(getLang()); // computeFacts builds them in English: the page may open in Romanian
      const fill = () => fillValues(document.querySelector('article'), facts, { digits: 3 });
      fill();
      onLangChange((lang) => { words(lang); fill(); });
      for (const host of Object.values(hosts)) if (host) host.dataset.ready = 'true';
      document.documentElement.dataset.ch11Ready = 'true';
      resolve(facts);
    } catch (err) {
      console.error('ch11: could not compute the numbers of the text', err);
      reject(err);
    }
  };
  (window.requestIdleCallback || ((fn) => setTimeout(fn, 30)))(go, { timeout: 400 });
});
ready.catch(() => {});

window.__ch11 = { ready, handles, get facts() { return facts; } };

// ---------------------------------------------------------------------------------------------------------------
// The self-check: the checker (and a person in the console) calls window.__check.run().
// ---------------------------------------------------------------------------------------------------------------
const nextFrame = () => new Promise((r) => requestAnimationFrame(() => r()));
const near = (a, b, tol) => Math.abs(a - b) <= tol;

window.__check = {
  async run() {
    await ready;
    const problems = [];
    const notes = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };

    // ---- 1. the surfaces: the hand-written gradients agree with finite differences ----
    let worstGrad = 0;
    for (const id of SURFACE_IDS) {
      const s = SURFACES[id];
      const [x0, x1] = s.domain.x, [y0, y1] = s.domain.y;
      for (const fx of [0.13, 0.5, 0.87]) {
        for (const fy of [0.2, 0.55, 0.9]) {
          const x = x0 + fx * (x1 - x0), y = y0 + fy * (y1 - y0);
          const g = s.grad(x, y), n = numericGrad(s, x, y);
          const err = Math.max(Math.abs(g[0] - n[0]), Math.abs(g[1] - n[1])) / Math.max(1, Math.abs(g[0]), Math.abs(g[1]));
          worstGrad = Math.max(worstGrad, err);
        }
      }
    }
    ok(worstGrad < 1e-6, `a surface gradient differs from finite differences by ${worstGrad}`);

    // ---- 2. the race follows the update formulas ----
    const race = handles.race;
    if (!race) problems.push('the race widget did not start');
    else {
      // 2a. the engine's optimizers against the formulas written out again, 150 steps on every surface
      let worstHand = 0;
      for (const id of SURFACE_IDS) {
        const s = SURFACES[id];
        const gaps = compareWithHand(s, s.start, { lrSgd: s.lrSgd, lrAdam: s.lrAdam }, 150);
        worstHand = Math.max(worstHand, ...Object.values(gaps));
      }
      ok(worstHand < 1e-9, `engine and hand-written update rules differ by ${worstHand}`);

      // 2b. recompute the first and second step of the page's own race by hand
      race.setSurface('valley');
      race.setStart([-3, 2.5]);
      const r = race.race;
      const s = r.settings;
      const [x, y] = r.start;
      const g0 = SURFACES.valley.grad(x, y);
      r.run(2);
      const byKind = Object.fromEntries(r.runners.map((q) => [q.kind, q]));
      // SGD, step 1: theta - lr g
      const sgd1 = [x - s.lrSgd * g0[0], y - s.lrSgd * g0[1]];
      ok(near(byKind.sgd.path[1][0], sgd1[0], 1e-12) && near(byKind.sgd.path[1][1], sgd1[1], 1e-12), 'SGD step 1 is not theta - lr g');
      // Adam, step 1: theta - lr g / (|g| + eps)  (m-hat = g, v-hat = g^2)
      const adam1 = [x - (s.lrAdam * g0[0]) / (Math.abs(g0[0]) + s.eps), y - (s.lrAdam * g0[1]) / (Math.abs(g0[1]) + s.eps)];
      ok(near(byKind.adam.path[1][0], adam1[0], 1e-12) && near(byKind.adam.path[1][1], adam1[1], 1e-12), 'Adam step 1 is not theta - lr g/(|g|+eps)');
      // momentum, step 2: v2 = mu g1 + g2, theta2 = theta1 - lr v2
      const p1 = byKind.momentum.path[1], g1 = SURFACES.valley.grad(p1[0], p1[1]);
      const mom2 = [0, 1].map((i) => p1[i] - s.lrSgd * (s.momentum * g0[i] + g1[i]));
      ok(near(byKind.momentum.path[2][0], mom2[0], 1e-12) && near(byKind.momentum.path[2][1], mom2[1], 1e-12), 'momentum step 2 is not theta - lr (mu g1 + g2)');
      // Adam, step 2, by hand with m, v and the corrections at t = 2
      const a1 = byKind.adam.path[1], ga = SURFACES.valley.grad(a1[0], a1[1]);
      const adam2 = [0, 1].map((i) => {
        const m = s.beta1 * (1 - s.beta1) * g0[i] + (1 - s.beta1) * ga[i];
        const v = s.beta2 * (1 - s.beta2) * g0[i] ** 2 + (1 - s.beta2) * ga[i] ** 2;
        return a1[i] - (s.lrAdam * (m / (1 - s.beta1 ** 2))) / (Math.sqrt(v / (1 - s.beta2 ** 2)) + s.eps);
      });
      ok(near(byKind.adam.path[2][0], adam2[0], 1e-12) && near(byKind.adam.path[2][1], adam2[1], 1e-12), 'Adam step 2 differs from the hand computation');
      // AdamW, step 1: the same as Adam plus the decay lr * wd * theta, taken from the old position
      const aw1 = [0, 1].map((i) => [x, y][i] * (1 - s.lrAdam * s.weightDecay) - (s.lrAdam * g0[i]) / (Math.abs(g0[i]) + s.eps));
      ok(near(byKind.adamw.path[1][0], aw1[0], 1e-12) && near(byKind.adamw.path[1][1], aw1[1], 1e-12), 'AdamW step 1 differs from the hand computation');
      // handStep agrees too (the same formulas as a function)
      const hs = { x, y };
      ok(near(handStep('sgd', hs, g0, s)[0], sgd1[0], 1e-15), 'handStep(sgd)');

      // 2c. the page's controls, as a reader uses them: a slider moved in mid-run changes only the steps from then on
      //     (the optimizers keep what they remember); after Reset, momentum 0 puts momentum on SGD and weight decay 0 puts AdamW on Adam
      const pathGap = (a, b) => Math.max(...a.path.map((p, i) => Math.max(Math.abs(p[0] - b.path[i][0]), Math.abs(p[1] - b.path[i][1]))));
      const pick = () => Object.fromEntries(race.race.runners.map((z) => [z.kind, z]));
      race.sliders.momentum.set(0.9);
      race.sliders.decay.set(0.1);
      race.reset();
      race.step(10);
      race.sliders.momentum.set(0);
      race.sliders.decay.set(0);
      race.step(20);
      let q = pick();
      ok(pathGap(q.momentum, q.sgd) > 1e-3, 'after changing momentum to 0 in mid-run the momentum path should NOT lie on the SGD path (it keeps its velocity)');
      ok(pathGap(q.adamw, q.adam) > 1e-3, 'after changing the weight decay to 0 in mid-run AdamW should NOT lie on Adam (it keeps its earlier steps)');
      race.reset();
      race.step(30);
      q = pick();
      ok(pathGap(q.momentum, q.sgd) === 0, 'after Reset with momentum 0 the momentum path should lie on the SGD path');
      ok(pathGap(q.adamw, q.adam) === 0, 'after Reset with weight decay 0 the AdamW path should lie on the Adam path');
      race.sliders.momentum.set(0.9);
      race.sliders.decay.set(0.1);
      race.reset();
      race.step(30);
      q = pick();
      ok(pathGap(q.adamw, q.adam) > 1e-3, 'with weight decay 0.1 the AdamW path should leave the Adam path');
      // the sentence of the text about this valley at the page's settings
      race.setSurface('valley');
      {
        const cr = valleyCrossings(race.race.runners[1].path);
        ok(valleyCrossings(race.race.runners[0].path).floor === 0, 'SGD should never cross the floor of the valley at the page\'s settings');
        ok(cr.floor > 3 && cr.star >= 2, `momentum should swing across the floor and past the star a few times (floor ${cr.floor}, star ${cr.star})`);
      }

      // 2d. divergence is reported, not hidden
      const saved = race.sliders.lrSgd.get();
      race.sliders.lrSgd.set(LR_GRID.indexOf(0.15));
      race.reset();
      race.step(120);
      const sgdRunner = race.race.runners[0];
      ok(sgdRunner.divergedAt !== null, 'SGD at a learning rate above the limit should diverge');
      ok(race.statusText().includes(tr('ch11-race-diverged', { name: tr('ch11-name-sgd'), step: sgdRunner.divergedAt })) && race.tableText().includes(tr('ch11-diverged-at', { step: sgdRunner.divergedAt })), 'the page should say that SGD diverged');
      ok(race.race.runners.every((z) => z.path.every((p) => Number.isFinite(p[0]) && Number.isFinite(p[1]))), 'a path holds a non-finite position');
      race.sliders.lrSgd.set(saved);

      // 2e. every surface draws: the heat map is not blank and four paths are on top
      for (const id of SURFACE_IDS) {
        race.setSurface(id);
        const info = race.view.heatInfo;
        ok(info && info.bands >= 5 && info.width > 100, `the ${id} surface did not paint its contour bands (${JSON.stringify(info)})`);
        ok(hosts.race.querySelectorAll('.ch11-path').length === 4, `the ${id} surface should show four paths`);
        ok(Array.from(hosts.race.querySelectorAll('.ch11-path')).every((n) => (n.getAttribute('d') || '').length > 10), `the ${id} paths are empty`);
      }

      // 2f. tap to set the start; arrow keys move it
      race.setSurface('valley');
      const svgEl = hosts.race.querySelector('svg.ch11-overlay');
      const rect = svgEl.getBoundingClientRect();
      const fire = (type, x2, y2, extra = {}) => svgEl.dispatchEvent(new PointerEvent(type, { clientX: x2, clientY: y2, pointerType: 'touch', bubbles: true, isPrimary: true, pointerId: 7, ...extra }));
      const tx = rect.left + rect.width * 0.7, ty = rect.top + rect.height * 0.4;
      fire('pointerdown', tx, ty); fire('pointerup', tx, ty);
      const [sx, sy] = race.race.start;
      const expected = race.view.fromClient(tx, ty);
      ok(near(sx, expected[0], 1e-9) && near(sy, expected[1], 1e-9) && race.race.stepCount === 0, 'a tap did not set the start and reset the run');
      const wrap = hosts.race.querySelector('.ch11-stage-wrap');
      wrap.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
      ok(race.race.start[0] > sx, 'the right arrow key did not move the start');
      race.setSurface('valley');
    }

    // ---- 3. the learning-rate widget ----
    {
      const cases = lrCases(80);
      const byId = Object.fromEntries(cases.map((c) => [c.id, c]));
      // the factors per step, measured on the engine's own paths: the coordinate across the valley is multiplied by (1 - lr b) each step
      const th = (-28 * Math.PI) / 180, cs = Math.cos(th), sn = Math.sin(th);
      const across = (p) => -sn * p[0] + cs * p[1];
      const along = (p) => cs * p[0] + sn * p[1];
      let worst = 0;
      for (const c of cases) {
        for (let k = 0; k < 20; k++) {
          // once a coordinate is down to rounding noise its ratio means nothing, so only compare while it is well above that
          if (Math.abs(across(c.path[k])) > 1e-5) worst = Math.max(worst, Math.abs(across(c.path[k + 1]) / across(c.path[k]) - c.rates.across));
          if (Math.abs(along(c.path[k])) > 1e-5) worst = Math.max(worst, Math.abs(along(c.path[k + 1]) / along(c.path[k]) - c.rates.along));
        }
      }
      ok(worst < 1e-8, `the measured step factors differ from 1 - lr * curvature by ${worst}`);
      const lossAt = (c, n) => c.loss[n];
      ok(lossAt(byId.best, LR_PROSE_STEPS) < lossAt(byId.smooth, LR_PROSE_STEPS) && lossAt(byId.smooth, LR_PROSE_STEPS) < lossAt(byId.small, LR_PROSE_STEPS), 'the prose says best < smooth < small after 40 steps');
      ok(lossAt(byId.small, LR_PROSE_STEPS) < lossAt(byId.small, 0), 'the too-small rate should still lower the loss slowly');
      ok(lossAt(byId.big, LR_PROSE_STEPS) > 1e3 * lossAt(byId.big, 0), 'the too-big rate should diverge');
      ok(byId.best.rates.across < 0 && byId.big.rates.across < -1 && byId.smooth.rates.across > 0, 'the zig-zag signs are not the ones the prose describes');
      ok(byId.best.path.slice(0, 21).every((p, i, a) => i === 0 || Math.abs(across(p)) < Math.abs(across(a[i - 1]))), 'at the best rate the distance across the valley should shrink every step');
      ok(byId.big.path.slice(0, 21).every((p, i, a) => i === 0 || Math.abs(across(p)) > Math.abs(across(a[i - 1]))), 'at the too-big rate the distance across the valley should grow every step');
      handles.lr?.setSteps(LR_PROSE_STEPS);
      const infos = handles.lr?.infoText() || [];
      ok(infos.length === 4 && cases.every((c, i) => infos[i].includes(sig(c.loss[LR_PROSE_STEPS]))), 'the panel texts do not show the engine losses');
      ok(hosts.lr?.querySelectorAll('.ch11-lr-panel canvas').length === 4, 'the learning-rate widget should show four panels');
      handles.lr?.setSteps(LR_PROSE_STEPS);
    }

    // ---- 4. the schedule ----
    {
      let worstSched = 0;
      for (const id of PRESET_IDS) {
        const p = presetSchedule(id);
        const f = warmupCosine(p);
        for (let s = 0; s <= p.totalSteps + 20; s += 7) worstSched = Math.max(worstSched, Math.abs(f(s) - byHand(p, s)));
        ok(near(f(0), p.maxLr / p.warmupSteps, 1e-15) && near(f(p.warmupSteps - 1), p.maxLr, 1e-15) && near(f(p.warmupSteps), p.maxLr, 1e-15), `${id}: warm-up should start at max/W and reach max at step W - 1`);
        ok(near(f(p.totalSteps), p.minLr, 1e-15) && near(f(p.totalSteps + 500), p.minLr, 1e-15), `${id}: the schedule should end at the minimum and stay there`);
        const tail = sample(p).ys.filter((_, i, a) => sample(p).xs[i] >= p.warmupSteps);
        ok(tail.every((v, i, a) => i === 0 || v <= a[i - 1] + 1e-15), `${id}: the decay should never rise`);
      }
      ok(worstSched < 1e-15, `warmupCosine differs from the written-out formula by ${worstSched}`);
      const sc = handles.schedule;
      if (!sc) problems.push('the schedule widget did not start');
      else {
        for (const id of PRESET_IDS) {
          sc.choose(id);
          const got = sc.settings(), want = presetSchedule(id);
          ok(got.warmupSteps === want.warmupSteps && got.totalSteps === want.totalSteps && got.maxLr === want.maxLr && got.minLr === want.minLr, `choosing ${id} did not give the playground's settings (${JSON.stringify(got)})`);
        }
        sc.choose(PLAYGROUND_DEFAULT);
        // the widget's curve is warmupCosine of its settings: read the dashed marker at a few steps
        const dp = presetSchedule(PLAYGROUND_DEFAULT);
        for (const step of [0, dp.warmupSteps - 1, dp.warmupSteps, Math.round(dp.totalSteps / 2), dp.totalSteps]) {
          sc.setLook(step);
          const want = warmupCosine(dp)(step);
          ok(sc.readoutText().includes(want.toPrecision(3)), `the schedule read-out at step ${step} should show ${want.toPrecision(3)} (shows: ${sc.readoutText()})`);
        }
        sc.sliders.warmup.set(0);
        ok(sc.settings().warmupSteps === 0 && near(warmupCosine(sc.settings())(0), sc.settings().maxLr, 1e-15), 'with no warm-up the first step should have the highest rate');
        sc.choose(PLAYGROUND_DEFAULT);
        ok(hosts.schedule.querySelectorAll('.ch11-ref-line').length === 1 && hosts.schedule.querySelectorAll('.ch11-sch-line').length === 1, 'the schedule plot should show the playground curve and the reader\'s curve');
        // the path of the drawn curve has one point per sampled step: first and last y match the schedule's extremes
        // the zoomed view: the marker leaves with its step, the page does not grow sideways
        sc.setZoom('zoom');
        const dz = presetSchedule(PLAYGROUND_DEFAULT);
        ok(sc.xMax() === Math.min(dz.totalSteps, Math.max(200, 4 * dz.warmupSteps)), `the zoomed view should end at four warm-ups (at least 200 steps), ends at ${sc.xMax()}`);
        sc.setLook(Math.round(dz.totalSteps / 2));
        ok(!sc.markerShown() && sc.readoutText().includes(warmupCosine(dz)(Math.round(dz.totalSteps / 2)).toPrecision(3)), 'a step beyond the zoomed view should hide the marker and still be read out');
        sc.setLook(30);
        ok(sc.markerShown(), 'a step inside the zoomed view should show the marker');
        ok(document.documentElement.scrollWidth <= window.innerWidth + 1, 'the zoomed schedule view makes the page scroll sideways');
        sc.setZoom('all');
        sc.setLook(Math.round(dz.totalSteps / 2));
        const d = sc.lineD;
        ok(d.startsWith('M') && d.length > 100, 'the schedule curve is empty');
      }
    }

    // ---- 5. one real update ----
    const up = handles.update;
    if (!up) problems.push('the update widget did not start');
    else {
      // 5a. the numbers shown are the engine's: compare with a ToyTrainer's own runCycle
      const lr = 0.02, wd = 0.01;
      for (const earlier of [0, 3]) {
        up.set({ earlier, lr, wd, clipOn: false });
        const rec = up.rec;
        const trainer = new ToyTrainer({ lr, weightDecay: wd });
        if (earlier) trainer.train(earlier);
        const trace = trainer.runCycle();
        let worstAfter = 0, worstBefore = 0, worstGrad2 = 0;
        trace.updates.forEach((u, k) => {
          const mine = rec.tensors[k];
          if (mine.name !== u.name) problems.push(`parameter order differs at ${k}: ${mine.name} against ${u.name}`);
          for (let i = 0; i < u.after.length; i++) {
            worstAfter = Math.max(worstAfter, Math.abs(mine.after[i] - u.after[i]));
            worstBefore = Math.max(worstBefore, Math.abs(mine.before[i] - u.before[i]));
            worstGrad2 = Math.max(worstGrad2, Math.abs(mine.grad[i] - u.grad[i]));
          }
        });
        ok(worstAfter < 1e-9 && worstBefore < 1e-9 && worstGrad2 < 1e-9, `after ${earlier} earlier steps the widget differs from ToyTrainer.runCycle (after ${worstAfter}, before ${worstBefore}, grad ${worstGrad2})`);
        notes.push(`${earlier} earlier steps: widget equals runCycle`);
      }
      // 5b. the parts add up (before - decay - step = after) and the moments follow their formulas
      up.set({ earlier: 4, lr: 0.03, wd: 0.5, clipOn: false });
      {
        const rec = up.rec;
        const [b1, b2] = rec.betas;
        let gap = 0, momentGap = 0;
        for (const tn of rec.tensors) {
          gap = Math.max(gap, tn.gap);
          for (let i = 0; i < tn.m.length; i++) {
            momentGap = Math.max(momentGap, Math.abs(tn.m[i] - (b1 * tn.m0[i] + (1 - b1) * tn.grad[i])), Math.abs(tn.v[i] - (b2 * tn.v0[i] + (1 - b2) * tn.grad[i] ** 2)));
          }
          ok(tn.t === 5, `${tn.name}: step count should be 5 after 4 earlier steps, got ${tn.t}`);
          ok(tn.decayed === (tn.shape.length >= 2), `${tn.name}: decayed should follow the shape rule`);
          if (!tn.decayed) ok(tn.decay.every((v) => v === 0), `${tn.name}: a tensor that is not decayed must have a zero decay part`);
        }
        ok(gap < 1e-6, `before - decay - step differs from after by ${gap}`);
        ok(momentGap < 1e-6, `m and v differ from their formulas by ${momentGap}`);
      }
      // 5c. clipping scales the global norm to the threshold
      for (const c of [0.3, 1, 1.5]) {
        up.set({ earlier: 0, clipOn: true, clip: c, lr, wd });
        const rec = up.rec;
        ok(rec.clipped && near(rec.normAfter, c, c * 2e-6), `clipping at ${c}: the global norm after should be ${c}, got ${rec.normAfter}`);
        ok(rec.normBefore > c, 'the first-step norm should be above the threshold');
        // an independent recomputation of the norm from the displayed (clipped) gradients
        const own = Math.sqrt(rec.tensors.reduce((s, tn) => s + Array.from(tn.grad).reduce((a, g) => a + g * g, 0), 0));
        ok(near(own, rec.normAfter, 1e-9), 'the norm after clipping is not the norm of the clipped gradients');
        const ratio = rec.tensors[0].grad.findIndex((g) => g !== 0);
        ok(near(rec.tensors[0].grad[ratio] / rec.tensors[0].rawGrad[ratio], rec.scale, 1e-6), 'the clipped gradient is not the raw one times the scale');
        ok(near(rec.scale, c / (rec.normBefore + 1e-6), 1e-12), 'the scale is not c / (norm + 1e-6)');
        // the engine's own clipGradNorm on a fresh model gives the same
        const fresh = new ToyTrainer({ lr, weightDecay: wd });
        const { loss } = fresh.forward(); fresh.model.zeroGrad(); loss.backward();
        const params = fresh.model.parameters();
        const returned = clipGradNorm(params, c);
        ok(near(returned, rec.normBefore, 1e-9) && near(globalNorm(params), rec.normAfter, 1e-9), 'the widget and the engine disagree about the clipped norm');
      }
      up.set({ earlier: 0, clipOn: true, clip: 3, lr, wd });
      ok(!up.rec.clipped && near(up.rec.normAfter, up.rec.normBefore, 1e-12), 'a threshold above the norm should change nothing');
      // 5d. what the widget claims about clipping and Adam holds in its own numbers
      up.set({ earlier: 0, clipOn: true, clip: 1, lr, wd });
      {
        const a = largestChange(up.recPlain), b = largestChange(up.rec);
        ok(near(a.adamw, b.adamw, a.adamw * 0.01), `at step 1 clipping should hardly change AdamW's largest step (${a.adamw} against ${b.adamw})`);
        ok(b.sgd < a.sgd * 0.6, `clipping should shrink the gradient-descent step (${a.sgd} to ${b.sgd})`);
        ok(a.adamw > lr && a.adamw < lr * 1.05, 'the largest first AdamW step should be lr plus a little decay');
      }
      // 5e. the DOM shows the engine's numbers, and a tensor that is not decayed says so
      up.select('block0.attn.q.weight', 0);
      {
        const rec = up.rec;
        const tn = rec.tensors.find((x) => x.name === 'block0.attn.q.weight');
        const body = up.root().textContent;
        const shows = (v) => body.includes(fmt(v)) || body.includes(fmtFlat(v)); // a small number is a cell with a raised exponent, or text with a Unicode one
        ok(shows(tn.after[0]) && shows(tn.before[0]) && shows(tn.mhat[0]), 'the tables do not show the engine numbers of the selected weight');
        ok(body.includes(fmt(rec.normBefore, 4)) && body.includes(fmt(rec.normAfter, 4)), 'the norms in the page differ from the engine\'s');
        const li = Array.from(up.root().querySelectorAll('.ch11-worked li')).map((n) => n.textContent);
        ok(li.length === 8 && li[7].includes(fmt(tn.after[0])), 'the arithmetic should end with the weight after the step');
      }
      up.set({ wd: 0.5 });
      up.select('block0.norm1.weight', 1);
      {
        const tn = up.rec.tensors.find((x) => x.name === 'block0.norm1.weight');
        ok(!tn.decayed && up.root().textContent.includes(tr('ch11-up-nodecay-note')) && up.root().textContent.includes(tr('ch11-w-nodecay')), 'a norm gain should be shown as not decayed');
        const gainCells = Array.from(up.root().querySelectorAll('.ch11-card')).find((c) => c.textContent.includes(tr('ch11-up-decay')))?.querySelectorAll('td') || [];
        ok(gainCells.length === 4 && Array.from(gainCells).every((c) => c.textContent === '0'), 'the decay part of a norm gain should read 0 everywhere');
      }
      up.set({ earlier: 0, lr, wd, clipOn: true, clip: 1 });
      up.select('block0.attn.q.weight', 0);
    }

    // ---- 5f. selecting a weight with the keyboard ----
    if (up) {
      up.select('block0.attn.q.weight', 0);
      up.cellKey(tr('ch11-up-before'), 'ArrowRight', 0);
      ok(up.state.cell === 1, 'ArrowRight on the first weight should select the second');
      up.cellKey(tr('ch11-up-before'), 'ArrowDown', 1);
      ok(up.state.cell === 5 && document.activeElement?.dataset?.k === '5', 'ArrowDown should select the weight one row down and keep the focus on it');
      up.cellKey(tr('ch11-up-before'), 'Enter', 5);
      ok(up.state.cell === 5, 'Enter should keep the selection');
      up.select('block0.attn.q.weight', 0);
    }

    // ---- 5g. constants that the prose states in words ----
    {
      const a = new Adam();
      ok(a.eps === 1e-8 && a.betas[0] === 0.9 && a.betas[1] === 0.999 && a.lr === 0.001, 'the engine Adam defaults are not the paper defaults the text names');
      ok(TRAINER.clip === 1 && TRAINER.weightDecay === 0.1, 'the GPT playground clip or weight decay is not the 1.0 and 0.1 the text names');
      for (const id of PRESET_IDS) {
        const p = presetSchedule(id);
        ok(Math.abs(p.minLr - p.maxLr / 10) < 1e-15, `${id}: the text says the schedule decays to a tenth of the peak`);
        ok(p.warmupSteps === presetSchedule('small').warmupSteps, `${id}: the text names one warm-up length for every size`);
      }
    }

    // ---- 6. the prose numbers ----
    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    const keysInPage = new Set(Array.from(document.querySelectorAll('span[data-value]')).map((n) => n.dataset.value));
    const unused = Object.keys(facts).filter((k) => !keysInPage.has(k));
    ok(unused.length === 0, `numbers computed but not used in the text: ${unused.join(', ')}`);
    {
      const c = lrCases(80).find((z) => z.id === 'best');
      const shown = document.querySelector('[data-value="ch11-v-lr-best-loss"]')?.textContent;
      ok(shown === sig(c.loss[LR_PROSE_STEPS]), 'the prose loss of the best rate differs from the engine');
      const stat = document.querySelector('[data-value="ch11-v-race-steps"]')?.textContent;
      ok(stat === String(STATIC_STEPS), 'the prose says a different number of steps than the race starts with');
      ok(KINDS.length === 4 && valleyRates(0.1).across === -1, 'the valley limit is not 2 / 20');
    }
    await nextFrame();
    return {
      ok: problems.length === 0,
      details: problems.length
        ? problems.join('; ')
        : `race follows the update formulas (largest gap to hand-written rules ${'<'} 1e-9); learning-rate factors match 1 - lr*curvature; schedule equals warmupCosine; AdamW numbers equal ToyTrainer (${notes.join(', ')}); clipping lands on the threshold`,
    };
  },
};
