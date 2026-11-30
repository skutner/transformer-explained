// Slow test (PLAN.md section 9): the default tiny GPT, trained in Node on the
// English text, gets its validation loss under the target within the time budget.
// Run with: npm run test:slow
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Trainer } from '../../docs/assets/js/worker/trainer.js';
import { SIZE_PRESETS, DEFAULT_SIZE } from '../../docs/assets/js/worker/presets.js';

const TARGET = 2.0;      // nats per character
const BUDGET_S = 300;    // 5 minutes

test(`default preset reaches validation loss < ${TARGET} within ${BUDGET_S} s`, { timeout: (BUDGET_S + 60) * 1000 }, () => {
  const text = readFileSync(new URL('../../docs/assets/data/en-shakespeare.txt', import.meta.url), 'utf8');
  const trainer = new Trainer({ text, ...SIZE_PRESETS[DEFAULT_SIZE] });
  const t0 = performance.now();
  let val = trainer.evalVal();
  let reachedAt = null;
  while ((performance.now() - t0) / 1000 < BUDGET_S) {
    for (let i = 0; i < 25; i++) trainer.step();
    val = trainer.evalVal();
    if (val < TARGET) { reachedAt = (performance.now() - t0) / 1000; break; }
  }
  console.log(`preset ${DEFAULT_SIZE}: val ${val.toFixed(3)} after ${trainer.stepCount} steps, ` +
    (reachedAt === null ? 'target not reached' : `target reached at ${reachedAt.toFixed(0)} s`));
  assert.ok(reachedAt !== null, `validation loss ${val.toFixed(3)} still ≥ ${TARGET} after ${BUDGET_S} s`);
});
