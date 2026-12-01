// Chapter 17: every number the prose quotes about the demo model and the engine's examples, as strings for
// fillValues. DOM-free, so Node tests can build them too. (Numbers from papers are cited in the text, not computed.)

import { makeRng } from '../../engine/index.js';
import { EXAMPLES, chatTokens, maskedLoss } from './template-core.js';
import { TARGET_SETS, adapterCount, layerShapes } from './lora-core.js';
import { dpoTerms } from './dpo-core.js';
import { fmtInt } from '../../ui/util.js';

const fx = (v, d = 2) => v.toFixed(d).replace('-', '−');
const sci = (v) => (v === 0 ? '0' : v.toExponential(1).replace('e+', 'e').replace('-', '−'));
export const nf = fmtInt;
const r3 = (v) => Math.round(v * 1000) / 1000;
const show = (piece) => String(piece).replace(/ /g, '␣').replace(/\n/g, '↵');

const EN_WORDS = { writes: 'writes', 'never-writes': 'never writes' };
/** The words of the 'ch17-continues' value; `say(key)` gives them in the page language (English by default). */
export const continuesWord = (writes, say = (k) => EN_WORDS[k]) => say(writes ? 'writes' : 'never-writes');

/** Numbers about the chat example, the template and what the pretrained model does with a chat. */
export function templateFacts(model, tok, say) {
  const T = model.config.contextLength, V = model.config.vocabSize;
  const ex = EXAMPLES[0];
  const chat = chatTokens(tok, ex, T);
  const all = maskedLoss(model, chat, 'all');
  const ans = maskedLoss(model, chat, 'answer');
  const meanOf = (role) => {
    const rows = all.rows.filter((r, t) => chat.roles[t + 1] === role);
    return rows.reduce((s, r) => s + r.loss, 0) / rows.length;
  };
  const answerRows = all.rows.filter((r, t) => chat.roles[t + 1] === 'answer');
  const firstAnswer = answerRows[0];
  const restAnswer = answerRows.slice(1);
  let worst = all.rows[0];
  for (const r of all.rows) if (r.loss > worst.loss) worst = r;
  const aboveUniform = all.rows.filter((r) => r.loss > Math.log(V)).length;
  const markerPieces = tok.encode('[S]');
  // What the pretrained model writes after the prompt of the chat: greedy, as long as one more answer would take.
  const promptText = '[S]' + ex.system + '[U]' + ex.user + '[A]';
  const promptIds = tok.encode(promptText);
  const out = model.generate(promptIds, 22, null, makeRng(1), { useCache: true });
  const continuation = tok.decode(out).slice(promptText.length);
  return {
    'ch17-T': String(T), 'ch17-V': String(V), 'ch17-lnV': fx(Math.log(V)),
    'ch17-ex-user': ex.user, 'ch17-ex-answer': ex.answer, 'ch17-ex-system': ex.system,
    'ch17-ex-n': String(chat.ids.length), 'ch17-ex-N': String(all.N),
    'ch17-marker-n': String(markerPieces.length), 'ch17-marker-pieces': Array.from(markerPieces, (id) => show(tok.vocab[id])).join(' / '),
    'ch17-count-all': String(all.count), 'ch17-count-answer': String(ans.count),
    'ch17-loss-all': fx(all.loss), 'ch17-loss-answer': fx(ans.loss),
    'ch17-sum-answer': fx(ans.sum), 'ch17-sum-all': fx(all.sum),
    'ch17-loss-first': fx(firstAnswer.loss, 1), 'ch17-first-tok': show(tok.vocab[firstAnswer.target]),
    'ch17-loss-rest': fx(restAnswer.reduce((a, r) => a + r.loss, 0) / restAnswer.length), 'ch17-loss-end': fx(meanOf('end')),
    'ch17-worst-loss': fx(worst.loss, 1), 'ch17-worst-tok': show(tok.vocab[worst.target]),
    'ch17-above-uniform': String(aboveUniform),
    'ch17-weight-answer': fx(100 / ans.count, 1), 'ch17-weight-all': fx(100 / all.count, 1),
    'ch17-continuation': show(continuation),
    'ch17-continuation-first': show(continuation.split('\n')[0]),
    'ch17-continues': continuesWord(continuation.includes('[E]'), say),
    'ch17-continues-flag': continuation.includes('[E]') ? '1' : '0',
  };
}

/** Parameter arithmetic from the model's sizes alone. */
export function arithmeticFacts(model) {
  const c = model.config;
  const shapes = layerShapes(c);
  const total = model.paramCount();
  const per = (names) => names.reduce((s, n) => s + shapes[n][0] + shapes[n][1], 0) * c.nLayers; // numbers per unit of rank
  const [dIn, dQ] = shapes['attn.q'];
  const [, dKV] = shapes['attn.v'];
  const bigD = 4096, bigR = 8;
  return {
    'ch17-d': String(c.dModel), 'ch17-dq': String(dQ), 'ch17-dkv': String(dKV), 'ch17-nl': String(c.nLayers),
    'ch17-nh': String(c.nHeads), 'ch17-nkv': String(c.nKVHeads),
    'ch17-q-per-r': String(dIn + dQ), 'ch17-v-per-r': String(dIn + dKV),
    'ch17-block-per-r': String(dIn + dQ + dIn + dKV),
    'ch17-qv-per-r': String(per(TARGET_SETS.qv)), 'ch17-attn-per-r': String(per(TARGET_SETS.attn)), 'ch17-all-per-r': String(per(TARGET_SETS.all)),
    'ch17-qv-r1': nf(adapterCount(c, TARGET_SETS.qv, 1)), 'ch17-qv-r4': nf(adapterCount(c, TARGET_SETS.qv, 4)), 'ch17-qv-r8': nf(adapterCount(c, TARGET_SETS.qv, 8)),
    'ch17-attn-r4': nf(adapterCount(c, TARGET_SETS.attn, 4)), 'ch17-all-r4': nf(adapterCount(c, TARGET_SETS.all, 4)),
    'ch17-total': nf(total),
    'ch17-q-full': nf(dIn * dQ), 'ch17-q-r4': nf(4 * (dIn + dQ)), 'ch17-q-r4-pct': fx((100 * 4 * (dIn + dQ)) / (dIn * dQ), 1),
    'ch17-big-d': nf(bigD), 'ch17-big-r': String(bigR), 'ch17-big-full': nf(bigD * bigD), 'ch17-big-lora': nf(bigR * 2 * bigD),
    'ch17-big-pct': fx((100 * bigR * 2 * bigD) / (bigD * bigD), 2),
    'ch17-hidden': String(c.mlpHidden),
  };
}

/** Numbers of the default fine-tune (rank 4, q and v, the habit text), and of the DPO loss on it with beta = 0.1. */
export function loraFacts(result, beta = 0.1) {
  const s = result.settings;
  const cat = result.probes[0], dog = result.probes[1];
  const tokenP = (probe, id, which) => probe.rows.find((r) => r.id === id)?.[which];
  const last10 = result.losses.slice(-10);
  const matId = cat.oldId;
  const out = {
    'ch17-l-rank': String(s.rank), 'ch17-l-steps': String(s.steps), 'ch17-l-batch': String(s.batch), 'ch17-l-window': String(s.window),
    'ch17-l-lr': String(s.lr), 'ch17-l-trainable': nf(result.trainable), 'ch17-l-total': nf(result.total),
    'ch17-l-pct': fx((100 * result.trainable) / result.total, 2),
    'ch17-l-loss0': fx(result.losses[0]), 'ch17-l-loss1': fx(last10.reduce((a, b) => a + b, 0) / last10.length),
    'ch17-l-roof-before': fx(cat.focusBefore, 3), 'ch17-l-roof-after': fx(cat.focusAfter, 3),
    'ch17-l-mat-before': fx(tokenP(cat, matId, 'before'), 3), 'ch17-l-mat-after': fx(tokenP(cat, matId, 'after'), 3),
    'ch17-l-rug-before': fx(dog.oldBefore, 3), 'ch17-l-rug-after': fx(dog.oldAfter, 3),
    'ch17-l-dog-roof-before': fx(tokenP(dog, cat.focusId, 'before') ?? 0, 3), 'ch17-l-dog-roof-after': fx(tokenP(dog, cat.focusId, 'after') ?? 0, 3),
    'ch17-l-merge-logit': sci(result.mergeCheck.maxLogit), 'ch17-l-merge-prob': sci(result.mergeCheck.maxProb),
    'ch17-l-count-with': nf(result.mergeCheck.countWith), 'ch17-l-count-merged': nf(result.mergeCheck.countAfter),
    'ch17-l-merge-texts': String(result.mergeCheck.texts),
    'ch17-l-sample-before': result.samplesBefore[1], 'ch17-l-sample-after': result.samplesAfter[1],
    'ch17-l-adapted': String(result.mergeCheck.merged),
    'ch17-l-drift': result.baseDrift === 0 ? '0' : sci(result.baseDrift),
  };
  // DPO numbers for the two pairs
  result.dpo.forEach((p, i) => {
    const d = dpoTerms({ policy: p.policy, ref: p.ref, beta });
    const k = `ch17-d${i + 1}`;
    Object.assign(out, {
      [`${k}-prompt`]: p.prompt, [`${k}-preferred`]: show(p.preferred), [`${k}-other`]: show(p.other),
      [`${k}-ref-w`]: fx(p.ref.preferred, 3), [`${k}-ref-l`]: fx(p.ref.other, 3),
      [`${k}-pol-w`]: fx(p.policy.preferred, 3), [`${k}-pol-l`]: fx(p.policy.other, 3),
      // The log ratios are worked out from the rounded log probabilities shown beside them, so the reader can redo the subtraction.
      [`${k}-rw`]: fx(r3(p.policy.preferred) - r3(p.ref.preferred), 3), [`${k}-rl`]: fx(r3(p.policy.other) - r3(p.ref.other), 3),
      [`${k}-diff`]: fx((r3(p.policy.preferred) - r3(p.ref.preferred)) - (r3(p.policy.other) - r3(p.ref.other)), 3), [`${k}-margin`]: fx(d.margin, 3),
      [`${k}-loss`]: fx(d.loss, 3), [`${k}-p`]: fx(d.pPreferred, 3),
      [`${k}-penalty`]: fx(beta * (r3(p.policy.preferred) - r3(p.ref.preferred)), 3),
    });
  });
  Object.assign(out, { 'ch17-beta': fx(beta, 2), 'ch17-ln2': fx(Math.LN2, 3) });
  return out;
}

