// Chapter 13 (Sampling): the model-side helpers of the widgets. DOM-free, so Node can run them (the page check and
// the numbers in the prose use exactly this code).
//
// The demo model gives one score (logit) for each of its V tokens. Everything here starts from those scores and uses
// the engine's own probabilities() and generate(), so the widgets show what the engine really does.

import { probabilities, makeRng, noGrad, sample, greedy } from '../../engine/index.js';
import { softmaxArray } from '../../model/inspect.js';

export const PROMPTS = [
  { id: 'cat', text: 'The cat sat on the' },
  { id: 'girl', text: 'The girl' },
  { id: 'dog', text: 'The dog ate the' },
];
export const N_NEW = 50;          // tokens the "generate" button adds
export const N_ROWS = 10;         // bars drawn for the most likely tokens
export const TEMPERATURES = [0.25, 0.5, 1, 2, 4];
export const DEFAULTS = { greedy: false, temperature: 1, topK: 0, topP: 1 };

/** The label of a token piece: ␣ marks a leading or inner space, ↵ a new line. */
export function label(piece) {
  if (piece === undefined || piece === null) return '';
  return piece.replace(/ /g, '␣').replace(/\n/g, '↵');
}

/** The scores (logits) for the token after `ids`. The model reads at most contextLength tokens, the last ones. */
export function logitsAfter(model, ids) {
  const T = model.config.contextLength, V = model.config.vocabSize;
  let ctx = Int32Array.from(ids);
  if (ctx.length > T) ctx = ctx.subarray(ctx.length - T);
  const logits = noGrad(() => model.forward(ctx, 1, ctx.length));
  return Float64Array.from(logits.data.subarray((ctx.length - 1) * V, ctx.length * V));
}

/** Next-token scores after `text`: { ids (the tokens read), logits (Float64Array of V), V }. */
export function distribution(model, tok, text) {
  const ids = tok.encode(text);
  const logits = logitsAfter(model, ids);
  return { ids, logits, V: logits.length };
}

/** Token ids from most to least likely (ties: the lower id first, as in the engine's sampling.js). */
export function rankOrder(logits) {
  const order = Array.from({ length: logits.length }, (_, i) => i);
  order.sort((a, b) => logits[b] - logits[a] || a - b);
  return order;
}

/** Entropy of a distribution in bits: the sum of -p log2 p over the tokens (0 log 0 counts as 0). */
export function entropyBits(probs) {
  let h = 0;
  for (let i = 0; i < probs.length; i++) if (probs[i] > 0) h -= probs[i] * Math.log2(probs[i]);
  return h;
}

/**
 * Everything a bar chart needs for one set of settings. Computed with the engine's probabilities():
 *   base   = temperature only (what the model's scores give at that temperature; greedy shows temperature 1)
 *   afterK = temperature, then top-k (the cut tokens are 0, the rest renormalised)
 *   final  = temperature, top-k and top-p, which is what sample() draws from (greedy: all on the best token)
 * A token's `reason` says which step cut it: 'greedy', 'topk' or 'topp'.
 */
export function view(logits, settings, order = rankOrder(logits)) {
  const s = { ...DEFAULTS, ...settings };
  const V = logits.length;
  const greedy = !!s.greedy;
  const base = probabilities(logits, { temperature: greedy ? 1 : s.temperature });
  const afterK = !greedy && s.topK > 0 ? probabilities(logits, { temperature: s.temperature, topK: s.topK }) : base;
  const final = greedy
    ? probabilities(logits, { temperature: 0 })
    : probabilities(logits, { temperature: s.temperature, topK: s.topK, topP: s.topP });
  const reasonOf = (i) => {
    if (final[i] > 0) return null;
    if (greedy) return 'greedy';
    return afterK[i] === 0 ? 'topk' : 'topp';
  };
  const rows = [];
  for (let r = 0; r < Math.min(N_ROWS, V); r++) {
    const id = order[r];
    rows.push({ rank: r, id, base: base[id], final: final[id], kept: final[id] > 0, reason: reasonOf(id) });
  }
  let othersBase = 0, othersFinal = 0, othersKept = 0;
  for (let r = N_ROWS; r < V; r++) {
    const id = order[r];
    othersBase += base[id]; othersFinal += final[id];
    if (final[id] > 0) othersKept += 1;
  }
  let keptCount = 0, keptBaseMass = 0, finalSum = 0;
  for (let i = 0; i < V; i++) {
    finalSum += final[i];
    if (final[i] > 0) { keptCount += 1; keptBaseMass += base[i]; }
  }
  return {
    settings: s, V, rows, base, afterK, final, order,
    others: { count: Math.max(0, V - N_ROWS), base: othersBase, final: othersFinal, kept: othersKept },
    keptCount, keptBaseMass, finalSum,
    entropyBase: entropyBits(base), entropyFinal: entropyBits(final),
  };
}

/** How many tokens `probabilities(logits, opts)` keeps (the ones with a probability above 0). */
export function keptCount(logits, opts) {
  const p = probabilities(logits, opts);
  let n = 0;
  for (let i = 0; i < p.length; i++) if (p[i] > 0) n += 1;
  return n;
}

// ---------------------------------------------------------------- generation

/** The settings as a short readable string, e.g. "T 0.7 · top-k off · top-p 0.9". */
export function settingsText(s, words) {
  if (s.greedy) return words.greedy;
  const k = s.topK > 0 ? String(s.topK) : words.off;
  const p = s.topP < 1 ? s.topP.toFixed(2) : words.off;
  return `T ${s.temperature.toFixed(2)} · top-k ${k} · top-p ${p}`;
}

/**
 * Continue `text` by n tokens with the engine's generate() and its KV cache.
 * Greedy settings pass no sampler (the engine's default is greedy). Returns { prompt, text, ids, promptLength }:
 * `text` is only the new part. A multi-byte letter cut by the token limit is dropped at the end.
 */
export function generateText(model, tok, text, settings, seed, n = N_NEW) {
  const s = { ...DEFAULTS, ...settings };
  const promptIds = tok.encode(text);
  const sampler = s.greedy ? null : { temperature: s.temperature, topK: s.topK, topP: s.topP };
  const ids = model.generate(promptIds, n, sampler, makeRng(seed), { useCache: true });
  return textResult(tok, promptIds, ids);
}

/**
 * generate() one token at a time, so a long measurement can give the page back to the browser between tokens.
 * Same loop as GPT.generate() in the engine (a KV cache, and the whole window again when it slides), so the same
 * model, prompt, settings and seed give the same ids. Returns { step(), done(), ids() }.
 */
export function generateStepper(model, promptIds, n, sampler, rng) {
  const c = model.config, V = c.vocabSize;
  const choose = sampler ? (logits, r) => sample(logits, sampler, r) : (logits) => greedy(logits);
  const all = Array.from(promptIds);
  let cache = null, steps = 0;
  return {
    step() {
      if (steps >= n) return false;
      noGrad(() => {
        let logits, T;
        if (cache && cache.length < c.contextLength) {
          logits = model.forward(Int32Array.of(all[all.length - 1]), 1, 1, { cache });
          T = 1;
        } else {
          const ids = Int32Array.from(all.slice(Math.max(0, all.length - c.contextLength)));
          T = ids.length;
          cache = model.createCache();
          logits = model.forward(ids, 1, T, { cache });
        }
        all.push(choose(logits.data.subarray((T - 1) * V, T * V), rng));
      });
      steps += 1;
      return steps < n;
    },
    ids: () => Int32Array.from(all),
  };
}

/** generateText() that calls `await tick()` after every token. Same result as generateText(). */
export async function generateTextAsync(model, tok, text, settings, seed, tick, n = N_NEW) {
  const s = { ...DEFAULTS, ...settings };
  const promptIds = tok.encode(text);
  const sampler = s.greedy ? null : { temperature: s.temperature, topK: s.topK, topP: s.topP };
  const g = generateStepper(model, promptIds, n, sampler, makeRng(seed));
  while (g.step()) await tick();
  return textResult(tok, promptIds, g.ids());
}

function textResult(tok, promptIds, ids) {
  const head = tok.decode(promptIds);
  const full = tok.decode(ids);
  let tail = full.startsWith(head) ? full.slice(head.length) : full;
  tail = tail.replace(/�+$/u, '');
  return { prompt: head, text: tail, ids, promptLength: promptIds.length };
}

/**
 * Split a text into lines and mark the complete lines that repeat an earlier complete line exactly.
 * The last piece (no new line after it yet) is never marked. Returns { lines: [{text, complete, repeat}], complete, repeats }.
 */
export function analyseLines(text) {
  const parts = text.split('\n');
  const seen = new Set();
  const lines = parts.map((part, i) => {
    const complete = i < parts.length - 1;
    const repeat = complete && seen.has(part);
    if (complete) seen.add(part);
    return { text: part, complete, repeat };
  });
  const complete = lines.filter((l) => l.complete).length;
  const repeats = lines.filter((l) => l.repeat).length;
  return { lines, complete, repeats };
}

// ---------------------------------------------------------------- the repetition measurement

export const MEASURE = {
  prompts: ['The cat sat on the', 'The girl', 'The dog', 'The bird', 'The', 'The mouse ate the'],
  seeds: [1, 2, 3, 4],
  rows: [
    { id: 'greedy', settings: { greedy: true } },
    { id: 'cold', settings: { temperature: 0.25 } },
    { id: 'plain', settings: { temperature: 1 } },
    { id: 'nucleus', settings: { temperature: 1, topP: 0.9 } },
  ],
};

/** The jobs of the measurement, one per generated text. Greedy needs no seeds (it uses no random numbers). */
export function measureJobs() {
  const jobs = [];
  for (const row of MEASURE.rows) {
    for (const prompt of MEASURE.prompts) {
      const seeds = row.settings.greedy ? [MEASURE.seeds[0]] : MEASURE.seeds;
      for (const seed of seeds) jobs.push({ row: row.id, settings: row.settings, prompt, seed });
    }
  }
  return jobs;
}

/** Run one job: generate and count complete lines and the lines that repeat an earlier one. */
export function runJob(model, tok, job) {
  const g = generateText(model, tok, job.prompt, job.settings, job.seed);
  const a = analyseLines(g.prompt + g.text);
  return { ...job, complete: a.complete, repeats: a.repeats, prompt: g.prompt, text: g.prompt + g.text };
}

/** runJob() that gives the page back to the browser after every token (`tick`). The same result as runJob(). */
export async function runJobAsync(model, tok, job, tick) {
  const g = await generateTextAsync(model, tok, job.prompt, job.settings, job.seed, tick);
  const a = analyseLines(g.prompt + g.text);
  return { ...job, complete: a.complete, repeats: a.repeats, prompt: g.prompt, text: g.prompt + g.text };
}

/** Add the results of finished jobs up per row: { id: { complete, repeats, runs, share } }. */
export function summarise(results) {
  const out = {};
  for (const r of results) {
    const o = (out[r.row] ||= { complete: 0, repeats: 0, runs: 0, share: 0 });
    o.complete += r.complete; o.repeats += r.repeats; o.runs += 1;
  }
  for (const o of Object.values(out)) o.share = o.complete ? o.repeats / o.complete : 0;
  return out;
}

// ---------------------------------------------------------------- probability of a whole line

/**
 * The probability the model gave to each complete line of a token sequence, one number per line after the first
 * (the first line is the prompt's own). For a line, it is the product, over its tokens, of the probability of that
 * token given the text before it (the model reads the last contextLength tokens, as in generation).
 * `newlineId` is the id of the token "\n". Returns [{ start, end, p }] with token positions.
 */
export function linePrefixProbabilities(model, ids, newlineId) {
  const out = [];
  for (const line of linePrefixSteps(model, ids, newlineId)) out.push(line());
  return out;
}

/** The same work as linePrefixProbabilities(), one line at a time: an array of functions, each returns one line's { start, end, p }. */
export function linePrefixSteps(model, ids, newlineId) {
  const lines = [];
  let start = 0;
  for (let i = 0; i < ids.length; i++) if (ids[i] === newlineId) { lines.push({ start, end: i + 1 }); start = i + 1; }
  return lines.slice(1).map((line) => () => {
    let p = 1;
    for (let t = line.start; t < line.end; t++) {
      p *= softmaxArray(logitsAfter(model, ids.slice(0, t)))[ids[t]];
    }
    return { ...line, p };
  });
}
