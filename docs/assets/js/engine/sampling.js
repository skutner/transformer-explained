// Turning logits (one number per token) into a chosen token.

/** Index of the largest logit (the first one if there is a tie). */
export function greedy(logits) {
  let best = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
  return best;
}

/**
 * The probability of every token after the filters, as a Float64Array that
 * sums to 1. Steps, in this order:
 *   1. temperature: divide the logits (below ~0 this means "always the best")
 *   2. topK: keep only the K largest logits (0 = keep all)
 *   3. softmax over what is left
 *   4. topP (nucleus): keep the smallest set of most likely tokens whose
 *      probability adds up to at least P, then renormalise
 */
export function probabilities(logits, { temperature = 1, topK = 0, topP = 1 } = {}) {
  const n = logits.length;
  const probs = new Float64Array(n);
  let anyAllowed = false;
  for (let i = 0; i < n; i++) if (logits[i] > -Infinity) { anyAllowed = true; break; }
  if (!anyAllowed) throw new Error('probabilities: every logit is -Infinity or NaN, so no token can be chosen');
  // A temperature of 0 or below (or NaN) means "always the best token".
  if (!(temperature > 1e-6)) {
    probs[greedy(logits)] = 1;
    return probs;
  }
  // Token indices from most to least likely; ties keep the lower index first.
  const order = Array.from({ length: n }, (_, i) => i);
  order.sort((a, b) => logits[b] - logits[a] || a - b);
  const keepCount = topK > 0 && topK < n ? topK : n;

  const max = logits[order[0]];
  let total = 0;
  for (let r = 0; r < keepCount; r++) {
    const i = order[r];
    probs[i] = Math.exp((logits[i] - max) / temperature);
    total += probs[i];
  }
  for (let r = 0; r < keepCount; r++) probs[order[r]] /= total;

  if (topP < 1) {
    let cumulative = 0, cut = keepCount;
    for (let r = 0; r < keepCount; r++) {
      cumulative += probs[order[r]];
      if (cumulative >= topP - 1e-12) { cut = r + 1; break; }
    }
    let kept = 0;
    for (let r = 0; r < cut; r++) kept += probs[order[r]];
    for (let r = 0; r < n; r++) {
      const i = order[r];
      probs[i] = r < cut ? probs[i] / kept : 0;
    }
  }
  return probs;
}

/** Draw one token id. rng is a makeRng() object. */
export function sample(logits, options, rng) {
  const probs = probabilities(logits, options);
  const u = rng.next();
  let cumulative = 0, last = 0;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] === 0) continue;
    last = i;
    cumulative += probs[i];
    if (u < cumulative) return i;
  }
  return last; // rounding left a sliver at the top
}
