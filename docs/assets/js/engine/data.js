// Turning a long list of token ids into training batches.

/**
 * Random windows of the text. For each of the B rows pick a start s; the input
 * is ids[s .. s+T-1] and the target is the same window shifted by one,
 * ids[s+1 .. s+T], so every position learns to predict the next token.
 * @returns {{x: Int32Array, y: Int32Array}} both of length B*T, row-major [B,T]
 */
export function makeBatches(ids, B, T, rng) {
  if (ids.length < T + 1) throw new Error(`makeBatches: need at least ${T + 1} tokens, got ${ids.length}`);
  const x = new Int32Array(B * T), y = new Int32Array(B * T);
  for (let b = 0; b < B; b++) {
    const start = rng.int(ids.length - T); // start + T <= length - 1
    for (let t = 0; t < T; t++) {
      x[b * T + t] = ids[start + t];
      y[b * T + t] = ids[start + t + 1];
    }
  }
  return { x, y };
}

/** frac is the share used for training: splitTrainVal(ids, 0.9) keeps the last 10% for validation. */
export function splitTrainVal(ids, frac = 0.9) {
  const cut = Math.floor(ids.length * frac);
  return { train: ids.slice(0, cut), val: ids.slice(cut) };
}
