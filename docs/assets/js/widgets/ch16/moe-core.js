// Chapter 16, the toy mixture-of-experts router. DOM-free. The router is one seeded random linear layer, softmax and top-k.
// It is NOT trained on language: the weights are random, the experts are only labels, and the only "training" is the optional
// balancing steps below, which minimise the auxiliary loss of Fedus et al. (2021), equation 4, on the tokens given.
// Experts, tokens and gates are counted from 0. Vectors are rows: the logits of a token x are x W, with W of shape [d, N].

import { makeRng } from '../../engine/index.js';

/** A seeded router: W is d x N, normal with standard deviation `std`. */
export function makeRouter(d, N, seed, std) {
  const rng = makeRng(seed * 104729 + N);
  const W = new Float64Array(d * N);
  for (let i = 0; i < W.length; i++) W[i] = rng.normal() * std;
  return { d, N, W };
}

export const cloneRouter = (r) => ({ d: r.d, N: r.N, W: Float64Array.from(r.W) });

export function routerLogits(x, router) {
  const { d, N, W } = router;
  const z = new Float64Array(N);
  for (let a = 0; a < d; a++) {
    const xa = x[a];
    if (xa === 0) continue;
    for (let j = 0; j < N; j++) z[j] += xa * W[a * N + j];
  }
  return z;
}

/** Stable softmax of an array. */
export function softmaxOf(z) {
  let m = -Infinity;
  for (const v of z) if (v > m) m = v;
  const out = new Float64Array(z.length);
  let s = 0;
  for (let i = 0; i < z.length; i++) { out[i] = Math.exp(z[i] - m); s += out[i]; }
  for (let i = 0; i < out.length; i++) out[i] /= s;
  return out;
}

/** Indices of the k largest logits, largest first; a tie goes to the lower index. */
export function topK(z, k) {
  return Array.from(z, (v, i) => i).sort((a, b) => z[b] - z[a] || a - b).slice(0, k);
}

/**
 * Route one token. `mode`:
 *   'renorm': the gates are the softmax of the k chosen logits alone, so they sum to 1 (Shazeer et al., 2017, equation 3);
 *   'raw':    the gates are the probabilities of the softmax over all N experts, not renormalised (Fedus et al., 2021, equations 1 and 2),
 *             so they sum to less than 1 (to the probability the router put on the chosen experts); with k = 1 this is the Switch layer.
 */
export function routeToken(z, k, mode = 'renorm') {
  const probs = softmaxOf(z);
  const chosen = topK(z, k);
  let gates;
  if (mode === 'raw') gates = chosen.map((i) => probs[i]);
  else gates = Array.from(softmaxOf(chosen.map((i) => z[i])));
  return { logits: Array.from(z), probs: Array.from(probs), chosen, gates };
}

/**
 * Route a batch of tokens X (an array of vectors). Returns the routing of each token and the load statistics:
 *   counts[i]   how many of the T k choices went to expert i
 *   f[i]        counts[i] / (T k): the share of choices that expert i received (for k = 1 this is Switch's f_i)
 *   P[i]        the mean router probability of expert i over the tokens (Switch's P_i)
 *   aux         N sum_i f_i P_i, Switch's balance term without the factor alpha: 1 when both are uniform, larger when uneven
 *   maxOverMean the busiest expert's count divided by the mean count T k / N: 1 means a perfectly even load
 */
export function routeAll(X, router, k, mode = 'renorm') {
  const N = router.N;
  const tokens = X.map((x) => routeToken(routerLogits(x, router), k, mode));
  return { tokens, ...loadStats(tokens, N, k) };
}

export function loadStats(tokens, N, k) {
  const T = tokens.length;
  const counts = new Array(N).fill(0);
  const P = new Array(N).fill(0);
  for (const t of tokens) {
    for (const i of t.chosen) counts[i]++;
    for (let i = 0; i < N; i++) P[i] += t.probs[i] / T;
  }
  const f = counts.map((c) => (T > 0 ? c / (T * k) : 0));
  let aux = 0;
  for (let i = 0; i < N; i++) aux += f[i] * P[i];
  aux *= N;
  const mean = (T * k) / N;
  return { T, N, k, counts, f, P, aux, maxOverMean: mean > 0 ? Math.max(...counts) / mean : 0 };
}

/** The combination y = sum over the chosen experts of g_i E_i(x), as text, for the display ("0.62 E2(x) + 0.38 E0(x)"). */
export function combinationText(tok, digits = 2) {
  return tok.chosen.map((e, r) => `${tok.gates[r].toFixed(digits)}·E${e}(x)`).join(' + ');
}

// ----- the balancing pressure -----

/** N sum_i f_i P_i with f given (held fixed: the share of choices is not differentiable, as Fedus et al. note) and P from the router. */
export function auxLossWith(X, router, f) {
  const N = router.N;
  const P = new Array(N).fill(0);
  for (const x of X) {
    const p = softmaxOf(routerLogits(x, router));
    for (let i = 0; i < N; i++) P[i] += p[i] / X.length;
  }
  let s = 0;
  for (let i = 0; i < N; i++) s += f[i] * P[i];
  return N * s;
}

/** The gradient of auxLossWith with respect to W (a d x N array), by hand: dL/dz_tj = (N/T) p_tj (f_j - sum_i f_i p_ti), then dW = X^T dZ. */
export function auxGradient(X, router, f) {
  const { d, N } = router;
  const T = X.length;
  const grad = new Float64Array(d * N);
  for (const x of X) {
    const p = softmaxOf(routerLogits(x, router));
    let fp = 0;
    for (let i = 0; i < N; i++) fp += f[i] * p[i];
    for (let j = 0; j < N; j++) {
      const dz = (N / T) * p[j] * (f[j] - fp);
      for (let a = 0; a < d; a++) grad[a * N + j] += x[a] * dz;
    }
  }
  return grad;
}

/**
 * `steps` steps of gradient descent on the balance term. After every step the shares f are measured again from the new routing.
 * The step size is divided by the mean squared length of the tokens, so the same `lr` suits any token vectors.
 * Returns a new router (the input is not changed).
 */
export function applyBalancing(X, router, k, mode, steps, lr = 1) {
  const out = cloneRouter(router);
  if (steps <= 0 || X.length === 0) return out;
  const meanSq = X.reduce((s, x) => s + x.reduce((q, v) => q + v * v, 0), 0) / X.length || 1;
  for (let s = 0; s < steps; s++) {
    const { f } = routeAll(X, out, k, mode);
    const g = auxGradient(X, out, f);
    for (let i = 0; i < out.W.length; i++) out.W[i] -= (lr / meanSq) * g[i];
  }
  return out;
}
