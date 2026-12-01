// Chapter 17: the DPO loss on one preference pair, from four log-probabilities. No page code.
//
//   loss = -log sigma( beta * (log pi(y_w|x) / pi_ref(y_w|x))  -  beta * (log pi(y_l|x) / pi_ref(y_l|x)) )
//
// A log-probability of a continuation is the sum of the log-probabilities of its tokens (sequenceLogProb in lora-core.js).

export const sigmoid = (z) => 1 / (1 + Math.exp(-z));
/** log(1 + e^z) without overflow. -log sigma(z) = softplus(-z). */
export const softplus = (z) => (z > 30 ? z : Math.log1p(Math.exp(z)));

/**
 * policy and ref: { preferred, other }, the log-probability each model gives to the preferred and to the other
 * continuation. Returns the two log-ratios, the margin beta * (difference of the two), the loss and the implied
 * probability that the preferred one wins.
 */
export function dpoTerms({ policy, ref, beta }) {
  const logRatioPreferred = policy.preferred - ref.preferred;
  const logRatioOther = policy.other - ref.other;
  const margin = beta * (logRatioPreferred - logRatioOther);
  return { logRatioPreferred, logRatioOther, margin, loss: softplus(-margin), pPreferred: sigmoid(margin) };
}
