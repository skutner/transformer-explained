// Everything the prose numbers of chapter 14 need, computed from the demo model and the engine. Nothing is typed into the HTML:
// the page has <span data-value="ch14-..."> and ui/values.js fills it from the map built here.

import { getDemoModel } from '../../model/demo.js';
import { t } from '../../ui/i18n.js';
import S from '../../i18n/ch14.js';
import { buildTrace, cacheSize, keyStability } from './trace.js';
import { kvPerToken, kvBytes, bytesText, int, sci, pieceLabel, closedForm, costConstants, sizesOf, cumulativeWork, tokenPasses } from './counts.js';
import { demoPreset, PAPER_PRESETS } from './memory.js';

export const RUNNING = 'The cat sat on the mat.';
/** The example text length of the prose (not a limit of any model). */
export const LONG_T = 100000;
/** Facts quoted from Kwon et al. (2023), section 3 (the 800 KB count): the 13B OPT model, 5120 wide, 40 layers, 2 bytes per number. */
export const OPT13B = { L: 40, d: 5120, bytes: 2 };
/** LLaMA (Llama 1) was trained on texts of at most 2048 tokens (Touvron et al., 2023, Llama 2, table 1: context length 2k). */
export const LLAMA1_CONTEXT = 2048;

const ratio = (a, b) => (b / a >= 10 ? (b / a).toFixed(0) : (b / a).toFixed(1));

export async function buildContext() {
  const { model, tokenizer: tok, manifest } = await getDemoModel();
  const cfg = model.config;
  const s = sizesOf(cfg);
  const demo = demoPreset(cfg, 4);
  const trace = buildTrace(model, tok, RUNNING);
  const N = trace.ids.length;
  const last = trace.steps[N - 1];
  const cum = (cache) => trace.steps.reduce((a, st) => {
    const w = cache ? st.withCache : st.without;
    return { kv: a.kv + w.kv, attn: a.attn + w.attn, rest: a.rest + w.rest, head: a.head + w.head, total: a.total + w.total };
  }, { kv: 0, attn: 0, rest: 0, head: 0, total: 0 });
  const yes = cum(true), no = cum(false);
  const size = cacheSize(trace.cache);
  const perToken = kvPerToken({ L: s.L, kv: s.kv, dh: s.dh });
  const mha = kvPerToken({ L: s.L, kv: s.H, dh: s.dh });
  const stabN = 3;
  const stab = keyStability(model, trace.ids, stabN);
  const stabNumbers = s.L * 2 * s.kv * stabN * s.dh;
  const { c, a } = costConstants(s);
  const closed = closedForm(s, N);

  const l7 = PAPER_PRESETS.llama7, l3 = PAPER_PRESETS.llama3;
  const l3mha = { ...l3, kv: 64 };
  const opt = { L: OPT13B.L, kv: 40, dh: OPT13B.d / 40, T: 1, bytes: OPT13B.bytes, batch: 1 };
  const optBytes = kvBytes(opt);
  const logitsStep = trace.steps[N - 1];

  // The values that carry the unit word "bytes" ("2.62 MB", "512 bytes") are built again on a language change.
  const makeValues = (bytesWord) => {
    const bt = (n) => bytesText(n, bytesWord);
    return {
    // the demo model
    'ch14-d': String(cfg.dModel), 'ch14-h': String(cfg.nHeads), 'ch14-hkv': String(cfg.nKVHeads), 'ch14-L': String(cfg.nLayers),
    'ch14-dhead': String(s.dh), 'ch14-ctx': String(cfg.contextLength), 'ch14-V': int(cfg.vocabSize), 'ch14-m': int(s.m),
    'ch14-L-last': String(cfg.nLayers - 1),
    // the running example
    'ch14-n': String(N), 'ch14-n-last': String(N - 1), 'ch14-pieces': trace.pieces.map(pieceLabel).join(' / '),
    'ch14-passes-yes': int(tokenPasses(N, true)), 'ch14-passes-no': int(tokenPasses(N, false)),
    'ch14-passes-saved': int(tokenPasses(N, false) - tokenPasses(N, true)),
    'ch14-passes-ratio': ratio(tokenPasses(N, true), tokenPasses(N, false)),
    'ch14-passes-ctx-yes': int(tokenPasses(cfg.contextLength, true)), 'ch14-passes-ctx-no': int(tokenPasses(cfg.contextLength, false)),
    'ch14-work-ratio-ctx': ratio(cumulativeWork(s, cfg.contextLength, true).total, cumulativeWork(s, cfg.contextLength, false).total),
    'ch14-first-runs': String(N), 'ch14-second-runs': String(N - 1),
    // the engine's work, counted from its tape
    'ch14-work-yes': int(yes.total), 'ch14-work-no': int(no.total), 'ch14-work-ratio': ratio(yes.total, no.total),
    'ch14-kv-yes': int(yes.kv), 'ch14-kv-no': int(no.kv),
    'ch14-attn-yes': int(yes.attn), 'ch14-attn-no': int(no.attn), 'ch14-attn-ratio': ratio(yes.attn, no.attn),
    'ch14-rest-yes': int(yes.rest), 'ch14-rest-no': int(no.rest),
    'ch14-head-yes': int(yes.head), 'ch14-head-no': int(no.head),
    'ch14-last-step-yes': int(last.withCache.total), 'ch14-last-step-no': int(last.without.total),
    'ch14-first-step': int(trace.steps[0].withCache.total),
    'ch14-attn-step-yes': int(last.withCache.attn), 'ch14-attn-step-no': int(last.without.attn),
    'ch14-mlp-token': int(s.mats * s.d * s.m * s.L), 'ch14-kv-token': int(2 * s.L * s.d * s.kv * s.dh),
    'ch14-head-token': int(s.d * s.V),
    'ch14-mu': String(s.mats), 'ch14-c': int(c), 'ch14-a': int(a), 'ch14-cross': int(c / a), 'ch14-closed-yes': int(closed.cache), 'ch14-closed-no': int(closed.noCache),
    'ch14-sum-n': int((N * (N + 1)) / 2), 'ch14-sum-sq': int((N * (N + 1) * (2 * N + 1)) / 6),
    // the cache and the logits
    'ch14-logit-diff': sci(trace.maxDiff), 'ch14-logit-diff-last': sci(logitsStep.diff),
    'ch14-stab-n': String(stabN), 'ch14-stab-diff': stab === 0 ? '0' : sci(stab), 'ch14-stab-count': int(stabNumbers),
    // memory of the demo model
    'ch14-kvtok': int(perToken), 'ch14-kvtok-mha': int(mha), 'ch14-kvtok-bytes': int(perToken * 4), 'ch14-kvtok-layer': int(s.kv * s.dh),
    'ch14-bytes-demo': '4',
    'ch14-cache-numbers': int(size.numbers), 'ch14-cache-bytes': int(size.bytes), 'ch14-cache-tokens': String(size.tokens),
    'ch14-demo-full': bt(kvBytes(demo)), 'ch14-demo-full-n': int(kvPerToken(demo) * demo.T),
    // the big models
    'ch14-l7-ctx': int(LLAMA1_CONTEXT), 'ch14-l7-L': String(l7.L), 'ch14-l7-kv': String(l7.kv), 'ch14-l7-dh': String(l7.dh), 'ch14-l7-d': int(l7.kv * l7.dh),
    'ch14-l7-tok': int(kvPerToken(l7)), 'ch14-l7-tok-bytes': bt(kvPerToken(l7) * l7.bytes),
    'ch14-l7-total': bt(kvBytes(l7)), 'ch14-l7-total-n': int(kvBytes(l7)),
    'ch14-l3-L': String(l3.L), 'ch14-l3-kv': String(l3.kv), 'ch14-l3-h': '64', 'ch14-l3-dh': String(l3.dh), 'ch14-l3-d': int(8192),
    'ch14-l3-tok': int(kvPerToken(l3)), 'ch14-l3-tok-bytes': bt(kvPerToken(l3) * l3.bytes),
    'ch14-l3-total': bt(kvBytes(l3)), 'ch14-l3-total-n': int(kvBytes(l3)),
    'ch14-l3-mha-tok': int(kvPerToken(l3mha)), 'ch14-l3-mha-total': bt(kvBytes(l3mha)),
    'ch14-l3-ratio': String(l3mha.kv / l3.kv),
    'ch14-l3-long-n': int(LONG_T), 'ch14-l3-long': bt(kvBytes({ ...l3, T: LONG_T })), 'ch14-l3-long-mha': bt(kvBytes({ ...l3mha, T: LONG_T })),
    'ch14-l3-batch': '16', 'ch14-l3-batch-total': bt(kvBytes({ ...l3, batch: 16 })),
    'ch14-example-T': int(l3.T), 'ch14-bytes-big': String(l3.bytes),
    'ch14-l3-vs-l7': bt(kvPerToken(l3) * l3.bytes), 'ch14-l7-vs-l3': bt(kvPerToken(l7) * l7.bytes),
    // the OPT-13B example of Kwon et al.
    'ch14-opt-bytes': int(optBytes), 'ch14-opt-kib': int(optBytes / 1024), 'ch14-opt-per': int(kvPerToken(opt)), 'ch14-opt-d': int(OPT13B.d),
    'ch14-opt-L': String(OPT13B.L),
    };
  };
  const values = makeValues(t(S, 'ch14-unit-bytes'));

  const extra = {
    model, tok, manifest, cfg, s, demo, trace, values,
    /** The prose values again, with the "bytes" word of the current language (call it from onLangChange). */
    refreshValues: () => Object.assign(values, makeValues(t(S, 'ch14-unit-bytes'))),
    measured: { yes, no, cacheSize: size, stab, stabN, closed },
    cum: (t, cache) => cumulativeWork(s, t, cache),
  };
  return extra;
}
