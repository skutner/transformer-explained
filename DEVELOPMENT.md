# Development contracts

This file is the shared contract for everyone building this site. `PLAN.md` says **what** to build and why; this file fixes **how the parts fit together**. If you need to change a contract here, say so in your report instead of silently diverging.

Hard rules:
- No third-party code, no CDN, no npm packages in the repo, no web fonts, no build step. Plain HTML, CSS, ES modules.
- Everything GitHub Pages serves lives under `docs/`. The site is served under the path `/transformer-explained/`, so **every link and import is relative**.
- The engine (`docs/assets/js/engine/`) is DOM-free: it must import and run in Node 25 (`node --test`) and in a module Web Worker.
- Text the user sees never lives only in JS code: it goes through i18n (section 4).
- Responsive at every width from 375 px to 1920 px+ (PLAN.md section 7).

## 1. Repo layout

```
docs/                         GitHub Pages root (served as /transformer-explained/)
  index.html                  Home
  chapters/NN-slug.html       chapters 01..17
  playground/toy.html  gpt.html
  manifest.webmanifest  icons/
  assets/css/site.css         single stylesheet entry (may @import partials in assets/css/)
  assets/js/engine/           DOM-free engine (section 2)
  assets/js/ui/               page shell + reusable UI components (section 3)
  assets/js/i18n/             string tables (section 4)
  assets/js/widgets/          one module per chapter widget set: ch01-tokenization.js, ...
  assets/js/worker/           training worker
  assets/data/                training texts + SOURCES.md
test/                         node --test (fast);  test/slow/ (slow)
tools/                        serve.mjs, check-pages.mjs, i18n-parity.mjs, bench-engine.mjs, ...
```

## 2. Engine API (`docs/assets/js/engine/`, entry `index.js` re-exports everything)

**Numbers.** `config.ArrayType` (default `Float32Array`; tests set `Float64Array` via `setArrayType(Float64Array)`). All tensor data is a flat typed array in row-major order.

**rng.js**: `makeRng(seed)` → `{ next() /*[0,1)*/, normal(), int(n), shuffle(arr) }`. Deterministic within one JavaScript engine: `next()` and `int()` are bit-identical everywhere, while `normal()`, `exp` and `tanh` may differ in the last digits between engines (V8 in Chrome and Node, JavaScriptCore in Safari). Displayed numbers are rounded, so this never shows on a page.

**tensor.js**: `class Tensor { data, shape, grad /*same-size array or null*/, requiresGrad, op /*string*/, inputs /*Tensor[]*/, path /*module path string*/, id /*increasing int*/, meta /*object*/ }`.
Factories: `tensor(arrayOrNested, shape?, {requiresGrad})`, `zeros(shape)`, `ones(shape)`, `randn(shape, rng, std)`, `fromArray`. Methods: `size`, `item()`, `toArray()` (nested), `backward()` (seeds grad 1 on a scalar, then runs the reverse topological order), `zeroGrad()`.

**Tape.** Every op creates its output via one internal helper that sets `op`, `inputs`, `path` (current scope) and a `_backward` closure. Recording for visualisation:
`const { result, tape } = record(() => model.forward(ids))`, where `tape.nodes` is an ordered list of `{ id, op, inputs: [ids], tensor, path, shape, meta }` and includes leaf parameters/inputs as `op: 'param' | 'input'`. Scopes: `scope('block0.attn', () => …)`; module forward calls are wrapped automatically so paths look like `block0.attn.q`, `block0.mlp.up`, `lm_head`.

**ops.js** (all differentiable, gradient-checked):
`add, sub, mul, div` (same shape, or broadcast of a trailing-dims tensor such as bias `[n]` over `[..., n]`), `addScalar, mulScalar, neg`, `matmul(a, b)` (`[m,k]@[k,n]`, `[...,m,k]@[k,n]`, and batched `[...,m,k]@[...,k,n]`), `transpose(x, d1, d2)`, `reshape(x, shape)`, `permute(x, order)`, `sum(x, axis?)`, `mean(x, axis?)`, `exp, log, sqrt, tanh`, `relu, gelu` (tanh approximation), `silu`, `softmax(x)` (last dim), `logSoftmax(x)`, `causalMask(scores)` (sets future positions to −Infinity before softmax; gradient zero there), `embedding(weight, ids)` (ids: Int32Array + shape), `rmsnorm(x, weight, eps)`, `layernorm(x, weight, bias, eps)`, `rope(x, positions, base)` (x `[B,H,T,D]`, rotates pairs `(2i, 2i+1)`), `repeatKV(x, nRep)` (GQA), `concat(tensors, axis)`, `slice(x, axis, start, end)`, `crossEntropy(logits, targets, mask?)` → scalar mean over unmasked positions.
Plus non-differentiable helpers: `onlineSoftmax(array)` (FlashAttention's running max/sum algorithm; must equal `softmax`), `roundToFp16(x)`, `roundToBf16(x)`.

**nn.js**: `class Module { parameters() /*[{name, tensor}]*/, namedParameters(), zeroGrad(), stateDict(), loadStateDict() }`.
`Embedding(n, d)`, `Linear(in, out, {bias})`, `RMSNorm(d)`, `LayerNorm(d)`, `Attention(cfg)`, `MLP(cfg)`, `Block(cfg)`, `GPT(cfg)`.
`GPT` config (all fields have defaults):
```
{ vocabSize, contextLength, dModel, nLayers, nHeads, nKVHeads /*= nHeads → MHA; 1 → MQA*/,
  mlpHidden, mlp: 'gelu'|'relu'|'swiglu', norm: 'layernorm'|'rmsnorm', normPlacement: 'pre'|'post',
  positions: 'learned'|'sinusoidal'|'rope'|'none', ropeBase: 10000, tieEmbeddings: false,
  bias: false, initStd: 0.02, seed }
```
Architecture presets exported as `ARCH`:
- `ARCH.original2017`: layernorm, post-norm, sinusoidal positions, relu, MHA, bias. This is the decoder side of Vaswani et al. 2017.
- `ARCH.gpt2`: layernorm, pre-norm, learned positions, gelu, MHA, bias, tied embeddings.
- `ARCH.modern`: rmsnorm, pre-norm, rope, swiglu, GQA, no bias. This is the Llama-style family.

Each is a partial config merged over the sizes. The "2017 style" switch of PLAN.md offers these three.
`gpt.forward(ids /*Int32Array*/, B, T, {cache, startPos, recordAttention})` → logits `[B,T,V]`.
`gpt.loss(ids, targets, B, T, mask?)` → scalar tensor.
When `recordAttention` is true, each `Attention` keeps `lastAttention` (softmax probabilities, `[B,H,T,T]`, plain typed array + shape).
`gpt.createCache()` → KV cache object; `gpt.generate(promptIds, n, sampler, rng, {useCache})` → Int32Array.
`gpt.paramCount()`, `gpt.toJSON()` / `GPT.fromJSON(json)` (weights as base64 of Float32 bytes).

**lora.js**: `applyLoRA(model, {rank, alpha, targets: ['attn.q','attn.v'], rng})` freezes the base params and adds trainable `A` (rank×in, small random) and `B` (out×rank, zeros). `mergeLoRA(model)`.

**optim.js**: `SGD({lr, momentum})`, `Adam({lr, betas, eps})`, `AdamW({lr, betas, eps, weightDecay})`, all with `.step(params)` and `.state`. `warmupCosine({warmupSteps, totalSteps, maxLr, minLr})(step)` → lr. `clipGradNorm(params, maxNorm)` → total norm before clipping.

**tokenizer.js**: `CharTokenizer.fromText(text)` → `{ vocab, encode(str) → Int32Array, decode(ids) → str, vocabSize }`. `BPETokenizer.train(text, numMerges, {byteLevel: true, onMerge})` records every merge (`{pair, newId, count}`) so the widget can replay them; `encode`, `decode`, `merges`, `vocab`.

**sampling.js**: `sample(logits /*Float32Array*/, {temperature, topK, topP}, rng)` → id; `greedy(logits)`; `probabilities(logits, opts)` (for widgets; shows the filtered, renormalised distribution).

**quant.js**: `quantizeTensor(t, bits /*8|4*/, {axis})` (symmetric; one scale per output channel, i.e. per column of a Linear weight, axis −1; per row for embeddings, axis 0) → `{q, scale, dequant, axis}`; `quantizeModel(model, bits)` → a copy whose `quantization.bytesQuantized` counts the stored integers only (add 4 bytes per float32 scale for the full size).

**data.js**: `makeBatches(ids, B, T, rng)` → `{x, y}` Int32Arrays; `splitTrainVal(ids, frac)`.

Performance: plain typed-array loops (i-k-j matmul order), no per-element closures, no per-element allocations. `tools/bench-engine.mjs` reports training steps/second for each preset in Node.

## 3. Page shell and UI components (`docs/assets/js/ui/`)

**Every page** is static HTML with this shape (nested pages set `data-root="../"`, the home page `data-root="./"`):
```html
<!doctype html>
<html lang="en" data-root="../" data-page="ch03">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <title>…</title>
  <link rel="stylesheet" href="../assets/css/site.css">
  <link rel="manifest" href="../manifest.webmanifest">
  <script type="module" src="../assets/js/ui/page.js"></script>
  <script type="module" src="../assets/js/widgets/ch03-attention.js"></script>
</head>
<body>
  <main id="site-content">
    <article class="chapter">
      <h1 data-i18n="ch03-title" lang="en">Attention</h1>
      <div data-i18n="ch03-p1" lang="en"><p>…</p></div>
      <div class="widget" data-widget="attention-scores"></div>
      <details class="math-details"> <summary data-i18n="ch03-md1-sum" lang="en">Math details: …</summary>
        <div data-i18n="ch03-md1" lang="en"> … <div class="tex display">\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V</div> … </div>
      </details>
    </article>
  </main>
</body>
</html>
```
`page.js` builds everything else at load: the top bar, `#menu-button`, `#site-sidebar` (chapter list from `chapters.js`, progress, language switch), `#page-outline` (from `h2`/`h3`), previous/next links, renders every `.tex` element to MathML via `tex2mathml.js`, applies the language (section 4), and marks the page visited in `localStorage`.

**Layout by width** (CSS media queries; `page.js` also sets `document.documentElement.dataset.layout` to `phone` | `tablet` | `desktop` via `matchMedia`, for checks and widgets):
- `phone`: width < 700. `#site-sidebar` is hidden until opened by `#menu-button` as a full-height sheet.
- `tablet`: 700 ≤ width < 1100. Sidebar slides in from the left via `#menu-button`.
- `desktop`: width ≥ 1100. `#site-sidebar` always visible, `#menu-button` hidden. `#page-outline` visible at ≥ 1400.

**chapters.js** (DOM-free so Node tools can import it): `export const CHAPTERS = [{ id: 'ch01', file: 'chapters/01-tokenization.html', part: 1, title: {en, ro}, status: 'ready'|'planned' }, …]`, `export const PARTS = [...]`, `export const PLAYGROUNDS = [{ id: 'toy', file: 'playground/toy.html', title: {en, ro}, status }, { id: 'gpt', … }]`, `export const HOME = { id: 'home', file: 'index.html', … }`, `export const DEV_PAGES = [{ id: 'dev-components', file: 'dev/components.html' }]`.
- `planned` entries appear in the sidebar greyed out as "coming soon" with no link, and the checker skips them. A chapter is switched to `ready` only when its page exists and passes the checks.
- `DEV_PAGES` are never linked from the site; the checker includes them with `--include-dev`.

**Components** (each a small ES module, responsive by the width it is given, using `ResizeObserver` where layout depends on width):
- `detail-panel.js`: `openDetail({title, content /*Node*/})` is a bottom sheet on phone and a side panel on tablet and desktop. Escape, close button and swipe-down (phone) close it.
- `tooltip.js`: `attachTooltip(el, getContent)` shows on hover and focus for mouse and keyboard, and on tap for touch. Tap elsewhere closes it.
- `heatmap.js`: `new Heatmap(container, {rows, cols, values, rowLabels, colLabels, diverging, format})`, with `.update(values)`. Canvas at the device pixel ratio. Hover or tap a cell shows its value. Optional "show numbers" mode for small matrices.
- `plot.js`: `new LinePlot(container, {series, xLabel, yLabel})`, `.push(seriesId, x, y)`. A crosshair tooltip per the dataviz rules.
- `svg.js`: small helpers to build SVG (`el(tag, attrs, children)`, arrows, boxes, labels) used by diagrams.
- `controls.js`: slider (≥ 44 pt handle on touch, step buttons), toggle, segmented control, button, all keyboard accessible.
- `graph-view.js`: architecture diagram plus computation graph from a `tape` (PLAN.md section 6). Built in milestone 2.
- `tex2mathml.js`: `texToMathML(tex, {display})` returns a MathML string. Supported subset: identifiers and numbers, `^ _ {}`, `\frac \sqrt \sum \prod \int`, Greek letters, `\mathbf \mathrm \text \operatorname \mathbb`, `\left( \right)` and other delimiters, `\begin{bmatrix}…\end{bmatrix}` / `pmatrix`, `\cdot \times \odot \le \ge \ne \approx \in \to \infty \partial \nabla \ldots \cdots \top \max \exp \log \hat \tilde \bar`, and spacing `\, \; \quad`. Unknown commands render as red text (never throw).
- `i18n.js`: section 4.
- `shortcuts.js`: global keyboard shortcuts (`/` focuses chapter search, `?` opens the list) plus `registerShortcut(key, label, fn)` for widgets.

Widget mount: chapter widget modules find their `.widget[data-widget="…"]` elements and mount into them. A widget must work at every layout, take its strings from i18n, and never cause horizontal page scroll. Wide inner content scrolls inside a `.scroll-x` box.

**Stable selectors for checks**: `#site-content`, `#site-sidebar`, `#menu-button`, `#page-outline`, `.widget`, `.math-details`, `.scroll-x`, `[data-detail-panel]`, `html[data-layout]`, `html[data-lang]`.

**Design tokens** (CSS custom properties in `assets/css/tokens.css`): type scale, spacing, radii, colors for light and dark (via `prefers-color-scheme`), touch size `--touch: 44px`, safe areas, and semantic diagram colors that all diagrams use: `--c-token`, `--c-embed`, `--c-query`, `--c-key`, `--c-value`, `--c-attn`, `--c-mlp`, `--c-norm`, `--c-residual`, `--c-forward`, `--c-backward` (gradients), `--c-param`, plus sequential and diverging ramps for heatmaps.

## 4. Two languages

- Prose: every user-visible text block in HTML has `data-i18n="<unique-key>"` and `lang="en"`. The Romanian counterpart is a sibling element with the same `data-i18n` key and `lang="ro"`. Keys are unique per site and prefixed by page id (`ch03-…`, `home-…`, `toy-…`).
- Strings in JS (widget labels, diagram labels, buttons, alt text): tables in `docs/assets/js/i18n/<page-or-component>.js`, each with `export default { key: { en: '…', ro: '…' } }`. Keys are prefixed the same way. `ro` may be absent during the English phase.
- `i18n.js`: `getLang()` (from `?lang=` then `localStorage` then `en`), `setLang(l)`, `t(table, key)` (falls back to `en`), `onLangChange(fn)`. `page.js` sets `html[data-lang]` and shows, for each key, the block in the current language, falling back to English when the Romanian block is missing.
- Links keep `?lang=ro` when it is set.

### Romanian: style and glossary (every translator follows this)

- **Voice:** friendly and plain, second person singular (tu): "Încearcă", "Apasă", "Observă". Short sentences, like the English. Translate the meaning, not word for word; keep every hedge, number reference and caveat of the English.
- **Letters:** ș ț Ș Ț with a comma below (U+0219, U+021B, U+0218, U+021A), never the cedilla forms ş ţ. Quotes „…” (U+201E … U+201D).
- **Numbers:** exactly as section 8 says, unchanged from English (decimal point, narrow space for 5+ digits). Never rewrite a number or a `data-value` span; never translate the content of `<code>`, token pieces (`␣cat` stays `␣cat`), identifiers, file names or TeX symbols. Words inside TeX `\text{…}` are translated.
- **Examples:** an example about the demo model's English text stays in English (the model learned English and Romanian sentences); where a widget offers a Romanian example, the Romanian prose uses it.
- **Citations:** authors, titles and venues stay as they are; "Published in X (2024)" becomes "Publicat în X (2024)"; "et al." stays.
- **English loanwords** take the hyphen before Romanian endings when the English spelling is kept: embedding-ul, embedding-uri. "token" is adapted: tokenul, tokenuri.
- **Counts (de):** in HTML write `<span data-value="ch01-n-chars" data-de></span> caractere` (the attribute, never a hand-written "de"): `ui/values.js` adds " de" when the number needs it (20 or more, ending in 00 or 20–99). In JS strings word a count so that any number is grammatical: a label before the number ("Tokenuri: {n}", "operații: {n}") or "alte {n}", "cele {k} mai mari".
- **Names:** chapter and page names exactly as in `chapters.js` (Capitolul 3 is „Atenția”, the playgrounds are „Modelul-jucărie, pas cu pas” and „GPT în miniatură”). Cross-references read "Capitolul 9", "Capitolele 3, 4 și 5".
- **Pattern files (the pilot, 1 Dec 2026):** docs/index.html, docs/chapters/01-tokenization.html and docs/assets/js/i18n/home.js, ch01.js, graph-view.js. Further choices made there: widget → widget-ul, widget-uri; id → id-ul, id-uri ("Id" as a column header); engine → motor de calcul; UI verbs as imperatives (Resetează, Pornește, Pauză, Îmbină, Pas); button names quoted in prose with „…”. The running example is translated in brackets at its first use on a page: „The cat sat on the mat.” („Pisica stă pe covor.”); free word examples that the model does not compute may become Romanian.
- **Hyphens:** type an ordinary hyphen; a final pass turns the hyphens of loanword endings and short clitics (id‑uri, MLP‑ul, i‑a, într‑o) into non-breaking hyphens.
- **Check:** `node tools/i18n-structure.mjs docs <your files>` must report 0 errors (same tags, attributes, data-value keys, TeX, code, links, digits and narrow spaces in each pair; no cedilla letters; „ and ” balanced), and `node tools/i18n-parity.mjs` 0 missing for your files.
- **Settled after the first full translation (1 Dec 2026)**, where translators had chosen differently: bias → bias (bias-ul, bias-uri), glossed once per page as „termenul liber (bias)”; gain → câștig (gain); gradient clipping → limitarea gradientului (gradient clipping); multiply-add → înmulțire-adunare (înmulțiri-adunări); fold-out → casetă (the „Detalii matematice” boxes); slider → glisor; seed → sămânță (seed); norm (the layer) → normalizare, final norm → normalizarea finală; unembedding → unembedding (unembedding-ul); weight tying → legarea ponderilor (weight tying); encoder/decoder → codificator (encoder) / decodificator (decoder); key/value head → cap cheie/valoare; prefill/decode → preumplere (prefill) / decodare (decode); draft/target model → modelul de ciornă / modelul țintă; playground → teren de joacă; in TeX, `d_{\text{head}}` keeps "head" (it is a symbol name, as the widgets print `d_head`).
- **Glossary** (use these, and introduce the English term once in brackets where readers will meet it elsewhere):

| English | Română |
|---|---|
| token, tokenization, tokenizer | token (tokenuri), tokenizare, tokenizator |
| vocabulary, merge (BPE) | vocabular, îmbinare |
| byte | octet (octeți) |
| embedding, embedding table | embedding (embedding-uri), tabelul de embedding-uri |
| vector, dimension, matrix, dot product | vector (vectori), dimensiune, matrice, produs scalar |
| attention, self-attention, attention head | atenție, auto-atenție, cap de atenție (capete de atenție) |
| query, key, value | interogare (query), cheie (key), valoare (value); literele Q, K, V rămân |
| score, attention weights | scor, ponderi de atenție |
| causal mask | mască cauzală |
| multi-head attention, grouped-query attention | atenție cu mai multe capete, atenție cu interogări grupate (GQA) |
| positional encoding, rotary embeddings (RoPE) | codificare pozițională, RoPE (codificare prin rotație) |
| MLP, hidden layer, activation, neuron | MLP, strat ascuns, activare, neuron |
| residual stream, residual connection | fluxul rezidual, conexiune reziduală |
| normalization (LayerNorm, RMSNorm) | normalizare (LayerNorm, RMSNorm) |
| block, layer | bloc, strat |
| logits, probability | logiți, probabilitate |
| loss, cross-entropy, nats | pierdere (funcția de pierdere), entropie încrucișată, nats |
| gradient, forward pass, backward pass, backpropagation | gradient (gradienți), trecerea înainte, trecerea înapoi, propagarea înapoi (backpropagation) |
| chain rule, computation graph | regula lanțului, graf de calcul |
| parameters, weights (of the model) | parametri, ponderi |
| optimizer, learning rate, momentum, weight decay | optimizator, rată de învățare, impuls (momentum), atenuarea ponderilor (weight decay) |
| warm-up, learning-rate schedule | încălzire, programul ratei de învățare |
| step, batch, epoch | pas, lot (batch), epocă |
| training, to train, validation, held-out text | antrenare, a antrena, validare, text de validare (pus deoparte) |
| overfitting, mixed precision | supraînvățare (overfitting), precizie mixtă |
| inference, generation, sampling, temperature | inferență, generare, eșantionare, temperatură |
| greedy decoding, top-k, nucleus (top-p) | decodare lacomă, top-k, eșantionare nucleu (top-p) |
| KV cache, context window | cache-ul KV, fereastra de context |
| quantization, speculative decoding | cuantizare, decodare speculativă |
| data / tensor / pipeline parallelism | paralelism de date / de tensori / pe etape (pipeline) |
| mixture of experts, router | amestec de experți (MoE), router |
| fine-tuning, instruction tuning | ajustare fină (fine-tuning), ajustare pe instrucțiuni |
| reward model, policy, preference | model de recompensă, politică, preferință |
| chat template, demo model | șablon de chat, modelul demonstrativ |

## 5. Checks (tools/)

- `node tools/serve.mjs [--port 8765]` serves `docs/` at `http://localhost:8765/transformer-explained/` (and redirects `/` to it), with correct MIME types (`.js` `.mjs` → `text/javascript`, `.webmanifest`, `.svg`, `.json`, `.txt`, `.woff2`), and 404 otherwise.
- `node tools/check-pages.mjs <base-url> [--sizes all|phone|tablet|desktop] [--lang en|ro|all] [--only <id>] [--screens <dir>]` drives the installed Google Chrome headless over the DevTools protocol (Node's built-in `WebSocket`; no npm packages). Pages come from `chapters.js` (`CHAPTERS` plus `PLAYGROUNDS` plus home). The sizes, assertions and screenshots are those in PLAN.md section 9. Exit code 0 only if every assertion passes. Playground pages may expose `window.__check = { async run() → {ok, details} }`, which the checker calls when present.
- Language switch: besides the fresh-load rows, `check-pages` runs one `lang-switch` row per page (1440x900 light, every `<details>` open; skip with `--no-langswitch`). It loads `?lang=en`, clicks RO and then EN in the sidebar (`.sb-lang`), with no reload, and after each click asserts `html[lang]`/`html[data-lang]`, the shown block of each `data-i18n` pair that has a `lang="ro"` sibling, no unmounted `.widget[data-widget]`, no horizontal overflow, no new console errors, exceptions or failed requests (collected until a short quiet period after the reads), and that no visible text node or `aria-label`/`title`/`placeholder` still equals a string of the other language. The stale-string set comes from the `assets/js/i18n/*.js` tables the page itself loaded; strings with `{placeholders}`, equal strings, untranslated entries and text equal to a visible `[data-i18n]` block (a heading mirrored in the outline) are ignored. Last, every `span[data-value]` (computed prose) is compared with a fresh `?lang=ro` load, skipping keys that differ between two fresh loads (timings). A widget that builds labels once with `t()` and does not subscribe with `onLangChange` fails as soon as that string has a Romanian text.
- `node tools/check-webkit.mjs <base-url|local> [--only <id,...>] [--lang en|ro] [--sizes desktop,phone] [--no-screens] [--no-page-check] [--quiet <ms>]` runs the same in-page probe in Playwright's WebKit (the Safari engine) at 1440x900 and at 440x956 (iPhone emulation: touch, DPR 3, iPhone user agent). It asserts no console errors, exceptions or failed requests, the language, TeX rendered as MathML, no horizontal scroll, no clipped overflow, no text under 12 px, no input under 16 px, mounted widgets and (phone) touch targets of 44x44, and runs `window.__check.run()` (180 s limit; playground pages are waited for) on the first size. Playwright is not a repo dependency: it lives in `~/work/transformer-explained-devtools` (or `$TE_DEVTOOLS`; `npm install playwright && npx playwright install webkit`). The phone rows pin the root text size to 17 px because macOS WebKit resolves `font: -apple-system-body` to 13 px while iOS gives 17 px at the default Text Size, which would misjudge text and touch-target sizes. An empty `--sizes` or a run of zero rows is an error.
- `node tools/i18n-parity.mjs` lists English units without Romanian counterparts (HTML blocks and string tables) and prints a count. With `--strict` the exit code is 1 when any are missing.
- `node tools/i18n-structure.mjs docs <files>` checks that every Romanian block and string keeps the structure of its English twin: the same tags and attributes (except translated ones and `data-de`), the same data-value keys, TeX outside `\text{}`, code, links, digits and narrow spaces; no cedilla letters; „ and ” balanced; the same {placeholders}. Exit code 1 on any error.
- `node tools/text-nbsp.mjs [--write]` keeps short plain-text formulas together in both languages (64 × 64, p = 0.5, 1 × 10⁻⁸, 40 %). Longer chains retain wrap points on narrow screens. The tool skips code and TeX. Run it without arguments to preview changes or with `--write` to apply them.
- `node tools/i18n-nbhyphen.mjs [--write]` makes the hyphens of short joins in Romanian text non-breaking (U+2011: id‑uri, MLP‑ul, într‑o), so a line never ends inside them. Run it with `--write` after editing Romanian text; it is idempotent.
- `node --test "test/*.test.mjs"` runs the fast suite (must stay under about 60 s). `node --test "test/slow/*.test.mjs"` runs the slow suite.

## 6. Writing style for content

- Plain words first. Short sentences. Explain every term the first time it appears. Use the running example "The cat sat on the mat." (RO "Pisica stă pe covor.").
- Story first, then the picture, then "Math details" for exact equations, shapes and a worked example whose numbers come from the engine with a fixed seed. Never hand-typed numbers.
- Every chapter ends with "Try it" links and a "Sources" list of primary papers (arXiv links).
- Don't overclaim. When something differs between models, say "many modern models" and name examples only when sure.

## 7. Building a chapter (milestone 1 onward)

This section is frozen before chapter work starts; chapter writers follow it exactly.

**Files a chapter owns** (`NN` = 01..17; `slug` as in `chapters.js`):
- `docs/chapters/NN-slug.html`: the page.
- `docs/assets/js/widgets/chNN-slug.js`: all of the chapter's widgets, in one module. It may import helper modules it creates under `docs/assets/js/widgets/chNN/`.
- `docs/assets/js/i18n/chNN.js`: the chapter's widget and diagram strings (`export default { key: { en } }`; `ro` is added in milestone 7).
- Optional `docs/assets/css/widgets/chNN.css`, linked from the page. Use the shared tokens and classes first.

Shared files (everything else) are not edited by chapter writers. Ask for a change in your report instead. The coordinator switches the chapter's `status` to `'ready'` in `chapters.js` after its checks pass.

**`<head>`**: copy `docs/index.html`'s head with these changes:
- every relative URL gets a `../` prefix;
- `data-root="../"` and `data-page="chNN"` on `<html>`;
- title `N. Chapter title · Transformers, explained`;
- a one-sentence `description`;
- a second module script `../assets/js/widgets/chNN-slug.js`;
- the optional chapter CSS.

**`<body>` skeleton:**
```html
<main id="site-content">
  <article class="chapter">
    <div class="where-strip" data-stage="attention"></div>
    <h1 data-i18n="ch03-title" lang="en">Attention</h1>
    <div class="lead" data-i18n="ch03-goal" lang="en"><p>One-sentence goal from CONTENT.md.</p></div>
    <h2 data-i18n="ch03-h-problem" lang="en">The problem</h2>
    <div data-i18n="ch03-problem" lang="en"><p>…</p></div>
    <div class="widget" data-widget="ch03-attention-steps"></div>
    <details class="math-details">
      <summary data-i18n="ch03-md1-sum" lang="en">Math details: scaled dot-product attention</summary>
      <div data-i18n="ch03-md1" lang="en"><p>…</p><div class="tex display">…</div><p>With the numbers from the widget: the score is <span data-value="ch03-score-cat-sat"></span>.</p></div>
    </details>
    …
    <h2 data-i18n="ch03-h-sources" lang="en">Sources</h2>
    <div data-i18n="ch03-sources" lang="en"><ol class="sources"><li><a href="https://arxiv.org/abs/1706.03762">Vaswani et al. (2017). Attention Is All You Need.</a></li></ol></div>
  </article>
</main>
```
The `where-strip` stage is one of `text, tokens, embeddings, attention, mlp, norm, output, loss, backward, update, generate, scale, chat`. "Try it" links into the playgrounds are added in milestone 3, when the playgrounds exist.

**Components** (`docs/assets/js/ui/`; read a component's source before using it):
- `svg.js`: `mountDiagram(host, build)` draws a diagram at the width it is given. `build(width)` returns an `svg(...)`; never let a viewBox scale text below 12 px; give narrow widths a stacked layout. Helpers: `svg, el, g, line, rect, circle, path, label, box(x,y,w,h,{kind,text,sub}), dot, arrow, curve, stream, legend`. `KINDS` are the semantic role colors (`token, embed, query, key, value, attn, mlp, norm, residual, forward, backward, param`).
- `controls.js`: `slider({label,min,max,step,value,format,onInput,onChange})`, `toggle({label,checked,onChange})`, `segmented({label,options,value,onChange})`, `button({label,onClick,variant,icon})`. Each returns an element.
- `heatmap.js`: `new Heatmap(container, {rows, cols, values, rowLabels, colLabels, diverging, format, focusable, …})`; `focusable: false` for thin strips that have a table view, with `.update(values, {min,max})`, `.setOptions`, `.destroy()`. NaN and ±Infinity values are drawn as masked cells.
- `plot.js`: `new LinePlot(container, {series, xLabel, yLabel})`, with `.push(seriesId, x, y)`, `.setSeries`, `.clear`, `.destroy`.
- `tooltip.js`: `attachTooltip(el, getContent)`, `showTooltipAt(x, y, content, key)`, `hideTooltip(key)`.
- `detail-panel.js`: `openDetail({title, content, opener, onClose})`. Always pass `opener`.
- `values.js`: `fillValues(root, values, {format, maxItems, digits})` is **the one way engine-computed numbers enter prose**. Write `<span data-value="chNN-key"></span>` in the HTML. The widget module computes the numbers with the engine (fixed seed) or the demo model, then calls `fillValues(document.querySelector('article'), {...})`. Never type a computed number into the prose.
- `util.js`: `h(tag, attrs, ...children)`, `onResize(el, fn)`, `onThemeChange`, `formatNumber`, `isCoarse`, `prefersReducedMotion`, `layoutName`.
- `i18n.js`: `t(table, key, vars)`, `getLang()`, `onLangChange(fn)`. Re-render widget text on language change.
- `shortcuts.js`: `registerShortcut(key, label, fn, {group, when})`.
- Role colors in CSS: the `.k-<role>` classes, `--series-1…8`, `--seq-0…6`, `--div-0…6`. A widget is a container-query container named `widget`.

**Engine and models:**
- Engine: `import { … } from '../engine/index.js'` (section 2).
- The shipped demo model: `import { getDemoModel } from '../model/demo.js'`, then `const { model, tokenizer } = await getDemoModel()`.
  - It is a modern-style model: width 64, 2 layers, 4 heads with 2 key/value heads, context 32 tokens, byte-level BPE with 576 tokens.
  - It was trained on the generated sentences of `docs/assets/js/model/corpus.js`, in English and Romanian, where cats usually sit on the mat, dogs eat bones, and so on.
  - Pages that use it must say so plainly, for example: "a tiny model trained on a small made-up text where cats usually sit on mats".
- Helpers in `docs/assets/js/model/inspect.js`: `tokens(tok, text)`, `nextToken(model, tok, text, {k, temperature})`, `attentionMaps(model, tok, text)`, `embeddingRows`, `nearestTokens`, `embeddingMap`, `cosine`, `softmaxArray`.
- Work that takes more than about 50 ms runs after first paint (in `requestIdleCallback` or a worker), so pages stay responsive on phones.

**Writing:** DEVELOPMENT.md section 6 and CONTENT.md. Each `h2` section is one `data-i18n` block of a few short paragraphs. Use widget captions (`.widget-caption`) to say what to try. Sources are an `<ol class="sources">` of primary papers with arXiv (or publisher) links.

**Done means:**
- `node tools/check-pages.mjs local --only chNN --lang en` passes at every size, light and dark. Report the totals line.
- `npm test` passes.
- You looked at your own screenshots at 440×956 and 1440×900 (in `screens/`) and fixed what looked wrong.
- The browser console shows no warnings from your page (missing values, diagram text under 12 px).

## 8. Conventions (decided after the milestone 1 fact-check)

- **Space marker:** a token's leading space is shown as `␣`, e.g. `␣cat`. It is used everywhere: prose, widgets, tooltips and maps. Explain it at its first use on each page: "(␣ marks the space)". Never use `·` as a space marker. Separate two tokens in a label with " / ", e.g. `␣cat / ␣dog`.
- **Source citations:** `Authors (year). Title. Venue. arXiv:NNNN.NNNNN.`
  - Use the year of the published venue when there is one (Sennrich et al. 2016, ACL; Press & Wolf 2017, EACL), otherwise the arXiv year.
  - Exception: when the venue version came more than a year after a widely cited arXiv version, use the arXiv year and name the venue with its own year, e.g. `Su, Lu, Pan et al. (2021). RoFormer: … arXiv:2104.09864. Published in Neurocomputing (2024).`
  - Use up to three authors, then "et al.".
  - When two papers share a first author and year, add the model name in the prose: "Touvron et al. (2023, LLaMA)" and "Touvron et al. (2023, Llama 2)".
  - A source may have a one-line note on what it is cited for.
- **New terms:** mark a term with `<strong>` at its first definition on a page, and nowhere else.
- **Numbers:** every number about the demo model or an engine example comes from `fillValues`, including ids and token names that a retrain could change. Use enough digits that the reader can redo the arithmetic shown, e.g. `fillValues(root, values, { digits: 3 })` or a per-key `format`.
- **Before the explanation:** don't use a quantity (cosine, loss, …) with numbers before the section that explains it. Put an early teaser qualitatively, or in a fold-out.
- **Indexes:** ids, positions, dimensions, layers, blocks and heads start at 0, so sums over a vocabulary run from j = 0 to V − 1, and the demo model's blocks are block 0 and block 1 everywhere. Counts and ordinals of things that happen (step 3 of 10, run 2, guess 1) start at 1.
- **Number format (one format for both languages, decided 1 Dec 2026):** a decimal point (0.82, also in Romanian, as in code and in the formulas), the minus sign `−`, and for whole parts of 5 or more digits a narrow no-break space (U+202F) every three digits: 12 345, 1 232 000, but 2048, 1024 and 2017 unsplit. Never group digits with commas: in Romanian "1,024" reads as one point zero two four. A number never changes when the language changes.
  - In JS use `fmtInt(v)`, `fmtFixed(v, digits)`, `groupDigits(str)` or `formatNumber(v)` from `ui/util.js`; never `toLocaleString` or `Intl.NumberFormat`.
  - In HTML prose type the narrow space as `&#8239;` (12&#8239;345); in TeX write `12\,345`.
  - Read typed numbers with `parseTypedNumber(text)` (`ui/util.js`), which accepts "0,1" as 0.1 and ignores spaces.
- **Words inside computed values:** a value that contains words ("a, b and c", "400 million", "yes") is built with `joinList(items, 'and'|'or')`, `bigNumber(n, 'thousand'|'million'|'billion'|'trillion')` (both in `ui/i18n.js`, or `ui/words.js` with an explicit language for DOM-free code) or `t()`, and is built again in the widget's `onLangChange` listener. Romanian puts "de" after a whole number whose last two digits are 00 or 20 to 99 ("400 de milioane", "120 de milioane", but "19 milioane", "101 milioane", "1.4 milioane"); `bigNumber` does that.
- **Live language switch:** every widget follows `onLangChange` without a reload: all its visible text, `aria-label`s, titles, captions, loading and error messages, and computed prose values. A re-render on a language change keeps the reader's state (settings, slider values, the selected item, whether a run is going) and keyboard focus. `node tools/check-pages.mjs` has a lang-switch row per page.
- If a page defers a prose calculation until a widget scrolls into view, expose an idempotent `window.__check.prepareValues()` that starts the calculation and resolves after the DOM update. The language-switch check calls it before comparing values and reports any remaining placeholders.

### Lessons from the milestone 1 fact-check (every writer reads these)

- **The demo model is not every model.** Say "in this model" or "in many modern models" when a property depends on the design (RoPE against learned positions, tied against untied tables, and so on).
- **Real-world scale claims need a source and the right order of magnitude:** training steps, tokens, batch sizes, context lengths, parameter counts. If you can't cite it, describe it qualitatively.
- **Describe algorithms exactly:** which steps repeat and which run once, what is learned and what is fixed, which direction is guaranteed (decode undoes encode, not the other way round).
- **Widget sentences are prose too.** Strings that interpret a value ("these point in opposite directions") need the same hedging as the text, and must agree with it.
- **Don't promise what doesn't exist yet.** A playground or translation that isn't built is "coming soon".
- **Inferences about the demo model are labelled as inferences.** Measure before claiming a pattern (a cluster, a group, a "why"), and report what the numbers show, including weak or absent effects.
- **Attribute ideas correctly.** Who proposed something, against who studied, recommended or popularized it (e.g. weight tying predates Press & Wolf).
- **Cross-references:** refer to another page as `<a data-chapter="ch09">Chapter 9</a>` (ids `ch01`…`ch17`, `toy`, `gpt`, `home`), with no `href`. `page.js` turns it into a real link once that page is ready in `chapters.js`; until then it reads as plain text. Never hard-code an `href` to another chapter.
