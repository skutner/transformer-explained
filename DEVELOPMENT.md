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

**rng.js**: `makeRng(seed)` → `{ next() /*[0,1)*/, normal(), int(n), shuffle(arr) }`. Deterministic, the same in Node and browsers.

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

**quant.js**: `quantizeTensor(t, bits /*8|4*/)` (symmetric per-row) → `{q, scale, dequant}`; `quantizeModel(model, bits)` → a copy.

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

## 5. Checks (tools/)

- `node tools/serve.mjs [--port 8765]` serves `docs/` at `http://localhost:8765/transformer-explained/` (and redirects `/` to it), with correct MIME types (`.js` `.mjs` → `text/javascript`, `.webmanifest`, `.svg`, `.json`, `.txt`, `.woff2`), and 404 otherwise.
- `node tools/check-pages.mjs <base-url> [--sizes all|phone|tablet|desktop] [--lang en|ro|all] [--only <id>] [--screens <dir>]` drives the installed Google Chrome headless over the DevTools protocol (Node's built-in `WebSocket`; no npm packages). Pages come from `chapters.js` (`CHAPTERS` plus `PLAYGROUNDS` plus home). The sizes, assertions and screenshots are those in PLAN.md section 9. Exit code 0 only if every assertion passes. Playground pages may expose `window.__check = { async run() → {ok, details} }`, which the checker calls when present.
- `node tools/i18n-parity.mjs` lists English units without Romanian counterparts (HTML blocks and string tables) and prints a count. With `--strict` the exit code is 1 when any are missing.
- `node --test "test/*.test.mjs"` runs the fast suite (must stay under about 60 s). `node --test "test/slow/*.test.mjs"` runs the slow suite.

## 6. Writing style for content

- Plain words first. Short sentences. Explain every term the first time it appears. Use the running example "The cat sat on the mat." (RO "Pisica stă pe covor.").
- Story first, then the picture, then "Math details" for exact equations, shapes and a worked example whose numbers come from the engine with a fixed seed. Never hand-typed numbers.
- Every chapter ends with "Try it" links and a "Sources" list of primary papers (arXiv links).
- Don't overclaim. When something differs between models, say "many modern models" and name examples only when sure.
