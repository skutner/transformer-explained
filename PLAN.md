# Plan: transformer-explained

A website, published with GitHub Pages from a new public repo `skutner/transformer-explained`, that explains in detail and in simple terms how the transformer inside a modern LLM works: tokenization, embeddings, attention, the forward pass, loss, the backward pass, the optimizer and the update, plus inference, training at scale and what happens after pretraining. It includes diagrams, animated flows and two JavaScript playgrounds.

The site is **responsive**: every page, widget and playground works fully on desktop and on phones, with layouts made for each. The main phone target is the **iPhone 17 Pro Max** in Safari. The main desktop target is a laptop or monitor in Chrome, Safari, Edge or Firefox.

Status: **approved on 30 Nov 2026 and being built.** See the progress checklist and log at the end.

Site address once live: `https://skutner.github.io/transformer-explained/`

---

## 1. Decisions from the interview (30 Nov 2026)

| Topic | Decision |
| --- | --- |
| Audience and math | Two layers. Every page tells the story in plain words and pictures first. Fold-out "Math details" boxes then show the exact equations and tensor shapes, each with a worked example using real numbers. |
| Playground | Both. (1) A step-through toy model where every number in every matrix is visible. (2) A tiny GPT trained live in the browser on text you choose, then used to generate text. |
| Graph view | Both, linked. An architecture diagram where clicking a block opens its computation graph, with live forward values and backward gradients. |
| Tech stack | Plain HTML, CSS and vanilla JavaScript modules, with no build step. |
| Topics beyond the core | All four groups: modern block parts, inference, training at scale, and after pretraining. |
| Repo | `skutner/transformer-explained`, public. |
| Layout | One chapter per stage, plus separate playground pages. On desktop the chapter list is a sidebar that is always visible; on phones it is a menu. |
| Language | English and Romanian. English first: the full English site, then a Romanian translation of every chapter with a language switch. |
| Go-live | Early, then grow. The site is published once the skeleton and first chapters work, and each finished chapter is pushed after that. |
| Engine | Readable JavaScript only, running in a background Web Worker. No WebGPU. |
| Check-ins | After the plan was approved, the build runs through every milestone without stopping, with a report at the end. |
| Screens | Responsive, working on both desktop and phone (added 30 Nov 2026). The UI and UX are optimized for phones, above all the iPhone 17 Pro Max, and equally for desktop. Every page, widget and playground has a layout made for each, and the layout changes live when the window is resized or the phone is turned. See section 7. |

## 2. Further design decisions

- **No third-party code in the site.** No D3, no KaTeX, no CDN, no npm packages, no analytics, no web fonts. The site makes no requests to any other host.
  - Diagrams and charts are SVG or canvas drawn by our own small helpers.
  - Equations are written in a small TeX-like notation and converted in the browser to native MathML by our own `tex2mathml.js`, which is tested. MathML is supported by current Safari (iPhone included), Chrome, Edge and Firefox. If you prefer KaTeX's typesetting, say so and I'll name the exact files to vendor.
  - Text uses the system font (San Francisco on Apple devices, Segoe UI on Windows).
- **Licenses.** MIT for the code, and CC BY 4.0 for the text and diagrams.
- **Local folder.** `~/work/transformer-explained`, a standalone clone like `diagram-vss-demo`. It is not registered as a submodule of the `~/work` repo.
- **Git identity.** `skutner` with the same email as your other public repos (checked on `diagram-vss-demo`).
- **Running example.** The same sentence runs through every chapter: "The cat sat on the mat." (RO: "Pisica stă pe covor.")
- **Add to Home Screen.** Supported: a web manifest and icons, so the site opens full screen from the iPhone home screen. It does **not** work offline: a service worker could keep serving an old copy while the site is still growing.
- **How desktop and phone are tested** (details in section 9):
  - Your Chrome checks every page at desktop, tablet and phone sizes, with mouse and keyboard on desktop and touch on phone and tablet.
  - Playwright's WebKit, the browser engine behind Safari on the Mac and the iPhone, checks Safari behavior (an optional download, section 14).
  - This Mac has no Xcode, so there is no iPhone simulator. Real iPhone Safari is only your own phone.
  - Firefox is not checked automatically.
  - The final report says exactly which checks ran where.

## 3. Site structure

```
Home: what an LLM does (predict the next token), with the whole pipeline in one animated diagram

Part I    From text to numbers
  1  Tokenization         characters, words, BPE (train BPE live), byte-level BPE, special tokens, vocabulary size trade-offs
  2  Embeddings           one-hot, embedding lookup, vectors as meaning, similarity (dot product, cosine)

Part II   The forward pass
  3  Attention            query, key and value; scores; scaling; softmax; causal mask; weighted sum (interactive)
  4  Multi-head and grouped-query attention   heads, concatenation, output projection, MQA and GQA
  5  Position             why order matters; sinusoidal, learned, and RoPE (rotation widget)
  6  The MLP block        ReLU, GELU, SwiGLU and what the MLP stores
  7  Residuals and normalization   the residual stream, LayerNorm against RMSNorm, pre-norm against post-norm
  8  The whole model      stacking blocks, final norm, unembedding, logits, softmax, counting parameters, 2017 GPT against a modern LLM

Part III  Learning
  9  Loss                 cross-entropy, why the log, perplexity
  10 The backward pass    chain rule, computation graph, autograd tape, the gradient of each operation (live graph view)
  11 The optimizer and the update   SGD, momentum, Adam, AdamW, weight decay, learning-rate warmup and cosine decay, gradient clipping
  12 The training loop    batches, train/validation split, overfitting, mixed precision (precision-loss widget)

Part IV   Generating text
  13 Sampling             greedy, temperature, top-k, top-p
  14 The KV cache         why it works and what it saves (implemented and tested)
  15 Faster and smaller   speculative decoding, quantization (int8/int4 widget on the real tiny model)

Part V    Training at scale
  16 Scale                data, tensor and pipeline parallelism, ZeRO, FlashAttention (tiling and online softmax), mixture of experts

Part VI   After pretraining
  17 Making a chat model  instruction tuning (chat templates, loss masking), RLHF, DPO, LoRA (live LoRA fine-tune)

Playground
  Toy step-through        every number visible; step through forward, backward and update one operation at a time
  Tiny GPT                train in the browser, watch the loss and attention maps, generate text, inspect the graph
```

Every chapter has the same parts:
1. A plain-language story with diagrams.
2. One or two small interactive widgets.
3. Fold-out "Math details" boxes with equations, shapes and a worked example whose numbers come from the engine.
4. "Try it in the playground" links.
5. A "Sources" list of the primary papers.

## 4. Scope: what is real code and what is a diagram

The engine is one tested JavaScript library. Anything marked "engine" runs for real, both in the playground and in the Node tests.

| Topic | How it is shown |
| --- | --- |
| Character tokenizer, BPE training, encode and decode | Engine |
| Embeddings; learned, sinusoidal and RoPE positions | Engine |
| Multi-head attention, MQA/GQA, causal mask | Engine |
| LayerNorm, RMSNorm, pre-norm and post-norm toggle | Engine |
| ReLU, GELU, SwiGLU | Engine |
| Cross-entropy loss, autograd (backward pass) | Engine |
| SGD, momentum, Adam, AdamW, warmup and cosine, gradient clipping | Engine |
| Greedy, temperature, top-k and top-p sampling | Engine |
| KV cache | Engine |
| Weight quantization (simulated int8/int4 round trip, with the change in loss measured) | Engine |
| LoRA adapters and fine-tuning | Engine |
| Online softmax, the core trick of FlashAttention (shown to equal ordinary softmax) | Engine |
| Mixed precision (fp16/bf16 rounding of real values) | Widget using the engine's numbers |
| FlashAttention memory tiling on a GPU | Animated diagram |
| Data, tensor and pipeline parallelism; ZeRO | Animated diagrams |
| Mixture of experts | Routing widget (a toy router, not trained) |
| Speculative decoding | Simulation widget (draft and target distributions, acceptance step) |
| RLHF (reward model, PPO) and DPO | Diagrams, with the math in Math details |
| Instruction tuning, chat templates, loss masking | Diagram and widget on the tiny GPT's tokens |

The model in the playground has a "2017 style" switch (LayerNorm, learned positions, GELU, full multi-head attention) and a "modern" switch (RMSNorm, RoPE, SwiGLU, GQA, pre-norm), so the two can be trained and compared.

## 5. The engine (one library, used everywhere)

- DOM-free ES modules under `docs/assets/js/engine/`. The browser and `node --test` import the same files.
- Works on whole tensors (`Float32Array` in the browser, `Float64Array` in gradient-check tests), each with its shape and gradient.
- Every operation records itself on a **tape**: operation name, inputs, output and module path (such as `block1.attn.q`). The backward pass walks the tape in reverse. The graph view draws this same tape, so the picture is the real computation, not a drawing of it.
- Seeded random number generator, so the same seed gives the same run in Node and in the browser.
- Modules: Embedding, Linear, LayerNorm, RMSNorm, Attention (MHA/GQA, RoPE, causal mask, KV cache), MLP (GELU or SwiGLU), Block (pre-norm or post-norm), GPT, LoRA wrapper.
- Optimizers and schedules: SGD, momentum, Adam, AdamW; warmup with cosine decay; global-norm clipping.
- The tiny GPT trains in a module Web Worker (loaded with `new URL('…', import.meta.url)`), and the page stays responsive. The worker sends loss, attention maps and text samples back at intervals. No SharedArrayBuffer, because GitHub Pages cannot send the headers it needs.

**Toy model (step-through):** 6 word tokens, context 4, width 4, 1 layer, 2 heads of width 2, MLP width 8, RMSNorm, optional RoPE. That is about 200 numbers, all shown on screen.

**Tiny GPT (trainable):** character-level by default, with BPE as an option. There are three size presets, set by the speed measurement (section 8, step 0). Starting guess for the middle one: context 64, width 64, 4 heads, 2 layers. When training starts, the playground runs a two-second speed test on the device and suggests the largest preset that meets the target there. A desktop, a laptop and a phone therefore each get a size that learns visibly within minutes.

## 6. Graph view (architecture and computation graph, linked)

- **Architecture view:** an SVG block diagram (tokens → embedding → N × [norm → attention → + → norm → MLP → +] → norm → unembedding → softmax). Selecting a block highlights it and opens its part of the computation graph.
- **Computation graph view:** the real tape drawn as a layered graph by our own layout code (layers by longest path, order by barycenter). Each node is an operation with its tensor shape.
  - Forward: values flow along the edges as an animation, and nodes are colored by value.
  - Backward: gradients flow back the other way, and nodes are colored by gradient size.
  - Selecting a node shows its tensor as a heatmap with exact numbers; in the toy, every number is visible.
- **The layout adapts to the space:**
  - **Desktop:** the architecture view and the computation graph sit side by side when the container is wide enough (always in full screen), and the graph runs left to right when it has the width; in a narrower panel it runs top to bottom. The layout follows the space the graph actually has, not the device. Hovering a node or cell shows its value. Click selects, the mouse wheel zooms, dragging pans, and the keyboard can step through the nodes. The node's heatmap opens in a side panel.
  - **Phone:** one view at a time, drawn top to bottom, with a switch between them. Tap selects. Pan with one finger and zoom with a pinch. The heatmap opens in a bottom sheet. There are "fit" and "full screen" buttons, and turning the phone sideways gives the graph the full width.
- The same component is used in chapter 10 (backward pass), in the toy and in the tiny GPT.

## 7. Responsive design (desktop and phone)

### 7.1 Principles

- **One site, one codebase.** Every screen size gets the same content and the same features. Only the layout and the input method change; nothing is "desktop only" or "phone only".
- **Built mobile first, then enhanced for larger screens.** Layout uses CSS grid, media queries and container queries. Widgets and diagrams choose their layout from the width they actually have (`ResizeObserver`), not from the device type.
- **Reflows live.** Resizing a desktop window or turning a phone re-lays out every page without reloading. A training run in progress keeps going.
- **Works with any input.** Mouse, trackpad, keyboard and touch all work at every size. A laptop with a touch screen gets both hover and touch.

### 7.2 Layouts by width

| Width (CSS px) | Typical device | Layout |
| --- | --- | --- |
| under 700 | phones, including the iPhone 17 Pro Max (440 upright) | One column. Slim top bar with a menu button that opens the chapter list as a full-height sheet. Diagrams drawn top to bottom. Playground panels as tabs. Details open in bottom sheets. |
| 700 to 1099 | tablets, a phone held sideways (956), small windows | One wider column with side margins. Chapter list as a panel that slides in from the left. Diagrams wide where they fit. Playground in two columns where it fits. |
| 1100 and up | laptops and desktops | Chapter sidebar always visible on the left. The reading column is capped at about 70 characters per line, and diagrams and widgets may extend wider than the text. From 1400 up there is also an "On this page" outline on the right. The playground is a multi-panel dashboard. Details open in side panels. |

On very large monitors the content stays centered with capped widths, and nothing stretches across the whole screen. Text sizes scale smoothly between the layouts (`clamp()`).

### 7.3 Desktop

- **Reading:** the sidebar shows every chapter with your progress, and the current section is highlighted as you scroll. Math details boxes can be opened in place.
- **Mouse and keyboard:**
  - Hover shows exact values in tooltips; click pins them.
  - The mouse wheel zooms graphs and heatmaps.
  - Keyboard shortcuts: ← and → step the toy model forward and back, Space plays and pauses training, `/` opens chapter search, and `?` lists the shortcuts.
  - Every control can be reached with Tab and shows a clear focus ring.
- **Playground dashboard:** controls on the left; the loss curve, attention maps and generated text in a grid; the graph view large below or beside them. Panels can be expanded to fill the window.
- **Sharp on Retina screens:** canvases are sized for the screen's pixel density (2× on Mac displays).

### 7.4 Phone (main target: iPhone 17 Pro Max)

The design target is the iPhone 17 Pro Max in Safari: a viewport of 440 × 956 CSS points held upright and 956 × 440 sideways, at 3 device pixels per CSS pixel, with the Dynamic Island at the top, the home indicator at the bottom, and Safari's toolbar at the bottom of the screen. It also has to work at 375 points wide, the smallest current iPhones. Android phones get the same layouts by width.

**Reading**
- Body text is 17 pt (the iOS body size) and follows the iPhone's own text-size setting (`-apple-system-body`).
- No horizontal page scrolling, ever. Wide content (long equations, big matrices, wide tables) scrolls sideways inside its own box, which shows that there is more to see.
- Content stays clear of the Dynamic Island, the rounded corners and the home indicator (`viewport-fit=cover` with `env(safe-area-inset-*)`). Heights use `dvh`, so Safari's moving toolbar never hides controls.
- Math details boxes are closed by default, so the story reads straight through.
- Pinch-to-zoom of the page is never disabled.

**Navigation**
- A slim top bar shows the chapter title and a menu button. It hides as you scroll down and comes back when you scroll up.
- The chapter menu opens as a full-height sheet with your progress and the language switch.
- Previous and next chapter buttons sit at the end of each chapter. There is no fixed bar at the bottom competing with Safari's toolbar.
- No custom edge-swipe gestures, so Safari's own swipe back still works.

**Touch**
- Every button, toggle and slider handle is at least 44 × 44 pt (Apple's minimum).
- Nothing depends on hover: everything that shows a value on hover on desktop shows it on tap.
- Sliders have large handles and step buttons for fine control.
- Text fields use at least 16 px text, so Safari doesn't zoom in when you tap them. The paste-your-own-text box stays visible above the keyboard.
- Only the graph and heatmap areas capture pinch and pan.

**Playground on the phone**
- Panels are tabs (Train, Attention, Generate, Graph), with a play/pause button that is always in reach.
- Training pauses by itself when you switch apps or lock the phone (iOS stops background pages anyway) and resumes where it left off.

**Add to Home Screen**
- An app icon and a web manifest open the site full screen. Safe areas are respected there too.

### 7.5 Shared across all sizes

- Light and dark themes follow the system setting.
- **Animations:**
  - They follow the screen's refresh rate, by time rather than by frame count.
  - They turn off when Reduce Motion is on.
- Diagram labels are never smaller than 12 px after scaling. Colors in diagrams and heatmaps meet WCAG contrast in both themes, and color is never the only way information is shown.
- **Performance budget:**
  - Each chapter page loads only its own widget code.
  - Training texts load only when the playground asks for them.
  - Diagrams stay smooth while the model trains, because the math runs in the background worker.

## 8. Build order (milestones)

Each milestone ends with the checks in section 9, at every screen size, then a push to `main` and a check of the live site. Within a milestone, shared files (engine, styles, navigation, i18n) are frozen first. Each chapter then gets its own files, so helper agents can work on chapters in parallel with one writer per file.

0. **Scaffold and speed measurement (local only).**
   - The responsive page template and design tokens (type scale, spacing, layouts by width, touch and focus sizes, safe areas, themes).
   - The sidebar, menu sheet, bottom sheet, side panel, tooltip and heatmap components, each in its desktop and phone forms.
   - The i18n mechanism (section 11).
   - `tex2mathml.js`, the local server and the page checker covering all screen sizes.
   - The engine core with gradient-check tests.
   - Measure training steps per second in a Chrome Web Worker on your Mac, and set the presets so that the default one gets validation loss on the English training text **below 2.0 nats per character within 5 minutes** and samples show recognizable words. If no size meets this, I'll lower the target and record the measured numbers here. The phone has no automated speed check (section 9), so the on-device speed test decides its preset.
1. **Go live.**
   - Create the repo and enable Pages from `main` `/docs`.
   - Publish Home, chapter 1 (Tokenization, with the live BPE widget) and chapter 2 (Embeddings).
2. **The forward pass.** Chapters 3 to 8, the toy step-through playground, and the graph view in its desktop and phone forms.
3. **Learning.** Chapters 9 to 12, and the tiny GPT playground (training, loss curve, attention maps, generation, graph view, saving and loading weights as a file), as a dashboard on desktop and as tabs on the phone.
4. **Generating text.** Chapters 13 to 15 (sampling, KV cache, quantization widget, speculative-decoding widget).
5. **Scale and after pretraining.** Chapters 16 and 17 (parallelism, FlashAttention, MoE, mixed precision, RLHF, DPO, LoRA fine-tuning).
6. **English complete.**
   - An independent review of the engine code (the `code-reviewer` role).
   - A fact-check of every chapter against its primary papers by a separate agent.
   - A separate review of every page's screenshots at phone, tablet and desktop sizes against section 7.
   - Fixes, then README, licenses and a full check of the live site.
7. **Romanian.**
   - Translate every text unit, including diagram labels, widget strings and alt text.
   - Add the Romanian training text and Romanian examples.
   - The parity check (section 9) reports 0 missing strings.
   - Full check of the live site in both languages at every screen size. Romanian words run longer, so the layout is checked again.

## 9. Checks (runnable commands)

| Command | What must hold |
| --- | --- |
| `node --test "test/*.test.mjs"` | **Gradient checks:** every operation's gradient matches a finite-difference estimate in float64 (relative error < 1e-6). This covers masked attention, RoPE, RMSNorm, LayerNorm, SwiGLU, GELU, softmax cross-entropy, embedding, GQA and LoRA, plus a whole-GPT gradient check on a small random configuration. |
| (same suite) | **Model checks:** the model overfits one batch (loss < 0.05 within a fixed number of steps). KV-cache generation gives the same logits as the full forward pass (max difference < 1e-5). One AdamW step matches a hand-computed step. Online softmax equals softmax. The same seed gives identical runs. |
| (same suite) | **Text and math checks:** BPE encodes and decodes back to the same text, and gives the expected merges on a fixed small text. `tex2mathml` output matches stored results for every equation used on the site. |
| `node --test "test/slow/*.test.mjs"` | The default tiny GPT, trained in Node on the English text, gets under the loss target from step 0. |
| `node tools/i18n-parity.mjs` | Lists every English unit that has no Romanian counterpart. During the English phase it reports the count; at the end of milestone 7 it must report 0. |
| `node tools/serve.mjs` | Serves `docs/` locally under `/transformer-explained/`, the same path as on Pages, so a wrong link breaks locally too. |
| `node tools/check-pages.mjs <base-url>` | Drives your installed Chrome headless through the DevTools protocol (Node's built-in WebSocket, no npm packages). It loads every page in English and Romanian at each screen size in the table below the checks. **At every size:** zero console errors, uncaught exceptions and failed requests; no horizontal page scroll; no overlapping layout regions (sidebar, content, panels); no visible text smaller than 12 px; and the layout for that width is the one actually shown (for example, sidebar visible from 1100 and menu button below). **On touch sizes:** every control at least 44 × 44 pt and nothing under the safe areas. **On desktop sizes:** every control reachable with Tab, with a visible focus ring, and the keyboard shortcuts work. **In the playgrounds:** the tiny GPT trains for a few hundred steps and the loss falls; tabs work by tap on the phone; the graph responds to wheel and drag on desktop and to touch pan and pinch on the phone. **Resize:** start training at desktop size, shrink to phone size and back, and check that the layout changes and training keeps running. **Screenshots:** every page at every size is saved to a review folder outside the repo. |
| `node tools/check-webkit.mjs <base-url>` (optional, needs the download in section 14) | Runs the same page checks in Playwright's WebKit, the engine behind Safari, at the desktop size 1440 × 900 and the iPhone 17 Pro Max size 440 × 956. It also checks that equations render as MathML and that the training worker runs. This is real WebKit on the Mac, not iOS Safari itself. |

Screen sizes checked (width × height in CSS px):

| Group | Sizes | Input |
| --- | --- | --- |
| Phone | 375 × 812 · 440 × 956 (iPhone 17 Pro Max upright) · 956 × 440 (sideways) | touch, 3× pixels |
| Tablet | 820 × 1180 · 1180 × 820 | touch, 2× pixels |
| Desktop | 1280 × 800 · 1440 × 900 · 1920 × 1080 | mouse and keyboard, 2× and 1× pixels |

Every check runs against the local server first, then again against the live URL once the Pages build for the pushed commit reports "built".

Worked examples in the Math details boxes are computed by the engine with a fixed seed, never typed by hand, so the text and the code cannot disagree.

**What no automated check covers:**
- real iPhone Safari, including toolbar behavior, the keyboard, ProMotion smoothness, Add to Home Screen, and the actual training speed on the A19 Pro;
- Firefox on desktop;
- real touch-screen laptops.

The final report lists what to try on your iPhone and desktop at the live URL, each with what to look for.

## 10. Training text for the playground

- **Built in, no download:** small generated texts with clear structure, such as names, simple sentences in EN and RO, and additions like `12+7=19`. On the addition text you can measure what the model has learned (how many sums it gets right).
- **Downloaded, public domain (the only two downloads):**
  - English: "Tiny Shakespeare" (`input.txt`, about 1.1 MB) from `github.com/karpathy/char-rnn`, a plain-text Shakespeare extract.
  - Romanian: Ion Creangă, *Amintiri din copilărie*, from `ro.wikisource.org`, kept under 500 KB.
  - Each is saved in its own folder, checked to be plain text, and recorded in `docs/assets/data/SOURCES.md` with its URL, size and license.
  - The texts load only when the playground needs them, which matters on a phone connection.
- You can also paste any text of your own into the playground. It stays in your browser.

## 11. Two languages from day one

- Each chapter is one HTML file in which every text block has an id and a language: `<div data-i18n="attn-03" lang="en">`. Its Romanian counterpart `lang="ro"` sits right next to it. During the English phase the Romanian blocks are simply missing.
- Widget strings, diagram labels and alt text live in one strings module keyed the same way, `{ en, ro }`. Diagrams take their labels from it, so translating never means redrawing.
- Language is chosen with `?lang=ro` (shareable links) and remembered in the browser. English is the fallback for anything not yet translated. The switch is in the sidebar on desktop and in the menu sheet on phones.

## 12. Repo layout

```
transformer-explained/
  PLAN.md               this plan, with the progress checklist below
  README.md  LICENSE (MIT)  LICENSE-content (CC BY 4.0)
  docs/                 everything GitHub Pages serves (docs/dev/ holds an unlinked, noindex component gallery and engine speed test; they are public but harmless)
    .nojekyll
    index.html  manifest.webmanifest  icons/
    chapters/01-tokenization.html … 17-chat-models.html
    playground/toy.html  playground/gpt.html
    assets/css/         design tokens, layouts by width, components
    assets/js/engine/   tensor, ops, nn, model, optim, tokenizer, sampling, rng (DOM-free)
    assets/js/ui/       graph view, heatmap, plots, sidebar, menu sheet, bottom sheet, side panel, tooltip, shortcuts, tex2mathml, i18n
    assets/js/widgets/  one file per chapter widget
    assets/js/worker/   training worker
    assets/data/        training texts, SOURCES.md
  test/  test/slow/     node --test suites
  tools/                serve.mjs, check-pages.mjs, check-webkit.mjs, i18n-parity.mjs, perf measurement
```

All links are relative, because the site lives under `/transformer-explained/`. Playwright (for the WebKit checks) lives in a separate folder outside the repo, `~/work/transformer-explained-devtools/`, so the repo itself stays free of packages.

## 13. How the work is done

- I coordinate in this session and keep the engine design, shared files, the responsive design system and the final checks.
  - Chapters and widgets go to helper agents with explicit file ownership. Each chapter is built and checked at phone, tablet and desktop sizes before it counts as done.
  - The engine gets an independent code review.
  - The content gets an independent fact-check against the papers.
  - The screenshots at phone, tablet and desktop sizes get an independent review against section 7.
- Each chapter's Sources list includes the primary papers, among them:
  - Vaswani et al. 2017 (Transformer)
  - Sennrich et al. 2016 (BPE)
  - Radford et al. 2019 (GPT-2)
  - Zhang & Sennrich 2019 (RMSNorm)
  - Su et al. 2021 (RoPE)
  - Shazeer 2020 (GLU variants)
  - Shazeer 2019 (MQA) and Ainslie et al. 2023 (GQA)
  - Xiong et al. 2020 (pre-norm)
  - Kingma & Ba 2014 (Adam) and Loshchilov & Hutter 2017 (AdamW)
  - Holtzman et al. 2019 (nucleus sampling)
  - Leviathan et al. 2023 (speculative decoding)
  - Micikevicius et al. 2017 (mixed precision)
  - Shoeybi et al. 2019 (Megatron)
  - Huang et al. 2018 (GPipe)
  - Rajbhandari et al. 2019 (ZeRO)
  - Dao et al. 2022 (FlashAttention)
  - Shazeer et al. 2017 and Fedus et al. 2021 (mixture of experts)
  - Ouyang et al. 2022 (InstructGPT)
  - Rafailov et al. 2023 (DPO)
  - Hu et al. 2021 (LoRA)
- The progress checklist below is updated as each step finishes, so the work can resume exactly where it stopped if this session is compacted or restarted.
- The final report lists:
  - what was built;
  - each check command and its result;
  - the live URL;
  - which checks ran in Chrome and which in WebKit, at which sizes;
  - the short list of things to try on your iPhone and desktop (section 9).

## 14. Scope limits

The build stays within these limits:
- One public repo, `skutner/transformer-explained`, with GitHub Pages from `main` `/docs`. Milestones are pushed directly to `main`.
- The only downloads are:
  - the two public-domain texts in section 10;
  - as a development tool kept outside the repo, Playwright with its WebKit build, for `check-webkit.mjs`.
- Page checks use a locally installed Chrome in headless mode.
- No third-party code in the site, no custom domain, no paid features and no analytics.

## 15. Progress checklist

- [x] Plan approved (30 Nov 2026)
- [x] M0 responsive template and components, engine core, gradient tests, page checker at all sizes, speed measurement → presets recorded here
- [x] M1 repo created, Pages enabled, Home + ch1 + ch2 live and checked at all sizes
- [x] M2 ch3–8, toy step-through, graph view live and checked at all sizes (`718fdaf`, live 180/180 rows, 1 Dec 2026)
- [x] M3 ch9–12, tiny GPT playground live and checked at all sizes (`a496327` and `a9e2fb2`)
- [x] M4 ch13–15 live and checked at all sizes (`7fca6ad` and `a9e2fb2`)
- [x] M5 ch16–17 live and checked at all sizes (`a9e2fb2`, live 360/360 rows, 1 Dec 2026)
- [x] M6 code review, fact-check, screenshot review (phone, tablet, desktop), fixes, README; full English site checked live (`92e0e63`: live 380/380 rows in Chrome and 40/40 in WebKit, 1 Dec 2026)
- [x] M7 Romanian complete. Release `a02da07` passed 700/700 live Chrome rows across eight sizes, 40/40 live WebKit rows per language, and 20/20 live Romanian phone rows at 23 px. Strict parity found zero missing translations.

## 16. Progress log

- **30 Nov 2026, M0 speed measurement.**
  - **Setup:** Mac with 10 cores, Node 25.8, Tiny Shakespeare at character level, modern preset, context 64, batch 16. Five runs of 300 s each, in parallel, while other agents were also running, so the speeds are conservative.
  - **Results** (time until validation loss < 2.0, then the validation loss at 300 s):
    - width 32, 2 layers, 20.4 steps/s: 45 s (step 909), 1.74 at 300 s.
    - width 48, 2 layers, 11.3 steps/s: 60 s (step 662), 1.69 at 300 s.
    - width 64, 2 layers, 6.9 steps/s: 90 s (step 619), 1.75 at 300 s.
    - width 64, 3 layers, 4.6 steps/s: 120 s (step 555), 1.78 at 300 s.
    - width 96, 2 layers, 3.4 steps/s: 135 s (step 461), 1.82 at 300 s.
  - **Browser:** the engine runs in a Chrome module Web Worker (`node tools/bench-browser.mjs`), at 6.5 steps/s for width 64 with 2 layers while the sweep was running, the same as Node.
  - **Presets** (`docs/assets/js/worker/presets.js`): small (width 32, 2 layers; the default since 1 Dec, safe on any phone, with the speed test suggesting larger sizes), medium (width 48, 2 layers) and large (width 64, 3 layers).
  - **Slow test:** `npm run test:slow` passed; medium reached validation 1.991 at 56 s (600 steps).
- **30 Nov 2026, M0 reviews.** The engine passed an independent review and a delta re-review: its fixes are in, and scalar-loop reference tests now catch wrong forward math (five mutations the first suite missed now fail). The page checker had an independent review: 2 blocking and 6 important false passes, fixed, then a delta re-review.
- **30 Nov 2026, M1 live.** Home, chapter 1 and chapter 2 were fact-checked against the papers and the corrections applied.
  - Commit `2a3699d` was verified in a clean clone: `npm test` 266/266, and `check-pages local --lang en` 54/54 rows (3 pages × 8 sizes × 2 themes, plus the resize and reduced-motion rows).
  - It was pushed to `main`, and Pages was enabled from `/docs` (HTTPS enforced). The Pages build for `2a3699d` reported "built".
  - `check-pages https://skutner.github.io/transformer-explained/ --lang en`: 54/54 rows.
- **1 Dec 2026, M2 in progress.**
  - **Live:** the toy step-through playground is live (`3ccd96e`, live check 72/72 rows), after the graph view's review and delta re-review.
  - **Chapters:** 3–6 are written.
    - Chapter 4 is fact-checked and fixed.
    - Chapter 6 is fact-checked; fixes in progress.
    - Chapters 3 and 5 are being fact-checked. The chapter 3 check includes a cross-check with chapter 4 on how the same heads are described (verb against "two words back").
  - **In progress:** chapters 7 and 8, and the tiny GPT playground (M3).
  - **Process per chapter:** a writer agent, then a fact-check against the papers, then fixes. The coordinator adds the chapter to `READY` in `docs/assets/js/ui/chapters.js`, verifies in a clean clone, pushes, and runs the live check.
  - **New shared conventions:** `<a data-chapter>` cross-references (DEVELOPMENT.md §8); overflowing scroll boxes are touch-sized; subscripts are at least 13 px.
- **1 Dec 2026, chapters 3–7 live.**
  - Commit `c918e4e`, verified in a clean clone: 275/275 tests and 162/162 checker rows (9 pages).
  - Pages built `c918e4e`, and the live check passed 162/162.
  - Chapter 8 is written; its fact-check is in progress.
  - The 2017 preset now ties its embeddings, as in Vaswani §3.4.
  - The graph view numbers blocks from 0, matching chapters 3, 4 and 7.
- **1 Dec 2026, chapters 8–17 and the tiny GPT playground live.**
  - Releases: `718fdaf` (chapter 8, live 180/180 rows), `7fca6ad` (chapters 9, 13 and 14, live 234/234), `a496327` (chapters 10 and 11 and the GPT playground, live 288/288), `a9e2fb2` (chapters 12, 15, 16 and 17 and the cross-reference pass on Home and chapters 1–2).
  - `a9e2fb2` was verified in a clean clone (389/389 tests, 360/360 rows on 20 pages), and the live site passed the same 360 rows.
  - Every chapter had a fact-check against its sources and a round of fixes before release.
- **1 Dec 2026, M6 review and fixes.**
  - **Code review:** three independent reviews of all widget code (chapters 1–6 with the shared UI, 7–12, 13–17), with no blocking findings. Their findings were fixed by four agents with separate files, then reviewed again (four reviews, then one delta review). No blocking findings were left.
  - **Screenshot review:** 273 screenshots (Home, 17 chapters, 2 playgrounds; iPhone size in WebKit, tablet and desktop in Chrome) reviewed by three agents. Their findings were fixed.
  - **WebKit (Safari's engine):** `tools/check-webkit.mjs` runs the page checks in Playwright's WebKit (outside the repo) at 1440 × 900 and at the iPhone 17 Pro Max size, with the iOS text size pinned (17 px, or `--ios-text 23` for the largest standard setting). It found and fixed:
    - drop-down lists 24 px tall on the phone;
    - a ResizeObserver loop;
    - a chapter 7 self-check that waited two frames.
    - Equations were looked at in WebKit at phone size (chapters 3, 5, 9, 11, 16): real MathML, readable.
  - **Live language switch:** a new lang-switch row per page in `check-pages` switches English → Romanian → English on a rendered page. It checks stale strings, prose blocks, computed values against a fresh Romanian load, mounted widgets and overflow. It had its own review and delta review.
  - **New shared rules** (DEVELOPMENT.md section 8):
    - one number format for both languages (decimal point, narrow space for 5+ digits);
    - words inside computed values come from `joinList`/`bigNumber`/`t()`;
    - indexes count from 0;
    - every widget follows a live language switch and keeps the reader's state and focus.
  - **Romanian style guide and glossary:** DEVELOPMENT.md section 4.
  - **Checks on the final tree:**
    - `npm test`: 414/414.
    - `check-pages local --lang en`: 380/380 rows on 20 pages (8 sizes, light and dark, resize, reduced motion, lang-switch).
    - `check-webkit local`: 40/40 rows.
    - `check-webkit local --sizes phone --ios-text 23`: 20/20.
- **1 Dec 2026, M7 Romanian.**
  - **Pilot:** Home, chapter 1 and the graph-view strings, checked by the coordinator before the fan-out. It found two CSS rules that broke once a Romanian block follows its hidden English twin, both fixed.
  - **Translation:** nine translators, each owning two pages and their string tables: about 1,000 prose blocks and about 2,900 strings. Then two harmonizers, each reading half the site against the English. They unified the terms (DEVELOPMENT.md section 4, "Settled …") and fixed 21 meaning errors.
  - **New shared pieces:**
    - `data-de` (Romanian "de" after counts of 20 or more);
    - `bigNumber` in the long scale (English trillion = „mii de miliarde”);
    - ids of bilingual blocks move to the visible twin;
    - `tools/i18n-structure.mjs` (pair structure) and `tools/i18n-nbhyphen.mjs` (non-breaking hyphens in Romanian text).
  - **Widgets that did not follow a live switch, fixed:** the two playgrounds, which now relabel in place and keep the run, tab, settings and focus. Several self-checks that compared English text now compare against the page's own strings.
  - **Earlier mistakes found during the translation and fixed:**
    - a literal `\1` in two chapter 11 paragraphs, which also kept two formulas from rendering;
    - stale "coming soon" sentences in chapters 6, 8 and 9;
    - an overflowing DPO diagram footer on phones.
  - **Reviews:** an independent code review of the M7 JavaScript; its findings were fixed.
  - **Final polish, 1 Dec 2026.** Release `a02da07` improved phone layouts, graph spacing, sidebar navigation and formula wrapping in both languages. An independent review caught a formatter that skipped whole HTML pages. The corrected formatter has full-page regression coverage. Chapter 13’s language-switch check now waits for the sampling calculation and compares the resulting values.
  - **Release checks.** A clean clone passed all 424 fast tests and 14 slow tests. The default tiny GPT reached validation loss 1.984 after 750 steps in 54 seconds. Strict translation parity found zero missing strings. The structure check reported zero errors and one punctuation warning for the comma after the quoted token in the Romanian Home text. The SVG sweep found zero label problems across 20 pages at 375 and 440 px in both languages.
  - **Browser checks.** Chrome 158 passed all 700 rows (10,759 assertions) locally and on GitHub Pages. WebKit 27.2 passed all 40 rows per language locally and live at 1440 × 900 and 440 × 956. The Romanian phone sweep at 23 px passed all 20 rows locally and live. An initial burst of cold browser requests triggered HTTP 429 on Pages. After the limit cleared, the passing public Chrome run used five parallel pages, kept Chrome’s native HTTP cache between visits and cleared reader state before each reuse.
- **M6 to-do (collected while building), now done:**
  - A site-wide cross-reference pass: Home and chapters 1–2 still write some chapter references as plain text instead of `<a data-chapter>`.
  - One cross-chapter code review of the widget code (robustness, listener leaks, accessibility), since chapters were fact-checked but their widget code was reviewed only by self-checks.
  - The screenshot review at phone, tablet and desktop sizes.
  - Removing "coming soon" mentions once the targets are live.
  - Chapter 12 should say its samples are drawn at temperature 0.8.
