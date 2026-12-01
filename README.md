# Transformers, explained

A website that explains, in simple terms, how the transformer inside a modern large language model works. It goes from tokenization and embeddings through attention, the forward pass, the loss, the backward pass and the optimizer update, then inference, training at scale and turning a model into a chat assistant.

**Site:** <https://skutner.github.io/transformer-explained/>

## What's on the site

- **Seventeen chapters** in six parts: from text to numbers (tokenization, embeddings), the forward pass (attention, multi-head and grouped-query attention, position, the MLP block, residuals and normalization, the whole model), learning (loss, the backward pass, the optimizer, the training loop), generating text (sampling, the KV cache, faster and smaller), training at scale, and after pretraining (making a chat model). Each chapter has a plain-language story first, then diagrams and widgets to play with, then fold-out "Math details" boxes with the exact equations and worked examples, and its sources.
- **A step-through toy model** where every number is visible, with the architecture and the computation graph side by side.
- **A tiny GPT** that trains in your browser on Shakespeare, Romanian prose or a made-up text, with live loss curves, attention maps and samples.
- **A small demo model** (164 thousand parameters, trained on short English and Romanian sentences) that the chapters inspect: its tokens, embeddings, attention heads and predictions.

Everything runs on a small neural-network engine written from scratch in plain JavaScript (`docs/assets/js/engine/`), the same code the tests check.

The site is made for phones (the iPhone first) as well as tablets and desktops, and works in English and Romanian; the language can be switched on any page.

## Run it locally

```bash
npm run serve        # http://localhost:8765/transformer-explained/
npm test             # fast tests: engine gradient checks, math rendering, tools
npm run test:slow    # reproduces the normalization, overfitting and tiny GPT training results (several minutes)
npm run check        # loads every page in headless Chrome at 8 screen sizes, light and dark, and switches language live
npm run parity -- --strict  # checks for missing Romanian translations
```

`node tools/check-webkit.mjs local` runs the same page checks in WebKit, the engine of Safari and of every iPhone browser, at desktop size and at the iPhone 17 Pro Max size. It needs Playwright, kept outside the repo (see DEVELOPMENT.md section 5).

The `npm` commands only run scripts. There are no dependencies to install, and the site has no build step and no third-party code. Node 25 or later is needed for the tools and tests, and Google Chrome for `npm run check`.

## Project documents

- [PLAN.md](PLAN.md): what is being built, and the progress checklist.
- [DEVELOPMENT.md](DEVELOPMENT.md): how the parts fit together (engine API, page shell, two languages, checks).
- [CONTENT.md](CONTENT.md): the outline of every chapter.

## License

The code is MIT ([LICENSE](LICENSE)). The text and diagrams are CC BY 4.0 ([LICENSE-content](LICENSE-content)). The training texts are public domain; see [docs/assets/data/SOURCES.md](docs/assets/data/SOURCES.md).
