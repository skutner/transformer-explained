# Transformers, explained

A website that explains, in simple terms, how the transformer inside a modern large language model works. It goes from tokenization and embeddings through attention, the forward pass, the loss, the backward pass and the optimizer update, then inference, training at scale and turning a model into a chat assistant.

**Site:** <https://skutner.github.io/transformer-explained/>

## What's on the site

- **Chapters.** Each one has a plain-language story first, then diagrams, then fold-out "Math details" boxes with the exact equations.
- **A step-through toy model** where every number is visible.
- **A tiny GPT** that trains in your browser.

Everything runs on a small neural-network engine written from scratch in plain JavaScript (`docs/assets/js/engine/`), the same code the tests check.

The site works on phones and on desktop, in English and (soon) Romanian.

## Run it locally

```bash
npm run serve        # http://localhost:8765/transformer-explained/
npm test             # fast tests: engine gradient checks, math rendering, tools
npm run test:slow    # trains the default tiny GPT to the loss target (about 1 minute)
npm run check        # loads every page in headless Chrome at 8 screen sizes
```

The `npm` commands only run scripts. There are no dependencies to install, and the site has no build step and no third-party code. Node 25 or later is needed for the tools and tests, and Google Chrome for `npm run check`.

## Project documents

- [PLAN.md](PLAN.md): what is being built, and the progress checklist.
- [DEVELOPMENT.md](DEVELOPMENT.md): how the parts fit together (engine API, page shell, two languages, checks).
- [CONTENT.md](CONTENT.md): the outline of every chapter.

## License

The code is MIT ([LICENSE](LICENSE)). The text and diagrams are CC BY 4.0 ([LICENSE-content](LICENSE-content)). The training texts are public domain; see [docs/assets/data/SOURCES.md](docs/assets/data/SOURCES.md).
