# Content outline

This is what each page must cover. Writers follow it; the fact-checker checks the finished pages against it and against the sources. Style rules are in DEVELOPMENT.md section 6, the page format in section 3, and the two-language format in section 4.

**Global thread.** One running example, "The cat sat on the mat." (RO "Pisica stă pe covor."), follows the text through the whole site:
- it is split into tokens;
- it becomes vectors;
- the vectors attend to each other;
- the model predicts the next token, gets a loss, and gets better after an update.

Each chapter opens with a one-line "Where we are" strip that shows this pipeline and highlights the current stage. The strip uses the shared diagram component, so every chapter shows the same picture.

**Every chapter has these parts:**
- **Goal:** what the reader will understand, in one sentence at the top.
- **Sections (`h2`):** the order below.
- **Widgets:** interactive, built on the engine.
- **Math details:** fold-outs with exact equations, tensor shapes and an engine-computed worked example.
- **Try it:** links into the playgrounds with presets.
- **Sources:** primary papers. The arXiv ids below are to be verified by the fact-checker.

---

## Home: What an LLM does
- **Goal:** an LLM is a function that reads tokens and outputs a probability for every possible next token. Generating text means repeating that.
- **Sections:**
  - "Predict the next token": an autocomplete analogy plus the real distribution from a tiny trained model.
  - "The whole machine in one picture": the animated pipeline: text → tokens → vectors → N transformer blocks → probabilities → sample → append.
  - "How it learns": compare the prediction with the real next token (the loss), find who is to blame (the backward pass), nudge every number (the update), and repeat billions of times.
  - "How to read this site": the two layers (story, then Math details), the playgrounds, the language switch.
  - "Chapters": cards for all parts.
- **Widget:** the pipeline animation. You can type a short text and see its tokens flow through, with a bar chart of next-token probabilities from a small pre-trained model shipped with the site (trained by our engine; its weights are a JSON file of a few hundred KB at most).

## Ch1 Tokenization
- **Goal:** models read tokens (pieces of text that map to integer ids), not letters or words, and BPE learns which pieces to use.
- **Sections:**
  - Why not letters? Why not words? (sequence length against vocabulary size; unknown words)
  - Bytes and Unicode (UTF-8; why byte-level BPE never meets an unknown character; Romanian diacritics take 2 bytes)
  - Byte Pair Encoding step by step (count pairs, merge the most frequent, repeat)
  - Tokenizing the running example
  - Special tokens (beginning/end of text, padding, chat roles)
  - How big should the vocabulary be? (trade-offs; real models use roughly 32k to 256k)
  - Tokens are not words (spaces, capitals, numbers split oddly, other languages cost more tokens)
- **Widgets:**
  - **BPE trainer:** paste text, press "merge" step by step or play. It shows the pair counts, the new token and the vocabulary growing, and the text re-tokenized with colored token boundaries.
  - **Tokenizer playground:** type any text and see tokens, ids and counts with the trained BPE, compared with characters and words.
- **Math details:** the merge rule; the compression ratio; ids as integers in [0, V).
- **Sources:**
  - Sennrich, Haddow, Birch 2016 (arXiv 1508.07909)
  - Radford et al. 2019, GPT-2 (byte-level BPE)
  - Kudo & Richardson 2018, SentencePiece (1808.06226)

## Ch2 Embeddings
- **Goal:** each token id picks a row of a learned table; that row (a vector) is the token's starting meaning.
- **Sections:**
  - From ids to vectors (one-hot times a matrix is the same as picking a row)
  - Vectors as points (a 2-D picture; similar tokens end up close after training)
  - Measuring similarity (dot product, cosine)
  - How big are these vectors in real models? (hundreds to several thousand numbers each)
  - Embeddings are learned (they start random and the backward pass moves them)
  - The output side: unembedding and weight tying (preview of Ch8)
- **Widgets:**
  - **Lookup animation:** an id selects a row of the table, for the running example.
  - **Embedding map:** a 2-D projection of the embeddings of the small pre-trained model. Tap a token to see its nearest neighbors by cosine.
- **Math details:** E ∈ ℝ^{V×d}; x = one_hot(id)·E = E[id]; the dot product and cosine formulas, with a worked example.
- **Sources:**
  - Mikolov et al. 2013 (1301.3781)
  - Press & Wolf 2017, weight tying (1608.05859)
  - Vaswani et al. 2017 (1706.03762)

## Ch3 Attention
- **Goal:** attention lets each token gather information from earlier tokens, weighting them by how relevant they are.
- **Sections:**
  - The problem: "sat" needs to know who sat
  - Queries, keys, values (a library analogy: the question, the labels, the contents)
  - Scores: dot products between queries and keys
  - Scaling by √d_k (why: keeping the softmax from saturating)
  - Softmax turns scores into weights
  - The causal mask: no peeking at the future
  - Weighted sum of values
  - The whole thing as matrices
- **Widgets:**
  - **Attention step-through:** the running example with a small model. Choose a query token and see its scores, mask, softmax weights as bars and lines, and the weighted sum. A slider changes the scale to show softmax saturation.
  - **Attention heatmap:** the T×T matrix, tap a cell for its value.
- **Math details:** Q = XW_Q, K = XW_K, V = XW_V; Attention(Q,K,V) = softmax(QKᵀ/√d_k + M)V; shapes [T,d]→[T,d_k]; a worked example with the toy model's real numbers.
- **Sources:**
  - Vaswani et al. 2017
  - Bahdanau et al. 2015 (1409.0473), attention in machine translation (they credit Graves 2013 for the idea)

## Ch4 Multi-head and grouped-query attention
- **Goal:** several attention heads look for different relations in parallel; GQA lets heads share keys and values to save memory.
- **Sections:**
  - Why more than one head
  - Splitting the vector into heads
  - Concatenate and project back
  - What heads learn (examples: previous token, matching brackets; hedge appropriately)
  - Sharing keys and values: MQA and GQA
  - The memory cost of K and V (preview of the KV cache, Ch14)
- **Widgets:**
  - **Heads side by side:** attention maps per head of the small pre-trained model on your text.
  - **MHA/GQA/MQA toggle:** shows the K/V blocks shared between query heads and the parameter and memory counts.
- **Math details:** head_i = Attention(XW_Q^i, XW_K^i, XW_V^i); MultiHead = Concat(head_1..h)W_O; GQA groups, with shapes and counts.
- **Sources:**
  - Vaswani et al. 2017
  - Shazeer 2019, MQA (1911.02150)
  - Ainslie et al. 2023, GQA (2305.13245)

## Ch5 Position
- **Goal:** attention on its own ignores word order; position information puts it back, and RoPE does it by rotating queries and keys.
- **Sections:**
  - Attention is order-blind (a demo: shuffle the words and get the same weights without positions)
  - Learned position embeddings
  - Sinusoidal positions
  - RoPE: rotate by an angle that grows with position; dot products then depend on relative distance
  - Long context and extending RoPE (a mention only, hedged)
- **Widgets:**
  - **Shuffle demo:** order-blind attention against attention with positions.
  - **RoPE rotation:** 2-D pairs rotating as the position changes; the dot product of q at m and k at n depends only on m − n.
- **Math details:** sinusoidal PE formulas; the RoPE 2×2 rotation with θ_i = base^{−2i/d}; the relative-position property.
- **Sources:**
  - Vaswani et al. 2017
  - Su et al. 2021, RoFormer (2104.09864)
  - Radford et al. 2019 (learned positions)

## Ch6 The MLP block
- **Goal:** after attention mixes information between tokens, the MLP transforms each token on its own; it holds much of the model's stored knowledge.
- **Sections:**
  - Two layers and a non-linearity
  - Why a non-linearity (without it, stacking collapses into one matrix)
  - ReLU, GELU, SiLU
  - Gated MLPs: SwiGLU
  - Width (usually about 4× wider, about 8/3× for SwiGLU)
  - Where knowledge lives (hedged)
- **Widgets:**
  - **Activation explorer:** curves and derivatives of ReLU, GELU and SiLU.
  - **MLP on one token:** up-projection, activation and down-projection as bars.
- **Math details:** FFN(x) = W_2 φ(W_1 x + b_1) + b_2; SwiGLU(x) = (SiLU(xW_1) ⊙ xW_3)W_2; the GELU tanh approximation.
- **Sources:**
  - Vaswani et al. 2017
  - Hendrycks & Gimpel 2016, GELU (1606.08415)
  - Shazeer 2020, GLU variants (2002.05202)

## Ch7 Residuals and normalization
- **Goal:** each block adds its result to a running "residual stream", and normalization keeps the numbers in a healthy range.
- **Sections:**
  - The residual stream (blocks read from it and write to it)
  - Why residuals help (gradients flow straight through)
  - LayerNorm
  - RMSNorm (simpler and cheaper)
  - Pre-norm against post-norm (why most modern LLMs use pre-norm)
- **Widgets:**
  - **Residual stream view:** vector norms per layer.
  - **Norm explorer:** a vector before and after LayerNorm and RMSNorm.
  - **Pre-norm against post-norm training:** two tiny runs compared, using engine runs computed live and kept short.
- **Math details:** the LayerNorm and RMSNorm formulas; x_{l+1} = x_l + F(Norm(x_l)) against Norm(x_l + F(x_l)).
- **Sources:**
  - He et al. 2015, ResNet (1512.03385)
  - Ba et al. 2016, LayerNorm (1607.06450)
  - Zhang & Sennrich 2019, RMSNorm (1910.07467)
  - Xiong et al. 2020, pre-LN (2002.04745)

## Ch8 The whole model
- **Goal:** stacking N blocks, a final norm and an unembedding gives a probability for every next token; then a comparison of the 2017 design with today's.
- **Sections:**
  - One block, end to end
  - Stacking blocks
  - From the last vector to logits (unembedding)
  - Softmax gives probabilities
  - Counting parameters (formula plus the toy, tiny GPT and a 7B-class model, hedged)
  - 2017 against GPT-2 against modern (a table built from the three ARCH presets)
- **Widgets:**
  - **Architecture diagram:** the graph view in architecture mode, with a "follow one token" animation.
  - **Parameter counter:** sliders for d, layers, heads and vocabulary, with a live count.
- **Math details:** the full forward pass written once with shapes; the parameter-count formula.
- **Sources:**
  - Vaswani et al. 2017
  - Radford et al. 2019
  - Touvron et al. 2023, LLaMA (2302.13971)

## Ch9 Loss
- **Goal:** the loss is a single number that says how surprised the model was by the real next token; training means making it smaller.
- **Sections:**
  - Comparing the prediction with the truth
  - Why the logarithm (surprise; multiplying probabilities becomes adding logs)
  - Cross-entropy over a whole sequence
  - Perplexity ("choosing between about N options")
  - What a good loss looks like for characters and for BPE tokens (hedged)
- **Widgets:**
  - **Surprise meter:** drag the probability of the right token and see −log p.
  - **Sequence loss:** the running example, per-token loss bars from the small model.
- **Math details:** L = −(1/N) Σ log p_θ(x_t | x_<t), averaged over the N = T − 1 positions that have a next token; the softmax cross-entropy gradient (p − onehot); PPL = e^L.
- **Sources:**
  - Shannon 1948 (no arXiv; link a stable copy)
  - Goodfellow, Bengio, Courville 2016, *Deep Learning*, chapter 5 (online book)

## Ch10 The backward pass
- **Goal:** backpropagation applies the chain rule backwards through the computation graph, giving every number's share of the blame (its gradient).
- **Sections:**
  - Blame flows backwards
  - The chain rule with a tiny example (three numbers)
  - The computation graph
  - Gradients of the building blocks (add, multiply, matmul, softmax, norm)
  - Autograd: record a tape, walk it backwards
  - Checking gradients with finite differences (what our tests do)
  - Vanishing and exploding gradients (link to residuals and clipping)
- **Widgets:**
  - **The graph view** (computation mode) on the toy model: forward animation, then backward animation with gradient colors. Tap a node to see its value and gradient.
  - **Finite-difference checker:** nudge one weight and see the loss change match the gradient.
- **Math details:** the chain rule; the matmul gradients dA = dC·Bᵀ and dB = Aᵀ·dC; the softmax Jacobian; the derivation of softmax + cross-entropy.
- **Sources:**
  - Rumelhart, Hinton, Williams 1986 (Nature)
  - Baydin et al. 2015 (JMLR 2018), automatic differentiation survey (1502.05767)

## Ch11 The optimizer and the update
- **Goal:** the optimizer turns gradients into small changes to the weights; AdamW is today's default, with a warmup-then-decay learning-rate schedule and gradient clipping.
- **Sections:**
  - Gradient descent: step downhill
  - The learning rate (too small, too big)
  - Momentum
  - Adam (adaptive step per weight)
  - AdamW and weight decay
  - Learning-rate schedules: warmup and cosine decay
  - Gradient clipping
- **Widgets:**
  - **Loss-landscape race:** SGD, momentum and Adam on a 2-D surface, with learning-rate and β sliders.
  - **Schedule plot:** warmup and cosine with sliders.
  - **One real update:** the toy model's weights before and after one AdamW step.
- **Math details:** the SGD, momentum, Adam (with bias correction) and AdamW equations; the global-norm clipping formula.
- **Sources:**
  - Kingma & Ba 2014 (1412.6980)
  - Loshchilov & Hutter 2017 (1711.05101)
  - Goyal et al. 2017, warmup (1706.02677)
  - Pascanu et al. 2012, clipping (1211.5063)

## Ch12 The training loop
- **Goal:** training repeats batch → forward → loss → backward → update; train and validation curves tell you if it is learning or memorizing.
- **Sections:**
  - Batches and steps
  - Train against validation loss
  - Overfitting
  - How much data and compute (scaling laws, hedged)
  - Mixed precision (fp32/fp16/bf16, loss scaling)
- **Widgets:**
  - **Live mini training:** a small run in a worker, showing loss curves and samples every N steps.
  - **Precision widget:** real numbers rounded to fp16 and bf16, and where each breaks.
- **Math details:** the number formats (bits); the steps-per-epoch arithmetic; the approximate compute rule of 6·N·D FLOPs (hedged, with a source).
- **Sources:**
  - Micikevicius et al. 2017 (1710.03740)
  - Kalamkar et al. 2019, bf16 (1905.12322)
  - Kaplan et al. 2020 (2001.08361)
  - Hoffmann et al. 2022 (2203.15556)

## Ch13 Sampling
- **Goal:** the model gives probabilities; how we pick the next token from them (greedy, temperature, top-k, top-p) shapes the text.
- **Sections:**
  - Greedy
  - Temperature
  - Top-k
  - Top-p (nucleus)
  - Repetition and other tricks (brief)
- **Widget:** **Sampling lab:** the next-token distribution from the small model with sliders for temperature, top-k and top-p, showing the bars that are cut and renormalized, plus "generate 50 tokens".
- **Math details:** softmax(z/T); the top-k and top-p definitions.
- **Sources:**
  - Holtzman et al. 2019 (1904.09751)
  - Fan et al. 2018, top-k (1805.04833)

## Ch14 The KV cache
- **Goal:** when generating, the keys and values of earlier tokens do not change, so we store them instead of recomputing them; this makes generation much faster but uses memory.
- **Sections:**
  - Generation without a cache (repeated work)
  - What can be reused
  - The cache, step by step
  - Memory cost (formula; GQA helps)
  - Prefill against decode
- **Widgets:**
  - **Cache animation:** the grid fills in, with the work counter with and without the cache.
  - **Memory calculator:** layers, heads, head dimension, context and bytes per number.
- **Math details:** the memory formula 2 · L · n_kv · d_head · T · bytes; the cost comparison.
- **Sources:**
  - Pope et al. 2022 (2211.05102)
  - Ainslie et al. 2023

## Ch15 Faster and smaller
- **Goal:** two practical tricks: speculative decoding (guess several tokens with a small model, check them at once) and quantization (store weights with fewer bits).
- **Sections:**
  - Speculative decoding: draft, verify, accept or reject, and why the output distribution is unchanged
  - Quantization: int8 and int4, scales, what is lost
- **Widgets:**
  - **Speculative decoding simulation:** acceptance step by step, with the speedup counter.
  - **Quantize the real tiny model:** int8 and int4 compared with float32 on loss and samples, and a weight histogram.
- **Math details:** the acceptance rule min(1, p/q) and resampling from the residual; symmetric quantization q = round(w/s), s = max|w|/(2^{b−1}−1).
- **Sources:**
  - Leviathan et al. 2023, ICML (2211.17192)
  - Chen et al. 2023 (2302.01318)
  - Dettmers et al. 2022, LLM.int8() (2208.07339)
  - Frantar et al. 2023, ICLR, GPTQ (2210.17323)

## Ch16 Training at scale
- **Goal:** huge models are trained by splitting the work across many GPUs; FlashAttention and mixture of experts make the compute cheaper.
- **Sections:**
  - Data parallelism
  - ZeRO (sharding optimizer state, gradients and parameters)
  - Tensor parallelism
  - Pipeline parallelism (bubbles)
  - FlashAttention (tiling plus online softmax; same result, less memory traffic)
  - Mixture of experts (router, top-k experts, load balancing)
- **Widgets:**
  - **Parallelism animations:** GPUs as boxes, the data, weights and gradients moving.
  - **Online softmax:** running max and sum computed block by block, giving the same result (engine).
  - **MoE router:** tokens routed to experts, with a load-balance counter.
- **Math details:** the ZeRO memory arithmetic per GPU; the online softmax update equations; MoE y = Σ_i g_i(x) E_i(x) over the top-k.
- **Sources:**
  - Shoeybi et al. 2019 (1909.08053)
  - Rajbhandari et al. 2019 (1910.02054)
  - Huang et al. 2018 (1811.06965)
  - Dao et al. 2022 (2205.14135)
  - Milakov & Gimelshein 2018 (1805.02867)
  - Shazeer et al. 2017 (1701.06538)
  - Fedus et al. 2021 (2101.03961)

## Ch17 Making a chat model
- **Goal:** a pretrained model just continues text; instruction tuning, preference training (RLHF or DPO) and cheap fine-tuning (LoRA) turn it into an assistant.
- **Sections:**
  - From text continuer to assistant
  - Instruction tuning (chat templates; loss only on the answer tokens)
  - RLHF (a reward model from human preferences; PPO)
  - DPO (preferences without a reward model)
  - LoRA (train small low-rank add-ons)
- **Widgets:**
  - **Chat template and loss mask:** which tokens count toward the loss.
  - **Live LoRA fine-tune:** take the small pre-trained demo model and fine-tune it with LoRA on a few sentences that teach a new, visible habit (cats now sit on the roof); watch the probabilities and samples change, see the habit leak to other animals unless ordinary sentences are mixed in, and compare the trainable parameter counts. (The demo model already knows the made-up Romanian sentences, so Romanian would show nothing new.)
- **Math details:** the masked loss; the RLHF objective with KL; the DPO loss; LoRA W' = W + (α/r)BA.
- **Sources:**
  - Wei et al. 2021, FLAN (2109.01652)
  - Ouyang et al. 2022 (2203.02155)
  - Christiano et al. 2017 (1706.03741)
  - Schulman et al. 2017, PPO (1707.06347)
  - Rafailov et al. 2023 (2305.18290)
  - Hu et al. 2021, LoRA (2106.09685)

## Playground: toy step-through
- **Goal:** the toy model of PLAN.md section 5, run one operation at a time.
- **Layout:** the sentence and the target; a step list (forward, loss, backward, update); the graph view; the current op's inputs and outputs as numbered matrices; and controls (step, back, play, reset, seed, learning rate, RoPE on/off).

## Playground: tiny GPT
- **Goal:** the trainer of PLAN.md section 5 with all its panels.
- **Training text:** chosen from the built-in generated texts, Tiny Shakespeare, Creangă, or text you paste in.
- **Settings:** architecture preset (2017, GPT-2, modern) and size preset (suggested by an on-device speed test).
- **Panels:** loss (train and validation), attention maps, generation with sampling controls, the graph view, a parameter inspector, and saving and loading weights.
- **Tests:** exposes `window.__check` for the page checker.
