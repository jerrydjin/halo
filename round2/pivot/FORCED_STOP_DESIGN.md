# Forced-stop variant and 100-seed screen: design, CPU preflight, price

Written Sun 6 Dec 2026, 00:50 GMT (Europe/London). **$0 spent:** no GPU, no Modal compute, no paid API, no push. Everything below was run on CPU on the box.
Only new files under `round2/pivot/forced_stop/` and this document were added. The other worker's files (`grpo/`, `GRPO_PLAN.md`, the GRPO config and prereg amendment) were only read.
Reproduce: `/workspace/halo-pkg/venv312/bin/python round2/pivot/forced_stop/<script>.py` (scripts, in order: `review_checks`, `build_forced_stop`, `answer_gap`, `variant_prompt_prefix`, `fresh_seeds`, `design_numbers`, `screen_sizes`; outputs in `forced_stop/out/`).

## 0. Bottom line

1. **The review's core point holds, with one correction.** 611 of the 652 truncated negatives (93.7%) have no `<|end_message|>` anywhere. 41 do keep it (35 within the last four tokens, 29 of them as the very last token), and those are pushed *down* (§1).
2. **A forced end tag at a fixed position gives about zero gradient on the stop decision.** Advantages sum to zero in a group, so tokens shared by every row cancel exactly. A forced-stop group teaches "when to stop" only if it contains a contrast row that does not stop. The design below adds the original truncated tail as that row (§3.3).
3. **Stock Halo cannot put the forced prefix in the prompt.** The offline-GRPO `prompt` must be `List[Dict]`, and Mini's template always closes the assistant turn. The user's spec (prefix in the prompt, max_prompt_length ≥ 2,048+1,400) works only through a thin wrapper that supplies pre-rendered strings. I verified the tokenization of that path on CPU (§3.3, variant P). The stock path puts the prefix in the completion instead (variants A/B).
4. **The answer is often written long before the trace stops.** In the S1 pool, finished-correct L3-full traces first write the correct function at median token 901 and stop at median 1,476, so about 442 tokens (30%) come after the answer exists. 33% of truncated L3-full traces had the correct function in their 2,046 thinking tokens, at median token 1,566, and then spent a median of 480 more tokens before the cap. That is the room for a stop signal: about +23pp finish on the S1 pool if every such trace stopped at once. A realistic fraction of that is the effect to plan for (§3.5).
5. **Cuts at 1,000/1,200/1,400 catch only 4.5%/7.3%/11.1% of truncated traces with the answer already written.** I recommend adding later cuts (1,600 and 1,800 catch 17% and 24%) and/or cuts anchored at first appearance of the correct function (§3.6).
6. **Price.** Expected / cap, USD:

| piece | expected | cap |
|---|---|---|
| Sampling, pilot (481 requests) | 0.56 | 0.99 |
| Sampling, L3-full only (1,765 requests) | 0.71 | 2.69 |
| Sampling, all L3 tiers (3,826 requests) | 1.03 | 4.38 |
| SFT arm (≈300 rows, 2 epochs) | 1.20 | 1.52 |
| GRPO arm (50 steps) | 1.12 | 1.61 |
| E0 dev set (n=30 greedy), per adapter | 0.78 | 1.04 |
| 100-seed screen, base + 1 adapter, chunks 34/33/33 | 4.43 | 5.08 |
| same, harness unchanged (chunks 30/30/30/10) | 5.48 | 6.28 |
| screen, each extra adapter | +2.17 | +2.49 |

   **Combined:**

| path | expected | cap |
|---|---|---|
| SFT arm only (L3-full sampling, SFT, E0, screen) | **7.12** | **10.32** |
| Both arms (pilot + full sampling, SFT, GRPO, 2×E0, screen with 2 adapters) | **12.06** | **18.14** |
| Sampling + training only, both arms | 3.90 | 8.50 |

   The screen is about 60% of any total; HF generate for 2,048 steps per chunk is the cost driver (§4).

## 1. The review's claims against our code and data (`out/REVIEW_CHECKS.json`)

| claim | verdict | evidence |
|---|---|---|
| Truncated negatives are 2,046 thinking tokens with the end tags stripped, 0/652 survive | **Holds for 611/652 (93.7%); 41 do not.** | I re-rendered the 311 groups with the Mini template and Halo's own `tokenize_prompt_completions` (max_completion_length 2048). 651/652 truncated rows are exactly 2,048 tokens (one is 2,047). 41 rows contain `<|end_message|>` somewhere; 35 have it within the last 4 tokens (29 as the final token, where the template's closing tag lands inside the 2,048 window), and 6 further back, where the model itself had begun an answer. 3 rows keep the EOS. These rows carry a negative advantage, so they push down the end-of-thinking token at the cap. The effect is small (6.3% of negatives) but in the wrong direction. |
| `prob_weighted` nearly zeroes the gradient on the end-of-thinking token | **Holds mathematically.** Not measurable without a GPU. | Autograd on Halo's `offline_token_objective`: the gradient norm w.r.t. logits is 2·π·(1−π) (prob_weighted) vs 2·(1−π) (reinforce). At π=0.001 that is 0.002 vs 2.0, so 1000× weaker. Our true π at the cut positions is unknown. Moot for the existing dataset (no tags), decisive for any forced-stop run, where the tag is low-probability by construction. |
| `dapo` lets negatives dominate in 1-of-4 groups | **Not supported on our data.** | 132 groups have exactly 1 accepted of 4. Mean advantage-weighted token mass: positive 1,989, negative 1,941 (L3: 1,976 vs 1,935 over 93 groups; L1: 2,018 vs 1,956). Negative exceeds positive in 44/132 groups (33%; L3 35/93). Roughly balanced; it is not dominated. |
| `quantile_norm` gives negative advantage to correct traces in 85/311 groups | **Holds exactly.** | 85 of the 179 groups with ≥2 accepted traces. The reward bonus ranks correct traces by length, so the worst correct one lands below the median: rewards [1.1, 1.05, 1.0, 0] give advantages [+1.15, +0.32, −0.32, −1.15]. |
| E0 with n=30 greedy has about 55% power for a real +16pp | **Holds.** | Exact binomial for the ≥16/30 rule: P(pass \| true 0.5267 = 11/30+16pp) = 0.545; at +15pp 0.501; false-pass at no effect 4.6%. The GRPO E0 landed at 15/30 (one short) against the base 11/30, which is what a real effect of this size would often produce. |

Other checks from the same script:
- The health gate (e) is an OR of "loss down" and "logp gap up". Pushing negatives down raises the gap almost mechanically, so it is a weak gate.
- The sampler draws individual rows: 50 steps × 8 = 400 rows is 32% of 1,244, once each. That is about 67 L3 groups' worth of rows.
- Group advantages are precomputed per row, so the group contrast survives the shuffle.

## 2. Facts the design rests on (`out/PREFLIGHT.json`)

- **Token ids** (Mini tokenizer; each is a single special token, asserted). `<|message_model|>`=200001, `<|content_thinking|>`=200008, `<|end_message|>`=200010, `<|content_text|>`=200004, `<|content_model_end_sampling|>`=200006 (also the tokenizer's eos).
- **The end-of-thinking sequence is a triple:** `<|end_message|><|message_model|><|content_text|>` = **[200010, 200001, 200004]**.
- **No generation-prompt branch.** The template's assistant turn renders `<|message_model|><|content_thinking|>R<|end_message|><|message_model|><|content_text|>C<|end_message|><|content_model_end_sampling|>`. The prompt render ends at the user's `<|end_message|>`, and the model emits `<|message_model|><|content_thinking|>` itself. `reasoning_effort="minimal"` renders the same as 0.1 ("Thinking effort level: 0.1" in the system turn).
- **Rendering matches S1.** My prompt render has the same token count as S1's `prompt_tokens` for 1,504/1,504 truncated traces, and re-tokenized trace length equals S1's `n_tokens` (diff min −1, median 0).
- **Template render = piecewise construction.** `prompt + [MM,CT] + prefix_ids + END_TRIPLE + answer_ids + [END,EOS]` is identical to the template render for 80/80 checked forced rows, so the template does not strip or normalise the prefix or the triple. (Every prefix was also built to round-trip decode/encode exactly; the template-render equality itself was checked on the 80 rows.)

## 3. Forced-stop design

### 3.1 Data: truncated L3 traces, train split only
- S1 pool: 3,122 samples; L3 samples 2,082 (L3-full 992, mid 532, mini 558). **Truncated L3: 1,504** (finish_reason `length`; L3-full 694, mid 394, mini 416) on 482 items. The pool's `length` rows are all 2,048-token truncations; there are no error rows.
- The 1,504 come from 482 distinct seeds, all in 300000–300940 (the S1 `main` pool). Asserted in code with the existing `s1_checks` leak and split functions:
  - zero overlap with E0/dev 20000–20029, HELDOUT 20000–20099 and FROZEN 7700–7735;
  - zero intersection with the 15 known project seed sets;
  - zero exact prompt collisions against the eval prompt corpus, and zero target exact-hash or structural-hash collisions;
  - 8-gram boilerplate overlap is nonzero for all rows (as in S1), but the worst single-eval-prompt overlap is 0.41, under the 0.5 near-duplicate threshold.

### 3.2 Cuts and token checks
- Cut each trace's **thinking** at the nominal 1,000, 1,200 and 1,400 tokens: `ids[2:2+c]`, after the 2 header tokens.
- Nominal cuts are not always safe. Decode then re-encode gives identical ids at only 1,389/1,380/1,410 of 1,504 cuts (92–94%). 726 of 4,512 nominal cuts (16%) land mid-word.
- **Rule:** snap back (≤48 tokens) to the nearest position where the kept prefix (a) round-trips exactly through decode/encode, (b) contains no special tokens, (c) has no `U+FFFD` and no leading or trailing whitespace, and (d) preferably ends a sentence (`. ! ?`) with the next token starting with a space or newline. Result:
  - 3,826 of 4,512 cuts (84.8%) snap to sentence ends; 686 fall back to a token boundary;
  - snap offsets: median 12, p90 34, max 48 tokens, so actual cuts are about 950–1,000, 1,150–1,200 and 1,350–1,400.
  - No kept prefix contains a special token (asserted).
- **Primary set = the 3,826 sentence-snapped cuts** (1,475 traces, 481 items). Drop the fallbacks; they cost 15% more sampling for mid-sentence prefixes.
- Thinking length is ≥1,401 tokens for all 1,504 traces, so every trace yields all three cuts. 20 of the 1,504 had already left thinking at the cap.

### 3.3 Sampling, scoring, groups
**Sampling.** The S1 chat-completions path cannot continue a thinking turn, so use vLLM `/v1/completions` with token ids:
- `prompt_token_ids = render(user turn, effort minimal) + [200001, 200008] + prefix_ids + [200010, 200001, 200004]`
- n=4, T=0.7, top_p=1, per-request seeds as in S1, `stop_token_ids=[200010, 200006]`, `skip_special_tokens=false`.
- **max_tokens=64.** Finished L3 answers are 36–37 tokens (max 37), so 128 is not needed.
- Request prompt length: min 1,579, median 2,487, p90 3,176, max 3,201 (S1 runs with `--max-model-len 8192`).
- Order requests by item, trace, then cut ascending so the vLLM prefix cache shares the prompt and the shortest prefix across a trace's cuts.

**Scoring.** The frozen S1 scorer (`pivot_filter.classify`): reward 1 if finished ∧ answer non-empty ∧ `score_text` ok, else 0. It is exercised end to end on a mocked sampler (gold and corrupted answers, no model): scorer ≡ labels on 2,400 samples. The S1 SFT acceptance additionally rejects a second pass, which affects SFT eligibility only (§3.4).

**Halo 1.3.0 support** (verified in code and by running the real functions on CPU):
- `policy_gradient_formulation: reinforce` is in the config Literal and in `offline_token_objective`. It is described as "more aggressive and less stable offline", so keep lr 1e-4 and 50 steps, the health gate and the min_log_prob clamp.
- `drop_degenerate_groups` exists and is already on in our config.

**The prefix cannot go in the prompt in stock Halo**, so there are three variants:

- **A (stock, as the review states it):** completion = prefix + triple + answer, 4 forced rows per group.
  - Prefix tokens are identical across the group and cancel (net gradient exactly 0.0 with `reinforce` or `prob_weighted`). The triple cancels too, so A has **no stop signal**: it only trains answer quality given a forced stop.
  - The min_log_prob clamp breaks the cancellation. Shared prefix tokens with logπ < −3 give a net upward push (−0.337 in my toy), comparable to the answer signal, which is only about 40 of ~1,300 tokens.
  - `dapo` and `grpo` normalise by row length, so the per-token weight on the answer drops from 4.2e-3 to 2.4e-4 (1,000-token prefix) and 1.7e-4 (1,400). `dr_grpo` gives a constant 1.2e-4. Adam rescales this, but the clamp and bf16 noise from the prefix do not shrink.
  - With reasonable p, groups are mostly degenerate: all-correct for answer-formed prefixes, all-wrong otherwise.
- **B (stock, with the contrast row):** A plus the original truncated trace as a 5th row (reward 0).
  - The forced rows share the first 2+cut tokens with the natural row (60/60 checked), so the prefix still cancels.
  - At position c the forced rows emit `<|end_message|>` and the natural row emits its next thinking token. Σ forced advantages = −A_natural > 0, so the end tag is pushed up whenever any forced answer is correct.
  - A non-degenerate group needs ≥1 correct forced answer. The natural row's tail is truncated at max_completion_length, so it carries no end tag (0 of the 34 natural rows in the preflight had one). Set max_completion_length=1,600: the longest forced row is 1,444 tokens (nothing truncated), and the natural row's pushed-down tail beyond the cut shrinks from about 650–1,050 tokens (at 2,048) to 200–600.
- **P (recommended; wrapper needed): prefix in the prompt as pre-rendered strings, contrast row as the next 96 natural tokens.**
  - Prompt string = `render(user) + "<|message_model|><|content_thinking|>" + prefix_text`.
  - Forced completion = `"<|end_message|><|message_model|><|content_text|>" + answer + "<|end_message|><|content_model_end_sampling|>"`, 41–42 tokens.
  - Natural completion = the next natural tokens (re-tokenizes identically, 60/60), cut to max_completion_length=64, so no end tags (0/57).
  - Verified with Halo's real `tokenize_offline_grpo_rows`: 57 groups kept, 285 rows, prompt median 2,279 and max 3,191 tokens (0 left-truncated at max_prompt_length 3,456), advantages ±1.28.
  - Only the stop token, the triple and the answer carry loss (≈232 completion tokens per group), with no prefix noise, no clamp bias and no row-length dilution. Sequence length per row is at most 3,255, below the existing run's ~3.7k, so 9.6 s/step is conservative.
  - **Not verified:** the wrapper script itself (it replaces `render_offline_grpo_row`). It needs a CPU tiny-model run like `run_tiny_offline_grpo.py` before any launch. That is $0.

**Settings for B/P:** reinforce, loss dapo, advantage quantile_norm (rewards are binary, so it is rank-based), min_log_prob −3.0. The clamp protects the end tag from the wrong-answer forced rows, whose negative-advantage pushes on it are clamped, while correct rows push it up unclamped. lr 1e-4, 50 steps, accum 8 = 400 rows = 80 groups (≥ 444 non-degenerate groups are expected even in the low case).

### 3.4 SFT arm
- Rows = correct forced continuations only (the first correct per cut; at most 2 per item to avoid one item dominating), in the S2 `messages` format: `assistant{reasoning_content: prefix_text, content: answer}`. The template then produces the exact ids above (80/80).
- **Prefix handling.** On the stock path the loss also covers the prefix (≈96% of loss tokens are the model's own prefix text). That is on-policy text, so the expected gradient is near zero, but it is selected on being truncated, which biases it toward long reasoning. The cleaner option is a hand-baked dataset with `labels=-100` over prompt, header and prefix, so only triple + answer + end are trained. The ids are constructible exactly (checked), but **Halo's baked-label loader acceptance is untested** (CPU tiny-model test needed, $0).
- **SFT eligibility, S1-style.** The detector flags second-pass behaviour in 29%/41%/53% of prefixes at cuts 1,000/1,200/1,400 (41% overall). Under the S1 rule those rows are rejected. With the prefix masked, rejecting them is unnecessary, and keeping them teaches stopping instead of verifying. Report both counts (§3.5).

### 3.5 Yield
**Unknown until a pilot.** I have no sampled forced answers, so the numbers are modelled from the traces. Proxies for "answer already formed in the prefix" (`build_forced_stop.py`):
- P1: both gold components named in the prefix.
- P2: P1 plus a function expression truth-table-equal to the planted gate.
- P3: P2 plus the gold effect value present as a number.

P2 detects the function in 265/265 finished-correct L3-full traces, so it does not undercount.

**Share of truncated traces with P2 true by prefix length** (n=1,504 L3; L3-full is slightly higher):

| tokens | 400 | 600 | 800 | 1,000 | 1,200 | 1,400 | 1,600 | 1,800 | 2,046 |
|---|---|---|---|---|---|---|---|---|---|
| all L3 | 0.0% | 0.5% | 2.9% | 4.5% | 7.3% | 11.1% | 17.4% | 24.2% | 34.1% |

P1 (components only) is already true in 86%/89%/92% at 1,000/1,200/1,400: the components are easy, the function is the slow part. Calibration on finished L3 traces with more than c+40 thinking tokens: finished-correct rate is 99.5% when P2 is true at the cut and 78–85% when false. This is biased upward, because finished traces converge.

**Scenarios.** Assumptions are stated in the first row; the sentence-snapped primary set is used (3,826 cuts; P2-true cuts 326; L3-full only 1,765 cuts, 181 P2-true).
- "low" = p(correct sample) 0.5 for P2-true prefixes and 0.01 otherwise.
- "mid" = 0.9 / 0.05. "high" = 0.99 / 0.15.

All L3 tiers (L3-full only in brackets):

| | low | mid | high |
|---|---|---|---|
| expected correct samples (of 15,304 [7,060]) | 792 [425] | 1,874 [968] | 3,391 [1,667] |
| cuts with ≥1 correct = B/P groups non-degenerate | 444 [232] | 975 [475] | 1,999 [938] |
| A groups non-degenerate | 423 [221] | 761 [356] | 1,684 [763] |
| SFT rows, relaxed (1 per cut) | 444 [232] | 975 [475] | 1,999 [938] |
| SFT rows, strict (prefix has no second pass) | 282 [143] | 601 [276] | 1,214 [527] |
| strict, ≤2 per item (approx.) | 220 [104] | 495 [215] | 772 [338] |
| items with ≥1 correct cut | 222 [105] | 402 [186] | 471 [218] |

- **A degenerates:** with answer-formed prefixes (p≈0.9–0.99) most groups are all-correct. B and P keep every cut with ≥1 correct answer because the natural row is reward 0.
- **Yield is not the constraint for GRPO** (400 rows needs 80 groups). The unknown is p for prefixes where the function is not yet written (P2-false, 95% of cuts at c=1,000). Only a pilot measures it.
- **Item-solvable bound.** 439 of the 1,504 truncated traces (29%) come from items that have a finished-correct sibling.
- **Ceiling.** 513/1,504 truncated traces (34%; L3-full 227/694) have the correct function written before the cap. Their forced-stop answer is right ~99% by calibration. Perfect stopping would add about +23pp finish on the S1 pool (L3-full finish 30% → ~53%). A real policy would capture some fraction of that. A **+10pp to +15pp** effect is the plausible planning range, +20pp the ceiling.

### 3.6 Recommended cut changes
- **Add 1,600 and 1,800 cuts** (17% and 24% of truncated traces have P2 true, vs 11% at 1,400). Cost: +67% requests and about +30% unique prefill (the longest shared prefix grows from 1,400 to 1,800). Completion length then ≤ ~1,900; use max_completion_length 2,048 for A/B, no change for P.
- **Anchor cuts at first P2 + {0, 150, 300} tokens** (snapped to a sentence), for the 513 truncated traces where the function appears. That teaches "stop when the function is written". It uses gold only to place the cut. The continuations are still the model's own samples, scored by the frozen scorer, so it is ordinary rejection sampling. About 1,500 cuts, p(correct) ~0.99.
- Both are inputs to the same scripts, which use the same sampler and scorer.

### 3.7 Price: sampling and training (H200 $0.001414/s, +100 s overhead per launch)
**Sampling.** Request counts are sentence-snapped cuts, n=4, ~40 decode tokens each.

| set | requests | samples | prompt tokens, sum | unique prefill, best case |
|---|---|---|---|---|
| all L3 tiers | 3,826 | 15,304 | 9.46M | 2.62M |
| L3-full only | 1,765 | 7,060 | 5.25M | 1.32M |
| pilot: all 181 L3-full P2-true cuts + 300 random other L3-full cuts | 481 | 1,924 | 1.44M | 0.75M |

- **Expected-case model:** computed prefill = 1.75 × the best-case unique tokens (S1 measured a 70–77% prefix-cache hit on 4 sibling samples, so the 3 siblings recompute 25%). Prefill rate 15,000 tok/s (**assumed**), decode 4,487 tok/s (S1 actual), overhead 188 s (S1 actual).
- **Pessimistic completion:** no cross-cut sharing, prefill at the **S1 observed max of 4,359 tok/s**, decode 3,693 tok/s (S0), overhead 325 s.
- **The prefill-rate assumption is the weakest number in this document.** Mini has ~2B active parameters (my estimate from its config: 24 layers, 128 experts, top-8, hidden 2,304), so a 15%-MFU roofline is ~37k tok/s. S1's 4.4k tok/s was demand-limited (decode dominated), not a capacity measurement. **The pilot measures it.**

| set | expected s / $ | pessimistic s / $ | recommended cap |
|---|---|---|---|
| all L3 tiers | 631 s / **$1.03** | 4,289 s / $6.21 | timeout 3,000 s → **$4.38** |
| L3-full only | 405 s / **$0.71** | 2,509 s / $3.69 | timeout 1,800 s → **$2.69** |
| pilot | 293 s / **$0.56** | 923 s / $1.45 | timeout 600 s → **$0.99** |

Requests are ordered P2-true first and results are written incrementally, so a timeout cut still leaves the highest-value rows.

**Training.**
- **GRPO arm:** 50 steps at **9.6 s/step** (the other worker's actual: peak 60.15 GiB), plus 210 s fixed for load, tokenize and save (assumed). Expected 690 s = **$1.12**. Cap = the 1,040 s timeout the existing launch uses = **$1.61**.
- **SFT arm:** S2 actual 24.6 s/step on 8×8,192-token packs (2.66k tok/s), plus ~60 s fixed. A forced row is ≈3.05k tokens (1.8k prompt + 1.25k completion). The masked-label variant costs the same compute.

| rows | tokens (2 epochs) | steps | expected | cap (1.3×) |
|---|---|---|---|---|
| 150 | 0.92M | 14 | 404 s / $0.71 | $0.89 |
| 300 | 1.83M | 28 | 749 s / **$1.20** | $1.52 |
| 600 | 3.66M | 56 | 1,438 s / $2.17 | $2.78 |

- **SFT rows needed.** The low scenario gives 104–220 strict rows with ≤2 per item, the mid scenario 215–495; so the SFT arm may be row-limited, not GRPO.

## 4. Bigger screen: ~100 fresh L3-full seeds

### 4.1 Seeds (`out/fresh_screen_seeds.json`, `fresh_seeds.py`)
- **100 seeds = 400000–400099** (+20 spares, 400100–400119), the first accepted from 400000, with no rejects while selecting. `seed_list_sha256` = ac676ead….
- Asserted in code:
  - integer-disjoint from the 15 project seed sets, all four pivot pools (probe, main, probe_full, main_full, used or not), the 311 GRPO-dataset seeds and the 330 SFT-row seeds, plus E0/dev 20000–20029, HELDOUT 20000–20099 and FROZEN 7700–7735;
  - FULL-tier target exact-hash equal to no eval, ladder, R1, pilot or pivot-pool target;
  - **structural hash equal to no eval target and (stricter than `pivot_seeds.py`) no pivot-pool target**;
  - L3-full prompt sha not in the eval prompt corpus or the pool prompts; worst 8-gram overlap with any eval prompt 0.17.
- A grep found nothing else using 400000+ in the staging or repo `round2` trees at generation time, but the other worker may reserve it: re-run `fresh_seeds.py` before use.

### 4.2 Test and power (`power_mcnemar` in `out/DESIGN_NUMBERS.json`)
**Design:** one sample per item per arm at T=1.0, effort 0.1, cap 2,048. Both arms are in one model load (base via `disable_adapter()`). Exact McNemar on discordant pairs, endpoint finish rate (headline) and success.

**Power model:** item-level p_i ~ Beta fitted to the S1 L3-full per-item rates (248 items × 4 samples at T=0.7: finish 0.300, success 0.267, true item sd 0.30 for both, i.e. large item heterogeneity). The adapter shifts the logit so the mean rises by Δ. Independent draws per arm. 6,000 simulations. Type-I error at n=100 is 3.2% one-sided (exact test is conservative).

Power, finish endpoint, one-sided α=0.05 (two-sided in brackets):

| n | +5pp | +10pp | +15pp | +20pp |
|---|---|---|---|---|
| 30 | 0.06 [0.04] | 0.16 [0.10] | 0.31 [0.22] | 0.53 [0.39] |
| 50 | 0.11 [0.06] | 0.30 [0.20] | 0.56 [0.44] | 0.80 [0.69] |
| **100** | 0.21 [0.11] | 0.56 [0.42] | **0.88 [0.78]** | 0.98 [0.96] |
| 150 | 0.27 [0.19] | 0.73 [0.64] | 0.97 [0.93] | 1.00 [1.00] |
| 200 | 0.35 [0.25] | 0.85 [0.77] | 0.99 [0.98] | 1.00 [1.00] |

- The success endpoint is within 0.03 of these.
- **Minimum detectable effect at 80% power** (one-sided): +28pp at n=30, +20pp at n=50, **+14pp at n=100**, +11pp at n=150, +10pp at n=200.
- **Sensitivity to base rate** (T=1.0 may differ from T=0.7): base finish 0.20 gives 0.64/0.93 at n=100 for +10/+15pp; base finish 0.45 gives 0.54/0.85.
- At +15pp and n=100 the expected discordants are ~21.5 adapter-only wins vs 6.5 base-only.
- Compare E0: n=30 greedy against a fixed base has 55% power for +16pp. n=100 paired reaches ~88% for +15pp, but at +10pp it is still only 56%.
- Context for the GRPO adapter: its E0 was 15/30, which is the borderline a +13pp effect produces. The same screen could settle it for $4.43 expected (base + that adapter).

### 4.3 Timeout and price for a full 2,048-token pass
The effort probe was cut short because the deadline was sized below a full pass. Here the deadline is sized for completion.
- Every chunk runs the full 2,048 steps (no stop_frac, and about 65% of T=1.0 samples truncate, so chunks never finish early).
- Timing model from the ladder fit: sec/step = 0.175137 + 1.903e-05·(n/30)·(L+generated), L≈1,794. The adapter pass is ×1.063 (E0 actual chunk 497.7 s vs the fit's 468.3 s).
- Boot + load ≈ 46–76 s (E0 actual 46 s).
- The 100 prompts are 1,774–1,794 tokens (median 1,786; E0's dev set 1,780–1,800).

| plan | chunks | base pass | adapter pass | one launch: expected | timeout (1.15×) | expected / cap |
|---|---|---|---|---|---|---|
| harness unchanged (`MAX_BATCH=30`) | 30,30,30,10 | 1,800 s | 1,913 s | 3,773 s | 4,339 s | **$5.48 / $6.28** |
| `MAX_BATCH=34` | 34,33,33 | 1,441 s | 1,532 s | 3,035 s | 3,490 s | **$4.43 / $5.08** |

- The second plan keeps the memory rule n·L² ≤ 140M (34×1,794² = 109M, vs 96M for the E0 chunk, so a modest extrapolation). It needs a one-literal change in a new stage file and a preflight; **not applied**.
- Each extra adapter adds a full pass: +$2.17 expected / +$2.49 cap for 34/33/33, +$2.70 / +$3.11 for the unchanged harness.
- **Sample size vs price** (base + 1 adapter, 34/33/33-style chunking):

| n | expected | cap |
|---|---|---|
| 50 | $2.85 | $3.26 |
| 100 | $4.43 | $5.08 |
| 150 | $6.01 | $6.89 |
| 200 | $7.59 | $8.71 |

- **Operating rules:** write per-chunk results incrementally. Resume by launching only missing chunks, so a cut-off deadline never forfeits a finished pass. Size the deadline at launch timeout minus ~90 s.
- **Cheaper, unverified alternative.** Run both arms through vLLM as S1 did: ~0.34M tokens, about 3 minutes of generation plus ~190 s startup, ≈ **$0.62**. It needs vLLM LoRA support for Mini's attention `.linear` targets (never tested) and departs from the preregistered HF/PEFT path used for E0/E1/E2.

## 5. Recommended order and gates
1. **Zero-cost first:** CPU tiny-model tests of (a) the variant-P wrapper and (b) the masked-label SFT loader. Neither changes anything above if it fails: fall back to B and to the stock SFT format.
2. **Pilot sampling ($0.56 / $0.99):** measures prefill throughput, the real p(correct) on P2-false prefixes, and the second-pass rate in forced answers. Gate: P2-false p ≥ ~0.05, or the all-tier full set is not worth $1.03–4.38 (the P2-true cuts alone, 181 L3-full, are cheap).
3. **Train SFT and/or GRPO-P** on the pilot-plus-full rows.
4. **Screen directly**, rather than E0 first, if one adapter is the finalist. E0's 55% power and its $0.78 are better spent on a 100-seed screen. E0 stays useful only as a crash-sanity check.

**Open risks and unknowns.**
- Real p(correct) on forced answers; it is the single largest uncertainty, bracketed above.
- Prefill rate (assumed 15k tok/s; pilot measures it).
- Variant-P wrapper and baked-label SFT loader are CPU-verified at the tokenization level only.
- The 34/33/33 chunking sits 14% above the largest validated n·L².
- T=1.0 base rates for the screen differ from S1's T=0.7.

## 6. Files
`forced_stop/`: `review_checks.py`, `build_forced_stop.py`, `answer_gap.py`, `variant_prompt_prefix.py`, `fresh_seeds.py`, `design_numbers.py`, `screen_sizes.py`. Outputs in `forced_stop/out/`: `REVIEW_CHECKS.json`, `PREFLIGHT.json`, `ANSWER_GAP.json`, `VARIANT_P.json`, `fresh_screen_seeds.json`, `DESIGN_NUMBERS.json`, `SCREEN_SIZES.json`, `cuts_manifest.json` (4,512 cuts with proxy and second-pass flags), `example_rows.jsonl`.
