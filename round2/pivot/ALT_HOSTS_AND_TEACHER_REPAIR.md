# Alternative Mini hosts and teacher-repair pricing

Zero spend. Research and list-price arithmetic only, Saturday 5 Dec 2026, evening Europe/London (UTC+0). No completions, no GPU or Modal runs, no account sign-ups, no pushes. OpenRouter metadata was read from the public `GET /api/v1/models` and `GET /api/v1/models/thinkingmachines/inkling-2-mini/endpoints` endpoints (no `Authorization` header, no chat/completions).

**Headline.** No OpenRouter provider or partner host was found that serves unquantized bf16 Inkling-2-Mini at a known copy of revision `fcd43a42` with a verified Halo chat template. Stay on Modal for Mini sampling. A teacher-repair arm that writes short, scorer-verified L4 claim-assembly traces is allowed under the published rules if it is disclosed and leak-checked. Do not reuse Inkling-2-Small as the teacher. Recommended teacher: Mistral Large 4 with reasoning, first a 20-attempt probe (expected about $0.14, cap $0.25), then 200 accepted traces only if the probe clears the yield and length gates (expected $2.80, cap $6.40). None of this is approved to run.

## 1. Exact Mini weights on a host

The bar was: the exact Inkling-2-Mini weights, unquantized (bf16), the same revision if knowable (`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`), and the same chat template.

That bar is stricter than “someone hosts a model called Mini”. The Hub checkpoint itself is mixed NVFP4/MXFP8 (about 20 GB). Halo’s Mini path dequantizes the experts to bf16 and, at EP1, trains LoRA over that 52.8 GB bf16 model — the path used for our SFT and for the Transformers+PEFT eval:

> The release keeps Small's expert layout, NVFP4 on layers 0–19 and MXFP8 on 20–23. Unlike Small's, it loads through `from_pretrained`, which dequantizes the experts to bf16. So it trains at EP1 on one card as a 52.8 GB bf16 model […]
>
> At EP1 the release loads whole […] and LoRA trains over its bf16 experts
>
> — `agent-docs/models/inkling2.md`, section “Inkling-2-Mini” (lines 159 and 165 of this checkout; same text on `whitecircle/halo` `competition`)

S1 sampling already used vLLM on Modal, which serves the quantized experts; the known risk is that this is not the same numerical path as the bf16 eval. A hosted fp4/nvfp4 API would have the same problem, plus an unverified revision and template. We only move S1-style sampling off Modal if a host clearly serves the bf16 materialization.

### 1.1 OpenRouter (metadata of 5 Dec 2026)

Seven endpoints, all under `thinkingmachines/inkling-2-mini`, Hugging Face id `thinkingmachines/Inkling-2-Mini`, canonical slug `thinkingmachines/inkling-2-mini-20261120`. Every endpoint name uses the 20 Nov 2026 date tag. None publishes a git revision, and none reports `bf16`, `fp16` or `fp32` in the `quantization` field. `architecture.instruct_type` is `null`; the chat template is not given.

| Provider tag | `quantization` | Context | Input / output / cache read, $/1M |
|---|---|---|---|
| Darkbloom `darkbloom/nvfp4` | **nvfp4** | 1,048,576 | $0.02625 / $0.105 / $0.01176 |
| Prime Intellect `primeintellect/flex` (tier flex) | **fp4** | 1,048,576 | $0.0375 / $0.15 / $0.0075 |
| Prime Intellect `primeintellect/fp4` | **fp4** | 1,048,576 | $0.06 / $0.24 / $0.012 |
| Relace `relace/fp4` | **fp4** | 131,072 | $0.075 / $0.30 / $0.015 |
| DeepInfra `deepinfra/fp4` | **fp4** | 1,048,576 | $0.075 / $0.30 / $0.015 |
| Io Net `io-net/nvfp4` | **nvfp4** | 262,144 | $0.12 / $0.45 / $0.019 |
| Prime Intellect `primeintellect/fast` (tier priority) | **fp4** | 1,048,576 | $0.15 / $0.60 / $0.03 |

The OpenRouter model-list default price is Prime Intellect fp4 ($0.06 / $0.24). No other Inkling-2-Mini id exists on the 464-model list.

### 1.2 Partner and similar hosts

- **DeepInfra** (`https://deepinfra.com/thinkingmachines/Inkling-2-Mini`): $0.075 / $0.30 / $0.015, listed as **fp4**. Model-properties table: “Precision: NVFP4 and MXFP8”. Not bf16.
- **Fireworks** (`https://fireworks.ai/models/fireworks/inkling-2-mini`, id `accounts/fireworks/models/inkling-2-mini`): serverless **$0.15 / $0.015 cached / $0.50**. The page points at the Hub repo and repeats that the model is “deployed natively in NVFP4, with the last four layers in MXFP8”. It does not advertise an unquantized bf16 serverless endpoint. (A BF16 mention on that page is SkyRL fine-tuning rollouts, not Fireworks serving.)
- **Together AI** (`https://www.together.ai/models` and model pages): Inkling, Inkling Small and Inkling 2 Small are listed; **Inkling 2 Mini is not**. The public `https://api.together.xyz/v1/models` endpoint returned HTTP 401 without a key; it was not retried with a credential.
- **Nebius Token Factory** (`https://nebius.com/token-factory/models`): **Inkling-2-Small is listed, Inkling-2-Mini is not**.
- **Baseten** (`https://www.baseten.co/library/inkling-2-mini/`): a library card for deploying Mini on B200 or RTX PRO 6000 with DSpark, not a published bf16 serverless of a pinned revision. Deploying it ourselves is the same class of work as Modal, where the stack already runs.
- **Mistral La Plateforme**: no Inkling models (Mistral’s own catalogue only).
- **Hugging Face Inference Providers** (public catalogue): Mini is routed to DeepInfra and Prime Intellect, i.e. the same fp4 endpoints as OpenRouter.
- **Thinking Machines Tinker**: the Hub card says the playground offers inference-only access. Public write-ups describe Tinker sampling rates around $0.15 / $0.50 and do not state a bf16 dtype or the `fcd43a42` revision. Not verified without an account; not treated as a pass.

**Conclusion for Task 1: stay on Modal for Mini sampling.** No eligible bf16 host was found.

### 1.3 What the ineligible hosts would have cost (informational only)

These figures are **not a proposal to switch**. They compare list prices for a 977-item × k=4 job (3,908 requests), 1,400 completion tokens average, plus prompts. Prompt tokens use the preregistered mix in `PIVOT_COST.txt` section 5: weighted **1,038.825** prompt tokens per request (L3-full 13/40 at 1,787, L3-mid 7/40 at 1,089, L3-mini 7/40 at 622, L1-full 9/40 at 339, L2-full 2/40 at 1,036, L2-mid 2/40 at 611). Totals: **4.060M prompt + 5.471M completion**. The “+15%” column applies the Pilot 1 observation that the OpenRouter price-list tally ran 15% below `usage.cost` (`round2/pilot/PILOT_REPORT.md`: $0.1261 list vs $0.1477 actual).

| Host (all fp4 or nvfp4 — ineligible) | List $ | List + 15% |
|---|---:|---:|
| Darkbloom nvfp4 | 0.681 | 0.783 |
| Prime Intellect flex fp4 | 0.973 | 1.119 |
| Prime Intellect fp4 | 1.557 | 1.790 |
| DeepInfra / Relace fp4 | 1.946 | 2.238 |
| io.net nvfp4 | 2.949 | 3.392 |
| Fireworks serverless | 3.345 | 3.846 |
| Prime Intellect fast fp4 | 3.892 | 4.475 |

Modal’s **actual S1 cost was $1.84** (`ap-8mAFUwBqvvAv6t6l5fX9vb`) for **330 accepted traces**, which is a different job: 741 ladder items (2,962 samples, 5.20M generated tokens) plus 240 FULL trajectories, including start-up and idle, at about 4,450 tok/s on one H200. Re-pricing only the ladder completions plus the same prompt estimate on Darkbloom is about $0.63 list / $0.72 after 15%. That is cheaper in dollars, but it still fails the bf16 / revision / template bar, and it would sample from the quantized path rather than the bf16 model we train and judge. Throughput on the cheap OpenRouter endpoints is tens to low hundreds of tok/s per stream, not the H200 aggregate we already measured.

## 2. Teacher-repair arm: rules, then price

The idea: a strong model writes short, scorer-verified L4 claim-assembly traces as an extra SFT slice, then we compare self-distill only vs self-distill plus that slice on an L3/L4 screen.

### 2.1 Competition rules (external models and synthetic data)

There is **no ban** on external-model or synthetic training data. The binding constraints are disclosure, licence, and no overlap with eval.

From the official competition branch of `whitecircle/halo` (same text in this checkout):

> **Post-training (`ft-*`):** post-train a model with Halo so it gets measurably better at something useful. Your code, data and model have to be public by the final submission. Your training data must not overlap your eval: the judges check for duplicates and test on fresh items.
>
> — [whitecircle/halo `competition` README](https://github.com/whitecircle/halo/blob/competition/README.md), the Post-training bullet under “Tracks” (line 115 of the 5 Dec 2026 raw file). Also at [https://raw.githubusercontent.com/whitecircle/halo/competition/README.md](https://raw.githubusercontent.com/whitecircle/halo/competition/README.md).

> Training data must not overlap the eval: the judges check for exact and near duplicates, test on fresh items and run a general check for regressions.
>
> — [AGENTS.md](https://github.com/whitecircle/halo/blob/competition/AGENTS.md), “Post-training tracks” (line 138).

The official manifest has a field specifically for models that wrote the data:

> `generated_with: []    # models that generated the data, each as "<service>: <model>"`
>
> — [competition/submission.yaml](https://github.com/whitecircle/halo/blob/competition/competition/submission.yaml) line 111, official `competition` branch (same comment in `git show competition:competition/submission.yaml` of this repo).

The writeup must name third-party models and versions:

> The writeup […] covers what was done and why, the method, the results before and after, how to reproduce, every third-party model and dataset with its version, the line `Team lead: @handle`, and a "Platforms used" section.
>
> — official `AGENTS.md` line 193; the `writeup` comment in `competition/submission.yaml` (lines 155–157) also requires “third-party materials”.

`agents[].model` is **not** the teacher field. It is for coding agents:

> `agents: []          # coding agents used: - {name: "Claude Code", model: "..."}`
>
> — official `competition/submission.yaml` line 159.

The Competition Terms, which bind, explicitly allow building on models and using partner AI tools, with attribution:

> 4.2 […] You may build on existing open-source code, models and datasets and on your own prior work, provided that their licenses permit such use. You must attribute all third-party materials and list the models and datasets used, including their versions.
>
> 4.3 You may use AI tools, including tools for which Partners provide Credits. You remain fully responsible for your Submissions.
>
> — [Halo Competition Terms](https://whitecircle.com/halo/competition/terms.md), sections 4.2 and 4.3 (last updated 26 Nov 2026).

The competition page itself advertises partner credits for this use:

> OpenRouter — API credits. Credits for hundreds of models behind one API, for data generation and judging.
>
> Token Factory by Nebius — Compute credits. Token Factory for generating synthetic training data with open models.
>
> — [https://whitecircle.com/halo/competition](https://whitecircle.com/halo/competition), “$5M total in compute and API credits”.

The same page’s FAQ: “You can build on anything, as long as your submission uses Halo and the partner's technology for that track.”

**Practical requirements if this arm is ever run:** list the teacher as `generated_with` entries like `"mistral: mistral-large-4"` or `"openrouter: mistralai/mistral-large-4-0"`; name the model and version in the writeup and in “Platforms used” (and `partner_tracks` if OpenRouter or Mistral credits are used); publish the slice; run the same leak and split checks as S1 (no overlap with FROZEN 7700–7735, HELDOUT 20000–20099 including L4 20000–20039, R1 train, pilot 200000–200799, or pivot ≥300000); keep accepted traces scorer-verified and free of second pass.

### 2.2 Why not Inkling-2-Small

Pilots already answered this.

- Pilot 1 (`round2/pilot/PILOT_REPORT.md`): 14/60 = **23.3%** scorer success (Wilson 14.4–35.4%). L4-style claim assembly failures **37/60** (34 wrong gate, 3 wrong circuit). Median accepted tokens-to-answer **1,315** vs a 900-token length target.
- Pilot 2 (`round2/pilot2/PILOT2_REPORT.md`): 10/60 = **16.7%** (Wilson 9.3–28.0%), STOP. Claim-assembly failures again **37/60** (27 wrong gate, 8 wrong circuit, 2 wrong components). Median accepted length **1,374**. Paired vs pilot 1: 11 vs 8 on 50 slots.

Small finds evidence often enough; it fails at assembling the gate. A teacher for this slice needs stronger reasoning, a brevity cap, and the same frozen scorer. Length must be a hard filter (≤900 tokens-to-answer), not a hope.

### 2.3 Teacher choice and token model

**Recommended teacher: Mistral Large 4**, via La Plateforme credits or OpenRouter id `mistralai/mistral-large-4-0`. Public prices agree: **$0.70 / $2.10 per 1M** input/output ([Mistral pricing](https://docs.mistral.ai/inference/pricing), “Generalist models”; OpenRouter /models of 5 Dec 2026). OpenRouter marks reasoning as optional, default **on**, efforts `high` / `none`, default `high`.

Alternatives, not preferred as the first arm:

| Model | List $/1M in/out | Role |
|---|---|---|
| Magistral Medium (La Plateforme only; not on the OpenRouter list tonight) | $2 / $5 | Stronger dedicated reasoner; 2–3× Large 4, only if the probe fails on quality not price |
| Magistral Small (La Plateforme) | $0.50 / $1.50 | Cheaper reasoner; may still be weak on claim assembly |
| OpenRouter `z-ai/glm-5.3-flash` | $0.15 / $0.50 | Inexpensive reasoner if credits or cash are tight |
| OpenRouter `deepseek/deepseek-v4.1-flash-1017` | $0.02 / $0.20 | Cheapest; quality on this toy task is unknown |

Yield on L4 is **unmeasured** for any of these. The table below uses three attempt-to-accepted rates (solve × pass of the length and no-second-pass filters): low 28%, mid 50%, high 72%. Token use is scaled from Pilot 1 (60 attempts, 299 turns, 101,678 completion tokens, about 502k prompt tokens inferred from the $0.1261 list tally, mean tokens-to-answer 1,695):

- **Expected tokens** (brevity holds): 6,300 prompt + 800 completion per attempt.
- **Conservative tokens** (prompts barely shrink): 8,370 prompt + 900 completion per attempt.

All dollar figures below already include the 15% price-list undercount, except where a column is labelled “list”.

**Mistral Large 4, including +15%:**

| Accepted traces | Expected (50% yield, expected tokens) | Cap basis (28% yield, conservative tokens) |
|---|---:|---:|
| 150 | $2.10 | $4.77 |
| **200 (recommended)** | **$2.80** | **$6.37 → cap $6.40** |
| 300 | $4.20 | $9.55 |

A fixed **20-attempt probe** (no adaptive retry): about $0.14 expected, $0.18 conservative, **cap $0.25**. GO to the 200-trace run only if probe solve ≥ 50% and median accepted tokens-to-answer ≤ 900. If the probe is below 35% solve or still long, stop; do not spend the $6.40 cap to rediscover Small’s failure mode.

For comparison only, 200 accepted at mid yield / expected tokens, including +15%: Magistral Medium $7.64 (cap at low/conservative $17.45 — too expensive unless credits are idle and Large 4 fails); Magistral Small $2.00; GLM-5.3-Flash $0.62; DeepSeek V4.1 Flash $0.13. Those cheaper OpenRouter models remain a fallback if a Large 4 probe is too costly in credits, not a substitute for the quality bar.

Cash can be $0 if Mistral or OpenRouter competition credits cover the usage; the figures are still the credit burn, and `usage.cost` (or the La Plateforme invoice) is the source of truth.

### 2.4 Comparison design and extra GPU cost

Two adapters, same Halo recipe and fail-fast gate, same 3-epoch LoRA, seeds still disjoint:

- **Arm A — self-distill only.** The existing S1 set (`sft_pivot.jsonl`, 426 rows, sha256 `4628b856…`). S2 already priced at **$1.56 expected / $2.70 cap** (`S1_REPORT.md`).
- **Arm B — self-distill plus teacher slice.** Arm A plus 150–200 accepted L4 traces (one shortest clean trace per item; per-turn rows as in R1/FULL, or last-turn-only if a row-budget is needed). SFT time grows with tokens. 200 short traces are much smaller than the 899k tokens/epoch already in Arm A if we keep last-turn or compact trajectories; treat Arm B SFT as **about $1.56–2.20 expected**, still under a **$2.70** cap unless tokenization shows otherwise. Re-run the train CPU preflight before any GPU launch.

**Screens** (greedy, 2048 cap, adapter-only first, vs the existing base 2048 ladder: L3-full 8/30, L4-full 7/30, `competition/LOCK.md`):

- E0 L3-full, 30 items: **$0.70 expected / $0.94 cap** (already in the pivot price list).
- A new E0-style L4-full, 30 items: same size as L3-full, priced the same, **$0.70 / $0.94**, one pass per arm.

Extra GPU versus the current “S2 + E0 L3 on Arm A only” plan, if both arms are trained and both L3 and L4 are screened:

| Item | Expected | Cap |
|---|---:|---:|
| Second SFT (Arm B) | 1.56 | 2.70 |
| Second L3 E0 (Arm B) | 0.70 | 0.94 |
| L4 screen × 2 arms | 1.40 | 1.88 |
| **Extra GPU total** | **3.66** | **5.52** |

E1 (3 seeds × 2 arms on L3, $3.67 / $4.28) and later evals stay unapproved and should wait on a clear E0 move (the prereg +15pp finish rule on L3, and a pre-registered L4 finish rule, e.g. 7/30 → at least 12/30).

**Incremental all-in for the teacher idea** (Large 4, 200 traces, plus the extra GPU above): expected about **$6.46**, cap about **$11.92**. Sequence if Jerry ever approves work: (1) 20-attempt probe, cap $0.25; (2) 200-trace collection, cap $6.40; (3) leak/split checks; (4) S2 literals and preflight for each arm; (5) E0 L3 and L4. Stop at the first failed gate. The locked R1 fallback remains the submission unless a screen shows a real gain.

## 3. Recommendation

1. **Stay on Modal** for any further Mini sampling or SFT. No eligible bf16 host; do not spend to “save” S1 dollars on a quantized API that would not match the judged model.
2. **Teacher-repair is legal** if disclosed in `generated_with`, the writeup, and Platforms used, and if training seeds stay off the eval sets. It is not required for a valid submission.
3. **Do not use Inkling-2-Small.** Use **Mistral Large 4** with reasoning and a ≤900-token accept filter.
4. If a teacher arm is wanted, ask for a **$0.25 probe** first, then a **$6.40 cap** for 200 accepted L4 traces, then a separate go for the extra GPU comparison ($3.66 expected / $5.52 cap). Nothing in this note is a launch approval.
5. Until then, the live path is unchanged: S1 data is in hand; S2 and evals are still waiting on Jerry.

## 4. Sources checked (5 Dec 2026)

- OpenRouter public `/api/v1/models` and `/api/v1/models/thinkingmachines/inkling-2-mini/endpoints`
- https://openrouter.ai/thinkingmachines/inkling-2-mini
- https://deepinfra.com/thinkingmachines/Inkling-2-Mini
- https://fireworks.ai/models/fireworks/inkling-2-mini
- https://www.together.ai/models and Together Inkling 2 Small / Inkling / Inkling Small model pages
- https://nebius.com/token-factory/models
- https://www.baseten.co/library/inkling-2-mini/
- https://huggingface.co/thinkingmachines/Inkling-2-Mini
- https://docs.mistral.ai/inference/pricing
- Official rules: https://github.com/whitecircle/halo/blob/competition/README.md , `AGENTS.md`, `competition/submission.yaml`; https://whitecircle.com/halo/competition and `/halo/competition/terms.md`
- Local: `round2/pivot/S0_REPORT.md`, `S1_REPORT.md`, `PIVOT_COST.txt`; `round2/pilot/PILOT_REPORT.md`, `round2/pilot2/PILOT2_REPORT.md`; `competition/LOCK.md`; `agent-docs/models/inkling2.md`
