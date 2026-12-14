# Forced-stop training round: CPU prep ($0, nothing launched on Modal/GPU)

Sun 6 Dec 2026, 14:15 GMT (Europe/London = UTC+0). Branch `submission-skeleton`, base `thinkingmachines/Inkling-2-Mini` rev fcd43a42, Halo 1.3.0 (12fac07e). Code lives in `round2/pivot/forced_stop_train/`; preregistration in `PREREG_FORCED_STOP_ROUND.md` (plan commit f61f98eb, before any GPU).
**Champion is now GRPO checkpoint-50** (`SCREEN100_REPORT.md`: finish 46 vs 29, success 35 vs 24 on 400000-400099). **Starting from ckpt-50 is the default for both forced-stop arms**: arm `grpo50` (forced rows only) and arm `combined50` (GRPO + forced rows). The from-base arms (`base`, `combined`) stay as ablations.
Authorship: the bulk code came from a Claude Code cloud session on branch `claude/cloud-spec-implementation-*` of the private repo from `CLOUD_SPEC.md`; I reviewed the diff, fixed it (below) and ran every check myself. Several early launch attempts may have left duplicate cloud sessions (unverified, harmless, no cost to the box).

## (a) Variant-P forced-stop round on CPU
| piece | file | notes |
|---|---|---|
| group builder | `build_groups.py` | real pilot files (`forced_stop/pilot/{data,out}`), default cuts **1,600 + 1,800** (cuts <= 1,400 mostly lack the answer), 1 forced group per (trace, cut): 4 forced answers (reward 1 if the frozen scorer says ok else `--wrong-reward` 0) + 1 natural 64-token contrast tail (reward 0). Leak guard on seeds, prefix round-trip asserts, prompts never left-truncated. |
| Halo wrapper | `fs_offline_grpo.py` | runs Halo's own `scripts/training/grpo/offline.py` with 2 patches: pre-rendered str prompts pass through the chat template, and `_close_completions` no longer appends an EOS. Needs `generate_eval_examples: false`, `dataset_num_proc: 1` (asserted). Optional `init_adapter` continues an existing LoRA (`PeftModel.from_pretrained(is_trainable=True)`, trainer gets `peft_config=None`). |
| configs | `configs/fs-reinforce-from-grpo50.yaml` (default A), `fs-combined-from-grpo50.yaml` (default B), `fs-reinforce-from-base.yaml`, `fs-combined-grpo-plus-forced.yaml` | reinforce, quantile_norm, min_log_prob -3, kl 0, max_prompt_length 3,712, 50 steps x 8 rows, lr 1e-4 cosine, LoRA r16/alpha 32 (same target regex as the champion). |
| gate scorer | `screen_gate.py` | finish / success / **correct-when-finished** per arm + the preregistered gate; self-test reproduces the finished screen. |
| Modal CPU preflight | `modal_preflight_train.py` (+ `fs_stage.py`) | **written, never run.** Checks imports, sha-equal mounted files, the two patches, config parse for all 4 arms, ckpt-50 on the volume, a 1-step tiny trainer. GPU function is a skeleton behind `FS_LAUNCH_APPROVED = False`; timeout 980 s, cap $1.53. |

**Real data built (357 groups, 1,784 rows)**: L3-full 130 @1600 + 152 @1800, L3-mid 17 + 19, L3-mini 14 + 25; 1,427 forced + 357 natural rows; pooled rescue rate 0.328, 247 groups with all four forced correct; prompt tokens min 2,176 / median 3,387 / max 3,594; forced completions 38-57 tokens. Counts match the pilot report (L3-full @1800 any-of-4 152/327). `groups.jsonl` sha256 4b49337e06bcf174...; byte-identical after rebuilding with the final code.
**Mini tokenization of the real prompts** (`out/TOKENIZATION_CHECK.json`, via Halo's `tokenize_offline_grpo_rows`): 0 violations, 0 left-truncated, no doubled `<|end_message|>`, forced rows = [200010, 200001, 200004] ... [200010, 200006], natural rows 64 tokens with no special token, max sequence 3,658 <= 3,712 + 64.

**Dry-runs through the real Halo path** (tiny random Mini-shaped model, CPU, 2 optimizer steps, accum 2, **real-length rows up to 3,577-token prompts**, adapter saved and reloaded; `out/DRYRUN_*.json`):
| arm | rc | loss (step 1) | grad_norm | what it shows |
|---|---|---|---|---|
| `base` | 0 | 7.489 | 0.669 | 16 forced rows template-exact 16/16, 4 natural rows without eos/end, max prompt 3,577; adapter saved + reloaded |
| `grpo50` | 0 | 7.497 | 0.884 | init adapter lora_B sha16 a1d707d0d416c355 (abs sum 3,183.220) logged at start == the file; after 2 steps the adapter changed in all 80 tensors (max delta 1.5e-4, abs sum 3,183.233), same key set: continuation really trains from the init, it does not re-initialise |
| `combined` | 0 | 13.756 | 1.022 | 2 GRPO groups (2,048-token completions) + 2 forced groups in one run: 36 rows, 16 forced template-exact, 16 GRPO rows |
| `combined50` | 0 | 13.740 | 2.348 | same, continuing the init adapter |
(Loss values are of a random tiny model: they prove the path runs end to end, not that learning works.)
**Stop-token gradient** (`out/STOP_TOKEN_GRAD.json`, real group 0, rewards [1,0,0,0,0], advantages [+1.282, -0.253 x 4]): gradient on the `<|end_message|>` logit under `reinforce` matches the analytic value; the net push on END is positive for every k-of-4 pattern (sum of forced advantages 0.52 / 0.63 / 0.73 / 1.01 for k = 1..4); LoRA grad norm 0.61 unclamped, 1.42 with the `min_log_prob` clamp; `prob_weighted` is ~5e-6 weaker on the stop token (p ~ 5e-6), so `reinforce` is used. `quantile_norm` is **not** zero-sum under ties, so "advantages sum to zero" is false and is not claimed.
**Correct-when-finished guard** (steer 1; `maint_advantage_guard.py`, `out/ADVANTAGE_GUARD.json`, Halo's own advantage code on all 357 real groups): correct forced answers **+0.253 .. +1.282** (mean +0.350, n 1,173), wrong forced answers **-0.842 .. -0.253** (mean -0.371, n 254, in 110 groups), within-group margin correct - wrong >= **1.366** (mean 1.453), natural contrast row **-1.282 .. -0.253** (mean -1.025). Contrast-row value by pattern: k=1 -0.253, k=2 -0.524, k=3 -0.842, k=4 -1.282. All 15 correctness patterns of 4 forced answers: correct > 0 and wrong < 0, 0 failures. Stronger variant `--wrong-reward -0.5` ranks wrong forced answers below the natural tail (patterns also all pass; wrong -0.84 .. -1.28, natural up to 0.0); default stays 0.0 (tie with the tail) because the clamp stops wrong rows pushing END down anyway and the extra push lands on the answer body. Limitation: END is only pushed *up* (correct rows); it is not conditioned on answer quality, so over-eager stopping shows up in cwf, which is why cwf >= 76% is part of the primary gate.

## (b) Combined arm
Mix **0.5 by row count** (the sampler draws rows uniformly): 560 groups = 311 GRPO (1,244 rows, the frozen dataset: L3 207 + L1 104; FULL dropped in the frozen plan, so not the brief's 175+60+23) + 249 forced (1,245 rows). Of the 400 rows a 50-step run trains: ~200 GRPO + ~200 forced (0.25 -> 300/100, 0.75 -> 100/300). Why: forced rows carry ~1 high-signal token each and need many groups per step; a GRPO row has ~1,800 loss tokens and dominates dapo's token normaliser, so even at 50/50 forced rows are only 2.5% of loss tokens (0.8% at 0.25, 7.0% at 0.75). All rows use `reinforce` (changes the GRPO rows from `prob_weighted`; one-line switch). Equivalence check: GRPO rows pre-rendered to the str schema give identical completions and advantages to the stock path (24 groups / 96 rows). `combined.jsonl` (7.7 MB, sha d7e096c03e080cd9...) is regenerated by `build_combined.py`, not committed. **From ckpt-50 the GRPO rows are the same 311 groups ckpt-50 already trained on (400 rows = ~1.3 epochs); continuing adds ~0.65 epoch, ~2 epochs total**: a repeat-data risk specific to `combined50`.

## (c) Pricing (`price.py`, `out/PRICE_TABLE.json`; $0.001414/s, +100 s per launch; one re-price command: `bash reprice.sh PILOT_RESULT_JSON PILOT_SAMPLES_JSONL`)
Measured inputs: GRPO 9.6 s/step on ~2.8k-token rows (+98.7 s fixed); forced rows ~3.65k tokens -> **12.5 s/step expected** (16 s/step sensitivity); screen 100 seeds took 2,800 s (model 3,036 s, so ~8% conservative); pilot prefill 17.5k tok/s, computed/unique 0.88, 129 s fixed; S1 steady 4,487 tok/s.
| launch | expected $ | cap $ | fits $10/run |
|---|---|---|---|
| **A. train P-from-ckpt50** (default) | 1.20 | 1.53 | yes |
| **B. train combined-from-ckpt50** (default) | 1.10 | 1.40 | yes |
| C / D. from-base ablations | 1.20 / 1.10 | 1.53 / 1.40 | yes |
| sensitivity, any arm at 16 s/step | 1.44 | 1.84 | yes |
| **S2. screen 2-way ckpt-50 + new, 100 seeds** | 4.56 | 5.25 | yes |
| **S3. screen 3-way base + ckpt-50 + new, 100 seeds** | 6.60 | 7.60 | yes |
| ckpt-50 + 2 new (no base), 100 seeds | 6.73 | 7.75 | yes |
| base + ckpt-50 + 2 new, 100 seeds | 8.77 | 10.09 | **no** (9 cents over) |
| 2-way, 150 seeds, one launch | 7.27 | 8.37 | yes |
| **2-way, 200 seeds as 2 x 100 (preregistered)** | 9.13 | 10.51 total / 5.25 each | yes per launch |
| 3-way with base, 200 seeds as 2 x 100 | 13.21 | 15.20 total / 7.60 each | yes per launch |
| 2-way / 3-way, 200 seeds in ONE launch | 8.90 / 12.98 | 10.24 / 14.93 | **no** |
| follow-up forced sampling, L3-full 1600+1800 / all tiers 1600+1800 | 0.67 / 0.96 | 0.83 / 1.22 | yes |
Paths (each launch checked separately): A then S2 **$5.76 / cap 6.78**; A then S3 7.80 / 9.13; A + B then ckpt-50 + 2 new 9.03 / 10.67; PATH with regeneration (below) + A + S2 7.81 / 9.37. Registered full design (A, then 2 x 100 two-way) = $1.20 + $9.13 = **$10.33 expected, $12.04 cap**, against $45.43 left of the $50.
**Base reuse, stated honestly:** the finished screen's base results exist only for 400000-400099, whose set is now spent on ckpt-50; a paired test needs the same items, so a base arm on seeds 400120+ needs its own base pass (included in the 3-way prices). The champion arm also has to be re-run on the new seeds (it is in every price above). The multi-adapter screens need the screen runner (another worker's `modal/` files) to load several adapters in one process: not written.

## Do the base-trace prefixes matter when training from ckpt-50? Regenerate from ckpt-50?
Flag: **yes, partly off-policy, and untested.** The forced-stop data is (i) prefixes cut from **base-model** S1 traces (T 0.7), (ii) forced answers **sampled from the base model**, (iii) selected: only groups with >= 1 correct forced answer, and the pilot over-sampled P2-true prefixes (181 of 481 cuts, vs 24% of all truncated traces at 1,800). ckpt-50 finishes more (46% vs 29%) so its own truncated traces are a different population (probably harder / loopier), and the stop trigger might key on base-style content. Effects: the learned "stop now" may transfer less to ckpt-50's own prefixes, and teaching stop only where an answer exists risks over-eager stopping (cwf drop, which the gate checks). The END token is the same one in both policies and LoRA lineage is shared, so I expect a transfer but have no measurement; the first screen is that measurement.
**Regeneration price** (`regen_from_ckpt50` in `price.py`): ~828 L3 samples from ckpt-50 give the pilot's 447 truncated traces (ckpt-50 truncation 54%), ~1.41M decode tokens. With vLLM serving the adapter at the S1 rate of 4,487 tok/s x LoRA factor: **$0.90 optimistic (1.0) / $1.09 expected (0.7) / $1.34 pessimistic (0.5), cap $1.13-1.71**; plus the forced-answer follow-up (all tiers, cuts 1600 + 1800) $0.96 / cap $1.22 -> **about $2.0-2.5 total in 2 launches, far under $10 each**. If vLLM cannot serve a LoRA on Mini (never tried: S1 and the pilot used the base model), the fallback is the screen's HF generate: $16.54 expected, 2+ launches. Missing code: an S1 sampler that loads the adapter (not written; `pivot_sample.py` is the base-model sampler). **Recommendation:** train A on the existing data first ($1.20, data in hand); regenerate only if A shows a stop signal but fails the cwf gate or plateaus, or if Jerry wants on-policy before spending $9 on the screen.

## Open risks / first-contact items
1. **Nothing ran on the real Mini yet.** The tiny-model dry-run proves plumbing; first real contact is the GPU run (memory at 3.6k tokens + 1.8k-token completions in `combined*`, step time 12.5 s is an extrapolation).
2. ckpt-50 continuation uses Halo internals (`PeftModel.from_pretrained(is_trainable=True)` with `peft_config=None`) proven only on the tiny model; the real adapter's keys are `base_model.model.model.language_model.layers.N...` (240 keys, r16/alpha32, revision fcd43a42): a key-name mismatch would show at step 0 (init lora_B checksum line, asserted against the file) and the stage aborts. The CPU preflight cannot catch it (tiny model). Fallback mode `load_state` exists.
3. Prompt length up to 3,594 tokens (+64): memory on the H200 untested; `max_prompt_length` 3,712 (asserted, never left-truncated).
4. Off-policy and selection bias (previous section); rescue rates are per-sample 31.7-39.7% on L3-full, any-of-4 39.8-46.5%.
5. `combined50` re-uses the 311 GRPO groups (~2 epochs total).
6. Primary gate is noisy: n=200 power 0.75-0.90 at +10 pp, ~0.3-0.4 at +5 pp; the cwf >= 76% bar equals ckpt-50's own level (a true-equal adapter passes ~55%). See PREREG section 6.
7. Moving parts owned by others: the screen runner does not yet score cwf as a gate (use `screen_gate.py` on its `records.json`) nor load several adapters.

## Needs a decision or finalization
* Jerry: approve the preregistration (arms, n=200 as 2 x 100, alpha 0.05 one-sided, m, cwf 76%) and the launch caps (A $1.53, screen launches $5.25 or $7.60) before any GPU.
* Run the written Modal CPU preflight (`modal run modal_preflight_train.py::preflight_main --arm grpo50`, ~$0.002) before the GPU run.
* After training A: write the screen runner changes (multi-adapter) and launch; then score with `screen_gate.py`.
* Optional: write the ckpt-50 S1 sampler if on-policy prefixes are wanted.
* Re-price after any new measurement with `reprice.sh`; the pilot-derived constants are in `price.py`.

## Reproduce ($0, CPU)
```
export PIVOT_TOKDIR=/workspace/halo-staging/round2/pivot/tok
python build_groups.py --pilot-dir ../forced_stop/pilot --s1 <merged_samples.jsonl> --out data        # sha 4b49337e...
python build_combined.py                                                                              # sha d7e096c0...
python maint_verify_tokenization.py data/groups.jsonl --max-prompt 3712 ; python maint_stop_token_probe.py ; python maint_advantage_guard.py data/groups.jsonl
python run_tiny_fs_grpo.py WORK --arm grpo50 --steps 2 --accum 2 --groups 2 --max-len 3712 --dataset data/groups.jsonl
python screen_gate.py --selftest ; python prereg_power.py out/PREREG_POWER.json ; bash reprice.sh <pilot result.json> <pilot samples.jsonl>
pytest test_fs_train.py     # 35 passed
```
