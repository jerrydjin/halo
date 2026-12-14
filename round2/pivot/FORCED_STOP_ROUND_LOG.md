# Forced-stop round: milestone log

Times are GMT (Europe/London, UTC+0). Spend in `SPEND_LEDGER.md`. Standing autonomy (Jerry, "go B", relayed 14:09 GMT 6 Dec): Modal runs up to $10 hard cap each, $50 cumulative since 13:23 UK.

## 0. Dev pick rule (written BEFORE any dev result exists; 6 Dec ~14:25 GMT)
Dev = the E0 harness on dev L3 seeds 20000-20029 (30 items, 2,048 tokens, effort 0.1, T = 1.0, 1 sample per seed per arm), arms ckpt50 / grpo50 / combined50 in one model load, scored with the frozen scorer via `screen_gate.py` (finish, success, cwf = success / finish).
Exactly ONE adapter goes to the preregistered screen (m = 1):
1. A new arm is **eligible** iff its dev success is **strictly greater** than ckpt-50's dev success AND its dev cwf is **>= 0.66** ("not collapsing": 10 pp under the 76% screen bar; cwf undefined, i.e. 0 finished, = not eligible).
2. Among eligible arms pick the higher dev success; tie -> higher cwf; tie -> fewer mean tokens; tie -> grpo50 (the primary candidate in the prereg).
3. **No eligible arm -> STOP, no screen**; report to Tobi.
Dev n = 30 is noisy (a 1-item difference decides eligibility); this is a selection step only, and the screen on fresh seeds 400120-400319 is the test. The dev seeds were already used for E0/E0g of earlier stages (no fresh-seed contact).

## 1. CPU preflight

- 14:19-14:30 UK. Attempt 1 failed at Modal app build (functions not in global scope; no app, $0); attempt 2 (ap-uT4BYGo39p0FIgTnmn9A4t) failed in the tiny trainer because the repo `round2/pivot/tok` has no tokenizer.json (fixed: the tok dir is mounted from staging). Neither is a training crash.
- PASS ap-DW15mDE21ol3D4R4vXuj5g: the REAL ckpt-50 adapter keys checked against the real Inkling-2-Mini module tree (AutoConfig at rev fcd43a42 from the HF cache, meta-device Inkling2LoopForConditionalGeneration): 120 regex-selected modules = 120 file modules, 240 tensors, shapes match, PEFT unexpected 0 / missing 0. Negative control (prefix stripped) fails as it should. combined50 preflight and two re-runs (code hash changed) also PASS. Preflights total $0.021200.

## 2. Training (both from ckpt-50, 50 steps x 8 rows, reinforce + quantile_norm, kl 0)

| arm | app | data rows / sha16 | health gate @3 | mean s/step | peak GiB | wall s | loss 1st->last third | verdict | spend (prov.) |
|---|---|---|---|---|---|---|---|---|---|
| grpo50 (variant P) | ap-oNAhzYSNmXdAELdj1ieH4F | 357 / 4b49337e06bcf174 | PASS 10.27 s, 59.59 GiB | 10.39 | 59.62 | 641 | -0.043 -> -0.696 (pos-neg logp gap 0.004 -> 1.313) | TRAINED_HEALTHY | $0.962798 of $1.53 |
| combined50 | ap-qwZJpmKv8pygBKLiwsCy80 | 560 / d7e096c03e080cd9 | PASS 9.71 s, 60.09 GiB | 9.56 | 60.15 | 550 | 0.028 -> 0.006 (gap -0.147 -> -0.109) | TRAINED_HEALTHY | $0.797333 of $1.40 |

Init adapter checked in-container (lora_B 120 tensors, checksum = file). Adapters: /mnt/halo/checkpoints/interp-pivot-fs-{grpo50,combined50}-lora/checkpoint-50. Both ran ~17-20% under the 12.5 s/step estimate. The logged learning_rate shows 0.0 late in the run only because of 4-decimal rounding (cosine from 1e-4). Cumulative after step 2: $6.351708 of $50.


## 3. Dev pick (L3 seeds 20000-20029, E0 harness: 2,048 tokens, effort 0.1, T=1.0; app ap-tjRM97e6IQi7DEbtDPXSZ8, 14:45 UK)

One H200 load, three arms chunk-interleaved on the same sampling seed; adapter fingerprints file == live for all three (ckpt50 1267.08, grpo50 2318.56, combined50 1727.60). Scored with screen_gate via dev_pick.py (rule from 1d57a9d6, written before any dev result).

| arm | finished | success | CWF (success/finished) | mean tokens | median / p90 finished len |
|---|---|---|---|---|---|
| ckpt50 | 15/30 | 9/30 | 0.600 | 1547 | 1004 / 1430 |
| grpo50 | 30/30 | 0/30 | 0.000 | 38 | 19.5 / 52 |
| combined50 | 12/30 | 9/30 | 0.750 | 1783 | 1380 / 1856 |

Verdict: STOP_NO_ELIGIBLE_ARM. combined50 only ties ckpt50 on success (9 = 9, rule needs strictly greater). grpo50 collapsed: every output is a ~13-55 token stub of empty `<|content_thinking|>` / `<|content_text|>` messages ("finished" but no answer), so success 0 and CWF 0. Per the instruction ("if neither new arm beats ckpt-50 on dev success, stop and report") no screen was launched. Spend: dev $1.580696 (cap $2.71); cumulative $7.934223 of $50. Out files: out/dev/{records,result}.json, out/DEV_PICK.json.


## 4. Root cause of the grpo50 collapse (15:06-15:15 UK; $0 data analysis + one $0.16 probe)

VERDICT: CONFIRMED. Variant-P teaches an UNCONDITIONAL "emit <|end_message|> as the first thinking token". Evidence:

A. Data (data/groups.jsonl, 357 groups, 1,784 rows; probe/groups_advantage_by_cut.json; Halo's own quantile_norm):
- Every prefix is 1,552-1,800 thinking tokens (cuts 1600/1800 only). ZERO rows at short prefixes.
- First completion token: 1,427/1,427 forced rows start with <|end_message|> (200010); the 357 natural rows start with an ordinary thinking token.
- Natural (continue-thinking) rows have reward 0.0 in all 357 groups (build_groups --natural-reward default 0) -> advantage negative in 100% (mean -0.97 @1600, -1.07 @1800). No row anywhere gives continue-thinking a positive advantage.
- Forced-correct rows: advantage > 0 in 100% (mean +0.37/+0.33). Forced-wrong rows: negative (-0.37), BUT min_log_prob -3 (offline_loss.clamp_negative_advantage_logps) gives no gradient to a negative-advantage token with logp < -3, and logp(<|end_message|>) at the cut is about -22 for ckpt-50 (probe below). So nothing ever pushes the stop token DOWN: only up (correct forced rows) and the alternative down (natural rows).
- Prompt rendering is consistent: training prompt = rendered user turn + "<|message_model|><|content_thinking|>" + prefix; eval renders up to the user's <|end_message|> and the model writes "<|message_model|><|content_thinking|>" itself, so eval position "thinking token 0" = training cut 0. The dev outputs of grpo50 are exactly "<|message_model|><|content_thinking|><|end_message|>..." (stop at thinking token 0), i.e. the learned rule applied at a prefix length never seen in training.
- combined50: forced rows are 249/560 rows but < 5% of loss tokens under dapo token normalisation (build_combined.py docstring), so its stop signal was diluted to almost nothing (probe: P(end) 1e-13 -> 1e-7), which is why it tracks ckpt-50.

B. Probe (ap-9ZRKmZ81dHQv05R0MkmyRL, H100, $0.159707): mean next-token P(<|end_message|>) after "<|content_thinking|>" + k thinking tokens of 10 training traces, plus 8 dev prompts rendered exactly as the eval does (k=0). P(stop3 = 200010/200001/200004) is identical to P(200010) to 4 d.p. Full table: probe/probe_table.json.

| arm | k=0 | k=200 | k=800 | k=1600 | dev render k=0 | top-1 = <|end_message|> |
|---|---|---|---|---|---|---|
| base | 6.7e-15 | 1.4e-10 | 4.8e-11 | 2.8e-10 | 7.1e-15 | 0/48 |
| ckpt-50 | 1.8e-15 | 2.5e-10 | 1.2e-10 | 2.3e-10 | 1.9e-15 | 0/48 |
| grpo50 | 0.815 | 0.478 | 0.544 | 0.503 | 0.810 | 47/48 |
| combined50 | 1.4e-13 | 9.9e-08 | 3.6e-09 | 4.4e-08 | 7.4e-14 (n=4) | 0/44 |

The curve is flat (even highest at k=0): stopping is not conditioned on prefix length at all. Hypothesis confirmed, plus two mechanisms: (1) the clamp makes negative forced rows inert, and (2) dilution in combined50.

Implication for a fix: forced early-stop rows with a negative advantage are ALSO inert under min_log_prob -3 while P(end) < e^-3 = 0.05 at short prefixes. They only start acting as a guard once the stop prob drifts above 5%. The active anchor has to be POSITIVE natural continuation rows at short prefixes (and natural reward > 0 there). The design and pick rule (with the collapse guard) are committed in the next milestone, before any result.

## 5. Fixed arm fix50: dev pick rule (written and committed BEFORE the arm is built or trained, so before any result)

Dev set: L3-full seeds 20000-20059 (60 items; inside HELDOUT 20000-20099, which every training builder excludes by assert; leak-checked again against every training row's seed before launch). 400000+ stays untouched. ckpt-50 and fix50 are evaluated in the SAME model load, chunk-interleaved on the same sampling seed. E0 harness: 2,048 tokens, effort 0.1, T=1.0, scored by the frozen scorer via screen_gate.

fix50 goes to the screen iff ALL of these hold:
1. success(fix50) > success(ckpt-50) on the same 60 items (strictly; a tie fails).
2. CWF(fix50) = success/finished >= 0.60 (ckpt-50's dev CWF on 20000-20029). Undefined (0 finished) fails.
3. Collapse guard (Andrej): auto-reject if > 10% of the 60 outputs (> 6) are EMPTY OR NO-ANSWER. That means a finished output whose text after its last <|content_text|> has no "CLAIM" line (this covers the empty-message stubs grpo50 produced), or an output with fewer than 20 non-special characters overall.
4. Collapse guard: median length of fix50's FINISHED outputs >= 300 tokens.
Otherwise: STOP, no screen. ckpt-50's numbers on the 60 seeds are reported as the reference. If it passes, the preregistered screen (PREREG_FORCED_STOP_ROUND.md) runs ckpt-50 vs fix50 on 400120-400319 as 2 x 100 launches, cap $5.25 each, m = 1 (fix50 is the only adapter screened; grpo50 and combined50 were never screened).

## 6. fix50 design (built and dry-run after the rule in 2a7c336b; written locally, not with a cloud session, because it is ~150 lines on top of build_groups and needed the probe results)

- Data `data/fix.jsonl` (build_fix.py; sha256 ecf8a739..., 777 rows; regenerated, gitignored like combined.jsonl; report data/fix_report.json):
  - GRPO 311 groups (kept, Andrej);
  - long-cut forced-stop 272 groups (cuts 1600/1800 ONLY: the only place a stop is rewarded);
  - 194 short-prefix ANCHOR groups, one per distinct trace, k = 0/200/400/600 thinking tokens (49/49/48/48). Each anchor: natural 64-token continuation reward 1, plus 2 forced stops reward 0.
  - Halo's quantile_norm gives every anchor continue A = +0.967 and every anchor forced-stop first token (<|end_message|>) A = -0.431, at k = 0 too (asserted in build_fix.report).
  - Long-cut rows are unchanged: forced first token mean A +0.22, continue -1.02.
- Config `configs/fs-fix-from-ckpt50.yaml`: as combined50 (from ckpt-50, reinforce, quantile_norm, min_log_prob -3, kl 0, 50 x 8) plus three changes:
  - loss_type grpo (was dapo: the dapo token normaliser diluted the 1-token stop decision to nothing in combined50);
  - learning_rate 5e-5 (was 1e-4; drift guard with kl 0);
  - the new dataset.
- Leak check: train seeds 300000-300939; none in 20000-20099 and none >= 400000.
- CPU dry-runs ($0):
  - Tiny Inkling2Loop through the real Halo trainer with fix50's config on anchor k=0 + forced + GRPO + anchor k=200 rows: rc 0, 2 steps, adapter saved and reloaded.
  - Tiny k=0-only run (4 steps): the k=0 stop advantages are all -0.431 and continuation +0.967. P(<|end_message|> | k=0) decreased on all 4 prompts (6.23e-6 -> 6.21e-6). It is small because the clamp makes the negative stop rows inert at logp < -3, so only the positive continuation acts (probe/tiny_k0_check.txt).
- Train: H200, timeout 980 s / deadline 968 s, worst $1.53 (<= $1.6), health gate as before (20 s/step, 120 GiB).


## 7. fix50 training (15:26 UK, ap-a1UYmIhy4iHuuKRpnlaUEt)

Preflight PASS (ap-cvWvFVtqpCMy9yW7Wpb344, $0.004137: data sha/rows 777, leak guard, patches, configs incl. loss_type grpo, ckpt-50 key check, stage twin, tiny trainer).
TRAINED_HEALTHY: health gate PASS at step 3 (9.81 s/step, 60.11 GiB); mean 9.40 s/step, peak 60.16 GiB, wall 558 s, 50 steps, adapter /mnt/halo/checkpoints/interp-pivot-fs-fix50-lora/checkpoint-50 (lora_B abs-sum 1518.26 vs ckpt-50 1267.08; grpo50 drifted to 2318.56). Spend $0.818261 of $1.53. Cumulative $8.969327.
Dev60 (ckpt50 + fix50, one load, plan 34 + 26) launched 15:38 UK as ap-mga55Tggk7JCAZIQrVvLof (cap $3.24); preflight ap-kDzrwA20GqvSqGOxcPkfbR PASS. RESUME NOTE: if interrupted, collect /pivot/fs_eval/dev60/{records,result}.json from halo-runs and run `python dev_pick_fix.py out/dev60/records.json out/dev60/result.json`.


## 8. fix50 dev60 (L3 20000-20059, ckpt50 + fix50 in one load; app ap-mga55Tggk7JCAZIQrVvLof, 15:38 UK, done in 1,719 s) - VERDICT: STOP, no screen

Fingerprints file == live for both adapters. Scored by dev_pick_fix.py (rule 2a7c336b).

| arm | finished | success | CWF | mean tokens | finished len p10 / median / p90 | empty or no-answer |
|---|---|---|---|---|---|---|
| ckpt-50 | 34/60 | 23/60 | 0.676 | 1611 | 858 / 1193 / 1786 | 0 |
| fix50 | 58/60 | 9/60 | 0.155 | 795 | 195 / 715 / 1319 | 0 |

Rule: strict beat FAIL (9 < 23); CWF >= 0.60 FAIL (0.155); no-answer <= 10% PASS (0); median finished >= 300 PASS (715). Paired success: both 8, fix50 only 1, ckpt-50 only 15, neither 36 (exact McNemar two-sided p = 0.0005, diff -23.3 pp, paired Newcombe 95% [-34.8, -11.5]). Finish: fix50 only 25, ckpt-50 only 1 (+40.0 pp).

Reading: the collapse to stubs IS fixed (median finished length 715 tokens, every output has an answer, no 13-55 token stubs), and the stop is now conditional on prefix (finish rate 97% with 195-token p10, so it still stops early on many items, but not at token 0). But it stops too EARLY on average (p25 462, p10 195 tokens): at those lengths the model has not yet found the circuit, so the forced answer is mostly a guess (CWF 0.155 vs 0.676). The anchors teach "stop is bad at k<=600" but nothing says "stop is only good AFTER the circuit is found"; the long-cut stops (prefix 1.55-1.8k) are rewarded wherever the stop is correct and generalise downward in length. This is a trade-off failure rather than a bug. Not re-tried: the rule says STOP, and spend is $11.43 of $50.
Spend: dev60 $2.427270 (cap $3.24); cumulative $11.425580.

# ROUND 3 (16:09 UK): A = on-policy GRPO round 2 from ckpt-50 (main), B = answer-conditioned stop arm (side bet)
Budget: <= $10 per run, stop if cumulative would pass $45; cumulative at start $11.425580.

## 9. Pick rules for grpo_r2 (A) and ansstop50 (B), committed BEFORE any A/B sample, training or dev result
Dev: L3-full 20000-20059, ONE load with arms ckpt50 + grpo_r2 + ansstop50 (any arm not trained is left out), E0 harness (2,048 tokens, effort 0.1, T=1.0), scored by dev_pick-style code with the frozen scorer via screen_gate.
An arm PASSES iff all of:
1. success(arm) > success(ckpt-50 in the same load), strictly;
2. CWF(arm) >= CWF(ckpt-50 in the same load) (ckpt-50's dev60 CWF in round 2 was 0.6765 as a reference; the same-load value is binding);
3. empty or no-answer outputs <= 10% (<= 6 of 60), same definition as dev_pick_fix.no_answer;
4. median finished length >= 300 tokens.
Screen: if exactly one passes, screen it vs ckpt-50; if both pass, screen both with m = 2 (Bonferroni alpha 0.05/2). Use the preregistered 400120-400319 as 2 x 100 launches, each capped <= $10, analysed ONCE after both launches with screen_gate.py (one-sided exact McNemar + CWF >= 0.76). If neither passes: STOP, no screen. 400120-400319 is untouched until then.
Stop rule: before every launch, cumulative + that launch's worst case must be <= $45.

## 10. Prep (CPU, $0)
- A seeds: grpo_r2/fresh_seeds_r2.py -> out/r2_seed_pool.json, 1,800 FRESH train seeds 330000-331802 (skipped 3 for an eval struct-hash), schedule L3-full 13 : L3-mid 7 : L3-mini 7 : L1-full 9 (the strata round-1 GRPO kept; FULL was never in round-1 GRPO, so "nearest equivalent" = no FULL). Disjoint from every project seed set, the whole S1 pivot pool (probe/main/probe_full/main_full), round-1 GRPO + SFT seeds, dev 20000-20059, HELDOUT, FROZEN, and every seed >= 400000; leak_check vs the eval prompt corpus passes (0 prompt / exact / struct collisions). pool sha 514e3c57... A launch takes a prefix of this pool sized to the sampling cap.
- A sampler: Claude Code cloud session session_013XaANea6qM5XXg6zcUTe3L implementing grpo_r2/CLOUD_SPEC_SAMPLER.md (branch base tobi/r2-sampler e90c5081 on halo-private). Smoke reference: out/hf_ref.json = ckpt-50 HF-generate dev60 records for L3-full 20000-20002 (finished 1201 tok / finished 2033 / truncated 2048).
- B data: forced_stop_train/build_fix_b.py -> data/fix_b.jsonl (sha 609199d3..., 777 rows: grpo 311, forced_stop 272, anchors 194 at k 0/200/400/600). Filter (Andrej): keep a long-cut group iff both gold components are named in the prefix (P1); then positive stop rows = P1 AND forced correct. Counts: P1 keeps 350/357 groups (1,151 of 1,173 forced-correct rows); the strict P2-true check would keep 222 groups (843 forced-correct rows). FLAG: P1 removes only 7 groups, so B's data is nearly identical to fix50's (which failed dev60 with CWF 0.155). I expect B to behave like fix50; it is cheap (~$0.85 train + one dev arm), so it runs as instructed.
- RESUME NOTE: next steps = review cloud sampler branch -> CPU preflight smoke -> GPU smoke (H100, 170 s, cap $0.30) -> size sample run -> sample -> group mix report (k=8 resample if mixed < 30%) -> build groups -> train grpo_r2; in parallel train ansstop50 (run_fs.sh stage to add) -> dev60 3-arm.

## 11. HOLD (16:24 UK, from the parent): no new Modal GPU spend for round 2 (no sampling, no training) until released
Reason given: open question whether the judged condition is 512 tokens per turn rather than 2,048.
- In flight at the hold: ansstop50 training ap-OwoYfFIVysWp5ejbEV676M (launched 16:20, before the hold; preflight ap-515zP9MyK9uvxtRdBFzO3b PASS). Left to finish as instructed (sunk spend, cap $1.53).
- Not launched: the A sampler CPU preflight, the GPU smoke, sampling, grpo_r2 training, dev3. CPU-only Modal preflights are also paused (they are not $0).
- $0 facts for the 512 question (from the repo, no new runs):
  - The round-1 LOCKED eval_command is competition/interp_env/eval_interp.py: multi-turn tool use, 4 tool rounds, 24 calls, **512 new tokens per turn** (`--cap` default 512), T=1.0, effort 0.1, held-out seeds 20000-20029. See competition/submission.r1.lock.yaml `conditions`, competition/interp_env/README.md:31, SUBMISSION.r1.lock.md:24-26.
  - Everything in the pivot/forced-stop line (E0, screen100, PREREG_FORCED_STOP_ROUND, dev/dev60, ckpt-50's "confirmed gain") is the SINGLE-TURN L3 ladder item at a **2,048-token** cap.
  - At 512 tokens ckpt-50 finishes 0/60 dev60 L3-full items (its shortest finished output is 660 tokens; 9/60 finish within 1,024). fix50 finishes 16/60 within 512, but its CWF is 0.155. So a 512 cap would make the current single-turn L3 metric near-zero for ckpt-50, and the round-2 reward (finished-correct within 2,048) would need re-specifying (cap 512, or per-turn multi-turn rows) before sampling.
- Ready on CPU (no spend): fresh seed pool (section 10), build_r2_groups.py (regression: on the round-1 S1 samples it reproduces the round-1 GRPO dataset byte-identically: 311 groups; round-1 mix 45.6% all-wrong / 44.4% mixed / 10.0% all-right), grpo_r2 config with round-1 loss settings (configs/fs-grpo-r2-from-ckpt50.yaml), dev3 eval kind + dev_pick_r3.py (regression on the dev60 records reproduces the dev60 table). The cap is a single constant in each (sampler max_tokens, reward CAP, eval E.CAP), so a 512 variant is a small change.


## 12. STOPPED (16:29 UK, from the parent: weekly usage nearly exhausted; design to be redone once the judged-condition constraints file lands)
State for resume:
- Cumulative: $11.425580 settled-ish + ansstop50 preflight (~$0.004) + ansstop50 training (in flight at stop, cap $1.53, expected ~$0.85) -> <= $12.96. Re-run billing for ap-515zP9MyK9uvxtRdBFzO3b and ap-OwoYfFIVysWp5ejbEV676M and settle the two TBD ledger rows.
- ansstop50 adapter (when its app finishes): /mnt/halo/checkpoints/interp-pivot-fs-ansstop50-lora/checkpoint-50; result /pivot/fs_ansstop50/result.json on halo-runs. NOT dev-evaluated.
- A (on-policy GRPO r2): nothing launched. The cloud sampler session session_013XaANea6qM5XXg6zcUTe3L (spec grpo_r2/CLOUD_SPEC_SAMPLER.md, base branch tobi/r2-sampler e90c5081) had not pushed a claude/* branch at 16:29; it is unreviewed and untested. Next: fetch its branch, review, run its CPU tests, then (once released) CPU preflight -> H100 smoke (170 s, cap $0.30).
- Uncommitted-before-now prep committed with this entry (all CPU-tested): grpo_r2/build_r2_groups.py (reproduces round-1 GRPO byte-identically), configs/fs-grpo-r2-from-ckpt50.yaml (round-1 loss settings), modal_fs_eval.py dev3 kind + run_fs.sh dev3/ansstop50 stages, dev_pick_r3.py, modal_preflight_train.py ansstop50 arm, fs-ansstop config. data/fix_b.jsonl is regenerated by build_fix_b.py (sha 609199d3...).
- Pick rules (49cc6354) stay valid only for the 2,048 single-turn condition; if the judged condition is 512 tokens per turn, rewrite them before any result.

# ROUND 2 RESUMED (2026-12-08 11:24 UK): arm A only (on-policy GRPO from ckpt-50), L3 single-turn @ 2,048
## 13. State rebuilt + pick rule
- Local HEAD fast-forwarded to halo-private tip 6c6bf114 (other workers: COMPETITION_CONSTRAINTS.md, FULL cap run, ansstop50 billing). Cumulative per the parent/ledger: $13.75 of $50.
- ansstop50 finished (billed $0.857763 provisional per the ledger); report-only, not evaluated.
- Sampler: cloud branch claude/cloud-spec-sampler-impl-5iov61 (3af82e31) exists; under review.
- Pick rule committed BEFORE any result: grpo_r2/PICK_RULE_GRPO_R2.md (cites round2/COMPETITION_CONSTRAINTS.md; gates at L3@2048).

### 13.x r2smoke CPU preflight (Dec 8, ~11:45 UK) — FAIL (gate), and the serving-risk check
- CPU preflight of `grpo_r2/modal_r2_sample.py` (vLLM image, vllm 0.35.0rc1.dev290): imports, paths, volume, adapter files, hf_ref and the stage twin all OK; gate failed on `lora_supported = None` (Inkling2LoopForConditionalGeneration is registered, but the class can't be resolved on CPU). CPU-only cost (~$0.005).
- Steer (Andrej, 11:40 UK): vLLM 0.35 nightly may load Inkling-2-Mini attention LoRAs and silently ignore them. Before any vLLM sampling is trusted, per-token log-probs on a fixed sequence must differ with adapter on vs off AND match the HF/peft path.
- Also found: `pivot_sample.Client` defaults to T=0.7; the round-2 sampler must force T=1.0/top_p 1.0/2048.
- Cloud session `session_013XaANdSc6ndw8Y5hdcSBYT` (branch tobi/r2-sampler-fix, spec grpo_r2/CLOUD_SPEC_SAMPLER_FIX.md): T fix; LoRA support gate report-only; smoke adds prompt_logprobs scoring of a fixed 1784+128-token sequence (base vs LoRA); new HF/peft scorer app `pivot-r2-hfscore` (H100, ≤$0.30) and `compare_lp.py` (verdict LORA_APPLIED / LORA_IGNORED / INCONCLUSIVE).
- Plan: smoke (≤$0.30). If vLLM base==LoRA → LORA_IGNORED → vLLM-LoRA is out. HF generate sampling does not fit the round budget (≈115 tok/s measured on dev60 vs ~4,450 tok/s vLLM base → ≤~160 groups for $10, and the round cap is $12 total), and merging into release-format weights is substantial unreviewed work → stop A and report. If they differ → HF scorer (≤$0.30) → compare → sample only on LORA_APPLIED.

### 13.y Round-2 arm A — vLLM+LoRA sampler serving-risk check: STOP (Dec 8, 12:16 UK)
LoRA check on one fixed sequence (rendered L3-full-20000 eval prompt, 1,784 tokens + the first 128 tokens of a ckpt-50 HF dev60 output), `grpo_r2/out/hf_ref.json` "score":
- **HF/peft (halo image, H100, `pivot-r2-hfscore`, $0.066838):** live lora_B fingerprint = file (120 tensors, |B| sum 1267.0766 vs 1267.0766). Per-token log-prob |ckpt50 − base|: mean 0.1381, max 1.935, 74/128 positions > 1e-3; summed log-prob base −80.30 vs ckpt50 −73.26 (the adapter prefers its own text, as it should). Output `grpo_r2/out/hfscore/hf_score.json`.
- **vLLM 0.35.0rc1.dev290 + ckpt50 LoRA:** never got to scoring.
  - Smoke #1 (H100, timeout 170, $0.137724): STOP_server_not_ready at 106.7 s; the server was still in LoRA engine init (the ready wait ends at deadline − 40 s). 0 requests. Infra failure before sampling → used the one infra retry.
  - Retry (A100-80GB, timeout 330, same $0.30 cap, $0.153498): server exited rc 1. `add_lora` raised `ValueError: While loading LoRA, expected target modules in {'wo_ud','wk_dv','wv_dv','wr_du','wq_du','attn_sink_proj','gate_attn'} but received ['model.language_model.layers.0.self_attn.k_proj.linear', ...]`. vLLM's Inkling2Loop module uses the release names (packed `attn.qkvr` + `wo_ud`). The ckpt-50 adapter is keyed in Halo's live-tree names (q/k/v/o_proj.linear, relative_position_bias), so vLLM **rejects** it. It does not load it silently either. Excerpt: `grpo_r2/out/smoke/vllm_attempt2_excerpt.txt` (full log on volume halo-runs:/pivot/r2_smoke/vllm.log).
- compare_lp verdict: INCONCLUSIVE (there are no vLLM log-probs). vLLM-LoRA can't be trusted or used as-is.
- **Stop (rules):** the second failure after the one infra retry → stop A and report. No sampling, training, dev60 or screen. Round-2 spend $0.372214 (≤ $12). Cumulative $14.123143 of $50 (provisional; the 12:00 billing hour is open).
- Options for Jerry (none taken):
  (1) ONE fix: remap the adapter keys to the release names (`model.language_model.layers.N.self_attn.{q,k,v}_proj.linear` → `model.layers.N.attn.{wq_du,wk_dv,wv_dv}`, `relative_position_bias` → `wr_du`, `o_proj.linear` → `wo_ud`; check that the shapes match the packed qkvr slices). Then re-smoke at ≤ $0.30 (A100, 330 s) and require compare_lp LORA_APPLIED before any sampling. Andrej's intel (loads but silently ignores) applies to exactly this remapped path.
  (2) Merge ckpt-50 into base and serve the merged weights in vLLM. This needs a release-format export (the Halo save is keyed in the live tree, so the same naming problem applies). It's substantial and needs another GPU/CPU run.
  (3) HF-generate sampler. Measured dev60 throughput: 120 × 2,048-cap generations in 1,719 s on H200 ($2.46), so about $0.02 per generation. Round-1-sized data (311 groups × k=4 = 1,244 generations) would cost about $25. $10 buys about 490 generations (about 120 groups). That breaks the ≤ $12 round budget once training ($0.85), dev60 (about $2.5) and a screen are added, so it doesn't fit.

### 13.z Premise check (Dec 8, ~12:35 UK): how did SCREEN100 / fullcap serve ckpt-50? (steer 12:24)
- Both used **Transformers + PEFT, not vLLM**, with no key-renaming or merge step. SCREEN100 (6238e931): `round2/pivot/modal/pivot_stage_screen.py:37-38` calls `run_eval.load_generate("thinkingmachines/Inkling-2-Mini", ad, {... "max_new_tokens": E.CAP ...}, "eager")` (adapter loaded by PEFT as-is; base arm = `disable_adapter()`). Fullcap 2048 (e6371479): the official `competition/interp_env/eval_interp.py`, header line 10 "Transformers generate + PEFT ... No vLLM (issue #332)", lines 99-100 `PeftModel.from_pretrained(self.model, a.adapter)`, line 252 `"serving": "transformers.generate + peft (no vLLM)"`. So no vLLM+ckpt-50 path exists in the repo → steer step 3 (rename keys after a shape check, under the comparison gate).
- Evidence for the rename (CPU inspection of the vLLM image + volume, ~$0.01): vLLM `models/inkling/nvidia/model.py:373-411`: `packed_modules_mapping = {"qkvr": [wq_du, wk_dv, wv_dv, wr_du]}`, `hf_to_vllm_mapper` prefix `model.llm.layers.` -> `model.layers.`; `attention.py:109` qkvr = MergedColumnParallelLinear(output_sizes [3072, 1024, 1024, 384]), wo_ud RowParallel. transformers `conversion_mapping.py:379-398` (release <-> live): wq_du<->q_proj.linear, wk_dv<->k_proj.linear, wv_dv<->v_proj.linear, wr_du<->relative_position_bias.linear, wo_ud<->o_proj.linear. Shapes line up exactly: adapter q B[3072,16], k/v B[1024,16], relative_position_bias B[384,16], o A[16,3072] B[2304,16]; base release wq_du [3072,2304], wk_dv/wv_dv [1024,2304], wr_du [384,2304], wo_ud [2304,3072].
- Ledger: rebased onto the remote copy (FULL/l3smoke worker's rows to $17.503472); my 8 rows follow, cumulative now $17.875686 of $50. Round-2 arm-A spend so far $0.372214 + ~$0.01 inspection (not yet in ledger).

### 13.w Round-2 arm A, step 3 gate #1 (renamed LoRA in vLLM): adapter loads and acts, but does NOT match HF/peft (Dec 8, 12:50 UK)
- CPU preflight PASS (native vLLM `parse_fine_tuned_lora_name` + `_validate_lora_modules` on the renamed adapter pass; the original ckpt-50 keys reproduce the exact add_lora ValueError as negative control). Renamed adapter: 240 keys, byte-identical tensors (lora_B |sum| 1267.0765697 before = after), sha256 493f037c…b10a.
- Smoke #3 (A100-80GB, new launch not a retry, $0.227138, app ap-5ZCO7z2WrkEY9UxOteYM5x): vLLM loaded it ("Loaded new LoRA adapter ckpt50"); server ready at 181 s; the per-token scoring ran first, but the sampled request timed out and later requests were skipped by the deadline (DEADLINE_SKIPPED, 5 of 11 requests ran; greedy 48-token outputs equal base vs LoRA, which is expected over 48 tokens).
- compare_lp verdict **INCONCLUSIVE**: mean |dlp| vllm_lora−vllm_base 0.1486 (HF lora−base 0.1381, so the adapter IS acting in vLLM; 78/128 tokens move > 1e-3), but engine noise is large (vllm_base vs hf_base 0.0875, vllm_lora vs hf_lora 0.0897). A sharper test: regress the per-token effect (lora − base) in vLLM on the one in HF: **slope 0.47, bootstrap 95% CI [0.18, 0.75]**, excludes 1; sign agrees on 28/37 tokens with |HF effect| > 0.1; total Δlogp +4.1 (vLLM) vs +7.0 (HF). So vLLM applies the renamed adapter only partially (consistent with Andrej's "loads but silently under-applies"); not usable for on-policy sampling. Files: out/smoke/{smoke_result.json,compare_lp_renamed_lora.json,vllm_attempt3.log}.
- Next (per the 11:40 steer: "merge the weights"): merge ckpt-50 into the base release weights in place (bf16 W + 2·B·A computed in fp32; only the 120 attention tensors of the one 18 GB shard change), serve the merged model in vLLM without LoRA, and gate it with the effect-slope test. Pre-registered gate (committed before any merged-model data): MERGED_MATCH iff slope of (merged − stored vLLM base) on (HF lora − HF base) lies in [0.75, 1.25] with the 4000-resample bootstrap 95% CI containing 1.0, correlation ≥ 0.5, and mean|merged − hf_lora| ≤ mean|merged − hf_base|. Otherwise stop A.

### 13.v Gate #2 (merged weights in vLLM): MERGED_PARTIAL by the pre-registered rule, but the test is underpowered (Dec 8, 13:35 UK)
- Merge (CPU, `pivot-r2-merge`, 43 s, ~$0.01): 120 attention tensors patched in place (W + 2·B·A in fp32, rounded to bf16), everything else bit-identical (header, 5 windows, 14 other files); adapter sha256 493f037c…b10a; merged dir /mnt/halo/pivot/r2_merged/ckpt50. Note 45% of elements change under bf16 rounding (|delta| ≈ half a bf16 ulp), so the merge is lossy by construction.
- Merged smoke #4 (A100, $≈0.2): server ready 197 s (eager); first tokens sane; no sample finished in time (eager gives ~10 tok/s/stream).
- Pre-registered gate verdict **MERGED_PARTIAL**: slope 0.55, 95% CI [0.19, 0.83], corr 0.58, mean|merged − hf_lora| 0.094 vs |merged − hf_base| 0.132 (out/smoke/compare_lp_merged.json). Same as the renamed LoRA (slope 0.47 [0.18, 0.75]).
- Diagnosis of the test, not the model: it regresses a noisy per-token effect on a noisy per-token effect on 128 tokens. vLLM vs HF disagree by 0.0875 nat/token on the BASE alone, so noise in the HF effect (errors-in-variables) attenuates the slope, and the total Δlogp (sum over 128 tokens) differs by 4.1 vs 7.0 with a noise sd ≈ 1.8: ~1.2σ, i.e. neither "match" nor "half" is resolved. The test cannot decide.
- Decision (committed BEFORE the new data): do NOT sample yet. Power test with 8x the tokens: strength ratio r = Σ(lp_vLLM_merged − lp_HF_base) / Σ(lp_HF_lora − lp_HF_base) on the same fixed prompt with the first 1,024 tokens of the ckpt-50 output (HF scorer rerun ~$0.07 + merged smoke ≤ $0.30). Per-token noise 0.12/√1024 = 0.004 vs effect ≈ 0.055/token → ±7%. Block bootstrap (64-token blocks, 4000 resamples, seed 0) 95% CI. STRENGTH_MATCH iff r in [0.8, 1.2] and the CI contains 1.0; STRENGTH_PARTIAL iff r < 0.8 and CI_high < 1.0; otherwise INCONCLUSIVE. Only STRENGTH_MATCH allows sampling; PARTIAL/INCONCLUSIVE → stop arm A and report.

### 13.u Gate #3 PASSED: merged ckpt-50 in vLLM, strength ratio r = 1.038, CI [0.805, 1.360] → STRENGTH_MATCH (Dec 8, 14:10 UK)
- Details, artifacts and sha256s: round2/pivot/grpo_r2/VLLM_EXPORT_GATE.md (release-named LoRA export `export/ckpt50_release_names/adapter_model.safetensors` sha256 493f037c…b10a; merged weights on the volume at /pivot/r2_merged/ckpt50). The pre-registered rule of 13.v was applied unchanged; the first attempt (#5) was a 161 s container cold start (STOP_server_not_ready, infra) and the one retry (#6) ran.
- Round-2 arm A spend so far: $0.372214 (to the HF/LoRA findings) + $0.481455 (inspection, renamed-LoRA smoke #3, preflights) + $0.418096 + merge/smokes #4 = see ledger; running total of this round ≈ $1.27 (≤ $12). Cumulative incl. other workers: $25.414083 (remote) + my rows after it.
- Next: sample on-policy from merged ckpt-50 (vLLM, graphs, T 1.0, effort 0.1, 2048), k=4, N=1000 fresh seeds (330000+ pool prefix), H200, cap $3.96; report group mix before training.

### 13.t Sampling-size tradeoff recorded BEFORE the sample run (Dec 8)
- Sampler: vLLM on merged ckpt-50 (gate #3 STRENGTH_MATCH), not HF/PEFT, because HF generate is ~115 tok/s (~$0.02/generation) and would allow only ~100 groups at k=4 within budget; vLLM ~4,450 tok/s allows N=1000 seeds x k=4.
- Size: N=1000 fresh seeds (first 1000 of the leak-checked 330000+ pool, `grpo_r2/out/r2_seeds.json`), k=4, T=1.0, 2048 cap, H200, timeout 2700 s, stage cap $3.96. Worst case ~8.2M tokens.
- Round-2 arm-A budget plan (<= $12): sample <= $3.96, train <= $1.6, dev60 <= $3.24, preceding spend ~$1.3; a screen is run only if there is a winner and the remaining budget fits (checked against the remote ledger first).
- Mixed-group fraction is reported before training; < 30% triggers resample at k=8 (budget permitting).

### 13.s ON-POLICY SAMPLING DONE, group mix reported BEFORE training (Dec 8, ~14:35 UK)
- App ap-OHQUlSwz5qzRl54dksQTwq (pivot-r2-sample), merged ckpt-50 in vLLM (gate #3 STRENGTH_MATCH), H200, 1000 fresh seeds (330002..330998 kept) x k=4, T 1.0, top_p 1.0, effort 0.1, cap 2048. 4000 requests, 0 errors, 6,747,237 completion tokens, 1,326 s wall, steady 5,146 tok/s, boot 143 s. Cost $2.077699 (+ preflight $0.002789). Samples on the volume `pivot/r2_sample/` (samples.jsonl, result.json, vllm.log); local copy `grpo_r2/out/sample/`.
- Finish: 2065 stop / 1935 length (48% hit the 2048 cap -> the L3 failure mode is truncation).
- Round-1 reward groups (`build_r2_groups.py`): all-wrong 295 (29.5%) / MIXED 471 (47.1%) / all-right 234 (23.4%). Per stratum mixed: L3-full 42.4%, L3-mid 44.9%, L3-mini 46.9%, L1-full 55.6%. Mixed fraction 47.1% >= 30% -> NO k=8 resample. 471 pre-rendered groups, sha256 be39c6c9...15e1, equivalence_check_ok, `forced_stop_train/data/r2_groups.jsonl`.
- Wiring for the train arm `grpo_r2` and eval kind `dev60r2` done via Claude Code cloud (branch claude/cloud-spec-train-wiring-rw5qly, ab13059a; reviewed, 61 tests pass). Next: CPU preflight, train 50 steps (cap $1.53), dev60r2, apply PICK_RULE_GRPO_R2.md.

### 13.r grpo_r2 TRAINED, health gate PASS (Dec 8, ~15:30 UK)
- App ap-bogEDRz8vQLVtFjblph8Xv: 50 steps x 8 rows from ckpt-50 on the 471 on-policy groups (config fs-grpo-r2-from-ckpt50.yaml = round-1 loss settings). Verdict TRAINED_HEALTHY: loss finite, loss first/last third 0.0793 -> 0.0483, logp gap up, peak 60.1 GiB, 9.8 s/step, wall 594.6 s. Cost $0.862134 (+ preflight $0.008199). Adapter on volume `checkpoints/interp-pivot-fs-grpo_r2-lora/checkpoint-50`; result copies `forced_stop_train/out/grpo_r2/`.
- Cumulative (ledger) $28.783000. Next: dev60r2 (ckpt-50 vs grpo_r2, one load, cap $3.24) then the committed pick rule.

### 13.q dev60 RESULT and pick rule applied ONCE: grpo_r2 is NOT a winner (Dec 8, ~16:30 UK)
- App ap-768bpM1kTZYAWikLRBnbxZ, one load, L3-full seeds 20000-20059, 2048 cap, effort 0.1, T 1.0, same sampling seed. Scored by `dev_pick_r3.py` (rule PICK_RULE_GRPO_R2.md, committed before any result). Cost $2.422352 (+ preflight $0.002089); cumulative $31.207441.
- ckpt-50: success 23/60, finished 34/60, CWF 0.677, median finished length 1,197, mean tokens 1,611, no-answer 0.
- grpo_r2: success **2/60**, finished 60/60, CWF 0.033, median finished length 917, mean tokens 964, no-answer 0 (the collapse guard did not trip; the model now always stops, but with wrong answers).
- Rule: strict beat FALSE, CWF >= FALSE, guard OK -> verdict STOP. **No screen run; no spend on 400120-400319.** Champion stays ckpt-50. Files: `forced_stop_train/out/dev60r2/{records,result,DEV_PICK_r3}.json`.
- Reading (not a rule input): the on-policy reward (finished-correct + shorter bonus) over groups where 48% of samples are truncated taught early stopping faster than it taught correctness; success collapsed. Not tuned after seeing it; arm A round 2 ends here per the brief (one train, one dev60).

### 13.p HYPOTHESIS, not a finding: truncation taught early stopping in grpo_r2 (Dec 8, ~16:35 UK)
- HYPOTHESIS: in L3 round 2 (grpo_r2), 48% of on-policy samples were truncated at 2,048 tokens and got zero reward (13.s), which likely
  taught the model to stop early rather than to be correct: dev60 finished 60/60 but success 2/60 (CWF 0.033 vs ckpt-50 0.677, 13.q).
  Untested: no ablation separates the truncation-zero reward from the shorter bonus or the group mix. Recorded so that FULL arm (b)'s
  collapse guard now includes a CWF floor (round2/fullswing PREREG_FULLSWING_DAGGER amendment 2).

### 13.o Arm A2 samples done; masked and usable fractions reported BEFORE training (Dec 8, 18:20 UK)
- Prereg grpo_a2/PREREG_GRPO_A2.md (182f898c) + amendments 1 (budget) and 2 (second prefix). Sample 1 ap-sMYH32IExqU97QqAKpDjx4 ($1.727611), sample 2 ap-XldNS5GI3rNQiDtcsPrIBK ($1.760928): 1,200 fresh seeds 340000-341200 x k=4 @4,096, merged ckpt-50 in vLLM, 0 errors.
- Masked (truncated @4,096): 520/4,800 = **10.8%**. Groups: skipped <2 non-truncated 32 (2.7%), all-wrong 34 (2.8%), all-right 885 (73.8%), **usable 249 (20.8%)** >= 160 floor. Rows sha256 a5a9e447...ef6f, equivalence check ok, `forced_stop_train/data/a2_groups.jsonl`.
- Next: train grpo_a2 (lr 5e-5, 40 steps, ckpts 20/40), then dev60a2.

### 13.n Arm A2 dev60a2 result, pick rule applied ONCE (Dec 8, 19:55 UK)
- App ap-JBK6BfTryeG5u2jXPknZzc, one load, L3-full 20000-20059, 2048, effort 0.1, T 1.0. `dev_pick_a2.py` (PREREG_GRPO_A2.md section 5, rule commit 182f898c). ckpt-50: success 23/60, finished 34, CWF 0.677. a2_s20: 22/60, finished 32, CWF 0.688 -> FAILS strict beat. **a2_s40: 25/60, finished 32, CWF 0.781**, no-answer 0, median finished 1,222 -> passes strict beat (+2), CWF >= ckpt-50, amended guard (CWF >= 0.339, success >= 12/60). **PICK = a2_s40.** A +2/60 dev difference is within noise; per the prereg this is a DEV RESULT ONLY until the fresh-seed screen. Screen (base vs ckpt-50 vs a2_s40, 400120-400219, cap $7.79) is due and launches next. Files `forced_stop_train/out/dev60a2/`, `out/DEV_PICK_a2.json`.

### 13.m Arm A2 fresh-seed screen: pick a2_s40 NOT confirmed (Dec 8, 21:25 UK)
- App ap-TVlRzBaJChXMpwgSHuYjCR, one load, 100 fresh L3 seeds 400120-400219 (launch_1, sha-checked), arms base / ckpt-50 / a2_s40, 2048, effort 0.1, T 1.0; `screen_gate.py` as SCREEN100, judged once. Files `forced_stop_train/out/screen_a2/{records,result,SCREEN_A2_GATE}.json`.
- success: **a2_s40 46/100** (Wilson 95% [36.6, 55.7]), **ckpt-50 41/100** [31.9, 50.8], base 23/100 [15.8, 32.2]. a2_s40 vs ckpt-50 paired: discordant: a2_s40-only 18, ckpt-50-only 13 (both 28), McNemar exact two-sided p = 0.473 (one-sided 0.237); difference +5.0 pp, paired Newcombe 95% CI [-5.8, +15.6] pp. finished 53 vs 50 (+3 pp, p 0.70); CWF a2_s40 46/53 = 0.868 [0.752, 0.935] vs ckpt-50 0.820.
- Verdict per the prereg: the PRIMARY test (strict beat, one-sided alpha 0.05) FAILS -> the pick is NOT CONFIRMED; it remains a dev-only result (dev60 25/60 vs 23/60). Champion stays ckpt-50. A2 effect is positive in sign (+5 pp success, truncation 47 vs 50) but not distinguishable from zero at n=100.
