# Prereg: FULL swing, arm (a) = scripted-expert SFT from ckpt-50 (written 2026-12-08 11:55 UK, before any data, training or eval result of this arm)

The commit that first adds this file is the record. Nothing of this arm has been generated, trained or evaluated before it.
Authority: Jerry, "go big or go home" (2026-12-08 11:30 UK, verified by the parent agent); spend under his 6 Dec "go B" Modal autonomy
(<= $10 per run, < $50 cumulative since 2026-12-06 13:23 UK; this swing ~ $15-20). Cumulative at writing: **$13.750929** (remote
`round2/pivot/SPEND_LEDGER.md`, last row ap-cNi9UgDIlQ5mjZhfja3cMk); re-read from the remote before every launch.

## 0. Constraints (round2/COMPETITION_CONSTRAINTS.md and round2/official_sources/)

- **How training must be done.** Deciding lines: `upstream_competition_AGENTS.md:204` "Work that does not run on Halo. A submission that
  does not use Halo cannot win." and `upstream_competition_submission.yaml:24` "post-training   ft-<model>    post-train that model with
  Halo so it gets better at something useful". No official line restricts the method (SFT, DPO, GRPO) beyond "with Halo".
  -> Training runs through **Halo's own SFT entrypoint `scripts/training/sft.py`** (the script `halo launch sft` resolves; same path as the
  round-1 adapter, `competition/repro/train_with_gate.py`), with a thin init-adapter wrapper so the LoRA continues from ckpt-50.
- **Which eval is judged.** Official texts fix only "our `eval_command` on base and our model, 3 seeds" (COMPETITION_CONSTRAINTS.md, "Key
  question"). Jerry decided 2026-12-08 11:24 UK that the submission targets **L3@2048** (COMPETITION_CONSTRAINTS.md, "Decision"). The
  manifest stays on L3@2048 unless this arm clearly beats both base and ckpt-50 on FULL dev60 (and its screen); then the choice goes back to Jerry.
- **Condition measured here**: FULL multi-turn official `competition/interp_env/eval_interp.py` at `--cap 2048`, identical argv to the e6371479 run
  (`--rounds 4 --limit 24 --cap 2048 --temperature 1.0 --top-p 1.0 --effort 0.1 --stop-frac 0.9 --attn eager --loader multimodal
  --repeats 1 --seed 0 --deadline-s 0`-equivalent, `--backend hf`), only `--adapter`, `--arms`, `--target-seed-start/--n-targets` and `--out` differ.
  Generation is Transformers + PEFT (no vLLM), so the vLLM adapter on/off check does not apply; instead an adapter on/off log-prob check
  on a fixed prompt runs in the training container (must differ) before any eval of the SFT adapter.

## 1. Seeds (all leak-checked by exact-parameter hash and structural hash, `interp_splits.exact_h/struct_h`)

| set | seeds | use |
|---|---|---|
| FULL dev, original | 20000-20029 | base and ckpt-50 already measured (e6371479 records, ap-cNi9UgDIlQ5mjZhfja3cMk). **These have now been inspected** (FAILURE_BUCKETS.md, EVIDENCE_CHECK.md), which is why a fresh screen is required for any winner. |
| FULL dev, new | **20060-20089** (amended 12:05 UK, see the amendment at the end) | base + ckpt-50 (new run, one load) and SFT. Never used by any earlier run (repo grep: only 20000-20059 were ever evaluated); 0 exact/structural collisions with 7700-7735, 20000-20059, 400000-400319. Gates 10/10/10 AND/OR/AND_NOT. |
| FULL screen pool | 510000-510099 | only for a dev winner. 0 collisions with every set above. |
| SFT train | from 600000 upward, first N accepted | a seed is skipped if its target collides (exact or structural) with 7700-7735, 20000-20099 (includes L3 dev 20000-20059), 400000-400319 (L3 screens), 500000-510099 (reserved: FULL screen and spare). Never used before: every earlier project range is < 500000 (R1 100000-100699, pilot 200000-200799, pivot 300000-311059, screens 400000-400319). |

## 2. Data (arm a)

- Expert = `competition/interp_env/solver_r1.py` (SolverR1, round-1, committed), run by `loop.run` with ROUNDS 4, LIMIT 24 (the eval budget; first
  prompt byte-identical to eval_interp's). It is given a **guarded** target (only `seed` readable; `params` or any other key raises) and a
  guarded env (only the solver's own `_r1` scratch attribute readable; `t`, `M`, `ledger` raise), so it can use only what the tool calls return.
  The tool calls themselves run on the real InterpEnv.
- Every trajectory is scored by the official `scorer.score`; **only successes are kept**. Expert success rate is reported.
- Rows = round-1 format (`build_round1.rows_from`): one row per assistant turn, history eval-identical (assistant content only), target turn =
  reasoning_content + content, rendered at reasoning effort "minimal" (= 0.1). Malformed-call turns are history only. Leak check:
  `scripts/r1_leak_check.py` grammar check, 0 violations required.
- N = 240 train seeds (-> ~1,000 rows, ~25 optimizer steps). No L3 data mixed in: the LoRA is kept short instead (one epoch, max 30 steps)
  and the L3 guard (section 4) catches a regression.

## 3. Training

Halo `scripts/training/sft.py`, config = `competition/configs/interp-round1-mini-lora.yaml` hyperparameters (LoRA r16 attention regex, packing
8,192, batch 1, accum 16, lr 1e-4 cosine, seed 0) with: init adapter = ckpt-50 (`/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50`,
sha256 11c18727...2598; continue its r16/alpha32 LoRA), `num_train_epochs: 1`, `max_steps: 30`, `warmup_steps: 2`, health gate on. Start from
ckpt-50 because it is the current best adapter on the judged L3 task (screen 35/100 vs 24/100) and the L3 guard is measured against it.

## 4. Pick rule (FULL dev60 = 20000-20029 + 20060-20089; one sample per seed; scored by `eval_metrics.score_records`)

Base and ckpt-50 on 20000-20029 = the e6371479 records; on 20060-20089 = the new run. SFT = one new run on all 60.
The SFT arm is a **dev winner** iff ALL hold:
1. **strict beat**: success(SFT) > success(base) AND success(SFT) > success(ckpt-50), each on dev60;
2. **minimum**: success(SFT) >= **8/60**. Noise: both arms scored 1/30; if the true rate were 1/30, P(X >= 8 of 60) = 0.0008; at 5%: 0.0098;
   at 6.7% (2/30): 0.045. (8/60 = the suggested 4/30, scaled.)
3. **collapse guard**: finish(SFT) >= finish(base on dev60) - 6 (10 pp), AND malformed(SFT) <= max(malformed(base), malformed(ckpt-50)) on dev60
   (`eval_metrics.bucket` "malformed").
4. **L3@2048 non-regression** (run only for an arm passing 1-3): L3-full dev60 (20000-20059), forced-stop E0 harness (`modal_fs_eval` dev60
   protocol: 2,048 tokens, effort 0.1, T=1.0, one sample), SFT and ckpt-50 in ONE load: success(SFT) >= success(ckpt-50 same load) - 5.
   Margin 5/60 = 8.3 pp ~ 1.3 SD of a binomial count at p ~ 0.38 (ckpt-50 dev60 was 23/60 on 2026-12-06, FORCED_STOP_ROUND_LOG.md section 8).
Failing any -> STOP for arm (a); no screen.

Reported, not gating: **probing rate** (mechanism metric) = episodes with >= 1 per-input `read_activations` call, and episodes with any
per-input call, per arm; fn_ok given comps_ok; the evidence-determined rate of `round2/fullswing/evidence_check.py`; buckets; tool usage.

## 5. Fresh-seed FULL screen (only for a dev winner)

Seeds 510000-510099 (n = 100), arms base + SFT in one load, same argv. Primary test: **one-sided exact McNemar**, SFT success > base success,
alpha 0.05 (discordant pairs; p = P(Binom(b+c, 0.5) >= b)). Reported: Wilson CIs, finish, probing rate. Cap <= $9.50. If the screen passes,
the manifest decision (L3 vs FULL) goes to Jerry; nothing in `competition/submission.yaml` changes in this swing.

## 6. Budget and order (caps, not expected cost, are checked against the ledger)

| step | cap |
|---|---|
| CPU preflights of every new image/entrypoint (exact Modal spec) | ~$0.01 each |
| FULL base + ckpt-50 on 20060-20089 (one load) | $3.00 |
| SFT train (H200) | $3.00 |
| FULL SFT on dev60 | $5.00 |
| L3 dev60 guard (winner only) | $3.24 |
| FULL screen (winner only) | $9.50 |
One infra retry per run, same cap, only if it crashes before any step or sampling. Arm (b), shaped GRPO from the SFT checkpoint, only if
budget remains after the dev60 verdict, under its own prereg.

## Amendment 1 (2026-12-08 12:05 UK, before any data, training or eval result of this arm)

`eval_interp.normalise` refuses target seeds outside 20000-20099 ("held-out target seeds are 20000..20099"). To keep the official harness
untouched for the dev pick, the new dev30 seeds are **20060-20089** instead of 500000-500029 (both were collision-free; 20060-20089 have
never been evaluated by any run). The FULL screen (winner only) stays on 510000-510099; it needs a thin launcher that runs the unmodified
eval_interp with only that seed-range check lifted (every protocol flag and the scorer unchanged); the launcher and its CPU preflight are
written before any screen. Train seeds still skip 20000-20099 and 500000-510099.
