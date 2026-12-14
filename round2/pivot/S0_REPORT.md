# S0 probe report (Sat 5 Dec 2026). Attempt 2 ran: **GO on P0–P4**

Scope used: S0 probe only (40 ladder items × k=4, plus 4 full-task targets × k=4 trajectories), base Inkling-2-Mini via vLLM on one H200, temperature 0.7, max_tokens 2048, seeds ≥300000 (disjoint, see SEED_DISJOINT_PROOF.txt). S1, SFT, evals: **not started**.
Attempt 1 (19:01 GMT) was an infra failure with no GPU; its report is kept in `S0_REPORT_attempt1.md`.

## Verdict
| gate | threshold | observed | result |
|---|---|---|---|
| P0 vLLM ready | ≤330 s after launch | **135.2 s** (container up at 5.3 s) | PASS |
| P1 fidelity (L2, 16 samples) | finish ≥75% and correct-when-finished ≥75%, errors ≤max(1,2%) | finish **16/16 = 100%**, correct **16/16**, 0 request errors | PASS |
| P2 throughput | ≥1,000 tok/s | **3,693 tok/s** (285,839 ladder tokens in 77.4 s; the series was bunched at the end because most requests ran to the 2,048 cap, so the gate used the `overall` basis, which includes ramp-up) | PASS |
| P3 yield→cost | ≥3 accepted informative items, projected items ≤2,400, projected cost ≤$12 | **12 accepted informative items**; informative item yield **12/36 = 33.3%** (Wilson 95% 20.2–49.7%); gate projection 800 items / $2.82 | PASS |
| P4 concision | median accepted informative length ≤1,700 | **1,560** (n=12; min 1,209, p10 1,219, p90 1,857, max 1,981) | PASS, **thin margin** (140 tokens; accepted traces sit at 76% of the 2,048 cap) |
| P6 (information) | ≥2 of 16 full-task trajectories are candidates → sample FULL | **6/16** candidates, 3/4 targets with ≥1 | include 60 FULL targets in S1 |
**GO = P0 ∧ P1 ∧ P2 ∧ P3 ∧ P4 = true** (`result.json` verdict "GO").

## Numbers
* Counted accepted so far: informative 12 + L2 4 + FULL targets 3 = **19 of the 300 target** (these count toward S1 by the prereg).
* Sampling: 160 ladder requests + 79 full-task turn requests, 0 errors, no deadline cut. Function wall 218 s since launch (ready at 135 s, sampling 77 s).
* Per rung (single-pass T=0.7; greedy ladder row in brackets):
  * **L1-full:** finished 14/36 = **38.9%** [46.7%]; correct when finished 14/14; second-pass among correct 10/14; accepted 4 samples → 3/9 items.
  * **L3 (all tiers):** finished 29/108 = **26.9%**; correct when finished 27/29 (full 13/14, mid 9/10, mini 5/5); second-pass among correct 12/27. Per tier finish: L3-full 26.9% [36.7%], L3-mid 35.7% [26.7%], L3-mini 17.9% [26.7%]. Items accepted: L3-full 3/13 (23.1%), L3-mid 4/7 (57.1%), L3-mini 2/7 (28.6%).
  * **L2 (4 items):** finished 16/16, correct 16/16, no second pass; selected lengths 315–398 (mean gain from best-of-4 about 130–200 tokens).
  * **Full task (4 targets × 4 trajectories, ~965 tokens each):** all 16 finished; success **6/16 = 37.5%**, wrong_circuit 10/16, second-pass 0; 3/4 targets have at least one success.
* Why informative yield is low: most failures are **truncation** (not_finished 101 of the 144 informative samples) and **second pass** (22 correct-and-finished samples rejected for re-reading the prompt). Wrong-circuit is rare (2).
* Candidates-per-item histogram (0/1/2/3/4 accepted samples out of 4): L3-full 10/2/1/0/0, L1-full 6/2/1/0/0, L3-mini 5/1/1/0/0, L3-mid 3/1/2/1/0. The 4 samples are **partly correlated**: item yield (33%) sits between the fully-correlated model A (12.8%) and the independent model B (41.9%), close to the midpoint C (27.3%).
* The shortest-of-4 selection buys only 48 tokens on L3-full (mean), 187 on L1-full, 386 on L3-mini: the accepted traces are the short tail of a distribution that mostly hits the cap. SFT on them should reduce truncation and second-pass, but the teachable "brevity" is modest (selected median 1,560 vs the 2,048 cap).

## Spend (Modal billing report, hour 20:00 GMT; provisional until the hour closes)
| app | what | cost |
|---|---|---|
| `ap-06wLdwUDk423OlInJJfPLs` | **S0 probe (GPU)** | **$0.4427** (H200 $0.4369 = 309 s billed, CPU $0.0040, memory $0.0018) |
| `ap-1WZnKR07XG36OD28A924Lq`, `ap-FjJmkgWG7yk6M3lGpmFPxJ`, `ap-pgNKudcwzMLh2VCL2kEfHC` | CPU preflight runs 1–3 (2 failed on a check, 3 passed) | $0.0012 + $0.0013 + $0.0009 = **$0.0035** |
| `ap-PUSWFte5MYIUQOrnsrN2df` | attempt 1 (image build only) | $0.0016 |
| five accidental apps 14:53 GMT | CPU only | $0.0003 |
| **Pivot total** | | **$0.4481** of the $1.05 cap (42.7%) |
Probe app is **stopped, 0 tasks** (checked 20:18 GMT; the local watchdog was never needed). Billed H200 time (309 s) exceeds function wall (218 s) by ~90 s, most likely Modal's default idle scale-down window after the call returns plus container teardown (inference, not measured). S1 should set a short `scaledown_window`.

## What changed since the preregistered wrapper (infra only, no scoring/sampling logic)
* Image: build layer `SYMLINK_PY` puts the interpreter that owns the `vllm` CLI on PATH (`/usr/local/bin/python{,3}`, vLLM's own Python **3.14.10**). It fails the build if that interpreter lacks vllm/transformers/numpy. PY_MODE "add_python" fallback is coded but was not needed.
* Probe timeouts tightened 720/700 → **710/690** (watchdog 702): worst case $1.0279; launcher check is worst + already-spent ($0.012 assumed) ≤ cap = $1.040 ≤ $1.05.
* **CPU preflight (standing rule)**: each Modal file has `preflight` (same image, same `volumes/retries/max_containers/startup_timeout` dict as the GPU functions, no GPU, 1 CPU, 3 GiB, ≤240 s) and `preflight_main`. It checks Python detection, imports (numpy, transformers, tokenizers, vllm, all scorer/ladder/pivot modules), volume mount and HF cache, deadline args vs the hard-coded table, vLLM flags, and runs the **real stage body** (`run_stage`, 8 items × k=4) against the local fake server. `run_pivot.sh --launch` runs it first unless a `PREFLIGHT_OK_<stage>_<code-hash>` marker for the current code exists; failure aborts (exit 4, no GPU). `--preflight-only` runs just that. Tests: `test_preflight.py` (6) and `modal/test_launcher.sh` (13 checks incl. fail-aborts, marker reuse, cap-with-spent) pass; the three older suites pass.
* Preflight finding: vLLM's CLI cannot run on a CPU container (`vllm._C` missing, libcuda only on GPU hosts), so the flag check falls back to a source grep of the installed vllm package. That is weaker than a real parse; P0 on the GPU run remains the final check (it passed).
* The train and eval Modal files now also have `preflight` functions; they have **not been run** on Modal (not approved) and must pass before any launch.

## S1 recommendation: GO on the data, S1 still needs its own approval and a cap edit
Recompute (observed R=3,693 tok/s; ready 135 s; blended 1,787 tokens/row; +100 s overhead incl. the observed idle tail; informative need = 300 − 60 L2 − FULL credit − 12 probe):
| yield / FULL credit | items | tokens | seconds | cost |
|---|---|---|---|---|
| 33.3% point, none | 760 | 5.43M | ~1,720 | **$2.43** |
| 33.3% point, 45 FULL | 610 | 4.36M | ~1,430 | $2.02 |
| 20.2% (Wilson low), none | 1,254 | 8.96M | ~2,680 | $3.79 |
| 49.7% (Wilson high), 45 FULL | 409 | 2.92M | ~1,040 | $1.47 |
* **Expected ≈ $2.4 (plausible $1.5–3.8).** The preregistered literal cap ($11.91, 8,400 s) is far looser than needed.
* **Recommended cap ≈ $4.40**: set S1 `fn_timeout` 3012 s / deadline 3000 s (worst = (3012+100)×0.001414). That covers the Wilson-low yield with no FULL credit (2,680 s) with ~12% slack. This is an edit to the frozen S1 literals (modal file, `STAGES`, `run_pivot.sh` table, test table) plus `scaledown_window`, and a re-run of the CPU preflight (~$0.001); I did **not** make it because S1 is not approved. The launcher's `OVH` should become 100.
* Risks to tell Jerry: (1) P4 passes with only 140 tokens of margin; accepted traces are 1.2–2.0k tokens, so SFT may help finish-rate more than raw length; (2) 3,693 tok/s is from a 160-request burst, steady-state R at 128 concurrency may differ; (3) the adaptive stop (300 counted) can end S1 early, so the cap is a ceiling; (4) FULL credit is based on 3/4 targets and may be zero.
* S1, SFT, evals: **NOT started and NOT approved.**

## Files
`proof/real/pivot/s0_probe/probe/` (samples.jsonl, full.jsonl, result.json, vllm.log, filtered/*) copied to `round2/pivot/s0_probe/`; `preflight_probe_report.json`, `launches.txt`, `modal_probe.log`, `preflight_probe.log` under `round2/pivot/s0_logs/`.
