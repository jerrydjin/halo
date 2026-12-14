# E1 / E2 readiness — PENDING APPROVAL (prepared 5 Dec 2026 ~22:30–22:40 GMT; zero Modal spend)

Nothing here has been launched, preflighted on Modal, or approved. E1, E2 (and E3) `--launch` **and** `--preflight-only` are refused by `run_pivot.sh` unless `E12_LAUNCH_APPROVED=1` (tested in `test_launcher.sh`). No push.

## Exact literals (frozen in `modal_pivot_eval.py` / `run_pivot.sh`; unchanged by this prep)
| stage | what | function timeout | deadline | watchdog | worst-case billed `(min(T, DL+12)+100)×$0.001414` | expected (PIVOT_COST) |
|---|---|---|---|---|---|---|
| E1 | L3-full, 3 sampling seeds × {base, adapter}, T=1.0, 30 items, 2048 cap, stop_frac OFF, one load, one launch | **3,000 s** | **2,980 s** | 2,992 s | **$4.3721** (launch with cap ≥ $4.40) | 6 chunks × 419.9 s + load + overhead ≈ 2,596 s ≈ **$3.67** |
| E2 (per pass) | FULL task, 30 targets (20000–20029), 4 tool rounds + claim, 2048/turn, T=1.0, stop_frac 0.9 in rounds 0–3, one (arm, seed) per launch | **3,300 s** | **3,280 s** | 3,292 s | **$4.7963** per pass (launch with cap ≥ $4.80) | base ≈ 1,182 s ≈ $1.68–1.81; adapter ≈ 1,527 s ≈ $2.16–2.30 |
| E2 full seed set | 3 seeds × 2 arms = 6 passes | | | | 6 × $4.7963 = **$28.78** at the cap | ≈ **$11.8–12.3** |
(PIVOT_COST.txt quotes $4.28 / $4.70 for the same timeouts; those omit the +12 s watchdog gap in the launcher formula. The launcher numbers above are the binding ones.)

### E2 caps "revisited given observed step times"
The S2 step time (24.0 s/step, vs R1's 47.6 s/step) prices **SFT only**; it does not enter eval pricing. The eval-relevant observation is E0's adapter chunk time (greedy, 30 items, 2048 cap) vs the measured base chunk (419.9 s). `e12_prep/e_caps.py <E0 result.json>` converts it into advisory proposals (1.25× expected, never above the frozen literal). **I did not lower any literal**: the frozen 3,300 / 3,280 s ceiling covers the absolute-worst pass (every round at 2,048 tokens ≈ 3,133 s) so an honest pass is never truncated; a tighter cap would save money only if E0 shows the adapter is much faster, and that needs its own approved amendment. E1 and E2 are also **not affordable inside the S2/E0 envelope** (remaining after S2+E0 is well under $1); both need a new envelope.

## What was validated, LOCALLY on the box (CPU, no Modal, no network)
`e12_prep/real_preflight_e12.py` runs the **real** stage bodies `run_l3("e1", ["base","adapter"], [0,1,2], T=1.0)` and `run_full(arm, seed)` from `modal/pivot_stage_eval.py` end to end. Injected seams only: `run_eval.load_generate` (the model), the Volume (commit counter), `torch.cuda.max_memory_allocated`. Real: chunking, deadline skipping, interp loop with real `InterpEnv` + parsers, real scorer, `r2_second_pass`, `pair_summary` with Wilson/Newcombe, record/result writers.
* E1: 6 passes written, n=90 per arm, Wilson + Newcombe present, paired sums 90, T=1.0, cap 2048, no stop_frac, base arm via `disable_adapter`, volume committed per pass, deadline path logs skipped chunks.
* E2: scripted `Mock` oracle → 30/30 success; `truncated` mock → 30 truncated, 0 success; stop_frac 0.9 in rounds 0–3 and none in the final round; base arm never calls `disable_adapter`; OOM path finishes and records `oom`.
* Same two preflights re-run against a tree built with the eval image's exact `ignore` lists (`e12_prep/image_tree.py`): pass (no runtime file is dropped by the image).
* `import_closure` audit of `pivot_stage_eval` (includes function-local imports `loop`, `scorer`, `toy`, `iprotocol`, `tools`, `r2_second_pass`) vs the eval image: pass (existing `test_import_closure`).
* Tests: `python -m unittest discover -s round2/pivot/e12_prep` (5), `modal/test_launcher.sh` (all ok, TABLE_MATCH True).

**Not validated until launch day:** the Modal CPU preflight of the eval image for the e1/e2 tags (≈ $0.001, required by the standing rule; `run_pivot.sh` runs it automatically before the GPU spawn), real model load + vLLM-free HF generation on H200, real memory at 30-item chunks for the FULL task (E2 logs `max_mem_alloc_gib`; R1 eval used the same chunker).

## Launch recipe (each takes ~1–2 min of client time; run only after approval)
```
export E12_LAUNCH_APPROVED=1
# E1 (one launch, both arms, 3 seeds):
PIVOT_SPENT_USD=<spent so far> bash round2/pivot/modal/run_pivot.sh e1 <approved cap, >= 4.40 incl. spent> --launch
# E2 (one launch per pass; seed 0 first):
PIVOT_SPENT_USD=<spent so far> bash round2/pivot/modal/run_pivot.sh e2 <cap >= 4.80 + spent> adapter 0 --launch
PIVOT_SPENT_USD=<spent so far> bash round2/pivot/modal/run_pivot.sh e2 <cap> base 0 --launch      # then seeds 1, 2 only if E1/E2a pass their rules
```
Dry output for exactly these stages: `proof/real/pivot/e12_dryrun.txt`. Pre-launch the amendment (amendment 6, caps/rules, marked approved) must be committed first, as for S2/E0.

## Update after E0 (2026-12-05 23:0x UTC)
E0 adapter finished 10/30 (screen >=16/30 FAILED); see S2_RERUN_E0_REPORT.md. Measured E0 adapter chunk 497.7 s (scale 1.185 vs plan) so e_caps advises E1 expected ~2,804 s (~$4.11 at the 3000/2980 literals, worst $4.3721) and E2 adapter pass expected ~1,774 s (~$2.65). Literals are unchanged; nothing launched. ~$0.89 remains of the old envelope, so E1/E2 need a new envelope and approval.
