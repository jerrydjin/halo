# Forced-stop PILOT report (sampling only, 6 Dec 2026, Europe/London = UTC+0)

Run per `FORCED_STOP_DESIGN.md` (commit ad64e039), approved by Jerry ("Both: 100-task screen $5.08 + pilot $0.99"). **Hard cap $0.99. Spent $0.6279 (Modal billing, provisional until the 13:00 hour closes). No training, no GRPO groups built.**

## 1. Headline

1. **Forced answers rescue a lot of truncated traces, and not only the ones whose prefix already has the answer.** At the 1,800-token cut, 46.5% of the 327 design L3-full traces are rescued by at least one of 4 forced answers (any-of-4, Wilson 41–52%); per sample 39.7% [37–42]. At 1,600: 39.8% [35–45] any-of-4, 31.7% [29–34] per sample. These raw numbers over-sample P2-true prefixes (design set); population-weighted L3-full is 39.9% / 32.7% at 1,800 (table D, approximate).
2. **When the prefix already contains the planted function (P2 true), rescue is 85% per sample at 1,800 (88.7% any-of-4).** The design's ~99% calibration was too optimistic. Roughly 11–15% of those forced answers are wrong (wrong circuit or a wrong effect value; see the scorer buckets in `out/pilot_results.json`).
3. **When the prefix does not contain the function (P2 false), rescue is 15.2% per sample at 1,800, 11.0% at 1,600** (any-of-4: 22.9% / 19.8%). The design's pilot gate ("P2-false p ≥ ~0.05") is met for plain correctness at every cut (7.9–15.2%). For the strict candidate (correct and no second pass) it is **2.7% (1,800) and 3.0% (1,600)**, i.e. under 0.05, and 4.5–4.9% at 1,200 and 1,000. I did not investigate why P2-false samples are right; it could be that the function is written in a form the P2 detector does not parse, or that the model is guessing among named components (P1 is true for 96% of prefixes). That is open.
4. **Share of truncated traces whose prefix already holds the answer (population of all 1,504 truncated S1 L3 traces):** P2 24.1% at 1,800, 17.0% at 1,600, 11.0% at 1,400, 7.2% at 1,200, 4.5% at 1,000. P1 (both components named) is 96% at 1,800, so naming is not the bottleneck; writing the function is. P3 differs from P2 by under 0.3 pp.
5. **Prefill throughput measured: about 18,000 uncached prompt tokens/s sustained** (15 s windows: median 18.3k, max 19.7k; vLLM log: max 20.9k), concurrent with ~1.1k decode tok/s, on one H200. The design assumed 15,000. The server queue was almost empty (mean waiting 0.09 requests), so this is a lower bound on capacity.
6. **Prefix cache: siblings hit, cross-cut sharing mostly did not.** 77.8% of prompt tokens hit the cache (18.67M of 24.00M), which is almost exactly the 3-of-4 siblings (18.0M). Only ~0.67M tokens were shared between the 1,800 and 1,600 (etc.) cuts of the same trace. Computed prefill was 5.29M tokens against 1.49M if every shorter cut had been a free prefix of the longest one, so the design's 1.75× recompute factor became **3.55×**. Net effect on cost is still small because prefill ran faster than assumed (below). The log shows `kv lcm block sizes 64`, which fits a hybrid KV layout whose cached blocks can't be reused for a shorter prefix; **I did not verify that cause.**

## 2. Exactly what was run

- **Sample.** Truncated S1 traces (`finish_reason=length`, 2,048 cap), train-split seeds only, regenerated from the design (`forced_stop/out/cuts_manifest.json`, asserted: 481 cuts, 181 P2-true cuts, 327 traces):
  - **Design set: 327 L3-full traces** (all 181 P2-true L3-full cuts plus the 300 random other L3-full cuts of the design, merged to traces).
  - **Extension: 60 L3-mid + 60 L3-mini truncated traces**, chosen with `Random(11)` from the same S1 pool, so the tier comparison has data. Dispatch order `Random(21)/(22)`.
  - Total **447 traces from 291 distinct seeds, all in 300000–300937**. Asserted: no seed in the reserved fresh range 400000–400119, none in 20000–20099 or the frozen eval seeds, the s1_checks leak and split checks pass. Trace ids are `<id>|<j>` in `data/pilot_manifest.json` (per-trace cuts, P flags, prefix hashes).
  - This is the design's "pilot prefix sample", not a separate dev set: S1 traces are train-split, and no eval seed is touched.
- **Cuts.** Required 1,800 and 1,600 ran for **all 447 traces (894 requests)**. Optional 1,400/1,200/1,000 ran after them for **386 of 447 traces**. A dynamic fit gate (projected remaining time ≤ 70% of the time left) switched the optional cuts off for **61 design traces**, at dispatch positions 30–161 (37–106 s into sampling), while the throughput estimate was still crude; it switched them back on afterwards, and every L3-mid and L3-mini trace has all five cuts. The 61 traces are a dispatch-order slice (the design order is shuffled), not selected by content. So the 1,400/1,200/1,000 rows cover 266 of the 327 design traces. Total **2,052 requests = 8,208 samples** (1,788 samples per required cut, 1,544 per optional cut). The cut is the nominal token count snapped back ≤ 48 tokens to a sentence end (777 of the 894 required cuts snapped; the rest use the exact token boundary).
- **Request.** `/v1/completions`, token-id prompt = render(user turn, effort "minimal"=0.1) + `[200001, 200008]` + thinking prefix ids + `[200010, 200001, 200004]`; k=4 per (trace, cut) (one warm request first, then 3 concurrent siblings); max_tokens 64; **T=1.0**; top_p 1; per-request seeds hashed from (trace, cut, k); `skip_special_tokens=False`. Base Mini revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, vLLM nightly f8d35134, one H200, max-model-len 8192.
- **Scorer.** Frozen `pivot_filter.classify`: finished ∧ non-empty answer ∧ `score_text` ok ("correct"); the strict candidate additionally requires no second pass. The second-pass detector reads the thinking prefix only (a table walked twice), so it is a property of the trace prefix, not of the forced answer.
- **Result.** 8,203 samples stopped on EOS, 5 hit the 64-token cap (not correct), 0 request errors; median forced answer 38 tokens.
- **Preflight (before any GPU).** Modal CPU twin with the same image, volume, retries and startup spec: imports, vLLM CLI flags, token-id prompts for 6 traces re-rendered with the shipped tokenizer and compared to the shipped ids (all equal; tails decode to `<|end_message|><|message_model|><|content_text|>`), and the real stage body against a fake completions server (8 traces, all samples written). Local tests also covered the dynamic gating (required cuts always complete). One launch, no retry needed.

## 3. Rescue rates

**Table A. Rescue by tier and cut** (all sampled traces for that tier/cut; design L3-full = 327 traces, mid/mini = 60 each). any-of-4 = share of traces with ≥1 of 4 forced answers scored correct (Wilson 95% over traces); per-sample = share of the 4×n samples correct (Wilson over samples, naive: siblings are correlated, so it is too narrow).

| tier | cut | traces | any-of-4 | per-sample | mean per-trace p |
|---|---|---|---|---|---|
| L3-full | 1800 | 327 | 46.5% [41–52] (152/327) | 39.7% [37–42] (519/1308) | 0.397 |
| L3-full | 1600 | 327 | 39.8% [35–45] (130/327) | 31.7% [29–34] (415/1308) | 0.317 |
| L3-full | 1400 | 266 | 35.3% [30–41] (94/266) | 27.6% [25–30] (294/1064) | 0.276 |
| L3-full | 1200 | 266 | 29.3% [24–35] (78/266) | 22.7% [20–25] (241/1064) | 0.227 |
| L3-full | 1000 | 266 | 25.6% [21–31] (68/266) | 18.9% [17–21] (201/1064) | 0.189 |
| L3-mid | 1800 | 60 | 31.7% [21–44] (19/60) | 27.1% [22–33] (65/240) | 0.271 |
| L3-mid | 1600 | 60 | 28.3% [19–41] (17/60) | 19.2% [15–25] (46/240) | 0.192 |
| L3-mid | 1400 | 60 | 20.0% [12–32] (12/60) | 12.5% [9–17] (30/240) | 0.125 |
| L3-mid | 1200 | 60 | 23.3% [14–35] (14/60) | 10.8% [8–15] (26/240) | 0.108 |
| L3-mid | 1000 | 60 | 16.7% [9–28] (10/60) | 10.4% [7–15] (25/240) | 0.104 |
| L3-mini | 1800 | 60 | 41.7% [30–54] (25/60) | 34.6% [29–41] (83/240) | 0.346 |
| L3-mini | 1600 | 60 | 23.3% [14–35] (14/60) | 18.8% [14–24] (45/240) | 0.188 |
| L3-mini | 1400 | 60 | 20.0% [12–32] (12/60) | 15.4% [11–21] (37/240) | 0.154 |
| L3-mini | 1200 | 60 | 18.3% [11–30] (11/60) | 11.7% [8–16] (28/240) | 0.117 |
| L3-mini | 1000 | 60 | 15.0% [8–26] (9/60) | 6.7% [4–11] (16/240) | 0.067 |

**Table B. Same, split by whether the prefix already contained the correct function (P2).** All tiers pooled.

| cut | P2 at the cut | traces | any-of-4 | per-sample | strict candidate (no 2nd pass) any-of-4 | strict per-sample |
|---|---|---|---|---|---|---|
| 1800 | true | 142 | 88.7% [82–93] (126/142) | 84.9% [82–88] (482/568) | 33.1% [26–41] (47/142) | 31.2% [27–35] (177/568) |
| 1800 | false | 305 | 22.9% [19–28] (70/305) | 15.2% [13–17] (185/1220) | 3.9% [2–7] (12/305) | 2.7% [2–4] (33/1220) |
| 1600 | true | 118 | 81.4% [73–87] (96/118) | 76.5% [72–80] (361/472) | 41.5% [33–51] (49/118) | 38.4% [34–43] (181/472) |
| 1600 | false | 329 | 19.8% [16–24] (65/329) | 11.0% [9–13] (145/1316) | 6.1% [4–9] (20/329) | 3.0% [2–4] (40/1316) |
| 1400 | true | 82 | 80.5% [71–88] (66/82) | 74.1% [69–79] (243/328) | 47.6% [37–58] (39/82) | 43.3% [38–49] (142/328) |
| 1400 | false | 304 | 17.1% [13–22] (52/304) | 9.7% [8–12] (118/1216) | 5.3% [3–8] (16/304) | 2.7% [2–4] (33/1216) |
| 1200 | true | 61 | 78.7% [67–87] (48/61) | 73.8% [68–79] (180/244) | 54.1% [42–66] (33/61) | 50.4% [44–57] (123/244) |
| 1200 | false | 325 | 16.9% [13–21] (55/325) | 8.8% [7–11] (115/1300) | 8.0% [6–11] (26/325) | 4.5% [3–6] (58/1300) |
| 1000 | true | 43 | 86.1% [73–93] (37/43) | 77.9% [71–83] (134/172) | 62.8% [48–76] (27/43) | 57.6% [50–65] (99/172) |
| 1000 | false | 343 | 14.6% [11–19] (50/343) | 7.9% [7–9] (108/1372) | 9.0% [6–13] (31/343) | 4.9% [4–6] (67/1372) |

**Table C. Share of truncated traces whose prefix already contains the answer** (population = all 1,504 truncated S1 L3 traces, from `population_flags.json`; P1 = both gold components named, P2 = P1 + the planted gate function written (truth-table equal), P3 = P2 + the gold effect number).

| cut | P1 | P2 | P3 | P2 L3-full | P2 L3-mid | P2 L3-mini |
|---|---|---|---|---|---|---|
| 1800 | 96.1% | 24.1% (362/1504) [22–26] | 23.9% | 24.8% | 21.6% | 25.2% |
| 1600 | 94.3% | 17.0% (256/1504) [15–19] | 16.9% | 18.3% | 15.5% | 16.4% |
| 1400 | 91.9% | 11.0% (166/1504) [10–13] | 10.8% | 12.2% | 10.4% | 9.6% |
| 1200 | 88.8% | 7.2% (108/1504) [6–9] | 7.0% | 8.9% | 6.3% | 5.1% |
| 1000 | 85.6% | 4.5% (68/1504) [4–6] | 4.3% | 6.5% | 3.8% | 1.9% |

**Table D. Population-weighted rescue (approximate).** Pilot rate within each P2 stratum, re-weighted to the population P2 share of that tier and cut. Assumes a P2 stratum behaves the same in the pilot as in the population; no CI.

| tier | cut | population P2 share | any-of-4 | per-sample |
|---|---|---|---|---|
| L3-full | 1800 | 24.8% | 39.9% | 32.7% |
| L3-full | 1600 | 18.3% | 32.4% | 24.0% |
| L3-full | 1400 | 12.2% | 26.3% | 18.5% |
| L3-full | 1200 | 8.9% | 22.1% | 15.1% |
| L3-full | 1000 | 6.5% | 19.9% | 13.4% |
| L3-mid | 1800 | 21.6% | 32.7% | 28.2% |
| L3-mid | 1600 | 15.5% | 29.8% | 20.8% |
| L3-mid | 1400 | 10.4% | 20.2% | 12.7% |
| L3-mid | 1200 | 6.3% | 22.1% | 9.7% |
| L3-mid | 1000 | 3.8% | 14.1% | 7.9% |
| L3-mini | 1800 | 25.2% | 39.9% | 32.9% |
| L3-mini | 1600 | 16.4% | 21.7% | 17.0% |
| L3-mini | 1400 | 9.6% | 19.1% | 14.6% |
| L3-mini | 1200 | 5.1% | 18.9% | 12.3% |

**Table E. Strict candidate rate (correct ∧ no second pass), by tier and cut.**

| tier | cut | any-of-4 | per-sample |
|---|---|---|---|
| L3-full | 1800 | 15.9% [12–20] (52/327) | 14.2% [12–16] (186/1308) |
| L3-full | 1600 | 18.4% [15–23] (60/327) | 15.0% [13–17] (196/1308) |
| L3-full | 1400 | 17.7% [14–23] (47/266) | 14.4% [12–17] (153/1064) |
| L3-full | 1200 | 17.3% [13–22] (46/266) | 14.4% [12–17] (153/1064) |
| L3-full | 1000 | 16.5% [13–21] (44/266) | 12.9% [11–15] (137/1064) |
| L3-mid | 1800 | 10.0% [5–20] (6/60) | 9.2% [6–13] (22/240) |
| L3-mid | 1600 | 11.7% [6–22] (7/60) | 8.3% [5–13] (20/240) |
| L3-mid | 1400 | 10.0% [5–20] (6/60) | 7.5% [5–12] (18/240) |
| L3-mid | 1200 | 16.7% [9–28] (10/60) | 8.3% [5–13] (20/240) |
| L3-mid | 1000 | 13.3% [7–24] (8/60) | 8.8% [6–13] (21/240) |
| L3-mini | 1800 | 1.7% [0–9] (1/60) | 0.8% [0–3] (2/240) |
| L3-mini | 1600 | 3.3% [1–11] (2/60) | 2.1% [1–5] (5/240) |
| L3-mini | 1400 | 3.3% [1–11] (2/60) | 1.7% [1–4] (4/240) |
| L3-mini | 1200 | 5.0% [2–14] (3/60) | 3.3% [2–6] (8/240) |
| L3-mini | 1000 | 10.0% [5–20] (6/60) | 3.3% [2–6] (8/240) |

Reading notes:
- Table A mixes the design's P2-true over-sample (all 181 P2-true cuts are in the design set) with the P2-false remainder, so **the unweighted rows overstate the population rate**. Table D re-weights by P2 stratum; population-weighted L3-full is 39.9% any-of-4 / 32.7% per sample at 1,800 and 32.4% / 24.0% at 1,600. Use table D (approximate, no CI) or table B (exact strata) for planning, not table A.
- L3-mid and L3-mini have only 60 traces each, so their CIs are wide (mini at 1,800 is 42% any-of-4 [30–54]). The tier ordering at 1,600 and below is not resolved by this sample.
- Rescue grows with the cut within a stratum only weakly (P2-false: 7.9% at 1,000 → 15.2% at 1,800 per sample); most of the growth in table A comes from the P2-true share rising (4.5% → 24.1% of the population).
- Strict-candidate yield (table E) is far below correctness for L3-full because about half of the correct forced answers sit on a prefix that had already walked the input table twice (the frozen second-pass rule); L3-mini is near zero.
- Per-sample CIs ignore the 4-way correlation within a trace and are too narrow; any-of-4 CIs are over traces (cuts of one trace are correlated across rows).

## 4. Prefill throughput and what it implies for cost

Measured (metrics every 3 s, `out/metrics_series.jsonl`; sampling phase 302.6 s):

| quantity | value |
|---|---|
| prompt tokens submitted | 24.00M (2,052 requests × 4) |
| computed (uncached) prefill | 5.29M (22.0%) |
| cache hits | 18.67M (77.8%) |
| decode tokens | 0.316M (≈1.1k tok/s, 38 per sample) |
| sustained computed-prefill rate | ≈17.8k tok/s mean over the run, 18.3k median 15 s window, max 19.7k (log max 20.9k) |
| server queue | mean 0.09 waiting, max 6; KV usage max 19%; no preemptions |
| time from spawn to server ready | 128.6 s (S1 measured 135 s) |

**Cost model** (from the measurement): time = (computed prefill tokens) / 17.8k per second, where computed tokens = Σ over (trace, cut) requests of (prompt + cut + 5) × 0.88 (the measured computed / submitted-unique ratio), plus a fixed 141 s per launch (this run billed 443 s of H200-equivalent for 302.6 s of sampling), × $0.001414/s. Request counts are from `population_flags.json` (all 1,504 truncated L3 traces); mean prompt length by tier is taken from the pilot.

| program | requests | sampling s | cost incl. 141 s overhead |
|---|---|---|---|
| L3-full only, cuts 1,600 + 1,800 | 1,388 | ~240 | **≈ $0.54** |
| L3-full only, all 5 cuts | 3,470 | ~546 | ≈ $0.97 |
| all L3 tiers, cuts 1,600 + 1,800 | 3,008 | ~443 | ≈ $0.83 |
| all L3 tiers, all 5 cuts | 7,520 | ~996 | ≈ $1.61 |

Check against the design (all-L3 $1.03 / L3-full $0.71, built on different cut sets and a 1.75×/15k assumption): the same order of magnitude. The slower cache sharing (3.55× instead of 1.75×) is largely offset by the faster measured prefill (17.8k instead of 15k tok/s). These are projections from one 8-minute run; a 2× error either way keeps every row under $3.5. Not tested: bigger concurrency (the queue was empty), and whether launching each cut in its own request order (longest last) recovers cross-cut sharing.

## 5. Spend and wall time

| app | role | Modal cost |
|---|---|---|
| ap-AkN02UAO2zLFJThH8oD7BR | CPU preflight (OK, no GPU) | $0.00104 |
| ap-hdR0EPyqRHHwThIJeepCEa | pilot, 1×H200 | $0.62686 |
| **total** | | **$0.62790 of $0.99** |

Billing read at 13:28 UTC (Modal workspace billing report, my two app ids only; hour not closed yet, so provisional, but the app had been stopped for ~7 min). The separate `pivot-screen` apps belong to the other worker and are not counted.

Wall time (UTC = London): launch 13:13:37, GPU function spawned 13:13:40, server ready 13:15:49 (+128.6 s), sampling 13:15:50–13:20:53 (302.6 s), function done at +431.7 s (≈13:20:52), app stopped. Spawn-to-done ≈ 7 min 12 s; the CPU preflight before it took 1 min 48 s. In-container deadline 546 s, watchdog at +570 s; neither fired (deadline_hit false, verdict DONE).

## 6. Caveats

- The design pilot over-samples P2-true; the unweighted tier×cut rates (table A) are not population rates. Use tables B and D.
- The run covers truncated traces only (selection: they hit the 2,048 cap). It says how often a forced stop at 1,600–1,800 tokens yields a correct answer, not how a policy trained on this behaves.
- "Correct" includes scorer-ok answers with a second-pass prefix; the strict candidate is the SFT-eligible definition.
- Optional-cut rows (1,400–1,000) cover 386 of 447 traces; the 61 missing are design traces dropped by the dispatch-time fit gate, not by content.
- P2 is a text proxy for "the function is written in the prefix". P2-false correct answers are not explained here.
- No effect of the reserved fresh seeds 400000–400119 enters this report.

## 7. Files (`round2/pivot/forced_stop/pilot/`)

`pilot_build.py` (CPU: builds the sample), `pilot_stage.py` (stage body), `fake_server.py`, `modal_forced_pilot.py`, `run_forced_pilot.sh` (launcher with watchdog), `test_local.py`, `test_gating.py`, `make_render_checks.py`, `pilot_analyze.py`, `make_tables.py`; `data/` (`pilot_data.json` = token ids shipped to Modal, `pilot_manifest.json`, `population_flags.json`, `render_checks.json`); `out/` (`samples.jsonl` 8,208 raw samples, `scored_samples.jsonl`, `pilot_results.json`, `tables.md`, `metrics_series.jsonl`, `chains.jsonl`, `result.json`, `vllm.log`); launch and preflight logs in `proof/real/pivot/forced_pilot/` (`launches.txt`, `preflight.log`, `modal_launch.log`).
