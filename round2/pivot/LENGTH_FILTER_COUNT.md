# Length-filter counts on the S1 pool (local, $0). 2026-12-05 (Europe/London = UTC)

No Modal, no GPU, no preflight. Recount only: the frozen S1 correctness filter is unchanged; a completion-token cap is added.

**Pool.** Merged raw S1 + S0 carry-ins already on the box: `merged_samples.jsonl` (3,122 ladder samples = 2,962 S1 + 160 S0, 781 items) and `merged_full.jsonl` (256 trajectories = 240 S1 + 16 S0, 64 targets). The accepted SFT set `sft_pivot.jsonl` (426 rows / 330 counted traces) and `accepted_index.json` / `YIELD_REPORT.json` were used only as a sanity check.

**Filter (frozen).** A ladder sample is a candidate iff it finished with `finish_reason == stop`, the answer channel is non-empty, the frozen scorer says ok, and it is not a second pass (`pivot_filter.classify`). A FULL trajectory is a candidate iff the real scorer says success, every turn finished, and `r2_second_pass` is false (`classify_full`). Per item (or per FULL target) an SFT set keeps the shortest candidate, ties broken by lowest `j`. L2 is then capped at the first 60 by seed, the same rule that produced the 426-row SFT file (77 raw L2 items, 60 kept).

**Length.** Ladder: `n_tokens` (completion tokens). FULL: sum of per-turn `n_tokens` for a trajectory; "by rows" counts the per-turn SFT rows that `rows_from_full` would emit from those trajectories (typically 5 short turns, per-turn median 148 tokens). Caps: ≤900, ≤1,100, ≤1,300.

**Sanity.** Re-running the frozen filter with no cap reproduces S1 exactly: 697 candidate ladder samples, 323 raw accepted items (60 L1 + 77 L2 + 186 L3), 60 L2 after the cap, 45 candidate FULL trajectories / 24 accepted targets, 330 counted traces, 426 SFT rows.

Two views throughout:

- **(a)** every qualifying raw sample (or trajectory).
- **(b)** items with at least one qualifying sample, keeping the shortest — what an SFT set would use. L2 is shown raw and after the cap of 60. "Counted traces" = L1 + L3 + capped L2 + FULL targets, the same unit as the S1 stop rule.

---

## 1. Counts at each cap

### (a) Every qualifying raw sample

| level | no cap | ≤900 | ≤1,100 | ≤1,300 |
|---|---:|---:|---:|---:|
| L1 (L1-full) | 81 | 7 | 8 | 21 |
| L2-full | 143 | 124 | 133 | 134 |
| L2-mid | 152 | 144 | 150 | 151 |
| **L2 total** | **295** | **268** | **283** | **285** |
| L3-full | 168 | 8 | 35 | 70 |
| L3-mid | 80 | 5 | 11 | 26 |
| L3-mini | 73 | 0 | 4 | 12 |
| **L3 total** | **321** | **13** | **50** | **108** |
| ladder total | 697 | 288 | 341 | 414 |
| FULL trajectories | 45 | 16 | 24 | 33 |
| FULL rows (turns of those trajectories) | 225 | 80 | 120 | 165 |

L3-mini has **no** scorer-correct, finished, no-second-pass sample at ≤900. Almost every L2 sample is already under 900; almost no L1 or L3 sample is.

### (b) Shortest qualifying sample per item (SFT set)

| level | no cap | ≤900 | ≤1,100 | ≤1,300 |
|---|---:|---:|---:|---:|
| L1 (L1-full) | 60 | 7 | 7 | 18 |
| L2 raw (before cap) | 77 | 75 | 75 | 76 |
| L2 after cap of 60 | 60 | 60 | 60 | 60 |
| L3-full | 89 | 7 | 25 | 46 |
| L3-mid | 48 | 5 | 7 | 18 |
| L3-mini | 49 | 0 | 4 | 11 |
| **L3 items (distinct)** | **186** | **12** | **36** | **75** |
| FULL targets | 24 | 13 | 17 | 19 |
| FULL rows | 120 | 65 | 85 | 95 |
| **Counted traces** (L1+L3+capped L2+FULL targets) | **330** | **92** | **120** | **172** |
| **SFT rows** (ladder after L2 cap + FULL rows) | **426** | **144** | **188** | **248** |

The L2 cap still fills at every threshold (75–76 raw L2 items survive). Shortest-of-k helps L3 only modestly at the tight caps (13 raw samples → 12 items at ≤900; 50 → 36 at ≤1,100; 108 → 75 at ≤1,300), because most surviving L3 items have only one candidate under the cap.

---

## 2. L3 length distribution of correct, finished, no-second-pass samples

Primary set = the 321 L3 candidates (the traces a length cap can keep). Also shown: the 186 shortest-per-item L3 traces in the current SFT set. Quantiles use the same interpolating rule as `pivot_filter.quant`, rounded to the nearest token. The S1 report's L3 selected median was 1,435; this recount is 1,434 (same rule; the 0.5-quantile sits between two integers).

| | n | min | p10 | p25 | p50 | p75 | p90 | max | mean | ≤900 | ≤1,100 | ≤1,300 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (a) all L3 candidates | 321 | 701 | 1,045 | 1,213 | 1,466 | 1,713 | 1,892 | 2,041 | 1,461 | 13 (4.0%) | 50 (15.6%) | 108 (33.6%) |
| (b) shortest per L3 item | 186 | 701 | 996 | 1,166 | 1,434 | 1,663 | 1,870 | 2,018 | 1,420 | 12 (6.5%) | 36 (19.4%) | 75 (40.3%) |

By tier, selected (b) medians match S1: L3-full 1,291, L3-mid 1,464, L3-mini 1,563. Mini is the long tail and is why it vanishes at ≤900 (0/49 items, 0/73 samples) and is still thin at ≤1,300 (11/49 items, 12/73 samples). L3-full is the only tier with a majority of selected items under 1,300 (46/89 = 52%).

Histogram, 100-token bins (`[lo, lo+100)`):

| bin | (a) samples | (a) cum | (b) items | (b) cum |
|---|---:|---:|---:|---:|
| 700–799 | 4 | 4 | 4 | 4 |
| 800–899 | 9 | 13 | 8 | 12 |
| 900–999 | 10 | 23 | 8 | 20 |
| 1,000–1,099 | 27 | 50 | 16 | 36 |
| 1,100–1,199 | 23 | 73 | 14 | 50 |
| 1,200–1,299 | 34 | 107 | 24 | 74 |
| 1,300–1,399 | 27 | 134 | 13 | 87 |
| 1,400–1,499 | 34 | 168 | 18 | 105 |
| 1,500–1,599 | 35 | 203 | 16 | 121 |
| 1,600–1,699 | 33 | 236 | 24 | 145 |
| 1,700–1,799 | 29 | 265 | 15 | 160 |
| 1,800–1,899 | 26 | 291 | 11 | 171 |
| 1,900–1,999 | 22 | 313 | 12 | 183 |
| 2,000–2,099 | 8 | 321 | 3 | 186 |

(One selected item has exactly 1,300 tokens, which is why (b) ≤1,300 is 75, not the cumulative 74 at the 1,200–1,299 bin.)

For reference, L3 **correct-and-finished including second-pass** (519 samples; not SFT-eligible) is longer still: median 1,594, p90 1,971; 14 (2.7%) ≤900, 60 (11.6%) ≤1,100, 128 (24.7%) ≤1,300. Second-pass traces are not in any filtered set below.

---

## 3. Level mix of the filtered SFT set, and the L1+L2 flag

Shares below are of the **SFT set that would actually be written** (view (b), L2 capped at 60). A flag is raised when L1+L2 is more than half, i.e. when the set would teach brevity mostly on easy tasks rather than on L3. FULL is listed separately: it is the hard multi-turn task, but each row is a short turn (median 148 tokens), so it also adds a short-completion prior that is not an L3-finishing-short prior.

### Counted traces (330-style: one per item / target)

| cap | L1 | L2 | L3 | FULL | L1+L2 | flag |
|---|---:|---:|---:|---:|---:|---|
| no cap | 60 (18.2%) | 60 (18.2%) | 186 (56.4%) | 24 (7.3%) | 120/330 = 36.4% | no |
| ≤900 | 7 (7.6%) | 60 (65.2%) | 12 (13.0%) | 13 (14.1%) | 67/92 = 72.8% | **FLAG** |
| ≤1,100 | 7 (5.8%) | 60 (50.0%) | 36 (30.0%) | 17 (14.2%) | 67/120 = 55.8% | **FLAG** |
| ≤1,300 | 18 (10.5%) | 60 (34.9%) | 75 (43.6%) | 19 (11.0%) | 78/172 = 45.3% | no (close) |

### SFT rows (the training mix)

| cap | L1 | L2 | L3 | FULL | L1+L2 | L3 share | flag (L1+L2) |
|---|---:|---:|---:|---:|---:|---:|---|
| no cap | 60 (14.1%) | 60 (14.1%) | 186 (43.7%) | 120 (28.2%) | 120/426 = 28.2% | 43.7% | no |
| ≤900 | 7 (4.9%) | 60 (41.7%) | 12 (8.3%) | 65 (45.1%) | 67/144 = 46.5% | 8.3% | no on this denominator |
| ≤1,100 | 7 (3.7%) | 60 (31.9%) | 36 (19.1%) | 85 (45.2%) | 67/188 = 35.6% | 19.1% | no |
| ≤1,300 | 18 (7.3%) | 60 (24.2%) | 75 (30.2%) | 95 (38.3%) | 78/248 = 31.5% | 30.2% | no |

FULL rows dilute L1+L2 on the row mix (five short turns per target) and make L3's row share look even weaker at the tight caps. On **ladder rows only** (excluding FULL), L1+L2 is 67/79 = 84.8% at ≤900, 67/103 = 65.0% at ≤1,100, and 78/153 = 51.0% at ≤1,300 — a flag at 900 and 1,100, and borderline at 1,300.

**Distinct L3 items that survive:** 12 at ≤900, 36 at ≤1,100, 75 at ≤1,300, of 186 in the current SFT set. Split: ≤900 is 7 full + 5 mid + 0 mini; ≤1,100 is 25 + 7 + 4; ≤1,300 is 46 + 18 + 11.

---

## 4. Sanity note vs the E0 finished medians

The frozen greedy base E0 L3 finished median was 1,565 tokens (11/30 finished). The adapter's was 1,774 (10/30 finished). The current SFT set, which already keeps the shortest of k=4, has L3 selected median 1,434 (p90 1,870) — already below the base finished median — and E0 still did not shorten the adapter or raise the finish rate. A length cap of 1,300 is 265 tokens below that base median and 474 below the adapter's; 1,100 and 900 are much further below, but they leave very few L3 items.

---

## Read: is a length-filtered SFT worth proposing?

**Not at ≤900, and not at ≤1,100, with the current mix.** At ≤900 the SFT set would have 12 L3 items (0 of them mini) and 92 counted traces / 144 rows; L1+L2 is 73% of counted traces and 85% of ladder rows, and L3 is only 8% of SFT rows. At ≤1,100 there are 36 L3 items and 120 counted traces / 188 rows; L1+L2 is still 56% of counted traces (flag) and L3 is 19% of rows. Both sets would mostly teach brevity on L2 (and on short FULL turns), which is the failure mode the flag was meant to catch.

**≤1,300 is the only cap with a non-trivial L3 set: 75 distinct L3 items (46 full, 18 mid, 11 mini), 172 counted traces, 248 SFT rows.** L1+L2 is 45% of counted traces (just under the half-line) and 51% of ladder rows (borderline). This is the only threshold I would even consider, and only with a mix change: keep the 75 L3 traces, cut the L2 cap well below 60 (or drop L2), and treat the 19 FULL targets as optional. Leaving L2 at 60 would still put 60 short easy rows next to 75 L3 rows.

Even then, I would not strongly recommend a rerun that only adds this cap. The current SFT already selected the shortest of 4 and already sat at an L3 median of 1,434, below the base E0 finished median of 1,565, and the adapter came out *longer* (1,774) and no more finished (10/30 vs 11/30). A 1,300 cap is a sharper brevity target, but it also throws away 60% of the L3 items (186 → 75), and nothing in E0 says that a smaller, slightly shorter slice of the same traces will move finish rate. If a new envelope is approved, a length-filtered SFT at **≤1,300, L3-heavy (75 L3 traces; L2 reduced; ~172 or fewer counted traces, ~248 or fewer rows)** is the least-bad version of this idea — not 900 or 1,100, and not the same 60-L2 mix. I would not launch it without that mix change, and I would not expect a large E0 effect.

Nothing was launched.
