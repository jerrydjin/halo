# FULL swing, step 0 ($0, CPU): is the gold function already in the episode's own evidence?

Written 2026-12-08 ~11:55 UK, before any prereg, data, or GPU work for the FULL swing. Records: e6371479 FULL@2048 run
(`round2/fullcap/cap2048_20261208/`, official eval_interp, seeds 20000-20029, base and ckpt-50). Script:
`python3 round2/fullswing/evidence_check.py` (re-scores via eval_metrics.score_records and asserts the stored buckets).
Spend: $0. Nothing launched on Modal.

## Verdict: NO for most. Stop before building DPO pairs (Andrej's rule).

| arm | DPO candidates (comps_ok, fn wrong) | gold function determined by own evidence | any per-input circuit evidence | both planted features varied |
|---|---|---|---|---|
| base | 15 | **1/15** (20021) | 5/15 | 4/15 |
| ckpt-50 | 15 | **0/15** | 3/15 | 3/15 |

Median number of the 112 two-feature gates still consistent with what the agent saw: **112 of 112** in both arms. In most
candidates the agent never looked at any per-input row of the circuit: it ran only "all"-input calls, which print means and
fractions and can't identify which features feed the gate. A pair that rewrites only the claim's function line would teach the
model to guess a function its transcript doesn't support. So the fix belongs earlier, in what to probe.

Across all 30 episodes the function is right only when the evidence determined it:

| arm | episodes whose evidence determined the gate | fn_ok among those (parsed) | fn_ok among the rest (parsed) |
|---|---|---|---|
| base | 2 (20017 success, 20021) | 1/2 | 0/25 |
| ckpt-50 | 3 (20005 distractor, 20023 success, 20026 no claim) | 2/2 | 0/25 |

What counts as "saw the circuit's on/off for input x" is defined in the script docstring: a per-input read_activations row of L1
or L2, a per-input y row (run, or the before values of ablate/steer; y_k separates circuit on/off in 30/30 targets), or a
per-input ablate row that zeros L1.n or L2.m. "Determined" = exactly one of the 112 distinct two-feature gates (toy.py
family) matches the gold on/off on the observed inputs.

Consequences for the planned swing (nothing below was run):
- DPO on the claim's function (arm 3 of the brief): **not built**, per the rule "if no for most, stop and report before
  building pairs". Shared-prefix pairs would be valid for 1 base episode and 0 ckpt-50 episodes.
- The bottleneck sits upstream of the claim: the episodes rarely request the per-input reads needed to identify the gate.
  Any training signal has to reward the probing (e.g. a whole-episode reward, as in the shaped-GRPO arm, or evidence-collection
  pairs), not the claim line alone.
- No prereg was committed, because no run is planned until the parent and Jerry pick a new direction. Note: round2/COMPETITION_CONSTRAINTS.md
  records Jerry's decision (2026-12-08 11:24 UK) that the submission targets L3@2048, not FULL.

## Full script output

```text
# Evidence check: did the episode's own tool output determine the gold function?

Run dir: /workspace/halo-pkg/repo/round2/fullcap/cap2048_20261208. 112 distinct two-feature gates (toy.py family). y_k separates circuit on/off for 30/30 targets.

## base: 15 DPO candidates (comps_ok, function wrong)

- determined uniquely by own per-input evidence: **1/15**; with the 'all' fraction>0 filter: 1/15
- any per-input circuit evidence: 5/15; both planted features varied: 4/15; median consistent gates 112 of 112

| seed | gold | claimed | obs. inputs (src) | on seen | both feats varied | consistent gates | w/ fraction | determined |
|---|---|---|---|---|---|---|---|---|
| 20002 | f6 OR f3 | 'f0 OR f1 OR f2 OR f4 OR f5 OR …' | 0 (-) | 0 | no | 112 | 28 | no |
| 20003 | f2 AND NOT f3 | 'f2 AND f4' | 0 (-) | 0 | no | 112 | 84 | no |
| 20004 | f2 AND f5 | 'f3' | 0 (-) | 0 | no | 112 | 84 | no |
| 20005 | f1 OR f3 | 'f0 OR f1' | 0 (-) | 0 | no | 112 | 28 | no |
| 20006 | f7 AND NOT f1 | 'f7' | 0 (-) | 0 | no | 112 | 84 | no |
| 20009 | f0 AND NOT f2 | 'not determinable from the avai…' | 0 (-) | 0 | no | 112 | 84 | no |
| 20010 | f5 AND f6 | 'f1 AND NOT f0' | 4 (R) | 2 | yes | 42 | 21 | no |
| 20014 | f4 OR f6 | 'f6 OR f7' | 0 (-) | 0 | no | 112 | 28 | no |
| 20015 | f4 AND NOT f0 | 'f2' | 0 (-) | 0 | no | 112 | 84 | no |
| 20016 | f3 AND f2 | 'f0 AND f5' | 0 (-) | 0 | no | 112 | 84 | no |
| 20021 | f0 AND NOT f1 | 'f0 AND NOT f1 AND NOT f2 AND N…' | 8 (R) | 1 | yes | 1 | 1 | **yes** |
| 20022 | f7 AND f3 | 'f5' | 0 (-) | 0 | no | 112 | 84 | no |
| 20026 | f1 OR f2 | 'f1' | 4 (R) | 2 | no | 12 | 6 | no |
| 20028 | f2 AND f1 | 'f0 AND f1' | 2 (R) | 1 | yes | 56 | 28 | no |
| 20029 | f7 OR f1 | 'f0 OR f1' | 4 (Y) | 2 | yes | 6 | 6 | no |

Other episodes in this arm (15): determined 1; successes [(20017, True)]

## ckpt-50: 15 DPO candidates (comps_ok, function wrong)

- determined uniquely by own per-input evidence: **0/15**; with the 'all' fraction>0 filter: 0/15
- any per-input circuit evidence: 3/15; both planted features varied: 3/15; median consistent gates 112 of 112

| seed | gold | claimed | obs. inputs (src) | on seen | both feats varied | consistent gates | w/ fraction | determined |
|---|---|---|---|---|---|---|---|---|
| 20000 | f5 AND NOT f4 | 'f4 AND f5' | 0 (-) | 0 | no | 112 | 84 | no |
| 20001 | f0 AND f4 | 'f3' | 0 (-) | 0 | no | 112 | 84 | no |
| 20002 | f6 OR f3 | 'f0 OR f1' | 0 (-) | 0 | no | 112 | 28 | no |
| 20003 | f2 AND NOT f3 | 'f2 AND f3' | 0 (-) | 0 | no | 112 | 84 | no |
| 20006 | f7 AND NOT f1 | 'f7 AND f1' | 8 (R) | 1 | yes | 7 | 7 | no |
| 20010 | f5 AND f6 | 'f1' | 0 (-) | 0 | no | 112 | 84 | no |
| 20012 | f4 AND NOT f0 | 'f6 AND f7' | 0 (-) | 0 | no | 112 | 84 | no |
| 20014 | f4 OR f6 | 'f6' | 0 (-) | 0 | no | 112 | 28 | no |
| 20015 | f4 AND NOT f0 | 'f2' | 0 (-) | 0 | no | 112 | 84 | no |
| 20017 | f3 OR f1 | 'f3' | 6 (R) | 2 | yes | 8 | 4 | no |
| 20018 | f3 AND NOT f0 | 'f4 AND f5' | 0 (-) | 0 | no | 112 | 84 | no |
| 20020 | f2 OR f6 | 'f0' | 0 (-) | 0 | no | 112 | 28 | no |
| 20021 | f0 AND NOT f1 | 'f0' | 5 (RY) | 1 | yes | 7 | 7 | no |
| 20025 | f6 AND f3 | 'unknown exact feature boolean …' | 0 (-) | 0 | no | 112 | 84 | no |
| 20029 | f7 OR f1 | 'f0 OR f7' | 0 (-) | 0 | no | 112 | 28 | no |

Other episodes in this arm (15): determined 3; successes [(20023, True)]
```
