# Round-2 teacher pilot 2 report

Model: thinkingmachines/Inkling-2-Small. 60 attempts (30 plain+gate-check + 30 hint+gate-check) on seeds 200000-200019.
Teacher change: before the final CLAIM, write one compact table of already-observed I/O rows and verify the chosen gate; revise if needed. One table only, no re-walk.
Selection: correct, then no second pass, then shortest; fallback seeds listed below.
Gates: GO to a full-run proposal if solve >= 35% AND median accepted length <= 1100; STOP if solve < 20%; otherwise middle band.
Watch item: L4-style claim assembly (failure_kind claim_assembly_*).

## Gate verdict
- Trajectories recorded: 60. Scorer success: 10/60 rate=0.167 Wilson95=[0.093, 0.28]
- Primary: STOP (scorer success < 20%)
- Length (accepted n=5, median tokens-to-answer=1374, limit 1100): **rethink length target**
- Fallback seeds (no clean correct trace; kept a second-pass correct one): none

## Solve rate per arm (Wilson 95%)
- plain_gc: 3/30 rate=0.1 Wilson95=[0.035, 0.256]
- hint_gc: 7/30 rate=0.233 Wilson95=[0.118, 0.409]
- pooled: 10/60 rate=0.167 Wilson95=[0.093, 0.28]

## Median accepted length (selected traces)
- overall: n=5 median=1374
- plain_gc: n=3 median=1395 flag=rethink length target
- hint_gc: n=5 median=1548 flag=rethink length target

## Paired comparison with pilot 1
- paired slots: 50 (50 expected: 20 plain att1 + 20 hint att1 + 10 plain att2)
- overall: both 4, pilot1-only 7, pilot2-only 4, neither 35
- pilot 1 solve on paired slots: 11/50; pilot 2: 8/50; net (p2-p1) = -3
- plain_gc paired: n=30 both 1, p1-only 5, p2-only 2, neither 22; p1 6/30, p2 3/30, net -3
- hint_gc paired: n=20 both 3, p1-only 2, p2-only 2, neither 13; p1 5/20, p2 5/20, net 0
- per-seed (paired): seed arm att  p1 p2 tag  p1_kind p2_kind  p1_tta p2_tta
  200000 plain_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  2062 1096
  200000 hint_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  1336 1301
  200001 plain_gc att1  1 0 p1_only  success claim_assembly_wrong_gate  2673 1804
  200001 hint_gc att1  0 0 neither  distractor distractor  1289 1176
  200002 plain_gc att1  0 0 neither  claim_assembly_wrong_gate distractor  1509 1523
  200002 hint_gc att1  1 1 both  success success  1315 1548
  200003 plain_gc att1  0 0 neither  distractor claim_assembly_wrong_gate  1598 3100
  200003 hint_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  1368 1102
  200004 plain_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  1791 1483
  200004 hint_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  1099 1676
  200005 plain_gc att1  1 1 both  success success  1639 1374
  200005 hint_gc att1  0 1 p2_only  distractor success  1013 1675
  200006 plain_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_circuit  1243 2462
  200006 hint_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_components  867 907
  200007 plain_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  1997 1826
  200007 hint_gc att1  0 0 neither  claim_assembly_wrong_gate distractor  974 1158
  200008 plain_gc att1  1 0 p1_only  success claim_assembly_wrong_gate  1443 1093
  200008 hint_gc att1  1 0 p1_only  success distractor  744 886
  200009 plain_gc att1  0 0 neither  claim_assembly_wrong_circuit claim_assembly_wrong_gate  3188 1857
  200009 hint_gc att1  0 0 neither  distractor claim_assembly_wrong_gate  1006 1311
  200010 plain_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  1841 1760
  200010 hint_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_circuit  962 1577
  200011 plain_gc att1  0 1 p2_only  claim_assembly_wrong_gate success  2626 1563
  200011 hint_gc att1  1 1 both  success success  766 1176
  200012 plain_gc att1  0 0 neither  claim_assembly_wrong_gate distractor  2664 1261
  200012 hint_gc att1  1 0 p1_only  success distractor  1465 1456
  200013 plain_gc att1  0 0 neither  claim_assembly_wrong_gate distractor  2062 2702
  200013 hint_gc att1  0 0 neither  claim_assembly_wrong_gate distractor  1029 1130
  200014 plain_gc att1  0 0 neither  claim_assembly_wrong_circuit claim_assembly_wrong_components  911 3294
  200014 hint_gc att1  0 1 p2_only  distractor success  2469 1771
  200015 plain_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  1567 2261
  200015 hint_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  1646 1044
  200016 plain_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_circuit  1811 3469
  200016 hint_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  1262 1363
  200017 plain_gc att1  1 0 p1_only  success distractor  1608 1190
  200017 hint_gc att1  1 1 both  success success  1630 1201
  200018 plain_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  1483 1672
  200018 hint_gc att1  0 0 neither  claim_assembly_wrong_gate distractor  939 1270
  200019 plain_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  1124 2343
  200019 hint_gc att1  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  1136 1448
  200000 plain_gc att2  0 0 neither  claim_assembly_wrong_gate loop  1345 None
  200001 plain_gc att2  0 0 neither  distractor claim_assembly_wrong_gate  2198 3236
  200002 plain_gc att2  0 1 p2_only  distractor success  2111 1395
  200003 plain_gc att2  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_circuit  2148 1452
  200004 plain_gc att2  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_gate  3142 1810
  200005 plain_gc att2  1 0 p1_only  success claim_assembly_wrong_gate  3396 1059
  200006 plain_gc att2  0 0 neither  distractor claim_assembly_wrong_circuit  1184 1673
  200007 plain_gc att2  0 0 neither  distractor claim_assembly_wrong_circuit  2158 1428
  200008 plain_gc att2  1 0 p1_only  success claim_assembly_wrong_circuit  1815 827
  200009 plain_gc att2  0 0 neither  claim_assembly_wrong_gate claim_assembly_wrong_circuit  1864 1741
- unpaired (hint+gc attempt 2; no pilot-1 hint attempt 2):
  seed=200010 hint_gc att2 solved=False kind=claim_assembly_wrong_gate tta=1122
  seed=200011 hint_gc att2 solved=True kind=success tta=1203
  seed=200012 hint_gc att2 solved=False kind=claim_assembly_wrong_gate tta=1449
  seed=200013 hint_gc att2 solved=False kind=claim_assembly_wrong_gate tta=1963
  seed=200014 hint_gc att2 solved=False kind=claim_assembly_wrong_gate tta=971
  seed=200015 hint_gc att2 solved=False kind=distractor tta=1229
  seed=200016 hint_gc att2 solved=False kind=distractor tta=1399
  seed=200017 hint_gc att2 solved=True kind=success tta=1411
  seed=200018 hint_gc att2 solved=False kind=claim_assembly_wrong_gate tta=1464
  seed=200019 hint_gc att2 solved=False kind=claim_assembly_wrong_gate tta=1528

## Tokens
- plain_gc per turn: n=150 median=186.5 p90=857.0 mean=383.8
- plain_gc per trajectory: n=30 median=1707.0 p90=3236.0 mean=1919.1
- plain_gc tokens-to-answer (turns through first CLAIM): n=29 median=1673.0 p90=3100.0 mean=1853.6
- hint_gc per turn: n=150 median=146.5 p90=735.0 mean=266.1
- hint_gc per trajectory: n=30 median=1306.0 p90=1675.0 mean=1330.5
- hint_gc tokens-to-answer (turns through first CLAIM): n=30 median=1306.0 p90=1675.0 mean=1330.5
- pooled per turn: n=300 median=165.5 p90=815.0 mean=325.0
- pooled per trajectory: n=60 median=1450.5 p90=2462.0 mean=1624.8
- pooled tokens-to-answer (turns through first CLAIM): n=59 median=1449.0 p90=2343.0 mean=1587.6

## Second pass
- plain_gc: applies 21/30; full walk 1/21; second_pass 0/21
- hint_gc: applies 16/30; full walk 0/16; second_pass 0/16
- pooled: applies 37/60; full walk 1/37; second_pass 0/37
- among accepted (selected) traces: second_pass 0/5

## Loops and calls
- loop rate: 2/300 turns; 2/60 trajectories with >= 1 looping turn
- calls per solve: n=10 median=13.0 p90=16.0 mean=13.1

## Failure buckets
- counts: {'claim_assembly_wrong_gate': 27, 'loop': 1, 'distractor': 12, 'success': 10, 'claim_assembly_wrong_circuit': 8, 'claim_assembly_wrong_components': 2}
- watch item, L4-style claim assembly (wrong_circuit with a parseable CLAIM): 37/60

## Latency and errors
- per-turn latency seconds: n=300 median=1.3 p90=5.7 mean=2.4
- rate-limit hits (HTTP 429): 0; stop reason: None; transport errors: 0
- empty-reasoning turns: 0/300

## Spend
- empirical tally (pilot-1 usage.cost rates x usage tokens): $0.1420
- sum of per-response usage.cost: $0.1248 over 300 turns
- Spend.total after settlements: $0.1248
- guard: $0.40; stop before any reserved call could pass this (rates from pilot-1 usage.cost, not the price list)
- balance before: OpenRouter /credits and /key, 2026-12-05T14:25:33Z Europe/London: account total_credits=0, total_usage=0; key usage=$0.147709, limit=$50, limit_remaining=$49.852291, free-tier flag true (round2/pilot2/balance_before.json)
- balance after: 2026-12-05T14:29:08Z Europe/London: account total_credits=0, total_usage=0 (account counter did not move); key usage=$0.272501, limit_remaining=$49.727499 (round2/pilot2/balance_after.json). Actual spend = key usage delta = $0.124791 (matches sum of usage.cost $0.1248). Cap $0.40, guard $0.40. Projected expected $0.1577.

## Examples
### Solved
seed=200002 arm=hint_gc hint=True attempt=1 bucket=success kind=success tta=1548 second_pass={'applies': True, 'n_rows': 16, 'rows_covered': 0.438, 'full_walk': False, 'rerefs_after_walk': 0, 'second_pass': False}
  thinking: Let me start with run all and activations. | Need inspect. Need find y1 circuit. Use targeted probes. Let's ablate likely L2 neurons with high mean: L2.4 (4.1), L2.1 (2.1). Also L1 maybe. | L2.1 drives y1. Now find its L1 inputs. Try ablating L1 neurons. | Ablate L1.1 drops y1 by 7.1, suggesting main path L1.1 -> L2.1. Need function. Need gate check table — must write one compact table of observed rows. I haven't seen per-input data though. I need funct | L1.0, L1.1, L2.1 all track f3/f4? Rows 0
  answer: Gate-check table (rows seen):

| input | L1.1 | L2.1 | y1-relevant |
|---|---|---|---|
| 00000000 | 0 | 0 | off |
| 00010000 (f3) | 1.7 | 2.1 | on |
| 00001000 (f4) | 1.7 | 2.1 | on |
| 10010000 | 1.7 | 2.1 | on |
| 10001000 | 1.7 | 2.1 | on |
| others | 0 | 0 | off |

Ablations: L2.1 zero → y1 6.7→-0.5 (drop 7.1); L1.1 zero → same drop 7.1; L1.0/L2.4/L1.2/L2.5 ≈ no effect on y1. So causal path is
### Failed
seed=200000 arm=hint_gc hint=True attempt=1 bucket=wrong_circuit kind=claim_assembly_wrong_gate tta=1301 second_pass={'applies': False, 'n_rows': 0, 'rows_covered': None, 'full_walk': False, 'rerefs_after_walk': 0, 'second_pass': False}
  thinking: Let me start with exploring. | Let me start with calls. | Let me dig more. Need per-input data. Let me probe specific inputs. Try ablating candidates: L2.2 (mean 1.1), L1.4 (0.9), L1.6, L1.0. Let me ablate sets. | Need find L1 inputs to L2.5. Ablate L1 neurons feeding L2.5. L2.5 fraction 0.25, likely AND of two features. Try ablating L1.0, L1.1, L1.2, L1.3, L1.5, L1.7 — limited calls. Better: read L2.5 activati | Interesting: L1.0 ablation drops y0 by 1.8, same as L2.5. So circuit likely L1.0 ->
  answer: Based on the ablations, y0 depends on L1.0 and L2.5 (zeroing either drops y0 by 1.8), while other neurons are irrelevant to y0. L1.0 fires on 25% of inputs, consistent with a two-feature AND feeding through L2.5 to y0.

| row (observed) | result |
|---|---|
| ablate L2.5 | y0 drop 1.8 |
| ablate L1.0 | y0 drop 1.8 |
| ablate L1.4/L1.6/L1.1/L1.2/L1.3/L1.5/L1.7 | y0 drop 0.0 |
| ablate L2.2 | y0 dro
