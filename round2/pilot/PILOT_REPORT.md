# Round-2 teacher pilot report

Model: thinkingmachines/Inkling-2-Small. 60-attempt design (40 plain + 20 hint) on seeds 200000-200019.
Second-pass and tokens-to-answer: see round2/r2_second_pass.py (adaptation of ladder/second_pass.py).
Selection: correct, then no second pass, then shortest; fallback seeds listed below.
Primary gate (unchanged): pooled scorer success < 15% => STOP round 2. Secondary: median tokens-to-answer of accepted traces > 900 => flag 'rethink length target'.
Watch item: L4-style claim assembly (failure_kind claim_assembly_*).

## Gate verdict
- Trajectories recorded: 60. Scorer success: 14/60 rate=0.233 Wilson95=[0.144, 0.354]
- Primary: 15-30%: k=3 + a reference teacher would need a new approval
- Secondary (accepted n=7, median tokens-to-answer=1315, limit 900): **rethink length target**
- Fallback seeds (no clean correct trace; kept a second-pass correct one): [200001]

## Solve rate per arm (Wilson 95%)
- plain: 9/40 rate=0.225 Wilson95=[0.123, 0.375]
- hint: 5/20 rate=0.25 Wilson95=[0.112, 0.469]
- pooled: 14/60 rate=0.233 Wilson95=[0.144, 0.354]

## Tokens
- plain per turn: n=200 median=230.0 p90=983.0 mean=386.8
- plain per trajectory: n=40 median=1852.5 p90=2664.0 mean=1934.1
- plain tokens-to-answer (turns through first CLAIM): n=40 median=1852.5 p90=2664.0 mean=1934.1
- hint per turn: n=99 median=176.0 p90=484.0 mean=245.6
- hint per trajectory: n=20 median=1117.5 p90=1630.0 mean=1215.8
- hint tokens-to-answer (turns through first CLAIM): n=20 median=1117.5 p90=1630.0 mean=1215.8
- pooled per turn: n=299 median=214.0 p90=814.0 mean=340.1
- pooled per trajectory: n=60 median=1603.0 p90=2522.0 mean=1694.6
- pooled tokens-to-answer (turns through first CLAIM): n=60 median=1603.0 p90=2522.0 mean=1694.6

## Second pass
- plain: applies 28/40; full walk 5/28; second_pass 2/28
- hint: applies 13/20; full walk 0/13; second_pass 0/13
- pooled: applies 41/60; full walk 5/41; second_pass 2/41
- among accepted (selected) traces: second_pass 1/7

## Loops and calls
- loop rate: 0/299 turns; 0/60 trajectories with >= 1 looping turn
- calls per solve: n=14 median=13.0 p90=16.0 mean=13.6

## Failure buckets
- counts: {'claim_assembly_wrong_gate': 34, 'distractor': 9, 'success': 14, 'claim_assembly_wrong_circuit': 3}
- watch item, L4-style claim assembly (wrong_circuit with a parseable CLAIM): 37/60

## Latency and errors
- per-turn latency seconds: n=299 median=1.2 p90=4.6 mean=1.9
- rate-limit hits (HTTP 429): 0; stop reason: None; transport errors: 0
- empty-reasoning turns: 0/299

## Spend
- local tally (price list x usage tokens): $0.1261
- sum of per-response usage.cost: $0.1477 over 299 turns
- Spend.total after settlements: $0.1477
- balance before (OpenRouter /credits and /key, 2026-12-05T14:11:58Z): account total_credits=0, total_usage=0; key usage=$0.00, limit=$50, free-tier flag true (balance_before.json)
- balance after: account total_credits=0, total_usage=0 (account counter did not move); key usage=$0.147709, limit_remaining=$49.852 (balance_after.json)
- actual spend = key usage delta = $0.1477 (matches sum of usage.cost $0.1477; the local price-list tally of $0.1261 under-counts by 15%, so use usage.cost). Cap $0.65, guard $0.60.

## Examples
### Solved
seed=200001 hint=False attempt=1 bucket=success kind=success tta=2673 second_pass={'applies': True, 'n_rows': 16, 'rows_covered': 1.0, 'full_walk': True, 'rerefs_after_walk': 13, 'second_pass': True}
  thinking: Let me start with broad probing. | Let me probe specific neurons. L2.6 has fraction>0 0.0 but mean 0.0 — inactive always? Actually fraction 0.20 for L2.6? Let me re-read: means: 0.5 0.1 0.9 0.1 0.1 0.0 0.0 0.0; fractions: 0.25 0.23 0.2 | L2.0 matters. Which L1 feeds L2.0? Probe activations on specific inputs. Let me ablate L1 neurons. | L1.4 ablation gives drop 1.6, same as L2.0. So circuit likely L1.4 -> L2.0 -> y0. Need function. Let's inspect activations of L1.4 and L2.0 on some inputs. One m
  answer: CLAIM
output: y0
components: L1.4, L2.0
function: f2 AND f3
ablation_effect: 1.6
### Failed
seed=200000 hint=False attempt=2 bucket=wrong_circuit kind=claim_assembly_wrong_gate tta=1345 second_pass={'applies': True, 'n_rows': 9, 'rows_covered': 0.111, 'full_walk': False, 'rerefs_after_walk': 0, 'second_pass': False}
  thinking: Let me start exploring. | y0 fires only for 00010000 (f3) among unit vectors. L1 means: L1.5 mean 0.0? interesting. L2.1, L2.6 mean 0.0 (fraction 0). L2.3, L2.7 0.0/0.0? L2.3 mean 0.0 fraction 0.11? hmm.  Let me probe more: ru | We need need discover circuit with limited calls. Need inspect outputs patterns and ablations/patches. We have 20 calls left but only 2 message batches? Can include multiple calls each. Need identify  | L2.5 drives y0. Need L1 components feeding L2.5. Ablate L1 neurons a
  answer: CLAIM
output: y0
components: L1.0, L2.5
function: f3 AND NOT f6
ablation_effect: 1.8
