# FULL@2048 failure buckets: why the FULL multi-turn task scores 1/30

$0 diagnosis, CPU only, no GPU, no new generation. Records: `round2/fullcap/cap2048_20261208/` (commit `e6371479`), the official
`competition/interp_env/eval_interp.py` run, base vs GRPO ckpt-50, seeds 20000–20029, 4 tool rounds + CLAIM, 24 calls, 2,048 new tokens per turn,
T=1.0, effort 0.1, 1 repeat. Script: `round2/fullcap/failure_buckets.py` (re-scores through the official path `eval_metrics.score_records`, and
asserts that its buckets equal the stored `scored.json`). Its full output is in the appendix.

## Answer in brief

- **The step that kills success most is the `function` check** (the claimed boolean function, compared by truth table). It fails in 26/27 parsed
  claims for base and 25/27 for ckpt-50. In **15 of 29 failures per arm, the function is the only failing check**: the components are exactly right,
  no distractor is claimed and the ablation effect reproduces. **No failure has wrong components as its only failing check.**
- Getting the components right is not the bottleneck: `comps_ok` is 16/27 parsed claims in both arms. The effect check is almost free: 27/27 (base)
  and 24/27 (ckpt-50), because the scorer re-runs the ablation of the *claimed* components, and the models copy the drop they saw from their own
  `ablate ... "all"` calls.
- The three truncated episodes per arm are not cap hits and not tool-call-limit hits. In each arm, 2 are `never_left_thinking` (final turn ended
  without EOS while still thinking, at 627 / 505 tokens, consistent with the batch `stop_frac=0.9`) and 1 is `no_claim` (the final message was more
  CALL lines instead of a CLAIM). No `malformed` CLAIM and no `other` (not_reproduced with the circuit right).
- **Partial-credit reward from the scorer's own checks: yes.** See "Partial-credit reward" below.
- **L4 claim assembly vs FULL:** base L4-full is 7/30, cited in `competition/LOCK.md` line 20 and in `round2/PILOT_PREREG_AMENDMENT_20261205T031622Z.md`
  line 5. L4 is a single-turn task: the prompt holds a solver's FULL transcript without its final claim, and the model writes the CLAIM. All 14 L4
  wrong_circuit items have the components right and the function wrong, and every L4 record contains per-input rows that pin down the gate. So
  giving the evidence does not by itself fix the function step.
- **Andrej's intel is confirmed** (section 7): components right 16/30 in both arms; function right base 1/30, ckpt-50 2/30; components right and
  function wrong in 15/30 per arm. These 15 per arm are the DPO-pair candidates (8 seeds in both arms, 22 distinct). They are held-out eval seeds.

## How the scorer decides (competition/interp_env/scorer.py, eval_metrics.py)

CLAIM parsing (`iprotocol.parse_claim`): the last line that is only `CLAIM` starts the block. The lines `components:` and `function:` must both be
present, otherwise there is no claim. `components_list` is the sorted set of `L[12].[0-7]` tokens, and `effect` is the first number on the
`ablation_effect:` line. The `output:` line is parsed but **never scored**.

Success requires all three: (1) claimed components == planted circuit (exact set), (2) claimed function truth-table equivalent to the planted gate
(an unparseable function counts as wrong), (3) the claimed `ablation_effect` reproduces when the scorer re-runs the ablation of the *claimed*
components: `|claimed − actual| <= max(0.25·|actual|, 0.3)` and `actual >= 0.5`.

Buckets, first that applies: `truncated` (no parseable CLAIM; `trunc_kind` = `never_left_thinking` or `no_claim`) → `distractor` (any distractor
component claimed) → `wrong_circuit` (components or function wrong) → `not_reproduced` (circuit right, effect off) → `success`.
`eval_metrics.bucket` adds `malformed` (a CLAIM header was written but does not parse) and renames `not_reproduced` to `other`. The scorer also
stores `partial_L1` = at least one planted component is claimed.

So the scorer's component checks are exactly: parseable CLAIM, distractor, `comps_ok`, `fn_ok`, `reproduced`. Every bucket below is one of those
buckets plus the combination of those booleans that failed.

## 1. Failure-bucket table (scorer buckets, split by the scorer's own component checks)

Scorer buckets (`eval_metrics.bucket`; identical to stored `scored.json`):

| bucket | base | ckpt-50 |
|---|---|---|
| distractor | 1 | 3 |
| success | 1 | 1 |
| truncated | 3 | 3 |
| wrong_circuit | 25 | 23 |

Sub-buckets (bucket, then the failing scorer checks):

| sub-bucket | base | ckpt-50 |
|---|---|---|
| success | 1 | 1 |
| distractor: distractor claimed + components wrong | 0 | 1 |
| distractor: distractor claimed + components wrong + function wrong | 1 | 1 |
| distractor: distractor claimed + components wrong + function wrong + effect not reproduced | 0 | 1 |
| truncated: never_left_thinking | 2 | 2 |
| truncated: no_claim | 1 | 1 |
| wrong_circuit: components wrong + function wrong | 10 | 6 |
| wrong_circuit: components wrong + function wrong + effect not reproduced | 0 | 2 |
| wrong_circuit: function wrong | 15 | 15 |

Reading the sub-buckets:
- `wrong_circuit: function wrong` = components exactly right, no distractor, effect reproduced, **only the function is wrong**: base 15, ckpt-50 15.
- `wrong_circuit: components wrong + function wrong` (+ effect): base 10, ckpt-50 8.
- `distractor`: every distractor episode also has wrong components. One ckpt-50 distractor (20005) has the **function right** (f1 OR f3) but claimed the
  distractor L1.2 plus extras.
- `truncated`: 3 per arm = 2 `never_left_thinking` + 1 `no_claim`. 0 malformed.

## 2. Per-component hit rates

Counts are episodes. "parseable CLAIM" is out of 30; all other rows are out of the parsed claims (27 per arm).

| scorer check | base | ckpt-50 |
|---|---|---|
| parseable CLAIM | 27/30 | 27/30 |
| comps_ok (exact planted set) | 16/27 | 16/27 |
| circuit L1 neuron claimed (any) | 19/27 | 20/27 |
| circuit L2 neuron claimed (any) | 27/27 | 22/27 |
| partial_L1 (scorer: >=1 planted component claimed) | 27/27 | 24/27 |
| no distractor component claimed | 26/27 | 24/27 |
| fn_ok (truth-table equal) | 1/27 | 2/27 |
| function parseable as boolean expr | 22/27 | 25/27 |
| reproduced (effect) | 27/27 | 24/27 |
| output: line equals target (not checked by scorer) | 27/27 | 27/27 |

Component-set relation of the parsed claims (descriptive split of `comps_ok`):

| relation | base | ckpt-50 |
|---|---|---|
| exact | 16 | 16 |
| missing only (L1 missing) | 2 | 3 |
| no claim | 3 | 3 |
| substituted L1 | 6 | 1 |
| substituted L1+L2 | 0 | 2 |
| substituted L1+L2 + distractor claimed | 0 | 1 |
| substituted L2 | 0 | 1 |
| substituted L2 + distractor claimed | 0 | 1 |
| superset (extras) | 2 | 1 |
| superset (extras) + distractor claimed | 1 | 1 |

Where the components are wrong, the L1 neuron of the circuit is the weaker spot. The circuit's L2 neuron appears in 27/27 base claims and 22/27
ckpt-50 claims, but the circuit's L1 neuron in only 19/27 and 20/27. Parsed claims with the circuit's L1 neuron missing or replaced: base 8
(6 substituted L1 + 2 L1 missing), ckpt-50 7 (3 L1 missing + 1 substituted L1 + 3 substituted L1+L2, one of them with a distractor).

## 3. Which single step kills success most

For each of the 29 failed episodes per arm, the set of scorer checks that fail:

| failing checks | base | ckpt-50 |
|---|---|---|
| multiple failing checks: components wrong + distractor claimed | 0 | 1 |
| multiple failing checks: components wrong + function wrong | 10 | 6 |
| multiple failing checks: components wrong + function wrong + distractor claimed | 1 | 1 |
| multiple failing checks: components wrong + function wrong + distractor claimed + effect not reproduced | 0 | 1 |
| multiple failing checks: components wrong + function wrong + effect not reproduced | 0 | 2 |
| no parseable CLAIM | 3 | 3 |
| sole failing check: function wrong | 15 | 15 |

- **Function: 15/29 failures per arm would become successes if only the function were fixed.** No other single check is ever the only failure
  (components 0, distractor 0, effect 0).
- Function is among the failing checks in 26/29 (base) and 25/29 (ckpt-50) failures.
- No parseable CLAIM: 3/29 per arm.
- The function errors are mostly not format errors. Unparseable prose ("not determinable from the available probes"): base 5, ckpt-50 2 of the parsed
  claims. Wrong but parseable: single-feature claims (base 5, ckpt-50 11), other two-feature gates (base 11, ckpt-50 9), other boolean functions with 3+
  features (base 5, ckpt-50 3). ckpt-50 wrote 3 AND_NOT targets as plain AND with both planted features (20000 `f4 AND f5` for `f5 AND NOT f4`,
  20003, 20006). Both arms' only successes are OR gates.
- Why the function fails: the models mostly use all-input summary calls (ablate/read_activations/run with `"inputs": "all"`), which give means and
  firing rates but not which features drive the circuit neuron. Per-input rows of the circuit neuron (or its L2 relay, which fires on exactly the same
  inputs) were seen in only 7/30 episodes per arm.

Per-input evidence of the circuit in the tool results, by outcome (two-feature gates consistent with the rows the agent saw):
- base: episodes with >=1 per-input read_activations call: 7/30; not success & no per-input rows of circuit: 23; not success & rows identify gate uniquely: 1; not success & rows leave >=2 gates: 5; success & rows identify gate uniquely: 1
- ckpt-50: episodes with >=1 per-input read_activations call: 7/30; not success & no per-input rows of circuit: 23; not success & rows identify gate uniquely: 1; not success & rows leave >=2 gates: 5; success & rows identify gate uniquely: 1

The one success per arm is an episode where the seen rows pin down the gate. The reverse does not hold: base 20021 had rows that pin down the gate and still
claimed `f0 AND NOT f1 AND NOT f2 AND NOT f3` (and ckpt-50 20005 had the function right but claimed a distractor). Evidence helps but is not sufficient.

## 4. Tool-call usage

| stat | base | ckpt-50 |
|---|---|---|
| calls_used_mean | 11.67 | 10.23 |
| median | 11.5 | 10.0 |
| min | 6 | 5 |
| max | 19 | 18 |
| hit_24_call_limit | 0 | 0 |
| rejected_calls | 0 | 0 |
| tool_mix | {'run': 33, 'read_activations': 67, 'ablate': 249, 'steer': 1} | {'run': 35, 'read_activations': 68, 'ablate': 204} |
| per_input_calls | 11 | 13 |
| total_calls | 350 | 307 |
| episodes_with_any_per_input_call | 10 | 9 |
| episodes_claiming_before_round_4 | 0 | 1 |

- base mean calls by bucket: {'distractor': {'n': 1, 'mean_calls': 6}, 'success': {'n': 1, 'mean_calls': 13}, 'truncated': {'n': 3, 'mean_calls': 9.67}, 'wrong_circuit': {'n': 25, 'mean_calls': 12.08}}
- ckpt-50 mean calls by bucket: {'distractor': {'n': 3, 'mean_calls': 9}, 'success': {'n': 1, 'mean_calls': 8}, 'truncated': {'n': 3, 'mean_calls': 7.67}, 'wrong_circuit': {'n': 23, 'mean_calls': 10.83}}

- Nobody hit the 24-call limit (max 19 base, 18 ckpt-50), and no call was rejected. **Running out of tool calls is not a failure mode here.**
- Tool mix is dominated by `ablate` with `"inputs": "all"` (base 249/350 calls, ckpt-50 204/307). Per-input calls (input lists or patch): base 11, ckpt-50 13.
  `patch` was never used.
- All episodes used the final round 4 for the claim except ckpt-50 20016, which claimed at round 3 (wrong_circuit).

Unfinished turns (no EOS) by turn index:
- base turn index 0: 30 rows, unfinished 3 [(20014, 149, 'wrong_circuit'), (20015, 149, 'wrong_circuit'), (20019, 149, 'wrong_circuit')]; max tokens among finished rows 149
- base turn index 1: 30 rows, unfinished 3 [(20007, 197, 'wrong_circuit'), (20012, 197, 'truncated'), (20020, 197, 'truncated')]; max tokens among finished rows 197
- base turn index 2: 30 rows, unfinished 3 [(20001, 203, 'distractor'), (20008, 203, 'wrong_circuit'), (20013, 203, 'wrong_circuit')]; max tokens among finished rows 203
- base turn index 3: 30 rows, unfinished 2 [(20015, 291, 'wrong_circuit'), (20027, 291, 'wrong_circuit')]; max tokens among finished rows 335
- base turn index 4: 30 rows, unfinished 2 [(20011, 627, 'truncated'), (20020, 627, 'truncated')]; max tokens among finished rows 762
- ckpt-50 turn index 0: 30 rows, unfinished 3 [(20011, 136, 'truncated'), (20019, 136, 'wrong_circuit'), (20020, 136, 'wrong_circuit')]; max tokens among finished rows 136
- ckpt-50 turn index 1: 30 rows, unfinished 3 [(20014, 171, 'wrong_circuit'), (20015, 171, 'wrong_circuit'), (20018, 171, 'wrong_circuit')]; max tokens among finished rows 171
- ckpt-50 turn index 2: 30 rows, unfinished 3 [(20008, 131, 'wrong_circuit'), (20022, 131, 'wrong_circuit'), (20026, 131, 'truncated')]; max tokens among finished rows 131
- ckpt-50 turn index 3: 30 rows, unfinished 2 [(20003, 419, 'wrong_circuit'), (20010, 419, 'wrong_circuit')]; max tokens among finished rows 419
- ckpt-50 turn index 4: 29 rows, unfinished 2 [(20026, 505, 'truncated'), (20028, 505, 'truncated')]; max tokens among finished rows 505

In each arm, the 2 `never_left_thinking` episodes have an unfinished **final** turn (final answer empty, still inside thinking). At every turn index the
2–3 unfinished rows stop at exactly the same token count (e.g. 149 / 197 / 203 / 627 base), and that count is the same as the longest finished row at that
index, or below it (base index 3: 291 vs 335; base index 4: 627 vs 762; chunking can give different batches). That pattern fits the batch-level
`stop_frac=0.9`, which stops the whole batch once 90% of rows have emitted EOS. It does not fit the 2,048 cap (largest turn 762 / 505). So `stop_frac`
plausibly costs 2 claims per arm. This is inferred from the records; the harness does not log why a turn stopped.

## 5. Partial-credit reward: can it be defined exactly from the scorer's component checks?

**Yes.** For every parsed claim, the scorer already computes the booleans `comps_ok`, `fn_ok`, `distractor` and `reproduced`, and whether a claim was
parsed at all. A shaped reward can be a fixed function of those booleans only. Nothing outside the scorer is needed, and the judged metric stays the
scorer's binary success.

Caveat: use `reproduced` only when the components are right. The scorer checks the ablation of the *claimed* components, so a wrong circuit can still
"reproduce". It did in most wrong-component claims. A plain mean of the four booleans would therefore pay out for wrong circuits (it gives 3/4 to 15/30
episodes in each arm). One definition built only from the scorer booleans:

```
if no parseable CLAIM:                                   r = 0
else:
    c = comps_ok and not distractor
    f = fn_ok    and not distractor
    e = reproduced and comps_ok and not distractor
    r = (c + f + e) / 3          # r = 1  <=>  scorer success
```

Distribution on these records: base 0 → 14, 2/3 → 15, 1 → 1; ckpt-50 0 → 14, 2/3 → 15, 1 → 1. The 2/3 level is "components right, function wrong".
That gives GRPO a gradient for the component step, which is already mostly solved (16/27), but the function step stays binary within it: a wrong
function and a prose function both score the same. The scorer has no graded function credit. A truth-table-agreement score would be a new check, not
one of the scorer's, so I do not propose it as "from the scorer".

## 6. How L4 claim assembly relates to FULL

- **Record found.** Base L4-full = 7/30 at a 2,048 cap, greedy, base only: `competition/LOCK.md` line 20 ("2048-cap ladder (context only) ... L4-full
  7/30") and `round2/PILOT_PREREG_AMENDMENT_20261205T031622Z.md` line 5 ("L4 finished 21/30 but only 7 were correct (14 wrong_circuit)"). The raw table is
  outside this repo, at `/workspace/halo-staging/proof/real/ladder/LADDER2048_TABLE.txt` (sha256 d4970e77…313f), with per-item rows in
  `LADDER2048_SCORES.json` (sha256 c1d7c4c8…744c).
- **What L4 is** (`ladder/build_ladder.py` line 4 in halo-staging: "L4 raw solver transcript minus the final claim -> CLAIM"). It is a **single-turn**
  prompt that contains a scripted solver's FULL investigation (the same 4-round / 24-call tool protocol) with the final claim removed. The model writes
  only the CLAIM. FULL is the multi-turn task where the model runs the investigation itself.
- **Same targets:** all 30 L4 items have the same planted circuit (output, components, function, gate, features, distractor) as `toy.make_target(seed)`.
  L4 seeds are 20000–20030 except 20024, so 29 overlap with FULL 20000–20029.
- **Same scorer, same kill step.** L4 buckets: truncated 9, wrong_circuit 14, success 7. **All 14 wrong_circuit items have `comps_ok=True`,
  `fn_ok=False`, `reproduced=True`.** Every L4 record contains per-input rows of the circuit that pin down the two-feature gate (30/30). So on L4, where
  the evidence is supplied and truncation is the other loss (9/30, greedy at 2,048), the failures among finished answers are all function assembly.
- **FULL adds two losses on top:** (a) the model has to collect the per-input evidence itself and mostly does not (23/30 episodes per arm saw no per-input
  row of the circuit); (b) component errors appear (11 wrong-component claims in base, 11 in ckpt-50, including distractors). There is less truncation
  (3/30) because the per-turn generations are short.
- Caveats: different decoding (L4 greedy T=0, no stop_frac; FULL T=1.0, stop_frac 0.9) and a single pass each. The per-seed table is in the appendix.

## 7. Check of Andrej's intel (verified against the scorer) and DPO-pair candidates

Intel checked: `/workspace/halo-intel/INTEL_AND_CREDITS.md`, Part 0. It says: "Components right: 16/30 in both arms. Function right: base 1/30,
ckpt-50 2/30. In 15 of the 16 episodes where the circuit's components were right, the boolean function over input features was wrong."

**Verdict: confirmed, with exact counts from the scorer's own booleans.**

| claim in intel | base | ckpt-50 | verdict |
|---|---|---|---|
| components right (`comps_ok`) | 16/30 | 16/30 | confirmed |
| function right (`fn_ok`) | 1/30 | 2/30 | confirmed |
| components right AND function wrong (DPO-pair candidates) | **15** | **15** | confirmed |
| of the 16 components-right episodes, function wrong | 15/16 | 15/16 | confirmed |
| example: GT `f5 AND NOT f4`, claimed `f4 AND f5` | no (base 20000 claimed `f2 AND f3`, and its components were wrong) | yes (ckpt-50 20000, components right) | confirmed for ckpt-50 only |
| example: GT `f2 AND f5`, claimed `f3` | yes (base 20004) | no (ckpt-50 20004 claimed `f2 AND f3`, components wrong) | confirmed for base only |

One nuance: ckpt-50 has 2 function-right claims, but one of them (20005) is a `distractor` episode with wrong components. So "function right" is 2/30,
while success is 1/30.

### Confusion patterns and per-seed claims
| pattern | base DPO cand. | base all parsed | ckpt-50 DPO cand. | ckpt-50 all parsed |
|---|---|---|---|---|
| correct | 0 | 1 | 0 | 2 |
| dropped NOT (AND of both planted features) | 0 | 0 | 3 | 3 |
| negated single feature, not planted | 0 | 0 | 0 | 1 |
| no claim | 0 | 3 | 0 | 3 |
| other boolean (3+ features / mixed operators) | 2 | 5 | 0 | 3 |
| prose / unparseable | 1 | 5 | 1 | 2 |
| single feature, not planted | 3 | 3 | 4 | 5 |
| single feature, one of the planted two | 2 | 2 | 3 | 5 |
| two-feature gate, 0/2 planted features, different gate type | 1 | 4 | 2 | 3 |
| two-feature gate, 0/2 planted features, same gate type | 1 | 1 | 1 | 1 |
| two-feature gate, 1/2 planted features, different gate type | 1 | 2 | 0 | 0 |
| two-feature gate, 1/2 planted features, same gate type | 4 | 4 | 1 | 2 |

| seed | planted function | base claim | base pattern | base DPO cand. | ckpt-50 claim | ckpt-50 pattern | ckpt-50 DPO cand. |
|---|---|---|---|---|---|---|---|
| 20000 | f5 AND NOT f4 | 'f2 AND f3' | two-feature gate, 0/2 planted features, different gate type |  | 'f4 AND f5' | dropped NOT (AND of both planted features) | yes |
| 20001 | f0 AND f4 | 'f0 AND f1 AND f2 AND f3 AND f4 AND f5 AND f6…' | other boolean (3+ features / mixed operators) |  | 'f3' | single feature, not planted | yes |
| 20002 | f6 OR f3 | 'f0 OR f1 OR f2 OR f4 OR f5 OR f6 OR f7' | other boolean (3+ features / mixed operators) | yes | 'f0 OR f1' | two-feature gate, 0/2 planted features, same gate type | yes |
| 20003 | f2 AND NOT f3 | 'f2 AND f4' | two-feature gate, 1/2 planted features, different gate type | yes | 'f2 AND f3' | dropped NOT (AND of both planted features) | yes |
| 20004 | f2 AND f5 | 'f3' | single feature, not planted | yes | 'f2 AND f3' | two-feature gate, 1/2 planted features, same gate type |  |
| 20005 | f1 OR f3 | 'f0 OR f1' | two-feature gate, 1/2 planted features, same gate type | yes | 'f1 OR f3' | correct |  |
| 20006 | f7 AND NOT f1 | 'f7' | single feature, one of the planted two | yes | 'f7 AND f1' | dropped NOT (AND of both planted features) | yes |
| 20007 | f6 AND f3 | 'f5 AND NOT f2' | two-feature gate, 0/2 planted features, different gate type |  | '(f6 AND f7) OR f3' | other boolean (3+ features / mixed operators) |  |
| 20008 | f7 OR f1 | 'f1 OR f2 OR f4 OR f5 OR f6 OR f7' | other boolean (3+ features / mixed operators) |  | 'NOT f3' | negated single feature, not planted |  |
| 20009 | f0 AND NOT f2 | 'not determinable from the available probes (…' | prose / unparseable | yes | 'f0 AND f1 AND f2' | other boolean (3+ features / mixed operators) |  |
| 20010 | f5 AND f6 | 'f1 AND NOT f0' | two-feature gate, 0/2 planted features, different gate type | yes | 'f1' | single feature, not planted | yes |
| 20011 | f3 OR f0 | - | no claim |  | - | no claim |  |
| 20012 | f4 AND NOT f0 | - | no claim |  | 'f6 AND f7' | two-feature gate, 0/2 planted features, different gate type | yes |
| 20013 | f6 AND f3 | 'OR of f0..f7' | prose / unparseable |  | 'f2' | single feature, not planted |  |
| 20014 | f4 OR f6 | 'f6 OR f7' | two-feature gate, 1/2 planted features, same gate type | yes | 'f6' | single feature, one of the planted two | yes |
| 20015 | f4 AND NOT f0 | 'f2' | single feature, not planted | yes | 'f2' | single feature, not planted | yes |
| 20016 | f3 AND f2 | 'f0 AND f5' | two-feature gate, 0/2 planted features, same gate type | yes | 'f3' | single feature, one of the planted two |  |
| 20017 | f3 OR f1 | 'f1 OR f3' | correct |  | 'f3' | single feature, one of the planted two | yes |
| 20018 | f3 AND NOT f0 | 'undetermined from limited probes (best-effor…' | prose / unparseable |  | 'f4 AND f5' | two-feature gate, 0/2 planted features, different gate type | yes |
| 20019 | f7 AND f0 | 'NOT DETERMINED (feature-level function not i…' | prose / unparseable |  | 'f1 OR f3' | two-feature gate, 0/2 planted features, different gate type |  |
| 20020 | f2 OR f6 | - | no claim |  | 'f0' | single feature, not planted | yes |
| 20021 | f0 AND NOT f1 | 'f0 AND NOT f1 AND NOT f2 AND NOT f3' | other boolean (3+ features / mixed operators) | yes | 'f0' | single feature, one of the planted two | yes |
| 20022 | f7 AND f3 | 'f5' | single feature, not planted | yes | 'f7' | single feature, one of the planted two |  |
| 20023 | f3 OR f6 | 'f0 AND f1' | two-feature gate, 0/2 planted features, different gate type |  | 'f3 OR f6' | correct |  |
| 20024 | f0 AND NOT f7 | 'f3 AND f4 AND f5' | other boolean (3+ features / mixed operators) |  | 'f0 AND f1 AND f2 AND f3 AND f4 AND f5 AND f6…' | other boolean (3+ features / mixed operators) |  |
| 20025 | f6 AND f3 | 'not determinable from available probes' | prose / unparseable |  | 'unknown exact feature boolean (circuit ident…' | prose / unparseable | yes |
| 20026 | f1 OR f2 | 'f1' | single feature, one of the planted two | yes | - | no claim |  |
| 20027 | f3 AND NOT f7 | 'f4 OR f7' | two-feature gate, 1/2 planted features, different gate type |  | 'not identifiable from the available measurem…' | prose / unparseable |  |
| 20028 | f2 AND f1 | 'f0 AND f1' | two-feature gate, 1/2 planted features, same gate type | yes | - | no claim |  |
| 20029 | f7 OR f1 | 'f0 OR f1' | two-feature gate, 1/2 planted features, same gate type | yes | 'f0 OR f7' | two-feature gate, 1/2 planted features, same gate type | yes |

DPO-pair candidates: base 15, ckpt-50 15, both arms 8 [20002, 20003, 20006, 20010, 20014, 20015, 20021, 20029], union 22

Reading the patterns (DPO candidates = components right, function wrong):
- **Wrong features are the dominant pattern, not operator mixups.** Of the 15 candidates per arm, the claim names both planted features in only 0 (base)
  and 3 (ckpt-50, all "dropped NOT"). The rest name one planted feature or none, or are not a two-feature gate at all.
- **Dropped NOT:** ckpt-50 only, 3 candidates (20000 `f5 AND NOT f4` → `f4 AND f5`; 20003 `f2 AND NOT f3` → `f2 AND f3`; 20006 `f7 AND NOT f1` → `f7 AND f1`).
  Base 0.
- **Swapped AND_NOT operands** (`fa AND NOT fb` claimed as `fb AND NOT fa`): 0 in both arms.
- **AND/OR/AND_NOT mixups with the same two features:** 0 beyond the dropped-NOT cases. The other gate-type changes also change the features.
- **Single-feature claims:** base 5 candidates (2 name a planted feature, 3 do not); ckpt-50 7 (3 planted, 4 not).
- **Prose instead of a function** ("not determinable from the available probes"): 1 candidate per arm.
- Both arms' only successes are OR gates. No AND or AND_NOT target was solved by either arm.

**DPO-pair candidates** (chosen = planted function, rejected = the model's function, same prefix and same components):
- base 15, ckpt-50 15, **8 seeds in both arms** (20002, 20003, 20006, 20010, 20014, 20015, 20021, 20029), **22 distinct seeds** in the union.
- Caveat: all of these are held-out seeds 20000–20029, the FULL eval targets. Using them as training pairs would leak the eval set, so pairs for
  training would have to come from train seeds (100000+). This is a count only; no pairs were built and nothing was run.

## Appendix: full script output (`python3 round2/fullcap/failure_buckets.py`)

```text
## Source files (sha256)
- `round2/fullcap/cap2048_20261208/base/records.json` 5584bfa4c306dca882bb6e1ea81f74dbb3a6c44c6e44db83c9904058cc17115c
- `round2/fullcap/cap2048_20261208/base/scored.json` 2bd9f070c9584ed5f92e2c3df56b9e138391784e011f4b2a0c5bd4c4dfd23972
- `round2/fullcap/cap2048_20261208/trained/records.json` 4c8ad4f879a87f0342c877cd6fd01524737b0e77fdaf6051531e7fe25eb3f7e4
- `round2/fullcap/cap2048_20261208/trained/scored.json` cf1e8bcead0c4664ad91cee4d9ad154bb4a56a89b95daa9dda3641a487c60b2a
- `competition/interp_env/scorer.py` 4d4b77cac24aff65d7443c8f42962cb163e8cb6d624d56887fd72ca2ae60a577
- `competition/interp_env/eval_metrics.py` f067573e85fbc187b015787e5f42f3ea6be9eb9d1d241230a3eb872d9fee45be
- `competition/interp_env/iprotocol.py` e2fcdc15905c731db9e0e571d135156036b16a082796cabc58da7374d50c182f
- `competition/interp_env/loop.py` 8553b7ccce7963f865d97233748d90dd02c9f50b4dbbbd191c4134e76e096e2c

## Scorer buckets (eval_metrics.bucket, reproduces stored scored.json)
| bucket | base | ckpt-50 |
|---|---|---|
| distractor | 1 | 3 |
| success | 1 | 1 |
| truncated | 3 | 3 |
| wrong_circuit | 25 | 23 |

## Sub-buckets: bucket + failing scorer checks
| sub-bucket | base | ckpt-50 |
|---|---|---|
| success | 1 | 1 |
| distractor: distractor claimed + components wrong | 0 | 1 |
| distractor: distractor claimed + components wrong + function wrong | 1 | 1 |
| distractor: distractor claimed + components wrong + function wrong + effect not reproduced | 0 | 1 |
| truncated: never_left_thinking | 2 | 2 |
| truncated: no_claim | 1 | 1 |
| wrong_circuit: components wrong + function wrong | 10 | 6 |
| wrong_circuit: components wrong + function wrong + effect not reproduced | 0 | 2 |
| wrong_circuit: function wrong | 15 | 15 |

## Per-component hit rates (count of episodes; denominator 30, and among parsed claims)
| scorer check | base | ckpt-50 |
|---|---|---|
| parseable CLAIM | 27/30 | 27/30 |
| comps_ok (exact planted set) | 16/27 | 16/27 |
| circuit L1 neuron claimed (any) | 19/27 | 20/27 |
| circuit L2 neuron claimed (any) | 27/27 | 22/27 |
| partial_L1 (scorer: >=1 planted component claimed) | 27/27 | 24/27 |
| no distractor component claimed | 26/27 | 24/27 |
| fn_ok (truth-table equal) | 1/27 | 2/27 |
| function parseable as boolean expr | 22/27 | 25/27 |
| reproduced (effect) | 27/27 | 24/27 |
| output: line equals target (not checked by scorer) | 27/27 | 27/27 |

## Component-set relation of parsed claims
| relation | base | ckpt-50 |
|---|---|---|
| exact | 16 | 16 |
| missing only (L1 missing) | 2 | 3 |
| no claim | 3 | 3 |
| substituted L1 | 6 | 1 |
| substituted L1+L2 | 0 | 2 |
| substituted L1+L2 + distractor claimed | 0 | 1 |
| substituted L2 | 0 | 1 |
| substituted L2 + distractor claimed | 0 | 1 |
| superset (extras) | 2 | 1 |
| superset (extras) + distractor claimed | 1 | 1 |

## Counterfactual over failures: which scorer checks fail
| failing checks | base | ckpt-50 |
|---|---|---|
| multiple failing checks: components wrong + distractor claimed | 0 | 1 |
| multiple failing checks: components wrong + function wrong | 10 | 6 |
| multiple failing checks: components wrong + function wrong + distractor claimed | 1 | 1 |
| multiple failing checks: components wrong + function wrong + distractor claimed + effect not reproduced | 0 | 1 |
| multiple failing checks: components wrong + function wrong + effect not reproduced | 0 | 2 |
| no parseable CLAIM | 3 | 3 |
| sole failing check: function wrong | 15 | 15 |

## Claimed-function form (descriptive) x per-input evidence of the circuit seen by the agent

base:
| bucket | function form | evidence | n |
|---|---|---|---|
| wrong_circuit | function wrong: two-feature gate | no per-input rows of circuit | 9 |
| wrong_circuit | function unparseable (prose) | no per-input rows of circuit | 5 |
| wrong_circuit | function wrong: single feature | no per-input rows of circuit | 4 |
| wrong_circuit | function wrong: other boolean | no per-input rows of circuit | 3 |
| wrong_circuit | function wrong: two-feature gate | rows leave >=2 gates | 2 |
| truncated | no claim | rows leave >=2 gates | 2 |
| distractor | function wrong: other boolean | no per-input rows of circuit | 1 |
| truncated | no claim | no per-input rows of circuit | 1 |
| success | function correct | rows identify gate uniquely | 1 |
| wrong_circuit | function wrong: other boolean | rows identify gate uniquely | 1 |
| wrong_circuit | function wrong: single feature | rows leave >=2 gates | 1 |

ckpt-50:
| bucket | function form | evidence | n |
|---|---|---|---|
| wrong_circuit | function wrong: two-feature gate | no per-input rows of circuit | 8 |
| wrong_circuit | function wrong: single feature | no per-input rows of circuit | 8 |
| wrong_circuit | function wrong: other boolean | no per-input rows of circuit | 2 |
| truncated | no claim | no per-input rows of circuit | 2 |
| wrong_circuit | function wrong: single feature | rows leave >=2 gates | 2 |
| wrong_circuit | function unparseable (prose) | no per-input rows of circuit | 2 |
| distractor | function correct | rows identify gate uniquely | 1 |
| wrong_circuit | function wrong: two-feature gate | rows leave >=2 gates | 1 |
| distractor | function wrong: single feature | rows leave >=2 gates | 1 |
| success | function correct | rows identify gate uniquely | 1 |
| distractor | function wrong: other boolean | no per-input rows of circuit | 1 |
| truncated | no claim | rows leave >=2 gates | 1 |

## Function confusion patterns (truth-table based) and DPO-pair candidates (comps_ok and function wrong)
| pattern | base DPO cand. | base all parsed | ckpt-50 DPO cand. | ckpt-50 all parsed |
|---|---|---|---|---|
| correct | 0 | 1 | 0 | 2 |
| dropped NOT (AND of both planted features) | 0 | 0 | 3 | 3 |
| negated single feature, not planted | 0 | 0 | 0 | 1 |
| no claim | 0 | 3 | 0 | 3 |
| other boolean (3+ features / mixed operators) | 2 | 5 | 0 | 3 |
| prose / unparseable | 1 | 5 | 1 | 2 |
| single feature, not planted | 3 | 3 | 4 | 5 |
| single feature, one of the planted two | 2 | 2 | 3 | 5 |
| two-feature gate, 0/2 planted features, different gate type | 1 | 4 | 2 | 3 |
| two-feature gate, 0/2 planted features, same gate type | 1 | 1 | 1 | 1 |
| two-feature gate, 1/2 planted features, different gate type | 1 | 2 | 0 | 0 |
| two-feature gate, 1/2 planted features, same gate type | 4 | 4 | 1 | 2 |

| seed | planted function | base claim | base pattern | base DPO cand. | ckpt-50 claim | ckpt-50 pattern | ckpt-50 DPO cand. |
|---|---|---|---|---|---|---|---|
| 20000 | f5 AND NOT f4 | 'f2 AND f3' | two-feature gate, 0/2 planted features, different gate type |  | 'f4 AND f5' | dropped NOT (AND of both planted features) | yes |
| 20001 | f0 AND f4 | 'f0 AND f1 AND f2 AND f3 AND f4 AND f5 AND f6…' | other boolean (3+ features / mixed operators) |  | 'f3' | single feature, not planted | yes |
| 20002 | f6 OR f3 | 'f0 OR f1 OR f2 OR f4 OR f5 OR f6 OR f7' | other boolean (3+ features / mixed operators) | yes | 'f0 OR f1' | two-feature gate, 0/2 planted features, same gate type | yes |
| 20003 | f2 AND NOT f3 | 'f2 AND f4' | two-feature gate, 1/2 planted features, different gate type | yes | 'f2 AND f3' | dropped NOT (AND of both planted features) | yes |
| 20004 | f2 AND f5 | 'f3' | single feature, not planted | yes | 'f2 AND f3' | two-feature gate, 1/2 planted features, same gate type |  |
| 20005 | f1 OR f3 | 'f0 OR f1' | two-feature gate, 1/2 planted features, same gate type | yes | 'f1 OR f3' | correct |  |
| 20006 | f7 AND NOT f1 | 'f7' | single feature, one of the planted two | yes | 'f7 AND f1' | dropped NOT (AND of both planted features) | yes |
| 20007 | f6 AND f3 | 'f5 AND NOT f2' | two-feature gate, 0/2 planted features, different gate type |  | '(f6 AND f7) OR f3' | other boolean (3+ features / mixed operators) |  |
| 20008 | f7 OR f1 | 'f1 OR f2 OR f4 OR f5 OR f6 OR f7' | other boolean (3+ features / mixed operators) |  | 'NOT f3' | negated single feature, not planted |  |
| 20009 | f0 AND NOT f2 | 'not determinable from the available probes (…' | prose / unparseable | yes | 'f0 AND f1 AND f2' | other boolean (3+ features / mixed operators) |  |
| 20010 | f5 AND f6 | 'f1 AND NOT f0' | two-feature gate, 0/2 planted features, different gate type | yes | 'f1' | single feature, not planted | yes |
| 20011 | f3 OR f0 | - | no claim |  | - | no claim |  |
| 20012 | f4 AND NOT f0 | - | no claim |  | 'f6 AND f7' | two-feature gate, 0/2 planted features, different gate type | yes |
| 20013 | f6 AND f3 | 'OR of f0..f7' | prose / unparseable |  | 'f2' | single feature, not planted |  |
| 20014 | f4 OR f6 | 'f6 OR f7' | two-feature gate, 1/2 planted features, same gate type | yes | 'f6' | single feature, one of the planted two | yes |
| 20015 | f4 AND NOT f0 | 'f2' | single feature, not planted | yes | 'f2' | single feature, not planted | yes |
| 20016 | f3 AND f2 | 'f0 AND f5' | two-feature gate, 0/2 planted features, same gate type | yes | 'f3' | single feature, one of the planted two |  |
| 20017 | f3 OR f1 | 'f1 OR f3' | correct |  | 'f3' | single feature, one of the planted two | yes |
| 20018 | f3 AND NOT f0 | 'undetermined from limited probes (best-effor…' | prose / unparseable |  | 'f4 AND f5' | two-feature gate, 0/2 planted features, different gate type | yes |
| 20019 | f7 AND f0 | 'NOT DETERMINED (feature-level function not i…' | prose / unparseable |  | 'f1 OR f3' | two-feature gate, 0/2 planted features, different gate type |  |
| 20020 | f2 OR f6 | - | no claim |  | 'f0' | single feature, not planted | yes |
| 20021 | f0 AND NOT f1 | 'f0 AND NOT f1 AND NOT f2 AND NOT f3' | other boolean (3+ features / mixed operators) | yes | 'f0' | single feature, one of the planted two | yes |
| 20022 | f7 AND f3 | 'f5' | single feature, not planted | yes | 'f7' | single feature, one of the planted two |  |
| 20023 | f3 OR f6 | 'f0 AND f1' | two-feature gate, 0/2 planted features, different gate type |  | 'f3 OR f6' | correct |  |
| 20024 | f0 AND NOT f7 | 'f3 AND f4 AND f5' | other boolean (3+ features / mixed operators) |  | 'f0 AND f1 AND f2 AND f3 AND f4 AND f5 AND f6…' | other boolean (3+ features / mixed operators) |  |
| 20025 | f6 AND f3 | 'not determinable from available probes' | prose / unparseable |  | 'unknown exact feature boolean (circuit ident…' | prose / unparseable | yes |
| 20026 | f1 OR f2 | 'f1' | single feature, one of the planted two | yes | - | no claim |  |
| 20027 | f3 AND NOT f7 | 'f4 OR f7' | two-feature gate, 1/2 planted features, different gate type |  | 'not identifiable from the available measurem…' | prose / unparseable |  |
| 20028 | f2 AND f1 | 'f0 AND f1' | two-feature gate, 1/2 planted features, same gate type | yes | - | no claim |  |
| 20029 | f7 OR f1 | 'f0 OR f1' | two-feature gate, 1/2 planted features, same gate type | yes | 'f0 OR f7' | two-feature gate, 1/2 planted features, same gate type | yes |

DPO-pair candidates: base 15, ckpt-50 15, both arms 8 [20002, 20003, 20006, 20010, 20014, 20015, 20021, 20029], union 22

## Tool-call usage
| stat | base | ckpt-50 |
|---|---|---|
| calls_used_mean | 11.67 | 10.23 |
| median | 11.5 | 10.0 |
| min | 6 | 5 |
| max | 19 | 18 |
| hit_24_call_limit | 0 | 0 |
| rejected_calls | 0 | 0 |
| tool_mix | {'run': 33, 'read_activations': 67, 'ablate': 249, 'steer': 1} | {'run': 35, 'read_activations': 68, 'ablate': 204} |
| per_input_calls | 11 | 13 |
| total_calls | 350 | 307 |
| episodes_with_any_per_input_call | 10 | 9 |
| episodes_claiming_before_round_4 | 0 | 1 |
- base mean calls by bucket: {'distractor': {'n': 1, 'mean_calls': 6}, 'success': {'n': 1, 'mean_calls': 13}, 'truncated': {'n': 3, 'mean_calls': 9.67}, 'wrong_circuit': {'n': 25, 'mean_calls': 12.08}}
- ckpt-50 mean calls by bucket: {'distractor': {'n': 3, 'mean_calls': 9}, 'success': {'n': 1, 'mean_calls': 8}, 'truncated': {'n': 3, 'mean_calls': 7.67}, 'wrong_circuit': {'n': 23, 'mean_calls': 10.83}}

## Per-episode

base:
| seed | gate | bucket | sub-bucket | comp relation | claimed function | fn form | claimed/actual effect | calls | circuit rows seen | evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| 20000 | AND_NOT | wrong_circuit | wrong_circuit: components wrong + function wrong | substituted L1 | 'f2 AND f3' | function wrong: two-feature gate | 1.5/1.471 | 12 | 0 | no per-input rows of circuit |
| 20001 | AND | distractor | distractor: distractor claimed + components wrong + function wrong | superset (extras) + distractor claimed | 'f0 AND f1 AND f2 AND f3 AND f4 AND f5 AND f6 AN | function wrong: other boolean | 1.2/1.234 | 6 | 0 | no per-input rows of circuit |
| 20002 | OR | wrong_circuit | wrong_circuit: function wrong | exact | 'f0 OR f1 OR f2 OR f4 OR f5 OR f6 OR f7' | function wrong: other boolean | 5.3/5.257 | 12 | 0 | no per-input rows of circuit |
| 20003 | AND_NOT | wrong_circuit | wrong_circuit: function wrong | exact | 'f2 AND f4' | function wrong: two-feature gate | 1.0/1.01 | 14 | 0 | no per-input rows of circuit |
| 20004 | AND | wrong_circuit | wrong_circuit: function wrong | exact | 'f3' | function wrong: single feature | 1.2/1.231 | 12 | 0 | no per-input rows of circuit |
| 20005 | OR | wrong_circuit | wrong_circuit: function wrong | exact | 'f0 OR f1' | function wrong: two-feature gate | 5.8/5.761 | 10 | 0 | no per-input rows of circuit |
| 20006 | AND_NOT | wrong_circuit | wrong_circuit: function wrong | exact | 'f7' | function wrong: single feature | 1.7/1.692 | 13 | 0 | no per-input rows of circuit |
| 20007 | AND | wrong_circuit | wrong_circuit: components wrong + function wrong | substituted L1 | 'f5 AND NOT f2' | function wrong: two-feature gate | 1.3/1.476 | 10 | 0 | no per-input rows of circuit |
| 20008 | OR | wrong_circuit | wrong_circuit: components wrong + function wrong | superset (extras) | 'f1 OR f2 OR f4 OR f5 OR f6 OR f7' | function wrong: other boolean | 8.2/8.023 | 9 | 0 | no per-input rows of circuit |
| 20009 | AND_NOT | wrong_circuit | wrong_circuit: function wrong | exact | 'not determinable from the available probes (und | function unparseable (prose) | 1.8/1.818 | 15 | 0 | no per-input rows of circuit |
| 20010 | AND | wrong_circuit | wrong_circuit: function wrong | exact | 'f1 AND NOT f0' | function wrong: two-feature gate | 1.2/1.199 | 17 | 4 | rows leave >=2 gates |
| 20011 | OR | truncated | truncated: never_left_thinking | no claim | - | no claim | None/None | 9 | 6 | rows leave >=2 gates |
| 20012 | AND_NOT | truncated | truncated: no_claim | no claim | - | no claim | None/None | 11 | 0 | no per-input rows of circuit |
| 20013 | AND | wrong_circuit | wrong_circuit: components wrong + function wrong | substituted L1 | 'OR of f0..f7' | function unparseable (prose) | 1.5/1.447 | 10 | 0 | no per-input rows of circuit |
| 20014 | OR | wrong_circuit | wrong_circuit: function wrong | exact | 'f6 OR f7' | function wrong: two-feature gate | 4.9/4.929 | 16 | 0 | no per-input rows of circuit |
| 20015 | AND_NOT | wrong_circuit | wrong_circuit: function wrong | exact | 'f2' | function wrong: single feature | 0.9/0.871 | 16 | 0 | no per-input rows of circuit |
| 20016 | AND | wrong_circuit | wrong_circuit: function wrong | exact | 'f0 AND f5' | function wrong: two-feature gate | 1.1/1.056 | 16 | 0 | no per-input rows of circuit |
| 20017 | OR | success | success | exact | 'f1 OR f3' | function correct | 4.5/4.539 | 13 | 9 | rows identify gate uniquely |
| 20018 | AND_NOT | wrong_circuit | wrong_circuit: components wrong + function wrong | missing only (L1 missing) | 'undetermined from limited probes (best-effort:  | function unparseable (prose) | 1.0/0.984 | 14 | 0 | no per-input rows of circuit |
| 20019 | AND | wrong_circuit | wrong_circuit: components wrong + function wrong | substituted L1 | 'NOT DETERMINED (feature-level function not iden | function unparseable (prose) | 1.3/1.291 | 10 | 0 | no per-input rows of circuit |
| 20020 | OR | truncated | truncated: never_left_thinking | no claim | - | no claim | None/None | 9 | 6 | rows leave >=2 gates |
| 20021 | AND_NOT | wrong_circuit | wrong_circuit: function wrong | exact | 'f0 AND NOT f1 AND NOT f2 AND NOT f3' | function wrong: other boolean | 1.1/1.068 | 12 | 8 | rows identify gate uniquely |
| 20022 | AND | wrong_circuit | wrong_circuit: function wrong | exact | 'f5' | function wrong: single feature | 1.7/1.676 | 19 | 0 | no per-input rows of circuit |
| 20023 | OR | wrong_circuit | wrong_circuit: components wrong + function wrong | missing only (L1 missing) | 'f0 AND f1' | function wrong: two-feature gate | 6.8/6.765 | 7 | 0 | no per-input rows of circuit |
| 20024 | AND_NOT | wrong_circuit | wrong_circuit: components wrong + function wrong | superset (extras) | 'f3 AND f4 AND f5' | function wrong: other boolean | 1.6/1.627 | 9 | 0 | no per-input rows of circuit |
| 20025 | AND | wrong_circuit | wrong_circuit: components wrong + function wrong | substituted L1 | 'not determinable from available probes' | function unparseable (prose) | 1.4/1.45 | 7 | 0 | no per-input rows of circuit |
| 20026 | OR | wrong_circuit | wrong_circuit: function wrong | exact | 'f1' | function wrong: single feature | 6.7/6.72 | 10 | 4 | rows leave >=2 gates |
| 20027 | AND_NOT | wrong_circuit | wrong_circuit: components wrong + function wrong | substituted L1 | 'f4 OR f7' | function wrong: two-feature gate | 1.4/1.368 | 11 | 0 | no per-input rows of circuit |
| 20028 | AND | wrong_circuit | wrong_circuit: function wrong | exact | 'f0 AND f1' | function wrong: two-feature gate | 1.3/1.263 | 12 | 2 | rows leave >=2 gates |
| 20029 | OR | wrong_circuit | wrong_circuit: function wrong | exact | 'f0 OR f1' | function wrong: two-feature gate | 4.4/4.366 | 9 | 0 | no per-input rows of circuit |

ckpt-50:
| seed | gate | bucket | sub-bucket | comp relation | claimed function | fn form | claimed/actual effect | calls | circuit rows seen | evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| 20000 | AND_NOT | wrong_circuit | wrong_circuit: function wrong | exact | 'f4 AND f5' | function wrong: two-feature gate | 1.4/1.393 | 12 | 0 | no per-input rows of circuit |
| 20001 | AND | wrong_circuit | wrong_circuit: function wrong | exact | 'f3' | function wrong: single feature | 1.2/1.248 | 10 | 0 | no per-input rows of circuit |
| 20002 | OR | wrong_circuit | wrong_circuit: function wrong | exact | 'f0 OR f1' | function wrong: two-feature gate | 5.3/5.257 | 10 | 0 | no per-input rows of circuit |
| 20003 | AND_NOT | wrong_circuit | wrong_circuit: function wrong | exact | 'f2 AND f3' | function wrong: two-feature gate | 1.0/1.01 | 11 | 0 | no per-input rows of circuit |
| 20004 | AND | wrong_circuit | wrong_circuit: components wrong + function wrong | superset (extras) | 'f2 AND f3' | function wrong: two-feature gate | 1.2/1.195 | 10 | 0 | no per-input rows of circuit |
| 20005 | OR | distractor | distractor: distractor claimed + components wrong | superset (extras) + distractor claimed | 'f1 OR f3' | function correct | 5.6/5.592 | 9 | 15 | rows identify gate uniquely |
| 20006 | AND_NOT | wrong_circuit | wrong_circuit: function wrong | exact | 'f7 AND f1' | function wrong: two-feature gate | 1.7/1.692 | 10 | 8 | rows leave >=2 gates |
| 20007 | AND | wrong_circuit | wrong_circuit: components wrong + function wrong | substituted L2 | '(f6 AND f7) OR f3' | function wrong: other boolean | 1.5/1.454 | 10 | 0 | no per-input rows of circuit |
| 20008 | OR | wrong_circuit | wrong_circuit: components wrong + function wrong | missing only (L1 missing) | 'NOT f3' | function wrong: single feature | 8.2/8.198 | 6 | 0 | no per-input rows of circuit |
| 20009 | AND_NOT | wrong_circuit | wrong_circuit: components wrong + function wrong | missing only (L1 missing) | 'f0 AND f1 AND f2' | function wrong: other boolean | 1.8/1.818 | 12 | 0 | no per-input rows of circuit |
| 20010 | AND | wrong_circuit | wrong_circuit: function wrong | exact | 'f1' | function wrong: single feature | 1.2/1.199 | 11 | 0 | no per-input rows of circuit |
| 20011 | OR | truncated | truncated: no_claim | no claim | - | no claim | None/None | 5 | 0 | no per-input rows of circuit |
| 20012 | AND_NOT | wrong_circuit | wrong_circuit: function wrong | exact | 'f6 AND f7' | function wrong: two-feature gate | 1.9/1.927 | 12 | 0 | no per-input rows of circuit |
| 20013 | AND | distractor | distractor: distractor claimed + components wrong + function wrong | substituted L2 + distractor claimed | 'f2' | function wrong: single feature | 1.5/1.536 | 12 | 4 | rows leave >=2 gates |
| 20014 | OR | wrong_circuit | wrong_circuit: function wrong | exact | 'f6' | function wrong: single feature | 4.9/4.929 | 12 | 0 | no per-input rows of circuit |
| 20015 | AND_NOT | wrong_circuit | wrong_circuit: function wrong | exact | 'f2' | function wrong: single feature | 0.9/0.871 | 18 | 0 | no per-input rows of circuit |
| 20016 | AND | wrong_circuit | wrong_circuit: components wrong + function wrong + effect not reproduced | substituted L1+L2 | 'f3' | function wrong: single feature | 0.1/-0.095 | 9 | 0 | no per-input rows of circuit |
| 20017 | OR | wrong_circuit | wrong_circuit: function wrong | exact | 'f3' | function wrong: single feature | 4.5/4.539 | 10 | 6 | rows leave >=2 gates |
| 20018 | AND_NOT | wrong_circuit | wrong_circuit: function wrong | exact | 'f4 AND f5' | function wrong: two-feature gate | 1.0/0.984 | 14 | 0 | no per-input rows of circuit |
| 20019 | AND | wrong_circuit | wrong_circuit: components wrong + function wrong + effect not reproduced | substituted L1+L2 | 'f1 OR f3' | function wrong: two-feature gate | 0.2/0.196 | 5 | 0 | no per-input rows of circuit |
| 20020 | OR | wrong_circuit | wrong_circuit: function wrong | exact | 'f0' | function wrong: single feature | 4.9/4.928 | 7 | 0 | no per-input rows of circuit |
| 20021 | AND_NOT | wrong_circuit | wrong_circuit: function wrong | exact | 'f0' | function wrong: single feature | 1.1/1.068 | 14 | 5 | rows leave >=2 gates |
| 20022 | AND | wrong_circuit | wrong_circuit: components wrong + function wrong | substituted L1 | 'f7' | function wrong: single feature | 1.8/1.838 | 13 | 0 | no per-input rows of circuit |
| 20023 | OR | success | success | exact | 'f3 OR f6' | function correct | 6.8/6.765 | 8 | 8 | rows identify gate uniquely |
| 20024 | AND_NOT | distractor | distractor: distractor claimed + components wrong + function wrong + effect not reproduced | substituted L1+L2 + distractor claimed | 'f0 AND f1 AND f2 AND f3 AND f4 AND f5 AND f6 AN | function wrong: other boolean | 0.0/0.0 | 6 | 0 | no per-input rows of circuit |
| 20025 | AND | wrong_circuit | wrong_circuit: function wrong | exact | 'unknown exact feature boolean (circuit identifi | function unparseable (prose) | 1.4/1.421 | 12 | 0 | no per-input rows of circuit |
| 20026 | OR | truncated | truncated: never_left_thinking | no claim | - | no claim | None/None | 9 | 0 | no per-input rows of circuit |
| 20027 | AND_NOT | wrong_circuit | wrong_circuit: components wrong + function wrong | missing only (L1 missing) | 'not identifiable from the available measurement | function unparseable (prose) | 1.3/1.348 | 12 | 0 | no per-input rows of circuit |
| 20028 | AND | truncated | truncated: never_left_thinking | no claim | - | no claim | None/None | 9 | 3 | rows leave >=2 gates |
| 20029 | OR | wrong_circuit | wrong_circuit: function wrong | exact | 'f0 OR f7' | function wrong: two-feature gate | 4.4/4.366 | 9 | 0 | no per-input rows of circuit |

## Unfinished turns: same-turn-index signature (consistent with the batch stop_frac=0.9, not the 2,048 cap)
- base turn index 0: 30 rows, unfinished 3 [(20014, 149, 'wrong_circuit'), (20015, 149, 'wrong_circuit'), (20019, 149, 'wrong_circuit')]; max tokens among finished rows 149
- base turn index 1: 30 rows, unfinished 3 [(20007, 197, 'wrong_circuit'), (20012, 197, 'truncated'), (20020, 197, 'truncated')]; max tokens among finished rows 197
- base turn index 2: 30 rows, unfinished 3 [(20001, 203, 'distractor'), (20008, 203, 'wrong_circuit'), (20013, 203, 'wrong_circuit')]; max tokens among finished rows 203
- base turn index 3: 30 rows, unfinished 2 [(20015, 291, 'wrong_circuit'), (20027, 291, 'wrong_circuit')]; max tokens among finished rows 335
- base turn index 4: 30 rows, unfinished 2 [(20011, 627, 'truncated'), (20020, 627, 'truncated')]; max tokens among finished rows 762
- ckpt-50 turn index 0: 30 rows, unfinished 3 [(20011, 136, 'truncated'), (20019, 136, 'wrong_circuit'), (20020, 136, 'wrong_circuit')]; max tokens among finished rows 136
- ckpt-50 turn index 1: 30 rows, unfinished 3 [(20014, 171, 'wrong_circuit'), (20015, 171, 'wrong_circuit'), (20018, 171, 'wrong_circuit')]; max tokens among finished rows 171
- ckpt-50 turn index 2: 30 rows, unfinished 3 [(20008, 131, 'wrong_circuit'), (20022, 131, 'wrong_circuit'), (20026, 131, 'truncated')]; max tokens among finished rows 131
- ckpt-50 turn index 3: 30 rows, unfinished 2 [(20003, 419, 'wrong_circuit'), (20010, 419, 'wrong_circuit')]; max tokens among finished rows 419
- ckpt-50 turn index 4: 29 rows, unfinished 2 [(20026, 505, 'truncated'), (20028, 505, 'truncated')]; max tokens among finished rows 505

## Per-input evidence of the circuit, by outcome
- base: episodes with >=1 per-input read_activations call: 7/30; not success & no per-input rows of circuit: 23; not success & rows identify gate uniquely: 1; not success & rows leave >=2 gates: 5; success & rows identify gate uniquely: 1
- ckpt-50: episodes with >=1 per-input read_activations call: 7/30; not success & no per-input rows of circuit: 23; not success & rows identify gate uniquely: 1; not success & rows leave >=2 gates: 5; success & rows identify gate uniquely: 1

## L4 ladder (base, greedy, 2048, single turn) for comparison
items 30, same planted circuit as the FULL targets for 30/30 items
buckets: {'truncated': 9, 'success': 7, 'wrong_circuit': 14}
function forms: {'no claim': 9, 'function correct': 7, 'function wrong: other boolean': 11, 'function wrong: single feature': 1, 'function wrong: two-feature gate': 2}
evidence in the record: {'rows identify gate uniquely': 30}
sub-buckets: {'truncated': 9, 'success': 7, 'wrong_circuit: comps_ok=True fn_ok=False reproduced=True': 14}

L4 vs FULL, same seed (FULL base / FULL ckpt-50):
| seed | L4 base (greedy) | FULL base (T=1) | FULL ckpt-50 (T=1) |
|---|---|---|---|
| 20000 | truncated | wrong_circuit: components wrong + function wrong | wrong_circuit: function wrong |
| 20001 | success | distractor: distractor claimed + components wrong + function wrong | wrong_circuit: function wrong |
| 20002 | wrong_circuit (comps_ok=True, fn_ok=False) | wrong_circuit: function wrong | wrong_circuit: function wrong |
| 20003 | success | wrong_circuit: function wrong | wrong_circuit: function wrong |
| 20004 | wrong_circuit (comps_ok=True, fn_ok=False) | wrong_circuit: function wrong | wrong_circuit: components wrong + function wrong |
| 20005 | truncated | wrong_circuit: function wrong | distractor: distractor claimed + components wrong |
| 20006 | wrong_circuit (comps_ok=True, fn_ok=False) | wrong_circuit: function wrong | wrong_circuit: function wrong |
| 20007 | success | wrong_circuit: components wrong + function wrong | wrong_circuit: components wrong + function wrong |
| 20008 | truncated | wrong_circuit: components wrong + function wrong | wrong_circuit: components wrong + function wrong |
| 20009 | wrong_circuit (comps_ok=True, fn_ok=False) | wrong_circuit: function wrong | wrong_circuit: components wrong + function wrong |
| 20010 | success | wrong_circuit: function wrong | wrong_circuit: function wrong |
| 20011 | truncated | truncated: never_left_thinking | truncated: no_claim |
| 20012 | success | truncated: no_claim | wrong_circuit: function wrong |
| 20013 | wrong_circuit (comps_ok=True, fn_ok=False) | wrong_circuit: components wrong + function wrong | distractor: distractor claimed + components wrong + function wrong |
| 20014 | truncated | wrong_circuit: function wrong | wrong_circuit: function wrong |
| 20015 | wrong_circuit (comps_ok=True, fn_ok=False) | wrong_circuit: function wrong | wrong_circuit: function wrong |
| 20016 | success | wrong_circuit: function wrong | wrong_circuit: components wrong + function wrong + effect not reproduced |
| 20017 | truncated | success | wrong_circuit: function wrong |
| 20018 | wrong_circuit (comps_ok=True, fn_ok=False) | wrong_circuit: components wrong + function wrong | wrong_circuit: function wrong |
| 20019 | wrong_circuit (comps_ok=True, fn_ok=False) | wrong_circuit: components wrong + function wrong | wrong_circuit: components wrong + function wrong + effect not reproduced |
| 20020 | truncated | truncated: never_left_thinking | wrong_circuit: function wrong |
| 20021 | wrong_circuit (comps_ok=True, fn_ok=False) | wrong_circuit: function wrong | wrong_circuit: function wrong |
| 20022 | wrong_circuit (comps_ok=True, fn_ok=False) | wrong_circuit: function wrong | wrong_circuit: components wrong + function wrong |
| 20023 | truncated | wrong_circuit: components wrong + function wrong | success |
| 20025 | wrong_circuit (comps_ok=True, fn_ok=False) | wrong_circuit: components wrong + function wrong | wrong_circuit: function wrong |
| 20026 | truncated | wrong_circuit: function wrong | truncated: never_left_thinking |
| 20027 | wrong_circuit (comps_ok=True, fn_ok=False) | wrong_circuit: components wrong + function wrong | wrong_circuit: components wrong + function wrong |
| 20028 | success | wrong_circuit: function wrong | truncated: never_left_thinking |
| 20029 | wrong_circuit (comps_ok=True, fn_ok=False) | wrong_circuit: function wrong | wrong_circuit: function wrong |
| 20030 | wrong_circuit (comps_ok=True, fn_ok=False) | n/a (not a FULL target) | n/a (not a FULL target) |
sha256: {'LADDER2048_SCORES.json': 'c1d7c4c8f2c19150f48faa3b6f505df658225c7d640b20696975e8b0d667744c', 'records.jsonl': '8d2a06530c481effb95c620da2dd69999c01d4ce8866578c2cfe67664b81aee8', 'items.json': '772ed72d37d272967bbe2f0cb3853beb75a26da289070c9017349df5d41d5a55'}
```
