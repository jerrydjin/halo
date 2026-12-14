# Round-2 teacher pilot: amendment. Written 20261205T031622Z (UTC = GMT).
This amends, and does not replace, `round2/PILOT_PREREG_20261205T024601Z.md`. The original file is unchanged.
No OpenRouter call has been made. The key has not arrived. No spend.

Reason: the 2048-cap base-Mini ladder (proof/real/ladder/LADDER2048_TABLE.txt). Base Mini is mostly correct when it finishes, but it burns tokens on second passes. L1 finished 14/14 correct but 16/30 truncated, second-pass 22/30; L3 cells were truncation-limited with second-pass 21/30; L2 (no row walk) was capable (27/30 and 30/30) with median 469–542 tokens. L4 finished 21/30 but only 7 were correct (14 wrong_circuit) — assembling the final CLAIM from tool evidence is the watch item, not just length.

## 1. Second-pass adaptation (teacher multi-turn)
The detector lives in `round2/r2_second_pass.py`. It keeps the walk rule from `ladder/second_pass.py` (sha 3a550ab7..., frozen in LADDER2048_PREREG): a full walk is complete at the first reference after which every row has been referenced at least once; second_pass = a full walk AND at least 4 DISTINCT rows referenced again strictly after that point.

Two adaptations, because a teacher trace is multi-turn and the first prompt has no evidence table (only the format example 10010011):

- **Rows** come from tool-result messages (user messages starting with `Results (`): a line starting with an 8-bit string followed by `:` or whitespace, as emitted by read_activations / run / ablate / steer / patch on a per-input list. The prompt example is excluded unless the teacher queried it and it appeared as a result row. Applies is False when no such row exists (e.g. only `inputs: "all"` mean summaries) — the analogue of L2-N/A.
- **Scan text** is the concatenation, in turn order, of every turn's THINKING (not the answer/content channel, and not the tool-result text, which the model did not generate). A walk may begin on the turn after the first per-input table arrives; a second pass may continue on later turns.

## 2. Logging
Every saved trajectory (`round2/pilot/traj_*.json`) and the report include:

- `tokens_to_answer`: cumulative completion tokens through the first turn that emits a parseable CLAIM, or null if none.
- `second_pass`: `{applies, n_rows, rows_covered, full_walk, rerefs_after_walk, second_pass}`.

## 3. Selection (round2/r2_filter.py::select_per_seed)
Among scorer-correct traces of one seed, order is: **correct** (already required), then **no second pass**, then **shortest** (`tokens_to_answer`, else total tokens), then fewest calls. Fall back to a second-pass correct trace only when that seed has no clean correct one (correct AND no second pass). Those seeds are recorded as `fallback_seeds` in the report. Seeds with no correct trace are omitted and are not fallbacks.

## 4. Secondary gate
The median `tokens_to_answer` of the accepted (selected) traces must be at most ~900. If it is above, the report flags **rethink length target**. This does not override the primary gate in the original prereg: pooled scorer success under 15% (8 or fewer of 60) still means **STOP round 2**.

## 5. Watch item: L4-style claim assembly
The failure of interest, once traces finish, is assembling the CLAIM from tool evidence and getting the circuit or the gate wrong (the L4 cell: 14/30 wrong_circuit among 21 finished). The report adds a `failure_kind` bucket:

- `claim_assembly_wrong_gate` — components right, function wrong
- `claim_assembly_wrong_components` — function right, components wrong
- `claim_assembly_wrong_circuit` — both wrong, or only that much is known

These are the scorer's `wrong_circuit` split out. The rolled-up count is the watch item. Other buckets (truncated, loop, parse_error, distractor, not_reproduced) are unchanged in meaning.

## 6. Unchanged
Model, seeds, 40 plain + 20 hint, decoding, $0.60/$0.65 spend guard, concurrency, retry policy, local env/scorer, the driver never seeing ground truth, loop definition, Wilson CIs, and the primary 15% stop rule.

## Frozen code at this amendment
See the sha256 prefixes written after the tests in this file's footer, or `sha256sum` on the paths below. Any later edit is a deviation and must be reported in PILOT_REPORT.md.

## Frozen code (sha256, after tests)
```
827f3f44d9b3c15cabfb79181ede1f49a498d8028d300ff84c1b4d6175c35a36  round2/r2_pilot.py
82568f6f2e8a117c82437d9c22200f9a6ca35b4d5f8bf29d37ae0f242791e5be  round2/r2_filter.py
c4368385788d14ca9d038d4706d6d070d356a9d5a5e32d4b7af460763db8726b  round2/r2_second_pass.py
9c2239cbe9f4d202ba63bbf54c63c19d31488edd6d8477d987f63ce7e771528e  round2/PILOT_PREREG_20261205T024601Z.md (unchanged)
```
