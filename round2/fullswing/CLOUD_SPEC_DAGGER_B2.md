# Cloud spec B2: fix PrefixExpert dead end (build_dagger_data.py). Code + CPU tests only, no secrets, no Modal, no spend.

Finding (diagnostic dry run on ckpt-50's dev30new records, seed check bypassed in /tmp only, not training data): 150 states, kept 45 =
30 turn-0 expert rows + 15 own claims; ALL 105 states at turns >= 1 dropped "expert_fail_truncated". Cause: SolverR1.step assumes its own
round 0 happened (L2 ablation sweep/halves + list reads on P0). On ckpt-50's prefixes (typically `run all`, `read_activations inputs "all"`,
a few ablations) Obs has no L2 drops, so step returns "So: no L2 neuron stands out yet." with no calls and the episode ends without a claim.

Fix, inside build_dagger_data.py only (solver_r1.py and arm (a) unchanged):
1. A SolverR1 subclass (e.g. ResumableSolverR1) used by PrefixExpert. At round r > 0, before delegating to SolverR1.step, if the
   evidence for the solver's round-0 plan is missing, it emits the missing round-0 calls itself (same grammar of thinking lines as round 0:
   "Next: ..." lines, no hypothesis named): (a) if m() is None and hot_half() is None: the L2 ablations of its style ("sweep": every
   L2 neuron not yet in O.drops; "group": the two HALVES not yet in O.drops) over inputs "all"; (b) if O.acts["L1"] or O.acts["L2"] is
   empty: read_activations on P0 for each empty layer. Emit (a)+(b) in one turn when the calls fit the budget left; otherwise drop the
   state (the keep rule then drops it as now). Once that evidence exists, SolverR1.step runs unchanged.
2. Also handle the existing "c is None with miss == []" case (both layers read but on disjoint inputs): read the missing layer on the inputs
   the other layer has (cap 16 inputs), so cands() becomes defined.
3. Budget: never emit more calls than 24 - used; the "last_call" deadline logic of SolverR1 stays.
4. The thinking lines must pass r1_leak_check.check_row (it checks the closed grammar and that every Seen/So fact is backed by the
   transcript). Prefer the exact strings SolverR1 already uses for round 0. If the checker needs "Plan:" only at round 0, use "Next:" lines.
5. Tests: on synthetic ckpt-50-like prefixes (round 0 = run all + read_activations "all" on L1/L2; or a couple of random ablations),
   states at r=1 now reach scorer success for most targets (assert >= 50% over ~20 seeds in a non-reserved test range, e.g. 900000+),
   rows pass check_row, the guard still raises on target/env reads, and budget-exhausted states are dropped.
6. Report in the commit message: over those synthetic tests, the kept rate per turn index.
