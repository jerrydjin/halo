# S0 probe report (Sat 5 Dec 2026, 19:01–19:07 GMT)

**Outcome: INFRA FAILURE before any GPU container started. The probe did not run. No gate was evaluated (P0–P4 all "not measured"); this is not a gate failure of the method.**
Per the approval ("if infra fails, stop and report; do not retry, do not relaunch") I stopped there. S1, SFT and every eval were not started.

## What happened
* Approval: Jerry, "Yes, test run, cap $1.05" (~18:58 GMT), relayed by Andrej; scope = S0 probe only.
* 19:00 GMT: before launching I fixed one launcher weakness (commit `67be6a4c`, local): the entrypoint now anchors the in-container deadline and the watchdog at the **spawn** time (after the image build), the client timeout went 240 → 1500 s, and the launcher's worst case is min(function timeout, watchdog)+25 s = $1.0421 ≤ $1.05. The image pull+build takes ~4 min, so the old 240 s client kill would itself have prevented the spawn.
* Dry run showed exactly one stage (probe, fn timeout 720 s, deadline 700 s, watchdog 712 s, worst case $1.0421); nothing for train/e0/e1/e2/e3.
* 19:01:02 GMT: `run_pivot.sh probe 1.05 --launch`. App **`ap-PUSWFte5MYIUQOrnsrN2df`** (`pivot-vllm`). The vLLM nightly image `vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05` was pulled and built (238 s).
* 19:07 GMT the Modal client failed: *"We were unable to determine the version of Python installed in the Image provided for the `remote_probe` Function (im-DWJfe9O0fmiU0GF57i0De3)."* The entrypoint never reached `.spawn()`, so no GPU function was ever created. The launcher's watchdog logged `no-spawn`.
* 19:07:46 GMT: `modal app list`: `ap-PUSWFte5MYIUQOrnsrN2df` **stopped, 0 tasks**. No Modal processes remain on the box.

## Spend
Modal billing report (19:00 GMT hour, **provisional, the hour is not closed**): `ap-PUSWFte5MYIUQOrnsrN2df` = **$0.00163** (CPU image build only; no GPU seconds). Cap was $1.05; used 0.16% of it.
For completeness, the five accidentally started apps at 14:53 GMT (prereg §0) show $0.00013 (probe app), $0.00008 (train), $0.00003 + $0.00002 (two eval apps) = $0.00026 in the closed 14:00 hour; no row for the e3 app. Total pivot spend to date ≈ **$0.0019**, all CPU, no GPU.

## Root cause
The public image config (read from the registry, no pull) has `PATH=/usr/local/cuda/bin:...:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin`, `UV_PYTHON_INSTALL_DIR=/opt/uv/python`, entrypoint `vllm serve`: its Python is uv-installed under `/opt/uv/python`, with no `python` on PATH, so Modal's runtime cannot find a Python. This was a wrapper/image-compatibility problem I could not see without a build (the prereg listed "Modal compatibility of the vllm-openai image is untested" as a risk; it was caught for ~$0.002 and before any GPU time).

## Gates (none measured)
| gate | result |
|---|---|
| P0 vLLM ready ≤330 s | not measured (GPU container never started) |
| P1 L2 finish ≥75% and correct-when-finished ≥75% | not measured |
| P2 ≥1,000 tok/s | not measured |
| P3 projected S1 ≤$12 on ≤2,400 items | not measured; the prereg's pre-probe projection is unchanged (items for 300: B 638 / C 977 / A 2,087) |
| P4 median accepted length ≤1,700 | not measured |
No yield, accepted count, length distribution, L1/L3 or full-task numbers exist.

## Recommendation
* **S1: NO-GO.** There is no new evidence; the probe still has to run. Nothing about S1's price changes: expected $4.53 (C, R=2,500) / hard cap $11.91, still unmeasured R.
* To get the probe running, the wrapper needs a fix and a **new approval to relaunch** (I did not relaunch). Candidate fixes, both untested until a build is tried (a failed build again costs ≈$0.002 and no GPU):
  1. add a layer that puts the image's own Python on PATH: `.run_commands("ln -sf $(readlink -f $(head -1 $(which vllm) | cut -c3-)) /usr/local/bin/python")` (the stage body then runs under the same interpreter that has vLLM, transformers and numpy). Preferred.
  2. `add_python="3.12"` plus `uv_pip_install numpy transformers` for Modal's runtime; the stage body then runs in that Python and only spawns `vllm serve` as a subprocess (vLLM stays in its own interpreter).
  The probe's cap ($1.05, worst $1.0421), gates and design stay as preregistered; the only change would be image plumbing. Before spending GPU, a CPU-only check that the image resolves (a no-GPU `modal run` of a trivial function on the same image) would cost a fraction of a cent and would confirm the Python detection without touching the GPU. That also needs your OK as it is a Modal run.
* Budget view unchanged: S0 ≈$0.79 expected / $1.05 hard cap when it does run.

## Files
`S0_launch_log.txt` (Modal client log without blob lines + launcher events); launcher change in commit `67be6a4c`.
