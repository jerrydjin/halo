# Cloud spec: move the r2 smoke to A100-80GB with a longer timeout (same $0.30 cap). CPU-only.

HARD RULES: CPU only. No network/API/paid calls, no Modal runs, no GPU, no PR, no secrets. Edit ONLY round2/pivot/grpo_r2/modal_r2_sample.py and round2/pivot/grpo_r2/test_r2_sample.py. Run the tests (pytest, CPU). Commit on your session branch. End with a short summary + test results.

Why: the first H100 smoke (timeout 170, deadline 158) stopped with STOP_server_not_ready: run_smoke waits for the server only until deadline_end - 40 = launch + 106 s, and vLLM with --enable-lora was still in engine profiling (LoRA kernel compile) at ~105 s. Historical vLLM-base readiness is 128-135 s. The retry must stay under the same $0.30 worst case: H100 at $0.001097/s allows only ~173 s; A100-80GB at $0.000694/s allows (330 + 100) x 0.000694 = $0.298.

Change:
1. KINDS["smoke"] = {"timeout": 330, "deadline": 318, "gpu": "A100-80GB"}; the smoke decorator becomes @app.function(timeout=330, gpu="A100-80GB", **KW) (literal values, matching KINDS). Leave "sample" (H200, 5000) untouched.
2. Update every test that pins the smoke timeout/deadline/gpu literals (AST checks etc.) to the new values. Twin/unit tests that pass 170/158 directly to run_smoke may stay as they are.
3. Nothing else changes (run_smoke logic, scoring-first order, checks, preflight).
