# STATE — TL-18 ship300 (a2_s40 vs ckpt-50)
Updated 21:21 UK.
Done: PREREG_SHIP300.md committed (2e66cb9d) before any result; cloud spec CLOUD_SPEC_SHIP300.md; Claude Code session launched (tmux ship) to build fresh_seeds_ship.py, kinds ship300_1..3, ship_decision.py.
Modal apps of mine running: none. Credits used 160.17 at 21:25 (headroom OK; arm C app interp-a running, not touched).
Next: review cloud branch -> run seeds script -> commit seed list+sha -> CPU preflight each kind -> launch 3 detached (cap $4.81 each, check credits+cap+5 <= 194) -> ship_decision.py once -> if a2_s40 ships, manifest switch.

## Launched 2026-12-08 21:39 UK
Seeds 360000-360299 (sha fce4f3eb), CPU preflights OK (code hashes 1bf5dc3a/97120c8e/8fcf7f4d), credits used 160.17 + 14.43 cap + arm C pending ~5.7 <= 194.
Detached: ship300_1 fc-01M9BSG70XKRDFDT7CSTG8XQBP, ship300_2 fc-01M9BSGP6ZFCPE5TD0ZJ17KTWQ, ship300_3 fc-01M9BSH2SVMK7KTP0NQA2RNS1B (apps in /tmp/launch_ship*.out; results to /mnt/halo/pivot/fs_eval/ship300_N/). Next: poll, fetch records, run ship_decision.py ONCE.

## 2026-12-08 23:03 UK: ship300_2 and _3 done (full); ship300_1 deadline-cut (a2_s40 chunk 2: 30/32 time_cut). Prereg Amendment 1 (c2051243). Cloud ab514dc6 added kind ship300_1r; tests 59 pass; commit 7b50bca2; CPU preflight OK (code hash 5fc78ebe).
Launched ship300_1r detached, call fc-01M9BYAJ16MGW2CGRKM9KZ8BG7, cap 5.80 (credits read 160.17 stale-ish + 14.43 + 5.80 + armC ~5.7 ~ 186 <= 194). Out: /mnt/halo/pivot/fs_eval/ship300_1r/. Expected ~58-65 min. Next: poll; when done=true run ship_decision.py ONCE with block1 = ship300_1r records, blocks 2,3 first-run records; ship_decision NOT yet run.

## 2026-12-08 23:28 UK: HALT (Modal credits exhausted) — PARTIAL, NO SHIP DECISION
Parent HALT: no Modal launches/preflights; my ship300_1r app (ap-rM5h6Uvv77pGO8bYBSLKiq) was stopped by Andrej after chunk 0 of 3 (ckpt50 22/34 finished, a2_s40 27/34 finished; 474 s/chunk); nothing of mine is running. ship_decision.py / decide() was NEVER run; the shipped model is undecided (default stays ckpt-50 in the manifest, nothing changed). No relaunch until Jerry decides.
Read-only volume get of first-run records (ship300_1/2/3). The first-run records cover all 300 seeds for both arms BUT a2_s40's block-1 chunk 2 (32 items) was deadline-cut (30 items time_cut, counted unfinished = failure), which is the artifact Amendment 1 meant to fix with ship300_1r. Counts AS OBSERVED (information only, flagged PARTIAL, out/PARTIAL_ship300.json via partial_report.py):
- all 300: a2_s40 125 vs ckpt50 118 success; diff +2.33 pp, paired Newcombe 95% [-3.38, +8.02], exact McNemar p 0.494 (discordant a2-only 42 / ckpt-only 35); finished 156 vs 151; CWF 0.801 vs 0.782.
- 268 complete-case seeds (drops the 32 block-1 chunk-2 seeds): a2_s40 114 vs ckpt50 108, +2.24 pp [-3.67, +8.12], McNemar p 0.539 (36/30).
Not the preregistered dataset (Amendment 1 requires block 1 from ship300_1r), so NOT a decision. Pooled-400 not computed (needs the decision run).
Billing (modal billing summary, read-only): this month Metered 153.44, Credits -127.42, Billed Cost $22.83; last month Metered 34.50, Credits -32.75, Billed $0.00. Credits total 160.17 = the whole grant (credits_used.py read 160.17 and the $194 ceiling was wrong: real grant ~ $160).
To finish if Jerry funds it: rerun ship300_1r (cap $5.80, preflight OK, code hash 5fc78ebe), then ship_decision.py ONCE with block 1 = ship300_1r records, blocks 2,3 = first-run records.
