# STATE — L3 arm A2 (grpo_a2)
Updated 16:50 UK Dec 8.
Done: PREREG_GRPO_A2.md committed (182f898c) + amendment 1 (budget: credits used + cap <= $194, <= $15/run; screen runs if due). Launcher guard updated (run_fs.sh + credits_used.py). Cloud spec CLOUD_SPEC_A2.md; Claude Code cloud session session_013XaANgCZb6ijZLqfepjX2Q implementing (seeds, a2sample kind @4096, masked build_a2_groups, train arm grpo_a2 lr 5e-5 40 steps ckpts 20/40, dev60a2, dev_pick_a2).
Modal apps of mine running: none (a2sample CPU preflight in progress).
Next: review cloud branch -> run fresh_seeds_a2.py locally -> CPU preflight a2sample -> launch sample (cap ~$3.25) -> build groups, report masked + usable fractions BEFORE training -> train -> dev60a2 -> pick -> screen if a pick.
Results on the volume: /mnt/halo/pivot/r2_a2sample/, /mnt/halo/checkpoints/interp-pivot-fs-grpo_a2-lora/, /mnt/halo/pivot/fs_eval/dev60a2/.

## Update ~16:58 UK
Cloud branch claude/cloud-spec-a2-impl-7j0arz (a361ecda) reviewed and merged; 1 test expectation fixed (tokstats counts 2 tokenisation passes). Tests: grpo_r2 134, grpo_a2 25, forced_stop_train 103 pass. Fresh seeds: 600 of a 1200 pool 340000-341200, 1 rejected (struct_eval), leak check pass (out/a2_leak_report.json). run_fs.sh stages a2sample/grpo_a2/dev60a2 added. Next: a2sample preflight then launch.

## Update ~17:09 UK (times corrected)
a2sample LAUNCHED (app ap-sMYH32IExqU97QqAKpDjx4, call fc-01M9BA2FDCNVJGBJV1DKKBCXT9, cap $3.26, deadline 2188 s; credits used at launch $142.96). DO NOT relaunch (run/SPAWNED_a2sample). Partial results are committed to the volume every 60 s: /mnt/halo/pivot/r2_a2sample/{samples.jsonl,result.json}. On resume: fetch them, run grpo_a2/build_a2_groups.py, report masked + usable fractions BEFORE training.

## Update 17:25 UK
a2sample still RUNNING (ap-sMYH32IExqU97QqAKpDjx4, launched 17:08:58 UTC; 1096/2400 records on the volume at 17:19). Credits used 144.18 at 17:19. screen_a2 kind merged (cloud 4967f65b, reviewed; tests pass) + run_fs.sh stage (cap $7.79), used only if dev60a2 yields a pick. Next: collect sample -> groups report -> train.

## Update 17:45 UK
SAMPLE 1 DONE (ap-sMYH32IExqU97QqAKpDjx4, $1.727611): masked 10.6%, usable 106 (<160) -> prereg amendment 2: sample next 600 seeds (a2_seeds2.json) via new kind a2sample2 (cloud spec CLOUD_SPEC_A2_SAMPLE2.md), out /mnt/halo/pivot/r2_a2sample2/. Sample-1 results: volume pivot/r2_a2sample/ + local grpo_a2/out/sample, groups report out/groups/A2_GROUPS_REPORT.json.

## Update 17:58 UK
SAMPLE 2 LAUNCHED (a2sample2, app ap-XldNS5GI3rNQiDtcsPrIBK, cap $3.26; credits used at launch 145.48). DO NOT relaunch. Results: volume pivot/r2_a2sample2/. Next: fetch, build groups from BOTH samples, report masked + usable, then train preflight + launch (grpo_a2, cap $1.84).

## Update 18:20 UK
SAMPLE 2 DONE ($1.760928). Combined: masked 10.8%, usable 249 groups -> data/a2_groups.jsonl (sha a5a9e447). grpo_a2 train CPU preflight running (local nohup, /tmp/pf_a2t.out). Next: launch train (cap $1.84) when preflight OK. Credits used 148.15 at 18:09.

## Update 18:33 UK
TRAIN LAUNCHED: grpo_a2 (app ap-t21chA6IRd9NzMhZE1AhIS, call fc-01M9BEH85X37V29PW06J9XN4VQ, cap $1.84, deadline 1188 s; credits used at launch 148.67; preflight ap-KVMtAH0HAGwalB4S91S4PA PASS). DO NOT relaunch. Output: volume checkpoints/interp-pivot-fs-grpo_a2-lora/{checkpoint-20,checkpoint-40} + pivot/fs_grpo_a2/result.json. Next: dev60a2 preflight + launch (cap $4.44).

## Update 18:35 UK
TRAIN CRASHED before any step (ap-t21chA6IRd9NzMhZE1AhIS): EXPECT["a2"] not loadable inside the container (a2_groups_expect.json not mounted). Code bug, not a training result. Fix via cloud spec CLOUD_SPEC_A2_TRAINFIX.md (session in tmux a2tf). After review: rename run/SPAWNED_grpo_a2, re-preflight, relaunch (this is the one retry for a crash before any step). Nothing running.

## Update 18:48 UK
TRAIN RELAUNCHED (the one retry; first crashed pre-step): grpo_a2 app ap-eUfMnaNFmVnZe4vpH4WPjc, call fc-01M9BFR90RMW6AC3BMMK6N3D3Q, cap $1.84; credits used at launch 151.37; preflight PASS (code d519bc4f, now runs require_expect). DO NOT relaunch. Output: volume checkpoints/interp-pivot-fs-grpo_a2-lora/{checkpoint-20,checkpoint-40} + pivot/fs_grpo_a2/result.json. Next: dev60a2 preflight + launch (cap $4.44).

## Update 18:59 UK
TRAIN DONE (ap-eUfMnaNFmVnZe4vpH4WPjc, TRAINED_HEALTHY, $0.751267): checkpoint-20 + checkpoint-40 on the volume. dev60a2 CPU preflight running (/tmp/pf_dev60a2.out). Next: launch dev60a2 (cap $4.44), then dev_pick_a2.py, then screen_a2 if a pick (cap $7.79).

## Update 19:01 UK
dev60a2 LAUNCHED: app ap-JBK6BfTryeG5u2jXPknZzc, call fc-01M9BGEA7K020PDC93NKR1NKSD, cap $4.44, deadline 3028 s (ends ~19:55); credits used at launch 151.77; preflight PASS (08b04814). DO NOT relaunch (run/SPAWNED_dev60a2). Results -> volume pivot/fs_eval/dev60a2/{records,result}.json. Next: fetch, `dev_pick_a2.py records result --out out/dev60a2/DEV_PICK_a2.json`; if a pick -> copy to forced_stop_train/out/DEV_PICK_a2.json, preflight + launch screen_a2 (cap $7.79).

## Update 19:50 UK
dev60a2 DONE: ckpt50 23/60; a2_s20 22/60 (fail); a2_s40 25/60, CWF .781 -> PICK a2_s40 (dev only). Pick file out/DEV_PICK_a2.json. screen_a2 CPU preflight running (/tmp/pf_scr.out). Next: launch screen_a2 (cap $7.79; credits used 158.10 at 19:50). Do not relaunch dev60a2.

## Update 20:00 UK
SCREEN LAUNCHED: screen_a2 app ap-TVlRzBaJChXMpwgSHuYjCR, call fc-01M9BKT6RZ1MV824G1J9YK9RPD, cap $7.80, deadline 5398 s (~90 min); credits used at launch 157.94; preflight PASS (301c763b, app ap-CdTFPEJskfcXAjtatl4UoE). Arms base / ckpt50 / a2_s40 on 400120-400219. DO NOT relaunch (run/SPAWNED_screen_a2). Results -> volume pivot/fs_eval/screen_a2/{records,result}.json. Next: fetch, run screen_gate.py --seeds <launch_1 seeds file> --records records.json --new a2_s40 --champion ckpt50 --base base (paired McNemar, as SCREEN100), write report, ledger.

## Update 20:40 UK
screen_a2 RUNNING (ap-TVlRzBaJChXMpwgSHuYjCR): 5/9 chunks done at 20:40 (chunk0 finished: base 6/34, ckpt50 18/34, a2_s40 19/34); ETA ~21:15. Credits used 160.17. Do not relaunch. On resume: fetch pivot/fs_eval/screen_a2/{records,result}.json when result.done is true, then screen_gate.py.

## FINAL 21:17 UK
screen_a2 DONE: a2_s40 46/100 vs ckpt50 41/100 vs base 23/100; McNemar p(two-sided) 0.473, +5.0pp CI [-5.8,+15.6] -> NOT CONFIRMED. Arm A2 finished; champion stays ckpt-50. No Modal apps of mine running. Arm A2 spend ~ $14.26 dev+screen+train+samples (see ledger); credits used 160.17.
