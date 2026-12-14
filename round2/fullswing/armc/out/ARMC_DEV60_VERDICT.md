# FULL dev60 verdict, arm C curriculum GRPO from ckpt-50

Rule (prereg section 4, items 1-3 + amendment 2 items 3d-3e): **STOP arm C: no L3 guard, no screen**

| item | holds |
|---|---|
| 1_strict_beat | yes |
| 2_minimum | no |
| 3a_finish_guard | yes |
| 3b_malformed_guard | yes |
| 3c_components_guard | yes |
| 3d_cwf_floor | yes |
| 3e_success_floor | yes |

Thresholds: {"beat_base": 4, "beat_ckpt50": 3, "min_success": 8, "finish_floor": 48, "malformed_ceiling": 1, "comps_floor": 25, "cwf_floor": 0.026786, "success_floor": 3}

| arm | block | success | finish | CWF (success / finish) | malformed | comps_ok | fn_ok given comps_ok | probing (read / any per-input) | calls median | missing | buckets |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | dev60 | 4/60 | 54/60 | 0.074074 | 0 | 31 | 4/31 | 14 / 19 | 12.0 | 0 | {"distractor": 4, "success": 4, "truncated": 6, "wrong_circuit": 46} |
| base | 20000-20029 | 1/30 | 27/30 | 0.037037 | 0 | 16 | 1/16 | 7 / 10 | 11.5 | 0 | {"distractor": 1, "success": 1, "truncated": 3, "wrong_circuit": 25} |
| base | 20060-20089 | 3/30 | 27/30 | 0.111111 | 0 | 15 | 3/15 | 7 / 9 | 12.0 | 0 | {"distractor": 3, "success": 3, "truncated": 3, "wrong_circuit": 21} |
| ckpt50 | dev60 | 3/60 | 56/60 | 0.053571 | 1 | 31 | 3/31 | 15 / 19 | 10.0 | 0 | {"distractor": 6, "malformed": 1, "success": 3, "truncated": 4, "wrong_circuit": 46} |
| ckpt50 | 20000-20029 | 1/30 | 27/30 | 0.037037 | 0 | 16 | 1/16 | 7 / 9 | 10.0 | 0 | {"distractor": 3, "success": 1, "truncated": 3, "wrong_circuit": 23} |
| ckpt50 | 20060-20089 | 2/30 | 29/30 | 0.068966 | 1 | 15 | 2/15 | 8 / 10 | 11.0 | 0 | {"distractor": 3, "malformed": 1, "success": 2, "truncated": 1, "wrong_circuit": 23} |
| curric | dev60 | 5/60 | 57/60 | 0.087719 | 0 | 33 | 5/33 | 14 / 21 | 10.0 | 0 | {"distractor": 4, "success": 5, "truncated": 3, "wrong_circuit": 48} |
| curric | 20000-20029 | 3/30 | 29/30 | 0.103448 | 0 | 19 | 3/19 | 8 / 13 | 10.5 | 0 | {"distractor": 1, "success": 3, "truncated": 1, "wrong_circuit": 25} |
| curric | 20060-20089 | 2/30 | 28/30 | 0.071429 | 0 | 14 | 2/14 | 6 / 8 | 10.0 | 0 | {"distractor": 3, "success": 2, "truncated": 2, "wrong_circuit": 23} |

Calls used, dev60 distribution: base {"6": 1, "7": 3, "8": 4, "9": 7, "10": 6, "11": 4, "12": 12, "13": 3, "14": 6, "15": 4, "16": 6, "17": 1, "19": 3}; ckpt50 {"5": 2, "6": 3, "7": 2, "8": 6, "9": 7, "10": 11, "11": 6, "12": 13, "13": 3, "14": 5, "15": 1, "18": 1}; curric {"6": 1, "7": 2, "8": 10, "9": 10, "10": 8, "11": 8, "12": 15, "13": 2, "14": 4}

Paired exact McNemar, two-sided (report only):

- curric_vs_base: success curric-only 2 / other-only 1, p = 1.0; finish curric-only 6 / other-only 3, p = 0.507812; comps_ok curric-only 16 / other-only 14, p = 0.855536
- curric_vs_ckpt50: success curric-only 4 / other-only 2, p = 0.6875; finish curric-only 4 / other-only 3, p = 1.0; comps_ok curric-only 13 / other-only 11, p = 0.83882

Success by gate type (success / n; finish; comps_ok):

| arm | AND | OR | AND_NOT |
|---|---|---|---|
| base | 0/20; 20; 9 | 4/20; 15; 11 | 0/20; 19; 11 |
| ckpt50 | 0/20; 19; 8 | 3/20; 17; 12 | 0/20; 20; 11 |
| curric | 0/20; 20; 9 | 5/20; 18; 16 | 0/20; 19; 8 |
