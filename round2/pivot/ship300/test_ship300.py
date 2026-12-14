"""Tests for the ship decision's seed list (fresh_seeds_ship.py) and decision rule (ship_decision.py), PREREG_SHIP300.md sections 1-2.
CPU, no network, no staging: the generator, the hashes and the scorer are stand-ins; the rules under test are the real ones."""
from __future__ import annotations

import hashlib
import json
import sys
from math import comb
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "forced_stop_train"))
import fresh_seeds_ship as FS  # noqa: E402
import modal_fs_eval as MFE  # noqa: E402
import ship_decision as SD  # noqa: E402


# ---------------------------------------------------------------- seeds
def ctx(known=(), ev_ex=(), ev_st=(), other_ex=(), mod=None):
    """A fresh_seeds_r2.project_context stand-in: target of seed s is t{s} (or t{s % mod}, which makes exact-hash collisions), structure g{s}."""
    mt = (lambda s: (f"t{s}", f"g{s}")) if mod is None else (lambda s: (f"t{s % mod}", f"g{s}"))
    return {"make_target": mt, "exact_h": lambda t: "h" + t, "struct_h": lambda g: "s" + g, "known_all": set(known), "ev_ex": set(ev_ex), "ev_st": set(ev_st),
            "other_ex": set(other_ex), "HELDOUT": list(range(20000, 20100))}


def test_pick_from_360000_all_l3_full_in_range():
    items, skipped = FS.pick(300, ctx(), set(), set(), {})
    seeds = [i["seed"] for i in items]
    assert seeds == list(range(360000, 360300)) and {i["stratum"] for i in items} == {"L3-full"} and sum(skipped.values()) == 0
    assert FS.BASE == 360000 and FS.SEED_END == 400000 and FS.N == 300


def test_pick_rejection_reasons_in_order():
    a_seeds, pool = {360001}, {360002, 360003}
    c = ctx(known={360000}, ev_ex={"ht360004"}, ev_st={"sg360005"}, other_ex={"ht360006"})
    items, skipped = FS.pick(5, c, a_seeds, pool, {})
    assert [i["seed"] for i in items] == [360007, 360008, 360009, 360010, 360011]
    assert dict(skipped) == {"integer_known": 1, "integer_arm_a": 1, "integer_a2_pool": 2, "exact_eval": 1, "struct_eval": 1, "exact_other_pool_or_dup": 1}


def test_pick_rejects_exact_hash_of_arm_a_a2_pool_and_reserved():
    m = 1000                                                            # target of s is t{s % 1000}: 360007 collides with 7007 etc.
    a_seeds, pool = {330007}, {340008}                                  # arm A sampled 330007 -> hash t7; A2 pool 340008 -> t8
    items, skipped = FS.pick(10, ctx(mod=m), a_seeds, pool, {})
    seeds = [i["seed"] for i in items]
    # reserved: FROZEN 7700-7735 -> t700..t735, DEV/HELDOUT 20000-20099 -> t0..t99, screens 400000-400319 -> t0..t319: every s % 1000 < 320 or in 700..735 is rejected
    assert all(not (s % m < 320 or 700 <= s % m <= 735) for s in seeds) and 360007 not in seeds and 360008 not in seeds
    assert seeds[0] == 360320 and (skipped["exact_arm_a"], skipped["exact_a2_pool"], skipped["exact_reserved"]) == (1, 1, 318)   # arm A, then A2 pool, then reserved
    items2, sk2 = FS.pick(3, ctx(mod=m), {330400}, {340401}, {})
    assert [i["seed"] for i in items2] == [360320, 360321, 360322]
    items3, sk3 = FS.pick(90, ctx(mod=m), {330400}, {340401}, {})
    assert 360400 not in [i["seed"] for i in items3] and 360401 not in [i["seed"] for i in items3]
    assert sk3["exact_arm_a"] == 1 and sk3["exact_a2_pool"] == 1


@pytest.mark.parametrize("bad", [330000, 331802, 340000, 341200, 500000, 510099, 600000, 600242, 610000, 610119, 400000, 400319, 20000, 20099, 7700, 7735, 359999])
def test_assert_disjoint_hard_ranges(bad):
    with pytest.raises(AssertionError):
        FS.assert_disjoint([360000, bad])


def test_assert_disjoint_fullswing_lists(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "a" / "seeds_used.json").write_text(json.dumps({"train": {"1": [360005, 99999, 1000000]}, "n": True}))
    (tmp_path / "result.json").write_text(json.dumps({"x": 360006}))                    # not a seed list: ignored
    lists = FS.fullswing_seed_lists(tmp_path)
    assert lists == {"a/seeds_used.json": {360005}}
    FS.assert_disjoint([360004, 360006], lists)
    with pytest.raises(AssertionError, match="seeds_used.json"):
        FS.assert_disjoint([360005], lists)
    with pytest.raises(AssertionError, match="fullswing"):
        FS.pick(10, ctx(), set(), set(), lists)


def test_committed_repo_inputs_read_and_disjoint():
    lists = FS.fullswing_seed_lists()
    assert {"armc/out/seeds_used.json", "data/train_seeds.json"} <= set(lists) and all(lists.values())
    assert len(FS.a2_pool_seeds()) == 1200 and len(FS.FA2.arm_a_seeds()) == 1000
    FS.assert_disjoint(range(360000, 360300), lists)


def test_a2_pool_sha_checked(tmp_path):
    d = json.loads(FS.A2_POOL.read_text()); d["items"][0]["seed"] = 1
    p = tmp_path / "pool.json"; p.write_text(json.dumps(d))
    with pytest.raises(AssertionError, match="sha256"):
        FS.a2_pool_seeds(p)


def test_seeds_doc_shape_and_eval_kind_accepts_it(tmp_path):
    seeds = list(range(360000, 360300)); d = FS.seeds_doc(seeds)
    assert d["seeds"] == seeds and list(d["blocks"]) == ["1", "2", "3"] and [len(b) for b in d["blocks"].values()] == [100] * 3
    assert d["sha256"] == hashlib.sha256(json.dumps(seeds).encode()).hexdigest()
    assert d["block_sha256"] == [hashlib.sha256(json.dumps(seeds[i:i + 100]).encode()).hexdigest() for i in (0, 100, 200)]
    p = tmp_path / "s.json"; p.write_text(json.dumps(d, indent=1))
    assert [MFE.ship_block_seeds(p, b) for b in "123"] == [seeds[:100], seeds[100:200], seeds[200:]]
    with pytest.raises(AssertionError):
        FS.seeds_doc(seeds[:299])


def test_fresh_seeds_a2_output_unchanged():
    """fresh_seeds_ship imports fresh_seeds_a2: its constants and committed outputs stay as they were."""
    assert (FS.FA2.BASE, FS.FA2.SEED_END) == (340000, 400000)
    d = json.loads(FS.A2_POOL.read_text())
    assert d["sha256"] == "59cf71b714de2351e4f8286e82e58eedf915a495c22798ef1aa5fc9efcf0d996"


# ---------------------------------------------------------------- decision
IDS = [f"L3-full-{s}" for s in range(360000, 360300)]
SIDS = [f"L3-full-{s}" for s in range(400120, 400220)]
GOOD = "<|message_model|><|content_thinking|>" + "think " * 10 + "<|end_message|><|message_model|><|content_text|>CLAIM the answer is f<|end_message|>"
NOANS = "<|message_model|><|content_thinking|>" + "think " * 10 + "<|end_message|><|message_model|><|content_text|>no idea<|end_message|>"
UNFIN = "<|message_model|><|content_thinking|>" + "still thinking " * 40


def arm(n_fin, n_succ, n_noans=0, fin_len=500, ids=IDS, offset=0):
    """Records over ids: items offset.. offset+n_succ-1 (mod n) finished correct, then finished wrong (the first n_noans of those with no CLAIM),
    the rest unfinished. `ok` drives the stand-in scorer."""
    n = len(ids); assert n_succ + n_noans <= n_fin <= n
    out = {}
    for j, iid in enumerate(ids):
        i = (j - offset) % n; fin = i < n_fin
        text = (GOOD if i < n_succ else NOANS if i < n_succ + n_noans else GOOD) if fin else UNFIN
        out[iid] = {"id": iid, "text": text, "n_tokens": fin_len if fin else 2048, "finished": fin, "ok": fin and i < n_succ}
    return out


def _mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def fake_gate(items, rec, new_arms, champion, m=1):
    """screen_gate.gate's shape, scored from the records' `ok` field; the stand-in CI is diff +- 10 pp."""
    ids = [i["id"] for i in items]

    def st(a):
        r = [rec[a][i] for i in ids]; f = sum(x["finished"] for x in r); s = sum(x["ok"] for x in r)
        return {"n": len(r), "finished": f, "success": s, "cwf_rate": round(s / f, 4) if f else None, "correct_when_finished": [s, f],
                "success_wilson95": [0.0, 1.0], "finished_wilson95": [0.0, 1.0], "cwf_wilson95": [0.0, 1.0] if f else None, "p90_finished_len": None, "mean_tokens_all": None}

    def paired(new, key):
        x = [rec[new][i][key] for i in ids]; y = [rec[champion][i][key] for i in ids]
        both = sum(a and b for a, b in zip(x, y)); c = sum(a and not b for a, b in zip(x, y)); b = sum(b and not a for a, b in zip(x, y))
        d = round(100 * (c - b) / len(ids), 2)
        return {"both": both, "adapter_only_c": c, "base_only_b": b, "neither": len(ids) - both - b - c, "mcnemar_exact_p_two_sided": round(_mcnemar(b, c), 6),
                "diff_adapter_minus_base_pp": d, "paired_newcombe95_pp": [d - 10, d + 10]}
    return {"n": len(ids), "gates": {a: {"vs_champion": {"arms": {a: st(a), champion: st(champion)}, "success": paired(a, "ok"), "finish": paired(a, "finished")}}
                                     for a in new_arms}}


ITEMS, SITEMS = [{"id": i} for i in IDS], [{"id": i} for i in SIDS]
SCREEN = {"base": arm(60, 23, ids=SIDS), "ckpt50": arm(70, 41, ids=SIDS), "a2_s40": arm(72, 46, ids=SIDS)}


def blocks(rec):
    """Split {arm: {id: r}} into the three launch records files, as the three ship300 kinds write them (plus an extra arm that is ignored)."""
    return [{a: {i: rec[a][i] for i in IDS[100 * b:100 * (b + 1)]} for a in rec} | {"junk": {}} for b in range(3)]


def decide(tmp_path, ck, new, screen=SCREEN, name="d.json"):
    paths = []
    for b, d in enumerate(blocks({"ckpt50": ck, "a2_s40": new})):
        p = tmp_path / f"r{b}.json"; p.write_text(json.dumps(d)); paths.append(str(p))
    sp = tmp_path / "screen.json"; sp.write_text(json.dumps(screen)); out = tmp_path / name
    SD.main(["--records", *paths, "--screen-records", str(sp), "--seeds", str(tmp_path / "absent.json"), "--out", str(out)], items=ITEMS, screen_its=SITEMS, gate=fake_gate)
    return json.loads(out.read_text())


CK = arm(200, 120)                                        # ckpt50: 200/300 finished, 120 success, CWF 0.6


def test_clear_win_ships(tmp_path):
    d = decide(tmp_path, CK, arm(210, 130))
    assert d["SHIP"] == "a2_s40" and d["decision"]["ship_a2_s40"] and d["decision"]["guards_pass"]
    assert all(v["pass"] for v in d["decision"]["conditions"].values())
    h = d["headline"]["success"]
    assert (h["a2_s40"], h["ckpt50"], h["diff_a2_s40_minus_ckpt50_pp"]) == (130, 120, round(100 * 10 / 300, 2))
    assert h["discordant"] == {"a2_s40_only": 10, "ckpt50_only": 0} and h["mcnemar_exact_p_two_sided"] == round(_mcnemar(0, 10), 6)
    assert set(d["headline"]["wilson95"]) == {"a2_s40", "ckpt50"} and d["headline"]["cwf"]["a2_s40"]["counts"] == [130, 210]
    assert d["cwf_exact"] == {"ckpt50": "3/5", "a2_s40": "13/21"}


def test_tie_ships_only_if_guards_pass(tmp_path):
    d = decide(tmp_path, CK, arm(200, 120))
    c = d["decision"]["conditions"]["1_success_ge_ckpt50"]
    assert c["pass"] and c["tie"] and d["SHIP"] == "a2_s40"
    d = decide(tmp_path, CK, arm(200, 120, n_noans=31))          # same tie, guard (c) fails
    assert d["decision"]["conditions"]["1_success_ge_ckpt50"]["tie"] and d["SHIP"] == "ckpt50"


def test_success_below_ships_ckpt50(tmp_path):
    d = decide(tmp_path, CK, arm(200, 119))
    assert d["SHIP"] == "ckpt50" and not d["decision"]["conditions"]["1_success_ge_ckpt50"]["pass"] and d["decision"]["guards_pass"]


@pytest.mark.parametrize("new,failed", [
    (arm(300, 162), "2a_cwf_ge_0.9x_ckpt50"),              # CWF 162/300 = .54 = 0.9 x .6 passes; 161/300 fails (next test)
    (arm(184, 125), "2b_finish_ge_ckpt50_minus_5pp"),      # finish 184 < 200 - 15 (185 passes: test_guard_boundaries)
    (arm(200, 120, n_noans=31), "2c_no_answer_le_10pct"),  # 31 > 30
    (arm(200, 120, fin_len=299), "2c_median_finished_ge_300"),
])
def test_each_guard_failure_flips_to_ckpt50(tmp_path, new, failed):
    if failed == "2a_cwf_ge_0.9x_ckpt50":
        assert decide(tmp_path, CK, new)["SHIP"] == "a2_s40"   # exactly at the 0.9 boundary passes
        new = arm(300, 161)
    d = decide(tmp_path, CK, new)
    bad = [k for k, v in d["decision"]["conditions"].items() if not v["pass"]]
    assert bad == [failed] and d["decision"]["conditions"]["1_success_ge_ckpt50"]["pass"] and d["SHIP"] == "ckpt50" and not d["decision"]["guards_pass"]


def test_guard_boundaries(tmp_path):
    assert decide(tmp_path, CK, arm(185, 125, n_noans=30, fin_len=300))["SHIP"] == "a2_s40"    # finish 185 = 200 - 15, no-answer 30 = 10%, median 300
    d = decide(tmp_path, CK, arm(184, 125))
    assert d["SHIP"] == "ckpt50" and d["decision"]["conditions"]["2b_finish_ge_ckpt50_minus_5pp"]["threshold_rate"] == pytest.approx(185 / 300)


def test_no_answer_counts_empty_and_unclaimed(tmp_path):
    new = arm(200, 125)
    for i in IDS[290:]:
        new[i] = {**new[i], "text": "<|message_model|>  ", "finished": False, "ok": False, "n_tokens": 3}        # 10 empty (unfinished) outputs
    for i in IDS[125:146]:
        new[i] = {**new[i], "text": NOANS}                                                                         # 21 finished without a CLAIM
    d = decide(tmp_path, CK, new)
    c = d["decision"]["conditions"]["2c_no_answer_le_10pct"]
    assert c["a2_s40"] == 31 and not c["pass"] and d["SHIP"] == "ckpt50"


def test_median_guard_uses_finished_only_and_none_fails(tmp_path):
    new = arm(200, 130, fin_len=300)
    d = decide(tmp_path, CK, new)
    assert d["decision"]["conditions"]["2c_median_finished_ge_300"]["a2_s40"] == 300 and d["SHIP"] == "a2_s40"   # unfinished 2048s do not lift it
    t = {"success": 0, "finished": 0, "empty_or_no_answer": 0, "median_finished_len": None}
    r = SD.decide(t, {"success": 0, "finished": 0, "empty_or_no_answer": 0, "median_finished_len": None})
    assert r["ship"] == "ckpt50" and not r["conditions"]["2c_median_finished_ge_300"]["pass"] and not r["conditions"]["2a_cwf_ge_0.9x_ckpt50"]["pass"]


def test_pooled_block_never_affects_decision(tmp_path):
    new = arm(200, 119)                                                  # ckpt50 by one on the 300
    big = {"ckpt50": arm(10, 0, ids=SIDS), "a2_s40": arm(100, 100, ids=SIDS)}  # pooled 400 would favour a2_s40 heavily
    d1, d2 = decide(tmp_path, CK, new, name="a.json"), decide(tmp_path, CK, new, screen=big, name="b.json")
    assert d1["SHIP"] == d2["SHIP"] == "ckpt50" and d1["decision"] == d2["decision"] and d1["headline"] == d2["headline"]
    assert d2["secondary_pooled_400"]["success"]["a2_s40"] == 219 and d2["secondary_pooled_400"]["success"]["ckpt50"] == 120
    assert d2["secondary_pooled_400"]["n"] == 400 and d2["secondary_pooled_400"]["label"].startswith("SECONDARY")
    win = arm(210, 130)
    d3 = decide(tmp_path, CK, win, screen={"ckpt50": arm(100, 100, ids=SIDS), "a2_s40": arm(0, 0, ids=SIDS)}, name="c.json")
    assert d3["SHIP"] == "a2_s40" and d3["secondary_pooled_400"]["success"]["diff_a2_s40_minus_ckpt50_pp"] < 0


def test_secondary_uses_committed_screen_a2_records(tmp_path):
    """The default screen input is the committed screen_a2 records (ckpt50 41/100, a2_s40 46/100 by the frozen scorer); here only ids and arms are checked."""
    rec = json.loads(SD.SCREEN_RECORDS.read_text())
    assert {"ckpt50", "a2_s40"} <= set(rec) and set(rec["ckpt50"]) == set(rec["a2_s40"]) == set(SIDS)
    assert MFE.launch_seeds(SD.SCREEN_SEEDS, SD.SCREEN_LAUNCH) == list(range(400120, 400220))


def test_records_refusals(tmp_path):
    rec = {"ckpt50": CK, "a2_s40": arm(210, 130)}
    docs = blocks(rec)
    with pytest.raises(AssertionError, match="overlap"):
        SD.run(docs + [docs[0]], ITEMS, SCREEN, SITEMS, gate=fake_gate)
    with pytest.raises(AssertionError, match="cover"):
        SD.run(docs[:2], ITEMS, SCREEN, SITEMS, gate=fake_gate)
    with pytest.raises(AssertionError, match="no arm"):
        SD.run([{"ckpt50": d["ckpt50"]} for d in docs], ITEMS, SCREEN, SITEMS, gate=fake_gate)
    with pytest.raises(AssertionError, match="overlap the ship"):
        SD.run(docs, ITEMS, SCREEN, ITEMS[:100], gate=fake_gate)
    with pytest.raises(AssertionError, match="300"):
        SD.run(docs, ITEMS[:200], SCREEN, SITEMS, gate=fake_gate)


def test_default_paths_and_rule_constants():
    assert SD.OUT_PATH == HERE / "out" / "SHIP_DECISION.json" and SD.SHIP_SEEDS == HERE / "out" / "ship300_seeds.json"
    assert (SD.NEW, SD.CHAMP, SD.N_SHIP, SD.MIN_MEDIAN_FIN) == ("a2_s40", "ckpt50", 300, 300)
    assert (float(SD.CWF_FRAC), float(SD.FINISH_MARGIN), float(SD.MAX_NOANS_FRAC)) == (0.9, 0.05, 0.1)
