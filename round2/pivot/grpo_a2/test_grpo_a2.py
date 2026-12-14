"""CPU tests for arm A2's fresh seeds (fresh_seeds_a2.py, the pure parts: no staging) and groups (build_a2_groups.py on synthetic records)."""
import collections, hashlib, json, sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import fresh_seeds_a2 as FA  # noqa: E402
import build_a2_groups as BG  # noqa: E402
import fresh_seeds_r2 as FR  # noqa: E402


# ---- seeds -----------------------------------------------------------------------------------------------------------------------------------
def fake_ctx(known=(), ev_ex=(), ev_st=(), other_ex=()):
    """Targets whose exact hash is seed // 3 (so neighbours collide) and structural hash seed % 1000."""
    return dict(make_target=lambda s: (("t", s // 3), ("g", s % 1000)), exact_h=lambda t: t[1], struct_h=lambda g: g[1], known_all=set(known),
                ev_ex=set(ev_ex), ev_st=set(ev_st), other_ex=set(other_ex))


def legacy_r2_loop(n, base, make_target, exact_h, struct_h, known_all, ev_ex, ev_st, oth_ex, pool_ex):
    """fresh_seeds_r2.main's loop before `scan` was factored out (kept verbatim to prove arm A's output is unchanged)."""
    skipped = collections.Counter(); picked = []; own = set(); s = base
    while len(picked) < n:
        t, g = make_target(s); e, st_ = exact_h(t), struct_h(g)
        if s in known_all: skipped["integer_known"] += 1
        elif e in ev_ex: skipped["exact_eval"] += 1
        elif st_ in ev_st: skipped["struct_eval"] += 1
        elif e in oth_ex or e in pool_ex or e in own: skipped["exact_other_pool_or_dup"] += 1
        else: picked.append(s); own.add(e)
        s += 1
    return picked, skipped


def test_r2_scan_matches_the_legacy_loop():
    c = fake_ctx(known={330005, 330100}, ev_ex={110010}, ev_st={7, 8}, other_ex={110020})
    for n in (1, 50, 300):
        got = FR.scan(n, 330000, c["make_target"], c["exact_h"], c["struct_h"], c["known_all"], c["ev_ex"], c["ev_st"], c["other_ex"] | {110030})
        want = legacy_r2_loop(n, 330000, c["make_target"], c["exact_h"], c["struct_h"], c["known_all"], c["ev_ex"], c["ev_st"], c["other_ex"], {110030})
        assert got == want


def test_a2_pick_rejections_and_range():
    # exact hash = seed // 3: 340000-340001 -> 113333, 340002-340004 -> 113334, 340299-340301 -> 113433
    a_seeds = {330000, 340002, 340301}
    items, sk = FA.pick(200, fake_ctx(known={340001}), a_seeds)
    seeds = [it["seed"] for it in items]
    assert len(seeds) == 200 and seeds[0] == 340000 and max(seeds) < 400000
    assert not {340001, 340002, 340003, 340004, 340299, 340300, 340301} & set(seeds)
    assert sk["integer_known"] == 1                               # 340001
    assert sk["integer_arm_a"] == 2                               # 340002, 340301: the integer rule fires before the hash rule
    assert sk["exact_arm_a"] == 4                                 # 340003, 340004, 340299, 340300 share an arm-A seed's exact hash
    assert len({s // 3 for s in seeds}) == len(seeds)             # FULL-tier exact hashes unique
    assert [it["stratum"] for it in items[:36]] == FR.SCHED and items[36]["stratum"] == FR.SCHED[0]


def test_a2_pick_integer_rule_fires():
    items, sk = FA.pick(5, fake_ctx(), {340000, 340003})          # both arm-A integers; 340003's hash 113334 differs from 340000's 113333
    assert sk["integer_arm_a"] >= 1 and not {340000, 340003} & {it["seed"] for it in items}


def test_a2_pick_refuses_leaving_the_range():
    with pytest.raises(AssertionError, match="leave"):
        FA.pick(10, fake_ctx(known=set(range(399990, 400050))), set(), base=399990)


def test_leak_report_counts():
    items = [{"seed": 340000, "stratum": "L3-full"}, {"seed": 340007, "stratum": "L1-full"}]
    rep = FA.leak_report(items, collections.Counter(integer_known=3, exact_arm_a=2), 600, {"pass": True})
    assert rep["min_seed"] == 340000 and rep["max_seed"] == 340007 and rep["rejected"] == {"exact_arm_a": 2, "integer_known": 3}
    assert rep["rejected_total"] == 5 and rep["scanned"] == 7 and rep["out_of_range"] == 0 and rep["arm_a_sampled_seeds"] == 600


def test_arm_a_seed_file_and_constants():
    a = FA.arm_a_seeds()
    assert len(a) == 1000 and min(a) == 330000 and max(a) < 340000
    assert (FA.BASE, FA.SEED_END, FA.N_POOL, FA.LAUNCH_N) == (340000, 400000, 1200, 600)
    assert FA.POOL_PATH == HERE / "out" / "a2_seed_pool.json" and FA.SEEDS_PATH == HERE / "out" / "a2_seeds.json" and FA.LEAK_PATH == HERE / "out" / "a2_leak_report.json"


def test_launch_prefix_shape_matches_r2(tmp_path):
    items = [{"seed": 340000 + i, "stratum": FR.SCHED[i % 36]} for i in range(10)]
    pool = tmp_path / "pool.json"; pool.write_text(json.dumps({"items": items, "sha256": hashlib.sha256(json.dumps(items).encode()).hexdigest()}))
    o = FR.items_for_launch(6, pool_path=pool, out_path=tmp_path / "a2_seeds.json")
    d = json.loads((tmp_path / "a2_seeds.json").read_text())
    assert set(d) == set(json.loads((HERE.parent / "grpo_r2" / "out" / "r2_seeds.json").read_text())) and d["items"] == items[:6] and o["n"] == 6
    sys.path.insert(0, str(HERE.parent / "grpo_r2")); import r2_sample_stage as R
    assert R.read_seeds(tmp_path / "a2_seeds.json") == items[:6]                    # the sampler accepts it


# ---- groups ----------------------------------------------------------------------------------------------------------------------------------
def item(seed, stratum):
    return {"id": f"pv-{stratum}-{seed}", "seed": seed, "stratum": stratum, "prompt": f"prompt {seed}"}


def classify(it, r):
    """Synthetic scorer: text 'OK' is correct; 'NOFIN' is an EOS record the scorer calls unfinished."""
    return {"ok": r["text"] == "OK", "finished": r["text"] != "NOFIN", "reason": r["text"].lower()}


def cmsg(text):
    return {"role": "assistant", "content": text}


def rec(seed, j, text, finished=True, n=100, stratum="L3-full"):
    return {"id": f"pv-{stratum}-{seed}", "seed": seed, "stratum": stratum, "j": j, "text": text, "finished": finished,
            "finish_reason": "stop" if finished else "length", "n_tokens": n if finished else 4096}


def group(seed, spec, stratum="L3-full"):
    """spec: one char per j: C correct, W wrong, T truncated, N EOS-but-unfinished."""
    m = {"C": ("OK", True), "W": ("BAD", True), "T": ("OK", False), "N": ("NOFIN", True)}
    return [rec(seed, j, m[c][0], m[c][1], 100 + 10 * j, stratum) for j, c in enumerate(spec)]


def run(recs, **kw):
    return BG.build(recs, classify, item, cmsg, **kw)


def test_masking_and_rewards():
    rows, meta, st = run(group(340000, "CTWT"))
    assert len(rows) == 1 and rows[0]["rewards"] == [1.0, 0.0] and meta[0]["j"] == [0, 2] and meta[0]["masked_j"] == [1, 3]
    assert [c[0]["content"] for c in rows[0]["completions"]] == ["OK", "BAD"]              # the truncated 'OK' texts appear nowhere
    assert meta[0]["n_tokens"] == [100, 120] and 4096 not in meta[0]["n_tokens"]
    assert st["total"]["rollouts"] == 4 and st["total"]["masked_truncated"] == 2 and st["total"]["masked_fraction"] == 0.5


def test_reward_is_correctness_only():
    rows, meta, _ = run(group(340000, "CWCN"))
    assert rows[0]["rewards"] == [1.0, 0.0, 1.0, 0.0] and set(rows[0]["rewards"]) <= {0.0, 1.0}   # no brevity term: equal rewards for correct ones
    assert meta[0]["reasons"] == ["ok", "bad", "ok", "nofin"]
    assert BG.reward({"ok": True, "finished": False}) == 0.0 and BG.reward({"ok": True, "finished": True}) == 1.0 and BG.reward({"ok": False, "finished": True}) == 0.0


def test_variable_group_sizes_and_skip_rules():
    recs = (group(340000, "CWWW") + group(340001, "CWT") + group(340002, "CTTT") + group(340003, "TTTT") + group(340004, "WWTW")
            + group(340005, "CCCT") + group(340006, "CW") + group(340007, "TCWT"))
    rows, meta, st = run(recs)
    assert [m["seed"] for m in meta] == [340000, 340001, 340006, 340007]
    assert [len(r["completions"]) for r in rows] == [4, 2, 2, 2] and all(len(r["completions"]) == len(r["rewards"]) for r in rows)
    cat = st["total"]["categories"]
    assert {k: v["n"] for k, v in cat.items()} == {"skipped_lt2_nontrunc": 2, "all_wrong": 1, "all_right": 1, "usable": 4} and st["usable"] == 4
    assert cat["usable"]["pct_of_groups"] == 50.0 and cat["all_wrong"]["pct_of_groups"] == 12.5
    assert BG.categorize([]) == BG.categorize([1.0]) == "skipped_lt2_nontrunc" and BG.categorize([0.0, 0.0]) == "all_wrong"


def test_strata_and_report_fractions():
    recs = group(340000, "CWTT") + group(340001, "TTTT", "L3-mid") + group(340002, "CWWW", "L2-full") + group(340003, "CWCW", "L3-mid")
    rows, meta, st = run(recs)
    assert st["dropped_stratum"] == {"L2-full": 1} and [m["stratum"] for m in meta] == ["L3-full", "L3-mid"]
    assert st["total"]["rollouts"] == 12 and st["total"]["masked_truncated"] == 6 and st["total"]["masked_fraction"] == 0.5
    mid = st["per_stratum"]["L3-mid"]
    assert mid["rollouts"] == 8 and mid["masked_fraction"] == 0.5 and mid["categories"]["skipped_lt2_nontrunc"]["pct_of_groups"] == 50.0
    assert st["completion_tokens"]["all"]["n"] == 12 and st["completion_tokens"]["non_truncated"]["max"] == 130
    assert st["completion_tokens"]["kept"]["n"] == 6


def test_seed_guards():
    with pytest.raises(AssertionError, match="seed leak"):
        run(group(339999, "CW"))
    with pytest.raises(AssertionError, match="seed leak"):
        run(group(400000, "CW"))
    with pytest.raises(AssertionError, match="seed leak"):
        run(group(340010, "CW"), arm_a_seeds={340010})
    with pytest.raises(AssertionError, match="prompt leak"):
        run(group(340010, "CW"), bad_prompt_hashes={hashlib.sha256(b"prompt 340010").hexdigest()})
    with pytest.raises(AssertionError, match="duplicate j"):
        run(group(340010, "CW") + group(340010, "C"))
    assert run(group(339999, "CC"))[0] == []                                                    # a skipped group is never seed-checked


def test_main_writes_report_and_expect(tmp_path):
    recs = group(340000, "CWTT") + group(340001, "WWWW") + group(340002, "CWWC") + [dict(rec(340003, 0, "x"), finish_reason="error")]
    sp = tmp_path / "samples.jsonl"; sp.write_text("".join(json.dumps(r) + "\n" for r in recs))
    def render(rows, meta):
        return [{"prompt": r["prompt"][0]["content"], "completions": [c[0]["content"] for c in r["completions"]], "rewards": r["rewards"],
                 "meta": {"seed": m["seed"]}} for r, m in zip(rows, meta)], {"ok": True}
    rep = BG.main([str(sp), "--out", str(tmp_path / "out"), "--data-dir", str(tmp_path / "data")], callables=(classify, item, cmsg, set()), render=render)
    data = tmp_path / "data" / "a2_groups.jsonl"; exp = json.loads((tmp_path / "data" / "a2_groups_expect.json").read_text())
    assert exp == {"sha256": hashlib.sha256(data.read_bytes()).hexdigest(), "rows": 2} == {"sha256": rep["row_sha256"], "rows": rep["rows"]}
    assert data.read_bytes() == (tmp_path / "out" / "a2_groups.jsonl").read_bytes()
    saved = json.loads((tmp_path / "out" / "A2_GROUPS_REPORT.json").read_text())
    assert saved["n_error_records_dropped"] == 1 and saved["total_rollouts"] == 12 and saved["masked_truncated"] == 2 and saved["masked_fraction"] == round(2 / 12, 4)
    assert saved["usable"] == 2 and saved["group_categories"]["all_wrong"]["n"] == 1 and saved["group_sizes"] == {"2": 1, "4": 1}
    assert {"completion_tokens", "per_stratum", "row_sha256", "rows"} <= set(saved)
    with pytest.raises(AssertionError):
        BG.main([str(sp), "--out", str(tmp_path / "o2"), "--data-dir", str(tmp_path / "d2")], callables=(classify, item, cmsg, set()),
                render=lambda rows, meta: (rows, {"ok": False}))
    assert not (tmp_path / "d2").exists()                                                       # a failed equivalence check publishes nothing
