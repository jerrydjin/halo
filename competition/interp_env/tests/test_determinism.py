"""Seed determinism: targets, ground truth, scripted trajectories and the regenerated SFT file are functions of the seeds alone."""
import hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import pytest

from toy import make_target
import interp_splits
from loop import run
from solver_r1 import SolverR1
from scorer import score

ENV = Path(__file__).resolve().parents[1]
# sha256 over json.dumps(..., sort_keys=True); equal to halo-staging/interp/{gt,targets}_heldout.json[:30] when pinned (4 Dec)
HELDOUT30_GT_SHA = "9c538a557a2916cf392b10dae503c8e5168008604c5ecd91c157e1b2677b3cfe"
HELDOUT30_PARAMS_SHA = "eff20f70f0e879c7cf36be14e6b57b3acbe56b9b0652919c155a1b6ea5dcf7e8"
R1_DATA_SHA256 = "a61864e17924d9497b513be48d4fcf5a4889e575a49bdbdc1ea40272f4a5bffc"   # sft/interp_round1.jsonl, 2322 rows, 14,002,481 bytes
sha = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("seed", [0, 1, 7700, 20000, 20029, 100000, 123456789])
def test_make_target_is_a_pure_function_of_the_seed(seed):
    (t1, g1), (t2, g2) = make_target(seed), make_target(seed)
    assert g1 == g2 and t1["target_output"] == t2["target_output"]
    assert all(np.array_equal(np.array(t1["params"][k]), np.array(t2["params"][k])) for k in t1["params"])


def test_neighbouring_seeds_give_different_targets():
    shapes = {sha(make_target(s)[0]["params"]) for s in range(20000, 20100)}
    assert len(shapes) == 100


def test_ground_truth_invariants():
    for s in list(range(20000, 20100)) + list(range(100000, 100100)):
        _, g = make_target(s)
        assert len(g["components"]) == 2 and g["components"][0].startswith("L1.") and g["components"][1].startswith("L2.")
        assert set(g["components"]).isdisjoint(g["distractor"]) and g["seed"] == s and g["gate"] in ("AND", "OR", "AND_NOT")


def test_heldout_30_equals_the_round1_eval_set():
    gts, params = [make_target(s)[1] for s in range(20000, 20030)], [make_target(s)[0]["params"] for s in range(20000, 20030)]
    assert sha(gts) == HELDOUT30_GT_SHA and sha(params) == HELDOUT30_PARAMS_SHA


def test_train_and_eval_seed_ranges_are_disjoint_and_checked():
    train, skipped = interp_splits.train_seeds(560)
    assert train[0] == 100000 and len(train) == 560 and skipped == 0
    chk = interp_splits.check(train)
    assert chk["pass"] and chk["seed_overlap"] == chk["exact_overlap"] == chk["struct_overlap"] == 0
    assert not set(train) & (set(interp_splits.HELDOUT) | set(interp_splits.FROZEN))
    assert interp_splits.check([20003, 100000])["seed_overlap"] == 1                       # negative control: the check can fail


def test_scripted_trajectories_are_deterministic():
    T = [make_target(s)[0] for s in range(20000, 20006)]
    caps = lambda r, n: 512
    a = run(list(T), SolverR1(4, 24, rng_seed=3), caps, log=lambda *_: None, rounds=4, limit=24)
    b = run(list(T), SolverR1(4, 24, rng_seed=3), caps, log=lambda *_: None, rounds=4, limit=24)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    c = run(list(T), SolverR1(4, 24, rng_seed=4), caps, log=lambda *_: None, rounds=4, limit=24)
    assert json.dumps(a, sort_keys=True) != json.dumps(c, sort_keys=True)                  # the solver seed does change styles
    ok = [score(make_target(r["seed"])[0], make_target(r["seed"])[1], r)["bucket"] for r in a]
    assert ok.count("success") >= 5                                                       # scripted gold solves (round 1: 552/560 on train seeds)


def test_regenerating_the_sft_file_is_byte_identical(tmp_path):
    """Rebuilds sft/interp_round1.jsonl from seeds alone (5 s on CPU) and compares its sha256 with the file round 1 trained on."""
    env = dict(os.environ, OUT_DIR=str(tmp_path))
    p = subprocess.run([sys.executable, str(ENV / "build_round1.py"), "560"], env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    out = (tmp_path / "interp_round1.jsonl").read_bytes()
    assert hashlib.sha256(out).hexdigest() == R1_DATA_SHA256
    stats = json.loads((tmp_path / "interp_round1_stats.json").read_text())
    assert (stats["trajectories"], stats["kept_success"], stats["rows"]) == (560, 552, 2322) and stats["split_check"]["pass"]
    assert len(out.splitlines()) == 2322
