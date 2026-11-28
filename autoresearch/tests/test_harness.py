import numpy as np
import pandas as pd
import pytest

from autoresearch import harness as h


@pytest.fixture(scope="module")
def pools():
    return h.load_pools()


def test_split_counts_and_no_leakage(pools):
    train, test, _, lab = pools
    assert (len(lab), lab.y.sum()) == (469, 80)
    assert (len(train), train.y.sum()) == (290, 50)
    assert (len(test), test.y.sum()) == (179, 30)
    assert train.decision_date.max() < test.decision_date.min()
    assert not set(train.docket_number) & set(test.docket_number)
    assert set(lab.language) <= {"de", "fr"}


def test_metrics_toy():
    y = [1, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    s = [9, 1, 2, 8, 3, 4, 5, 6, 7, 0]
    assert h.pu_auc([1, 0, 1, 0], [4, 3, 2, 1]) == 0.75
    assert h.pu_ap([1, 0], [2, 1]) == 1.0
    r = h.recall_at_k(y, s, ["q"] * 10)
    assert r["q"][20] == 1.0 and r["q"][50] == 1.0
    r = h.recall_at_k([1, 1, 0, 0], [4, 1, 3, 2], ["a", "a", "a", "a"])
    assert r["a"][50] == 0.5


def test_oof_deterministic_and_empty():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(20), np.zeros(80)].astype(int)
    X = pd.DataFrame({"a": y + rng.normal(0, 1, 100), "b": rng.normal(size=100)})
    assert np.array_equal(h.oof_scores(X, y), h.oof_scores(X, y))
    assert h.cv_pu_auc(X, y) > 0.6
    assert h.cv_pu_auc(X.iloc[:, :0], y) == 0.5


def _toy(n=300, seed=1):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    good = np.where(rng.random(n) < 0.8, y, 1 - y)
    noise = (rng.random(n) < 0.5).astype(int)
    return y, pd.Series(good), pd.Series(noise)


def test_acceptance_accepts_signal_rejects_noise():
    y, good, noise = _toy()
    kept = pd.DataFrame(index=range(len(y)))
    assert h.acceptance(kept, good, y, n=200)["accepted"]
    r = h.acceptance(kept, noise, y, n=200)
    assert not r["accepted"] and not (r["checks"]["enrichment"] and r["checks"]["gain"])


def test_acceptance_redundancy_and_coverage():
    y, good, _ = _toy()
    kept = pd.DataFrame({"k": good.to_numpy()})
    r = h.acceptance(kept, good, y, n=100)
    assert not r["checks"]["redundancy"] and not r["accepted"]
    r = h.acceptance(pd.DataFrame(index=range(len(y))), pd.Series(np.ones(len(y))), y, n=100)
    assert not r["checks"]["coverage"]


def test_allowlist_enforced():
    ok = {"id": "F1", "kind": "regex", "inputs": ["full_text"], "pattern": "x"}
    h.validate_feature(ok)
    for bad in ("docket_number", "decision_date", "legal_area", "marked_for_publication"):
        with pytest.raises(ValueError):
            h.validate_feature({**ok, "inputs": [bad]})
    with pytest.raises(ValueError):
        h.validate_feature({**ok, "kind": "magic"})


def test_non_null_rule():
    t = pd.DataFrame({"outcome": ["a"] * 80 + [None] * 20, "title": ["t"] * 100})
    f = {"id": "F1", "kind": "field", "inputs": ["outcome"]}
    with pytest.raises(ValueError, match="85%"):
        h.validate_feature(f, t)
    h.validate_feature({**f, "inputs": ["title"]}, t)


def test_compute_regex_enum_and_llm_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "target_pool", lambda: pd.DataFrame({"full_text": ["t"], "outcome": ["o"]}))
    df = pd.DataFrame({"docket_number": ["a", "b"], "full_text": ["Suva", "x"], "outcome": ["approved", "dismissed"]})
    f = {"id": "F1", "kind": "regex", "inputs": ["full_text"], "pattern": "suva", "answer": "bool"}
    assert h.compute_feature(f, df)["F1"].tolist() == [1.0, 0.0]
    e = {"id": "F2", "kind": "field", "inputs": ["outcome"], "answer": "enum[approved,dismissed]"}
    assert h.compute_feature(e, df)["F2=approved"].tolist() == [1.0, 0.0]
    monkeypatch.setattr(h, "CACHE", tmp_path)
    L = {"id": "F3", "kind": "llm", "inputs": ["full_text"], "question": "q", "answer": "bool", "model": "m"}
    p = h.llm_cache_path(L)
    p.parent.mkdir(parents=True)
    p.write_text('{"docket": "a", "value": true}\n{"docket": "b", "value": false}\n')
    assert h.compute_feature(L, df)["F3"].tolist() == [1.0, 0.0]
    assert h.read_llm_cache({**L, "question": "other"}, ["a"]).isna().all()


def test_ledger(tmp_path):
    p = tmp_path / "l.tsv"
    h.append_ledger({"iteration": 1, "feature": "F1", "decision": "drop"}, p)
    h.append_ledger({"iteration": 2, "feature": "F2", "decision": "keep"}, p)
    lines = p.read_text().splitlines()
    assert len(lines) == 3 and lines[0].startswith("iteration\t")


def test_compute_enforces_non_null_on_target(monkeypatch):
    t = pd.DataFrame({"appealed_court_raw": [None] * 90 + ["x"] * 10, "full_text": ["t"] * 100})
    monkeypatch.setattr(h, "target_pool", lambda: t)
    df = pd.DataFrame({"docket_number": ["a"], "appealed_court_raw": ["x"], "full_text": ["t"]})
    f = {"id": "F1", "kind": "field", "inputs": ["appealed_court_raw"], "answer": "bool"}
    with pytest.raises(ValueError, match="85%"):
        h.compute_feature(f, df)
    with pytest.raises(ValueError, match="85%"):
        h.build_matrix([f], df)
    ok = {"id": "F2", "kind": "regex", "inputs": ["full_text"], "pattern": "t"}
    assert h.compute_feature(ok, df)["F2"].tolist() == [1.0]


def test_constant_kept_column_is_redundant():
    y, good, _ = _toy()
    kept = pd.DataFrame({"const": np.ones(len(y))})
    r = h.acceptance(kept, good, y, n=100)
    assert not r["checks"]["redundancy"] and not r["accepted"]


def test_recall_ties_fractional():
    assert h.recall_at_k([1, 0], [1, 1], ["a", "a"])["a"][50] == 0.5
    assert h.recall_at_k([1, 0, 0, 0], [1, 1, 1, 1], ["a"] * 4)["a"][50] == 0.5


def test_blank_strings_count_as_null_in_non_null_rule():
    target = pd.DataFrame({"chamber": ["x"] * 80 + ["", "  ", None] * 7})  # 80 of 101 usable
    f = {"id": "T", "kind": "field", "inputs": ["chamber"]}
    with pytest.raises(ValueError, match="non-null on 79%"):
        h.validate_feature(f, target)
