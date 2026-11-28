import json

import numpy as np
import pandas as pd
import pytest

from autoresearch import harness as h
from autoresearch import loop


def _toy(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.2
    sig = np.where(y, rng.random(n) < 0.8, rng.random(n) < 0.2)
    return pd.DataFrame({"docket_number": [f"d{i}" for i in range(n)], "y": y.astype(int),
                         "full_text": np.where(sig, "hit", "miss")})


REGEX = {"id": "F900", "hypothesis": "H900", "kind": "regex", "inputs": ["full_text"],
         "pattern": "hit", "answer": "bool", "status": "candidate"}
KEPT = {"id": "F901", "kind": "regex", "inputs": ["full_text"], "pattern": "zzz", "answer": "bool",
        "status": "kept"}


@pytest.fixture(autouse=True)
def _stub(monkeypatch, tmp_path):
    monkeypatch.setattr(h, "target_pool", lambda: pd.DataFrame({"full_text": ["t"]}))
    monkeypatch.setattr(h, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(h, "N_BOOT", 50)


def test_parse_agree():
    assert loop.parse_agree("8/10") == (8, 10)
    for bad in ("", "8", "8/9", "11/10", "x/10"):
        with pytest.raises(ValueError):
            loop.parse_agree(bad)


def test_low_agreement_blocks_acceptance(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("acceptance must not run")
    monkeypatch.setattr(h, "acceptance", boom)
    row, ctx, res = loop.evaluate(REGEX, [REGEX, KEPT], _toy(), "7/10", 4)
    assert res is None and row["decision"] == "dropped: extraction"
    assert "pu_auc_after" not in row and ctx["kept_set"] == "F901"


def test_decision_comes_from_acceptance_and_kept_set_recorded(tmp_path):
    row, ctx, res = loop.evaluate(REGEX, [REGEX, KEPT], _toy(), "9/10", 5)
    assert row["decision"] == ("kept" if res["accepted"] else "rejected")
    assert row["apertus_calls"] == 0
    loop.append_kept_log(ctx, tmp_path / "k.tsv")
    loop.append_kept_log(ctx, tmp_path / "k.tsv")
    lines = (tmp_path / "k.tsv").read_text().splitlines()
    assert lines == ["iteration\tfeature\tkept_set", "5\tF900\tF901", "5\tF900\tF901"]


def test_apertus_calls_from_run_log():
    f = {"id": "F902", "kind": "llm", "inputs": ["full_text"], "question": "q?", "answer": "bool",
         "model": "m"}
    with pytest.raises(RuntimeError):
        loop.apertus_calls(f)
    loop.log_run([f], "train", {"calls": 290, "aborted": False})
    loop.log_run([f], "train", {"calls": 3, "aborted": True})
    loop.log_run([f], "test", {"calls": 179, "aborted": False})
    assert loop.apertus_calls(f) == 293
    assert json.loads(loop.runs_path(f).read_text().splitlines()[0])["split"] == "train"


def test_curation_features_excluded_from_kept_set():
    cur = KEPT | {"id": "F903", "curation": True}
    row, ctx, _ = loop.evaluate(REGEX, [REGEX, KEPT, cur], _toy(), "9/10", 6)
    assert ctx["kept_set"] == "F901"


def test_enum_level_selects_binary_column(monkeypatch):
    df = _toy(6)
    f = {"id": "F904", "kind": "llm", "inputs": ["full_text"], "question": "q", "answer": "enum[a,b,c]",
         "model": "m", "level": ["a", "c"]}
    vals = pd.Series(["a", "b", "c", None, "b", "a"], index=df["docket_number"], dtype=object)
    monkeypatch.setattr(h, "read_llm_cache", lambda f, d: vals)
    assert loop.feature_col(f, df).tolist() == [1, 0, 1, 0, 0, 1]
    with pytest.raises(ValueError):
        loop.feature_col(f | {"level": None}, df)
    with pytest.raises(ValueError):
        loop.feature_col(f | {"level": ["z"]}, df)


def test_alias_reads_source_cache_with_own_level(monkeypatch):
    df = _toy(4)
    src = {"id": "F905", "kind": "llm", "inputs": ["full_text"], "question": "q", "answer": "enum[a,b]",
           "model": "m", "level": ["a"]}
    alias = {"id": "F906", "alias_of": "F905", "kind": "llm", "inputs": ["full_text"], "level": ["b"]}
    monkeypatch.setattr(h, "load_features", lambda: [src, alias])
    vals = pd.Series(["a", "b", "b", None], index=df["docket_number"], dtype=object)
    monkeypatch.setattr(h, "read_llm_cache", lambda f, d: vals)
    assert loop.feature_col(alias, df).tolist() == [0, 1, 1, 0]
    assert loop.apertus_calls(alias) == 0
