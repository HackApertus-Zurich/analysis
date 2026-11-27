import json

import pandas as pd

from autoresearch import extract as ex
from autoresearch import harness as h
from autoresearch import pairs as pr

FIELDS = [
    {"id": "CB_role", "key": "role", "kind": "llm", "inputs": ["full_text"], "question": "q1",
     "answer": "enum[appellant,not_a_party]", "model": "m", "batch": "CB"},
    {"id": "CB_remand", "key": "remand", "kind": "llm", "inputs": ["full_text"], "question": "q2",
     "answer": "bool", "model": "m", "batch": "CB"},
    {"id": "CB_n", "key": "n", "kind": "llm", "inputs": ["full_text"], "question": "q3",
     "answer": "int", "model": "m", "batch": "CB"},
]


def test_parse_value_types():
    assert ex.parse_value("Not a party", "enum[appellant,not_a_party]") == "not_a_party"
    assert ex.parse_value("other", "enum[appellant,not_a_party]") is None
    assert ex.parse_value("Ja", "bool") is True and ex.parse_value(False, "bool") is False
    assert ex.parse_value("maybe", "bool") is None
    assert ex.parse_value("3", "int") == 3 and ex.parse_value(2.5, "int") is None
    assert ex.parse_value(None, "bool") is None


def test_parse_reply_tolerates_noise_and_nulls_failures():
    out = ex.parse_reply('Hier: {"role": "appellant", "remand": "vielleicht"} ok', FIELDS)
    assert out == {"CB_role": "appellant", "CB_remand": None, "CB_n": None}
    assert ex.parse_reply("no json", FIELDS) == {"CB_role": None, "CB_remand": None, "CB_n": None}


class FakeClient:
    def __init__(self, replies):
        self.replies, self.n = replies, 0

    def complete(self, messages, max_tokens=0):
        self.n += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def rate_limit_summary(self):
        return {}


def test_extract_writes_per_field_cache_counts_failures_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "CACHE", tmp_path)
    rows = pd.DataFrame({"docket_number": ["a", "b", "c"], "full_text": ["t"] * 3})
    c = FakeClient(['{"role":"appellant","remand":true,"n":1}', '{"role":"x","remand":false,"n":2}',
                    RuntimeError("HTTP 429"), "garbage"])
    st = ex.extract(FIELDS, rows, c, sleep=lambda s: None)
    assert st["calls"] == 3 and st["transport_failures"] == 1 and not st["aborted"]
    assert st["parse_failures"] == {"CB_role": 2, "CB_remand": 1, "CB_n": 1}
    got = h.read_llm_cache(FIELDS[0], ["a", "b", "c"])
    assert got["a"] == "appellant" and pd.isna(got["b"]) and pd.isna(got["c"])
    lines = [json.loads(x) for x in h.llm_cache_path(FIELDS[1]).read_text().splitlines()]
    assert len(lines) == 3
    st2 = ex.extract(FIELDS, rows, FakeClient([]), sleep=lambda s: None)
    assert st2["rows_todo"] == 0 or st2["calls"] == 0


def test_extract_aborts_after_sustained_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "CACHE", tmp_path)
    rows = pd.DataFrame({"docket_number": list("abcdefgh"), "full_text": ["t"] * 8})
    c = FakeClient([RuntimeError("HTTP 429")] * 50)
    st = ex.extract(FIELDS, rows, c, sleep=lambda s: None)
    assert st["aborted"] and st["calls"] == 0 and c.n < 15


def test_pairs_match_on_area_outcome_language_without_reuse():
    tr = pd.DataFrame({
        "docket_number": ["p1", "p2", "n1", "n2", "n3", "n4"],
        "y": [1, 1, 0, 0, 0, 0],
        "area": ["accident"] * 5 + ["disability"],
        "outcome": ["approved"] * 4 + ["dismissed", "approved"],
        "language": ["de", "de", "de", "de", "de", "de"],
        "full_text": ["unfall rente suva kausalität", "unfall integritätsentschädigung suva",
                      "unfall rente suva kausalität gutachten", "integritätsentschädigung unfall suva",
                      "unfall rente suva kausalität", "invalidität rente"],
    })
    p = {x["positive"]: x for x in pr.build_pairs(tr)}
    assert p["p1"]["negative"] == "n1" and p["p2"]["negative"] == "n2"


def test_pairs_relax_constraints_and_record_level():
    tr = pd.DataFrame({
        "docket_number": ["p1", "p2", "n1", "n2"],
        "y": [1, 1, 0, 0],
        "area": ["accident"] * 4,
        "outcome": ["approved", "approved", "approved", "dismissed"],
        "language": ["de", "fr", "de", "de"],
        "full_text": ["unfall rente suva", "accident rente suva", "unfall rente", "unfall suva"],
    })
    p = {x["positive"]: x for x in pr.build_pairs(tr)}
    assert (p["p1"]["negative"], p["p1"]["level"]) == ("n1", 0)
    assert p["p2"]["negative"] == "n2" and p["p2"]["level"] == 3


def test_non_retryable_4xx_stored_null_and_not_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "CACHE", tmp_path)
    rows = pd.DataFrame({"docket_number": ["a", "b"], "full_text": ["t"] * 2})
    c = FakeClient([RuntimeError("LLM call failed: HTTP 400 bad"), '{"role":"appellant","remand":true,"n":1}'])
    st = ex.extract(FIELDS, rows, c, sleep=lambda s: None)
    assert c.n == 2 and st["calls"] == 2 and not st["aborted"]
    recs = [json.loads(x) for x in h.llm_cache_path(FIELDS[0]).read_text().splitlines()]
    assert any(r["value"] is None and r["error"] == "HTTP 400" for r in recs)


def test_max_calls_caps_http_attempts_including_retries(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "CACHE", tmp_path)
    rows = pd.DataFrame({"docket_number": list("abcd"), "full_text": ["t"] * 4})
    c = FakeClient([RuntimeError("HTTP 429")] * 3 + ['{"role":"appellant","remand":true,"n":1}'] * 10)
    st = ex.extract(FIELDS, rows, c, max_calls=5, sleep=lambda s: None)
    assert c.n == 5 and st["capped"]


def test_batch_hash_changes_when_any_member_changes():
    def group(q):
        return [dict(FIELDS[0], question=q), dict(FIELDS[1])]
    g1, g2 = group("q1"), group("changed")
    for g in (g1, g2):
        sig = h.batch_signature(g)
        for f in g:
            f["batch_sig"] = sig
    assert h.feature_hash(g1[1]) != h.feature_hash(g2[1])
    assert h.feature_hash(g1[1]) == h.feature_hash(dict(g1[1]))


def test_int_rejects_nan_and_inf():
    for bad in (float("nan"), float("inf"), "nan", "inf"):
        assert ex.parse_value(bad, "int") is None


def test_client_has_no_internal_retries():
    assert ex.make_client("k", "m").max_retries == 0


def test_auth_error_aborts_without_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "CACHE", tmp_path)
    rows = pd.DataFrame({"docket_number": list("abc"), "full_text": ["t"] * 3})
    for code in (401, 403, 404):
        c = FakeClient([RuntimeError(f"LLM call failed: HTTP {code} x")] * 10)
        st = ex.extract(FIELDS, rows, c, sleep=lambda s: None)
        assert st["aborted"] and st["fatal"] == f"HTTP {code}"
        assert not h.llm_cache_path(FIELDS[0]).exists() or h.llm_cache_path(FIELDS[0]).read_text() == ""


def _cache_lines(f):
    p = h.llm_cache_path(f)
    return p.read_text().splitlines() if p.exists() else []


def test_request_wide_400_aborts_and_writes_no_nulls(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "CACHE", tmp_path)
    rows = pd.DataFrame({"docket_number": list("abcdefgh"), "full_text": ["t"] * 8})
    c = FakeClient([RuntimeError("LLM call failed: HTTP 400 bad model")] * 20)
    st = ex.extract(FIELDS, rows, c, sleep=lambda s: None)
    assert st["aborted"] and "request-wide" in st["fatal"]
    assert _cache_lines(FIELDS[0]) == []


def test_isolated_400_nulls_are_written_after_a_sane_run(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "CACHE", tmp_path)
    rows = pd.DataFrame({"docket_number": list("abcdefghijkl"), "full_text": ["t"] * 12})
    ok = '{"role":"appellant","remand":true,"n":1}'
    c = FakeClient([RuntimeError("HTTP 422 x")] + [ok] * 11)
    st = ex.extract(FIELDS, rows, c, sleep=lambda s: None)
    assert not st["aborted"] and len(_cache_lines(FIELDS[0])) == 12


def test_rate_over_20_percent_after_10_rows_aborts(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "CACHE", tmp_path)
    rows = pd.DataFrame({"docket_number": [f"r{i}" for i in range(20)], "full_text": ["t"] * 20})
    ok = '{"role":"appellant","remand":true,"n":1}'
    e = RuntimeError("HTTP 400 x")
    c = FakeClient([ok, e, ok, e, ok, ok, e, ok, ok, ok, ok, e] + [e] * 8)
    monkeypatch.setattr(ex, "CONCURRENCY", 1)
    st = ex.extract(FIELDS, rows, c, sleep=lambda s: None)
    assert st["aborted"]
    assert not any('"error"' in x for x in _cache_lines(FIELDS[0]))
