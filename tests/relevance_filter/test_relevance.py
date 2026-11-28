import json

import numpy as np
import pandas as pd
import pytest

from relevance_filter import relevance as R


@pytest.fixture(scope="module")
def data():
    df = R.load_dataset()
    pos = R.load_positive_dockets(df)
    lab = R.add_rule_score(R.gate(R.labeled_window(df)))
    return df, pos, lab


def test_parse_docket():
    assert R.parse_docket("8C_531/2025") == "8C_531/2025"
    assert R.parse_docket("BGer-Urteil 458/2025 vom 18. November 2025") is None
    assert R.parse_docket("Entscheid des Kantonsgerichts Basel-Landschaft vom 5. Februar 2026") is None
    assert R.docket_from_filename("Export_8C_176_2025 3.html") == "8C_176/2025"
    assert R.docket_from_filename("Export_9C_65_2025.html") == "9C_65/2025"


def test_bare_docket_resolves_by_date_across_divisions(data, caplog):
    df, pos, _ = data
    cell = "BGer-Urteil 458/2025 vom 18. November 2025"
    assert R.parse_bare_docket(cell) == ("458", "2025", "2025-11-18")
    with caplog.at_level("INFO", logger="relevance"):
        assert R.resolve_bare_docket(cell, df) == "8C_458/2025"
    assert "inferred docket 8C_458/2025" in caplog.text
    assert "8C_458/2025" in pos
    toy = pd.DataFrame({"docket_number": ["9C_7/2025", "8C_7/2025"], "decision_date": ["2025-01-02", "2025-01-02"]})
    assert R.resolve_bare_docket("Urteil 7/2025 vom 2. Januar 2025", toy) is None  # ambiguous
    assert R.resolve_bare_docket("Urteil 7/2025 vom 3. Januar 2025", toy) is None  # no date match
    assert R.resolve_bare_docket("Urteil 7/2025 vom 31. Februar 2025", toy) is None  # invalid date
    one = toy.iloc[[0]]
    assert R.resolve_bare_docket("Urteil 7/2025 vom 2. Januar 2025", one) == "9C_7/2025"
    assert R.resolve_bare_docket("arrêt 7/2025 du 2 janvier 2025", one) is None  # unsupported phrasing


def test_positives_and_windows(data):
    df, pos, lab = data
    assert len(pos) == 82
    assert df["duplicate_of"].isna().all()
    assert len(lab) == 5684
    assert lab["docket_number"].isin(pos).sum() == 82
    assert len(R.target_window(df)) == 2011


def test_gate_recall_on_real_data(data):
    _, pos, lab = data
    g = R.gate_recall(lab, pos)
    assert g["recall"] == 1.0
    assert g["gated"] < 700


def test_gate_robust_to_missing_legal_area(data):
    df, pos, lab = data
    blank = R.add_rule_score(R.gate(R.blank_legal_area(R.labeled_window(df))))
    g, gb = R.gate_recall(lab, pos), R.gate_recall(blank, pos)
    assert gb["recall"] == 1.0
    assert abs(gb["gated"] - g["gated"]) <= 5
    assert (lab["rule_score"] - blank["rule_score"]).abs().mean() < 1.0


def test_null_area_row_scores_like_identical_row_with_area():
    row = pd.Series({"docket_number": "8C_1/2025", "title": "Unfallversicherung (Kausalzusammenhang)",
                     "legal_area": "Unfallversicherung", "full_text": "x" * 100, "outcome": "approved"})
    blank = row.copy()
    blank["legal_area"] = None
    assert R.rule_score_row(row) == R.rule_score_row(blank)
    assert R.gate_reason(blank) is not None
    other = row.copy()
    other["title"], other["legal_area"] = "Steuern", None
    assert R.gate_reason(other) is None


def test_8f_revision_follows_title_not_docket():
    base = {"docket_number": "8F_1/2026", "legal_area": None, "full_text": "Revision"}
    assert R.gate_reason(pd.Series({**base, "title": "Invalidenversicherung (Revision)"})) is not None
    assert R.gate_reason(pd.Series({**base, "title": "Arbeitslosenversicherung"})) is None


def test_split_is_disjoint_and_stable(data):
    _, pos, lab = data
    dev, test = R.split_positives(lab, pos)
    assert dev | test == pos and not dev & test
    assert R.split_positives(lab, pos) == (dev, test)


def test_truncate_keeps_head_and_tail():
    text = "HEAD" + "a" * 50000 + "\nErwägungen\nMIDDLE" + "b" * 50000 + "TAIL"
    out = R.truncate_text(text, 4000)
    assert len(out) < 4100
    assert out.startswith("HEAD") and out.endswith("TAIL") and "MIDDLE" in out
    assert R.truncate_text("short", 4000) == "short"


@pytest.mark.parametrize("raw", ["", "no json", '{"score": "x"}', '{"a": 1}', "{broken"])
def test_parse_judgement_malformed(raw):
    assert R.parse_judgement(raw) is None


def test_parse_judgement_ok_and_clamped():
    raw = ('Hier:\n```json\n{"uvg_kern": 9, "uebertragbar": 5, "praejudiz": 5, "praxis": 5, "nur_formell": 0, '
           '"category": "weird", "legal_question": "Q?", "reason_de": "R.", "suva_party": true}\n```')
    out = R.parse_judgement(raw)
    assert out["score"] == 100 and out["category"] == "low" and out["suva_party"] is True
    assert out["r_uvg_kern"] == 5 and out["r_nur_formell"] == 1


def test_weighted_score_is_fixed_weighted_sum():
    assert R.weighted_score({"uvg_kern": 1, "uebertragbar": 1, "praejudiz": 1, "praxis": 1, "nur_formell": 1}) == 0
    assert R.weighted_score({"uvg_kern": 5, "uebertragbar": 3, "praejudiz": 3, "praxis": 3, "nur_formell": 1}) == 65.0
    assert R.weighted_score({"uvg_kern": 5, "uebertragbar": 1, "praejudiz": 1, "praxis": 1, "nur_formell": 5}) == 0
    assert round(sum(w for w in R.CRITERIA.values() if w > 0), 6) == 1.0


def test_parse_judgement_requires_all_criteria():
    assert R.parse_judgement('{"uvg_kern": 3, "category": "low"}') is None


def test_string_booleans_are_parsed_explicitly():
    assert bool("false") is True  # the bug this guards against
    for v, want in [("false", False), ("False", False), ("nein", False), ("true", True), ("ja", True),
                    (True, True), (False, False), (0, False), (1, True), (None, False), ("maybe", False)]:
        assert R._as_bool(v) is want
    raw = ('{"uvg_kern": 3, "uebertragbar": 3, "praejudiz": 3, "praxis": 3, "nur_formell": 3, '
           '"category": "low", "legal_question": "", "reason_de": "", "suva_party": "false"}')
    assert R.parse_judgement(raw)["suva_party"] is False


def _client(tmp_path, responses):
    calls = []

    def transport(payload):
        calls.append(payload)
        status, content = responses[min(len(calls) - 1, len(responses) - 1)]
        body = {"choices": [{"message": {"content": content}}]} if status == 200 else {}
        return status, {"X-RateLimit-Remaining": "5"}, body

    c = R.LLMClient(cache_dir=tmp_path, transport=transport, sleep=lambda s: None)
    return c, calls


GOOD = (
    '{"legal_question": "Q", "reason_de": "R", "uvg_kern": 5, "uebertragbar": 3, "praejudiz": 3, "praxis": 3, '
    '"nur_formell": 1, "category": "uvg_core", "suva_party": false}'
)
MSGS = [{"role": "user", "content": "x"}]


def test_cache_hit(tmp_path):
    c, calls = _client(tmp_path, [(200, GOOD)])
    assert c.judge(MSGS)["score"] == 65.0
    assert c.judge(MSGS)["score"] == 65.0
    assert len(calls) == 1 and c.stats["cache_hits"] == 1
    assert c.last_rate_limit == {"X-RateLimit-Remaining": "5"}


def test_retry_on_429_then_success(tmp_path):
    c, calls = _client(tmp_path, [(429, ""), (503, ""), (200, GOOD)])
    assert c.judge(MSGS)["score"] == 65.0
    assert len(calls) == 3 and c.stats["retries"] == 2


def test_repair_retry_and_failure_recorded(tmp_path):
    c, calls = _client(tmp_path, [(200, "not json"), (200, GOOD)])
    assert c.judge(MSGS)["score"] == 65.0 and len(calls) == 2
    c2, _ = _client(tmp_path / "b", [(200, "garbage")])
    bad = c2.judge(MSGS)
    assert np.isnan(bad["score"]) and bad["llm_error"]
    c3, _ = _client(tmp_path / "c", [(400, "")])
    assert c3.judge(MSGS)["llm_error"]


def test_judge_many_and_build_messages(tmp_path, data):
    _, _, lab = data
    rows = lab.head(3)
    c, calls = _client(tmp_path, [(200, GOOD)])
    out = c.judge_many(rows, anchors="ANCHOR")
    assert list(out.index) == list(rows.index) and (out["llm_score"] == 65.0).all()
    assert "ANCHOR" in calls[0]["messages"][0]["content"]


def test_metrics_toy():
    labels = [True, False, True, False, False]
    assert R.recall_at_k(labels, 1) == 0.5
    assert R.recall_at_k(labels, 3) == 1.0
    assert R.average_precision(labels) == pytest.approx((1 + 2 / 3) / 2)
    assert R.average_precision([False, False]) != R.average_precision([False, False])  # nan


def test_evaluate_drops_other_split():
    ranked = pd.DataFrame({"docket_number": ["a", "b", "c", "d"]})
    full = R.evaluate(ranked, {"a", "c"}, ks=(1, 2))
    assert full["recall@1"] == 0.5
    sub = R.evaluate(ranked, {"a", "c"}, keep_positives={"c"}, ks=(1, 2))
    assert sub["recall@2"] == 1.0 and sub["n_pos"] == 1


def test_rank_orders_llm_then_rule():
    df = pd.DataFrame({
        "docket_number": list("abcd"), "gated": [True, True, True, False],
        "rule_score": [10, 90, 50, 99], "llm_score": [80, 80, np.nan, np.nan],
    })
    assert list(R.rank(df)["docket_number"]) == ["b", "a", "c", "d"]
    assert list(R.rank(df.drop(columns="llm_score"))["docket_number"]) == ["b", "c", "a", "d"]


def test_parse_judgement_raw_newline_in_string():
    raw = '{"uvg_kern": 2, "uebertragbar": 2, "praejudiz": 2, "praxis": 2, "nur_formell": 2, "category": "low", "legal_question": "a\nb", "reason_de": "c", "suva_party": false}'
    assert R.parse_judgement(raw)["legal_question"] == "a\nb"


def test_atomic_cache_write(tmp_path, monkeypatch):
    c, _ = _client(tmp_path, [(200, GOOD)])
    c.judge(MSGS)
    files = list(tmp_path.rglob("*"))
    assert len([f for f in files if f.suffix == ".json"]) == 1 and not [f for f in files if f.suffix == ".tmp"]
    c2, _ = _client(tmp_path / "b", [(200, GOOD)])

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("common.llm.os.replace", boom)
    assert c2.judge(MSGS)["llm_error"]  # write failure is recorded, not raised
    leftovers = list((tmp_path / "b").rglob("*")) if (tmp_path / "b").exists() else []
    assert not [f for f in leftovers if f.is_file()]


def test_corrupt_cache_entry_is_refetched(tmp_path):
    c, calls = _client(tmp_path, [(200, GOOD)])
    key = R.cache_key(c.model, MSGS)
    path = c._cache_path(key)
    path.parent.mkdir(parents=True)
    path.write_text('{"content": ')
    assert c.judge(MSGS)["score"] == 65.0 and len(calls) == 1


def test_retry_on_200_without_choices_is_bounded(tmp_path):
    calls = []

    def transport(payload):
        calls.append(1)
        return (200, {}, {"error": "overloaded"}) if len(calls) < 3 else (200, {}, {"choices": [{"message": {"content": GOOD}}]})

    c = R.LLMClient(cache_dir=tmp_path, transport=transport, sleep=lambda s: None)
    assert c.judge(MSGS)["score"] == 65.0 and c.stats["retries"] == 2

    calls.clear()
    always_bad = R.LLMClient(cache_dir=tmp_path / "x", transport=lambda p: (200, {}, {}), max_retries=2, sleep=lambda s: None)
    assert always_bad.judge(MSGS)["llm_error"] and always_bad.stats["retries"] == 2


def test_backoff_has_jitter_and_rate_limit_summary(tmp_path):
    waits = []
    seq = iter([(429, {"X-RateLimit-Remaining": "3"}, {}), (429, {"X-RateLimit-Remaining": "1"}, {}),
                (200, {"X-RateLimit-Remaining": "9"}, {"choices": [{"message": {"content": GOOD}}]})])
    c = R.LLMClient(cache_dir=tmp_path, transport=lambda p: next(seq), sleep=waits.append)
    c.judge(MSGS)
    assert len(waits) == 2 and 1.5 <= waits[0] <= 2.5 and 3.0 <= waits[1] <= 5.0
    assert c.rate_limit_summary()["x-ratelimit-remaining"] == {"last": "9", "min": 1.0, "max": 9.0}


def test_prompt_omits_null_legal_area():
    row = pd.Series({"docket_number": "8C_1/2025", "chamber": "I", "legal_area": float("nan"), "title": "T",
                     "outcome": "approved", "marked_for_publication": None, "full_text": "text"})
    user = R.build_messages(row)[1]["content"]
    assert "Rechtsgebiet" not in user and "nan" not in user.split("Urteilstext")[0]
    with_area = R.build_messages(pd.Series({**row, "legal_area": "Unfallversicherung"}))[1]["content"]
    assert "Rechtsgebiet: Unfallversicherung" in with_area


def _triage_frame():
    return pd.DataFrame({
        "docket_number": list("abcdefgh"),
        "gated": [True, True, True, True, True, True, False, True],
        "llm_score": [90, 80, 60, 40, 20, 10, np.nan, np.nan],
        "llm_reason_de": ["r"] * 8,
        "gate_reason": ["x"] * 8,
        "rule_score": range(8),
    })


def test_assign_triage_bands():
    t = R.assign_triage(_triage_frame(), t_low=30, t_high=70)
    assert list(t["triage"]) == ["relevant", "relevant", "review", "review", "not_relevant", "not_relevant",
                                 "not_relevant", "review"]
    assert "Regelfilter" in t.loc[6, "triage_reason"] and "Kein LLM-Urteil" in t.loc[7, "triage_reason"]
    assert (R.assign_triage(_triage_frame(), 30, None)["triage"] == "relevant").sum() == 0


def test_choose_thresholds_uses_dev_only():
    df = _triage_frame()
    out = R.choose_thresholds(df, dev={"a", "c", "d"}, test={"e"}, target_recall=1.0, target_precision=0.8)
    assert out["t_low"] == 40 and out["t_high"] == 90  # e is test and ignored; band >=40 has 3/4 dev, >=90 has 1/1
    none = R.choose_thresholds(df, dev={"d", "f"}, test=set(), target_recall=1.0, target_precision=0.9)
    assert none["t_low"] == 10 and none["t_high"] is None
    assert none["best_attainable_precision"] < 0.9


def test_triage_metrics_and_missed_split():
    t = R.assign_triage(_triage_frame(), 30, 70)
    t["q"] = ["Q1"] * 4 + ["Q2"] * 4
    m = R.triage_metrics(t, {"a", "c", "e", "g"}, by="q")
    allr = m.loc["all"]
    assert (allr["n_pos"], allr["missed"], allr["gate_miss"], allr["llm_miss"]) == (4, 2, 1, 1)
    assert allr["recall_relevant"] == 0.25 and allr["recall_rel+rev"] == 0.5
    assert allr["review_rows"] == 3 and allr["relevant_rows"] == 2 and allr["relevant_precision"] == 0.5
    assert m.loc["Q1", "missed"] == 0 and m.loc["Q2", "missed"] == 2
    test_only = R.triage_metrics(t, {"a", "c", "e", "g"}, keep={"e"})
    assert test_only.loc["all", "n_pos"] == 1 and test_only.loc["all", "rows"] == 5
    ms = R.missed_positives(t, {"a", "c", "e", "g"})
    assert dict(zip(ms["docket_number"], ms["stage"])) == {"g": "gate", "e": "llm"}


def test_tie_stats():
    out = R.tie_stats(pd.Series([90, 80, 80, 80, 70, np.nan]), top=5)
    assert out["distinct"] == 3 and out["largest_tie"] == 3 and out["top5_tied_share"] == 0.6


def test_bucket_table_per_quarter():
    df = pd.DataFrame({"docket_number": list("abcdef"), "q": ["1", "1", "1", "2", "2", np.nan],
                       "rule_score": [3, 2, 1, 2, 1, 9], "gated": True})
    t = R.bucket_table(df, R.rank_baseline, {"a", "c", "e"}, "q", k=2)
    assert t.loc["1", "hits@2"] == 1 and t.loc["1", "R-prec"] == 0.5 and t.loc["2", "recall@2"] == 1.0
    sub = R.bucket_table(df, R.rank_baseline, {"a", "c", "e"}, "q", keep_positives={"c"}, k=2)
    assert sub.loc["1", "n_pos"] == 1 and sub.loc["2", "n_pos"] == 0
