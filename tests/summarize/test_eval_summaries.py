import json

import numpy as np
import pandas as pd
import pytest

from summarize import eval_summaries as E
from summarize import summarize as S
from test_summarize import FakeClient, JUDGEMENT, dataset, mk, skeleton_obj

GOOD = {"factual_accuracy": 5, "legal_precision": 4, "key_holding_coverage": 4, "terminology": 5, "style_tone": 3, "comment": "ok"}


def test_parse_judge_validates():
    assert E.parse_judge("```json\n" + json.dumps(GOOD) + "\n```")["style_tone"] == 3
    assert E.parse_judge(json.dumps({**GOOD, "terminology": "4.4"}))["terminology"] == 4
    with pytest.raises(ValueError):
        E.parse_judge(json.dumps({**GOOD, "terminology": 6}))
    with pytest.raises(ValueError):
        E.parse_judge(json.dumps({k: v for k, v in GOOD.items() if k != "style_tone"}))


def test_judge_prompt_uses_original_side_and_repairs_once():
    ref = mk("8C_1/2025", "fr", "DE machine translated", "FR original text")
    c = FakeClient(["not json", json.dumps(GOOD)])
    out = E.judge_summary(c, JUDGEMENT, ref, "Kandidat", "de")
    assert out["factual_accuracy"] == 5
    user = c.calls[0][1]["content"]
    assert "FR original text" in user and "DE machine translated" not in user and "Candidate summary (German)" in user
    dead = E.judge_summary(FakeClient([RuntimeError("boom")]), JUDGEMENT, ref, "x", "de")
    assert np.isnan(dead["factual_accuracy"]) and dead["judge_error"] == "boom"


def _chk(refs, **over):
    base = {"words": 150, "refs": refs, "invalid_refs": [], "off_skeleton_refs": [], "missing_refs": [], "unsupported_articles": [],
            "unsupported_claims": [], "draft_claims": 0, "agreement": [], "suva_wrong": False, "mixed_language": 0, "copied": [],
            "draft_flags": [], "forbidden": [], "outcome_conflicts": [], "outcome_class": "approved", "outcome_match": True, "closing_conflicts": [], "unverified_sentences": 0,
            "model_outcome_class": "approved", "model_outcome_match": True}
    base.update(over)
    return base


def _rec(de_refs, fr_refs, **de_over):
    return {"docket": "A", "source_lang": "de", "gold_outcome": "approved", "dataset_outcome": "approved", "flags": [],
            "checks": {"de": _chk(de_refs, **de_over), "fr": _chk(fr_refs, words=220)}}


def test_loo_end_to_end_with_mock_and_aggregate():
    refs = {"8C_1/2025": mk("8C_1/2025", "de", "Ein Versicherter " * 60, "Un assuré " * 60)}
    de = "Ein Versicherter " * 60 + "(E. 2.1)\n\nDie Beschwerde der Suva wird gutgeheissen."
    fr = "Un assuré " * 90 + "(consid. 2.1, 2.2 et 3)\n\nLe recours de la Suva est admis."
    c = FakeClient([json.dumps(skeleton_obj()), de, fr, json.dumps(GOOD), json.dumps({**GOOD, "style_tone": 5})])
    s = S.Summarizer(c, dataset(), refs, faithfulness=False, corpus_check=False)
    recs, per = E.run_loo(s, refs, ["8C_1/2025"], workers=1)
    assert len(recs) == 1 and set(per["lang"]) == {"de", "fr"}
    d = per[per["lang"] == "de"].iloc[0]
    assert d["refs_valid"] and d["outcome_model_sentence_match"] and d["outcome_stated"] and not d["forbidden_hit"] and d["style_tone"] == 3
    assert d["words_in_range"] and not d["copied"] and d["cites_refs"] is None and d["unsupported_claim"] is None
    assert per[per["lang"] == "fr"].iloc[0]["style_tone"] == 5
    agg = E.aggregate(per)
    assert agg.loc["all", "n"] == 2 and agg.loc["de", "refs_valid_pct"] == 100 and agg.loc["all", "judge_style_tone"] == 4
    assert "de_fr_consistent_pct" not in agg.columns and agg.loc["all", "copied_pct"] == 0
    assert agg.loc["de", "refs_valid_n"] == 1 and agg.loc["de", "cites_refs_n"] == 0 and agg.loc["fr", "cites_refs_n"] == 1
    md = E.to_markdown(agg)
    assert "| metric | de | fr | all |" in md and "100.0% (1/1)" in md and "| cites_refs_pct | n/a | 100.0% (1/1) |" in md
    assert recs[0]["few_shot_ids"] == {"de": [], "fr": []}  # the judged reference is excluded from its own few-shot pool


def test_deterministic_rows_for_failed_generation():
    ref = mk("A", "de", "eins zwei", "un deux trois")
    rec = {"docket": "A", "source_lang": "de", "gold_outcome": "approved", "dataset_outcome": "approved", "checks": {}, "flags": ["skeleton_failed:x"]}
    rows = E.deterministic_rows(rec, ref)
    assert [r["generated"] for r in rows] == [False, False] and rows[1]["ref_words"] == 3
    assert E.aggregate(pd.DataFrame(rows)).loc["all", "n"] == 0


def test_de_ref_metrics_are_na_when_de_cites_nothing_and_de_fr_consistency_is_dropped():
    ref = mk("A", "de", "eins", "un")
    row = E.deterministic_rows(_rec([], ["2.1"]), ref)[0]
    assert row["refs_valid"] is None and row["cites_refs"] is None and "de_fr_consistent" not in row  # nothing to measure in DE
    assert E.deterministic_rows(_rec(["2.1"], ["2.1"]), ref)[0]["refs_valid"] is True


def test_outcome_stated_and_outcome_match_are_separate_and_claims_have_before_after():
    ref = mk("A", "de", "eins", "un")
    rec = _rec(["2.1"], ["2.1"], model_outcome_class=None, model_outcome_match=None, unsupported_claims=[], draft_claims=2)
    d = E.deterministic_rows(rec, ref)[0]
    assert d["outcome_stated"] is False and d["outcome_model_sentence_match"] is None and d["unsupported_claim_draft"] is True and d["unsupported_claim"] is False
    per = pd.DataFrame(E.deterministic_rows(rec, ref))
    agg = E.aggregate(per)
    assert agg.loc["de", "outcome_stated_pct"] == 0 and agg.loc["de", "outcome_model_sentence_match_n"] == 0
    assert agg.loc["de", "unsupported_claim_draft_pct"] == 100 and agg.loc["de", "unsupported_claim_pct"] == 0


def test_unresolved_flag_types_exclude_process_flags():
    rec = {"flags": ["de:repaired", "de:copied_from_example:3", "fr:word_count:300", "fr:compressed_rejected", "skeleton_repaired"]}
    assert E.unresolved_types(rec, "de") == ["copied_from_example"] and E.unresolved_types(rec, "fr") == ["word_count"]


def test_closing_sentence_is_verified_against_the_dispositiv_and_reported():
    from test_outcome import HEADER_FR, judgement

    text = judgement(["Le recours est admis. L'arrêt cantonal est annulé. La cause est renvoyée à l'intimée pour nouvelle décision."], HEADER_FR.format(app="A.________", arole="recourant", res="Suva", rrole="intimée"))
    ref = mk("A", "de", "eins", "un")
    good = "Text.\n\nLe recours de la personne assurée est admis ; l'arrêt cantonal est annulé ; la cause est renvoyée à la Suva pour nouvelle décision."
    rec = {**_rec(["2.1"], ["2.1"]), "summary_de": "Text.\n\nDie Beschwerde der versicherten Person wird gutgeheissen; das kantonale Urteil wird aufgehoben; die Sache wird zu neuem Entscheid an das kantonale Gericht zurückgewiesen.", "summary_fr": good}
    rows = E.deterministic_rows(rec, ref, text)
    fr, de = rows[1], rows[0]
    assert (fr["closing_outcome_ok"], fr["closing_consequences_ok"], fr["closing_remand_ok"]) == (True, True, True)
    assert de["closing_remand_ok"] is False  # court target while the Dispositiv sends it to the intimée (the Suva)
    agg = E.aggregate(pd.DataFrame(rows))
    assert agg.loc["all", "closing_remand_ok_n"] == 2 and agg.loc["all", "closing_remand_ok_pct"] == 50
