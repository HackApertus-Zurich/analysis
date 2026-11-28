"""Regression set for the closing sentence, with expectations written by hand.

`fixtures/closings_gold.jsonl` was filled by reading the Dispositiv and the header parties of each judgement, not by
running the parser: 55 leave-one-out judgements, the corpus cases the verifier named (Suva as a party, withdrawals,
remands with Entschädigung in the sentence, "lui" and "an die Suva zurückgewiesen" targets, representatives on the party
line, HDI Global SE) and 13 moot cases, 9 withdrawals and 4 other.
"""
import json
from pathlib import Path

import pytest

from common.data import load_dataset
from summarize import outcome as O

GOLD = [json.loads(line) for line in (Path(__file__).parent / "fixtures" / "closings_gold.jsonl").read_text().splitlines()]
_DF = None

# phrases written out here on purpose, apart from outcome.py: what each expectation must look like in a closing sentence
FR_RESULT = {"approved": "est admis", "partial_approval": "est partiellement admis", "dismissed": "est rejeté", "inadmissible": "est irrecevable", "moot": "rayée du rôle"}
FR_CONS = {"lower_decision_annulled": "l'arrêt cantonal est annulé", "lower_decision_confirmed": "l'arrêt cantonal est confirmé",
           "lower_decision_reformed": "l'arrêt cantonal est réformé", "insurer_decision_annulled": "est annulée", "insurer_decision_confirmed": "est confirmée",
           "remanded_to_lower_court": "renvoyée au tribunal cantonal", "remanded_to_insurer": "renvoyée à ", "remanded_to_ai_office": "renvoyée à l'office AI", "remanded_to_ausgleichskasse": "renvoyée à la caisse de compensation",
           "remanded": "est renvoyée"}
FR_PARTY = {"insurer": "de l'assureur", "insured": "de la personne assurée", "ai_office": "de l'office AI"}


def _text(docket: str) -> str:
    global _DF
    if _DF is None:
        _DF = load_dataset().set_index("docket_number")
    return _DF.loc[docket, "full_text"]


def test_gold_set_is_big_enough_and_unique():
    ids = [g["docket"] for g in GOLD]
    assert len(ids) == len(set(ids)) >= 86
    assert sum(g["outcome"] == "moot" for g in GOLD) >= 10 and sum(g["moot_reason"] == "withdrawal" for g in GOLD) >= 8
    for must in ("8C_458/2025", "8C_65/2025", "8C_67/2025", "9C_195/2026", "8C_345/2025", "8C_237/2024", "8C_340/2025", "8C_564/2025", "8C_277/2025",
                 "8C_224/2024", "8C_105/2025", "8C_176/2025", "8C_531/2025", "9C_532/2025", "9C_166/2025", "8C_676/2024", "9C_507/2024", "4A_106/2025", "8C_323/2025", "8C_300/2025", "8C_431/2025", "9C_173/2025", "8C_138/2024", "8C_438/2025"):
        assert must in ids


@pytest.mark.parametrize("g", GOLD, ids=[g["docket"] for g in GOLD])
def test_closing_facts_match_the_hand_read_expectation(g):
    t = _text(g["docket"])
    ctx = O.outcome_context(t)
    result = O.gold_outcome(t)
    codes, _ = O.gold_consequences(t, result, ctx["procedure"])
    assert result == g["outcome"]
    assert codes == g["consequences"], (codes, g["consequences"])
    if g["appellant"] is not None:
        assert ctx["appellant"] == g["appellant"]
    assert ctx["suva"] is g["suva_party"]
    if g["decision_label"]:
        assert ctx["procedure"] == g["decision_label"]
    if g["moot_reason"]:
        assert ctx["withdrawn"] is (g["moot_reason"] == "withdrawal")
    # the rendered FR closing carries every expected fact
    fr = O.outcome_sentence("fr", result, codes, ctx)
    assert FR_RESULT[g["outcome"]] in fr
    for c in g["consequences"]:
        assert FR_CONS[c] in fr, (c, fr)
    if g["outcome"] in ("approved", "partial_approval", "dismissed") and g["appellant"] in FR_PARTY:
        assert FR_PARTY[g["appellant"]] in fr or ctx["appellant"] == "insurer" and g["suva_party"]
    if g["outcome"] != "moot" and g["appellant"] in ("company", "other"):
        assert fr.startswith("Le recours est ")  # neutral wording, no party
    if g["decision_label"] == "ruling" and "insurer_decision_annulled" in g["consequences"] + ["insurer_decision_confirmed"]:
        assert "décision sur opposition" not in fr
    if g["decision_label"] == "opposition" and any(c.startswith("insurer_decision") for c in g["consequences"]):
        assert "décision sur opposition" in fr
    if g["outcome"] == "moot":
        assert ("retrait" in fr) is (g["moot_reason"] == "withdrawal")
        de = O.outcome_sentence("de", result, codes, ctx)
        assert ("Rückzugs" in de) is (g["moot_reason"] == "withdrawal")
    # Suva is named exactly where it is a party and the closing names a party or a remand target of the insurer
    if g["suva_party"] and g["appellant"] == "insurer" and g["outcome"] in ("approved", "partial_approval", "dismissed"):
        assert "de la Suva" in fr
    if g["suva_party"] and "remanded_to_insurer" in g["consequences"]:
        assert "renvoyée à la Suva" in fr
    if not g["suva_party"]:
        assert "Suva" not in fr and "Suva" not in O.outcome_sentence("de", result, codes, ctx)
