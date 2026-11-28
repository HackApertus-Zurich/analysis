import pytest

from summarize import checks as C


def test_outcome_classification():
    assert C.classify_outcome("Text.\n\nDie Beschwerde der Suva wird gutgeheissen; der Erlass wird verweigert.", "de") == "approved"
    assert C.classify_outcome("Die Beschwerde wird teilweise gutgeheissen.", "de") == "partial_approval"
    assert C.classify_outcome("Die Beschwerde wird abgewiesen, soweit darauf einzutreten ist.", "de") == "dismissed"
    assert C.classify_outcome("Die Beschwerde der Suva wird nicht gutgeheissen.", "de") == "dismissed"
    assert C.classify_outcome("Le recours n'est pas admis.", "fr") == "dismissed"
    assert C.classify_outcome("Auf die Beschwerde wird nicht eingetreten.", "de") == "inadmissible"
    assert C.classify_outcome("Le recours est partiellement admis.", "fr") == "partial_approval"
    assert C.classify_outcome("Le recours de la Suva est admis; la remise est refusée.", "fr") == "approved"
    assert C.classify_outcome("Le recours est rejeté.", "fr") == "dismissed"
    assert C.classify_outcome("Le recours est irrecevable.", "fr") == "inadmissible"


@pytest.mark.parametrize("text,expected", [
    ("(E. 3.1 bis 3.3) und (E. 5.2.1). Siehe consid. 4 et 5.", ["3.1", "3.3", "5.2.1", "4", "5"]),
    ("Consid. 9 reste.", ["9"]),
    ("considérant 9, Erwägung 8, cons. 7", ["9", "8", "7"]),
    ("E. 4, 12 Monate", ["4"]),
    ("(E. 3.1, 3.2 und 4)", ["3.1", "3.2", "4"]),
    ("(consid. 3.10)", ["3.10"]),
    ("E. 3.1-3.3", ["3.1", "3.3"]),
    ("(E. 4, 5)", ["4", "5"]),
    ("Die Frist von 12 Monaten", []),
])
def test_cited_considerations(text, expected):
    assert C.cited_considerations(text) == expected


def test_consideration_tokens_keep_strings():
    assert C.consideration_tokens("3.1 à 3.3") == ["3.1", "3.3"] and C.consideration_tokens("Consid. 3.10") == ["3.10"]
    assert C.consideration_tokens("E 3.1") == ["3.1"] and C.consideration_tokens("Erwägung 3.1") == ["3.1"]


def test_copy_check_flags_example_passage_not_in_judgement():
    ex1 = "Die einfache Erwähnung eines künftigen Arztberichts im Einspruch genügt nicht als Begründung nach dem Gesetz."
    ex2 = "ganz anderer Text über etwas anderes in diesem Beispiel mit vielen Wörtern darin."
    source = "Das Urteil behandelt den Erlass der Rückerstattung von Taggeldern."
    summary = "Die Suva verweigerte. Die einfache Erwähnung eines künftigen Arztberichts im Einspruch genügt nicht als Begründung. Ende."
    hits = C.copied_ngrams(summary, [ex1, ex2], source)
    assert hits and hits[0].startswith("die einfache erwähnung")
    assert C.copied_ngrams(summary, [ex1, ex2], source + " " + ex1) == []  # also in the judgement: not a copy
    assert C.copied_ngrams(summary, [ex1, ex1], source) == []  # formulaic: in two examples
    assert C.copied_ngrams("Kurzer Satz hier.", [ex1], source) == []
    stock = "la suva a mis un terme à ses prestations"
    assert C.copied_ngrams(stock, [stock + " dans ce cas"], source) == []  # stock wording: too few content words


def test_foreign_sentences():
    de = "Die Suva verweigerte den Erlass mit Einspracheentscheid. L'arrêt cantonal est annulé et la décision sur opposition de la Suva est confirmée."
    assert C.foreign_sentences(de, "de") == 1
    assert C.foreign_sentences("The appeal of the insured person was dismissed and the decision was confirmed.", "de") == 1
    assert C.foreign_sentences("Das Urteil der Cour de justice de la République et canton de Genève vom 4. März 2025 wird bestätigt.", "de") == 0
    assert C.foreign_sentences("Die Beschwerde der Suva wird gutgeheissen; der Erlass wird verweigert.", "de") == 0
    assert C.foreign_sentences("Le recours de la Suva est admis; la remise est refusée.", "fr") == 0


def test_copy_check_exempts_stock_wording_found_in_the_judgement_corpus():
    ex = "Die Suva interjette ein ausserordentliches Rechtsmittel gegen das kantonale Urteil im Verfahren der Unfallversicherung heute."
    summary = "Die Suva interjette ein ausserordentliches Rechtsmittel gegen das kantonale Urteil im Verfahren der Unfallversicherung heute."
    assert C.copied_ngrams(summary, [ex, "ganz anderer Text"], "Quelle ohne Treffer") != []
    corpus = C.CorpusCounter(["die suva interjette ein ausserordentliches rechtsmittel gegen das kantonale urteil im verfahren der unfallversicherung heute"] * 6)
    assert C.copied_ngrams(summary, [ex, "ganz anderer Text"], "Quelle ohne Treffer", corpus=corpus) == []
    assert corpus.count("die suva interjette ein ausserordentliches rechtsmittel gegen das kantonale urteil") == 6


def test_agreement_errors():
    assert C.agreement_errors("Un assurée a recouru. Une assuré aussi. La recourant. Le recourante.", "fr") == ["Un assurée", "Une assuré", "La recourant", "Le recourante"]
    assert C.agreement_errors("Un assuré et une assurée, l'assurée, la recourante.", "fr") == []
    assert C.agreement_errors("Eine Versicherter und ein Versicherte", "de") == ["Eine Versicherter", "ein Versicherte"]
    assert C.agreement_errors("Ein Versicherter und eine Versicherte", "de") == []


def test_outcome_conflicts_only_for_the_federal_court_deciding_the_appeal():
    assert C.outcome_conflicts("Das Bundesgericht heisst die Beschwerde gut.", "de", "dismissed") != []
    assert C.outcome_conflicts("Das Bundesgericht weist die Beschwerde ab.", "de", "dismissed") == []
    assert C.outcome_conflicts("Das kantonale Gericht hiess die Beschwerde gut.", "de", "dismissed") == []
    assert C.outcome_conflicts("Le Tribunal fédéral admet le recours.", "fr", "dismissed") != []
    assert C.outcome_conflicts("Le Tribunal fédéral admet le recours.", "fr", None) == []


FINAL_DE = "Der Grundsatz gilt hier. " * 40 + "(E. 2.1)\n\nDie Beschwerde wird gutgeheissen."


def test_check_summary_de_regeste_style_and_fr_narrative():
    c = C.check_summary(FINAL_DE, "de", {"2.1", "2.2"}, "approved", "Art. 25", allowed=["2.1"])
    assert c["flags"] == [] and c["outcome_class"] == "approved" and c["outcome_match"] is True
    fr = "Un assuré. " * 40 + "(consid. 2.1)"
    c = C.check_summary(fr, "fr", {"2.1", "2.2"}, "approved", allowed=["2.1", "2.2"])
    assert c["missing_refs"] == ["2.2"] and "fr:missing_refs:2.2" in c["flags"]
    assert C.check_summary(FINAL_DE, "de", {"2.1"}, "approved", allowed=["2.1", "9"])["missing_refs"] == []  # DE need not cite
    body = "Fakten.\n\n" + "Wort " * 150 + "(Erw. 2.1; E. 9.9)\n\nDie Beschwerde wird abgewiesen."
    c = C.check_summary(body, "de", {"2.1"}, "approved", "Art. 25", allowed=["2.1"])
    assert c["invalid_refs"] == ["9.9"] and c["forbidden"] == ["Erw."] and c["outcome_match"] is False
    assert "de:outcome_mismatch:dismissed!=approved" in c["flags"] and "de:invalid_consideration:9.9" in c["flags"]
    off = C.check_summary("Text " * 150 + "(E. 2.2)", "de", {"2.1", "2.2"}, None, allowed=["2.1"])
    assert off["off_skeleton_refs"] == ["2.2"] and "de:ref_outside_skeleton:2.2" in off["flags"]
    c2 = C.check_summary("Gemäss Art. 52 ATSG (E. 2.1).\n\nDie Beschwerde wird abgewiesen.", "de", {"2.1"}, "dismissed", "Art. 25 ATSG")
    assert c2["unsupported_articles"] == ["52"] and "de:unsupported_article:52" in c2["flags"]
    assert C.check_summary("Kurz.", "de", set(), None)["flags"] == ["de:word_count:1"]
    assert C.WORDS_TARGET == {"de": (100, 220), "fr": (180, 260)}


def test_check_summary_suva_claims_and_agreement():
    c = C.check_summary(FINAL_DE.replace("Grundsatz", "Suva"), "de", {"2.1"}, "approved", suva=False)
    assert c["suva_wrong"] and "de:suva_not_in_judgement" in c["flags"]
    assert not C.check_summary(FINAL_DE.replace("Grundsatz", "Suva"), "de", {"2.1"}, "approved", suva=True)["suva_wrong"]
    c = C.check_summary(FINAL_DE, "de", {"2.1"}, "approved", claims=["Subscapularis"])
    assert c["unsupported_claims"] == ["Subscapularis"] and "de:unsupported_claim:1" in c["flags"]
    assert C.check_summary(FINAL_DE, "de", {"2.1"}, "approved", claims=None)["unsupported_claims"] is None
    assert any(f.startswith("fr:agreement") for f in C.check_summary("Un assurée " + "mot " * 200, "fr", set(), None)["flags"])


def _chk(**over):
    base = {"outcome_match": True, "outcome_conflicts": [], "closing_conflicts": [], "copied": [], "unsupported_articles": [],
            "unsupported_claims": [], "suva_wrong": False, "invalid_refs": [], "off_skeleton_refs": [], "missing_refs": [],
            "forbidden": [], "mixed_language": 0, "agreement": [], "words": 150}
    base.update(over)
    return base


def test_severity_order_and_copy_weighting():
    conflict, wrong_outcome, copied, missing, long = (_chk(closing_conflicts=["x"]), _chk(outcome_match=False), _chk(copied=["a", "b", "c"]),
                                                      _chk(missing_refs=["2.1"]), _chk(words=300))
    sevs = [C.severity(c, "de") for c in (conflict, wrong_outcome, copied, missing, long)]
    assert sevs == sorted(sevs, reverse=True) and sevs[2] == (0, 0, 3, 0, 0) and C.severity(_chk(copied=["a"]), "de")[2] == 1
    assert C.severity(_chk(unsupported_claims=["x", "y"], suva_wrong=True), "de") == (0, 0, 1, 0, 0)  # advisory claims are in no tier
    assert C.severity(_chk(invented_numbers=["99"], marker_leaks=2), "de") == (2, 0, 1, 0, 0)


def test_accept_repair_rule():
    draft = _chk(copied=["a", "b"], words=300)
    assert C.accept_repair(draft, _chk(copied=["a"], words=300), "de")  # fewer copies
    assert C.accept_repair(draft, _chk(copied=["a", "b"], words=200), "de")  # same copies, closer to the range
    assert not C.accept_repair(draft, _chk(copied=["a", "b", "c"], words=150), "de")  # more copies, even if shorter
    assert not C.accept_repair(draft, _chk(copied=["a", "b"], words=300), "de")  # no gain
    assert not C.accept_repair(_chk(missing_refs=["2.1"]), _chk(outcome_match=False), "de")  # a wrong outcome is never traded for refs
    assert not C.accept_repair(_chk(copied=["a"], words=300), _chk(invented_numbers=["9", "8"], words=200), "de")  # more invented numbers
    assert not C.accept_repair(_chk(), _chk(unsupported_claims=[], marker_leaks=1), "de")  # a marker leak is tier 0
    assert C.accept_repair(_chk(unsupported_claims=["x", "y", "z"], words=300), _chk(unsupported_claims=["x", "y", "z", "w"], words=200), "de")  # claims never decide, length does
    assert C.accept_repair(_chk(outcome_match=False), _chk(), "de")
    assert not C.accept_repair(_chk(), _chk(closing_conflicts=["x"]), "de")  # tier 0 can only improve
    assert C.accept_repair(_chk(closing_conflicts=["x"]), _chk(), "de")
    assert C.accept_repair(_chk(missing_refs=["2.1", "3"]), _chk(missing_refs=["3"]), "fr")  # adding refs is progress


def test_floor_and_lost_facts_block_a_repair():
    fr_short = _chk(words=155, missing_refs=[])
    assert not C.accept_repair(_chk(words=280), fr_short, "fr")  # below the 180 floor
    assert C.accept_repair(_chk(words=290), _chk(words=200), "fr")
    src = "Le revenu de 103'004 fr. date du 12 mars 2024. Montant 5'016 fr."
    old = "Il a perçu CHF 103'004 selon la décision du 12 mars 2024 et 5'016 francs."
    new = "Il a perçu une somme selon la décision."
    assert C.lost_facts(old, new, src) == {"103004", "5016", "12 mars 2024"}
    assert C.lost_facts(old, old, src) == set()
    assert C.lost_facts("Il invente CHF 99'999 le 1er mai 2020.", "Rien.", src) == set()  # not in the judgement: dropping it is fine
    assert not C.accept_repair(_chk(words=290), _chk(words=200), "fr", {"103004"})
    assert C.key_facts("Le 1er mai 2020, CHF 1'234.50 et l'année 2024") == {"123450", "1 mai 2020"}


def test_closing_conflicts_are_a_flag_and_tier_zero():
    closing = {"codes": ["lower_decision_annulled", "remanded_to_insurer"], "roles": {"appellant": "insurer", "respondent": "insured"}}
    body = "Un assuré " * 90 + "Le Tribunal fédéral renvoie la cause à l'intimée pour nouvelle décision."
    c = C.check_summary(body, "fr", set(), "approved", closing=closing)
    assert len(c["closing_conflicts"]) == 1 and "fr:closing_conflict:1" in c["flags"] and C.severity(c, "fr")[0] == 1
    assert "contredit" in C.repair_instruction("fr", {**_chk(refs=[]), "closing_conflicts": c["closing_conflicts"]})
    ok = C.check_summary("Un assuré " * 90, "fr", set(), "approved", closing=closing)
    assert ok["closing_conflicts"] == []


def test_repair_instruction():
    clean = _chk(refs=["2.1"])
    assert C.repair_instruction("de", clean) is None
    assert C.repair_instruction("de", {**clean, "words": 230}) is None  # inside the 10% margin
    assert "220" in C.repair_instruction("de", {**clean, "words": 250})
    assert "260" in C.repair_instruction("fr", {**clean, "words": 300})
    assert "Deutsch" in C.repair_instruction("de", {**clean, "mixed_language": 2})
    assert "1 2 3 4 5 6 7 8" in C.repair_instruction("de", {**clean, "copied": ["1 2 3 4 5 6 7 8"]})
    assert "3.3" in C.repair_instruction("fr", {**clean, "missing_refs": ["3.3"]})
    assert "Subscapularis" in C.repair_instruction("de", {**clean, "unsupported_claims": ["Subscapularis"]})
    assert "nie «Suva»" in C.repair_instruction("de", {**clean, "suva_wrong": True})
    assert "Einspruch (-> Einsprache)" in C.repair_instruction("de", {**clean, "forbidden": ["Einspruch"]})
    assert "dismissed" in C.repair_instruction("de", {**clean, "outcome_conflicts": ["Das Bundesgericht heisst gut."]}, "dismissed")
    assert "Un assurée" in C.repair_instruction("fr", {**clean, "agreement": ["Un assurée"]})


def test_masculine_participle_after_une_assuree_is_flagged():
    assert C.agreement_errors("Une assurée était assuré auprès de la Suva.", "fr", "f") == ["Une assurée était assuré"]
    assert C.agreement_errors("Une assurée était assurée auprès de la Suva.", "fr", "f") == []
