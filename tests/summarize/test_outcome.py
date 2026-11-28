import pytest

from summarize import outcome as O


def dispo(items: list[str], opener: str = "Par ces motifs, le Tribunal fédéral prononce :") -> str:
    body = "\n\n".join(f"{i}.\n\n{t}" for i, t in enumerate(items, 1))
    return f"Considérants:\n\n1.\nTexte.\n\n{opener}\n\n{body}\n\nLausanne, 1 mai 2026\n\nLe Président: X"


@pytest.mark.parametrize("items,expected", [
    # G5 patterns
    (["Les causes sont jointes.", "Le recours constitutionnel subsidiaire est irrecevable.", "Le recours en matière pénale est admis dans la mesure où il n'est pas sans objet, la cause étant renvoyée à la Chambre pénale.", "Il n'est pas perçu de frais judiciaires."], "approved"),  # 7B_351
    (["La demande de récusation du juge est rejetée.", "La requête de suspension de la procédure est rejetée.", "Le recours est partiellement admis en ce sens que le ch. 5 est annulé. Le recours est rejeté pour le surplus.", "Les frais judiciaires sont mis à la charge de la recourante."], "partial_approval"),  # 9C_134
    (["Das Ausstandsgesuch gegen Bundesrichter X wird als gegenstandslos abgeschrieben.", "Auf die Beschwerde wird nicht eingetreten.", "Die Gerichtskosten werden der Beschwerdeführerin auferlegt."], "inadmissible"),  # 5A_674
    (["Le recours en matière civile est irrecevable.", "Le recours constitutionnel subsidiaire est partiellement admis dans la mesure où il est recevable. L'arrêt attaqué est annulé et la cause est renvoyée. Le recours est rejeté pour le surplus.", "Les frais judiciaires sont mis à la charge des recourantes."], "partial_approval"),  # 5A_932
    # G4: costs, Integritätsentschädigung and frais de traitement do not hide the appeal clause
    (["Il ricorso è parzialmente accolto e il dispositivo n. 2 della sentenza è riformato nel senso che non sono riscosse spese giudiziarie. Per il resto, il ricorso è respinto.", "Non si prelevano spese giudiziarie.", "L'opponente verserà un'indennità ridotta a titolo di ripetibili."], "partial_approval"),  # 9C_65
    (["Die Beschwerde wird gutgeheissen und die Integritätsentschädigung neu festgesetzt, die Kosten der Heilbehandlung sind zu übernehmen.", "Die Gerichtskosten werden der Suva auferlegt."], "approved"),
    (["Le recours est rejeté. Les frais de traitement restent à la charge de l'assuré.", "Les frais judiciaires sont mis à la charge du recourant."], "dismissed"),
    # G5: "dans la mesure où il est recevable" is not a partial approval
    (["Le recours est admis dans la mesure où il est recevable.", "Il n'est pas perçu de frais."], "approved"),
    (["Die Beschwerde wird gutgeheissen, soweit darauf einzutreten ist.", "Keine Kosten."], "approved"),
    (["Le recours est rejeté dans la mesure où il est recevable."], "dismissed"),
    (["Die Verfahren werden vereinigt.", "Die Beschwerden werden abgewiesen.", "Das Gesuch um unentgeltliche Rechtspflege wird gutgeheissen."], "dismissed"),
    (["Das Gesuch um aufschiebende Wirkung wird gutgeheissen.", "Die Beschwerde wird abgewiesen."], "dismissed"),
    (["Das Revisionsgesuch wird abgewiesen."], "dismissed"),
    (["Das Verfahren wird als gegenstandslos abgeschrieben."], "moot"),
])
def test_gold_outcome(items, expected):
    opener = "Demnach erkennt das Bundesgericht:" if "Verfahren" in items[0] or "Beschwerde" in items[0] or "Revision" in items[0] or "Ausstand" in items[0] or "Gesuch" in items[0] else "Par ces motifs, le Tribunal fédéral prononce :"
    assert O.gold_outcome(dispo(items, opener)) == expected


def test_consequences_come_from_the_dispositiv():
    t = dispo(["Le recours est admis. L'arrêt de la Cour des assurances sociales du Tribunal cantonal est annulé et la décision sur opposition de la CNA du 1er décembre 2022 confirmée.", "Les frais judiciaires sont mis à la charge de l'intimé."])
    assert O.gold_consequences(t, "approved") == (["lower_decision_annulled", "insurer_decision_confirmed"], [])
    t = dispo(["Die Beschwerde wird gutgeheissen. Das Urteil des Verwaltungsgerichts wird aufgehoben und die Sache zu neuem Entscheid an die IV-Stelle zurückgewiesen.", "Kosten."], "Demnach erkennt das Bundesgericht:")
    assert O.gold_consequences(t, "approved")[0] == ["lower_decision_annulled", "remanded_to_ai_office"]
    t = dispo(["Die Beschwerde wird gutgeheissen.", "Die Sache wird zu neuer Beurteilung an das kantonale Gericht zurückgewiesen.", "Kosten."], "Demnach erkennt das Bundesgericht:")
    assert O.gold_consequences(t, "approved")[0] == ["remanded_to_lower_court"]
    t = dispo(["Le recours est partiellement admis et l'arrêt cantonal est réformé.", "Frais."])
    assert O.gold_consequences(t, "partial_approval")[0] == ["lower_decision_reformed"]
    assert O.gold_consequences(dispo(["Le recours est rejeté.", "Frais."]), "dismissed") == ([], [])


HEADER_FR = "Participants à la procédure\n\n{app},\n\n{arole},\n\ncontre\n\n{res},\n\n{rrole}.\n\nObjet\n\nAssurance-accidents (X)"


def judgement(items, header, opener="Par ces motifs, le Tribunal fédéral prononce :"):
    body = "\n\n".join(f"{i}.\n\n{t}" for i, t in enumerate(items, 1))
    return f"Bundesgericht\n\n8C_1/2025\n\n{header}\n\nConsidérants:\n\n1.\nTexte.\n\n{opener}\n\n{body}\n\nLausanne, 1 mai 2026"


@pytest.mark.parametrize("remand,appellant,respondent,expected", [
    ("La cause est renvoyée à l'intimée pour nouvelle décision.", "A.________", "Caisse nationale suisse d'assurance en cas d'accidents (CNA)", "remanded_to_insurer"),  # 8C_607 pattern
    ("La cause est renvoyée à la recourante pour instruction complémentaire et nouvelle décision.", "Caisse nationale suisse d'assurance en cas d'accidents (CNA)", "A.________", "remanded_to_insurer"),  # 8C_177
    ("La cause est renvoyée au recourant pour instruction complémentaire.", "Office de l'assurance-invalidité du canton de Genève", "A.________", "remanded_to_ai_office"),  # 8C_314
    ("La cause est renvoyée à l'intimé pour nouvelle décision.", "A.________", "Office de l'assurance-invalidité du canton de Vaud", "remanded_to_ai_office"),
    ("La cause est renvoyée à l'opposante pour nouvelle décision.", "A.________", "Helsana Assurances SA", "remanded_to_insurer"),
    ("La cause est renvoyée à la Cour de justice de la République et canton de Genève pour nouvelle décision.", "A.________", "Helsana Assurances SA", "remanded_to_lower_court"),
    ("La cause est renvoyée à l'autorité précédente pour nouvelle décision.", "A.________", "Helsana Assurances SA", "remanded_to_lower_court"),
    ("La cause est renvoyée à ladite juridiction pour nouvelle décision.", "A.________", "Helsana Assurances SA", "remanded_to_lower_court"),
    ("La cause est renvoyée à la CNA pour instruction.", "A.________", "Caisse nationale suisse d'assurance en cas d'accidents (CNA)", "remanded_to_insurer"),
])
def test_remand_targets_resolve_roles_through_the_header(remand, appellant, respondent, expected):
    header = HEADER_FR.format(app=appellant, arole="recourante" if "CNA" in appellant else "recourant", res=respondent, rrole="intimée" if "CNA" in respondent else "intimé")
    t = judgement(["Le recours est admis. L'arrêt cantonal est annulé. " + remand, "Frais."], header)
    assert O.gold_consequences(t, "approved")[0][-1] == expected


def test_remand_targets_de_it_and_demonstratives():
    de = judgement(["Die Beschwerde wird gutgeheissen. Das Urteil des Kantonsgerichts wird aufgehoben und die Sache an die Beschwerdegegnerin zurückgewiesen.", "Kosten."],
                   "Verfahrensbeteiligte\n\nA.________,\n\nBeschwerdeführer,\n\ngegen\n\nIV-Stelle des Kantons Bern,\n\nBeschwerdegegnerin.", "Demnach erkennt das Bundesgericht:")
    assert O.gold_consequences(de, "approved")[0] == ["lower_decision_annulled", "remanded_to_ai_office"]
    named = judgement(["Die Beschwerde wird gutgeheissen. Die Sache wird zu neuer Verfügung an die CSS Kranken-Versicherung AG zurückgewiesen."], "Verfahrensbeteiligte\n\nA.________,\n\nBeschwerdeführerin,\n\ngegen\n\nCSS,\n\nBeschwerdegegnerin.", "Demnach erkennt das Bundesgericht:")
    assert O.gold_consequences(named, "approved")[0] == ["remanded_to_insurer"]
    it = judgement(["Il ricorso è accolto. La causa è rinviata all'opponente per nuova decisione."], "Partecipanti al procedimento\n\nA.________,\n\nricorrente,\n\ncontro\n\nUfficio AI del Cantone Ticino,\n\nopponente.", "Per questi motivi, il Tribunale federale pronuncia:")
    assert O.gold_consequences(it, "approved")[0] == ["remanded_to_ai_office"]
    later = judgement(["Le recours est admis. La décision de l'office AI du 26 octobre 2023 est annulée. La cause est renvoyée à ce dernier pour nouvelle décision."],
                      HEADER_FR.format(app="A.________", arole="recourant", res="Office de l'assurance-invalidité", rrole="intimé"))
    assert O.gold_consequences(later, "approved")[0][-1] == "remanded_to_ai_office"  # "ce dernier" is the party named last
    unresolvable = judgement(["Le recours est admis. La cause est renvoyée à celle-ci pour nouvelle décision."], HEADER_FR.format(app="A.________", arole="recourant", res="B.________", rrole="intimé"))
    assert O.gold_consequences(unresolvable, "approved")[0] == ["remanded"]
    costs_only = judgement(["Le recours est admis. L'arrêt cantonal est annulé.", "La cause est renvoyée à la Cour de justice pour nouvelle décision sur les dépens."], HEADER_FR.format(app="A.________", arole="recourant", res="B.________", rrole="intimé"))
    assert O.gold_consequences(costs_only, "approved")[0] == ["lower_decision_annulled"]


def test_consequence_parsing_does_not_split_dates_or_names_and_emits_both_decisions():
    t = judgement(["Le recours est partiellement admis. L'arrêt du Tribunal cantonal du canton de Vaud du 20 février 2025 et la décision sur opposition du 8 juillet 2024 sont annulés. La cause est renvoyée à la recourante pour nouvelle décision.", "Frais."],
                  HEADER_FR.format(app="Caisse nationale suisse d'assurance en cas d'accidents (CNA)", arole="recourante", res="A.________", rrole="intimé"))
    assert O.gold_consequences(t, "partial_approval") == (["lower_decision_annulled", "insurer_decision_annulled", "remanded_to_insurer"], [])
    t = judgement(["Die Beschwerde wird gutgeheissen. Das Urteil des Kantonsgerichts Luzern vom 18. November 2024 wird aufgehoben und der Einspracheentscheid der Suva vom 15. November 2023 bestätigt."], "Verfahrensbeteiligte\n\nSuva,\n\nBeschwerdeführerin,\n\ngegen\n\nA.________,\n\nBeschwerdegegner.", "Demnach erkennt das Bundesgericht:")
    assert O.gold_consequences(t, "approved")[0] == ["lower_decision_annulled", "insurer_decision_confirmed"]
    t = judgement(["Le recours est admis. L'arrêt de la Chambre des assurances sociales de la Cour de justice de la République et canton de Genève du 2 mai 2025 est annulé et la décision sur opposition rendue par la recourante le 27 mai 2024 est confirmée."], HEADER_FR.format(app="GENERALI Assurances Générales SA", arole="recourante", res="A.________", rrole="intimée"))
    assert O.gold_consequences(t, "approved")[0] == ["lower_decision_annulled", "insurer_decision_confirmed"]


def test_insurer_decision_is_labelled_by_procedure_and_lower_court_by_type():
    iv = judgement(["Le recours est admis. L'arrêt cantonal est annulé et la décision de l'office AI du 1 mai 2024 confirmée."], HEADER_FR.format(app="Office de l'assurance-invalidité", arole="recourant", res="A.________", rrole="intimée").replace("Assurance-accidents", "Assurance-invalidité"))
    ctx = O.outcome_context(iv)
    assert ctx["procedure"] == "ruling"
    assert O.outcome_sentence("fr", "approved", ["lower_decision_annulled", "insurer_decision_confirmed"], ctx) == "Le recours de l'office AI est admis ; l'arrêt cantonal est annulé ; la décision est confirmée."
    assert O.outcome_sentence("de", "approved", ["insurer_decision_confirmed"], ctx).endswith("die Verfügung wird bestätigt.")
    uvg = O.outcome_context(judgement(["Le recours est admis."], HEADER_FR.format(app="A.________", arole="recourant", res="Suva", rrole="intimée")))
    assert uvg["procedure"] == "opposition" and "la décision sur opposition est confirmée" in O.outcome_sentence("fr", "approved", ["insurer_decision_confirmed"], uvg)
    fed = O.outcome_context(judgement(["Le recours est admis."], HEADER_FR.format(app="A.________", arole="recourant", res="Suva", rrole="intimée") + "\n\nrecours contre l'arrêt du Tribunal administratif fédéral du 3 mai 2024"))
    assert fed["lower"] == "federal"
    assert O.outcome_sentence("de", "approved", ["lower_decision_annulled", "remanded_to_lower_court"], fed) == (
        "Die Beschwerde der versicherten Person wird gutgeheissen; das Urteil des Bundesverwaltungsgerichts wird aufgehoben; die Sache wird zu neuem Entscheid an das Bundesverwaltungsgericht zurückgewiesen.")


@pytest.mark.parametrize("party,expected", [
    ("Caisse nationale suisse d'assurance en cas d'accidents (CNA), Division juridique, Fluhmattstrasse 1, 6002 Lucerne", "insurer"),
    ("Ausgleichskasse des Kantons Solothurn, Allmendweg 6, 4528 Zuchwil", "ausgleichskasse"),
    ("Caisse cantonale de compensation de Genève", "ausgleichskasse"),
    ("Bundesamt für Sozialversicherungen", "bsv"),
    ("Office fédéral des assurances sociales", "bsv"),
    ("IV-Stelle des Kantons Bern", "ai_office"),
    ("Office de l'assurance-invalidité du canton de Vaud", "ai_office"),
    ("B.________ Sàrl", "company"),
    ("C.________ AG", "company"),
    ("Helsana Versicherungen AG", "insurer"),
    ("A.________", "insured"), ("A.A.________", "insured"), ("Mme B.________", "insured"),
    ("Tribunal cantonal du Valais", "other"),
])
def test_party_classes(party, expected):
    assert O.party_class(party) == expected


def test_representatives_are_ignored_and_the_neutral_form_is_used_when_unsure():
    h = ("Verfahrensbeteiligte\n\nA.________,\n\nvertreten durch Rechtsanwalt Dr. X,\n\nBeschwerdeführer,\n\ngegen\n\n"
         "Suva, Fluhmattstrasse 1, 6002 Luzern,\n\nBeschwerdegegnerin.")
    roles = O.header_roles(judgement(["Die Beschwerde wird abgewiesen."], h, "Demnach erkennt das Bundesgericht:"))
    assert roles["appellant"] == "insured" and roles["respondent"] == "insurer"
    h = "Verfahrensbeteiligte\n\nA.________,\n\nvertreten durch Protekta Rechtsschutz-Versicherung AG,\n\nBeschwerdeführer,\n\ngegen\n\nIV-Stelle Bern,\n\nBeschwerdegegnerin."
    assert O.header_roles(judgement(["Die Beschwerde wird abgewiesen."], h, "Demnach erkennt das Bundesgericht:"))["appellant"] == "insured"
    h = "Partecipanti al procedimento\n\nA.________,\n\npatrocinata dall'avv. Y,\n\nricorrente,\n\ncontro\n\nBaloise Assicurazione SA,\n\nopponente."
    assert O.header_roles(judgement(["Il ricorso è accolto."], h, "Per questi motivi, il Tribunale federale pronuncia:"))["appellant"] == "insured"
    # a company, an unknown body and a missing header give the neutral wording without a party
    for appellant in ("B.________ Sàrl", "Tribunal cantonal du Valais"):
        ctx = O.outcome_context(judgement(["Le recours est rejeté."], HEADER_FR.format(app=appellant, arole="recourante", res="Suva", rrole="intimée")))
        assert O.outcome_sentence("fr", "dismissed", [], ctx) == "Le recours est rejeté."
    assert O.outcome_sentence("de", "approved", [], O.outcome_context("Kein Kopf.\n\nDemnach erkennt das Bundesgericht:\n\n1.\nDie Beschwerde wird gutgeheissen.")) == "Die Beschwerde wird gutgeheissen."


@pytest.mark.parametrize("app,expected_de,expected_fr", [
    ("Ausgleichskasse des Kantons Solothurn", "Die Beschwerde der Ausgleichskasse wird abgewiesen.", "Le recours de la caisse de compensation est rejeté."),
    ("Bundesamt für Sozialversicherungen", "Die Beschwerde des BSV wird abgewiesen.", "Le recours de l'OFAS est rejeté."),
    ("A.________", "Die Beschwerde der versicherten Person wird abgewiesen.", "Le recours de la personne assurée est rejeté."),
])
def test_closing_party_phrases(app, expected_de, expected_fr):
    ctx = O.outcome_context(judgement(["Le recours est rejeté."], HEADER_FR.format(app=app, arole="recourant", res="Suva", rrole="intimée")))
    assert O.outcome_sentence("de", "dismissed", [], ctx) == expected_de and O.outcome_sentence("fr", "dismissed", [], ctx) == expected_fr


def test_insured_gender_from_header_role_or_forms():
    assert O.insured_gender(judgement(["x"], HEADER_FR.format(app="A.________", arole="recourante", res="Suva", rrole="intimée"))) == "f"
    assert O.insured_gender(judgement(["x"], HEADER_FR.format(app="Suva", arole="recourante", res="A.________", rrole="intimé"))) == "m"
    assert O.insured_gender("Ohne Kopf. L'assurée est née en 1970. L'assurée a recouru.") == "f"
    assert O.insured_gender("Rien.") is None


@pytest.mark.parametrize("items,withdrawn,fr,de", [
    (["La cause est rayée du rôle."], True, "La cause est rayée du rôle à la suite du retrait du recours.", "Die Beschwerde wird infolge Rückzugs abgeschrieben."),
    (["La cause est rayée du rôle."], False, "La cause est rayée du rôle, le recours étant devenu sans objet.", "Das Verfahren wird als gegenstandslos abgeschrieben."),
])
def test_moot_and_withdrawal_wording(items, withdrawn, fr, de):
    assert O.gold_outcome(dispo(items)) == "moot"
    ctx = {"appellant": "other", "suva": False, "procedure": "opposition", "lower": "cantonal", "withdrawn": withdrawn}
    assert O.outcome_sentence("fr", "moot", [], ctx) == fr and O.outcome_sentence("de", "moot", [], ctx) == de


def test_withdrawal_is_read_from_the_considerations():
    t = judgement(["Le recours est sans objet."], HEADER_FR.format(app="A.________", arole="recourant", res="B.________", rrole="intimé")).replace("Texte.", "Le recourant a retiré son recours.")
    assert O.outcome_context(t)["withdrawn"] is True


def test_body_conflicts_only_for_federal_court_sentences():
    roles = {"appellant": "insurer", "respondent": "insured"}
    codes = ["lower_decision_annulled", "remanded_to_insurer"]
    assert O.body_conflicts("Le Tribunal fédéral renvoie la cause à l'intimée pour nouvelle décision.", codes, roles) != []
    assert O.body_conflicts("Le Tribunal fédéral renvoie la cause à la recourante pour nouvelle décision.", codes, roles) == []
    assert O.body_conflicts("Le tribunal cantonal a renvoyé la cause à l'intimée.", codes, roles) == []
    assert O.body_conflicts("Le Tribunal fédéral confirme l'arrêt cantonal.", ["lower_decision_confirmed"], roles) == []
    assert O.body_conflicts("Le Tribunal fédéral a annulé l'arrêt cantonal.", ["lower_decision_confirmed"], roles) != []


def test_verify_closing_independent_check():
    t = judgement(["Le recours est partiellement admis. L'arrêt cantonal est annulé. La cause est renvoyée à la recourante pour nouvelle décision."],
                  HEADER_FR.format(app="Caisse nationale suisse d'assurance en cas d'accidents (CNA)", arole="recourante", res="A.________", rrole="intimé"))
    good = "Le recours de la Suva est partiellement admis ; l'arrêt cantonal est annulé ; la cause est renvoyée à la Suva pour nouvelle décision."
    assert O.verify_closing(t, good) == {"outcome": True, "consequences": True, "remand": True}
    wrong_court = "Le recours de la Suva est partiellement admis ; l'arrêt cantonal est annulé ; la cause est renvoyée au tribunal cantonal pour nouvelle décision."
    assert O.verify_closing(t, wrong_court)["remand"] is False
    assert O.verify_closing(t, "Le recours est rejeté.")["outcome"] is False
    assert O.verify_closing(t, "Le recours est partiellement admis ; l'arrêt cantonal est confirmé.")["consequences"] is False


def test_remand_target_counts_over_the_corpus():
    from collections import Counter

    from common.data import load_dataset

    df = load_dataset()
    cnt = Counter()
    for t in df[df["docket_number"].str[:2].isin(["8C", "9C"])]["full_text"]:
        g = O.gold_outcome(t)
        if g in ("approved", "partial_approval"):
            cnt.update(c for c in O.gold_consequences(t, g)[0] if c.startswith("remanded"))
    total = sum(cnt.values())
    assert total > 100 and cnt["remanded_to_lower_court"] > 40 and cnt["remanded_to_insurer"] + cnt["remanded_to_ai_office"] > 40
    assert cnt["remanded"] / total < 0.15  # unresolved targets are rare
def test_contradicting_consequences_are_dropped_and_flagged():
    t = dispo(["Le recours est admis. L'arrêt cantonal est confirmé."])
    assert O.gold_consequences(t, "approved") == ([], ["consequence_contradiction:approved+lower_decision_confirmed"])
    t = dispo(["Le recours est rejeté. L'arrêt cantonal est annulé."])
    assert O.gold_consequences(t, "dismissed") == ([], ["consequence_contradiction:dismissed+lower_decision_annulled"])


@pytest.mark.parametrize("header,fallback,expected", [
    ("Participants à la procédure\n\nCaisse nationale suisse d'assurance en cas d'accidents (CNA), Lucerne,\n\nrecourante,\n\ncontre\n\nA.________,\n\nintimé.", "", "insurer"),
    ("Verfahrensbeteiligte\n\nA.________,\n\nBeschwerdeführer,\n\ngegen\n\nSuva,\n\nBeschwerdegegnerin.", "", "insured"),
    ("Verfahrensbeteiligte\n\nIV-Stelle des Kantons Bern,\n\nBeschwerdeführerin,\n\ngegen\n\nA.________", "", "ai_office"),
    ("Participants\n\nHelsana Assurances SA, Zurich,\n\nrecourante,\n\ncontre\n\nA.________", "", "insurer"),
    ("Ohne Parteien", "the insured person", "insured"),
    ("Ohne Parteien", "Suva", "insurer"),
])
def test_appellant_code(header, fallback, expected):
    text = f"Bundesgericht\n\n8C_1/2025\n\n{header}\n\nGegenstand\nX\n\nSachverhalt:\n\nA.\ny\n\nErwägungen:\n\n1.\nz\n\nDemnach erkennt das Bundesgericht:\n\n1.\nDie Beschwerde wird abgewiesen."
    assert O.appellant_code(text, fallback) == expected


def test_suva_in_text():
    assert O.suva_in_text("Die Suva zahlt") and O.suva_in_text("la CNA") and O.suva_in_text("l'INSAI")
    assert not O.suva_in_text("Helsana Versicherungen AG und die Visana")


@pytest.mark.parametrize("lang,result,cons,appellant,suva,expected", [
    ("de", "approved", ["lower_decision_annulled", "insurer_decision_confirmed"], "insurer", True,
     "Die Beschwerde der Suva wird gutgeheissen; das kantonale Urteil wird aufgehoben; der Einspracheentscheid wird bestätigt."),
    ("fr", "approved", ["lower_decision_annulled", "insurer_decision_confirmed"], "insurer", True,
     "Le recours de la Suva est admis ; l'arrêt cantonal est annulé ; la décision sur opposition est confirmée."),
    ("de", "dismissed", [], "insured", False, "Die Beschwerde der versicherten Person wird abgewiesen."),
    ("fr", "dismissed", [], "insurer", False, "Le recours de l'assureur est rejeté."),
    ("de", "partial_approval", ["remanded_to_lower_court"], "other", False, "Die Beschwerde wird teilweise gutgeheissen; die Sache wird zu neuem Entscheid an das kantonale Gericht zurückgewiesen."),
    ("de", "inadmissible", [], "insured", False, "Auf die Beschwerde wird nicht eingetreten."),
    ("fr", "inadmissible", [], "insured", False, "Le recours est irrecevable."),
    ("fr", "moot", [], "other", False, "La cause est rayée du rôle, le recours étant devenu sans objet."),
    ("de", "moot", [], "other", False, "Das Verfahren wird als gegenstandslos abgeschrieben."),
])
def test_outcome_sentence(lang, result, cons, appellant, suva, expected):
    assert O.outcome_sentence(lang, result, cons, appellant, suva) == expected
    assert O.classify_outcome(expected, lang) == result


def test_a_taxpayer_is_not_an_insured_person_and_administration_is_not_always_the_insurer():
    tax = "Participants à la procédure\n\nA.________,\n\nrecourant,\n\ncontre\n\nAdministration fiscale cantonale de la République et canton de Genève,\n\nintimée.\n\nObjet\n\nImpôt fédéral direct 2018"
    t = judgement(["Le recours est admis. L'arrêt cantonal est annulé. La cause est renvoyée à l'administration pour nouvelle décision."], tax)
    ctx = O.outcome_context(t)
    assert ctx["appellant"] == "other" and ctx["respondent"] == "other"
    assert O.gold_consequences(t, "approved")[0] == ["lower_decision_annulled", "remanded"]
    assert O.outcome_sentence("fr", "approved", ["remanded"], ctx) == "Le recours est admis ; la cause est renvoyée pour nouvelle décision."
    soc = tax.replace("Administration fiscale cantonale", "Office cantonal des assurances sociales").replace("Impôt fédéral direct 2018", "Assurance-vieillesse (AVS)")
    t = judgement(["Le recours est admis. La cause est renvoyée à l'administration pour nouvelle décision."], soc)
    assert O.gold_consequences(t, "approved")[0] == ["remanded_to_insurer"]


def test_decision_of_a_court_is_the_lower_decision_not_the_insurers():
    t = judgement(["Le recours est partiellement admis. La décision de la Cour des assurances sociales du Tribunal cantonal du Valais du 28 novembre 2025 est annulée et la cause lui est renvoyée pour nouvelle décision."],
                  HEADER_FR.format(app="A.________", arole="recourant", res="Suva", rrole="intimée"))
    assert O.gold_consequences(t, "partial_approval")[0] == ["lower_decision_annulled", "remanded_to_lower_court"]  # "lui" is the court named in front


def test_abbreviations_do_not_split_the_object_from_its_verb():
    t = judgement(["Die Beschwerde wird gutgeheissen. Der Entscheid des Versicherungsgerichts des Kantons St. Gallen vom 20. Februar 2025 wird aufgehoben und die Verfügung der IV-Stelle vom 22. August 2024 bestätigt."],
                  "Verfahrensbeteiligte\n\nIV-Stelle,\n\nBeschwerdeführerin,\n\ngegen\n\nA.________,\n\nBeschwerdegegner.", "Demnach erkennt das Bundesgericht:")
    assert O.gold_consequences(t, "approved")[0] == ["lower_decision_annulled", "insurer_decision_confirmed"]
    t = judgement(["Die Beschwerde wird teilweise gutgeheissen und der angefochtene Entscheid hinsichtlich der Steuerperiode 2014 aufgehoben. Im Übrigen wird die Beschwerde abgewiesen."], "Verfahrensbeteiligte\n\nA.________,\n\nBeschwerdeführer,\n\ngegen\n\nSuva,\n\nBeschwerdegegnerin.", "Demnach erkennt das Bundesgericht:")
    assert O.gold_consequences(t, "partial_approval")[0] == ["lower_decision_annulled"]


def test_verwaltungsgericht_is_a_court_not_the_administration():
    t = judgement(["Die Beschwerde wird gutgeheissen. Das Urteil des Verwaltungsgerichts des Kantons Aargau vom 22. Juli 2025 wird aufgehoben. Die Sache wird an das Verwaltungsgericht zurückgewiesen, damit es in der Angelegenheit neu entscheide."],
                  "Verfahrensbeteiligte\n\nA.________,\n\nBeschwerdeführer,\n\ngegen\n\nSuva,\n\nBeschwerdegegnerin.\n\nGegenstand\n\nUnfallversicherung", "Demnach erkennt das Bundesgericht:")
    assert O.gold_consequences(t, "approved")[0] == ["lower_decision_annulled", "remanded_to_lower_court"]
    t = judgement(["Die Beschwerde wird gutgeheissen. Die Sache wird an die Verwaltung zurückgewiesen."], "Verfahrensbeteiligte\n\nA.________,\n\nBeschwerdeführer,\n\ngegen\n\nSuva,\n\nBeschwerdegegnerin.", "Demnach erkennt das Bundesgericht:")
    assert O.gold_consequences(t, "approved")[0] == ["remanded_to_insurer"]


# ----------------------------------------------------------------------------- round 5: J1 to J7


def _case(items, parties, subject="Unfallversicherung", opener="Demnach erkennt das Bundesgericht:", considerations="Text."):
    body = "\n\n".join(f"{i}.\n\n{t}" for i, t in enumerate(items, 1))
    return f"Bundesgericht\n\n8C_1/2025\n\nVerfahrensbeteiligte\n\n{parties}\n\nGegenstand\n\n{subject}\n\nErwägungen:\n\n1.\n{considerations}\n\n{opener}\n\n{body}\n\nLuzern, 1. Mai 2026"


SUVA_PARTY = "A.________,\n\nBeschwerdeführer,\n\ngegen\n\nSchweizerische Unfallversicherungsanstalt (Suva),\n\nBeschwerdegegnerin."
SWICA_PARTY = "SWICA Versicherungen AG, Winterthur,\n\nBeschwerdeführerin,\n\ngegen\n\nErsatzkasse UVG, c/o Allianz Suisse,\n\nBeschwerdegegnerin."


def test_suva_is_a_party_only_when_the_header_or_the_dispositiv_names_it():
    mention = _case(["Die Beschwerde wird abgewiesen."], SWICA_PARTY, considerations="Anders als im Fall der Suva (BGE 1) wird hier die CNA erwähnt.")
    assert O.suva_in_text(mention) and not O.suva_is_party(mention) and O.outcome_context(mention)["suva"] is False
    assert O.outcome_sentence("de", "dismissed", [], O.outcome_context(mention)) == "Die Beschwerde des Versicherers wird abgewiesen."
    assert O.suva_is_party(_case(["Die Beschwerde wird abgewiesen."], SUVA_PARTY))
    dispo = _case(["Die Beschwerde wird gutgeheissen. Die Sache wird an die Suva zurückgewiesen."], "A.________,\n\nBeschwerdeführer,\n\ngegen\n\nUnfallversicherung X,\n\nBeschwerdegegnerin.")
    assert O.suva_is_party(dispo)
    assert O.suva_is_party(_case(["Le recours est rejeté."], "Participants à la procédure\n\nCaisse nationale suisse d'assurance en cas d'accidents (CNA),\n\nrecourante,\n\ncontre\n\nA.________,\n\nintimé.").replace("Verfahrensbeteiligte\n\nParticipants à la procédure", "Participants à la procédure"))


@pytest.mark.parametrize("dispo,expected", [
    (["La cause est rayée du rôle par suite de retrait du recours."], True),
    (["Das Verfahren wird infolge Rückzugs der Beschwerde abgeschrieben."], True),
    (["La causa è stralciata dai ruoli a seguito del ritiro del ricorso."], True),
    (["La cause est rayée du rôle."], False),
    (["Das Verfahren wird als gegenstandslos abgeschrieben."], False),
])
def test_withdrawal_is_read_from_the_dispositiv(dispo, expected):
    t = _case(dispo, SUVA_PARTY, considerations="Der Beschwerdeführer hat weder den Vorschuss bezahlt noch die Beschwerde zurückgezogen.")
    assert O.gold_outcome(t) == "moot" and O.withdrawn(t) is expected  # "nicht zurückgezogen" in the reasoning is no withdrawal


def test_withdrawal_in_the_reasoning_counts_when_the_dispositiv_gives_no_reason():
    t = _case(["Die Beschwerde wird als gegenstandslos abgeschrieben."], SUVA_PARTY, considerations="Der Beschwerdeführer hat die Beschwerde am 3. Mai 2026 zurückgezogen.")
    assert O.withdrawn(t) is True


@pytest.mark.parametrize("sentence", [
    "Die Sache wird zur Neubeurteilung der Integritätsentschädigung an die Suva zurückgewiesen.",
    "Die Sache wird zur Neuberechnung der Kurzarbeitsentschädigung an das Amt zurückgewiesen.",
])
def test_remand_with_entschaedigung_is_still_a_remand(sentence):
    t = _case(["Die Beschwerde wird gutgeheissen. " + sentence], SUVA_PARTY)
    assert any(c.startswith("remanded") for c in O.gold_consequences(t, "approved")[0])


@pytest.mark.parametrize("sentence", [
    "Die Sache wird zur Neuverlegung der Kosten des vorangegangenen Verfahrens an das Gericht zurückgewiesen.",
    "La cause est renvoyée à l'autorité cantonale pour nouvelle décision sur les frais et dépens.",
    "Die Sache wird zur Neuverlegung der Parteientschädigung zurückgewiesen.",
])
def test_remand_for_costs_only_is_ignored(sentence):
    t = _case(["Die Beschwerde wird gutgeheissen.", sentence], SUVA_PARTY)
    assert O.gold_consequences(t, "approved")[0] == []


def test_german_remand_target_is_the_verbs_own_not_one_in_a_subordinate_clause():
    t = _case(["Die Beschwerde wird gutgeheissen. Die Sache wird an die Suva zurückgewiesen, damit sie, nach Abklärung der Frage durch das kantonale Gericht, neu verfüge."], SUVA_PARTY)
    assert O.gold_consequences(t, "approved")[0] == ["remanded_to_insurer"]


@pytest.mark.parametrize("sentence,expected", [
    ("L'arrêt cantonal est annulé, la cause lui étant renvoyée pour nouvelle décision sur le droit de la recourante.", "remanded_to_lower_court"),
    ("L'arrêt cantonal est annulé et la cause lui est renvoyée.", "remanded_to_lower_court"),
    ("La décision de l'office AI du 3 mai 2024 est annulée. La cause leur est renvoyée pour nouvelle décision.", "remanded_to_ai_office"),
    ("La décision de l'Office AI est annulée. La cause est renvoyée à cet office pour nouvelle décision.", "remanded_to_ai_office"),
])
def test_pronoun_targets_lui_leur_cet_office(sentence, expected):
    t = judgement(["Le recours est admis. " + sentence], "Participants à la procédure\n\nA.________,\n\nrecourante,\n\ncontre\n\nOffice de l'assurance-invalidité du canton de Vaud,\n\nintimé.\n\nObjet\n\nAssurance-invalidité")
    assert O.gold_consequences(t, "approved")[0][-1] == expected


@pytest.mark.parametrize("line,cls", [
    ("A.________, vertreten durch Rechtsanwalt Dr. X,", "insured"),
    ("A.________, représenté par Me Y, avocat,", "insured"),
    ("A.________, handelnd durch seine Beiständin B.________ und diese vertreten durch Procap Schweiz,", "insured"),
    ("Solida Assurances SA, Saumackerstrasse 35, 8048 Zurich, représentée par Me Z, avocat,", "insurer"),
    ("HDI Global SE, Hannover, Niederlassung Zürich/Schweiz, vertreten durch Rechtsanwalt Bürkle,", "insurer"),
    ("A.________ AG, vertreten durch B.________ GmbH,", "company"),
    ("Ausgleichskasse medisuisse, Frongartenstrasse 9,", "ausgleichskasse"),
])
def test_party_and_representative_on_one_line(line, cls):
    t = _case(["Die Beschwerde wird abgewiesen."], f"{line}\n\nBeschwerdeführerin,\n\ngegen\n\nSuva,\n\nBeschwerdegegnerin.")
    assert O.header_roles(t)["appellant"] == cls


def test_italian_role_words_carry_no_gender():
    it = "Partecipanti al procedimento\n\nA.________,\n\npatrocinata dall'avv. Y,\n\nricorrente,\n\ncontro\n\nUfficio AI del Cantone Ticino,\n\nopponente.\n\nOggetto\n\nAssicurazione per l'invalidità"
    t = f"Tribunale federale\n\n{it}\n\nConsiderando in diritto:\n\n1.\nIl ricorrente ha detto. Il ricorrente insiste.\n\nPer questi motivi, il Tribunale federale pronuncia:\n\n1.\n\nIl ricorso è respinto."
    assert O._female("ricorrente,") is None and O._female("opponente.") is None and O._female("recourante,") is True
    assert O.header_roles(t)["appellant_f"] is None and O.insured_gender(t) == "m"  # "il ricorrente" twice
    assert O.insured_gender(t.replace("Il ricorrente", "La ricorrente")) == "f"


# ----------------------------------------------------------------------------- K1 to K3, K8


def test_k1_target_named_after_the_verb_wins_whatever_the_distance():
    it = judgement(["Il ricorso è accolto. La sentenza del Tribunale delle assicurazioni del Cantone Ticino del 14 aprile 2025 è annullata e la causa è rinviata all'Istituto nazionale svizzero di assicurazione contro gli infortuni (INSAI) affinché emetta una decisione formale."],
                   "Partecipanti al procedimento\n\nA.________,\n\nricorrente,\n\ncontro\n\nIstituto nazionale svizzero di assicurazione contro gli infortuni (INSAI),\n\nopponente.\n\nOggetto\n\nAssicurazione contro gli infortuni", "Per questi motivi, il Tribunale federale pronuncia:")
    assert O.gold_consequences(it, "approved")[0] == ["lower_decision_annulled", "remanded_to_insurer"]
    far = judgement(["Le recours est admis. L'arrêt est annulé et la cause est renvoyée à la Caisse nationale suisse d'assurance en cas d'accidents (CNA) afin qu'elle rende une nouvelle décision après avoir entendu le Tribunal cantonal."],
                    HEADER_FR.format(app="A.________", arole="recourant", res="Caisse nationale suisse d'assurance en cas d'accidents (CNA)", rrole="intimée"))
    assert O.gold_consequences(far, "approved")[0][-1] == "remanded_to_insurer"


def test_k2_ausgleichskasse_is_not_a_plain_kasse():
    t = _case(["Die Beschwerde wird gutgeheissen. Die Sache wird an die Ausgleichskasse des Kantons Bern zurückgewiesen, damit sie neu verfügt."],
              "A.________,\n\nBeschwerdeführerin,\n\ngegen\n\nAusgleichskasse des Kantons Bern, Abteilung Ergänzungsleistungen,\n\nBeschwerdegegnerin.", subject="Ergänzungsleistung zur AHV/IV")
    assert O.gold_consequences(t, "approved")[0] == ["remanded_to_ausgleichskasse"]
    assert O.outcome_sentence("de", "approved", ["remanded_to_ausgleichskasse"], O.outcome_context(t)).endswith("an die Ausgleichskasse zurückgewiesen.")


def test_k3_division_name_is_not_invalidity_insurance_and_welfare_appellants_are_other():
    division = "Bundesgericht\n\nIV. öffentlich-rechtliche Abteilung\n\nVerfahrensbeteiligte\n\nA.________,\n\nBeschwerdeführer,\n\ngegen\n\nGemeinde Volketswil,\n\nBeschwerdegegnerin.\n\nGegenstand\n\nSozialhilfe\n\nErwägungen:\n\n1.\nX\n\nDemnach erkennt das Bundesgericht:\n\n1.\nDie Beschwerde wird abgewiesen."
    assert O.header_roles(division)["social"] is False and O.appellant_code(division) == "other"
    ctx = O.outcome_context(division)
    assert O.outcome_sentence("de", "dismissed", [], ctx) == "Die Beschwerde wird abgewiesen."
    social = division.replace("Sozialhilfe", "Invalidenversicherung").replace("Gemeinde Volketswil", "IV-Stelle Zürich")
    assert O.appellant_code(social) == "insured"
    tax_welfare_it = "Tribunale federale\n\nIV Corte di diritto pubblico\n\nPartecipanti al procedimento\n\nA.________,\n\nricorrente,\n\ncontro\n\nUfficio del sostegno sociale (USSI),\n\nopponente.\n\nOggetto\n\nAssistenza sociale (restituzione)\n\nPer questi motivi, il Tribunale federale pronuncia:\n\n1.\nIl ricorso è respinto."
    assert O.appellant_code(tax_welfare_it) == "other"


def test_k8_plural_decisions_are_the_insurers_decisions():
    t = judgement(["Le recours est partiellement admis. Le jugement du Tribunal administratif du canton de Berne du 20 juin 2025 et les décisions de l'Office AI Canton de Berne du 3 novembre 2023 sont annulés. La cause est renvoyée à l'office intimé pour nouvelle décision."],
                  HEADER_FR.format(app="A.________", arole="recourante", res="Office AI Canton de Berne", rrole="intimé").replace("Assurance-accidents", "Assurance-invalidité"))
    assert O.gold_consequences(t, "partial_approval")[0] == ["lower_decision_annulled", "insurer_decision_annulled", "remanded_to_ai_office"]
    de = _case(["Die Beschwerde wird gutgeheissen. Die Einspracheentscheide und die Verfügungen werden aufgehoben."], SUVA_PARTY)
    assert "insurer_decision_annulled" in O.gold_consequences(de, "approved")[0]
