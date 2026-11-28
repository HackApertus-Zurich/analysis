import json

import pandas as pd
import pytest

from summarize import glossary as G
from summarize import judgement as J
from summarize import references as REF
from summarize import summarize as S


class FakeClient:
    """Stands in for LLMClient: replies by call order from `replies`, records messages."""

    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, max_tokens=800):
        self.calls.append(messages)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


JUDGEMENT = """Bundesgericht

8C_1/2025

Urteil vom 3. Februar 2026

Verfahrensbeteiligte

Suva, Fluhmattstrasse 1, 6002 Luzern,

Beschwerdeführerin,

gegen

A.________,

Beschwerdegegner.

Gegenstand
Unfallversicherung (Erlass)

Sachverhalt:

A.
Der Versicherte bezog Taggelder der Suva.

Erwägungen:

1.
Eintreten.

2.
2.1
Regel.
2.2
Mehr Regel.

3.
Anwendung.

Demnach erkennt das Bundesgericht:

1.
Die Beschwerde wird gutgeheissen. Das Urteil des Kantonsgerichts wird aufgehoben und der Einspracheentscheid bestätigt.
"""


def skeleton_obj(**over):
    o = {
        "appellant": "Suva", "insurer": "Suva", "lower_court": "Cantonal court", "facts": ["Facts."], "legal_issue": "Issue.",
        "rules": [{"point": "Rule.", "considerations": ["2.1", "E. 2.2"], "provisions": ["Art. 25 ATSG"]}],
        "application": [{"point": "Application.", "considerations": ["3", "9.9"]}],
        "outcome": {"result": "approved"}, "provisions": ["Art. 25 ATSG"],
    }
    o.update(over)
    return o


# ----------------------------------------------------------------------------- references


@pytest.fixture(scope="module")
def refs():
    return REF.load_references()


def test_parser_real_references(refs):
    assert len(refs) == 55
    assert "8C_176/2025" in refs  # file name "Export_8C_176_2025 3.html" with a space
    langs = [r.orig_lang for r in refs.values()]
    assert langs.count("fr") == 31 and langs.count("de") == 24
    r = refs["8C_613/2025"]
    assert r.header == "Arrêt du TF 8C_613_2025 du 27 mars 2026"
    assert r.de.startswith("Ein Versicherter bezog") and r.fr.startswith("Un assuré percevait")
    assert r.author.startswith("Villa Rebeca") and "8C_613-2025" in r.link
    assert all(r.de and r.fr for r in refs.values())
    same = sum(len(r.de.split("\n\n")) == len(r.fr.split("\n\n")) for r in refs.values())
    assert same == 54


def test_parse_reference_edge_cases():
    raw = ("<h1>BGer-Urteil 8C_1/2025 vom 1. Mai 2026BGer-Urteil 8C_1/2025 vom 1. Mai 2026</h1><h2>Text DE</h2><p>Eins.</p><p>Zwei.</p>"
           "<h2>Text FR</h2><p>Un.</p><p>Deux.</p><h2>Link zum Urteil</h2><p><a href='https://x.ch/a?b=1'>x</a></p><h2>Autor</h2><p>Muster (MUS)</p>")
    r = REF.parse_reference(raw, "Export_8C_1_2025 3.html")
    assert r.docket == "8C_1/2025" and r.header == "BGer-Urteil 8C_1/2025 vom 1. Mai 2026"
    assert r.orig_lang == "de" and r.de == "Eins.\n\nZwei." and r.fr == "Un.\n\nDeux." and r.author == "Muster (MUS)"
    assert REF.parse_reference("<p>nothing</p>", "Export_8C_1_2025.html") is None
    it = REF.parse_reference(raw.replace("BGer-Urteil", "Sentenza del TF"), "Export_8C_1_2025.html")
    assert it.orig_lang == "de" and it.original() == it.de


# ----------------------------------------------------------------------------- few-shot selection


def mk(docket, lang, de, fr):
    return REF.Reference(docket, "f", "h", de, fr, "a", "l", lang)


PAD = " Füllwort" * 45  # references under 40 words are stubs and never examples
POOL = {
    "A": mk("A", "de", "Taggeld Unfall Integritätsentschädigung Art. 24 UVG" + PAD, "x"),
    "B": mk("B", "de", "Erlass Rückerstattung grobe Fahrlässigkeit Art. 25 ATSG" + PAD, "x"),
    "C": mk("C", "fr", "x", "remise restitution négligence grave art. 25 LPGA" + PAD),
    "D": mk("D", "fr", "x", "indemnité journalière accident indemnité pour atteinte à l'intégrité art. 24 LAA" + PAD),
    "E": mk("E", "fr", "x", "revenu sans invalidité revenu d'invalide office AI" + PAD),
    "F": mk("F", "de", "Einsprache Verfügung Verfahren" + PAD, "x"),
}


def test_few_shot_language_filter_and_exclusion():
    q = "Erlass der Rückerstattung bei grober Fahrlässigkeit, Art. 25 ATSG"
    de = REF.select_few_shot(q, "de", POOL, exclude="none", k=2)
    assert [r.docket for r in de][0] == "B" and all(r.orig_lang == "de" for r in de)
    fr = REF.select_few_shot(q, "fr", POOL, exclude="none", k=2)
    assert fr[0].docket == "C"  # cross-lingual match through glossary canonicalisation
    assert all(r.orig_lang == "fr" for r in fr)
    loo = REF.select_few_shot(q, "de", POOL, exclude="B", k=3)
    assert "B" not in [r.docket for r in loo] and len(loo) == 2
    assert REF.select_few_shot(q, "fr", POOL, exclude="C", k=1)[0].docket != "C"


def test_few_shot_deterministic_on_ties():
    pool = {k: mk(k, "de", "gleicher Text" + PAD, "x") for k in "ZYX"}
    assert [r.docket for r in REF.select_few_shot("anderes", "de", pool, "none")] == ["X", "Y", "Z"]


# ----------------------------------------------------------------------------- few-shot: stubs

def test_few_shot_excludes_stub_references():
    pool = {"S": mk("S", "de", "Erlass Art. 25 ATSG", "x"), "L": mk("L", "de", "Erlass Art. 25 ATSG " + "Wort " * 45, "x")}
    assert [r.docket for r in REF.select_few_shot("Erlass Art. 25 ATSG", "de", pool, "none", k=3)] == ["L"]


# ----------------------------------------------------------------------------- judgement text


def test_consideration_numbers_and_split():
    assert J.consideration_numbers(JUDGEMENT) == {"1", "2", "2.1", "2.2", "3"}
    s = J.split_judgement(JUDGEMENT)
    assert "Taggelder" in s["facts"] and "Regel" in s["considerations"] and s["dispositiv"].startswith("Demnach")
    assert "Taggelder" not in s["considerations"]
    assert J.consideration_numbers("nothing") == set()


def test_consideration_numbers_ignore_leading_case_lines_and_dispositiv_items():
    text = "Erwägungen:\n\n3.\n3.10\nText\n96 V 100\nzitiert\n12 Monate\n\nDemnach erkennt das Bundesgericht:\n\n1.\nA.\n\n7.\nB."
    assert J.consideration_numbers(text) == {"3", "3.10"}


@pytest.mark.parametrize("closing", [
    "Demnach erkennt das Bundesgericht:", "DEMNACH ERKENNT DAS BUNDESGERICHT:", "Demnach erkennt das präsidierende Mitglied:",
    "erkennt die Präsidentin:", "erkennt der Präsident:", "erkennt das präsidierende Mitglied,", "Das Bundesgericht erkennt:",
    "Demnach verfügt der Einzelrichter:", "Par ces motifs, le Président prononce :", "par ces motifs, le Tribunal fédéral prononce :",
    "Par ces motifs, le Juge unique prononce :", "Per questi motivi, il Tribunale federale pronuncia:", "Ordonne :",
])
def test_dispositiv_openers(closing):
    text = f"Erwägungen:\n\n1.\nText, der Beschwerdeführer erkennt dies nicht.\n\n{closing}\n\n1.\nDie Beschwerde wird abgewiesen.\n\nLuzern, 1. Mai 2026\nDer Präsident: X"
    assert J.split_judgement(text)["dispositiv"].startswith(closing)
    assert J.consideration_numbers(text) == {"1"}


def test_dispositiv_always_kept_even_without_opener():
    text = "Erwägungen:\n\n1.\n" + "Text. " * 3000 + "\n\nKein Marker hier.\nUrteil lautet: Beschwerde abgewiesen."
    s = J.split_judgement(text)
    assert "Beschwerde abgewiesen" in s["dispositiv"] and "Beschwerde abgewiesen" in J.build_excerpt(text, 5000)


def test_dispositiv_detection_rate_on_corpus():
    from common.data import load_dataset

    df = load_dataset()
    found = sum(J.find_dispositiv(t) is not None for t in df["full_text"])
    assert found / len(df) > 0.99, f"{found}/{len(df)}"


def test_excerpt_budget_and_priority():
    blocks = "\n".join(f"{i}.\n" + ("Inhalt %d. " % i) * 800 for i in range(1, 9))
    text = "Kopf\n\nSachverhalt:\n" + "Fakt. " * 5000 + "\n\nErwägungen:\n" + blocks + "\n\nDemnach erkennt das Bundesgericht:\nDispositiv-Ende"
    ex = J.build_excerpt(text, 12000)
    assert len(ex) <= 12600
    assert ex.rstrip().endswith("Dispositiv-Ende")
    assert "[...]" in ex and all(f"Inhalt {i}." in ex for i in range(1, 9))  # every block keeps some text
    assert J.build_excerpt("kurz", 100) == "kurz"


def test_excerpt_cuts_a_long_text_before_the_first_block():
    text = "Kopf\n\nErwägungen:\n" + "Vorspann. " * 4000 + "\n1.\nA. " * 1 + "\n2.\n" + "B " * 5000 + "\n\nDemnach erkennt das Bundesgericht:\nEnde"
    assert len(J.build_excerpt(text, 6000)) <= 6300


# ----------------------------------------------------------------------------- glossary


def test_forbidden_terms_de_fr():
    assert G.check_forbidden("Die Einspruchsfrist lief gemäss Erw. 3 ab; die Klage wurde zugelassen (BGE 140 V 1).", "de") == [
        "Einspruchsfrist", "Erw.", "Klage", "BGE"]
    assert G.check_forbidden("Die Einsprache wurde abgewiesen (E. 3.1).", "de") == []
    assert G.check_forbidden("Selon l'ATF 140 V 1, l'objection est rejetée (Erw. 2).", "fr") == ["ATF", "Erw.", "objection"]
    assert G.check_forbidden("L'opposition est rejetée (consid. 3.1).", "fr") == []


def test_glossary_covers_required_terms_and_block():
    g = G.load_glossary()
    de = {t["de"] for t in g["terms"]}
    for term in ["Taggeld", "Integritätsentschädigung", "Einsprache", "Einspracheentscheid", "Valideneinkommen", "Invalideneinkommen",
                 "unfallähnliche Körperschädigung", "Berufskrankheit", "Rückfall und Spätfolgen", "Wagnis", "Zumutbarkeitsprofil",
                 "ausgeglichener Arbeitsmarkt", "Erlass", "Rückerstattung", "grobe Fahrlässigkeit", "kantonales Gericht", "IV-Stelle",
                 "gutgeheissen", "abgewiesen", "Nichteintreten", "Rückweisung", "natürliche Kausalität", "adäquate Kausalität"]:
        assert term in de, term
    ab = {a["de"]: a["fr"] for a in g["abbreviations"]}
    assert ab["UVG"] == "LAA" and ab["ATSG"] == "LPGA" and ab["UVV"] == "OLAA" and ab["IVG"] == "LAI" and ab["LSE"] == "ESS" and ab["E."] == "consid."
    assert "NIE: Einspruch" in G.glossary_block("de") and "JAMAIS: objection" in G.glossary_block("fr")
    assert "Erlass" in G.canonicalise("la remise") and "ATSG" in G.canonicalise("art. 25 LPGA")


@pytest.mark.parametrize("src,expected", [
    ("1'234.50 fr.", "CHF 1'234.50"),
    ("16'751 fr. 65", "CHF 16'751.65"),
    ("134 fr. 40 par jour", "CHF 134.40 par jour"),
    ("3'000 fr.-", "CHF 3'000.-"),
    ("3'000 fr.--", "CHF 3'000.-"),
    ("une indemnité de 1'000 fr. pour la procédure", "une indemnité de CHF 1'000 pour la procédure"),
    ("800 fr. 15 jours", "CHF 800 15 jours"),  # 15 is a duration, not cents
    ("2000 fr. 5 mois", "CHF 2000 5 mois"),
    ("CHF 100 et 12.5 fr.", "CHF 100 et 12.5 fr."),
    ("1'000 fr. 3 fois", "CHF 1'000 3 fois"), ("12 fr. 20 %", "CHF 12 20 %"), ("800 fr. 4 salaires", "CHF 800 4 salaires"), ("200 fr. 5 personnes", "CHF 200 5 personnes"),
    ("1 234 fr. 50", "CHF 1'234.50"), ("1 234 fr.", "CHF 1'234"), ("CHF 1'234 fr. 50", "CHF 1'234 fr. 50"),  # no "CHF CHF"
    ("5'000 fr.,", "CHF 5'000,"),
])
def test_amounts(src, expected):
    assert G.normalise_amounts(src)[0] == expected


def test_replacements_never_change_case_or_gender_and_leftovers_stay_flagged():
    for bad in ["Der Einspruch und die Einsprüche", "die Erlass", "seine gute Glaubwürdigkeit", "Die gute Glaubwürdigkeit ist ausgeschlossen"]:
        text, n = G.apply_replacements(bad, "de")
        assert text == bad and n == 0 and G.check_forbidden(text, "de")
    assert G.apply_replacements("gemäss Erw. 3", "de")[0] == "gemäss E. 3"
    assert G.check_forbidden("Einsprüche, Einspruchs, Einspruch", "de") == ["Einsprüche", "Einspruchs", "Einspruch"]
    assert G.fix_hint("Einspruch", "de") == "Einspruch (-> Einsprache)" and G.fix_hint("die Erlass", "de") == "die Erlass (-> der Erlass)"


def test_cna_becomes_suva_only_when_the_judgement_is_about_suva():
    assert G.apply_replacements("l'INSAI et la CNA", "fr", suva=True)[0] == "la Suva"  # duplicates collapse
    assert G.apply_replacements("la CNA", "fr", suva=False)[0] == "la CNA"
    assert G.apply_replacements("Die CNA", "de", suva=True)[0] == "Die Suva" and G.apply_replacements("Die CNA", "de", suva=False)[0] == "Die CNA"


def test_lse_becomes_ess_only_in_wage_statistics_context():
    assert G.apply_replacements("selon les tables LSE (RSS)", "fr")[0] == "selon les tables ESS (ESS)"
    assert G.apply_replacements("art. 5 LSE, RS 823.11", "fr")[0] == "art. 5 LSE, RS 823.11"
    assert G.apply_replacements("selon la LSE RS 734.7", "fr")[0] == "selon la LSE RS 734.7"


# ----------------------------------------------------------------------------- skeleton


def test_validate_skeleton_drops_unknown_considerations():
    valid = J.consideration_numbers(JUDGEMENT)
    sk, flags = S.validate_skeleton(skeleton_obj(), valid)
    assert sk["rules"][0]["considerations"] == ["2.1", "2.2"]
    assert sk["application"][0]["considerations"] == ["3"]
    assert flags == ["skeleton_dropped_consideration:application:9.9"]
    assert S.skeleton_numbers(sk) == ["2.1", "2.2", "3"] and sk["facts"] == ["Facts."]


def test_validate_skeleton_normalises_ranges_prefixes_and_keeps_strings():
    valid = {"3", "3.1", "3.2", "3.3", "3.10", "4"}
    obj = skeleton_obj(rules=[{"point": "r", "considerations": ["3.1-3.3", "Consid. 3.10", "E 4"]}],
                       application=[{"point": "a", "considerations": ["3.1 à 3.3", "Erwägung 3.2", 3]}])
    sk, flags = S.validate_skeleton(obj, valid)
    assert sk["rules"][0]["considerations"] == ["3.1", "3.3", "3.10", "4"]
    assert sk["application"][0]["considerations"] == ["3.1", "3.3", "3.2", "3"]
    assert flags == []


def test_validate_skeleton_gold_outcome_and_unusable_result():
    sk, flags = S.validate_skeleton(skeleton_obj(), {"2.1"}, gold="dismissed")
    assert sk["outcome"]["result"] == "dismissed" and "skeleton_outcome_corrected:approved->dismissed" in flags
    sk, _ = S.validate_skeleton(skeleton_obj(outcome={"result": "returned"}), {"2.1"}, gold="approved")
    assert sk["outcome"]["result"] == "approved"
    with pytest.raises(S.SkeletonError):
        S.validate_skeleton(skeleton_obj(outcome={"result": "returned"}), {"2.1"})


def test_validate_skeleton_drops_insurer_name_that_is_not_in_the_judgement():
    sk, flags = S.validate_skeleton(skeleton_obj(insurer="Helsana"), {"2.1"}, source=JUDGEMENT)
    assert sk["insurer"] == "" and "skeleton_insurer_not_in_text:Helsana" in flags
    assert S.validate_skeleton(skeleton_obj(insurer="suva"), {"2.1"}, source=JUDGEMENT)[0]["insurer"] == "suva"


@pytest.mark.parametrize("bad", [
    {"rules": []}, {"facts": ""}, {"outcome": {"result": "won"}}, {"application": "text"}, {"outcome": None},
])
def test_validate_skeleton_rejects(bad):
    with pytest.raises(S.SkeletonError):
        S.validate_skeleton(skeleton_obj(**bad), {"1"})


def test_s1_prompt_placeholders_and_no_model_consequences():
    prompt = S.s1_system()
    assert "<n.n>" in prompt and '"5.2.1"' not in prompt.split("Rules:")[0] and "consequences" not in prompt and '"insurer"' in prompt


def test_extract_json_tolerates_fences_and_prose():
    assert S.extract_json('Hier:\n```json\n{"a": 1}\n```\nfertig') == {"a": 1}
    assert S.extract_json('{"a": "zwei\nZeilen"}') == {"a": "zwei\nZeilen"}  # raw newline inside a string
    with pytest.raises(S.SkeletonError):
        S.extract_json("kein json")


def test_format_header():
    assert S.format_header("8C_613/2025", "2026-03-27", "de") == "BGer-Urteil 8C_613/2025 vom 27. März 2026"
    assert S.format_header("8C_613/2025", "2026-03-27", "fr") == "Arrêt du TF 8C_613/2025 du 27 mars 2026"
    assert S.format_header("8C_1/2025", "2026-02-01", "fr") == "Arrêt du TF 8C_1/2025 du 1er février 2026"


# ----------------------------------------------------------------------------- clean_summary and outcome stripping


def test_clean_summary_strips_header_fences_labels_and_joins_broken_lines():
    raw = "```\nBGer-Urteil 8C_1/2025 vom 3. Februar 2026\nDer Versicherte erhielt\nTaggelder von CHF 100.\n\nErgebnis (verbindlich): gutgeheissen\n\nIssue : Le recours est admis.\n```"
    assert S.clean_summary(raw, "h") == "Der Versicherte erhielt Taggelder von CHF 100."
    assert S.clean_summary("Satz eins.\nSatz zwei.", "h") == "Satz eins.\n\nSatz zwei."  # a break after a full stop is a paragraph break


@pytest.mark.parametrize("body,lang,kept,stated", [
    ("Text.\n\nDie Beschwerde der Suva wird gutgeheissen; der Erlass wird verweigert.", "de", "Text.", "approved"),
    ("Text mit Grund. Das Bundesgericht heisst die Beschwerde gut.", "de", "Text mit Grund.", "approved"),
    ("Text.\n\nLe recours de la Suva est admis ; la remise est refusée.", "fr", "Text.", "approved"),
    ("Text.\n\nLe Tribunal fédéral admet le recours.", "fr", "Text.", "approved"),
    ("Text.\n\nDas kantonale Gericht hiess die Beschwerde gut.", "de", "Text.\n\nDas kantonale Gericht hiess die Beschwerde gut.", None),
    ("Nur ein Absatz mit Beschwerde abgewiesen.", "de", "Nur ein Absatz mit Beschwerde abgewiesen.", None),
])
def test_strip_outcome(body, lang, kept, stated):
    assert S.strip_outcome(body, lang) == (kept, stated)


# ----------------------------------------------------------------------------- pipeline with mocked LLM


def dataset():
    return pd.DataFrame([{"docket_number": "8C_1/2025", "decision_date": "2026-02-03", "language_detected": "de", "outcome": "dismissed",
                          "title": "Unfallversicherung (Erlass)", "full_text": JUDGEMENT}])


DE_OK = "Ein Versicherter bezog Taggelder. " * 30 + "(E. 2.1)\n\nDie Beschwerde der Suva wird gutgeheissen."
FR_OK = "Un assuré percevait des indemnités. " * 35 + "(consid. 2.1, 2.2 et 3)\n\nLe recours de la Suva est admis."
CLOSING_DE = "Die Beschwerde der Suva wird gutgeheissen; das kantonale Urteil wird aufgehoben; der Einspracheentscheid wird bestätigt."
CLOSING_FR = "Le recours de la Suva est admis ; l'arrêt cantonal est annulé ; la décision sur opposition est confirmée."


def summarizer(client, refs=None, df=None, **kw):
    return S.Summarizer(client, dataset() if df is None else df, refs or {}, faithfulness=False, corpus_check=False, **kw)


def test_pipeline_one_code_built_closing_sentence_and_gold_outcome():
    long_ex = "Wort " * 45
    refs = {"8C_1/2025": mk("8C_1/2025", "de", "Selbst Erlass Art. 25 ATSG " + long_ex, "x"),
            "8C_2/2025": mk("8C_2/2025", "de", "Erlass Art. 25 ATSG " + long_ex, "x"),
            "8C_3/2025": mk("8C_3/2025", "fr", "x", "remise art. 25 LPGA " + long_ex)}
    client = FakeClient([json.dumps(skeleton_obj()), DE_OK, FR_OK])
    rec = summarizer(client, refs).summarize("8C_1/2025")
    assert rec["few_shot_ids"] == {"de": ["8C_2/2025"], "fr": ["8C_3/2025"]}  # judgement itself excluded, language respected
    assert "Selbst Erlass" not in client.calls[1][0]["content"] and "remise art. 25" in client.calls[2][0]["content"]
    assert rec["summary_de"].endswith("\n\n" + CLOSING_DE) and rec["summary_fr"].endswith("\n\n" + CLOSING_FR)
    assert rec["summary_de"].count("gutgeheissen") == 1 and rec["summary_fr"].count("admis") == 1  # the model's own outcome sentence is gone
    assert rec["gold_outcome"] == "approved" and rec["dataset_outcome"] == "dismissed"  # dataset label is wrong here
    assert rec["skeleton"]["outcome"]["consequences"] == ["lower_decision_annulled", "insurer_decision_confirmed"]
    assert rec["skeleton"]["appellant_code"] == "insurer" and rec["skeleton"]["suva"] is True
    assert rec["checks"]["de"]["model_outcome_class"] == "approved" and rec["checks"]["de"]["model_outcome_match"] is True
    assert "skeleton_dropped_consideration:application:9.9" in rec["flags"] and "de_cites_ref_missing_in_fr" not in rec["flags"]
    assert not any("outcome_mismatch" in f for f in rec["flags"])


def test_pipeline_de_ref_missing_in_fr_is_flagged_but_fewer_de_refs_are_fine():
    fr_wrong = "Un assuré " * 100 + "(consid. 2.2 et 3)"
    de = "Ein Versicherter " * 60 + "(E. 2.1)"
    c = FakeClient([json.dumps(skeleton_obj()), de, fr_wrong, fr_wrong])  # FR never cites 2.1, even after repair
    rec = summarizer(c).summarize("8C_1/2025")
    assert "de_cites_ref_missing_in_fr" in rec["flags"] and "fr:missing_refs:2.1" in rec["flags"]


def test_missing_fr_refs_are_a_real_flag_and_de_needs_none():
    c = FakeClient([json.dumps(skeleton_obj()), "Ein Versicherter " * 60, "Un assuré " * 100 + "(consid. 3)"] + ["Un assuré " * 100 + "(consid. 3)"])
    rec = summarizer(c).summarize("8C_1/2025")
    assert "fr:missing_refs:2.1,2.2" in rec["flags"] and not any(f.startswith("de:missing") for f in rec["flags"])


def test_pipeline_skeleton_repair_uses_fitted_budget_and_failure():
    c = FakeClient([RuntimeError("LLM call failed: HTTP 400 too long"), "pas du json", json.dumps(skeleton_obj()), DE_OK, FR_OK])
    row = dataset().iloc[0].to_dict()
    big = pd.DataFrame([{**row, "full_text": row["full_text"].replace("Anwendung.", "Anwendung. " + "Füllung. " * 30000)}])
    rec = summarizer(c, df=big, s1_budget=40000).summarize("8C_1/2025")
    assert "skeleton_repaired" in rec["flags"] and rec["summary_fr"]
    first, fitted, repair = (len(c.calls[i][1]["content"]) for i in (0, 1, 2))
    assert fitted < first and repair == fitted  # repair reuses the halved excerpt
    c = FakeClient(["pas du json", "toujours pas"])
    rec = summarizer(c).summarize("8C_1/2025")
    assert rec["summary_de"] is None and rec["flags"][0].startswith("skeleton_failed")
    c = FakeClient(["pas du json", RuntimeError("LLM call failed: HTTP 400 context")])
    assert summarizer(c).summarize("8C_1/2025")["flags"][0].startswith("skeleton_failed:repair call failed")


def test_fit_halves_budget_on_context_error():
    c = FakeClient([RuntimeError("LLM call failed: HTTP 400 context"), "ok"])
    sizes = []

    def build(b):
        sizes.append(b)
        return [{"role": "user", "content": str(b)}]

    assert S._fit(c, build, 40000, 10) == ("ok", [{"role": "user", "content": "20000"}]) and sizes == [40000, 20000]
    with pytest.raises(RuntimeError):
        S._fit(FakeClient([RuntimeError("LLM call failed: HTTP 401")]), build, 40000, 10)


def test_repair_is_adopted_when_less_severe_and_replacements_run_before_checks():
    bad = "Ein Versicherter " * 60 + "nach Art. 52 ATSG und Erw. 9.9"
    good = "Ein Versicherter " * 60 + "(E. 2.1)"
    c = FakeClient([json.dumps(skeleton_obj()), bad, good, FR_OK])
    rec = summarizer(c).summarize("8C_1/2025")
    assert rec["summary_de"].startswith(good) and "de:repaired" in rec["flags"]
    fix = c.calls[2][-1]["content"]
    assert "52" in fix and "9.9" in fix and c.calls[2][-2]["content"] == bad  # the follow-up goes through the writer messages
    draft = rec["checks"]["de"]["draft_flags"]  # Erw. was replaced by E. before the checks ran
    assert "de:invalid_consideration:9.9" in draft and not any("forbidden_term" in f for f in draft)
    assert not any(f.startswith("de:forbidden") or f.startswith("de:unsupported") for f in rec["flags"])


def test_repair_that_is_worse_is_rejected_and_the_draft_kept():
    draft = "Ein Versicherter " * 60 + "(E. 2.1) Erwähnt Art. 25 ATSG."
    worse = "Ein Versicherter " * 60 + "(E. 2.1) Nach Art. 52 ATSG und Art. 53 ATSG."  # draft has one flag, repair two invented articles
    c = FakeClient([json.dumps(skeleton_obj()), draft + " Fremd, Erw. 3", worse, FR_OK])
    rec = summarizer(c).summarize("8C_1/2025")
    assert "de:repaired_rejected" in rec["flags"] and "de:repaired" not in rec["flags"]
    assert "Art. 52" not in rec["summary_de"] and "E. 3" in rec["summary_de"]


def test_failed_repair_keeps_the_draft():
    bad = "Ein Versicherter " * 60 + "(E. 2.1) nach Art. 52 ATSG"
    c = FakeClient([json.dumps(skeleton_obj()), bad, RuntimeError("LLM call failed: HTTP 500 boom"), FR_OK])
    rec = summarizer(c).summarize("8C_1/2025")
    assert rec["summary_de"].startswith(bad) and any(f.startswith("de:repaired_failed") for f in rec["flags"])


def test_fr_over_target_is_compressed_and_compression_follows_the_acceptance_rule():
    long = "Un assuré percevait des indemnités journalières. " * 41 + "(consid. 2.1, 2.2 et 3)"  # over 260 with the closing, under the repair margin
    short = "Un assuré percevait des indemnités. " * 38 + "(consid. 2.1, 2.2 et 3)"
    c = FakeClient([json.dumps(skeleton_obj()), DE_OK, long, short])
    rec = summarizer(c).summarize("8C_1/2025")
    assert "fr:compressed" in rec["flags"] and rec["checks"]["fr"]["words"] <= 260
    assert "Raccourcis" in c.calls[3][0]["content"] and "Garde chaque marqueur de point" in c.calls[3][0]["content"] and '"id": "P1"' in c.calls[3][0]["content"]
    lost_ref = "Un assuré percevait des indemnités. " * 38  # shorter but drops all refs: more severe, rejected
    c = FakeClient([json.dumps(skeleton_obj()), DE_OK, long, lost_ref])
    rec = summarizer(c).summarize("8C_1/2025")
    assert "fr:compressed_rejected" in rec["flags"] and rec["checks"]["fr"]["words"] > 260


def test_suva_is_named_only_when_the_judgement_names_it():
    row = dataset().iloc[0].to_dict()
    other = pd.DataFrame([{**row, "full_text": JUDGEMENT.replace("Suva, Fluhmattstrasse 1, 6002 Luzern", "Helsana Versicherungen AG, Zürich").replace("der Suva", "der Helsana")}])
    sk = skeleton_obj(insurer="Helsana")
    de = "Die Suva verweigerte Taggelder. " * 30 + "(E. 2.1)"
    good = "Die Helsana verweigerte Taggelder. " * 30 + "(E. 2.1)"
    c = FakeClient([json.dumps(sk), de, good, FR_OK.replace("Suva", "Helsana")])
    rec = summarizer(c, df=other).summarize("8C_1/2025")
    assert rec["skeleton"]["suva"] is False and rec["skeleton"]["insurer"] == "Helsana" and rec["skeleton"]["appellant_code"] == "insurer"
    prompt = c.calls[1][0]["content"]
    assert "schreibe nie «Suva»" in prompt and "«Helsana» (so heisst er im Urteil)" in prompt
    assert "Suva" not in rec["summary_de"] and rec["summary_de"].endswith("Die Beschwerde des Versicherers wird gutgeheissen; das kantonale Urteil wird aufgehoben; der Einspracheentscheid wird bestätigt.")
    assert "de:repaired" in rec["flags"] and "de:suva_not_in_judgement" not in rec["flags"]


def _evidence(*quotes):
    return json.dumps({"sentences": [{"n": i, "quote": q, "voice": "facts"} for i, q in enumerate(quotes, 1)]})


def test_evidence_is_attached_but_never_decides_which_draft_is_kept():
    ok = "Der Versicherte bezog Taggelder der Suva."
    de_bad = (ok + " ") * 30 + "Es lag eine Subscapularis-Läsion vor."
    de_good = (ok + " ") * 30
    c = FakeClient([json.dumps(skeleton_obj()), de_bad, _evidence(*[ok] * 30, "NONE"), de_good, _evidence(*[ok] * 30),
                    FR_OK, _evidence(*["Der Versicherte bezog Taggelder der Suva."] * 40)])
    rec = S.Summarizer(c, dataset(), {}, faithfulness=True, corpus_check=False).summarize("8C_1/2025")
    assert "Subscapularis" in c.calls[3][-1]["content"]  # the repair message still mentions the unsupported sentence
    assert "de:repaired_rejected" in rec["flags"] and "Subscapularis" in rec["summary_de"]  # but a draft with fewer claims is not preferred
    ev = rec["checks"]["de"]["evidence"]
    assert ev[-1]["status"] == "unsupported" and ev[0]["status"] == "supported" and rec["checks"]["de"]["unsupported_claims"] != []


def test_not_checked_when_the_evidence_call_is_not_in_the_cache():
    from common.llm import make_client

    s = S.Summarizer(FakeClient([json.dumps(skeleton_obj()), DE_OK, FR_OK]), dataset(), {}, faithfulness=True, faith_cache_only=True, corpus_check=False)
    s._faith_client = make_client(cache_only=True, cache_dir="/nonexistent-cache-dir")
    rec = s.summarize("8C_1/2025")
    assert rec["checks"]["de"]["unsupported_claims"] is None and rec["checks"]["de"]["evidence"] is None  # "not checked"


def test_fr_point_markers_become_considerations_from_the_skeleton():
    sk, _ = S.validate_skeleton(skeleton_obj(rules=[{"point": "r1", "considerations": ["2.1"]}, {"point": "r2", "considerations": ["2.2", "3"]}],
                                             application=[{"point": "a", "considerations": []}]), {"2.1", "2.2", "3"})
    assert S.point_table(sk) == {"P1": ["2.1"], "P2": ["2.2", "3"], "P3": []}
    assert S.insert_refs("Règle [P1]. Autre [P2][P1]. Sans ref [P3]. Inconnu [P9].", sk) == "Règle (consid. 2.1). Autre (consid. 2.2, 3 et 2.1). Sans ref. Inconnu."
    assert S.insert_refs("Fait posé. [P1] Suite.", sk) == "Fait posé (consid. 2.1). Suite."  # a full stop before the marker moves behind the ref
    assert S.insert_refs("Texte [P1, P2].", sk) == "Texte (consid. 2.1, 2.2 et 3)."
    assert S.insert_refs("Texte sans marqueur (consid. 4).", sk) == "Texte sans marqueur (consid. 4)."
    ws = S.writer_skeleton({**sk, "context": {"gender": "f"}, "suva": True, "appellant_code": "insurer"})
    assert [p["id"] for p in ws["rules"] + ws["application"]] == ["P1", "P2", "P3"] and "context" not in ws and "suva" not in ws


def test_pipeline_fr_refs_come_from_markers_without_repair():
    sk = skeleton_obj(rules=[{"point": "r", "considerations": ["2.1"]}], application=[{"point": "a", "considerations": ["2.2", "3"]}])
    fr = "Un assuré percevait des indemnités. " * 30 + "Règle posée [P1]. Application faite [P2]."
    c = FakeClient([json.dumps(sk), DE_OK, fr])
    rec = summarizer(c).summarize("8C_1/2025")
    assert "consid. 2.1" in rec["summary_fr"] and "consid. 2.2 et 3" in rec["summary_fr"] and "[P" not in rec["summary_fr"]
    assert rec["checks"]["fr"]["missing_refs"] == [] and "fr:repaired" not in rec["flags"]


def test_gender_agreement_is_fixed_in_the_summary_and_passed_to_the_writers():
    judgement = JUDGEMENT.replace("A.________,\n\nBeschwerdegegner.", "A.________,\n\nBeschwerdegegnerin.")
    df = pd.DataFrame([{**dataset().iloc[0].to_dict(), "full_text": judgement}])
    fr = "Un assurée percevait des indemnités. " * 35 + "(consid. 2.1, 2.2 et 3)"
    c = FakeClient([json.dumps(skeleton_obj()), DE_OK, fr])
    rec = summarizer(c, df=df).summarize("8C_1/2025")
    assert "Une assurée percevait" in rec["summary_fr"] and "Un assurée" not in rec["summary_fr"]
    assert "La personne assurée est une femme" in c.calls[2][0]["content"] and "Die versicherte Person ist eine Frau" in c.calls[1][0]["content"]


def test_model_outcome_sentences_with_versicherer_or_kantonal_are_stripped_too():
    for lang, body in [("fr", "Texte.\n\nLe tribunal cantonal a admis le recours de l'assureur."), ("fr", "Texte.\n\nLa cause est renvoyée à l'intimée."),
                       ("de", "Text.\n\nDie Sache wird an das kantonale Gericht zurückgewiesen."), ("de", "Text.\n\nDer Beschwerde der Suva wird teilweise stattgegeben.")]:
        assert S.strip_outcome(body, lang)[0] == body.split("\n\n")[0], body
    assert S.strip_outcome("Satz eins. Der Versicherer wies die Einsprache ab, weil das Ereignis fehlte.", "de")[0].startswith("Satz eins. Der Versicherer")


def test_closing_conflict_in_the_body_triggers_a_repair_that_is_adopted_when_fixed():
    c = FakeClient([json.dumps(skeleton_obj()), "Ein Versicherter bezog Taggelder. " * 40 + "Das Bundesgericht hebt das Urteil auf und bestätigt den Einspracheentscheid.", FR_OK])
    rec = summarizer(c).summarize("8C_1/2025")
    assert not any("closing_conflict" in f for f in rec["flags"])


def test_writer_prompt_targets_come_from_words_target_and_never_ask_for_an_outcome_sentence():
    sk, _ = S.validate_skeleton(skeleton_obj(), {"2.1", "2.2", "3"})
    sk.update(suva=True, insurer="Suva")
    sk["outcome"]["consequences"] = []
    de = S.build_writer_messages("de", sk, "Auszug", [])[0]["content"]
    fr = S.build_writer_messages("fr", sk, "Auszug", [])[0]["content"]
    assert f"{S.WORDS_TARGET['de'][0]} bis {S.WORDS_TARGET['de'][1]} Wörter" in de and f"{S.WORDS_TARGET['fr'][0]} à {S.WORDS_TARGET['fr'][1]} mots" in fr
    assert "__LO__" not in de + fr and "__PARTIES__" not in de + fr
    assert "regestenartig" in de and "Erlaubte Erwägungen" in de and "[P2]" in fr and "N'écris jamais toi-même de renvoi" in fr
    assert "Erlaubte Erwägungen" not in fr and '"id": "P1"' in fr
    assert "wird automatisch angefügt" in de and "ajoutée automatiquement" in fr
    assert "Erwartet der" not in de and "Das BGer bestätigt" not in de  # no concrete example sentences to be copied
    assert "der Erlass wird verweigert" not in de and "la remise est refusée" not in fr


def test_shots_must_be_two_or_three():
    with pytest.raises(ValueError):
        S.Summarizer(FakeClient([]), dataset(), {}, shots=5)
    with pytest.raises(SystemExit):
        S.main(["--docket", "8C_1/2025", "--shots", "4"])


def test_few_shot_query_uses_language_independent_parts():
    sk, _ = S.validate_skeleton(skeleton_obj(provisions=["Art. 25 ATSG"], facts=["Remission [Erlass] of CHF 100."]), {"2.1", "3"})
    q = S.few_shot_query(dataset().iloc[0], sk)
    assert "Unfallversicherung (Erlass)" in q and "Art. 25 ATSG" in q and "Erlass" in q and "Regel" in q


def test_skeleton_must_be_english_one_repair():
    fr = skeleton_obj(facts=["L'assuré a perçu des indemnités journalières de la Suva pour son activité auprès de l'employeur."],
                      legal_issue="La question de savoir si l'assuré était de bonne foi dans le cas d'espèce et dans les circonstances.",
                      rules=[{"point": "La bonne foi est exclue lorsque la personne assurée a commis une négligence grave dans le cas.", "considerations": ["2.1"]}])
    c = FakeClient([json.dumps(fr), json.dumps(skeleton_obj()), DE_OK, FR_OK])
    rec = summarizer(c).summarize("8C_1/2025")
    assert "skeleton_repaired" in rec["flags"] and "skeleton_not_english" not in rec["flags"] and "translate" in c.calls[1][-1]["content"]
    c = FakeClient([json.dumps(fr), json.dumps(fr), DE_OK, FR_OK])
    assert "skeleton_not_english" in summarizer(c).summarize("8C_1/2025")["flags"]


def test_lse_elision_and_duplicate_collapse():
    assert G.apply_replacements("selon les tables LSE de la ESS, la ESS, à la ESS", "fr")[0] == "selon les tables ESS de l'ESS, l'ESS, à l'ESS"
    assert G.apply_replacements("la Suva et la Suva a refusé", "fr")[0] == "la Suva a refusé"
    assert G.apply_replacements("die Suva und die Suva", "de")[0] == "die Suva"


@pytest.mark.parametrize("src,lang,gender,expected", [
    ("Un assurée a recouru. Une assuré aussi.", "fr", "f", "Une assurée a recouru. Une assurée aussi."),
    ("Un assurée a recouru.", "fr", "m", "Un assuré a recouru."),
    ("Un assurée, une assuré", "fr", None, "Une assurée, un assuré"),
    ("L'assuré(e) a recouru, l'assuré·e aussi.", "fr", "f", "L'assurée a recouru, l'assurée aussi."),
    ("L'assuré(e) a recouru.", "fr", None, "L'assuré(e) a recouru."),
    ("Une assurée et un assuré", "fr", "m", "Une assurée et un assuré"),  # agreeing forms are not touched
    ("Eine Versicherter", "de", "f", "Eine Versicherte"),
    ("Ein Versicherte", "de", "m", "Ein Versicherter"),
    ("Ein Versicherter und eine Versicherte", "de", None, "Ein Versicherter und eine Versicherte"),
])
def test_agreement_fix_touches_only_the_exact_tokens(src, lang, gender, expected):
    assert G.fix_agreement(src, lang, gender)[0] == expected


def test_german_statute_abbreviations_become_french_in_fr_texts():
    assert G.apply_replacements("selon l'art. 25 al. 1 ATSG et l'art. 6 UVG, art. 8 BGG, IVG, UVV, BVG, KVG", "fr")[0] == "selon l'art. 25 al. 1 LPGA et l'art. 6 LAA, art. 8 LTF, LAI, OLAA, LPP, LAMal"
    assert G.apply_replacements("nach Art. 25 ATSG", "de")[0] == "nach Art. 25 ATSG"


def test_clean_summary_closes_elision_gaps():
    assert S.clean_summary("selon l' art. 16 LPGA et d' autres qu' un cas", "h") == "selon l'art. 16 LPGA et d'autres qu'un cas"


# ----------------------------------------------------------------------------- round 5


MARK_SK = {"rules": [{"point": "r", "considerations": ["2.1"]}, {"point": "r2", "considerations": ["2.2", "3"]}],
           "application": [{"point": "a", "considerations": ["4.1"]}, {"point": "b", "considerations": []}]}


@pytest.mark.parametrize("src,expected", [
    ("Règle [P1].", "Règle (consid. 2.1)."), ("Règle [P 1].", "Règle (consid. 2.1)."), ("Règle [p1].", "Règle (consid. 2.1)."),
    ("Règle (P1).", "Règle (consid. 2.1)."), ("Règle P1.", "Règle (consid. 2.1)."), ("Règle [Point 1].", "Règle (consid. 2.1)."),
    ("Règle [P1 et P3].", "Règle (consid. 2.1 et 4.1)."), ("Règle [P1-P3].", "Règle (consid. 2.1, 2.2, 3 et 4.1)."),
    ("Règle [P1, P3].", "Règle (consid. 2.1 et 4.1)."), ("Règle (P2, consid. 5.1).", "Règle (consid. 2.2, 3 et 5.1)."),
    ("Règle [P1][P2].", "Règle (consid. 2.1, 2.2 et 3)."), ("Règle. [P1] Suite.", "Règle (consid. 2.1). Suite."),
    ("Règle (consid. 2.1) [P1].", "Règle (consid. 2.1)."),  # never doubled
    ("Règle [P4]. Autre [P9].", "Règle. Autre."),
    ("Fin du paragraphe.\n\n[P2] Début suivant.", "Fin du paragraphe (consid. 2.2 et 3).\n\nDébut suivant."),  # not at the start of the next paragraph
    ("Règle [consid. 6.3].", "Règle (consid. 6.3)."),
])
def test_marker_variants(src, expected):
    out, leaks = S.insert_refs_counted(src, MARK_SK)
    assert out == expected and leaks == 0


def test_residual_marker_is_stripped_and_counted_as_a_tier_zero_leak():
    out, leaks = S.insert_refs_counted("Texte [P2 xx] fin.", MARK_SK)
    assert "[P" not in out and leaks == 1
    sk, _ = S.validate_skeleton(skeleton_obj(), {"2.1", "2.2", "3"})
    c = FakeClient([json.dumps(sk), DE_OK + " [P2]", FR_OK])
    rec = summarizer(c).summarize("8C_1/2025")
    assert "P2" not in rec["summary_de"] and rec["checks"]["de"]["marker_leaks"] == 1 and "de:marker_leak:1" in rec["flags"]
    assert S.strip_markers("Fait [P3] ok.") == ("Fait ok.", 1)


def test_canonical_numbers_keep_chf_80_as_80():
    assert G.canonical_numbers("CHF 80.00") == {"80"} and G.canonical_numbers("CHF 80.-") == {"80"} and G.canonical_numbers("80 fr.") == {"80"}
    assert G.canonical_numbers("CHF 80.50") == {"80.50"} and G.canonical_numbers("62'769 fr. 25") == {"62769.25"} and G.canonical_numbers("1 234 fr. 50") == {"1234.50"}


def test_invented_numbers_are_code_detected_and_in_tier_two():
    from summarize import checks as CH

    c = CH.check_summary("Taggeld von CHF 80.00 und CHF 99.50 im Jahr 2022.", "de", set(), None, source="Das Taggeld betrug 80 fr. im Jahr 2022.")
    assert c["invented_numbers"] == ["99.50"] and "de:invented_number:99.50" in c["flags"] and CH.severity(c, "de")[2] == 1


def test_lost_facts_veto_only_covers_the_amount_at_issue_and_the_contested_date():
    from summarize import checks as CH

    src = "Le revenu de 103'004 fr. date du 12 mars 2024; l'arrêt du 10 juin 2025; autre 5'016 fr. le 3 mai 2020."
    old = "CHF 103'004 selon la décision du 12 mars 2024, arrêt du 10 juin 2025, CHF 5'016 le 3 mai 2020."
    new = "Une somme."
    at_issue = {"103004", "10 juin 2025"}
    assert CH.lost_facts(old, new, src, at_issue) == {"103004", "10 juin 2025"}  # other amounts and dates may go
    assert CH.lost_facts(old, "CHF 103'004, arrêt du 10 juin 2025.", src, at_issue) == set()
    assert CH.lost_facts(old, new, src) >= {"5016", "3 mai 2020"}  # without a scope every fact counts


def test_at_issue_facts_come_from_the_dispositiv_skeleton_and_the_subject_line():
    sk, _ = S.validate_skeleton(skeleton_obj(facts=["Income of CHF 103'004 was used."]), {"2.1"})
    t = ("Bundesgericht\n\nVerfahrensbeteiligte\n\nA.________,\n\nBeschwerdeführer,\n\ngegen\n\nSuva,\n\nBeschwerdegegnerin.\n\nGegenstand\n\nUnfallversicherung, Beschwerde gegen das Urteil vom 10. Juni 2025 (X).\n\n"
         "Erwägungen:\n\n1.\nText 12'345 Franken am 3. Mai 2020.\n\nDemnach erkennt das Bundesgericht:\n\n1.\nDie Beschwerde wird abgewiesen, Rente 7'777 Franken.")
    facts = S.at_issue_facts(t, sk)
    assert "103004" in facts and "7777" in facts and "10 juni 2025" not in facts and "12345" not in facts
    assert any("2025" in f and f.startswith("10") for f in facts if not f.isdigit())


def test_compression_is_adopted_when_only_an_unrelated_date_is_lost():
    row = dataset().iloc[0].to_dict()
    text = row["full_text"].replace("Anwendung.", "Anwendung. Am 5. Mai 2019 geschah etwas.")
    df = pd.DataFrame([{**row, "full_text": text}])
    long = "Un assuré percevait des indemnités journalières. " * 41 + "Le 5 mai 2019 il a fait X [P1] [P2]."
    short = "Un assuré percevait des indemnités. " * 38 + "[P1] [P2]"
    c = FakeClient([json.dumps(skeleton_obj()), DE_OK, long, short])
    rec = summarizer(c, df=df).summarize("8C_1/2025")
    assert "fr:compressed" in rec["flags"] and "5 mai 2019" not in rec["summary_fr"]


@pytest.mark.parametrize("src,expected", [
    ("Fr. 800.-", "CHF 800.-"), ("Fr. 1'200.50", "CHF 1'200.50"), ("fr. 3'000.--", "CHF 3'000.-"), ("Gerichtskosten von Fr. 500.-- werden", "Gerichtskosten von CHF 500.- werden"),
])
def test_fr_prefixed_amounts(src, expected):
    assert G.normalise_amounts(src)[0] == expected


@pytest.mark.parametrize("src,expected", [
    ("selon l'IVG et de l'ATSG", "selon la LAI et de la LPGA"), ("à l'UVG", "à la LAA"), ("l'IVG/LAI", "la LAI/LAI".replace("/LAI", "")),
    ("ATSG-Kommentar, Ersatzkasse UVG", "ATSG-Kommentar, Ersatzkasse UVG"), ("« selon l'ATSG »", "« selon l'ATSG »"), ("art. 6 UVG (LAA)", "art. 6 LAA"),
    ("LPGA/ATSG", "LPGA"), ("LPGA (ATSG)", "LPGA (ATSG)"),
])
def test_statute_replacement_rules(src, expected):
    assert G.replace_statutes(src)[0] == expected


def test_fr_forbidden_includes_bge_and_german_compounds_are_flagged():
    from summarize import checks as CH

    assert G.check_forbidden("selon l'ATF 140 V 1 et la BGE 115 V 133", "fr") == ["ATF", "BGE"]
    assert CH.german_words("Le Fristenstillstand et la Rentenanspruch, la Suva à Fluhmattstrasse") == ["Fristenstillstand"]
    c = CH.check_summary("Le Fristenstillstand " + "mot " * 200, "fr", set(), None)
    assert "fr:german_word:Fristenstillstand" in c["flags"] and CH.severity(c, "fr")[3] == 1


@pytest.mark.parametrize("src,lang,gender,expected", [
    ("Un assuré a recouru. L'assuré(e) a aussi demandé; de l'assuré; d'un assuré; assuré(e)", "fr", "f", "Une assurée a recouru. L'assurée a aussi demandé; de l'assurée; d'une assurée; assurée"),
    ("Une assurée a recouru, l'assurée, la personne assurée, d'une assurée", "fr", "m", "Un assuré a recouru, l'assuré, la personne assurée, d'un assuré"),
    ("Les assurés ont recouru. L'assuré", "fr", None, "Les assurés ont recouru. L'assuré"),
    ("Der Versicherte bezog Taggeld. Dann sagte der Versicherte. Ein Versicherter zahlte.", "de", "f", "Die Versicherte bezog Taggeld. Dann sagte der Versicherte. Eine Versicherte zahlte."),
    ("Die Versicherte bezog.", "de", "m", "Der Versicherte bezog."),
])
def test_gender_rewrites(src, lang, gender, expected):
    assert G.fix_gender(src, lang, gender)[0] == expected


def test_masculine_participles_next_to_a_female_insured_and_mid_sentence_de_forms_are_flagged():
    from summarize import checks as CH

    assert CH.agreement_errors("L'assurée est représenté par un avocat. L'assurée, licencié, a recouru. L'assurée a travaillé.", "fr", "f") == [
        "L'assurée est représenté", "L'assurée, licencié"]
    assert CH.agreement_errors("L'assurée est représentée.", "fr", "f") == []
    assert CH.agreement_errors("Dann gab der Versicherte an.", "de", "f") == ["der Versicherte"]
    assert CH.agreement_errors("Dann gab der Versicherte an.", "de", None) == []


def test_pipeline_applies_gender_rewrites_and_statute_forms():
    judgement = JUDGEMENT.replace("A.________,\n\nBeschwerdegegner.", "A.________,\n\nBeschwerdegegnerin.")
    df = pd.DataFrame([{**dataset().iloc[0].to_dict(), "full_text": judgement}])
    fr = "Un assuré percevait selon l'art. 25 ATSG des indemnités. " * 20 + "(consid. 2.1, 2.2 et 3)"
    c = FakeClient([json.dumps(skeleton_obj()), DE_OK, fr])
    rec = summarizer(c, df=df).summarize("8C_1/2025")
    assert "Une assurée percevait" in rec["summary_fr"] and "LPGA" in rec["summary_fr"] and "ATSG" not in rec["summary_fr"]


@pytest.mark.parametrize("src,expected", [
    ("Règle (P1, art. 52 LPGA, consid. 3.3).", "Règle (art. 52 LPGA, consid. 2.1 et 3.3)."),
    ("Règle (art. 52 LPGA, P2).", "Règle (art. 52 LPGA, consid. 2.2 et 3)."),
    ("Règle (P1, consid. 2.1).", "Règle (consid. 2.1)."),
    ("Règle (P4, art. 5 LPGA).", "Règle (art. 5 LPGA)."),  # a point without considerations only leaves its marker
])
def test_marker_inside_a_parenthesis_with_other_content(src, expected):
    assert S.insert_refs_counted(src, MARK_SK) == (expected, 0)


def test_ersatzkasse_uvg_is_a_name_not_a_forbidden_abbreviation_in_fr():
    assert G.check_forbidden("l'Ersatzkasse UVG, l'ATSG-Kommentar et la UVG", "fr") == ["UVG"]


def test_bracketed_marker_leading_a_parenthesis():
    sk = {"rules": [{"point": "r", "considerations": ["3.3"]}], "application": []}
    assert S.insert_refs_counted("diligence ([P1], art. 52 LPGA, consid. 3.3). Suite", sk) == ("diligence (art. 52 LPGA, consid. 3.3). Suite", 0)
    assert S.insert_refs_counted("(art. 5 LPGA, [P1])", sk) == ("(art. 5 LPGA, consid. 3.3)", 0)


# ----------------------------------------------------------------------------- K4 to K9


K4_SK = {"rules": [{"point": "r", "considerations": ["5.1"]}, {"point": "r2", "considerations": ["5.2"]}, {"point": "r3", "considerations": ["4.4"]}, {"point": "x", "considerations": []}],
         "application": [{"point": "a", "considerations": ["4.4"]}]}


@pytest.mark.parametrize("src,expected", [
    ("Fait ([P1]).", "Fait (consid. 5.1)."),
    ("Fait ([P4]) suite.", "Fait suite."),
    ("Fait ([P4]).", "Fait."),
    ("Fait ([P1], [P2]).", "Fait (consid. 5.1 et 5.2)."),
    ("Fait (consid. P3 et P5).", "Fait (consid. 4.4)."),
    ("Fait (art. 25 LPGA [P1]).", "Fait (art. 25 LPGA; consid. 5.1)."),
    ("Fait (consid. 5.1), (consid. 5.2).", "Fait (consid. 5.1 et 5.2)."),
    ("Fait ( (consid. 5.1)).", "Fait (consid. 5.1)."),
    ("Fait ().", "Fait."),
    ("Fait (consid. 4.4, 4.4).", "Fait (consid. 4.4)."),
])
def test_k4_patterns(src, expected):
    assert S.insert_refs_counted(src, K4_SK) == (expected, 0)


def test_k4_german_groups_merge_with_und_and_residuals_are_counted():
    assert S.normalise_refs("Fall (E. 5.1), (E. 5.2) und ( (E. 4.4)).", "de") == ("Fall (E. 5.1, 5.2 und 4.4).", 0)
    assert S.normalise_refs("Fall (consid. P2).", "fr")[1] == 1  # a point id that nothing can resolve is a leak
    sk, _ = S.validate_skeleton(skeleton_obj(), {"2.1", "2.2", "3"})
    c = FakeClient([json.dumps(sk), DE_OK.replace("(E. 2.1)", "(E. 2.1), (E. 2.2)"), FR_OK])
    rec = summarizer(c).summarize("8C_1/2025")
    assert "(E. 2.1 und 2.2)" in rec["summary_de"] and rec["checks"]["de"]["marker_leaks"] == 0


def test_k7_separator_lines_and_empty_paragraphs_do_not_hide_the_final_outcome_sentence():
    raw = "Texte du fait.\n\nLe recours est admis.\n\n=====\n\n\n"
    assert S.clean_summary(raw, "h") == "Texte du fait.\n\nLe recours est admis."
    assert S.strip_outcome("Texte du fait.\n\nLe recours est admis.\n\n=====\n\n", "fr") == ("Texte du fait.", "approved")
    assert "=====" not in S.clean_summary("A.\n=====\nB.", "h")


def test_k9_vowel_elision_for_ordinances_and_loi_stays_la():
    assert G.replace_statutes("à l'UVV, de l'UVV, l'UVV, de UVV, à UVV", "fr")[0] == "à l'OLAA, de l'OLAA, l'OLAA, de l'OLAA, à l'OLAA"
    assert G.replace_statutes("à l'IVG et de l'UVG", "fr")[0] == "à la LAI et de la LAA"


@pytest.mark.parametrize("src,expected", [
    ("nach Art. 25 LPGA und Art. 6 LAA", "nach Art. 25 ATSG und Art. 6 UVG"),
    ("gemäss OLAA, LAI, LTF, LPP, LAMal, OPGA", "gemäss UVV, IVG, BGG, BVG, KVG, ATSV"),
    ("LPGA-Kommentar, « LAA », ATSG (LPGA)", "LPGA-Kommentar, « LAA », ATSG (LPGA)"),
    ("LPGA/ATSG", "ATSG"),
])
def test_fr_statute_abbreviations_in_de_text_become_german(src, expected):
    assert G.replace_statutes(src, "de")[0] == expected
    assert G.apply_replacements(src, "de")[0] == expected


def test_k6_feminine_genitive_is_right_and_only_the_nominative_is_flagged():
    from summarize import checks as CH

    assert CH.agreement_errors("Die Akten der Versicherten und dem Willen der Versicherten entsprechend.", "de", "f") == []
    assert CH.agreement_errors("Dann gab der Versicherte an, ein Versicherter sei es.", "de", "f") == ["der Versicherte", "ein Versicherter"]


def test_female_insured_gets_assuree_after_etait_and_male_the_reverse():
    assert G.fix_gender("Un assuré était assuré contre les accidents.", "fr", "f")[0] == "Une assurée était assurée contre les accidents."
    assert G.fix_gender("Une assurée était assurée par la Suva.", "fr", "m")[0] == "Un assuré était assuré par la Suva."
    assert G.fix_gender("Le contrat est assuré par X.", "fr", "f")[0] == "Le contrat est assurée par X."  # known limit of the rewrite
