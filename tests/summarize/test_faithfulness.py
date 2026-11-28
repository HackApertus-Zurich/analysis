import json

import pytest

from summarize import faithfulness as F
from test_summarize import FakeClient

JUDGEMENT = """Bundesgericht

8C_9/2025

Verfahrensbeteiligte

Suva,

Beschwerdeführerin,

gegen

A.________,

Beschwerdegegner.

Sachverhalt:

A.
Der Versicherte erlitt am 3. Mai 2019 einen Unfall. Die Suva zahlte ein Taggeld von 134 fr. 40. Das Kantonsgericht erachtete die Kausalität als gegeben.

Erwägungen:

1.
Die Rotatorenmanschettenläsion ist nach Art. 6 Abs. 2 UVG zu beurteilen. Das Bundesgericht prüft die Beweiswürdigung nur auf Willkür.

Demnach erkennt das Bundesgericht:

1.
Die Beschwerde wird gutgeheissen.
"""


@pytest.fixture(scope="module")
def src():
    return F.Sources(JUDGEMENT)


def test_parse_evidence():
    raw = '```json\n{"sentences": [{"n": 1, "quote": "abc def ghi", "voice": "TF"}, {"n": "2", "quote": "NONE", "voice": "none"}, {"x": 1}]}\n```'
    assert F.parse_evidence(raw, 2) == {1: ("abc def ghi", "tf"), 2: ("NONE", "none")}
    for bad in ["kein json", '{"other": []}', '{"sentences": "x"}']:
        with pytest.raises(ValueError):
            F.parse_evidence(bad, 1)


def test_summary_sentences_splits_paragraphs_and_sentences():
    assert F.summary_sentences("Satz eins. Satz zwei; mehr.\n\nDritter Satz.") == ["Satz eins.", "Satz zwei; mehr.", "Dritter Satz."]


def test_fuzzy_quote_matching(src):
    f = src.full.find
    assert f("Der Versicherte erlitt am 3. Mai 2019 einen Unfall.")
    assert f("der versicherte erlitt am 3 mai 2019 einen unfall")  # case and punctuation do not matter
    assert f("Der Versicherte erlitt am 3. Mai 2019 einen schweren Unfall.")  # one extra word still passes
    assert f("Die Suva zahlte ein Taggeld von 134 fr. 40.")
    assert not f("Der Versicherte erlitt am 4. Juni 2020 eine Meniskusläsion am linken Knie.")  # invented specifics
    assert not f("Zwei Wörter")  # too short to be evidence
    assert not f("Ganz andere Wörter ohne jeden Bezug zum Urteil hier")


def test_unsupported_none_and_unfound_quotes(src):
    sents = ["Der Versicherte erlitt einen Unfall am 3. Mai 2019.", "Es lag eine Meniskusläsion vor.", "Eine Erfindung.", "Fehlt ganz."]
    ev = {1: ("Der Versicherte erlitt am 3. Mai 2019 einen Unfall.", "facts"), 2: ("Meniskusläsion am linken Knie diagnostiziert", "facts"), 3: ("NONE", "none")}
    assert F.check_sentences(sents, ev, src) == (sents[1:], [])  # sentence 4 has no entry at all


def test_numbers_of_the_sentence_must_be_in_the_judgement(src):
    ev = {1: ("Die Suva zahlte ein Taggeld von 134 fr. 40.", "insurer")}
    assert F.check_sentences(["Die Suva zahlte ein Taggeld von CHF 134.40."], ev, src) == ([], [])
    out, _ = F.check_sentences(["Die Suva zahlte ein Taggeld von CHF 4'371.-."], ev, src)
    assert len(out) == 1 and "number not in the judgement: 4371" in out[0]
    # a number the quote lacks but the judgement has elsewhere (3 Mai 2019 in the facts) is fine, a number found nowhere is a claim
    assert F.check_sentences(["Der Unfall war am 3. Mai 2019 und die Suva zahlte ein Taggeld von CHF 134.40."], ev, src) == ([], [])
    assert F.check_sentences(["Die Rotatorenmanschettenläsion richtet sich nach Art. 6 Abs. 2 UVG (consid. 1)."], {1: ("Die Rotatorenmanschettenläsion ist nach Art. 6 Abs. 2 UVG zu beurteilen.", "tf")}, src) == ([], [])


def test_misattribution_of_cantonal_reasoning_to_the_federal_court(src):
    sent = "Das Bundesgericht erwägt, dass die Kausalität gegeben ist."
    quote = "Das Kantonsgericht erachtete die Kausalität als gegeben."
    assert F.check_sentences([sent], {1: (quote, "cantonal")}, src)[0][0].endswith("[attribution: the passage is the words of: cantonal]")
    assert F.check_sentences([sent], {1: (quote, "tf")}, src)[0]  # facts section only: not the court's own reasoning
    assert F.check_sentences([sent], {1: ("Das Bundesgericht prüft die Beweiswürdigung nur auf Willkür.", "tf")}, src) == ([], [])
    assert F.check_sentences(["Das Kantonsgericht erachtete die Kausalität als gegeben."], {1: (quote, "cantonal")}, src) == ([], [])  # no TF subject, nothing misattributed


def test_prompt_states_languages_and_quote_language_only_when_they_differ():
    same = F.faithfulness_messages("Auszug", ["Satz."], "de", "de")[1]["content"]
    cross = F.faithfulness_messages("Extrait", ["Phrase."], "fr", "de")[1]["content"]
    assert "must be in FRENCH" in cross and "must be in" not in same and "Judgement excerpt (FRENCH)" in cross
    assert "VERBATIM" in F.FAITH_SYSTEM and "Do NOT copy the summary sentence" in F.FAITH_SYSTEM


def test_unsupported_claims_end_to_end_with_mock(src):
    reply = json.dumps({"sentences": [{"n": 1, "quote": "Der Versicherte erlitt am 3. Mai 2019 einen Unfall.", "voice": "facts"},
                                       {"n": 2, "quote": "NONE", "voice": "none"}]})
    c = FakeClient([reply])
    out = F.unsupported_claims(c, "Auszug", "Der Versicherte erlitt einen Unfall am 3. Mai 2019. Subscapularis-Läsion.", src)
    assert out == (["Subscapularis-Läsion."], []) and c.calls[0][0]["role"] == "system"
    assert F.unsupported_claims(FakeClient([]), "x", "", src) == ([], [])  # nothing to check, no call
    c = FakeClient(["nicht json", reply])
    assert len(F.unsupported_claims(c, "x", "Ein Satz. Zwei Satz.", src)[0]) == 1 and len(c.calls) == 2  # one repair of invalid JSON
    assert F.unsupported_claims(FakeClient(["nein", "wieder nein"]), "x", "Ein Satz.", src) is None
    assert F.unsupported_claims(FakeClient([RuntimeError("HTTP 500")]), "x", "Ein Satz.", src) is None


def test_an_echoed_sentence_is_unverified_not_unsupported_but_none_is_unsupported(src):
    sents = ["Das Bundesgericht verneint die Willkür der Beweiswürdigung gänzlich.", "Es gab eine Subscapularis-Läsion."]
    ev = {1: ("Das Bundesgericht verneint die Willkür der Beweiswürdigung gänzlich.", "tf"), 2: ("NONE", "none")}
    assert F.check_sentences(sents, ev, src) == (["Es gab eine Subscapularis-Läsion."], [sents[0]])
    ev = {1: ("Das Gericht erklärt in ganz anderen Worten und ohne jede Entsprechung etwas Eigenes", "tf")}  # a made-up passage is not an echo
    assert F.check_sentences(sents[:1], ev, src) == (sents[:1], [])
