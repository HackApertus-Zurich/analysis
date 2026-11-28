"""Deterministic post-checks of a generated summary and the repair instruction built from them."""
from __future__ import annotations

import re

from summarize.glossary import canonical_numbers, check_forbidden, fix_hint

# Word targets. DE: 25th to 90th percentile of the 22 German-original references of 40 words or more (100, 217).
# FR: the narrative style, set by Suva's decision.
WORDS_TARGET = {"de": (100, 220), "fr": (180, 260)}
REPAIR_MARGIN = 0.10  # a draft is repaired when it misses the target by more than 10%
COPY_NGRAM = 8

# outcome reading lives in outcome.py
from summarize.outcome import OUTCOMES, body_conflicts, classify_outcome, classify_sentence, gold_outcome, suva_in_text  # noqa: E402,F401

# ----------------------------------------------------------------------------- consideration references

_NUM = r"\d{1,2}(?:\.\d{1,2}){0,4}"
_CUE = r"(?:\bE\.?|\bErw\.|\bErwägung(?:en)?|\b[Cc]onsid(?:\.|érants?)?|\b[Cc]ons\.|\b[Cc]onsiderandi?)"
_REF = re.compile(rf"{_CUE}\s*({_NUM})")
_CONT = re.compile(rf"\s*(bis|und|et|à|-|–|,|;|/)\s*(?:{_CUE}\s*)?({_NUM})")


def consideration_tokens(item) -> list[str]:
    """Consideration numbers in a skeleton item such as `3.1`, `E. 3.1`, `3.1-3.3`, `3.1 à 3.3`, `Consid. 3.10`.

    Numbers stay strings, so `3.10` is never read as `3.1`. A range yields both endpoints.
    """
    return re.findall(_NUM, str(item))


def cited_considerations(text: str) -> list[str]:
    """Distinct consideration numbers a summary cites, in order: `E. 3.1 bis 3.3`, `Consid. 9`, `considérant 9`.

    A list continues after `und/et/bis/à/-` always, and after a comma or semicolon only when the next number is
    dotted or ends the list, so `E. 4, 12 Monate` reads as 4 only.
    """
    out: list[str] = []

    def add(n: str) -> None:
        if n not in out:
            out.append(n)

    for m in _REF.finditer(text):
        add(m[1])
        pos = m.end()
        while True:
            c = _CONT.match(text, pos)
            if not c:
                break
            sep, num = c[1], c[2]
            if sep in {",", ";", "/"} and "." not in num and not re.match(r"\s*(?:[),.;:]|$|\s(?:und|et|bis|à)\b)", text[c.end():]):
                break
            add(num)
            pos = c.end()
    return out


_ARTICLE = re.compile(r"\bart\.?\s*(\d+[a-z]?)", re.I)


def unsupported_articles(summary: str, source: str) -> list[str]:
    """Article numbers cited in the summary that never appear as `Art. N` in the judgement (leak or invention)."""
    have = {m.lower() for m in _ARTICLE.findall(source)}
    out: list[str] = []
    for n in _ARTICLE.findall(summary):
        if n.lower() not in have and n not in out:
            out.append(n)
    return out


# ----------------------------------------------------------------------------- language mix and copying

_STOP = {
    "de": {"der", "die", "das", "und", "ist", "wird", "den", "dem", "des", "nicht", "mit", "von", "zu", "auf"},
    "fr": {"le", "la", "les", "est", "et", "des", "du", "de", "un", "une", "par", "pour", "dans", "sur", "au", "que"},
    "en": {"the", "of", "and", "was", "that", "with", "has", "had", "not", "by", "were", "which", "is", "for", "to"},
}


def foreign_sentences(text: str, lang: str) -> int:
    """Sentences that read as another language (FR, DE or English): clearly more of its function words than ours."""
    text = re.sub(r"\b(?:Cour|Tribunal|Chambre|Autorité|Office)\b.*?(?=\s+(?:vom|du|von)\b|[.;,]|$)", " ", text)  # court names stay French
    n = 0
    for sent in re.split(r"(?<!\d)(?<=[.;!?])\s+", text):
        words = re.findall(r"[^\W\d_]+", sent.lower().replace("l'", "l "))
        if len(words) < 5:
            continue
        mine = sum(w in _STOP[lang] for w in words)
        theirs = max(sum(w in _STOP[o] for w in words) for o in _STOP if o != lang)
        n += theirs >= 4 and theirs > 2 * mine
    return n


_FUNCTION = set().union(*_STOP.values())


def not_english(texts: list[str]) -> bool:
    """True if the texts read as French or German rather than English (the skeleton must be English)."""
    words = re.findall(r"[^\W\d_]+", " ".join(texts).lower().replace("l'", "l "))
    en = sum(w in _STOP["en"] for w in words)
    other = max(sum(w in _STOP[o] for w in words) for o in ("de", "fr"))
    return other >= 8 and other > 2 * en


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class CorpusCounter:
    """Counts how often a word n-gram occurs in a corpus of judgements (tokens joined by single spaces)."""

    def __init__(self, texts):
        self._corpus = " " + " \x00 ".join(" ".join(_tokens(t)) for t in texts) + " "

    def count(self, gram: str) -> int:
        return self._corpus.count(f" {gram} ")


CORPUS_K = 5  # an n-gram found in more than this many judgements is stock wording, not a copy


def copied_ngrams(summary: str, examples: list[str], source: str, n: int = COPY_NGRAM, corpus: CorpusCounter | None = None) -> list[str]:
    """Word n-grams (default 8) the summary shares with a single few-shot example but not with the judgement.

    Text is lower-cased and stripped of punctuation first. Exempt as stock wording: n-grams found in two or more
    examples, n-grams with fewer than 4 content words (5 letters or more, not a function word), and, when a corpus is
    given, n-grams that occur in the corpus of judgements more than `CORPUS_K` times ("interjette un recours en
    matière de droit public").
    """
    st = _tokens(summary)
    per_example = []
    for e in examples:
        tk = _tokens(e)
        per_example.append({tuple(tk[i:i + n]) for i in range(len(tk) - n + 1)})
    src = " " + " ".join(_tokens(source)) + " "
    hits: list[str] = []
    for i in range(len(st) - n + 1):
        g = tuple(st[i:i + n])
        if sum(g in s for s in per_example) != 1 or sum(len(w) >= 5 and w not in _FUNCTION for w in g) < 4:
            continue
        gram = " ".join(g)
        if f" {gram} " in src or (corpus is not None and corpus.count(gram) > CORPUS_K):
            continue
        hits.append(gram)
    return list(dict.fromkeys(hits))


# ----------------------------------------------------------------------------- grammar and outcome conflicts

_AGREEMENT = {
    "fr": [r"\b[Uu]ne\s+assuré\b", r"\b[Uu]n\s+assurée\b", r"\b[Ll]e\s+(?:assurée|recourante|intimée)\b", r"\b[Ll]a\s+(?:assuré|recourant|intimé)\b"],
    "de": [r"\b[Ee]ine\s+Versicherter\b", r"\b[Ee]in\s+Versicherte\b", r"\b[Dd]er\s+Versicherten\s+(?:wird|hat|war)\b"],
}


_FR_PARTICIPLE_AFTER_F = [r"(?i:\bl['’]assurée\s+(?:est|était|a été|fut|serait|sera)\s+\w+é\b(?!e))", r"(?i:\bl['’]assurée,\s+\w{3,}é\b(?!e))", r"(?i:\bune assurée\s+(?:est|était|a été|fut|serait|sera)\s+\w+é\b(?!e))"]
_DE_MID_SENTENCE_M = r"(?<=[a-zäöü,] )(?:der Versicherte(?![nr\w])|ein Versicherter(?!\w))"  # nominative only: "der Versicherten" (fem. gen./dat.) is right for a woman


def agreement_errors(text: str, lang: str, gender: str | None = None) -> list[str]:
    """Gender mismatches: `Un assurée`, `Une assuré`, `Eine Versicherter`, and, once the insured's gender is known, a
    masculine participle next to `l'assurée` (FR) and a masculine form of "der Versicherte" in mid-sentence (DE).
    """
    pats = list(_AGREEMENT[lang])
    if gender == "f" and lang == "fr":
        pats += _FR_PARTICIPLE_AFTER_F
    if gender == "f" and lang == "de":
        pats.append(_DE_MID_SENTENCE_M)
    hits = sorted((m.start(), m.group(0)) for pat in pats for m in re.finditer(pat, text))
    return [h for _, h in hits]


_GERMAN_SUFFIX = re.compile(r"^[A-ZÄÖÜ][a-zäöüß]{6,}(?:ung|keit|heit|schaft|stand|stillstand|frist|fristen|recht|gericht|kasse|verfahren|entscheid|rente|leistung|grad|einkommen|beschwerde)$")


def german_words(text: str) -> list[str]:
    """German compound nouns in an FR text (`Fristenstillstand`): capitalised long words with a German noun ending."""
    return [w for w in re.findall(r"\b[A-ZÄÖÜ][A-Za-zäöüß]{8,}\b", text) if _GERMAN_SUFFIX.match(w)]


_FEDERAL = re.compile(r"Bundesgericht|BGer|Tribunal fédéral|\bTF\b|Tribunale federale", re.I)
_LOWER = re.compile(r"kantonal|Vorinstanz|cantonal|précédente|Versicherer|assureur|cantonale", re.I)


def outcome_conflicts(body: str, lang: str, gold: str | None) -> list[str]:
    """Body sentences in which the Federal Supreme Court itself decides the appeal differently from the gold outcome."""
    if gold not in OUTCOMES:
        return []
    out = []
    for sent in re.split(r"(?<!\d)(?<=[.;!?])\s+", body):
        if _FEDERAL.search(sent) and not _LOWER.search(sent) and re.search(r"Beschwerde|recours", sent, re.I):
            cls = classify_sentence(sent, (lang,))
            if cls and cls != gold:
                out.append(sent[:80])
    return out


# ----------------------------------------------------------------------------- summary check


def check_summary(text: str, lang: str, valid: set[str], outcome: str | None, source: str | None = None,
                  allowed: list[str] | None = None, examples: list[str] | None = None, suva: bool = True,
                  corpus: CorpusCounter | None = None, claims: list[str] | None = None, body: str | None = None,
                  closing: dict | None = None, gender: str | None = None, marker_leaks: int = 0) -> dict:
    """Deterministic checks of one summary. `flags` lists the problems found.

    `text` is the final summary (body plus the closing outcome sentence), `body` the part the model wrote.
    `outcome` is the gold outcome from the Dispositiv. `allowed` are the consideration numbers of the skeleton: a
    summary may cite only those, and FR must cite all of them (DE need not cite any). `suva` says whether the
    judgement concerns the Suva: if not, the summary must not say "Suva". `claims` are the unsupported claims found
    by the faithfulness check, None if it did not run. `closing` is `{"codes": [...], "roles": {...}}` of the code-built
    closing sentence: a body sentence that remands, annuls or confirms differently is a tier-0 conflict.
    """
    refs = cited_considerations(text)
    invalid = [n for n in refs if n not in valid]
    off_skeleton = [n for n in refs if n in valid and allowed is not None and n not in allowed]
    missing = [n for n in allowed or [] if n not in refs] if lang == "fr" else []
    forbidden = check_forbidden(text, lang)
    cls = classify_outcome(text, lang)
    match = (cls == outcome) if outcome in OUTCOMES and cls else None
    conflicts = outcome_conflicts(body if body is not None else text, lang, outcome)
    closing_bad = body_conflicts(body if body is not None else text, closing["codes"], closing["roles"]) if closing else []
    words = len(text.split())
    lo, hi = WORDS_TARGET[lang]
    unsupported = unsupported_articles(text, source) if source else []
    mixed = foreign_sentences(text, lang)
    copied = copied_ngrams(text, examples, source, corpus=corpus) if examples and source else []
    agree = agreement_errors(text, lang, gender)
    german = german_words(text) if lang == "fr" else []
    invented = sorted(canonical_numbers(text, 2) - canonical_numbers(source, 2)) if source else []
    suva_wrong = (not suva) and bool(re.search(r"\bSuva\b", text))
    flags = [f"{lang}:invalid_consideration:{n}" for n in invalid]
    flags += [f"{lang}:ref_outside_skeleton:{n}" for n in off_skeleton]
    if missing:
        flags.append(f"{lang}:missing_refs:{','.join(missing)}")
    flags += [f"{lang}:forbidden_term:{t}" for t in forbidden]
    flags += [f"{lang}:unsupported_article:{n}" for n in unsupported]
    flags += [f"{lang}:agreement:{a}" for a in agree]
    flags += [f"{lang}:german_word:{w}" for w in german]
    flags += [f"{lang}:invented_number:{n}" for n in invented]
    if marker_leaks:
        flags.append(f"{lang}:marker_leak:{marker_leaks}")
    if claims:
        flags.append(f"{lang}:unsupported_claim:{len(claims)}")  # advisory: never changes which draft is kept
    if suva_wrong:
        flags.append(f"{lang}:suva_not_in_judgement")
    if mixed:
        flags.append(f"{lang}:mixed_language:{mixed}")
    if copied:
        flags.append(f"{lang}:copied_from_example:{len(copied)}")
    if conflicts:
        flags.append(f"{lang}:outcome_conflict:{len(conflicts)}")
    if closing_bad:
        flags.append(f"{lang}:closing_conflict:{len(closing_bad)}")
    if match is False:
        flags.append(f"{lang}:outcome_mismatch:{cls}!={outcome}")
    if not lo <= words <= hi:
        flags.append(f"{lang}:word_count:{words}")
    return {"words": words, "paragraphs": len([p for p in text.split("\n") if p.strip()]), "refs": refs,
            "invalid_refs": invalid, "off_skeleton_refs": off_skeleton, "missing_refs": missing,
            "unsupported_articles": unsupported, "unsupported_claims": claims, "agreement": agree,
            "suva_wrong": suva_wrong, "mixed_language": mixed, "german_words": german, "invented_numbers": invented, "marker_leaks": marker_leaks, "copied": copied, "forbidden": forbidden,
            "outcome_conflicts": conflicts, "closing_conflicts": closing_bad, "outcome_class": cls, "outcome_match": match, "flags": flags}


def _miss(words: int, lang: str) -> int:
    lo, hi = WORDS_TARGET[lang]
    return max(lo - words, words - hi, 0)


def severity(chk: dict, lang: str) -> tuple[int, int, int, int, int]:
    """Severity tuple, worst class first: (closing conflict, wrong outcome, copied or invented content, wrong form, words off).

    0. a body sentence that contradicts the code-built closing sentence (remand body, annulment, confirmation), or a
       point marker that leaked into the text
    1. wrong outcome or conflicting outcome sentence
    2. copied content and what code can prove invented: copied n-grams (each counts), article numbers and other numbers
       the judgement does not have, "Suva" where it is not a party, refs that do not exist or are outside the skeleton.
       The evidence checker's unsupported sentences are advisory and are NOT part of any tier.
    3. missing refs, forbidden terms, mixed language (also German compounds in FR), gender mismatches
    4. words outside the target range
    """
    t0 = len(chk.get("closing_conflicts") or []) + int(chk.get("marker_leaks") or 0)
    t1 = int(chk["outcome_match"] is False) + len(chk["outcome_conflicts"])
    t2 = (len(chk["copied"]) + len(chk["unsupported_articles"]) + len(chk.get("invented_numbers") or []) + int(chk["suva_wrong"])
          + len(chk["invalid_refs"]) + len(chk["off_skeleton_refs"]))
    t3 = len(chk["missing_refs"]) + len(chk["forbidden"]) + chk["mixed_language"] + len(chk["agreement"]) + len(chk.get("german_words") or [])
    return t0, t1, t2, t3, _miss(chk["words"], lang)


_DATE = re.compile(
    r"\b\d{1,2}(?:er|\.)?\s*(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre|Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember)\s+\d{4}\b",
    re.I,
)
_BIG_NUMBER = re.compile(r"\d{1,3}(?:['’ \u00a0]\d{3})+(?:\.\d{2})?|\d{4,}(?:\.\d{2})?")


def key_facts(text: str) -> set[str]:
    """Amounts of 4 or more digits (as digits only) and full dates of a text."""
    nums = {re.sub(r"\D", "", m.group(0)) for m in _BIG_NUMBER.finditer(text) if not re.fullmatch(r"(?:19|20)\d\d", re.sub(r"\D", "", m.group(0)))}
    dates = {re.sub(r"\s+", " ", m.group(0).lower().replace("1er", "1")) for m in _DATE.finditer(text)}
    return nums | dates


def lost_facts(old_body: str, new_body: str, source: str, at_issue: set[str] | None = None) -> set[str]:
    """Amounts and dates that stand in the old body and in the judgement but are gone from the new body.

    With `at_issue` (the amounts at issue and the date of the contested decision, see `summarize.at_issue_facts`) only
    those count: losing any other amount or date is allowed.
    """
    src_digits = re.sub(r"[^\d]", "", source)
    src_norm = re.sub(r"\s+", " ", source.lower().replace("1er", "1"))
    lost = key_facts(old_body) - key_facts(new_body)
    lost = {f for f in lost if (f.isdigit() and f in src_digits) or (not f.isdigit() and f in src_norm)}
    return lost & at_issue if at_issue is not None else lost


def accept_repair(old: dict, new: dict, lang: str, lost: set[str] | None = None) -> bool:
    """Adopt a repaired draft only if it is strictly less severe and no worse in conflicts, outcome or copied/invented content.

    Severity does not count the evidence checker's unsupported sentences, so they never decide which draft is kept.

    A repair that drops an amount or date the judgement has, or drives the length below the floor of the target range,
    is never adopted.
    """
    if lost:
        return False
    lo, _ = WORDS_TARGET[lang]
    if new["words"] < lo and new["words"] < old["words"]:
        return False
    o, n = severity(old, lang), severity(new, lang)
    return n < o and n[:3] <= o[:3] and all(x <= y for x, y in zip(n[:3], o[:3])) and len(new["copied"]) <= len(old["copied"])


# ----------------------------------------------------------------------------- repair

_REPAIR = {
    "de": dict(intro="Überarbeite die Zusammenfassung und behebe genau diese Mängel, alles andere bleibt gleich:",
               refs="Streiche die Verweise auf die Erwägungen {x}, sie sind nicht erlaubt.",
               arts="Streiche die Artikel {x}, sie kommen im Urteil nicht vor und gehören zu einem Beispiel.",
               forb="Ersetze oder streiche diese unzulässigen Formen: {x}.",
               noref="Zitiere zusätzlich die Erwägungen {x} aus dem Skelett, jeweils am Ende des passenden Absatzes im Format (E. 3.1).",
               mixed="Formuliere alle Sätze vollständig auf Deutsch, einzelne Sätze sind in einer anderen Sprache verfasst.",
               copy="Diese Passagen stammen aus einem Beispiel und nicht aus dem Urteil, formuliere sie neu nach dem Skelett: {x}",
               claims="Diese Aussagen sind durch das Urteil nicht belegt, streiche sie oder korrigiere sie nach dem Urteil: {x}",
               suva="Das Urteil betrifft die Suva nicht, schreibe nie «Suva», sondern «der Unfallversicherer» oder den Namen des Versicherers aus dem Skelett.",
               agree="Korrigiere die Übereinstimmung von Geschlecht und Fall: {x}",
               closing="Dieser Satz widerspricht dem Ergebnis des Urteils (Rückweisung, Aufhebung oder Bestätigung), streiche oder korrigiere ihn: {x}",
               outcome="Das Bundesgericht hat anders entschieden, als du schreibst: {x}. Korrigiere nach dem Ergebnis ({gold}).",
               long="Kürze auf höchstens {hi} Wörter (jetzt {x}): streiche Nebensächliches, der erste Absatz höchstens drei Sätze.",
               short="Schreibe ausführlicher, mindestens {lo} Wörter (jetzt {x}).",
               outro="Gib nur den überarbeiteten Text aus, ohne Ergebnissatz am Schluss."),
    "fr": dict(intro="Révise le résumé en corrigeant exactement ces défauts, le reste ne change pas :",
               refs="Supprime les renvois aux considérants {x}, ils ne sont pas autorisés.",
               arts="Supprime les articles {x}, ils ne figurent pas dans l'arrêt et proviennent d'un exemple.",
               forb="Remplace ou supprime ces formes interdites : {x}.",
               noref="Cite en plus les considérants {x} du squelette, chacun à la fin du paragraphe concerné, au format (consid. 3.1).",
               mixed="Rédige toutes les phrases entièrement en français, certaines sont dans une autre langue.",
               copy="Ces passages viennent d'un exemple et non de l'arrêt, reformule-les d'après le squelette : {x}",
               claims="Ces affirmations ne sont pas étayées par l'arrêt, supprime-les ou corrige-les d'après l'arrêt : {x}",
               suva="L'arrêt ne concerne pas la Suva, n'écris jamais « Suva », mais « l'assureur-accidents » ou le nom de l'assureur indiqué dans le squelette.",
               agree="Corrige l'accord en genre : {x}",
               closing="Cette phrase contredit l'issue de l'arrêt (renvoi, annulation ou confirmation), supprime-la ou corrige-la : {x}",
               outcome="Le Tribunal fédéral a décidé autrement que ce que tu écris : {x}. Corrige d'après l'issue ({gold}).",
               long="Raccourcis à {hi} mots au plus (actuellement {x}) : supprime les détails secondaires, le premier paragraphe en trois phrases au plus.",
               short="Développe, au moins {lo} mots (actuellement {x}).",
               outro="Ne donne que le texte révisé, sans phrase sur l'issue à la fin."),
}


def repair_instruction(lang: str, chk: dict, gold: str | None = None) -> str | None:
    """Follow-up user message listing the fixable defects of a draft, or None if there is nothing to fix.

    Length is repaired when it misses the target by more than 10%. The closing outcome sentence is added by code,
    so the model is told not to write one.
    """
    t = _REPAIR[lang]
    lo, hi = WORDS_TARGET[lang]
    items = []
    bad_refs = chk["invalid_refs"] + chk.get("off_skeleton_refs", [])
    if chk.get("closing_conflicts"):
        items.append(t["closing"].format(x=" | ".join(chk["closing_conflicts"])))
    if chk.get("outcome_conflicts"):
        items.append(t["outcome"].format(x=" | ".join(chk["outcome_conflicts"]), gold=gold))
    if bad_refs:
        items.append(t["refs"].format(x=", ".join(bad_refs)))
    if chk["unsupported_articles"]:
        items.append(t["arts"].format(x=", ".join(chk["unsupported_articles"])))
    if chk.get("unsupported_claims"):
        items.append(t["claims"].format(x=" | ".join(chk["unsupported_claims"][:5])))
    if chk.get("suva_wrong"):
        items.append(t["suva"])
    if chk["forbidden"]:
        items.append(t["forb"].format(x=", ".join(fix_hint(h, lang) for h in chk["forbidden"])))
    if chk.get("copied"):
        items.append(t["copy"].format(x=" | ".join(f"«{c}»" for c in chk["copied"][:3])))
    if chk.get("missing_refs"):
        items.append(t["noref"].format(x=", ".join(chk["missing_refs"])))
    if chk.get("agreement"):
        items.append(t["agree"].format(x=", ".join(chk["agreement"])))
    if chk.get("mixed_language"):
        items.append(t["mixed"])
    if chk["words"] > hi * (1 + REPAIR_MARGIN):
        items.append(t["long"].format(x=chk["words"], hi=hi))
    elif chk["words"] < lo * (1 - REPAIR_MARGIN):
        items.append(t["short"].format(x=chk["words"], lo=lo))
    return f"{t['intro']}\n" + "\n".join(f"- {i}" for i in items) + f"\n{t['outro']}" if items else None
