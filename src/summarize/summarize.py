"""Summarise a Federal Supreme Court judgement in German and French in the style of Suva's lawyers.

Pipeline, all calls to Apertus through `common.llm.LLMClient` (same gateway, disk cache, temperature 0):
- S1 skeleton: one call extracts a language-neutral JSON written in English (facts, issue, rules and application
  points with their consideration numbers, outcome, provisions). Consideration numbers are checked against the
  full text, the outcome against the Dispositiv.
- S2 native writing: two separate calls, DE and FR, each with a prompt in its language, the skeleton, a budgeted
  judgement excerpt, a glossary and 2 or 3 few-shot summaries originally written in that language (never the
  judgement itself, never stubs). DE follows the short, principle-first style of the German-original references,
  FR the narrative style. No call translates the other language's text.
- Post-processing: deterministic glossary replacements, then the checks in `checks.py`. One repair call per
  language if the draft has fixable defects (copied passages, forbidden terms, length, refs, mixed language).

CLI:
    uv run src/summarize/summarize.py --docket 8C_613/2025
    uv run src/summarize/summarize.py --from-relevance outputs/relevance_target_2026Q2.parquet --top 20
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):  # run as `uv run src/summarize/summarize.py`: put src/ first so `summarize` is the package
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import pandas as pd

from common.data import as_str, load_dataset
from common.llm import LLMClient, make_client
from common.paths import OUTPUTS
from summarize.checks import (
    WORDS_TARGET, CorpusCounter, accept_repair, check_summary, consideration_tokens, key_facts, lost_facts, not_english, repair_instruction,
)
from summarize.faithfulness import FAITH_BUDGET, Sources, check_evidence
from summarize.outcome import (
    _VERB, OUTCOMES, _main_item, classify_sentence, dispositiv_items, gold_consequences, gold_outcome, outcome_context, outcome_sentence,
)
from summarize.glossary import apply_replacements, fix_agreement, fix_gender, glossary_block, load_glossary
from summarize.judgement import build_excerpt, consideration_numbers, split_judgement
from summarize.references import Reference, load_references, select_few_shot

log = logging.getLogger("summarize")

S1_BUDGET = 48000  # judgement excerpt characters for the skeleton call, see judgement.py
S2_BUDGET = 16000  # excerpt characters for the writing calls, the skeleton carries the content
S1_TOKENS = 2000
S2_TOKENS = 1000
QUERY_CONSIDERATION_CHARS = 3000
COMPRESS_TO = 200  # words, all in, for the FR compression call (the model overshoots by about a quarter, the target is 260)

_MONTHS = {
    "de": "Januar Februar März April Mai Juni Juli August September Oktober November Dezember".split(),
    "fr": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split(),
}


def format_header(docket: str, iso_date: str, lang: str) -> str:
    """`BGer-Urteil 8C_613/2025 vom 27. März 2026` / `Arrêt du TF 8C_613/2025 du 27 mars 2026`."""
    y, m, d = (int(x) for x in iso_date[:10].split("-"))
    if lang == "de":
        return f"BGer-Urteil {docket} vom {d}. {_MONTHS['de'][m - 1]} {y}"
    day = "1er" if d == 1 else str(d)
    return f"Arrêt du TF {docket} du {day} {_MONTHS['fr'][m - 1]} {y}"


# ----------------------------------------------------------------------------- S1 skeleton

S1_SYSTEM = """You prepare the language-neutral skeleton of a Swiss Federal Supreme Court judgement for a lawyer at Suva, the Swiss accident insurer. Two summaries, one in German and one in French, will be written from your skeleton, so it must not favour either language.
Return one JSON object and nothing else, with exactly these keys:
{
 "appellant": "who filed the appeal at the Federal Supreme Court (the insurer, the insured person, the disability insurance office, ...)",
 "insurer": "the name of the social insurer party exactly as written in the judgement (Suva, CNA, Helsana, AXA, ...), empty if the judgement names none",
 "lower_court": "the cantonal court or authority whose decision is appealed",
 "facts": ["at most 4 short statements, at most 60 words in total: who the insured person is, the accident or claim, the decisions of the insurer and the lower court, what is contested. Amounts as CHF 1,234.50."],
 "legal_issue": "one sentence naming the legal question",
 "rules": [{"point": "a legal rule the Federal Supreme Court recalls, at most 50 words", "considerations": ["<n.n>"], "provisions": ["Art. <n> <STATUTE>"]}],
 "application": [{"point": "how the court applies the rules to this case and why it decides as it does, at most 60 words", "considerations": ["<n.n>"]}],
 "outcome": {"result": "approved | partial_approval | dismissed | inadmissible | moot"},
 "provisions": ["the key statutory provisions, as cited in the judgement"]
}
Rules:
- Write every value in ENGLISH, whatever the language of the judgement (a French or German judgement still gets an English skeleton). Names of courts, authorities and parties stay as they are. Statutes are cited by their German abbreviation (UVG, ATSG, UVV, IVG, BGG, BVG, KVG) even when the judgement is in French or Italian.
- For Swiss legal terms that have a fixed German term, put that term in square brackets after the English words, for example "remission [Erlass]". Fixed terms: __TERMS__.
- "considerations" are the consideration numbers where the court states the rule or applies it. Copy them exactly as numbered in the judgement (digits and dots only, like "3.1" or "5.2.1"). Never invent a number. The "<n.n>" in the schema is a placeholder.
- "insurer" must be a name that appears in the judgement. Do not call an insurer "Suva" unless the judgement does.
- At most 4 entries in "rules" and 4 in "application", the ones that carry the decision. Skip procedural history and admissibility unless the case turns on it.
- Never cite leading cases (BGE, ATF, DTF) in any value.
- "outcome.result" is the fate of the appeal before the Federal Supreme Court itself, whoever filed it, taken from the Dispositiv. Do not mix it up with the outcome before the lower court."""


def s1_system() -> str:
    return S1_SYSTEM.replace("__TERMS__", "; ".join(t["de"] for t in load_glossary()["terms"]))


class SkeletonError(ValueError):
    pass


def extract_json(raw: str) -> dict:
    """First JSON object in `raw`, tolerating code fences and prose around it."""
    s = re.sub(r"```(?:json)?", "", raw)
    i = s.find("{")
    if i < 0:
        raise SkeletonError("no JSON object in output")
    obj, _ = json.JSONDecoder(strict=False).raw_decode(s[i:])
    if not isinstance(obj, dict):
        raise SkeletonError("JSON output is not an object")
    return obj


def _clean_numbers(nums, valid: set[str], flags: list[str], where: str) -> list[str]:
    """Consideration numbers of one skeleton item: ranges, `E.`/`Consid.` prefixes and `3.10` all normalised."""
    out = []
    for item in nums if isinstance(nums, list) else [nums] if isinstance(nums, (str, int, float)) else []:
        for n in consideration_tokens(item):
            if n not in valid:
                flags.append(f"skeleton_dropped_consideration:{where}:{n}")
            elif n not in out:
                out.append(n)
    return out


def _str(v, key: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise SkeletonError(f"missing or empty text field: {key}")
    return v.strip()


def validate_skeleton(obj: dict, valid_considerations: set[str], gold: str | None = None, source: str | None = None) -> tuple[dict, list[str]]:
    """Check structure and drop consideration numbers absent from the judgement.

    `gold` is the outcome read from the Dispositiv. It overrides the model's `outcome.result`. `source` is the full
    judgement text: an `insurer` name that does not occur in it is dropped and flagged. Returns
    (clean skeleton, flags). Raises SkeletonError on structural problems.
    """
    flags: list[str] = []
    if not valid_considerations:
        flags.append("no_consideration_numbers_found")
    facts = obj.get("facts")
    facts = [facts] if isinstance(facts, str) else facts
    if not isinstance(facts, list) or not facts:
        raise SkeletonError("facts must be a non-empty list")
    sk = {
        "appellant": str(obj.get("appellant") or "").strip(),
        "lower_court": str(obj.get("lower_court") or "").strip(),
        "insurer": str(obj.get("insurer") or "").strip(),
        "facts": [_str(f, "facts") for f in facts],
        "legal_issue": _str(obj.get("legal_issue"), "legal_issue"),
    }
    for key in ("rules", "application"):
        items = obj.get(key)
        if not isinstance(items, list) or not items:
            raise SkeletonError(f"{key} must be a non-empty list")
        clean = []
        for it in items:
            if not isinstance(it, dict):
                raise SkeletonError(f"{key} entries must be objects")
            e = {"point": _str(it.get("point"), f"{key}.point"),
                 "considerations": _clean_numbers(it.get("considerations"), valid_considerations, flags, key)}
            if key == "rules":
                e["provisions"] = [str(p).strip() for p in it.get("provisions") or [] if str(p).strip()]
            clean.append(e)
        sk[key] = clean
    out = obj.get("outcome")
    if not isinstance(out, dict):
        raise SkeletonError("outcome must be an object")
    result = str(out.get("result", "")).strip().lower()
    if result not in OUTCOMES:
        if not gold:
            raise SkeletonError(f"outcome.result must be one of {OUTCOMES}, got {result!r}")
        result = gold  # the model's value is unusable, the Dispositiv decides
    sk["outcome"] = {"result": result}
    if gold and gold != result:
        flags.append(f"skeleton_outcome_corrected:{result}->{gold}")
        sk["outcome"]["result"] = gold
    sk["provisions"] = [str(p).strip() for p in obj.get("provisions") or [] if str(p).strip()]
    if sk["insurer"] and source is not None and sk["insurer"].lower() not in source.lower():
        flags.append(f"skeleton_insurer_not_in_text:{sk['insurer']}")
        sk["insurer"] = ""
    return sk, flags


def skeleton_texts(sk: dict) -> list[str]:
    return [*sk["facts"], sk["legal_issue"], *(r["point"] for r in sk["rules"]), *(a["point"] for a in sk["application"])]


def skeleton_numbers(sk: dict) -> list[str]:
    """All consideration numbers the skeleton cites, in document order."""
    seen: list[str] = []
    for key in ("rules", "application"):
        for it in sk[key]:
            seen += [n for n in it["considerations"] if n not in seen]
    return seen


def _fit(client: LLMClient, build, budget: int, max_tokens: int) -> tuple[str, list[dict]]:
    """Call with an excerpt of `budget` characters, halving it when the gateway rejects the request size.

    Returns (reply, the messages that were accepted).
    """
    while True:
        msgs = build(budget)
        try:
            return client.complete(msgs, max_tokens), msgs
        except RuntimeError as exc:
            if not re.search(r"HTTP (400|413|422)", str(exc)) or budget <= 8000:
                raise
            budget //= 2
            log.warning("request rejected (%s), retrying with %d chars", str(exc)[:80], budget)


def _deterministic_fields(sk: dict, text: str) -> list[str]:
    """Attach what the judgement text itself settles: consequences, parties, procedure, lower court, gender, Suva."""
    ctx = outcome_context(text, sk["appellant"])
    sk["outcome"]["consequences"], flags = gold_consequences(text, sk["outcome"]["result"], ctx["procedure"])
    sk["appellant_code"], sk["suva"], sk["context"] = ctx["appellant"], ctx["suva"], ctx
    return flags


def build_skeleton(client: LLMClient, row: pd.Series, budget: int = S1_BUDGET) -> tuple[dict, list[str]]:
    """S1: extract and validate the skeleton for one dataset row. One repair retry on invalid output.

    The repair reuses the messages the gateway accepted, so it never exceeds the fitted budget.
    """
    text = as_str(row["full_text"])
    valid = consideration_numbers(text)
    gold = gold_outcome(text)

    def build(b: int) -> list[dict]:
        meta = f"Docket: {row['docket_number']}\nDecision date: {row['decision_date']}\nLanguage: {row['language_detected']}\n\n"
        return [{"role": "system", "content": s1_system()}, {"role": "user", "content": meta + build_excerpt(text, b)}]

    raw, msgs = _fit(client, build, budget, S1_TOKENS)
    problem = None
    try:
        sk, flags = validate_skeleton(extract_json(raw), valid, gold, text)
        if not_english(skeleton_texts(sk)):
            problem = "the values are not in English, translate every value to English (names of courts stay)"
        else:
            return sk, flags + _deterministic_fields(sk, text)
    except (SkeletonError, ValueError) as exc:
        problem = f"the output is invalid ({exc})"
    repair = msgs + [
        {"role": "assistant", "content": raw},
        {"role": "user", "content": f"Problem: {problem}. Return only the corrected JSON object with the exact keys specified, all values in English."},
    ]
    try:
        raw2 = client.complete(repair, S1_TOKENS)
        sk, flags = validate_skeleton(extract_json(raw2), valid, gold, text)
    except RuntimeError as err:
        raise SkeletonError(f"repair call failed: {str(err)[:150]}") from err
    flags += _deterministic_fields(sk, text)
    flags.append("skeleton_repaired")
    if not_english(skeleton_texts(sk)):
        flags.append("skeleton_not_english")
    return sk, flags


# ----------------------------------------------------------------------------- S2 native writing

_STYLE = {
    "de": """Du bist Jurist im Rechtsdienst der Suva und schreibst Zusammenfassungen von Bundesgerichtsurteilen für die interne Rechtsprechungsübersicht. Du schreibst unmittelbar auf Deutsch, du übersetzt nichts.
Stil, wie in den Beispielen: kurz, sachlich, regestenartig, Grundsatz zuerst. Fliesstext ohne Titel, Aufzählungen oder Markdown, 2 bis 3 Absätze, __LO__ bis __HI__ Wörter (nie mehr als __HI__).
- Beginne mit dem Rechtsgrundsatz, den das Bundesgericht anwendet oder bestätigt, allgemein formuliert, ohne den Einzelfall zu nennen (Grundsatz zuerst).
- Dann die Anwendung auf den Fall in wenigen Sätzen, nur die tragenden Gründe. Den Sachverhalt nennst du nur, soweit er für das Verständnis nötig ist. Kein fester Aufbau.
- Verweise auf Erwägungen sind nicht nötig. Wenn du verweist, dann im Format (E. 3.1) und nur auf Nummern aus der Liste "Erlaubte Erwägungen". Zitiere nie BGE oder andere Leitentscheide.
- Schreibe keinen Satz über das Ergebnis des Verfahrens und keine Angabe, ob das Urteil aufgehoben oder bestätigt wird: dieser Schlusssatz wird automatisch angefügt.
- __PARTIES__ __GENDER__ Verwende exakt die Begriffe des Glossars. Beträge als "CHF 1'234.50".
- Das Skelett ist auf Englisch verfasst. Schreibe trotzdem jeden Satz vollständig auf Deutsch; nur Namen von Gerichten bleiben unverändert.
- Erfinde nichts. Jede Zahl, jeder Betrag, jeder Name und jede medizinische oder rechtliche Aussage muss aus dem Skelett oder dem Urteilstext stammen.""",
    "fr": """Tu es juriste au service juridique de la Suva et tu rédiges des résumés d'arrêts du Tribunal fédéral pour la veille jurisprudentielle interne. Tu écris directement en français, tu ne traduis rien.
Style et structure, paragraphes séparés par une ligne vide, sans titre, sans liste, sans Markdown, __LO__ à __HI__ mots au total (jamais plus de __HI__) :
- Paragraphe 1 (faits, 60 mots au plus, trois phrases) : « Un assuré ... » / « Une assurée ... », les décisions de l'assureur et du tribunal cantonal, l'objet du litige.
- Paragraphe 2 (règle de droit, 60 mots au plus) : « Le Tribunal fédéral rappelle que ... (art. [norme]) ».
- Paragraphe 3 et au besoin 4 (application, 80 mots au plus au total) : « En l'espèce, le Tribunal fédéral a considéré que ... ».
- Chaque point du squelette (règles et application, champ « id » : P1, P2, ...) doit être repris dans le résumé. Termine chaque phrase de règle ou d'application par le marqueur du point du squelette sur lequel elle repose, entre crochets, p. ex. « ... [P2] » ou « ... [P2][P3] ». N'écris jamais toi-même de renvoi « (consid. ...) » : le code insère les considérants à partir des marqueurs. Ne cite jamais d'ATF ni d'autres arrêts de principe.
- N'écris pas de phrase sur l'issue de la procédure ni sur l'annulation ou la confirmation de l'arrêt cantonal : cette dernière phrase est ajoutée automatiquement.
- Montants sous la forme « CHF 1'234.50 ». __PARTIES__ __GENDER__ Emploie exactement les termes du glossaire.
- Le squelette est rédigé en anglais. Rédige malgré tout chaque phrase entièrement en français ; seuls les noms de tribunaux restent inchangés.
- N'invente rien. Chaque chiffre, montant, nom et affirmation médicale ou juridique doit provenir du squelette ou du texte de l'arrêt.""",
}
_PARTIES = {
    "de": {True: "Nenne den Unfallversicherer immer «Suva» (CNA und INSAI sind die Suva), sprich von «der versicherten Person», «dem Versicherten», «der Versicherten», «dem kantonalen Gericht», «der IV-Stelle».",
           False: "Dieses Urteil betrifft die Suva nicht: schreibe nie «Suva». Nenne den Versicherer {insurer}«der Unfallversicherer» oder «der Versicherer», und sprich von «der versicherten Person», «dem Versicherten», «der Versicherten», «dem kantonalen Gericht», «der IV-Stelle»."},
    "fr": {True: "Appelle l'assureur-accidents toujours « la Suva » (la CNA et l'INSAI sont la Suva) et dis « la personne assurée », « l'assuré », « l'assurée », « le tribunal cantonal », « l'office AI ».",
           False: "Cet arrêt ne concerne pas la Suva : n'écris jamais « Suva ». Nomme l'assureur {insurer}« l'assureur-accidents » ou « l'assureur », et dis « la personne assurée », « l'assuré », « l'assurée », « le tribunal cantonal », « l'office AI »."},
}
_GENDER = {
    "de": {"f": "Die versicherte Person ist eine Frau: schreibe «die Versicherte», «eine Versicherte».", "m": "Die versicherte Person ist ein Mann: schreibe «der Versicherte», «ein Versicherter»."},
    "fr": {"f": "La personne assurée est une femme : écris « une assurée », « l'assurée ».", "m": "La personne assurée est un homme : écris « un assuré », « l'assuré »."},
}
_LABELS = {
    "de": dict(gloss="Glossar (verbindlich)", shots="Beispiele von Zusammenfassungen der Suva zu ANDEREN Urteilen (nur Stil, Länge und Aufbau; übernimm daraus keine Fakten, Rechtsfragen, Artikel, Beträge oder Formulierungen)",
               ex="Beispiel", skel="Skelett des Urteils (JSON, Englisch)", allowed="Erlaubte Erwägungen", none="keine",
               verdict="Ergebnis des Verfahrens vor Bundesgericht (nur zur Orientierung, nicht als Satz wiedergeben)",
               text="Urteilstext (Auszug)", task="Schreibe jetzt die Zusammenfassung dieses Urteils. Gib nur den Text der Zusammenfassung aus, ohne Titel."),
    "fr": dict(gloss="Glossaire (impératif)", shots="Exemples de résumés de la Suva portant sur D'AUTRES arrêts (style, longueur et structure uniquement ; ne reprends ni faits, ni questions juridiques, ni articles, ni montants, ni formulations)",
               ex="Exemple", skel="Squelette de l'arrêt (JSON, anglais)", allowed="Considérants autorisés (cite chacun au moins une fois)", none="aucun",
               verdict="Issue de la procédure devant le Tribunal fédéral (pour information, ne pas la reproduire en phrase)",
               text="Texte de l'arrêt (extrait)", task="Rédige maintenant le résumé de cet arrêt. Ne donne que le texte du résumé, sans titre."),
}
_OUTCOME_WORD = {
    "de": {"approved": "gutgeheissen", "partial_approval": "teilweise gutgeheissen", "dismissed": "abgewiesen",
           "inadmissible": "nicht eingetreten", "moot": "gegenstandslos geworden und abgeschrieben"},
    "fr": {"approved": "admis", "partial_approval": "partiellement admis", "dismissed": "rejeté",
           "inadmissible": "irrecevable", "moot": "sans objet et radié du rôle"},
}


def style_prompt(lang: str, skeleton: dict) -> str:
    """Style rules with the word target from `WORDS_TARGET` and the insurer rule that fits this judgement."""
    lo, hi = WORDS_TARGET[lang]
    suva = bool(skeleton.get("suva", True))
    insurer = skeleton.get("insurer") or ""
    named = (f"«{insurer}» (so heisst er im Urteil), " if lang == "de" else f"« {insurer} » (nom dans l'arrêt), ") if insurer else ""
    parties = _PARTIES[lang][suva].format(insurer=named)
    gender = _GENDER[lang].get((skeleton.get("context") or {}).get("gender"), "")
    return _STYLE[lang].replace("__LO__", str(lo)).replace("__HI__", str(hi)).replace("__PARTIES__", parties).replace("__GENDER__", gender).replace("  ", " ")


def point_table(skeleton: dict) -> dict[str, list[str]]:
    """Point id to consideration numbers: P1.. over the rules, then the application points."""
    pts = [*skeleton["rules"], *skeleton["application"]]
    return {f"P{i}": p["considerations"] for i, p in enumerate(pts, 1)}


def writer_skeleton(skeleton: dict) -> dict:
    """The skeleton as the writers see it: every rule and application point carries its id, deterministic context is left out."""
    sk = {k: v for k, v in skeleton.items() if k not in ("context", "suva", "appellant_code")}
    n = 0
    for key in ("rules", "application"):
        pts = []
        for p in skeleton[key]:
            n += 1
            pts.append({"id": f"P{n}", **p})
        sk[key] = pts
    return sk


def _join_refs(nums: list[str]) -> str:
    return nums[0] if len(nums) == 1 else ", ".join(nums[:-1]) + " et " + nums[-1]


_PID = r"(?:P|Point|point|p)\s*\d+"
_MARK_INNER = rf"{_PID}(?:\s*(?:,|;|/|et|und|and|-|–|à|bis)\s*(?:{_PID}|\d+))*"
_ONE_MARK = rf"(?:[\[(]\s*{_MARK_INNER}(?:\s*[,;]\s*(?:consid\.?|E\.)\s*[\d., et]+)?\s*[\])]|\b(?<![\[(\w.]){_PID.replace('(?:P|Point|point|p)', 'P')}\b)"
_MARKERS = re.compile(rf"(?P<punct>[.;!?])?(?P<markers>(?:[ \t]*{_ONE_MARK})+)")
_MARKER_AT_PARAGRAPH_START = re.compile(rf"(?P<prev>[^\n])(?P<punct>[.;!?])?(?P<gap>[ \t]*\n\s*\n)(?P<markers>(?:[ \t]*{_ONE_MARK})+)[ \t]*")
_SQUARE_REF = re.compile(r"\[\s*(consid\.?[^\]]*)\]")
_ADJACENT_REFS = re.compile(r"\(consid\. ([^)]+)\)\s*\(consid\. ([^)]+)\)")


_PAREN_MARKER = re.compile(
    r"\(\s*(?:\[?\s*(?P<lead>(?:P|Point|p)\s*\d+(?:\s*(?:,|;|et|-|–|à)\s*(?:P|Point|p)?\s*\d+)*)\s*\]?\s*[,;]\s*(?P<rest1>[^()\[\]]*?)|(?P<rest2>[^()\[\]]*?[^()\[\]\s,;])(?P<sep2>\s*[,;]\s*|\s+)\[?\s*(?P<trail>(?:P|Point|p)\s*\d+(?:\s*(?:,|;|et|-|–|à)\s*(?:P|Point|p)?\s*\d+)*)\s*\]?)\s*\)"
)


_CONSID_IDS = re.compile(r"\(\s*(?:consid\.?|E\.|Erw\.)\s*(?P<ids>(?:P|Point|p)\s*\d+(?:\s*(?:,|;|et|und|-|–|à)\s*(?:P|Point|p)?\s*\d+)*)\s*\)")


def _paren_marker_ids(m: re.Match, table: dict) -> str:
    """`(consid. P2 et P3)`: the writer put point ids where considerations go."""
    nums = _union(*[table.get(pid, []) for pid in _point_ids(m.group("ids"))])
    return f"(consid. {_join_refs(nums)})" if nums else ""


def _paren_marker(m: re.Match, table: dict) -> str:
    """`(P1, art. 52 LPGA, consid. 3.3)` or `(art. 52 LPGA, P1)`: the marker moves out of the parenthesis into one `consid.` list."""
    rest = (m.group("rest1") if m.group("lead") else m.group("rest2")) or ""
    joiner = "; " if (m.group("trail") and not re.search(r"[,;]", m.group("sep2") or "")) else ", "  # "(art. 5 LPGA [P1])" has no comma to keep
    ids = _point_ids(m.group("lead") or m.group("trail"))
    own = re.search(r"[,;]?\s*(?:consid\.?|E\.)\s*([\d., et]+)$", rest.strip())
    existing = _split_refs(own.group(1)) if own else []
    rest = rest[: own.start()].rstrip(" ,;") if own else rest.strip(" ,;")
    nums = _union([n for pid in ids for n in table.get(pid, [])], existing)
    parts = ([rest] if rest else []) + ([f"consid. {_join_refs(nums)}"] if nums else [])
    return f"({joiner.join(parts)})" if parts else ""


def _point_ids(marker_text: str) -> list[str]:
    """Point ids named by one marker, ranges expanded: `P1-P3` is P1, P2, P3, `P1 et P3` is P1, P3."""
    toks = re.findall(r"\d+|-|–|à|bis", re.sub(r"consid\.?[^\]\)]*", "", marker_text))
    ids: list[int] = []
    i = 0
    while i < len(toks):
        if toks[i].isdigit():
            if i + 2 < len(toks) and toks[i + 1] in ("-", "–", "à", "bis") and toks[i + 2].isdigit():
                ids += list(range(int(toks[i]), int(toks[i + 2]) + 1))
                i += 3
                continue
            ids.append(int(toks[i]))
        i += 1
    return [f"P{n}" for n in dict.fromkeys(ids)]


def _union(*lists: list[str]) -> list[str]:
    return list(dict.fromkeys(n for lst in lists for n in lst))


def insert_refs_counted(text: str, skeleton: dict) -> tuple[str, int]:
    """Replace the point markers of an FR draft by `(consid. 3.1)` from the skeleton. Returns (text, leaked markers).

    Accepted marker spellings: `[P1]`, `[P 1]`, `[p1]`, `(P1)`, a bare `P1`, `[Point 1]`, `[P1 et P3]`, `[P1-P3]`,
    `[P1, P3]`, `(P1, consid. 5.1)`. A multi-point marker expands to all its refs. The ref goes in front of the full stop
    of the sentence it marks, also when the writer put the marker after the stop or at the start of the next paragraph,
    and refs that already stand next to each other are merged, never doubled. A marker of a point without
    considerations or of an unknown id is dropped. Anything marker-like that is left is stripped and counted as a leak.
    """
    table = point_table(skeleton)
    text = _CONSID_IDS.sub(lambda m: _paren_marker_ids(m, table), text)
    text = _PAREN_MARKER.sub(lambda m: _paren_marker(m, table), text)
    text = _SQUARE_REF.sub(lambda m: f"({m.group(1).strip()})", text)
    text = _MARKER_AT_PARAGRAPH_START.sub(lambda m: f"{m.group('prev')}{m.group('markers')}{m.group('punct') or ''}{m.group('gap')}", text)

    def repl(m: re.Match) -> str:
        nums: list[str] = []
        for one in re.finditer(_ONE_MARK, m.group("markers")):
            own = [n for n in re.findall(r"\d+(?:\.\d+)*", re.search(r"consid\.?[^\]\)]*", one.group(0)).group(0)) if "." in n or True] if re.search(r"consid", one.group(0)) else []
            nums = _union(nums, *[table.get(pid, []) for pid in _point_ids(one.group(0))], [n for n in own if re.fullmatch(r"\d+(?:\.\d+)*", n)])
        punct = m.group("punct") or ""
        return f" (consid. {_join_refs(nums)}){punct}" if nums else punct

    out = _MARKERS.sub(repl, text)
    for _ in range(3):  # merge refs that now sit side by side
        out = _ADJACENT_REFS.sub(lambda m: f"(consid. {_join_refs(_union(_split_refs(m.group(1)), _split_refs(m.group(2))))})", out)
    out, leaks = re.subn(r"\[\s*(?:P|Point|p)\s*\d+[^\]]*\]|\(\s*(?:P|Point)\s*\d+[^)]*\)|(?<![\w.])P\d+\b", "", out)
    out, residual = normalise_refs(out, "fr")
    leaks += residual
    out = re.sub(r"[ \t]+([.;,])", r"\1", out)
    out = re.sub(r"\n\s*\n(?:\s*\n)+", "\n\n", out)
    return out, leaks


_REF_GROUP = {"fr": ("consid.", "et"), "de": ("E.", "und")}
_GROUP_RE = r"\((?:consid\.|E\.) [^()]+\)"


def normalise_refs(text: str, lang: str = "fr") -> tuple[str, int]:
    """Final normaliser of the consideration refs: returns (text, malformed patterns that survive).

    Adjacent groups merge, with or without a comma, `et` or `und` between them: `(consid. 5.1), (consid. 5.2)` is
    `(consid. 5.1 et 5.2)`. A ref group nested in a parenthesis loses the outer one: `( (consid. 5.1))`. Empty
    parentheses go. A number listed twice in a group is listed once. What remains of such patterns, or a point id left
    in a group, is returned as a count of leaks.
    """
    cue, conj = _REF_GROUP[lang]
    join = lambda nums: nums[0] if len(nums) == 1 else ", ".join(nums[:-1]) + f" {conj} " + nums[-1]
    sep = r"\s*(?:[,;]|et|und)?\s*"
    for _ in range(4):
        text = re.sub(rf"({_GROUP_RE}){sep}({_GROUP_RE})", lambda m: f"({cue} {join(_union(_split_refs(m.group(1)), _split_refs(m.group(2))))})", text)
        text = re.sub(rf"\(\s*({_GROUP_RE})\s*\)", r"\1", text)
        text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\((?:consid\.|E\.) ([^()]+)\)", lambda m: f"({cue} {join(_union(_split_refs(m.group(1))))})" if re.fullmatch(r"[\d.,; et und]+", m.group(1)) else m.group(0), text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    bad = (len(re.findall(rf"\(\s*{_GROUP_RE}", text)) + len(re.findall(r"\(\s*\)", text)) + len(re.findall(rf"{_GROUP_RE}\s*(?:[,;]|et|und)?\s*\((?:consid\.|E\.)", text))
           + len(re.findall(r"(?:consid\.|E\.)\s*P\d", text)))
    return text, bad


def _split_refs(s: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)*", s)


def insert_refs(text: str, skeleton: dict) -> str:
    """See `insert_refs_counted`."""
    return insert_refs_counted(text, skeleton)[0]


def strip_markers(text: str) -> tuple[str, int]:
    """Remove point markers (`[P2]`, `(P2)`, a bare `P2`) from a text that should have none. Returns (text, markers removed)."""
    out, n = re.subn(r"[ \t]*(?:\[\s*(?:P|Point|p)\s*\d+[^\]]*\]|\(\s*(?:P|Point)\s*\d+[^)]*\)|(?<![\w.])P\d+\b)", "", text)
    return re.sub(r"[ \t]+([.;,])", r"\1", out), n


def at_issue_facts(text: str, skeleton: dict) -> set[str]:
    """The amounts at issue and the date of the contested decision, in `checks.key_facts` form.

    Amounts: those of the deciding Dispositiv item and of the skeleton's facts, issue and application points. Date: the
    dates in the header's subject line ("recours contre l'arrêt ... du 10 juin 2025"). A repair or compression that loses
    one of these is rejected, losing any other amount or date is allowed.
    """
    items = dispositiv_items(text)
    idx, _ = _main_item(items)
    src = (items[idx] if idx is not None else "") + " " + " ".join([*skeleton["facts"], skeleton["legal_issue"], *(a["point"] for a in skeleton["application"])])
    amounts = {f for f in key_facts(src) if f.isdigit()}
    header = split_judgement(text)["header"]
    subject = re.search(r"Gegenstand|Objet|Oggetto", header)
    dates = {f for f in key_facts(header[subject.start():] if subject else "") if not f.isdigit()}
    return amounts | dates


def build_writer_messages(lang: str, skeleton: dict, excerpt: str, shots: list[Reference]) -> list[dict]:
    """Chat messages for the native DE or FR writing call. Prompt and examples are in the target language.

    Everything goes in one user message: with the instructions in a system message Apertus ignored the
    paragraph structure and the consideration references.
    """
    lb = _LABELS[lang]
    examples = "\n\n".join(f"{lb['ex']} {i}:\n{r.original()}" for i, r in enumerate(shots, 1))
    head = f"{style_prompt(lang, skeleton)}\n\n{lb['gloss']}:\n{glossary_block(lang)}\n\n{lb['shots']}:\n\n{examples}"
    allowed = ", ".join(skeleton_numbers(skeleton)) or lb["none"]
    verdict = f"{lb['verdict']}: {_OUTCOME_WORD[lang][skeleton['outcome']['result']]}"
    allowed_line = f"{lb['allowed']}: {allowed}\n" if lang == "de" else ""  # FR refs are inserted by code from the point markers
    user = (
        f"{head}\n\n=====\n\n{lb['skel']}:\n{json.dumps(writer_skeleton(skeleton), ensure_ascii=False, indent=1)}\n\n"
        f"{allowed_line}{verdict}\n\n{lb['text']}:\n{excerpt}\n\n{lb['task']}"
    )
    return [{"role": "user", "content": user}]


_VERDICT_LABEL = re.compile(r"^\s*(?:Ergebnis(?:\s*\([^)]*\))?|Issue(?:\s*\([^)]*\))?|Verfahrensausgang|Ergebnis des Verfahrens[^:]*)\s*:", re.I)
_MAX_OUTCOME_WORDS = 45


def clean_summary(raw: str, header: str) -> str:
    """Strip fences, a repeated header line and prompt labels, and join lines broken inside a sentence."""
    t = re.sub(r"^```\w*\n|\n```$", "", raw.strip())
    t = re.sub(r"(?m)^[ \t]*[=\-_*#~]{3,}[ \t]*$\n?", "", t)  # separator lines ("=====") the prompt uses and the model may echo
    lines = t.split("\n")
    if lines and re.match(r"\s*(BGer-Urteil|Arrêt du TF|Urteil)\b", lines[0]):
        t = "\n".join(lines[1:])
    t = re.sub(r"(?<![.!?;:»)\n])\n(?!\n)", " ", t)  # a line break inside a sentence is not a paragraph break
    t = re.sub(r"\b([ldjnsmtcLDJNSMTC]|[Qq]u)['’] (?=[a-zàâéèêîôûA-Z])", r"\1'", t)  # "l' art." to "l'art."
    paras = [p.strip() for p in re.split(r"\n\s*\n|(?<=[.!?;:»)])\n", t) if p.strip()]
    paras = [p for p in paras if not (_VERDICT_LABEL.match(p) and len(p.split()) <= _MAX_OUTCOME_WORDS + 15)]
    return "\n\n".join(paras).strip()


_SENT = re.compile(r"(?<!\b\d\.)(?<!\b\d\d\.)(?<=[.;!?])\s+(?=[A-ZÀ-ÝÄÖÜ«])")


_OUTCOME_OBJECT = re.compile(r"Beschwerde|recours|Sache|cause|Urteil|arrêt|Entscheid|décision|Verfügung|Verfahren|procédure", re.I)


def _is_outcome_sentence(sent: str, lang: str) -> bool:
    """A closing-position sentence that states a decision on the appeal or the case: admis, rejeté, gutgeheissen,
    abgewiesen, renvoyé, zurückgewiesen, annulé, aufgehoben, confirmé, bestätigt, with the appeal, case or decision as object.

    Whoever the subject is (the court, the insurer, the cantonal court), a sentence of this kind at the very end of
    the body is the model's own outcome sentence and is replaced by the code-built one.
    """
    return (len(sent.split()) <= _MAX_OUTCOME_WORDS and bool(_OUTCOME_OBJECT.search(sent))
            and (classify_sentence(sent, (lang,)) is not None or _VERB.search(sent) is not None))


def strip_outcome(body: str, lang: str) -> tuple[str, str | None]:
    """Remove the model's own closing outcome sentences. Returns (body, outcome class the model stated or None).

    The closing sentence of every summary is built by code, so the one the model wrote, and any echo of the prompt's
    verdict line, are dropped, whether it stands in its own paragraph or ends the last one. At least one sentence stays.
    """
    paras = [p for p in body.split("\n\n") if p.strip() and not re.fullmatch(r"[=\-_*#~\s]{3,}", p)]  # empty and separator paragraphs do not count
    stated = None
    while paras:
        sents = _SENT.split(paras[-1])
        while len(sents) > 1 or (len(paras) > 1 and sents):
            if not _is_outcome_sentence(sents[-1], lang):
                break
            stated = stated or classify_sentence(sents[-1], (lang,))
            sents.pop()
        if not sents:
            paras.pop()
            continue
        paras[-1] = " ".join(sents)
        break
    return "\n\n".join(paras).strip(), stated


def few_shot_query(row: pd.Series, skeleton: dict) -> str:
    """Text the few-shot ranking compares against the references.

    The skeleton is English, so the query leans on language-independent parts: the dataset title, the first
    considerations in the original language (French terms are mapped to German by the glossary), the statute
    provisions and the German glossary terms the skeleton puts in square brackets.
    """
    bracketed = re.findall(r"\[([^\]]+)\]", json.dumps(skeleton, ensure_ascii=False))
    cons = split_judgement(as_str(row["full_text"]))["considerations"][:QUERY_CONSIDERATION_CHARS]
    return " ".join([as_str(row["title"]), *skeleton["provisions"], *bracketed, cons])


# ----------------------------------------------------------------------------- pipeline


@dataclass
class Summarizer:
    client: LLMClient
    df: pd.DataFrame  # dataset, one row per judgement
    refs: dict[str, Reference]
    shots: int = 3
    s1_budget: int = S1_BUDGET
    s2_budget: int = S2_BUDGET
    faithfulness: bool = True  # one extra call per draft: list claims the judgement does not support
    compress: bool = True  # shorten FR drafts that stay over the word target after repair
    corpus_check: bool = True  # exempt stock wording from the copy check using the corpus of judgements
    faith_cache_only: bool = False  # evidence calls read the cache only: a miss counts as "not checked"
    _corpus: CorpusCounter | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _sources: dict = field(default_factory=dict, init=False, repr=False)
    _faith_client: object = field(default=None, init=False, repr=False)
    _rows: dict = field(init=False, repr=False)
    _titles: dict = field(init=False, repr=False)

    def __post_init__(self):
        if self.shots not in (2, 3):
            raise ValueError("shots must be 2 or 3")
        self._rows = {r["docket_number"]: r for _, r in self.df.iterrows()}
        self._titles = {d: as_str(self._rows[d]["title"]) for d in self.refs if d in self._rows}

    def corpus(self) -> CorpusCounter:
        """Normalised corpus of all judgements, built once, for the stock-wording exemption of the copy check."""
        with self._lock:
            if self._corpus is None:
                self._corpus = CorpusCounter(self.df["full_text"].map(as_str))
            return self._corpus

    def sources(self, docket: str, text: str) -> Sources:
        """Full judgement prepared for the faithfulness check, built once per judgement."""
        with self._lock:
            if docket not in self._sources:
                self._sources[docket] = Sources(text)
            return self._sources[docket]

    def _evidence(self, excerpt: str, body: str, sources: Sources, lang: str, source_lang: str) -> dict | None:
        """Per-sentence evidence, from a cache-only client when `faith_cache_only` is set.

        It is stored with the summary for display, and the unsupported sentences it finds go into the repair prompt as
        one more item. Severity does not count them, so they never decide which draft is kept.
        """
        if not self.faithfulness:
            return None
        client = self.client
        if self.faith_cache_only:
            with self._lock:
                if self._faith_client is None:
                    self._faith_client = make_client(cache_only=True, model=self.client.model)
                client = self._faith_client
        return check_evidence(client, excerpt, body, sources, source_lang if source_lang in ("de", "fr", "it") else "de", lang)

    def _write(self, lang: str, rec: dict, sk: dict, row: pd.Series, gold: str | None) -> None:
        text = as_str(row["full_text"])
        valid = consideration_numbers(text)
        allowed = skeleton_numbers(sk)
        ctx = sk["context"]
        suva = bool(sk["suva"])
        header = rec[f"header_{lang}"]
        codes = sk["outcome"]["consequences"]
        closing = outcome_sentence(lang, sk["outcome"]["result"], codes, ctx)
        closing_info = {"codes": codes, "roles": {"appellant": ctx["appellant"], "respondent": ctx["respondent"]}}
        shots = select_few_shot(few_shot_query(row, sk), lang, self.refs, exclude=rec["docket"], titles=self._titles, k=self.shots)
        rec["few_shot_ids"][lang] = [s.docket for s in shots]
        examples = [s.original() for s in shots]
        faith_excerpt = build_excerpt(text, FAITH_BUDGET)
        corpus = self.corpus() if self.corpus_check else None
        sources = self.sources(rec["docket"], text) if self.faithfulness else None
        at_issue = at_issue_facts(text, sk)

        def finish(raw: str) -> tuple[str, dict]:
            cleaned = clean_summary(raw, header)
            marked_body, _ = strip_outcome(cleaned, lang)  # with the point markers, for the compression call
            if lang == "fr":
                cleaned, leaks = insert_refs_counted(cleaned, sk)  # (consid. X) from the point markers, before any other check
            else:
                cleaned, leaks = strip_markers(cleaned)
                cleaned, residual = normalise_refs(cleaned, "de")
                leaks += residual
            body, stated = strip_outcome(cleaned, lang)
            body, n = apply_replacements(body, lang, suva)
            body, n2 = fix_agreement(body, lang, ctx.get("gender"))
            body, n3 = fix_gender(body, lang, ctx.get("gender"))
            final = f"{body}\n\n{closing}"
            ev = self._evidence(faith_excerpt, body, sources, lang, str(row["language_detected"]))
            chk = check_summary(final, lang, valid, gold, text, allowed, examples, suva, corpus, ev["claims"] if ev else None, body,
                                closing_info, ctx.get("gender"), leaks)
            chk["unverified_sentences"] = len(ev["unverified"]) if ev else 0
            chk["evidence"] = ev["records"] if ev else None
            chk.update(model_outcome_class=stated, model_outcome_match=(stated == gold) if stated and gold else None,
                       replacements=n + n2 + n3, body=body, marked_body=marked_body)
            return final, chk

        def adopt(call_msgs, draft: str, chk: dict, flag: str) -> tuple[str, dict]:
            """One follow-up call. The result replaces the draft only under `accept_repair`; failures keep the draft."""
            try:
                raw2, _ = _fit(self.client, call_msgs, self.s2_budget, S2_TOKENS)
                final2, chk2 = finish(raw2)
            except Exception as exc:
                rec["flags"].append(f"{lang}:{flag}_failed:{str(exc)[:80]}")
                return draft, chk
            lost = lost_facts(chk["body"], chk2["body"], text, at_issue)
            if accept_repair(chk, chk2, lang, lost):
                rec["flags"].append(f"{lang}:{flag}")
                chk2["draft_flags"], chk2["draft_claims"] = chk["draft_flags"], chk["draft_claims"]
                return final2, chk2
            rec["flags"].append(f"{lang}:{flag}_rejected" + (f":lost_{len(lost)}" if lost else ""))
            return draft, chk

        def writer_msgs(b: int) -> list[dict]:
            return build_writer_messages(lang, sk, build_excerpt(text, b), shots)

        raw, _ = _fit(self.client, writer_msgs, self.s2_budget, S2_TOKENS)
        final, chk = finish(raw)
        chk["draft_flags"] = list(chk["flags"])
        chk["draft_claims"] = len(chk["unsupported_claims"] or [])
        fix = repair_instruction(lang, chk, gold)
        if fix:
            final, chk = adopt(lambda b: writer_msgs(b) + [{"role": "assistant", "content": raw}, {"role": "user", "content": fix}], final, chk, "repaired")
        lo, hi = WORDS_TARGET[lang]
        if lang == "fr" and chk["words"] > hi and self.compress:
            final, chk = adopt(lambda b: compression_messages(chk["marked_body"] if lang == "fr" else chk["body"], sk, len(closing.split())), final, chk, "compressed")
        rec[f"summary_{lang}"] = final
        rec["flags"] += chk.pop("flags")
        rec["checks"][lang] = chk

    def summarize(self, docket: str) -> dict:
        """One output record for `docket`. Failures are recorded in `flags`, never raised."""
        row = self._rows[docket]
        text = as_str(row["full_text"])
        gold = gold_outcome(text)
        rec = {"docket": docket, "header_de": format_header(docket, row["decision_date"], "de"),
               "header_fr": format_header(docket, row["decision_date"], "fr"), "summary_de": None, "summary_fr": None,
               "skeleton": None, "few_shot_ids": {"de": [], "fr": []}, "flags": [], "checks": {},
               "gold_outcome": gold, "dataset_outcome": as_str(row["outcome"]) or None,
               "source_lang": row["language_detected"], "model": self.client.model}
        try:
            sk, flags = build_skeleton(self.client, row, self.s1_budget)
        except Exception as exc:
            rec["flags"].append(f"skeleton_failed:{str(exc)[:200]}")
            return rec
        rec["skeleton"], rec["flags"] = sk, flags
        for lang in ("de", "fr"):
            try:
                self._write(lang, rec, sk, row, gold)
            except Exception as exc:
                rec["flags"].append(f"{lang}:write_failed:{str(exc)[:200]}")
        if len(rec["checks"]) == 2 and not set(rec["checks"]["de"]["refs"]) <= set(rec["checks"]["fr"]["refs"]):
            rec["flags"].append("de_cites_ref_missing_in_fr")
        return rec


def compression_messages(body: str, skeleton: dict, closing_words: int) -> list[dict]:
    """FR compression call: shorten a draft to about 200 words in all, keeping every fact and every point marker.

    `body` is the draft with its point markers (`[P2]`), which code turns into `(consid. X)` after the call, so the
    refs are never lost in compression. The insured's gender is stated so the shorter text keeps the agreement.
    """
    target = max(COMPRESS_TO - closing_words, 100)
    gender = _GENDER["fr"].get((skeleton.get("context") or {}).get("gender"), "")
    user = (
        f"Raccourcis ce résumé d'arrêt du Tribunal fédéral à environ {target} mots (au plus {target + 10}). Il compte aujourd'hui "
        f"{len(body.split())} mots, il faut donc en supprimer plus d'un quart. Procède ainsi : paragraphe des faits réduit à deux ou trois "
        "phrases (50 mots), paragraphe de la règle de droit 50 mots, paragraphes d'application 80 mots au total ; supprime des phrases "
        "entières et les détails secondaires (dates, noms propres, montants accessoires) plutôt que de reformuler. Garde les faits décisifs, "
        "tous les montants en jeu et la date de la décision attaquée, et les termes du glossaire. Garde chaque marqueur de point tel quel "
        "([P1], [P2], ...) à la fin de la phrase qu'il concerne, supprime le marqueur d'une phrase supprimée, n'écris jamais toi-même de "
        f"renvoi « (consid. ...) ». {gender} Le résultat ne doit pas compter moins de {WORDS_TARGET['fr'][0]} mots. N'ajoute aucun fait, "
        "aucun nom, aucun montant qui ne figure pas dans le résumé ou le squelette. N'écris pas de phrase sur l'issue. Réponds en français, "
        "uniquement avec le texte raccourci.\n\n"
        f"Squelette (JSON, anglais):\n{json.dumps(writer_skeleton(skeleton), ensure_ascii=False, indent=1)}\n\nRésumé à raccourcir:\n{body}"
    )
    return [{"role": "user", "content": user}]


def summarize_docket(docket: str, client: LLMClient | None = None, df: pd.DataFrame | None = None,
                     refs: dict[str, Reference] | None = None, **kw) -> dict:
    """Summarise one docket (e.g. `8C_613/2025`) in DE and FR. Loads the dataset and references if not given."""
    df = load_dataset() if df is None else df
    refs = load_references() if refs is None else refs
    client = client or make_client()
    return Summarizer(client, df, refs, **kw).summarize(docket)


def summarize_many(dockets: list[str], s: Summarizer, workers: int = 4) -> list[dict]:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(s.summarize, dockets))


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def top_dockets(path: Path, n: int) -> list[str]:
    t = pd.read_parquet(path).sort_values("rank")
    return t["docket"].head(n).tolist()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--docket", help="e.g. 8C_613/2025")
    g.add_argument("--from-relevance", type=Path, help="relevance parquet, use with --top")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", type=Path, help="output JSONL, default outputs/summaries_*.jsonl")
    ap.add_argument("--model")
    ap.add_argument("--shots", type=int, default=3, choices=(2, 3))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if a.docket:
        dockets, tag = [a.docket], a.docket.replace("/", "_")
    else:
        dockets, tag = top_dockets(a.from_relevance, a.top), f"{a.from_relevance.stem.removeprefix('relevance_')}_top{a.top}"
    out = a.out or OUTPUTS / f"summaries_{tag}.jsonl"
    df = load_dataset()
    missing = [d for d in dockets if d not in set(df["docket_number"])]
    if missing:
        raise SystemExit(f"dockets not in dataset: {missing}")
    with make_client(a.model, concurrency=a.workers * 2) as client:
        recs = summarize_many(dockets, Summarizer(client, df, load_references(), shots=a.shots), a.workers)
        log.info("llm stats: %s", client.stats)
    write_jsonl(recs, out)
    for r in recs:
        log.info("%s flags=%s", r["docket"], r["flags"])
    print(f"wrote {len(recs)} records to {out}")


if __name__ == "__main__":
    main()
