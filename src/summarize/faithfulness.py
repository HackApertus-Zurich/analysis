"""Faithfulness check by evidence quoting.

One Apertus call gets the numbered sentences of a summary and an excerpt of the judgement. For each sentence it copies
the supporting passage from the judgement, verbatim and in the judgement's own language, or answers NONE, and says
whose words the passage is (the Federal Supreme Court, the lower court, a party, the insurer, an expert, the facts).
Code then checks every quote against the full judgement text with a fuzzy token match. The quote is in the source
language, so this works when the summary is in the other language. A sentence is unsupported if its quote is NONE or
cannot be found, and misattributed if it presents the lower court's or a party's words as the Federal Supreme Court's.
The code-built closing sentence and the header are never sent.
"""
from __future__ import annotations

import bisect
import json
import re
import unicodedata

from summarize.glossary import canonical_numbers
from summarize.judgement import split_judgement

FAITH_BUDGET = 40000  # judgement excerpt characters
FAITH_TOKENS = 1800
MATCH_RATIO = 0.9  # share of the quote's tokens that must occur in one window of the judgement
MIN_QUOTE_TOKENS = 3

FAITH_SYSTEM = """You are a strict fact checker. You get numbered sentences from a summary (German or French) of a Swiss Federal Supreme Court judgement, and an excerpt of that judgement (German, French or Italian).
For each sentence, find the passage of the judgement that supports it and copy that passage VERBATIM from the excerpt, in the judgement's own language, at most 40 words. Never translate, never paraphrase, never invent a passage. Do NOT copy the summary sentence itself: the passage is a different text, written by the court, that you find in the excerpt; look for the words of the judgement, in its Erwägungen / considérants for the court's reasoning.
A sentence is supported only if the passage you copy contains ALL its specifics: names, roles, numbers, dates, medical terms, and who decided or said what. If no passage supports the sentence, or only part of it, write NONE.
Also say whose words the passage is: "tf" (the Federal Supreme Court's own reasoning or decision), "cantonal" (the lower court's decision or reasoning as reported), "party" (a party's argument), "insurer" (the insurer's or administration's decision), "expert" (a medical or other expert report), "facts" (an account of the facts), or "none" if you wrote NONE.
Return only a JSON object: {"sentences": [{"n": 1, "quote": "verbatim passage or NONE", "voice": "tf"}]} with one entry per sentence."""

_SENT = re.compile(r"(?<!\b\d\.)(?<!\b\d\d\.)(?<=[.;!?])\s+(?=[A-ZÀ-ÝÄÖÜ«\[])")
_TF_REASONING = re.compile(
    r"^(?:Le Tribunal fédéral|Le TF|Das Bundesgericht|Das BGer|Il Tribunale federale)\b[^.]{0,80}?\b(considère|retient|juge|constate|estime|admet|relève|erwägt|hält|erachtet|stellt fest|kommt|schliesst|ritiene|considera)",
    re.I,
)
_NOT_TF = {"cantonal", "party", "insurer", "expert"}


def _numbers(text: str) -> set[str]:
    """Numbers of two or more digits in one canonical spelling (`CHF 80.00` is 80), see `glossary.canonical_numbers`."""
    return canonical_numbers(text)


def summary_sentences(body: str) -> list[str]:
    """Sentences of a summary body, in order."""
    out = []
    for para in body.split("\n\n"):
        out += [s.strip() for s in _SENT.split(para) if s.strip()]
    return out


_LANG_NAME = {"de": "GERMAN", "fr": "FRENCH", "it": "ITALIAN"}


def faithfulness_messages(excerpt: str, sentences: list[str], source_lang: str = "de", summary_lang: str = "de") -> list[dict]:
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, 1))
    note = ""
    if source_lang != summary_lang:
        note = (f"The summary is in {_LANG_NAME[summary_lang]} but the judgement is in {_LANG_NAME[source_lang]}. Every quote must be copied "
                f"word for word from the judgement excerpt, so it must be in {_LANG_NAME[source_lang]}. A quote in {_LANG_NAME[summary_lang]} is wrong.\n\n")
    user = f"{note}Summary sentences:\n{numbered}\n\n=====\nJudgement excerpt ({_LANG_NAME[source_lang]}):\n{excerpt}\n\nReturn the JSON object."
    return [{"role": "system", "content": FAITH_SYSTEM}, {"role": "user", "content": user}]


def parse_evidence(raw: str, n: int) -> dict[int, tuple[str, str]]:
    """`{sentence number: (quote, voice)}` from the checker's JSON. Raises ValueError if it is not the expected object."""
    s = re.sub(r"```(?:json)?", "", raw)
    i = s.find("{")
    if i < 0:
        raise ValueError("no JSON object")
    obj, _ = json.JSONDecoder(strict=False).raw_decode(s[i:])
    items = obj.get("sentences") if isinstance(obj, dict) else None
    if not isinstance(items, list):
        raise ValueError("missing 'sentences' list")
    out = {}
    for it in items:
        if isinstance(it, dict) and isinstance(it.get("n"), (int, float, str)):
            try:
                k = int(it["n"])
            except ValueError:
                continue
            out[k] = (str(it.get("quote", "")).strip(), str(it.get("voice", "none")).strip().lower())
    return out


def _tokens(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return re.findall(r"\w+", plain)


class Source:
    """A judgement text prepared for fuzzy quote matching."""

    def __init__(self, text: str):
        self.tokens = _tokens(text)
        self.index: dict[str, list[int]] = {}
        for i, t in enumerate(self.tokens):
            self.index.setdefault(t, []).append(i)

    def find(self, quote: str, ratio: float = MATCH_RATIO) -> bool:
        """True if at least `ratio` of the quote's tokens occur together in one window of the text."""
        q = _tokens(quote)
        if len(q) < MIN_QUOTE_TOKENS:
            return False
        need = {}
        for t in q:
            need[t] = need.get(t, 0) + 1
        present = [t for t in need if t in self.index]
        if sum(need[t] for t in present) < ratio * len(q):
            return False
        width = int(len(q) * 1.6) + 4
        rare = min(present, key=lambda t: len(self.index[t]))
        for pos in self.index[rare]:
            lo, hi = pos - width, pos + width
            hit = 0
            for t in present:
                p = self.index[t]
                hit += min(need[t], bisect.bisect_right(p, hi) - bisect.bisect_left(p, lo))
            if hit >= ratio * len(q):
                return True
        return False


class Sources:
    """The full judgement and its two sections, prepared once per judgement."""

    def __init__(self, text: str):
        sec = split_judgement(text)
        self.full = Source(text)
        self.numbers = _numbers(text)
        self.facts = Source(sec["facts"]) if sec["facts"] else None
        self.considerations = Source(sec["considerations"]) if sec["considerations"] else None


ECHO_RATIO = 0.85  # a quote this similar to the summary sentence is the model copying the sentence, not a passage


def _is_echo(quote: str, sentence: str) -> bool:
    q, s = _tokens(quote), _tokens(sentence)
    return bool(q) and sum(t in set(s) for t in q) / len(q) >= ECHO_RATIO and sum(t in set(q) for t in s) / max(len(s), 1) >= ECHO_RATIO


def evaluate_sentences(sentences: list[str], evidence: dict[int, tuple[str, str]], src: Sources) -> tuple[list[str], list[str], list[dict]]:
    """(claims, unverified sentences, one evidence record per sentence).

    Unsupported: no quote, `NONE`, or a quote that is not in the judgement. The 70B model often fails to find the passage
    and copies the summary sentence as its "quote"; such an echo proves nothing either way, so the sentence is `unverified`.
    Misattributed: a sentence that says the Federal Supreme Court considers something whose passage is the lower court's,
    a party's, the insurer's or an expert's words, or lies in the account of the facts and nowhere in the considerations.
    A number of the sentence that occurs nowhere in the judgement is a claim too. The records are for display only.
    """
    claims, unverified, records = [], [], []
    for i, sent in enumerate(sentences, 1):
        quote, voice = evidence.get(i, ("NONE", "none"))
        rec = {"sentence": sent, "quote": quote if quote.upper() != "NONE" else None, "voice": voice, "status": "supported"}
        records.append(rec)
        if quote.upper() == "NONE" or not quote:
            claims.append(sent)
            rec["status"] = "unsupported"
            continue
        if not src.full.find(quote):
            if _is_echo(quote, sent):
                unverified.append(sent)
                rec["status"] = "unverified"
            else:
                claims.append(sent)
                rec["status"] = "unsupported"
            continue
        missing = _numbers(sent) - _numbers(quote) - src.numbers
        if missing:  # a number of the sentence that occurs nowhere in the judgement
            claims.append(f"{sent} [number not in the judgement: {', '.join(sorted(missing))}]")
            rec["status"] = "unsupported"
            continue
        if _TF_REASONING.match(sent):
            in_facts = src.facts is not None and src.facts.find(quote) and not (src.considerations is not None and src.considerations.find(quote))
            if voice in _NOT_TF or in_facts:
                claims.append(f"{sent} [attribution: the passage is the words of: {voice}]")
                rec["status"] = "misattributed"
    return claims, unverified, records


def check_sentences(sentences: list[str], evidence: dict[int, tuple[str, str]], src: Sources) -> tuple[list[str], list[str]]:
    """(claims, unverified sentences), see `evaluate_sentences`."""
    claims, unverified, _ = evaluate_sentences(sentences, evidence, src)
    return claims, unverified


def check_evidence(client, excerpt: str, body: str, sources: Sources, source_lang: str = "de", summary_lang: str = "de") -> dict | None:
    """Per-sentence evidence of `body`: `{"claims": [...], "unverified": [...], "records": [...]}`, or None if the check could not run.

    None also covers a client that only reads the cache and has no answer for this text. The result is attached to
    the summary for display, and its unsupported sentences are one more item of the repair prompt. They are in no
    severity tier, so they never decide which draft is kept.
    """
    sentences = summary_sentences(body)
    if not sentences:
        return {"claims": [], "unverified": [], "records": []}
    msgs = faithfulness_messages(excerpt, sentences, source_lang, summary_lang)
    try:
        raw = client.complete(msgs, FAITH_TOKENS)
        try:
            evidence = parse_evidence(raw, len(sentences))
        except ValueError as exc:
            fix = {"role": "user", "content": f"Invalid ({exc}). Return only the JSON object {{\"sentences\": [...]}}."}
            evidence = parse_evidence(client.complete(msgs + [{"role": "assistant", "content": raw}, fix], FAITH_TOKENS), len(sentences))
    except Exception:
        return None
    claims, unverified, records = evaluate_sentences(sentences, evidence, sources)
    return {"claims": claims, "unverified": unverified, "records": records}


def unsupported_claims(client, excerpt: str, body: str, sources: Sources, source_lang: str = "de", summary_lang: str = "de") -> tuple[list[str], list[str]] | None:
    """(claims the judgement does not support, unverified sentences) of `body`, or None if the check could not run."""
    res = check_evidence(client, excerpt, body, sources, source_lang, summary_lang)
    return None if res is None else (res["claims"], res["unverified"])
