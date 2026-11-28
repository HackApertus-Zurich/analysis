"""DE/FR terminology glossary (`glossary.json`): prompt block, forbidden-form check, DE canonicalisation."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

GLOSSARY = Path(__file__).resolve().parent / "glossary.json"


@lru_cache(maxsize=1)
def load_glossary(path: Path = GLOSSARY) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def glossary_block(lang: str, glossary: dict | None = None) -> str:
    """Glossary lines for a prompt, target-language term first, then the other language, then forbidden forms."""
    g = glossary or load_glossary()
    other = "fr" if lang == "de" else "de"
    lines = []
    for t in g["terms"]:
        line = f"- {t[lang]} ({other.upper()}: {t[other]})"
        avoid = t.get(f"avoid_{lang}")
        if avoid:
            line += ("  NIE: " if lang == "de" else "  JAMAIS: ") + ", ".join(avoid)
        lines.append(line)
    abbr = [f"{a[lang]} ({other.upper()}: {a[other]})" for a in g["abbreviations"]]
    lines.append("- " + ("Abkürzungen: " if lang == "de" else "Abréviations : ") + "; ".join(abbr))
    return "\n".join(lines)


def check_forbidden(text: str, lang: str, glossary: dict | None = None) -> list[str]:
    """Forbidden-form hits in `text` as `matched text` strings, in order of appearance."""
    g = glossary or load_glossary()
    hits = []
    for rule in g["forbidden"][lang]:
        hits += [m.group(0) for m in re.finditer(rule["pattern"], text)]
    for t in g["terms"]:
        for bad in t.get(f"avoid_{lang}", []):
            if re.search(rf"\b{re.escape(bad)}\b", text) and bad not in hits:
                hits.append(bad)
    return hits


@lru_cache(maxsize=1)
def _fr_to_de() -> list[tuple[re.Pattern, str]]:
    g = load_glossary()
    pairs = [(t["fr"], t["de"]) for t in g["terms"]] + [(a["fr"], a["de"]) for a in g["abbreviations"]]
    pairs.sort(key=lambda p: -len(p[0]))
    return [(re.compile(rf"(?<!\w){re.escape(fr)}(?!\w)", re.I), de) for fr, de in pairs if fr.lower() != de.lower()]


def canonicalise(text: str) -> str:
    """Map French glossary terms and statute abbreviations to their German form, for cross-lingual lexical matching."""
    for pat, de in _fr_to_de():
        text = pat.sub(de, text)
    return text


# a number after "fr." is cents only if no unit or noun follows ("800 fr. 15 jours", "1'000 fr. 3 fois")
_NOT_CENTS = r"(?!\s*%)(?!\s*(?:jours?|mois|ans?|années?|semaines?|heures?|minutes?|fois|cas|salaires?|personnes?|enfants?|ménages?|mensualités?|Tage[n]?|Monate[n]?|Jahre[n]?|Wochen|Stunden|Mal|Personen|Löhne|Fälle[n]?|giorni|mesi|anni|volte)\b)"
_AMOUNT = re.compile(
    r"(?<![\d'.,\u2019])(?<!CHF )(?<!CHF\u00a0)(?P<int>\d{1,3}(?:['\u2019 \u00a0\u202f]\d{3})+|\d+)(?:\.(?P<dec>\d{2})(?!\d))?\s*fr\."
    rf"(?:(?P<dash>\s*-{{1,2}})|\s*(?P<cents>\d{{2}})(?![\d'\u2019]){_NOT_CENTS})?"
)


_FR_PREFIX = re.compile(r"(?<!\d )(?<!\d)(?<!CHF )\b(?:Fr|fr)\.\s*(?P<int>\d{1,3}(?:['\u2019]\d{3})+|\d+)(?:\.(?:(?P<dash>-{1,2})|(?P<dec>\d{2})(?!\d)))?")


def normalise_amounts(text: str) -> tuple[str, int]:
    """`16'751 fr. 65` to `CHF 16'751.65`, `1'234.50 fr.` to `CHF 1'234.50`, `1 234 fr. 50` to `CHF 1'234.50`, `3'000 fr.-` to `CHF 3'000.-`.

    One anchored pattern over the whole amount. Two digits after `fr.` are cents only when no unit or noun follows
    (`800 fr. 15 jours`, `1'000 fr. 3 fois` keep their meaning). An amount already written `CHF ...` is left alone.
    """
    def repl(m: re.Match) -> str:
        cents = m["dec"] or m["cents"]
        tail = f".{cents}" if cents else ".-" if m["dash"] else ""
        whole = re.sub(r"[\u2019 \u00a0\u202f]", "'", m["int"])
        return f"CHF {whole}{tail}"

    text, n1 = _AMOUNT.subn(repl, text)
    text, n2 = _FR_PREFIX.subn(lambda m: f"CHF {re.sub(chr(8217) + '| ', chr(39), m['int'])}{'.-' if m['dash'] else '.' + m['dec'] if m['dec'] else ''}", text)
    return text, n1 + n2


def apply_replacements(text: str, lang: str, suva: bool = True, glossary: dict | None = None) -> tuple[str, int]:
    """Deterministic fixes that never change case or gender (`replace` rules in glossary.json, plus amounts).

    Rules marked `"when": "suva"` apply only when the judgement concerns the Suva (`suva=True`): CNA and INSAI are
    other insurers' names otherwise. Gender- and case-changing errors (Einspruch, "die Erlass", "gute
    Glaubwürdigkeit") are not rewritten here, `check_forbidden` flags them and the repair call fixes them.
    """
    g = glossary or load_glossary()
    total = 0
    for rule in g["replace"][lang]:
        if rule.get("when") == "suva" and not suva:
            continue
        text, n = re.subn(rule["pattern"], rule["repl"], text)
        total += n
    text, n_st = replace_statutes(text, lang)
    total += n_st
    text, n = normalise_amounts(text)
    text, e = re.subn(r"\b(de |à |de l'|à l')?la ESS\b", lambda m: (m.group(1) or "").replace("l'", "") + "l'ESS", text)
    text, c = re.subn(r"\b(la Suva|l'assureur-accidents|die Suva) (?:et|und) \1\b", r"\1", text)
    return text, total + n + e + c


def fix_hint(hit: str, lang: str, glossary: dict | None = None) -> str:
    """`Einspruch` to `Einspruch (richtig: Einsprache)` for the repair message, or the bare hit."""
    g = glossary or load_glossary()
    for t in g["terms"]:
        if hit in t.get(f"avoid_{lang}", []):
            return f"{hit} (-> {t[lang]})"
    for rule in g["forbidden"][lang]:
        if rule.get("hint") and re.fullmatch(rule["pattern"], hit):
            return f"{hit} (-> {rule['hint']})"
    return hit


def fix_agreement(text: str, lang: str, gender: str | None = None) -> tuple[str, int]:
    """Fix the exact article and noun mismatches `Un assurée`, `Une assuré`, `l'assuré(e)`, `Eine Versicherter`, `Ein Versicherte`.

    `gender` (`f` or `m`) is the insured person's gender read from the judgement. Without it the noun's own ending
    decides which article is right. No other token is touched.
    """
    total = 0

    def sub(pat: str, repl, flags: int = 0) -> None:
        nonlocal total
        global_text = re.subn(pat, repl, text_box[0], flags=flags)
        text_box[0], n = global_text
        total += n

    text_box = [text]
    if lang == "fr":
        sub(r"\b(Un|Une|un|une) assurée?\b", lambda m: _fr_assure(m.group(1), m.group(0), gender))
        if gender in ("f", "m"):
            sub(r"\b([Ll]['’])assuré\(e\)", lambda m: m.group(1) + ("assurée" if gender == "f" else "assuré"))
            sub(r"\b([Ll]['’])assuré·e", lambda m: m.group(1) + ("assurée" if gender == "f" else "assuré"))
    else:
        sub(r"\b(Ein|Eine|ein|eine) Versicherte[rn]?\b", lambda m: _de_versicherte(m.group(1), m.group(0), gender))
    return text_box[0], total


def _fr_assure(article: str, whole: str, gender: str | None) -> str:
    noun_f = whole.rstrip().endswith("assurée")
    if noun_f == article.lower().startswith("une"):
        return whole  # article and noun agree
    female = (gender == "f") if gender in ("f", "m") else noun_f
    art = ("Une" if article[0].isupper() else "une") if female else ("Un" if article[0].isupper() else "un")
    return f"{art} {'assurée' if female else 'assuré'}"


def _de_versicherte(article: str, whole: str, gender: str | None) -> str:
    noun = whole.split()[-1]
    if (noun == "Versicherte") == article.lower().startswith("eine"):
        return whole  # article and noun agree
    female = (gender == "f") if gender in ("f", "m") else noun == "Versicherte"
    art = ("Eine" if article[0].isupper() else "eine") if female else ("Ein" if article[0].isupper() else "ein")
    if female:
        return f"{art} Versicherte"
    return f"{art} Versicherter"


_STATUTES = {"ATSG": "LPGA", "UVG": "LAA", "UVV": "OLAA", "IVG": "LAI", "BGG": "LTF", "BVG": "LPP", "KVG": "LAMal", "ELG": "LPC", "VVG": "LCA"}
_FR_ONLY = {"OPGA": "ATSV"}  # French abbreviations whose German form has no DE source in the table above
_TO_DE = {**{fr: de for de, fr in _STATUTES.items()}, **_FR_ONLY}
_STATUTE = re.compile(r"(?P<pre>\b(?:de l'|à l'|d'|l'|de |à ))?(?<![-\w])(?P<abbr>" + "|".join(_STATUTES) + r")\b(?![-\w])")
_STATUTE_DE = re.compile(r"(?<![-\w])(?P<abbr>" + "|".join(_TO_DE) + r")\b(?![-\w])")
_NAME_BEFORE = re.compile(r"(?:Ersatzkasse|Krankenkasse|Kommentar|Stiftung|Verband)\s+$")


def _quoted_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in re.finditer(r"«[^»]*»|\"[^\"]*\"|“[^”]*”", text)]


def replace_statutes(text: str, lang: str = "fr") -> tuple[str, int]:
    """Statute abbreviations of the other language to the text's language: FR text gets LPGA, LAA, LAI, ...; DE text ATSG, UVG, IVG, ...

    Left alone: text inside quotes, hyphen compounds (ATSG-Kommentar), proper names (Ersatzkasse UVG) and an
    abbreviation in parentheses that follows its twin (LPGA (ATSG)). In FR the elision is repaired: `l'IVG` gives
    `la LAI` (loi, feminine, consonant start) and `à l'UVV` gives `à l'OLAA` (ordonnance, vowel start). Doubles such as
    `LPGA/LPGA` or `LAA (LAA)` collapse.
    """
    quotes = _quoted_spans(text)
    count = 0
    to_de = lang == "de"
    pattern = _STATUTE_DE if to_de else _STATUTE

    def repl(m: re.Match) -> str:
        nonlocal count
        abbr = m["abbr"]
        target = _TO_DE[abbr] if to_de else _STATUTES[abbr]
        pos = m.start("abbr")
        if any(a <= pos < b for a, b in quotes) or _NAME_BEFORE.search(text[: m.start()]):
            return m.group(0)
        if text[max(0, pos - 1): pos] == "(" and text[max(0, pos - len(target) - 2): pos - 1].rstrip().endswith(target):
            return m.group(0)  # "LPGA (ATSG)": the other form is already there
        count += 1
        if to_de:
            return target
        pre = m["pre"] or ""
        if target.startswith("O"):  # OLAA: vowel sound, the article elides
            pre = {"l'": "l'", "de l'": "de l'", "à l'": "à l'", "d'": "de l'", "de ": "de l'", "à ": "à l'"}.get(pre, pre)
        elif pre.endswith("l'"):
            pre = pre[:-2] + "la "
        elif pre == "d'":
            pre = "de la "
        return pre + target

    out = pattern.sub(repl, text)
    twins = list(_TO_DE) if to_de else list(_STATUTES.values())
    if to_de:
        twins = list(_STATUTES)
    out = re.sub(r"\b(" + "|".join(twins) + r")\s*/\s*\1\b", r"\1", out)
    out = re.sub(r"\b(" + "|".join(twins) + r") \(\1\)", r"\1", out)
    return out, count


def fix_gender(text: str, lang: str, gender: str | None) -> tuple[str, int]:
    """Safe gender rewrites for the insured person when the judgement shows the gender (`f` or `m`).

    FR, female: `un assuré` to `une assurée`, `l'assuré` to `l'assurée` (also `de l'assuré`, `d'un assuré`) and `assuré(e)`
    to `assurée`. FR, male: `une assurée`, `l'assurée` back to `un assuré`, `l'assuré`, but never `la personne assurée`.
    DE: a sentence-initial `Der Versicherte` or `Ein Versicherter` becomes `Die Versicherte` or `Eine Versicherte` (and the
    reverse for a man); other cases are left for the flag. Participles and adjectives are not touched.
    """
    if gender not in ("f", "m"):
        return text, 0
    total = 0

    def sub(pat: str, repl, t: str) -> str:
        nonlocal total
        t, n = re.subn(pat, repl, t)
        total += n
        return t

    if lang == "fr":
        if gender == "f":
            text = sub(r"\b(Un|un|d'un|D'un) assuré\b(?!\()", lambda m: m.group(1).replace("Un", "Une").replace("un", "une") + " assurée", text)
            text = sub(r"\b([Ll]['’])assuré\b(?!\(|·)", lambda m: m.group(1) + "assurée", text)
            text = sub(r"\bassuré\(e\)|\bassuré·e", "assurée", text)
            text = sub(r"\b(était|est|a été|fut|sera|serait) assuré(?= (?:contre|auprès|par|pour|selon|à)\b)", r"\1 assurée", text)
        else:
            text = sub(r"\b(Une|une|d'une|D'une) assurée\b", lambda m: m.group(1).replace("Une", "Un").replace("une", "un") + " assuré", text)
            text = sub(r"(?<!personne )\b([Ll]['’])assurée\b", lambda m: m.group(1) + "assuré", text)
            text = sub(r"\bassuré\(e\)|\bassuré·e", "assuré", text)
            text = sub(r"\b(était|est|a été|fut|sera|serait) assurée(?= (?:contre|auprès|par|pour|selon|à)\b)", r"\1 assuré", text)
    else:
        start = r"(?:(?<=[.;!?] )|(?<=\n)|^)"
        if gender == "f":
            text = sub(start + r"Der Versicherte\b", "Die Versicherte", text)
            text = sub(start + r"Ein Versicherter\b", "Eine Versicherte", text)
        else:
            text = sub(start + r"Die Versicherte\b", "Der Versicherte", text)
            text = sub(start + r"Eine Versicherte\b", "Ein Versicherter", text)
    return text, total


_REF_TEXT = re.compile(r"\((?:consid|E\.|Erw)[^)]*\)|\b[Aa]rt\.?\s*\d+[a-z]?|\bal\.\s*\d+|\bAbs\.\s*\d+|\blit\.\s*\w|\b(?:ch|Ziff)\.\s*\d+|\bn(?:o|°)\s*\d+")


def canonical_numbers(text: str, min_digits: int = 2) -> set[str]:
    """Numbers of a text in one canonical spelling, without consideration refs and article numbers.

    Thousands separators go (`62'769`), a decimal comma becomes a point, and `.00`, `.-` and `.--` are dropped, so
    `CHF 80.00`, `80.-` and `80 fr.` are all `80`, while `CHF 80.50` stays `80.50`. Numbers with fewer than
    `min_digits` digits are ignored.
    """
    text = normalise_amounts(_REF_TEXT.sub(" ", text))[0].replace("\u2019", "'")
    out = set()
    for tok in re.findall(r"\d[\d'.,]*\d|\d", text):
        t = tok.replace("'", "")
        t = re.sub(r"[.,](?:-{1,2}|00)$", "", t)
        t = t.replace(",", ".") if re.fullmatch(r"\d+,\d{1,2}", t) else t.replace(",", "")
        t = re.sub(r"\.$", "", t)
        if len(re.sub(r"\D", "", t)) >= min_digits:
            out.add(t)
    return out
