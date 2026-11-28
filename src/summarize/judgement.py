"""Structure of a Federal Supreme Court judgement text: sections, consideration numbers, budgeted excerpt.

Context handling: the model gets an excerpt of at most about `budget` characters (about 3.3 characters per
token for DE/FR legal text, so the default 48,000 is about 15k tokens). Texts run up to 390k characters,
so the excerpt is built by priority:
1. Dispositiv (operative part), always kept: whole up to 4,000 characters, otherwise its head and tail.
2. Header (court, parties, Gegenstand), at most 1,500 characters.
3. Sachverhalt/Faits, at most 25% of the rest, head and tail kept.
4. Erwägungen/Considérants get everything left. If they do not fit they are split into top-level
   blocks (`1.`, `2.`, ...). Each block gets a share of the budget by water-filling, so short blocks
   stay whole and long ones keep their head and tail. The first block, usually admissibility and
   procedure, has half weight when there are three or more blocks.
Cuts are marked `[...]`. Consideration numbers are always validated against the full text, and only the
Erwägungen count, never the numbered items of the Dispositiv.
"""
from __future__ import annotations

import re

DISPOSITIV_CAP = 4000
HEADER_CAP = 1500
FACTS_SHARE = 0.25
FALLBACK_DISPOSITIV = 1500  # tail kept as Dispositiv when no operative-part marker is found

_FACTS = re.compile(r"^[ \t]*(Sachverhalt|Faits|Fatti)[ \t]*:?[ \t]*$", re.M)
_CONSID = re.compile(
    r"^[ \t]*(Erwägung(?:en)?|Considérants?[^\n]{0,30}|Ritenuto in fatto[^\n]{0,40}|Considerandi?[^\n]{0,30}|En droit|Diritto)[ \t]*:?[ \t]*$",
    re.M | re.I,
)
# Operative-part openers, any case: "Demnach erkennt das Bundesgericht:", "erkennt die Präsidentin:",
# "erkennt das präsidierende Mitglied,", "Das Bundesgericht erkennt:", "Demnach verfügt ...",
# "Par ces motifs, le Président prononce :", "Per questi motivi ...", "Ordonne".
_DISPO = re.compile(
    r"^[ \t]*(?:(?:Demnach\s+)?(?:[^\n:,.]{0,60}?\b)?(?:erkennt|verfügt|beschliesst|entscheidet|urteilt|stellt\s+[^\n:,.]{0,40}?fest)\b[^\n]{0,100}[:,][ \t]*"
    r"|Par\s+ces\s+motifs\b[^\n]*|Per\s+questi\s+motivi\b[^\n]*"
    r"|(?:le|la|il|les)\s[^\n]{0,100}\b(?:prononce|ordonne|arrête|pronuncia|decreta|prononcent)[ \t]*:?[ \t]*"
    r"|Ordonne\b[^\n]*|Il\s+(?:est|è)\s+ordonn[^\n]*)$",
    re.M | re.I,
)
_NUM_LINE = re.compile(r"^[ \t]*(\d{1,2}(?:\.\d{1,2}){1,4}|\d{1,2}(?=\.?[ \t]*$)|\d{1,2}(?=\.[ \t]))\.?(?:[ \t]|$)", re.M)
_TOP_BLOCK = re.compile(r"^[ \t]*(\d{1,2})\.[ \t]*$", re.M)


def find_dispositiv(text: str) -> int | None:
    """Start offset of the operative part: the last opener found, else None."""
    last = None
    for m in _DISPO.finditer(text):
        last = m
    return last.start() if last else None


def split_judgement(text: str) -> dict[str, str]:
    """Split into `header`, `facts`, `considerations`, `dispositiv`. Missing parts are empty strings.

    Without a recognisable Dispositiv opener the last 1,500 characters count as Dispositiv, so the operative
    part is never lost. Without a recognisable Erwägungen marker everything after the header is `considerations`.
    """
    start = find_dispositiv(text)
    if start is None:
        start = max(len(text) - FALLBACK_DISPOSITIV, len(text) // 2)
    body_end = start
    dispositiv = text[start:]
    c = _CONSID.search(text, 0, body_end)
    f = _FACTS.search(text, 0, c.start() if c else body_end)
    head_end = f.start() if f else (c.start() if c else min(HEADER_CAP, body_end))
    facts_end = c.start() if c else body_end
    return {
        "header": text[:head_end].strip(),
        "facts": text[f.end():facts_end].strip() if f and c else "",
        "considerations": text[c.end():body_end].strip() if c else text[head_end:body_end].strip(),
        "dispositiv": dispositiv.strip(),
    }


def consideration_numbers(text: str) -> set[str]:
    """Consideration numbers that start a line in the Erwägungen, e.g. `3`, `3.1`, `5.2.1`, `3.10`.

    Every prefix of a number counts as existing (`5.2.1` implies `5.2` and `5`). Lines such as `96 V 100`
    (a leading-case citation) and the numbered items of the Dispositiv do not count.
    """
    body = split_judgement(text)["considerations"]
    found = set()
    for m in _NUM_LINE.finditer(body):
        line_end = body.find("\n", m.end())
        rest = body[m.end(): line_end if line_end >= 0 else len(body)]
        if re.match(r"\s*[IVX]+\s+\d", rest):  # "96 V 100"
            continue
        parts = m[1].split(".")
        found.update(".".join(parts[: i + 1]) for i in range(len(parts)))
    return found


def _cut(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    head = int(cap * 0.7)
    return text[:head].rstrip() + "\n[...]\n" + text[len(text) - (cap - head):].lstrip()


def _water_fill(sizes: list[int], weights: list[float], budget: int) -> list[int]:
    """Per-item caps: items smaller than their weighted share stay whole, the rest share what is left."""
    caps = [0] * len(sizes)
    open_ = set(range(len(sizes)))
    left = budget
    while open_:
        total_w = sum(weights[i] for i in open_)
        small = [i for i in open_ if sizes[i] <= left * weights[i] / total_w]
        if not small:
            for i in open_:
                caps[i] = int(left * weights[i] / total_w)
            break
        for i in small:
            caps[i] = sizes[i]
            left -= sizes[i]
            open_.discard(i)
    return caps


def _fit_considerations(text: str, budget: int) -> str:
    if len(text) <= budget:
        return text
    starts = [m.start() for m in _TOP_BLOCK.finditer(text)]
    if len(starts) < 2:
        return _cut(text, budget)
    pre = _cut(text[: starts[0]], max(budget // 10, 0))
    blocks = [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]
    weights = [0.5 if i == 0 and len(blocks) >= 3 else 1.0 for i in range(len(blocks))]
    caps = _water_fill([len(b) for b in blocks], weights, max(budget - len(pre), 0))
    return (pre + "\n".join(_cut(b, c) if c else "[...]" for b, c in zip(blocks, caps))).strip()


def build_excerpt(text: str, budget: int = 48000) -> str:
    """Prioritised excerpt of a judgement of at most about `budget` characters, see module docstring."""
    if len(text) <= budget:
        return text
    s = split_judgement(text)
    dispo = _cut(s["dispositiv"], DISPOSITIV_CAP)
    header = _cut(s["header"], HEADER_CAP)
    rest = max(budget - len(dispo) - len(header) - 200, 0)
    facts_cap = int(rest * FACTS_SHARE)
    facts = _cut(s["facts"], facts_cap)
    cons = _fit_considerations(s["considerations"], rest - len(facts))
    parts = [("", header), ("Sachverhalt / Faits:", facts), ("Erwägungen / Considérants:", cons), ("Dispositiv:", dispo)]
    return "\n\n".join(f"{label}\n{body}".strip() for label, body in parts if body)
