"""Suva's human reference summaries (`judgements/Export_*.html`) and few-shot selection."""
from __future__ import annotations

import html
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from common.data import docket_from_filename
from common.paths import JUDGEMENTS
from summarize.glossary import canonicalise

_ART = re.compile(r"\bart\.?\s*(\d+[a-z]?)[^.;()]{0,25}?\b(ATSG|LPGA|UVG|LAA|UVV|OLAA|IVG|LAI|BGG|LTF|BVG|LPP|KVG|LAMal|VVG)\b", re.I)
_ABBR_DE = {"LPGA": "ATSG", "LAA": "UVG", "OLAA": "UVV", "LAI": "IVG", "LTF": "BGG", "LPP": "BVG", "LAMAL": "KVG"}


MIN_EXAMPLE_WORDS = 40  # shorter references are stubs: kept in the eval set, never used as few-shot examples


@dataclass(frozen=True)
class Reference:
    docket: str
    file: str
    header: str
    de: str
    fr: str
    author: str
    link: str
    orig_lang: str  # "de" (DE or IT source) or "fr"

    def original(self) -> str:
        return self.fr if self.orig_lang == "fr" else self.de

    def side(self, lang: str) -> str:
        return self.fr if lang == "fr" else self.de


def _lines(raw: str) -> str:
    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", raw, flags=re.S)
    raw = re.sub(r"<br\s*/?>|</div>|</li>", "\n", raw)
    raw = re.sub(r"</p>|</h\d>", "\n\n", raw)
    t = html.unescape(re.sub(r"<[^>]+>", "", raw))
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n\n", t).strip()


def _dedupe_header(line: str) -> str:
    """Exports repeat the header twice without a separator."""
    n = len(line)
    for i in range(n // 2 - 2, n // 2 + 3):
        if i > 0 and line[:i] == line[i:]:
            return line[:i]
    return line


def parse_reference(raw: str, filename: str) -> Reference | None:
    """Parse one export file. None if the DE/FR sections are missing."""
    t = _lines(raw)
    m = re.search(r"Text DE(.*?)Text FR(.*?)Link zum Urteil(.*?)Autor(.*)", t, re.S)
    docket = docket_from_filename(filename)
    if not m or not docket:
        return None
    header = _dedupe_header(t.split("Text DE")[0].strip().split("\n")[0].strip())
    link = re.search(r"href=[\"']([^\"']+)[\"']", raw[raw.find("Link zum Urteil"):])
    author = m[4].strip().split("\n\n")[0].strip()
    return Reference(
        docket=docket,
        file=filename,
        header=header,
        de=m[1].strip(),
        fr=m[2].strip(),
        author=author,
        link=html.unescape(link[1]) if link else "",
        orig_lang="fr" if header.startswith("Arrêt") else "de",
    )


def load_references(directory: Path = JUDGEMENTS) -> dict[str, Reference]:
    out = {}
    for f in sorted(Path(directory).glob("Export_*.html")):
        ref = parse_reference(f.read_text(encoding="utf-8", errors="replace"), f.name)
        if ref:
            out[ref.docket] = ref
    return out


# ----------------------------------------------------------------------------- few-shot selection


def tokens(text: str) -> list[str]:
    """Lexical tokens after DE canonicalisation, plus `ATSG25`-style statute tokens (weighted by repetition)."""
    text = canonicalise(text)
    toks = re.findall(r"[^\W\d_]{4,}", text.lower())
    for num, abbr in _ART.findall(text):
        a = abbr.upper()
        toks += [f"{_ABBR_DE.get(a, a)}{num}".lower()] * 3
    return toks


def tfidf_rank(query: str, docs: dict[str, str]) -> list[tuple[str, float]]:
    """Doc ids ranked by TF-IDF cosine similarity to `query`, best first. Ties break on id."""
    bags = {k: Counter(tokens(v)) for k, v in docs.items()}
    n = len(bags)
    df = Counter(t for b in bags.values() for t in b)
    idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}

    def vec(bag: Counter) -> dict[str, float]:
        v = {t: (1 + math.log(c)) * idf.get(t, 1.0) for t, c in bag.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    q = vec(Counter(tokens(query)))
    scored = [(k, sum(w * vec(b).get(t, 0.0) for t, w in q.items())) for k, b in bags.items()]
    return sorted(scored, key=lambda p: (-p[1], p[0]))


def select_few_shot(
    query: str, lang: str, refs: dict[str, Reference], exclude: str, titles: dict[str, str] | None = None, k: int = 3
) -> list[Reference]:
    """Top-k references written originally in `lang` (DE includes IT-source), never the judgement `exclude`
    and never a stub of fewer than `MIN_EXAMPLE_WORDS` words.

    `titles` maps docket to the dataset title, which is added to each reference text for matching.
    """
    titles = titles or {}
    pool = {d: r for d, r in refs.items() if r.orig_lang == lang and d != exclude and len(r.original().split()) >= MIN_EXAMPLE_WORDS}
    docs = {d: f"{titles.get(d, '')} {r.original()}" for d, r in pool.items()}
    return [pool[d] for d, _ in tfidf_rank(query, docs)[:k]]
