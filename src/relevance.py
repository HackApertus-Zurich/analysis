"""Suva relevance filter for Swiss Federal Supreme Court judgements.

Cascade:
1. Rules gate (`gate`): cheap, high-recall prefilter, plus a weighted `rule_score` used as
   baseline ranking and tie-break.
2. LLM judge (`LLMClient`, `build_messages`, `parse_judgement`): Apertus via the Keera
   OpenAI-compatible gateway rates each gated judgement on five criteria (1-5) with a short German
   reason. `llm_score` (0-100) is a fixed weighted sum of the ratings, see `CRITERIA`.

Labels are positive-unlabeled: Suva-selected judgements are positives, everything else is
unlabeled. Positives are split into dev and test (`split_positives`) so that few-shot anchors
and rubric tuning never touch the test set.
"""
from __future__ import annotations

import hashlib
import html
import json
import logging
import math
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

log = logging.getLogger("relevance")

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset" / "bger_2025-07_2026-06.parquet"
JUDGEMENTS = ROOT / "judgements"
XLSX = JUDGEMENTS / "BG_Urteile_2025_Q4_2026_Q1.xlsx"
CACHE_DIR = ROOT / ".cache" / "llm"
OUTPUTS = ROOT / "outputs"

LABELED_FROM, LABELED_TO = "2025-07-01", "2026-03-31"
TARGET_SOURCE = "bger_list"

GATEWAY_URL = "https://gateway.keera.ch/api/v1"
MODEL = "apertus-v1-5-70b"  # "apertus-v1-5-8b" for fast dev runs
MAX_CHARS = 14000  # cap on judgement text sent to the LLM
MAX_TOKENS = 800
# Rubric criteria rated 1-5 by the model, with fixed a priori weights. The weighted sum
# sum(w * (rating - 1) / 4), clipped to 0..1 and times 100, is `llm_score`. A negative weight
# marks a penalty criterion. Weights are not fitted on any labels.
CRITERIA = {
    "uvg_kern": 0.30,        # core UVG/accident insurance issue
    "uebertragbar": 0.20,    # transferable principle for accident insurance
    "praejudiz": 0.25,       # precedent, novelty, clarification of case law
    "praxis": 0.25,          # practical impact on Suva case handling
    "nur_formell": -0.30,    # procedural only or purely factual, low value
}
CATEGORIES = ("uvg_core", "transferable_principle", "procedural", "low")

# ----------------------------------------------------------------------------- data loading


def load_dataset(path: Path = DATASET) -> pd.DataFrame:
    """Load the parquet and keep one row per judgement (`duplicate_of IS NULL`)."""
    df = pd.read_parquet(path)
    return df[df["duplicate_of"].isna()].reset_index(drop=True)


_DOCKET = re.compile(r"(\d[A-Z])_(\d+)/(\d{4})")
_BARE_DOCKET = re.compile(r"\b(\d{1,4})/(\d{4})\s+vom\s+(\d{1,2})\.?\s*([^\W\d_]+)\s+(\d{4})", re.I)
_FILE_DOCKET = re.compile(r"Export_(\d[A-Z])_(\d+)_(\d{4})")
_MONTHS = {
    **{m: i for i, m in enumerate(
        "januar februar märz april mai juni juli august september oktober november dezember".split(), 1)},
    **{m: i for i, m in enumerate(
        "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split(), 1)},
    **{m: i for i, m in enumerate(
        "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre".split(), 1)},
}


def parse_docket(text: str) -> str | None:
    """Extract a full docket like `8C_531/2025` from a spreadsheet cell, or None."""
    m = _DOCKET.search(text)
    return f"{m[1]}_{m[2]}/{m[3]}" if m else None


def parse_bare_docket(text: str) -> tuple[str, str, str] | None:
    """Parse `... 458/2025 vom 18. November 2025` into (number, year, ISO decision date), or None."""
    m = _BARE_DOCKET.search(text)
    month = _MONTHS.get(m[4].lower()) if m else None
    if not m or not month:
        return None
    try:
        d = date(int(m[5]), month, int(m[3]))
    except ValueError:
        return None
    return m[1], m[2], d.isoformat()


def resolve_bare_docket(text: str, df: pd.DataFrame) -> str | None:
    """Resolve `N/YYYY vom <date>` to a full docket by matching the date against `decision_date`.

    All divisions in `df` are searched. A unique match is logged and returned, anything else
    returns None.
    """
    parsed = parse_bare_docket(text)
    if parsed is None:
        return None
    num, year, iso = parsed
    hit = df[df["docket_number"].str.endswith(f"_{num}/{year}") & (df["decision_date"] == iso)]
    cands = sorted(set(hit["docket_number"]))
    if len(cands) == 1:
        log.info("inferred docket %s for %r (decision date %s)", cands[0], text, iso)
        return cands[0]
    log.warning("cannot resolve bare docket %r: %d candidates %s", text, len(cands), cands)
    return None


def docket_from_filename(name: str) -> str | None:
    """`Export_8C_176_2025 3.html` -> `8C_176/2025`."""
    m = _FILE_DOCKET.search(name)
    return f"{m[1]}_{m[2]}/{m[3]}" if m else None


def load_xlsx_entries(df: pd.DataFrame) -> dict[str, str]:
    """Spreadsheet dockets mapped to Suva's quarter label (`2025Q4`).

    Unresolvable entries and dockets missing from `df` are dropped with a warning.
    """
    x = pd.read_excel(XLSX)
    known = set(df["docket_number"])
    out: dict[str, str] = {}
    for cell, quarter in zip(x["Urteilsnummer / Titel"].astype(str), x["Jahr / Quartal"].astype(str)):
        d = parse_docket(cell) or resolve_bare_docket(cell, df)
        if d is None:
            log.warning("dropping unparseable spreadsheet entry: %r", cell)
        elif d not in known:
            log.warning("spreadsheet docket not in dataset, dropped: %s", d)
        else:
            out[d] = quarter.replace(" ", "")
    return out


def load_positive_dockets(df: pd.DataFrame) -> set[str]:
    """Union of spreadsheet dockets and summary-file dockets, restricted to dockets in `df`.

    Entries that parse to nothing, or that are not in `df`, are dropped with a warning.
    """
    found = set(load_xlsx_entries(df))
    for f in sorted(JUDGEMENTS.glob("Export_*.html")):
        d = docket_from_filename(f.name)
        if d is None:
            log.warning("dropping unparseable summary file: %s", f.name)
        else:
            found.add(d)
    known = set(df["docket_number"])
    for d in sorted(found - known):
        log.warning("positive docket not in dataset, dropped: %s", d)
    return found & known


def html_to_text(raw: str) -> str:
    raw = re.sub(r"<(script|style).*?</\1>", "", raw, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw))).strip()


def load_summaries() -> dict[str, str]:
    """Suva's German summaries by docket, from the `Export_*.html` files."""
    out = {}
    for f in sorted(JUDGEMENTS.glob("Export_*.html")):
        d = docket_from_filename(f.name)
        txt = html_to_text(f.read_text(encoding="utf-8", errors="ignore"))
        m = re.search(r"Text DE (.*?)(?: Text FR | Text IT | Link zum Urteil|$)", txt)
        if d and m:
            out[d] = m[1].strip()
    return out


def labeled_window(df: pd.DataFrame) -> pd.DataFrame:
    """Rows decided 2025-07-01..2026-03-31, the window with labels."""
    return df[(df["decision_date"] >= LABELED_FROM) & (df["decision_date"] <= LABELED_TO)].copy()


def target_window(df: pd.DataFrame) -> pd.DataFrame:
    """Rows the court published 2026-04-01..2026-06-30, the deliverable window."""
    return df[df["publication_date_source"] == TARGET_SOURCE].copy()


def _s(v) -> str:
    """String value, with None and NaN mapped to the empty string."""
    return v if isinstance(v, str) else ""


def area_class(legal_area: str | None) -> str:
    """Classify a DE/FR/IT legal_area label as accident, disability, social or other."""
    a = _s(legal_area).lower()
    if re.search(r"unfallversicherung|assurance-accidents|infortuni", a):
        return "accident"
    if re.search(r"invalidenversicherung|assurance-invalidit|invalidit", a):
        return "disability"
    if re.search(
        r"versicherung|assurance|assicurazione|vorsorge|prévoyance|previdenza|ergänzungsleistung"
        r"|prestations? complémentaires?|prestazion|sicherheit|sécurité|sicurezza|erwerbsersatz"
        r"|indennità per perdita|familienzulagen|allocation familiale",
        a,
    ):
        return "social"
    return "other"


def split_positives(
    df: pd.DataFrame, positives: set[str], seed: int = 42, dev_frac: float = 0.5
) -> tuple[set[str], set[str]]:
    """Split labeled-window positives into (dev, test), stratified by accident vs other area."""
    rng = np.random.default_rng(seed)
    pos = df[df["docket_number"].isin(positives)].copy()
    pos["_stratum"] = pos["legal_area"].map(area_class).eq("accident")
    dev: set[str] = set()
    test: set[str] = set()
    for _, grp in pos.groupby("_stratum"):
        dockets = sorted(grp["docket_number"])
        rng.shuffle(dockets)
        n_dev = int(round(len(dockets) * dev_frac))
        dev.update(dockets[:n_dev])
        test.update(dockets[n_dev:])
    return dev, test


# ----------------------------------------------------------------------------- rules gate

SUVA_RE = re.compile(
    r"\bSuva\b|\bSUVA\b|Unfallversicherungsanstalt|Caisse nationale suisse d.assurance"
    r"|Istituto nazionale svizzero di assicurazione contro gli infortuni"
)
UVG_RE = re.compile(r"\bUVG\b|\bLAA\b|\bLAINF\b|\bUVV\b|\bOLAA\b")
TITLE_RE = re.compile(
    r"\bSuva\b|\bSUVA\b|\bCNA\b|Unfall|accident|infortun|\bUVG\b|\bLAA\b|Taggeld|indemnit[ée]s? journali"
    r"|Integrit|\bBU\b|\bNBU\b|Berufskrankheit|maladie professionnelle|malattia professionale",
    re.I,
)
TOPIC_TERMS = (
    "Integritätsentschädigung", "indemnité pour atteinte à l'intégrité", "Fallabschluss",
    "Kausalzusammenhang", "natürliche Kausalität", "adäquate Kausalität", "Invaliditätsgrad",
    "Einkommensvergleich", "Taggeld", "versicherter Verdienst", "Hilflosenentschädigung",
    "Abklärungsbericht", "Rückfall", "Spätfolgen", "Berufskrankheit", "unfallähnliche Körperschädigung",
    "Rentenrevision", "Schleudertrauma", "Beweiswert", "Gutachten",
)
_AREA_RANK = {"other": 0, "social": 1, "disability": 2, "accident": 3}


def area_evidence(row: pd.Series) -> tuple[str, str]:
    """Best area class for a row and where it came from (`legal_area`, `title` or `none`).

    `legal_area` is null on most target-window rows, but the title names the area on most rows
    ("Unfallversicherung (...)", "Assurance-invalidité (...)"). The class is the stronger of the
    two, so a null `legal_area` gives the same evidence as an identical row that has it. The
    `legal_area` column itself is never modified.
    """
    from_area = area_class(row.get("legal_area"))
    from_title = area_class(_s(row.get("title")))
    if _AREA_RANK[from_area] >= _AREA_RANK[from_title]:
        return from_area, "legal_area" if from_area != "other" else "none"
    return from_title, "title"


def gate_reason(row: pd.Series) -> str | None:
    """Return the first gate rule the row satisfies, or None when the row is gated out.

    Every rule works on fields present on all rows (title, full_text). `legal_area` only adds
    evidence when present. There is no docket-prefix rule: 8C/9C alone adds hundreds of
    unemployment, AHV and tax rows and no positive. 8F/9F revision dockets are treated like
    any other docket, so a revision request is gated only when its title or text shows
    accident or disability insurance.
    """
    cls, src = area_evidence(row)
    if cls in ("accident", "disability"):
        return f"{src}:{cls}"
    if TITLE_RE.search(_s(row.get("title"))):
        return "title_keyword"
    text = _s(row.get("full_text"))
    if SUVA_RE.search(text):
        return "text_suva"
    if UVG_RE.search(text):
        return "text_uvg"
    return None


def gate(df: pd.DataFrame) -> pd.DataFrame:
    """Add `gate_reason` (None when gated out) and boolean `gated` columns."""
    out = df.copy()
    out["gate_reason"] = out.apply(gate_reason, axis=1)
    out["gated"] = out["gate_reason"].notna()
    return out


def _suva_hits(text: str) -> int:
    return len(SUVA_RE.findall(text))


def blank_legal_area(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of `df` with `legal_area` nulled on every row, for robustness validation."""
    return df.assign(legal_area=None)


def _n_bge(cited: str | None) -> int:
    try:
        return sum(1 for c in json.loads(cited or "[]") if str(c).startswith("BGE"))
    except (ValueError, TypeError):
        return 0


def rule_score_row(row: pd.Series) -> float:
    """Weighted feature score in 0..100. Higher means more likely Suva relevant."""
    s = {"accident": 35, "disability": 20, "social": 8}.get(area_evidence(row)[0], 0)
    text = _s(row.get("full_text"))
    s += 20 if _suva_hits(text[:2500]) else (8 if _suva_hits(text) else 0)
    s += 6 if UVG_RE.search(text) else 0
    s += min(2 * sum(t.lower() in text.lower() for t in TOPIC_TERMS), 10)
    s += 12 if row.get("marked_for_publication") is True else 0
    s += {"approved": 8, "partial_approval": 8, "dismissed": 0, "moot": -8, "inadmissible": -15}.get(
        row.get("outcome"), 0
    )
    s += min(_n_bge(row.get("cited_decisions")), 10) * 0.8
    s += 7 * min(len(text) / 30000, 1.0)
    return float(min(max(s, 0), 100))


def add_rule_score(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["rule_score"] = out.apply(rule_score_row, axis=1)
    return out


def rule_reason(row: pd.Series) -> str:
    """Short German reason for rows without an LLM verdict (gated out or unscored)."""
    if not row.get("gated", True):
        return (
            f"Durch den Regelfilter ausgeschlossen: Titel «{_s(row.get('title')).strip(' ,') or 'unbekannt'}», "
            "keine Hinweise auf Suva, UVG, Unfall- oder Invalidenversicherung."
        )
    return f"Nur Regelbewertung ({row.get('gate_reason')}), Regelscore {row.get('rule_score', 0):.0f}."


# ----------------------------------------------------------------------------- truncation


_ERW = re.compile(r"\n\s*(Erwägungen?|Considérant|Considerandi?|Erwägung)\b|\n\s*(1\.|1\s)\s", re.I)


def truncate_text(text: str, cap: int = MAX_CHARS, head_frac: float = 0.2, tail_frac: float = 0.2) -> str:
    """Shrink a judgement to at most about `cap` characters.

    Keeps the head (court, parties, Gegenstand), a window from the start of the Erwägungen,
    and the tail (Dispositiv, costs, signatures). Gaps are marked with `[...]`.
    """
    if len(text) <= cap:
        return text
    head_n, tail_n = int(cap * head_frac), int(cap * tail_frac)
    mid_n = cap - head_n - tail_n
    head, tail = text[:head_n], text[-tail_n:]
    m = _ERW.search(text, head_n)
    start = m.start() if m and m.start() < len(text) - tail_n - mid_n else head_n
    start = max(start, head_n)
    end = min(start + mid_n, len(text) - tail_n)
    mid = text[start:end]
    parts = [head]
    if start > head_n:
        parts.append("[...]")
    parts.append(mid)
    if end < len(text) - tail_n:
        parts.append("[...]")
    parts.append(tail)
    return "\n".join(parts)


# ----------------------------------------------------------------------------- prompt

RUBRIC = """Du bist Rechtsexperte bei der Suva, der Schweizer Unfallversicherungsanstalt. Du beurteilst \
Urteile des Schweizerischen Bundesgerichts (Deutsch, Französisch, Italienisch) darauf, wie relevant sie für \
die Suva-Rechtsabteilung sind, die jedes Quartal die wichtigsten Urteile auswählt und zusammenfasst.

Bewerte das Urteil auf fünf Kriterien, jeweils mit einer ganzen Zahl von 1 (trifft nicht zu) bis 5 (trifft voll zu):
- uvg_kern: Kernfrage des UVG (Unfallversicherung): Kausalität (natürlich, adäquat), Unfallbegriff, \
unfallähnliche Körperschädigungen, Berufskrankheiten, Fallabschluss, Taggeld, Integritätsentschädigung, \
Invalidenrente, Einkommensvergleich und Invaliditätsgrad, versicherter Verdienst, Rückfälle und Spätfolgen, \
Unterstellung unter die Suva (UVV), Regress, Leistungskürzung, Revision und Wiedererwägung.
- uebertragbar: Der Entscheid enthält einen Grundsatz aus IV, KV, BVG, ALV oder dem ATSG, der auch in der \
Unfallversicherung gilt: Beweiswert medizinischer Gutachten und Berichte, Abklärungsberichte, Hilflosigkeit, \
Invalideneinkommen und Tabellenlöhne, Zumutbarkeit, Mitwirkungspflicht, Verfahrensrecht (Art. 43, 44, 56, 61 ATSG), \
Rechtsverzögerung.
- praejudiz: Neuigkeitswert: Präzisierung oder Änderung der Rechtsprechung, vorgesehene Publikation in der \
amtlichen Sammlung (BGE), erstmalige Beantwortung einer Rechtsfrage, Auslegung von revidiertem Recht.
- praxis: Praktische Auswirkung auf die Fallbearbeitung der Suva: Der Entscheid ändert, wie die Suva Fälle \
prüft, begründet oder abschliesst, oder betrifft eine häufige Fallkonstellation.
- nur_formell: Negativkriterium. 5 bedeutet: reines Prozess- oder Formalurteil (Nichteintreten, \
Fristversäumnis, Kostenentscheid), reine Sachverhaltswürdigung oder Willkürrüge ohne Rechtsfrage, summarische \
Erledigung nach Art. 109 BGG, oder Streitigkeit ohne Bezug zur Sozialversicherung (Straf-, Steuer-, \
Ausländerrecht usw.). 1 bedeutet: materielle Rechtsfrage im Zentrum.

Nutze die ganze Skala. Ein Urteil mit klarem UVG-Kern ist nicht automatisch präjudiziell, und ein IV-Urteil \
kann einen übertragbaren Grundsatz enthalten. Begründe zuerst kurz, bewerte danach.

Antworte ausschliesslich mit einem JSON-Objekt in genau dieser Reihenfolge, ohne Text davor oder danach:
{"legal_question": "<ein Satz>", "reason_de": "<2-3 Sätze auf Deutsch, begründen die Bewertungen>", \
"uvg_kern": <1-5>, "uebertragbar": <1-5>, "praejudiz": <1-5>, "praxis": <1-5>, "nur_formell": <1-5>, \
"category": "uvg_core" | "transferable_principle" | "procedural" | "low", "suva_party": <true|false>}
category ist die Hauptkategorie des Urteils. suva_party ist true, wenn die Suva Partei des Verfahrens ist. \
Die Begründung ist immer auf Deutsch, auch bei französischen oder italienischen Urteilen."""


def build_anchors(
    df: pd.DataFrame, summaries: dict[str, str], dev: set[str], positives: set[str], seed: int = 7
) -> str:
    """Few-shot anchor block: 3 dev positives with Suva's own summary, 2 likely low-value rows.

    Only dev positives are used, so test metrics stay clean.
    """
    rng = np.random.default_rng(seed)
    lines = ["Beispiele von Urteilen, die die Suva ausgewählt hat (Hinweis auf Relevanz):"]
    cand = df[df["docket_number"].isin(dev & set(summaries))].copy()
    cand["_acc"] = cand["legal_area"].map(area_class).eq("accident")
    picks = []
    for acc in (True, False):
        sub = cand[cand["_acc"] == acc].sort_values("docket_number")
        if len(sub):
            picks.append(sub.iloc[int(rng.integers(len(sub)))])
    rest = cand[~cand["docket_number"].isin([p["docket_number"] for p in picks])]
    marked = rest[rest["marked_for_publication"] == True]  # noqa: E712
    pool = marked if len(marked) else rest
    if len(pool):
        picks.append(pool.sort_values("docket_number").iloc[0])
    for p in picks:
        summ = summaries[p["docket_number"]][:450]
        lines.append(f"- {p['docket_number']} ({_s(p['legal_area']) or p['title']}): {summ} -> Bewertung: positive Kriterien überwiegend 4-5, nur_formell 1-2.")
    low = df[
        (~df["docket_number"].isin(positives))
        & (df["outcome"] == "inadmissible")
        & df["legal_area"].map(area_class).isin(["accident", "disability"])
        & (df["text_length"] < 7000)
    ].sort_values("docket_number")
    if len(low):
        for i in rng.choice(len(low), size=min(2, len(low)), replace=False):
            r = low.iloc[int(i)]
            lines.append(
                f"- {r['docket_number']} ({_s(r['legal_area']) or r['title']}): Nichteintreten, kurzes Urteil ohne Rechtsfrage "
                "-> Bewertung: positive Kriterien 1-2, nur_formell 4-5."
            )
    return "\n".join(lines)


def build_messages(row: pd.Series, anchors: str = "", max_chars: int = MAX_CHARS) -> list[dict]:
    """Chat messages for one judgement: rubric (+ anchors) as system, truncated judgement as user."""
    system = RUBRIC + ("\n\n" + anchors if anchors else "")
    area = _s(row.get("legal_area")).strip()
    mk = row.get("marked_for_publication")
    marked = None if mk is None or (isinstance(mk, float) and math.isnan(mk)) else _as_bool(mk)
    meta = (
        f"Aktenzeichen: {row.get('docket_number')}\nAbteilung: {row.get('chamber')}\n"
        + (f"Rechtsgebiet: {area}\n" if area else "")
        + f"Titel: {row.get('title')}\nAusgang: {_s(row.get('outcome')) or 'unbekannt'}\n"
        + (f"Für BGE vorgesehen: {'ja' if marked else 'nein'}\n" if marked is not None else "")
    )
    user = meta + "\nUrteilstext:\n" + truncate_text(_s(row.get("full_text")), max_chars)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ----------------------------------------------------------------------------- parsing


def _as_bool(v, default: bool = False) -> bool:
    """Strict boolean parsing: `"false"`, `"nein"`, `"0"` are False, unlike `bool("false")`."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return bool(v)
    if isinstance(v, str):
        t = v.strip().lower()
        if t in ("true", "yes", "ja", "oui", "si", "sì", "1"):
            return True
        if t in ("false", "no", "nein", "non", "0", ""):
            return False
    return default


def weighted_score(ratings: dict[str, float]) -> float:
    """Fixed weighted sum of the 1-5 ratings, scaled to 0..100 (see `CRITERIA`)."""
    total = sum(w * (ratings[k] - 1) / 4 for k, w in CRITERIA.items())
    return round(100 * min(max(total, 0.0), 1.0), 1)


def parse_judgement(raw: str) -> dict | None:
    """Parse and validate the model output. Returns None when it is not a usable verdict.

    All five criteria must be numeric. Ratings are clamped to 1..5 and `score` is computed
    from them, the model never states a score itself.
    """
    if not raw:
        return None
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m[0], strict=False)
        ratings = {k: float(obj[k]) for k in CRITERIA}
    except (ValueError, KeyError, TypeError):
        return None
    if any(math.isnan(v) for v in ratings.values()):
        return None
    ratings = {k: min(max(v, 1.0), 5.0) for k, v in ratings.items()}
    cat = obj.get("category")
    return {
        "score": weighted_score(ratings),
        **{f"r_{k}": v for k, v in ratings.items()},
        "category": cat if cat in CATEGORIES else "low",
        "legal_question": str(obj.get("legal_question", "")).strip(),
        "reason_de": str(obj.get("reason_de", "")).strip(),
        "suva_party": _as_bool(obj.get("suva_party", False)),
    }


# ----------------------------------------------------------------------------- LLM client


def cache_key(model: str, messages: list[dict], max_tokens: int = MAX_TOKENS) -> str:
    payload = json.dumps([model, max_tokens, messages], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class LLMClient:
    """OpenAI-compatible Chat Completions client with disk cache, retry and concurrency.

    `transport(payload) -> (status, headers, body_dict)` is injectable so tests need no network.
    Without a custom transport one `httpx.Client` is shared by all threads of the run, close it
    with `close()` or use the client as a context manager.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = MODEL,
        base_url: str = GATEWAY_URL,
        cache_dir: Path = CACHE_DIR,
        concurrency: int = 16,
        max_retries: int = 6,
        timeout: float = 180.0,
        transport: Callable[[dict], tuple[int, dict, dict]] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.timeout = timeout
        self._transport = transport or self._http_transport
        self._sleep = sleep
        self._http = None
        self.stats = {"cache_hits": 0, "calls": 0, "retries": 0, "failures": 0}
        self.last_rate_limit: dict[str, str] = {}
        self.rate_limit_seen: dict[str, dict] = {}
        self._lock = threading.Lock()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None

    def _http_transport(self, payload: dict) -> tuple[int, dict, dict]:
        import httpx

        with self._lock:
            if self._http is None:
                self._http = httpx.Client(
                    timeout=self.timeout, limits=httpx.Limits(max_connections=self.concurrency + 4)
                )
            http = self._http
        r = http.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        try:
            body = r.json()
        except ValueError:
            body = {}
        return r.status_code, dict(r.headers), body

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def _record_rate_limit(self, headers: dict) -> None:
        rl = {k: v for k, v in headers.items() if k.lower().startswith("x-ratelimit")}
        if not rl:
            return
        log.info("rate limit: %s", rl)
        with self._lock:
            self.last_rate_limit = rl
            for k, v in rl.items():
                e = self.rate_limit_seen.setdefault(k.lower(), {"last": v, "min": None, "max": None})
                e["last"] = v
                try:
                    f = float(v)
                except ValueError:
                    continue
                e["min"] = f if e["min"] is None else min(e["min"], f)
                e["max"] = f if e["max"] is None else max(e["max"], f)

    def _write_cache(self, path: Path, content: str) -> None:
        """Atomic write: a crash or parallel reader never sees a partial file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps({"content": content}, ensure_ascii=False))
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def complete(self, messages: list[dict], max_tokens: int = MAX_TOKENS) -> str:
        """Return the assistant text for `messages`, from cache when available."""
        key = cache_key(self.model, messages, max_tokens)
        path = self._cache_path(key)
        if path.exists():
            try:
                content = json.loads(path.read_text())["content"]
            except (ValueError, KeyError, OSError):
                log.warning("unreadable cache entry %s, refetching", path.name)
            else:
                with self._lock:
                    self.stats["cache_hits"] += 1
                return content
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                status, headers, body = self._transport(payload)
            except Exception as exc:  # timeouts, connection errors
                status, headers, body = 599, {}, {"error": str(exc)}
            self._record_rate_limit(headers)
            content = None
            if status == 200:
                try:
                    content = body["choices"][0]["message"]["content"] or ""
                except (KeyError, IndexError, TypeError):
                    status = 598  # 200 without choices is a transient gateway fault
            if content is not None:
                self._write_cache(path, content)
                with self._lock:
                    self.stats["calls"] += 1
                return content
            retryable = status == 429 or status >= 500
            if not retryable or attempt == self.max_retries:
                raise RuntimeError(f"LLM call failed: HTTP {status} {str(body)[:200]}")
            with self._lock:
                self.stats["retries"] += 1
            wait = delay
            ra = headers.get("Retry-After") or headers.get("retry-after")
            if ra and str(ra).replace(".", "", 1).isdigit():
                wait = max(wait, float(ra))
            self._sleep(wait * random.uniform(0.75, 1.25))
            delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")

    def rate_limit_summary(self) -> dict[str, dict]:
        """Last, min and max value per `X-RateLimit-*` header seen during the run (empty if none)."""
        return dict(self.rate_limit_seen)

    def judge(self, messages: list[dict]) -> dict:
        """Score one judgement. One repair retry on unparseable output. Never raises."""
        try:
            raw = self.complete(messages)
            res = parse_judgement(raw)
            if res is None:
                repair = messages + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": "Deine Antwort war kein gültiges JSON. Gib nur das JSON-Objekt mit den "
                        "Feldern legal_question, reason_de, uvg_kern, uebertragbar, praejudiz, praxis, "
                        "nur_formell, category, suva_party zurück.",
                    },
                ]
                res = parse_judgement(self.complete(repair))
            if res is None:
                raise ValueError("unparseable output after repair")
            res["llm_error"] = None
            return res
        except Exception as exc:
            with self._lock:
                self.stats["failures"] += 1
            return {"score": float("nan"), "category": None, "legal_question": None, "reason_de": None,
                    "suva_party": None, "llm_error": str(exc)[:300]}

    def judge_many(self, rows: pd.DataFrame, anchors: str = "", max_chars: int = MAX_CHARS) -> pd.DataFrame:
        """Judge every row concurrently. Returns a frame indexed like `rows`."""
        msgs = [build_messages(r, anchors, max_chars) for _, r in rows.iterrows()]
        with ThreadPoolExecutor(max_workers=self.concurrency) as ex:
            results = list(ex.map(self.judge, msgs))
        res = pd.DataFrame(results, index=rows.index)
        ren = {"score": "llm_score", "category": "llm_category", "legal_question": "llm_legal_question",
               "reason_de": "llm_reason_de", "suva_party": "llm_suva_party"}
        ren.update({f"r_{k}": f"llm_r_{k}" for k in CRITERIA})
        return res.rename(columns=ren)


def load_api_key() -> str | None:
    """`KEERA_API_KEY` from the environment or the repo `.env`, or None."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    return os.environ.get("KEERA_API_KEY") or None


# ----------------------------------------------------------------------------- ranking and metrics


def rank(df: pd.DataFrame) -> pd.DataFrame:
    """Final ranking: gated rows first, LLM score desc, rule score as tie-break.

    Rows with no LLM verdict rank after scored gated rows (by rule score), gated-out rows last.
    The frame must have `gated` and `rule_score`; `llm_score` is optional.
    """
    out = df.copy()
    if "llm_score" not in out:
        out["llm_score"] = np.nan
    out["has_llm"] = out["llm_score"].notna() & out["gated"]
    out["final_score"] = np.where(out["gated"], out["llm_score"], 0.0)
    out = out.sort_values(
        ["gated", "has_llm", "final_score", "rule_score"], ascending=False, na_position="last", kind="stable"
    )
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def rank_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline ranking by rule score alone, gated-out rows last."""
    out = df.sort_values(["gated", "rule_score"], ascending=False, kind="stable").copy()
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def recall_at_k(labels: list[bool] | np.ndarray, k: int) -> float:
    """Fraction of all positives found in the first k entries of a ranked label list."""
    labels = np.asarray(labels, dtype=bool)
    total = labels.sum()
    return float(labels[:k].sum() / total) if total else float("nan")


def average_precision(labels: list[bool] | np.ndarray) -> float:
    """Average precision of a ranked label list."""
    labels = np.asarray(labels, dtype=bool)
    total = labels.sum()
    if not total:
        return float("nan")
    hits = np.cumsum(labels)
    return float((hits[labels] / (np.nonzero(labels)[0] + 1)).sum() / total)


def evaluate(
    ranked: pd.DataFrame, positives: set[str], keep_positives: set[str] | None = None,
    ks: tuple[int, ...] = (10, 30, 50, 100),
) -> dict:
    """Metrics for a ranked frame. With `keep_positives`, other positives are removed from the
    ranking first (used for dev/test evaluation, negatives are shared)."""
    r = ranked
    if keep_positives is not None:
        drop = positives - keep_positives
        r = r[~r["docket_number"].isin(drop)]
    labels = r["docket_number"].isin(positives if keep_positives is None else keep_positives).to_numpy()
    out = {f"recall@{k}": recall_at_k(labels, k) for k in ks}
    out["AP"] = average_precision(labels)
    out["n_pos"] = int(labels.sum())
    return out


def gate_recall(df: pd.DataFrame, positives: set[str]) -> dict:
    """Gate size and recall on positives."""
    is_pos = df["docket_number"].isin(positives)
    return {
        "rows": len(df), "gated": int(df["gated"].sum()), "positives": int(is_pos.sum()),
        "positives_kept": int((is_pos & df["gated"]).sum()),
        "recall": float((is_pos & df["gated"]).sum() / max(is_pos.sum(), 1)),
    }


# ----------------------------------------------------------------------------- windows and buckets

TOP_K = 30  # Suva experts score our top 30 per 3-month window


def add_buckets(df: pd.DataFrame, suva_q: dict[str, str] | None = None, positives: set[str] | None = None) -> pd.DataFrame:
    """Add `decision_quarter` (`2025Q4`), `decision_month` (`2025-10`) and `suva_quarter`.

    `suva_quarter` is the spreadsheet quarter for positives listed there. Other rows get their
    decision quarter when it is one of the spreadsheet quarters. Positives not in the
    spreadsheet get NaN, so they drop out of that view instead of counting as negatives.
    """
    out = df.copy()
    dt = pd.to_datetime(out["decision_date"])
    out["decision_quarter"] = dt.dt.to_period("Q").astype(str)
    out["decision_month"] = dt.dt.strftime("%Y-%m")
    if suva_q is not None:
        sq = out["docket_number"].map(suva_q)
        in_view = out["decision_quarter"].isin(set(suva_q.values()))
        is_pos = out["docket_number"].isin(positives or set())
        out["suva_quarter"] = sq.where(sq.notna(), out["decision_quarter"].where(in_view & ~is_pos))
    return out


# ----------------------------------------------------------------------------- per-window top-k metrics


def bucket_table(
    df: pd.DataFrame, rank_fn: Callable[[pd.DataFrame], pd.DataFrame], positives: set[str], bucket: str,
    keep_positives: set[str] | None = None, k: int = TOP_K,
) -> pd.DataFrame:
    """Per-bucket ranking metrics, ranking within each bucket (rows with a NaN bucket are skipped).

    Columns: n_pos, hits@k, P@k, recall@k, R-precision, AP. With `keep_positives`, other
    positives are removed first (dev/test evaluation, negatives are shared).
    """
    pos = positives if keep_positives is None else keep_positives
    rows = {}
    for b, g in df.dropna(subset=[bucket]).groupby(bucket):
        r = rank_fn(g)
        if keep_positives is not None:
            r = r[~r["docket_number"].isin(positives - keep_positives)]
        lab = r["docket_number"].isin(pos).to_numpy()
        n = int(lab.sum())
        hits = int(lab[:k].sum())
        rows[b] = {
            "n_pos": n, f"hits@{k}": hits, f"P@{k}": hits / min(k, len(lab)),
            f"recall@{k}": hits / n if n else float("nan"),
            "R-prec": float(lab[:n].sum() / n) if n else float("nan"), "AP": average_precision(lab),
        }
    t = pd.DataFrame(rows).T
    t.index.name = bucket
    return t


# ----------------------------------------------------------------------------- triage

TARGET_RECALL = 0.98     # dev recall of relevant + review, sets t_low
TARGET_PRECISION = 0.6   # dev precision of the relevant band, sets t_high (lower bound: PU labels)
BANDS = ("relevant", "review", "not_relevant")


def _band_frame(df: pd.DataFrame, positives: set[str], keep: set[str] | None) -> tuple[pd.DataFrame, set[str]]:
    """Rows to evaluate on. With `keep`, positives outside it are dropped (negatives are shared)."""
    if keep is None:
        return df, positives
    return df[~df["docket_number"].isin(positives - keep)], keep


def choose_thresholds(
    df: pd.DataFrame, dev: set[str], test: set[str],
    target_recall: float = TARGET_RECALL, target_precision: float = TARGET_PRECISION,
) -> dict:
    """Pick `t_low` and `t_high` from dev positives only.

    `t_low` is the highest threshold at which the share of dev positives that are not auto-rejected
    (gated and score >= t_low, or gated without a verdict) stays at `target_recall` or above.
    `t_high` is the lowest threshold >= t_low at which dev precision in the relevant band reaches
    `target_precision`, or None when no threshold does. Test positives are removed from the frame,
    precision is a lower bound because unlabeled rows may be relevant.
    """
    g = df[df["gated"] & ~df["docket_number"].isin(test)]
    is_dev = g["docket_number"].isin(dev)
    sc = g["llm_score"]
    n_dev = int(df["docket_number"].isin(dev).sum())
    cands = sorted(set(sc.dropna()))
    t_low = None
    for t in reversed(cands):
        kept = int((is_dev & (sc.isna() | (sc >= t))).sum())
        if kept / max(n_dev, 1) >= target_recall:
            t_low = t
            break
    t_high = None
    if t_low is not None:
        for t in [c for c in cands if c >= t_low]:
            band = sc >= t
            if band.sum() and (is_dev & band).sum() / band.sum() >= target_precision:
                t_high = t
                break
    best_p = max(((is_dev & (sc >= t)).sum() / max((sc >= t).sum(), 1) for t in cands), default=float("nan"))
    return {"t_low": t_low, "t_high": t_high, "target_recall": target_recall,
            "target_precision": target_precision, "n_dev": n_dev, "best_attainable_precision": float(best_p)}


def assign_triage(df: pd.DataFrame, t_low: float | None, t_high: float | None) -> pd.DataFrame:
    """Add `triage` (relevant, review, not_relevant) and `triage_reason`.

    Gated-out rows are not_relevant with the rule reason. Gated rows with an LLM score are split at
    `t_high` and `t_low`. Gated rows without a verdict (error, unparsed, LLM stage skipped) go to
    review. A None `t_high` means no row is auto-relevant, a None `t_low` sends everything gated
    to review.
    """
    out = df.copy()
    score = out["llm_score"] if "llm_score" in out else pd.Series(np.nan, index=out.index)
    hi = np.inf if t_high is None else t_high
    lo = -np.inf if t_low is None else t_low
    tri = np.select(
        [~out["gated"], score.isna(), score >= hi, score >= lo],
        ["not_relevant", "review", "relevant", "review"], default="not_relevant",
    )
    out["triage"] = tri
    reason = out["llm_reason_de"] if "llm_reason_de" in out else pd.Series(None, index=out.index, dtype=object)
    out["triage_reason"] = np.where(
        ~out["gated"], out.apply(rule_reason, axis=1),
        np.where(score.isna(), "Kein LLM-Urteil, zur Prüfung: " + out.apply(rule_reason, axis=1), reason.fillna("")),
    )
    return out


def triage_metrics(
    df: pd.DataFrame, positives: set[str], keep: set[str] | None = None, by: str | None = None,
) -> pd.DataFrame:
    """Triage metrics overall (row `all`) and per value of `by`.

    Columns: n_pos, missed (positives in not_relevant), gate_miss, llm_miss, miss_rate,
    recall_relevant, recall_rel+rev, rows, relevant_rows, review_rows, review_pct,
    relevant_precision (lower bound, labels are positive-unlabeled).
    """
    d, pos = _band_frame(df, positives, keep)

    def one(g: pd.DataFrame) -> dict:
        p = g["docket_number"].isin(pos)
        band = g["triage"]
        n = int(p.sum())
        rel, rev = band == "relevant", band == "review"
        gate_miss = int((p & ~g["gated"]).sum())
        miss = int((p & (band == "not_relevant")).sum())
        return {
            "n_pos": n, "missed": miss, "gate_miss": gate_miss, "llm_miss": miss - gate_miss,
            "miss_rate": miss / n if n else float("nan"),
            "recall_relevant": int((p & rel).sum()) / n if n else float("nan"),
            "recall_rel+rev": int((p & (rel | rev)).sum()) / n if n else float("nan"),
            "rows": len(g), "relevant_rows": int(rel.sum()), "review_rows": int(rev.sum()),
            "review_pct": 100 * rev.mean() if len(g) else float("nan"),
            "relevant_precision": int((p & rel).sum()) / rel.sum() if rel.sum() else float("nan"),
        }

    rows = {"all": one(d)}
    if by:
        for b, g in d.dropna(subset=[by]).groupby(by):
            rows[str(b)] = one(g)
    return pd.DataFrame(rows).T


def missed_positives(df: pd.DataFrame, positives: set[str]) -> pd.DataFrame:
    """Positives that triage auto-rejects, split by stage (`gate` or `llm`), worst score first."""
    m = df[df["docket_number"].isin(positives) & (df["triage"] == "not_relevant")].copy()
    m["stage"] = np.where(m["gated"], "llm", "gate")
    cols = [c for c in ("docket_number", "stage", "gate_reason", "llm_score", "title", "triage_reason") if c in m]
    return m[cols].sort_values(["stage", "llm_score"], na_position="first")


def tradeoff(
    df: pd.DataFrame, positives: set[str], t_values: list[float], t_high: float | None,
    keep: set[str] | None = None,
) -> pd.DataFrame:
    """Review load against miss rate as `t_low` varies, with `t_high` fixed."""
    rows = []
    for t in t_values:
        m = triage_metrics(assign_triage(df, t, t_high), positives, keep).loc["all"]
        rows.append({"t_low": t, "review_rows": int(m["review_rows"]), "review_pct": m["review_pct"],
                     "kept_rows": int(m["review_rows"] + m["relevant_rows"]),
                     "missed": int(m["missed"]), "miss_rate": m["miss_rate"], "llm_miss": int(m["llm_miss"])})
    return pd.DataFrame(rows)


def tie_stats(scores: pd.Series, top: int = 100) -> dict:
    """Distinct values and tie sizes of a score column (NaN ignored).

    `top_tied_share` is the share of the first `top` rows (by score) whose score equals that of a
    neighbour, so their order is decided by the tie-break.
    """
    s = scores.dropna().sort_values(ascending=False)
    vc = s.value_counts()
    t = s.head(top)
    tied = (t == t.shift(1)) | (t == t.shift(-1))
    return {"rows": len(s), "distinct": int(vc.size), "largest_tie": int(vc.max()) if len(vc) else 0,
            "rows_in_ties_pct": float(100 * (vc[vc > 1].sum() / len(s))) if len(s) else float("nan"),
            f"top{top}_tied_share": float(tied.mean()) if len(t) else float("nan")}
