"""Leave-one-out evaluation of the summariser against Suva's human reference summaries.

For each reference judgement, DE and FR summaries are generated with that judgement excluded from the
few-shot pool (`select_few_shot` never returns the judged docket), then scored:
- deterministic, per language: word count against the language's target range (`checks.WORDS_TARGET`, DE short and
  principle-first, FR narrative) and against the reference side of the same language, consideration refs valid
  and inside the skeleton, forbidden-term hits, copied 8-grams from few-shot examples, language mixing, outcome match
  against the gold outcome read from the Dispositiv (the dataset's `outcome` column is wrong on many rows). The
  closing sentence is built by code, so `outcome_model_sentence_match` scores the sentence the model itself wrote (and
  code replaced). The `closing_*_ok` rates are a SMOKE check only (a keyword check that shares some logic with the
  parser); the regression that counts is `tests/summarize/test_closings_gold.py` with hand-read expectations. DE/FR ref consistency is not reported: DE cites no refs
- Apertus judge, 1 to 5 on five criteria, against the human reference. The reference is the side originally
  written in the judgement's language (the other side is often machine-translated), for both the DE and the FR
  summary. The judge also sees the judgement excerpt so it can check facts.

The judge is the same model that writes, so scores are optimistic. Use them to compare variants and to spot
failures, not as an absolute quality number.

    uv run src/summarize/eval_summaries.py                 # all 55 references
    uv run src/summarize/eval_summaries.py --limit 3 --no-judge
"""
from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__ in (None, ""):  # run as `uv run src/summarize/eval_summaries.py`: put src/ first so `summarize` is the package
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import numpy as np
import pandas as pd

from common.data import as_str, load_dataset
from common.llm import LLMClient, make_client
from common.paths import OUTPUTS
from summarize import summarize as S
from summarize.checks import WORDS_TARGET, cited_considerations
from summarize.glossary import check_forbidden
from summarize.judgement import build_excerpt
from summarize.outcome import verify_closing
from summarize.references import Reference, load_references

log = logging.getLogger("eval_summaries")

CRITERIA = ("factual_accuracy", "legal_precision", "key_holding_coverage", "terminology", "style_tone")
JUDGE_BUDGET = 20000
JUDGE_TOKENS = 500

JUDGE_SYSTEM = """You are a senior lawyer at Suva, the Swiss accident insurer, reviewing summaries of Federal Supreme Court judgements.
You get an excerpt of the judgement, the human reference summary written by a Suva lawyer, and a candidate summary. Rate the candidate against the human reference from 1 to 5 on each criterion:
- factual_accuracy: facts, amounts, parties, outcome and consideration references are correct and supported by the judgement
- legal_precision: legal rules and reasoning are stated precisely and correctly
- key_holding_coverage: the decisive holding of the judgement is covered, as in the reference
- terminology: correct Swiss social-insurance terms in the language of the candidate (e.g. Einsprache not Einspruch, E. not Erw., consid. in French)
- style_tone: same style as the reference (German: short, principle-first, regeste-like; French: facts, rule with consideration references, application, one-line outcome), plain text, neutral tone, native-sounding in its language
Scale: 5 = comparable to the human reference or better, 4 = minor flaws, 3 = acceptable but clearly weaker, 2 = serious flaws, 1 = unusable.
Return only a JSON object: {"factual_accuracy": n, "legal_precision": n, "key_holding_coverage": n, "terminology": n, "style_tone": n, "comment": "one sentence"}"""


def judge_messages(excerpt: str, reference: str, candidate: str, lang: str) -> list[dict]:
    lang_name = {"de": "German", "fr": "French"}[lang]
    user = (
        f"Judgement excerpt:\n{excerpt}\n\n=====\nHuman reference summary:\n{reference}\n\n=====\n"
        f"Candidate summary ({lang_name}):\n{candidate}\n\nRate the candidate. JSON only."
    )
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_judge(raw: str) -> dict:
    """Validated ratings dict (ints 1-5 per criterion plus `comment`). Raises ValueError otherwise."""
    obj = S.extract_json(raw)
    out = {}
    for c in CRITERIA:
        try:
            v = int(round(float(obj[c])))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"missing or non-numeric rating: {c}")
        if not 1 <= v <= 5:
            raise ValueError(f"rating out of range: {c}={v}")
        out[c] = v
    out["comment"] = str(obj.get("comment", ""))[:300]
    return out


def judge_summary(client: LLMClient, judgement_text: str, ref: Reference, candidate: str, lang: str) -> dict:
    """Judge one candidate. Never raises: failures return NaN ratings and `judge_error`."""
    msgs = judge_messages(build_excerpt(judgement_text, JUDGE_BUDGET), ref.original(), candidate, lang)
    try:
        raw = client.complete(msgs, JUDGE_TOKENS)
        try:
            return parse_judge(raw)
        except ValueError as exc:
            fix = {"role": "user", "content": f"Invalid ({exc}). Return only the JSON object with the five integer ratings 1-5 and a comment."}
            return parse_judge(client.complete(msgs + [{"role": "assistant", "content": raw}, fix], JUDGE_TOKENS))
    except Exception as exc:
        return {**{c: float("nan") for c in CRITERIA}, "comment": "", "judge_error": str(exc)[:200]}


def reference_stats(refs: dict[str, Reference], df: pd.DataFrame) -> pd.DataFrame:
    """One row per reference: source language, author, words and paragraphs per side, consideration refs cited."""
    rows = []
    for d, r in refs.items():
        hit = df[df["docket_number"] == d]
        rows.append({
            "docket": d, "orig_lang": r.orig_lang, "dataset_lang": hit["language_detected"].iloc[0] if len(hit) else None,
            "author": r.author, "words_de": len(r.de.split()), "words_fr": len(r.fr.split()),
            "paras_de": len(r.de.split("\n\n")), "paras_fr": len(r.fr.split("\n\n")),
            "refs_de": len(cited_considerations(r.de)), "refs_fr": len(cited_considerations(r.fr)),
            "same_refs": set(cited_considerations(r.de)) == set(cited_considerations(r.fr)),
        })
    return pd.DataFrame(rows)


_PROCESS_FLAGS = {"repaired", "repaired_rejected", "repaired_failed", "compressed", "compressed_rejected", "compressed_failed"}


def unresolved_types(rec: dict, lang: str) -> list[str]:
    """Types of the flags still on a final summary (`copied_from_example`, `word_count`, ...), process flags excluded."""
    out = []
    for f in rec["flags"]:
        parts = f.split(":")
        if parts[0] == lang and parts[1] not in _PROCESS_FLAGS:
            out.append(parts[1])
    return out


def deterministic_rows(rec: dict, ref: Reference, text: str | None = None) -> list[dict]:
    """One row per language with the deterministic metrics for a generated record.

    A boolean column is None where the metric does not apply (DE ref metrics when DE cites nothing, FR-only metrics
    on DE rows, claims when the faithfulness check did not run), so it drops out of the denominator.
    """
    rows = []
    for lang in ("de", "fr"):
        chk = rec["checks"].get(lang)
        ref_words = len(ref.side(lang).split())
        row = {"docket": rec["docket"], "lang": lang, "source_lang": rec["source_lang"], "ref_orig_lang": ref.orig_lang,
               "gold_outcome": rec["gold_outcome"], "dataset_outcome": rec["dataset_outcome"], "generated": chk is not None, "ref_words": ref_words,
               "ref_forbidden_hits": len(check_forbidden(ref.side(lang), lang))}
        if chk:
            cites = bool(chk["refs"])
            ver = verify_closing(text, rec[f"summary_{lang}"].rsplit("\n\n", 1)[-1]) if text else {}
            claims_known = chk["unsupported_claims"] is not None
            row.update({
                "words": chk["words"], "words_ratio": chk["words"] / ref_words if ref_words else np.nan,
                "words_in_range": WORDS_TARGET[lang][0] <= chk["words"] <= WORDS_TARGET[lang][1], "n_refs": len(chk["refs"]),
                "refs_valid": (not chk["invalid_refs"] and not chk["off_skeleton_refs"]) if (lang == "fr" or cites) else None,
                "cites_refs": cites if lang == "fr" else None,
                "missing_refs": bool(chk["missing_refs"]) if lang == "fr" else None,
                "copied": bool(chk["copied"]), "copied_draft": any("copied_from_example" in f for f in chk["draft_flags"]),
                "unsupported_claim": bool(chk["unsupported_claims"]) if claims_known else None,
                "unsupported_claim_draft": chk["draft_claims"] > 0 if claims_known else None,
                "evidence_checked": claims_known,
                "unverified_sentence": chk.get("unverified_sentences", 0) > 0 if claims_known else None,
                "outcome_stated": chk["model_outcome_class"] is not None, "outcome_model_sentence_match": chk["model_outcome_match"],
                "outcome_conflict": bool(chk["outcome_conflicts"]),
                "forbidden_hit": bool(chk["forbidden"]), "mixed_language": chk["mixed_language"] > 0,
                "unsupported_article": bool(chk["unsupported_articles"]), "suva_wrong": chk["suva_wrong"],
                "agreement_error": bool(chk["agreement"]),
                "closing_conflict": bool(chk["closing_conflicts"]), "marker_leak": chk.get("marker_leaks", 0) > 0,
                "german_word": bool(chk.get("german_words")), "invented_number": bool(chk.get("invented_numbers")),
                "closing_outcome_ok": ver.get("outcome"), "closing_consequences_ok": ver.get("consequences"), "closing_remand_ok": ver.get("remand"),
                "repaired": f"{lang}:repaired" in rec["flags"], "repair_rejected": f"{lang}:repaired_rejected" in rec["flags"],
                "compressed": f"{lang}:compressed" in rec["flags"],
                "unresolved": ",".join(unresolved_types(rec, lang)),
            })
        rows.append(row)
    return rows


RATES = ["words_in_range", "cites_refs", "refs_valid", "missing_refs", "forbidden_hit", "unsupported_article", "unsupported_claim_draft",
         "unsupported_claim", "unverified_sentence", "evidence_checked", "mixed_language", "suva_wrong", "agreement_error", "copied_draft", "copied", "outcome_stated",
         "outcome_model_sentence_match", "outcome_conflict", "closing_conflict", "marker_leak", "german_word", "invented_number", "closing_outcome_ok", "closing_consequences_ok", "closing_remand_ok",
         "repaired", "repair_rejected", "compressed"]


def _rate(s: pd.Series) -> tuple[float, int, int]:
    """(percent, k true, n applicable). None and NaN do not count in n."""
    s = s.dropna()
    k = int(s.astype(bool).sum())
    return (k / len(s) * 100 if len(s) else np.nan), k, len(s)


def aggregate(per: pd.DataFrame) -> pd.DataFrame:
    """Aggregate table: one row per language plus `all`.

    Each rate `x` has columns `x_pct`, `x_k` and `x_n`, so every percentage shows its denominator.
    """
    per = per.reindex(columns=list(dict.fromkeys([*per.columns, *RATES, "words", "words_ratio", "ref_words", "ref_forbidden_hits"])))
    out = []
    for name, g in [("de", per[per["lang"] == "de"]), ("fr", per[per["lang"] == "fr"]), ("all", per)]:
        g = g[g["generated"]]
        row = {"lang": name, "n": len(g),
               "words_mean": g["words"].mean(), "ref_words_mean": g["ref_words"].mean(),
               "words_ratio_mean": g["words_ratio"].mean(), "words_ratio_median": g["words_ratio"].median()}
        for r in RATES:
            row[f"{r}_pct"], row[f"{r}_k"], row[f"{r}_n"] = _rate(g[r])
        row["ref_forbidden_hit_pct"], row["ref_forbidden_hit_k"], row["ref_forbidden_hit_n"] = _rate(g["ref_forbidden_hits"] > 0)
        for c in CRITERIA:
            row[f"judge_{c}"] = g[c].mean() if c in g else np.nan
        row["judge_mean"] = g[[c for c in CRITERIA if c in g]].mean(axis=1).mean() if any(c in g for c in CRITERIA) else np.nan
        out.append(row)
    return pd.DataFrame(out).set_index("lang")


def to_markdown(agg: pd.DataFrame) -> str:
    """Markdown table: rates as `pct (k/n)`, other metrics to two decimals."""
    cols = list(agg.index)
    names = [c for c in agg.columns if not c.endswith(("_k", "_n")) or c == "n"]
    lines = ["| metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k in names:
        if k.endswith("_pct"):
            base = k[:-4]
            cells = ["n/a" if pd.isna(agg.loc[c, k]) else f"{agg.loc[c, k]:.1f}% ({int(agg.loc[c, base + '_k'])}/{int(agg.loc[c, base + '_n'])})" for c in cols]
        else:
            cells = ["" if pd.isna(agg.loc[c, k]) else (f"{agg.loc[c, k]:.2f}" if isinstance(agg.loc[c, k], float) else str(agg.loc[c, k])) for c in cols]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def unresolved_summary(per: pd.DataFrame) -> pd.DataFrame:
    """Count of final summaries carrying each unresolved flag type, per language."""
    rows = []
    for lang in ("de", "fr"):
        g = per[(per["lang"] == lang) & per["generated"]]
        types = g["unresolved"].fillna("").map(lambda x: set(x.split(",")) - {""})
        counts = pd.Series([t for ts in types for t in ts]).value_counts() if len(types) else pd.Series(dtype=int)
        rows.append(counts.rename(lang))
    out = pd.concat(rows, axis=1).fillna(0).astype(int)
    out.loc["any_flag"] = [int((per[(per["lang"] == lang) & per["generated"]]["unresolved"].fillna("") != "").sum()) for lang in ("de", "fr")]
    return out


def run_loo(s: S.Summarizer, refs: dict[str, Reference], dockets: list[str], judge: bool = True, workers: int = 4, judge_client=None) -> tuple[list[dict], pd.DataFrame]:
    """Generate and score every docket. Returns (records with judge results, per-docket-and-language frame)."""
    def one(d: str) -> tuple[dict, list[dict]]:
        rec = s.summarize(d)
        text = as_str(s._rows[d]["full_text"])
        rows = deterministic_rows(rec, refs[d], text)
        rec["judge"] = {}
        for row in rows:
            lang = row["lang"]
            if judge and rec.get(f"summary_{lang}"):
                j = judge_summary(judge_client or s.client, text, refs[d], rec[f"summary_{lang}"], lang)
                rec["judge"][lang] = j
                row.update({c: j[c] for c in CRITERIA})
                row["judge_comment"] = j.get("comment", "")
                row["judge_error"] = j.get("judge_error")
        return rec, rows

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, dockets))
    return [r for r, _ in results], pd.DataFrame([row for _, rows in results for row in rows])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="only the first N references (sorted by docket)")
    ap.add_argument("--dockets", nargs="*", help="explicit dockets")
    ap.add_argument("--no-faithfulness", action="store_true", help="skip the per-summary evidence call")
    ap.add_argument("--faith-cache-only", action="store_true", help="evidence calls read the cache only, a miss is 'not checked'")
    ap.add_argument("--judge-cache-only", action="store_true", help="judge calls read the cache only, a miss is not judged")
    ap.add_argument("--cache-only", action="store_true", help="every call reads the cache, a miss raises (replay)")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shots", type=int, default=3, choices=(2, 3))
    ap.add_argument("--model")
    ap.add_argument("--tag", default="loo", help="output file suffix")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    refs = load_references()
    df = load_dataset()
    dockets = a.dockets or sorted(refs)
    dockets = [d for d in dockets if d in set(df["docket_number"])][: a.limit]
    with make_client(a.model, concurrency=a.workers * 2, cache_only=a.cache_only) as client:
        recs, per = run_loo(S.Summarizer(client, df, refs, shots=a.shots, faithfulness=not a.no_faithfulness, faith_cache_only=a.faith_cache_only), refs, dockets, not a.no_judge, a.workers,
                             make_client(cache_only=True, model=client.model) if a.judge_cache_only else None)
        log.info("llm stats: %s", client.stats)
    agg = aggregate(per)
    unresolved_summary(per).to_csv(OUTPUTS / f"eval_summaries_{a.tag}_unresolved.csv")
    out = OUTPUTS
    S.write_jsonl(recs, out / f"eval_summaries_{a.tag}.jsonl")
    per.to_csv(out / f"eval_summaries_{a.tag}_per_docket.csv", index=False)
    agg.to_csv(out / f"eval_summaries_{a.tag}_aggregate.csv")
    (out / f"eval_summaries_{a.tag}_aggregate.md").write_text(to_markdown(agg), encoding="utf-8")
    print(to_markdown(agg))
    print(unresolved_summary(per).to_string())


if __name__ == "__main__":
    main()
