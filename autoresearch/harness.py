"""Deterministic harness for the triage autoresearch loop (SPEC.md). Immutable after S1.

LLM feature cache interface (filled by extract.py, read here):

    llm_cache_path(feature: dict) -> Path
        autoresearch/cache/<def_hash>/<model>.jsonl, where def_hash = feature_hash(feature).
        One JSON object per line: {"docket": "<docket_number>", "value": <bool|int|str|null>}.
    read_llm_cache(feature: dict, dockets: Sequence[str]) -> pd.Series
        Values indexed by docket, NaN for dockets without a cache line.

feature_hash covers kind, inputs, question, answer and model, so changing a question changes
the cache location. Usage: uv run python -m autoresearch.harness baselines
"""
from __future__ import annotations

import functools
import hashlib
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import relevance as rel  # noqa: E402

log = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
FEATURES = HERE / "features.yaml"
LEDGER = HERE / "ledger.tsv"
CACHE = HERE / "cache"
RESULTS = HERE / "results"

LANGS = ("de", "fr")
TRAIN_TO = "2025-12-31"
ALLOWED_INPUTS = {"title", "full_text", "outcome", "chamber", "cited_decisions",
                  "appealed_court_raw", "text_length", "language"}
KINDS = {"field", "regex", "llm"}
MIN_NON_NULL = 0.85
C = 1.0
SEEDS = (11, 22, 33, 44, 55)
N_BOOT = 1000
LEDGER_COLS = ["iteration", "hypothesis", "feature", "extraction_agreement", "odds_ratio",
               "or_ci_low", "or_ci_high", "pu_auc_before", "pu_auc_after", "decision", "apertus_calls"]

# ----------------------------------------------------------------------------- data


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = rel.add_rule_score(rel.gate(df))
    df = df[df["gated"] & df["language"].isin(LANGS)].copy().reset_index(drop=True)
    df["area"] = df.apply(lambda r: rel.area_evidence(r)[0], axis=1)
    df["quarter"] = pd.PeriodIndex(pd.to_datetime(df["decision_date"]), freq="Q").astype(str)
    return df


def load_pools() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, test, target, labeled): gated, de/fr rows. `y` is 1 for Suva positives."""
    full = rel.load_dataset()
    pos = rel.load_positive_dockets(full)
    lab = _prep(rel.labeled_window(full))
    lab["y"] = lab["docket_number"].isin(pos).astype(int)
    train = lab[lab["decision_date"] <= TRAIN_TO].reset_index(drop=True)
    test = lab[lab["decision_date"] > TRAIN_TO].reset_index(drop=True)
    target = _prep(rel.target_window(full))
    return train, test, target, lab


@functools.lru_cache(maxsize=1)
def target_pool() -> pd.DataFrame:
    """Gated de/fr target-window rows, loaded once, used for the non-null rule."""
    return _prep(rel.target_window(rel.load_dataset()))


# ----------------------------------------------------------------------------- metrics


def pu_auc(y, s) -> float:
    return float(roc_auc_score(y, s))


def pu_ap(y, s) -> float:
    return float(average_precision_score(y, s))


def recall_at_k(y, s, quarters, ks=(20, 30, 50)) -> dict[str, dict[int, float]]:
    """Share of positives in the top k% of each quarter's pool, by score (ties by input order)."""
    y, s, q = np.asarray(y), np.asarray(s, dtype=float), np.asarray(quarters)
    out: dict[str, dict[int, float]] = {}
    for qu in sorted(set(q)):
        m = q == qu
        yy, ss = y[m], s[m]
        out[qu] = {}
        for k in ks:
            top = max(int(np.ceil(len(yy) * k / 100)), 1)
            cut = np.sort(ss)[::-1][top - 1]
            above, tie = ss > cut, ss == cut
            hit = yy[above].sum() + yy[tie].sum() * (top - above.sum()) / tie.sum()
            out[qu][k] = float(hit / max(yy.sum(), 1))
    return out


def boot_ci(y, s, n=N_BOOT, seed=0) -> tuple[float, float]:
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(roc_auc_score(y[i], s[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ----------------------------------------------------------------------------- cross-validation


def oof_scores(X: pd.DataFrame, y, seeds=SEEDS) -> np.ndarray:
    """Out-of-fold scores, shape (repeats, n). Stratified 5-fold, one repeat per seed.

    An empty X gives a constant score (AUC 0.5)."""
    y = np.asarray(y)
    out = np.zeros((len(seeds), len(y)))
    if X.shape[1] == 0:
        return out
    Xv = X.to_numpy(dtype=float)
    for r, seed in enumerate(seeds):
        for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=seed).split(Xv, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
            m.fit(Xv[tr], y[tr])
            out[r, te] = m.decision_function(Xv[te])
    return out


def cv_pu_auc(X: pd.DataFrame, y) -> float:
    return pu_auc(y, oof_scores(X, y).mean(0))


# ----------------------------------------------------------------------------- features


BATCH_SYSTEM = (
    "Du bist Rechtsexperte für das schweizerische Sozialversicherungsrecht und liest Urteile des "
    "Bundesgerichts (deutsch oder französisch). Beantworte die Fragen ausschliesslich auf Grundlage "
    "des Urteilstexts. Antworte nur mit einem JSON-Objekt, ohne Erklärung, mit genau den verlangten "
    "Feldern und nur den erlaubten Werten."
)


def batch_signature(group: list[dict]) -> str:
    """Hash of a codebook batch: every member definition plus the batch system prompt."""
    keys = ("id", "kind", "inputs", "question", "answer", "model")
    defs = sorted(json.dumps({k: g.get(k) for k in keys}, sort_keys=True) for g in group)
    return hashlib.sha256(json.dumps([BATCH_SYSTEM, defs]).encode()).hexdigest()[:16]


def feature_hash(f: dict) -> str:
    key = {k: f.get(k) for k in ("kind", "inputs", "question", "answer", "model", "pattern")}
    if f.get("batch_sig"):
        key["batch_sig"] = f["batch_sig"]
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def llm_cache_path(f: dict) -> Path:
    return CACHE / feature_hash(f) / f"{f['model']}.jsonl"


def read_llm_cache(f: dict, dockets) -> pd.Series:
    p = llm_cache_path(f)
    got = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                got[d["docket"]] = d["value"]
    return pd.Series([got.get(d, np.nan) for d in dockets], index=list(dockets), dtype=object)


def load_features(path: Path = FEATURES) -> list[dict]:
    feats = yaml.safe_load(path.read_text()) or []
    groups: dict[str, list[dict]] = {}
    for f in feats:
        if f.get("batch"):
            groups.setdefault(f["batch"], []).append(f)
    for g in groups.values():
        sig = batch_signature(g)
        for f in g:
            f["batch_sig"] = sig
    return feats


def validate_feature(f: dict, target: pd.DataFrame | None = None) -> None:
    """Enforce the input allowlist and the 85% non-null rule on target-window gated rows."""
    if f.get("kind") not in KINDS:
        raise ValueError(f"{f.get('id')}: kind must be one of {sorted(KINDS)}")
    inputs = f.get("inputs") or []
    bad = set(inputs) - ALLOWED_INPUTS
    if not inputs or bad:
        raise ValueError(f"{f.get('id')}: inputs not allowed: {sorted(bad) or 'empty'}")
    if f["kind"] == "field" and len(inputs) != 1:
        raise ValueError(f"{f['id']}: kind field takes exactly one input")
    if f["kind"] == "regex" and not f.get("pattern"):
        raise ValueError(f"{f['id']}: kind regex needs a pattern")
    if target is not None:
        for c in inputs:
            col = target[c]
            frac = (col.notna() & ~(col.map(lambda v: isinstance(v, str) and not v.strip()))).mean()
            if frac < MIN_NON_NULL:
                raise ValueError(f"{f['id']}: input {c} non-null on {frac:.0%} of target rows, need 85%")


def _levels(answer: str) -> list[str] | None:
    m = re.fullmatch(r"enum\[(.*)\]", str(answer).strip())
    return [x.strip() for x in m.group(1).split(",")] if m else None


def compute_feature(f: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Numeric columns for one feature (one-hot for enum answers). Validates the allowlist."""
    validate_feature(f, target_pool())
    if f["kind"] == "field":
        v = df[f["inputs"][0]]
    elif f["kind"] == "regex":
        v = df[f["inputs"][0]].fillna("").str.contains(f["pattern"], flags=re.I, regex=True)
    else:
        v = read_llm_cache(f, df["docket_number"]).reset_index(drop=True)
        v.index = df.index
    lv = _levels(f.get("answer", ""))
    if lv:
        return pd.DataFrame({f"{f['id']}={x}": (v == x).astype(float) for x in lv}, index=df.index)
    if v.dtype == object:
        v = v.map({True: 1.0, False: 0.0, "yes": 1.0, "no": 0.0})
    return pd.DataFrame({f["id"]: pd.to_numeric(v, errors="coerce")}, index=df.index).astype(float)


def build_matrix(feats: list[dict], df: pd.DataFrame) -> pd.DataFrame:
    parts = [compute_feature(f, df) for f in feats]
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)


# ----------------------------------------------------------------------------- acceptance


def odds_ratio_ci(x, y, n=N_BOOT, seed=0) -> tuple[float, float, float]:
    """Odds ratio of a binary feature with Haldane correction and a 95% bootstrap interval."""
    x, y = np.asarray(x) > 0, np.asarray(y) > 0

    def orr(i):
        a, b = (x[i] & y[i]).sum() + .5, (x[i] & ~y[i]).sum() + .5
        c, d = (~x[i] & y[i]).sum() + .5, (~x[i] & ~y[i]).sum() + .5
        return (a * d) / (b * c)

    rng = np.random.default_rng(seed)
    full = orr(np.arange(len(y)))
    boots = [orr(rng.integers(0, len(y), len(y))) for _ in range(n)]
    return float(full), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_gain(y, oof_base: np.ndarray, oof_new: np.ndarray, n=N_BOOT, seed=0) -> tuple[float, float]:
    """(mean gain, share of resamples with gain > 0). Row bootstrap on repeat-averaged OOF ranks."""
    y = np.asarray(y)
    sb, sn = oof_base.mean(0), oof_new.mean(0)
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            gains.append(roc_auc_score(y[i], sn[i]) - roc_auc_score(y[i], sb[i]))
    g = np.array(gains)
    return float(g.mean()), float((g > 0).mean())


def acceptance(kept: pd.DataFrame, cand: pd.Series, y, n=N_BOOT) -> dict:
    """Acceptance test for one binary candidate feature against the kept feature matrix."""
    y = np.asarray(y)
    x = np.asarray(cand, dtype=float) > 0
    fires_pos, share = int((x & (y > 0)).sum()), float(x.mean())
    orr, lo, hi = odds_ratio_ci(x, y, n)
    corrs = []
    for c in kept:
        with np.errstate(invalid="ignore", divide="ignore"):
            r = abs(np.corrcoef(cand.to_numpy(dtype=float), kept[c].to_numpy(dtype=float))[0, 1])
        if np.isnan(r):
            log.warning("constant column in correlation with %s, treated as redundant", c)
            r = 1.0
        corrs.append(r)
    max_corr = max(corrs, default=0.0)
    base = oof_scores(kept, y)
    new = oof_scores(kept.assign(_cand=np.asarray(cand, dtype=float)), y)
    gain, frac = paired_gain(y, base, new, n)
    checks = {"coverage": fires_pos >= 5 and share <= 0.95,
              "enrichment": lo > 1 or hi < 1,
              "redundancy": bool(max_corr < 0.7),
              "gain": frac >= 0.9}
    return {"checks": checks, "accepted": all(checks.values()), "fires_pos": fires_pos, "share": share,
            "odds_ratio": orr, "or_ci": (lo, hi), "max_corr": float(max_corr),
            "pu_auc_before": pu_auc(y, base.mean(0)),
            "pu_auc_after": pu_auc(y, new.mean(0)),
            "gain": gain, "gain_frac_positive": frac}


def append_ledger(row: dict, path: Path = LEDGER) -> None:
    new = not path.exists()
    with path.open("a") as fh:
        if new:
            fh.write("\t".join(LEDGER_COLS) + "\n")
        fh.write("\t".join(str(row.get(c, "")) for c in LEDGER_COLS) + "\n")


# ----------------------------------------------------------------------------- baselines


def _b2_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df[["area"]].assign(outcome=df["outcome"].fillna("unknown")), dtype=float)


def _summarize(df: pd.DataFrame, s: np.ndarray) -> dict:
    y = df["y"].to_numpy()
    lo, hi = boot_ci(y, s)
    return {"pu_auc": pu_auc(y, s),
            "pu_auc_ci95": [lo, hi], "pu_ap": pu_ap(y, s),
            "recall_at_k": recall_at_k(y, s, df["quarter"])}


def baselines_train_cv(train: pd.DataFrame) -> dict:
    out = {"split": "train", "n": len(train), "positives": int(train["y"].sum()),
           "B0": _summarize(train, train["rule_score"].to_numpy())}
    oof = oof_scores(_b2_matrix(train), train["y"])
    out["B2"] = _summarize(train, oof.mean(0))
    out["B1"] = "deferred"  # filled by `b1`, needs llm judgements on train
    return out


def add_b1(res: dict, train: pd.DataFrame, scores: np.ndarray) -> dict:
    """B1: the existing llm_score, same scoring basis as B0 (raw score, failed calls rank last)."""
    s = np.nan_to_num(np.asarray(scores, dtype=float), nan=-1.0)
    res["B1"] = _summarize(train, s)
    res["B1"]["llm_failures"] = int(np.isnan(np.asarray(scores, dtype=float)).sum())
    return res


def b1_command() -> None:
    api_key = rel.load_api_key()
    if not api_key:
        sys.exit("KEERA_API_KEY missing")
    train, *_ = load_pools()
    with rel.LLMClient(api_key=api_key, concurrency=4) as client:
        scored = client.judge_many(train)
        print("calls", client.stats, "rate limits", client.rate_limit_summary())
    path = RESULTS / "baselines_train_cv.json"
    res = add_b1(json.loads(path.read_text()), train, scored["llm_score"].to_numpy())
    path.write_text(json.dumps(res, indent=2))
    print("B1", round(res["B1"]["pu_auc"], 3), [round(v, 3) for v in res["B1"]["pu_auc_ci95"]],
          "failures", res["B1"]["llm_failures"])


def _canton(court: str | None) -> str | None:
    if not isinstance(court, str) or not court.strip():
        return None
    m = re.search(r"(?:Kantons(?:gerichts)?|canton (?:de|du|d['\u2019]))\s*([^,]+)$", court.strip())
    return (m.group(1) if m else court).strip()


def contrast_frame(train: pd.DataFrame) -> pd.DataFrame:
    """Allowed-field view of train rows, with buckets, for pick-rate tables."""
    d = pd.DataFrame({"y": train["y"]})
    for c in ("chamber", "outcome", "language", "area"):
        d[c] = train[c]
    d["suva_named_first_2500"] = train["full_text"].fillna("").map(lambda t: rel._suva_hits(t[:2500]) > 0)
    n_bge = train["cited_decisions"].map(rel._n_bge)
    for name, col in (("text_length", train["text_length"]), ("n_cited_bge", n_bge)):
        d[name] = pd.qcut(col.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"]).astype(str)
        lo = col.groupby(d[name]).min().astype(int)
        hi = col.groupby(d[name]).max().astype(int)
        d[name] = d[name].map(lambda q: f"{q} ({lo[q]}-{hi[q]})")
    canton = train["appealed_court_raw"].map(_canton)
    top = canton.value_counts().head(10).index
    d["appealed_canton_top10"] = canton.where(canton.isin(top))
    return d


def contrast_tables(train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    d = contrast_frame(train)
    base = d["y"].mean()
    out = {}
    for c in d.columns.drop("y"):
        g = d.groupby(c, dropna=False)["y"].agg(n="size", picked="sum")
        g["pick_rate"] = g["picked"] / g["n"]
        g["lift"] = g["pick_rate"] / base
        out[c] = g.sort_values("pick_rate", ascending=False)
    return out


def contrast_command() -> None:
    train, *_ = load_pools()
    lines = [f"# Structured contrast, train ({len(train)} rows, {int(train.y.sum())} picked, "
             f"base rate {train.y.mean():.1%})", ""]
    for c, g in contrast_tables(train).items():
        lines += [f"## {c}", "", "| value | n | picked | pick rate | lift |", "|---|---|---|---|---|"]
        lines += [f"| {i} | {r.n} | {int(r.picked)} | {r.pick_rate:.1%} | {r.lift:.2f} |" for i, r in g.iterrows()]
        lines.append("")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "contrast_train.md").write_text("\n".join(lines))
    print("wrote", RESULTS / "contrast_train.md")


def main(argv: list[str]) -> None:
    if argv[:1] == ["contrast"]:
        return contrast_command()
    if argv[:1] == ["b1"]:
        return b1_command()
    if argv[:1] != ["baselines"]:
        sys.exit("usage: python -m autoresearch.harness baselines|contrast|b1")
    train, test, target, lab = load_pools()
    print(f"labeled {len(lab)}/{lab.y.sum()} train {len(train)}/{train.y.sum()} test {len(test)}/{test.y.sum()}")
    res = baselines_train_cv(train)
    RESULTS.mkdir(exist_ok=True)
    prev = RESULTS / "baselines_train_cv.json"
    if prev.exists() and isinstance(json.loads(prev.read_text()).get("B1"), dict):
        res["B1"] = json.loads(prev.read_text())["B1"]
    (RESULTS / "baselines_train_cv.json").write_text(json.dumps(res, indent=2))
    for b in ("B0", "B2"):
        print(b, round(res[b]["pu_auc"], 3), [round(v, 3) for v in res[b]["pu_auc_ci95"]])
    print("B1", res["B1"])


if __name__ == "__main__":
    main(sys.argv[1:])
