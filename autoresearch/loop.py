"""Thin CLI over harness and extract functions for the Researcher loop. Train split only.

    python -m autoresearch.loop extract F013               # Apertus run on train, logs real call count
    python -m autoresearch.loop spot F003 [--probe REGEX]  # 5 positives + 5 unlabeled windows
    python -m autoresearch.loop eval F003 --agree 9/10 --dry    # acceptance test, no write
    python -m autoresearch.loop eval F003 --agree 9/10 --ledger 3
    python -m autoresearch.loop report                     # kept-set CV metrics vs B0/B2
    python -m autoresearch.loop wrong [N]                  # contrast pairs the kept model ranks wrong

The acceptance test is the only decision. A spot-check under 8/10 blocks the test and records
"dropped: extraction". Each ledger row gets a twin in ledger_kept.tsv naming the kept set it was
tested against, because harness.LEDGER_COLS is fixed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from autoresearch import harness as h

WIN = 160
MIN_AGREE = 0.8
KEPT_LOG = h.HERE / "ledger_kept.tsv"
KEPT_COLS = ["iteration", "feature", "kept_set"]


def _train():
    train, *_ = h.load_pools()
    return train


def _kept(feats):
    """Deployable kept set: curation-flagged features are reported in the profile but never scored."""
    return [f for f in feats if f.get("status") == "kept" and not f.get("curation")]


def _by_id(feats, fid):
    for f in feats:
        if f["id"] == fid:
            return f
    sys.exit(f"no feature {fid}")


# ----------------------------------------------------------------------------- feature columns


def feature_col(f: dict, df) -> "pd.Series":
    """One binary/numeric column per feature. An enum feature needs `level: [a, b]` (pre-registered
    in its hypothesis): the column is 1 when the answer is any listed level. `level` is outside both
    the feature hash and the batch signature, so setting it never invalidates the LLM cache.
    Unparsed answers (null) count as 0. `alias_of: <id>` reads another feature's cached answers
    with this entry's own `level`, so a second level of one codebook field costs no calls."""
    if f.get("alias_of"):
        src = next(x for x in h.load_features() if x["id"] == f["alias_of"])
        return feature_col(src | {"id": f["id"], "level": f.get("level")}, df)
    m = h.compute_feature(f, df)
    if m.shape[1] == 1:
        return m.iloc[:, 0].fillna(0.0).rename(f["id"])
    lv = f.get("level")
    if not lv:
        raise ValueError(f"{f['id']}: enum feature needs `level: [..]` to give one binary column")
    cols = [f"{f['id']}={x}" for x in ([lv] if isinstance(lv, str) else lv)]
    missing = set(cols) - set(m.columns)
    if missing:
        raise ValueError(f"{f['id']}: unknown level(s) {sorted(missing)}")
    return m[cols].max(axis=1).rename(f["id"])


def feature_matrix(feats: list[dict], df):
    import pandas as pd
    return pd.concat([feature_col(f, df) for f in feats], axis=1) if feats else pd.DataFrame(index=df.index)


# ----------------------------------------------------------------------------- call accounting


def runs_path(f: dict) -> Path:
    """Run log next to the feature's LLM cache. One JSON line per extract run."""
    return h.llm_cache_path(f).parent / "runs.jsonl"


def log_run(fields: list[dict], split: str, stats: dict) -> None:
    for f in fields:
        p = runs_path(f)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as fh:
            fh.write(json.dumps({"split": split, "calls": stats["calls"], "batch": f.get("batch"),
                                 "aborted": stats["aborted"]}) + "\n")


def apertus_calls(f: dict, split: str = "train") -> int:
    """Real HTTP calls spent extracting `f` on `split`. A batch run's calls are shared by its fields.

    0 for regex and field features. Raises when an llm feature has no run log, since the count
    is then unknown (cache filled outside `loop extract`)."""
    if f.get("alias_of"):
        return 0  # answers reused from the aliased feature; its row already counts the calls
    if f["kind"] != "llm":
        return 0
    p = runs_path(f)
    if not p.exists():
        raise RuntimeError(f"{f['id']}: no run log at {p}; extract with `loop extract` so calls are counted")
    runs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return sum(r["calls"] for r in runs if r["split"] == split)


def cmd_extract(a):
    from autoresearch import extract as ex
    fields = ex.resolve(a.feature, h.load_features())
    train, *_ = h.load_pools()
    key = h.rel.load_api_key()
    if not key:
        sys.exit("KEERA_API_KEY missing")
    with ex.make_client(key, fields[0]["model"]) as client:
        stats = ex.extract(fields, train, client, a.max_calls or len(train))
    log_run(fields, "train", stats)
    print(json.dumps({k: stats[k] for k in ("rows_todo", "calls", "aborted", "parse_failures")}))


# ----------------------------------------------------------------------------- evaluation


def parse_agree(s: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", s or "")
    if not m or int(m.group(2)) < 10 or int(m.group(1)) > int(m.group(2)):
        raise ValueError(f"agreement must be k/n with n >= 10, got {s!r}")
    return int(m.group(1)), int(m.group(2))


def evaluate(f: dict, feats: list[dict], train, agree: str, iteration=None) -> tuple[dict, dict, dict | None]:
    """(ledger row, kept-set row, acceptance result or None). No acceptance test below MIN_AGREE."""
    k, n = parse_agree(agree)
    kept_feats = [x for x in _kept(feats) if x["id"] != f["id"]]
    kept_ids = ",".join(x["id"] for x in kept_feats)
    row = {"iteration": iteration, "hypothesis": f.get("hypothesis"), "feature": f["id"],
           "extraction_agreement": f"{k}/{n}", "apertus_calls": apertus_calls(f)}
    ctx = {"iteration": iteration, "feature": f["id"], "kept_set": kept_ids or "-"}
    if k / n < MIN_AGREE:
        return row | {"decision": "dropped: extraction"}, ctx, None
    kept = feature_matrix(kept_feats, train)
    cand = feature_col(f, train)
    res = h.acceptance(kept, cand, train["y"])
    row |= {"odds_ratio": round(res["odds_ratio"], 3),
            "or_ci_low": round(res["or_ci"][0], 3), "or_ci_high": round(res["or_ci"][1], 3),
            "pu_auc_before": round(res["pu_auc_before"], 4), "pu_auc_after": round(res["pu_auc_after"], 4),
            "decision": "kept" if res["accepted"] else "rejected"}
    return row, ctx, res


def append_kept_log(ctx: dict, path: Path | None = None) -> None:
    path = path or KEPT_LOG
    new = not path.exists()
    with path.open("a") as fh:
        if new:
            fh.write("\t".join(KEPT_COLS) + "\n")
        fh.write("\t".join(str(ctx[c]) for c in KEPT_COLS) + "\n")


def cmd_eval(a):
    if a.ledger is None and not a.dry:
        sys.exit("pass --ledger ITERATION, or --dry for a no-write run")
    train = _train()
    feats = h.load_features()
    row, ctx, res = evaluate(_by_id(feats, a.feature), feats, train, a.agree, a.ledger)
    if res is not None:
        out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}
        out["or_ci"] = [round(x, 3) for x in res["or_ci"]]
        print(json.dumps(out))
    print(json.dumps(row | {"kept_set": ctx["kept_set"]}))
    if not a.dry:
        h.append_ledger(row)
        append_kept_log(ctx)
        print("ledger row appended")


def _window(text, pat):
    m = re.search(pat, text, flags=re.I)
    if not m:
        return None
    # anchor on the match end: prefix patterns like \A[\s\S]{0,n}? start at offset 0
    s, e = max(m.end() - 2 * WIN, 0), min(m.end() + WIN, len(text))
    return re.sub(r"\s+", " ", text[s:e])


def cmd_spot(a):
    train = _train()
    f = _by_id(h.load_features(), a.feature)
    col = f["inputs"][0]
    rng = np.random.default_rng(a.seed)
    v = feature_col(f, train) > 0
    raw = h.read_llm_cache(f, train["docket_number"]).to_numpy() if f["kind"] == "llm" else None
    for lab in (1, 0):
        idx = np.flatnonzero(train["y"].to_numpy() == lab)
        # half fired, half not fired, so both false positives and misses are visible
        fired, quiet = idx[v.to_numpy()[idx]], idx[~v.to_numpy()[idx]]
        n_f = min(3, len(fired))
        pick = list(rng.choice(fired, n_f, replace=False)) + list(rng.choice(quiet, min(5 - n_f, len(quiet)), replace=False))
        for i in pick:
            r = train.iloc[i]
            text = str(r[col]) if r[col] is not None else ""
            w = _window(text, f["pattern"]) if f["kind"] == "regex" else None
            if w is None and a.probe:
                w = "PROBE: " + (_window(text, a.probe) or "no probe hit")
            if w is None:
                w = re.sub(r"\s+", " ", text[: a.head])
            ans = f" answer={raw[i]}" if raw is not None else ""
            print(f"[{'POS' if lab else 'UNL'}] {r['docket_number']} fired={bool(v.iloc[i])}{ans} :: {w}\n")


def _kept_oof(train):
    feats = _kept(h.load_features())
    X = feature_matrix(feats, train)
    return feats, h.oof_scores(X, train["y"]).mean(0)


def cmd_report(a):
    train = _train()
    feats, s = _kept_oof(train)
    res = {"kept": [f["id"] for f in feats], "kept_set": h._summarize(train, s)}
    base = json.loads((h.RESULTS / "baselines_train_cv.json").read_text())
    for b in ("B0", "B2"):
        res[b] = {k: base[b][k] for k in ("pu_auc", "recall_at_k")}
    print(json.dumps(res, indent=1))


def cmd_wrong(a):
    train = _train()
    _, s = _kept_oof(train)
    score = dict(zip(train["docket_number"], s))
    rows = [json.loads(l) for l in (h.RESULTS / "pairs_train.jsonl").read_text().splitlines()]
    rows = [r | {"margin": score[r["positive"]] - score[r["negative"]]} for r in rows]
    rows.sort(key=lambda r: r["margin"])
    for r in rows[: a.n]:
        print(r["positive"], r["negative"], round(r["margin"], 3), r["level"])


def main(argv):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("eval"); e.add_argument("feature"); e.add_argument("--ledger", type=int)
    e.add_argument("--agree", required=True); e.add_argument("--dry", action="store_true")
    x = sp.add_parser("extract"); x.add_argument("feature"); x.add_argument("--max-calls", type=int)
    s = sp.add_parser("spot"); s.add_argument("feature"); s.add_argument("--probe")
    s.add_argument("--seed", type=int, default=0); s.add_argument("--head", type=int, default=300)
    sp.add_parser("report")
    w = sp.add_parser("wrong"); w.add_argument("n", nargs="?", type=int, default=10)
    a = ap.parse_args(argv)
    {"eval": cmd_eval, "extract": cmd_extract, "spot": cmd_spot, "report": cmd_report, "wrong": cmd_wrong}[a.cmd](a)


if __name__ == "__main__":
    main(sys.argv[1:])
