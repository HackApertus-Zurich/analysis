"""Thin CLI over harness functions for the Researcher loop. Train split only.

    python -m autoresearch.loop eval F003                  # acceptance test vs kept set, no write
    python -m autoresearch.loop eval F003 --ledger 3 --agree 9/10 --decision kept
    python -m autoresearch.loop spot F003 [--probe REGEX]  # 5 positives + 5 unlabeled windows
    python -m autoresearch.loop report                     # kept-set CV metrics vs B0/B2
    python -m autoresearch.loop wrong [N]                  # contrast pairs the kept model ranks wrong
"""
from __future__ import annotations

import argparse
import json
import re
import sys

import numpy as np

from autoresearch import harness as h

WIN = 160


def _train():
    train, *_ = h.load_pools()
    return train


def _kept(feats):
    return [f for f in feats if f.get("status") == "kept"]


def _by_id(feats, fid):
    for f in feats:
        if f["id"] == fid:
            return f
    sys.exit(f"no feature {fid}")


def cmd_eval(a):
    train = _train()
    feats = h.load_features()
    f = _by_id(feats, a.feature)
    kept = h.build_matrix([k for k in _kept(feats) if k["id"] != f["id"]], train)
    cand = h.compute_feature(f, train).iloc[:, 0].fillna(0.0)
    res = h.acceptance(kept, cand, train["y"])
    out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}
    out["or_ci"] = [round(x, 3) for x in res["or_ci"]]
    print(json.dumps(out))
    if a.ledger is not None:
        h.append_ledger({"iteration": a.ledger, "hypothesis": f.get("hypothesis"), "feature": f["id"],
                         "extraction_agreement": a.agree, "odds_ratio": round(res["odds_ratio"], 3),
                         "or_ci_low": round(res["or_ci"][0], 3), "or_ci_high": round(res["or_ci"][1], 3),
                         "pu_auc_before": round(res["pu_auc_before"], 4),
                         "pu_auc_after": round(res["pu_auc_after"], 4),
                         "decision": a.decision or ("kept" if res["accepted"] else "rejected"),
                         "apertus_calls": 0})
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
    v = h.compute_feature(f, train).iloc[:, 0].fillna(0) > 0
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
            print(f"[{'POS' if lab else 'UNL'}] {r['docket_number']} fired={bool(v.iloc[i])} :: {w}\n")


def _kept_oof(train):
    feats = _kept(h.load_features())
    X = h.build_matrix(feats, train)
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
    e.add_argument("--agree", default=""); e.add_argument("--decision")
    s = sp.add_parser("spot"); s.add_argument("feature"); s.add_argument("--probe")
    s.add_argument("--seed", type=int, default=0); s.add_argument("--head", type=int, default=300)
    sp.add_parser("report")
    w = sp.add_parser("wrong"); w.add_argument("n", nargs="?", type=int, default=10)
    a = ap.parse_args(argv)
    {"eval": cmd_eval, "spot": cmd_spot, "report": cmd_report, "wrong": cmd_wrong}[a.cmd](a)


if __name__ == "__main__":
    main(sys.argv[1:])
