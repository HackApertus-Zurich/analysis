"""Contrast pairs: each train positive with its nearest unlabeled train row.

Candidates share area evidence, outcome and language. Nearness is TF-IDF cosine on full_text.
Pairs are assigned greedily by descending similarity, each negative used once.
Usage: uv run python -m autoresearch.pairs
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from autoresearch import harness as h


def build_pairs(train: pd.DataFrame) -> list[dict]:
    texts = train["full_text"].fillna("")
    sim = (lambda m: (m @ m.T).toarray())(TfidfVectorizer(sublinear_tf=True, min_df=2).fit_transform(texts))
    outcome = train["outcome"].fillna("unknown")
    pos, neg = np.flatnonzero(train["y"] == 1), np.flatnonzero(train["y"] == 0)
    cand = []
    for i in pos:
        for j in neg:
            if (train["area"].iat[i] == train["area"].iat[j] and outcome.iat[i] == outcome.iat[j]
                    and train["language"].iat[i] == train["language"].iat[j]):
                cand.append((sim[i, j], i, j))
    cand.sort(key=lambda t: -t[0])
    used_p, used_n, out = set(), set(), []
    for s, i, j in cand:
        if i in used_p or j in used_n:
            continue
        used_p.add(i), used_n.add(j)
        out.append({"positive": train["docket_number"].iat[i], "negative": train["docket_number"].iat[j],
                    "cosine": round(float(s), 4)})
    return sorted(out, key=lambda r: r["positive"])


def main() -> None:
    train, *_ = h.load_pools()
    pairs = build_pairs(train)
    h.RESULTS.mkdir(exist_ok=True)
    path = h.RESULTS / "pairs_train.jsonl"
    path.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    print(f"{len(pairs)} pairs of {int(train.y.sum())} positives -> {path}")


if __name__ == "__main__":
    main()
