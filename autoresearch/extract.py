"""Fill the llm cache for a feature (or a codebook batch) on one split.

A feature entry with `batch: <id>` belongs to a codebook: one call per row answers every field
of the batch, and each field is stored in its own feature cache. Usage:

    uv run python -m autoresearch.extract <feature_id|batch_id> [--split train] [--max-calls N]

Parse failures are stored as null. Retryable transport failures (429, 5xx, timeouts) are not stored, so a rerun retries them.
Per-row 4xx errors (400, 413, 422) are stored as null with an `error` reason; other 4xx abort the run. --max-calls caps HTTP attempts.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from autoresearch import harness as h

rel = h.rel
log = logging.getLogger(__name__)

CONCURRENCY = 4
MAX_CONSECUTIVE_FAILURES = 6
MAX_TOKENS = 400
ROW_ERRORS = {400, 413, 422}  # per-row rejections stored as null; other 4xx (auth, not found) abort
SYSTEM = h.BATCH_SYSTEM
_YES = {"true", "yes", "ja", "oui", "1"}
_NO = {"false", "no", "nein", "non", "0"}


def _norm(v) -> str:
    return re.sub(r"[\s_\-]+", " ", str(v).strip().lower())


def parse_value(raw, answer: str):
    """Validate one raw JSON value against the answer type. None when it does not fit."""
    if raw is None or isinstance(raw, (dict, list)):
        return None
    levels = h._levels(answer)
    if levels:
        by_norm = {_norm(x): x for x in levels}
        return by_norm.get(_norm(raw))
    if answer == "bool":
        k = _norm(raw)
        return True if k in _YES else False if k in _NO else None
    if answer == "int":
        if isinstance(raw, bool):
            return None
        try:
            f = float(raw)
            return int(f) if f == int(f) else None
        except (TypeError, ValueError, OverflowError):
            return None
    raise ValueError(f"unknown answer type {answer}")


def parse_reply(text: str, fields: list[dict]) -> dict:
    """Map field id to a validated value (None on failure). `fields` carry `key` and `answer`."""
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    try:
        obj = json.loads(m[0], strict=False) if m else {}
    except ValueError:
        obj = {}
    if not isinstance(obj, dict):
        obj = {}
    return {f["id"]: parse_value(obj.get(f["key"]), f["answer"]) for f in fields}


def _answer_hint(answer: str) -> str:
    levels = h._levels(answer)
    if levels:
        return "einer von: " + " | ".join(levels)
    return {"bool": "true oder false", "int": "ganze Zahl"}[answer]


def _key(f: dict) -> str:
    return f["id"].split("_", 1)[1] if f.get("batch") and "_" in f["id"] else f["id"]


def build_messages(row: pd.Series, fields: list[dict]) -> list[dict]:
    inputs = fields[0]["inputs"]
    parts = []
    for c in inputs:
        v = row.get(c)
        if c == "full_text":
            continue
        parts.append(f"{c}: {v}")
    text = rel.truncate_text(rel._s(row.get("full_text")), rel.MAX_CHARS) if "full_text" in inputs else ""
    qs = "\n".join(f'- "{_key(f)}" ({_answer_hint(f["answer"])}): {" ".join(str(f["question"]).split())}'
                   for f in fields)
    user = ("\n".join(parts) + "\n\n" if parts else "") + f"Urteilstext:\n{text}\n\nFragen:\n{qs}\n\n" \
        "Gib ein JSON-Objekt mit den Schlüsseln " + ", ".join(f'"{_key(f)}"' for f in fields) + " zurück."
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def resolve(feature_id: str, feats: list[dict]) -> list[dict]:
    group = [f for f in feats if f.get("batch") == feature_id]
    if not group:
        group = [f for f in feats if f["id"] == feature_id and f.get("kind") == "llm"]
    if not group:
        raise SystemExit(f"no llm feature or batch named {feature_id}")
    for f in group:
        h.validate_feature(f)
        f.setdefault("model", rel.MODEL)
    if len({f["model"] for f in group}) != 1 or len({tuple(f["inputs"]) for f in group}) != 1:
        raise SystemExit("batch fields must share model and inputs")
    for f in group:
        f["key"] = _key(f)
    return group


def _http_status(exc: Exception) -> int | None:
    m = re.search(r"HTTP (\d+)", str(exc))
    return int(m[1]) if m else None


def make_client(api_key: str, model: str):
    """No client-side retries: extract() owns retries, so each counted attempt is one HTTP request."""
    return rel.LLMClient(api_key=api_key, model=model, concurrency=CONCURRENCY, max_retries=0)


def extract(fields: list[dict], rows: pd.DataFrame, client, max_calls: int | None = None,
            sleep=time.sleep) -> dict:
    """Run the missing rows through `client`. Returns counts: calls, failures, parse_failures per field."""
    done = [{json.loads(x)["docket"] for x in h.llm_cache_path(f).read_text().splitlines() if x.strip()}
            if h.llm_cache_path(f).exists() else set() for f in fields]
    have = set.intersection(*done)
    todo = [r for _, r in rows.iterrows() if r["docket_number"] not in have]
    paths = [h.llm_cache_path(f) for f in fields]
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
    lock, stop = threading.Lock(), threading.Event()
    state = {"consec": 0}
    stats = {"rows_todo": len(todo), "calls": 0, "transport_failures": 0, "aborted": False, "capped": False,
             "parse_failures": {f["id"]: 0 for f in fields}}

    attempts = {"n": 0}
    pending: list[tuple[pd.Series, str]] = []  # per-row rejections, written only if the run is sane

    def store(r: pd.Series, vals: dict, error: str | None = None) -> None:
        for f, p in zip(fields, paths):
            if vals[f["id"]] is None:
                stats["parse_failures"][f["id"]] += 1
            rec = {"docket": r["docket_number"], "value": vals[f["id"]]}
            if error:
                rec["error"] = error
            with p.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")

    def work(r: pd.Series) -> None:
        msgs = build_messages(r, fields)
        while not stop.is_set():
            with lock:
                if max_calls is not None and attempts["n"] >= max_calls:
                    stats["capped"] = True
                    return
                attempts["n"] += 1
            try:
                text = client.complete(msgs, max_tokens=MAX_TOKENS)
            except RuntimeError as exc:
                status = _http_status(exc)
                with lock:
                    stats["transport_failures"] += 1
                    if status in ROW_ERRORS:
                        state["consec"] = 0
                        stats["calls"] += 1
                        pending.append((r, f"HTTP {status}"))
                        n_err, done = len(pending), stats["calls"]
                        if (done == 3 and n_err == 3) or (done >= 10 and n_err / done > 0.2):
                            stats["aborted"] = True
                            stats["fatal"] = f"request-wide HTTP {status}: {n_err} of {done} rows rejected"
                            stop.set()
                        return
                    if status is not None and 400 <= status < 500 and status not in (408, 429):
                        stats["aborted"] = True
                        stats["fatal"] = f"HTTP {status}"
                        stop.set()
                        return
                    state["consec"] += 1
                    n = state["consec"]
                    log.warning("call failed (%d in a row): %s", n, exc)
                    if n >= MAX_CONSECUTIVE_FAILURES:
                        stats["aborted"] = True
                        stop.set()
                        return
                sleep(min(30 * 2 ** (n - 1), 300))  # sustained 429s or outage: back off, then retry this row
                continue
            with lock:
                state["consec"] = 0
                stats["calls"] += 1
                store(r, parse_reply(text, fields))
            return

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
        list(ex.map(work, todo))
    if not stats["aborted"]:
        for r, err in pending:
            store(r, {f["id"]: None for f in fields}, err)
    stats["rate_limit"] = client.rate_limit_summary()
    return stats


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("feature_id")
    ap.add_argument("--split", default="train", choices=["train", "test", "target"])
    ap.add_argument("--max-calls", type=int, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    fields = resolve(a.feature_id, h.load_features())
    train, test, target, _ = h.load_pools()
    rows = {"train": train, "test": test, "target": target}[a.split]
    cap = a.max_calls or len(rows)
    key = rel.load_api_key()
    if not key:
        sys.exit("KEERA_API_KEY missing")
    with make_client(key, fields[0]["model"]) as client:
        stats = extract(fields, rows, client, cap)
    print(json.dumps(stats, indent=2))
    if stats["aborted"]:
        sys.exit("aborted after repeated gateway failures")


if __name__ == "__main__":
    main(sys.argv[1:])
