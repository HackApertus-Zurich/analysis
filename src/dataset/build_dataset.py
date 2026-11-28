# /// script
# requires-python = ">=3.11"
# dependencies = ["duckdb==2.0.1", "pyarrow==26.0.1"]
# ///
"""Build the Swiss Federal Supreme Court dataset: uv run src/dataset/build_dataset.py"""
import argparse
import collections
import csv
import datetime as dt
import functools
import hashlib
import html.parser
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zoneinfo
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

HF = "https://huggingface.co"
REPO = "voilaj/swiss-caselaw"
SOURCE_FILE = "data/bger.parquet"
REVISION = "35b17aa9c3fad71011b72f78f6ab79650ec0cf96"
SHA256 = "d2b2df1dedb05c62d91d834ddb6ba8084c31fae61a427fd4541a72ed35bb3711"
# Never relevancy.bger.ch, where source_url points: its robots.txt disallows all.
COURT = "https://search.bger.ch/ext/eurospider/live/de/php/aza/http/"
COURT_DELAY = 2.0
ATTEMPTS = 4
ROOT = Path(__file__).resolve().parents[2]
# Court data kept with the code, because search.bger.ch blocks automated clients at times.
SNAPSHOT = ROOT / "src" / "dataset" / "snapshot"
SNAPSHOT_DAYS = (dt.date(2026, 4, 1), dt.date(2026, 6, 30))

LIST_HEADER = re.compile(
    r"Liste der am(?:&nbsp;|\s)*<b>(\d\d\.\d\d\.\d{4})</b>(?:&nbsp;|\s)*neu aufgenommenen Entscheide")
LIST_LINK = re.compile(
    r'<A HREF="[^"]*highlight_docid=aza://(\d\d)-(\d\d)-(\d{4})-[^&"]+[^"]*">([^<]+)</A>')
ERROR_PAGE_MARKERS = ("Dokument nicht gefunden", "ähnliche Leitentscheide suchen", "Suche aktivieren")
CORRECTED = re.compile(
    r"Berichtigtes Urteil|Arrêt rectifi(?:é|catif)|Sentenza rettificat(?:a|iva)", re.IGNORECASE)
AHV = re.compile(r"756\.\d{4}\.\d{4}\.\d{2}")
STOPWORDS = {
    "de": "der die und das nicht ist mit dass den von".split(),
    "fr": "le la les des et est que une dans pas".split(),
    "it": "il che di della non per una sono gli nel".split(),
}


def check_host(url):
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    # huggingface.co redirects file downloads to its own storage hosts under hf.co.
    if parts.scheme != "https" or not (
            host in ("search.bger.ch", "huggingface.co") or host.endswith((".huggingface.co", ".hf.co"))):
        sys.exit(f"refusing request to {url}")


class GuardedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_host(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(GuardedRedirect)


def open_url(url, data=None, headers=None):
    check_host(url)
    request = urllib.request.Request(url, data, {"User-Agent": "bger-dataset-builder", **(headers or {})})
    return OPENER.open(request, timeout=60)


def retry(action):
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return action()
        except (OSError, http.client.HTTPException) as e:
            permanent = isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429
            if permanent or attempt == ATTEMPTS:
                raise
            print(f"retrying after: {e}", file=sys.stderr)
            time.sleep(2 ** attempt)


last_court_request = 0.0


def court_fail(reason):
    sys.exit(f"court request failed: {reason}\nUse --skip-court to build without further court requests.")


def court_get(url):
    def action():
        global last_court_request
        time.sleep(max(0, last_court_request + COURT_DELAY - time.monotonic()))
        try:
            with open_url(url) as response:
                return response.read()
        finally:
            last_court_request = time.monotonic()

    try:
        page = retry(action)
    except (OSError, http.client.HTTPException) as e:
        court_fail(e)
    # The bot protection answers with status 200. Retrying would only prolong the block.
    if b"Incapsula incident ID" in page:
        court_fail("blocked by the bot protection of search.bger.ch")
    return page


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_revision(revision):
    api = f"{HF}/api/datasets/{REPO}"

    def get_json(url, data=None):
        with open_url(url, data) as response:
            return json.load(response)

    try:
        commit = retry(lambda: get_json(f"{api}/revision/{urllib.parse.quote(revision, safe='')}"))["sha"]
        form = urllib.parse.urlencode({"paths": SOURCE_FILE}).encode()
        info = retry(lambda: get_json(f"{api}/paths-info/{commit}", form))
    except urllib.error.HTTPError as e:
        sys.exit(f"cannot resolve revision {revision}: {e}")
    if not info or "lfs" not in info[0]:
        sys.exit(f"revision {revision} has no LFS file {SOURCE_FILE}")
    return commit, info[0]["lfs"]["oid"]


def fetch_source(revision, cache):
    commit, sha = (REVISION, SHA256) if revision == REVISION else resolve_revision(revision)
    target = cache / "source" / f"{sha}.parquet"
    if target.exists() and file_sha256(target) == sha:
        return target, commit
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    url = f"{HF}/datasets/{REPO}/resolve/{commit}/{SOURCE_FILE}"

    def download():
        if part.exists() and file_sha256(part) == sha:
            return
        offset = part.stat().st_size if part.exists() else 0
        try:
            response = open_url(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        except urllib.error.HTTPError as e:
            if e.code != 416:
                raise
            part.unlink()
            raise OSError("partial download does not fit the file, restarting") from e
        with response, open(part, "ab" if response.status == 206 else "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
            if response.length:
                raise OSError(f"download truncated, {response.length} bytes short")

    print(f"downloading {url}", file=sys.stderr)
    try:
        retry(download)
    except urllib.error.HTTPError as e:
        hint = " The pinned revision is unavailable, try --revision main." if revision == REVISION else ""
        sys.exit(f"download failed: {e}.{hint}")
    if file_sha256(part) != sha:
        part.unlink()
        sys.exit(f"checksum mismatch for {url}, expected {sha}")
    os.replace(part, target)
    return target, commit


def decode(raw):
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def cached_page(path, url, parse, refresh=False, keep=True):
    """Return parse(page) and the retrieval time. Only pages that parse are cached."""
    if path.exists() and not refresh:
        return parse(path.read_bytes()), path.stat().st_mtime
    raw = court_get(url)
    result = parse(raw)
    if not keep:
        return result, time.time()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return result, path.stat().st_mtime


def parse_list(raw, day):
    """Return (docket, decision_date) for every decision on one daily publication list."""
    page = decode(raw)
    if not page.strip():
        if day.weekday() >= 5:
            return []
        court_fail(f"blank publication list for weekday {day}")
    header = LIST_HEADER.search(page)
    if not header or header[1] != f"{day:%d.%m.%Y}" or "</html>" not in page:
        court_fail(f"unrecognised publication list for {day}")
    links = LIST_LINK.findall(page)
    if len(links) != page.lower().count("highlight_docid"):
        court_fail(f"publication list for {day}: not all document links were parsed")
    return [(docket.strip(), f"{y}-{m}-{d}") for d, m, y, docket in links]


def decision_key(docket, decision_date):
    return re.sub(r"[^A-Z0-9]", "", (docket or "").upper()), decision_date


def snapshot_lists():
    days = collections.defaultdict(list)
    with open(SNAPSHOT / "publication_lists.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            days[row["publication_date"]].append((row["docket"], row["decision_date"]))
    return days


def snapshot_repairs():
    with open(SNAPSHOT / "repairs.jsonl", encoding="utf-8") as f:
        return {r["decision_id"]: r for r in map(json.loads, f)}


def fetch_listed(args):
    """Return {decision key: (first publication date, docket, decision date)} and the skipped days."""
    today = dt.datetime.now(zoneinfo.ZoneInfo("Europe/Zurich")).date()
    snapshot = {} if args.refresh_court else snapshot_lists()
    listed, skipped = {}, []
    for offset in range((args.published_to - args.published_from).days + 1):
        day = args.published_from + dt.timedelta(offset)
        if not args.refresh_court and SNAPSHOT_DAYS[0] <= day <= SNAPSHOT_DAYS[1]:
            entries = snapshot.get(str(day), [])
        elif args.skip_court:
            skipped.append(str(day))
            continue
        else:
            entries, _ = cached_page(
                args.cache_dir / "lists" / f"{day:%Y%m%d}.html",
                f"{COURT}index_aza.php?date={day:%Y%m%d}&lang=de&mode=news",
                functools.partial(parse_list, day=day),
                refresh=args.refresh_court, keep=day < today)
        for docket, decided in entries:
            first = listed.setdefault(decision_key(docket, decided), (str(day), docket, decided))
            if first[0] != str(day):
                print(f"listed twice: {docket} of {decided} on {first[0]} and {day}", file=sys.stderr)
    return listed, skipped


class ParaText(html.parser.HTMLParser):
    """Collect the text of all div.para elements."""

    def __init__(self):
        super().__init__()
        self.stack, self.paragraphs, self.buffer = [], [], []

    def flush(self):
        text = "".join(self.buffer).replace("\xa0", " ").strip()
        self.buffer = []
        if text:
            self.paragraphs.append(text)

    def handle_starttag(self, tag, attrs):
        if tag == "div":
            para = "para" in (dict(attrs).get("class") or "").split()
            if para:
                self.flush()
            self.stack.append(para)
        elif tag == "br" and any(self.stack):
            self.buffer.append("\n")

    def handle_endtag(self, tag):
        if tag == "div" and self.stack and self.stack.pop():
            self.flush()

    def handle_data(self, data):
        if any(self.stack):
            self.buffer.append(data)


def is_error_page(text):
    # Genuine judgements can carry the site navigation around their text, but are far longer.
    return len(text) < 3000 and any(marker in text for marker in ERROR_PAGE_MARKERS)


def parse_document(raw, docket):
    parser = ParaText()
    parser.feed(decode(raw))
    parser.flush()
    text = "\n\n".join(parser.paragraphs)
    if docket not in text or len(text) < 1000 or is_error_page(text):
        court_fail(f"document page for {docket} does not hold the judgement text")
    return text


def repair(row, args, snapshot):
    """Replace the text of a broken row. Return False if that needs a skipped court request."""
    known = snapshot.get(row["decision_id"])
    if known:
        text, retrieved_at = known["full_text"], known["retrieved_at"]
    elif args.skip_court:
        return False
    else:
        day = dt.date.fromisoformat(row["decision_date"])
        doc = f"{day:%d-%m-%Y}-{row['docket_number'].replace('/', '-')}"
        text, retrieved = cached_page(
            args.cache_dir / "documents" / f"{doc}.html",
            f"{COURT}index.php?highlight_docid=aza://{doc}&lang=de&zoom=&type=show_document",
            lambda raw: parse_document(raw, row["docket_number"]),
            refresh=args.refresh_court)
        retrieved_at = dt.datetime.fromtimestamp(retrieved, dt.UTC).isoformat()
    row.update(full_text=text, text_length=len(text), content_hash=None, text_source="bger_html",
               scraped_at=retrieved_at)
    return True


def mask(row):
    changed = False
    for name, value in row.items():
        if isinstance(value, str):
            row[name], count = AHV.subn("756.xxxx.xxxx.xx", value)
            if count:
                changed = True
                if name == "full_text":
                    row["text_length"] = len(row[name])
    if changed:
        row["content_hash"] = None
    return changed


def mark_duplicates(rows):
    by_id = {r["decision_id"]: r for r in rows}
    corrected = {}
    for r in rows:
        r["duplicate_of"] = None
        base = r["decision_id"].split("-D")[0]
        if base != r["decision_id"] and base in by_id and CORRECTED.search((r["full_text"] or "")[:300]):
            corrected[base] = r["decision_id"]
    for base, newer in corrected.items():
        by_id[base]["duplicate_of"] = newer
    for r in rows:
        i = r["decision_id"]
        base = i.split("-D")[0]
        if (base != i and base in by_id and corrected.get(base) != i
                and by_id[base]["full_text"] == r["full_text"]):
            r["duplicate_of"] = base
    # Point at the record to keep when the target is itself superseded.
    for r in rows:
        while r["duplicate_of"] and by_id[r["duplicate_of"]]["duplicate_of"]:
            r["duplicate_of"] = by_id[r["duplicate_of"]]["duplicate_of"]


def detect_language(text):
    words = collections.Counter(re.findall(r"\w+", text.lower()))
    return max(STOPWORDS, key=lambda lang: sum(words[w] for w in STOPWORDS[lang]))


def parse_args():
    date = dt.date.fromisoformat
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--revision", default=REVISION, help="source dataset revision (default: pinned commit)")
    p.add_argument("--decided-from", type=date, default=date("2025-07-01"))
    p.add_argument("--decided-to", type=date, default=date("2026-06-30"))
    p.add_argument("--published-from", type=date, default=date("2026-04-01"))
    p.add_argument("--published-to", type=date, default=date("2026-06-30"))
    p.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "bger-dataset")
    p.add_argument("--out", type=Path, default=ROOT / "dataset" / "bger_2025-07_2026-06.parquet")
    p.add_argument("--allow-missing", action="store_true",
                   help="write the dataset even if listed decisions are absent from the source")
    court = p.add_mutually_exclusive_group()
    court.add_argument("--refresh-court", action="store_true",
                       help="ignore the snapshot and cached court pages, fetch everything live")
    court.add_argument("--skip-court", action="store_true",
                       help="request nothing from the court, use only the snapshot and the source")
    args = p.parse_args()
    if args.decided_from > args.decided_to or args.published_from > args.published_to:
        p.error("a date window starts after it ends")
    return args


def main():
    args = parse_args()
    source, commit = fetch_source(args.revision, args.cache_dir)
    listed, skipped = fetch_listed(args)

    db = duckdb.connect()
    index = db.execute("select decision_id, docket_number, decision_date from read_parquet(?)",
                       [str(source)]).fetchall()
    matches = {i: key for i, docket, decided in index if (key := decision_key(docket, decided)) in listed}
    present = set(matches.values())
    missing = sorted(listed[key] for key in listed.keys() - present)
    for published, docket, decided in missing:
        print(f"missing from source: {docket} of {decided}, listed {published}", file=sys.stderr)
    if missing and not args.allow_missing:
        sys.exit(f"{len(missing)} listed decisions are absent from the source (--allow-missing to continue)")

    # For skipped days the source publication_date is the only evidence of publication.
    table = db.sql(
        "select * from read_parquet(?) where decision_date between ? and ? "
        "or decision_id in (select unnest(?::varchar[])) "
        "or list_contains(?::varchar[], publication_date) order by decision_date, decision_id",
        params=[str(source), str(args.decided_from), str(args.decided_to), list(matches),
                skipped]).to_arrow_table()
    rows = table.to_pylist()

    repairs = {} if args.refresh_court else snapshot_repairs()
    broken = []
    repaired = masked = disagreements = 0
    for r in rows:
        r["text_source"] = "hf_parquet"
        r["publication_date_source"] = "hf_parquet" if r["publication_date"] else None
        if r["decision_id"] in matches:
            published = listed[matches[r["decision_id"]]][0]
            if r["publication_date"] and r["publication_date"] != published:
                disagreements += 1
                print(f"publication_date of {r['decision_id']}: source {r['publication_date']}, "
                      f"court {published}", file=sys.stderr)
            r.update(publication_date=published, publication_date_source="bger_list")
        if is_error_page(r["full_text"] or ""):
            if repair(r, args, repairs):
                repaired += 1
            else:
                r["text_source"] = "broken"
                broken.append(r["decision_id"])
        masked += mask(r)
    mark_duplicates(rows)
    for r in rows:
        r["language_detected"] = detect_language(r["full_text"] or "")

    schema = table.schema
    for name in ("text_source", "duplicate_of", "language_detected", "publication_date_source"):
        schema = schema.append(pa.field(name, pa.string()))
    result = pa.Table.from_pylist(rows, schema=schema)
    result = result.drop_columns([n for n in result.column_names if result[n].null_count == result.num_rows])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    pq.write_table(result, tmp, compression="zstd", compression_level=19)
    os.replace(tmp, args.out)

    print(f"source revision: {commit}")
    print(f"rows: {result.num_rows}, columns: {result.num_columns}")
    print(f"listed {args.published_from} to {args.published_to}: {len(listed)} decisions, "
          f"{len(present)} present, {len(missing)} missing")
    print(f"publication date disagreements: {disagreements}")
    print(f"repaired: {repaired}, masked: {masked}, "
          f"duplicates: {sum(r['duplicate_of'] is not None for r in rows)}")
    if skipped:
        print(f"WARNING: no court list for {len(skipped)} publication days ({skipped[0]} to {skipped[-1]}). "
              "They rely on the source publication_date, which is incomplete before about 2026-05-19.",
              file=sys.stderr)
    if broken:
        print(f"WARNING: {len(broken)} rows keep a broken text (text_source='broken'): {', '.join(broken)}",
              file=sys.stderr)
    print(f"output: {args.out}")
    print(f"sha256: {file_sha256(args.out)}")


if __name__ == "__main__":
    main()
