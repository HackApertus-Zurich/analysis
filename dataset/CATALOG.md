# Data catalog: Swiss Federal Supreme Court judgements, Jul 2025 to Jun 2026

## Dataset

| Property | Value |
|---|---|
| File | `bger_2025-07_2026-06.parquet` |
| Format | Apache Parquet, zstd compression |
| Size | 24,278,191 bytes |
| SHA-256 | `88442b55d30e61be148ef70821595d19caa89c8d6abcee3130699f347386f4d1` |
| Rows | 7,799 (one per published record) |
| Distinct judgements | 7,780 (`duplicate_of IS NULL`) |
| Columns | 29 |
| Court | Federal Supreme Court (`bger`), all divisions |
| Decision dates | 2025-07-01 to 2026-06-30 |
| Publication window | All 2,011 decisions the court released from 2026-04-01 to 2026-06-30 |
| Languages | German 4,815, French 2,587, Italian 397 (`language_detected`) |
| Text length in characters | min 1,318, median about 11,600, max 392,688 |
| Built | 2026-11-27 |

Rows are sorted by `decision_date`, then `decision_id`.

## Source and licence

| Property | Value |
|---|---|
| Primary source | [voilaj/swiss-caselaw](https://huggingface.co/datasets/voilaj/swiss-caselaw) on Hugging Face, the bulk dataset of [OpenCaseLaw](https://opencaselaw.ch/cli/) |
| Source file | `data/bger.parquet` at revision `35b17aa9c3fad71011b72f78f6ab79650ec0cf96` |
| Source SHA-256 | `d2b2df1dedb05c62d91d834ddb6ba8084c31fae61a427fd4541a72ed35bb3711` |
| Publication dates | Daily lists of new decisions on search.bger.ch for 2026-04-01 to 2026-06-30, in `src/dataset/snapshot/publication_lists.csv` |
| Repaired texts | search.bger.ch document pages for 3 rows (`text_source = 'bger_html'`), in `src/dataset/snapshot/repairs.jsonl` |
| Original publisher | Swiss Federal Supreme Court |
| Licence declared by the source dataset | CC0-1.0 |

The texts are anonymised judgements. They name judges, clerks and lawyers.

## Publication window

Filter on `publication_date_source = 'bger_list'` to get the decisions the court released from
2026-04-01 to 2026-06-30.

| Publication month | Rows | `branch = 'sozialversicherung'` |
|---|---|---|
| 2026-04 | 645 | 143 |
| 2026-05 | 658 | 135 |
| 2026-06 | 708 | 140 |
| Total | 2,011 | 418 |

Their decision dates range from 2026-01-12 to 2026-06-22. The window holds no duplicates.

A range filter on `publication_date` returns 2,012 rows. The extra row is `bger_2C_295_2026`,
which the source dates 2026-06-04 and the court's list for that day does not contain.

## Reproduce

```bash
uv run src/dataset/build_dataset.py
```

A default run downloads the pinned source file (about 925 MB, cached in `~/.cache/bger-dataset`),
reads the court data from `src/dataset/snapshot/`, and rewrites the dataset file. It contacts Hugging
Face alone. Two default runs give the SHA-256 above.

| Option | Effect |
|---|---|
| `--revision main` | Use the latest source file |
| `--decided-from`, `--decided-to` | Decision date window |
| `--published-from`, `--published-to` | Publication window. Days outside the snapshot are fetched from search.bger.ch |
| `--out` | Output path. The default name does not change with the windows |
| `--refresh-court` | Fetch all court data live instead of the snapshot |
| `--skip-court` | No court requests. Days outside the snapshot rely on the source `publication_date` |
| `--allow-missing` | Write the file even if a listed decision is absent from the source |

search.bger.ch has bot protection that can block scripted requests. The live court fetching of
this script has not completed a run against the site.

## Build steps

1. Select rows of the source file with `decision_date` from 2025-07-01 to 2026-06-30, plus rows
   the court listed as published in the publication window.
2. Set `publication_date` from the court's lists for listed rows, matched on docket number and
   decision date, and record the origin in `publication_date_source`.
3. Replace the text of rows whose source text is a bger.ch navigation or "document not found"
   page (`bger_5A_322_2025`, `bger_7B_1308_2024`, `bger_7B_763_2025`) with the text of the `div`
   elements with class `para` on the court's page. For these rows `text_length` and `scraped_at`
   are updated and `content_hash` is empty.
4. Mask the social insurance (AHV) number in the text of `bger_4A_106_2025` as
   `756.xxxx.xxxx.xx`, the form shown on bger.ch, and empty its `content_hash`.
5. Add `text_source`, `duplicate_of` and `language_detected`.
6. Drop the 16 columns that are empty in every selected row: `docket_number_2`, `regeste`,
   `abstract_de`, `abstract_fr`, `abstract_it`, `decision_type`, `judges`, `clerks`,
   `collection`, `appeal_info`, `pdf_url`, `bge_reference`, `external_id`, `source`,
   `source_id`, `source_spider`.

All other values are as delivered by the source.

## Columns

"Filled" counts non-null rows out of 7,799. Dates are strings in `YYYY-MM-DD` form.

| Column | Type | Filled | Meaning |
|---|---|---|---|
| `decision_id` | string | 7,799 | Unique key, for example `bger_4A_106_2025`. 20 keys carry a `-D<date>` suffix |
| `court` | string | 7,799 | Always `bger` |
| `canton` | string | 7,799 | Always `CH` |
| `chamber` | string | 7,799 | Division name, 26 spelling and language variants |
| `branch` | string | 7,799 | `straf`, `zivil`, `oeffentlich`, `sozialversicherung` |
| `proceeding_type` | string | 7,795 | Type of appeal or request, 8 values |
| `procedural_code` | string | 7,795 | `bgg` |
| `appealed_court_raw` | string | 6,990 | Lower court as written in the judgement |
| `appealed_date` | string | 6,989 | Date of the appealed ruling |
| `appealed_docket` | string | 6,318 | Docket of the appealed ruling |
| `docket_number` | string | 7,799 | For example `8C_613/2025`. 7,780 distinct values |
| `decision_date` | string | 7,799 | Date of the judgement |
| `publication_date` | string | 2,473 | Date of publication by the court |
| `marked_for_publication` | boolean | 659 | Flag for the official BGE collection, true on 23 rows |
| `language` | string | 7,799 | Language label from the source, wrong on 45 rows |
| `title` | string | 7,751 | Subject line |
| `legal_area` | string | 6,071 | Free text legal area, 129 values |
| `full_text` | string | 7,799 | Complete judgement text, paragraphs separated by blank lines |
| `outcome` | string | 7,523 | `dismissed`, `inadmissible`, `approved`, `partial_approval`, `moot`, `consolidated` |
| `source_url` | string | 7,799 | Page on bger.ch |
| `cited_decisions` | string | 7,799 | JSON array of cited references, `[]` on 113 rows, may include the row's own docket |
| `scraped_at` | string | 7,799 | Retrieval timestamp of the text |
| `content_hash` | string | 7,795 | Hash assigned by the source |
| `has_full_text` | boolean | 7,799 | Always true |
| `text_length` | int32 | 7,799 | Characters in `full_text` |
| `text_source` | string | 7,799 | `hf_parquet` (7,796) or `bger_html` (3) |
| `duplicate_of` | string | 19 | `decision_id` of the record to keep for the same judgement |
| `language_detected` | string | 7,799 | `de`, `fr` or `it`, from stopword counts in `full_text` |
| `publication_date_source` | string | 2,473 | `bger_list` (2,011) or `hf_parquet` (462) |

## Distribution

| Decision month | Rows | With `publication_date` |
|---|---|---|
| 2025-07 | 537 | 0 |
| 2025-08 | 530 | 0 |
| 2025-09 | 683 | 1 |
| 2025-10 | 715 | 4 |
| 2025-11 | 637 | 1 |
| 2025-12 | 589 | 6 |
| 2026-01 | 616 | 10 |
| 2026-02 | 668 | 33 |
| 2026-03 | 728 | 498 |
| 2026-04 | 677 | 675 |
| 2026-05 | 646 | 629 |
| 2026-06 | 773 | 616 |

| `branch` | Rows |
|---|---|
| `straf` | 2,456 |
| `zivil` | 2,311 |
| `oeffentlich` | 1,546 |
| `sozialversicherung` | 1,486 |

## Known limitations

- Filter on `language_detected`, not `language`.
- Filter on `duplicate_of IS NULL` to count each judgement once. It excludes 18 records with a
  text identical to another record of the same docket, and the original version of
  `7B_1356/2025`, which has a corrected version ("Berichtigtes Urteil") dated 2026-03-18 in
  `decision_date`.
- `bger_6B_920_2025-D20260210` is the only record of its docket in this dataset. The source file
  also holds `bger_6B_920_2025` with the same text and the date 2022-02-10, outside the window.
- `legal_area` mixes German, French and Italian labels, is empty on 1,728 rows and contains
  some non-category strings. It is not a reliable filter for accident insurance on its own.
- `publication_date` is complete for the publication window and empty on 5,326 rows. Do not
  use it to filter releases before 2026-04-01 or after 2026-06-30.
- The source file can hold identifiers that bger.ch masks. It contains the full insurance
  number in 4A_106/2025, which this dataset masks. The identifier scan below covers set
  patterns only, so other anonymisation gaps are possible.
- Text from bger.ch pages can differ in spacing, superscripts and stray page numbers.

## Quality checks

| Check | Result |
|---|---|
| Source file checksum against Hugging Face | Match |
| `decision_id` set against `ocl decisions search --court bger --date-from 2025-07-01 --date-to 2026-06-30 --no-collapse` | 7,799 on both sides, no difference |
| Text of 30 random rows against the `div.para` text on bger.ch (fixed seed) | Word sequence similarity 0.9986 to 1.0 |
| Text of 4A_106/2025 against the saved bger.ch page, before masking | Differs in the insurance number alone |
| Pattern scan for AHV numbers after masking | No match |
| Old 11 digit AHV format and Swiss IBAN | One match each, both also shown on bger.ch |
| Rows with a full birth date | 471, and all hits in 12 sampled rows are also shown on bger.ch |
| `language_detected` against the judgement header, where the header states a language | No disagreement |
| Decisions on the court's daily lists for 2026-04-01 to 2026-06-30 found in the dataset | 2,011 of 2,011 |
| Court list date against the source `publication_date`, where both exist | No disagreement on 991 rows |
| Completeness for releases outside that window against the court's lists | Not checked |

## Coverage of `judgements/`

The reference set is the union of the 55 summary files in `judgements/` and the Federal Supreme
Court entries of `BG_Urteile_2025_Q4_2026_Q1.xlsx`.

| Measure | Value |
|---|---|
| Summary files | 55 |
| Spreadsheet entries that are Federal Supreme Court dockets | 59 |
| In both | 32 |
| Distinct reference judgements | 82 |
| Found in the dataset by `docket_number` | **82 of 82** |
| Summary files whose stated decision date matches `decision_date` | 55 of 55 |
| Decision date range of the reference judgements | 2025-07-09 to 2026-03-30 |
| Branch of the reference judgements | `sozialversicherung` 81, `zivil` 1 |

One spreadsheet entry, "Entscheid des Kantonsgerichts Basel-Landschaft vom 5. Februar 2026", is
a cantonal decision and outside the scope of this dataset. The entry "BGer-Urteil 458/2025 vom
18. November 2025" is counted as 8C_458/2025. The 27 reference judgements that appear in the
spreadsheet alone have no stated decision date. The quarter in the spreadsheet column
"Jahr / Quartal" matches `decision_date` for all 59 entries.

11 reference judgements were published from April to June 2026. None was decided in those
months.

## Usage

```bash
uv run --with duckdb python -c "
import duckdb
print(duckdb.sql('''
  SELECT docket_number, decision_date, language_detected, title
  FROM 'dataset/bger_2025-07_2026-06.parquet'
  WHERE publication_date_source = 'bger_list' AND branch = 'sozialversicherung'
  ORDER BY publication_date DESC LIMIT 10'''))
"
```
