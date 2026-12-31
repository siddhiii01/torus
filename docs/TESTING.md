# Testing Torus

Commands below were checked against each tool's `--help`. Run from the repo root. Set
`TORUS_DATA_DIR` first (see `docs/SETUP.md`).

## 1. Automated tests (no models, no data)

```
python -m pytest -m "not model" -q
python -m ruff check .
python -m mypy src
```

The suite uses synthetic documents only. Tests marked `model` need installed weights and are skipped
otherwise (`python -m pytest -m model`).

## 2. What can run on this machine

```
python -m torus doctor
```

Lists extras, hardware and which readers can run. All readers are disabled by default. Enable one per
machine in `config/local.yaml` (git-ignored):

```yaml
readers:
  tesseract_printed: true
```

## 3. Run the pipeline on a file or folder

```
python -m torus run <pdf-or-folder> --template deb_v1 --out <output-folder>
python -m torus run <pdf> --template deb_v1 --template-xlsx "<client.xlsx>" --out <output-folder>
```

The second form fills a copy of the client's workbook and keeps its formatting. The workbook gets a
`torus_evidence` sheet with the OCR-matched PDF label, configured Excel column, status, confidence
and evidence per cell, plus a `Torus Review` sheet for fields needing review. A blank PDF label means
no label was recorded for that field; check its status and reason. Progress prints to stderr.
Without a calibrator (`--calibrator` or `TORUS_MODEL_DIR/calibration/calibrator.json`) nothing is
`confirmed`.

For an aggregate-only diagnostics run, add `--stage-funnel` to a full run. It suppresses per-file
progress and debug logs, prints stage survivor counts, the three largest measured-count drops, and
page types with zero OCR words. Funnel counts and zero-word page counts are measured; drop counts
are arithmetic differences. It cannot be combined with `--ocr-only` or `--debug-content`.

During a run, progress also reports label-match decisions, value-box coordinates, and per-reader
character counts so extraction failures can be located. It never prints OCR text or recognized values.

All scored template fields are searched on every page; page-type classification no longer filters
field lookup. Classification remains available for person/row context. Label matching uses exact
headers and synonyms first, then the local character n-gram similarity fallback.

Time one page first. Extract it into a temporary folder, not into the repo.

## 4. Template import

```
python -m torus.output.template sync "<client.xlsx>" <template_id> --sheet "<sheet>" --header-row 2 --dry-run
```

Drop `--dry-run` to write `config/templates/<template_id>.yaml`. Only headers are read.

## 5. Labelling and review

```
pip install -e ".[review]"
python -m torus label --pdf <pdf> --set <set> --case <case> --template deb_v1 --split dev
python -m torus review <bundle.json> [--port N] [--reviewer NAME]
python -m torus reexport <bundle.json> --template deb_v1 --out out.xlsx
python -m torus promote-review <bundle.json> ...
```

Note: `torus run` does **not** yet write a review bundle (see `docs/HANDOFF.md`), so `review`,
`reexport` and `promote-review` cannot be fed from a real run today.

## 6. Evaluation

```
python -m torus.eval run --set <set> --pred-dir <dir> --report reports/eval/<date>.md [--split dev|hidden]
python -m torus.eval diff <baseline.json> <candidate.json>
python -m torus.eval classify --set <set> --pred-dir <dir> --report <file>
python -m torus.eval locate   --set <set> --pred-dir <dir> --report <file>
python -m torus.eval readers  --set <set> --report <file> [--reader NAME]
```

`eval readers` is the reader bake-off (needs readers installed). `eval run` scores predictions you
already produced; there is no one-command "run and score" yet.

### Score real runs against labels

1. `python -m torus.eval label-sheet labels.xlsx --template deb_v1` writes an empty sheet. Keep it
   outside the repo. Type the correct answers: blank = not checked, `-` = the document has none.
2. `python -m torus.eval label-sheet labels.xlsx --template deb_v1 --import <pdf-folder> --set deb_dev`
   turns it into a test set under `TORUS_DATA_DIR`.
3. Run `torus run` on those PDFs once.
4. `python -m torus.eval readings --set deb_dev --readings-dir <output-folder> --report report.json`
   scores the saved readings: right, wrong, not found, review and silent errors, per column, field type
   and page type. It calls no model, so repeat it after every rule change. Reports hold numbers only.

Add `--confirm-by-rule` to measure automatic confirmation. If it shows **any** silent error (a wrong
value marked confirmed), set `confidence.confirm_by_rule: false` in `config/pipeline.yaml`.

## 7. Service

```
python -m torus.service serve | worker | loadtest | purge | verify-audit | bundle
```

`python -m torus.service loadtest` writes `reports/load/latest.md`. Docker files are in `deploy/` and
have not been built.

## 8. Learning loop

```
python -m torus.learn export | register | registry | promote
```

Needs reviewed corrections (none exist yet) and the `train` extra.

## Rebuild the Excel without calling the model

Every full run also saves `<name>_readings.json` beside the workbook: everything the
model read, before any decision. After changing labels or rules in `config/`, make
the workbooks again in seconds, with no page image sent anywhere:

```powershell
python -m torus rebuild ..\output --out ..\output_rebuilt
```

The file holds customer data, exactly like the workbook. It is git-ignored; keep it
outside the repo. A rebuild cannot change what was read, only where it is placed.

Extra sheets in each workbook: `Torus Columns` (one outcome for each of the 73
columns), `Torus Unmatched` (text that no column took, and pages not fully read),
`Torus Review` (alternatives and reasons).

## Find out why a column is empty

`<name>_stages.json` beside each workbook says what happened to every column on every page: matched,
label seen but nothing written, request failed, page skipped, or label not seen. It also holds the
settings used. It has counts and codes only.

## How long each step took, and its tokens

`<name>_times.csv` beside each workbook has the start, end and seconds of every step, with one line
per page for steps 4 and 5. The totals are also at the end of `<name>_logs.txt`. With `--resume` or
`--pages` it covers only the pages read in that run.

It also has the input and output tokens of each step, as counted by the remote model server (a page
image counts as input). Blank means that the step sent nothing to the model or that the server gave no
count. A local model is not counted. A request that failed or was cut off is not in the numbers.

## Continue a stopped run

A run saves its progress after every page. Repeat the same command with `--resume`: pages already read
with the same file and settings are not sent again. Pages that failed are tried again.

## Read a few pages again

`--pages 1,8,12` on a finished run (same file, settings and `--out`) reads only those pages again and
updates the workbook. The other pages keep their readings. The earlier readings are saved first as
`<name>_readings.before-<time>.json`. A new reading can also be worse: compare before keeping it.

## Faster runs

In `config/pipeline.yaml` under `layout.vision_localization`: `skip_empty_pieces` (on), `close_ups`
(`dense` or `never` sends fewer images, but may cost accuracy) and `max_concurrent_requests` (also in
`config/local.yaml`; 4 by default, set it to 1 if the model server refuses parallel requests).

## See what is sent to the model

Add `--save-images` to a run. Under `<out>/images/<file>/page_NN_<type>/`:

- `1_cleaned_page.jpg`: the page after clean-up.
- `2_sent_piece_N_of_M.jpg`: each full-width strip, as it is sent. Its left and right
  close-ups go in the same request and are saved beside it.
- `3_values_marked.jpg`: numbered values. Green is the value, orange is its printed
  label, blue is a piece. Positions come from Tesseract on this machine, not from the
  model, so a value it cannot place is listed without a rectangle.

These are customer documents: keep them outside the repo and delete them after use.

## Trial: ask for the fields instead of copying the page

`torus run <file> --template deb_v1 --out <new folder> --ask-fields` gives the model, for
each page, the fields of that page type with their descriptions. The model first lists what
is filled in on the page and then names the field of each answer, or none. Code accepts a
named field only if the value passes that field's checks (and its label is not in
`ask_not_labels`); otherwise the printed label is matched as usual. The second reader is not
used, so no cell is confirmed. Without the switch nothing changes.

- Use a separate `--out` folder, so the earlier results stay for comparison.
- `--resume` works, but only with pages read the same way. `--second-look` is refused.
- `torus rebuild` works on these readings too.
- Judge it by comparing both results with the correct values: count wrong to right and
  right to wrong. Invented values on pages without the field are the main risk.
- Only in this mode: the best supported answer is chosen first (known label, clearly
  read, Latin script), an identity card with another house number gets its own row, and
  a column whose answers were all rejected shows "Not found".

## Tick boxes and titles

A person's title and gender are compared in the same section (`title_check` in the template). When they
disagree, the gender is read again with `--second-look`; if it still disagrees, the cell keeps its value and its
reason starts with `CONFLICT: the title there is ...`. An identity card whose name resembles no other name in the
file is marked the same way. `torus rebuild` shows these notes on saved readings; a changed prompt needs a new run.

Columns with `tick_choices` in the template are also measured on the page (`layout/tick_row.py`): the boxes beside
the printed label are found and their ink compared. The measured choice is used only when exactly one box is marked
and the neighbouring answers agree on the section; a different reading of the model is kept under `set_aside`. This
needs Tesseract and happens while pages are read, so `torus rebuild` cannot add it to older readings.

An address that follows an employer's name (`workplace_labels`) is the workplace, but only in a file that also has a
home address. A date column stays empty when no reading is a real date, and dates are compared across pages however
they are written ("14/3/72" and "14/03/1972"). Unsure answers from nearly empty pages are not used.
