# Setup and model requirements

This is the only place where hardware matters. The pipeline itself runs on any machine. Each machine simply enables the models it can run. Run `torus doctor` (available from Phase 0) to see what your machine can run.

## 1. Base setup (every developer)

```bash
git clone https://github.com/siddhiii01/torus.git
cd torus
git checkout dev-sid
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

Until optional model extras are needed, the editable install above is enough. The legacy `requirements.txt` remains for the pre-`src/torus` scripts only.

Local checks (same as CI):

```bash
ruff format src tests && ruff check src tests
mypy src
pytest -m "not model"
```

GitHub Actions runs those three steps on every push and pull request (Python 3.12). Tests marked `@pytest.mark.model` are skipped in that job.

Environment variables (put them in `.env`, which is git-ignored):

| Variable | Purpose |
|---|---|
| `TORUS_DATA_DIR` | Real documents, test sets, corrections and training data. **Outside the repo.** Encrypted disk recommended. |
| `TORUS_MODEL_DIR` | Model weights cache. Outside the repo, on a disk with space (see sizes below). |
| `HF_HOME`, `DOCTR_CACHE_DIR` | Point these inside `TORUS_MODEL_DIR`. |
| `TORUS_LLM_URL` | Local model server for VLMs/LLMs (vLLM or Ollama), e.g. `http://localhost:11434`. Must be local or internal. |
| `TORUS_REMOTE_LLM_URL`, `_API_KEY`, `_ID`, `_MODEL` | Optional remote OpenAI-compatible Gemma. When the URL is set it replaces the local model for reading, localization, page classification and mapping, and **document content is sent to it**. Copy `.env.example` to `.env`, fill it in, then run `python -m torus.core.remote_llm` to check it. |
| `TORUS_REMOTE_LLM_TIMEOUT_S` | Longest wait for one remote answer, in seconds (default 900). A request that runs out of time is tried once more. |

### `TORUS_DATA_DIR` layout

Create the folder **outside** the git checkout (example: `%USERPROFILE%\torus-data` on Windows, `~/torus-data` on Linux/macOS), then:

```bash
# Windows PowerShell
setx TORUS_DATA_DIR "$env:USERPROFILE\torus-data"
# Linux / macOS
export TORUS_DATA_DIR="$HOME/torus-data"
```

Expected tree (create empty dirs as needed; do not put any of this in git):

```text
$TORUS_DATA_DIR/
  README.md                 # optional local note
  testsets/<set>/<case>/    # labelled eval cases (Phase 1+)
    source.pdf
    expected.json           # column → value rows (no other doc text dumps)
    meta.json               # split (dev|hidden), tags — metadata only
  corrections/              # review decisions (Phase 9+)
  training/                 # crops + labels for fine-tune jobs (Phase 10+)
  legacy/deb/               # bake-off cases moved out of the repo in P0.8
    cases/<slug>/source.pdf
    cases/<slug>/gold.json
    cases/<slug>/meta.json
    raw/                    # client spreadsheets, never committed
```

Full case schema, validation rules and synthetic mini-set notes:
[`docs/TESTSET_FORMAT.md`](TESTSET_FORMAT.md). Validate with
`torus.eval.validate_case_dir` / `validate_testset`.

Label new packs locally with `torus label` (or the optional Streamlit UI under
the `review` extra). See the Labelling section in `docs/TESTSET_FORMAT.md`.

Rules:

- The repo `data/` directory is a stub (`data/README.md` only). Pre-commit blocks PDFs, images, spreadsheets and JSON under `data/`, `samples/`, and `**/fixtures/real/`.
- Never commit real documents, page images, OCR text, crops or answer keys.
- **Purging past customer files from git history needs explicit owner approval.** Working-tree removal and `git rm --cached` are enough for day-to-day safety; history rewrite is a separate, approved step.

Tesseract is a system install (Windows: UB Mannheim build. Linux: `apt install tesseract-ocr`). Add `tesseract-ocr-tam` and other language packs as needed.

## 2. Optional model stacks

Install only what your machine can run:

```bash
pip install -e ".[doctr]"      # docTR
pip install -e ".[train]"      # fine-tuning (LoRA, datasets)
pip install -e ".[review]"     # review UI
```

For GPUs: install the CUDA build of torch that matches your driver **before** the extras.

## 3. Model requirements

The figures are approximate and come from public guides. Confirm them with `torus doctor` and the reader smoke tests, then correct this table. "4-bit" means quantised weights. Licences must be checked before production use.

### Classic OCR

| Model | Use | Min GPU memory | CPU-only | Disk | Licence |
|---|---|---|---|---|---|
| Tesseract 5 | printed text, second opinion | none | yes | <100 MB | Apache 2.0 |
| docTR (fast_base + crnn / parseq) | printed text and layout | none (GPU optional) | yes, slower | ~150 MB | Apache 2.0 |

### Small handwriting and character readers

| Model | Use | Min GPU memory | CPU-only | Disk | Licence |
|---|---|---|---|---|---|
| TrOCR base (handwritten/printed) | handwritten line and field crops | 2 GB | yes, slow | ~1.3 GB | MIT |
| PARSeq | short text crops | 1 GB | yes | ~100 MB | Apache 2.0 |
| Character-cell model (ours) | one character per comb box | none | yes | <50 MB | ours |

Handwriting line readers (P5.6, family `handwriting`, `enabled: false` until bake-off):

- `trocr_handwritten`: `pip install -e ".[vlm]"`. Weights load offline (`local_files_only`). Put `microsoft/trocr-base-handwritten` in the HF cache under `HF_HOME`, or set `model:` in `config/local.yaml` to a folder under `TORUS_MODEL_DIR`. Decoding is constrained by the field's charset and length.
- `parseq_handwritten`: `pip install -e ".[doctr]"`. docTR's `parseq` recogniser, cached under `DOCTR_CACHE_DIR`. docTR cannot constrain decoding, so the charset hint is not applied.

Reader name: `char_cell` (family `char_cell`, `enabled: false` until bake-off).
Inference is NumPy-only (no torch). Weights path in config: `char_cell/v1.npz`
under `TORUS_MODEL_DIR`. Train first on synthetic glyphs, then on public EMNIST:

```bash
# Synthetic only (no download; good for smoke / CI-like machines)
python -m torus.readers.char_cell train --source synth --out char_cell/v1.npz

# Public EMNIST (needs: pip install -e ".[train]")
python -m torus.readers.char_cell train --source emnist --out char_cell/v1.npz
# or both:
python -m torus.readers.char_cell train --source both --out char_cell/v1.npz
```

Relative `--out` resolves under `TORUS_MODEL_DIR`. EMNIST cache goes under
`TORUS_MODEL_DIR/cache/emnist` (or `TORUS_DATA_DIR` / `HF_HOME`), never into git.
Later phases fine-tune on review corrections (P10); do not point training at
customer documents from this command.

### Page reading mode

`layout.vision_localization.mode` in `config/pipeline.yaml` sets how the vision model reads a page.
`transcribe` cuts the page into overlapping pieces (`tile_rows`, `tile_cols`, `tile_overlap`), has the
model copy every label and answer, and matches labels to columns using each field's `pdf_labels`. The
evidence box is the whole piece. `boxes` asks the model to draw a box per field and reads each box
again; use it only with a model that places boxes accurately. A field found with several different
values keeps all of them, separated by ` | `, as `needs_review`.

Before transcription, `preprocess.comb_lines` erases printed character-box walls
from the copy sent to the model. Set `enabled: false` in `config/pipeline.yaml`
to send the page with its boxes.
`preprocess.levels` then darkens the ink and whitens the paper on that copy.

`torus run ... --out <folder>` writes `<input name>_output.xlsx` and
`<input name>_logs.txt` for each input, plus one shared `template.xlsx`, and
replaces them on the next run.

### Local multimodal reader

The configured field reader is `local_vlm` (`general_vlm` family). When `TORUS_REMOTE_LLM_URL` is set,
the remote model named in `TORUS_REMOTE_LLM_MODEL` replaces every model tag in `config/`, and page
images are sent to that server. Otherwise the reader uses the local Ollama endpoint in
`TORUS_LLM_URL`, as described here. The local model is `gemma4:26b`; `gemma4:e4b` is the planned faster
fallback, and `mistral-small3.x` may be evaluated as an optional second opinion. Before using a tag,
verify its exact name and `vision` capability with `ollama show <tag>`. Models must already be
available locally; Torus does not download them.

The reader name is provider-neutral while the configured model tag selects the local model. The same
reader handles field-crop reading and page-level localization. The configured mode is `transcribe`
(`layout.vision_localization` in `config/pipeline.yaml`): each page is cut into overlapping strips, the
model copies every label and answer, and Torus matches the labels to columns in code. Tesseract, when
installed, then looks for each answer on the page to give its exact place and a second reading. The
older `boxes` mode, in which the model proposes boxes that are read again, is still available.
Without a calibrator a value is confirmed only by
`confidence.confirm_by_rule` (currently on): both readers read the same text, its checks pass, the
model was sure of it, and no other answer competes. Everything else goes to review.

`client_rules` in `config/templates/deb_v1.yaml` are the client's own rules (names, house numbers,
cities, constitution, business columns). They run after everything else, so a value they set always goes
to review. They are on trial: measured on credit card files only and not yet accepted by the client.
`only_written: true` in the same file switches them off, together with every other worked-out value.

Crop transcription uses one structured JSON response per field, temperature zero, and a small output
budget. Crops are resized proportionally when needed, then padded to square without stretching or
hard binarization. The first request uses `TORUS_VLM_TIMEOUT_S` (default 600 seconds); after successful
reads, the timeout adapts to three times the median of recent crop latencies plus 15 seconds, capped
at that configured maximum, with a 120-second minimum. `TORUS_VLM_NUM_PREDICT` defaults to 128 and
`TORUS_OLLAMA_KEEP_ALIVE` defaults to `5m`. `TORUS_VLM_CROP_MAX_SIDE` defaults to 1400 pixels;
downscaling preserves aspect ratio.

The local VLM reader runs crops sequentially. On CPU-only Yotta, configure the Ollama server process
with `OLLAMA_MAX_LOADED_MODELS=1` and `OLLAMA_NUM_PARALLEL=1`; Torus does not manage or restart the
Ollama process.

For a machine-specific override, use the git-ignored `config/local.yaml` (or `config/local.yml`):

```yaml
readers:
  local_vlm: true
reader_models:
  local_vlm: gemma4:26b
vision_localization: true
```

Non-VLM voters are configured separately: Tesseract and docTR for print, and TrOCR/PARSeq for
handwriting. Their availability and hardware requirements are checked independently.

### Field mapper

The mapper (P8.3) remains disabled. Do not enable it as part of the current Gemma reader work.
When implemented for use, it must target a local endpoint only; cloud APIs are not supported.

## 4. Page classifier (Phase 3)

Configured in `config/pipeline.yaml` under `classify`:

| Strategy | What it needs | Notes |
|---|---|---|
| `trained` | Optional weights JSON under `TORUS_MODEL_DIR` | Image + text-cue features; NumPy only. Without weights, a cue/visual prior runs. Train with `python -m torus.classify train --manifest … --out page_clf.json` (images under `TORUS_DATA_DIR`). |
| `vlm` | Local server in `TORUS_LLM_URL` + `classify.vlm.model` | Zero-shot prompt from `config/page_types.yaml`. Uses the existing `vlm` extra only if you later swap in an in-process transformers client; the default client is stdlib HTTP to localhost/internal. |
| `vote` (default) | Either or both of the above | Agreement boosts confidence; disagreement applies a penalty. Missing models are skipped, never a crash. |

No new pip extras are required for the default classify path.

## 5. Choosing what to enable

1. Run `torus doctor`. It lists every reader in `config/readers.yaml` as `ready`, `can run (weights missing)` or `not supported here`.
2. Download weights only for readers your machine supports (`torus models pull <name>`, from Phase 5).
3. Set `enabled: true` for them in your **local** override file `config/local.yaml` (git-ignored). The shared `config/readers.yaml` defines defaults for the team.
4. Fewer readers is fine for development. Confidence will be lower and more fields go to review, but nothing breaks. Official evaluation numbers are produced on the team's evaluation machine with the full default set.

## 6. Where the weights go

Never inside the repo. Use `TORUS_MODEL_DIR` on a disk with enough space (the full reader set needs roughly 100–150 GB, excluding the 235B model). On a laptop with a small system drive, point it to a secondary drive.

## 7. Throughput per hardware profile (service load test)

Measured with `python -m torus.service loadtest` (synthetic packs, real worker
processes, shared queue). Add a row per machine you test; the report written to
`reports/load/latest.md` has the full detail. Numbers apply only to the reader set
listed.

| Profile | Readers enabled | Workers | Pack sizes (pages) | Packs/h | Pages/h | Service p50 / p95 |
|---|---|---|---|---|---|---|
| i5-1235U (12 threads), 15.7 GB RAM, no GPU, Windows 11 | none (pipeline overhead only) | 2 | 4, 8 (6 packs) | 61 | 367 | 99 s / 153 s |

Read this carefully: with no reader enabled this is the cost of ingest,
preprocessing, layout and classification alone, on a laptop CPU. Throughput with
the real reader set (and a GPU) must be measured on the target hardware before
capacity planning; do not extrapolate from this row. The `deb_v1` template was
used. Run to completion (6 of 6 packs succeeded, none timed out).
