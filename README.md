# Torus

Local document engine: any PDF or image → fill the columns of a client Excel template.

Confirmed values need independent agreeing signals; uncertain values go to human review. Quality target: zero silent errors.

## Install

See [docs/SETUP.md](docs/SETUP.md) for environment variables, hardware notes, and optional model stacks.

```bash
git checkout dev-sid
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

Optional extras (install only what the machine can run):

```bash
pip install -e ".[doctr]"
pip install -e ".[vlm]"
pip install -e ".[train]"
pip install -e ".[review]"
```

## Run a PDF through the pipeline

Torus currently takes a local PDF/image path (or a folder of supported files); it does not provide
a browser upload screen. For one file, use the configured template and, optionally, the client's
Excel template:

```powershell
py -3.12 -m torus run <pdf-path> --template <template-id> `
  --template-xlsx <client-template.xlsx> --out <output-folder>
```

The processing flow is:

1. **Load pages:** the CLI discovers inputs and the ingest stage renders PDF pages or loads images
   into the internal `Document`/`Page` model. Usable embedded PDF text is retained as a signal.
2. **Prepare and route:** orientation, geometry and image-quality preprocessing run before page
   classification and row/person assignment. Blank pages are skipped.
3. **Find configured fields:** layout regions and OCR word boxes are matched against the field
   labels/synonyms in the selected template. When enabled, the configured local vision-language
   reader (for example, Gemma) can propose label/value boxes directly from a page. Its proposals
   are checked by the existing normalized-box validation before they can be used.
4. **Read and validate:** readers transcribe value crops, consensus combines their readings, and
   configured validators check the candidates. Uncertain or unsupported values remain for review;
   the system does not silently promote a guess.
5. **Map and write:** observations plus their page/box evidence are mapped to the configured Excel
   columns. Torus writes a copy of the workbook with values, statuses and evidence; it does not
   replace the client's template.

Readers and models come from configuration. The vision model is either local (`TORUS_LLM_URL`) or, when
`TORUS_REMOTE_LLM_URL` is set, a remote server. **With the remote server, page images leave this
machine**; the run prints a warning and its log says which kind of server was used. See [docs/TESTING.md](docs/TESTING.md) for run
options and output details.

To print aggregate, metadata-only stage diagnostics after a full run, add `--stage-funnel`:

```powershell
py -3.12 -m torus run <pdf-or-folder> --template <template-id> `
  --template-xlsx <client-template.xlsx> --out <output-folder> --stage-funnel
```

This prints field counts at each pipeline stage, crop/validator/Gemma-box outcome totals, the three
largest stage drops, and page types whose OCR completed with zero words. The counts are measured;
stage drops are arithmetic differences. It suppresses per-file progress and debug-file output.
Do not use `--debug-content` for a metadata-only run.

## Agent rules

Read [AGENTS.md](AGENTS.md) before changing code. Work is picked from [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md).
