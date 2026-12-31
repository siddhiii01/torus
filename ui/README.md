# Torus UI

A small web page for Torus on this computer.

Start it by double-clicking `ui/start.bat`, or from the repo folder:

```powershell
.venv\Scripts\python.exe ui\server.py
```

It opens `http://127.0.0.1:8090`. Use `--port 8091` if that port is taken.

- **Main page**: a table with every uploaded run, and the newest command-line run of
  each PDF. The three dots
  view or download the PDF, Excel and JSON, or delete the line.
- **+ Add document**: runs the PDF and shows the seven steps. Two PDFs are
  run at the same time (`PARALLEL_RUNS` in `store.py`); others wait. Stop ends a run.
- **Result**: PDF on the left, all template columns on the right. The page button
  beside a value shows the PDF page it was read from.

**Confidence**: how sure the model was of the weakest part of a value, from the saved
readings. Values worked out by a rule, such as the page count, have none.

**DEB values** are not shown. `ui/deb.py` still compares a run with the client's checked
workbook (`/api/runs/<id>/deb`), for checking accuracy.

Good to know:

- The same PDF can be uploaded again; each run is a line of its own.
- Earlier runs come from the `output*` folders beside the repo, when the PDF is
  still in `input`. Rebuilt workbooks (no `_stages.json`) are not listed.
- Uploads and their results are kept in `TORUS_DATA_DIR/ui/runs`, outside the repo.
- The method is chosen for each upload. **DEB 73 fields** runs `torus run --template
  deb_v1 --ask-fields`. **DEB 73 fields + second look** adds
  `--second-look`: short prompts, and doubtful values are read once more (below 90%
  sure, or a number that fails its check or differs from another page).
  **All fields** runs it with `--all-fields`: every label and value
  of every page, no columns filled. The
  methods are listed in `METHODS` in `store.py`. They use the model server set in `.env`, like any run.
- Delete erases an uploaded PDF and its results. A run made on the command line is
  only taken off the table; its files stay where they are.
- Closing the window stops a run. "Run again" continues from the pages already read.
- There is no login: the page answers only on this computer.
