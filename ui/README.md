# Torus UI

A small web page for Torus on this computer.

Start it by double-clicking `ui/start.bat`, or from the repo folder:

```powershell
.venv\Scripts\python.exe ui\server.py
```

It opens `http://127.0.0.1:8090`. Use `--port 8091` if that port is taken.

- **Main page**: a table with the newest finished run of every PDF. The three dots
  view or download the PDF, Excel and JSON, or delete the line.
- **+ Add document**: runs the PDF and shows the seven steps. PDFs are run one at a time.
- **Result**: PDF on the left, all template columns on the right. The page button
  beside a value shows the PDF page it was read from.

Good to know:

- A file is run once. The same PDF, or another PDF with the same file name, is refused
  while it is in the table; delete the line to run it again.
- Earlier runs come from the `output*` folders beside the repo, when the PDF is
  still in `input`. Rebuilt workbooks (no `_stages.json`) are not listed.
- Uploads and their results are kept in `TORUS_DATA_DIR/ui/runs`, outside the repo.
- Uploads run as `torus run --template deb_v1 --ask-fields`; change `RUN_OPTIONS` in
  `store.py` for another way. They use the model server set in `.env`, like any run.
- Delete erases an uploaded PDF and its results. A run made on the command line is
  only taken off the table; its files stay where they are.
- Closing the window stops a run. "Run again" continues from the pages already read.
- There is no login: the page answers only on this computer.
