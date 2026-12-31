# Torus UI

A small web page for Torus on this computer.

Start it by double-clicking `ui/start.bat`, or from the repo folder:

```powershell
.venv\Scripts\python.exe ui\server.py
```

It opens `http://127.0.0.1:8090`. Use `--port 8091` if that port is taken.

- **Main page**: a table with the newest finished run of every PDF. The three dots
  view or download the PDF, Excel and JSON, or delete the line.
- **+ Add document**: runs the PDF and shows the seven steps. Two PDFs are
  run at the same time (`PARALLEL_RUNS` in `store.py`); others wait. Stop ends a run.
- **Result**: PDF on the left, all template columns on the right. The page button
  beside a value shows the PDF page it was read from.

- **Logs**: the black window shows the log of every run as it happens, with the PDF's name
  in front. The full log is `<name>_logs.txt` in the run's folder.
- **Times and tokens** (three dots): when each step started and ended, how many input and
  output tokens the AI used in it, and the total from upload to finish. The download is
  `<name>_times.csv`, with one line per page for steps 4 and 5. The AI reads the page in
  step 4; step 5 only checks what it read.

**DEB values**: the client's checked workbook (`Torus Documentation/DEB*.xlsx` beside
the repo) is shown next to the extracted values. The account is found by the file name,
or by the customer's name with other details (pages, PIN, phone, ID). Capitals, spaces
and punctuation do not count as a difference; other spellings do.

Good to know:

- A file is run once. The same PDF, or another PDF with the same file name, is refused
  while it is in the table; delete the line to run it again.
- Earlier runs come from the `output*` folders beside the repo, when the PDF is
  still in `input`. Rebuilt workbooks (no `_stages.json`) are not listed.
- Uploads and their results are kept in `TORUS_DATA_DIR/ui/runs`, outside the repo.
- The method is chosen for each upload. **DEB 73 fields** runs `torus run --template
  deb_v1 --ask-fields`. **All fields** runs it with `--all-fields`: every label and value
  of every page, no columns filled. One PDF can be in the table once per method. The
  methods are listed in `METHODS` in `store.py`. They use the model server set in `.env`, like any run.
- Delete erases an uploaded PDF and its results. A run made on the command line is
  only taken off the table; its files stay where they are.
- Closing the window stops a run. "Run again" continues from the pages already read.
- There is no login: the page answers only on this computer.
