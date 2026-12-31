"use strict";

const app = document.getElementById("app");
let timer = 0; // the next status check
let visit = 0; // answers for a page already left are ignored
let closeMenu = () => {};

/** el("p.soft", {onclick}, child, ...) — text is always added as text, never HTML. */
function el(spec, props = {}, ...children) {
  const [tag, ...classes] = spec.split(".");
  const node = document.createElement(tag);
  if (classes.length) node.className = classes.join(" ");
  for (const [name, value] of Object.entries(props)) {
    if (name in node) node[name] = value;
    else node.setAttribute(name, value);
  }
  node.append(...children.filter((child) => child !== null));
  return node;
}

async function api(path, options) {
  let answer;
  try {
    answer = await fetch(`/api/${path}`, options);
  } catch {
    throw new Error("Torus UI is not running. Start it again with ui\\start.bat.");
  }
  const data = await answer.json();
  if (!answer.ok) throw new Error(data.error);
  return data;
}

/** The page is always new, but the program behind it only changes on a restart. */
async function checkVersion() {
  let old = false;
  try {
    const answer = await fetch("/api/status");
    old = !answer.ok || (await answer.json()).restart;
  } catch { return; } // not running: the page itself says so
  document.getElementById("restart").hidden = !old;
  document.body.classList.toggle("old", old);
}
checkVersion();
setInterval(checkVersion, 15000);

/** A tab left open would keep the old page after a change, so it reloads itself. */
let loadedPage = "";
async function reloadIfChanged() {
  try {
    const files = await Promise.all(["/app.js", "/style.css"].map((path) => fetch(path)));
    if (!files.every((file) => file.ok)) return;
    const now = (await Promise.all(files.map((file) => file.text()))).join("");
    const busy = location.hash === "#/upload" || document.querySelector("dialog");
    if (loadedPage && now !== loadedPage && !busy) location.reload();
    loadedPage ||= now;
  } catch { /* not running: tried again later */ }
}
reloadIfChanged();
setInterval(reloadIfChanged, 15000);

const post = (path) => api(path, { method: "POST", headers: { "X-Torus-UI": "1" } });
const errorBox = (error) => el("p.error", { role: "alert" }, error.message);
const back = () => el("a.button", { href: "#/" }, "← Back");
const STATE = { done: "Completed", running: "Running", queued: "Waiting", failed: "Stopped" };
const FIELD = {
  confirmed: "Confirmed", check: "Please check", missing: "Not found",
  client: "Client data", first_row: "On first row",
};

// --- three dots -------------------------------------------------------------

const KINDS = [["pdf", "PDF"], ["excel", "Excel"], ["json", "JSON"], ["times", "Times and tokens"]];
const fileLink = (run, kind) => `/api/runs/${run.id}/download/${kind}`;

/** onDeleted runs after the line is deleted or its run stopped. */
function dots(run, onDeleted) {
  const button = el("button.dots", {
    type: "button", title: "View, download or delete", "aria-label": `Options for ${run.name}`,
    "aria-haspopup": "menu", "aria-expanded": "false",
  }, "⋮");
  button.onclick = (event) => {
    event.stopPropagation();
    const wasOpen = button.getAttribute("aria-expanded") === "true";
    closeMenu();
    if (wasOpen) return;
    const kinds = run.state === "done" ? KINDS : KINDS.slice(0, 1);
    const item = (href, label, more = {}) => el("a", { role: "menuitem", href, ...more }, label);
    const menu = el("div.menu", { role: "menu" },
      ...kinds.map(([kind, label]) => item(`#/view/${run.id}/${kind}`, `View ${label}`)),
      el("hr"),
      ...kinds.map(([kind, label]) => item(fileLink(run, kind), `Download ${label}`, { download: "" })),
      run.state === "done" ? item(fileLink(run, "all"), "Download all (ZIP)", { download: "" }) : null);
    if (run.state === "queued" || run.state === "running") {
      menu.append(el("hr"), el("button.danger", {
        type: "button", role: "menuitem",
        onclick: () => post(`runs/${run.id}/stop`).then(onDeleted, (error) => alert(error.message)),
      }, "Stop"));
    }
    if (run.state === "done" || run.state === "failed") {
      menu.append(el("hr"), el("button.danger", {
        type: "button", role: "menuitem", onclick: () => askDelete(run, onDeleted),
      }, "Delete"));
    }
    menu.onclick = (e) => { e.stopPropagation(); closeMenu(); };
    document.body.append(menu);
    const box = button.getBoundingClientRect();
    const top = Math.min(box.bottom, innerHeight - menu.offsetHeight - 8);
    menu.style.top = `${Math.max(4, top)}px`;
    menu.style.left = `${Math.max(4, box.right - menu.offsetWidth)}px`;
    button.setAttribute("aria-expanded", "true");
    menu.querySelector("a").focus({ preventScroll: true });
    closeMenu = () => {
      menu.remove();
      button.setAttribute("aria-expanded", "false");
      closeMenu = () => {};
    };
  };
  return button;
}

function askDelete(run, onDeleted) {
  const yes = el("button.delete", { type: "button" }, "Delete");
  const no = el("button", { type: "button" }, "Cancel");
  const note = el("div");
  const box = el("dialog", { "aria-label": `Delete ${run.name}` },
    el("h2", {}, `Delete ${run.name}?`),
    el("p", {}, run.uploaded
      ? "The uploaded PDF and its results will be erased. This cannot be undone."
      : "It will be removed from this table. Its files stay in the input and output folders."),
    note, el("div.bar.end", {}, no, yes));
  no.onclick = () => box.close();
  box.onclose = () => box.remove();
  yes.onclick = async () => {
    yes.disabled = true;
    try {
      await api(`runs/${run.id}`, { method: "DELETE", headers: { "X-Torus-UI": "1" } });
      box.close();
      onDeleted();
    } catch (error) {
      yes.disabled = false;
      note.replaceChildren(errorBox(error));
    }
  };
  document.body.append(box);
  box.showModal();
  no.focus();
}
document.addEventListener("click", () => closeMenu());
document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeMenu(); });
document.addEventListener("scroll", () => closeMenu(), true);

// --- main page --------------------------------------------------------------

const FILTERS = [
  ["all", "All", () => true],
  ["done", "Completed", (run) => run.state === "done"],
  ["running", "In progress", (run) => run.state === "running" || run.state === "queued"],
  ["failed", "Stopped", (run) => run.state === "failed"],
];

async function home(mine) {
  let runs = [];
  let shown = "";
  let chosen = "all";
  let newestFirst = true;
  const list = el("div.scroll.runs", {}, el("p.empty", {}, "Loading…"));
  const filters = el("div.filters", { role: "group", "aria-label": "Filter by status" });
  const search = el("input.search", {
    type: "search", placeholder: "Search by file name", "aria-label": "Search by file name",
  });
  const draw = () => {
    closeMenu();
    const place = list.scrollTop;
    filters.replaceChildren(...FILTERS.map(([key, label, fits]) => el(`button.filter.${key}`, {
      type: "button", "aria-pressed": String(key === chosen),
      onclick: () => { chosen = key; draw(); },
    }, label, el("b", {}, String(runs.filter(fits).length)))));
    const fits = FILTERS.find(([key]) => key === chosen)[2];
    const words = search.value.trim().toLowerCase();
    const found = runs.filter((run) => fits(run) && run.name.toLowerCase().includes(words));
    found.sort((a, b) => (newestFirst ? b.when - a.when : a.when - b.when));
    const flip = () => {
      newestFirst = !newestFirst;
      draw();
      list.scrollTop = 0;
      list.querySelector(".sort").focus();
    };
    list.replaceChildren(runs.length && !found.length
      ? el("p.empty", {}, "No document matches this search or filter.")
      : runTable(found, newestFirst, flip));
    list.scrollTop = place;
  };
  search.oninput = draw;
  app.replaceChildren(el("div.home", {},
    el("div.bar", {},
      el("div.grow", {}, el("h1", {}, "Documents"),
        el("div.soft", {}, "Open a document to see its PDF beside the extracted DEB fields.")),
      el("a.button.primary", { href: "#/upload" }, "+ Add document")),
    el("section.card.board", {}, el("div.bar.controls", {}, filters, el("span.grow"), search), list)));
  const refresh = async () => {
    try {
      const fresh = await api("runs");
      if (mine !== visit) return;
      const now = JSON.stringify(fresh);
      runs = fresh;
      if (now !== shown) draw();
      shown = now;
    } catch (error) {
      if (mine !== visit) return;
      list.replaceChildren(errorBox(error));
      shown = "";
    }
    timer = setTimeout(refresh, 4000);
  };
  await refresh();
}

function runTable(runs, newestFirst, flip) {
  if (!runs.length) return el("p.empty", {}, "No PDF has been run yet. Use “+ Add document” to add the first one.");
  const order = newestFirst ? "Newest first" : "Oldest first";
  const date = el("button.sort", {
    type: "button", onclick: flip, title: `${order}. Click to change.`,
  }, "Last run", el(newestFirst ? "span.arrow" : "span.arrow.on", { "aria-hidden": "true" }, "▲"),
  el(newestFirst ? "span.arrow.on" : "span.arrow", { "aria-hidden": "true" }, "▼"));
  const head = ["PDF", "Name", "Method", "Pages", date, "Status", "Options"];
  return el("table", {},
    el("thead", {}, el("tr", {}, ...head.map((text, i) =>
      el(i === 3 ? "th.optional" : "th",
        i === 4 ? { "aria-sort": newestFirst ? "descending" : "ascending" } : {}, text)))),
    el("tbody", {}, ...runs.map((run) => {
      const link = `#/run/${run.id}`;
      const row = el("tr", {},
        el("td", {}, el("img.thumb", { src: `/api/runs/${run.id}/page/1?w=120`, alt: "", loading: "lazy" })),
        el("td", {}, el("a.name", { href: link }, run.name)),
        el("td", {}, el(run.method === "all" ? "span.method.all" : "span.method", {}, run.method_title ?? "DEB 73 fields")),
        el("td.optional", {}, String(run.pages)),
        el("td", {}, new Date(run.when * 1000).toLocaleString("en-IN",
          { day: "numeric", month: "short", year: "numeric", hour: "numeric", minute: "2-digit" })),
        el("td", {}, el(`span.chip.${run.state}`, {}, STATE[run.state])),
        el("td", {}, dots(run, route)));
      row.onclick = () => { location.hash = link; };
      return row;
    })));
}

// --- upload -----------------------------------------------------------------

function upload(mine) {
  const input = el("input.hidden-input", { type: "file", accept: "application/pdf,.pdf" });
  const drop = el("label.drop", {}, input,
    el("span.plus", {}, "+"), el("strong", {}, "Choose a PDF"),
    el("span.soft", {}, "or drop it here. Keep the original file name: Bank LAN is taken from it."));
  const note = el("div");
  let method = localStorage.getItem("method") ?? "deb";
  const ways = el("fieldset.ways", {}, el("legend", {}, "What should Torus read?"));
  fetch("/api/status").then((answer) => answer.json()).then(({ methods }) => {
    if (mine !== visit || !methods) return;
    if (!methods.some((way) => way.key === method)) method = methods[0].key;
    ways.append(...methods.map((way) => el("label.way", {},
      el("input", {
        type: "radio", name: "method", value: way.key, checked: way.key === method,
        onchange: () => { method = way.key; localStorage.setItem("method", method); },
      }), el("span", {}, el("strong", {}, way.title), el("span.soft", {}, way.about)))));
    ways.hidden = false;
  }).catch(() => {});
  ways.hidden = true;
  const send = (file) => {
    if (!file) return;
    if (!/\.pdf$/i.test(file.name)) {
      note.replaceChildren(errorBox(new Error("Please choose a PDF file.")));
      return;
    }
    const bar = el("progress", { max: 1, value: 0 });
    note.replaceChildren(el("p", {}, `Uploading ${file.name}`), bar);
    drop.hidden = ways.hidden = true;
    const request = new XMLHttpRequest(); // fetch cannot report upload progress
    const fail = (text, known) => {
      if (mine !== visit) return;
      drop.hidden = ways.hidden = false;
      input.value = "";
      note.replaceChildren(known
        ? el("div.notice", { role: "alert" }, el("strong", {}, "Not run again"), el("p", {}, text),
          el("p", {}, "To run it again, delete it from the table first."),
          el("a.button", { href: `#/run/${known}` }, "Open the existing document"))
        : errorBox(new Error(text)));
    };
    request.open("POST", "/api/runs");
    request.setRequestHeader("X-Torus-UI", "1");
    request.setRequestHeader("X-File-Name", encodeURIComponent(file.name));
    request.setRequestHeader("X-Run-Method", method);
    request.upload.onprogress = (e) => { if (e.lengthComputable) bar.value = e.loaded / e.total; };
    request.onerror = () => fail("The upload failed. Check that the file is under 200 MB and Torus UI is running.");
    request.onload = () => {
      let data = {};
      try { data = JSON.parse(request.responseText); } catch { /* reported below */ }
      if (request.status !== 201) fail(data.error || "The upload failed.", data.run);
      else if (mine === visit) location.replace(`#/run/${data.id}`);
    };
    request.send(file);
  };
  input.onchange = () => send(input.files[0]);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    send(e.dataTransfer.files[0]);
  };
  app.replaceChildren(el("div.page", {},
    el("div.bar", {}, back(), el("h1", {}, "Add document")), ways, drop, note));
}

// --- one run: stages, then the result ----------------------------------------

async function openRun(mine, id) {
  let shown = "";
  const refresh = async () => {
    try {
      const run = await api(`runs/${id}`);
      if (mine !== visit) return;
      if (run.state === "done") {
        if (run.method === "all") {
          const read = await api(`runs/${id}/fields`);
          if (mine === visit) allFieldsViewer(run, read);
          return;
        }
        const [rows, deb] = await Promise.all([
          api(`runs/${id}/fields`),
          api(`runs/${id}/deb`).catch(() => null), // the result is useful without it
        ]);
        if (mine === visit) viewer(run, rows, deb);
        return;
      }
      const now = JSON.stringify([run.state, run.message, run.progress]);
      if (now !== shown) stages(run, mine);
      shown = now;
      if (run.state === "failed") return;
    } catch (error) {
      if (mine !== visit) return;
      app.replaceChildren(el("div.page", {}, back(), errorBox(error)));
      shown = "";
    }
    timer = setTimeout(refresh, 1500);
  };
  await refresh();
}

function stages(run, mine) {
  const { step, cleaned, read, pages } = run.progress;
  const failed = run.state === "failed";
  // The program before the last restart sent plain names.
  const steps = run.steps ?? run.stages.map((name, index) => [index + 1, name]);
  // Steps 4 and 5 repeat for every page, so both are open until the last page.
  const inPages = step === 4 || step === 5;
  const items = steps.map(([number, name], index) => {
    const now = step === number || (inPages && (number === 4 || number === 5));
    const past = !now && number < step;
    const count = number === 2 ? cleaned : read;
    const counted = now && pages > 0 && (number === 2 || inPages);
    const kind = past ? "past" : now ? (failed ? "stopped" : "now") : "next";
    const text = past ? "Done" : !now ? "" : failed ? "Stopped here"
      : counted ? `${count} of ${pages} pages` : "Running…";
    return el(`li.${kind}`, {}, el("span.mark", {}, past ? "✓" : String(index + 1)),
      el("span", {}, name), el("span", {}, text),
      counted && !failed && !(number === 4 && steps.some(([other]) => other === 5))
        ? el("progress", { max: pages, value: count, "aria-label": name }) : null);
  });
  const stop = failed ? null : el("button.stop", { type: "button" }, "■ Stop");
  if (stop) {
    stop.onclick = async () => {
      stop.disabled = true;
      stop.textContent = "Stopping…";
      try {
        await post(`runs/${run.id}/stop`);
      } catch (error) {
        stop.replaceWith(errorBox(error));
      }
    };
  }
  const parts = [
    el("div.bar", {}, back(), el("h1.grow", {}, run.name),
      el(`span.chip.${run.state}`, {}, STATE[run.state]), stop),
    el("ol.stages.card", {}, ...items),
  ];
  if (failed) {
    const again = el("button.primary", { type: "button" }, "Run again");
    again.onclick = async () => {
      again.disabled = true;
      try {
        await post(`runs/${run.id}/retry`);
        if (mine === visit) route();
      } catch (error) {
        again.disabled = false;
        again.after(errorBox(error));
      }
    };
    parts.push(errorBox(new Error(run.message || "The run stopped.")), again);
  } else {
    parts.push(el("p.soft", {}, run.state === "queued"
      ? "Waiting for a free place. Two PDFs are run at the same time."
      : "You can go back; the run continues and will be in the table."));
  }
  app.replaceChildren(el("div.page", {}, ...parts));
}

function pdfSheets(run) {
  return run.sizes.map(([w, h], index) => {
    const sheet = el("div.sheet", {},
      el("img", { src: `/api/runs/${run.id}/page/${index + 1}?w=1400`, alt: `Page ${index + 1}`, loading: "lazy" }),
      el("span", {}, `${index + 1} / ${run.sizes.length}`));
    sheet.style.aspectRatio = `${w} / ${h}`;
    return sheet;
  });
}

// --- one file on the whole page ----------------------------------------------

async function viewFile(mine, id, kind) {
  try {
    const run = await api(`runs/${id}`);
    const kinds = run.state === "done" ? KINDS : KINDS.slice(0, 1);
    const [, label] = kinds.find(([known]) => known === kind) ?? [];
    if (!label) throw new Error("This file is not ready.");
    let body;
    if (kind === "pdf") body = el("div.scroll.sheets.single", { tabIndex: 0 }, ...pdfSheets(run));
    else if (kind === "excel") {
      const read = await api(`runs/${id}/fields`);
      body = run.method === "all" ? listSheet(read.fields) : excelSheet(read);
    }
    else if (kind === "times") body = timesSheet(run, await api(`runs/${id}/times`));
    else {
      const data = await api(`runs/${id}/download/json`);
      body = el("pre.scroll.json", { tabIndex: 0 }, JSON.stringify(data, null, 2));
    }
    if (mine !== visit) return;
    app.replaceChildren(el("div.viewer", {},
      el("div.bar", {}, back(), el("h1.grow", {}, run.name),
        ...kinds.map(([other, name]) => el(other === kind ? "a.button.here" : "a.button",
          { href: `#/view/${run.id}/${other}` }, name)),
        el("a.button.primary", { href: fileLink(run, kind), download: "" }, `Download ${label}`)),
      el("div.card.whole", {}, body)));
  } catch (error) {
    if (mine === visit) app.replaceChildren(el("div.page", {}, back(), errorBox(error)));
  }
}

/** Upload to finish, and the AI's tokens. Steps 4 and 5 repeat for every page, so their pages are added up. */
function timesSheet(run, { queued, started, finished, steps }) {
  if (!steps.length) return el("p.empty", {}, "No step times were kept for this run.");
  const long = (seconds) => (seconds < 60 ? `${seconds.toFixed(1)} s`
    : `${Math.floor(seconds / 60)} min ${Math.floor(seconds % 60)} s`);
  const clock = (time) => new Date(time * 1000).toLocaleTimeString("en-GB");
  const sum = (rows) => rows.reduce((total, row) => total + Number(row.Seconds), 0);
  // Blank, not 0: a step without AI, or a run made before tokens were counted.
  const tokens = (rows) => ["Input tokens", "Output tokens"].map((column) => {
    const total = rows.reduce((all, row) => all + Number(row[column] || 0), 0);
    return total ? total.toLocaleString("en-GB") : "";
  });
  const names = new Map(run.steps);
  const lines = [...new Set(steps.map((row) => row.Step))].sort().map((number) => {
    const rows = steps.filter((row) => row.Step === number);
    return [number, names.get(Number(number)) ?? rows[0].Name, rows[0].Page ? String(rows.length) : "",
      rows[0].Started.slice(11), rows.at(-1).Finished.slice(11), long(sum(rows)), ...tokens(rows)];
  });
  if (queued) {
    const rest = Math.max(0, finished - started - sum(steps));
    lines.unshift(["", "Wait for a free place", "", clock(queued), clock(started), long(started - queued), "", ""]);
    lines.push(["", "Start and close the program", "", "", "", long(rest), "", ""],
      ["", "Total, from upload to finish", "", clock(queued), clock(finished), long(finished - queued), ...tokens(steps)]);
  }
  const read = new Set(steps.filter((row) => row.Step === "4").map((row) => row.Page)).size;
  return el("div.scroll", { tabIndex: 0 },
    read < run.pages ? el("p.soft", {}, `Only ${read} of ${run.pages} pages were read in this run; `
      + "the others were read before it was continued and are not in these times and tokens.") : null,
    el("table.fields", {},
      el("thead", {}, el("tr", {}, ...["Step", "Name", "Pages", "Started", "Finished", "Time", "Input tokens", "Output tokens"].map((t) => el("th", {}, t)))),
      el("tbody", {}, ...lines.map((cells) => el("tr", {}, ...cells.map((text) => el("td", {}, text)))))));
}

function columnLetters(number) {
  let letters = "";
  for (let n = number; n > 0; n = Math.floor((n - 1) / 26)) {
    letters = String.fromCharCode(65 + ((n - 1) % 26)) + letters;
  }
  return letters;
}

/** The "All fields" sheet laid out as in Excel. */
function listSheet(items) {
  const head = ["Page", "Page type", "Section", "Label", "Value", "Confidence"];
  const cells = (item) => [item.page, item.page_type, item.section, item.label, item.value,
    item.confidence === null ? "" : `${Math.round(item.confidence * 100)}%`];
  return el("div.scroll", { tabIndex: 0 }, el("table.excel", {},
    el("thead", {}, el("tr", {}, el("th"), ...head.map((_, i) => el("th", {}, columnLetters(i + 1))))),
    el("tbody", {}, el("tr.names", {}, el("th", {}, "1"), ...head.map((name) => el("td", {}, name))),
      ...items.map((item, index) => el("tr", {}, el("th", {}, String(index + 2)),
        ...cells(item).map((text) => el("td", {}, String(text))))))));
}

/** The DEB sheet laid out as in Excel. */
function excelSheet(rows) {
  const fields = rows[0]?.fields ?? [];
  return el("div.scroll", { tabIndex: 0 }, el("table.excel", {},
    el("thead", {}, el("tr", {}, el("th"), ...fields.map((f) => el("th", {}, columnLetters(f.no))))),
    el("tbody", {},
      el("tr.names", {}, el("th", {}, "1"), ...fields.map((f) => el("td", {}, f.name))),
      ...rows.map((row) => el("tr", {}, el("th", {}, String(row.excel_row)),
        ...row.fields.map((f) => el("td", {}, f.value)))))));
}

/** The PDF side: its pages with zoom, and show(n) to go to page n. */
function pdfPane(run) {
  let zoom = 1;
  const sheets = pdfSheets(run);
  const pdf = el("div.scroll.sheets", { tabIndex: 0, "aria-label": "PDF pages" }, ...sheets);
  const level = el("span.soft", {}, "100%");
  const setZoom = (value) => {
    const place = pdf.scrollTop / pdf.scrollHeight;
    zoom = Math.min(3, Math.max(0.5, value));
    for (const sheet of sheets) sheet.style.width = `${zoom * 100}%`;
    level.textContent = `${Math.round(zoom * 100)}%`;
    pdf.scrollTop = place * pdf.scrollHeight;
  };
  const pane = el("section.pane", { "aria-label": "PDF" },
        el("div.tools", {}, el("h2", {}, "PDF"), el("span.soft.grow", {}, `${run.sizes.length} pages`),
          el("button", { type: "button", "aria-label": "Zoom out", onclick: () => setZoom(zoom - 0.25) }, "−"),
          level,
          el("button", { type: "button", "aria-label": "Zoom in", onclick: () => setZoom(zoom + 0.25) }, "+")),
        pdf);
  return {
    pane,
    show: (number) => { pdf.scrollTop = sheets[number - 1].offsetTop - 8; },
  };
}

/** Everything read in the file, not only the DEB columns. */
function allFieldsViewer(run, read) {
  const { pane, show } = pdfPane(run);
  const table = el("div.scroll");
  const kinds = el("div.rows");
  const count = el("span.soft.grow");
  const search = el("input.search", {
    type: "search", placeholder: "Search label or value", "aria-label": "Search label or value",
  });
  let empty = false;
  const draw = () => {
    const words = search.value.trim().toLowerCase();
    const all = empty ? read.empty : read.fields;
    const found = all.filter((item) =>
      `${item.section} ${item.label} ${item.value ?? ""}`.toLowerCase().includes(words));
    count.textContent = words ? `${found.length} of ${all.length}` : "";
    kinds.replaceChildren(...[[false, `Values (${read.fields.length})`],
      [true, `Labels without answer (${read.empty.length})`]].map(([kind, label]) => el("button", {
      type: "button", "aria-pressed": String(kind === empty),
      onclick: () => { empty = kind; draw(); table.scrollTop = 0; },
    }, label)));
    const head = ["Page", "Section", "Label", ...(empty ? [] : ["Value", "Confidence"])];
    table.replaceChildren(found.length ? el("table.fields.everything", {},
      el("thead", {}, el("tr", {}, ...head.map((text) => el("th", {}, text)))),
      el("tbody", {}, ...found.map((item) => {
        const line = el("tr", {});
        const go = () => {
          table.querySelector(".chosen")?.classList.remove("chosen");
          line.classList.add("chosen");
          show(item.page);
        };
        line.append(
          el("td", {}, el("button", { type: "button", onclick: go, title: "Show this page" }, `p ${item.page}`)),
          el("td.number", {}, item.section || "–"), el("td", {}, item.label || "–"));
        if (!empty) {
          const sure = item.confidence;
          const kind = sure === null ? "missing" : sure < 0.5 ? "failed" : sure < 0.9 ? "check" : "confirmed";
          line.append(el("td.value", {}, item.value || "–"), el("td", {},
            el(`span.chip.${kind}`, {}, sure === null ? "Unknown" : `${Math.floor(sure * 100)}%`)));
        }
        return line;
      }))) : el("p.empty", {}, "Nothing here."));
  };
  search.oninput = draw;
  draw();
  app.replaceChildren(el("div.viewer", {},
    el("div.bar", {}, back(),
      el("div.grow", {}, el("h1", {}, run.name),
        el("div.soft", {}, "Everything read in the PDF, as Gemma wrote it. Nothing is checked or corrected.")),
      el("span.method.all", {}, run.method_title), dots(run, () => { location.hash = "#/"; })),
    el("div.split", {}, pane,
      el("section.pane", { "aria-label": "Extracted fields" },
        el("div.tools", {}, el("h2", {}, "All fields"), count, search, kinds), table))));
}

const MARK = { same: "✓", different: "✗", missing: "!" };
const MARK_TEXT = { same: "Same as DEB", different: "Different from DEB", missing: "In DEB, not extracted" };

/** Our rows with their DEB row, then the DEB rows Torus did not make. */
function withDeb(rows, deb) {
  if (!deb?.found) return rows.map((row) => ({ fields: row.fields }));
  return deb.rows.map((pair) => ({
    onlyDeb: pair.row === null,
    noDeb: pair.deb_row === null,
    fields: rows[pair.row ?? 0].fields.map((field, index) => ({
      ...field,
      ...(pair.row === null ? { value: "", page: null, status: "missing" } : {}),
      deb: pair.values[index] ?? "", mark: pair.marks[index] ?? "",
    })),
    debType: pair.values[deb.type_column],
  }));
}

function viewer(run, extracted, deb) {
  const rows = withDeb(extracted, deb);
  const { pane, show } = pdfPane(run);
  const table = el("div.scroll");
  const tabs = el("div.tools");
  let current = 0;
  let onlyFilled = false;

  const debLine = (row, fields) => {
    if (!deb) return "";
    if (!deb.found) return el("div.deb-line", {}, "This PDF was not found in the DEB file, so there are no DEB values.");
    if (row.noDeb) return el("div.deb-line", {}, "DEB has no row for this address.");
    return el("div.deb-line", {}, ...Object.keys(MARK).map((mark) => el(`span.mark-${mark}`, {},
      `${MARK[mark]} ${fields.filter((field) => field.mark === mark).length} ${MARK_TEXT[mark].replace(/^(Same|Different)/, (word) => word.toLowerCase()).replace(/^In/, "in")}`)),
    el("span.soft", {}, `DEB account ${deb.account}, found by ${deb.matched_by.join(", ")}`));
  };
  const draw = () => {
    const fields = rows[current]?.fields ?? [];
    const shown = onlyFilled ? fields.filter((field) => field.value || field.deb) : fields;
    // Some blank columns hold the words "Not found".
    const filled = fields.filter((field) => field.value && field.status !== "missing").length;
    const rowButtons = rows.length < 2 ? [] : rows.map((row, index) => {
      const type = row.onlyDeb ? row.debType
        : row.fields.find((field) => field.key === "address_type")?.value;
      return el(row.onlyDeb ? "button.only-deb" : "button", {
        type: "button", "aria-pressed": String(index === current),
        onclick: () => { current = index; draw(); table.scrollTop = 0; },
      }, `${row.onlyDeb ? "Only in DEB" : `Row ${index + 1}`}${type ? ` · ${type}` : ""}`);
    });
    tabs.replaceChildren(el("h2", {}, "Extracted fields"),
      el("span.soft.grow", {}, `${filled} of ${fields.length} filled`),
      el("label", {}, el("input", {
        type: "checkbox", checked: onlyFilled,
        onchange: (e) => { onlyFilled = e.target.checked; draw(); },
      }), " Only filled"),
      rowButtons.length ? el("div.rows", {}, ...rowButtons) : "",
      debLine(rows[current], fields));
    table.replaceChildren(el("table.fields", {},
      el("thead", {}, el("tr", {}, ...["No.", "Field", "Extracted value", ...(deb?.found ? ["DEB value"] : []), "Page", "Status"].map((t) => el("th", {}, t)))),
      el("tbody", {}, ...shown.map((field) => {
        const line = el("tr", {});
        const go = () => {
          table.querySelector(".chosen")?.classList.remove("chosen");
          line.classList.add("chosen");
          show(field.page);
        };
        const known = field.page && field.page <= run.sizes.length;
        line.append(
          el("td.number", {}, String(field.no)), el("td.field", {}, field.name),
          el("td.value", {}, field.value || "–"),
          deb?.found ? el(field.mark ? `td.deb.${field.mark}` : "td.deb", { title: MARK_TEXT[field.mark] ?? "" },
            field.mark ? el("b", { "aria-label": MARK_TEXT[field.mark] }, MARK[field.mark]) : "", field.deb || "–") : "",
          el("td", {}, known ? el("button", { type: "button", onclick: go, title: "Show this page" }, `p ${field.page}`) : ""),
          el("td", {}, el(`span.chip.${field.status}`, {}, FIELD[field.status])));
        return line;
      }))));
  };
  draw();
  app.replaceChildren(el("div.viewer", {},
    el("div.bar", {}, back(),
      el("div.grow", {}, el("h1", {}, run.name),
        el("div.soft", {}, "Click a page button to see where a value was read.")),
      el(`span.chip.${run.state}`, {}, STATE[run.state]), dots(run, () => { location.hash = "#/"; })),
    el("div.split", {},
      pane,
      el("section.pane", { "aria-label": "Extracted fields" }, tabs, table))));
}

function route() {
  clearTimeout(timer);
  closeMenu();
  const mine = ++visit;
  const [, page, id, kind] = location.hash.split("/");
  scrollTo(0, 0);
  if (page === "upload") upload(mine);
  else if (page === "run" && id) openRun(mine, encodeURIComponent(id));
  else if (page === "view" && id) viewFile(mine, encodeURIComponent(id), kind);
  else home(mine);
}
addEventListener("hashchange", route);
route();
