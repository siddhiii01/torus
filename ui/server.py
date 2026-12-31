"""Small local web page for Torus: upload a PDF, follow the run, see the fields.

Start it with ``ui/start.bat`` or ``python ui/server.py``. It listens on this
computer only and needs no packages beyond the ones Torus already uses.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ui.deb import DEB_PATTERN, compare  # noqa: E402
from ui.store import (  # noqa: E402
    ALL,
    DEB,
    METHODS,
    REPO,
    TEMPLATE_ID,
    AlreadyRunError,
    Run,
    RunStore,
    UiError,
    page_image,
    page_sizes,
    read_all_fields,
    read_fields,
)

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
}
CODE = (
    Path(__file__).resolve(),
    Path(__file__).resolve().with_name("store.py"),
    Path(__file__).resolve().with_name("deb.py"),
)
TEMPLATE = REPO / "config" / "templates" / f"{TEMPLATE_ID}.yaml"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def code_version() -> tuple[int, ...]:
    return tuple(path.stat().st_mtime_ns for path in CODE)


class UiServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, reuse would let a second copy start on the same port unnoticed.
    allow_reuse_address = os.name != "nt"

    def __init__(self, port: int, store: RunStore) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.store = store
        self.started_with = code_version()


class Handler(BaseHTTPRequestHandler):
    server: UiServer

    def log_message(self, format: str, *args: Any) -> None:
        """Silent: addresses and file names may carry account numbers."""

    # --- answers ------------------------------------------------------------

    def _send(
        self, body: bytes, kind: str, status: int = 200, download: str | None = None
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        # Customer documents must not stay in the browser's cache.
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'")
        if download is not None:
            name = quote(download, safe="")
            self.send_header(
                "Content-Disposition", f"attachment; filename*=UTF-8''{name}"
            )
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send(body, "application/json; charset=utf-8", status)

    def _local(self) -> bool:
        """Refuse other sites that point their own name at this computer."""
        port = self.server.server_address[1]
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _answer(self, action: Any) -> None:
        if not self._local():
            self._json({"error": "Open this page on this computer."}, 403)
            return
        try:
            action()
        except AlreadyRunError as exc:
            self._json({"error": str(exc), "run": exc.run_id}, HTTPStatus.CONFLICT)
        except UiError as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the page
            print(f"ui: {type(exc).__name__} while answering", file=sys.stderr)
            self._json({"error": f"Something went wrong ({type(exc).__name__})."}, 500)

    def do_GET(self) -> None:
        self._answer(self._get)

    def do_POST(self) -> None:
        self._answer(self._post)

    def do_DELETE(self) -> None:
        self._answer(self._delete)

    # --- routes -------------------------------------------------------------

    def _summary(self, run: Run) -> dict[str, Any]:
        data = {
            "id": run.id,
            "name": run.name,
            "state": run.state,
            "method": run.method,
            "method_title": METHODS[run.method].title,
            "when": run.when,
            "message": run.message,
            "pages": len(page_sizes(run.pdf)),
            "uploaded": run.folder.parent == self.server.store.uploads,
        }
        if run.state != "done":
            data["progress"] = self.server.store.progress(run)
        return data

    def _get(self) -> None:
        url = urlsplit(self.path)
        if url.path in STATIC_FILES:
            name, kind = STATIC_FILES[url.path]
            self._send((STATIC / name).read_bytes(), kind)
            return
        store = self.server.store
        match url.path.strip("/").split("/"):
            case ["api", "status"]:
                changed = code_version() != self.server.started_with
                methods = [
                    {"key": key, "title": way.title, "about": way.about}
                    for key, way in METHODS.items()
                ]
                self._json({"restart": changed, "methods": methods})
            case ["api", "runs"]:
                self._json([self._summary(run) for run in store.table()])
            case ["api", "runs", run_id]:
                run = store.get(run_id)
                sizes = page_sizes(run.pdf)
                steps = METHODS[run.method].steps
                self._json({**self._summary(run), "steps": steps, "sizes": sizes})
            case ["api", "runs", run_id, "fields"]:
                run = self._finished(run_id)
                read = read_all_fields if run.method == ALL else read_fields
                self._json(read(run.result))
            case ["api", "runs", run_id, "times"]:
                self._json(store.times(self._finished(run_id)))
            case ["api", "runs", run_id, "deb"]:
                self._json(self._deb(self._finished(run_id)))
            case ["api", "runs", run_id, "page", number] if number.isdecimal():
                asked = parse_qs(url.query).get("w", ["1000"])[0]
                width = min(max(int(asked) if asked.isdecimal() else 1000, 60), 2400)
                image = page_image(store.get(run_id).pdf, int(number), width)
                self._send(image, "image/jpeg")
            case ["api", "runs", run_id, "download", kind]:
                self._download(run_id, kind)
            case _:
                self._json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

    def _deb(self, run: Run) -> dict[str, Any]:
        path = deb_file(self.server.store.workspace)
        if path is None or run.method == ALL:
            return {"found": False}
        rows = read_fields(run.result)
        return compare(path, TEMPLATE, run.name, len(page_sizes(run.pdf)), rows)

    def _finished(self, run_id: str) -> Run:
        run = self.server.store.get(run_id)
        if run.state != "done":
            raise UiError("This run is not finished.")
        return run

    def _download(self, run_id: str, kind: str) -> None:
        store = self.server.store
        if kind == "pdf":
            pdf = store.get(run_id).pdf
            self._send(pdf.read_bytes(), "application/pdf", download=pdf.name)
            return
        run = self._finished(run_id)
        if kind == "excel":
            path = run.result
            self._send(path.read_bytes(), XLSX, download=path.name)
        elif kind == "json":
            self._send(
                store.as_json(run), "application/json", download=f"{run.name}.json"
            )
        elif kind == "times":
            path = run.output("times.csv")
            if not path.is_file():
                raise UiError("No step times were kept for this run.")
            self._send(path.read_bytes(), "text/csv", download=path.name)
        elif kind == "all":
            self._send(store.as_zip(run), "application/zip", download=f"{run.name}.zip")
        else:
            raise UiError("Unknown download.")

    def _from_this_page(self) -> bool:
        """A browser sends this header across sites only with permission, so other
        pages cannot start or delete runs here."""
        if self.headers.get("X-Torus-UI") == "1":
            return True
        self.close_connection = True
        self._json({"error": "Not allowed."}, HTTPStatus.FORBIDDEN)
        return False

    def _delete(self) -> None:
        if not self._from_this_page():
            return
        match urlsplit(self.path).path.strip("/").split("/"):
            case ["api", "runs", run_id]:
                self.server.store.delete(run_id)
                self._json({"deleted": run_id})
            case _:
                self._json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

    def _post(self) -> None:
        if not self._from_this_page():
            return
        store = self.server.store
        match urlsplit(self.path).path.strip("/").split("/"):
            case ["api", "runs"]:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_UPLOAD_BYTES:
                    self.close_connection = True
                    raise UiError("The file is empty or larger than 200 MB.")
                content = self.rfile.read(length)
                if len(content) != length:
                    raise UiError("The upload was cut off. Please try again.")
                name = unquote(self.headers.get("X-File-Name") or "document.pdf")
                method = self.headers.get("X-Run-Method") or DEB
                run = store.add(name, content, method)
                self._json(self._summary(run), HTTPStatus.CREATED)
            case ["api", "runs", run_id, "stop"]:
                self._json(self._summary(store.stop(run_id)))
            case ["api", "runs", run_id, "retry"]:
                self._json(self._summary(store.retry(run_id)))
            case _:
                self._json({"error": "Not found."}, HTTPStatus.NOT_FOUND)


def deb_file(workspace: Path) -> Path | None:
    # "~$" files are the locks Excel leaves beside an open workbook.
    found = (p for p in workspace.glob(DEB_PATTERN) if not p.name.startswith("~$"))
    return min(found, default=None)


def uploads_folder() -> Path:
    root = os.environ.get("TORUS_DATA_DIR", "").strip()
    if not root:
        raise SystemExit("Set TORUS_DATA_DIR first: uploads are kept there.")
    folder = (Path(root).expanduser() / "ui" / "runs").resolve()
    if folder.is_relative_to(REPO):
        raise SystemExit("TORUS_DATA_DIR must be outside the repo.")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description="Torus web page on this computer.")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=REPO.parent,
        help="Folder holding input/ and the output* folders of earlier runs.",
    )
    args = parser.parse_args()
    store = RunStore(args.workspace.resolve(), uploads_folder())
    try:
        server = UiServer(args.port, store)
    except OSError as exc:
        store.close()
        raise SystemExit(f"Port {args.port} is in use; try --port 8091.") from exc
    address = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Torus UI: {address}  (close this window to stop it)", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        store.close()
        server.server_close()


if __name__ == "__main__":
    main()
