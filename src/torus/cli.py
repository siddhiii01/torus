"""Command-line entrypoint for Torus (``torus`` / ``python -m torus``)."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from torus import __version__
from torus.core.errors import ConfigError, EvalError, TorusError
from torus.core.remote_llm import load_remote_llm
from torus.doctor.report import format_report, run_doctor

if TYPE_CHECKING:
    from torus.config.schemas import TemplateConfig, TorusConfig
    from torus.output.page_images import WordFinder
    from torus.service.readings import SavedReadings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="torus",
        description="Torus local document engine CLI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser(
        "doctor",
        help="Detect hardware, extras and which readers can run here.",
    )
    doctor.add_argument(
        "--config-dir",
        default=None,
        help="Config directory (default: TORUS_CONFIG_DIR or repo config/).",
    )

    label = sub.add_parser(
        "label",
        help=(
            "Label a local PDF into TORUS_DATA_DIR/testsets/<set>/<case>/ "
            "(writes source.pdf, meta.json, expected.json). No upload."
        ),
    )
    label.add_argument(
        "--pdf",
        type=Path,
        required=False,
        help="Local path to the source PDF (copied into the case folder).",
    )
    label.add_argument(
        "--set",
        dest="set_id",
        required=True,
        help="Test-set id (folder under TORUS_DATA_DIR/testsets/).",
    )
    label.add_argument(
        "--case",
        dest="case_id",
        required=True,
        help="Case id (folder name; must match meta.case_id).",
    )
    label.add_argument(
        "--template",
        dest="template_id",
        required=True,
        help="Template id (config/templates/<id>.yaml).",
    )
    label.add_argument(
        "--split",
        choices=["dev", "hidden"],
        default="dev",
        help="Eval split for meta.json (default: dev).",
    )
    label.add_argument(
        "--config-dir",
        default=None,
        help="Config directory (default: TORUS_CONFIG_DIR or repo config/).",
    )
    label.add_argument(
        "--year",
        type=int,
        default=None,
        help="Optional tag: document year.",
    )
    label.add_argument(
        "--scan-type",
        choices=["digital", "scan", "photo", "fax", "mixed"],
        default=None,
        help="Optional tag: how the pack was captured.",
    )
    label.add_argument(
        "--handwriting",
        dest="handwriting_level",
        choices=["none", "light", "medium", "heavy"],
        default=None,
        help="Optional tag: handwriting density.",
    )
    label.add_argument(
        "--page-count",
        type=int,
        default=None,
        help="Optional expected page count for meta.json.",
    )
    label.add_argument(
        "--notes",
        default="",
        help="Operator notes (quality/split only — not field values).",
    )
    label.add_argument(
        "--rows",
        type=int,
        default=1,
        help="Number of gold rows to prompt for (ignored with --rows-json).",
    )
    label.add_argument(
        "--rows-json",
        type=Path,
        default=None,
        help="Local JSON file: list of row objects (skips interactive prompts).",
    )
    label.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing case folder.",
    )
    label.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open the PDF in the system viewer.",
    )

    run = sub.add_parser(
        "run",
        help="Run a file or folder through the pipeline and write the Excel.",
    )
    run.add_argument("source", type=Path, help="A PDF/image, or a folder of them.")
    run.add_argument(
        "--template",
        dest="template_id",
        required=False,
        help="Template id (config/templates/<id>.yaml).",
    )
    run.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output folder. Each input gets <name>_output.xlsx and <name>_logs.txt, "
            "replaced on every run."
        ),
    )
    run.add_argument(
        "--rectangles-only",
        action="store_true",
        help=(
            "Stop after page cleanup and rectangle detection; save annotated PDF "
            "under TORUS_DATA_DIR/debug."
        ),
    )
    run.add_argument(
        "--ocr-only",
        action="store_true",
        help=(
            "Run OCR diagnostics only; stop before validation, mapping, and the "
            "filled workbook. Use without this flag for extraction."
        ),
    )
    run.add_argument(
        "--stage-funnel",
        action="store_true",
        help=(
            "Print only metadata-only extraction funnel counts after a full run; "
            "requires a full run and cannot be combined with --debug-content."
        ),
    )
    run.add_argument(
        "--debug-content",
        action="store_true",
        help=(
            "Opt in to sensitive OCR text and annotated page images under "
            "TORUS_DATA_DIR/debug. Use only in a protected local directory."
        ),
    )
    run.add_argument(
        "--save-images",
        action="store_true",
        help=(
            "Save every image sent to the model, and each page with its values "
            "marked, under <out>/images. These are customer documents."
        ),
    )
    run.add_argument(
        "--short-prompts",
        action="store_true",
        help=(
            "with --ask-fields: the short prompts of --second-look, "
            "without reading doubtful values again"
        ),
    )
    run.add_argument(
        "--second-look",
        action="store_true",
        help=(
            "Ask the model again about every doubtful answer, with closer pictures. "
            "One extra request per answer; the count is shown when it starts. With "
            "--ask-fields only answers the model was unsure of."
        ),
    )
    run.add_argument(
        "--ask-fields",
        action="store_true",
        help=(
            "Trial: give the model the fields of each page type with their "
            "descriptions and let it return the values, instead of copying the page "
            "and matching labels. Without the second reader. Use a separate --out."
        ),
    )
    run.add_argument(
        "--all-fields",
        action="store_true",
        help=(
            "Copy every label and value of every page into <name>_all_fields.xlsx "
            "and stop there; the template's columns are not filled."
        ),
    )
    run.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Continue a stopped run: pages already read with the same settings "
            "are not sent to the model again."
        ),
    )
    run.add_argument(
        "--pages",
        type=_page_numbers,
        default=None,
        metavar="1,8,12",
        help=(
            "Read only these pages of one finished file again and update its "
            "workbook. The other pages keep their saved readings; the old readings "
            "are backed up first."
        ),
    )
    run.add_argument(
        "--template-xlsx",
        type=Path,
        default=None,
        help="Client workbook to fill a copy of (default: headers from the template).",
    )
    run.add_argument(
        "--calibrator",
        type=Path,
        default=None,
        help=(
            "Fitted calibrator JSON (default: TORUS_MODEL_DIR/calibration/"
            "calibrator.json when present). Without one nothing is confirmed."
        ),
    )
    run.add_argument(
        "--config-dir",
        default=None,
        help="Config directory (default: TORUS_CONFIG_DIR or repo config/).",
    )

    rebuild = sub.add_parser(
        "rebuild",
        help="Make the Excel again from saved readings; no model is called.",
    )
    rebuild.add_argument(
        "source", type=Path, help="A <name>_readings.json, or a folder of them."
    )
    rebuild.add_argument(
        "--out", type=Path, default=None, help="Output folder (default: same folder)."
    )
    rebuild.add_argument(
        "--template-xlsx",
        type=Path,
        default=None,
        help="Client workbook to fill a copy of (default: headers from the template).",
    )
    rebuild.add_argument("--config-dir", default=None, help="Config directory.")

    review = sub.add_parser(
        "review",
        help="Open a review bundle in the local review UI (127.0.0.1 only).",
    )
    review.add_argument("bundle", type=Path, help="Review bundle JSON.")
    review.add_argument("--port", type=int, default=8765, help="Local port.")
    review.add_argument(
        "--reviewer",
        default=None,
        help="Reviewer stored with each decision (default: TORUS_REVIEWER, OS user).",
    )

    promote = sub.add_parser(
        "promote-review",
        help="Promote a reviewed pack into the test set (TORUS_DATA_DIR/testsets).",
    )
    promote.add_argument("bundle", type=Path, help="Review bundle JSON.")
    promote.add_argument(
        "--template", dest="template_id", required=True, help="Template id."
    )
    promote.add_argument("--set", dest="set_id", required=True, help="Test-set id.")
    promote.add_argument("--case", dest="case_id", required=True, help="Case id.")
    promote.add_argument("--split", choices=["dev", "hidden"], default="dev")
    promote.add_argument(
        "--include-unreviewed-confirmed",
        action="store_true",
        help="Also use engine-confirmed values nobody reviewed as gold (biases eval).",
    )
    promote.add_argument("--force", action="store_true", help="Overwrite the case.")
    promote.add_argument("--config-dir", default=None, help="Config directory.")

    reexport = sub.add_parser(
        "reexport",
        help="Regenerate the Excel from a review bundle with stored corrections.",
    )
    reexport.add_argument("bundle", type=Path, help="Review bundle JSON.")
    reexport.add_argument(
        "--template", dest="template_id", required=True, help="Template id."
    )
    reexport.add_argument("--out", type=Path, required=True, help="Output .xlsx path.")
    reexport.add_argument(
        "--template-xlsx",
        type=Path,
        default=None,
        help="Client workbook to fill a copy of (default: headers from the template).",
    )
    reexport.add_argument("--config-dir", default=None, help="Config directory.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "doctor":
        return _cmd_doctor(args.config_dir)
    if args.command == "label":
        return _cmd_label(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "rebuild":
        return _cmd_rebuild(args)
    if args.command == "review":
        return _cmd_review(args)
    if args.command == "reexport":
        return _cmd_reexport(args)
    if args.command == "promote-review":
        return _cmd_promote_review(args)

    parser.error(f"unknown command: {args.command}")
    return 2


def _cmd_review(args: argparse.Namespace) -> int:
    from torus.review.server import serve
    from torus.review.store import CorrectionStore

    try:
        store = CorrectionStore.from_env(args.reviewer)
        return serve(args.bundle, port=args.port, sink=store)
    except TorusError as exc:
        print(f"torus review: {exc}", file=sys.stderr)
        return 1


def _cmd_reexport(args: argparse.Namespace) -> int:
    from torus.config import load_config
    from torus.output.excel import write_blank_template
    from torus.review.bundle import load_bundle
    from torus.review.reexport import reexport
    from torus.review.store import CorrectionStore

    try:
        config = load_config(args.config_dir)
        try:
            template = config.template(args.template_id)
        except KeyError as exc:
            raise ConfigError(str(exc.args[0])) from exc
        bundle = load_bundle(args.bundle)
        template_xlsx = args.template_xlsx
        if template_xlsx is None:
            template_xlsx = write_blank_template(
                template, args.out.with_name(f"{args.out.stem}.template.xlsx")
            )
        summary = reexport(
            template_xlsx,
            args.out,
            template,
            [bundle.result],
            CorrectionStore.from_env(),
            config.pipeline.output,
        )
    except ConfigError as exc:
        print(f"torus reexport: config error: {exc}", file=sys.stderr)
        return 2
    except TorusError as exc:
        print(f"torus reexport: {exc}", file=sys.stderr)
        return 1

    # Counts and ids only — never field values.
    print(
        f"corrected={summary.corrected} accepted={summary.accepted} "
        f"skipped={summary.skipped} unapplied={len(summary.unapplied)}"
    )
    for item_id in summary.unapplied:
        print(f"  unapplied decision: {item_id}", file=sys.stderr)
    print(f"  {summary.write.path}")
    return 0


def _cmd_promote_review(args: argparse.Namespace) -> int:
    from torus.config import load_config
    from torus.eval.schema import Split
    from torus.review.bundle import load_bundle
    from torus.review.promote import promote_reviewed
    from torus.review.store import CorrectionStore

    try:
        config = load_config(args.config_dir)
        try:
            template = config.template(args.template_id)
        except KeyError as exc:
            raise ConfigError(str(exc.args[0])) from exc
        bundle = load_bundle(args.bundle)
        written = promote_reviewed(
            bundle.result,
            Path(bundle.source_path),
            CorrectionStore.from_env("promote"),
            template,
            set_id=args.set_id,
            case_id=args.case_id,
            split=Split(args.split),
            include_unreviewed_confirmed=args.include_unreviewed_confirmed,
            force=args.force,
        )
    except ConfigError as exc:
        print(f"torus promote-review: config error: {exc}", file=sys.stderr)
        return 2
    except TorusError as exc:
        print(f"torus promote-review: {exc}", file=sys.stderr)
        return 1
    print(f"promoted case {written.set_id}/{written.case_id} under TORUS_DATA_DIR")
    return 0


def _cmd_doctor(config_dir: str | None) -> int:
    try:
        report = run_doctor(config_dir=config_dir)
    except ConfigError as exc:
        print(f"torus doctor: config error: {exc}", file=sys.stderr)
        return 1
    except TorusError as exc:
        print(f"torus doctor: {exc}", file=sys.stderr)
        return 1
    print(format_report(report), end="")
    return 0


def _cmd_label(args: argparse.Namespace) -> int:
    from torus.config import default_config_dir
    from torus.eval.label import (
        LabelCaseRequest,
        load_rows_json,
        open_pdf_locally,
        prompt_rows_interactive,
        resolve_template,
        write_labelled_case,
    )
    from torus.eval.schema import HandwritingLevel, ScanType, Split

    try:
        config_root = (
            Path(args.config_dir).expanduser()
            if args.config_dir
            else default_config_dir()
        )
        template = resolve_template(args.template_id, config_dir=config_root)

        if not args.no_open:
            open_pdf_locally(args.pdf)

        if args.rows_json is not None:
            rows = load_rows_json(Path(args.rows_json))
        else:
            print(
                f"Labelling {args.case_id!r} with template {template.id!r} "
                f"({len(template.scored_fields())} columns). "
                "Enter = omit column, - = explicit null."
            )
            rows = prompt_rows_interactive(template, row_count=args.rows)

        result = write_labelled_case(
            LabelCaseRequest(
                pdf_path=Path(args.pdf),
                set_id=args.set_id,
                case_id=args.case_id,
                template=template,
                split=Split(args.split),
                rows=rows,
                year=args.year,
                scan_type=ScanType(args.scan_type) if args.scan_type else None,
                handwriting_level=(
                    HandwritingLevel(args.handwriting_level)
                    if args.handwriting_level
                    else None
                ),
                page_count_expected=args.page_count,
                notes=args.notes,
                force=args.force,
            )
        )
    except ConfigError as exc:
        print(f"torus label: config error: {exc}", file=sys.stderr)
        return 2
    except EvalError as exc:
        print(f"torus label: {exc}", file=sys.stderr)
        return 1
    except TorusError as exc:
        print(f"torus label: {exc}", file=sys.stderr)
        return 1

    # Paths and ids only — never print field values.
    print(
        f"wrote case {result.set_id}/{result.case_id} "
        f"(template={result.template_id}) under TORUS_DATA_DIR"
    )
    print(f"  {result.path}")
    return 0


def _page_numbers(text: str) -> frozenset[int]:
    """``1,8,12`` as page positions from 0."""
    try:
        numbers = {int(part) for part in text.split(",")}
    except ValueError:
        numbers = {0}
    if min(numbers) < 1:
        raise argparse.ArgumentTypeError("give page numbers such as 1,8,12")
    return frozenset(number - 1 for number in numbers)


def _finished_readings(
    path: Path,
    readings_path: Path,
    pages: frozenset[int],
    *,
    template_id: str,
    config_hash: str,
) -> SavedReadings:
    """The finished run whose other pages are kept, copied aside before the change."""
    from torus.ingest.hashing import file_sha256
    from torus.service.readings import SavedReadings

    if not readings_path.is_file():
        raise ConfigError("--pages needs a finished run in the --out folder")
    saved = SavedReadings.load(readings_path)
    known = {page.index for page in saved.pages}
    if not pages <= known:
        raise ConfigError(f"--pages: this file has pages 1 to {len(known)}")
    kept = saved.reusable_pages(
        document_id=file_sha256(path),
        template_id=template_id,
        config_hash=config_hash,
    )
    if not known - pages <= set(kept):
        raise ConfigError(
            "--pages: the file or the settings changed since that run, or other "
            "pages were not read; run the whole file again"
        )
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = readings_path.with_name(f"{readings_path.stem}.before-{stamp}.json")
    shutil.copy2(readings_path, backup)
    print(f"torus run: earlier readings kept in {backup.name}")
    return saved


def _output_names(inputs: list[Path]) -> list[str]:
    """One name per input; the extension is added only when two would clash."""
    stems = [path.stem.lower() for path in inputs]
    return [
        path.name if stems.count(path.stem.lower()) > 1 else path.stem
        for path in inputs
    ]


def _cmd_run(args: argparse.Namespace) -> int:
    """Write one workbook and one log per input, replacing earlier ones."""
    from torus.run_log import crash_note
    from torus.service.run import collect_inputs

    if args.out is None or args.ocr_only or args.rectangles_only:
        return _run_pipeline(args)
    # A workbook path names its folder: outputs are always named after the input.
    folder = args.out.parent if args.out.suffix.lower() == ".xlsx" else args.out
    if folder.exists() and not folder.is_dir():
        print("torus run: --out must be a folder", file=sys.stderr)
        return 2
    try:
        inputs = collect_inputs(args.source)
    except TorusError as exc:
        print(f"torus run: {exc}", file=sys.stderr)
        return 1
    if not inputs:
        print("torus run: no supported files found", file=sys.stderr)
        return 1
    if getattr(args, "pages", None) is not None and len(inputs) != 1:
        print("torus run: --pages works on one file", file=sys.stderr)
        return 2
    folder.mkdir(parents=True, exist_ok=True)
    worst = 0
    names = _output_names(inputs)
    for number, (path, name) in enumerate(zip(inputs, names, strict=True), start=1):
        ending = "all_fields" if getattr(args, "all_fields", False) else "output"
        out = folder / f"{name}_{ending}.xlsx"
        print(f"=== {number}/{len(inputs)}: {path.name} -> {out.name}", flush=True)
        try:
            # Excel locks an open workbook; find out before the slow model calls.
            if out.exists():
                with out.open("r+b"):
                    pass
        except OSError:
            print(
                f"torus run: skipped, {out.name} is open; close it and run again",
                file=sys.stderr,
            )
            worst = max(worst, 1)
            continue
        one = argparse.Namespace(**{**vars(args), "source": path, "out": out})
        log_path = folder / f"{name}_logs.txt"
        try:
            code = _run_pipeline(
                one,
                log_path=log_path,
                readings_path=folder / f"{name}_readings.json",
                stages_path=folder / f"{name}_stages.json",
                images_path=(
                    folder / "images" / name
                    if getattr(args, "save_images", False)
                    else None
                ),
            )
        except Exception as exc:  # noqa: BLE001 — the other files must still run
            message = f"FILE FAILED ({type(exc).__name__}); no Excel saved"
            print(f"torus run: {path.name}: {message}", file=sys.stderr)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{message}\n{crash_note(exc)}")
            code = 1
        worst = max(worst, code)
        if code == 2:  # a setup problem affects every file
            return code
    return worst


def _shared_template(template: TemplateConfig, folder: Path) -> Path:
    """The one blank template in the output folder, refreshed unless it is open."""
    from torus.output.excel import write_blank_template

    path = folder / "template.xlsx"
    try:
        return write_blank_template(template, path)
    except PermissionError:
        return path


def _cmd_rebuild(args: argparse.Namespace) -> int:
    """Write workbooks again from saved readings, without any model."""
    from torus.config import load_config
    from torus.output.excel import write_workbook
    from torus.service.readings import SavedReadings, rebuild

    suffix = "_readings.json"
    files = (
        sorted(args.source.glob(f"*{suffix}"))
        if args.source.is_dir()
        else [args.source]
    )
    if not files:
        print("torus rebuild: no saved readings found", file=sys.stderr)
        return 1
    code = 0
    try:
        config = load_config(args.config_dir)
        for path in files:
            try:
                saved = SavedReadings.load(path)
                template = config.template(saved.template_id)
                folder = args.out or path.parent
                folder.mkdir(parents=True, exist_ok=True)
                name = path.name.removesuffix(suffix)
                summary = write_workbook(
                    args.template_xlsx or _shared_template(template, folder),
                    folder / f"{name}_output.xlsx",
                    template,
                    [
                        rebuild(
                            saved,
                            template,
                            config_hash=config.config_hash,
                            by_rule=config.pipeline.confidence.confirm_by_rule,
                            min_confidence=(
                                config.pipeline.confidence.confirm_min_model_confidence
                            ),
                        )
                    ],
                    config.pipeline.output,
                )
            except (TorusError, OSError, KeyError) as exc:
                reason = str(exc) if isinstance(exc, TorusError) else type(exc).__name__
                print(f"torus rebuild: {path.name}: {reason}", file=sys.stderr)
                code = 1
                continue
            print(f"rows={summary.rows} written={summary.written} {summary.path}")
    except ConfigError as exc:
        print(f"torus rebuild: config error: {exc}", file=sys.stderr)
        return 2
    return code


def _local_word_finder() -> WordFinder | None:
    from torus.service.placing import local_word_finder

    finder = local_word_finder()
    if finder is None:
        print(
            "torus run: Tesseract not found; values keep the page strip as their "
            "place, without a second reading"
        )
    return finder


def _unfinished(readings_path: Path, partial_path: Path) -> SavedReadings | None:
    """What a stopped run left, or a finished run in which some pages failed."""
    from torus.service.readings import SavedReadings

    for path in (partial_path, readings_path):
        try:
            saved = SavedReadings.load(path) if path.is_file() else None
        except TorusError:
            continue
        if saved is not None and (
            path == partial_path or any(p.unread for p in saved.pages)
        ):
            return saved
    return None


def _with_second_look(config: TorusConfig, *, again: bool = True) -> TorusConfig:
    """The same settings with the second reading of doubtful answers switched on.

    With --ask-fields the short prompts are used as well. Pages read with the long
    ones must not be reused then, so the settings get their own hash.
    ``again=False`` keeps the short prompts and leaves the second reading out.
    """
    from torus.config import compute_config_hash

    layout = config.pipeline.layout
    asking = layout.vision_localization.mode == "ask"
    vision = layout.vision_localization.model_copy(
        update={"second_look": again, "short_prompts": asking}
    )
    layout = layout.model_copy(update={"vision_localization": vision})
    pipeline = config.pipeline.model_copy(update={"layout": layout})
    update: dict[str, object] = {"pipeline": pipeline}
    if asking:
        update["config_hash"] = compute_config_hash(
            pipeline, config.readers, config.page_types, config.templates
        )
    return config.model_copy(update=update)


def _with_ask_fields(config: TorusConfig) -> TorusConfig:
    """Ask for each page's fields by description; labels are not matched in code.

    No second reader takes part, so nothing is confirmed. The settings get their own
    hash: pages read the other way must not be reused by --resume.
    """
    from torus.config import compute_config_hash

    layout = config.pipeline.layout
    vision = layout.vision_localization.model_copy(
        update={"mode": "ask", "second_reader": None, "second_look": False}
    )
    layout = layout.model_copy(update={"vision_localization": vision})
    pipeline = config.pipeline.model_copy(update={"layout": layout})
    return config.model_copy(
        update={
            "pipeline": pipeline,
            "config_hash": compute_config_hash(
                pipeline, config.readers, config.page_types, config.templates
            ),
        }
    )


def _write_all_fields(
    everything: list[SavedReadings], out: Path, say: Callable[[str], None]
) -> int:
    from torus.output.all_fields import write_all_fields

    if not everything:
        print("torus run: nothing could be read in this file", file=sys.stderr)
        return 1
    say("STEP 7/7 WRITE EXCEL: saving every label and value")
    count = write_all_fields(everything[0], out)
    say(f"saved {out}")
    unread = sum(page.unread for page in everything[0].pages)
    print(f"values={count} pages_not_read={unread}")
    return 0


def _copies_pages(config: TorusConfig) -> bool:
    """Whether the model writes down whole pages, not only the template's fields."""
    vision = config.pipeline.layout.vision_localization
    return vision.enabled and vision.mode == "transcribe"


def _run_pipeline(
    args: argparse.Namespace,
    log_path: Path | None = None,
    readings_path: Path | None = None,
    stages_path: Path | None = None,
    images_path: Path | None = None,
) -> int:
    from torus.config import load_config
    from torus.consensus.calibrate import Calibrator
    from torus.doctor.weights import model_dir
    from torus.output.excel import write_workbook
    from torus.readers import ReaderRegistry, ReaderRunner
    from torus.run_log import RunLog
    from torus.service.diagnostics import funnel_table
    from torus.service.outcomes import run_settings, save_report, stage_report
    from torus.service.readings import asking_template
    from torus.service.run import (
        RunContext,
        RunnerReaders,
        collect_inputs,
        default_llm_client,
        run_files,
        run_rectangles_only,
    )

    try:
        config = load_config(args.config_dir)
        all_fields = getattr(args, "all_fields", False)
        if all_fields and (
            args.ask_fields
            or args.ocr_only
            or args.rectangles_only
            or args.stage_funnel
            or getattr(args, "pages", None) is not None
        ):
            print(
                "torus run: --all-fields copies whole files; run it without "
                "--ask-fields, --ocr-only, --rectangles-only, --stage-funnel or "
                "--pages",
                file=sys.stderr,
            )
            return 2
        if args.ask_fields:
            config = _with_ask_fields(config)
        if args.second_look:
            config = _with_second_look(config)
        elif args.short_prompts and args.ask_fields:
            config = _with_second_look(config, again=False)
        if all_fields and not _copies_pages(config):
            print(
                "torus run: --all-fields needs vision_localization switched on in "
                "transcribe mode",
                file=sys.stderr,
            )
            return 2
        if args.rectangles_only and args.ocr_only:
            print(
                "torus run: choose either --rectangles-only or --ocr-only",
                file=sys.stderr,
            )
            return 2
        if args.stage_funnel and (args.ocr_only or args.debug_content):
            print(
                "torus run: --stage-funnel requires a full run and cannot be "
                "combined with --debug-content",
                file=sys.stderr,
            )
            return 2
        if args.rectangles_only:
            if args.source.is_dir():
                print(
                    "torus run: --rectangles-only currently accepts one PDF file",
                    file=sys.stderr,
                )
                return 2
            pdf_path, log_path = run_rectangles_only(args.source, config)
            print(f"rectangle preview: {pdf_path}")
            print(f"rectangle log: {log_path}")
            return 0

        if args.out is None and not args.ocr_only:
            print(
                "torus run: --out is required unless a diagnostic-only mode is used",
                file=sys.stderr,
            )
            return 2
        if args.template_id is None:
            print(
                "torus run: --template is required for a full or OCR-only run",
                file=sys.stderr,
            )
            return 2
        try:
            template = config.template(args.template_id)
        except KeyError as exc:
            raise ConfigError(str(exc.args[0])) from exc
        if args.ask_fields:
            template = asking_template(template)

        calibrator_path = args.calibrator
        if calibrator_path is None and not args.ocr_only:
            root = model_dir()
            default = (
                root / "calibration" / "calibrator.json" if root is not None else None
            )
            calibrator_path = default if default and default.is_file() else None
        calibrator = (
            Calibrator.load(calibrator_path)
            if calibrator_path and not args.ocr_only
            else None
        )

        inputs = collect_inputs(args.source)
        if not inputs:
            print("torus run: no supported files found", file=sys.stderr)
            return 1

        runner = ReaderRunner(ReaderRegistry(config.readers))
        active_readers: list[str] = []
        for name in runner.registry.available_names():
            spec = runner.registry.config.get(name)
            if spec is None or name == "stub_echo":
                continue
            if spec.capabilities.printed or spec.capabilities.handwriting:
                active_readers.append(name)
        classify_cfg = config.pipeline.classify
        remote = load_remote_llm()
        if remote is not None:
            print(
                "WARNING: remote model is on; page images and extracted text are "
                f"sent to {urlsplit(remote.base_url).hostname}",
                file=sys.stderr,
            )
        endpoint_configured = remote is not None or bool(
            os.environ.get(classify_cfg.vlm.endpoint_env, "").strip()
        )
        localization_cfg = config.pipeline.layout.vision_localization
        localizer_entry = runner.registry.get_entry(localization_cfg.reader_name)
        if not localization_cfg.enabled:
            localizer_state = "disabled"
        elif localizer_entry is None:
            localizer_state = f"{localization_cfg.reader_name} (not in reader registry)"
        elif not localizer_entry.available:
            localizer_state = (
                f"{localization_cfg.reader_name} "
                f"(unavailable: {localizer_entry.skip_reason})"
            )
        else:
            localizer_model = localizer_entry.spec.model or "module default"
            localizer_endpoint = remote is not None or bool(
                os.environ.get("TORUS_LLM_URL", "").strip()
            )
            localizer_state = (
                f"{localization_cfg.reader_name} (eligible; "
                f"model={localizer_model}; "
                f"endpoint={'configured' if localizer_endpoint else 'missing'})"
            )
        mapper_state = "enabled" if config.pipeline.mapping.enabled else "disabled"
        if not args.stage_funnel:
            print(
                "Run components: "
                f"readers={','.join(active_readers) if active_readers else 'none'}; "
                f"page_classifier={classify_cfg.strategy.value} "
                f"(VLM endpoint "
                f"{'configured' if endpoint_configured else 'not configured'}); "
                f"field_localizer={localizer_state}; "
                f"field_mapper={mapper_state}",
                flush=True,
            )
        if not active_readers:
            print(
                "torus run: no enabled, ready text-capable readers; "
                "enable a reader in config/local.yaml or config/local.yml",
                file=sys.stderr,
            )
            return 2
        if args.debug_content:
            data_root = os.environ.get("TORUS_DATA_DIR", "").strip()
            if not data_root:
                print(
                    "torus run: --debug-content requires TORUS_DATA_DIR",
                    file=sys.stderr,
                )
                return 2
            print(
                "WARNING: --debug-content writes OCR text and source-page images "
                f"under {Path(data_root).expanduser().resolve() / 'debug'}"
            )
        ctx = RunContext(
            config=config,
            template=template,
            readers=RunnerReaders(runner, localization_cfg, config.pipeline.preprocess),
            llm_client=None if args.ocr_only else default_llm_client(config),
            calibrator=calibrator,
            overwrite_debug=True,
        )
        if readings_path is not None:
            # Not an answer sheet yet, but already paid for: keep it first.
            partial_path = readings_path.with_name(f"{readings_path.stem}.partial.json")
            pages = getattr(args, "pages", None)
            if pages is not None:
                ctx.only_pages = pages
                ctx.resume = _finished_readings(
                    inputs[0],
                    readings_path,
                    pages,
                    template_id=template.id,
                    config_hash=config.config_hash,
                )
            elif getattr(args, "resume", False):
                ctx.resume = _unfinished(readings_path, partial_path)
                if ctx.resume is None:
                    print("torus run: nothing to continue; reading the whole file")
            ctx.on_progress = lambda saved: saved.save(partial_path)

            def finished(saved: SavedReadings) -> None:
                saved.save(readings_path)
                partial_path.unlink(missing_ok=True)

            ctx.on_readings = finished
        everything: list[SavedReadings] = []
        if all_fields:
            ctx.stop_after_reading = True
            keep = ctx.on_readings

            def collect(saved: SavedReadings) -> None:
                if keep is not None:
                    keep(saved)
                everything.append(saved)

            ctx.on_readings = collect
        # Switched off: about 14 s a page, and no value was shown to get better by it.
        # The second look uses the strip the answer was read from. Uncomment to use it.
        # if args.ask_fields and args.second_look:
        #     ctx.find_places = _local_word_finder()
        if localization_cfg.second_reader or images_path is not None:
            finder = _local_word_finder()
            if localization_cfg.second_reader and localization_cfg.enabled:
                ctx.find_words = finder
        settings = run_settings(
            config,
            readers=active_readers,
            remote_url=remote.base_url if remote is not None else None,
            calibrated=calibrator is not None,
            second_reader="tesseract" if ctx.find_words is not None else None,
        )
        if stages_path is not None:
            ctx.on_result = lambda saved, result: save_report(
                stage_report(saved, result, template, settings=settings), stages_path
            )
        if images_path is not None:
            from torus.output.page_images import PageImages

            ctx.images = PageImages(
                images_path,
                names={f.key: f.excel_header for f in template.fields},
                find_words=finder,
            )
        run_log = RunLog(log_path, [path.name for path in inputs])
        with run_log:
            run_log(
                "SETTINGS: "
                + "; ".join(f"{name}={value}" for name, value in settings.items())
            )
            report = run_files(
                inputs,
                ctx,
                progress=run_log,
                ocr_only=args.ocr_only,
                debug_content=args.debug_content,
                suppress_debug_log=args.stage_funnel,
            )

        if args.ocr_only:
            print(
                f"OCR-only run: files ok={report.files_ok} "
                f"failed={report.files_failed}; diagnostics are under "
                "TORUS_DATA_DIR\\debug"
            )
            for line in report.failed_files:
                print(f"  failed: {line}", file=sys.stderr)
            return 1 if report.files_failed else 0

        assert args.out is not None
        if all_fields:
            return _write_all_fields(everything, args.out, run_log)
        run_log("STEP 7/7 WRITE EXCEL: saving the results")
        template_xlsx = args.template_xlsx
        if template_xlsx is None:
            template_xlsx = _shared_template(template, args.out.parent)
        summary = write_workbook(
            template_xlsx,
            args.out,
            template,
            report.results,
            config.pipeline.output,
        )
        run_log(f"saved {summary.path}")
        run_log(f"full log: {run_log.path}")
        if stages_path is not None:
            run_log(f"why each column was filled or empty: {stages_path}")
        if args.stage_funnel:
            counts = report.funnel.counts()
            print("Funnel counts (measured survivors):")
            print(
                funnel_table(
                    counts,
                    crop_outcomes=report.funnel.crop_outcomes(),
                    validator_outcomes=report.funnel.validator_outcomes(),
                    rejection_counts=report.funnel.rejection_counts(),
                )
            )
            print("Top three stage drops (derived differences of measured counts):")
            for stage, count in report.funnel.top_drops():
                print(f"{stage} | {count}")
            zero_word_types = report.funnel.zero_ocr_page_types()
            print("Page types with zero OCR words (measured):")
            if zero_word_types:
                for page_type, count in zero_word_types.items():
                    print(f"{page_type} | {count}")
            else:
                print("none")
            return 1 if report.files_failed else 0
    except ConfigError as exc:
        print(f"torus run: config error: {exc}", file=sys.stderr)
        return 2
    except TorusError as exc:
        print(f"torus run: {exc}", file=sys.stderr)
        return 1

    # Counts and paths only — never field values.
    print(
        f"files ok={report.files_ok} failed={report.files_failed}; "
        f"rows={summary.rows} written={summary.written} "
        f"protected={summary.skipped_protected} "
        f"not_written_by_status={summary.skipped_status} "
        f"failed_check_review_only={summary.skipped_invalid} "
        f"empty={summary.skipped_empty}"
    )
    print(f"  {summary.path}")
    for line in report.failed_files:
        print(f"  failed: {line}", file=sys.stderr)
    return 1 if report.files_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
