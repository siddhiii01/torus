"""Ask only for page types, to compare two sets of page-type rules cheaply.

One model request per page and settings folder. Prints page numbers and types,
never document text.
"""

from __future__ import annotations

from pathlib import Path

from torus.classify import build_page_classifier
from torus.config import load_config
from torus.core.errors import EvalError
from torus.ingest import ingest
from torus.service.run import _preprocess


def compare_page_types(path: Path, config_dirs: list[Path | None]) -> list[str]:
    """One line per page with the type each settings folder leads to."""
    configs = [load_config(folder) for folder in config_dirs]
    files = [path] if path.is_file() else sorted(path.glob("*.pdf"))
    if not files:
        raise EvalError("no PDF found")
    classifiers = [
        build_page_classifier(config.page_types, config.pipeline.classify)
        for config in configs
    ]
    lines: list[str] = []
    for file in files:
        document = ingest(file, pipeline=configs[0].pipeline).document
        _preprocess(document, configs[0])
        for page in document.pages:
            answers = [classifier.classify(page) for classifier in classifiers]
            told = [f"{a.page_type} ({a.confidence:.2f})" for a in answers]
            differ = len({a.page_type for a in answers}) > 1
            lines.append(
                f"{file.stem} | {page.index + 1} | {' | '.join(told)}"
                f"{' | DIFFERENT' if differ else ''}"
            )
    return lines
