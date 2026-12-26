"""A scanned file without page text stays on one row across repeated form pages."""

from __future__ import annotations

from torus.classify.persons import assign_persons
from torus.config import load_config
from torus.core.models import Page


def test_repeated_form_pages_would_split_without_the_template_setting() -> None:
    config = load_config()
    pages = [
        Page(index=i, width=10, height=10, page_type="application_form")
        for i in range(3)
    ]
    result = assign_persons(pages, config.page_types)
    assert result.person_count == 3
    assert not any(p.source == "cue" for p in result.pages)
    assert config.template("deb_v1").one_person_unless_named
