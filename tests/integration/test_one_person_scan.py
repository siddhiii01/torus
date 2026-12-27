"""A scanned file without page text stays on one row across repeated form pages."""

from __future__ import annotations

from torus.classify.persons import assign_persons
from torus.config import load_config
from torus.core.models import BBox, Page, TranscribedText
from torus.mapping.rows import PageOwner
from torus.service.readings import SavedPage, SavedReadings, rebuild


def test_repeated_form_pages_would_split_without_the_template_setting() -> None:
    config = load_config()
    pages = [
        Page(index=i, width=10, height=10, page_type="application_form")
        for i in range(3)
    ]
    result = assign_persons(pages, config.page_types)
    assert result.person_count == 3
    assert not any(p.source == "cue" for p in result.pages)
    assert config.template("deb_v1").one_person


def test_printed_role_words_do_not_split_a_customer_over_rows() -> None:
    template = load_config().template("deb_v1")
    piece = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)
    answers = [("Name of Applicant", "ASHA TEST"), ("Mobile No.", "9000000001")]
    saved = SavedReadings(
        file_stem="synthetic",
        document_id="d",
        template_id=template.id,
        page_count=2,
        owners=[
            PageOwner(page_index=i, person_index=i, person_role="guarantor")
            for i in range(2)
        ],
        pages=[
            SavedPage(
                index=i,
                page_type="application_form",
                texts=[TranscribedText(label=label, value=value, piece=piece)],
            )
            for i, (label, value) in enumerate(answers)
        ],
    )
    split = template.model_copy(update={"one_person": False})
    assert len(rebuild(saved, split, config_hash="x").rows) == 2
    (row,) = rebuild(saved, template, config_hash="x").rows
    assert row["mobile_no"].value == "9000000001" and row["customer_name"].value
