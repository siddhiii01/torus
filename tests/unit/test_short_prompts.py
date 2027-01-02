"""The website's choice without the second look keeps the short prompts."""

from pathlib import Path

from ui.store import DEB_ONCE, DEB_TWICE, METHODS

from torus.cli import _with_ask_fields, _with_second_look
from torus.config import load_config


def test_short_prompts_without_the_second_look() -> None:
    asked = _with_ask_fields(load_config(Path("config")))
    once = _with_second_look(asked, again=False)
    twice = _with_second_look(asked)
    one = once.pipeline.layout.vision_localization
    two = twice.pipeline.layout.vision_localization
    assert one.short_prompts and not one.second_look
    assert two.short_prompts and two.second_look
    assert len({asked.config_hash, once.config_hash, twice.config_hash}) == 3


def test_the_website_offers_both() -> None:
    assert "--second-look" not in METHODS[DEB_ONCE].options
    assert "--second-look" in METHODS[DEB_TWICE].options
