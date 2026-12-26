"""The chapters keep the numbering and the markup that docs/writing-guide.md asks for."""

import re
import tomllib
from pathlib import Path

import pytest

from debugger.figures import FIGURES

DOCS = Path(__file__).parent.parent / "docs"
CHAPTERS = sorted(p for p in (DOCS / "learn").iterdir() if re.match(r"\d\d-", p.name))
PAGES = sorted((DOCS / "learn").rglob("*.md"))


@pytest.mark.parametrize("chapter", CHAPTERS, ids=lambda p: p.name)
def test_a_chapter_title_and_its_index_entry_use_the_folder_number(chapter: Path) -> None:
    number = chapter.name[:2]
    assert (chapter / "README.md").read_text(encoding="utf-8").startswith(f"# {number}. ")
    index = (DOCS / "learn" / "README.md").read_text(encoding="utf-8")
    assert re.search(rf"^\| {number} \| \[.+\]\({chapter.name}/README\.md\)", index, re.MULTILINE)


def test_the_sidebar_of_the_site_lists_every_chapter_in_order() -> None:
    config = (DOCS.parent / "zensical.toml").read_text(encoding="utf-8")
    nav = str(tomllib.loads(config)["project"]["nav"])
    assert re.findall(r"learn/(\d\d-[\w-]+)/README\.md", nav) == [
        c.name
        for c in CHAPTERS
        if not c.name.startswith("00-")  # an appendix, linked from the cover
    ]


def test_figures_live_in_the_folder_of_a_chapter() -> None:
    """A figure may come before its chapter while the index marks that chapter as planned."""
    names = {chapter.name for chapter in CHAPTERS}
    index = (DOCS / "learn" / "README.md").read_text(encoding="utf-8")
    planned = set(re.findall(r"^\| (\d\d) \| [^|]*\*planned\*", index, re.MULTILINE))
    names |= {spec.doc for spec in FIGURES.values() if spec.doc[:2] in planned}
    assert {spec.doc for spec in FIGURES.values()} <= names
    assert {p.name for p in (DOCS / "figures").iterdir() if p.is_dir()} <= names


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(DOCS)))
def test_hidden_blocks_render_on_the_site_and_on_github(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    for tag in re.findall(r"<details[^>]*>", text):
        assert 'markdown="1"' in tag, "without it the site shows the raw Markdown"
    assert not re.search(r"</summary>\n(?!\n)", text), "GitHub needs a blank line after the summary"
