# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — docs/llms.txt is generated from nav and the pages, and kept current
"""Hold ``tools/generate_llms_txt.py`` to its URL, section, description and refusal rules.

Synthetic ``mkdocs.yml`` trees exercise flat and grouped navigation, the
directory-URL normalisation, the description extraction and every refusal. The
committed ``docs/llms.txt`` must equal what the tool renders from the repository.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from tools import generate_llms_txt as tool
from tools.generate_llms_txt import Entry, LlmsTxtError, description, nav_entries, page_url
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[2]


def _site(tmp_path: Path, config: str, pages: dict[str, str]) -> Path:
    (tmp_path / "mkdocs.yml").write_text(config, encoding="utf-8")
    for name, text in pages.items():
        path = tmp_path / "docs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path


CONFIG = (
    "site_name: Demo\n"
    "site_description: A demo site\n"
    "site_url: https://example.invalid/demo\n"
    "nav:\n"
    "  - Home: index.md\n"
    "  - guide.md\n"
    "  - External: https://example.invalid/elsewhere\n"
    "  - Reference:\n"
    "    - API: ref/index.md\n"
    "    - Deeper:\n"
    "      - Wire: ref/wire.md\n"
)
PAGES = {
    "index.md": "<!--\nheader\n-->\n\n# Home\n\nThe home page. More text.\n",
    "guide.md": "# Guide\n\nA guide to the demo.\n",
    "ref/index.md": "# API\n\nThe API reference.\n",
    "ref/wire.md": "# Wire\n\nThe wire format.\n",
}


@pytest.mark.parametrize(
    ("site_url", "page", "url"),
    [
        ("https://h.invalid/s", "index.md", "https://h.invalid/s/"),
        ("https://h.invalid/s/", "index.md", "https://h.invalid/s/"),
        ("https://h.invalid/s", "foo.md", "https://h.invalid/s/foo/"),
        ("https://h.invalid/s//", "a/b.md", "https://h.invalid/s/a/b/"),
        ("https://h.invalid/s", "a/index.md", "https://h.invalid/s/a/"),
    ],
)
def test_page_urls_are_directory_urls_under_one_trailing_slash(
    site_url: str, page: str, url: str
) -> None:
    """The address of a page is its folder on the site, with one slash at the end."""
    assert page_url(site_url, page) == url


def test_nav_entries_flatten_groups_under_the_top_level_title_and_skip_links() -> None:
    """Each page is listed once, under the title of its outermost group."""
    nav = [
        {"Home": "index.md"},
        "guide.md",
        {"External": "https://example.invalid/x"},
        {"Reference": [{"API": "ref/index.md"}, {"Deeper": [{"Wire": "ref/wire.md"}]}]},
    ]
    assert list(nav_entries(nav)) == [
        Entry("Documentation", "Home", "index.md"),
        Entry("Documentation", "guide.md", "guide.md"),
        Entry("Reference", "API", "ref/index.md"),
        Entry("Reference", "Wire", "ref/wire.md"),
    ]


@pytest.mark.parametrize(
    "nav",
    [[["nested.md"]], [{"A": "a.md", "B": "b.md"}], [{"A": None}], [{"A": 3}]],
    ids=["list-item", "two-keys", "no-path", "number"],
)
def test_a_malformed_nav_item_is_refused(nav: list[object]) -> None:
    """An item that names no page, or more than one, is an error."""
    with pytest.raises(LlmsTxtError):
        list(nav_entries(nav))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("# T\n\nOne. Two.\n", "One."),
        ("# T\n\n## Sub\n\n- item\n\n| a |\n\n> quote\n\nProse here\n", "Prose here"),
        ("# T\n\n```python\nx = 1\n```\n\nAfter code.\n", "After code."),
        ("# T\n\n    indented code\n\nAfter indent.\n", "After indent."),
        ("# T\n\nLine one\nline two.\n- a list ends it\n", "Line one line two."),
        ("# T\n\nStops here\n```\ncode\n```\n", "Stops here"),
        ("# T\n\n!!! note\n\n<div>x</div>\n\n![badge](a.png)\n\nA ![i](b.png) text.\n", "A text."),
        ("# T\n\nSee [the page](p.md) and [ref][r]. End.\n", "See the page and ref."),
        (
            "# T\n\nRun `XDG_STATE_HOME/x_y` **now** and *soon*.\n",
            "Run XDG_STATE_HOME/x_y now and soon.",
        ),
        (
            "# T\n\nA _word_ and snake_case_name, <b>bold</b>.\n",
            "A word and snake_case_name, bold.",
        ),
        ("# T\n\nWhat? Rest.\n", "What?"),
        ("# T\n\nNo end at all\n", "No end at all"),
        ("<!--\n# not a heading\n-->\n# T\n\nAfter the comment.\n", "After the comment."),
        ("# T\n\n**Version:** 4.3.0\n**Date**: today\n\nThe page.\n", "The page."),
        ("# T\n\nVersion: 4.3.0\nLast updated: today\n\nThe page.\n", "The page."),
        ("# T\n\n**Goal:** run one neuron.\n", "Goal: run one neuron."),
        ("# T\n\n1. **Item**\nmore of the item\n\nThe page.\n", "The page."),
        ("# T\n## Sub\nDirectly below.\n", "Directly below."),
    ],
    ids=[
        "first-sentence",
        "skips-blocks",
        "skips-fence",
        "skips-indented-code",
        "joins-lines-stops-at-list",
        "stops-at-fence",
        "skips-admonition-html-image",
        "links",
        "code-verbatim-emphasis",
        "underscores-tags",
        "question",
        "no-sentence-end",
        "html-comment-header",
        "skips-page-data",
        "skips-page-data-without-emphasis",
        "keeps-a-goal",
        "skips-the-rest-of-a-list-item",
        "takes-the-line-below-a-heading",
    ],
)
def test_the_description_is_the_first_prose_sentence_in_plain_text(
    text: str, expected: str
) -> None:
    """Code, lists, tables, page data and markup are not taken for the sentence."""
    assert description(text, page="p.md") == expected


def test_a_long_sentence_is_cut_at_a_word_with_an_ellipsis() -> None:
    """The description keeps its limit and shows that something is missing."""
    sentence = "word, " * 60 + "end."
    result = description(f"# T\n\n{sentence}\n", page="p.md")
    assert len(result) <= tool.MAX_DESCRIPTION
    assert result.endswith("word…")


@pytest.mark.parametrize(
    ("text", "message"),
    [("No heading.\n", "no H1"), ("# T\n\n- only a list\n\n## Sub\n", "no prose paragraph")],
)
def test_a_page_without_an_h1_or_prose_is_refused(text: str, message: str) -> None:
    """A page that says nothing about itself is an error, not an empty entry."""
    with pytest.raises(LlmsTxtError, match=message):
        description(text, page="p.md")


def test_render_writes_sections_urls_and_descriptions(tmp_path: Path) -> None:
    """The index of a small site is written out in full."""
    root = _site(tmp_path, CONFIG, PAGES)
    assert tool.render(root) == (
        "# Demo\n\n"
        "> A demo site\n\n"
        "## Documentation\n\n"
        "- [Home](https://example.invalid/demo/): The home page.\n"
        "- [guide.md](https://example.invalid/demo/guide/): A guide to the demo.\n\n"
        "## Reference\n\n"
        "- [API](https://example.invalid/demo/ref/): The API reference.\n"
        "- [Wire](https://example.invalid/demo/ref/wire/): The wire format.\n"
    )


def test_render_honours_docs_dir_and_omits_a_missing_summary(tmp_path: Path) -> None:
    """A site can keep its pages elsewhere and need not describe itself."""
    config = "site_name: D\nsite_url: https://e.invalid\ndocs_dir: pages\nnav:\n  - index.md\n"
    (tmp_path / "pages").mkdir()
    (tmp_path / "pages" / "index.md").write_text("# D\n\nHello.\n", encoding="utf-8")
    (tmp_path / "mkdocs.yml").write_text(config, encoding="utf-8")
    assert tool.render(tmp_path) == (
        "# D\n\n## Documentation\n\n- [index.md](https://e.invalid/): Hello.\n"
    )


@pytest.mark.parametrize(
    ("config", "pages", "message"),
    [
        (CONFIG, {**PAGES, "guide.md": None}, "does not exist"),
        (
            "site_name: D\nsite_url: https://e.invalid\nnav:\n  - Secret: internal/x.md\n",
            {"internal/x.md": "# X\n\nHidden.\n"},
            "excludes",
        ),
        ("- a list\n", {}, "not a YAML mapping"),
        ("site_name: D\nnav:\n  - index.md\n", {}, "site_url is missing"),
    ],
    ids=["missing-page", "excluded-page", "not-a-mapping", "missing-key"],
)
def test_render_refuses_what_would_list_a_false_entry(
    tmp_path: Path, config: str, pages: dict[str, str | None], message: str
) -> None:
    """A missing or excluded page and an incomplete configuration are errors."""
    root = _site(tmp_path, config, {k: v for k, v in pages.items() if v is not None})
    with pytest.raises(LlmsTxtError, match=message):
        tool.render(root)


def test_update_then_check_then_stale(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The check passes after an update and fails again when a page changes."""
    root = _site(tmp_path, CONFIG, PAGES)
    assert tool.main(["--check"], root=root) == 1
    assert "is stale" in capsys.readouterr().err
    assert tool.main(["--update"], root=root) == 0
    assert "4 pages" in capsys.readouterr().out
    assert tool.main(["--check"], root=root) == 0
    assert "is current" in capsys.readouterr().out
    (root / "docs" / "guide.md").write_text("# Guide\n\nChanged.\n", encoding="utf-8")
    assert tool.main(["--check"], root=root) == 1


@pytest.mark.parametrize(
    "config", ["site_name: [unclosed\n", "site_name: D\nsite_url: u\nnav:\n  - gone.md\n"]
)
def test_a_render_error_fails_without_writing(
    tmp_path: Path, config: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A site that cannot be read leaves no index behind."""
    (tmp_path / "mkdocs.yml").write_text(config, encoding="utf-8")
    assert tool.main(["--update"], root=tmp_path) == 1
    assert "llms.txt: FAIL:" in capsys.readouterr().err
    assert not (tmp_path / "docs" / "llms.txt").exists()


def test_exactly_one_mode_is_required() -> None:
    """Without a mode the command ends with a usage error."""
    with pytest.raises(SystemExit) as raised:
        tool.main([])
    assert raised.value.code == 2


def test_a_python_name_tag_is_read_as_text(tmp_path: Path) -> None:
    """A Markdown extension's Python name is kept as text; the named object is not looked up."""
    path = tmp_path / "mkdocs.yml"
    path.write_text(
        CONFIG + "markdown_extensions:\n  - fence:\n      format: !!python/name:no.such.module.f\n",
        encoding="utf-8",
    )
    config = tool.load_config(path)
    assert config["markdown_extensions"] == [{"fence": {"format": "name:no.such.module.f"}}]


def test_the_committed_file_is_current_and_starts_with_the_site_name() -> None:
    """The command finds the committed index current."""
    text = (ROOT / "docs" / "llms.txt").read_text(encoding="utf-8")
    assert text.startswith("# SC-NeuroCore Documentation\n\n> ")
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "generate_llms_txt.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(1800),
    )
    assert done.returncode == 0, done.stderr
    assert "is current" in done.stdout
