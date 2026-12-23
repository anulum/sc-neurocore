# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — generate and verify docs/llms.txt from the documentation navigation
"""Generate (or verify) ``docs/llms.txt``, the llmstxt.org index of the documentation site.

The file starts with ``# <site_name>`` and a ``> <site_description>`` summary.
Then comes one ``##`` section per top-level ``nav`` group, with one line per page:
``- [Title](absolute URL): description``. Top-level pages that belong to no group
are listed under ``## Documentation``.

- **Titles** come from ``nav``.
- **URLs** join the normalised ``site_url`` (one trailing slash) with the page's
  directory URL: ``index.md`` becomes the site root and ``a/b.md`` becomes ``a/b/``.
- **Descriptions** take the first prose paragraph after the page's H1, with its
  Markdown removed, cut at the first sentence end and capped at
  :data:`MAX_DESCRIPTION` characters. Prose here means not a heading, list, quote,
  table, code fence, admonition or HTML block, and not a paragraph of page data that
  starts with a label such as ``**Version:**``. The output therefore depends only on
  the committed files.

**Refused:** a ``nav`` page that does not exist, a page under an excluded
directory, a page without an H1, and a page without a prose paragraph.

``mkdocs.yml`` is read with a safe loader. The Python name tags MkDocs resolves for
its Markdown extensions are read as plain text, so nothing is imported or called.

``--update`` writes the file and ``--check`` fails when it is stale. MkDocs copies
``docs/llms.txt`` to the site root, and REUSE covers it through the ``docs/**``
annotation, so it carries no header and llmstxt.org's ``#`` first line holds.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("docs") / "llms.txt"
MAX_DESCRIPTION = 200
DEFAULT_SECTION = "Documentation"
EXCLUDED_DIRECTORIES = ("internal/", "_generated/", "readme/")
"""Page directories the site excludes; a ``nav`` entry into one is refused."""

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_FENCE = re.compile(r"^\s*(```|~~~)")
_NOT_PROSE = re.compile(r"^\s*(#|>|\||[-*+]\s|\d+[.)]\s|<|!!!|\?\?\?|!\[|\[!|---|\*\*\*|___)")
_RECORD = re.compile(r"\*\*(?!Goal)[^*:]+(:\*\*|\*\*:)\s|(Version|Date|Status|Last updated):\s")
"""The start of a paragraph of page data, such as ``**Version:** 4.3.0``; only a goal describes the page."""
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_REFERENCE_LINK = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_CODE = re.compile(r"`([^`]*)`")
"""A code span; ``split`` puts its content at odd indexes, kept verbatim."""
_STAR_EMPHASIS = re.compile(r"(\*\*|\*)(\S(?:.*?\S)?)\1")
_UNDERSCORE_EMPHASIS = re.compile(r"(?<!\w)(__|_)(\S(?:.*?\S)?)\1(?!\w)")
"""Underscore emphasis never starts or ends inside a word, as in CommonMark."""
_TAG = re.compile(r"<[^>]+>")
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")


class LlmsTxtError(Exception):
    """The navigation or a page cannot produce a truthful ``llms.txt`` entry."""


def _tag_text(loader: yaml.SafeLoader, suffix: str, node: yaml.Node) -> str:
    """Return the tag's own text; the object it names is never looked up."""
    return suffix


# PyYAML ships no types, so a class statement would subclass Any, which the strict type check refuses.
_ConfigLoader: Any = type("_ConfigLoader", (yaml.SafeLoader,), {})
"""A safe loader of its own that reads ``!!python/...`` tags as the text after ``python/``."""
_ConfigLoader.add_multi_constructor("tag:yaml.org,2002:python/", _tag_text)


@dataclass(frozen=True)
class Entry:
    """One listed page.

    Attributes
    ----------
    section : str
        The ``##`` section the page is listed under.
    title : str
        The page title from ``nav``.
    page : str
        The page path relative to the docs directory.
    """

    section: str
    title: str
    page: str


def load_config(path: Path) -> dict[str, Any]:
    """Read ``mkdocs.yml`` without resolving its Python name tags.

    Parameters
    ----------
    path : Path
        The configuration file.

    Returns
    -------
    dict[str, Any]
        Its content.

    Raises
    ------
    LlmsTxtError
        When the file is not a mapping or lacks ``site_name``, ``site_url`` or ``nav``.
    """
    loader = _ConfigLoader(path.read_text(encoding="utf-8"))
    try:
        config = loader.get_single_data()
    finally:
        loader.dispose()
    if not isinstance(config, dict):
        raise LlmsTxtError(f"{path}: not a YAML mapping")
    for key in ("site_name", "site_url", "nav"):
        if not config.get(key):
            raise LlmsTxtError(f"{path}: {key} is missing")
    return config


def nav_entries(nav: list[Any]) -> Iterator[Entry]:
    """Yield every page of ``nav`` with its section; external links are skipped.

    Parameters
    ----------
    nav : list[Any]
        The value of ``nav`` in ``mkdocs.yml``.

    Yields
    ------
    Entry
        Section, title and path of one page, in the order of the navigation.

    Raises
    ------
    LlmsTxtError
        When an item is neither a page path nor a one-key mapping.
    """
    yield from _walk(nav, None)


def _walk(items: list[Any], section: str | None) -> Iterator[Entry]:
    """Yield the pages of one ``nav`` level; ``section`` is the top-level group."""
    for item in items:
        if isinstance(item, str):
            title, value = item, item
        elif isinstance(item, dict) and len(item) == 1:
            ((title, value),) = item.items()
        else:
            raise LlmsTxtError(f"nav item {item!r} is neither a page nor a one-key mapping")
        if isinstance(value, list):
            yield from _walk(value, section or str(title))
        elif not isinstance(value, str):
            raise LlmsTxtError(f"nav item {title!r} has no page path")
        elif "://" not in value:
            yield Entry(section or DEFAULT_SECTION, str(title), value)


def page_url(site_url: str, page: str) -> str:
    """Return the absolute directory URL MkDocs builds for ``page``."""
    base = site_url.rstrip("/") + "/"
    stem = page.removesuffix(".md")
    if stem == "index":
        return base
    return f"{base}{stem.removesuffix('/index')}/"


def description(text: str, *, page: str) -> str:
    """Return the first sentence of the first prose paragraph after the H1.

    Parameters
    ----------
    text : str
        Content of the page.
    page : str
        Its path, for the messages.

    Returns
    -------
    str
        The sentence without markup, cut at a word when it is longer than ``MAX_DESCRIPTION``.

    Raises
    ------
    LlmsTxtError
        When the page has no H1 or no prose paragraph after it.
    """
    lines = _HTML_COMMENT.sub("", text).splitlines()
    start = next((index for index, line in enumerate(lines) if line.startswith("# ")), None)
    if start is None:
        raise LlmsTxtError(f"{page}: no H1")
    paragraph = _first_paragraph(lines[start + 1 :])
    if not paragraph:
        raise LlmsTxtError(f"{page}: no prose paragraph after the H1")
    return _first_sentence(_plain(paragraph))


def _first_paragraph(lines: list[str]) -> str:
    """Return the first block of prose lines, skipping code fences, page data and other blocks."""
    return next((block for block in _paragraphs(lines) if not _RECORD.match(block)), "")


def _paragraphs(lines: list[str]) -> Iterator[str]:
    """Yield every block of lines outside a code fence that is not a heading, list or other block."""
    collected: list[str] = []
    in_fence = in_block = False
    for line in lines:
        if _FENCE.match(line):
            in_fence, prose = not in_fence, False
        elif not line.strip():
            in_block = prose = False
        elif _NOT_PROSE.match(line):
            # The lines below a list item, quote or tag belong to it; those below a heading do not.
            in_block, prose = not line.startswith("#"), False
        else:
            prose = (
                not in_fence and not in_block and (bool(collected) or not line.startswith("    "))
            )
        if prose:
            collected.append(line.strip())
        elif collected:
            yield " ".join(collected)
            collected = []
    if collected:
        yield " ".join(collected)


def _plain(markdown: str) -> str:
    """Drop images and link targets, then emphasis and tags outside code; keep code verbatim."""
    unlinked = _REFERENCE_LINK.sub(r"\1", _LINK.sub(r"\1", _IMAGE.sub("", markdown)))
    pieces: list[str] = []
    for index, piece in enumerate(_CODE.split(unlinked)):
        if index % 2:
            pieces.append(piece)
            continue
        text = _STAR_EMPHASIS.sub(r"\2", piece)
        text = _UNDERSCORE_EMPHASIS.sub(r"\2", text)
        pieces.append(_TAG.sub("", text))
    return " ".join("".join(pieces).split())


def _first_sentence(text: str) -> str:
    """Cut ``text`` at its first sentence end, then at a word within the cap."""
    match = _SENTENCE_END.search(text)
    sentence = text[: match.end()] if match else text
    if len(sentence) <= MAX_DESCRIPTION:
        return sentence
    return sentence[: MAX_DESCRIPTION - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def render(root: Path) -> str:
    """Return the ``llms.txt`` text for the documentation under ``root``.

    Parameters
    ----------
    root : Path
        Root of the repository.

    Returns
    -------
    str
        The index: a heading for each section, and one line for each page.

    Raises
    ------
    LlmsTxtError
        When ``mkdocs.yml`` or any listed page cannot produce an entry.
    """
    config = load_config(root / "mkdocs.yml")
    docs = root / str(config.get("docs_dir", "docs"))
    sections: dict[str, list[str]] = {}
    for entry in nav_entries(config["nav"]):
        if entry.page.startswith(EXCLUDED_DIRECTORIES):
            raise LlmsTxtError(f"{entry.page}: nav lists a page the site excludes")
        path = docs / entry.page
        if not path.is_file():
            raise LlmsTxtError(f"{entry.page}: nav lists a page that does not exist")
        text = description(path.read_text(encoding="utf-8"), page=entry.page)
        url = page_url(str(config["site_url"]), entry.page)
        sections.setdefault(entry.section, []).append(f"- [{entry.title}]({url}): {text}")
    out = [f"# {config['site_name']}", ""]
    if config.get("site_description"):
        out += [f"> {config['site_description']}", ""]
    for name, lines in sections.items():
        out += [f"## {name}", "", *lines, ""]
    return "\n".join(out)


def main(argv: list[str] | None = None, root: Path = REPO_ROOT) -> int:
    """Run in ``--update`` or ``--check`` mode and return a shell status."""
    parser = argparse.ArgumentParser(description="Generate or verify docs/llms.txt.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--update", action="store_true", help="Write docs/llms.txt.")
    group.add_argument("--check", action="store_true", help="Fail if docs/llms.txt is stale.")
    arguments = parser.parse_args(argv)
    target = root / OUTPUT
    try:
        expected = render(root)
    except (LlmsTxtError, OSError, yaml.YAMLError) as error:
        print(f"llms.txt: FAIL: {error}", file=sys.stderr)
        return 1
    if arguments.update:
        target.write_text(expected, encoding="utf-8")
        print(f"llms.txt: wrote {OUTPUT.as_posix()}, {expected.count(chr(10) + '- [')} pages")
        return 0
    current = target.read_text(encoding="utf-8") if target.is_file() else None
    if current != expected:
        print(
            f"llms.txt: {OUTPUT.as_posix()} is stale; "
            "run python tools/generate_llms_txt.py --update",
            file=sys.stderr,
        )
        return 1
    print(f"llms.txt: {OUTPUT.as_posix()} is current")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
