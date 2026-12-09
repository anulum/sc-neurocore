# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The documentation build refuses broken links and WCAG 2.1 A/AA violations

"""The documentation workflow checks every built page for broken links and for accessibility.

``docs.yml`` builds the MkDocs site, then refuses it when an internal link or anchor does not
resolve (lychee, offline) or when a page violates a WCAG 2.0 or 2.1 rule of level A or AA
(``tools/docs_accessibility_scan.mjs``, axe-core in headless Chromium). Both read the site as it is
deployed, below the path of ``site_url``. The site's own stylesheet raises the theme colours that
fell short of the 4.5:1 text contrast, and this test recomputes those ratios.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCAN = "tools/docs_accessibility_scan.mjs"


def _steps() -> list[dict[str, Any]]:
    """Return the steps of the documentation build job.

    Returns
    -------
    list of dict of str to Any
        The ``build-docs`` steps in order.
    """
    workflow = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["build-docs"]["steps"]
    assert isinstance(steps, list)
    return steps


def _index(steps: list[dict[str, Any]], name: str) -> int:
    """Return the position of the step with a given name.

    Parameters
    ----------
    steps : list of dict of str to Any
        The job's steps.
    name : str
        The step name.

    Returns
    -------
    int
        Its index.
    """
    names = [step.get("name") for step in steps]
    assert names.count(name) == 1, name
    return names.index(name)


def _site_path() -> str:
    """Return the URL path the site is deployed below, from ``site_url``.

    Returns
    -------
    str
        A path that starts and ends with ``/``.
    """
    text = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    match = re.search(r"^site_url:\s*(\S+)", text, flags=re.M)
    assert match
    path = urlparse(match.group(1)).path
    assert path.startswith("/") and path.endswith("/")
    return path


def test_the_built_site_is_checked_for_links_before_anything_is_merged_into_it() -> None:
    """The lychee link check reads every MkDocs page offline, anchors included, before Sphinx and Rustdoc join the site."""
    steps = _steps()
    build = _index(steps, "Build MkDocs site")
    links = _index(steps, "Check the site's internal links and anchors")
    sphinx = _index(steps, "Build Sphinx API documentation")
    assert build < links < sphinx
    step = steps[links]
    assert re.fullmatch(r"lycheeverse/lychee-action@[0-9a-f]{40}", step["uses"])
    settings = step["with"]
    assert settings["fail"] is True
    args = " ".join(settings["args"].split())
    for option in (
        "--offline",
        "--include-fragments",
        "--index-files index.html",
        "'_site/**/*.html'",
    ):
        assert option in args, option
    assert f"_site{_site_path()}? " in args, (
        "absolute links to the deployment path read the built folder"
    )


def test_every_page_is_scanned_for_wcag_2_1_a_and_aa() -> None:
    """The scan runs over the MkDocs site below its deployment path and keeps its report on failure."""
    steps = _steps()
    scan = _index(steps, "Scan the site for WCAG 2.1 A and AA violations")
    assert (
        _index(steps, "Build MkDocs site") < scan < _index(steps, "Build Sphinx API documentation")
    )
    command = steps[scan]["run"]
    assert " ".join(command.split()) == (
        f"node {SCAN} _site docs-accessibility.json --prefix {_site_path()} --skip API_REFERENCE/index.html"
    )
    assert "--sample" not in command
    # The one skipped page is the generated single-page API reference, which the link check still reads.
    assert (ROOT / "docs/API_REFERENCE.md").is_file()
    install = steps[_index(steps, "Install the locked Playwright and axe-core")]
    assert install["working-directory"] == "studio/frontend" and install["run"] == "npm ci"
    upload = steps[_index(steps, "Upload the accessibility report")]
    assert upload["if"] == "always()" and upload["with"]["path"] == "docs-accessibility.json"


def test_the_scan_enforces_wcag_2_0_and_2_1_levels_a_and_aa_with_locked_tools() -> None:
    """The scanner's rule tags are the four WCAG A/AA sets, and its tools are pinned in the Studio lock."""
    source = (ROOT / SCAN).read_text(encoding="utf-8")
    tags = re.search(r"export const WCAG_TAGS = (\[[^\]]+\]);", source)
    assert tags and json.loads(tags.group(1)) == ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"]
    assert 'createRequire(path.resolve("studio/frontend/package.json"))' in source
    assert "return findings.length === 0 ? 0 : 1;" in source
    package = json.loads((ROOT / "studio/frontend/package.json").read_text(encoding="utf-8"))
    development = package["devDependencies"]
    for name in ("@axe-core/playwright", "@playwright/test"):
        assert re.fullmatch(r"\d+\.\d+\.\d+", development[name]), name


def test_the_site_loads_its_accessibility_stylesheet_and_script() -> None:
    """mkdocs.yml registers the stylesheet and script, and both files exist in the docs folder."""
    config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for key, name in (
        ("extra_css", "stylesheets/accessibility.css"),
        ("extra_javascript", "javascripts/accessibility.js"),
    ):
        assert re.search(rf"^{key}:\n  - {re.escape(name)}$", config, flags=re.M), key
        assert (ROOT / "docs" / name).is_file(), name


def _luminance(colour: str) -> float:
    """Return the WCAG relative luminance of a ``#rrggbb`` colour.

    Parameters
    ----------
    colour : str
        The colour.

    Returns
    -------
    float
        Its relative luminance.
    """
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(foreground: str, background: str) -> float:
    """Return the WCAG contrast ratio of two colours.

    Parameters
    ----------
    foreground : str
        The text colour.
    background : str
        The background colour.

    Returns
    -------
    float
        The ratio, at least 1.
    """
    high, low = sorted((_luminance(foreground), _luminance(background)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_the_stylesheet_colours_meet_the_aa_text_contrast() -> None:
    """The code-token colour on the theme's code background, and the full-opacity header text, reach 4.5:1."""
    css = (ROOT / "docs/stylesheets/accessibility.css").read_text(encoding="utf-8")
    tokens = set(
        re.findall(
            r"--md-code-hl-(?:comment|generic|operator|punctuation|variable)-color: (#[0-9a-f]{6});",
            css,
        )
    )
    assert css.count("--md-code-hl-") == 5
    assert re.search(r"\.md-typeset small \{\n  opacity: 1;", css)
    assert len(tokens) == 1
    assert _contrast(tokens.pop(), "#f5f5f5") >= 4.5
    assert re.search(
        r"\.md-tabs__link,\n\.md-source__repository,\n\.md-source__facts \{\n  opacity: 1;", css
    )
    # The theme's indigo header (#3f51b5) under white text at full opacity.
    assert _contrast("#ffffff", "#3f51b5") >= 4.5
    assert _contrast("#717171", "#f5f5f5") < 4.5, "the theme default this stylesheet replaces"
