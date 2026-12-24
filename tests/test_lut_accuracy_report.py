# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the committed lut-v1 accuracy report matches the code

"""The committed lut-v1 and v2 accuracy reports are what ``tools/lut_accuracy_report.py`` renders now."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from sc_neurocore.compiler.lut_accuracy import table_functions
from tools.header_year import FIRST_END_YEAR, dated_text, present_year

ROOT = Path(__file__).resolve().parent.parent


def _tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "lut_accuracy_report", ROOT / "tools" / "lut_accuracy_report.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_report_is_current() -> None:
    """Both reports state exactly the errors the code measures today."""
    assert _tool().main(["--check"]) == 0


def test_every_page_that_is_missing_or_stale_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A page of any year is current with its text; the others are named one by one."""
    header = "© Code 2020–{year} Miroslav Šotek. All rights reserved.\n"
    rendered = header.format(year=FIRST_END_YEAR) + "error 0.5\n"
    first, stale, missing, last = (
        tmp_path / f"{name}.md" for name in ("first", "stale", "missing", "last")
    )
    first.write_text(rendered, encoding="utf-8")
    stale.write_text(rendered.replace("0.5", "0.4"), encoding="utf-8")
    last.write_text(dated_text(rendered, present_year()), encoding="utf-8")
    check_pages = _tool().check_pages

    assert check_pages([(page, rendered) for page in (first, stale, missing, last)]) == 1
    assert capsys.readouterr().err.splitlines() == [
        f"{page} is stale; run tools/lut_accuracy_report.py" for page in (stale, missing)
    ]
    assert check_pages([(first, rendered), (last, rendered)]) == 0
    assert capsys.readouterr().err == ""


def test_report_covers_every_table_and_format() -> None:
    """One row per table function, one column per listed format."""
    tool = _tool()
    text = tool.render()
    rows = [line for line in text.splitlines() if line.startswith("| `")]
    assert len(rows) == 10
    assert all(line.count("|") == len(tool.FORMATS) + 3 for line in rows)


def test_v2_report_covers_every_unit() -> None:
    """One row per v2 unit; every listed format the units support is a column."""
    tool = _tool()
    rows = [line for line in tool.render_v2().splitlines() if line.startswith("| `")]
    assert len(rows) == len(table_functions("v2")) + 4
    assert any("`sinh`" in line for line in rows)


def test_power_report_distinguishes_samples_from_global_bounds() -> None:
    """All constant and dynamic rows retain both numerical meanings at every format."""
    text = _tool().render_v2()
    rows = [line for line in text.splitlines() if line.startswith("| `base **")]
    assert len(rows) == 4
    assert all(" / " in line and "(s)" in line for line in rows)
    assert "Literal domains through eight" in text
    assert "global arithmetic bound" in text
