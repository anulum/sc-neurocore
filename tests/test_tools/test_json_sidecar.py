# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Ownership sidecars written and checked for generated JSON

"""Hold the generated JSON sidecar to the ownership contract and to the committed sidecars."""

from __future__ import annotations

import ast
from datetime import UTC, datetime
from pathlib import Path
import subprocess
import sys

import pytest

from tools.header_year import FIRST_END_YEAR, dated_text, end_years, present_year
from tools.json_sidecar import (
    COPYRIGHT_RECORDS,
    LICENCE,
    date_sidecar,
    main,
    sidecar_path,
    sidecar_problems,
    sidecar_text,
    write_and_date_sidecar,
    write_sidecar,
    write_with_sidecar,
)

ROOT = Path(__file__).resolve().parents[2]
LAST_SECOND = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
NEW_YEAR = datetime(2027, 1, 1, tzinfo=UTC)


def test_the_sidecar_sits_next_to_its_json_file() -> None:
    """The sidecar is the JSON path with ``.license`` appended."""
    assert sidecar_path(Path("a/b/report.json")) == Path("a/b/report.json.license")


def test_the_text_is_the_project_header_then_both_copyright_records() -> None:
    """Seven header comments, a blank line, and the two records the contract names."""
    lines = sidecar_text("a measured record").splitlines()
    assert len(lines) == 10
    assert lines[0] == f"# {LICENCE}"
    assert lines[6] == "# SC-NeuroCore — REUSE sidecar for a measured record"
    assert lines[7] == ""
    assert lines[8:] == [f"# {record}" for record in COPYRIGHT_RECORDS]


def test_the_header_matches_a_committed_fixture_sidecar() -> None:
    """Apart from the title, the generated header is the one the fixture sidecars carry."""
    committed = (ROOT / "tests/fixtures/dense_layer_forward_golden.json.license").read_text(
        encoding="utf-8"
    )
    committed = dated_text(committed, FIRST_END_YEAR)
    generated = sidecar_text("anything")
    assert generated.splitlines()[:6] == committed.splitlines()[:6]
    assert generated.splitlines()[7:] == committed.splitlines()[7:]


def test_write_then_check_and_each_way_a_sidecar_can_be_wrong(tmp_path: Path) -> None:
    """A missing or drifted sidecar is a problem; the written one is not."""
    report = tmp_path / "report.json"
    report.write_text("{}\n", encoding="utf-8")
    assert sidecar_problems(report, "a report") == [
        "no ownership sidecar report.json.license; run --write"
    ]
    written = write_sidecar(report, "a report")
    assert written == sidecar_path(report)
    assert sidecar_problems(report, "a report") == []
    assert sidecar_problems(report, "another report") == [
        "the ownership sidecar report.json.license has drifted; run --write"
    ]


def test_a_sidecar_ends_in_the_year_in_which_its_file_changed(tmp_path: Path) -> None:
    """The turn of the year alone changes nothing; a changed report names the new year."""
    report = tmp_path / "report.json"
    sidecar = sidecar_path(report)
    assert write_with_sidecar(report, "{}\n", "a report", LAST_SECOND)
    held = sidecar.read_text(encoding="utf-8")
    assert end_years(held) == {2026}

    assert not write_with_sidecar(report, "{}\n", "a report", NEW_YEAR)
    assert sidecar.read_text(encoding="utf-8") == held
    assert sidecar_problems(report, "a report", NEW_YEAR) == []

    assert write_with_sidecar(report, "[]\n", "a report", NEW_YEAR)
    assert report.read_text(encoding="utf-8") == "[]\n"
    assert end_years(sidecar.read_text(encoding="utf-8")) == {2027}
    assert sidecar_problems(report, "a report", NEW_YEAR) == []


def test_a_writing_run_repairs_the_sidecar_beside_an_unchanged_report(tmp_path: Path) -> None:
    """What the check calls drifted is right after the run, dated with the moment of the run."""
    report, later = tmp_path / "report.json", datetime(2098, 6, 1, tzinfo=UTC)
    write_with_sidecar(report, "{}\n", "a report", LAST_SECOND)
    sidecar_path(report).write_text("# somebody else\n", encoding="utf-8")
    assert sidecar_problems(report, "a report", later) == [
        "the ownership sidecar report.json.license has drifted; run --write"
    ]

    assert not write_with_sidecar(report, "{}\n", "a report", later)
    assert sidecar_path(report).read_text(encoding="utf-8") == dated_text(
        sidecar_text("a report"), 2098
    )
    assert sidecar_problems(report, "a report", later) == []


def test_a_sidecar_from_a_year_that_has_not_begun_is_refused(tmp_path: Path) -> None:
    """The clock of the comparison decides, so a wrong clock at the writer shows."""
    report = tmp_path / "report.json"
    write_with_sidecar(report, "{}\n", "a report", NEW_YEAR)
    assert sidecar_problems(report, "a report", LAST_SECOND) == [
        "the ownership sidecar report.json.license has drifted; run --write"
    ]


def test_a_sidecar_with_a_title_of_its_own_is_dated_and_not_written_anew(tmp_path: Path) -> None:
    """A changed record dates the sidecar it finds; the same record in January leaves both files."""
    record = tmp_path / "inventory.json"
    sidecar = sidecar_path(record)
    owned = "SC-NeuroCore — lane inventory\n" + "\n".join(COPYRIGHT_RECORDS) + "\n"
    sidecar.write_text(owned, encoding="utf-8")
    assert write_and_date_sidecar(record, "{}\n", LAST_SECOND)
    assert sidecar.read_text(encoding="utf-8") == owned

    written = record.stat().st_mtime_ns, sidecar.stat().st_mtime_ns
    assert not write_and_date_sidecar(record, "{}\n", NEW_YEAR)
    assert (record.stat().st_mtime_ns, sidecar.stat().st_mtime_ns) == written

    assert write_and_date_sidecar(record, "[]\n", NEW_YEAR)
    assert record.read_text(encoding="utf-8") == "[]\n"
    assert sidecar.read_text(encoding="utf-8") == owned.replace("-2026 ", "-2027 ")


def test_a_record_without_a_sidecar_gets_none(tmp_path: Path) -> None:
    """A record written elsewhere for a look has no owner to name, and no title is invented."""
    record = tmp_path / "inventory.json"
    assert write_and_date_sidecar(record, "{}\n", NEW_YEAR)
    assert not date_sidecar(record, NEW_YEAR)
    assert [path.name for path in tmp_path.iterdir()] == ["inventory.json"]


def test_the_command_dates_every_sidecar_and_names_a_missing_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The files behind one without a sidecar are dated as well; the exit code says it is missing."""
    first, bare, last = (tmp_path / f"{name}.json" for name in ("first", "bare", "last"))
    for path in (first, last):
        sidecar_path(path).write_text(
            dated_text(sidecar_text(path.stem), FIRST_END_YEAR - 1), encoding="utf-8"
        )
    before = present_year()
    assert main([str(first), str(bare), str(last)]) == 1
    assert capsys.readouterr().err == f"{bare} has no sidecar bare.json.license\n"
    for path in (first, last):
        (year,) = end_years(sidecar_path(path).read_text(encoding="utf-8"))
        assert before <= year <= present_year()
    assert main([str(first)]) == 0


def test_the_command_starts_as_the_manual_says(tmp_path: Path) -> None:
    """Started as a module in the repository, it dates the sidecar of a file and is silent."""
    record = tmp_path / "record.json"
    sidecar_path(record).write_text(
        dated_text(sidecar_text("record"), FIRST_END_YEAR - 1), encoding="utf-8"
    )
    before = present_year()
    done = subprocess.run(
        [sys.executable, "-m", "tools.json_sidecar", str(record)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    (year,) = end_years(sidecar_path(record).read_text(encoding="utf-8"))
    assert before <= year <= present_year()


def _owned_outputs(tree: ast.Module, owned: list[str]) -> bool:
    """Say whether a program names a JSON file with a sidecar and writes it past this module.

    It does when a constant that names such a file is written directly, or when the program writes
    files and imports nothing of this module.
    """
    constants: set[str] = set()
    for statement in tree.body:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)) or statement.value is None:
            continue
        if any(
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.endswith(".json")
            and any(f"/{path}".endswith(f"/{node.value}") for path in owned)
            for node in ast.walk(statement.value)
        ):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            constants |= {target.id for target in targets if isinstance(target, ast.Name)}
    writes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr in {"write_text", "write_bytes", "dump"}
    ]
    direct = any(isinstance(node.value, ast.Name) and node.value.id in constants for node in writes)
    dated = any(
        isinstance(node, ast.ImportFrom) and node.module == "tools.json_sidecar"
        for node in ast.walk(tree)
    )
    return bool(constants) and (direct or (bool(writes) and not dated))


@pytest.mark.parametrize(
    ("body", "undated"),
    [
        ("RECORD.write_text(text)", True),
        ("write_and_date_sidecar(RECORD, text)", False),
        ("circuit.write_text(source)\nwrite_and_date_sidecar(RECORD, text)", False),
        ("write_and_date_sidecar(OTHER, text)\nRECORD.write_text(text)", True),
        ("arguments.output.write_text(text)", True),
    ],
)
def test_a_program_is_undated_when_it_writes_its_record_itself(body: str, undated: bool) -> None:
    """Other files that a program writes do not count when the record goes through this module."""
    imported = "from tools.json_sidecar import write_and_date_sidecar\n"
    program = f'{imported if "sidecar" in body else ""}RECORD = ROOT / "kept.json"\n{body}\n'
    assert _owned_outputs(ast.parse(program), ["results/kept.json"]) is undated


def test_every_program_that_writes_a_record_with_a_sidecar_dates_it() -> None:
    """A generator that names its JSON file writes it through this module.

    The import gate is the one exception. It reads its map and writes a report elsewhere.
    """
    listed = subprocess.run(
        ["git", "ls-files", "--", "*.json.license"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    owned = [name.removesuffix(".license") for name in listed.stdout.splitlines()]
    assert "docs/_generated/mojo_lane_inventory.json" in owned
    programs = [path for folder in ("tools", "scripts") for path in (ROOT / folder).rglob("*.py")]
    undated = [
        path.relative_to(ROOT).as_posix()
        for path in sorted(programs)
        if _owned_outputs(ast.parse(path.read_text(encoding="utf-8")), owned)
    ]
    assert undated == ["tools/sc_nc_import_gate.py"]


@pytest.mark.parametrize(
    ("program", "record"),
    [
        ("benchmark_coverage_census", "docs/_generated/benchmark_coverage_census.json"),
        ("mojo_lane_inventory", "docs/_generated/mojo_lane_inventory.json"),
        ("accel_stub_triage", "docs/_generated/accel_stub_triage.json"),
        ("generate_backend_speed_table", "src/sc_neurocore/accel/measured_backend_orders.json"),
    ],
)
def test_a_generator_dates_the_sidecar_of_a_record_it_changes(
    tmp_path: Path, program: str, record: str
) -> None:
    """The program is started as a developer starts it, with a sidecar from a year long past."""
    output = tmp_path / Path(record).name
    held = (ROOT / f"{record}.license").read_text(encoding="utf-8")
    sidecar_path(output).write_text(dated_text(held, FIRST_END_YEAR - 1), encoding="utf-8")
    before = present_year()
    command = [sys.executable, f"tools/{program}.py", "--write", "--output", str(output)]
    subprocess.run(command, cwd=ROOT, check=True)
    assert output.read_bytes() == (ROOT / record).read_bytes()
    dated = sidecar_path(output).read_text(encoding="utf-8")
    (year,) = end_years(dated)
    assert before <= year <= present_year()
    assert dated_text(dated, FIRST_END_YEAR) == dated_text(held, FIRST_END_YEAR)


def test_census_check_refuses_a_missing_or_mismatched_licence_without_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A current census requires a matching licence, even if the numbers still agree."""
    from tools.benchmark_coverage_census import DEFAULT_OUTPUT
    from tools.benchmark_coverage_census import main as census

    output = tmp_path / "census.json"
    output.write_bytes((ROOT / DEFAULT_OUTPUT).read_bytes())
    licence = sidecar_path(output)
    check = ["--check", "--output", str(output)]
    assert census(check) == 1
    assert f"no ownership sidecar {licence.name}" in capsys.readouterr().err
    assert not licence.exists()
    write_sidecar(output, "a different report")
    held = licence.read_bytes()
    assert census(check) == 1
    assert f"{licence.name} has drifted" in capsys.readouterr().err
    assert licence.read_bytes() == held


def test_the_committed_generated_reports_carry_the_sidecars_their_tools_write() -> None:
    """Both behaviour reports' committed sidecars equal what their generators write."""
    from tools.model_behaviour_report import DEFAULT_OUTPUT as REPORT
    from tools.model_behaviour_report import SIDECAR_SUBJECT as REPORT_SUBJECT
    from tools.model_behaviour_variants import DEFAULT_OUTPUT as VARIANTS
    from tools.model_behaviour_variants import SIDECAR_SUBJECT as VARIANTS_SUBJECT

    assert sidecar_problems(ROOT / REPORT, REPORT_SUBJECT) == []
    assert sidecar_problems(ROOT / VARIANTS, VARIANTS_SUBJECT) == []
