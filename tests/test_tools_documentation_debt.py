# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The cross-language documentation-debt measurement

"""A debt figure is only useful if it can be re-taken and is honest when it cannot.

The owner directive of 2026-09-06 asks for two things that pull against each
other: measure every language, and never let a heuristic become a number. The
resolution is that a language with no installed tool is recorded as *not
measured, with the reason* — and these cases hold that boundary, because the
tempting failure is to substitute a grep and report a plausible figure.

They also hold the shape of the artefact, since a record that cannot state the
tool, its version, the source it was taken against and the exact argv is an
anecdote rather than a measurement.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tools.documentation_debt import (
    DOCUMENTATION_DEBT_SCHEMA_VERSION,
    Measurement,
    build_report,
    main,
    measure_python,
    measure_rust,
    measure_typescript,
    read_eslint_report,
    read_ruff_concise,
    read_rustc_stderr,
    unmeasured,
)
from tools.host_limits import time_limit

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestAnUnmeasuredLanguage:
    """A language without its tool is recorded as a stated gap, never as a number."""

    def test_it_carries_no_number_at_all(self) -> None:
        """A plausible figure from the wrong instrument reads as evidence."""
        entry = unmeasured("go", "revive", "no linter installed", ["a/b"])

        assert entry.undocumented is None
        assert entry.files is None
        assert entry.tool_version is None

    def test_it_states_the_reason_rather_than_leaving_it_blank(self) -> None:
        """The stated reason survives into the public record unchanged."""
        entry = unmeasured("julia", "Aqua.jl", "not in the shared environment", ["x"])

        assert entry.not_measured_reason == "not in the shared environment"
        assert entry.to_public_dict()["not_measured_reason"]

    def test_it_still_names_the_tool_that_would_measure_it(self) -> None:
        """Naming the tool is what makes the gap actionable rather than vague."""
        assert unmeasured("go", "revive", "reason", []).tool == "revive"


class TestTheArtefact:
    """The report states what was measured, against which source, and how to repeat it."""

    def test_it_records_what_the_figure_was_taken_against(self) -> None:
        """The schema version and the source digest travel with every report."""
        report = build_report(
            [unmeasured("go", "revive", "no linter installed", ["a"])],
            source_sha="0" * 40,
        )

        assert report["schema_version"] == DOCUMENTATION_DEBT_SCHEMA_VERSION
        assert report["source_sha256"] == "0" * 40

    def test_it_counts_measured_and_unmeasured_languages_apart(self) -> None:
        """Summing an unmeasured language into a total would invent a figure."""
        report = build_report(
            [
                Measurement(
                    language="python",
                    tool="ruff",
                    tool_version="ruff 0.16.5",
                    argv=["ruff"],
                    undocumented=7,
                    files=3,
                    scopes=["src"],
                ),
                unmeasured("go", "revive", "no linter installed", ["a"]),
            ],
            source_sha="a" * 40,
        )

        assert report["summary"] == {
            "languages_measured": 1,
            "languages_not_measured": 1,
            "undocumented_total": 7,
        }

    def test_every_entry_carries_its_argv_so_it_can_be_re_taken(self) -> None:
        """The exact command line of a measurement is kept so it can be repeated."""
        report = build_report(
            [
                Measurement(
                    language="python",
                    tool="ruff",
                    tool_version="ruff 0.16.5",
                    argv=["python", "-m", "ruff", "check"],
                    undocumented=1,
                    files=1,
                    scopes=["src"],
                )
            ],
            source_sha="b" * 40,
        )

        assert report["languages"][0]["argv"] == ["python", "-m", "ruff", "check"]


class TestPython:
    """Ruff itself measures a real module written for the case."""

    def test_it_counts_only_the_missing_documentation_rules(self, tmp_path: Path) -> None:
        """Style rules about an existing docstring are real, and are not this figure."""
        module = tmp_path / "sample.py"
        module.write_text(
            '"""Module docstring."""\n\n\ndef undocumented():\n    return 1\n',
            encoding="utf-8",
        )

        entry = measure_python(tmp_path, ["sample.py"])

        assert entry.tool_version is not None
        assert entry.undocumented == 1
        assert entry.files == 1
        assert "D103" in " ".join(entry.argv) or "D100" in " ".join(entry.argv)

    def test_a_documented_module_measures_zero(self, tmp_path: Path) -> None:
        """A module whose public names all carry docstrings has no debt."""
        module = tmp_path / "sample.py"
        module.write_text(
            '"""Module docstring."""\n\n\ndef documented() -> int:\n    """Return one."""\n    return 1\n',
            encoding="utf-8",
        )

        assert measure_python(tmp_path, ["sample.py"]).undocumented == 0


class TestToolsThatAreNotThere:
    """A measurement whose tool or input is missing says so instead of guessing."""

    def test_a_missing_eslint_config_is_reported_not_guessed(self, tmp_path: Path) -> None:
        """A missing ESLint configuration is named in the reason, with no figure."""
        (tmp_path / "studio" / "frontend").mkdir(parents=True)

        entry = measure_typescript(tmp_path, "absent.config.js")

        assert entry.undocumented is None
        assert "absent.config.js" in entry.not_measured_reason

    def test_a_missing_cargo_is_reported_not_guessed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A real crate with no compiler on the path is refused, with no figure."""
        root = _rust_crate(tmp_path / "repo")
        git = shutil.which("git")
        assert git is not None
        commands = tmp_path / "git-only"
        commands.mkdir()
        (commands / "git").symlink_to(git)
        monkeypatch.setenv("PATH", str(commands))

        entry = measure_rust(root, "Cargo.toml")

        assert entry.undocumented is None
        assert entry.files is None
        assert entry.tool_version is None
        assert entry.not_measured_reason == (
            "Native Rust documentation findings could not be qualified."
        )


class TestTheCommandLine:
    """The command writes one artefact that accounts for every language."""

    def test_it_writes_an_artefact_naming_every_language(self, tmp_path: Path) -> None:
        """Every language appears in the artefact even when its measurement is skipped."""
        target = tmp_path / "debt.json"

        assert (
            main(
                [
                    "--repo",
                    str(REPO_ROOT),
                    "--output",
                    str(target),
                    "--skip",
                    "python",
                    "--skip",
                    "typescript",
                    "--skip",
                    "rust",
                ]
            )
            == 0
        )

        report = json.loads(target.read_text(encoding="utf-8"))
        languages = {entry["language"] for entry in report["languages"]}
        assert languages == {"python", "typescript", "rust", "go", "julia", "mojo"}

    def test_a_skipped_language_is_not_silently_absent(self, tmp_path: Path) -> None:
        """A language missing from the report is indistinguishable from one with no debt."""
        target = tmp_path / "debt.json"
        main(
            [
                "--repo",
                str(REPO_ROOT),
                "--output",
                str(target),
                "--skip",
                "python",
                "--skip",
                "typescript",
                "--skip",
                "rust",
            ]
        )

        report = json.loads(target.read_text(encoding="utf-8"))
        skipped = [e for e in report["languages"] if e["language"] == "python"][0]
        assert skipped["undocumented"] is None
        assert skipped["not_measured_reason"] == "skipped in this run"

    def test_the_report_names_the_source_it_was_taken_against(self, tmp_path: Path) -> None:
        """The artefact carries the forty-character identity of the measured source."""
        target = tmp_path / "debt.json"
        main(
            [
                "--repo",
                str(REPO_ROOT),
                "--output",
                str(target),
                "--skip",
                "python",
                "--skip",
                "typescript",
                "--skip",
                "rust",
            ]
        )

        report = json.loads(target.read_text(encoding="utf-8"))
        assert len(report["source_sha256"]) == 40


class TestReadingRuffOutput:
    """Only the missing-docstring rules of Ruff count towards the figure."""

    def test_it_counts_one_line_per_missing_docstring(self) -> None:
        """Three missing docstrings in two files read as three findings in two files."""
        output = (
            "src/a.py:1:1: D100 Missing docstring in public module\n"
            "src/a.py:4:1: D103 Missing docstring in public function\n"
            "src/b.py:2:1: D101 Missing docstring in public class\n"
        )

        assert read_ruff_concise(output) == (3, 2)

    def test_a_style_rule_about_an_existing_docstring_is_not_counted(self) -> None:
        """D2xx and D4xx are real findings, and they are not this figure."""
        output = (
            "src/a.py:1:1: D100 Missing docstring in public module\n"
            "src/a.py:9:1: D205 1 blank line required between summary and description\n"
            "src/a.py:9:1: D401 First line should be in imperative mood\n"
        )

        assert read_ruff_concise(output) == (1, 1)

    def test_a_message_that_merely_mentions_a_code_is_not_counted(self) -> None:
        """A rule code quoted inside another message is not a finding."""
        # The naive filter was `": D1" in line`, which this defeats.
        output = "src/a.py:3:1: E501 line too long (mentions D103 in a comment)\n"

        assert read_ruff_concise(output) == (0, 0)

    def test_no_findings_reads_as_zero_rather_than_failing(self) -> None:
        """Empty Ruff output is a clean surface, not an error."""
        assert read_ruff_concise("") == (0, 0)


class TestReadingEslintOutput:
    """Only the missing-docblock rule of ESLint counts towards the figure."""

    def test_it_counts_only_the_missing_docblock_rule(self) -> None:
        """Other JSDoc rules in the same report are left out of the count."""
        report = [
            {
                "filePath": "/x/a.ts",
                "messages": [
                    {"ruleId": "jsdoc/require-jsdoc"},
                    {"ruleId": "jsdoc/require-returns"},
                ],
            },
            {"filePath": "/x/b.ts", "messages": [{"ruleId": "jsdoc/require-jsdoc"}]},
        ]

        assert read_eslint_report(report) == (2, 2)

    def test_a_clean_file_is_not_counted_as_a_file(self) -> None:
        """A file with no messages does not raise the number of affected files."""
        report: list[dict[str, Any]] = [
            {"filePath": "/x/a.ts", "messages": []},
            {"filePath": "/x/b.ts", "messages": [{"ruleId": "jsdoc/require-jsdoc"}]},
        ]

        assert read_eslint_report(report) == (1, 1)

    def test_an_entry_without_messages_does_not_raise(self) -> None:
        """A report entry that lacks a message list reads as no findings."""
        assert read_eslint_report([{"filePath": "/x/a.ts"}]) == (0, 0)


class TestReadingRustcOutput:
    """Compiler text is read for missing-documentation warnings and their files."""

    def test_it_counts_warnings_and_takes_files_from_the_location_lines(self) -> None:
        """Three warnings across two source files read as three findings in two files."""
        stderr = (
            "warning: missing documentation for a struct field\n"
            "   --> engine/src/wong_wang.rs:217:5\n"
            "warning: missing documentation for a struct field\n"
            "   --> engine/src/wong_wang.rs:218:5\n"
            "warning: missing documentation for a function\n"
            "   --> engine/src/lib.rs:10:1\n"
        )

        assert read_rustc_stderr(stderr) == (3, 2)

    def test_an_unrelated_warning_is_not_counted(self) -> None:
        """A warning about something other than documentation is not a finding."""
        stderr = (
            "warning: unused variable: `x`\n"
            "   --> engine/src/lib.rs:3:9\n"
            "warning: missing documentation for a function\n"
            "   --> engine/src/lib.rs:10:1\n"
        )

        assert read_rustc_stderr(stderr)[0] == 1

    def test_a_clean_build_reads_as_zero(self) -> None:
        """Compiler output without warnings is a clean surface."""
        assert read_rustc_stderr("    Finished `dev` profile\n") == (0, 0)


def _rust_crate(root: Path) -> Path:
    """Create a real Git-owned Cargo library with one undocumented public function."""
    (root / "src").mkdir(parents=True)
    (root / ".gitignore").write_text("native-target/\n", encoding="utf-8")
    (root / "Cargo.toml").write_text(
        '[package]\nname = "debt_sample"\nversion = "0.0.0"\nedition = "2021"\n',
        encoding="utf-8",
    )
    (root / "src/lib.rs").write_text("//! Sample crate.\npub fn old() {}\n", encoding="utf-8")
    for argv in (
        ["git", "init", "-q", "--initial-branch=main"],
        ["cargo", "generate-lockfile", "--offline"],
        ["git", "add", "--", "."],
        ["git", "-c", "user.name=Debt sample", "-c", "user.email=debt@example.invalid"]
        + ["commit", "-qm", "original source"],
    ):
        subprocess.run(argv, cwd=root, capture_output=True, check=True, timeout=time_limit(600))
    return root


class TestTheRunnersAssembleWhatTheReadersReturn:
    """A runner reports what its tool found.

    Ruff, ESLint and Go run in ``tests/test_tools/test_documentation_debt_native.py``, the four together as well.
    """

    def test_rust_reports_the_figure_rustc_gave(self, tmp_path: Path) -> None:
        """The real compiler's count, files, version and provenance reach the entry."""
        root = _rust_crate(tmp_path / "repo")

        entry = measure_rust(root, "Cargo.toml")

        assert entry.undocumented == 1
        assert entry.files == 1
        assert entry.tool_version is not None and entry.tool_version.startswith("rustc ")
        assert entry.scopes == ["src/lib.rs"]
        assert entry.not_measured_reason == ""
        assert entry.to_public_dict()["provenance"]["undocumented"] == 1


class TestTheRunPrintsWhatItFound:
    """The printed summary names each language and whether it was measured."""

    def test_it_names_every_language_measured_and_not(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Skipped languages are printed as not measured beside the measured ones."""
        main(
            [
                "--repo",
                str(REPO_ROOT),
                "--output",
                str(tmp_path / "d.json"),
                "--skip",
                "python",
                "--skip",
                "typescript",
                "--skip",
                "rust",
            ]
        )

        out = capsys.readouterr().out
        for language in ("python", "typescript", "rust", "go", "julia", "mojo"):
            assert language in out
        assert "not measured" in out
