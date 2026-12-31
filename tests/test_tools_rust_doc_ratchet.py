# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The Rust documentation ratchet only turns one way

"""A ratchet that can be raised is not a ratchet.

The owner directive of 2026-09-06 asks that documentation debt be enforced so
it cannot grow. The failure mode is not subtle and it is not rare: a ceiling
that the tooling updates in whichever direction the measurement moved records
whatever happened, and enforces nothing.

So the one property these cases exist for is that the ceiling falls and never
rises by machine. The rest hold the boundary a check must respect when it
cannot run at all: a missing ceiling record, a malformed one and an absent
toolchain each stop the check rather than pass it, because a check that reports
success when it measured nothing is worse than no check.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from tests.test_tools.test_rust_doc_measurement_native import rust_project
from tools.rust_doc_ratchet import (
    RUST_DOC_CEILING_SCHEMA_VERSION,
    RatchetError,
    ceiling_form,
    compare,
    main,
    measure,
    read_ceiling,
    stable_argv,
    write_ceiling,
)
from tools.rust_toolchain_pin import pinned_toolchain
from tools.rust_doc_history import INDIVIDUAL_SCHEMA, ORIGINAL_IMAGE_ENV
from tools.host_limits import time_limit

PROVENANCE = {
    "argv": "cargo rustc --lib --manifest-path engine/Cargo.toml -- -W missing_docs",
    "rustc": "rustc 1.98.1",
    "source_sha256": "0" * 40,
}

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def private_original_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test its own folder for the original revision's source image.

    Parameters
    ----------
    tmp_path : Path
        The test's directory; the image folder goes below it.
    monkeypatch : pytest.MonkeyPatch
        Names the folder through the environment, also for child processes.
    """
    monkeypatch.setenv(ORIGINAL_IMAGE_ENV, str(tmp_path / "rust-doc-original-image"))


def ceiling_at(path: Path, value: int, *, rustc: str = PROVENANCE["rustc"]) -> Path:
    """Write a ceiling record holding one figure.

    Parameters
    ----------
    path : Path
        The record to write.
    value : int
        The figure it holds.
    rustc : str
        The compiler it names. A comparison accepts only the compiler that measures now.

    Returns
    -------
    Path
        The written record.
    """
    write_ceiling(path, undocumented=value, files=1, provenance={**PROVENANCE, "rustc": rustc})
    return path


class TestTheRatchetOnlyTurnsOneWay:
    """The shared ceiling accepts equal or lower debt and rejects automatic increases."""

    def test_it_lowers_the_ceiling_when_debt_falls(self, tmp_path: Path) -> None:
        """Verify a lower measurement replaces the existing private ceiling."""
        path = ceiling_at(tmp_path / "ceiling.json", 100)

        write_ceiling(path, undocumented=90, files=1, provenance=PROVENANCE)

        assert read_ceiling(path) == 90

    def test_it_refuses_to_raise_the_ceiling(self, tmp_path: Path) -> None:
        """A rise is a decision, and it belongs in a diff somebody signed."""
        path = ceiling_at(tmp_path / "ceiling.json", 100)

        with pytest.raises(RatchetError, match="refusing to raise"):
            write_ceiling(path, undocumented=101, files=1, provenance=PROVENANCE)

        assert read_ceiling(path) == 100

    def test_an_unchanged_figure_is_accepted(self, tmp_path: Path) -> None:
        """Verify an equal measurement preserves the existing ceiling value."""
        path = ceiling_at(tmp_path / "ceiling.json", 100)

        write_ceiling(path, undocumented=100, files=1, provenance=PROVENANCE)

        assert read_ceiling(path) == 100

    def test_a_first_ceiling_may_be_any_figure(self, tmp_path: Path) -> None:
        """There is nothing to ratchet against until one exists."""
        path = tmp_path / "ceiling.json"

        write_ceiling(path, undocumented=3873, files=297, provenance=PROVENANCE)

        assert read_ceiling(path) == 3873


class TestTheRecord:
    """Ceiling records retain the contract, counts, producer metadata and direction."""

    def test_it_carries_its_contract_and_what_produced_it(self, tmp_path: Path) -> None:
        """Verify serialized counts and producer metadata retain their contract fields."""
        path = ceiling_at(tmp_path / "ceiling.json", 7)

        document = json.loads(path.read_text(encoding="utf-8"))

        assert document["schema_version"] == RUST_DOC_CEILING_SCHEMA_VERSION
        assert document["undocumented"] == 7
        assert document["undocumented_files"] == 1
        assert document["provenance"]["rustc"] == "rustc 1.98.1"
        assert "missing_docs" in document["provenance"]["argv"]

    def test_it_says_which_way_the_ratchet_turns(self, tmp_path: Path) -> None:
        """Someone will read this file before they read the tool."""
        path = ceiling_at(tmp_path / "ceiling.json", 7)

        assert "may not rise" in json.loads(path.read_text(encoding="utf-8"))["note"]


class TestTheVerdict:
    """Comparison results explain unchanged, falling and increasing documentation debt."""

    def test_debt_below_the_ceiling_passes_and_asks_for_an_update(self) -> None:
        """Verify falling debt passes and explains the available ceiling update."""
        verdict = compare(90, 100)

        assert verdict.ok is True
        assert "fell" in verdict.summary()
        assert "--update" in verdict.summary()

    def test_debt_above_the_ceiling_fails_and_says_by_how_much(self) -> None:
        """Verify growing debt fails with the exact increase in its verdict."""
        verdict = compare(105, 100)

        assert verdict.ok is False
        assert "+5" in verdict.summary()

    def test_debt_at_the_ceiling_passes_without_asking_for_anything(self) -> None:
        """Verify equal debt passes with an unchanged verdict."""
        verdict = compare(100, 100)

        assert verdict.ok is True
        assert "unchanged" in verdict.summary()


class TestACheckThatCannotRun:
    """Unavailable or invalid ceiling inputs prevent a usable acceptance verdict."""

    def test_a_missing_ceiling_record_stops_the_check(self, tmp_path: Path) -> None:
        """Verify an absent ceiling prevents a usable debt comparison."""
        with pytest.raises(RatchetError, match="no ceiling record"):
            read_ceiling(tmp_path / "absent.json")

    def test_a_record_without_a_figure_stops_the_check(self, tmp_path: Path) -> None:
        """Verify a record without a whole-number ceiling is refused."""
        path = tmp_path / "ceiling.json"
        path.write_text(json.dumps({"note": "nothing here"}), encoding="utf-8")

        with pytest.raises(RatchetError, match="no whole-number ceiling"):
            read_ceiling(path)

    def test_a_negative_figure_stops_the_check(self, tmp_path: Path) -> None:
        """Verify negative stored debt is refused as an invalid ceiling."""
        path = tmp_path / "ceiling.json"
        path.write_text(json.dumps({"undocumented": -1}), encoding="utf-8")

        with pytest.raises(RatchetError, match="no whole-number ceiling"):
            read_ceiling(path)

    def test_an_absent_toolchain_reports_an_error_rather_than_success(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A genuinely empty executable search path cannot produce a native measurement."""
        monkeypatch.setenv("PATH", "")
        code = main(["--repo", str(tmp_path), "--ceiling", str(tmp_path / "c.json")])
        assert code == 2
        assert "cargo is not installed" in capsys.readouterr().out


def _native_project(root: Path, debt: int) -> Path:
    """Commit a dependency-free real Rust crate with the requested original public debt."""
    source = "//! Native original public crate.\n" + "\n".join(
        f"pub fn item_{index}() {{}}" for index in range(debt)
    )
    return rust_project(root, source)


def _present_compiler(root: Path) -> str:
    """Return the version line of the compiler that measures this crate now."""
    return measure(root, "Cargo.toml")[2]


@pytest.fixture(autouse=True)
def local_git_fixture_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """Separate actual fixture Git commits from the outer hosted CI checkout metadata."""
    for name in ("GITHUB_ACTIONS", "GITHUB_SHA", "GITHUB_EVENT_PATH", "GITHUB_EVENT_NAME"):
        monkeypatch.delenv(name, raising=False)


class TestTheCommandLine:
    """CLI dispatch preserves actual debt comparison, safe updates and input refusal."""

    def test_it_passes_when_debt_is_at_the_ceiling(self, tmp_path: Path) -> None:
        """Compare actual native original debt with an equal private scalar ceiling."""
        root = _native_project(tmp_path / "repo", 10)
        path = ceiling_at(tmp_path / "ceiling.json", 10, rustc=_present_compiler(root))
        assert main(["--repo", str(root), "--manifest", "Cargo.toml", "--ceiling", str(path)]) == 0

    def test_it_fails_when_debt_rose(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Eleven actual compiler cases exceed a private ten-case scalar ceiling."""
        root = _native_project(tmp_path / "repo", 11)
        path = ceiling_at(tmp_path / "ceiling.json", 10, rustc=_present_compiler(root))
        assert main(["--repo", str(root), "--manifest", "Cargo.toml", "--ceiling", str(path)]) == 1
        assert "rose" in capsys.readouterr().out

    def test_it_refuses_a_ceiling_of_another_compiler(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An equal figure that another compiler counted is no comparison, and the command says what to do."""
        root = _native_project(tmp_path / "repo", 10)
        path = ceiling_at(tmp_path / "ceiling.json", 10)
        assert main(["--repo", str(root), "--manifest", "Cargo.toml", "--ceiling", str(path)]) == 2
        said = capsys.readouterr().out
        assert "was written with rustc 1.98.1" in said
        assert "--update" in said

    def test_update_lowers_the_ceiling(self, tmp_path: Path) -> None:
        """Document six original functions and lower the native allowance from ten to four."""
        root = _native_project(tmp_path / "repo", 10)
        source = root / "src/lib.rs"
        text = source.read_text()
        for index in range(4, 10):
            text = text.replace(
                f"pub fn item_{index}",
                f"/// Return from original item {index}.\npub fn item_{index}",
            )
        source.write_text(text)
        path = ceiling_at(tmp_path / "ceiling.json", 10)
        assert (
            main(
                [
                    "--repo",
                    str(root),
                    "--manifest",
                    "Cargo.toml",
                    "--ceiling",
                    str(path),
                    "--update",
                ]
            )
            == 0
        )
        assert read_ceiling(path) == 4

    def test_update_refuses_to_raise_and_says_so(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Actual twelve-case debt cannot raise the recorded ten-case private ceiling."""
        root = _native_project(tmp_path / "repo", 12)
        path = ceiling_at(tmp_path / "ceiling.json", 10)
        assert (
            main(
                [
                    "--repo",
                    str(root),
                    "--manifest",
                    "Cargo.toml",
                    "--ceiling",
                    str(path),
                    "--update",
                ]
            )
            == 2
        )
        assert "refusing to raise" in capsys.readouterr().out
        assert read_ceiling(path) == 10

    def test_a_malformed_record_fails_the_run(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A successful actual compiler measurement cannot authorize malformed ceiling JSON."""
        root = _native_project(tmp_path / "repo", 1)
        path = tmp_path / "ceiling.json"
        path.write_text("{not json", encoding="utf-8")
        assert main(["--repo", str(root), "--manifest", "Cargo.toml", "--ceiling", str(path)]) == 2
        assert "error:" in capsys.readouterr().out


class TestRunningTheLint:
    """Require the public measurement API to use the actual compiler and syntax producer."""

    def test_it_returns_the_count_the_reader_found_and_the_toolchain_version(
        self, tmp_path: Path
    ) -> None:
        """Resolve actual missing function and struct docs across two compiled Rust files.

        The fixture pins the toolchain the repository's engine pins, so the version
        returned is that release on any host, whatever its default compiler.
        """
        engine = pinned_toolchain(REPO_ROOT, "engine/Cargo.toml")
        assert engine is not None
        root = rust_project(
            tmp_path / "repo",
            "//! Native crate.\n/// Native module.\npub mod other;\npub fn entry() {}\n",
            extra={"other.rs": "pub struct Item;\n"},
        )
        (root / "rust-toolchain.toml").write_text(f'[toolchain]\nchannel = "{engine.channel}"\n')
        subprocess.run(
            ["git", "add", "--", "rust-toolchain.toml"],
            cwd=root,
            check=True,
            timeout=time_limit(600),
        )
        undocumented, files, version = measure(root, "Cargo.toml")
        assert (undocumented, files) == (2, 2)
        assert version.startswith(f"rustc {engine.channel} ")

    def test_it_refuses_when_cargo_is_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An actual empty executable search path makes Cargo unavailable to the public API."""
        monkeypatch.setenv("PATH", "")
        with pytest.raises(RatchetError, match="cargo is not installed"):
            measure(tmp_path, "Cargo.toml")


def _document_six_items(root: Path) -> None:
    """Document six of a ten-item fixture crate's functions, so its debt falls from ten to four.

    Parameters
    ----------
    root : Path
        The fixture crate from ``_native_project(root, 10)``.
    """
    source = root / "src/lib.rs"
    text = source.read_text()
    for index in range(4, 10):
        text = text.replace(
            f"pub fn item_{index}",
            f"/// Return from original item {index}.\npub fn item_{index}",
        )
    source.write_text(text)


def _update(root: Path, ceiling: Path, *extra: str) -> int:
    """Run ``--update`` on a fixture crate with a ceiling, plus any further arguments."""
    return main(
        [
            "--repo",
            str(root),
            "--manifest",
            "Cargo.toml",
            "--ceiling",
            str(ceiling),
            "--update",
            *extra,
        ]
    )


class TestTheUpdateKeepsTheCommittedForm:
    """``--update`` writes the ceiling in the form it already has; the full record goes elsewhere on request."""

    def test_an_aggregate_ceiling_stays_aggregate(self, tmp_path: Path) -> None:
        """A v1 ceiling is lowered in place: counts, the note and three provenance fields, no case list."""
        root = _native_project(tmp_path / "repo", 10)
        _document_six_items(root)
        path = ceiling_at(tmp_path / "ceiling.json", 10)
        assert _update(root, path) == 0
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["schema_version"] == RUST_DOC_CEILING_SCHEMA_VERSION
        assert sorted(document) == [
            "note",
            "provenance",
            "schema_version",
            "undocumented",
            "undocumented_files",
        ]
        assert (document["undocumented"], document["undocumented_files"]) == (4, 1)
        provenance = document["provenance"]
        assert sorted(provenance) == ["argv", "rustc", "source_sha256"]
        assert isinstance(provenance["argv"], str) and "missing_docs" in provenance["argv"]
        # The per-run measurement and execution cfgs would change the record on every update; they stay in the record.
        assert "sc_neurocore_doc_" not in provenance["argv"]
        assert provenance["rustc"].startswith("rustc ")
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=time_limit(600),
        ).stdout.strip()
        assert provenance["source_sha256"] == head

    def test_the_record_holds_every_case_outside_the_tree(self, tmp_path: Path) -> None:
        """``--record`` writes the individual v2 record to its own path; the ceiling still stays aggregate."""
        root = _native_project(tmp_path / "repo", 10)
        _document_six_items(root)
        path = ceiling_at(tmp_path / "ceiling.json", 10)
        record = tmp_path / "out" / "record.json"
        assert _update(root, path, "--record", str(record)) == 0
        assert (
            json.loads(path.read_text(encoding="utf-8"))["schema_version"]
            == RUST_DOC_CEILING_SCHEMA_VERSION
        )
        full = json.loads(record.read_text(encoding="utf-8"))
        assert full["schema_version"] != RUST_DOC_CEILING_SCHEMA_VERSION
        assert full["undocumented"] == 4
        assert len(full["provenance"]["debt_cases"]) == 4

    def test_an_individual_ceiling_stays_individual(self, tmp_path: Path) -> None:
        """A ceiling that already lists its cases keeps listing them, so it cannot revert to an aggregate."""
        root = _native_project(tmp_path / "repo", 10)
        path = ceiling_at(tmp_path / "ceiling.json", 10)
        record = tmp_path / "out" / "record.json"
        assert _update(root, path, "--record", str(record)) == 0
        path.write_text(record.read_text(encoding="utf-8"), encoding="utf-8")
        _document_six_items(root)
        assert _update(root, path) == 0
        document = json.loads(path.read_text(encoding="utf-8"))
        assert (
            document["schema_version"]
            == json.loads(record.read_text(encoding="utf-8"))["schema_version"]
        )
        assert document["undocumented"] == 4
        assert len(document["provenance"]["debt_cases"]) == 4

    def test_a_record_inside_the_repository_is_refused(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The full record may not land in the measured tree, where it would be committed by mistake."""
        root = _native_project(tmp_path / "repo", 10)
        _document_six_items(root)
        path = ceiling_at(tmp_path / "ceiling.json", 10)
        assert _update(root, path, "--record", str(root / "record.json")) == 2
        assert "outside the repository" in capsys.readouterr().out
        assert not (root / "record.json").exists()
        assert read_ceiling(path) == 10

    def test_a_record_without_an_update_is_refused(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``--record`` belongs to ``--update``; alone it is refused rather than ignored."""
        root = _native_project(tmp_path / "repo", 10)
        path = ceiling_at(tmp_path / "ceiling.json", 10)
        arguments = ["--repo", str(root), "--manifest", "Cargo.toml", "--ceiling", str(path)]
        assert main([*arguments, "--record", str(tmp_path / "record.json")]) == 2
        assert "--record needs --update" in capsys.readouterr().out

    def test_individual_migrates_an_aggregate_ceiling_when_asked(self, tmp_path: Path) -> None:
        """``--individual`` is the deliberate step that turns an aggregate ceiling into one listing every case."""
        root = _native_project(tmp_path / "repo", 10)
        _document_six_items(root)
        path = ceiling_at(tmp_path / "ceiling.json", 10)
        assert _update(root, path, "--individual") == 0
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["schema_version"] != RUST_DOC_CEILING_SCHEMA_VERSION
        assert document["undocumented"] == 4
        assert len(document["provenance"]["debt_cases"]) == 4

    def test_individual_without_an_update_is_refused(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``--individual`` belongs to ``--update``; alone it is refused rather than ignored."""
        root = _native_project(tmp_path / "repo", 10)
        path = ceiling_at(tmp_path / "ceiling.json", 10)
        arguments = ["--repo", str(root), "--manifest", "Cargo.toml", "--ceiling", str(path)]
        assert main([*arguments, "--individual"]) == 2
        assert "--individual needs --update" in capsys.readouterr().out
        assert read_ceiling(path) == 10

    def test_a_first_ceiling_is_written_in_the_aggregate_form(self, tmp_path: Path) -> None:
        """With no ceiling yet, ``--update`` starts one in the form the repository keeps."""
        root = _native_project(tmp_path / "repo", 3)
        path = tmp_path / "ceiling.json"
        assert _update(root, path) == 0
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["schema_version"] == RUST_DOC_CEILING_SCHEMA_VERSION
        assert document["undocumented"] == 3


def test_the_form_kept_is_the_ceilings_own(tmp_path: Path) -> None:
    """A missing file or anything but an individual record is kept aggregate; an individual record stays one."""
    missing = tmp_path / "missing.json"
    aggregate = ceiling_at(tmp_path / "aggregate.json", 5)
    individual = tmp_path / "individual.json"
    individual.write_text(
        json.dumps({"schema_version": INDIVIDUAL_SCHEMA, "undocumented": 0}), encoding="utf-8"
    )
    listing = tmp_path / "listing.json"
    listing.write_text("[]", encoding="utf-8")
    assert ceiling_form(missing) == RUST_DOC_CEILING_SCHEMA_VERSION
    assert ceiling_form(aggregate) == RUST_DOC_CEILING_SCHEMA_VERSION
    assert ceiling_form(individual) == INDIVIDUAL_SCHEMA
    assert ceiling_form(listing) == RUST_DOC_CEILING_SCHEMA_VERSION


def test_the_stable_argv_drops_only_the_per_run_cfgs() -> None:
    """The measurement's digest and execution cfgs go; every other argument, another --cfg included, stays."""
    argv = [
        "cargo",
        "rustc",
        "--",
        "--force-warn",
        "missing_docs",
        "--cfg",
        'sc_neurocore_doc_measurement="abc"',
        "--cfg",
        "feature_x",
        "--cfg",
        'sc_neurocore_doc_execution="def"',
    ]
    assert stable_argv(argv) == "cargo rustc -- --force-warn missing_docs --cfg feature_x"
    assert stable_argv(["cargo", "--cfg"]) == "cargo --cfg"
