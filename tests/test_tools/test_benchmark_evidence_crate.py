# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the description of the benchmark evidence

"""The description of the benchmark evidence names every file truly and claims nothing of its own."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest

from tools.benchmark_coverage_census import build_census
from tools.benchmark_evidence_crate import (
    CRATE_DIR,
    METADATA,
    REPO_ROOT,
    SPECIFICATION,
    build_crate,
    encode,
    main,
    measuring_scripts,
)

CITATION = """
title: A package
version: 1.2.3
doi: 10.5281/zenodo.1
license: AGPL-3.0-or-later
repository-code: "https://github.com/someone/package"
authors:
- family-names: "Bernoulli"
  given-names: "Jana"
  orcid: "https://orcid.org/0000-0000-0000-0001"
"""
SOURCE = "https://raw.githubusercontent.com/someone/package/main/benchmarks"


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Set up a repository with one record that says everything and files that say less."""
    records = {
        "bench_a.json": {
            "benchmark": "a",
            "command": "python benchmarks/bench_a.py",
            "timestamp_utc": "2026-03-07 00:40:28",
            "source_hashes": {
                "benchmarks/bench_a.py": "0" * 64,
                "benchmarks/README.md": "5" * 64,
                "src/a.py": "1" * 64,
            },
        },
        "bench b.json": {
            "date": "2026-04-01",
            "timestamp": "at noon",
            "variants": [
                {"files": {"benchmarks/bench_b.py": "2" * 64}},
                {"files": {"benchmarks/bench_a.py": "3" * 64, "benchmarks/data/c.py": "4" * 64}},
            ],
        },
        "formal/sc_unit/review.json": ["a list states no time"],
        "formal/index.json": {"timestamp": 5},
    }
    folder = tmp_path / CRATE_DIR
    for name, record in records.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record), encoding="utf-8")
    (folder / "BENCHMARKS.md").write_text("# Notes\n", encoding="utf-8")
    (folder / "formal/sc_unit/audit.log").write_text("proved\n", encoding="utf-8")
    (folder / "bench_a.json.license").write_text("SPDX-…\n", encoding="utf-8")
    (tmp_path / "CITATION.cff").write_text(CITATION, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    (folder / "bench_untracked.json").write_text('{"date": "2026-05-01"}', encoding="utf-8")
    return tmp_path


def entities(crate: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the entities of a description by their identifier, each of which is there once."""
    found = {entity["@id"]: entity for entity in crate["@graph"]}
    assert len(found) == len(crate["@graph"])
    return found


def references(part: object) -> set[str]:
    """Return every identifier that a part of a description refers to."""
    if isinstance(part, list):
        return set().union(*map(references, part)) if part else set()
    if isinstance(part, dict):
        if part.keys() == {"@id"}:
            return {part["@id"]}
        return references(list(part.values()))
    return set()


def test_the_committed_description_is_up_to_date() -> None:
    """A record that changed without its description would fail the digest check of a reader."""
    assert main(["--check"]) == 0


def test_the_committed_description_covers_every_file_with_its_digest() -> None:
    """Read the description as a receiver of the folder does, without the tool's own reading."""
    folder = REPO_ROOT / CRATE_DIR
    crate = json.loads((folder / METADATA).read_text(encoding="utf-8"))
    described = {
        unquote(name): entity
        for name, entity in entities(crate).items()
        if entity["@type"] == "File"
    }
    listed = subprocess.run(
        ["git", "ls-files", "-z", "."], cwd=folder, check=True, capture_output=True, text=True
    ).stdout.split("\0")
    assert described.keys() == {
        name for name in listed if name and name != METADATA and not name.endswith(".license")
    }
    for name, entity in described.items():
        content = (folder / name).read_bytes()
        assert entity["sha256"] == hashlib.sha256(content).hexdigest(), name
        assert entity["contentSize"] == str(len(content)), name


def test_the_document_has_the_parts_that_the_specification_requires(repository: Path) -> None:
    """The descriptor points at the root, and the root names what a reader needs first."""
    crate = build_crate(repository)
    found = entities(crate)
    assert crate["@context"] == f"{SPECIFICATION}/context"
    assert found[METADATA]["about"] == {"@id": "./"}
    assert found[METADATA]["conformsTo"] == {"@id": SPECIFICATION}
    root = found["./"]
    assert root["@type"] == "Dataset"
    assert root["datePublished"] == "2026-04-01"
    assert found[root["license"]["@id"]]["name"] == "AGPL-3.0-or-later"
    assert found[root["author"]["@id"]]["name"] == "Jana Bernoulli"
    assert found[root["isPartOf"]["@id"]]["version"] == "1.2.3"
    assert found[root["isPartOf"]["@id"]]["identifier"] == "https://doi.org/10.5281/zenodo.1"


def test_every_reference_leads_to_an_entity(repository: Path) -> None:
    """Only the specification itself lies outside the document."""
    for crate in (build_crate(repository), build_crate()):
        assert references(crate["@graph"]) - entities(crate).keys() == {SPECIFICATION}


def test_files_are_described_as_they_are(repository: Path) -> None:
    """The licence files, untracked files and the description itself are not among the files."""
    found = entities(build_crate(repository))
    files = {name: entity for name, entity in found.items() if entity["@type"] == "File"}
    assert list(files) == [
        "BENCHMARKS.md",
        "bench%20b.json",
        "bench_a.json",
        "formal/index.json",
        "formal/sc_unit/audit.log",
        "formal/sc_unit/review.json",
    ]
    assert files["bench%20b.json"]["name"] == "bench b.json"
    assert files["BENCHMARKS.md"]["contentSize"] == "8"
    assert files["BENCHMARKS.md"]["sha256"] == hashlib.sha256(b"# Notes\n").hexdigest()
    assert {name: entity["encodingFormat"] for name, entity in files.items()} == {
        "BENCHMARKS.md": "text/markdown",
        "bench%20b.json": "application/json",
        "bench_a.json": "application/json",
        "formal/index.json": "application/json",
        "formal/sc_unit/audit.log": "text/plain",
        "formal/sc_unit/review.json": "application/json",
    }
    assert {name: e["dateCreated"] for name, e in files.items() if "dateCreated" in e} == {
        "bench%20b.json": "2026-04-01",
        "bench_a.json": "2026-03-07T00:40:28",
    }
    assert {name: e["description"] for name, e in files.items() if "description" in e} == {
        "bench_a.json": "Record of the benchmark a",
        "formal/sc_unit/audit.log": "Part of the formal proof record of sc_unit",
        "formal/sc_unit/review.json": "Part of the formal proof record of sc_unit",
    }


def test_a_run_names_the_scripts_that_the_record_binds(repository: Path) -> None:
    """Scripts count at any depth of the record; other sources are no instrument of the run."""
    found = entities(build_crate(repository))
    assert found["./"]["mentions"] == [{"@id": "#run-bench%20b.json"}, {"@id": "#run-bench_a.json"}]
    assert found["#run-bench_a.json"] == {
        "@id": "#run-bench_a.json",
        "@type": "CreateAction",
        "name": "Benchmark run that wrote bench_a.json",
        "description": "python benchmarks/bench_a.py",
        "instrument": {"@id": f"{SOURCE}/bench_a.py"},
        "result": {"@id": "bench_a.json"},
        "endTime": "2026-03-07T00:40:28",
    }
    other = found["#run-bench%20b.json"]
    assert other["instrument"] == [{"@id": f"{SOURCE}/bench_a.py"}, {"@id": f"{SOURCE}/bench_b.py"}]
    assert "description" not in other
    assert found[f"{SOURCE}/bench_b.py"]["@type"] == ["File", "SoftwareSourceCode"]
    parts = [part["@id"] for part in found["./"]["hasPart"]]
    assert parts[-2:] == [f"{SOURCE}/bench_a.py", f"{SOURCE}/bench_b.py"]
    assert set(parts) == {name for name, e in found.items() if "File" in e["@type"]}


def test_a_run_without_a_time_gets_none(repository: Path) -> None:
    """The time of the file system is no time of a measurement."""
    record = repository / CRATE_DIR / "bench_a.json"
    record.write_text('{"source_hashes": {"benchmarks/bench_a.py": "0"}}', encoding="utf-8")
    assert "endTime" not in entities(build_crate(repository))["#run-bench_a.json"]


def test_a_folder_without_a_dated_record_is_refused(repository: Path) -> None:
    """The specification asks for a date, and an invented one would be a false claim."""
    for name in ("bench_a.json", "bench b.json"):
        (repository / CRATE_DIR / name).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="holds no tracked record that states its time"):
        build_crate(repository)
    with pytest.raises(ValueError, match="holds no tracked record that states its time"):
        build_crate(repository / "benchmarks" / "..")


def test_the_check_follows_the_records(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An absent description and one of earlier bytes are refused with the way out."""
    root = ["--root", str(repository)]
    assert main(["--check", *root]) == 1
    assert main(["--write", *root]) == 0
    assert main(["--check", *root]) == 0
    written = (repository / CRATE_DIR / METADATA).read_text(encoding="utf-8")
    assert written == encode(build_crate(repository))
    assert capsys.readouterr().err.count("absent or out of date; run --write.") == 1
    (repository / CRATE_DIR / "BENCHMARKS.md").write_text("# Other notes\n", encoding="utf-8")
    assert main(["--check", *root]) == 1


def test_the_tool_runs_as_a_script(repository: Path) -> None:
    """The commit hook starts it so, from the top of the repository."""
    command = [sys.executable, "tools/benchmark_evidence_crate.py", "--root", str(repository)]
    done = subprocess.run([*command, "--write"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout == f"Wrote {repository / CRATE_DIR / METADATA}\n"


def test_the_census_does_not_count_the_description_as_a_record(repository: Path) -> None:
    """It lies among the records and repeats their names, but nothing was measured for it."""
    before = build_census(repository)
    assert main(["--write", "--root", str(repository)]) == 0
    subprocess.run(["git", "add", CRATE_DIR + "/" + METADATA], cwd=repository, check=True)
    assert build_census(repository) == before


def test_codec_record_times(repository: Path) -> None:
    """Use the recorded interval without inventing a finish for an unfinished run."""
    start = "2026-05-01T10:12:13+00:00"
    finish = "2026-05-02T10:12:13+00:00"
    path = repository / CRATE_DIR / "bench_a.json"
    record = {
        "started_utc": start,
        "finished_utc": finish,
        "source_sha256": {"benchmarks/bench_a.py": "0"},
    }
    path.write_text(json.dumps(record), encoding="utf-8")
    found = entities(build_crate(repository))
    run = found["#run-bench_a.json"]
    assert (run["startTime"], run["endTime"]) == (start, finish)
    assert found["bench_a.json"]["dateCreated"] == finish
    assert found["./"]["datePublished"] == finish[:10]
    record["finished_utc"] = "not a time"
    path.write_text(json.dumps(record), encoding="utf-8")
    found = entities(build_crate(repository))
    assert found["#run-bench_a.json"]["startTime"] == start
    assert "endTime" not in found["#run-bench_a.json"]
    assert "dateCreated" not in found["bench_a.json"]


def test_installed_codec_producer(repository: Path) -> None:
    """Bind the installed runner without claiming that every importing tool ran it."""
    tool = "tools/installed_codec_acceptance.py"
    stamp = "2026-05-01T10:12:13.123456+00:00"
    path = repository / CRATE_DIR / "bench_a.json"
    record = {
        "profile": "native",
        "schema": 1,
        "recorded_at_utc": stamp,
        "source_hashes": {tool: "a" * 64, "tools/installed_codec_cases.py": "b" * 64},
    }
    path.write_text(json.dumps(record), encoding="utf-8")
    found = entities(build_crate(repository))
    assert found["bench_a.json"]["dateCreated"] == stamp
    run = found["#run-bench_a.json"]
    assert found[run["instrument"]["@id"]]["name"] == tool
    assert "endTime" not in run and "startTime" not in run
    del record["profile"]
    path.write_text(json.dumps(record), encoding="utf-8")
    assert "#run-bench_a.json" not in entities(build_crate(repository))


@pytest.mark.parametrize(
    ("name", "runner", "dependency"),
    [
        (
            "spike_raster_examples.json",
            "examples/codec_benchmark_suite.py",
            "examples/codec_benchmark_realistic.py",
        ),
        (
            "waveform_example.json",
            "examples/demo_waveform_codec.py",
            "src/sc_neurocore/spike_codec/waveform_codec.py",
        ),
        (
            "waveform_container_quality.json",
            "benchmarks/bench_waveform_container.py",
            "benchmarks/bench_waveform_stream_fixture.py",
        ),
    ],
)
def test_packet_report_attributes_the_run_to_its_producer(
    name: str, runner: str, dependency: str
) -> None:
    """Credit the program that produced each packet report even when it hashes other code."""
    packet_report = (REPO_ROOT / CRATE_DIR / name).read_bytes()
    record = json.loads(packet_report)
    found = entities(build_crate())
    run = found[f"#run-{name}"]
    assert found[run["instrument"]["@id"]]["name"] == runner
    assert run["result"] == {"@id": name}
    assert run["startTime"] == record["started_utc"]
    assert run["endTime"] == record["finished_utc"]
    assert run["description"] == record["command"]
    assert found[name]["sha256"] == hashlib.sha256(packet_report).hexdigest()
    assert dependency in record["source_hashes"]
    del record["source_hashes"][runner]
    assert measuring_scripts(record) == []


def test_recording_report_credits_the_installed_and_file_commands() -> None:
    """Distinguish the three recording commands from the scripts they import."""
    name = "waveform_recording_workflows.json"
    record = json.loads((REPO_ROOT / CRATE_DIR / name).read_bytes())
    found = entities(build_crate())
    run = found[f"#run-{name}"]
    expected = [
        "benchmarks/bench_codec_cli.py",
        "benchmarks/bench_codec_file_workflows.py",
        "tools/installed_codec_acceptance.py",
    ]
    assert [found[item["@id"]]["name"] for item in run["instrument"]] == expected
    assert run["result"] == {"@id": name}
    assert run["endTime"] == record["finished_utc"]
    assert run["description"] == record["command"]
    assert all(path in run["description"] for path in expected)
    assert "benchmarks/codec_file_workflow.py" in record["source_hashes"]
    del record["source_hashes"][expected[0]]
    assert measuring_scripts(record) == expected[1:]
    del record["source_hashes"]
    assert measuring_scripts(record) == []
