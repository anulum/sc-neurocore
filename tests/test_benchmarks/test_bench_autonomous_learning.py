# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Autonomous-learning benchmark tests

"""Start the benchmark of the learning bridge for two source trees and one compiled library.

The program measures a tree in an interpreter of its own, once for each sample, and publishes nothing when a sample is
malformed, when two samples of one tree differ or when the two trees disagree. Each test lays the program out as a copy
beside its probe, and a tree as links to the checkout with a copy of the module that it changes.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore._native import learning_bridge
from tests.benchmark_history_support import committed_bundle_digest
from tests.benchmark_program_reports import file_digest
from tests.studio_linked_installation import REPOSITORY, linked_installation
from tools.benchmark_evidence_gate import committed_source_hash_failures
from tools.host_limits import time_limit

_ROOT = REPOSITORY
_RESULT = _ROOT / "benchmarks/results/bench_learning_bridge.json"
LIBRARY = Path(learning_bridge.__file__).with_name("libautonomous_learning.so")
PROGRAM = "bench_autonomous_learning.py"
PROBE = "_learning_bridge_probe.py"
FILES = (PROGRAM, PROBE, "_learning_benchmark_support.py", "_benchmark_context.py")
LAYER = "_native/learning_rust_layer.py"
#: One sample of each tree with a short train of events.
SHORT = ("--iterations", "1", "--warmups", "0", "--steps", "32")
LANGUAGES = ("rust_scalar", "rust_batched", "torch", "go", "julia")


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """Lay out the program with its probe and a search path that has nothing but Git."""
    folder = tmp_path / "benchmarks"
    folder.mkdir()
    for name in FILES:
        shutil.copyfile(_ROOT / "benchmarks" / name, folder / name)
    commands = tmp_path / "commands"
    commands.mkdir()
    git = shutil.which("git")
    assert git is not None
    (commands / "git").symlink_to(git)
    return folder


def _change(source: Path, written: str, instead: str) -> None:
    """Replace a passage that stands in a copied source once."""
    text = source.read_text(encoding="utf-8")
    assert text.count(written) == 1, written
    source.write_text(text.replace(written, instead), encoding="utf-8")


def _tree(folder: Path, *real_files: str) -> Path:
    """Lay out a source tree whose named files are copies."""
    tree = folder.parent / "candidate"
    linked_installation(tree, real_files=real_files)
    return tree


def _start(
    folder: Path,
    *options: str,
    candidate: Path = _ROOT,
    library: Path = LIBRARY,
    every_tool: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Compare the checkout with a candidate tree. The report goes to ``report.json`` beside the program."""
    trees = {"baseline": (_ROOT, LIBRARY), "candidate": (candidate, library)}
    arguments = ["--baseline-ref", "parent-commit", "--output", str(folder / "report.json")]
    for name, (root, native) in trees.items():
        arguments += [f"--{name}-root", str(root), f"--{name}-lib", str(native)]
    search = os.environ["PATH"] if every_tool else str(folder.parent / "commands")
    return subprocess.run(
        [sys.executable, "-B", str(folder / PROGRAM), *arguments, *options],
        env={**os.environ, "PATH": search},
        capture_output=True,
        text=True,
        timeout=time_limit(900),
        check=False,
    )


def _report(folder: Path, run: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    """Return the report of a run that must have written one."""
    assert (run.returncode, run.stderr) == (0, "")
    report: dict[str, Any] = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    return report


def _expect_refusal(folder: Path, run: subprocess.CompletedProcess[str], reason: str) -> None:
    """Check that a run ended with a reason and without a report."""
    assert run.returncode == 2
    assert run.stderr.endswith(f": error: {reason}\n"), run.stderr
    assert not (folder / "report.json").exists()


def test_every_language_of_this_host_learns_the_same_weight(folder: Path) -> None:
    """One synapse gets the same train of events in each language. A missing tool leaves its place empty."""
    run = _start(folder, *SHORT, "--cpu", str(min(os.sched_getaffinity(0))), every_tool=True)
    report = _report(folder, run)
    present = [
        name for name in LANGUAGES if name not in {"go", "julia"} or shutil.which(name) is not None
    ]
    for row in report["results"].values():
        weights = {name: row[f"{name}_weight"] for name in LANGUAGES}
        assert [name for name, weight in weights.items() if weight is not None] == present
        assert weights["rust_scalar"] != 0.5
        assert {name: weights[name] for name in present} == pytest.approx(
            dict.fromkeys(present, weights["rust_scalar"]), rel=1.0e-5, abs=1.0e-6
        )
    comparison = report["comparison"]
    assert comparison["canonical_output_equivalent"] is True
    for tool in ("go", "julia"):
        assert comparison[f"{tool}_process_ns"]["available"] is (tool in present)
    pinned = shutil.which("taskset") is not None
    assert report["configuration"]["cpu"] == (min(os.sched_getaffinity(0)) if pinned else None)


def test_the_report_binds_both_trees_and_summarises_their_samples(folder: Path) -> None:
    """The median, the change in percent and every digest follow from the files and the samples."""
    candidate = _tree(folder)
    run = _start(
        folder,
        *("--iterations", "2", "--warmups", "0", "--steps", "32", "--no-affinity"),
        candidate=candidate,
    )
    report = _report(folder, run)
    assert report["configuration"]["affinity_mode"] == "disabled by --no-affinity"
    for name, field in ((PROGRAM, "benchmark"), (PROBE, "probe"), (FILES[2], "support")):
        assert report[f"{field}_sha256"] == file_digest(folder / name)
    trees = dict(zip(("parent", "candidate"), (_ROOT, candidate), strict=True))
    for variant in report["variants"]:
        sources = variant["source_hashes"]
        assert "src/sc_neurocore/_native/learning_rust.py" in sources
        assert sources == {name: file_digest(trees[variant["label"]] / name) for name in sources}
        assert variant["library_sha256"] == file_digest(LIBRARY)
    for metric in ("rust_scalar_ns", "rust_batched_ns", "rust_layer_ns", "torch_ns"):
        medians = []
        for label in trees:
            row = report["results"][label]
            samples = [sample[metric] for sample in row["samples"]]
            assert len(samples) == 2
            assert row[metric]["median"] == statistics.median(samples) > 0
            medians.append(row[metric]["median"])
        assert report["comparison"][metric]["candidate_delta_percent"] == pytest.approx(
            (medians[1] / medians[0] - 1.0) * 100.0
        )
    assert report["comparison"]["go_process_ns"] == {"available": False}
    assert report["comparison"]["julia_process_ns"] == {"available": False}


def test_a_candidate_that_learns_something_else_is_refused(folder: Path) -> None:
    """A layer that starts at half of its weight has another state, and no timing is published for it."""
    candidate = _tree(folder, LAYER)
    _change(
        candidate / "src/sc_neurocore" / LAYER,
        "ct.c_float(weight),",
        "ct.c_float(weight / 2),",
    )
    _expect_refusal(
        folder,
        _start(folder, *SHORT, candidate=candidate),
        "candidate autonomous-learning output differs: canonical_sha256",
    )


def test_a_tree_whose_samples_differ_is_refused(folder: Path) -> None:
    """A layer whose first weight depends on the process gives another result in each sample."""
    _change(
        folder / PROBE,
        "layer = RustRuleLayer(steps, RULE_STDP, 0.5, 0.01, 20.0)",
        "layer = RustRuleLayer(steps, RULE_STDP, 0.5 + os.getpid() * 1.0e-7, 0.01, 20.0)",
    )
    _expect_refusal(
        folder,
        _start(folder, "--iterations", "2", "--warmups", "0", "--steps", "32"),
        "learning probe changed canonical_sha256 between samples",
    )


@pytest.mark.parametrize(
    ("written", "instead", "reason"),
    [
        ('"import_ns": import_ns,', '"import_ns": 0,', "invalid import_ns"),
        (
            '"outputs": outputs,',
            '"outputs": {**outputs, "torch_weight": float("nan")},',
            "invalid torch_weight",
        ),
        (
            '"outputs": outputs,',
            '"outputs": {**outputs, "layer_state_sha256": "short"},',
            "invalid layer_state_sha256",
        ),
        (
            '"canonical_bytes": len(canonical),',
            '"canonical_bytes": True,',
            "invalid canonical_bytes",
        ),
        (
            "    timings, outputs = _python_paths(args.steps)\n",
            '    print("a line of a library")\n    timings, outputs = _python_paths(args.steps)\n',
            "invalid JSON",
        ),
    ],
    ids=["a time of zero", "no number", "a short digest", "a truth value", "another line"],
)
def test_a_malformed_sample_is_refused(
    folder: Path, written: str, instead: str, reason: str
) -> None:
    """The first sample that is not what the program expects ends it."""
    _change(folder / PROBE, written, instead)
    _expect_refusal(folder, _start(folder, *SHORT), f"parent probe emitted {reason}")


def test_a_library_that_does_not_load_is_named_with_its_error(folder: Path) -> None:
    """The end of the probe's traceback stands in the refusal."""
    library = folder / LIBRARY.name
    library.write_bytes(b"\x7fELF")
    run = _start(folder, *SHORT, library=library)
    assert "error: candidate probe failed: Traceback (most recent call last):" in run.stderr
    assert run.stderr.endswith("could not load the requested autonomous-learning library\n")
    assert (run.returncode, (folder / "report.json").exists()) == (2, False)


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        (("--iterations", "0"), "iterations and steps must be positive"),
        (("--steps", "0"), "iterations and steps must be positive"),
        (("--warmups", "-1"), "warmups must be non-negative"),
        (("--candidate-label", "parent"), "baseline and candidate labels must differ"),
        (("--candidate-ref", ""), "source references must be non-empty"),
        (("--cpu", "100000"), "cpu 100000 is outside the process affinity set"),
    ],
)
def test_an_ambiguous_request_is_refused(
    folder: Path, options: tuple[str, ...], reason: str
) -> None:
    """The program says what is wrong before it starts a probe."""
    _expect_refusal(folder, _start(folder, *options), reason)


def test_a_tree_or_a_library_that_is_absent_is_refused(folder: Path) -> None:
    """The refusal names the path that was given."""
    empty = folder.parent / "empty"
    empty.mkdir()
    _expect_refusal(
        folder, _start(folder, candidate=empty), f"source root has no learning bridge: {empty}"
    )
    _expect_refusal(
        folder,
        _start(folder, library=empty / "no.so"),
        f"native learning library does not exist: {empty / 'no.so'}",
    )


def test_committed_evidence_matches_candidate_source() -> None:
    """Committed evidence remains bound to its measured language sources."""
    raw = _RESULT.read_text(encoding="utf-8")
    assert "/home/" not in raw and "/media/" not in raw and "/tmp/" not in raw
    payload: object = json.loads(raw)
    assert isinstance(payload, dict)
    assert payload["schema_version"] == ("sc-neurocore.learning-bridge-modularisation-benchmark.v1")
    configuration = payload["configuration"]
    assert isinstance(configuration, dict)
    assert configuration["iterations"] == 5
    assert configuration["warmups"] == 1
    assert configuration["steps"] == 1024
    variants = payload["variants"]
    assert isinstance(variants, list)
    candidate = next(
        item
        for item in variants
        if isinstance(item, dict) and item.get("label") == "learning-modular"
    )
    explicit = {
        "crates/autonomous_learning/src/lib.rs",
        "crates/autonomous_learning/src/state_codec.rs",
        "crates/autonomous_learning/src/wgpu_backend.rs",
        "src/sc_neurocore/accel/go/autonomous_learning/learning_bridge.go",
        "src/sc_neurocore/accel/julia/_native/learning_bridge.jl",
    }
    digest, file_count = committed_bundle_digest(
        _RESULT,
        repo_root=_ROOT,
        select_paths=lambda tree: sorted(
            path
            for path in tree
            if path in explicit
            or (path.startswith("src/sc_neurocore/_native/learning") and path.endswith(".py"))
        ),
    )
    assert set(payload["source_hashes"]) == set(candidate["source_hashes"])
    assert set(explicit).issubset(payload["source_hashes"])
    assert not committed_source_hash_failures(_RESULT, repo_root=_ROOT)
    assert candidate["source_sha256"] == digest == payload["source_sha256"]
    assert candidate["source_file_count"] == file_count == 16
    assert payload["comparison"]["canonical_output_equivalent"] is True
    for language in ("go_process_ns", "julia_process_ns"):
        assert payload["comparison"][language]["available"] is True
