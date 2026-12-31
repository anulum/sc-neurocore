# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Online adaptation benchmark beside a present, an older and no native library

"""Report the online adaptation benchmark beside a present, an older and an absent library.

The runtime loads the library that ``SC_NEUROCORE_LIB_PATH`` names when it is imported, so each
benchmark runs in an interpreter of its own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from learning_bridge_support import library_without

from tests.studio_linked_installation import REPOSITORY, run_in_installation

BUILD = """
import json
from sc_neurocore.benchmarks.online_o1_adaptation import build_online_o1_adaptation_benchmark
report = build_online_o1_adaptation_benchmark(max_pairings=4)
print(json.dumps({name: report[name] for name in ("python", "rust", "parity")}))
"""


def _benchmark_with(library: Path) -> dict[str, Any]:
    """Return the measured part of the report for one named library."""
    return run_in_installation(
        REPOSITORY / "src", BUILD, environment={"SC_NEUROCORE_LIB_PATH": str(library)}
    )


def test_the_native_rule_follows_the_python_one(learning_library: Path) -> None:
    """Both rules raise the weight by the same steps."""
    report = _benchmark_with(learning_library)
    assert report["python"]["weight_trace"] == [13, 26, 39, 52]
    assert report["rust"] == report["python"]
    assert report["parity"] == {"rust_matches_python": True}


def test_an_absent_library_is_reported(tmp_path: Path) -> None:
    """Without a library the report names the reason and keeps the measurement of Python."""
    report = _benchmark_with(tmp_path / "absent.so")
    assert report["python"]["final_weight"] == 52
    assert report["rust"] == {
        "available": False,
        "steps_to_target": None,
        "final_weight": None,
        "weight_trace": [],
        "reason": "native Rust learning library is not loaded",
    }
    assert report["parity"] == {"rust_matches_python": False}


def test_a_library_without_the_rule_is_reported(learning_library: Path, tmp_path: Path) -> None:
    """A library from before the online rule loads, and the report names what it lacks."""
    older = library_without(learning_library, tmp_path, "create_online_o1_synapse")
    report = _benchmark_with(older)
    assert report["rust"]["available"] is False
    assert "create_online_o1_synapse" in report["rust"]["reason"]
    assert report["parity"] == {"rust_matches_python": False}
