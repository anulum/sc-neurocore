# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — JSON writers of the package

"""Hold the JSON writers of the package to numbers that JSON knows.

Python writes NaN and the infinities as words that no JSON standard has, so a strict reader, a
browser among them, refuses the whole text. Every writer therefore passes ``allow_nan=False`` and
ends with a ``ValueError`` before it touches the file. The files listed here still wait: records
or receipts hold their digests, and they are renewed together.
"""

from __future__ import annotations

import ast
import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.benchmarks.metrics import BenchmarkResult
from sc_neurocore.bridges.photonic_noc import (
    PhotonicCircuitDesign,
    WaveguideSegment,
    export_photonic_json,
)
from sc_neurocore.debug.hil_client import SpikeEvent, export_json
from sc_neurocore.generative.three_d_gen import SC3DGenerator
from tests.shipped_modules_support import shipped_module_paths

SOURCE = Path(__file__).resolve().parents[1] / "src" / "sc_neurocore"

#: Files whose digest a benchmark record, a receipt or a gate holds, and one that another seat keeps.
WAITING = {
    "asic_flow/flow.py",
    "bridges/dna_io.py",
    "cli/codec/file.py",
    "cli/commands/codec.py",
    "compiler/compiler_impl.py",
    "compiler/formal_evidence.py",
    "compiler/guarantee_summary.py",
    "compiler/intelligence/checksum.py",
    "compiler/intelligence/compilation_cache.py",
    "compiler/intelligence/learning_export.py",
    "compiler/intelligence/optical_encoding.py",
    "compiler/intelligence/pqc_protection.py",
    "compiler/intelligence/provenance_chain.py",
    "compiler/wide_exponential_ranges.py",
    "ir/scnir_schema.py",
    "network/spike_recording_descriptor.py",
    "neurons/evidence_references.py",
    "neurons/universal_dsl.py",
    "nir_bridge/graph_identity.py",
}


def _loose_writers(path: Path) -> list[int]:
    """Return the lines on which a file calls ``json.dump`` or ``json.dumps`` without the refusal."""
    return [
        node.lineno
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"dump", "dumps"}
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in {"json", "_json"}
        and not any(
            keyword.arg == "allow_nan"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is False
            for keyword in node.keywords
        )
    ]


def test_every_writer_refuses_numbers_that_json_does_not_know() -> None:
    """Only the files that wait have a loose writer, and each of them has one."""
    loose = {
        path.relative_to(SOURCE).as_posix(): lines
        for path in shipped_module_paths(SOURCE.parent)
        if (lines := _loose_writers(path))
    }
    assert set(loose) == WAITING, sorted(set(loose) ^ WAITING)


def _points(path: Path, value: float) -> None:
    """Export one point with the given coordinate."""
    SC3DGenerator().export_point_cloud_json(np.array([[value, 0, 0]]), np.ones(1), str(path))


def _mesh(path: Path, value: float) -> None:
    """Export one triangle with the given coordinate."""
    corners = np.array([[value, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    mesh = {"n_vertices": 3, "n_faces": 1, "vertices": corners, "normals": corners}
    SC3DGenerator().export_mesh_json({**mesh, "faces": np.array([[0, 1, 2]])}, str(path))


def _photonic(path: Path, value: float) -> None:
    """Export a design whose only waveguide has the given loss."""
    guide = WaveguideSegment(source=0, target=1, loss_db=value)
    export_photonic_json(PhotonicCircuitDesign("one", waveguides=[guide], n_nodes=2), str(path))


@pytest.mark.parametrize("write", [_points, _mesh, _photonic])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_a_refused_export_leaves_the_older_file(
    tmp_path: Path, write: Callable[[Path, float], None], value: float
) -> None:
    """A file that was written before keeps its content when the next export is refused."""
    path = tmp_path / "export.json"
    write(path, 0.5)
    before = path.read_bytes()
    assert json.loads(before)
    with pytest.raises(ValueError, match="not JSON compliant"):
        write(path, value)
    assert path.read_bytes() == before


def test_reports_as_text_refuse_them_too() -> None:
    """A benchmark result and the events of a board are refused in the same way."""
    result = BenchmarkResult("task", "model", math.nan, 1, None, None, 0, 1, 0.1)
    with pytest.raises(ValueError, match="not JSON compliant"):
        result.to_neurobench_json()
    event = SpikeEvent(1, "layer", 0, math.nan, 0, 0.0, 0)
    with pytest.raises(ValueError, match="not JSON compliant"):
        export_json([event])
