# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — a refusal of a Go or Mojo library reaches the caller of Python

"""Ask the package on a host whose libraries refuse every call.

A library that refuses leaves the buffers of its caller alone. A binding that does not read the
status would hand those buffers over as a result. The libraries here are compiled for the test,
the package around them is the one of this checkout, and Python answers the same calls.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.test_world_model.kalman_filter_hosts import require_processor
from tools.host_limits import time_limit

#: The modules that look for their libraries beside their own files.
LOADERS = (
    "analysis/phi_estimation.py",
    "analysis/spike_stats/dimensionality.py",
    "analysis/spike_stats/gpfa.py",
    "analysis/spike_stats/sorting_quality.py",
    "chiplet/hierarchical_backend_runtime.py",
    "network/_cortical_column_backends.py",
    "network/gamma_oscillation.py",
)
#: The libraries behind them.
LIBRARIES = {
    "go": (
        "accel/go/dimensionality/libdimensionality.so",
        "accel/go/gpfa/libgpfa.so",
        "accel/go/partition/libpartition.so",
        "accel/go/cortical_column/libcortical_column.so",
        "accel/go/gamma_oscillation/libgamma_oscillation.so",
    ),
    "mojo": (
        "accel/mojo/kernels/libphi.so",
        "accel/mojo/kernels/libdimensionality.so",
        "accel/mojo/kernels/libgpfa.so",
        "accel/mojo/kernels/libsorting_quality.so",
        "accel/mojo/partition/libpartition.so",
        "accel/mojo/kernels/libcortical_column.so",
        "accel/mojo/kernels/libgamma_oscillation.so",
    ),
}
#: What each call names in its refusal, and the languages whose function returns a status.
CALLS = {
    "phi_star": ("phi_star_c", ("mojo",)),
    "spike_train_pca": ("pca_from_matrix_c", ("go", "mojo")),
    "demixed_pca": ("demixed_from_array_c", ("go", "mojo")),
    "factor_analysis": ("factor_analysis_c", ("go", "mojo")),
    "gpfa": ("gpfa_em_c", ("go", "mojo")),
    "isolation_distance": ("isolation_distance_c", ("mojo",)),
    "l_ratio": ("l_ratio_c", ("mojo",)),
    "partition": ("kl_refine_c", ("go", "mojo")),
    "column": ("py_parallel_csr_multi_spmv_add_c", ("go", "mojo")),
    "circuit": ("py_ping_step", ("go", "mojo")),
}
ROWS = [(call, language) for call, (_, languages) in CALLS.items() for language in languages]
#: Every function refuses with 1; the refinement counts its moves and refuses with the largest number.
_REFUSING = (
    "\n".join(
        f"long long {symbol}() {{ return 1; }}"
        for symbol in (
            "phi_star_c",
            "pca_from_matrix_c",
            "demixed_from_array_c",
            "factor_analysis_c",
            "gpfa_em_c",
            "isolation_distance_c",
            "l_ratio_c",
            "py_parallel_csr_multi_spmv_add_c",
            "py_ping_step",
            "py_ping_step_c",
        )
    )
    + "\nunsigned long long kl_refine_c() { return -1; }\n"
)
#: Make every call with Python and with both languages, and tell what each of them raised.
_CHILD = """
import json
import numpy as np
from sc_neurocore.analysis.phi_estimation import phi_star
from sc_neurocore.analysis.spike_stats.dimensionality import (
    demixed_pca, factor_analysis, spike_train_pca)
from sc_neurocore.analysis.spike_stats.gpfa import gpfa
from sc_neurocore.analysis.spike_stats.sorting_quality import isolation_distance, l_ratio
from sc_neurocore.chiplet.hierarchical_core import HierarchicalPartitioner
from sc_neurocore.chiplet.hierarchical_graph import CorrelationAwareGraph, CorrelationEdge
from sc_neurocore.network.cortical_column import CorticalColumn
from sc_neurocore.network.gamma_oscillation import PINGCircuit

random = np.random.default_rng(3)
signals = random.normal(size=(3, 60))
trains = [(random.random(400) < rate).astype(np.int8) for rate in (0.1, 0.2, 0.3, 0.4)]
others = [(random.random(400) < rate).astype(np.int8) for rate in (0.4, 0.3, 0.2, 0.1)]
cluster, noise = random.normal(size=(12, 2)), random.normal(size=(20, 2)) + 4.0
edges = [CorrelationEdge(u, (u + step) % 12, 1.0, 0.5) for u in range(12) for step in (1, 5)]

def column(backend):
    network = CorticalColumn(scale=0.02, use_block_csr=True, seed=42, backend=backend)
    for _ in range(100):
        network.step()

CALLS = {
    "phi_star": lambda lane: phi_star(signals, backend=lane),
    "spike_train_pca": lambda lane: spike_train_pca(trains, 2, backend=lane),
    "demixed_pca": lambda lane: demixed_pca({0: trains, 1: others}, 2, backend=lane),
    "factor_analysis": lambda lane: factor_analysis(trains, 1, backend=lane),
    "gpfa": lambda lane: gpfa(trains, n_latents=1, max_iter=2, backend=lane),
    "isolation_distance": lambda lane: isolation_distance(cluster, noise, backend=lane),
    "l_ratio": lambda lane: l_ratio(cluster, noise, backend=lane),
    "partition": lambda lane: HierarchicalPartitioner(refine_backend=lane).partition(
        CorrelationAwareGraph(num_vertices=12, edges=edges)),
    "column": column,
    "circuit": lambda lane: PINGCircuit(n_excitatory=8, n_inhibitory=2, backend=lane).step(0.1),
}

def raised(call, lane):
    try:
        call(lane)
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return None

print(json.dumps({
    name: {lane: raised(call, lane) for lane in ("python", "go", "mojo")}
    for name, call in CALLS.items()}))
"""


@pytest.fixture(scope="module")
def answers(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Return what every call raised with each language on the host whose libraries refuse."""
    root = tmp_path_factory.mktemp("host")
    paths = [path for language in LIBRARIES.values() for path in language]
    installed = linked_installation(root, real_files=LOADERS, withheld=paths)
    library = root / "refusing.so"
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-x", "c", "-o", str(library), "-"],
        input=_REFUSING.encode(),
        check=True,
        timeout=time_limit(60),
    )
    for path in paths:
        Path(installed / "sc_neurocore" / path).hardlink_to(library)
    return run_in_installation(installed, _CHILD)


@pytest.mark.parametrize("call", CALLS)
def test_python_answers_the_same_call(answers: dict[str, Any], call: str) -> None:
    """Prove that the call is whole, so its refusal can only come from the library."""
    assert answers[call]["python"] is None


@pytest.mark.parametrize(("call", "language"), ROWS, ids=lambda part: part)
def test_the_refusal_of_a_library_reaches_the_caller(
    answers: dict[str, Any], call: str, language: str
) -> None:
    """Raise the status of the library instead of returning the buffers that it left alone."""
    require_processor(language)
    symbol = "py_ping_step_c" if (call, language) == ("circuit", "go") else CALLS[call][0]
    assert answers[call][language] == f"RuntimeError: {symbol} rejected code 1"
