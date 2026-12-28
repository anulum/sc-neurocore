# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestAllBackendsParityViaDispatcher from former test_hierarchical_partitioner_backends.py

"""Focused suite: TestAllBackendsParityViaDispatcher from former test_hierarchical_partitioner_backends.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.chiplet import HierarchicalPartitioner
from tests.engine_requirement import require_engine
from tests.julia_requirement import require_julia
from tests.test_chiplet.hierarchical_partitioner_support import build_graph as _build_graph

ACCEL = Path(__file__).resolve().parents[2] / "src" / "sc_neurocore" / "accel"


def _require(backend: str) -> None:
    """Skip a backend whose package or library is not on this host.

    Parameters
    ----------
    backend : str
        ``rust``, ``julia``, ``go`` or ``mojo``.
    """
    if backend == "rust":
        require_engine()
    elif backend == "julia":
        require_julia()
    elif not (ACCEL / backend / "partition" / "libpartition.so").is_file():
        pytest.skip(f"{backend}: libpartition.so not built")


class TestAllBackendsParityViaDispatcher:
    """Backend parity through the refine dispatcher.

    Every wired backend (rust/julia/go/mojo) must produce the
    SAME vertex→partition mapping as the Python reference when
    invoked via `HierarchicalPartitioner(refine_backend=...)`.

    These tests exercise the production path (the dispatcher
    invocation), not the bench harness's direct ctypes/juliacall
    calls. They are the load-bearing verification that the wiring
    actually works for callers.
    """

    @pytest.mark.parametrize("backend", ["rust", "julia", "go", "mojo"])
    def test_dispatcher_backend_matches_python(self, backend: str) -> None:
        """A backend chosen through the dispatcher assigns every vertex as the Python reference does."""
        _require(backend)
        g = _build_graph(100, avg_degree=8, seed=42)
        hp_py = HierarchicalPartitioner(num_partitions=4, kl_iterations=3, refine_backend="python")
        hp_x = HierarchicalPartitioner(num_partitions=4, kl_iterations=3, refine_backend=backend)
        parts_py, _ = hp_py.partition(g)
        parts_x, _ = hp_x.partition(g)
        pm_py = {v: i for i, p in enumerate(parts_py) for v in p}
        pm_x = {v: i for i, p in enumerate(parts_x) for v in p}
        assert pm_py == pm_x, (
            f"{backend} dispatcher disagrees with Python on "
            f"{sum(1 for v in pm_py if pm_py[v] != pm_x.get(v))} vertex assignments"
        )
        # The loaded kernel answers the next call too.
        assert hp_x.partition(g)[0] == parts_x
