# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The partitioner on hosts without a usable Julia

"""Partition a graph on hosts on which the Julia refinement cannot run."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.julia_lane_hosts import (
    HOST_WITH_A_BROKEN_SOURCE,
    HOSTS_WITHOUT_JULIA,
    Lane,
    assert_absent,
    lane_interpreters,
    report_on_host,
)

PARTITIONER = Lane(
    module="chiplet",
    loader="chiplet.hierarchical_backend_runtime",
    source="chiplet/kl_refine.jl",
    call=(
        "module.HierarchicalPartitioner(num_partitions=2, refine_backend=backend).partition("
        "module.CorrelationAwareGraph(num_vertices=12, edges=["
        "module.CorrelationEdge(u=v, v=(v + step) % 12, conn_weight=1.0, scc_weight=0.1 * step) "
        "for v in range(12) for step in (1, 5)]))"
    ),
    refusal="Julia KL refine requested but juliacall and the maintained module are unavailable; install juliacall.",
)


@pytest.fixture(scope="module")
def interpreters(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Return the interpreters of the hosts."""
    return lane_interpreters(tmp_path_factory.mktemp("interpreters"))


@pytest.mark.parametrize("host", [*HOSTS_WITHOUT_JULIA, HOST_WITH_A_BROKEN_SOURCE])
def test_the_partitioner_refuses_a_julia_that_cannot_run(
    interpreters: dict[str, Path], tmp_path: Path, host: str
) -> None:
    """The caller reads the refusal of the partitioner, and the automatic choice goes on in Python."""
    assert_absent(report_on_host(host, interpreters, tmp_path, PARTITIONER), PARTITIONER)
