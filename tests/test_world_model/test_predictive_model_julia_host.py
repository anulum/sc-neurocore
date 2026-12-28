# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The Kalman filter on hosts without a usable Julia

"""Filter observations on hosts on which the Julia backend of the Kalman filter cannot run."""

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

FILTER = Lane(
    module="world_model.predictive_model",
    loader="world_model._lgssm_backends",
    source="world_model/predictive_model.jl",
    call=(
        "module.KalmanFilter(module.LinearGaussianSSM("
        "A=0.9 * np.eye(2), B=np.zeros((2, 0)), C=np.eye(2), D=np.zeros((2, 0)), "
        "Q=0.1 * np.eye(2), R=0.2 * np.eye(2), mu_0=np.zeros(2), Sigma_0=np.eye(2)"
        ")).filter(rng.normal(size=(5, 2)), backend=backend)"
    ),
    refusal="Julia LGSSM backend requested but juliacall or the predictive-model module is unavailable.",
    libraries=("go/lgssm/liblgssm.so", "mojo/world_model/liblgssm.so"),
)


@pytest.fixture(scope="module")
def interpreters(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Return the interpreters of the hosts."""
    return lane_interpreters(tmp_path_factory.mktemp("interpreters"))


@pytest.mark.parametrize("host", [*HOSTS_WITHOUT_JULIA, HOST_WITH_A_BROKEN_SOURCE])
def test_the_filter_refuses_a_julia_that_cannot_run(
    interpreters: dict[str, Path], tmp_path: Path, host: str
) -> None:
    """The caller reads the refusal of the filter, and the automatic choice goes on in Python."""
    assert_absent(report_on_host(host, interpreters, tmp_path, FILTER), FILTER)
