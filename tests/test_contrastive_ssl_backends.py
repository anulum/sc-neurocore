# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — dispatch contract of the contrastive SSL lanes

"""The contrastive SSL dispatcher validates like the original and selects lanes honestly."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from sc_neurocore.accel import contrastive_ssl as dispatch
from sc_neurocore.contrastive.ssl import CSDPRule, SpikeContrastiveLoss
from tests.julia_requirement import require_julia
from tests.native_lane_requirement import require_native_lane

RNG = np.random.default_rng(20261123)
VIEW_A = RNG.normal(size=(6, 4))
VIEW_B = RNG.normal(size=(6, 4))
WEIGHTS = RNG.normal(size=(3, 5))
PRE = RNG.random(5)
POST = RNG.random(3)


def test_the_python_lane_is_the_original() -> None:
    """With ``backend="python"`` every kernel returns exactly what the original returns."""
    assert dispatch.infonce_loss(VIEW_A, VIEW_B, temperature=0.3, backend="python") == (
        SpikeContrastiveLoss(0.3).compute(VIEW_A, VIEW_B)
    )
    rule = CSDPRule(lr=0.02, decay=0.004)
    for positive, phase in ((True, rule.positive_update), (False, rule.negative_update)):
        updated = dispatch.csdp_update(
            WEIGHTS, PRE, POST, positive=positive, lr=0.02, decay=0.004, backend="python"
        )
        np.testing.assert_array_equal(updated, phase(WEIGHTS, PRE, POST))
    assert dispatch.goodness(VIEW_A, backend="python") == CSDPRule().goodness(VIEW_A)
    assert dispatch.infonce_loss(VIEW_A[:1], VIEW_B[:1], backend="python") == 0.0


def test_the_automatic_choice_runs_the_original() -> None:
    """``auto`` answers with the bits of the Python original."""
    assert dispatch.auto_backend() == "python"
    assert dispatch.goodness([1.0, -2.0, 0.5]) == 5.25
    assert dispatch.infonce_loss(VIEW_A, VIEW_B) == SpikeContrastiveLoss(0.5).compute(
        VIEW_A, VIEW_B
    )


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            lambda: dispatch.infonce_loss(VIEW_A, VIEW_B, temperature=0.0),
            "temperature must be positive",
        ),
        (lambda: dispatch.infonce_loss(VIEW_A, VIEW_B[:, :3]), "same shape"),
        (lambda: dispatch.infonce_loss(VIEW_A[0], VIEW_B[0]), "view_a must be a 2-D array"),
        (lambda: dispatch.infonce_loss(np.empty((3, 0)), np.empty((3, 0))), "at least one feature"),
        (
            lambda: dispatch.infonce_loss([[np.nan]], [[1.0]]),
            "view_a must contain only finite values",
        ),
        (
            lambda: dispatch.csdp_update(WEIGHTS, PRE, POST, positive=True, lr=-1.0),
            "lr must be non-negative",
        ),
        (
            lambda: dispatch.csdp_update(WEIGHTS, PRE, POST, positive=True, decay=np.inf),
            "decay must be finite",
        ),
        (
            lambda: dispatch.csdp_update(WEIGHTS[:, :4], PRE, POST, positive=True),
            "weights must have shape",
        ),
        (
            lambda: dispatch.csdp_update(WEIGHTS[0], PRE, POST, positive=False),
            "weights must be a 2-D array",
        ),
        (
            lambda: dispatch.csdp_update(WEIGHTS, PRE[None, :], POST, positive=False),
            "pre_spikes must be a 1-D",
        ),
        (lambda: dispatch.goodness([1.0, np.nan]), "activations must contain only finite values"),
        (lambda: dispatch.goodness([1.0], backend=cast(Any, "cuda")), "backend must be one of"),
    ],
)
def test_invalid_inputs_are_refused_before_any_lane_runs(call: Any, message: str) -> None:
    """Every refusal of the original is raised by the dispatcher, whatever lane is chosen."""
    with pytest.raises(ValueError, match=message):
        call()


def test_only_the_lanes_of_these_kernels_exist() -> None:
    """The floor is always there; the engine has no such kernel."""
    assert dispatch.backend_available("python") is True
    assert dispatch.backend_available("rust") is False


@pytest.mark.parametrize("lane", ["julia", "mojo"])
def test_a_lane_takes_every_layout_and_number_type(lane: Any) -> None:
    """Reversed, transposed and integer input gives what Python gives, and stays unchanged."""
    if lane == "julia":
        require_julia()
    require_native_lane(dispatch, lane, subject="contrastive_ssl")
    reversed_view, tall = VIEW_A[:, ::-1], WEIGHTS.T.copy().T
    before = reversed_view.copy()
    assert dispatch.infonce_loss(
        reversed_view, VIEW_B, temperature=0.7, backend=lane
    ) == pytest.approx(
        SpikeContrastiveLoss(0.7).compute(reversed_view, VIEW_B),
        rel=dispatch.LOSS_RTOL[lane],
        abs=0.0,
    )
    np.testing.assert_array_equal(reversed_view, before)
    assert not tall.flags.c_contiguous
    np.testing.assert_allclose(
        dispatch.csdp_update(tall, PRE, POST, positive=False, lr=0.5, decay=0.25, backend=lane),
        CSDPRule(lr=0.5, decay=0.25).negative_update(tall, PRE, POST),
        rtol=1e-12,
        atol=1e-14,
    )
    assert dispatch.goodness(VIEW_A.T, backend=lane) == pytest.approx(
        CSDPRule().goodness(VIEW_A.T), rel=dispatch.GOODNESS_RTOL[lane], abs=0.0
    )
    assert dispatch.goodness([[1, 2], [3, 4]], backend=lane) == 30.0
