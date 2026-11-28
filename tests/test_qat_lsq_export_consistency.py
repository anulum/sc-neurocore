# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Numerical boundaries and bounded memory

"""Compare forward LSQ values with exported integer codes and effective steps."""

from __future__ import annotations
import pytest
import torch
from sc_neurocore.qat.lsq import LSQQuantizer, LSQLinear


@pytest.mark.parametrize("value", [-0.5, 0.0, 1e-12, 0.25])
def test_export_uses_the_same_positive_step_as_forward(value: float) -> None:
    """Learned steps below the floor cannot flip or rescale exported weights."""
    q = LSQQuantizer(4)
    x = torch.tensor([-0.4, 0.0, 0.8])
    q(x)
    with torch.no_grad():
        q.step.fill_(value)
    expected = q(x)
    codes, step = q.integer_weights(x)
    assert not step.requires_grad and bool(torch.all(step > 0))
    torch.testing.assert_close(codes * step, expected)


def test_per_channel_export_preserves_native_step_shape() -> None:
    """Channel steps stay one-dimensional and reconstruct the broadcast forward result."""
    q = LSQQuantizer(4, per_channel=True, ch_axis=1, num_channels=3)
    x = torch.tensor([[-0.1, 0.2, 0.3], [0.4, -0.5, 0.6]])
    q(x)
    with torch.no_grad():
        q.step.copy_(torch.tensor([-0.1, 1e-12, 0.2]))
    codes, step = q.integer_weights(x)
    assert step.shape == (3,)
    torch.testing.assert_close(codes * step.reshape(1, 3), q(x))


def test_linear_export_without_bias_retains_forward_contract() -> None:
    """A bias-free scalar-step linear layer still exports usable codes and scale."""
    layer = LSQLinear(2, 3, per_channel=False, bias=False)
    layer(torch.ones(1, 2))
    exported = layer.export_quantized()
    assert "bias" not in exported
    assert exported["weight_int"].shape == (3, 2)
