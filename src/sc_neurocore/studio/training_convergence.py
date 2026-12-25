# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio check of a network in training

"""Stop a training run whose network has left the range of finite numbers."""

from __future__ import annotations

from torch.nn import Module

from sc_neurocore.studio.training_refusals import (
    TRAINING_THRESHOLD_DIVERGED,
    TRAINING_WEIGHT_DIVERGED,
    TrainingRefusal,
)


def require_converging_network(network: Module) -> None:
    """Refuse to go on with a network whose weights or thresholds have left their range.

    Spikes are counted, so a network whose weights are all NaN still has a finite loss: it
    counts no spikes at all. A run therefore asks this after every step of the optimiser.

    Parameters
    ----------
    network : Module
        The network in training. A parameter named ``theta`` is a threshold, and one named
        ``_threshold_log`` is the logarithm of a threshold.

    Raises
    ------
    TrainingRefusal
        A parameter is not finite, or a threshold is not finite and above zero.
    """
    for name, parameter in network.named_parameters():
        values = parameter.detach()
        if not bool(values.isfinite().all()):
            raise TrainingRefusal(TRAINING_WEIGHT_DIVERGED)
        if name.endswith("_threshold_log"):
            values = values.exp()
        elif not name.endswith("theta"):
            continue
        if not bool((values.isfinite() & (values > 0.0)).all()):
            raise TrainingRefusal(TRAINING_THRESHOLD_DIVERGED)
