# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Zenith hybrid ResNet demonstration

"""Train a small hybrid network with a Torch BCM plasticity layer, then save and reload a Rust layer.

A convolutional front end produces ten output probabilities. Thresholds turn them into pre- and
post-synaptic spike vectors, which drive a Torch Bienenstock-Cooper-Munro (BCM) plasticity layer
inside PyTorch autograd. The network is trained for three Adam steps on one random image, with the
plain sum of the outputs as the loss. A Rust-backend BCM layer is then stepped once, its state is
saved to a file and loaded into a second Rust layer, and the reloaded weights are compared with the
saved ones.

Run it with ``python examples/zenith_hybrid_resnet.py [OUTPUT_DIRECTORY]``. The state file is
written into ``OUTPUT_DIRECTORY``, or into a temporary directory that is removed afterwards.
"""

from __future__ import annotations

import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from sc_neurocore._native.learning_bridge import RULE_BCM, set_deterministic_mode
from sc_neurocore.plasticity import create_plasticity_layer

#: Number of output classes and plastic synapses.
NUM_CLASSES = 10
#: Integration step passed to both plasticity layers, in milliseconds.
STEP_MS = 0.5
#: Name of the saved Rust layer state file.
STATE_FILE_NAME = "bcm_deployment.scal"


class HybridResNet(nn.Module):
    """Convolutional front end followed by a Torch BCM plasticity layer.

    Parameters
    ----------
    num_classes : int, default=NUM_CLASSES
        Number of output probabilities and plastic synapses.
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16 * 112 * 112, 512),
            nn.ReLU(),
        )
        self.bcm_plasticity = create_plasticity_layer(
            count=num_classes,
            rule_type=RULE_BCM,
            backend="torch",
            autograd=True,
            param_a=0.05,
            param_b=20.0,
        )
        self.projection = nn.Linear(512, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(
        self, x: torch.Tensor, global_reward: torch.Tensor | None = None, dt: float = 1.0
    ) -> torch.Tensor:
        """Return the output probabilities scaled by the plastic weights.

        Parameters
        ----------
        x : torch.Tensor
            Image batch of shape ``(1, 3, 224, 224)``.
        global_reward : torch.Tensor, optional
            Per-synapse reward. BCM does not use it; zeros are passed when it is omitted.
        dt : float, default=1.0
            Plasticity integration step in milliseconds.

        Returns
        -------
        torch.Tensor
            The ``num_classes`` output probabilities multiplied by the BCM weights.
        """
        spike_probs: torch.Tensor = self.sigmoid(self.projection(self.backbone(x)))
        pre_spikes = (spike_probs > 0.5).squeeze(0)
        post_spikes = (spike_probs > 0.8).squeeze(0)
        if global_reward is None:
            # One reward per synapse, shaped like the squeezed spike vectors.
            global_reward = torch.zeros(pre_spikes.shape, dtype=spike_probs.dtype)
        weights: torch.Tensor = self.bcm_plasticity(
            pre_spikes, post_spikes, rewards=global_reward, dt=dt
        )
        return weights * spike_probs


def train(model: HybridResNet, steps: int = 3) -> list[float]:
    """Train the hybrid network on one random image with the output sum as the loss.

    Parameters
    ----------
    model : HybridResNet
        The network to train in place.
    steps : int, default=3
        Number of Adam steps.

    Returns
    -------
    list of float
        The loss before each step.
    """
    batch_x = torch.randn(1, 3, 224, 224)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    losses: list[float] = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = model(batch_x, dt=STEP_MS).sum()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


def save_and_reload_rust_layer(
    out_dir: Path,
) -> tuple[Path, np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Step a Rust BCM layer once, save its state and load it into a fresh Rust layer.

    Parameters
    ----------
    out_dir : Path
        Existing directory that receives the state file.

    Returns
    -------
    tuple of (Path, numpy.ndarray, numpy.ndarray)
        The state file, the saved layer's weights and the reloaded layer's weights.

    Raises
    ------
    OSError
        If the state file cannot be written or read.
    """
    layer = create_plasticity_layer(count=NUM_CLASSES, rule_type=RULE_BCM, backend="rust")
    layer.step(
        pre_spikes=[True] * NUM_CLASSES,
        post_spikes=[True] * NUM_CLASSES,
        rewards=[0.1] * NUM_CLASSES,
        dt=STEP_MS,
    )
    state_file = out_dir / STATE_FILE_NAME
    layer.save(str(state_file))
    reloaded = create_plasticity_layer(count=NUM_CLASSES, rule_type=RULE_BCM, backend="rust")
    reloaded.load(str(state_file))
    return state_file, layer.get_weights(), reloaded.get_weights()


RoundTrip = Callable[[Path], tuple[Path, np.ndarray[Any, Any], np.ndarray[Any, Any]]]


def main(out_dir: Path, *, round_trip: RoundTrip | None = None) -> int:
    """Run the demonstration and print its results.

    Parameters
    ----------
    out_dir : Path
        Existing directory that receives the Rust layer state file.
    round_trip : callable, optional
        Saves and reloads the Rust layer; :func:`save_and_reload_rust_layer` when omitted.

    Returns
    -------
    int
        ``0`` when the reloaded weights equal the saved ones, ``1`` otherwise.
    """
    set_deterministic_mode(seed=1337)
    print("Training the hybrid network through PyTorch autograd...")
    for step, loss in enumerate(train(HybridResNet()), start=1):
        print(f"  Step {step}: loss = {loss:.4f}")
    state_file, saved, reloaded = (round_trip or save_and_reload_rust_layer)(out_dir)
    print(f"Saved the Rust BCM layer state to {state_file}.")
    if np.array_equal(saved, reloaded):
        print(f"Reloaded weights equal the saved weights (shape {reloaded.shape}).")
        return 0
    print("Reloaded weights differ from the saved weights.")
    return 1


def cli(argv: Sequence[str]) -> int:
    """Run :func:`main` from command-line arguments.

    Parameters
    ----------
    argv : sequence of str
        Arguments after the script name: an optional output directory for the state file.

    Returns
    -------
    int
        The exit code of :func:`main`.
    """
    if argv:
        return main(Path(argv[0]))
    with tempfile.TemporaryDirectory(prefix="zenith_hybrid_resnet_") as directory:
        return main(Path(directory))


if __name__ == "__main__":
    sys.exit(cli(sys.argv[1:]))
