# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Curriculum learning scheduler for SNN training

"""Start a training with easy rasters and make them harder from epoch to epoch.

The schedule changes three things along a straight line during the first epochs: the length of the
raster, the number of spikes and the noise. The idea is that of Bengio et al.: Curriculum learning,
ICML 2009.
"""

from __future__ import annotations

from typing import Any

from dataclasses import dataclass

import numpy as np

from .spike_augment import scale_rate


@dataclass
class SpikeCurriculum:
    """Length, spike rate and noise of the rasters of each epoch.

    Attributes
    ----------
    total_epochs : int
        Epochs of the training.
    start_timesteps : int, default=10
        Steps of a raster in the first epoch.
    end_timesteps : int, default=100
        Steps of a raster after the warm-up.
    start_rate_scale : float, default=2.0
        Factor for the number of spikes in the first epoch.
    end_rate_scale : float, default=1.0
        Factor for the number of spikes after the warm-up.
    start_noise : float, default=0.0
        Probability of a noise spike for each neuron and step in the first epoch.
    end_noise : float, default=0.05
        The same probability after the warm-up.
    warmup_fraction : float, default=0.3
        Share of the epochs in which the values move from the start to the end.
    """

    total_epochs: int
    start_timesteps: int = 10
    end_timesteps: int = 100
    start_rate_scale: float = 2.0
    end_rate_scale: float = 1.0
    start_noise: float = 0.0
    end_noise: float = 0.05
    warmup_fraction: float = 0.3

    def _progress(self, epoch: int) -> float:
        """Compute curriculum progress in [0, 1]."""
        warmup_end = int(self.total_epochs * self.warmup_fraction)
        if warmup_end <= 0:
            return 1.0
        return min(1.0, epoch / warmup_end)

    def timesteps(self, epoch: int) -> int:
        """Return the number of steps of a raster.

        Parameters
        ----------
        epoch : int
            Number of the epoch, from 0.

        Returns
        -------
        int
            Steps, rounded down.
        """
        p = self._progress(epoch)
        return int(self.start_timesteps + p * (self.end_timesteps - self.start_timesteps))

    def rate_scale(self, epoch: int) -> float:
        """Return the factor for the number of spikes.

        Parameters
        ----------
        epoch : int
            Number of the epoch, from 0.

        Returns
        -------
        float
            Factor; 1 leaves the raster as it is.
        """
        p = self._progress(epoch)
        return self.start_rate_scale + p * (self.end_rate_scale - self.start_rate_scale)

    def noise_rate(self, epoch: int) -> float:
        """Return the probability of a noise spike.

        Parameters
        ----------
        epoch : int
            Number of the epoch, from 0.

        Returns
        -------
        float
            Probability for each neuron and step.
        """
        p = self._progress(epoch)
        return self.start_noise + p * (self.end_noise - self.start_noise)

    def apply_to_spikes(
        self, spikes: np.ndarray[Any, Any], epoch: int, seed: int = 0
    ) -> np.ndarray[Any, Any]:
        """Return a raster as the given epoch wants it.

        Parameters
        ----------
        spikes : np.ndarray[Any, Any]
            Raster of zeros and ones, of shape ``(steps, neurons)``.
        epoch : int
            Number of the epoch, from 0.
        seed : int, default=0
            Seed of the random draws. Give every sample of every epoch another one, or all of them
            receive their noise in the same places.

        Returns
        -------
        np.ndarray[Any, Any]
            Raster of the scheduled length, cut or filled up with silence, of the same type.
        """
        rng = np.random.RandomState(seed)
        T_target = self.timesteps(epoch)
        T_actual = spikes.shape[0]

        # Truncate or pad to scheduled length
        if T_actual > T_target:
            out = spikes[:T_target].copy()
        elif T_actual < T_target:
            pad = np.zeros((T_target - T_actual, spikes.shape[1]), dtype=spikes.dtype)
            out = np.concatenate([spikes, pad], axis=0)
        else:
            out = spikes.copy()

        out = out.astype(np.float64)

        out = scale_rate(out, self.rate_scale(epoch), rng)

        # Add noise
        noise = self.noise_rate(epoch)
        if noise > 0:
            noise_spikes = np.asarray(rng.random(out.shape) < noise, dtype=np.float64)
            out = np.clip(out + noise_spikes, 0, 1)

        return out.astype(spikes.dtype)

    def schedule_summary(self) -> str:
        """Describe the schedule as a table.

        Returns
        -------
        str
            One line for every tenth of the epochs, and one for the end.
        """
        lines = ["Epoch | T    | Rate Scale | Noise"]
        lines.append("-" * 40)
        for e in range(0, self.total_epochs, max(1, self.total_epochs // 10)):
            lines.append(
                f"{e:5d} | {self.timesteps(e):4d} | {self.rate_scale(e):10.2f} | {self.noise_rate(e):.4f}"
            )
        lines.append(
            f"{self.total_epochs:5d} | {self.timesteps(self.total_epochs):4d} | "
            f"{self.rate_scale(self.total_epochs):10.2f} | {self.noise_rate(self.total_epochs):.4f}"
        )
        return "\n".join(lines)
