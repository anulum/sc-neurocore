# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Multimodal spike train fusion

"""Bring the spike trains of several sensors onto one time axis and join them.

A camera, a microphone and a motion sensor record with different time steps. The fusion puts every
spike into the output step in which its own step ends, so spikes of one moment stand in one row.

Modes:
  - concatenate: the channels of all sensors side by side
  - sum: channel n of the output is channel n of all sensors, added and limited to 1
  - attention: like concatenate, each sensor multiplied by its weight in ``attention_weights``
"""

from __future__ import annotations

from dataclasses import dataclass

from typing import Any
import numpy as np


@dataclass
class ModalityConfig:
    """One sensor.

    Attributes
    ----------
    name : str
        Key of the sensor in the dictionary of spike trains.
    n_channels : int
        Number of channels.
    dt_us : float
        Length of a time step of the recording in microseconds.
    max_rate_hz : float, default=1000.0
        Highest rate of the sensor, for information; the fusion does not read it.
    """

    name: str
    n_channels: int
    dt_us: float
    max_rate_hz: float = 1000.0


class MultiModalFusion:
    """Join the spike trains of several sensors on one time axis.

    Parameters
    ----------
    modalities : list[ModalityConfig]
        The sensors, in the order of their channels in the output.
    output_dt_us : float, default=1000.0
        Length of an output step in microseconds.
    mode : str, default='concatenate'
        ``concatenate``, ``sum`` or ``attention``. In the last one every sensor starts with the same
        weight; set ``attention_weights`` to weigh them. Nothing here learns the weights.

    Raises
    ------
    ValueError
        If the mode is unknown, or a time step is not positive and finite.
    """

    def __init__(
        self,
        modalities: list[ModalityConfig],
        output_dt_us: float = 1000.0,
        mode: str = "concatenate",
    ):
        for step in (output_dt_us, *(modality.dt_us for modality in modalities)):
            if not (np.isfinite(step) and step > 0):
                raise ValueError(f"a time step must be positive and finite, not {step}")
        self.modalities = modalities
        self.output_dt_us = output_dt_us
        self.mode = mode

        if mode == "concatenate":
            self.n_output = sum(m.n_channels for m in modalities)
        elif mode == "sum":
            max_ch = max(m.n_channels for m in modalities)
            self.n_output = max_ch
        elif mode == "attention":
            self.n_output = sum(m.n_channels for m in modalities)
            n_mod = len(modalities)
            self.attention_weights = np.ones(n_mod) / n_mod
        else:
            raise ValueError(f"Unknown mode '{mode}'")

    def fuse(
        self, spike_trains: dict[str, np.ndarray[Any, Any]], duration_us: float
    ) -> np.ndarray[Any, Any]:
        """Join the spike trains of the sensors.

        Several steps of a fast sensor that end in one output step give their largest value. A step
        of a slow sensor gives its value once, in the output step in which it ends. A recording that
        is shorter than the duration is followed by silence, a longer one is cut. The values of each
        sensor are then divided by their maximum.

        Parameters
        ----------
        spike_trains : dict[str, np.ndarray[Any, Any]]
            For each sensor a matrix of shape ``(steps, channels)`` with spikes or counts. A sensor
            that is missing stays silent, and so does a negative value.
        duration_us : float
            Length of the output in microseconds, rounded up to whole steps.

        Returns
        -------
        np.ndarray[Any, Any]
            Matrix of shape ``(output steps, output channels)``.

        Raises
        ------
        ValueError
            If a matrix does not have the channels of its sensor, or the mode was changed to an
            unknown one.
        """
        n_output_bins = max(1, int(np.ceil(duration_us / self.output_dt_us)))

        resampled = []
        for mod in self.modalities:
            out = np.zeros((n_output_bins, mod.n_channels), dtype=np.float64)
            resampled.append(out)
            if mod.name not in spike_trains:
                continue

            spikes = spike_trains[mod.name]
            if spikes.ndim != 2 or spikes.shape[1] != mod.n_channels:
                raise ValueError(
                    f"'{mod.name}' needs a matrix with {mod.n_channels} channels, "
                    f"not the shape {spikes.shape}"
                )
            # The tolerance keeps a step that ends exactly at a boundary in the step before it.
            ends = np.arange(1, spikes.shape[0] + 1) * (mod.dt_us / self.output_dt_us)
            target = np.ceil(ends - 1e-6).astype(np.int64) - 1
            inside = (target >= 0) & (target < n_output_bins)
            np.maximum.at(out, target[inside], spikes[inside])

            max_val = out.max(initial=0.0)
            if max_val > 0:
                out /= max_val

        if self.mode == "concatenate":
            return np.concatenate(resampled, axis=1)

        if self.mode == "sum":
            # Pad smaller modalities and combine
            max_ch = self.n_output
            padded = []
            for r in resampled:
                if r.shape[1] < max_ch:
                    pad = np.zeros((r.shape[0], max_ch - r.shape[1]))
                    padded.append(np.concatenate([r, pad], axis=1))
                else:
                    padded.append(r[:, :max_ch])
            return np.clip(sum(padded), 0, 1)

        if self.mode == "attention":
            weighted = []
            for i, r in enumerate(resampled):
                weighted.append(r * self.attention_weights[i])
            return np.concatenate(weighted, axis=1)

        raise ValueError(f"Unknown mode '{self.mode}'")
