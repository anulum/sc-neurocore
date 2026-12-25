# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Proven simulation spike windows

"""Track what a monitor actually captured during completed network runs."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class SpikeCapture:
    """Describe one contiguous captured interval and its slice of monitor events."""

    start_step: int
    stop_step: int
    event_start: int
    event_stop: int
    dt_seconds: float
    channels: int
    network_seed: int
    mpi_rank: int | None
    source_revision: int

    def extend(self, following: SpikeCapture) -> SpikeCapture:
        """Include the next capture only when its whole source timeline is contiguous."""
        if (
            self.source_revision == following.source_revision
            and self.stop_step == following.start_step
            and self.event_stop == following.event_start
            and self.dt_seconds == following.dt_seconds
            and self.channels == following.channels
            and self.network_seed == following.network_seed
            and self.mpi_rank == following.mpi_rank
        ):
            return replace(following, start_step=self.start_step, event_start=self.event_start)
        return following
