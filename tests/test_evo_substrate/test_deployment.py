# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evolutionary FPGA tile deployment tests

"""Evolutionary FPGA tile deployment tests."""

from __future__ import annotations

import pytest

from sc_neurocore.evo_substrate.deployment import TileDeploymentTracker
from sc_neurocore.evo_substrate.genome import Genome
from sc_neurocore.evo_substrate.organism import Organism


class TestTileDeployment:
    """The map of organisms on FPGA tiles."""

    def test_deploy(self) -> None:
        """A deployed organism knows its tile."""
        tracker = TileDeploymentTracker(num_tiles=4)
        g = Genome()
        g.compute_id()
        org = Organism(genome=g)
        alloc = tracker.deploy(org, 0)
        assert alloc.deployed
        assert org.tile_id == 0

    def test_free_tiles(self) -> None:
        """An occupied tile is not free."""
        tracker = TileDeploymentTracker(num_tiles=4)
        assert len(tracker.free_tiles) == 4
        g = Genome()
        g.compute_id()
        tracker.deploy(Organism(genome=g), 1)
        assert len(tracker.free_tiles) == 3

    def test_evict(self) -> None:
        """An evicted tile is free again."""
        tracker = TileDeploymentTracker(num_tiles=4)
        g = Genome()
        g.compute_id()
        tracker.deploy(Organism(genome=g), 0)
        tracker.evict(0)
        assert 0 in tracker.free_tiles

    def test_utilisation(self) -> None:
        """One tile of four is a quarter."""
        tracker = TileDeploymentTracker(num_tiles=4)
        g = Genome()
        g.compute_id()
        tracker.deploy(Organism(genome=g), 0)
        assert tracker.utilisation == 0.25

    def test_an_organism_works_on_one_tile(self) -> None:
        """A move frees the former tile, unless another organism took it over."""
        tracker = TileDeploymentTracker(num_tiles=3)
        mover, other = Organism(Genome(genome_id="mover")), Organism(Genome(genome_id="other"))
        tracker.deploy(mover, 0)
        tracker.deploy(mover, 1)
        assert tracker.free_tiles == [0, 2]
        tracker.deploy(other, 1)
        tracker.deploy(mover, 2)
        assert tracker.free_tiles == [0]

    def test_a_tile_that_does_not_exist_is_refused(self) -> None:
        """An unknown tile would make the board larger than it is."""
        tracker = TileDeploymentTracker(num_tiles=1)
        with pytest.raises(ValueError, match="tile 1 is not one of the 1 tiles"):
            tracker.deploy(Organism(Genome()), 1)
        with pytest.raises(ValueError, match="tile -1 is not one"):
            tracker.evict(-1)
        assert tracker.free_tiles == [0]
