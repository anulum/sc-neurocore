# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evolutionary lineage workflow tests

"""Evolutionary lineage workflow tests."""

from __future__ import annotations

import pickle

from sc_neurocore.evo_substrate.genome import Genome
from sc_neurocore.evo_substrate.lineage import LineageRecord
from sc_neurocore.evo_substrate.replication import ReplicationEngine
from sc_neurocore.evo_substrate.variation import MutationConfig, MutationEngine


class TestLineage:
    """Trace births recorded by the public replication engine."""

    def test_lineage_recorded_on_seed(self) -> None:
        """The seed has no parent and a missing genome has no history."""
        re = ReplicationEngine()
        seed = re.seed(Genome())
        assert re.lineage.num_records == 1
        assert re.lineage.get_ancestors(seed.genome.genome_id) == [
            LineageRecord(seed.genome.genome_id, "", 0, "seed")
        ]
        assert re.lineage.get_ancestors("absent") == []

    def test_lineage_recorded_on_replicate(self) -> None:
        """An accepted mutation appends a birth without replacing its parent."""
        re = ReplicationEngine()
        parent = re.seed(Genome())
        child = re.replicate(parent)
        assert child is not None
        assert re.lineage.num_records == 2
        assert re.lineage.records[1].parent_id == parent.genome.genome_id
        assert re.lineage.records[1].genome_id == child.genome.genome_id

    def test_get_ancestors(self) -> None:
        """Later records of a parent cannot redirect an existing child's ancestry."""
        re = ReplicationEngine(industrial_mode=False)
        parent = re.seed(Genome())
        child = re.replicate(parent)
        assert child is not None
        assert child.genome.genome_id != parent.genome.genome_id
        re.seed(Genome())
        chain = re.lineage.get_ancestors(child.genome.genome_id)
        assert len(chain) == 2
        assert chain[0] is re.lineage.records[1]
        assert chain[1] is re.lineage.records[0]

    def test_same_vector_in_successive_generations(self) -> None:
        """Unchanged offspring retain each generation and skip an identical sibling."""
        config = MutationConfig(
            point_rate=0.0, structural_rate=0.0, duplication_rate=0.0, swap_rate=0.0
        )
        engine = ReplicationEngine(mutation_engine=MutationEngine(config, rng_seed=7))
        seed = engine.seed(Genome())
        sister = engine.replicate(seed)
        parent = engine.replicate(seed)
        assert sister is not None and parent is not None
        child = engine.replicate(parent)
        assert child is not None
        key = seed.genome.genome_id
        assert [record.genome_id for record in engine.lineage.records] == [key] * 4
        chain = engine.lineage.get_ancestors(key)
        assert chain == [
            LineageRecord(key, key, 2, "point"),
            LineageRecord(key, key, 1, "point"),
            LineageRecord(key, "", 0, "seed"),
        ]
        assert chain[1] is engine.lineage.records[2]

        restored = pickle.loads(pickle.dumps(engine))
        assert isinstance(restored, ReplicationEngine)
        assert restored.lineage.get_ancestors(key) == chain
        descendant = restored.replicate(restored.population[-1])
        assert descendant is not None
        assert [r.generation for r in restored.lineage.get_ancestors(key)] == [3, 2, 1, 0]
        assert engine.lineage.num_records == 4

    def test_crossover_shares_one_ancestor(self) -> None:
        """Follow both branches of a crossover and return their common seed once."""
        engine = ReplicationEngine(industrial_mode=False)
        seed = engine.seed(Genome())
        left = engine.replicate(seed)
        right = engine.replicate(seed)
        assert left is not None and right is not None
        assert left.genome.genome_id != right.genome.genome_id
        child = engine.replicate_crossover(left, right)
        assert child is not None
        chain = engine.lineage.get_ancestors(child.genome.genome_id)
        assert chain[0].parent_id == f"{left.genome.genome_id}x{right.genome.genome_id}"
        assert [record.genome_id for record in chain] == [
            item.genome.genome_id for item in (child, right, left, seed)
        ]
        assert [record.generation for record in chain] == [2, 1, 1, 0]

    def test_unrecorded_parent(self) -> None:
        """A parent from another population has no local record to follow."""
        parent = ReplicationEngine().seed(Genome())
        engine = ReplicationEngine()
        child = engine.replicate(parent)
        assert child is not None
        assert engine.lineage.get_ancestors(child.genome.genome_id) == [
            LineageRecord(child.genome.genome_id, parent.genome.genome_id, 1, "point")
        ]
