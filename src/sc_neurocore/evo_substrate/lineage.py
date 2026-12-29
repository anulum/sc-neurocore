# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evolutionary lineage tracking

"""Record genome ancestry and traverse parent relationships."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Dict, List

from sc_neurocore.evo_substrate.organism import Organism


@dataclass
class LineageRecord:
    """One entry in the ancestry log."""

    genome_id: str
    parent_id: str
    generation: int
    mutation_type: str
    fitness: float = 0.0


class LineageTracker:
    """Tracks ancestry graph for all organisms."""

    def __init__(self) -> None:
        self.records: List[LineageRecord] = []
        self._by_id: Dict[str, List[int]] = {}

    def __setstate__(self, state: dict[str, object]) -> None:
        """Rebuild positions on restore, including histories that indexed only the last birth."""
        self.__dict__.update(state)
        self._by_id = {}
        for index, record in enumerate(self.records):
            self._by_id.setdefault(record.genome_id, []).append(index)

    def record(self, organism: Organism, mutation_type: str = "seed") -> None:
        """Append one ancestry record and index it by genome identifier."""
        fit = organism.fitness.composite if organism.fitness else 0.0
        rec = LineageRecord(
            genome_id=organism.genome.genome_id,
            parent_id=organism.genome.parent_id,
            generation=organism.genome.generation,
            mutation_type=mutation_type,
            fitness=fit,
        )
        self._by_id.setdefault(rec.genome_id, []).append(len(self.records))
        self.records.append(rec)

    def _parents(self, index: int) -> List[int]:
        """Find the latest earlier occurrence of each parent in an older generation."""
        child = self.records[index]
        if not child.parent_id:
            return []
        ids = (
            child.parent_id.split("x") if child.mutation_type == "crossover" else [child.parent_id]
        )
        parents = []
        for genome_id in ids:
            positions = self._by_id.get(genome_id, [])
            for offset in range(bisect_left(positions, index) - 1, -1, -1):
                position = positions[offset]
                if self.records[position].generation < child.generation:
                    parents.append(position)
                    break
        return parents

    def get_ancestors(self, genome_id: str) -> List[LineageRecord]:
        """Trace the last occurrence of a genome through both parental lines.

        Parameters
        ----------
        genome_id : str
            Identifier of the genome vector. Unchanged offspring share it.

        Returns
        -------
        List[LineageRecord]
            The selected record and its recorded ancestors, newest first.
            A shared ancestor appears once. An unknown identifier gives an
            empty list. Each parent is the latest matching record that
            predates the child and belongs to a lower generation.
        """
        pending = self._by_id.get(genome_id, [])[-1:]
        visited: set[int] = set()
        while pending:
            index = pending.pop()
            if index not in visited:
                visited.add(index)
                pending.extend(self._parents(index))
        return [self.records[index] for index in sorted(visited, reverse=True)]

    @property
    def num_records(self) -> int:
        """Return the number of recorded organisms."""
        return len(self.records)


__all__ = ["LineageRecord", "LineageTracker"]
