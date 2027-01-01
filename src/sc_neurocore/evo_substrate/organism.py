# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evolving organism state

"""Define the mutable state carried by one evolving organism."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional

from sc_neurocore.evo_substrate.genome import Genome

if TYPE_CHECKING:
    from sc_neurocore.evo_substrate.fitness import FitnessResult
    from sc_neurocore.evo_substrate.safety import RuntimeFaultCheck


@dataclass
class Organism:
    """One evolving SC organism.

    Attributes
    ----------
    genome : Genome
        Its parameters.
    fitness : Optional[FitnessResult], default=None
        Its latest evaluation.
    alive : bool, default=True
        Whether it takes part in selection.
    tile_id : Optional[int], default=None
        FPGA tile that it is deployed on.
    birth_generation : int, default=0
        Generation in which it was born.
    lifespan_steps : int, default=0
        Evaluations that it has lived through.
    runtime_fault_checks : List[RuntimeFaultCheck], default=field(default_factory=list)
        Decisions of the runtime fault checks, the oldest first.
    """

    genome: Genome
    fitness: Optional[FitnessResult] = None
    alive: bool = True
    tile_id: Optional[int] = None
    birth_generation: int = 0
    lifespan_steps: int = 0
    runtime_fault_checks: List[RuntimeFaultCheck] = field(default_factory=list)


__all__ = ["Organism"]
