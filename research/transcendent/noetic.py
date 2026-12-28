# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Shifts of meaning between signs through learnt associations

"""Signs whose meaning moves along associations between words."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class Sign:
    """Hold the three sides of a sign after Peirce.

    Parameters
    ----------
    signifier : str
        Word or image that stands for something.
    signified : str
        What it stands for.
    interpretant : str
        Context in which it is understood.
    """

    signifier: str  # Word/Image
    signified: str  # Concept
    interpretant: str  # Context/Meaning


class SemioticTriad:
    """Keep associations between words and move signs along them."""

    def __init__(self):
        # Knowledge Graph / Ontology
        self.associations: Dict[str, List[str]] = {}

    def learn_association(self, concept: str, related: str):
        """Add a word to the associations of another one.

        Parameters
        ----------
        concept : str
            Word from which the association leads.
        related : str
            Word to which it leads. The way back has to be learnt by itself.
        """
        if concept not in self.associations:
            self.associations[concept] = []
        self.associations[concept].append(related)

    def interpret(self, sign: Sign) -> Sign:
        """Move a sign along the first association of its context.

        Parameters
        ----------
        sign : Sign
            Sign to interpret.

        Returns
        -------
        Sign
            A sign in which the context stands for its first association and the old meaning is the
            context, or the same sign when nothing is associated with its context.
        """
        # Look up associations for the interpretant
        context = sign.interpretant
        if context in self.associations:
            # Shift meaning (Metaphor)
            new_concept = self.associations[context][0]  # Simple selection
            return Sign(signifier=context, signified=new_concept, interpretant=sign.signified)
        return sign

    def metaphor_distance(self, start: str, end: str, depth=5) -> int:
        """Count the associations between two words.

        Parameters
        ----------
        start : str
            Word at which the way begins.
        end : str
            Word at which it ends.
        depth : int
            Longest way that is looked for.

        Returns
        -------
        int
            Length of the shortest way, or -1 when there is none within ``depth``.
        """
        # BFS
        frontier = [(start, 0)]
        visited = set()
        while frontier:
            curr, dist = frontier.pop(0)
            if curr == end:
                return dist
            if dist >= depth:
                continue

            if curr in self.associations:
                for neighbor in self.associations[curr]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        frontier.append((neighbor, dist + 1))
        return -1
