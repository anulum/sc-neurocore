# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Models that a test adds to the catalogue of an installation

"""Models that a test adds to the catalogue of an installation.

:func:`tests.network_added_models_installation.added_models_installation` copies the file into the
model folder of a real installation, beside the catalogue's own files, as somebody does who adds a
model to their copy of the package. It must therefore import nothing of the tests.
"""

from __future__ import annotations


class CazellesMap:
    """The bursting map of Cazelles, Courbage and Rabinovich (2001) with its one state in ``v``.

    The engine builds a neuron of the same name: the same four branches with the parameters of the
    paper's figure 1, starting at 0.1, and a step that would leave the interval from 0 to 1 changes
    nothing. The map fires without any input.
    """

    def __init__(self) -> None:
        self.v = 0.1

    def step(self, current: float) -> int:
        """Advance the map once; return 1 where it falls back below 0.4.

        Parameters
        ----------
        current : float
            What is added to the value of the branch.

        Returns
        -------
        int
            1 on the return to the slow branch, else 0.
        """
        before = self.v
        if before < 0.4:
            after = 1.05 * before
        elif before < 0.6:
            after = 1.5 - 1.25 * before
        elif before < 0.7:
            after = -0.9 + 1.5 * before
        else:
            after = 1.4 - before
        after += current
        if not 0.0 <= after <= 1.0:
            return 0
        self.v = after
        return int(before >= 0.4 and after < 0.4)


class SlottedNeuron:
    """A model without an instance dictionary, with one slot that it does not fill.

    It allows weak references, for which Python keeps a slot of its own.
    """

    __slots__ = ("__weakref__", "spare", "v", "v_rest")

    def __init__(self) -> None:
        self.v = 0.0
        self.v_rest = -65.0

    def step(self, current: float) -> int:
        """Take one input and stay where it is.

        Parameters
        ----------
        current : float
            Not used.

        Returns
        -------
        int
            Always 0.
        """
        return 0


class BatchOnlyNeuron:
    """A model that computes whole traces and has no single step."""

    def __init__(self) -> None:
        self.v = 0.0


class NeedsThreshold:
    """A model that cannot be built without an argument.

    Parameters
    ----------
    threshold : float
        Where the model fires.
    """

    def __init__(self, threshold: float) -> None:
        self.v = 0.0
        self.threshold = threshold

    def step(self, current: float) -> int:
        """Fire where the input reaches the threshold.

        Parameters
        ----------
        current : float
            Input of the step.

        Returns
        -------
        int
            1 on a spike, else 0.
        """
        return int(current >= self.threshold)


__all__ = ["BatchOnlyNeuron", "CazellesMap", "NeedsThreshold", "SlottedNeuron"]
