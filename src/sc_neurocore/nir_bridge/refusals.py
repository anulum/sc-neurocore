# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — refusals of the NIR bridge, written for the caller

"""Refusal of a NIR graph or network, with a text that names the caller's own input."""

from __future__ import annotations

from sc_neurocore.refusals import AuthoredRefusal


class NirRefusal(AuthoredRefusal):
    """A graph, a node or a connection that the bridge cannot take.

    It is a ``ValueError``, as the faults it replaces were.
    """


class UnsupportedNirNode(NirRefusal, NotImplementedError):
    """A node whose type the bridge has no model for.

    It is a ``NotImplementedError`` as well, for callers that wait for one.
    """
