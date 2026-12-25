# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Refusals of evidence records

"""Mark deliberate refusals of evidence records that may reach the caller."""

from __future__ import annotations

from sc_neurocore.refusals import AuthoredRefusal

EVIDENCE_OF_JOB_UNUSABLE = (
    "The stored evidence of a selected job is damaged or contradicts a supplied record. "
    "Leave that job out, or run it again."
)
_LONGEST_REASON = 1000


class EvidenceRefusal(AuthoredRefusal):
    """A reason written for the caller why evidence cannot go into a bundle."""


class EvidenceRecordRefused(EvidenceRefusal):
    """A supplied record that cannot go into a bundle, with its place in the request.

    Parameters
    ----------
    reason : str
        Sentence for the caller. A reason that quotes a very long value of the record is
        cut after 1000 characters.
    source : str
        Argument of the bundle writer that holds the record, or an empty string if
        several records contradict each other.
    index : int | None, default=None
        Position of the record in that argument, if it is a list.
    """

    def __init__(self, reason: str, *, source: str, index: int | None = None) -> None:
        if len(reason) > _LONGEST_REASON:
            reason = f"{reason[: _LONGEST_REASON - 1]}…"
        super().__init__(reason)
        self.source = source
        self.index = index
