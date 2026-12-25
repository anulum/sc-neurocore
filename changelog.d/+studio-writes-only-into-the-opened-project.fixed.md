<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A request that was made for a deleted project is no longer applied to another project that has its name now. Both begin
at revision 1, so a save, a comment, a deletion, a branch or an attached recording from an open view of the first
project went into the second one, and a copy, an export or an evidence bundle took the content of the second one. The
answers about a project now carry a `project_id`; a request that states it is refused with HTTP 409 and
`workspace_replaced` when the name holds another project. Requests without it are judged by the revision number as
before. Projects saved by earlier releases have a `project_id` too, and their files stay unchanged. The list of deleted
projects now names the `project_id`, the revision and the time of the last save, which tell two projects of one name
apart, and is sorted by the time of the deletion instead of by name.
