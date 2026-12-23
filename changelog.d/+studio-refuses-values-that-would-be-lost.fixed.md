<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio: a project no longer loses a value on the way without a word. A stored number beyond the range
of a float, such as `1e400`, was opened and exported as an empty field, and an import kept the empty
field. A state nested more than 253 levels deep was saved and could never be opened again; one with
text that is not valid Unicode answered with an internal error. Saving, importing, opening,
exporting and forking such a project is now refused with HTTP 422 `workspace_value_not_portable`,
which names the place of the value. The stored revision and the revisions beside it stay as they are.
