<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

One damaged or unreadable committed model descriptor no longer takes down Studio's whole model catalogue. The
catalogue promises that a model whose metadata cannot be read is listed as invalid, never dropped, but the row
built for such a model consulted the identity registry, which read every descriptor again and raised on the same
file, so ``GET /api/models`` and the facet census answered 500. The identity registry now keeps an unreadable
descriptor to its own class, which keeps the identity its code gives with its descriptor gate open and is named by
the new ``unreadable_descriptors()``, and the invalid row is built without consulting the registry at all.
