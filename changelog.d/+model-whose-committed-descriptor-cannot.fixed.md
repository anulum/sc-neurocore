<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A model whose committed descriptor cannot be read or parsed is again charged on the request's default clock
instead of the macro step its schema declares. Keeping one damaged descriptor to its own catalogue row had let the
identity registry resolve that class's schema profile, so its declared macro step decided the run budget, which a
damaged descriptor must never do. The macro step is now refused for a class the registry names as having an
unreadable descriptor; a descriptor that parses but declares invalid values keeps its macro-step charge.
