<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Lapicque capture refuses foreign callbacks that wait on its unclaimed monitoring slot and hands each one back
intact. CPython 3.14 accepts `sys.monitoring.register_callback` for any event on a slot nobody has claimed, and
claiming then freeing the slot would have destroyed those callbacks, so the capture reads every single event's
callback before claiming. A slot freed with a global event set now starts clean, because 3.14's `free_tool_id`
clears events.
