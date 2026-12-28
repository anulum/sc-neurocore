<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio keeps unreadable states in the revision history and leaves their digest empty. This saves memory when a state
is nested too deeply. If the conversion of an old project was interrupted, Studio now checks both copies before making
the first revision current. Both files stay in place if the check fails.
