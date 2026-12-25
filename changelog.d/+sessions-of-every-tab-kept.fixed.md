<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
Saved sessions of one browser no longer overwrite each other. Before, each tab wrote the whole list as it had read it
when it was opened: a save or a deletion in one tab dropped what another tab had saved since, and brought back what it
had deleted. Every session now has an entry of its own, the tabs follow each other, and two sessions saved under one
name at the same moment are both kept. A stored session that cannot be read stays in the browser until you remove it;
before, the next save discarded it without a word. Sessions of 4.3.0 are taken over when Studio is opened; 4.3.0 does
not show sessions saved by this version. After the update, load every page again that is still open from 4.3.0: such a
page writes the former list, and a session it saves can be lost.
