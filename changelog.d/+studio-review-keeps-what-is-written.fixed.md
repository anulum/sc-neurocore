<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The **Review** view keeps a comment that is not sent yet while you look at another view, another revision or another
project, and shows it again on the revision that it was written for. It used to be lost with the first change of view.
The view now says what became of a comment: saved, refused with the reason of the service, or unknown because no answer
came. In the last case you can send it again as it is, and it is stored only once. A changed one waits until the
discussion was read again.
A comment is about the state that you have open. If the file of the revision was changed by hand meanwhile, the comment
used to be stored as if you had read the new state. It is refused now, what you wrote stays, and the view offers to
open the revision again. Comments on another state than the one you have open are marked and offer no reply.
A discussion that cannot be loaded is no longer called empty, and records that belong to no thread are listed as damage
instead of being left out. The time of a comment now says that it is in UTC.
