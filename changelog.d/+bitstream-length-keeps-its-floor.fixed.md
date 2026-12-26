<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`ScDoctor.adapt` halved a length between 256 and 512 below the documented floor of 256 bits, in Rust and in
Python. It ends at 256 now. Repeated doubling ends at 4294967295 with and without the native core, a start outside
that range is refused with a `ValueError`, and both codecs read the low bits of any integer.
