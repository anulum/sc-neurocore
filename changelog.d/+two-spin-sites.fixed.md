<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio offers at least two spin sites for a Fisher-Posner neuron. Both Python
constructors now reject a single site before the first step, when the neuron
would have tried to measure a singlet without a pair. A standalone
`SpinPoolMPS` can still prepare and measure a single spin. The `learn` and
`daemon` commands require at least two neurons because each gets one site.
Loading a checkpoint now rejects a missing site or a broken bond before the
saved tensors can replace a working pair.
