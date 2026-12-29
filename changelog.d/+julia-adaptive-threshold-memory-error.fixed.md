<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The Julia lane of the adaptive-threshold neuron reports a batch that does not fit into memory as a `MemoryError` even when
hardly any memory is left. Before, Julia compiled the path of that error only after the allocation had failed; when this
found no memory either, the caller got "an error occurred while setting an error", or the process ended.
