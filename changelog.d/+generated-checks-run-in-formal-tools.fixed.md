<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`generate_sva` and `generate_sby_script` write a job that SymbiYosys can run. Until now every job ended with an error:
Yosys does not read `default clocking` and `disable iff`, a negative code of a signed format was no valid number for
any tool, and the job took the neuron alone as its top, so that no check would have been attached. The overflow check
compared a register with the range of its own width and could never fail; it now checks the next state before it is
fitted to the word. The file holds plain clocked statements, a module that joins the neuron and its checks for Yosys,
and a `bind` line for other tools. Bounds of an input must be whole codes of the format, the smaller first, and names
must be plain identifiers. The new argument `raw_width` serves discrete maps. The header no longer names DO-254 and
IEC 61508. The formal verification guide is rewritten from jobs that were run; its former times and sizes had no
record and are gone.
