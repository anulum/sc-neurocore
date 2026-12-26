<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.experiments.demonstration_convergence` flips copies of the encoded bits and prints how many are
wrong after the majority vote; before, the bits were only copied. If `circt-opt` does not lower the circuit, it
prints the cause in place of "firtool unavailable". It takes the folder as `--output` and the way to lower the
circuit as `--hardware`, and importing it leaves the logging alone.
