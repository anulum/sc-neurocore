<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The backends of `adc_to_spike_windows` return the same arrays at the limits too, or refuse with the same words. The
Rust, Julia, Go and Mojo kernels took a Q-format of more than 32 bits, a converter of more than 62 bits and an
offset-binary sample near the 64-bit limits, and returned wrong codes without a word: `q_int=24, q_frac=16` gave
`-16777216` for a full-scale positive sample. `ADCSpikeWindowConfig.validate` refuses such formats now, samples that
are not whole 64-bit numbers are refused instead of rounded, and an offset-binary sample beyond its converter
saturates everywhere. `quantise_adc` and the configuration take NumPy integers by their value: with `np.uint16` fields
every sample gave `32768`. The Mojo source compiles with the pinned Mojo 1.0.0 again, and a Go or Mojo library that is
missing, damaged or without the function is told apart in the `ImportError` of a backend asked for by name.
