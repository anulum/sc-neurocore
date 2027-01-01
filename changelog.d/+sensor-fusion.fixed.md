<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Sensor fusion gives an answer about the events. `BitstreamDecorrelator` mixed every stream with random bits, which
made each bit a coin toss, so the fused stream held no trace of the sensors and silence came out as noise. It gives
each stream an order of its own now and keeps the ones of every channel.

- The circuit of `FusionVerilogEmitter` combined only the last stream with its own former answer and labelled words
  with the validity of the next ones. It combines all streams, two clock cycles after the word, and an invalid stream
  adds nothing.
- `HDCBinding.encode_stream` covers all channels. It kept the first `dim` bits, four of 64 channels. Hypervectors
  depend on the seed and the key alone.
- Modality weights draw the same bits in every process.
- `TemporalAligner.slice_windows` keeps the last event when it opens a window; a window without width is refused.
- `FusionEnergyEstimator`: `vdd_v` takes effect, and the estimate names the energy of an inference as `total_fj`.
