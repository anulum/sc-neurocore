<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The circuit of a memristor mapping computes the product of the matrix and the bits. `VerilogEmitter` took only the
lowest bit of each level as the weight, gave all arrays the cells of none in particular and led no sum out of the top
module. Each array has its own module with the real weights of its cells, the sums of arrays side by side are added,
and a sum that does not fit its width is refused. `o_mac` is one flat vector.

- `MemristorMapper` compensates the devices that it programmed; the tables were made for other random devices.
  `STOCHASTIC_ENCODING` and `HYBRID` compute their thresholds, which did not happen.
- `CrossbarMapping` knows its place in the matrix and its correction. `MappingResult.mean_rel_error_compensated` and
  two keys of `error_stats` name the error that the compensation leaves.
- The mean error of several arrays counts each cell once.
- A compensation table refuses a measurement with another number of levels.
