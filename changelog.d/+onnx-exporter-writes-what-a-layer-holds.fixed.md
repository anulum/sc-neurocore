<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SCOnnxExporter` wrote files that did not say what the network was. Every `.onnx` file failed the ONNX checker, since
its output had no shape. The weights of sparse, learning and recurrent layers were left out without a word, and so were
every bias and the encoding: a bipolar layer looked like a unipolar one. A `JaxSCDenseLayer` was recorded with 256 bits
whatever its length. A JSON graph named its weights by the path on the machine that wrote it, and gave 2.0.0 as the
version of the package.

A file holds the class, the size, the bitstream length, the encoding, the weights, the recurrent weights and the bias of
each layer now, and the version that wrote it. `weights_file` is the name of a file beside the graph.
