<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

SC-NeuroCore 5 removes `LSLBridge` and `ROS2Node` from
`sc_neurocore.interfaces`. They returned random samples and reported success
without sending a command. In a source checkout, read your own Lab Streaming
Layer inlet, pass a channel-by-sample array to `BCIEncoder.encode` and use
your own ROS 2 publisher for commands. The offline demonstration uses a
known signal and sends nothing.

The model zoo removes `load_pretrained` and its three sets of random initial
weights. Use `mnist_classifier()`, `shd_speech_classifier()` or
`dvs_gesture_classifier()` from `sc_neurocore.model_zoo` to build an
untrained network. These builders create different, sparse connections.
Rerun measurements that depended on the previous weights. For trained
MNIST inference, follow the convolutional network card in
`docs/model_cards/mnist_conv.md`. The hub index keeps its `pretrained`
list empty. The corresponding Julia and Mojo source copies of the
adapters, the demonstration and the weight loader are also removed, and so are
the Go and Rust source copies of the adapters.
