<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.learning.SNNGeneticEvolver` had no effect on a `VectorizedSCLayer`. Crossover and mutation
changed the weights that the layer shows and left the packed bits it computes with, so every descendant
behaved like a new random layer. Both change together now. Layers with sparse connections and learning layers
evolve too, and bipolar weights keep their sign; mutation had set every negative weight to 0. The returned
layer is one that was evaluated, also in a population below five. `sc_neurocore.utils.model_bridge` has the
functions `layer_weights` and `store_layer_weights` for the same purpose. `SCBridge` loads the weights of a
learning layer and exports those of a sparse layer.
