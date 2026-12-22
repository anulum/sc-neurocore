<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The engine's Hodgkin-Huxley lanes run as many sub-steps as the Python model. The Python model advances each step in
round(1/dt) sub-steps, a half rounded to even. The engine's RK4 lane rounded 1/dt away from zero and its
baseline-Euler lane truncated it, so at dt 0.4 the RK4 lane ran 3 sub-steps where the Python model runs 2, and at
dt 0.6 the baseline-Euler lane ran 1 where it runs 2. Both lanes now round half to even. An engine test holds both
to the Python model's state after one step at dt 0.4, 2/9, 2/13, 2 and 0.6, and a test through the binding holds
the RK4 lane. The default dt of 0.01 gives 100 sub-steps either way. The Izhikevich 2007 RK4 benchmark, whose
record binds `engine/src/rk4_neurons.rs`, is measured again on all five backends: Rust, Julia and Go reproduce the
NumPy trace bit for bit, Mojo stays within 8.8e-12, and every backend gives 10695 spikes.
