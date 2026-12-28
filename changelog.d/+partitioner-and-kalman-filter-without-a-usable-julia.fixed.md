<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The hierarchical partitioner and the Kalman filter now say that their Julia backend is not available when the Julia
bridge is installed and the configured Julia is missing or does not start. Before, the call ended with the bridge's
own error, and so did the filter's automatic choice when it came as far as Julia.
