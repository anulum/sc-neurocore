<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's analysis module, `analysis.py`, leaves the coverage omit list and is measured by the full-suite gate.
New real cases hold the spike-triggered average to its two edges: a window shorter than one step is widened to
one step each side, and spikes too near the trace edges for any complete window leave an empty average whose
contract counts them. The analysis contract's domain verdicts are typed, so two `type: ignore` comments go.
