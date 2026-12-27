<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Go or Mojo library of the adaptive-threshold, alpha-synapse, resonate-and-fire, Aihara, Nagumo-Sato, adaptive-map or
two-state chaotic-map model that was built from other sources is an absent backend. It ended the import of its
wrapper, and with it the automatic choice of a backend, with an `AttributeError`. The `ImportError` of the wrapper
tells a missing library, a damaged one and one of other sources apart and names the command that builds it. The
chaotic map named no command before, and the Mojo commands of the other three map models did not say for which
processors the loader expects the library.
