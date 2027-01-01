<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`validate_mlperf_sc_result` and the report over several results compare each evidence file with the SHA-256 that the
result names. Only the form of the digest was checked, so a changed file passed as the evidence of a result.
