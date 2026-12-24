<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Earlier conversions silently dropped the last bytes of a WAV file that
ended partway through a frame and read only the first array in a
concatenated NPY file. Conversion now rejects both inputs. Batch jobs
report the affected files and continue with the remaining recordings.
