<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Studio reads an imported NIR file in a worker process, as it does to compile one, with the time and memory limits
of a job. A file whose reading ends without a graph is refused with HTTP 422 and a reason. The job ledger lists each
import under the kind `analysis` and keeps the file until the job is purged, and an import answers 503 while all places
for jobs are taken. `decode_nir_upload` and `nir_path_to_graph` are the two halves of `nir_file_to_graph`, and
`StudioApiContext.finish_studio_process_job` returns the final record of a job, also of one that failed.
