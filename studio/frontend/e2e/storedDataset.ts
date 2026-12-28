// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a dataset that a project of a live service already has

import { execFile } from "node:child_process";
import { resolve } from "node:path";
import { promisify } from "node:util";
import { hostTime } from "../src/hostTime";

/** What the stored dataset is to say of itself. */
export interface StoredDataset {
  /** The name of the saved project. */
  project: string;
  /** Its current revision. */
  revision: number;
  /** The recording, byte for byte. */
  recording: string;
  /** What the record says of the conversion's standing. */
  eligibility: "eligible" | "refused";
}

/**
 * Put a dataset into a saved project, as the service keeps one after an import with a signed approval.
 *
 * The service's own project store checks the project and its revision, writes the record and keeps the recording.
 * The approval itself is written here: it comes from a package that verifies signatures and that no test environment
 * of this repository installs. So these datasets show how a project's recordings are listed, dated, downloaded and
 * parted from those of other projects, and nothing about signatures.
 *
 * @param projects - The folder of projects of the running service, which has no accounts.
 * @param dataset - The dataset.
 */
export async function storeDataset(projects: string, { project, revision, recording, eligibility }: StoredDataset): Promise<void> {
  const code = [
    "import sys",
    "from hashlib import sha256",
    "from sc_neurocore.studio.project_dataset_record import DatasetApproval",
    "from sc_neurocore.studio.workspace_datasets import project_dataset_stage, publish_project_dataset",
    "project, revision, recording, eligibility = sys.argv[1], int(sys.argv[2]), sys.argv[3].encode(), sys.argv[4]",
    "def ref(data, basis='jcs_content'):",
    "    return {'digest': 'sha256:' + sha256(data).hexdigest(), 'byte_length': str(len(data)), 'media_type': 'application/octet-stream', 'digest_basis': basis}",
    "parts = {part: ref(part.encode() + recording) for part in ('conversion', 'inventory', 'manifest', 'signature', 'policy')}",
    "approval = DatasetApproval.model_validate({**parts, 'source': ref(b'source' + recording, 'raw_bytes'), 'target': ref(recording, 'raw_bytes'),",
    "    'verdict': 'lossless-verified', 'evaluation_mode': 'current', 'evaluation_time': '2026-12-11T00:00:00Z', 'current_eligibility': eligibility})",
    "person = {'actor': 'local', 'is_admin': True}",
    "with project_dataset_stage(project, revision, **person) as stage:",
    "    objects = stage.directory / 'bundle' / 'objects'",
    "    objects.mkdir(parents=True)",
    "    (objects / sha256(recording).hexdigest()).write_bytes(recording)",
    "    publish_project_dataset(project, revision, **person, job_id='sj_0123456789abcdef', source_kind='aedat2', approval=approval, stage=stage)",
  ].join("\n");
  const repository = resolve(import.meta.dirname, "../../..");
  await promisify(execFile)(process.env.SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON ?? "python",
    ["-c", code, project, String(revision), recording, eligibility], {
      cwd: repository, timeout: hostTime(120_000),
      env: { ...process.env, PYTHONPATH: `${repository}/src`, PYTHONDONTWRITEBYTECODE: "1", SC_NEUROCORE_STUDIO_PROJECT_ROOT: projects },
    });
}
