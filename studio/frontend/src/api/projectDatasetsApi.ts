// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Project dataset transport

import { downloadBrowserArtefact } from "../browserArtefactDownload";
import { askedNow } from "../personAtPage";
import { authHeaders, json } from "./http";

/** Path-free proof attached to an actor's saved project. */
export interface ProjectDataset {
  dataset_id: string;
  project: string;
  revision: number;
  revision_digest: string;
  job_id: string;
  source_kind: "nwb" | "aedat2" | "aedat31" | "tabular_dvs" | "aedat4" | "nmnist" | "prophesee_raw" | "prophesee_hdf5";
  artifact: {
    source: { digest: string };
    target: { digest: string; byte_length: string };
    conversion: { digest: string };
    manifest: { digest: string };
    verdict: "lossless-verified" | "loss-quantified" | "infeasible";
    evaluation_time: string;
    current_eligibility: "eligible" | "refused";
  };
}

/**
 * Build the route to a project's dataset collection.
 *
 * @param name - Existing workspace name.
 * @returns The local collection route.
 */
function collection(name: string): string {
  return "/api/project/" + encodeURIComponent(name) + "/datasets";
}

/**
 * Attach the signed proof for one completed import.
 *
 * @param name - Existing workspace name.
 * @param revision - Revision selected when starting the import.
 * @param projectId - The project open when the import started, or `null` for whichever has the name.
 * @param jobId - Completed actor-owned import.
 * @param signal - Request cancellation signal.
 * @returns The durable association.
 */
export async function attachProjectDataset(
  name: string, revision: number, projectId: string | null, jobId: string, signal?: AbortSignal,
): Promise<ProjectDataset> {
  return json<ProjectDataset>(await fetch(collection(name), {
    method: "POST",
    headers: { ...authHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify({ expected_revision: revision, job_id: jobId, project_id: projectId }),
    signal,
  }));
}

/**
 * List durable dataset attachments for the authenticated actor. The answer does not name its project, so
 * the service refuses the request when the name belongs to another one.
 *
 * @param name - Existing workspace name.
 * @param projectId - The project meant, or `null` for whichever has the name.
 * @param signal - Request cancellation signal.
 * @returns The actor's attachments.
 */
export async function listProjectDatasets(
  name: string, projectId: string | null, signal: AbortSignal,
): Promise<ProjectDataset[]> {
  const project = projectId === null ? "" : "?project_id=" + encodeURIComponent(projectId);
  // At the address of the collection a project called `load` would be taken for a request to open one called `datasets`.
  const list = "/api/projects/" + encodeURIComponent(name) + "/datasets";
  return json<ProjectDataset[]>(await fetch(list + project, { headers: authHeaders(), signal }));
}

/**
 * Save the native recording after matching the accepted receipt, for the person who asks.
 *
 * @param dataset - Actor-owned dataset receipt.
 */
export async function downloadProjectDataset(dataset: ProjectDataset): Promise<void> {
  const theirs = askedNow();
  const response = await fetch(collection(dataset.project) + "/" + dataset.dataset_id + "/recording", {
    headers: authHeaders(),
  });
  if (!response.ok) await json<never>(response);
  if (`sha256:${response.headers.get("X-Studio-Artifact-SHA256") ?? ""}` !== dataset.artifact.target.digest) {
    throw new Error("The download differs from the signed recording identity.");
  }
  const body = await response.blob();
  if (String(body.size) !== dataset.artifact.target.byte_length) {
    throw new Error("The recording download is incomplete.");
  }
  if (theirs()) downloadBrowserArtefact(body, "recording.slog");
}

/** Supported external file representations of an approved DVS dataset. */
export type DatasetExportFormat = "npz" | "npy" | "csv";

/** Supervised job receipt for a verified dataset export. */
interface DatasetExportJob {
  job_id: string;
  status: "pending" | "running" | "cancelling" | "completed" | "failed" | "cancelled" | "timed_out" | "interrupted" | "unknown";
  error: string | null;
  result: {
    artifact_sha256: string;
    artifact_bytes: number;
    verified: boolean;
    dataset_id: string;
    revision: number;
    revision_digest: string;
    format: DatasetExportFormat;
  } | null;
}

/**
 * Export the exact saved dataset through the supervised conversion job and save its evidence ZIP for the
 * person who asks.
 *
 * @param dataset - Actor-owned signed dataset and exact saved revision.
 * @param format - Desired representation of the native DVS recording.
 * @param signal - Cancellation of the browser's request and polling.
 */
export async function exportProjectDataset(
  dataset: ProjectDataset, format: DatasetExportFormat, signal: AbortSignal,
): Promise<void> {
  const theirs = askedNow();
  const route = collection(dataset.project) + "/" + dataset.dataset_id + "/export";
  let job = await json<DatasetExportJob>(await fetch(route, {
    method: "POST",
    headers: { ...authHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify({ expected_revision: dataset.revision, format }),
    signal,
  }));
  const statusRoute = "/api/recordings/jobs/" + encodeURIComponent(job.job_id);
  // A job of an unknown state has not ended: another machine started on the same storage and cannot see who works on it.
  while (job.status === "pending" || job.status === "running" || job.status === "cancelling" || job.status === "unknown") {
    await new Promise<void>(resolve => setTimeout(resolve, 500));
    signal.throwIfAborted();
    job = await json<DatasetExportJob>(await fetch(statusRoute, { headers: authHeaders(), signal }));
  }
  if (job.status !== "completed" || job.result === null || !job.result.verified ||
      job.result.dataset_id !== dataset.dataset_id || job.result.revision !== dataset.revision ||
      job.result.revision_digest !== dataset.revision_digest || job.result.format !== format) {
    throw new Error(job.error ?? "The selected dataset export did not complete verification.");
  }
  const response = await fetch(statusRoute + "/artifact", { headers: authHeaders(), signal });
  if (!response.ok) await json<never>(response);
  if (response.headers.get("X-Studio-Artifact-SHA256") !== job.result.artifact_sha256) {
    throw new Error("The export download differs from the verified recording receipt.");
  }
  const body = await response.blob();
  if (body.size !== job.result.artifact_bytes) {
    throw new Error("The export download is incomplete.");
  }
  if (theirs()) downloadBrowserArtefact(body, format === "npz" ? "recording.dvs-export.zip" : `recording.${format}-export.zip`);
}
