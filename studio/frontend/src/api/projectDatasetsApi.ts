// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Project dataset transport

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
 * @param jobId - Completed actor-owned import.
 * @param signal - Request cancellation signal.
 * @returns The durable association.
 */
export async function attachProjectDataset(
  name: string, revision: number, jobId: string, signal?: AbortSignal,
): Promise<ProjectDataset> {
  return json<ProjectDataset>(await fetch(collection(name), {
    method: "POST",
    headers: { ...authHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify({ expected_revision: revision, job_id: jobId }),
    signal,
  }));
}

/**
 * List durable dataset attachments for the authenticated actor.
 *
 * @param name - Existing workspace name.
 * @param signal - Request cancellation signal.
 * @returns The actor's attachments.
 */
export async function listProjectDatasets(name: string, signal: AbortSignal): Promise<ProjectDataset[]> {
  return json<ProjectDataset[]>(await fetch(collection(name), { headers: authHeaders(), signal }));
}

/**
 * Save the native recording after matching the accepted receipt.
 *
 * @param dataset - Actor-owned dataset receipt.
 */
export async function downloadProjectDataset(dataset: ProjectDataset): Promise<void> {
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
  const url = URL.createObjectURL(body);
  const link = document.createElement("a");
  link.href = url;
  link.download = "recording.slog";
  link.click();
  setTimeout(() => { URL.revokeObjectURL(url); }, 0);
}

/** Supported external file representations of an approved DVS dataset. */
export type DatasetExportFormat = "npz" | "npy" | "csv";

/** Supervised job receipt for a verified dataset export. */
interface DatasetExportJob {
  job_id: string;
  status: "pending" | "running" | "cancelling" | "completed" | "failed" | "cancelled" | "timed_out";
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
 * Export the exact saved dataset through the supervised conversion job and save its evidence ZIP.
 *
 * @param dataset - Actor-owned signed dataset and exact saved revision.
 * @param format - Desired representation of the native DVS recording.
 * @param signal - Cancellation of the browser's request and polling.
 */
export async function exportProjectDataset(
  dataset: ProjectDataset, format: DatasetExportFormat, signal: AbortSignal,
): Promise<void> {
  const route = collection(dataset.project) + "/" + dataset.dataset_id + "/export";
  let job = await json<DatasetExportJob>(await fetch(route, {
    method: "POST",
    headers: { ...authHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify({ expected_revision: dataset.revision, format }),
    signal,
  }));
  const statusRoute = "/api/recordings/jobs/" + encodeURIComponent(job.job_id);
  while (job.status === "pending" || job.status === "running" || job.status === "cancelling") {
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
  const url = URL.createObjectURL(body);
  const link = document.createElement("a");
  link.href = url;
  link.download = format === "npz" ? "recording.dvs-export.zip" : `recording.${format}-export.zip`;
  link.click();
  setTimeout(() => { URL.revokeObjectURL(url); }, 0);
}
