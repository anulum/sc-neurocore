// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio recording transport

import { authHeaders, json } from "./http";

/** Format of an uploaded source or saved recording. */
export type RecordingFormat = "npy" | "wav" | "csv" | "legacy-rle" | "sc-codec";
/** Operation requested of the recording worker. */
export type RecordingAction = "inspect" | "encode" | "verify" | "export";

/** A codec variant and its usable backends and fidelity notes. */
export interface RecordingVariant {
  name: string;
  fidelity: string;
  notes: string[];
  backends: string[];
}

/** A codec entry and the source data it accepts. */
export interface RecordingCodec {
  name: string;
  input_kind: "binary_raster" | "numeric_waveform" | "int16_waveform";
  variants: RecordingVariant[];
}

/** Installed codec entries and upload byte limits. */
export interface RecordingCatalogue {
  codecs: RecordingCodec[];
  max_bytes: number;
  chunk_bytes: number;
}

/** Byte identity declared before opening an upload. */
export interface RecordingSource {
  kind: RecordingFormat;
  size: number;
  sha256: string;
}

/** Codec selection and source metadata sent to the worker. */
export interface RecordingOptions {
  codec?: string;
  variant?: string;
  backend?: string;
  sample_rate_hz?: number;
  frame_rows?: number;
  rows?: number;
  channels?: number;
}

/** Verified result fields displayed for a completed worker. */
export interface RecordingResult {
  rows: number;
  channels: number;
  sample_rate_hz: number | null;
  source_dtype?: string;
  source_bytes: number;
  artifact_bytes?: number;
  artifact_sha256?: string;
  frames?: number;
  encode_backend?: string;
  decode_backend?: string;
  encode_seconds?: number;
  decode_seconds?: number;
  preview?: Record<string, (number | null)[][]>;
}

/** Public state and result of one recording job. */
export interface RecordingJob {
  job_id: string;
  status: "pending" | "running" | "cancelling" | "completed" | "failed" | "cancelled" | "timed_out";
  result: RecordingResult | null;
  error: string | null;
}

/** Position and digest-seal state acknowledged by storage. */
interface UploadState {
  upload_id: string;
  offset: number;
  sealed: boolean;
}

const BASE = "/api/recordings";

/**
 * Fetch the worker-compatible catalogue and byte limits.
 *
 * @param signal - Cancellation signal for the catalogue request.
 * @returns The installed variants and active upload limits.
 */
export async function loadRecordingCatalogue(signal: AbortSignal): Promise<RecordingCatalogue> {
  return json<RecordingCatalogue>(await fetch(BASE + "/catalogue", { headers: authHeaders(), signal }));
}

/**
 * Convert a SHA-256 result to the canonical lowercase wire representation.
 *
 * @param buffer - Raw digest bytes.
 * @returns The digest as lowercase hexadecimal.
 */
function hex(buffer: ArrayBuffer): string {
  return Array.from(new Uint8Array(buffer), n => n.toString(16).padStart(2, "0")).join("");
}

/**
 * Stage a recording with one acknowledged chunk in flight at a time.
 *
 * @param file - Local recording selected by the operator.
 * @param kind - Declared recording format.
 * @param catalogue - Byte and chunk limits returned by storage.
 * @param signal - Cancellation signal for the upload.
 * @param progress - Callback with the acknowledged byte count.
 * @returns The sealed upload reference and source declaration.
 */
export async function stageRecording(
  file: File,
  kind: RecordingFormat,
  catalogue: RecordingCatalogue,
  signal: AbortSignal,
  progress: (bytes: number) => void,
): Promise<{ upload_id: string; source: RecordingSource }> {
  if (file.size <= 0 || file.size > catalogue.max_bytes) {
    throw new Error("Recording size exceeds the upload limit.");
  }
  const sha256 = hex(await crypto.subtle.digest("SHA-256", await file.arrayBuffer()));
  signal.throwIfAborted();
  const source = { kind, size: file.size, sha256 };
  const headers = authHeaders();
  const opened = await json<UploadState>(await fetch(BASE + "/uploads", {
    method: "POST",
    headers: { ...headers, "Content-Type": "application/json" },
    body: JSON.stringify(source),
    signal,
  }));
  const endpoint = BASE + "/uploads/" + opened.upload_id;
  try {
    for (let offset = 0; offset < file.size;) {
      const next = Math.min(file.size, offset + catalogue.chunk_bytes);
      const state = await json<UploadState>(await fetch(endpoint + "?offset=" + String(offset), {
        method: "PUT", headers, body: file.slice(offset, next), signal,
      }));
      if (state.upload_id !== opened.upload_id || state.offset !== next) {
        throw new Error("The server did not acknowledge the recording chunk.");
      }
      progress(next);
      offset = next;
    }
    const sealed = await json<UploadState>(await fetch(endpoint + "/seal", {
      method: "POST", headers, signal,
    }));
    if (!sealed.sealed || sealed.offset !== file.size || sealed.upload_id !== opened.upload_id) {
      throw new Error("The server did not verify the complete source.");
    }
    return { upload_id: opened.upload_id, source };
  } catch (error) {
    void discardRecording(opened.upload_id);
    throw error;
  }
}

/**
 * Release an upload after its job has received the sealed reference.
 *
 * @param uploadId - Opaque identifier assigned by storage.
 */
export async function discardRecording(uploadId: string): Promise<void> {
  try {
    await fetch(BASE + "/uploads/" + uploadId, { method: "DELETE", headers: authHeaders() });
  } catch {
    // The authority independently expires abandoned uploads.
  }
}

/**
 * Submit the declared operation against the sealed upload.
 *
 * @param action - Worker operation to perform.
 * @param staged - Sealed upload reference and source declaration.
 * @param options - Source metadata and codec choices.
 * @param signal - Cancellation signal for the request.
 * @returns The job record returned by the supervisor.
 */
export async function submitRecording(
  action: RecordingAction,
  staged: { upload_id: string; source: RecordingSource },
  options: RecordingOptions,
  signal: AbortSignal,
): Promise<RecordingJob> {
  return json<RecordingJob>(await fetch(BASE + "/jobs", {
    method: "POST",
    headers: {
      ...authHeaders(),
      "Content-Type": "application/json",
      "Idempotency-Key": crypto.randomUUID(),
    },
    body: JSON.stringify({ action, ...staged, ...options }),
    signal,
  }));
}

/**
 * Read the worker supervisor's actual status.
 *
 * @param jobId - Identifier of the submitted job.
 * @param signal - Cancellation signal for the status request.
 * @returns The latest state of the owned job.
 */
export async function recordingStatus(jobId: string, signal: AbortSignal): Promise<RecordingJob> {
  return json<RecordingJob>(await fetch(BASE + "/jobs/" + jobId, { headers: authHeaders(), signal }));
}

/**
 * Ask the job supervisor to cancel the active worker.
 *
 * @param jobId - Identifier of the active job.
 * @returns The authority's current job state.
 */
export async function cancelRecording(jobId: string): Promise<RecordingJob> {
  return json<RecordingJob>(await fetch(BASE + "/jobs/" + jobId + "/cancel", {
    method: "POST", headers: authHeaders(),
  }));
}

/**
 * Save a complete artifact matching the verified job receipt.
 *
 * @param job - Completed job and its verified size and digest.
 */
export async function downloadRecording(job: RecordingJob): Promise<void> {
  const response = await fetch(BASE + "/jobs/" + job.job_id + "/artifact", {
    headers: authHeaders(),
  });
  if (!response.ok) await json<never>(response);
  if (job.result?.artifact_sha256 !== response.headers.get("X-Studio-Artifact-SHA256")) {
    throw new Error("The download does not match the verified recording receipt.");
  }
  const body = await response.blob();
  if (body.size !== job.result.artifact_bytes) {
    throw new Error("The download is incomplete.");
  }
  const url = URL.createObjectURL(body);
  const link = document.createElement("a");
  link.href = url;
  link.download = response.headers.get("Content-Disposition")?.includes(".npz")
    ? "recording.npz" : "recording.sc-codec";
  link.click();
  setTimeout(() => { URL.revokeObjectURL(url); }, 0);
}
