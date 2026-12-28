// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio recording transport

import { downloadBrowserArtefact } from "../browserArtefactDownload";
import { freshUuid } from "../freshUuid";
import { askedNow } from "../personAtPage";
import { authHeaders, json } from "./http";

/** Format of an uploaded source or saved recording. */
export type RecordingFormat = "npy" | "wav" | "csv" | "legacy-rle" | "sc-codec" | "slog" | "nwb" | "aedat2" | "aedat31" | "tabular_dvs" | "aedat4" | "nmnist" | "prophesee_raw" | "prophesee_hdf5";
/** Operation requested of the recording worker. */
export type RecordingAction = "inspect" | "encode" | "verify" | "export" | "import";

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
  spike_log_available: boolean;
  nwb_available: boolean;
  aedat2_available: boolean;
  aedat31_available: boolean;
  tabular_dvs_available: boolean;
  aedat4_available: boolean;
  nmnist_available: boolean;
  prophesee_raw_available: boolean;
  prophesee_hdf5_available: boolean;
  dataset_attachment_available: boolean;
  dataset_export_available: boolean;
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
export interface SampleRecordingResult {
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

/** Detached Common verification of the original Spike Log recording. */
export interface SpikeLogRecordingResult {
  source_kind: "slog";
  source_bytes: number;
  spike_log: {
    scope: "common";
    verification: {
      authenticity: "unsigned";
      common: "eligible";
      current: "refused";
      domain: "not_evaluated";
      manifest: { digest: string };
      registry: { digest: string };
      policy: { digest: string };
    };
    raw_digest: string;
    event_count: string;
    chunk_count: string;
    index_digest: string;
    chain_root: string;
    declared_header: {
      capture_lane: string;
      declared_order: string;
      timebase: {
        origin_ticks: string;
        ticks_per_second: string;
        source_unit: string;
      };
      run_plan_ref: { digest: string } | null;
      capture_provenance_ref: { digest: string } | null;
    } | null;
  };
}

/** Complete result of a selected NWB preview or verified import. */
export interface NwbRecordingResult {
  source_kind: "nwb";
  source_bytes: number;
  artifact_bytes?: number;
  artifact_sha256?: string;
  nwb: {
    spike_count: string;
    unit_count?: string;
    epoch?: string;
    ticks_per_second: string | null;
    clock_reason?: string | null;
    other_members?: string[];
    conversion?: { digest: string };
  };
}

/** Scope and stream roster from an AEDAT 4.0 inspection or conversion. */
export interface Aedat4RecordingResult {
  source_kind: "aedat4";
  source_bytes: number;
  artifact_bytes?: number;
  artifact_sha256?: string;
  aedat4: {
    spike_count: string;
    ticks_per_second: string;
    compression: string;
    streams: { stream_id: string; kind: string; records: string; selected: boolean }[];
    conversion?: { digest: string };
  };
}

/** Scope of an independently selected N-MNIST sample. */
export interface NmnistRecordingResult {
  source_kind: "nmnist";
  source_bytes: number;
  artifact_bytes?: number;
  artifact_sha256?: string;
  nmnist: {
    sample_id: string;
    label: number;
    timestamp_mode: "plain" | "orchard-y240";
    spike_count: string;
    clock_markers: string;
    ticks_per_second: string;
    conversion?: { digest: string };
  };
}

/** Preview or verified conversion of the exact selected EVT2 or EVT3 recording. */
export interface PropheseeRawRecordingResult {
  source_kind: "prophesee_raw";
  source_bytes: number;
  artifact_bytes?: number;
  artifact_sha256?: string;
  prophesee_raw: {
    encoding: "EVT2" | "EVT3";
    geometry: [string, string];
    spike_count: string;
    ticks_per_second: string;
    clock_wraps: string;
    unclocked_words: string;
    streams: { stream_id: string; kind: string; records: string; selected: boolean }[];
    conversion?: { digest: string };
  };
}

/** Preview or verified conversion of an independently selected Prophesee HDF5 recording. */
export interface PropheseeHdf5RecordingResult {
  source_kind: "prophesee_hdf5";
  source_bytes: number;
  artifact_bytes?: number;
  artifact_sha256?: string;
  prophesee_hdf5: Pick<PropheseeRawRecordingResult["prophesee_raw"],
    "geometry" | "spike_count" | "ticks_per_second" | "streams" | "conversion"> & {
    layout: "prophesee-events-1.0";
    trigger_count: string;
  };
}

/** Preview or verified conversion of an independently selected AEDAT 2.0 recording. */
export interface Aedat2RecordingResult {
  source_kind: "aedat2";
  source_bytes: number;
  artifact_bytes?: number;
  artifact_sha256?: string;
  aedat2: {
    layout: "aedat-2.0-davis240c" | "aedat-2.0-dvs128-specification" | "aedat-2.0-dvs128-jaer";
    geometry: [string, string];
    coordinate_origin: "lower_left";
    ticks_per_second: string;
    spike_count: string;
    physical_records: string;
    timestamp_decreases: string;
    streams: {
      kind: "dvs" | "aps" | "imu" | "trigger";
      stream_id: string | null;
      records: string;
      selected: boolean;
    }[];
    conversion?: { digest: string };
  };
}

/** Preview or verified conversion of an independently selected AEDAT 3.1 recording. */
export interface Aedat31RecordingResult {
  source_kind: "aedat31";
  source_bytes: number;
  artifact_bytes?: number;
  artifact_sha256?: string;
  aedat31: {
    layout: "aedat-3.1-raw";
    coordinate_origin: "upper_left";
    ticks_per_second: string;
    spike_count: string;
    physical_records: string;
    packet_count: string;
    invalid_records_retained: boolean;
    streams: {
      source_id: string;
      stream_id: string;
      device: string;
      kind: "dvs" | "frame" | "special" | "imu6" | "imu9" | "spike";
      geometry: [string, string] | null;
      records: string;
      valid_records: string;
      selected: boolean;
    }[];
    conversion?: { digest: string };
  };
}

/** Selected polarity rows and preserved context of a verified DVS event table. */
export interface TabularDvsRecordingResult {
  source_kind: "tabular_dvs";
  source_bytes: number;
  artifact_bytes?: number;
  artifact_sha256?: string;
  tabular_dvs: {
    format: "CSV" | "NPY" | "NPZ";
    layout: string;
    coordinate_origin: "upper_left" | "lower_left";
    source_unit: string;
    ticks_per_second: string;
    origin_ticks: string;
    spike_count: string;
    retained_csv_rows: Record<string, string>;
    streams: {
      stream_id: string;
      geometry: [string, string];
      records: string;
      source_polarity: "zero_one" | "minus_plus";
    }[];
    conversion?: { digest: string };
  };
}

/** Complete result of an accepted recording action. */
export type RecordingResult = SampleRecordingResult | SpikeLogRecordingResult |
  NwbRecordingResult | Aedat4RecordingResult | NmnistRecordingResult | PropheseeRawRecordingResult |
  PropheseeHdf5RecordingResult | Aedat2RecordingResult | Aedat31RecordingResult | TabularDvsRecordingResult;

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
      "Idempotency-Key": freshUuid(),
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
 * Save a complete artifact matching the verified job receipt, for the person who asks.
 *
 * @param job - Completed job and its verified size and digest.
 */
export async function downloadRecording(job: RecordingJob): Promise<void> {
  const theirs = askedNow();
  const result = job.result;
  if (result === null || "spike_log" in result || result.artifact_sha256 === undefined) {
    throw new Error("The recording job has no downloadable artefact.");
  }
  const response = await fetch(BASE + "/jobs/" + job.job_id + "/artifact", {
    headers: authHeaders(),
  });
  if (!response.ok) await json<never>(response);
  if (result.artifact_sha256 !== response.headers.get("X-Studio-Artifact-SHA256")) {
    throw new Error("The download does not match the verified recording receipt.");
  }
  const body = await response.blob();
  if (body.size !== result.artifact_bytes) {
    throw new Error("The download is incomplete.");
  }
  if (!theirs()) return;
  downloadBrowserArtefact(body, "aedat2" in result ? "recording.aedat2-import.zip" :
    "aedat31" in result ? "recording.aedat31-import.zip" :
    "tabular_dvs" in result ? "recording.dvs-table-import.zip" :
    "prophesee_hdf5" in result ? "recording.prophesee-hdf5-import.zip" :
    "prophesee_raw" in result ? "recording.prophesee-raw-import.zip" :
    "nmnist" in result ? "recording.nmnist-import.zip" :
    "aedat4" in result ? "recording.aedat4-import.zip" :
    "nwb" in result ? "recording.nwb-import.zip" :
    response.headers.get("Content-Disposition")?.includes(".npz") ? "recording.npz" : "recording.sc-codec");
}
