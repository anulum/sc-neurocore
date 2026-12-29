// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — retained Training Monitor job decoding

import { readEventTrainingData } from "./studioEventTrainingData";
import { readTrainingPreregistration } from "./trainingPreregistration";
import {
  CELL_DEFAULTS, CONVERSION_DATASETS, readTrainingModelKind, readTrainingTargetProfile,
} from "./trainingRequest";
import type { ResolvedTrainingConfig, StudioJobArtifact, TrainingJobSummary, TrainingWeightAttachResult } from "./api/client";
import type { StudioProjectTrainingConfig } from "./studioProjectState";

const TRAINING_STATUSES: ReadonlySet<string> = new Set([
  "running", "completed", "stopped", "failed", "interrupted", "unknown",
]);
const STOP_STATUSES: ReadonlySet<TrainingStopStatus> = new Set<TrainingStopStatus>([
  "stopping", "completed", "stopped", "failed", "interrupted", "unknown",
]);
const TERMINAL_STATUSES = new Set(["completed", "stopped", "failed", "interrupted"]);

/** Statuses the Stop API can report after a cooperative cancel request. */
export type TrainingStopStatus =
  "stopping" | "completed" | "stopped" | "failed" | "interrupted" | "unknown";

/**
 * Decide whether a selected training run already has a final outcome.
 *
 * @param status - Current public Training Monitor status.
 * @returns Whether a pending transport reply must leave it unchanged.
 */
export function isTrainingTerminalStatus(status: string): boolean {
  return TERMINAL_STATUSES.has(status);
}

/**
 * Read a plain object.
 *
 * @param value - Candidate object.
 * @returns Its fields, or null.
 */
function record(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown> : null;
}

/**
 * Check a positive finite number.
 *
 * @param value - Candidate number.
 * @returns Whether it is finite and positive.
 */
function positiveFinite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}

/**
 * Check a nonnegative finite number.
 *
 * @param value - Candidate number.
 * @returns Whether it is finite and nonnegative.
 */
function nonnegativeFinite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

/**
 * Check a positive integer.
 *
 * @param value - Candidate integer.
 * @returns Whether it is positive.
 */
function positiveInteger(value: unknown): value is number {
  return positiveFinite(value) && Number.isInteger(value);
}

/**
 * Check a nonempty string.
 *
 * @param value - Candidate text.
 * @returns Whether it contains text.
 */
function nonemptyString(value: unknown): value is string {
  return typeof value === "string" && value.length > 0;
}

/**
 * Check that a status is a word of its vocabulary.
 *
 * The value itself is looked up, not its text: a list of one word reads like
 * that word, and the end of the run would then not be recognised.
 *
 * @param value - Candidate status.
 * @param vocabulary - The statuses the route may give.
 * @returns Whether it is one of them.
 */
function statusOf<Status extends string>(value: unknown, vocabulary: ReadonlySet<Status>): value is Status {
  return (vocabulary as ReadonlySet<unknown>).has(value);
}

/**
 * Check the cell settings a retained configuration records for its kind.
 *
 * A spiking run records its surrogate and both cell flags and no target. A
 * conversion run records its kind, a static dataset, an optional target
 * profile and none of the cell settings.
 *
 * @param data - Candidate configuration.
 * @returns Whether the recorded settings are exactly those of its kind.
 */
function cellSettingsMatchKind(data: Record<string, unknown>): boolean {
  if (data.model_kind === undefined) {
    return !("target_profile" in data)
      && nonemptyString(data.surrogate)
      && typeof data.learn_beta === "boolean"
      && typeof data.learn_threshold === "boolean";
  }
  return data.model_kind === "qcfs_conversion"
    && (data.target_profile === undefined || nonemptyString(data.target_profile))
    && CONVERSION_DATASETS.includes(String(data.dataset))
    && !("surrogate" in data) && !("learn_beta" in data) && !("learn_threshold" in data);
}

/**
 * Validate the complete resolved configuration before displaying provenance.
 *
 * @param value - Candidate configuration.
 * @returns Verified configuration or null.
 */
export function readResolvedTrainingConfig(value: unknown): ResolvedTrainingConfig | null {
  const data = record(value);
  if (data?.schema_version !== "studio.training-config.v1"
    || !nonemptyString(data.dataset)
    || !positiveInteger(data.epochs)
    || !positiveInteger(data.batch_size)
    || !positiveFinite(data.lr)
    || !Array.isArray(data.hidden)
    || !data.hidden.every(positiveInteger)
    || !positiveInteger(data.timesteps)
    || !cellSettingsMatchKind(data)
    || !nonnegativeFinite(data.max_grad_norm)
    || typeof data.seed !== "number"
    || !Number.isSafeInteger(data.seed)
    || data.seed < 0
    || data.seed >= 2 ** 32) {
    return null;
  }
  try {
    readEventTrainingData(data.event_data, data.dataset, data.timesteps);
  } catch {
    return null;
  }
  return data as unknown as ResolvedTrainingConfig;
}

/**
 * A requested stop can still end with a successful result or a failure.
 *
 * @param status - Public training status, which groups both kinds of stop.
 * @param files - The record explicitly leaves this null during cancellation.
 * @returns A pending stop until the supervisor confirms the outcome.
 */
function monitorStatus(status: string, files: unknown): string {
  return status === "stopped" && files === null ? "stopping" : status;
}

/**
 * Read a whole inventory of training files from a list or status response.
 *
 * A null inventory is still open. An absent or inconsistent one is unavailable.
 * Do not turn an unreadable entry into a plausible shorter list of files.
 *
 * @param value - The files reported for one run.
 * @returns The public metadata in registration order, or its availability.
 */
export function readTrainingArtifacts(value: unknown): StudioJobArtifact[] | null | undefined {
  if (value === null) return null;
  if (!Array.isArray(value)) return undefined;
  const files: StudioJobArtifact[] = [];
  const paths = new Set<string>();
  for (const item of value) {
    const file = record(item);
    if (file === null) return undefined;
    const { relative_path, size_bytes, sha256 } = file;
    if (!nonemptyString(relative_path) || !/^training\/[a-zA-Z0-9][a-zA-Z0-9_.-]*$/.test(relative_path)
      || paths.has(relative_path) || !nonnegativeFinite(size_bytes) || !Number.isSafeInteger(size_bytes)
      || !nonemptyString(sha256) || !/^[0-9a-f]{64}$/.test(sha256)) return undefined;
    paths.add(relative_path);
    files.push({ relative_path, size_bytes, sha256 });
  }
  return files;
}

/**
 * Decode the durable training list before it becomes UI evidence.
 *
 * Old ledger rows legitimately have no configuration. A malformed non-null
 * configuration is refused instead of being shown as an old row.
 *
 * @param value - Candidate list response.
 * @returns Validated summaries in server order.
 */
export function decodeTrainingJobSummaries(value: unknown): TrainingJobSummary[] {
  if (!Array.isArray(value)) throw new Error("Training job list is invalid");
  return value.map((item: unknown) => {
    const data = record(item);
    if (data === null
      || !nonemptyString(data.job_id)
      || data.job_id.includes("/")
      || !statusOf(data.status, TRAINING_STATUSES)) {
      throw new Error("Training job list contains an invalid record");
    }
    const config = data.config === null ? null : readResolvedTrainingConfig(data.config);
    if (data.config !== null && config === null) {
      throw new Error("Training job list contains an invalid configuration");
    }
    const row = { job_id: data.job_id, status: monitorStatus(data.status, data.artifacts), config };
    const artifacts = readTrainingArtifacts(data.artifacts);
    return artifacts === undefined ? row : { ...row, artifacts };
  });
}

/**
 * Confirm the fresh status belongs to the selected retained training job.
 *
 * @param value - Candidate status response.
 * @param jobId - Selected job ID.
 * @returns The verified current status.
 */
export function decodeTrainingRecoveryStatus(value: unknown, jobId: string): string {
  const data = record(value);
  if (data?.job_id !== jobId || !statusOf(data.status, TRAINING_STATUSES)) {
    throw new Error("Selected training job status is invalid");
  }
  return monitorStatus(data.status, data.artifacts);
}

/**
 * Read a Stop outcome only for the selected job and the public training vocabulary.
 *
 * @param value - Candidate Stop API response.
 * @param jobId - Job the operator asked to stop.
 * @returns Its verified current or pending outcome.
 */
export function decodeTrainingStopResult(value: unknown, jobId: string): TrainingStopStatus {
  const data = record(value);
  if (data?.job_id !== jobId || !statusOf(data.status, STOP_STATUSES)) {
    throw new Error("Training stop outcome is invalid");
  }
  return data.status;
}

/**
 * Read a weight attachment only when it answers what was asked: these weights, a new run that has begun, and the mode.
 *
 * The page follows the run named here, so the name has the form the service gives and is not that of the source.
 *
 * A warm start may leave its mode unsaid, as services did before a run could be resumed exactly.
 *
 * @param value - Candidate attachment response.
 * @param sourceJobId - Run whose weights were asked for.
 * @param mode - Operation that was asked for.
 * @returns The verified attachment.
 */
export function decodeTrainingAttachment(
  value: unknown,
  sourceJobId: string,
  mode: "warm_start" | "exact_resume",
): TrainingWeightAttachResult {
  const data = record(value);
  if (data?.source_job_id !== sourceJobId
    || typeof data.job_id !== "string"
    || !/^sj_[0-9a-f]{16}$/.test(data.job_id)
    || data.job_id === sourceJobId
    || data.status !== "running"
    || ((mode === "exact_resume" || data.mode !== undefined) && data.mode !== mode)) {
    throw new Error("Training attachment response does not identify the requested operation");
  }
  return data as unknown as TrainingWeightAttachResult;
}

/**
 * Carry only project settings from a verified historical job configuration.
 *
 * @param config - Validated retained configuration, or absent legacy data.
 * @returns Settings for provenance display, or null.
 */
export function observedTrainingConfig(
  config: ResolvedTrainingConfig | null,
): StudioProjectTrainingConfig | null {
  if (config === null) return null;
  const preregistration = readTrainingPreregistration(config.preregistration);
  const modelKind = readTrainingModelKind(config.model_kind);
  const targetProfile = readTrainingTargetProfile(config.target_profile);
  return {
    ...(modelKind !== undefined ? { model_kind: modelKind } : {}),
    ...(targetProfile !== undefined ? { target_profile: targetProfile } : {}),
    dataset: config.dataset,
    epochs: config.epochs,
    batch_size: config.batch_size,
    lr: config.lr,
    hidden: [...config.hidden],
    timesteps: config.timesteps,
    // A conversion run records no cell settings; the form keeps the server defaults.
    surrogate: config.surrogate ?? CELL_DEFAULTS.surrogate,
    learn_beta: config.learn_beta ?? CELL_DEFAULTS.learn_beta,
    learn_threshold: config.learn_threshold ?? CELL_DEFAULTS.learn_threshold,
    seed: config.seed,
    max_grad_norm: config.max_grad_norm,
    ...(config.event_data !== undefined ? { event_data: config.event_data } : {}),
    ...(preregistration !== undefined ? { preregistration } : {}),
  };
}
