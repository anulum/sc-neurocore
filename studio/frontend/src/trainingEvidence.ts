// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — What the evidence strip says about a training run

import { countText } from "./countText";
import { isTrainingTerminalStatus } from "./studioTrainingRecovery";
import type { TrainingConfig, TrainingEpochMetrics, TrainingJobSummary } from "./api/client";

/** What the evidence strip states about a training run. */
export interface TrainingEvidenceModel {
  actionKind: string;
  classification: string;
  configSummary: string;
  registeredFiles: string;
  jobId: string;
  latestEpoch: string;
  replayRoute: string;
  status: string;
}

/**
 * Describe only files that belong to the selected run and its current outcome.
 *
 * A worker can signal the end before the service has filed its results. A
 * stopped run can also still be waiting for the worker to hand them over.
 *
 * @param jobId - Selected run.
 * @param status - What the monitor currently reports.
 * @param jobs - The retained runs, or null after a failed read.
 * @returns A file list or the reason no list can be shown yet.
 */
function registeredFiles(jobId: string, status: string, jobs: readonly TrainingJobSummary[] | null): string {
  if (jobs === null) return "unavailable";
  if (status === "running" || status === "stopping") return "pending";
  if (!isTrainingTerminalStatus(status)) return "unavailable";
  const row = jobs.find((job) => job.job_id === jobId);
  if (row?.status === "running" || row?.status === "stopping") return "pending";
  if (row?.status !== status || row.artifacts === undefined) return "unavailable";
  if (row.artifacts === null) return status === "stopped" ? "pending" : "unavailable";
  return row.artifacts.map((file) => file.relative_path).join(" / ") || "none registered";
}

/**
 * Describe a training run for its evidence strip.
 *
 * A run that has not been submitted shows `not submitted` and `pending`
 * rather than blanks, so the strip distinguishes a run that has not
 * started from one whose evidence failed to load.
 *
 * @param jobId - The job, once there is one.
 * @param status - Where the run is.
 * @param config - The parts of the configuration worth stating.
 * @param latestEpoch - The most recent epoch's metrics, if any.
 * @param jobs - The current retained runs, or null if the last read failed.
 * @returns What the strip should state.
 */
export function buildTrainingEvidenceModel(
  jobId: string | null,
  status: string,
  config: Pick<TrainingConfig, "model_kind" | "dataset" | "epochs" | "surrogate" | "timesteps"> | null,
  latestEpoch: TrainingEpochMetrics | null,
  jobs: readonly TrainingJobSummary[] | null = [],
): TrainingEvidenceModel {
  const submitted = jobId !== null && jobId.length > 0;
  return {
    actionKind: "studio.training.run",
    classification: "training",
    configSummary: config === null ? "not recorded" :
      `${config.dataset}, ${countText(config.epochs, "epoch")}, ${
        config.model_kind === "qcfs_conversion" ? "QCFS conversion" : config.surrogate ?? "default surrogate"
      }, ${countText(config.timesteps, "step")}`,
    registeredFiles: submitted ? registeredFiles(jobId, status, jobs) : "pending",
    jobId: submitted ? jobId : "not submitted",
    latestEpoch: latestEpoch === null ? "none" : String(latestEpoch.epoch),
    replayRoute: "POST /api/training/start",
    status,
  };
}
