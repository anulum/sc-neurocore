// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — What the evidence strip says about a training run

import { countText } from "./countText";
import type { TrainingConfig, TrainingEpochMetrics } from "./api/client";

/** What the evidence strip states about a training run. */
export interface TrainingEvidenceModel {
  actionKind: string;
  classification: string;
  configSummary: string;
  evidenceArtifact: string;
  jobId: string;
  latestEpoch: string;
  replayRoute: string;
  status: string;
  statusArtifact: string;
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
 * @returns What the strip should state.
 */
export function buildTrainingEvidenceModel(
  jobId: string | null,
  status: string,
  config: Pick<TrainingConfig, "model_kind" | "dataset" | "epochs" | "surrogate" | "timesteps"> | null,
  latestEpoch: TrainingEpochMetrics | null,
): TrainingEvidenceModel {
  const submitted = jobId !== null && jobId.length > 0;
  return {
    actionKind: "studio.training.run",
    classification: "training",
    configSummary: config === null ? "not recorded" :
      `${config.dataset}, ${countText(config.epochs, "epoch")}, ${
        config.model_kind === "qcfs_conversion" ? "QCFS conversion" : config.surrogate ?? "default surrogate"
      }, ${countText(config.timesteps, "step")}`,
    evidenceArtifact: submitted ? "training/evidence.json" : "pending",
    jobId: submitted ? jobId : "not submitted",
    latestEpoch: latestEpoch === null ? "none" : String(latestEpoch.epoch),
    replayRoute: "POST /api/training/start",
    status,
    statusArtifact: submitted ? "training/status.json" : "pending",
  };
}
