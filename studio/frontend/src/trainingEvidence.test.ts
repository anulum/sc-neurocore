// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the evidence of a training run

import { describe, expect, it } from "vitest";

import type { TrainingConfig, TrainingEpochMetrics } from "./api/client";
import { buildTrainingEvidenceModel } from "./trainingEvidence";

const config: Pick<TrainingConfig, "model_kind" | "dataset" | "epochs" | "surrogate" | "timesteps"> = {
  dataset: "synthetic",
  epochs: 12,
  surrogate: "atan_surrogate",
  timesteps: 25,
};

const latestEpoch: TrainingEpochMetrics = {
  epoch: 3,
  layer_spike_rates: { hidden: 0.12 },
  param_snapshot: { beta: 0.9 },
  train_accuracy: 0.8,
  train_loss: 0.2,
  val_accuracy: 0.75,
  val_loss: 0.3,
};

describe("training evidence model", () => {
  it("does not attribute current project settings to an old retained run", () => {
    expect(buildTrainingEvidenceModel("sj_old", "interrupted", null, null).configSummary)
      .toBe("not recorded");
  });

  it("names a conversion run's route instead of a surrogate it never used", () => {
    expect(buildTrainingEvidenceModel(null, "idle", { ...config, model_kind: "qcfs_conversion" }, null)
      .configSummary).toBe("synthetic, 12 epochs, QCFS conversion, 25 steps");
    const unnamed = { dataset: "synthetic", epochs: 12, timesteps: 25 };
    expect(buildTrainingEvidenceModel(null, "idle", unnamed, null).configSummary)
      .toBe("synthetic, 12 epochs, default surrogate, 25 steps");
    expect(buildTrainingEvidenceModel(null, "idle", { ...unnamed, epochs: 1, timesteps: 1 }, null).configSummary)
      .toBe("synthetic, 1 epoch, default surrogate, 1 step");
  });

  it("describes the pending training action-evidence contract before submission", () => {
    expect(buildTrainingEvidenceModel(null, "idle", config, null)).toEqual({
      actionKind: "studio.training.run",
      classification: "training",
      configSummary: "synthetic, 12 epochs, atan_surrogate, 25 steps",
      evidenceArtifact: "pending",
      jobId: "not submitted",
      latestEpoch: "none",
      replayRoute: "POST /api/training/start",
      status: "idle",
      statusArtifact: "pending",
    });
  });

  it("describes submitted training job evidence artifacts and latest epoch", () => {
    expect(buildTrainingEvidenceModel("sj_training", "completed", config, latestEpoch)).toEqual({
      actionKind: "studio.training.run",
      classification: "training",
      configSummary: "synthetic, 12 epochs, atan_surrogate, 25 steps",
      evidenceArtifact: "training/evidence.json",
      jobId: "sj_training",
      latestEpoch: "3",
      replayRoute: "POST /api/training/start",
      status: "completed",
      statusArtifact: "training/status.json",
    });
  });
});
