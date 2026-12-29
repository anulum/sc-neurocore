// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the evidence of a training run

import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";

import type { TrainingConfig, TrainingEpochMetrics } from "./api/client";
import { decodeTrainingJobSummaries, decodeTrainingRecoveryStatus } from "./studioTrainingRecovery";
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
      registeredFiles: "pending",
      jobId: "not submitted",
      latestEpoch: "none",
      replayRoute: "POST /api/training/start",
      status: "idle",
    });
  });

  it("does not advertise files for another run, an imported checkpoint or an unreadable list", () => {
    const current = { job_id: "sj_done", status: "completed", config: null, artifacts: [] };
    expect(buildTrainingEvidenceModel("sj_other", "completed", config, null, [current]).registeredFiles)
      .toBe("unavailable");
    expect(buildTrainingEvidenceModel("sj_done", "checkpoint:completed", config, null, [current]).registeredFiles)
      .toBe("unavailable");
    expect(buildTrainingEvidenceModel("sj_done", "completed", config, null, null).registeredFiles)
      .toBe("unavailable");
    expect(buildTrainingEvidenceModel("sj_done", "failed", config, null, [current]).registeredFiles)
      .toBe("unavailable");
    expect(buildTrainingEvidenceModel("sj_done", "completed", config, null, [current]).registeredFiles)
      .toBe("none registered");
  });

  it("separates a stop awaiting its worker from a cancellation that left no files", () => {
    const pending = { job_id: "sj_run", status: "stopped", config: null, artifacts: null };
    const running = { ...pending, status: "running" };
    expect(buildTrainingEvidenceModel("sj_run", "running", config, null, [running]).registeredFiles).toBe("pending");
    expect(buildTrainingEvidenceModel("sj_run", "stopping", config, null, [running]).registeredFiles).toBe("pending");
    expect(buildTrainingEvidenceModel("sj_run", "stopped", config, null, [running]).registeredFiles).toBe("pending");
    expect(buildTrainingEvidenceModel("sj_run", "stopped", config, null, [pending]).registeredFiles).toBe("pending");
    expect(buildTrainingEvidenceModel("sj_run", "completed", config, null, decodeTrainingJobSummaries([pending]))
      .registeredFiles).toBe("pending");
    expect(buildTrainingEvidenceModel("sj_run", "stopped", config, null, [{ ...pending, artifacts: [] }])
      .registeredFiles).toBe("none registered");
    expect(buildTrainingEvidenceModel("sj_run", "unknown", config, null, [pending]).registeredFiles)
      .toBe("unavailable");
  });

  it("distinguishes a missing inventory from a completed read of an empty inventory", () => {
    const old = { job_id: "sj_old", status: "failed", config: null };
    expect(buildTrainingEvidenceModel("sj_old", "failed", null, null, [old]).registeredFiles).toBe("unavailable");
    expect(buildTrainingEvidenceModel("sj_old", "failed", null, null, [{ ...old, artifacts: null }]).registeredFiles)
      .toBe("unavailable");
    expect(buildTrainingEvidenceModel("sj_old", "failed", null, null, [{ ...old, artifacts: [] }]).registeredFiles)
      .toBe("none registered");
  });

  it("names the registered files in their recorded order alongside the latest epoch", () => {
    const artifacts = ["training/status.json", "training/evidence.json", "training/conversion_report.json"]
      .map((relative_path) => {
        const bytes = Buffer.from(JSON.stringify({ job_id: "sj_training", relative_path }));
        return { relative_path, size_bytes: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex") };
      });
    const job = { job_id: "sj_training", status: "completed", config: null, artifacts };
    const status = decodeTrainingRecoveryStatus(job, "sj_training");
    const retained = decodeTrainingJobSummaries([job]);
    expect(buildTrainingEvidenceModel("sj_training", status, config, latestEpoch, retained)).toEqual({
      actionKind: "studio.training.run",
      classification: "training",
      configSummary: "synthetic, 12 epochs, atan_surrogate, 25 steps",
      registeredFiles: "training/status.json / training/evidence.json / training/conversion_report.json",
      jobId: "sj_training",
      latestEpoch: "3",
      replayRoute: "POST /api/training/start",
      status: "completed",
    });
  });
});
