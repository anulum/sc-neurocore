// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio training store state helper tests
import { describe, expect, it } from "vitest";

import type {
  TrainingCheckpointImportResponse,
  TrainingEpochMetrics,
  TrainingWeightRestorePlan,
} from "./api/client";
import { trainingRequestBody } from "./trainingRequest";
import { studioTrainingKey } from "./studioExperimentKey";
import { readEventTrainingData } from "./studioEventTrainingData";
import eventData from "./studioEventTrainingData.fixture.json";
import type { StudioProjectTrainingConfig } from "./studioProjectState";
import {
  trainingConfigUpdatedState,
  trainingCheckpointImportedState,
  trainingEpochAppendedState,
  trainingExportSuccessState,
  trainingFailureState,
  trainingPreconditionErrorState,
  trainingStartedState,
  trainingStartState,
  trainingStopResultState,
  trainingStreamDisconnectedState,
  trainingStreamErrorState,
  trainingSurrogatesLoadedState,
  trainingTerminalState,
  trainingWeightAttachLoadedState,
  trainingWeightLiveAttachLoadedState,
  trainingWeightMaterializationLoadedState,
  trainingWeightRestoreVerificationLoadedState,
  trainingWeightRestoreVerificationStartState,
} from "./trainingStoreState";
import type {
  TrainingWeightAttachResult,
  TrainingWeightLiveAttachResult,
  TrainingWeightRestoreResult,
} from "./api/client";
import type { TrainingWeightRestoreVerification } from "./trainingRestore";

const trainingConfig: StudioProjectTrainingConfig = {
  batch_size: 64,
  dataset: "synthetic",
  epochs: 10,
  hidden: [128],
  learn_beta: false,
  learn_threshold: false,
  lr: 0.001,
  surrogate: "atan_surrogate",
  timesteps: 25,
};

const metrics: TrainingEpochMetrics = {
  epoch: 1,
  layer_spike_rates: { hidden: 0.2 },
  param_snapshot: { beta: 0.9 },
  train_accuracy: 0.8,
  train_loss: 0.4,
  val_accuracy: 0.75,
  val_loss: 0.5,
};

/**
 * A weight-restore plan.
 *
 * @returns The fixture.
 */
function restorePlan(): TrainingWeightRestorePlan {
  return {
    architecture: "snn",
    artifact_route_template: "/api/studio/jobs/{job_id}/artifacts/{artifact_path}",
    config_sha256: "c".repeat(64),
    format: "torch-state-dict",
    framework: "torch",
    loader_policy: "download_from_authenticated_artifact_route_and_verify_sha256",
    metadata_artifact: {
      relative_path: "training/model_state.json",
      sha256: "a".repeat(64),
      size_bytes: 64,
    },
    parameter_count: 128,
    restore_ready: true,
    schema_version: "studio.training.weight-restore-plan.v1",
    source_job_id: "sj_training",
    source_status: "completed",
    weights_artifact: {
      relative_path: "training/model_state.pt",
      sha256: "b".repeat(64),
      size_bytes: 256,
    },
  };
}

/**
 * What importing a checkpoint returned.
 *
 * @returns The fixture.
 */
function importedCheckpoint(): TrainingCheckpointImportResponse {
  return {
    config: { epochs: 5, lr: 0.002 },
    config_sha256: "c".repeat(64),
    imported_schema_version: "studio.training.checkpoint.v1",
    source_job_id: "sj_training",
    source_status: "completed",
    source_weight_checkpoint: null,
    weight_restore_plan: restorePlan(),
  };
}

describe("training store state helpers", () => {
  it("builds surrogate and training lifecycle patches", () => {
    expect(trainingSurrogatesLoadedState([{ available: true, name: "atan" }])).toEqual({
      trainingSurrogates: [{ available: true, name: "atan" }],
    });
    expect(trainingStartState()).toEqual({
      activeTab: "train",
      error: null,
      trainingEpochs: [],
      trainingJobId: null,
      trainingObservedConfig: null,
      trainingPreregistrationVerdict: null,
      trainingConversionResult: null,
      trainingStatus: "starting",
      trainingRunNotice: null,
      trainingWeightRestorePlan: null,
      trainingWeightRestoreVerification: null,
      trainingWeightAttach: null,
      trainingWeightLiveAttach: null,
      trainingLiveAttachOutcome: null,
    });
    expect(trainingStartedState("sj_training")).toEqual({
      trainingJobId: "sj_training",
      trainingStatus: "running",
    });
    expect(trainingStopResultState("stopping")).toEqual({ trainingStatus: "stopping" });
    expect(trainingStopResultState("completed")).toEqual({ trainingStatus: "completed" });
  });

  it("builds stream update patches", () => {
    expect(trainingEpochAppendedState([], metrics)).toEqual({ trainingEpochs: [metrics] });
    expect(trainingTerminalState("completed")).toEqual({ trainingStatus: "completed" });
    expect(trainingTerminalState("interrupted")).toEqual({ trainingStatus: "interrupted" });
    expect(trainingStreamErrorState("diverged")).toEqual({
      trainingRunNotice: "diverged",
      trainingStatus: "failed",
    });
    expect(trainingStreamDisconnectedState()).toEqual({ trainingStatus: "disconnected" });
  });

  it("starts a checkpoint's spiking run even after a conversion with a target and criterion", () => {
    const current: StudioProjectTrainingConfig = {
      ...trainingConfig, model_kind: "qcfs_conversion", target_profile: "ice40_up5k",
      preregistration: { metric: "conversion_accuracy_drop", threshold: 0.1, rationale: "conversion" },
    };
    const expected = { ...trainingConfig, epochs: 2, seed: 0, max_grad_norm: 1 };
    const config = { ...expected, schema_version: "studio.training-config.v1" };
    const patch = trainingCheckpointImportedState(current, { ...importedCheckpoint(), config });
    expect(trainingRequestBody(patch.trainingConfig)).toStrictEqual(expected);
    expect(studioTrainingKey(patch.trainingConfig)).toBe(studioTrainingKey(expected));
    expect(current.model_kind).toBe("qcfs_conversion");
  });

  it("rejects an incomplete snapshot instead of filling gaps from the active form", () => {
    const config = { schema_version: "studio.training-config.v1", epochs: 2 };
    expect(() => trainingCheckpointImportedState(trainingConfig, { ...importedCheckpoint(), config }))
      .toThrow("Training checkpoint configuration is invalid");
  });

  it("restores a conversion without inheriting event data or the previous cell settings", () => {
    const applied = readEventTrainingData(eventData, "nmnist", 4);
    if (applied === undefined) throw new Error("the event fixture no longer reads");
    const current = { ...trainingConfig, dataset: "nmnist", timesteps: 4, event_data: applied, learn_beta: true };
    const expected = {
      model_kind: "qcfs_conversion" as const, target_profile: "ice40_up5k", dataset: "synthetic",
      epochs: 2, batch_size: 32, lr: 0.002, hidden: [16], timesteps: 4, seed: 1, max_grad_norm: 0,
    };
    const config = { ...expected, schema_version: "studio.training-config.v1" };
    const patch = trainingCheckpointImportedState(current, { ...importedCheckpoint(), config });
    expect(trainingRequestBody(patch.trainingConfig)).toStrictEqual(expected);
    expect(patch.trainingConfig.learn_beta).toBe(false);
    expect(patch.trainingConfig.hidden).not.toBe(config.hidden);
  });

  it("builds checkpoint import and restore-verification patches", () => {
    const imported = importedCheckpoint();
    const verification: TrainingWeightRestoreVerification = {
      actual_sha256: "b".repeat(64),
      expected_sha256: "b".repeat(64),
      relative_path: "training/model_state.pt",
      size_bytes: 256,
      source_job_id: "sj_training",
      status: "verified",
      verified_at_utc: "2026-06-21T09:30:00Z",
    };

    expect(trainingCheckpointImportedState(trainingConfig, imported)).toEqual({
      activeTab: "train",
      trainingCheckpointNotice: null,
      trainingConfig: { ...trainingConfig, epochs: 5, lr: 0.002 },
      trainingEpochs: [],
      trainingJobId: "sj_training",
      trainingStatus: "checkpoint:completed",
      trainingRunNotice: null,
      trainingObservedConfig: null,
      trainingExperimentKey: null,
      trainingConversionResult: null,
      trainingPreregistrationVerdict: null,
      trainingWeightMaterialization: null,
      trainingWeightAttach: null,
      trainingWeightLiveAttach: null,
      trainingLiveAttachOutcome: null,
      trainingWeightRestorePlan: imported.weight_restore_plan,
      trainingWeightRestoreVerification: null,
    });
    expect(trainingWeightRestoreVerificationStartState()).toEqual({
      error: null,
      trainingWeightRestoreVerification: null,
    });
    expect(trainingWeightRestoreVerificationLoadedState(verification)).toEqual({
      trainingWeightRestoreVerification: verification,
    });
  });

  it("loads server weight materialization evidence and clears errors", () => {
    const materialization: TrainingWeightRestoreResult = {
      artifacts: [
        { relative_path: "training/weight-restore.json", sha256: "f".repeat(64), size_bytes: 256 },
      ],
      evidence_classification: "training",
      job_id: "sj_restore",
      materialization: {
        architecture: "64->128->10",
        config_sha256: "7".repeat(64),
        format: "torch_state_dict",
        framework: "pytorch",
        loaded_key_count: 6,
        metadata_sha256: "8".repeat(64),
        parameter_count: 9610,
        schema_version: "studio.training.weight-materialization.v1",
        source_job_id: "sj_training",
        weights_sha256: "9".repeat(64),
      },
      schema_version: "studio.training.weight-restore.v1",
      source_job_id: "sj_training",
      source_status: "completed",
      status: "completed",
    };

    expect(trainingWeightMaterializationLoadedState(materialization)).toEqual({
      error: null,
      trainingWeightMaterialization: materialization,
    });
  });

  it("loads warm-start weight attach evidence and clears errors", () => {
    const attach: TrainingWeightAttachResult = {
      architecture_fingerprint: "c".repeat(64),
      job_id: "sj_attach",
      source_job_id: "sj_training",
      status: "running",
    };

    expect(trainingWeightAttachLoadedState(attach)).toEqual({
      error: null,
      trainingWeightAttach: attach,
    });
  });

  it("loads live weight attach request state and clears errors", () => {
    const liveAttach: TrainingWeightLiveAttachResult = {
      architecture_fingerprint: "d".repeat(64),
      source_job_id: "sj_source",
      status: "attach_requested",
      target_job_id: "sj_running",
    };

    expect(trainingWeightLiveAttachLoadedState(liveAttach)).toEqual({
      error: null,
      trainingWeightLiveAttach: liveAttach,
      trainingLiveAttachOutcome: null,
    });
  });

  it("updates training config through typed field patches", () => {
    expect(trainingConfigUpdatedState(trainingConfig, "epochs", 20)).toEqual({
      trainingConfig: { ...trainingConfig, epochs: 20 },
    });
    expect(trainingConfigUpdatedState(trainingConfig, "learn_beta", true)).toEqual({
      trainingConfig: { ...trainingConfig, learn_beta: true },
    });
    expect(trainingConfigUpdatedState(trainingConfig, "hidden", [256, 128])).toEqual({
      trainingConfig: { ...trainingConfig, hidden: [256, 128] },
    });
  });

  it.each([
    "model_kind", "target_profile", "seed", "max_grad_norm", "event_data", "preregistration",
  ] as const)("removes the optional %s when it is cleared, so the configuration can still be sealed", (key) => {
    // Every optional setting set, as after a conversion run with a criterion and an event declaration.
    const applied = readEventTrainingData(eventData, "nmnist", 4);
    if (applied === undefined) throw new Error("the event fixture no longer reads");
    const full: StudioProjectTrainingConfig = {
      ...trainingConfig,
      dataset: "nmnist",
      timesteps: 4,
      model_kind: "qcfs_conversion",
      target_profile: "ice40_up5k",
      seed: 7,
      max_grad_norm: 1,
      event_data: applied,
      preregistration: { metric: "val_accuracy", threshold: 0.5, rationale: "" },
    };
    const { trainingConfig: cleared } = trainingConfigUpdatedState(full, key, undefined);
    // An undefined value has no JSON form and the training key seals the configuration, so a kept key blanked the
    // Studio once a run had completed.
    expect(Object.hasOwn(cleared, key)).toBe(false);
    expect(() => studioTrainingKey(cleared)).not.toThrow();
    expect(cleared).toEqual(Object.fromEntries(Object.entries(full).filter(([name]) => name !== key)));
  });

  it("builds failure and export-success patches", () => {
    expect(trainingFailureState(new Error("training offline"), "fallback")).toEqual({
      error: "training offline",
    });
    expect(trainingFailureState("bad", "fallback", { markFailed: true })).toEqual({
      error: "fallback",
      trainingStatus: "failed",
    });
    expect(trainingPreconditionErrorState("No training weight restore plan is available."))
      .toEqual({ error: "No training weight restore plan is available." });
    expect(trainingExportSuccessState()).toEqual({ error: null });
  });
});
