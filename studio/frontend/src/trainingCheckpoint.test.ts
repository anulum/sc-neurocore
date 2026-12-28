// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for refusing damaged or foreign training checkpoints

import { describe, expect, it } from "vitest";

import {
  parseTrainingCheckpointPayload,
  validateTrainingCheckpointPayload,
} from "./trainingCheckpoint";

const digest = "a".repeat(64);

/**
 * Build a valid checkpoint document, for tests to invalidate one field
 *
 * of at a time.
 *
 * @returns The document, as parsed JSON rather than as a typed
 *   checkpoint, since most cases put something invalid in it.
 */
function checkpointPayload(): Record<string, unknown> {
  return {
    checkpoint_sha256: digest,
    config: {
      batch_size: 32,
      dataset: "synthetic",
      epochs: 4,
      hidden: [128],
      learn_beta: false,
      learn_threshold: true,
      lr: 0.001,
      max_grad_norm: 1,
      surrogate: "atan_surrogate",
      timesteps: 25,
    },
    config_sha256: "b".repeat(64),
    evidence_summary: { action_kind: "studio.training.run" },
    final_metrics: { train_accuracy: 0.75 },
    generated_at_utc: "2026-06-20T12:00:00Z",
    job_id: "sj_training",
    schema_version: "studio.training.checkpoint.v1",
    status: "completed",
    weight_checkpoint: {
      architecture: "64->128->10",
      config_sha256: "b".repeat(64),
      final_metrics: { train_accuracy: 0.75 },
      format: "torch_state_dict",
      framework: "pytorch",
      metadata_artifact: {
        relative_path: "training/model_state.json",
        sha256: "c".repeat(64),
        size_bytes: 512,
      },
      parameter_count: 9610,
      schema_version: "studio.training.weight-checkpoint.v1",
      weights_artifact: {
        relative_path: "training/model_state.pt",
        sha256: "d".repeat(64),
        size_bytes: 4096,
      },
    },
  };
}

describe("training checkpoint import validation", () => {
  it("parses a portable checkpoint payload with weight metadata", () => {
    const parsed = parseTrainingCheckpointPayload(JSON.stringify(checkpointPayload()));

    expect(parsed.schema_version).toBe("studio.training.checkpoint.v1");
    expect(parsed.job_id).toBe("sj_training");
    expect(parsed.config.dataset).toBe("synthetic");
    expect(parsed.weight_checkpoint?.weights_artifact).toEqual({
      relative_path: "training/model_state.pt",
      sha256: "d".repeat(64),
      size_bytes: 4096,
    });
  });

  it("rejects invalid checkpoint JSON before API import", () => {
    expect(() => parseTrainingCheckpointPayload("{not json")).toThrow(
      "Training checkpoint JSON is invalid",
    );
  });

  it("rejects unsupported checkpoint schema versions", () => {
    const payload = checkpointPayload();
    payload.schema_version = "studio.training.checkpoint.v0";

    expect(() => validateTrainingCheckpointPayload(payload)).toThrow(
      "schema_version must be studio.training.checkpoint.v1",
    );
  });

  it("rejects non-finite training config values", () => {
    const payload = checkpointPayload();
    payload.config = { dataset: "synthetic", epochs: Number.NaN };

    expect(() => validateTrainingCheckpointPayload(payload)).toThrow(
      "config.epochs must be a finite number",
    );
  });

  it("rejects forged weight artifact paths", () => {
    const payload = checkpointPayload();
    const weightCheckpoint = payload.weight_checkpoint as Record<string, unknown>;
    weightCheckpoint.weights_artifact = {
      relative_path: "../model_state.pt",
      sha256: "d".repeat(64),
      size_bytes: 4096,
    };

    expect(() => validateTrainingCheckpointPayload(payload)).toThrow(
      "weight_checkpoint.weights_artifact.relative_path must be training/model_state.pt",
    );
  });

  it("rejects uppercase checkpoint digests", () => {
    const payload = checkpointPayload();
    payload.checkpoint_sha256 = "A".repeat(64);

    expect(() => validateTrainingCheckpointPayload(payload)).toThrow(
      "checkpoint_sha256 must be a lowercase SHA-256 digest",
    );
  });

  it("reads a file that names only what it must", () => {
    const { weight_checkpoint, ...payload } = checkpointPayload();
    const { schema_version, weights_artifact } = weight_checkpoint as Record<string, unknown>;
    const least = { ...payload, config: {}, evidence_summary: null, final_metrics: null };

    expect(validateTrainingCheckpointPayload(least)).toEqual(least);
    expect(validateTrainingCheckpointPayload({ ...least, weight_checkpoint: null }).weight_checkpoint).toBeNull();
    const weights = { schema_version, weights_artifact };
    expect(validateTrainingCheckpointPayload({ ...least, weight_checkpoint: weights }).weight_checkpoint).toEqual(weights);
  });

  it.each<[string, Record<string, unknown>, string]>([
    ["a configuration that is a list", { config: [] }, "Training checkpoint config must be a JSON object."],
    ["a data set that is no text", { config: { dataset: 3 } }, "Training checkpoint config.dataset must be a string."],
    ["a switch that is no yes or no", { config: { learn_beta: "yes" } }, "Training checkpoint config.learn_beta must be a boolean."],
    ["layers that are no list", { config: { hidden: 128 } }, "Training checkpoint config.hidden must be a numeric array."],
    ["a layer that is no number", { config: { hidden: [128, "64"] } }, "Training checkpoint config.hidden must be a numeric array."],
    ["no evidence at all", { evidence_summary: undefined }, "Training checkpoint requires evidence_summary."],
    ["evidence that is a text", { evidence_summary: "seen" }, "Training checkpoint evidence_summary must be an object or null."],
    ["a metric that is no number", { final_metrics: { train_accuracy: "0.75" } }, "Training checkpoint final_metrics.train_accuracy must be a finite number."],
    ["an empty job name", { job_id: "" }, "Training checkpoint requires job_id."],
  ])("refuses %s and names the field", (_name, change, message) => {
    expect(() => validateTrainingCheckpointPayload({ ...checkpointPayload(), ...change })).toThrow(new Error(message));
  });

  it.each<[string, Record<string, unknown>, string]>([
    ["weights without a byte", { weights_artifact: { relative_path: "training/model_state.pt", sha256: digest, size_bytes: 0 } },
      "Training checkpoint weight_checkpoint.weights_artifact.size_bytes must be a positive integer."],
    ["half a parameter", { parameter_count: 9610.5 }, "Training checkpoint weight_checkpoint.parameter_count must be a non-negative integer."],
    ["fewer than no parameters", { parameter_count: -1 }, "Training checkpoint weight_checkpoint.parameter_count must be a non-negative integer."],
  ])("refuses %s in the record of the weights", (_name, change, message) => {
    const payload = checkpointPayload();
    payload.weight_checkpoint = { ...(payload.weight_checkpoint as Record<string, unknown>), ...change };
    expect(() => validateTrainingCheckpointPayload(payload)).toThrow(new Error(message));
  });
});
