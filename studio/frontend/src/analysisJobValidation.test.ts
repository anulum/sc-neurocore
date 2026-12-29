// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Analysis job nested validation regressions
import { describe, expect, it } from "vitest";

import type { AnalysisJobKind } from "./api/client";
import {
  validateAnalysisJobReceipt,
  validateAnalysisJobResult,
  validateAnalysisPollRecord,
} from "./analysisJobValidation";

/**
 * Build result metadata declaring the given analysis.
 *
 * @param analysisType - The analysis the result claims to be.
 * @param outputKeys - The fields it claims to carry.
 * @returns The metadata.
 */
function metadata(analysisType: AnalysisJobKind, outputKeys: string[]) {
  return {
    analysis_type: analysisType,
    evidence_classification: "analysis" as const,
    input_sha256: "a".repeat(64),
    output_keys: outputKeys,
    result_sha256: "b".repeat(64),
    schema_version: "studio.analysis-result.v1" as const,
    source: "model" as const,
    status: "completed" as const,
  };
}

const fiCurve = {
  analysis_metadata: metadata("fi_curve", ["currents", "rates"]),
  currents: [0, 1, 2],
  rates: [0, 5, 10],
};

const bifurcation = {
  analysis_metadata: metadata("bifurcation", ["param_name", "param_values", "attractors"]),
  attractors: [[1], [2], [3]],
  param_name: "tau_m",
  param_values: [5, 10, 15],
};

const heatmap = {
  analysis_metadata: metadata("heatmap", ["param_x", "rates"]),
  param_x: "tau_m",
  param_y: "R",
  rate_max: 10,
  rate_min: 0,
  rates: [
    [0, 1],
    [2, 3],
  ],
  x_values: [1, 2],
  y_values: [3, 4],
};

const sensitivity = {
  analysis_metadata: metadata("sensitivity", ["base_rate", "sensitivities"]),
  base_rate: 5,
  sensitivities: [
    { param: "tau_m", rate_minus: 4, rate_plus: 6, sensitivity: 0.4 },
  ],
};

describe("validateAnalysisJobResult by kind", () => {
  it("accepts valid completion for all four analysis kinds", () => {
    expect(validateAnalysisJobResult(fiCurve, "fi_curve").ok).toBe(true);
    expect(validateAnalysisJobResult(bifurcation, "bifurcation").ok).toBe(true);
    expect(validateAnalysisJobResult(heatmap, "heatmap").ok).toBe(true);
    expect(validateAnalysisJobResult(sensitivity, "sensitivity").ok).toBe(true);
  });

  it("hands a result on with every field it came with, also one that it does not read", () => {
    const later = { added_later: "kept" };
    for (const [kind, body] of [
      ["fi_curve", fiCurve],
      ["bifurcation", bifurcation],
      ["heatmap", { ...heatmap, randomness: { ...later, seed: 7 } }],
      ["sensitivity", { ...sensitivity, sensitivities: sensitivity.sensitivities.map((row) => ({ ...later, ...row })) }],
    ] as const) {
      const result = { ...later, ...body, analysis_metadata: { ...later, ...body.analysis_metadata } };
      expect(validateAnalysisJobResult(result, kind)).toEqual({ ok: true, value: result });
    }
  });

  it("keeps the server's classification of each swept point, its state and its drive", () => {
    const classified = {
      ...bifurcation,
      attractor_kinds: ["fixed_point", "extrema", "insufficient_samples"],
      variable: "v",
      protocol: "constant",
    };
    const parsed = validateAnalysisJobResult(classified, "bifurcation");
    expect(parsed.ok).toBe(true);
    expect(parsed.ok && parsed.value).toMatchObject({
      attractor_kinds: ["fixed_point", "extrema", "insufficient_samples"],
      variable: "v",
      protocol: "constant",
    });
  });

  it("refuses a classification of the wrong length or an unknown kind", () => {
    expect(validateAnalysisJobResult({ ...bifurcation, attractor_kinds: ["extrema"] }, "bifurcation"))
      .toEqual({ ok: false, error: "bifurcation_attractor_kinds_invalid" });
    expect(validateAnalysisJobResult({ ...bifurcation, attractor_kinds: ["extrema", "chaos", "extrema"] }, "bifurcation"))
      .toEqual({ ok: false, error: "bifurcation_attractor_kinds_invalid" });
    expect(validateAnalysisJobResult({ ...bifurcation, variable: 3 }, "bifurcation"))
      .toEqual({ ok: false, error: "bifurcation_variable_invalid" });
  });

  it("rejects malformed nested result fields fail-closed", () => {
    expect(
      validateAnalysisJobResult(
        { ...fiCurve, currents: [0, "x"] },
        "fi_curve",
      ).ok,
    ).toBe(false);
    expect(
      validateAnalysisJobResult(
        {
          ...fiCurve,
          analysis_metadata: {
            ...fiCurve.analysis_metadata,
            analysis_type: "heatmap",
          },
        },
        "fi_curve",
      ).ok,
    ).toBe(false);
    expect(
      validateAnalysisJobResult(
        {
          ...fiCurve,
          analysis_metadata: {
            ...fiCurve.analysis_metadata,
            input_sha256: "short",
          },
        },
        "fi_curve",
      ).ok,
    ).toBe(false);
    expect(
      validateAnalysisJobResult(
        { ...heatmap, rates: [[0, 1, 2]] },
        "heatmap",
      ).ok,
    ).toBe(false);
  });
});

/**
 * Build a valid job envelope, for cases to invalidate one field of at a time.
 *
 * @param overrides - The fields to change or remove.
 * @returns The envelope, as parsed JSON rather than as a typed record, since
 *   most cases put something invalid in it.
 */
function jobEnvelope(overrides: Record<string, unknown> = {}) {
  return {
    artifacts: [],
    created_at_utc: "2026-07-19T00:00:00Z",
    error: null,
    execution_model: "thread",
    finished_at_utc: null,
    job_id: "sj_a1",
    kind: "analysis",
    owner: "studio",
    request_id: null,
    result: null,
    started_at_utc: null,
    status: "pending",
    ...overrides,
  };
}

describe("receipt and poll binding", () => {
  const receipt = {
    analysis: "fi_curve",
    execution_mode: "async_job",
    job_id: "sj_a1",
    schema_version: "studio.analysis.job.v1",
    status_route: "/api/analysis/jobs/sj_a1",
    job: jobEnvelope(),
  };

  it("rejects receipt analysis/id/kind mismatches", () => {
    expect(validateAnalysisJobReceipt(receipt, "fi_curve").ok).toBe(true);
    expect(validateAnalysisJobReceipt(receipt, "heatmap").ok).toBe(false);
    expect(
      validateAnalysisJobReceipt(
        { ...receipt, job: jobEnvelope({ kind: "model_scan" }) },
        "fi_curve",
      ).ok,
    ).toBe(false);
    expect(
      validateAnalysisJobReceipt(
        { ...receipt, job: jobEnvelope({ job_id: "sj_other" }) },
        "fi_curve",
      ).ok,
    ).toBe(false);
  });

  it("rejects poll id/kind mismatches", () => {
    expect(
      validateAnalysisPollRecord(
        jobEnvelope({ status: "running" }),
        "sj_a1",
      ).ok,
    ).toBe(true);
    expect(
      validateAnalysisPollRecord(
        jobEnvelope({ job_id: "sj_other", status: "running" }),
        "sj_a1",
      ).ok,
    ).toBe(false);
    expect(
      validateAnalysisPollRecord(
        jobEnvelope({ kind: "model_scan", status: "running" }),
        "sj_a1",
      ).ok,
    ).toBe(false);
  });

  it("accepts recovery statuses but refuses an unrecognised status", () => {
    for (const status of ["interrupted", "unknown"]) {
      const parsed = validateAnalysisPollRecord(jobEnvelope({ status }), "sj_a1");
      expect(parsed.ok).toBe(true);
      if (parsed.ok) expect(parsed.value.status).toBe(status);
    }
    expect(validateAnalysisPollRecord(jobEnvelope({ status: "recovered" }), "sj_a1")).toEqual({
      ok: false,
      error: "analysis_poll_job_status_invalid",
    });
  });

  it("rejects fail-open envelopes: empty artifacts, invalid model, nullables, metrics", () => {
    expect(
      validateAnalysisJobReceipt(
        {
          ...receipt,
          job: jobEnvelope({ artifacts: [{}] }),
        },
        "fi_curve",
      ).ok,
    ).toBe(false);
    expect(
      validateAnalysisJobReceipt(
        {
          ...receipt,
          job: jobEnvelope({ execution_model: "fiber" }),
        },
        "fi_curve",
      ).ok,
    ).toBe(false);
    expect(
      validateAnalysisJobReceipt(
        {
          ...receipt,
          job: jobEnvelope({ created_at_utc: 1 }),
        },
        "fi_curve",
      ).ok,
    ).toBe(false);
    expect(
      validateAnalysisJobReceipt(
        {
          ...receipt,
          job: jobEnvelope({ error: 12 }),
        },
        "fi_curve",
      ).ok,
    ).toBe(false);
    expect(
      validateAnalysisJobReceipt(
        {
          ...receipt,
          job: jobEnvelope({ result: "nope" }),
        },
        "fi_curve",
      ).ok,
    ).toBe(false);
    expect(
      validateAnalysisJobReceipt(
        { ...receipt, projected_simulations: "many" },
        "fi_curve",
      ).ok,
    ).toBe(false);
    expect(
      validateAnalysisPollRecord(
        jobEnvelope({ artifacts: [{}], status: "running" }),
        "sj_a1",
      ).ok,
    ).toBe(false);
  });
});

describe("completed analysis evidence", () => {
  it("rejects an absent response and missing metadata separately", () => {
    expect(validateAnalysisJobResult(null, "fi_curve")).toEqual({ ok: false, error: "analysis_result_not_object" });
    expect(validateAnalysisJobResult({}, "fi_curve")).toEqual({ ok: false, error: "analysis_metadata_missing" });
  });

  it.each([
    ["schema_version", "studio.analysis-result.v2", "schema_mismatch"],
    ["evidence_classification", "simulation", "class_invalid"],
    ["status", "running", "status_invalid"],
    ["analysis_type", "sensitivity", "type_mismatch"],
    ["source", "unverified", "source_invalid"],
    ["input_sha256", "x".repeat(64), "input_sha256_invalid"],
    ["result_sha256", "a".repeat(63), "result_sha256_invalid"],
    ["output_keys", "rates", "output_keys_invalid"],
    ["output_keys", ["rates", " "], "output_keys_invalid"],
  ] as const)("rejects invalid %s (%j) before interpreting rates", (key, value, code) => {
    const result = { ...fiCurve, analysis_metadata: { ...fiCurve.analysis_metadata, [key]: value } };
    expect(validateAnalysisJobResult(result, "fi_curve")).toEqual({ ok: false, error: `analysis_metadata_${code}` });
  });

  it.each([
    [{ currents: null }, "currents_invalid"],
    [{ rates: [1, NaN, 3] }, "rates_invalid"],
    [{ rates: [1, -1, 3] }, "rates_invalid"],
    [{ rates: [1] }, "length_mismatch"],
  ] as const)("refuses an unplottable current response %j", (change, code) => {
    expect(validateAnalysisJobResult({ ...fiCurve, ...change }, "fi_curve"))
      .toEqual({ ok: false, error: `fi_curve_${code}` });
  });

  it.each([
    [{ param_name: " " }, "param_name_invalid"],
    [{ param_values: [Infinity] }, "param_values_invalid"],
    [{ attractors: null }, "attractors_invalid"],
    [{ attractors: [[1], [2], [null]] }, "attractors_invalid"],
    [{ attractors: [[1]] }, "length_mismatch"],
    [{ protocol: " " }, "protocol_invalid"],
    [{ variable: 2 }, "variable_invalid"],
    [{ attractor_kinds: "fixed_point" }, "attractor_kinds_invalid"],
    [{ attractor_kinds: [] }, "attractor_kinds_invalid"],
    [{ attractor_kinds: ["fixed_point", "fixed_point", "unknown"] }, "attractor_kinds_invalid"],
  ] as const)("refuses ambiguous sweep evidence %j", (change, code) => {
    expect(validateAnalysisJobResult({ ...bifurcation, ...change }, "bifurcation"))
      .toEqual({ ok: false, error: `bifurcation_${code}` });
  });

  it.each([null, 0, 9223372036854775807n])("keeps heatmap replay seed %s exact", (seed) => {
    expect(validateAnalysisJobResult({ ...heatmap, randomness: { seed } }, "heatmap"))
      .toMatchObject({ ok: true, value: { randomness: { seed } } });
  });

  it.each([null, {}, { seed: -1 }, { seed: "42" }, { seed: 2n ** 63n }])(
    "refuses an invalid heatmap trial %s", (randomness) => {
      expect(validateAnalysisJobResult({ ...heatmap, randomness }, "heatmap"))
        .toEqual({ ok: false, error: "heatmap_randomness_invalid" });
    },
  );

  it.each([
    [{ param_x: "" }, "param_names_invalid"],
    [{ param_y: "" }, "param_names_invalid"],
    [{ param_y: heatmap.param_x }, "param_names_invalid"],
    [{ x_values: null }, "x_values_invalid"],
    [{ y_values: ["3", 4] }, "y_values_invalid"],
    [{ rate_min: null }, "rate_bounds_invalid"],
    [{ rate_max: Infinity }, "rate_bounds_invalid"],
    [{ rate_min: -1 }, "rate_bounds_invalid"],
    [{ rate_max: -1 }, "rate_bounds_invalid"],
    [{ rates: null }, "rates_invalid"],
    [{ rates: [[1, null]] }, "rates_invalid"],
    [{ rates: [[1]] }, "rates_width_mismatch"],
    [{ rates: [[1, 2]] }, "rates_height_mismatch"],
    [{ rate_min: 1 }, "rates_invalid"],
    [{ rate_max: 2 }, "rates_invalid"],
  ] as const)("rejects inconsistent heatmap coordinates or scale %j", (change, code) => {
    expect(validateAnalysisJobResult({ ...heatmap, ...change }, "heatmap"))
      .toEqual({ ok: false, error: `heatmap_${code}` });
  });
});

describe("rate elasticity domain", () => {
  const measured = { param: "tau", sensitivity: 0, rate_minus: 5, rate_plus: 5 };
  const silent = { param: "tau", sensitivity: null, reason: "no spikes", base_rate: 0, rate_minus: 0, rate_plus: 1 };
  const zero = { param: "offset", sensitivity: null, reason: "zero parameter" };

  it("keeps measured zero distinct from an undefined perturbation", () => {
    const result = { ...sensitivity, sensitivities: [measured, zero] };
    expect(validateAnalysisJobResult(result, "sensitivity")).toEqual({ ok: true, value: result });
  });

  it("preserves the measured pair and reason when the baseline is silent", () => {
    const result = { ...sensitivity, base_rate: 0, sensitivities: [silent, zero] };
    expect(validateAnalysisJobResult(result, "sensitivity")).toEqual({ ok: true, value: result });
  });

  it.each([
    [{ base_rate: -1 }, "base_rate_invalid"],
    [{ base_rate: null }, "base_rate_invalid"],
    [{ sensitivities: {} }, "list_invalid"],
    [{ sensitivities: [null] }, "entry_invalid"],
    [{ sensitivities: [{ ...measured, param: " " }] }, "param_invalid"],
    [{ sensitivities: [{ ...measured, base_rate: 4 }] }, "base_rate_invalid"],
    [{ sensitivities: [{ ...measured, sensitivity: -1 }] }, "value_invalid"],
    [{ sensitivities: [{ ...measured, sensitivity: Infinity }] }, "value_invalid"],
    [{ sensitivities: [{ ...measured, reason: "undefined" }] }, "value_invalid"],
    [{ base_rate: 0, sensitivities: [measured] }, "value_invalid"],
    [{ sensitivities: [{ ...zero, reason: " " }] }, "reason_invalid"],
    [{ sensitivities: [{ ...silent, base_rate: 5 }] }, "value_invalid"],
    [{ base_rate: 0, sensitivities: [{ ...zero, rate_plus: 1 }] }, "rates_invalid"],
    [{ base_rate: 0, sensitivities: [{ ...zero, rate_minus: 1 }] }, "rates_invalid"],
    [{ sensitivities: [{ ...measured, rate_minus: -1 }] }, "rates_invalid"],
    [{ sensitivities: [{ ...measured, rate_plus: -1 }] }, "rates_invalid"],
  ] as const)("refuses inconsistent elasticity evidence %j", (change, code) => {
    expect(validateAnalysisJobResult({ ...sensitivity, ...change }, "sensitivity"))
      .toEqual({ ok: false, error: `sensitivity_${code}` });
  });
});

it("refuses an unknown job even if a newer service returns matching metadata", () => {
  const kind = "future_analysis" as AnalysisJobKind;
  expect(validateAnalysisJobResult({ ...fiCurve, analysis_metadata: metadata(kind, ["rates"]) }, kind))
    .toEqual({ ok: false, error: "analysis_kind_unsupported:future_analysis" });
});
