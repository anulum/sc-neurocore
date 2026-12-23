// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Fail-closed runtime guards for analysis job payloads

/**
 * Checking that a finished analysis returned the analysis that was asked for.
 *
 * A completed job is the dangerous case. A failed job is obvious; a job that
 * succeeds and returns the wrong shape gets plotted. So the result is read
 * twice: its metadata must declare the analysis that was requested, and its
 * body must have that analysis's fields, with every number finite and every
 * paired list the same length as its partner.
 *
 * The length checks are not pedantry. An f-I curve whose currents and rates
 * differ in length draws a line through points that were never measured
 * together, and nothing downstream would notice.
 *
 * A result that passes is handed on with everything it came with, fields this
 * build does not read included. Its evidence receipt seals the whole of it, so
 * a result with one field left out no longer matches its own receipt.
 *
 * Refusals are stable identifiers naming the field, so the panel can say what
 * was wrong with a result rather than only that something was.
 */

import type {
  AnalysisJobKind,
  AnalysisJobResult,
  AnalysisResultMetadata,
  AttractorKind,
  BifurcationResponse,
  FICurveResponse,
  HeatmapResponse,
  SensitivityResponse,
} from "./api/client";
import { readSimulationSeed } from "./simulationSeed";
import type { ValidationResult } from "./analysisJobRecordValidation";

export type { ValidationResult } from "./analysisJobRecordValidation";
export {
  validateAnalysisJobReceipt,
  validateAnalysisPollRecord,
} from "./analysisJobRecordValidation";

/** A 64-character hexadecimal digest, in either case. */
const HEX64 = /^[0-9a-fA-F]{64}$/;
/** Where a result may say its numbers came from. */
const ANALYSIS_SOURCES = new Set(["ode", "model", "mixed", "unknown"]);

/**
 * Whether a value is a plain object.
 *
 * @param value - The value.
 * @returns Whether it is one.
 */
function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/**
 * Whether a value is a number that is actually a number.
 *
 * @param value - The value.
 * @returns Whether it is finite.
 */
function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/**
 * Whether a value is a string with something in it.
 *
 * @param value - The value.
 * @returns Whether it is one.
 */
function isNonEmptyString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

/**
 * Whether a value looks like a SHA-256 digest.
 *
 * @param value - The value.
 * @returns Whether it has that shape.
 */
function isSha256Hex(value: unknown): value is string {
  return typeof value === "string" && HEX64.test(value);
}

/**
 * Read a list of numbers, rejecting it whole if any entry is not one.
 *
 * A trace with one `NaN` in it is not a trace, so the list is refused
 * rather than filtered: dropping the bad entry would silently shorten a
 * series whose length is compared against its partner's.
 *
 * @param value - The list, as it arrived.
 * @param error - The identifier to refuse it with.
 * @returns The numbers, or the refusal.
 */
function parseFiniteNumberArray(value: unknown, error: string): ValidationResult<number[]> {
  if (!Array.isArray(value)) {
    return { ok: false, error };
  }
  const out: number[] = [];
  for (const entry of value) {
    if (!isFiniteNumber(entry)) {
      return { ok: false, error };
    }
    out.push(entry);
  }
  return { ok: true, value: out };
}

/**
 * Read the metadata a completed result carries about itself.
 *
 * The declared type must be the analysis that was requested. A result that
 * declares a different one is refused rather than parsed as what it claims:
 * the caller asked a question and this is an answer to another.
 *
 * @param value - The metadata, as it arrived.
 * @param expectedType - The analysis that was requested.
 * @returns The metadata, or the identifier of what was wrong.
 */
export function parseAnalysisResultMetadata(
  value: unknown,
  expectedType: AnalysisJobKind,
): ValidationResult<AnalysisResultMetadata> {
  if (!isRecord(value)) {
    return { ok: false, error: "analysis_metadata_missing" };
  }
  if (value.schema_version !== "studio.analysis-result.v1") {
    return { ok: false, error: "analysis_metadata_schema_mismatch" };
  }
  if (value.evidence_classification !== "analysis") {
    return { ok: false, error: "analysis_metadata_class_invalid" };
  }
  if (value.status !== "completed") {
    return { ok: false, error: "analysis_metadata_status_invalid" };
  }
  if (value.analysis_type !== expectedType) {
    return { ok: false, error: "analysis_metadata_type_mismatch" };
  }
  if (typeof value.source !== "string" || !ANALYSIS_SOURCES.has(value.source)) {
    return { ok: false, error: "analysis_metadata_source_invalid" };
  }
  if (!isSha256Hex(value.input_sha256)) {
    return { ok: false, error: "analysis_metadata_input_sha256_invalid" };
  }
  if (!isSha256Hex(value.result_sha256)) {
    return { ok: false, error: "analysis_metadata_result_sha256_invalid" };
  }
  if (!Array.isArray(value.output_keys)) {
    return { ok: false, error: "analysis_metadata_output_keys_invalid" };
  }
  const outputKeys: string[] = [];
  for (const key of value.output_keys) {
    if (!isNonEmptyString(key)) {
      return { ok: false, error: "analysis_metadata_output_keys_invalid" };
    }
    outputKeys.push(key);
  }
  return {
    ok: true,
    value: {
      ...value,
      analysis_type: expectedType,
      evidence_classification: "analysis",
      input_sha256: value.input_sha256,
      output_keys: outputKeys,
      result_sha256: value.result_sha256,
      schema_version: "studio.analysis-result.v1",
      source: value.source as AnalysisResultMetadata["source"],
      status: "completed",
    },
  };
}

/**
 * Read a completed f-I curve result.
 *
 * The currents and the rates must be the same length: they are read as
 * pairs, and a mismatch would plot points that were never measured
 * together.
 *
 * @param body - The result body, already known to be an object.
 * @param metadata - Its metadata, already validated.
 * @returns The result, or the identifier of what was wrong.
 */
function parseFiCurve(
  body: Record<string, unknown>,
  metadata: AnalysisResultMetadata,
): ValidationResult<FICurveResponse> {
  const currents = parseFiniteNumberArray(body.currents, "fi_curve_currents_invalid");
  if (!currents.ok) {
    return currents;
  }
  const rates = parseFiniteNumberArray(body.rates, "fi_curve_rates_invalid");
  if (!rates.ok) {
    return rates;
  }
  if (rates.value.some(rate => rate < 0)) {
    return { ok: false, error: "fi_curve_rates_invalid" };
  }
  if (currents.value.length !== rates.value.length) {
    return { ok: false, error: "fi_curve_length_mismatch" };
  }
  return {
    ok: true,
    value: {
      ...body,
      analysis_metadata: metadata,
      currents: currents.value,
      rates: rates.value,
    },
  };
}

/**
 * Read a completed bifurcation sweep result.
 *
 * @param body - The result body, already known to be an object.
 * @param metadata - Its metadata, already validated.
 * @returns The result, or the identifier of what was wrong.
 */
function parseBifurcation(
  body: Record<string, unknown>,
  metadata: AnalysisResultMetadata,
): ValidationResult<BifurcationResponse> {
  if (!isNonEmptyString(body.param_name)) {
    return { ok: false, error: "bifurcation_param_name_invalid" };
  }
  const paramValues = parseFiniteNumberArray(
    body.param_values,
    "bifurcation_param_values_invalid",
  );
  if (!paramValues.ok || paramValues.value.length === 0) {
    return { ok: false, error: "bifurcation_param_values_invalid" };
  }
  if (!Array.isArray(body.attractors)) {
    return { ok: false, error: "bifurcation_attractors_invalid" };
  }
  const attractors: number[][] = [];
  for (const row of body.attractors) {
    const parsed = parseFiniteNumberArray(row, "bifurcation_attractors_invalid");
    if (!parsed.ok) {
      return parsed;
    }
    attractors.push(parsed.value);
  }
  if (attractors.length !== paramValues.value.length) {
    return { ok: false, error: "bifurcation_length_mismatch" };
  }
  // The server classifies every point and names the state and the drive.
  // These were dropped here, so the view could not say which points settle
  // and which oscillate, nor what was swept under which drive.
  let attractorKinds: AttractorKind[] | undefined;
  if (body.attractor_kinds !== undefined) {
    if (!Array.isArray(body.attractor_kinds)
      || body.attractor_kinds.length !== paramValues.value.length
      || !body.attractor_kinds.every((kind): kind is AttractorKind => ATTRACTOR_KINDS.has(kind as AttractorKind))) {
      return { ok: false, error: "bifurcation_attractor_kinds_invalid" };
    }
    attractorKinds = body.attractor_kinds;
  }
  if (body.variable !== undefined && body.variable !== null && !isNonEmptyString(body.variable)) {
    return { ok: false, error: "bifurcation_variable_invalid" };
  }
  if (body.protocol !== undefined && !isNonEmptyString(body.protocol)) {
    return { ok: false, error: "bifurcation_protocol_invalid" };
  }
  return {
    ok: true,
    value: {
      ...body,
      analysis_metadata: metadata,
      attractors,
      param_name: body.param_name,
      param_values: paramValues.value,
      ...(attractorKinds === undefined ? {} : { attractor_kinds: attractorKinds }),
      ...(typeof body.variable === "string" ? { variable: body.variable } : {}),
      ...(typeof body.protocol === "string" ? { protocol: body.protocol } : {}),
    },
  };
}

/** The classifications the server gives a swept point. */
const ATTRACTOR_KINDS: ReadonlySet<AttractorKind> = new Set(["extrema", "fixed_point", "insufficient_samples"]);

/**
 * Read a completed two-parameter heatmap result.
 *
 * @param body - The result body, already known to be an object.
 * @param metadata - Its metadata, already validated.
 * @returns The result, or the identifier of what was wrong.
 */
function parseHeatmap(
  body: Record<string, unknown>,
  metadata: AnalysisResultMetadata,
): ValidationResult<HeatmapResponse> {
  if (!isNonEmptyString(body.param_x) || !isNonEmptyString(body.param_y) || body.param_x === body.param_y) {
    return { ok: false, error: "heatmap_param_names_invalid" };
  }
  const xValues = parseFiniteNumberArray(body.x_values, "heatmap_x_values_invalid");
  if (!xValues.ok) {
    return xValues;
  }
  const yValues = parseFiniteNumberArray(body.y_values, "heatmap_y_values_invalid");
  if (!yValues.ok) {
    return yValues;
  }
  if (!isFiniteNumber(body.rate_min) || !isFiniteNumber(body.rate_max)
    || body.rate_min < 0 || body.rate_max < body.rate_min) {
    return { ok: false, error: "heatmap_rate_bounds_invalid" };
  }
  if (!Array.isArray(body.rates)) {
    return { ok: false, error: "heatmap_rates_invalid" };
  }
  const rates: number[][] = [];
  for (const row of body.rates) {
    const parsed = parseFiniteNumberArray(row, "heatmap_rates_invalid");
    if (!parsed.ok) {
      return parsed;
    }
    if (parsed.value.length !== xValues.value.length) {
      return { ok: false, error: "heatmap_rates_width_mismatch" };
    }
    for (const rate of parsed.value) {
      if (rate < body.rate_min || rate > body.rate_max) {
        return { ok: false, error: "heatmap_rates_invalid" };
      }
    }
    rates.push(parsed.value);
  }
  if (rates.length !== yValues.value.length) {
    return { ok: false, error: "heatmap_rates_height_mismatch" };
  }
  let randomness: HeatmapResponse["randomness"];
  if (body.randomness !== undefined) {
    if (!isRecord(body.randomness) || body.randomness.seed === undefined) {
      return { ok: false, error: "heatmap_randomness_invalid" };
    }
    try {
      randomness = { ...body.randomness, seed: readSimulationSeed(body.randomness.seed) };
    } catch {
      return { ok: false, error: "heatmap_randomness_invalid" };
    }
  }
  return {
    ok: true,
    value: {
      ...body,
      analysis_metadata: metadata,
      param_x: body.param_x,
      param_y: body.param_y,
      rate_max: body.rate_max,
      rate_min: body.rate_min,
      rates,
      ...(randomness === undefined ? {} : { randomness }),
      x_values: xValues.value,
      y_values: yValues.value,
    },
  };
}

/**
 * Read a completed sensitivity analysis result.
 *
 * @param body - The result body, already known to be an object.
 * @param metadata - Its metadata, already validated.
 * @returns The result, or the identifier of what was wrong.
 */
function parseSensitivity(
  body: Record<string, unknown>,
  metadata: AnalysisResultMetadata,
): ValidationResult<SensitivityResponse> {
  if (!isFiniteNumber(body.base_rate) || body.base_rate < 0) {
    return { ok: false, error: "sensitivity_base_rate_invalid" };
  }
  if (!Array.isArray(body.sensitivities)) {
    return { ok: false, error: "sensitivity_list_invalid" };
  }
  const sensitivities: SensitivityResponse["sensitivities"] = [];
  for (const entry of body.sensitivities) {
    if (!isRecord(entry)) {
      return { ok: false, error: "sensitivity_entry_invalid" };
    }
    if (!isNonEmptyString(entry.param)) {
      return { ok: false, error: "sensitivity_param_invalid" };
    }
    if (entry.base_rate !== undefined && entry.base_rate !== body.base_rate) {
      return { ok: false, error: "sensitivity_base_rate_invalid" };
    }
    const row: SensitivityResponse["sensitivities"][number] = { ...entry, param: entry.param, sensitivity: null };
    if (entry.base_rate !== undefined) row.base_rate = body.base_rate;
    if (entry.sensitivity === null) {
      if (!isNonEmptyString(entry.reason)) {
        return { ok: false, error: "sensitivity_reason_invalid" };
      }
      row.reason = entry.reason;
      // A zero parameter has no perturbation. A silent baseline can
      // still have two measured rates, but no defined elasticity.
      if (entry.rate_minus === undefined && entry.rate_plus === undefined) {
        sensitivities.push(row);
        continue;
      }
      if (body.base_rate !== 0) {
        return { ok: false, error: "sensitivity_value_invalid" };
      }
    } else {
      if (!isFiniteNumber(entry.sensitivity) || entry.sensitivity < 0 || body.base_rate === 0
        || entry.reason !== undefined) {
        return { ok: false, error: "sensitivity_value_invalid" };
      }
      row.sensitivity = entry.sensitivity;
    }
    if (!isFiniteNumber(entry.rate_minus) || entry.rate_minus < 0
      || !isFiniteNumber(entry.rate_plus) || entry.rate_plus < 0) {
      return { ok: false, error: "sensitivity_rates_invalid" };
    }
    row.rate_minus = entry.rate_minus;
    row.rate_plus = entry.rate_plus;
    sensitivities.push(row);
  }
  return {
    ok: true,
    value: {
      ...body,
      analysis_metadata: metadata,
      base_rate: body.base_rate,
      sensitivities,
    },
  };
}

/**
 * Read a completed result as the analysis that was asked for.
 *
 * @param result - The result, as it arrived.
 * @param expectedKind - The analysis that was requested.
 * @returns The result, or the identifier of what was wrong.
 */
export function validateAnalysisJobResult(
  result: unknown,
  expectedKind: AnalysisJobKind,
): ValidationResult<AnalysisJobResult> {
  if (!isRecord(result)) {
    return { ok: false, error: "analysis_result_not_object" };
  }
  const metadata = parseAnalysisResultMetadata(result.analysis_metadata, expectedKind);
  if (!metadata.ok) {
    return metadata;
  }
  switch (expectedKind) {
    case "fi_curve":
      return parseFiCurve(result, metadata.value);
    case "bifurcation":
      return parseBifurcation(result, metadata.value);
    case "heatmap":
      return parseHeatmap(result, metadata.value);
    case "sensitivity":
      return parseSensitivity(result, metadata.value);
    default: {
      const _exhaustive: never = expectedKind;
      return { ok: false, error: `analysis_kind_unsupported:${String(_exhaustive)}` };
    }
  }
}
