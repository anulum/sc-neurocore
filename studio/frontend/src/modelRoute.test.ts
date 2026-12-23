// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Model route refusal tests over reports of the shape the service serves

import { describe, expect, it } from "vitest";

import type { CompileTraceability, ModelCosimReport } from "./api/client";
import { modelRouteRefusal } from "./modelRoute";

/*
 * The live service only ever returns its own parity report for the RTL it just compiled, so a
 * report that is not bit-exact, is about other RTL, or disagrees with itself cannot be reached
 * through the store. These reports are built in memory, in the shape the service serves.
 */
const RTL_SHA = "d".repeat(64);
const PARITY_REFUSAL = "Selected RTL does not have current bit-exact co-simulation parity.";

/**
 * The traceability of a compiled catalogue model, in the shape the service serves.
 *
 * @param rtlSha - The digest of the compiled RTL.
 * @returns The traceability.
 */
function compiled(rtlSha = RTL_SHA): CompileTraceability {
  return {
    evidence_classification: "compile",
    input_sha256: "1".repeat(64),
    output: { language: "verilog", module_name: "sc_perfect_integrator_neuron", rtl_chars: 2048, rtl_sha256: rtlSha },
    schema_version: "studio.compile-traceability.v1",
    source: "model",
    source_payload: {
      dt: 1, integrator: "map", model_name: "PerfectIntegratorNeuron", params: { v_threshold: 1 },
      q_format: "Q8.8", schema_name: "perfect_integrator", schema_sha256: "2".repeat(64),
    },
    status: "completed",
    traceability_sha256: "3".repeat(64),
  };
}

/**
 * A completed bit-exact co-simulation report of that RTL, in the shape the service serves.
 *
 * @param overrides - Fields to change.
 * @returns The report.
 */
function report(overrides: Partial<ModelCosimReport> = {}): ModelCosimReport {
  return {
    bit_exact: true,
    configuration: {
      dt: 1, integrator: "map", model_name: "PerfectIntegratorNeuron", q_format: "Q8.8",
      schema_name: "perfect_integrator", schema_sha256: "2".repeat(64),
    },
    first_mismatch: null,
    module_name: "sc_perfect_integrator_neuron",
    reference: { kind: "generated_bit_true_c", source_sha256: "b".repeat(64), trace_sha256: "c".repeat(64) },
    rtl: { kind: "iverilog_vvp", source_sha256: RTL_SHA, trace_sha256: "c".repeat(64) },
    sample_count: 128,
    schema_version: "studio.cosim-parity.v1",
    signals: ["spike_out", "v_out"],
    status: "completed",
    stimulus: { current: 0.5, current_q: 128, n_steps: 128 },
    tools: { gcc: "gcc 14", iverilog: "12.0", vvp: "12.0" },
    ...overrides,
  };
}

describe("modelRouteRefusal", () => {
  it.each(["ice40", "ecp5"])("routes a bit-exact report of the compiled RTL to %s", (target) => {
    expect(modelRouteRefusal(compiled(), report(), target)).toBeNull();
  });

  it("refuses a report that is not bit-exact", () => {
    const mismatch = { cycle: 7, reference: { v_out: 3 }, rtl: { v_out: 4 }, signals: ["v_out"] };
    expect(modelRouteRefusal(compiled(), report({ bit_exact: false, first_mismatch: mismatch }), "ice40"))
      .toBe(PARITY_REFUSAL);
  });

  it("refuses a bit-exact report about other RTL than the compile produced", () => {
    expect(modelRouteRefusal(compiled("e".repeat(64)), report(), "ice40")).toBe(PARITY_REFUSAL);
  });

  it.each([
    ["is missing", undefined], ["is empty", ""], ["is cut short", RTL_SHA.slice(1)], ["is no digest", "x".repeat(64)],
  ])("refuses two records that agree only because the digest %s in both", (_, digest) => {
    const compile = compiled();
    const cosim = report();
    Object.assign(compile.output, { rtl_sha256: digest });
    Object.assign(cosim.rtl, { source_sha256: digest });
    expect(modelRouteRefusal(compile, cosim, "ice40")).toBe(PARITY_REFUSAL);
  });

  it("refuses a report whose trace digests disagree despite its success flag", () => {
    const rtl = { kind: "iverilog_vvp" as const, source_sha256: RTL_SHA, trace_sha256: "f".repeat(64) };
    expect(modelRouteRefusal(compiled(), report({ rtl }), "ice40")).toBe(PARITY_REFUSAL);
  });

  it("refuses a target without a place-and-route terminal", () => {
    expect(modelRouteRefusal(compiled(), report(), "gowin"))
      .toBe("Target gowin has no selected-RTL place-and-route terminal.");
  });

  it("names the missing parity before the target", () => {
    expect(modelRouteRefusal(compiled("e".repeat(64)), report(), "gowin")).toBe(PARITY_REFUSAL);
  });
});
