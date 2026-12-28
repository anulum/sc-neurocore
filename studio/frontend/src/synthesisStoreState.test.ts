// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio synthesis store state helper tests
import { describe, expect, it } from "vitest";

import type {
  MultiTargetResult,
  SynthCapacity,
  SynthEstimate,
  SynthResources,
  SynthResult,
} from "./api/client";
import {
  multiTargetSynthesisRunCompletedState,
  multiTargetSynthesisRunStartState,
  synthesisErrorMessageState,
  synthesisErrorState,
  synthesisEstimateLoadedState,
  synthesisFailureState,
  synthesisRunCompletedState,
  synthesisRunStartState,
  synthesisTargetState,
  synthesisToolStatusLoadedState,
} from "./synthesisStoreState";

/**
 * A device's capacity.
 *
 * @param overrides - Fields to set on top of the default.
 * @returns The fixture.
 */
function capacity(overrides: Partial<SynthCapacity> = {}): SynthCapacity {
  return {
    brams: overrides.brams ?? 8,
    dsps: overrides.dsps ?? 16,
    ffs: overrides.ffs ?? 2000,
    luts: overrides.luts ?? 1000,
  };
}

/**
 * What a design consumed.
 *
 * @param overrides - Fields to set on top of the default.
 * @returns The fixture.
 */
function resources(overrides: Partial<SynthResources> = {}): SynthResources {
  return {
    brams: overrides.brams ?? 1,
    cells: overrides.cells ?? 12,
    dsps: overrides.dsps ?? 0,
    ffs: overrides.ffs ?? 20,
    luts: overrides.luts ?? 10,
    wires: overrides.wires ?? 30,
  };
}

/**
 * A successful synthesis.
 *
 * @param overrides - Fields to set on top of the default.
 * @returns The fixture.
 */
function synthResult(overrides: Partial<SynthResult> = {}): SynthResult {
  return {
    capacity: overrides.capacity ?? capacity(),
    error: overrides.error,
    log_excerpt: overrides.log_excerpt ?? "synthesis complete",
    resources: overrides.resources ?? resources(),
    success: overrides.success ?? true,
    target: overrides.target ?? "ice40",
    target_provenance: overrides.target_provenance ?? {
      capacity: capacity(),
      device: "hx8k",
      evidence_classification: "synthesis",
      pnr_ready: true,
      pnr_tool: "nextpnr",
      provenance_grade: "tool_backed",
      schema_version: "studio.synthesis-target-provenance.v1",
      status: "completed",
      synthesis_command: "synth_ice40",
      synthesis_ready: true,
      target: "ice40",
      tools: [],
    },
    utilisation: overrides.utilisation ?? { luts: 0.01 },
  };
}

/**
 * One synthesis per target.
 *
 * @param overrides - Fields to set on top of the default.
 * @returns The fixture.
 */
function multiTargetResult(
  overrides: Partial<MultiTargetResult> = {},
): MultiTargetResult {
  return {
    supported: overrides.supported ?? ["ice40"],
    target_provenance_matrix: overrides.target_provenance_matrix ?? {
      evidence_classification: "synthesis",
      matrix_sha256: "a".repeat(64),
      provenance_grade: "tool_backed",
      schema_version: "studio.synthesis-target-provenance-matrix.v1",
      status: "completed",
      targets: { ice40: synthResult().target_provenance },
    },
    targets: overrides.targets ?? { ice40: synthResult() },
  };
}

/**
 * A resource estimate.
 *
 * @param overrides - Fields to set on top of the default.
 * @returns The fixture.
 */
function synthEstimate(overrides: Partial<SynthEstimate> = {}): SynthEstimate {
  return {
    capacity: overrides.capacity ?? capacity(),
    estimated: overrides.estimated ?? true,
    resources: overrides.resources ?? { brams: 1, dsps: 0, ffs: 20, luts: 10 },
    target: overrides.target ?? "ice40",
    utilisation: overrides.utilisation ?? { luts: 0.01 },
  };
}

describe("synthesis store state helpers", () => {
  it("builds single-target and multi-target start patches", () => {
    expect(synthesisRunStartState()).toEqual({
      activeTab: "synth",
      busyWith: "FPGA synthesis",
      error: null,
      isSimulating: true,
      latestSynthesisJobId: null,
      multiTargetResult: null,
      synthesisEvidenceBundle: null,
      synthesisEvidenceBundleError: null,
    });
    expect(multiTargetSynthesisRunStartState()).toEqual({
      activeTab: "synth",
      busyWith: "FPGA synthesis for every target",
      error: null,
      isSimulating: true,
      latestMultiTargetSynthesisJobId: null,
      synthResult: null,
      synthesisEvidenceBundle: null,
      synthesisEvidenceBundleError: null,
    });
  });

  it("builds single-target completion from its receipt", () => {
    const result = synthResult();
    result.studio_job_receipt = { schema_version: "studio.job-receipt.v1", job_id: "sj_single",
      kind: "synthesis", status: "completed", artifacts: [{ relative_path: "synthesis/result.json", sha256: "a".repeat(64), size_bytes: 1 }] };

    expect(synthesisRunCompletedState(result)).toEqual({
      isSimulating: false,
      latestSynthesisJobId: "sj_single",
      synthResult: result,
    });
  });

  it("names the job only when its receipt holds the expected result artifact", () => {
    const result = synthResult();
    result.studio_job_receipt = { schema_version: "studio.job-receipt.v1", job_id: "sj_terminal",
      kind: "synthesis", status: "completed", artifacts: [{ relative_path: "synthesis/terminal-result.json", sha256: "a".repeat(64), size_bytes: 1 }] };

    expect(synthesisRunCompletedState(result, "synthesis/terminal-result.json").latestSynthesisJobId).toBe("sj_terminal");
    expect(synthesisRunCompletedState(result).latestSynthesisJobId).toBeNull();
  });

  it("builds the multi-target completion patch from its receipt", () => {
    const result = multiTargetResult();
    result.studio_job_receipt = { schema_version: "studio.job-receipt.v1", job_id: "sj_multi",
      kind: "synthesis", status: "completed", artifacts: [{ relative_path: "synthesis/multi-target-result.json", sha256: "a".repeat(64), size_bytes: 1 }] };

    expect(multiTargetSynthesisRunCompletedState(result)).toEqual({
      isSimulating: false,
      latestMultiTargetSynthesisJobId: "sj_multi",
      multiTargetResult: result,
    });
  });

  it("builds failure, target, estimate, and tool-status patches", () => {
    const estimate = synthEstimate();

    expect(synthesisFailureState(new Error("synth offline"))).toEqual({
      error: "synth offline",
      isSimulating: false,
    });
    expect(synthesisFailureState("bad")).toEqual({
      error: "Synthesis failed",
      isSimulating: false,
    });
    expect(synthesisErrorState(new Error("estimate offline"), "fallback")).toEqual({
      error: "estimate offline",
    });
    expect(synthesisErrorState("bad", "fallback")).toEqual({ error: "fallback" });
    expect(synthesisErrorState(new Error(""), "fallback")).toEqual({ error: "fallback" });
    expect(synthesisErrorMessageState("Generate Verilog first")).toEqual({
      error: "Generate Verilog first",
    });
    expect(synthesisEstimateLoadedState(estimate)).toEqual({ synthEstimate: estimate });
    expect(synthesisTargetState("ecp5")).toEqual({
      latestMultiTargetSynthesisJobId: null,
      latestSynthesisJobId: null,
      multiTargetResult: null,
      synthEstimate: null,
      synthResult: null,
      synthTarget: "ecp5",
      synthesisEvidenceBundle: null,
      synthesisEvidenceBundleError: null,
    });
    expect(synthesisToolStatusLoadedState({ yosys: { available: true, version: "0.50" } }))
      .toEqual({ toolsAvailable: { yosys: { available: true, version: "0.50" } } });
  });
});
