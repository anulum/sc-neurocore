// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the evidence strip under a plot

import { describe, expect, it } from "vitest";

import type { AnalysisResultMetadata, SimulationRunMetadata } from "./api/client";
import { buildAnalysisEvidenceItems, buildSimulationEvidenceItems } from "./plotEvidence";

const simulationMetadata: SimulationRunMetadata = {
  dt: 0.1,
  evidence_classification: "simulation",
  input_sha256: "1".repeat(64),
  n_steps: 2,
  result_sha256: "2".repeat(64),
  sample_count: 2,
  schema_version: "studio.simulation-run.v1",
  source: "ode",
  spike_count: 0,
  status: "completed",
  state_variables: ["v"],
};

const analysisMetadata: AnalysisResultMetadata = {
  analysis_type: "fi_curve",
  evidence_classification: "analysis",
  input_sha256: "3".repeat(64),
  output_keys: ["currents", "rates"],
  result_sha256: "4".repeat(64),
  schema_version: "studio.analysis-result.v1",
  source: "model",
  status: "completed",
};

describe("plot evidence models", () => {
  it("summarises simulation run metadata without exposing paths", () => {
    expect(buildSimulationEvidenceItems(simulationMetadata)).toEqual([
      { label: "class", value: "simulation" },
      { label: "source", value: "ode" },
      { label: "status", value: "completed" },
      { label: "in", value: "1111111111" },
      { label: "out", value: "2222222222" },
    ]);
  });

  it("summarises analysis result metadata without exposing paths", () => {
    expect(buildAnalysisEvidenceItems(analysisMetadata)).toEqual([
      { label: "type", value: "fi_curve" },
      { label: "class", value: "analysis" },
      { label: "source", value: "model" },
      { label: "status", value: "completed" },
      { label: "in", value: "3333333333" },
      { label: "out", value: "4444444444" },
    ]);
  });
});
