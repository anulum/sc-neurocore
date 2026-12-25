// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio analysis store state helper tests
import { describe, expect, it } from "vitest";

import type {
  FICurveResponse,
  ImportedTrace,
  NetworkResult,
  SimulateResponse,
} from "./api/client";
import {
  studioAnalysisErrorState,
  studioAnalysisFailureState,
  studioAnalysisIdleState,
  studioAnalysisStartState,
  studioCodegenResultState,
  studioCodegenStartState,
  studioFICurveResultState,
  studioImportedTraceState,
  studioMultiResultsState,
  studioNetworkResultState,
  studioSimulationResultState,
  studioSTAResultState,
} from "./studioAnalysisState";

/** What a run without samples to average is told. */
const NO_SAMPLES = { error: "The run holds no full-resolution samples to average." };

/**
 * A finished run with the fields these cases read.
 *
 * @param overrides - Fields to set on top of the default.
 * @returns The fixture.
 */
function simulationResult(overrides: Partial<SimulateResponse> = {}): SimulateResponse {
  return {
    current_trace: overrides.current_trace ?? [10, 10, 10],
    dt: overrides.dt ?? 1,
    model_name: overrides.model_name ?? "lif",
    n_steps: overrides.n_steps ?? 3,
    run_metadata: overrides.run_metadata ?? {
      dt: 1,
      evidence_classification: "simulation",
      input_sha256: "a".repeat(64),
      n_steps: 3,
      result_sha256: "b".repeat(64),
      sample_count: 3,
      schema_version: "studio.simulation-run.v1",
      source: "model",
      spike_count: 0,
      status: "completed",
      state_variables: ["v"],
    },
    spike_count: overrides.spike_count ?? 0,
    spikes: overrides.spikes ?? [],
    states: overrides.states ?? { v: [-65, -64, -63] },
    stats: overrides.stats ?? {
      isi_cv: null,
      isi_histogram: null,
      isi_mean_ms: null,
      rate_hz: 0,
    },
    time: overrides.time ?? [0, 1, 2],
  };
}

describe("studio analysis state helpers", () => {
  it("builds shared start, failure, and idle patches", () => {
    expect(studioAnalysisStartState()).toEqual({ busyWith: "Simulation", error: null, isSimulating: true });
    expect(studioAnalysisStartState("fi-curve")).toEqual({
      activeTab: "fi-curve",
      busyWith: "f-I curve",
      error: null,
      isSimulating: true,
    });
    expect(studioAnalysisFailureState(new Error("solver offline"))).toEqual({
      error: "solver offline",
      isSimulating: false,
    });
    // A value without a prototype has no text of its own.
    expect(studioAnalysisFailureState(Object.create(null))).toEqual({
      error: "The failure has no printable description.",
      isSimulating: false,
    });
    expect(studioAnalysisErrorState("ODE mode required")).toEqual({ error: "ODE mode required" });
    expect(studioAnalysisIdleState()).toEqual({ isSimulating: false });
  });

  it("builds simulation and analysis result patches", () => {
    const result = simulationResult();
    const fiResult: FICurveResponse = {
      analysis_metadata: {
        analysis_type: "fi_curve",
        evidence_classification: "analysis",
        input_sha256: "a".repeat(64),
        output_keys: ["rates"],
        result_sha256: "b".repeat(64),
        schema_version: "studio.analysis-result.v1",
        source: "model",
        status: "completed",
      },
      currents: [0, 10],
      rates: [0, 20],
    };
    const networkResult: NetworkResult = {
      dt: 0.1,
      duration: 100,
      exc_rates: [5],
      inh_rates: [3],
      mean_exc_rate: 5,
      mean_inh_rate: 3,
      n_exc: 1,
      n_inh: 1,
      n_spikes: 1,
      n_total: 2,
      rate_time: [0],
      spike_neurons: [0],
      spike_times: [1],
    };
    const importedTrace: ImportedTrace = {
      dt: 0.1,
      spike_count: 0,
      spikes: [],
      stats: {
        max: -65,
        mean: -65,
        min: -65,
        std: 0,
        threshold_estimate: -55,
      },
      time: [0],
      voltage: [-65],
    };

    expect(studioSimulationResultState(result)).toEqual({
      isSimulating: false,
      result,
      staResult: null,
    });
    expect(studioFICurveResultState(fiResult)).toEqual({
      fiResult,
      isSimulating: false,
    });
    expect(studioMultiResultsState([result])).toEqual({
      isSimulating: false,
      multiResults: [result],
    });
    expect(studioNetworkResultState(networkResult)).toEqual({
      isSimulating: false,
      networkResult,
    });
    expect(studioImportedTraceState(importedTrace)).toEqual({
      activeTab: "trace",
      importedTrace,
    });
  });

  it("builds code generation patches", () => {
    expect(studioCodegenStartState()).toEqual({ activeTab: "code" });
    expect(
      studioCodegenResultState("print('run')", "sc-neurocore run", "replay()", "abc123"),
    ).toEqual({
      codeExperimentSha256: "abc123",
      codeOneliner: "sc-neurocore run",
      codeReplayScript: "replay()",
      codeScript: "print('run')",
    });
  });

  it("computes spike-triggered average state from a valid trace", () => {
    const values = Array.from({ length: 30 }, (_, index) => index);
    const result = simulationResult({
      dt: 5,
      spikes: [3, 10, 20],
      states: { v: values },
      time: values,
    });

    expect(studioSTAResultState(result)).toEqual({
      activeTab: "sta",
      staResult: {
        variable: "v",
        average: [9, 10, 11, 12],
        n_spikes: 3,
        left_out: 0,
        half_window_ms: 10,
        time_ms: [-10, -5, 0, 5],
      },
    });
  });

  it("computes the spike-triggered average over the raw trace, not the display projection", () => {
    const raw = Array.from({ length: 30 }, (_, index) => index);
    const result = simulationResult({
      dt: 5,
      spikes: [3, 10, 20],
      states: { v: [0, 29] },
      time: [5, 150],
      n_steps: 30,
    });
    result.raw = {
      schema_version: "studio.raw-trace.v1",
      included: true,
      element_count: 60,
      element_budget: 2_000_000,
      dt: 5,
      n_steps: 30,
      sample_time_ms: "(index + 1) * dt",
      drive_interval_ms: "[index * dt, (index + 1) * dt)",
      spike_indices: [3, 10, 20],
      spike_times_ms: [20, 55, 105],
      vector_snapshots_only: [],
      states: { v: raw },
      drive: raw.map(() => 10),
    };

    expect(studioSTAResultState(result)).toEqual({
      activeTab: "sta",
      staResult: {
        variable: "v",
        average: [9, 10, 11, 12],
        n_spikes: 3,
        left_out: 0,
        half_window_ms: 10,
        time_ms: [-10, -5, 0, 5],
      },
    });
  });

  it("says why a run has no spike-triggered average", () => {
    const states = { v: Array.from({ length: 30 }, (_, index) => index) };
    expect(studioSTAResultState(simulationResult({ dt: 5, spikes: [1, 10], states }))).toEqual({
      error: "A spike-triggered average needs 2 spikes whose window of ±10 ms lies inside the run. Spikes of this run with such a window: 1 of 2.",
    });
    expect(studioSTAResultState(simulationResult({ spikes: [3, 10, 20], states: {} }))).toEqual(NO_SAMPLES);
    expect(studioSTAResultState(simulationResult({ dt: 0.1, spikes: [0, 1], states: { v: [0, 1] } }))).toEqual({
      error: "The run is too short for a spike-triggered average: it needs four steps at least.",
    });
    // A state that is named without any samples.
    const unsampled: Record<string, number[]> = {};
    Reflect.set(unsampled, "v", undefined);
    expect(studioSTAResultState(simulationResult({ spikes: [3, 10, 20], states: unsampled }))).toEqual(NO_SAMPLES);
  });
});

it("does not average a display projection when raw samples were explicitly omitted", () => {
  const result = simulationResult({ dt: 5, spikes: [3, 10, 20],
    states: { v: Array.from({ length: 30 }, (_, index) => index) } });
  result.raw = { schema_version: "studio.raw-trace.v1", included: false,
    element_count: 2_100_000, element_budget: 2_000_000, dt: 5, n_steps: 100_000,
    sample_time_ms: "(index + 1) * dt", drive_interval_ms: "[index * dt, (index + 1) * dt)",
    spike_indices: result.spikes, spike_times_ms: [20, 55, 105], vector_snapshots_only: [],
    reason: "Raw traces exceed the data limit." };
  expect(studioSTAResultState(result)).toEqual(NO_SAMPLES);
});

it("includes a complete spike window ending exactly at the last recorded sample", () => {
  const result = simulationResult({
    dt: 5, spikes: [0, 2, 6], n_steps: 8, time: [5, 10, 15, 20, 25, 30, 35, 40],
    states: { v: [2, 4, 6, 8, 20, 40, 60, 80] },
  });
  expect(studioSTAResultState(result)).toMatchObject({ staResult: {
    variable: "v", n_spikes: 2, left_out: 1, half_window_ms: 10, time_ms: [-10, -5, 0, 5], average: [11, 22, 33, 44],
  } });
});

it.each([0, -1, NaN, Infinity])("averages nothing on a clock with the step %s", (dt) => {
  expect(studioSTAResultState(simulationResult({
    dt, spikes: [1, 2, 3], states: { v: [1, 2, 3, 4, 5] },
  }))).toEqual(NO_SAMPLES);
});
