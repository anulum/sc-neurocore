// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The plot in words and as a table

import { describe, expect, it } from "vitest";

import type { FICurveResponse, SimulateResponse } from "./api/types";
import {
  fiDomain,
  formatReading,
  multiModelDescription,
  multiModelDriveNote,
  plotDescription,
  traceDataRows,
  traceDescription,
} from "./plotAccessibility";

/**
 * A run with the fields the description reads.
 *
 * @param overrides - Fields to change.
 * @returns The run.
 */
function run(overrides: Partial<SimulateResponse> = {}): SimulateResponse {
  return {
    time: [0.1, 0.2, 0.3, 0.4],
    states: { v: [-70, -55.123456, 20, -68], w: [0, Number.NaN, 1.5, 1] },
    current_trace: [],
    spikes: [2],
    spike_count: 1,
    dt: 0.1,
    n_steps: 4,
    ...overrides,
  } as SimulateResponse;
}

describe("traceDataRows", () => {
  it("gives each variable its range and final value, leaving non-finite samples out", () => {
    expect(traceDataRows(run())).toEqual([
      { variable: "v", samples: 4, minimum: -70, maximum: 20, final: -68 },
      { variable: "w", samples: 4, minimum: 0, maximum: 1.5, final: 1 },
    ]);
  });

  it("has no range for a variable with no finite sample", () => {
    expect(traceDataRows(run({ states: { v: [Number.NaN] } }))).toEqual([
      { variable: "v", samples: 1, minimum: null, maximum: null, final: null },
    ]);
  });
});

describe("formatReading", () => {
  it("reads four significant digits, or none", () => {
    expect(formatReading(-55.123456)).toBe("-55.12");
    expect(formatReading(0.1)).toBe("0.1");
    expect(formatReading(null)).toBe("none");
    expect(formatReading(Number.MAX_VALUE)).toBe("1.798e+308");
    expect(formatReading(-Number.MAX_VALUE)).toBe("-1.798e+308");
    expect(formatReading(0.001)).toBe("0.001");
  });
});

describe("traceDescription", () => {
  it("states the variables, the length, the spikes and each range in one sentence", () => {
    expect(traceDescription(run())).toBe(
      "Trace of v, w over 0.4 ms (4 steps of 0.1 ms): 1 spike. " +
        "v from -70 to 20, ending at -68; w from 0 to 1.5, ending at 1.",
    );
    expect(traceDescription(run({ spike_count: 3 }))).toContain(": 3 spikes.");
  });
});

describe("plotDescription", () => {
  it("describes the trace in numbers and any other view by what it is", () => {
    expect(plotDescription("Trace", run(), true)).toBe(traceDescription(run()));
    expect(plotDescription("Trace", null, false)).toBe("Trace plot: nothing has run yet.");
  });

  it("does not send the reader to exports that hold only the trace", () => {
    // The CSV and JSON exports write the trace run; the sentence used to say
    // they held every view's values.
    const sentence = plotDescription("Bifurcation", run(), false);
    expect(sentence).toBe(
      "Bifurcation plot. This view is not put into words; the data table and the CSV and " +
        "JSON exports hold the trace run, not this view.",
    );
    expect(sentence).not.toContain("Its values are in");
  });

  it("uses the view's own sentence when it has one", () => {
    expect(plotDescription("Multi-model", run(), false, "Multi-model overlay of 2 runs.")).toBe(
      "Multi-model overlay of 2 runs.",
    );
  });
});

describe("multiModelDriveNote", () => {
  /**
   * A run with a recorded drive.
   *
   * @param name - The model.
   * @param current - The drive's current.
   * @returns The run.
   */
  function driven(name: string, current: number): SimulateResponse {
    return run({
      model_name: name,
      experiment: { protocol: { kind: "constant", current, frequency_hz: null } },
    } as unknown as Partial<SimulateResponse>);
  }

  it("says the one drive every model had, in each model's own units", () => {
    expect(multiModelDriveNote([driven("AdExNeuron", 10), driven("LIF", 10)])).toBe(
      "Every model had the same drive (constant, I = 10), read in each model's own current units.",
    );
  });

  it("names each model's drive when they differ", () => {
    expect(multiModelDriveNote([driven("AdExNeuron", 10), driven("LIF", 2)])).toBe(
      "The drives differ (AdExNeuron: constant, I = 10; LIF: constant, I = 2), " +
        "read in each model's own current units.",
    );
  });

  it("says the frequency of a drive that has one", () => {
    const sine = run({
      model_name: "LIF",
      experiment: { protocol: { kind: "sine", current: 10, frequency_hz: 37.5 } },
    } as unknown as Partial<SimulateResponse>);
    expect(multiModelDriveNote([sine, sine])).toBe(
      "Every model had the same drive (sine, I = 10 at 37.5 Hz), read in each model's own current units.",
    );
  });

  it("says which part of a drive a run did not record", () => {
    const partly = run({ experiment: { protocol: {} } } as unknown as Partial<SimulateResponse>);
    expect(multiModelDriveNote([partly])).toBe(
      "Every model had the same drive (unknown, I = none), read in each model's own current units.",
    );
  });

  it("says nothing it cannot read from the runs", () => {
    expect(multiModelDriveNote([run()])).toBeNull();
    expect(multiModelDriveNote([])).toBeNull();
  });
});

describe("multiModelDescription", () => {
  it("states each model's first state, spikes and rate, and the time steps", () => {
    const a = run({ model_name: "AdExNeuron", stats: { rate_hz: 12 } } as Partial<SimulateResponse>);
    const b = run({ model_name: "", spike_count: 3, stats: { rate_hz: 30 } } as Partial<SimulateResponse>);
    expect(multiModelDescription([a, b])).toBe(
      "Multi-model overlay of 2 runs, each model's first state on one shared axis. " +
        "AdExNeuron: v from -70 to 20, 1 spike (12 Hz); Model 2: v from -70 to 20, 3 spikes (30 Hz). " +
        "Every model runs with its own default parameters and time step, the page's model too, so its curve can differ from " +
        "the trace. Time steps: AdExNeuron 0.1 ms, Model 2 0.1 ms.",
    );
  });

  it("numbers a run that carries no name, says that it has no state, and repeats the drive it had", () => {
    const only = run({
      states: {}, stats: { rate_hz: 5 }, experiment: { protocol: { kind: "constant", current: 10 } },
    } as unknown as Partial<SimulateResponse>);
    expect(multiModelDescription([only])).toBe(
      "Multi-model overlay of 1 run, each model's first state on one shared axis. " +
        "Model 1: no recorded state, 1 spike (5 Hz). " +
        "Every model had the same drive (constant, I = 10), read in each model's own current units. " +
        "Every model runs with its own default parameters and time step, the page's model too, so its curve can differ from " +
        "the trace. Time steps: Model 1 0.1 ms.",
    );
  });
});

describe("fiDomain", () => {
  /**
   * A measured curve.
   *
   * @param currents - Its currents, in the order they were measured.
   * @param rates - The firing rate at each.
   * @returns The curve, with what the domain is read from.
   */
  const curve = (currents: number[], rates: number[]) => ({ currents, rates }) as FICurveResponse;

  it("finds the ends of the currents and the first highest rate, wherever they were measured", () => {
    expect(fiDomain(curve([0, 1, 2, 3], [0, 40, 40, 10]))).toEqual({ low: 0, high: 3, peak: 1 });
    expect(fiDomain(curve([3, -1, 2], [10, 0, 5]))).toEqual({ low: -1, high: 3, peak: 0 });
    expect(fiDomain(curve([4], [0]))).toEqual({ low: 4, high: 4, peak: 0 });
  });

  it("gives the reason why samples make no curve", () => {
    expect(fiDomain(curve([], []))).toBe("No measured points");
    expect(fiDomain(curve([1, 2], [5]))).toBe("Unmatched currents and rates");
    for (const [current, rate] of [[NaN, 1], [Infinity, 1], [1, NaN], [1, Infinity], [1, -1]] as const) {
      expect(fiDomain(curve([0, current], [0, rate]))).toBe("Invalid current or firing rate");
    }
  });
});
