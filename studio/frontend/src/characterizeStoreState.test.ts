// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio characterisation store state helper tests
import { describe, expect, it } from "vitest";

import type { CharacterizeResponse } from "./api/client";
import {
  characterizeCompleteState,
  characterizeFailureState,
  characterizeProgressMessageState,
  characterizeProgressState,
  characterizeRequestConfig,
  characterizeRunStartState,
} from "./characterizeStoreState";

/**
 * A characterisation with the fields these cases read.
 *
 * @param overrides - Fields to set on top of the default.
 * @returns The fixture.
 */
function characterizeResponse(
  overrides: Partial<CharacterizeResponse> = {},
): CharacterizeResponse {
  return {
    fi_curve: overrides.fi_curve ?? { currents: [0, 10], rates: [0, 25] },
    max_rate: overrides.max_rate ?? 25,
    pattern: overrides.pattern ?? {
      description: "Regular spiking",
      pattern: "regular",
    },
    spike_count: overrides.spike_count ?? 1,
    state_ranges: overrides.state_ranges ?? {
      v: { max: -50, mean: -60, min: -70 },
    },
    stats: overrides.stats ?? {
      isi_cv: null,
      isi_histogram: null,
      isi_mean_ms: null,
      rate_hz: 25,
    },
    threshold_current: overrides.threshold_current ?? null,
    top_sensitivities: overrides.top_sensitivities ?? [
      { param: "tau_m", rate_change: 3.5 },
    ],
  };
}

describe("characterisation store state helpers", () => {
  it("accepts partial results only when uncomputed points carry no rate", () => {
    const result: CharacterizeResponse = {
      ...characterizeResponse(),
      fi_curve: {
        currents: [0, 1],
        rates: [0, null],
        statuses: ["measured", "refused"],
        reasons: [null, "Integer drive required"],
      },
      threshold: { status: "partial", lower: 0, upper: null, grid_step: 1 },
      sensitivity: [{
        param: "a", status: "refused", rate_change: null,
        lower: { value: 0, status: "refused", rate_hz: null, reason: "Invalid coefficient" },
        upper: { value: 2, status: "measured", rate_hz: 25, reason: null },
      }],
    };
    const receive = (data: CharacterizeResponse) => characterizeProgressMessageState({ type: "complete", result: data });
    expect(receive(result)).toEqual(characterizeCompleteState(result));
    expect(receive({ ...result, fi_curve: { ...result.fi_curve, rates: [0, 0] } })).toEqual(
      characterizeFailureState("Malformed characterisation result"),
    );
  });

  it("validates present metric units and allows a zero-scale perturbation without sides", () => {
    const result: CharacterizeResponse = {
      ...characterizeResponse(),
      threshold: { status: "bracketed", lower: 0, upper: 10, grid_step: 10 },
      contract: {
        schema_version: "studio.metric-contract.v1", kind: "characterize", definition: "Rate",
        units: { current: "pA" }, applicability: [], limitations: [], domain: "partial", domain_detail: {},
      },
      sensitivity: [{ param: "b", status: "not_perturbable", rate_change: null, reason: "Zero scale" }],
    };
    expect(characterizeProgressMessageState({ type: "complete", result })).toEqual(characterizeCompleteState(result));
    const perturbations = [{ param: "g", status: "measured", rate_change: 0 }];
    expect(characterizeProgressMessageState({ type: "complete", result: { ...result, sensitivity: perturbations } }))
      .toEqual(characterizeCompleteState({ ...result, sensitivity: [{ param: "g", status: "measured", rate_change: 0 }] }));
    const untried = { ...result, sensitivity_untried: ["c", "d"] };
    expect(characterizeProgressMessageState({ type: "complete", result: untried })).toEqual(characterizeCompleteState(untried));
    for (const names of ["c", null, ["c", 4]]) {
      expect(characterizeProgressMessageState({ type: "complete", result: { ...result, sensitivity_untried: names } }))
        .toEqual(characterizeFailureState("Malformed characterisation result"));
    }
    const contract = { ...result.contract, units: {} };
    expect(characterizeProgressMessageState({ type: "complete", result: { ...result, contract } })).toEqual(
      characterizeFailureState("Malformed characterisation result"),
    );
  });

  it("builds request config and start state", () => {
    expect(characterizeRequestConfig({
      current: 9,
      dt: 0.05,
      duration: 120,
      modelParams: { tau_m: 10 },
      selectedModelName: "lif",
      protocol: "sine",
      frequencyHz: 30,
      seed: "18446744073709551615",
      trial: "replay",
    })).toEqual({
      current: 9,
      dt: 0.05,
      duration: 120,
      name: "lif",
      params: { tau_m: 10 },
      protocol: "sine",
      frequency_hz: 30,
      seed: "18446744073709551615",
      trial: "replay",
    });
    expect(characterizeRunStartState()).toEqual({
      activeTab: "characterize",
      busyWith: "Characterization",
      error: null,
      isSimulating: true,
      progressMsg: "Starting characterisation...",
      progressPct: 0,
    });
  });

  it("builds bounded progress and completion patches", () => {
    const result = characterizeResponse();

    expect(characterizeProgressState({
      msg: "Scanning current",
      pct: 48.6,
      type: "progress",
    })).toEqual({
      progressMsg: "Scanning current",
      progressPct: 49,
    });
    expect(characterizeProgressState({ pct: 150, type: "progress" })).toEqual({
      progressMsg: "",
      progressPct: 100,
    });
    expect(characterizeCompleteState(result)).toEqual({
      charResult: result,
      isSimulating: false,
      progressMsg: "",
      progressPct: 100,
    });
  });

  it("normalises failures from errors, strings, and empty payloads", () => {
    expect(characterizeFailureState(new Error("socket closed"))).toEqual({
      error: "socket closed",
      isSimulating: false,
      progressMsg: "",
      progressPct: 0,
    });
    expect(characterizeFailureState("backend unavailable")).toEqual({
      error: "backend unavailable",
      isSimulating: false,
      progressMsg: "",
      progressPct: 0,
    });
    expect(characterizeFailureState("", "Fallback")).toEqual({
      error: "Fallback",
      isSimulating: false,
      progressMsg: "",
      progressPct: 0,
    });
  });

  it("maps websocket progress, complete, error, and heartbeat messages", () => {
    const result = characterizeResponse({
      spike_count: 4,
      stats: {
        isi_cv: 0.2,
        isi_histogram: { counts: [1, 2], edges: [0, 5, 10] },
        isi_mean_ms: 5,
        rate_hz: 50,
      },
      threshold_current: 1.5,
    });

    expect(characterizeProgressMessageState({
      msg: "Complete",
      pct: 100,
      type: "progress",
    })).toEqual({
      progressMsg: "Complete",
      progressPct: 100,
    });
    expect(characterizeProgressMessageState({
      result,
      type: "complete",
    })).toEqual(characterizeCompleteState(result));
    expect(characterizeProgressMessageState({
      msg: "worker failed",
      type: "error",
    })).toEqual(characterizeFailureState("worker failed"));
    // The message of a refusal is general; its detail is what the HTTP route says of the same request.
    const refused = { type: "error" as const, msg: "Invalid simulation input" };
    expect(characterizeProgressMessageState({
      ...refused, detail: { error: "invalid_model_input", model: "AdExNeuron", field: "params.tau", reason: "must be a finite number" },
    })).toEqual(characterizeFailureState("params.tau: must be a finite number"));
    for (const detail of [undefined, null, {}, ""]) {
      expect(characterizeProgressMessageState({ ...refused, detail })).toEqual(characterizeFailureState(refused.msg));
    }
    expect(characterizeProgressMessageState({ type: "heartbeat" })).toBeNull();
    expect(characterizeProgressMessageState({ type: "progress", pct: Number.POSITIVE_INFINITY }))
      .toEqual({ progressMsg: "", progressPct: 0 });
  });

  it("fails closed on malformed complete payloads", () => {
    expect(characterizeProgressMessageState({
      result: { max_rate: Number.NaN },
      type: "complete",
    })).toEqual(characterizeFailureState("Malformed characterisation result"));
    expect(characterizeProgressMessageState({
      result: {
        ...characterizeResponse(),
        fi_curve: { currents: [0], rates: ["bad"] },
      },
      type: "complete",
    })).toEqual(characterizeFailureState("Malformed characterisation result"));
    // Interval statistics share the simulation answer's contract: a mean and a CV without their histogram do not
    // fit together, which the service cannot send (ruling R1(b)).
    expect(characterizeProgressMessageState({
      result: { ...characterizeResponse(), stats: { rate_hz: 25, isi_mean_ms: 40, isi_cv: 0.1, isi_histogram: null } },
      type: "complete",
    })).toEqual(characterizeFailureState("Malformed characterisation result"));
    // Nor do statistics without intervals belong to a run with two spikes.
    expect(characterizeProgressMessageState({ result: characterizeResponse({ spike_count: 2 }), type: "complete" }))
      .toEqual(characterizeFailureState("Malformed characterisation result"));
  });
});
