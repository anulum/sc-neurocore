// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Characterisation evidence in plots and SVG

import { describe, expect, it } from "vitest";

import type { CharacterizeResponse } from "./api/types";
import {
  characterisationDomain, characterisationDrive, characterisationSamples, characterisationSegments, characterisationSensitivity,
  characterisationThreshold,
} from "./characterisationPresentation";
import { characterisationSvg } from "./characterisationSvg";
import { characterizeRequestConfig, type CharacterizeRequestInput } from "./characterizeStoreState";

const empty: CharacterizeResponse = {
  pattern: { pattern: "silent", description: "No spikes" },
  fi_curve: { currents: [], rates: [] },
  threshold_current: null,
  max_rate: null,
  state_ranges: {},
  top_sensitivities: [],
  spike_count: 0,
  stats: { rate_hz: 0, isi_mean_ms: null, isi_cv: null, isi_histogram: null },
};

/** What the picture says of the experiment. */
const experiment: CharacterizeRequestInput = {
  selectedModelName: "LapicqueNeuron", modelParams: { tau: 20 }, current: 4, dt: 0.1, duration: 80,
  protocol: "constant", frequencyHz: 37.5, seed: null, trial: "replay",
};

describe("characterisation evidence", () => {
  it("names the model and its drive, and holds everything that was asked for", () => {
    const driven = (protocol: Record<string, unknown>) => ({ ...empty, base_run: { current: 4, rate_hz: 0, protocol } });
    const constant = characterisationSvg(driven({ kind: "constant", frequency_hz: null }), experiment);
    expect(constant).toContain("<title>Model characterisation of LapicqueNeuron, f-I curve</title>");
    expect(constant).toContain(">Model characterisation: LapicqueNeuron</text>");
    expect(constant).toContain(">Drive: constant, base current 4 model units, runs of 80 ms</text>");
    const metadata = /<metadata>(.*)<\/metadata>/.exec(constant)?.[1]?.replaceAll("&quot;", '"') ?? "";
    expect(JSON.parse(metadata)).toMatchObject({ experiment: characterizeRequestConfig(experiment) });

    const sine = characterisationSvg(driven({ kind: "sine", frequency_hz: 37.5 }), { ...experiment, protocol: "sine", selectedModelName: "A<b>" });
    expect(sine).toContain("Drive: sine at 37.5 Hz, base current 4 model units, runs of 80 ms");
    expect(sine).toContain(">Model characterisation: A&lt;b&gt;</text>");
    // A result of an older service that does not say how its runs were driven.
    expect(characterisationDrive(empty, experiment)).toBe("Drive: constant, base current 4 model units, runs of 80 ms");
  });

  it("preserves measured zero and missing samples without connecting across a gap", () => {
    const result: CharacterizeResponse = {
      ...empty,
      fi_curve: {
        currents: [0, 1, 2, 3, 4],
        rates: [0, 0.0000001, null, null, 8],
        statuses: ["measured", "measured", "refused", "failed", "measured"],
        reasons: [null, null, "Input < minimum & must be finite", "Unstable trajectory", null],
      },
      max_rate: 8,
      threshold: { status: "bracketed", lower: 0, upper: 1, grid_step: 1 },
      base_run: { current: 4, rate_hz: 8, protocol: { kind: "constant" } },
      sensitivity: [{ param: "a", status: "measured", rate_change: 0.0000001 }],
    };
    const samples = characterisationSamples(result);
    expect(characterisationSegments(samples)).toEqual([[[0, 0], [1, 0.0000001]], [[4, 8]]]);
    expect(characterisationDomain(samples)).toBe("3 of 5 currents measured, 1 refused, 1 failed");
    const svg = characterisationSvg(result, experiment);
    expect(svg.match(/<polyline /g)).toHaveLength(2);
    expect(svg.match(/data-sample-status="measured"/g)).toHaveLength(3);
    expect(svg).toContain("Input &lt; minimum &amp; must be finite");
    expect(svg).toContain('data-sample-status="failed"');
    expect(svg).toContain("0 Hz</title>");
    expect(svg).toContain("Sampled onset: (0, 1] model units, grid step 1");
    expect(svg).not.toContain("NaN");
    expect(characterisationSensitivity({ param: "a", status: "measured", rate_change: 0.0000001 }))
      .toBe("1e-7 Hz change");
  });

  it("marks legacy unverified observations without endorsing their old threshold", () => {
    const legacy = { ...empty, fi_curve: { currents: [0], rates: [0] }, threshold_current: 8 };
    expect(characterisationDomain(characterisationSamples(legacy))).toBe("0 of 1 currents measured, 1 unverified");
    const svg = characterisationSvg(legacy, experiment);
    expect(svg).toContain('data-sample-status="unverified"');
    expect(svg).toContain("Unverified in this legacy result");
    expect(svg).not.toContain("<circle ");
    expect(svg).not.toContain("NaN");
    expect(characterisationSvg(empty, experiment)).not.toContain("NaN");
  });

  it("uses the declared axis unit and guards against a missing stored rate", () => {
    const result: CharacterizeResponse = {
      ...empty,
      fi_curve: { currents: [0], rates: [null], statuses: ["measured"] },
      contract: {
        schema_version: "studio.metric-contract.v1", kind: "characterize",
        definition: "Sampled firing rate", units: { current: "pA" },
        applicability: [], limitations: [], domain: "empty", domain_detail: {},
      },
    };
    const svg = characterisationSvg(result, experiment);
    expect(svg).toContain("Current (pA)");
    expect(svg).toContain('data-sample-status="unverified"');
    expect(svg).not.toContain("<circle ");
  });

  it.each([
    { status: "no_firing_observed", upper: null, label: "No firing observed in the sweep" },
    { status: "unknown", upper: null, label: "Unknown in the measured sweep" },
    { status: "partial", upper: 10, label: "Partial, at or below 10 model units" },
  ] as const)("describes a sampled threshold with status $status", ({ status, upper, label }) => {
    const trial = { ...empty, threshold: { status, lower: null, upper, grid_step: 1 } };
    expect(characterisationThreshold(trial)).toBe(label);
  });
});
