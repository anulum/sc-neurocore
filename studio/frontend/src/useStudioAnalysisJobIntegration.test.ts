// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what the analysis panel shows and may start

import { describe, expect, it } from "vitest";

import type { StudioSimulationConfigInput } from "./studioSimulationConfig";
import {
  resolveStudioAnalysisJobIntegration,
  studioAnalysisJobIntegrationCanSubmit,
  type StudioAnalysisJobIntegrationInput,
} from "./useStudioAnalysisJobIntegration";

const modelInput: StudioSimulationConfigInput = {
  sourceMode: "model",
  selectedModelName: "lif",
  modelParams: { tau: 10, capacitance: 1 },
  equations: ["dv/dt = 0"],
  threshold: "v > -50",
  reset: "v = -65",
  detection: "level",
  odeParams: { tau: 20, e_l: -65 },
  odeInit: { v: -65 },
  dt: 0.1,
  duration: 100,
  current: 12,
  protocol: "constant",
  frequencyHz: 10,
  seed: null,
  trial: "replay",
};

const baseInput: StudioAnalysisJobIntegrationInput = {
  simulation: modelInput,
  analysis: "fi_curve",
  sweepParam: "tau",
  sweepParamY: "capacitance",
};

describe("resolveStudioAnalysisJobIntegration (pure)", () => {
  it("builds request and applies capability/disabled gates", () => {
    const ok = resolveStudioAnalysisJobIntegration(baseInput);
    expect(ok.request.ok).toBe(true);
    expect(ok.disabled).toBe(false);
    expect(
      resolveStudioAnalysisJobIntegration(baseInput, {
        capabilityEnabled: false,
      }).disabled,
    ).toBe(true);
    expect(
      studioAnalysisJobIntegrationCanSubmit({
        sessionCanSubmit: true, disabled: true, requestOk: true,
      }),
    ).toBe(false);
  });
});
