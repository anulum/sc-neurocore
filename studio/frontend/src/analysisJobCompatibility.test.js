// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Analysis compatibility for JavaScript callers

import { expect, it } from "vitest";
import { buildAnalysisJobRequest } from "./analysisJobRequest";
import { buildStudioAnalysisJobSelection } from "./studioAnalysisJobSelection";

it("refuses a newer analysis by name without treating it as an existing sweep", () => {
  const analysis = "phase_portrait";
  const config = {
    sourceMode: "model",
    selectedModelName: "lif",
    modelParams: { tau: 10, capacitance: 1 },
    equations: ["dv/dt = -(v - e_l) / tau + i"],
    threshold: "v > -50",
    reset: "v = -65",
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
  expect(buildStudioAnalysisJobSelection({
    ...config, analysis, sweepParam: "tau", sweepParamY: "capacitance",
  })).toEqual({ ok: false, error: "analysis_selection_kind_unsupported:phase_portrait" });
  expect(buildAnalysisJobRequest(config, { analysis })).toEqual({
    ok: false, error: "analysis_request_kind_unsupported:phase_portrait",
  });
});
