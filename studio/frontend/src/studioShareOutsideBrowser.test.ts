// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — sharing outside a browser, where there is no address and no clipboard

import { describe, expect, it } from "vitest";

import { browserStudioShareRuntime, copyModelLinkInRuntime, copyStudioShareUrlInRuntime } from "./studioShareRuntime";

describe("sharing outside a browser", () => {
  it("has nothing to share with, and says so for both kinds of link", async () => {
    expect(browserStudioShareRuntime()).toBeNull();
    await expect(copyStudioShareUrlInRuntime({
      sourceMode: "model", selectedModelName: "AdExNeuron", equations: [], threshold: "", reset: "", detection: "level", modelParams: {},
      odeParams: {}, odeInit: {}, dt: 0.1, duration: 100, current: 10, protocol: "constant",
    })).resolves.toEqual({ ok: false, message: "Share URL is available only in a browser session." });
    await expect(copyModelLinkInRuntime("AdExNeuron"))
      .resolves.toEqual({ ok: false, message: "A model link is available only in a browser session." });
  });
});
