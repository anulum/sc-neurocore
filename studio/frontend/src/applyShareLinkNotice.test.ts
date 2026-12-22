// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a refused link stays said when a run starts

// @vitest-environment happy-dom

import { afterEach, describe, expect, it } from "vitest";

import type { ModelSummary } from "./api/client";
import { useStudioStore } from "./stores/studio";
import { studioAnalysisStartState } from "./studioAnalysisState";

describe("applyShareLink refusal", () => {
  const initial = useStudioStore.getState();
  afterEach(() => {
    useStudioStore.setState(initial, true);
    window.location.hash = "";
  });

  it("outlives the start of the startup simulation", async () => {
    // The live suite caught this: the link was refused, then the automatic
    // simulation of the default model started a second later, cleared
    // `error`, and the message was gone.
    window.location.hash = "#model=NoSuchNeuron";
    useStudioStore.setState({ models: [{ name: "LIFNeuron" } as ModelSummary] });

    await useStudioStore.getState().applyShareLink();
    useStudioStore.setState(studioAnalysisStartState());

    const state = useStudioStore.getState();
    expect(state.linkNotice).toBe(
      'This link opens "NoSuchNeuron", which this catalogue does not hold. '
      + "It may have been renamed since the link was made.",
    );
    expect(state.error).toBeNull();
  });

  it("refuses a retired experiment link without changing the active settings", async () => {
    const settings = { current: 12, duration: 180, protocol: "burst" as const };
    window.location.hash = window.btoa(JSON.stringify({
      m: "model", mn: "RetiredNotebookNeuron", c: 17, d: 120, pr: "step",
    }));
    useStudioStore.setState({
      ...settings,
      models: [{ name: "LIFNeuron" } as ModelSummary],
    });

    await useStudioStore.getState().applyShareLink();

    expect(useStudioStore.getState()).toMatchObject(settings);
    expect(useStudioStore.getState().linkNotice).toContain(
      'This link opens "RetiredNotebookNeuron", which this catalogue does not hold.',
    );
  });
});
