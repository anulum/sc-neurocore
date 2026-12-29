// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio guided default-flow panel tests
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { computeGuidedFlowState } from "../guidedFlowState";
import type { GuidedRunController } from "../guidedRunController";
import GuidedFlowPanel from "./GuidedFlowPanel";

describe("GuidedFlowPanel", () => {
  it("renders step titles, progress, current step, and blocked reasons", () => {
    const state = computeGuidedFlowState({
      modelSelected: true,
      simulationComplete: true,
      analysisComplete: false,
      trainingComplete: false,
      trainingSkipped: false,
      compileComplete: false,
      cosimApplicable: false,
      cosimComplete: false,
      synthesisComplete: false,
      evidenceExported: false,
    });

    const html = renderToStaticMarkup(<GuidedFlowPanel state={state} />);

    expect(html).toContain("Guided flow");
    expect(html).toContain("2/7");
    expect(html).toContain("Design");
    expect(html).toContain("Synthesise");
    expect(html).toContain("Export evidence");
    expect(html).toContain('data-step="analyse"');
    expect(html).toContain('aria-current="step"');
    // Train is downstream of analyse and renders its blocked reason.
    expect(html).toContain("Requires Analyse");
    expect(html).toContain("(optional)");
  });

  it("marks every step done for a completed flow", () => {
    const state = computeGuidedFlowState({
      modelSelected: true,
      simulationComplete: true,
      analysisComplete: true,
      trainingComplete: true,
      trainingSkipped: false,
      compileComplete: true,
      cosimApplicable: false,
      cosimComplete: false,
      synthesisComplete: true,
      evidenceExported: true,
    });

    const html = renderToStaticMarkup(<GuidedFlowPanel state={state} />);

    expect(html).toContain("7/7");
    expect(html).not.toContain('aria-current="step"');
    expect(html).not.toContain("blocked");
  });

  it("closes its button while there is no step to take or the page is busy, and has none without a run", () => {
    const state = computeGuidedFlowState({
      modelSelected: true, simulationComplete: false, analysisComplete: false, trainingComplete: false, trainingSkipped: false,
      compileComplete: false, cosimApplicable: false, cosimComplete: false, synthesisComplete: false, evidenceExported: false,
    });
    const button = (nextActionKey: GuidedRunController["nextActionKey"] | null, workspaceBusy = false) => {
      const controller = nextActionKey === null ? undefined : {
        blockerReason: null, completedEvidence: [], exportReady: false, nextActionKey, nextActionLabel: "Simulate",
        runNextStep: () => Promise.reject(new Error("A closed button was pressed.")),
      };
      const html = renderToStaticMarkup(<GuidedFlowPanel state={state} controller={controller} workspaceBusy={workspaceBusy} />);
      return /<button aria-label="Run next guided step"[^>]*>/.exec(html)?.[0].includes('disabled=""') ?? null;
    };
    expect([button("run-simulation"), button("run-simulation", true), button("blocked"), button("complete"), button(null)])
      .toEqual([false, true, true, true, null]);
  });

  it("points at a failed step as the one to retry and shows why it failed", () => {
    const state = computeGuidedFlowState({
      modelSelected: true,
      simulationComplete: true,
      analysisComplete: true,
      trainingComplete: false,
      trainingSkipped: true,
      compileComplete: false,
      cosimApplicable: true,
      cosimComplete: false,
      synthesisComplete: false,
      evidenceExported: false,
      failures: { compile: "RTL emission failed" },
    }, {
      analyse: true,
      compile: true,
      cosim: false,
      design: true,
      export: true,
      simulate: true,
      synthesise: true,
      train: true,
    }, { cosim: "Bit-exact co-simulation is available only for euler or map integrators." });

    const html = renderToStaticMarkup(<GuidedFlowPanel state={state} />);

    expect(html).toContain("3/8 (1 skipped)");
    expect(html).toMatch(/data-step="compile" data-status="failed" aria-current="step"/);
    expect(html).toContain("failed: RTL emission failed");
    expect(html).toContain(
      "unsupported: Bit-exact co-simulation is available only for euler or map integrators.",
    );
    expect(html).toContain("skipped: by choice; not training evidence");
  });
});
