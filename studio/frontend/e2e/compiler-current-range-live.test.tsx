// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Inspector controls with real supervised native compiler jobs
// @vitest-environment happy-dom

import { act } from "react";
import { expect, it } from "vitest";
import { fetchModelDetail } from "../src/api/client";
import { useStudioStore } from "../src/stores/studio";
import { container, openWorkbench } from "./compilerInspectorFixture";

// A deadline during co-simulation must not leave a pending React update in
// the worker running the remaining inspector cases. Keep this file isolated.
it("stops guided routing when the current would wrap in the compiled format", async () => {
  const detail = await fetchModelDetail("PerfectIntegratorNeuron");
  const state = useStudioStore.getState();
  await act(async () => {
    useStudioStore.setState({ sourceMode: "model", selectedModelName: detail.name, modelDetail: detail,
      modelParams: { v_threshold: 1 }, modelIntegrator: "map", modelQFormat: "Q8.8", dt: detail.dt,
      current: 1000 });
    await state.runSimulation();
    await state.runFICurve();
    await state.runCompile();
  });
  expect(useStudioStore.getState().compileTraceability).not.toBeNull();
  await openWorkbench();
  await act(async () => {
    await expect.poll(() => useStudioStore.getState().capabilities.length, { timeout: 20_000 })
      .toBeGreaterThan(0);
  });
  const action = container.querySelector<HTMLButtonElement>('button[aria-label="Run next guided step"]');
  expect(action?.textContent).toContain("Skip training");
  await act(async () => { action?.click(); });
  expect(action?.textContent).toContain("Run RTL co-sim");
  await act(async () => {
    action?.click();
    await expect.poll(() => useStudioStore.getState().stageFailure?.message, { timeout: 20_000 })
      .toContain("outside Q8.8");
  });
  expect(action?.textContent).toContain("Retry: Run RTL co-sim");
  expect(container.querySelector(".error-banner")?.textContent).toContain("outside Q8.8");
  expect(useStudioStore.getState().cosimResult).toBeNull();
  expect(useStudioStore.getState().latestSynthesisJobId).toBeNull();
  const format = container.querySelector<HTMLSelectElement>('select[aria-label="Q-format"]');
  if (!format) throw new Error("Missing fixed-point selection");
  act(() => {
    format.value = "Q16.16";
    format.dispatchEvent(new Event("change", { bubbles: true }));
  });
  expect(container.textContent).not.toContain("outside Q8.8");
  expect(action?.textContent).toBe("Run next step: Compile RTL");
  await act(async () => {
    action?.click();
    await expect.poll(() => useStudioStore.getState().compileTraceability, { timeout: 20_000 })
      .toMatchObject({ source_payload: { q_format: "Q16.16" } });
  });
  expect(action?.textContent).toBe("Run next step: Run RTL co-sim");
  expect(container.querySelector('[data-step="cosim"]')?.textContent).not.toContain("outside Q8.8");
  const read = useStudioStore.getState;
  const compiled = read().compileTraceability;
  await act(async () => {
    action?.click();
    expect(read().isSimulating).toBe(true);
    read().setCurrent(0.5);
    await expect.poll(() => read().isSimulating, { timeout: 20_000 }).toBe(false);
  });
  expect(read().compileTraceability).toBe(compiled);
  expect(read().cosimResult).toBeNull();
  expect(read().stageFailure).toBeNull();
  expect(read().latestSynthesisJobId).toBeNull();
}, 90_000);
