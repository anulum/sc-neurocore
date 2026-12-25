// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Mounted network editor with the real pipeline API
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import type { PipelineCosimStep } from "../src/api/client";
import { startCandidateTestServer } from "../src/candidateTestServer";
import NetworkCanvas from "../src/components/NetworkCanvas";
import { useStudioStore } from "../src/stores/studio";

it("discards delayed pipeline evidence after editing the network", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const initial = useStudioStore.getState();
  const settings = dom.happyDOM.settings.fetch;
  const previous = settings.interceptor;
  const headers = settings.requestHeaders;
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const state = useStudioStore.getState;
  const button = (title: string) => {
    const control = Array.from(container.querySelectorAll("button")).find(
      (item) => item.textContent.trim() === title,
    );
    if (!control) throw new Error(`Missing ${title}`);
    return control;
  };
  const click = (title: string) => { act(() => { button(title).click(); }); };
  const wait = async (ready: () => boolean) => {
    await act(async () => {
      await expect.poll(() => state().error ?? ready(), { timeout: 15_000 }).toBe(true);
    });
  };
  let release!: () => void;
  let hold = new Promise<void>((resolve) => { release = resolve; });
  const responses: number[] = [];
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    settings.interceptor = {
      afterAsyncResponse: async ({ request, response }) => {
        if (new URL(request.url).pathname === "/api/pipeline/run") {
          responses.push(response.status);
          await hold;
        }
      },
    };
    act(() => { root.render(<NetworkCanvas />); });

    click("Table view");
    click("+ Exc");
    await wait(() => state().graphPopulations.length === 1);
    const population = state().graphPopulations[0];
    if (!population) throw new Error("Missing population");
    act(() => { state().updatePopulation(population.id, { count: 1 }); });
    click("Pipeline → ICE40");
    await wait(() => responses.length === 1);
    expect(container.querySelector('[data-testid="pipeline-running"]')).toBeTruthy();
    click("+ Inh");
    await wait(() => state().graphPopulations.length === 2);
    expect(responses).toEqual([200]);
    expect(button("Pipeline → ICE40").disabled).toBe(true);
    click("Undo");
    expect(state().graphPopulations).toHaveLength(1);
    release();
    await wait(() => !state().isSimulating);
    expect(state().pipelineResult).toBeNull();
    expect(container.textContent).not.toMatch(/Pipeline (complete|failed)/);

    click("Pipeline → ICE40");
    await wait(() => !state().isSimulating);
    expect(state().pipelineResult).toMatchObject({
      success: true, target: "ice40",
      steps: { simulate: { n_total: 1 }, cosimulate: { rtl_matches_bit_true_model: true } },
    });
    expect(container.textContent).toMatch(/Pipeline complete: .* → ICE40/);
    // The sentence names the numbers of this very run.
    const { cosimulate, simulate } = state().pipelineResult?.steps as { cosimulate: PipelineCosimStep; simulate: { n_steps: number } };
    expect(cosimulate).toMatchObject({ steps: simulate.n_steps, run_steps: simulate.n_steps });
    expect(container.textContent).toContain(`reproduces its bit-true model on all ${String(simulate.n_steps)} steps`);
    const completed = state().pipelineResult;
    act(() => { state().updatePopulation(population.id, { position: { x: 240, y: 180 } }); });
    expect(state().pipelineResult).toBe(completed);
    click("Simulate");
    await wait(() => !state().isSimulating);
    const simulation = state().graphSimResult;
    expect(simulation).toMatchObject({ n_total: 1 });
    expect(state().pipelineResult).toBe(completed);
    act(() => { state().setSynthTarget("unsupported"); });
    expect(state().graphSimResult).toBe(simulation);
    expect(container.textContent).not.toContain("Pipeline complete:");

    hold = new Promise<void>((resolve) => { release = resolve; });
    click("Pipeline → UNSUPPORTED");
    await wait(() => responses.length === 3);
    expect(responses).toEqual([200, 200, 422]);
    act(() => { state().setSynthTarget("ice40"); });
    release();
    await wait(() => !state().isSimulating);
    expect(state().error).toBeNull();
    expect(state().pipelineRunning).toBe(false);

    act(() => { state().updatePopulation(population.id, {
      drive: { kind: "poisson", rate_hz: 10, weight: 1, seed: 5 },
    }); });
    click("Pipeline → ICE40");
    await wait(() => !state().isSimulating);
    expect(state().pipelineResult).toMatchObject({ success: false, step: "lower" });
    expect(container.textContent).toContain("Pipeline failed at lower");
    click("+ Inh");
    await wait(() => state().graphPopulations.length === 2);
    expect(container.textContent).not.toContain("Pipeline failed");
    expect(state().pipelineResult).toBeNull();
  } finally {
    release();
    act(() => { root.unmount(); });
    container.remove();
    settings.interceptor = previous;
    settings.requestHeaders = headers;
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 90_000);
