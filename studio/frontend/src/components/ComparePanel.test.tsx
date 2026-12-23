// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the A/B compare panel, mounted with its store
// @vitest-environment happy-dom

import { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchModels, fetchModelDetail } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { modelDetailLoadedState } from "../modelSelectionStoreState";
import { useStudioStore } from "../stores/studio";
import { studioInitialData } from "../stores/studioInitialState";
import { studioViewIsOutdated } from "../studioResultInputs";
import ComparePanel from "./ComparePanel";

let server: CandidateTestServer | undefined;
let models: Awaited<ReturnType<typeof fetchModels>>;
let primary: Awaited<ReturnType<typeof fetchModelDetail>>;
let root: Root;
let container: HTMLDivElement;
const dom = window as unknown as Window;

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  dom.happyDOM.settings.fetch.requestHeaders = [{
    url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
    headers: { "sec-fetch-site": "same-origin" },
  }];
  models = await fetchModels();
  primary = await fetchModelDetail("AdExNeuron");
}, 90_000);

afterAll(async () => { await server?.stop(); });

beforeEach(() => {
  useStudioStore.setState({
    ...studioInitialData, ...modelDetailLoadedState(primary), models,
    selectedModelName: "AdExNeuron", activeTab: "trace", duration: 80, current: 12.5,
    protocol: "sine", frequencyHz: 37,
  });
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => { root.unmount(); });
  await dom.happyDOM.waitUntilComplete();
  container.remove();
});

/** Mount the panel. */
async function mount(): Promise<void> {
  await act(async () => { root.render(<ComparePanel />); await Promise.resolve(); });
}

/** The model B picker. */
function picker(): HTMLSelectElement {
  const select = container.querySelector<HTMLSelectElement>('select[aria-label="Model B"]');
  if (select === null) throw new Error("the panel drew no model B picker");
  return select;
}

/** The run button. */
function runButton(): HTMLButtonElement {
  const button = [...container.querySelectorAll("button")].find((item) => item.textContent === "Run A/B");
  if (button === undefined) throw new Error("the panel drew no run button");
  return button;
}

/**
 * Choose model B through the change event.
 *
 * @param value - The model's name.
 */
async function chooseModelB(value: string): Promise<void> {
  await act(async () => {
    picker().value = value;
    picker().dispatchEvent(new Event("change", { bubbles: true }));
    await Promise.resolve();
  });
}

describe("ComparePanel", () => {
  it("shows itself only in the trace and compare views", async () => {
    await mount();
    for (const [tab, shown] of [["trace", true], ["compare", true], ["canvas", false], ["train", false]] as const) {
      await act(async () => { useStudioStore.getState().setActiveTab(tab); });
      expect(container.querySelector("h2")?.textContent === "A/B compare").toBe(shown);
    }
  });

  it("offers every other catalogue model as model B", async () => {
    await mount();
    expect([...picker().options].map((option) => option.value)).toEqual([
      "", ...models.map((model) => model.name).filter((name) => name !== "AdExNeuron"),
    ]);
    expect(runButton().title).toBe("Run model B beside AdExNeuron on the same drive");
  });

  it("requires a second model and disables comparison after clearing it", async () => {
    await mount();
    expect(runButton().disabled).toBe(true);
    await chooseModelB("Izhikevich2007Neuron");
    expect(runButton().disabled).toBe(false);
    await chooseModelB("");
    expect(runButton().disabled).toBe(true);
  });

  it("rejects the former selection after a catalogue refresh removes it", async () => {
    await mount();
    await chooseModelB("Izhikevich2007Neuron");
    await act(async () => { useStudioStore.setState({ models: models.filter((m) => m.name !== "Izhikevich2007Neuron") }); });
    expect(picker().value).toBe("");
    expect(runButton().disabled).toBe(true);
  });

  it("does not compare the primary model against itself after a switch", async () => {
    await mount();
    await chooseModelB("Izhikevich2007Neuron");
    await act(async () => {
      await useStudioStore.getState().selectModel("Izhikevich2007Neuron");
      await dom.happyDOM.waitUntilComplete();
    });
    expect(useStudioStore.getState().error).toBeNull();
    expect(useStudioStore.getState().isSimulating).toBe(false);
    expect(runButton().title).toContain("beside Izhikevich2007Neuron");
    expect(runButton().disabled).toBe(true);
    expect(picker().value).toBe("");
    await chooseModelB("AdExNeuron");
    expect(runButton().disabled).toBe(false);
  }, 60_000);

  it("runs both models on the selected sine drive and blocks overlapping runs", async () => {
    await mount();
    await chooseModelB("Izhikevich2007Neuron");
    await act(async () => { runButton().click(); });
    expect(runButton().disabled).toBe(true);
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    const { compareResult, error, activeTab } = useStudioStore.getState();
    expect(error).toBeNull();
    expect(activeTab).toBe("compare");
    expect(runButton().disabled).toBe(false);
    if (!compareResult) throw new Error("The server returned no comparison");
    for (const side of [compareResult.a, compareResult.b]) {
      expect(side.experiment?.protocol).toMatchObject({ kind: "sine", frequency_hz: 37 });
      expect(side.raw?.drive?.[1]).toBeCloseTo(12.5 * Math.sin(2 * Math.PI * 37 * side.dt / 1000), 11);
      expect(side.time.at(-1)).toBeCloseTo(80);
    }
    expect(compareResult.a.states).not.toEqual(compareResult.b.states);
  }, 60_000);

  it("keeps a comparison up to date only while its model B is the chosen one", async () => {
    await mount();
    await chooseModelB("Izhikevich2007Neuron");
    await act(async () => { runButton().click(); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    const { compareResult } = useStudioStore.getState();
    expect(compareResult).not.toBeNull();
    const outdated = () => studioViewIsOutdated(useStudioStore.getState());
    expect(outdated()).toBe(false);
    for (const other of ["LapicqueNeuron", ""]) {
      await chooseModelB(other);
      expect(outdated()).toBe(true);
      expect(useStudioStore.getState().compareResult).toBe(compareResult);
      await chooseModelB("Izhikevich2007Neuron");
      expect(outdated()).toBe(false);
    }
  }, 60_000);

  it("runs model B as a fresh trial too when the page asks for one", async () => {
    useStudioStore.setState({ trial: "fresh" });
    await mount();
    await chooseModelB("EscapeRateNeuron");
    await act(async () => { runButton().click(); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    const { compareResult, error } = useStudioStore.getState();
    expect(error).toBeNull();
    expect(compareResult?.b.experiment?.randomness).toMatchObject({ trial: "fresh", effective_trial: "fresh", seed_source: "drawn" });
  }, 60_000);
});
