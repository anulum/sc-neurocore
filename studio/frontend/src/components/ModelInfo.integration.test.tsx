// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what the panel of the open model says, with models of a running service

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import type { ModelDetail } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { formatCitation } from "../citation";
import { useStudioStore } from "../stores/studio";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import ModelInfo from "./ModelInfo";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const headers = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

beforeEach(async () => {
  await allow("granted");
  await navigator.clipboard.writeText("what the reader had copied before");
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  await act(async () => { root.render(<ModelInfo />); await Promise.resolve(); });
});

afterEach(async () => {
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  // An opened model runs after a short delay; nothing of it may reach the next case.
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS + 50); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { interval: 25 }).toBe(false);
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = headers;
  await server?.stop();
});

/** Let the reader allow the page to write to the clipboard, or forbid it, as the settings of a browser do. */
async function allow(state: "granted" | "denied"): Promise<void> {
  Object.assign(await dom.navigator.permissions.query({ name: "clipboard-write" }), { state });
}

/** Open a model of the catalogue, and give what the service says about it. */
async function open(name: string): Promise<ModelDetail> {
  await act(async () => { await get().selectModel(name); });
  const { modelDetail } = get();
  if (modelDetail?.name !== name) throw new Error(`${name} did not open.`);
  return modelDetail;
}

/** Press a button of the panel, and let the page follow. */
async function press(name: string): Promise<void> {
  const button = [...host.querySelectorAll("button")].find(({ textContent }) => textContent.includes(name));
  if (button === undefined) throw new Error(`The panel has no button ${name}.`);
  await act(async () => { button.click(); await new Promise((resolve) => { setTimeout(resolve, 20); }); });
}

/** One line of the contract: its label and what stands beside it. */
const line = (id: string) => host.querySelector(`[data-testid="model-${id}"]`)?.textContent;
/** All lines without a name of their own, as label and value. */
const lines = () => Object.fromEntries([...host.querySelectorAll(".info-item")].map((item) =>
  [item.querySelector(".info-label")?.textContent ?? "", item.querySelector(".info-value")?.textContent ?? ""]));
/** What the panel announces. */
const announced = () => [...host.querySelectorAll('[role="status"]')].map(({ textContent }) => textContent).filter((text) => text !== "");
const byHand = () => host.querySelector<HTMLTextAreaElement>('textarea[aria-label="Citation for manual copying"]');

describe("the contract of the open model", () => {
  it.each(["AdExNeuron", "EscapeRateNeuron"])("is told as the descriptor of %s states it", async (name) => {
    const model = await open(name);
    expect(model.terminal_silicon_tier).toMatch(/^H[1-5]$/);
    expect([line("validation-metric"), line("integration-method"), line("terminal-reason")]).toEqual([
      `validation:${model.validation_metric}`, `integrator:${model.integration_method}`,
      `terminal:${model.terminal_silicon_tier} — ${model.terminal_reason}`]);
    expect([model.validation_metric, model.integration_method, model.terminal_reason]).not.toContain("");
    expect(lines()).toMatchObject({
      "vars:": model.state_vars.map((state) => state.name).join(", "), "params:": String(model.params.length), "dt:": String(model.dt),
      "steps:": Math.floor(get().duration / get().dt).toLocaleString(),
    });
    expect(host.textContent).toContain(model.docstring);
    expect([host.textContent.includes(model.family), host.textContent.includes(model.maturity)]).toEqual([true, true]);
  });

  it("names the declared step beside the one a run starts with, where they differ", async () => {
    const step = async (name: string) => {
      const { dt, source_dt } = await open(name);
      return [dt, source_dt, lines()["dt:"], lines()["declared dt:"]];
    };
    expect(await step("LapicqueNeuron")).toEqual([1, 0.01, "1", "0.01"]);
    expect(await step("ChialvoMapNeuron")).toEqual([0.1, 1, "0.1", "1"]);
    expect(await step("AdExNeuron")).toEqual([0.1, 0.1, "0.1", undefined]);
    // The service sends no declared step for a model that has no descriptor.
    act(() => { useStudioStore.setState(({ modelDetail }) => ({ modelDetail: modelDetail && { ...modelDetail, source_dt: null } })); });
    expect([lines()["dt:"], lines()["declared dt:"]]).toEqual(["0.1", undefined]);
  });

  it("names the declared value of each parameter that a run starts with another value of", async () => {
    // The declared step has a case of its own.
    const declared = () => Object.fromEntries(Object.entries(lines()).filter(([label]) => label.startsWith("declared ") && label !== "declared dt:"));
    const { params } = await open("QuadraticIFNeuron");
    const other = params.filter((param) => param.source_default !== param.default);
    expect(other.map(({ name, default: run, source_default }) => [name, run, source_default])).toEqual([
      ["v_reset", -1, -3], ["v_peak", 1, 31 / 3],
    ]);
    expect(declared()).toEqual({ "declared v_reset:": "-3", "declared v_peak:": String(31 / 3) });
    expect([...host.querySelectorAll('.info-item[title*=" = "]')].map((item) => item.getAttribute("title"))).toEqual([
      "The value in the description of the model; a run starts with v_reset = -1",
      "The value in the description of the model; a run starts with v_peak = 1",
    ]);

    // The service sends no declared value for a model that has no descriptor.
    act(() => {
      useStudioStore.setState(({ modelDetail }) => ({ modelDetail: modelDetail && { ...modelDetail,
        params: modelDetail.params.map(({ name, default: run, unit, range, biological_range, meaning }) =>
          ({ name, default: run, unit, range, biological_range, meaning })) } }));
    });
    expect(declared()).toEqual({});
    await open("AdExNeuron");
    expect(declared()).toEqual({});
  });

  it("calls a perfection that no receipt verifies a declared one", async () => {
    const { readiness } = await open("AdExNeuron");
    expect([readiness?.is_perfect, readiness?.is_perfect_verified]).toEqual([true, false]);
    expect(host.querySelector('[data-testid="perfect-badge"]')?.textContent).toBe("declared perfect · unverified");
  });

  it("calls a model perfect once its receipts verify it, in the colour of success", async () => {
    const badge = () => host.querySelector<HTMLElement>('[data-testid="perfect-badge"]');
    await open("AdExNeuron");
    const declared = badge()?.style.background;
    // No model of the catalogue has every receipt yet; the service will say so in this field.
    act(() => {
      useStudioStore.setState(({ modelDetail }) => ({ modelDetail: modelDetail && { ...modelDetail,
        readiness: modelDetail.readiness && { ...modelDetail.readiness, is_perfect_verified: true } } }));
    });
    expect(badge()?.textContent).toBe("perfect");
    expect(badge()?.style.background).toBe("var(--success)");
    expect(declared).not.toBe("var(--success)");
  });

  it("goes by its name where nothing describes it, and leaves out a year that is not known", async () => {
    const model = await open("LapicqueNeuron");
    const authors = String(model.provenance?.authors.join(", "));
    expect(host.textContent).toContain(`${authors} (1907)`);
    act(() => {
      useStudioStore.setState({ modelDetail: { ...model, docstring: "", provenance: model.provenance && { ...model.provenance, year: null } } });
    });
    expect(host.textContent.startsWith("LapicqueNeuronCopy link")).toBe(true);
    expect(host.textContent).toContain(authors);
    expect(host.textContent).not.toMatch(/\((?:1907|null)\)/);
  });

  it("says that no silicon target is declared, or why there is none", async () => {
    expect(await open("HuberBraunNeuron")).toMatchObject({ terminal_silicon_tier: "", terminal_reason: "" });
    expect(line("terminal-reason")).toBe("terminal:none — no terminal silicon target declared");
    const reasoned = await open("HillTononiNeuron");
    expect(reasoned.terminal_reason).not.toBe("");
    expect(line("terminal-reason")).toBe(`terminal:none — ${reasoned.terminal_reason}`);
  });

  it("gives way to the reader's own equations, and says when a run would take too many steps", () => {
    act(() => {
      useStudioStore.setState({
        sourceMode: "ode", equations: ["dv/dt = -v + a*u", "du/dt = -u + b + c"], odeParams: { a: 1, b: 2, c: 3 }, odeInit: { v: 0, u: 0 },
        dt: 0.1, duration: 25,
      });
    });
    expect(lines()).toEqual({ "eqs:": "2", "vars:": "v, u", "params:": "3", "steps:": "250" });
    act(() => { useStudioStore.setState({ dt: 0.001, duration: 4000 }); });
    expect(lines()["steps:"]).toBe(`${(4_000_000).toLocaleString()} · a run may take ${(100_000).toLocaleString()}`);
  });
});

describe("the publication of a model", () => {
  it("is named with its link, and its citation is copied", async () => {
    const { provenance } = await open("LapicqueNeuron");
    const citation = formatCitation(provenance, "LapicqueNeuron");
    expect(host.textContent).toContain("Lapicque, L. (1907)");
    const link = host.querySelector("a");
    expect([link?.textContent, link?.getAttribute("href")]).toEqual([`doi:${String(provenance?.doi)}`, `https://doi.org/${String(provenance?.doi)}`]);
    expect(announced()).toEqual([]);

    await press("How to cite");
    expect(await navigator.clipboard.readText()).toBe(citation);
    expect([announced(), byHand()]).toEqual([["Citation copied"], null]);
    // Nothing of this is said about the next model.
    await open("AdExNeuron");
    expect([announced(), byHand()]).toEqual([[], null]);
  });

  it("has authors without a link where it has no number", async () => {
    const { provenance } = await open("SCChaoticMapNeuron");
    expect([provenance?.doi, provenance?.authors.length === 0]).toEqual(["", false]);
    expect(host.textContent).toContain(`${String(provenance?.authors.join(", "))} (${String(provenance?.year)})`);
    expect(host.querySelector("a")).toBeNull();
    await press("How to cite");
    expect(await navigator.clipboard.readText()).toBe(formatCitation(provenance, "SCChaoticMapNeuron"));
  });

  it("is left out for a model that has none", async () => {
    expect((await open("ArcaneNeuron")).provenance).toBeNull();
    expect([host.querySelector("a"), host.textContent.includes("How to cite")]).toEqual([null, false]);
  });

  it.each([
    ["the reader forbids it", () => allow("denied")],
    // A page over plain http has none, and this DOM always has one. The case before this and the other copies use the real one.
    ["this page has no clipboard", () => {
      Object.defineProperty(navigator, "clipboard", { configurable: true, value: undefined });
      return Promise.resolve();
    }],
  ])("is shown to be copied by hand when %s", async (_name, forbid) => {
    const { provenance } = await open("AdExNeuron");
    try {
      await forbid();
      await press("How to cite");
    } finally { Reflect.deleteProperty(navigator, "clipboard"); }
    expect(announced()).toEqual(["Clipboard unavailable. Copy the citation below."]);
    expect([byHand()?.value, byHand()?.readOnly]).toEqual([formatCitation(provenance, "AdExNeuron"), true]);
    expect(await navigator.clipboard.readText()).toBe("what the reader had copied before");

    // Allowed now, the same button does it.
    await allow("granted");
    await press("How to cite");
    expect([announced(), byHand()]).toEqual([["Citation copied"], null]);
  });
});

describe("the link to a model", () => {
  it("is copied and said to be, for a moment", async () => {
    await open("AdExNeuron");
    await press("Copy link");
    expect(new URL(await navigator.clipboard.readText()).hash).toBe("#model=AdExNeuron");
    expect(announced()).toEqual(["Model link copied"]);
    await expect.poll(async () => {
      await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 50); }); });
      return announced();
    }, { interval: 50 }).toEqual([]);
  });

  it("is said to be copied for as long after a second press as after the first", async () => {
    await open("AdExNeuron");
    await press("Copy link");
    await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 1_200); }); });
    const pressed = performance.now();
    await press("Copy link");
    expect(announced()).toEqual(["Model link copied"]);
    await expect.poll(async () => {
      await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); });
      return announced();
    }, { interval: 20 }).toEqual([]);
    // The first press alone would have taken the message away 800 ms after the second.
    expect(performance.now() - pressed).toBeGreaterThan(1_900);
  });

  it("is not said to be copied beside a model that was opened meanwhile", async () => {
    const other = await open("EscapeRateNeuron");
    await open("AdExNeuron");
    await press("Copy link");
    expect(announced()).toEqual(["Model link copied"]);
    // The answer of the service comes at once here: a slow one would outlast the message and prove nothing.
    await act(async () => { useStudioStore.setState({ modelDetail: other }); await Promise.resolve(); });
    expect(line("validation-metric")).toBe(`validation:${other.validation_metric}`);
    expect(announced()).toEqual([]);
  });

  it("is not said to be copied when it was not", async () => {
    await open("AdExNeuron");
    await allow("denied");
    await press("Copy link");
    expect(announced()).toEqual(["Failed to execute 'writeText' on 'Clipboard': The request is not allowed"]);
    expect(await navigator.clipboard.readText()).toBe("what the reader had copied before");
  });
});
