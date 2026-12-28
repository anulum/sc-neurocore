// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Searching, filtering and choosing models in the mounted workbench with the live Studio service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { get as httpGet } from "node:http";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterAll, beforeAll, expect, it } from "vitest";
import App from "../src/App";
import { fetchModels, submitModelScanJob, fetchStudioJobAtStatusRoute } from "../src/api/client";
import { validateModelScanJobResult } from "../src/modelScanJobValidation";
import ModelBrowser, { CatalogueResults, filterAndGroupModels, retainedFamilyLabel } from "../src/components/ModelBrowser";
import { jobReaches, startCandidateTestServer } from "../src/candidateTestServer";
import { hostTime } from "../src/hostTime";
import { useStudioStore } from "../src/stores/studio";

// Monaco installs document-level handlers for the lifetime of this DOM.
// Restore clipboard access only after all workbench interactions have ended.
const clipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
const actFlag = Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT");
beforeAll(() => { Reflect.set(globalThis, "IS_REACT_ACT_ENVIRONMENT", true); });
afterAll(() => {
  if (actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", actFlag);
  else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  if (clipboard) Object.defineProperty(navigator, "clipboard", clipboard);
  else Reflect.deleteProperty(navigator, "clipboard");
});

/**
 * Ask the service which models a catalogue query matches, outside the page.
 *
 * @param origin - The service origin.
 * @param params - Query parameters as the service documents them.
 * @returns The matched model names, sorted.
 */
async function serviceMatches(origin: string, params: Record<string, string>): Promise<string[]> {
  const url = new URL("/api/models/query", origin);
  for (const [key, value] of Object.entries(params)) url.searchParams.set(key, value);
  return new Promise((resolve, reject) => {
    httpGet(url, { headers: { "sec-fetch-site": "none" } }, (response) => {
      let text = "";
      response.setEncoding("utf8");
      response.on("data", (chunk: string) => { text += chunk; });
      response.on("end", () => {
        const body: unknown = JSON.parse(text);
        if (typeof body !== "object" || body === null || !("models" in body) || !Array.isArray(body.models)) {
          reject(new Error(`No catalogue answer: ${text}`));
          return;
        }
        resolve((body.models as string[]).slice().sort());
      });
    }).on("error", reject);
  });
}

it("narrows the catalogue exactly as the service answers and opens the chosen model", async () => {
  const server = await startCandidateTestServer();
  let stopped = false;
  const dom = window as unknown as Window;
  const get = useStudioStore.getState;
  const initial = get();
  const settings = dom.happyDOM.settings.fetch;
  const originalHeaders = settings.requestHeaders;
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    // The workbench loads the catalogue itself when it mounts.
    act(() => { root.render(<App />); });
    const settle = async () => { await act(async () => { await dom.happyDOM.waitUntilComplete(); }); };
    await settle();
    const buttons = (scope: ParentNode = host) => Array.from(scope.querySelectorAll("button"));
    const press = async (button: HTMLButtonElement | undefined) => {
      if (!button) throw new Error("Missing control.");
      act(() => { button.click(); });
      await settle();
    };
    await press(buttons().find(button => button.textContent.trim() === "Browse models"));
    expect(document.activeElement?.id).toBe("model-search");

    // A row names its model in its title, before any description.
    const shown = () => Array.from(host.querySelectorAll<HTMLButtonElement>("button.model-row-select"))
      .map(row => (row.getAttribute("title") ?? "").split(": ")[0] ?? "").sort();
    const everything = await serviceMatches(server.origin, {});
    expect(everything.length).toBeGreaterThan(100);
    expect(shown()).toEqual(everything);

    // Search by text as a reader types it.
    const search = host.querySelector<HTMLInputElement>("#model-search");
    if (!search) throw new Error("Missing search field.");
    const type = async (text: string) => {
      act(() => {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set?.call(search, text);
        search.dispatchEvent(new Event("input", { bubbles: true }));
      });
      await settle();
    };
    await type("Izhikevich");
    const searched = await serviceMatches(server.origin, { text: "Izhikevich" });
    expect(searched.length).toBeGreaterThan(0);
    expect(searched.length).toBeLessThan(everything.length);
    expect(shown()).toEqual(searched);
    await type("");
    expect(shown()).toEqual(everything);

    // Family, from the list of families the service reports.
    const family = host.querySelector<HTMLSelectElement>('select[aria-label="Filter by family"]');
    const choice = Array.from(family?.querySelectorAll("option") ?? []).find(option => option.value === "Map-based");
    if (!family || !choice) throw new Error("Missing family filter.");
    act(() => {
      family.value = choice.value;
      family.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await settle();
    const mapped = await serviceMatches(server.origin, { family: "Map-based" });
    expect(mapped.length).toBeLessThan(everything.length);
    expect(mapped).toHaveLength(Number(/\((\d+)\)/.exec(choice.textContent)?.[1]));
    expect(shown()).toEqual(mapped);
    await type("nonexistent-catalogue-entry-999999");
    expect(shown()).toEqual([]);
    expect(family.value).toBe("Map-based");
    expect(family.selectedOptions[0]?.textContent).toBe("Map-based (0)");
    await type("");
    expect(shown()).toEqual(mapped);
    act(() => {
      family.value = "";
      family.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await settle();
    expect(shown()).toEqual(everything);

    // A declared behaviour, pressed on and off, and cleared by "any behaviour".
    const behaviourGroup = () => host.querySelector('[role="group"][aria-label="Filter by declared behaviour"]') ?? host;
    const tagButton = () => buttons(behaviourGroup()).find(button => button.textContent.trim().startsWith("bursting "));
    const bursting = await serviceMatches(server.origin, { behavior: "bursting" });
    expect(bursting.length).toBeLessThan(everything.length);
    expect(tagButton()?.textContent.trim()).toBe(`bursting ${String(bursting.length)}`);
    await press(tagButton());
    expect(tagButton()?.getAttribute("aria-pressed")).toBe("true");
    expect(shown()).toEqual(bursting);
    await press(tagButton());
    expect(tagButton()?.getAttribute("aria-pressed")).toBe("false");
    expect(shown()).toEqual(everything);
    await press(tagButton());
    await press(buttons(behaviourGroup()).find(button => button.textContent.trim() === "any behaviour"));
    expect(tagButton()?.getAttribute("aria-pressed")).toBe("false");
    expect(shown()).toEqual(everything);

    // Proven readiness floors: the tier a label names is the floor asked of the service.
    const group = (label: string) => host.querySelector(`[role="group"][aria-label="${label}"]`) ?? host;
    const science = (label: string) => buttons(group("Filter by proven science readiness"))
      .find(button => button.textContent.trim() === label);
    await press(science("S3+ proven"));
    const provenScience = await serviceMatches(server.origin, { min_verified_science: "3" });
    expect(provenScience.length).toBeLessThan(everything.length);
    expect(shown()).toEqual(provenScience);
    await press(science("any science"));
    expect(shown()).toEqual(everything);
    const silicon = group("Filter by proven silicon readiness");
    await press(buttons(silicon).find(button => button.textContent.trim() === "H1+ proven"));
    const provenSilicon = await serviceMatches(server.origin, { min_verified_silicon: "1" });
    expect(provenSilicon.length).toBeLessThan(everything.length);
    expect(shown()).toEqual(provenSilicon);
    // A row under this filter names the tier that is proven, and the one that is only declared after it.
    const catalogue = new Map((await fetchModels()).map(model => [model.name, model]));
    const rowOf = (name: string) => Array.from(host.querySelectorAll<HTMLButtonElement>("button.model-row-select"))
      .find(item => (item.getAttribute("title") ?? "").split(": ")[0] === name)?.closest('[role="listitem"]') ?? undefined;
    const badges = (scope: ParentNode | undefined) => Array.from(scope?.querySelectorAll<HTMLElement>('span[title*=" readiness: "]') ?? []);
    for (const name of provenSilicon) {
      const { silicon_label: declared, verified_silicon_label: proven } = catalogue.get(name) ?? {};
      expect(proven).toMatch(/^H[1-5]$/);
      expect(badges(rowOf(name))[1]?.textContent).toBe(proven === declared ? proven : `${String(proven)} of ${String(declared)}`);
    }
    // The detail of a model whose tiers differ says the same as its row.
    const differing = provenSilicon.find(name => catalogue.get(name)?.silicon_label !== catalogue.get(name)?.verified_silicon_label);
    if (differing === undefined) throw new Error("No proven model declares another silicon tier");
    const inRow = badges(rowOf(differing)).map(badge => [badge.textContent, badge.title]);
    await press(rowOf(differing)?.querySelector<HTMLButtonElement>("button.model-row-select") ?? undefined);
    await expect.poll(async () => { await settle(); return get().modelDetail?.name ?? null; }, { interval: 100 }).toBe(differing);
    const verified = host.querySelector('[data-testid="verified-tiers"]');
    const inDetail = badges(verified?.parentElement ?? undefined).map(badge => [badge.textContent.replace(/^(science|silicon) /, ""), badge.title]);
    expect(inDetail).toEqual(inRow);
    const proven = catalogue.get(differing);
    expect(verified?.textContent).toContain(`verified ${String(proven?.verified_science_label)} / ${String(proven?.verified_silicon_label)}`);
    await press(buttons(silicon).find(button => button.textContent.trim() === "any silicon"));
    const perfect = () => buttons().find(button =>
      (button.getAttribute("title") ?? "").startsWith("Proven at S5 and at the model's declared terminal silicon tier"));
    await press(perfect());
    expect(perfect()?.getAttribute("aria-pressed")).toBe("true");
    const provenPerfect = await serviceMatches(server.origin, { verified_perfect_only: "true" });
    expect(provenPerfect.length).toBeLessThan(everything.length);
    expect(shown()).toEqual(provenPerfect);
    await press(perfect());
    expect(perfect()?.getAttribute("aria-pressed")).toBe("false");
    expect(shown()).toEqual(everything);

    // Choosing a row opens that model and marks the row as the current one.
    const row = () => Array.from(host.querySelectorAll<HTMLButtonElement>("button.model-row-select"))
      .find(item => (item.getAttribute("title") ?? "").startsWith("AdExNeuron:"));
    await press(row());
    await expect.poll(async () => {
      await settle();
      return get().result?.model_name ?? null;
    }, { interval: 100 }).toBe("AdExNeuron");
    expect(get().selectedModelName).toBe("AdExNeuron");
    expect(row()?.getAttribute("aria-current")).toBe("true");

    // A failed query has no count. Never present it as a measured zero.
    act(() => {
      family.value = "Map-based";
      family.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await settle();
    await server.stop();
    stopped = true;
    await type("AdEx");
    const note = [...host.querySelectorAll('[role="alert"]')].map(({ textContent }) => textContent)
      .find((text) => text.startsWith("Catalogue query failed"));
    expect(note).toMatch(/^Catalogue query failed\. The list below is not filtered\. Reason: \S/);
    expect(family.value).toBe("Map-based");
    expect(family.selectedOptions[0]?.textContent).toBe("Map-based (count unavailable)");
    expect(shown()).toEqual(everything);
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.requestHeaders = originalHeaders;
    localStorage.removeItem("sc-studio-onboarding-dismissed");
    host.remove();
    useStudioStore.setState(initial, true);
    if (!stopped) await server.stop();
  }
});

it("groups a family whose name is also an inherited property", () => {
  const model = { name: "AdExNeuron", category: "constructor" };
  const groups = filterAndGroupModels([model], { matched: null, patternFilter: "", behaviors: {} });
  expect(Object.entries(groups)).toEqual([["constructor", [model]]]);
});

it("keeps a selected family whose name is also an inherited property", () => {
  expect(retainedFamilyLabel({}, "constructor", true)).toBe("constructor (0)");
  expect(retainedFamilyLabel({}, "constructor", false)).toBe("constructor (count unavailable)");
  expect(retainedFamilyLabel({ point: 3 }, "point", true)).toBeNull();
  expect(retainedFamilyLabel({ point: 3 }, "", true)).toBeNull();
});

it("disables the scan control while a scan is submitted and frees it when the submission fails", async () => {
  const server = await startCandidateTestServer();
  let stopped = false;
  const dom = window as unknown as Window;
  const settings = dom.happyDOM.settings.fetch;
  const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
  const initial = useStudioStore.getState();
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  const submissions: string[] = [];
  let entered: () => void = () => undefined;
  const reached = new Promise<void>((resolve) => { entered = resolve; });
  let open: () => void = () => undefined;
  const released = new Promise<void>((resolve) => { open = resolve; });
  // React's documented test-environment flag, so act() flushes the panel's updates.
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    // The scan submission is held before it leaves, so the control can be read while it is busy.
    settings.interceptor = {
      beforeAsyncRequest: async ({ request }) => {
        if (request.method !== "POST" || new URL(request.url).pathname !== "/api/models/scan/jobs") return;
        submissions.push(request.url);
        entered();
        await released;
      },
    };
    act(() => { root.render(<ModelBrowser />); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    const control = host.querySelector<HTMLButtonElement>('[data-testid="model-scan-job-button"]');
    if (!control) throw new Error("Missing scan control.");
    expect(control.disabled).toBe(false);
    act(() => { control.click(); });
    await reached;
    expect(control.textContent).toBe("submitting");
    expect(control.disabled).toBe(true);
    // The service goes away while the submission waits; it then meets a refused connection.
    await server.stop();
    stopped = true;
    open();
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    expect(control.textContent).toBe("failed");
    expect(control.disabled).toBe(false);
    expect(submissions).toHaveLength(1);
  } finally {
    open();
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.requestHeaders = original.headers;
    settings.interceptor = original.interceptor;
    host.remove();
    useStudioStore.setState(initial, true);
    if (!stopped) await server.stop();
  }
});

it("keeps unreadable catalogue entries visible and an unfamiliar scan pattern filterable", async () => {
  // A complete scan can wait for CPU on the test host. Keep the service's
  // five-minute budget at idle and use the same load factor as the UI wait.
  const server = await startCandidateTestServer(undefined, undefined, "host", undefined, hostTime(300_000) / 1000);
  const dom = window as unknown as Window;
  const settings = dom.happyDOM.settings.fetch;
  const headers = settings.requestHeaders;
  const initial = useStudioStore.getState();
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    const catalogue = await fetchModels();
    const receipt = await submitModelScanJob();
    const read = () => fetchStudioJobAtStatusRoute(receipt.status_route);
    const deadline = Date.now() + hostTime(110_000);
    await jobReaches(async () => {
      const current = await read();
      expect(Date.now(), `Scan status at deadline: ${current.status}`).toBeLessThanOrEqual(deadline);
      return current;
    }, "completed");
    const record = await read();
    expect(record).toMatchObject({ status: "completed", job_id: receipt.job_id, execution_model: "process" });
    const scan = validateModelScanJobResult(record.result);
    if (!scan.ok) throw new Error(scan.error);
    expect(scan.value.scan_metadata).toMatchObject({ current: 10, duration: 100, model_count: catalogue.length });
    expect(scan.value.models.map(item => item.name).sort()).toEqual(catalogue.map(item => item.name).sort());
    const entry = catalogue.find(item => item.name === "AdExNeuron");
    const measurement = scan.value.models.find(item => item.name === "AdExNeuron");
    const other = catalogue.find(item => item.name !== "AdExNeuron");
    if (!entry || !measurement || !other) throw new Error("Incomplete live catalogue or scan");

    // A damaged copy of a live descriptor and new classifications from a newer service.
    const invalid = { ...entry, description: "", metadata_state: "invalid" as const,
      metadata_error: "Unreadable descriptor", maturity: "unclassified", behavior_tags: ["unclassified"] };
    const behaviors = { [entry.name]: { ...measurement, pattern: "unclassified" } };
    act(() => {
      root.render(<CatalogueResults models={[invalid, other]} matched={null} behaviors={behaviors}
        scanMetadata={scan.value.scan_metadata} selectedModelName={entry.name} selectModel={initial.selectModel} />);
    });
    const row = host.querySelector<HTMLButtonElement>('button[title="AdExNeuron"]');
    const pattern = Array.from(host.querySelectorAll("button")).find(item => item.textContent === "unclassified");
    if (!row || !pattern) throw new Error("Missing model or pattern");
    expect(row.textContent).toContain("[invalid]");
    // A screen reader says the state with the name.
    expect((row.getAttribute("aria-labelledby") ?? "").split(" ").map((id) => document.getElementById(id)?.textContent))
      .toEqual(["AdEx", "[invalid]"]);
    expect(row.querySelector('[title="Unreadable descriptor"]')).not.toBeNull();
    expect(host.querySelector('[title="maturity: unclassified"]')?.getAttribute("style")).toContain("--bg-tertiary");
    expect(host.querySelector('[title="measured behaviour: unclassified"] span')?.getAttribute("style")).toContain("--bg-tertiary");
    expect(pattern.getAttribute("style")).toContain("--text-muted");
    expect(host.querySelectorAll(".model-row-select")).toHaveLength(2);
    act(() => { pattern.click(); });
    expect(pattern.getAttribute("aria-pressed")).toBe("true");
    expect(pattern.getAttribute("style")).toContain("--accent");
    expect(Array.from(host.querySelectorAll(".model-row-select")).map(item => item.getAttribute("title")))
      .toEqual([entry.name]);
    expect(host.textContent).toContain("1/2 models");
  } finally {
    act(() => { root.unmount(); });
    host.remove();
    settings.requestHeaders = headers;
    await server.stop();
  }
});

it("keeps the newest search when older requests finish late or lose the service", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const settings = dom.happyDOM.settings.fetch;
  const headers = settings.requestHeaders;
  const interceptor = settings.interceptor;
  const initial = useStudioStore.getState();
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  let stopped = false;
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  const held = new Set<string>();
  let newestStatus: number | undefined;
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    settings.interceptor = {
      beforeAsyncRequest: async ({ request }) => {
        const url = new URL(request.url);
        if (url.pathname === "/api/models/facets" || url.searchParams.get("text") === "Izhikevich") {
          held.add(url.pathname);
          await gate;
        }
      },
      afterAsyncResponse: async ({ request, response }) => {
        const url = new URL(request.url);
        if (url.pathname !== "/api/models/query") return;
        if (url.searchParams.get("text") === "AdEx") newestStatus = response.status;
        if (!url.search) {
          held.add("initial reply");
          await gate;
        }
      },
    };
    const expected = await serviceMatches(server.origin, { text: "AdEx" });
    expect(expected.length).toBeGreaterThan(0);
    act(() => { root.render(<ModelBrowser />); });
    await act(async () => {
      await expect.poll(() => held.has("initial reply")).toBe(true);
    });
    act(() => { initial.setModelFilter("Izhikevich"); });
    await act(async () => {
      await expect.poll(() => held.size).toBe(3);
    });
    act(() => { initial.setModelFilter("AdEx"); });
    await act(async () => {
      await expect.poll(() => newestStatus).toBe(200);
    });
    const names = () => Array.from(host.querySelectorAll("button.model-row-select"))
      .map(button => button.getAttribute("title")?.split(": ")[0]).sort();
    // The first reply, facet request and older search are held. Let the current
    // answer reach the DOM before taking the service offline.
    const deadline = Date.now() + hostTime(20_000);
    const matches = () => {
      const shown = names();
      return shown.length === expected.length && shown.every((name, index) => name === expected[index]);
    };
    while (!matches() && Date.now() < deadline) {
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 50)); });
    }
    expect(names()).toEqual(expected);
    await act(async () => {
      await server.stop();
    });
    stopped = true;
    await act(async () => {
      release();
      await dom.happyDOM.waitUntilComplete();
    });
    expect(names()).toEqual(expected);
    expect(host.textContent).not.toContain("Catalogue query failed");
  } finally {
    await act(async () => { release(); root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.interceptor = interceptor;
    settings.requestHeaders = headers;
    host.remove();
    useStudioStore.setState(initial, true);
    if (!stopped) await server.stop();
  }
});
