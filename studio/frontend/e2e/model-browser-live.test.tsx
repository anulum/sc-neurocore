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
import { afterAll, expect, it, vi } from "vitest";
import App from "../src/App";
import { startCandidateTestServer } from "../src/candidateTestServer";
import { useStudioStore } from "../src/stores/studio";

// Monaco installs document-level handlers for the lifetime of this DOM.
// Restore clipboard access only after all workbench interactions have ended.
const clipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
afterAll(() => {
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
  const dom = window as unknown as Window;
  const get = useStudioStore.getState;
  const initial = get();
  const settings = dom.happyDOM.settings.fetch;
  const originalHeaders = settings.requestHeaders;
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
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
    }, { timeout: 20_000, interval: 100 }).toBe("AdExNeuron");
    expect(get().selectedModelName).toBe("AdExNeuron");
    expect(row()?.getAttribute("aria-current")).toBe("true");
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.requestHeaders = originalHeaders;
    localStorage.removeItem("sc-studio-onboarding-dismissed");
    host.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 110_000);
