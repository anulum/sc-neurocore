// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the catalogue panel on a running service

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchModels, queryModels, type ModelSummary } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { hostTime } from "../hostTime";
import { jobWithoutResultText } from "../jobWithoutResult";
import { shortModelLabels } from "../modelShortName";
import { simulationCsvExport, simulationJsonExport } from "../simulationExports";
import { useStudioStore } from "../stores/studio";
import { parseStudioJson } from "../studioJson";
import ModelBrowser, { CatalogueResults } from "./ModelBrowser";

const dom = window as unknown as Window;
const network = dom.happyDOM.settings.fetch;
const original = network.requestHeaders;
const initial = useStudioStore.getState();
const originalUrl = window.location.href;
const actFlag = Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT");
let server: CandidateTestServer | null = null;
let catalogue: ModelSummary[] = [];
let host: HTMLElement;
let root: Root;

/** The buttons that choose a model, one in each row. */
const rows = (): HTMLButtonElement[] => [...host.querySelectorAll<HTMLButtonElement>("button.model-row-select")];

/**
 * Find a part of the panel by its test name.
 *
 * @param name - The name.
 * @returns The part, or `null` while it is not on the page.
 */
const part = (name: string): Element | null => host.querySelector(`[data-testid="${name}"]`);

/**
 * Read the text that an attribute refers to.
 *
 * @param element - The element with the attribute.
 * @param attribute - `aria-labelledby` or `aria-describedby`.
 * @returns The texts of the elements it names.
 */
const referred = (element: Element, attribute: string): (string | undefined)[] =>
  (element.getAttribute(attribute) ?? "").split(" ").map((id) => document.getElementById(id)?.textContent);

/**
 * Read the page again and again, and let it work and draw for a moment before each time.
 *
 * @param read - Reads the page.
 * @returns What it has to say in the end.
 */
const told = (read: () => unknown) => expect.poll(async () => {
  await act(async () => {
    await new Promise((resolve) => { setTimeout(resolve, 20); });
    await dom.happyDOM.waitUntilComplete();
  });
  return read();
}, { interval: 0 });

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  network.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  catalogue = await fetchModels();
});

beforeEach(async () => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  act(() => { root.render(<ModelBrowser />); });
  await told(() => rows().length).toBe(catalogue.length);
});

afterEach(async () => {
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  network.requestHeaders = original;
  dom.happyDOM.setURL(originalUrl);
  if (actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", actFlag);
  else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
});

it("lists every model of the service with its contract, its source and a button that says its name", () => {
  const labels = shortModelLabels(catalogue.map(({ name }) => name));
  const displayed = rows().map((button) => referred(button, "aria-labelledby")[0]);
  expect(new Set(displayed).size).toBe(catalogue.length);
  expect(displayed).toEqual(expect.arrayContaining(["AdEx", "AstrocyteModel", "AstrocyteNeuron"]));
  for (const model of catalogue) {
    const contract = part(`model-contract-${model.name}`), row = contract?.closest('[role="listitem"]');
    const [button, link] = [row?.querySelector("button"), row?.querySelector("a")];
    if (!contract || !row || !button) throw new Error(`No row for ${model.name}`);
    expect(row.parentElement?.getAttribute("role")).toBe("list");
    expect(row.parentElement?.getAttribute("aria-label")).toBe(`${model.category} models`);
    expect(referred(button, "aria-labelledby")).toEqual([labels.get(model.name)]);
    const terminal = `${model.terminal_silicon_tier || "none"}: ${model.terminal_reason || "no terminal silicon target declared"}`;
    expect(referred(button, "aria-describedby")).toEqual([
      `validation ${model.validation_metric} · integrator ${model.integration_method} · terminal ${terminal}`,
    ]);
    expect(button.type).toBe("button");
    expect(button.title).toBe(model.description ? `${model.name}: ${model.description}` : model.name);
    expect(button.querySelector("a")).toBeNull();
    // A click on the description chooses the model too, and the description is no part of the name.
    expect(contract.closest("label")?.control).toBe(button);
    expect(button.contains(contract)).toBe(false);
    // The link says whose source it is, not only "DOI".
    const doi = model.provenance?.doi;
    expect(link?.getAttribute("aria-label")).toBe(doi ? `DOI ${doi} (${model.name} source)` : undefined);
  }
  // The catalogue has models of both kinds, so each of the texts above was read at least once.
  for (const has of [(m: ModelSummary) => Boolean(m.provenance?.doi), (m: ModelSummary) => Boolean(m.terminal_silicon_tier), (m: ModelSummary) => Boolean(m.terminal_reason)]) {
    expect(new Set(catalogue.map(has)).size).toBe(2);
  }
});

it("says beside its name what keeps a model from being described, and why", () => {
  const [entry] = catalogue;
  if (entry === undefined) throw new Error("The service lists no model.");
  // The two states that the service has for such a model, on entries as it serves them.
  const damaged = { ...entry, name: "Damaged", metadata_state: "invalid" as const, metadata_error: "Model metadata unavailable" };
  const undescribed = { ...entry, name: "Undescribed", metadata_state: "unavailable" as const, metadata_error: null };
  act(() => {
    root.render(<CatalogueResults models={[damaged, undescribed, entry]} matched={null} behaviors={{}} scanMetadata={null}
      selectedModelName="" selectModel={initial.selectModel} />);
  });
  const said = [damaged, undescribed, entry].map(({ name }) => {
    const state = part(`model-metadata-state-${name}`), button = rows().find((row) => row.title.startsWith(name));
    return [button && referred(button, "aria-labelledby").at(-1), state?.getAttribute("title"), /(?:^|[ ;])color: ([^;]+)/.exec(state?.getAttribute("style") ?? "")?.[1]];
  });
  expect(said).toEqual([
    ["[invalid]", "Model metadata unavailable", "var(--error, #c0392b)"],
    ["[unavailable]", "no committed descriptor; described by code introspection", "var(--text-muted)"],
    [shortModelLabels([entry.name]).get(entry.name), undefined, undefined],
  ]);
});

it("keeps the parts of two lists on one page apart", async () => {
  const second = document.createElement("div");
  document.body.append(second);
  const other = createRoot(second);
  try {
    act(() => { other.render(<ModelBrowser />); });
    const copies = () => [...second.querySelectorAll("button.model-row-select")];
    await told(() => copies().length).toBe(catalogue.length);
    const ids = [...document.querySelectorAll('[role="listitem"] [id]')].map(({ id }) => id);
    expect(ids.length).toBeGreaterThan(2 * catalogue.length);
    expect(new Set(ids).size).toBe(ids.length);
    for (const attribute of ["aria-labelledby", "aria-describedby"]) {
      expect(copies().map((row) => referred(row, attribute))).toEqual(rows().map((row) => referred(row, attribute)));
    }
  } finally {
    await act(async () => { other.unmount(); await dom.happyDOM.waitUntilComplete(); });
    second.remove();
  }
});

describe("the mark for the first drawing of the catalogue", () => {
  const marks = () => performance.getEntriesByName("studio:catalogue-drawn", "mark").length;

  /** Open the panel anew, as after a reload of the page. */
  async function reopen(): Promise<void> {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    useStudioStore.setState(initial, true);
    root = createRoot(host);
    act(() => { root.render(<ModelBrowser />); });
  }

  it("is set once, when the first rows are there", async () => {
    performance.clearMarks();
    await reopen();
    expect([rows().length, marks()]).toEqual([0, 0]);
    await told(() => rows().length).toBe(catalogue.length);
    expect(marks()).toBe(1);
    const { models } = useStudioStore.getState();
    await act(async () => { await useStudioStore.getState().loadModels(); });
    expect(useStudioStore.getState().models).not.toBe(models);
    expect(marks()).toBe(1);
  });

  it("is not needed: a browser without it shows the same list", async () => {
    // React gives each opened panel its own ids.
    const drawn = () => host.innerHTML.replace(/_r_[0-9a-z]+_/g, "");
    await told(() => host.textContent).toContain(`${String(catalogue.length)}/${String(catalogue.length)} models`);
    // The rows can stand before the answer that brings the filters; the number of proven models comes with it.
    await told(() => host.textContent).toMatch(/perfect, proven [0-9]/);
    const usual = drawn();
    performance.clearMarks();
    // A page without User Timing has no such method; this DOM has it. The case above reads its real marks.
    Object.defineProperty(performance, "mark", { configurable: true, value: undefined });
    try {
      await reopen();
      await told(drawn).toBe(usual);
    } finally {
      Reflect.deleteProperty(performance, "mark");
    }
    expect([rows().length, marks()]).toEqual([catalogue.length, 0]);
  });
});

it("says how many models a search leaves, and which one is chosen", async () => {
  const count = String(catalogue.length);
  const statuses = () => [...host.querySelectorAll('[role="status"]')].map(({ textContent }) => textContent);
  // The count is all that this status says, so that nothing else is read out with every key.
  expect(statuses()).toEqual([`${count}/${count} models`]);
  act(() => { useStudioStore.getState().setModelFilter("AdExNeuron"); });
  await told(() => rows().length).toBeLessThan(catalogue.length);
  expect(statuses()).toEqual([`${String(rows().length)}/${count} models`]);

  await act(async () => { await useStudioStore.getState().selectModel("AdExNeuron"); });
  const current = rows().filter((row) => row.getAttribute("aria-current") === "true");
  expect(current.map((row) => referred(row, "aria-describedby"))).toEqual([[part("model-contract-AdExNeuron")?.textContent]]);
  expect(rows().filter((row) => row.hasAttribute("aria-current"))).toEqual(current);
});

it.each([
  ["AdEx", "AdExNeuron"],
  ["AstrocyteModel", "AstrocyteModel"],
  ["AstrocyteNeuron", "AstrocyteNeuron"],
] as const)("opens %s by its visible label and keeps %s on the exported run", async (label, name) => {
  const search = host.querySelector<HTMLInputElement>("#model-search");
  if (!search) throw new Error("Missing model search.");
  // Replace the prefix before the first answer can arrive.
  for (const text of [name.slice(0, 2), name]) {
    act(() => {
      Reflect.set(HTMLInputElement.prototype, "value", text, search);
      search.dispatchEvent(new Event("input", { bubbles: true }));
    });
  }
  await act(async () => { await dom.happyDOM.waitUntilComplete(); });
  const matches = await queryModels({ text: name });
  expect(rows().map((row) => row.title.split(":")[0]).sort()).toEqual([...matches.models].sort());
  const visible = rows().map((row) => referred(row, "aria-labelledby")[0]);
  expect(visible.length).toBeLessThan(catalogue.length);
  if (label === "AdEx") expect(visible).toContain("BrainScaleSAdEx");
  else expect(visible).not.toContain("Astrocyte");
  const choices = rows().filter((row) => referred(row, "aria-labelledby")[0] === label);
  expect(choices).toHaveLength(1);
  const [button] = choices;
  if (!button) throw new Error(`No button for ${label}.`);
  await act(async () => {
    button.click();
    await expect.poll(() => useStudioStore.getState().result?.model_name, {
      timeout: hostTime(60_000), interval: 20,
    }).toBe(name);
  });
  const { selectedModelName, modelDetail, error, result } = useStudioStore.getState();
  expect([selectedModelName, modelDetail?.name, error]).toEqual([name, name, null]);
  expect(button.getAttribute("aria-current")).toBe("true");
  if (!result) throw new Error(`No run for ${name}.`);
  expect(result.n_steps).toBeGreaterThan(0);
  const json = simulationJsonExport(result);
  expect(json.filename).toBe(`simulation_${name}.json`);
  expect(parseStudioJson(await json.blob.text())).toMatchObject({ model_name: name, n_steps: result.n_steps });
  const csv = simulationCsvExport(result);
  expect(csv.filename).toBe(`simulation_${name}.csv`);
  const lines = (await csv.blob.text()).split("\n");
  expect(lines[0]).toMatch(/^time,.*current$/);
  expect(lines).toHaveLength(result.n_steps + 1);
});

it("follows a scan of the service by its number and says how it ended", async () => {
  const button = host.querySelector<HTMLButtonElement>('[data-testid="model-scan-job-button"]');
  if (button === null) throw new Error("No scan button.");
  expect([button.textContent, button.disabled, button.getAttribute("aria-busy")]).toEqual(["Scan", false, "false"]);
  expect([part("model-scan-job-error"), part("model-scan-job-status")]).toEqual([null, null]);

  act(() => { button.click(); });
  expect([button.textContent, button.disabled, button.getAttribute("aria-busy")]).toEqual(["submitting", true, "true"]);
  await told(() => part("model-scan-job-status")?.textContent).toMatch(/^scan job: running · sj_/);
  expect([button.textContent, button.disabled]).toEqual(["running", true]);

  const job = /sj_\w+$/.exec(part("model-scan-job-status")?.textContent ?? "")?.[0] ?? "";
  // A poll can finish while the server is acknowledging the cancellation.
  await act(async () => {
    const cancelled = await fetch(`${server?.origin ?? ""}/api/studio/jobs/${job}/cancel`, { method: "POST" });
    expect(cancelled.status).toBe(200);
    await dom.happyDOM.waitUntilComplete();
  });
  await told(() => part("model-scan-job-error")?.textContent).toBe(jobWithoutResultText("The scan", "cancelled"));
  expect(part("model-scan-job-error")?.getAttribute("role")).toBe("alert");
  expect([button.textContent, button.disabled, part("model-scan-job-status")]).toEqual(["cancelled", false, null]);
  // A scan without a result has no figures, neither beside the rows nor above them.
  expect([...host.querySelectorAll("*")].filter(({ textContent }) => textContent === "class")).toEqual([]);
});
