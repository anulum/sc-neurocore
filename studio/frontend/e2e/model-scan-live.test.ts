// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Catalogue scan evidence from the process worker
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act, createElement } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { startCandidateTestServer } from "../src/candidateTestServer";
import ModelBrowser from "../src/components/ModelBrowser";
import { firingPatternText } from "../src/firingPatternText";
import { fetchStudioJobAtStatusRoute } from "../src/api/client";
import { validateModelScanJobResult } from "../src/modelScanJobValidation";
import { useStudioStore } from "../src/stores/studio";
import { hostTime } from "../src/hostTime";

it("shows the worker's catalogue evidence, filters by its firing patterns, and refuses a truncated copy of the same run", async () => {
  // A complete scan can wait for CPU on the test host. Keep the service's
  // five-minute budget at idle and use the same load factor as the UI wait.
  const server = await startCandidateTestServer(undefined, undefined, "host", undefined, hostTime(300_000) / 1000);
  const dom = window as unknown as Window;
  const settings = dom.happyDOM.settings.fetch;
  const headers = settings.requestHeaders;
  const previous = settings.interceptor;
  const initial = useStudioStore.getState();
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  const actFlag = Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  Reflect.set(globalThis, "IS_REACT_ACT_ENVIRONMENT", true);
  const polls = new Set<string>();
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    settings.interceptor = {
      afterAsyncResponse: ({ request }) => {
        const path = new URL(request.url).pathname;
        if (path.startsWith("/api/models/scan/jobs/")) polls.add(path);
        return Promise.resolve();
      },
    };
    act(() => { root.render(createElement(ModelBrowser)); });
    const button = host.querySelector<HTMLButtonElement>('[data-testid="model-scan-job-button"]');
    if (!button) throw new Error("Missing catalogue scan button");
    act(() => { button.click(); });
    expect(button.disabled).toBe(true);
    const deadline = Date.now() + hostTime(120_000);
    while (button.disabled && Date.now() < deadline) {
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 200)); });
    }
    expect(button.textContent, host.querySelector('[data-testid="model-scan-job-error"]')?.textContent ?? "").toBe("Scanned");
    expect(polls.size).toBe(1);
    const [route] = polls;
    if (!route) throw new Error("Missing job poll");
    const record = await fetchStudioJobAtStatusRoute(route);
    expect(record.execution_model).toBe("process");
    expect(record.status).toBe("completed");
    expect(route).toBe(`/api/models/scan/jobs/${record.job_id}`);
    const result = validateModelScanJobResult(record.result);
    if (!result.ok) throw new Error(result.error);
    const { models, scan_metadata: metadata } = result.value;
    expect(models.length).toBeGreaterThan(1);
    expect(metadata.model_count).toBe(models.length);
    expect(metadata).toMatchObject({ current: 10, duration: 100 });
    expect(metadata.error_count).toBe(models.filter(model => model.pattern === "error").length);
    expect(host.textContent).toContain(metadata.input_sha256.slice(0, 10));
    expect(host.textContent).toContain(metadata.result_sha256.slice(0, 10));
    expect(validateModelScanJobResult({ ...result.value, models: models.slice(1) }))
      .toEqual({ ok: false, error: "model_scan_model_count_mismatch" });

    // Each firing pattern the run found filters the rows to the models the run itself classified so.
    const rows = (): string[] => Array.from(host.querySelectorAll('[data-testid^="model-contract-"]'))
      .map(row => (row.getAttribute("data-testid") ?? "").slice("model-contract-".length)).sort();
    const everyRow = rows();
    const patternOf = new Map(models.map(model => [model.name, model.pattern]));
    const found = [...new Set(models.map(model => model.pattern))].sort();
    expect(found.length).toBeGreaterThan(1);
    const group = host.querySelector('[role="group"][aria-label="Filter by firing pattern"]');
    if (!group) throw new Error("Missing firing-pattern filter");
    const choice = (pattern: string): HTMLButtonElement => {
      const label = firingPatternText(pattern);
      const item = Array.from(group.querySelectorAll("button")).find(candidate => candidate.textContent === label);
      if (!item) throw new Error(`Missing pattern ${label}`);
      return item;
    };
    expect(Array.from(group.querySelectorAll("button")).map(item => item.textContent)).toEqual(["all", ...found.map(pattern => firingPatternText(pattern))]);
    // Fewer than three spikes show no pattern: such a row names how many there were.
    const few = models.filter(model => model.pattern === "single_spike");
    expect(few.length).toBeGreaterThan(0);
    for (const { name, spike_count } of few) {
      const row = host.querySelector(`[data-testid="model-contract-${name}"]`)?.closest('[role="listitem"]');
      const texts = Array.from(row?.querySelectorAll("span") ?? [], ({ textContent }) => textContent);
      expect(texts).toContain(spike_count === 1 ? "1 spike" : `${String(spike_count)} spikes`);
    }
    for (const pattern of found) {
      act(() => { choice(pattern).click(); });
      expect(choice(pattern).getAttribute("aria-pressed")).toBe("true");
      expect(choice("all").getAttribute("aria-pressed")).toBe("false");
      const expected = everyRow.filter(name => patternOf.get(name) === pattern);
      expect(expected.length).toBeGreaterThan(0);
      expect(rows()).toEqual(expected);
    }
    // Pressing the chosen pattern again clears the filter, and so does "all".
    act(() => { choice(found.at(-1) ?? "").click(); });
    expect(rows()).toEqual(everyRow);
    expect(choice("all").getAttribute("aria-pressed")).toBe("true");
    act(() => { choice(found[0] ?? "").click(); });
    act(() => { choice("all").click(); });
    expect(rows()).toEqual(everyRow);

    // Cancel a second, distinct process through the real local supervisor.
    // The previous evidence must disappear as soon as the new run starts.
    act(() => { button.click(); });
    expect(button.disabled).toBe(true);
    expect(host.textContent).not.toContain(metadata.result_sha256.slice(0, 10));
    await act(async () => {
      await vi.waitFor(() => { expect(polls.size).toBe(2); }, { timeout: hostTime(120_000) });
    });
    const replacement = [...polls].find(path => path !== route);
    if (!replacement) throw new Error("No replacement scan to cancel");
    await act(async () => {
      const cancelled = await fetch(replacement + "/cancel", { method: "POST" });
      expect(cancelled.status).toBe(200);
      await cancelled.json();
    });
    const cancellationDeadline = Date.now() + hostTime(120_000);
    while (button.disabled && Date.now() < cancellationDeadline) {
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 100)); });
    }
    expect(button.textContent).toBe("cancelled");
    const stopped = await fetchStudioJobAtStatusRoute(replacement);
    expect(stopped.status).toBe("cancelled");
    expect(stopped.job_id).not.toBe(record.job_id);
    expect((await fetchStudioJobAtStatusRoute(route)).result).toEqual(record.result);
    expect(button.disabled).toBe(false);
    expect(host.querySelector('[data-testid="model-scan-job-error"]')?.textContent)
      .toBe("The scan was cancelled.");
    expect(host.textContent).not.toContain(metadata.result_sha256.slice(0, 10));
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.interceptor = previous;
    settings.requestHeaders = headers;
    host.remove();
    useStudioStore.setState(initial, true);
    if (actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", actFlag);
    else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
    await server.stop();
  }
});
