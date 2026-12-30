// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Reopen an installed graph calculation from its result-free history

import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";

import { expect, test } from "@playwright/test";

import type { GraphJobSimulationResult } from "../src/graphJobResult";

test("a forgotten network job reopens from history and exports the original spike train", {
  tag: "@installed-journey:graph-history-export",
}, async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  await page.goto("./");
  const models = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/graph/models");
  const canvas = page.getByRole("tab", { name: "Network canvas" });
  await canvas.click();
  expect((await models).ok()).toBe(true);
  await page.getByRole("button", { name: "+ Exc", exact: true }).click();

  const simulated = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/graph/simulate");
  await page.getByRole("button", { name: "Simulate", exact: true }).click();
  const synchronous = await simulated;
  expect(synchronous.ok()).toBe(true);
  const input = synchronous.request().postData();
  expect(input).toBeTruthy();
  const direct = (await synchronous.json()) as GraphJobSimulationResult;
  expect(direct.success).toBe(true);
  expect(direct.spec.graph_sha256).toMatch(/^[0-9a-f]{64}$/);
  expect(direct.n_spikes).toBeGreaterThan(0);

  const jobs = "/api/graph/jobs";
  let submissions = 0;
  page.on("request", (request) => {
    if (request.method() === "POST" && new URL(request.url()).pathname === jobs) submissions++;
  });
  const panel = page.getByRole("region", { name: "Background graph jobs" });
  const selected = panel.getByTestId("selected-graph-job");
  const save = panel.getByRole("button", { name: "Export verified result" });
  const [prepared, admitted, first] = await Promise.all([
    page.waitForResponse((response) => new URL(response.url()).pathname === jobs + "/validate"),
    page.waitForResponse((response) =>
      response.request().method() === "POST" && new URL(response.url()).pathname === jobs),
    page.waitForResponse((response) => /^\/api\/graph\/jobs\/sj_[0-9a-f]{16}\/result$/.test(new URL(response.url()).pathname)),
    panel.getByRole("button", { name: "Run background job" }).click(),
  ]);
  expect(prepared.ok()).toBe(true);
  expect(admitted.ok()).toBe(true);
  expect(prepared.request().postData()).toBe(input);
  expect(admitted.request().postData()).toBe(input);
  // The background profile includes its own execution mode and work limits in the digest.
  const validation = (await prepared.json()) as {
    graph_sha256: string; request_sha256: string; execution_mode: string; projected_neuron_steps: number;
  };
  expect(validation.execution_mode).toBe("async_job");
  expect(validation.graph_sha256).toMatch(/^[0-9a-f]{64}$/);
  expect(validation.graph_sha256).not.toBe(direct.spec.graph_sha256);
  expect(validation.request_sha256).toMatch(/^[0-9a-f]{64}$/);
  expect(validation.projected_neuron_steps).toBe(direct.n_total * direct.n_steps);
  const receipt = (await admitted.json()) as typeof validation & { job_id: string };
  expect(receipt.job_id).toMatch(/^sj_[0-9a-f]{16}$/);
  expect(receipt.execution_mode).toBe(validation.execution_mode);
  expect(receipt.graph_sha256).toBe(validation.graph_sha256);
  expect(receipt.request_sha256).toBe(validation.request_sha256);
  expect(receipt.projected_neuron_steps).toBe(validation.projected_neuron_steps);
  const route = jobs + "/" + receipt.job_id;
  expect(new URL(first.url()).pathname).toBe(route + "/result");
  expect(first.ok()).toBe(true);
  const original = await first.body();
  const computed = JSON.parse(original.toString("utf8")) as GraphJobSimulationResult;
  expect(computed.success).toBe(true);
  expect(computed.spec).toEqual({
    ...direct.spec,
    graph_sha256: receipt.graph_sha256,
    execution_mode: receipt.execution_mode,
    limits: { max_neurons: 2000, max_steps: 2_000_000, max_neuron_steps: 2_000_000 },
  });
  expect(computed.spec.neuron_steps).toBe(receipt.projected_neuron_steps);
  expect(computed.n_spikes).toBe(direct.n_spikes);
  expect(computed.spike_neurons).toHaveLength(direct.n_spikes);
  expect(computed.spike_neurons).toEqual(direct.spike_neurons);
  expect(computed.spike_times).toHaveLength(direct.n_spikes);
  expect(computed.spike_times).toEqual(direct.spike_times);
  expect(computed.populations).toHaveLength(1);
  expect(computed.populations[0]?.events).toEqual(direct.populations[0]?.events);
  const summary = `${receipt.job_id}: completed · ${receipt.projected_neuron_steps} neuron steps · `
    + `${computed.n_spikes} ${computed.n_spikes === 1 ? "spike" : "spikes"} · backend ${computed.execution.backend.selected}`;
  await expect(selected).toHaveText(summary);
  await expect(save).toBeEnabled();

  await panel.getByRole("button", { name: "Forget local selection" }).click();
  await expect(selected).toHaveCount(0);
  await expect(save).toBeDisabled();
  await page.reload();
  await canvas.click();
  const history = page.waitForResponse((response) =>
    response.request().method() === "GET" && new URL(response.url()).pathname === jobs);
  await panel.getByRole("button", { name: "Refresh jobs" }).click();
  const listed: unknown = await (await history).json();
  expect(listed).toMatchObject({
    jobs: expect.arrayContaining([expect.objectContaining({ job_id: receipt.job_id, status: "completed", result: null })]),
  });
  await panel.getByText(/^Graph job history \(/).click();
  const row = panel.getByRole("button", { name: receipt.job_id + ": completed", exact: true });
  await expect(row).toHaveAttribute("aria-pressed", "false");
  await expect(selected).toHaveCount(0);
  await expect(save).toBeDisabled();

  const [observed, recovered] = await Promise.all([
    page.waitForResponse((response) => new URL(response.url()).pathname === route),
    page.waitForResponse((response) => new URL(response.url()).pathname === route + "/result"),
    row.click(),
  ]);
  expect(observed.ok()).toBe(true);
  expect(recovered.ok()).toBe(true);
  const detail: unknown = await observed.json();
  expect(detail).toMatchObject({
    job_id: receipt.job_id, status: "completed",
    result: {
      graph_sha256: receipt.graph_sha256, n_total: direct.n_total, n_steps: direct.n_steps, n_spikes: direct.n_spikes,
      result_sha256: createHash("sha256").update(original).digest("hex"), result_size_bytes: original.length,
    },
  });
  expect((await recovered.body()).equals(original)).toBe(true);
  await expect(row).toHaveAttribute("aria-pressed", "true");
  await expect(selected).toHaveText(summary);
  const download = page.waitForEvent("download");
  await save.click();
  const file = await download;
  expect(file.suggestedFilename()).toBe("network-result.json");
  expect((await readFile(await file.path())).equals(original)).toBe(true);
  expect(submissions).toBe(1);
});
