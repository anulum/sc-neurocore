// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Installed heatmap result and cell selection

import { expect, test } from "@playwright/test";
import type { HeatmapResponse, SimulateResponse } from "../src/api/types";
import type { SimulationSeed } from "../src/simulationSeed";
import { parseStudioJson } from "../src/studioJson";

test("heatmap keeps the measured coordinate when a cell is selected", { tag: "@installed-journey:heatmap-coordinate" }, async ({ page, baseURL }) => {
  test.setTimeout(180_000);
  page.setDefaultTimeout(30_000);
  const origin = new URL(baseURL ?? "").origin;
  const model = "Izhikevich2007Neuron";
  const project = `heatmap-measured-cell-${Date.now()}`;
  await page.addInitScript(() => {
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  const saved = await page.request.post(origin + "/api/project/save", {
    headers: { "Sec-Fetch-Site": "none", Origin: origin },
    data: { name: project, state: {
      sourceMode: "model", selectedModelName: model, modelParams: { a: 0.025, b: -4 },
      current: 500, dt: 0.1, duration: 80, protocol: "sine", frequencyHz: 12.5, trial: "replay",
    } },
  });
  expect(saved.ok()).toBe(true);
  await page.goto("./");
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await page.getByRole("button", { name: `Open project ${project} r1`, exact: true }).click();
  await page.getByRole("tab", { name: "2-D sweep", exact: true }).click();
  const axes = page.getByRole("group", { name: "Sweep parameters", exact: true }).getByRole("combobox");
  await axes.nth(0).selectOption("a");
  await axes.nth(1).selectOption("b");
  const submit = page.getByRole("button", { name: "Run async analysis", exact: true });
  await expect(submit).toBeEnabled();
  await axes.nth(0).selectOption("b");
  await expect(axes.nth(1)).toHaveValue("");
  await axes.nth(0).selectOption("a");
  await expect(axes.nth(1)).toHaveValue("");
  await expect(submit).toBeDisabled();
  await axes.nth(1).selectOption("b");
  const [accepted] = await Promise.all([
    page.waitForResponse((response) => new URL(response.url()).pathname === "/api/analysis/jobs"
      && response.request().method() === "POST"),
    submit.click(),
  ]);
  expect(accepted.ok()).toBe(true);
  const acceptedBody = await accepted.json() as { status_route: string };
  const request = accepted.request().postDataJSON() as {
    payload: { protocol: string; current: number; frequency_hz: number; duration: number };
  };
  expect(request.payload).toMatchObject({ param_x: "a", param_y: "b", protocol: "sine", current: 500, frequency_hz: 12.5, duration: 80 });

  const canvas = page.locator('canvas[role="img"]');
  await expect(canvas).toHaveAttribute("aria-label", /Firing rate over a × b/);
  const receipt = await page.request.get(new URL(acceptedBody.status_route, origin).toString());
  expect(receipt.ok()).toBe(true);
  const completed = await receipt.json() as {
    status: string;
    result: HeatmapResponse & { protocol: string; current: number; frequency_hz: number };
  };
  expect(completed.status).toBe("completed");
  const { result } = completed;
  expect(result).toMatchObject({ protocol: "sine", current: 500, frequency_hz: 12.5 });
  expect(new Set(result.rates.flat()).size).toBeGreaterThan(1);

  const i = 10;
  const j = 1;
  const x = result.x_values[i];
  const y = result.y_values[j];
  const rate = result.rates[j]?.[i];
  if (x === undefined || y === undefined || rate === undefined) throw new Error("Missing measured heatmap cell");
  await page.getByRole("button", { name: "Data table", exact: true }).click();
  const table = page.getByRole("table").last();
  await expect(table.getByRole("row").nth(j + 1).getByRole("cell").nth(i)).toHaveText(String(rate));
  await page.getByRole("button", { name: "Data table", exact: true }).click();

  const region = await canvas.boundingBox();
  if (region === null) throw new Error("The measured heatmap canvas is unavailable");
  const position = {
    x: 52 + ((i + 0.5) / result.x_values.length) * (region.width - 64),
    y: 22 + ((result.y_values.length - j - 0.5) / result.y_values.length) * (region.height - 54),
  };
  const [run] = await Promise.all([
    page.waitForResponse((response) => new URL(response.url()).pathname === "/api/models/simulate"),
    canvas.click({ position }),
  ]);
  expect(run.ok()).toBe(true);
  expect(run.request().postDataJSON()).toMatchObject({
    params: { a: x, b: y }, protocol: "sine", frequency_hz: 12.5,
  });
  const trace = await run.json() as SimulateResponse;
  expect(trace.spike_count * 1000 / request.payload.duration).toBe(rate);
});

test("selecting a cell replays the seed that produced its fresh heatmap", async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "").origin;
  const project = `fresh-heatmap-${Date.now()}`;
  const model = "SCStochasticRateAdaptationNeuron";
  const duration = 140;
  await page.addInitScript(() => {
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  const saved = await page.request.post(origin + "/api/project/save", {
    headers: { "Sec-Fetch-Site": "none", Origin: origin },
    data: { name: project, state: {
      sourceMode: "model", selectedModelName: model, modelParams: { f_max: 240, delta_a: 0.05 },
      current: 60, dt: 1, duration, protocol: "constant", trial: "fresh",
    } },
  });
  await expect(saved).toBeOK();
  await page.goto("./");
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await page.getByRole("button", { name: `Open project ${project} r1`, exact: true }).click();
  await page.getByRole("tab", { name: "2-D sweep", exact: true }).click();
  const axes = page.getByRole("group", { name: "Sweep parameters", exact: true }).getByRole("combobox");
  await axes.nth(0).selectOption("f_max");
  await axes.nth(1).selectOption("delta_a");
  const submitted = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/analysis/jobs"
    && response.request().method() === "POST");
  await page.getByRole("button", { name: "Run async analysis", exact: true }).click();
  const accepted = await submitted;
  expect(accepted.ok()).toBe(true);
  expect(accepted.request().postDataJSON()).toMatchObject({ analysis: "heatmap", payload: { trial: "fresh" } });
  const { status_route: statusRoute } = await accepted.json() as { status_route: string };

  const canvas = page.getByRole("img", { name: /Firing rate over f_max × delta_a/ });
  await expect(canvas).toBeVisible();
  const response = await page.request.get(new URL(statusRoute, origin).toString());
  await expect(response).toBeOK();
  const job = parseStudioJson(await response.text()) as {
    status: string;
    result: HeatmapResponse & { randomness: { seed: SimulationSeed; seed_source: string } };
  };
  expect(job.status).toBe("completed");
  const { result } = job;
  expect(result.randomness.seed_source).toBe("drawn");
  const { seed } = result.randomness;
  expect(["number", "bigint"]).toContain(typeof seed);

  const i = 7;
  const j = 3;
  const x = result.x_values[i];
  const y = result.y_values[j];
  const rate = result.rates[j]?.[i];
  if (x === undefined || y === undefined || rate === undefined) throw new Error("Missing heatmap cell");
  const region = await canvas.boundingBox();
  if (region === null) throw new Error("The measured heatmap canvas is unavailable");
  const nextRun = page.waitForResponse((reply) => new URL(reply.url()).pathname === "/api/models/simulate");
  await canvas.click({ position: {
    x: 52 + ((i + 0.5) / result.x_values.length) * (region.width - 64),
    y: 22 + ((result.y_values.length - j - 0.5) / result.y_values.length) * (region.height - 54),
  } });
  const replay = await nextRun;
  expect(replay.ok()).toBe(true);
  expect(parseStudioJson(replay.request().postData() ?? "")).toMatchObject({
    params: { f_max: x, delta_a: y }, seed, trial: "replay",
  });
  await expect(page.getByRole("textbox", { name: "seed", exact: true })).toHaveValue(String(seed));
  const trace = parseStudioJson(await replay.text()) as SimulateResponse;
  expect(trace.experiment?.randomness.seed).toBe(seed);
  expect(Number((trace.spike_count * 1000 / duration).toFixed(2))).toBe(rate);
});

test("a heatmap goes on without the page's connection, and is drawn from the same job once it is back", async ({ page, context, request, baseURL }) => {
  test.setTimeout(180_000);
  const origin = new URL(baseURL ?? "").origin;
  const project = `heatmap-without-connection-${Date.now()}`;
  await page.addInitScript(() => {
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  const saved = await page.request.post(origin + "/api/project/save", {
    headers: { "Sec-Fetch-Site": "none", Origin: origin },
    data: { name: project, state: {
      sourceMode: "model", selectedModelName: "Izhikevich2007Neuron", modelParams: { a: 0.025, b: -4 },
      current: 500, dt: 0.1, duration: 200, protocol: "constant", trial: "replay",
    } },
  });
  await expect(saved).toBeOK();
  await page.goto("./");
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await page.getByRole("button", { name: `Open project ${project} r1`, exact: true }).click();
  await page.getByRole("tab", { name: "2-D sweep", exact: true }).click();
  const axes = page.getByRole("group", { name: "Sweep parameters", exact: true }).getByRole("combobox");
  await axes.nth(0).selectOption("a");
  await axes.nth(1).selectOption("b");

  // Every submission counts, also one that the page would make by itself later on.
  const isSubmission = (sent: { method: () => string; url: () => string }) => sent.method() === "POST"
    && new URL(sent.url()).pathname === "/api/analysis/jobs";
  let submissions = 0;
  page.on("request", (sent) => { if (isSubmission(sent)) submissions += 1; });
  const submitted = page.waitForResponse((response) => isSubmission(response.request()));
  await page.getByRole("button", { name: "Run async analysis", exact: true }).click();
  const accepted = await submitted;
  expect(accepted.ok()).toBe(true);
  const { status_route: statusRoute } = await accepted.json() as { status_route: string };
  await context.setOffline(true);

  const control = page.getByTestId("analysis-job-control");
  await expect(control.getByRole("alert")).toHaveText(
    /^The service did not answer \(.+\)\. The job goes on there, and its state is asked for again\.$/, { timeout: 30_000 },
  );
  await expect(control.getByTestId("analysis-job-control-phase")).toHaveAttribute("data-phase", "unknown");
  // Nothing invites the reader to start the same work a second time.
  await expect(control.getByRole("button")).toBeDisabled();
  await expect(page.locator("#studio-run-status")).toContainText("state not known, asking again");

  // The service comes to its end meanwhile. This question does not pass through the page.
  interface Reading { status: string; result: HeatmapResponse | null }
  const read = async () => await (await request.get(new URL(statusRoute, origin).toString())).json() as Reading;
  await expect.poll(async () => (await read()).status, { timeout: 120_000 }).toBe("completed");
  const { result } = await read();
  if (result === null) throw new Error("The completed heatmap has no result.");
  const canvas = page.getByRole("img", { name: /Firing rate over a × b/ });
  await expect(canvas).toHaveCount(0);

  await context.setOffline(false);
  await expect(canvas).toBeVisible({ timeout: 30_000 });
  await expect(control.getByRole("alert")).toHaveCount(0);
  await page.getByRole("button", { name: "Data table", exact: true }).click();
  const rows = page.getByRole("table").last().getByRole("row");
  for (const j of [0, result.y_values.length - 1]) {
    await expect(rows.nth(j + 1).getByRole("cell")).toHaveText((result.rates[j] ?? []).map(String));
  }
  expect(submissions).toBe(1);
});
