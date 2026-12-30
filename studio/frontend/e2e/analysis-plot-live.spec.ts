// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Independent network raster and accessible results

import { expect, test, type APIRequestContext, type Locator, type Page } from "@playwright/test";
import type { NetworkResult, PrecisionResponse } from "../src/api/types";
import { hostTime } from "../src/hostTime";
import { editAndAwaitRun } from "./automaticRun";

/**
 * Check the raster and rate curve of each population separately.
 * A blank plot can still have the right accessible name.
 *
 * @param plot - The network canvas on the live page.
 */
async function expectNetworkDrawing(plot: Locator): Promise<void> {
  await expect.poll(() => plot.evaluate((canvas: HTMLCanvasElement) => {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Network plot has no drawing context");
    const top = Math.floor(canvas.height * 0.12);
    const bottom = Math.floor(canvas.height * 0.6);
    const pixels = ctx.getImageData(0, top, canvas.width, canvas.height - top).data;
    let blueSpikes = 0, redSpikes = 0, blueRates = 0, redRates = 0;
    const split = (bottom - top) * canvas.width * 4;
    for (let i = 0; i < pixels.length; i += 4) {
      const delta = (pixels[i + 2] ?? 0) - (pixels[i] ?? 0);
      if (i < split) {
        if (delta > 80) blueSpikes++;
        if (delta < -80) redSpikes++;
      } else {
        if (delta > 80) blueRates++;
        if (delta < -80) redRates++;
      }
    }
    return Math.min(redSpikes, blueSpikes, redRates, blueRates);
  })).toBeGreaterThan(10);
}

test("shows the network raster and both population rates before a single-cell trace exists", async ({ page }) => {
  // Defer catalogue discovery. The network uses its own inputs and real API.
  let resume!: () => void;
  const ready = new Promise<void>((resolve) => { resume = resolve; });
  await page.route("**/api/models", async (route) => {
    await ready;
    await route.continue();
  });
  await page.addInitScript(() => {
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  try {
    page.setDefaultTimeout(hostTime(120_000));
    await Promise.all([
      page.waitForRequest("**/api/models"),
      page.goto("./", { waitUntil: "domcontentloaded" }),
    ]);
    await page.getByRole("tab", { name: "E-I network", exact: true }).click();
    const [response] = await Promise.all([
      page.waitForResponse((reply) => reply.url().endsWith("/api/network/ei")),
      page.getByRole("status").filter({ hasText: "No E-I network run yet" })
        .getByRole("button", { name: "Run E-I network" }).click(),
    ]);
    expect(response.ok()).toBe(true);
    const net = await response.json() as NetworkResult;
    const plot = page.getByRole("img", { name: /^E-I network of / });
    await expect(plot).toHaveAccessibleName(new RegExp(`${String(net.n_exc)} excitatory and ${String(net.n_inh)} inhibitory`));
    await page.getByRole("button", { name: "Data table", exact: true }).click();
    const table = page.getByRole("table", { name: "E-I network: mean rate per population" });
    await expect(table.getByRole("row", { name: /^excitatory / }).getByRole("cell"))
      .toHaveText([String(net.n_exc), String(Number(net.mean_exc_rate.toPrecision(4)))]);
    await expect(table.getByRole("row", { name: /^inhibitory / }).getByRole("cell"))
      .toHaveText([String(net.n_inh), String(Number(net.mean_inh_rate.toPrecision(4)))]);
    expect(net.n_spikes).toBeGreaterThan(0);
    await expectNetworkDrawing(plot);
  } finally {
    resume();
    await page.unrouteAll({ behavior: "wait" });
  }
});

test.describe("the network plot on a high-density display", () => {
  const wide = { width: 1560, height: 1000 };
  test.use({ viewport: wide, deviceScaleFactor: 2 });

  test("redraws the same spikes and rates after shrinking and restoring the window", async ({ page }) => {
    await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
    let runs = 0;
    page.on("request", request => {
      if (request.method() === "POST" && new URL(request.url()).pathname === "/api/network/ei") runs++;
    });
    // Opening the first catalogue model supplies its own time step. Wait for
    // that run before choosing the clock that should survive the resize.
    await page.goto("./");
    await expect(page.getByRole("button", { name: "Inspect trace", exact: true })).toBeVisible();
    await page.getByRole("tab", { name: "E-I network", exact: true }).click();
    const step = page.getByRole("slider", { name: "dt (ms)", exact: true });
    await editAndAwaitRun(page, () => step.fill("0.1"), { dt: 0.1 });
    await expect(step).toHaveValue("0.1");
    const [response] = await Promise.all([
      page.waitForResponse(reply => reply.url().endsWith("/api/network/ei") && reply.request().method() === "POST"),
      page.getByRole("group", { name: "Analyse", exact: true })
        .getByRole("button", { name: "Run E-I network", exact: true }).click(),
    ]);
    expect(response.ok()).toBe(true);
    const net = await response.json() as NetworkResult;
    const plot = page.getByRole("img", { name: /^E-I network of / });
    await expect(plot).toBeVisible();
    await page.getByRole("button", { name: "Data table", exact: true }).click();
    const table = page.getByRole("table", { name: "E-I network: mean rate per population" });
    await expect(table.getByRole("row")).toHaveCount(3);
    expect(net.dt).toBe(0.1);
    expect(net.n_spikes).toBe(net.spike_neurons.length);
    expect(net.spike_times).toHaveLength(net.n_spikes);
    const warning = "Computed with other settings than those on the page now.";
    const stale = page.getByRole("status").filter({ hasText: warning });
    // Read the rate from the spikes, independently of both displayed means.
    const excitatory = net.spike_neurons.filter(id => id < net.n_exc).length;
    const hz = (spikes: number, neurons: number) =>
      String(Number((1000 * spikes / (net.duration * neurons)).toPrecision(4)));
    const rates = [
      String(net.n_exc), hz(excitatory, net.n_exc),
      String(net.n_inh), hz(net.spike_neurons.length - excitatory, net.n_inh),
    ];
    const label = await plot.getAttribute("aria-label");
    expect(label).toContain(String(net.spike_neurons.length) + " spikes");
    const width = () => plot.evaluate((canvas: HTMLCanvasElement) => canvas.width);
    const check = async () => {
      await expect.poll(() => plot.evaluate((canvas: HTMLCanvasElement) => [
        canvas.width / canvas.clientWidth, canvas.height / canvas.clientHeight,
      ])).toEqual([2, 2]);
      await expectNetworkDrawing(plot);
      await expect(table.getByRole("cell")).toHaveText(rates);
      await expect(stale).toHaveCount(0);
      await expect(plot).not.toHaveAttribute("aria-label", /Computed with other settings/u);
      expect(await plot.getAttribute("aria-label")).toBe(label);
    };
    await check();
    const start = await width();
    await page.setViewportSize({ width: 1120, height: 780 });
    await expect.poll(width).toBeLessThan(start);
    await check();
    await page.setViewportSize(wide);
    await expect.poll(width).toBe(start);
    await check();
    // An actual change of clock must mark this same drawing as out of date.
    await step.fill("0.2");
    await expect(step).toHaveValue("0.2");
    await expect(stale).toBeVisible();
    await expect(plot).toHaveAttribute("aria-label", /^E-I network .*at dt 0\.1 ms: .*Computed with other settings/u);
    await expect(table.getByRole("cell")).toHaveText(rates);
    expect(runs).toBe(1);
  });
});

test("inspecting a completed simulation returns to Trace without starting a second run", async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  const submissions: string[] = [];
  page.on("request", request => {
    if (new URL(request.url()).pathname === "/api/models/simulate") submissions.push(request.method());
  });
  const [run] = await Promise.all([
    page.waitForResponse(response => new URL(response.url()).pathname === "/api/models/simulate" && response.ok()),
    page.goto("./"),
  ]);
  const card = page.locator('[data-card="simulation"]');
  const inspect = card.getByRole("button", { name: "Inspect trace" });
  await expect(inspect).toBeVisible();
  const trace = page.getByRole("tab", { name: "Trace", exact: true });
  await page.getByRole("tab", { name: "E-I network", exact: true }).click();
  await expect(trace).toHaveAttribute("aria-selected", "false");
  await inspect.click();
  await expect(trace).toHaveAttribute("aria-selected", "true");
  const result = await run.json() as { spike_count: number };
  await expect(card).toContainText(`${result.spike_count} spikes`);
  expect(submissions).toEqual(["POST"]);
});

test("the overlay says that the page's model runs there with its own defaults, and so it does", async ({ page }) => {
  interface Run { spike_count: number; states: Record<string, number[]> }
  /** The next answered run of the page's model whose parameters are as asked for. */
  const run = async (asked: (params: Record<string, number>) => boolean): Promise<Run> => {
    const answered = await page.waitForResponse((reply) => {
      if (new URL(reply.url()).pathname !== "/api/models/simulate" || !reply.ok()) return false;
      const { model_name: name, params } = reply.request().postDataJSON() as { model_name: string; params: Record<string, number> };
      return name === "AdExNeuron" && asked(params);
    });
    return await answered.json() as Run;
  };
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  await page.getByPlaceholder("Search models...").fill("AdExNeuron");
  const usual = run(() => true);
  await page.getByTestId("model-contract-AdExNeuron").locator("..").click();
  const own = await usual;
  const adaptation = page.getByTestId("slider-tau_w");
  await expect(adaptation).toBeVisible();
  const most = Number(await adaptation.getAttribute("max"));
  const edited = run(({ tau_w: constant }) => constant === most);
  await adaptation.fill(String(most));
  const shown = await edited;
  const [answer] = await Promise.all([
    page.waitForResponse((reply) => new URL(reply.url()).pathname === "/api/multi-simulate" && reply.ok()),
    page.getByRole("button", { name: "Overlay current", exact: true }).click(),
  ]);
  const [overlaid] = await answer.json() as Run[];
  const overlay = page.getByRole("img", { name: /^Multi-model overlay of 1 run, / });
  await expect(overlay).toHaveAccessibleName(new RegExp(`AdExNeuron: .* ${String(overlaid?.spike_count)} spikes? `));
  await expect(overlay).toHaveAccessibleName(
    /Every model runs with its own default parameters and time step, the page's model too, so its curve can differ from the trace\./,
  );
  expect(overlaid?.states).toEqual(own.states);
  expect(overlaid?.states).not.toEqual(shown.states);
});

test("keeps state error separate from spike timing in a compiled precision comparison", async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  await page.goto("./");
  await page.getByRole("button", { name: "ODE", exact: true }).click();
  const [response] = await Promise.all([
    page.waitForResponse(reply => new URL(reply.url()).pathname === "/api/precision"),
    page.getByRole("button", { name: /^Check Q\d+\.\d+ precision$/ }).click(),
  ]);
  expect(response.ok()).toBe(true);
  const result = await response.json() as PrecisionResponse;
  const comparison = result.comparison?.bit_true;
  if (!comparison) throw new Error("Missing bit-true measurements");
  const state = comparison.variables[result.error.variable];
  if (!state) throw new Error("Missing primary state");
  const step = state.trace.findIndex(error => error > state.divergence_tolerance);
  expect(step).toBeGreaterThanOrEqual(0);
  const plot = page.getByRole("img", { name: /^Float64 reference against/ });
  await expect(plot).toHaveAccessibleName(new RegExp(`state error first exceeds ½ LSB at step ${step};`));
  const agreement = comparison.events.identical ? "identical" : "different";
  await expect(plot).toHaveAccessibleName(new RegExp(`spike trains are ${agreement}`));
  await page.getByRole("button", { name: "Data table", exact: true }).click();
  const table = page.getByRole("table", { name: /^Error of / });
  await expect(table.getByRole("row", { name: /^First state error above/ }).getByRole("cell")).toHaveText(String(step));
  await expect(table.getByRole("row", { name: /^Spike trains / }).getByRole("cell")).toHaveText(agreement);
});

/** Reopen a saved clock shared by the equation runner and the network canvas. */
async function openSlowClock(page: Page, request: APIRequestContext): Promise<void> {
  const name = `slow-spike-${Date.now()}`;
  // Nine steps of 100 seconds, with one crossing on the final step.
  const saved = await request.post("/api/project/save", {
    headers: { "Sec-Fetch-Site": "none" },
    data: {
      name,
      state: {
        sourceMode: "ode", equations: ["dv/dt = I"], threshold: "v > 850000", reset: "v = 0",
        odeParams: {}, odeInit: { v: 0 }, dt: 100_000, duration: 900_000, current: 1, protocol: "constant",
      },
    },
  });
  expect(saved.ok()).toBe(true);
  await page.addInitScript(() => {
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  await page.goto("./");
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  await expect(page.getByTestId("slider-T (ms)")).toHaveValue("900000");
}

test("a saved one-spike experiment keeps its slow rate on the page and in the result", async ({ page, request }) => {
  await openSlowClock(page, request);
  const [response] = await Promise.all([
    page.waitForResponse(reply => new URL(reply.url()).pathname === "/api/simulate" && reply.request().method() === "POST"),
    page.getByRole("button", { name: "Run", exact: true }).click(),
  ]);
  expect(response.ok()).toBe(true);
  const result = await response.json() as { spikes: number[]; stats: { rate_hz: number } };
  expect(result.spikes).toEqual([8]);
  expect(result.stats.rate_hz).toBe(1 / 900);
  await expect(page.locator(".header-stats")).toContainText("0.001111 Hz");
  await expect(page.locator("#studio-run-status")).toContainText("0.001111 Hz");
  await expect(page.locator(".info-item").getByText("0.001111 Hz", { exact: true })).toBeVisible();
  await expect(page.locator('[data-card="simulation"]')).toContainText("0.001111 Hz");
});

test("the network canvas reports a positive rate per neuron on the same slow clock", async ({ page, request }) => {
  await openSlowClock(page, request);
  const models = page.waitForResponse(reply => new URL(reply.url()).pathname === "/api/graph/models" && reply.ok());
  await page.getByRole("tab", { name: "Network canvas" }).click();
  await models;
  await page.getByRole("button", { name: "+ Exc", exact: true }).click();
  const [response] = await Promise.all([
    page.waitForResponse(reply => new URL(reply.url()).pathname === "/api/graph/simulate" && reply.request().method() === "POST"),
    page.getByRole("button", { name: "Simulate", exact: true }).click(),
  ]);
  expect(response.ok()).toBe(true);
  const result = await response.json() as {
    dt: number;
    n_steps: number;
    populations: { count: number; n_spikes: number; mean_rate_hz: number }[];
  };
  // Each of the 80 driven cells crosses threshold once per 100-second step.
  expect(result.dt).toBe(100_000);
  expect(result.n_steps).toBe(9);
  expect(result.populations).toHaveLength(1);
  expect(result.populations[0]).toMatchObject({ count: 80, n_spikes: 720, mean_rate_hz: 0.01 });
  const summary = page.getByText(/^Exc 0: 720 spikes, /);
  await expect(summary).toBeVisible();
  expect(await summary.textContent()).toBe("Exc 0: 720 spikes, 0.01 Hz");
});
