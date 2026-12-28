// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Independent network raster and accessible results

import { expect, test } from "@playwright/test";
import type { NetworkResult, PrecisionResponse } from "../src/api/types";
import { hostTime } from "../src/hostTime";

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
    // Inspect the spike raster below its legend and the two rate curves
    // separately. The accessible label alone survives a blank plot.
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
  } finally {
    resume();
    await page.unrouteAll({ behavior: "wait" });
  }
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
