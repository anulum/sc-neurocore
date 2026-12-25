// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Benchmark consent through the browser and databank

import { expect, test } from "@playwright/test";

test("previews the actual benchmark contribution before opting in", async ({ page }) => {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  const delays = page.getByRole("tab", { name: "Synaptic delays", exact: true });
  const run = page.getByRole("button", { name: "Run on my machine", exact: true });
  const leaderboard = page.getByText(/^Databank leaderboard \(1\)$/u);
  const contributionHandle = "synaptic-delay-review";
  const contributionRoutes: string[] = [];
  page.on("request", request => {
    if (new URL(request.url()).pathname === "/api/benchmarks/contribute") {
      contributionRoutes.push(request.method());
    }
  });
  await delays.click();
  const measured = page.waitForResponse(response => new URL(response.url()).pathname === "/api/benchmarks/run");
  await run.click();
  const measurement = await measured;
  expect(measurement.ok()).toBe(true);
  const submission: unknown = await measurement.json();
  const consent = page.getByText("Contribute to the databank (opt-in) — review exactly what is sent", { exact: true });
  await consent.click();
  await page.getByPlaceholder("handle (optional)").fill(contributionHandle);
  const preview: unknown = JSON.parse(await consent.locator("..").locator("pre").innerText());
  await expect(leaderboard).toHaveCount(0);
  expect(contributionRoutes).toEqual([]);

  const recorded = page.waitForResponse(response => new URL(response.url()).pathname === "/api/benchmarks/contribute");
  await page.getByRole("button", { name: "Contribute", exact: true }).click();
  const response = await recorded;
  expect(response.ok()).toBe(true);
  expect(await response.json()).toMatchObject({ stored: true });
  const sent: unknown = response.request().postDataJSON();
  expect(sent).toEqual({ submission, handle: contributionHandle });
  expect(preview).toEqual(sent);
  expect(contributionRoutes).toEqual(["POST"]);
  await expect(page.getByText("✓ contributed — thank you", { exact: true })).toBeVisible();
  await expect(leaderboard).toBeVisible();
  await page.reload();
  await delays.click();
  await expect(leaderboard).toBeVisible();
  await expect(page.getByText(new RegExp(contributionHandle, "u"))).toBeVisible();
});

test("a benchmark that gives no result says why, and nothing is offered for a contribution", async ({ page, context }) => {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  await page.getByRole("tab", { name: "Synaptic delays", exact: true }).click();
  const run = page.getByRole("button", { name: "Run on my machine", exact: true });
  const failed = page.getByRole("alert").filter({ hasText: /^The benchmark gave no result: ./u });
  const offer = page.getByText("Contribute to the databank (opt-in) — review exactly what is sent", { exact: true });
  await expect(run).toBeEnabled();
  await context.setOffline(true);
  await run.click();
  await expect(failed).toBeVisible();
  await expect(offer).toHaveCount(0);
  await context.setOffline(false);
  await run.click();
  await expect(offer).toBeVisible();
  await expect(failed).toHaveCount(0);
});

test("keeps the kernel within its taps and gives the reason of a refused contribution", async ({ page }) => {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  await page.getByRole("tab", { name: "Synaptic delays", exact: true }).click();
  const row = (label: string) => page.locator("label").filter({ hasText: label });
  const bars = page.locator("rect title");
  await row("centre (delay)").getByRole("slider").fill("11");
  await expect(bars.filter({ hasText: "tap 11: gate 1.000" })).toHaveCount(1);
  await row("delay taps").getByRole("slider").fill("3");
  await expect(bars).toHaveText([/^tap 0: /u, /^tap 1: /u, "tap 2: gate 1.000"]);
  // The browser holds a slider within its bounds, so the number beside it has to say the same.
  await expect(row("centre (delay)").getByRole("slider")).toHaveValue("2");
  await expect(row("centre (delay)")).toContainText("2.00");
  await row("delay taps").getByRole("slider").fill("12");
  await expect(row("centre (delay)").getByRole("slider")).toHaveValue("11");

  await page.getByRole("button", { name: "Run on my machine", exact: true }).click();
  await page.getByText("Contribute to the databank (opt-in) — review exactly what is sent", { exact: true }).click();
  await page.getByPlaceholder("handle (optional)").fill("invalid/handle");
  await page.getByRole("button", { name: "Contribute", exact: true }).click();
  await expect(page.getByRole("alert").filter({ hasText: "The service refused the contribution. Nothing was saved." }))
    .toContainText("Reason: contributor.handle must be");
});
