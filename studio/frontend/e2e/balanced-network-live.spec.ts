// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Balanced network timestep through the live workbench

import { expect, test } from "@playwright/test";
import type { NetworkResult } from "../src/api/types";
import { editAndAwaitRun } from "./automaticRun";

test("the balanced network uses the timestep and duration selected in Studio", async ({ page }) => {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  // The first catalogue model brings a time step of its own with its first run.
  await expect(page.getByRole("button", { name: "Inspect trace", exact: true })).toBeVisible();
  await page.getByRole("tab", { name: "E-I network", exact: true }).click();
  const timestep = page.getByRole("slider", { name: "dt (ms)", exact: true });
  const duration = page.getByRole("slider", { name: "T (ms)", exact: true });
  await editAndAwaitRun(page, async () => {
    await timestep.fill("0.14");
    await expect(timestep).toHaveValue("0.14");
    await duration.fill("70");
    await expect(duration).toHaveValue("70");
  }, { dt: 0.14, duration: 70 });

  const submitted = page.waitForResponse((response) => (
    new URL(response.url()).pathname === "/api/network/ei" && response.request().method() === "POST"
  ));
  await page.getByRole("group", { name: "Analyse", exact: true })
    .getByRole("button", { name: "Run E-I network", exact: true }).click();
  const response = await submitted;
  expect(response.request().postDataJSON()).toMatchObject({ duration: 70, dt: 0.14 });
  expect(response.ok(), await response.text()).toBe(true);
  const result = await response.json() as NetworkResult;
  expect(result.rate_time).toEqual(Array.from({ length: 100 }, (_, index) => index * 5 * 0.14));
  expect(result.exc_rates).toHaveLength(100);
  expect(result.inh_rates).toHaveLength(100);
  await expect(page.getByRole("img", { name: /E-I network of .* over 70 ms at dt 0\.14 ms/ })).toBeVisible();
});
