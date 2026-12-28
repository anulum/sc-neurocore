// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Browser cases for panels whose requirements this deployment lacks

import { expect, test } from "@playwright/test";

import {
  analysisUnavailable,
  capabilityRegistryContract,
  defaultApiMocks,
  installApiDispatcher,
  registry,
  simulationCapability,
  synthesisUnavailable,
} from "./adminOperatorHarness";


test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    window.sessionStorage.setItem("sc-neurocore-studio-auth-token", "browser-token");
  });
  await installApiDispatcher(page, defaultApiMocks());
});

test("capability menu exposes unavailable requirements", async ({ page }) => {
  const mocks = defaultApiMocks();
  mocks.set(
    "/api/studio/capabilities",
    registry([
      capabilityRegistryContract,
      simulationCapability,
      analysisUnavailable,
      synthesisUnavailable,
    ]),
  );
  await installApiDispatcher(page, mocks);

  await page.goto("/");
  await page.getByText("2/4 ready").click();

  const capabilityMenu = page.locator(".capability-menu");
  await expect(capabilityMenu.getByText("Analysis Suite")).toBeVisible();
  await expect(capabilityMenu.getByText("analysis: analysis endpoint disabled")).toBeVisible();
  await expect(capabilityMenu.getByText("Synthesis Dashboard")).toBeVisible();
  await expect(capabilityMenu.getByText("yosys: yosys unavailable")).toBeVisible();
});

test("unavailable panel contracts disable toolbar and keyboard activation", async ({ page }) => {
  const mocks = defaultApiMocks();
  mocks.set(
    "/api/studio/capabilities",
    registry([
      capabilityRegistryContract,
      simulationCapability,
      analysisUnavailable,
    ]),
  );
  await installApiDispatcher(page, mocks);

  await page.goto("/");

  await expect(page.getByRole("tab", { name: "f-I curve" })).toBeDisabled();

  await page.keyboard.press("3");

  // The unavailable panel did not open; the guided workflow names why its
  // analysis step cannot run here.
  await expect(page.locator(".capability-blocked-panel")
    .getByText("Analysis endpoints are unavailable.")).toHaveCount(0);
  await expect(page.locator("canvas")).toBeVisible();
  await expect(page.getByLabel("Guided flow", { exact: true }).locator('li[data-step="analyse"]'))
    .toContainText("unsupported: Analysis endpoints are unavailable.");
});

test("missing active panel capability fails closed at startup", async ({ page }) => {
  const mocks = defaultApiMocks();
  mocks.set("/api/studio/capabilities", registry([capabilityRegistryContract]));
  const api = await installApiDispatcher(page, mocks);

  await page.goto("/");

  const blockedPanel = page.locator(".capability-blocked-panel", {
    has: page.locator(".capability-blocked-title", { hasText: "Trace" }),
  });
  await expect(blockedPanel).toBeVisible();
  await expect(blockedPanel.getByText("Backend capability contract is missing from the registry."))
    .toBeVisible();
  // The guided workflow names the same missing contract instead of offering a run.
  await expect(page.getByLabel("Guided flow", { exact: true }).locator('li[data-step="simulate"]'))
    .toContainText("unsupported: Backend capability contract is missing from the registry.");
  await page.keyboard.press("Space");
  // A run would send its request within the key press, so it is counted before one that is sent and answered after it.
  await page.evaluate(async () => { await fetch("/api/studio/capabilities"); });
  expect(api.requests("/api/simulate")).toBe(0);
});

test("an unreachable capability registry is said, with a retry that recovers", async ({ page }) => {
  const mocks = defaultApiMocks();
  const registryPayload = mocks.get("/api/studio/capabilities");
  if (registryPayload === undefined) throw new Error("default mocks lost the capability registry");
  mocks.delete("/api/studio/capabilities");
  const api = await installApiDispatcher(page, mocks);

  await page.goto("/");

  const banner = page.getByTestId("api-unreachable");
  await expect(banner).toBeVisible();
  await expect(banner).toHaveAttribute("role", "alert");
  await expect(banner).toContainText("could not read its capability registry");

  mocks.set("/api/studio/capabilities", registryPayload);
  await banner.getByRole("button", { name: "Retry" }).click();
  await expect(banner).toBeHidden();
  expect(api.requests("/api/studio/capabilities")).toBeGreaterThanOrEqual(2);
});
