// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Copying a command and a citation under host clipboard policy

import { expect, test } from "@playwright/test";
import type { CodegenResponse } from "../src/api/types";

test.beforeEach(async ({ page }) => {
  // Serve the real built page under a host policy that disallows clipboard writes.
  await page.route("**/studios/sc-neurocore/", async route => {
    const response = await route.fetch();
    await route.fulfill({ response, headers: { ...response.headers(), "permissions-policy": "clipboard-write=()" } });
  });
  await page.addInitScript(() => {
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
});

test("a blocked clipboard leaves the citation of a model available for manual copying", async ({ page }) => {
  await page.goto("./#model=LapicqueNeuron");
  const cite = page.getByRole("button", { name: "How to cite" });
  const citation = await cite.getAttribute("title");
  expect(citation).toContain("Lapicque, L. (1907)");
  await cite.click();
  const manual = page.getByRole("textbox", { name: "Citation for manual copying" });
  await expect(manual).toHaveValue(citation ?? "");
  await expect(manual).not.toBeEditable();
  await expect(page.getByText("Clipboard unavailable. Copy the citation below.", { exact: true })).toBeVisible();
  await expect(page.getByText("Citation copied", { exact: true })).toHaveCount(0);
});

test("a blocked clipboard leaves the full notebook command available for manual copying", async ({ page }) => {
  await page.goto("./");
  await page.getByRole("button", { name: "ODE", exact: true }).click();
  const [response] = await Promise.all([
    page.waitForResponse(reply => new URL(reply.url()).pathname === "/api/codegen" && reply.ok()),
    page.getByTestId("run-codegen").click(),
  ]);
  const result = await response.json() as CodegenResponse;
  await page.getByRole("button", { name: /^Copy the Python one-liner/ }).click();
  const manual = page.getByRole("textbox", { name: "Python one-liner for manual copying" });
  await expect(manual).toHaveValue(result.oneliner);
  await expect(manual).not.toBeEditable();
  await expect(page.getByText("Python one-liner copied", { exact: true })).toHaveCount(0);
  const current = page.getByTestId("slider-I");
  await current.fill(await current.inputValue() === "11" ? "12" : "11");
  await expect(manual).toHaveCount(0);
});
