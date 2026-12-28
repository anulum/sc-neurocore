// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Signing in to the workbench in browser tests

import { expect, type Page } from "@playwright/test";

/**
 * Sign in with the form of the workbench and wait for the session.
 *
 * @param page - The built workbench.
 * @param person - The account.
 * @param password - The password that the test gave its service.
 */
export async function signIn(page: Page, person: string, password: string): Promise<void> {
  await page.getByLabel("Studio username", { exact: true }).fill(person);
  await page.getByLabel("Studio password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Login browser session" }).click();
  await expect(page.getByRole("button", { name: "Logout browser session" })).toBeVisible();
}
