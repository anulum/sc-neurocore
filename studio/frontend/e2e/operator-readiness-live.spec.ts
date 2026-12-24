// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Operator readiness across genuine browser sessions

import { randomBytes } from "node:crypto";
import { expect, test, type Page, type Response } from "@playwright/test";
import { startCandidateTestServer } from "../src/candidateTestServer";

// The test uses disposable credentials and keeps authentication response bodies out of traces.
test.use({ trace: "off" });

/**
 * Recognize the real operator status response.
 *
 * @param reply - The browser response.
 * @returns Whether the request read operator status.
 */
function operatorStatusReply(reply: Response): boolean {
  return new URL(reply.url()).pathname === "/api/studio/operator/status" && reply.request().method() === "GET";
}

/**
 * Submit the workbench sign-in form using a disposable account.
 *
 * @param page - The built workbench.
 * @param username - An account configured on the isolated API.
 * @param password - The process-local fixture password.
 */
async function signIn(page: Page, username: string, password: string): Promise<void> {
  const login = page.waitForResponse((reply) => new URL(reply.url()).pathname === "/api/studio/auth/login");
  await page.getByLabel("Studio username", { exact: true }).fill(username);
  await page.getByLabel("Studio password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Login browser session" }).click();
  expect((await login).ok()).toBe(true);
  await expect(page.getByRole("button", { name: "Logout browser session" })).toBeVisible();
}

test("operator readiness follows sign-in, reload and sign-out in the built workbench", async ({ page }) => {
  const password = randomBytes(32).toString("base64url");
  const server = await startCandidateTestServer(password, ["studio.admin"]);
  try {
    await page.addInitScript(() => { window.localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
    const initial = page.waitForResponse(operatorStatusReply);
    await page.goto(`${server.origin}/studios/sc-neurocore/`);
    expect((await initial).status()).toBe(401);
    const readiness = page.locator(".studio-readiness");
    const unknown = readiness.getByText("not loaded", { exact: true });
    const deployment = readiness.getByText("Profile", { exact: true });
    await expect(unknown).toBeVisible();

    const admin = page.waitForResponse(operatorStatusReply);
    await signIn(page, "alice", password);
    expect((await admin).ok()).toBe(true);
    await expect(deployment).toBeVisible();

    const restored = page.waitForResponse(operatorStatusReply);
    await page.reload();
    expect((await restored).ok()).toBe(true);
    await expect(page.getByRole("button", { name: "Logout browser session" })).toBeVisible();
    await expect(deployment).toBeVisible();

    // The page loads afresh and asks for the status as well; the next person's answer is the one after it.
    const signedOut = page.waitForResponse(operatorStatusReply);
    await page.getByRole("button", { name: "Logout browser session" }).click();
    await page.getByRole("dialog", { name: "Sign out" }).getByRole("button", { name: "Close without saving" }).click();
    expect((await signedOut).status()).toBe(401);
    await expect(page.getByRole("button", { name: "Login browser session" })).toBeVisible();
    await expect(unknown).toBeVisible();

    const viewer = page.waitForResponse(operatorStatusReply);
    await signIn(page, "bob", password);
    expect((await viewer).status()).toBe(403);
    await expect(unknown).toBeVisible();
  } finally {
    await server.stop();
  }
});
