// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Synchronise replay analysis with the selected run

import { expect, type Page } from "@playwright/test";
import { parseStudioJson } from "../src/studioJson";
import { hostTime } from "../src/hostTime";

/**
 * Wait for the exact replay before requesting a second analysis on the same workbench.
 *
 * @param page - Live Studio session in replay mode.
 * @param seed - Exact recorded integer, including seeds outside the safe number range.
 * @param path - Simulation endpoint for the active source.
 */
export async function enterReplaySeed(
  page: Page, seed: number | bigint, path: "/api/models/simulate" | "/api/simulate",
): Promise<void> {
  const simulated = page.waitForResponse((response) => {
    if (new URL(response.url()).pathname !== path || response.request().method() !== "POST") return false;
    const config = parseStudioJson(response.request().postData() ?? "") as { trial: string; seed?: number | bigint };
    return config.trial === "replay" && config.seed === seed;
  }, { timeout: hostTime(120_000) });
  await page.getByRole("textbox", { name: "seed", exact: true }).fill(String(seed));
  const response = await simulated;
  expect(response.ok(), await response.text()).toBe(true);
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
}
