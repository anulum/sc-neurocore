// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Browser downloads of compiler replay commands

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { expect, type Locator, type Page } from "@playwright/test";
import type { StudioEvidenceBundleResponse } from "../src/api/types";

/**
 * Export a compilation and read its digest-checked browser download.
 *
 * @param page - The Studio workbench serving the compilation.
 * @param action - The evidence export control in the inspector or workbench.
 * @param openBundle - The control to reveal the downloads when exported from a card.
 * @returns The bundle and the command saved to disk by the browser.
 */
export async function readCompileReplay(page: Page, action: Locator, openBundle?: Locator) {
  const [response] = await Promise.all([
    page.waitForResponse((value) => new URL(value.url()).pathname === "/api/studio/evidence/bundle"),
    action.click(),
  ]);
  expect(response.ok(), await response.text()).toBe(true);
  const bundle = await response.json() as StudioEvidenceBundleResponse;
  const path = "evidence/command-replay.json";
  const artifact = bundle.artifacts.find(({ relative_path }) => relative_path === path);
  expect(artifact).toBeDefined();
  await openBundle?.click();
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: `Download compile evidence artefact ${path}`, exact: true }).click(),
  ]);
  const content = readFileSync(await download.path());
  expect(createHash("sha256").update(content).digest("hex")).toBe(artifact?.sha256);
  return {
    bundle,
    command: JSON.parse(content.toString("utf8")) as { method: string; route: string; body: unknown },
  };
}
