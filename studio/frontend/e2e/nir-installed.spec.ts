// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Installed Studio NIR profile acceptance

import { execFile } from "node:child_process";
import { resolve } from "node:path";
import { promisify } from "node:util";
import { expect, test } from "@playwright/test";
import { hostTime } from "../src/hostTime";

test("installed NIR profiles preserve HDF5 compilation and refuse missing runtime", { tag: "@installed-journey:nir-runtime-profiles" }, async ({ page }, testInfo) => {
  const python = process.env.SC_NEUROCORE_STUDIO_INSTALLED_PYTHON;
  if (python === undefined) throw new Error("The installed Studio interpreter must be configured.");
  const args = ["-I", resolve("e2e", "installed_nir_profiles.py"), testInfo.outputPath("nir-profiles")];
  const incomplete = process.env.SC_NEUROCORE_STUDIO_NIR_ABSENT_PYTHON;
  if (incomplete !== undefined) args.push("--without-python", incomplete);
  const { stdout } = await promisify(execFile)(python, args, { timeout: hostTime(240_000) });
  await testInfo.attach("nir-profiles.json", { body: stdout, contentType: "application/json" });

  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  const capabilities = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/studio/capabilities" && response.ok(),
  );
  await page.goto("./");
  await capabilities;
  await page.getByRole("tab", { name: "Network canvas", exact: true }).click();
  await expect(page.getByRole("button", { name: "Import NIR", exact: true })).toBeEnabled();
});
