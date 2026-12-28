// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a model's reference page in the three states a reader can meet

/**
 * The section "Reference documentation" of a model: the page, no page for this model, and no pages at all.
 *
 * The last two states depend on the pages that an installation carries. A second service runs from a copy of the
 * package outside the checkout. It has no pages at first, then those of one other model, and the browser's
 * question is handed to it.
 */

import { spawn, type ChildProcess } from "node:child_process";
import { cp, mkdir, mkdtemp, rm } from "node:fs/promises";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { basename, join, resolve } from "node:path";

import { expect, test, type Page } from "@playwright/test";
import { serviceJobSeconds } from "../src/hostTime";

const REPOSITORY = resolve(import.meta.dirname, "../../..");

/**
 * Ask the system for a port that nothing uses.
 *
 * @returns The port.
 */
async function freePort(): Promise<number> {
  const probe = createServer();
  await new Promise<void>((accept, reject) => { probe.once("error", reject); probe.listen(0, "127.0.0.1", accept); });
  const address = probe.address();
  await new Promise<void>((accept) => { probe.close(() => { accept(); }); });
  if (address === null || typeof address === "string") throw new Error("The system gave no port.");
  return address.port;
}

/**
 * Run the service from a copy of the package that has no reference pages beside it.
 *
 * @returns Where it answers, how to give it one page, and how to end it with everything it left.
 */
async function serviceWithoutPages(): Promise<{ origin: string; carry: (page: string) => Promise<void>; stop: () => Promise<void> }> {
  const root = await mkdtemp(join(tmpdir(), "sc-neurocore-without-pages-"));
  await cp(join(REPOSITORY, "src/sc_neurocore"), join(root, "src/sc_neurocore"), {
    recursive: true, filter: (source) => basename(source) !== "__pycache__",
  });
  const port = await freePort(), origin = `http://127.0.0.1:${String(port)}`;
  const service: ChildProcess = spawn("python", ["-m", "uvicorn", "sc_neurocore.studio.app:create_app", "--factory",
    "--host", "127.0.0.1", "--port", String(port), "--log-level", "warning"], {
    cwd: root, stdio: "ignore",
    env: {
      ...process.env, PYTHONPATH: join(root, "src"), PYTHONDONTWRITEBYTECODE: "1", SC_NEUROCORE_STUDIO_PROJECT_ROOT: join(root, "projects"),
      SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS: String(serviceJobSeconds()),
    },
  });
  const ended = new Promise<void>((accept) => { service.once("exit", () => { accept(); }); });
  const carry = async (page: string): Promise<void> => {
    await mkdir(join(root, "docs/api/models"), { recursive: true });
    await cp(join(REPOSITORY, "docs/api/models", page), join(root, "docs/api/models", page));
  };
  const stop = async (): Promise<void> => { service.kill("SIGTERM"); await ended; await rm(root, { recursive: true }); };
  try {
    await expect.poll(() => fetch(`${origin}/api/health`).then((answer) => answer.status, () => 0)).toBe(200);
  } catch (failure) { await stop(); throw failure; }
  return { origin, carry, stop };
}

/**
 * Choose a catalogue model.
 *
 * @param page - The Studio.
 * @param name - The model.
 */
async function choose(page: Page, name: string): Promise<void> {
  await page.getByPlaceholder("Search models...").fill(name);
  const contract = page.getByTestId(`model-contract-${name}`);
  await expect(contract).toBeVisible();
  await contract.locator("..").click();
}

test("a model's reference page is shown, or the reader learns why there is none", async ({ page, request }) => {
  await page.addInitScript(() => { window.localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  await expect(page.getByText(/^\d+\/[1-9]\d* models$/)).toBeVisible();
  const section = page.getByRole("button", { name: "Reference documentation", exact: true });
  const shown = page.getByRole("region", { name: "Reference documentation of AdExNeuron" });
  const missing = page.getByText("No reference page for this model yet.");
  const failed = page.getByRole("alert").filter({ hasText: "The reference page could not be loaded." });

  await choose(page, "AdExNeuron");
  await section.click();
  const { markdown } = await (await request.get("/api/models/AdExNeuron/doc")).json() as { markdown: string };
  expect(markdown.length).toBeGreaterThan(200);
  await expect(shown).toHaveText(markdown, { useInnerText: false });

  const bare = await serviceWithoutPages();
  try {
    await page.route("**/api/models/AdExNeuron/doc", async (route) => {
      await route.fulfill({ response: await route.fetch({ url: `${bare.origin}/api/models/AdExNeuron/doc` }) });
    });
    // The section asks again when it is opened again.
    await section.click();
    const none = page.waitForResponse("**/api/models/AdExNeuron/doc");
    await section.click();
    expect((await none).status()).toBe(503);
    await expect(failed).toContainText("no model reference pages are installed");
    await expect(missing).toHaveCount(0);

    await bare.carry("lapicque.md");
    await section.click();
    const other = page.waitForResponse("**/api/models/AdExNeuron/doc");
    await section.click();
    expect((await other).status()).toBe(404);
    await expect(missing).toBeVisible();
    await expect(failed).toHaveCount(0);
  } finally { await page.unroute("**/api/models/AdExNeuron/doc"); await bare.stop(); }

  await section.click();
  await section.click();
  await expect(shown).toBeVisible();
  await expect(missing).toHaveCount(0);
});
