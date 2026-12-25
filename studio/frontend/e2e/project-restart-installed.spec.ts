// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Installed project recovery after closing the browser and the desktop service

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { createInterface } from "node:readline";
import { chromium, expect, test, type Page } from "@playwright/test";
import type { SimulateResponse } from "../src/api/types";

const state = {
  sourceMode: "ode", equations: ["du/dt = 1", "dv/dt = I"], threshold: "", reset: "",
  odeParams: {}, odeInit: { u: 0, v: -1 }, dt: 0.25, duration: 5, current: 2,
  protocol: "constant", frequencyHz: 10, seed: null, trial: "replay",
};

interface Instance {
  pid: number;
  origin: string;
  projectRoot: string;
  ui: string;
}

/**
 * Open a stored revision and check the simulation and each downloaded row independently.
 * The two linear solutions are exact at every quarter millisecond.
 *
 * @param page - A new browser page with no prior project or session.
 * @param origin - The admitted service address.
 * @param name - The project to reopen at its first revision.
 * @returns The original download bytes for comparison across processes.
 */
async function exportTrace(page: Page, origin: string, name: string): Promise<Buffer> {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto(origin + "/studios/sc-neurocore/");
  await expect(page.getByRole("img", { name: /^Trace of /u }).first()).toBeVisible();
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const [response] = await Promise.all([
    page.waitForResponse(r => new URL(r.url()).pathname === "/api/simulate" && r.request().method() === "POST"
      && (r.request().postDataJSON() as { duration: number }).duration === state.duration),
    page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).press("Enter"),
  ]);
  expect(response.ok(), await response.text()).toBe(true);
  const result = await response.json() as SimulateResponse;
  expect(result).toMatchObject({ n_steps: 20, dt: 0.25 });
  await expect(page.getByRole("img", { name: /^Trace of .* over 5 ms \(20 steps/u }).first()).toBeVisible();
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "CSV", exact: true }).click(),
  ]);
  const bytes = await readFile(await download.path());
  const [header, ...rows] = bytes.toString("utf8").trimEnd().split(/\r?\n/u);
  const columns = (header ?? "").split(",");
  expect([...columns].sort()).toEqual(["current", "time", "u", "v"]);
  expect(rows).toHaveLength(20);
  for (const [index, row] of rows.entries()) {
    const time = (index + 1) / 4;
    const expected: Record<string, number> = { time, current: 2, u: time, v: 2 * time - 1 };
    const fields = row.split(",");
    expect(fields.every(value => value.trim().length > 0)).toBe(true);
    expect(fields.map(Number)).toEqual(columns.map(key => expected[key]));
    expect(result.raw?.states?.u?.[index]).toBe(time);
    expect(result.raw?.states?.v?.[index]).toBe(expected.v);
  }
  return bytes;
}

/**
 * Run one side of the restart in a separate browser and an isolated desktop installation profile.
 *
 * @param python - Interpreter of the installed distribution.
 * @param root - Desktop profile retained across both starts.
 * @param save - Whether to prepare and save the project in this process.
 * @returns The desktop identity and downloaded trace.
 */
async function visit(python: string, root: string, save: boolean): Promise<{ instance: Instance; csv: Buffer }> {
  const child = spawn(python, ["-I", resolve("e2e/installed_project_server.py"), root], {
    stdio: ["pipe", "pipe", "inherit"],
  });
  const closed = once(child, "close");
  let trace: { instance: Instance; csv: Buffer };
  let status: unknown;
  try {
    const lines = createInterface({ input: child.stdout });
    const announcement = await lines[Symbol.asyncIterator]().next();
    if (announcement.done) throw new Error("No desktop instance was admitted.");
    const instance = JSON.parse(announcement.value) as Instance;
    const browser = await chromium.launch({ executablePath: process.env.SC_NEUROCORE_STUDIO_BROWSER_EXECUTABLE });
    try {
      const page = await browser.newPage({ viewport: { width: 1560, height: 1050 } });
      const errors: string[] = [];
      page.on("pageerror", error => errors.push(error.message));
      if (save) {
        const prepared = await page.request.post(instance.origin + "/api/project/save", {
          headers: { Origin: instance.origin, "Sec-Fetch-Site": "none" }, data: { name: "source", state },
        });
        expect(prepared.ok(), await prepared.text()).toBe(true);
      }
      const csv = await exportTrace(page, instance.origin, save ? "source" : "persisted");
      if (save) {
        await page.getByLabel("Save project", { exact: true }).click();
        const dialog = page.getByRole("dialog", { name: "Save project" });
        await dialog.getByLabel("Project name").fill("persisted");
        const [saved] = await Promise.all([
          page.waitForResponse(r => new URL(r.url()).pathname === "/api/project/save"),
          dialog.getByRole("button", { name: "Save", exact: true }).click(),
        ]);
        expect(saved.ok(), await saved.text()).toBe(true);
        expect(saved.request().postDataJSON()).toMatchObject({ name: "persisted", state: {
          equations: state.equations, odeInit: state.odeInit, current: 2, dt: 0.25, duration: 5,
        } });
      }
      expect(errors).toEqual([]);
      trace = { instance, csv };
    } finally {
      await browser.close();
    }
  } finally {
    child.stdin.end();
    status = await closed;
  }
  expect(status).toEqual([0, null]);
  return trace;
}

test("a saved project reproduces every CSV sample after browser and service restart",
  { tag: "@installed-journey:project-restart" }, async ({ browserName }, testInfo) => {
    expect(browserName).toBe("chromium");
    const python = process.env.SC_NEUROCORE_STUDIO_INSTALLED_PYTHON;
    if (python === undefined) throw new Error("The installed Studio interpreter must be configured.");
    const root = testInfo.outputPath("desktop");
    const first = await visit(python, root, true);
    const second = await visit(python, root, false);
    expect(second.instance.pid).not.toBe(first.instance.pid);
    expect(second.instance).toEqual({ ...first.instance, pid: second.instance.pid });
    expect(second.csv.equals(first.csv)).toBe(true);
    await testInfo.attach("project-restart.json", {
      contentType: "application/json",
      body: JSON.stringify({
        backendPids: [first.instance.pid, second.instance.pid],
        interfaceSha256: second.instance.ui,
        csvSha256: createHash("sha256").update(second.csv).digest("hex"),
      }),
    });
  });
