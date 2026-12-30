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
import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { createInterface } from "node:readline";
import { chromium, expect, test, type Locator, type Page } from "@playwright/test";
import type { SimulateResponse, TrainingJobStatus, TrainingJobSummary } from "../src/api/types";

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
 * Start a fresh browser and service over one installed profile, then close and reap both.
 *
 * @param python - Interpreter of the installed distribution.
 * @param root - Profile that persists across restarts.
 * @param exercise - Actions on the visible page and the service that owns it.
 * @returns The observations from this visit.
 */
async function inDesktop<T>(
  python: string, root: string, exercise: (page: Page, instance: Instance) => Promise<T>,
): Promise<T> {
  const child = spawn(python, ["-I", resolve("e2e/installed_project_server.py"), root], {
    stdio: ["pipe", "pipe", "inherit"],
  });
  const closed = once(child, "close");
  let observed: T;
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
      observed = await exercise(page, instance);
      expect(errors).toEqual([]);
    } finally {
      await browser.close();
    }
  } finally {
    child.stdin.end();
    status = await closed;
  }
  expect(status).toEqual([0, null]);
  return observed;
}

/**
 * Save or reopen the project in the installed workbench.
 *
 * @param python - Interpreter of the installed distribution.
 * @param root - Desktop profile retained across both starts.
 * @param save - Whether to prepare and save the project in this process.
 * @returns The desktop identity and downloaded trace.
 */
async function visit(python: string, root: string, save: boolean): Promise<{ instance: Instance; csv: Buffer }> {
  return inDesktop(python, root, async (page, instance) => {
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
    return { instance, csv };
  });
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

/**
 * Open the installed monitor on the desktop service that owns this profile.
 *
 * @param page - A fresh browser page.
 * @param origin - Origin of this desktop process.
 */
async function openMonitor(page: Page, origin: string): Promise<void> {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto(origin + "/studios/sc-neurocore/");
  const jobs = page.waitForResponse(reply => new URL(reply.url()).pathname === "/api/training/jobs");
  await page.getByRole("tab", { name: "Training", exact: true }).click();
  expect((await jobs).ok()).toBe(true);
}

/**
 * Wait to send a monitor request until the operator has taken a second action.
 * The browser then sends the original request and receives the service's own reply.
 *
 * @param page - The browser that is reopening the run.
 * @param path - The exact endpoint whose request should wait.
 * @returns The function that lets the request leave.
 */
async function holdRead(page: Page, path: string): Promise<() => void> {
  let release!: () => void;
  const ready = new Promise<void>(resolve => { release = resolve; });
  await page.route("**" + path, async route => {
    await ready;
    await route.continue();
  });
  return release;
}

/**
 * Open an incomplete checkpoint from disk while the selected run is loading.
 *
 * @param page - The installed monitor.
 * @param path - The local JSON file to open through its chooser.
 * @returns The notice that belongs to the rejected file.
 */
async function rejectCheckpoint(page: Page, path: string): Promise<Locator> {
  await writeFile(path, "[]\n");
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Import checkpoint", exact: true }).click();
  await (await chooser).setFiles(path);
  const rejection = page.getByRole("alert").filter({ hasText: "Training checkpoint must be a JSON object." });
  await expect(rejection).toBeVisible();
  return rejection;
}

/**
 * Check both the selected inventory and what this installation can actually serve.
 *
 * @param page - The installed monitor.
 * @param origin - Address of the current service process.
 * @param id - The failed run, which could not start the trainer.
 */
async function expectNoRegisteredFiles(page: Page, origin: string, id: string): Promise<void> {
  const files = page.getByText("Registered files", { exact: true }).locator("..");
  await expect(files.getByText("none registered", { exact: true })).toBeVisible();
  await expect(files).not.toContainText("training/");
  const response = await page.request.get(origin + "/api/training/jobs");
  expect(response.ok()).toBe(true);
  const runs = await response.json() as TrainingJobSummary[];
  expect(runs.filter((run) => run.job_id === id)).toMatchObject([{ status: "failed", artifacts: [] }]);
  for (const name of ["training/status.json", "training/evidence.json"]) {
    const file = await page.request.get(`${origin}/api/studio/jobs/${id}/artifacts/${name}`);
    expect(file.status(), name).toBe(404);
  }
}

test("the base installation explains the same failed run after the service restarts, even before replay",
  { tag: "@installed-journey:training-failure-reopen" }, async ({ browserName }, testInfo) => {
    expect(browserName).toBe("chromium");
    const python = process.env.SC_NEUROCORE_STUDIO_INSTALLED_PYTHON;
    if (python === undefined) throw new Error("The installed Studio interpreter must be configured.");
    const root = testInfo.outputPath("training");
    const first = await inDesktop(python, root, async (page, instance) => {
      await openMonitor(page, instance.origin);
      await page.getByLabel("Epochs", { exact: true }).fill("1");
      const admission = page.waitForResponse(reply =>
        new URL(reply.url()).pathname === "/api/training/start" && reply.request().method() === "POST");
      await page.getByRole("tabpanel").getByRole("button", { name: "Train", exact: true }).click();
      const answer = await admission;
      expect(answer.ok(), await answer.text()).toBe(true);
      const { job_id: id } = await answer.json() as { job_id: string };
      expect(id).toMatch(/^sj_[a-f0-9]{16}$/u);
      await expect(page.getByLabel("Retained run", { exact: true })).toHaveValue(id);
      await expect(page.getByRole("status").filter({ hasText: "Training failed" })).toBeVisible();
      // A worker can report its error before the service records the terminal status.
      const read = async (): Promise<TrainingJobStatus> => {
        const status = await page.request.get(instance.origin + "/api/training/status/" + id);
        expect(status.ok()).toBe(true);
        return await status.json() as TrainingJobStatus;
      };
      await expect.poll(read).toMatchObject({ job_id: id, status: "failed", artifacts: [] });
      await expectNoRegisteredFiles(page, instance.origin, id);
      const reason = (await read()).error;
      if (!reason) throw new Error("The failed training run gave no reason.");
      expect(reason).toContain("PyTorch");
      expect(reason).toContain("pip install sc-neurocore[");
      await expect(page.getByRole("alert").filter({ hasText: reason })).toHaveText(reason + " Dismiss");
      return { instance, id, reason };
    });

    const second = await inDesktop(python, root, async (page, instance) => {
      const { id, reason } = first;
      const endpoint = "/api/training/status/" + id;
      // The catalogue may still be opening when the user selects a checkpoint.
      const sendCatalogue = await holdRead(page, "/api/models");
      const sendStatus = await holdRead(page, endpoint);
      const sendReplay = await holdRead(page, "/api/training/stream/" + id);
      const message = page.getByRole("alert").filter({ hasText: reason });
      let rejection: Locator;
      let replay: Promise<unknown>;
      try {
        await Promise.all([
          page.waitForRequest(request => new URL(request.url()).pathname === endpoint),
          page.waitForRequest(request => new URL(request.url()).pathname === "/api/models"),
          openMonitor(page, instance.origin),
        ]);
        rejection = await rejectCheckpoint(page, testInfo.outputPath("wrong-checkpoint.json"));
        const status = page.waitForResponse(reply => new URL(reply.url()).pathname === endpoint);
        sendStatus();
        const stored = await status;
        expect(stored.ok()).toBe(true);
        expect(await stored.json()).toMatchObject({ job_id: id, status: "failed", error: reason, artifacts: [] });
        await expectNoRegisteredFiles(page, instance.origin, id);
        await expect(page.getByLabel("Retained run", { exact: true })).toHaveValue(id);
        await expect(message).toHaveText(reason + " Dismiss");
        await expect(rejection).toBeVisible();
        await message.getByRole("button", { name: "Dismiss" }).click();
        await expect(message).toHaveCount(0);
        await expect(rejection).toBeVisible();
        // Loading the first model starts a simulation. Neither action owns this refusal.
        const openingRun = page.waitForResponse(reply => new URL(reply.url()).pathname === "/api/models/simulate");
        sendCatalogue();
        expect((await openingRun).ok()).toBe(true);
        await expect(rejection).toBeVisible();
        await expect(message).toHaveCount(0);
        replay = Promise.all([
          page.waitForResponse(reply => new URL(reply.url()).pathname === "/api/training/stream/" + id && reply.ok()),
          page.waitForResponse(reply => new URL(reply.url()).pathname === "/api/training/jobs" && reply.ok()),
        ]);
      } finally {
        sendCatalogue();
        sendStatus();
        sendReplay();
      }
      await replay;
      await expect(message).toHaveCount(0);
      const refreshed = page.waitForResponse(reply => new URL(reply.url()).pathname === "/api/training/jobs");
      await page.getByRole("button", { name: "Refresh runs", exact: true }).click();
      expect((await refreshed).ok()).toBe(true);
      await expectNoRegisteredFiles(page, instance.origin, id);
      await expect(page.getByLabel("Retained run", { exact: true })).toHaveValue(id);
      await expect(message).toHaveCount(0);
      await expect(rejection).toBeVisible();
      await rejection.getByRole("button", { name: "Dismiss" }).click();
      await expect(rejection).toHaveCount(0);
      return instance;
    });
    expect(second.pid).not.toBe(first.instance.pid);
    expect(second).toEqual({ ...first.instance, pid: second.pid });
    await testInfo.attach("training-reopen.json", {
      contentType: "application/json",
      body: JSON.stringify({ job: first.id, reason: first.reason, processes: [first.instance.pid, second.pid] }),
    });
  });
