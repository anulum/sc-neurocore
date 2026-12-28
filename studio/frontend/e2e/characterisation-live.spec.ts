// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Installed characterisation measurements and SVG acceptance

import { readFile } from "node:fs/promises";
import { expect, test, type Locator, type Page } from "@playwright/test";

import type { CharacterizeResponse } from "../src/api/types";

interface CharacterisationCase {
  model: string;
  current: number;
  dt: number;
  duration: number;
  protocol: "constant" | "sine";
  params: Record<string, number>;
  fallback: boolean;
  loseCompletion?: boolean;
  spikes: number;
  measured: number;
  zeros: number;
  onset: string;
}

const integral = {
  model: "IntegerQIFNeuron", current: 100, dt: 1, duration: 32,
  protocol: "constant", params: { a: 1 }, spikes: 16, measured: 2, zeros: 1,
  onset: "Partial, (0, 100] model units",
} as const;

const cases: [string, string, CharacterisationCase][] = [
  ["mixed streamed samples", "characterisation-stream", { ...integral, fallback: false }],
  ["results after a deliberate retry", "characterisation-delivery", { ...integral, fallback: false, loseCompletion: true }],
  ["mixed HTTP fallback samples", "characterisation-fallback", { ...integral, fallback: true }],
  ["measured integral samples", "characterisation-integral", {
    ...integral, current: 19, spikes: 4, measured: 20, zeros: 3, fallback: false,
    onset: "(6, 9] model units, grid step 3",
  }],
  ["selected sine drive over HTTP", "characterisation-sine", {
    model: "Izhikevich2007Neuron", current: 500, dt: 0.1, duration: 80,
    protocol: "sine", params: {}, spikes: 3, fallback: true,
    measured: 20, zeros: 2, onset: "",
  }],
];

/**
 * Read SVG bytes delivered by the real browser download.
 *
 * @param page - Installed Studio page.
 * @param trigger - Its SVG export button.
 * @returns The downloaded name and text.
 */
async function downloadSvg(page: Page, trigger: Locator): Promise<{ name: string; text: string }> {
  const [download] = await Promise.all([page.waitForEvent("download"), trigger.click()]);
  const path = await download.path();
  return { name: download.suggestedFilename(), text: await readFile(path, "utf-8") };
}

/**
 * Inspect the downloaded chart in the same browser that displayed it.
 *
 * @param page - Installed Studio page.
 * @param svg - Downloaded SVG source.
 * @returns Measurements and labels read from the SVG and its embedded metadata.
 */
async function readChart(page: Page, svg: string) {
  return page.evaluate((text) => {
    const document = new DOMParser().parseFromString(text, "image/svg+xml");
    const metadata = JSON.parse(document.querySelector("metadata")?.textContent ?? "null") as {
      samples: { status: string; rate: number | null; reason: string | null }[];
      base_run: NonNullable<CharacterizeResponse["base_run"]>;
    };
    return {
      ...metadata,
      axes: [...document.querySelectorAll("text")].map((node) => node.textContent),
      measured: document.querySelectorAll('circle[data-sample-status="measured"]').length,
      refused: document.querySelectorAll('path[data-sample-status="refused"]').length,
    };
  }, svg);
}

/**
 * Open a saved model and check the baseline simulation before characterising it.
 *
 * @param page - The installed Studio page.
 * @param baseURL - The base URL of this installed server.
 * @param title - The test title used to distinguish projects.
 * @param experiment - The saved settings and expected baseline.
 */
async function openExperiment(page: Page, baseURL: string | undefined, title: string, experiment: CharacterisationCase): Promise<void> {
  const origin = new URL(baseURL ?? "").origin;
  const project = `characterisation-${title.replaceAll(" ", "-")}-${Date.now()}`;
  await page.addInitScript(() => {
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  const saved = await page.request.post(origin + "/api/project/save", {
    headers: { "Sec-Fetch-Site": "none", Origin: origin },
    data: { name: project, state: {
      sourceMode: "model", selectedModelName: experiment.model, modelParams: experiment.params,
      current: experiment.current, dt: experiment.dt, duration: experiment.duration,
      protocol: experiment.protocol, frequencyHz: 10, trial: "replay",
    } },
  });
  expect(saved.ok()).toBe(true);
  await page.goto("./");
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const [baseline] = await Promise.all([
    page.waitForResponse((response) => {
      if (new URL(response.url()).pathname !== "/api/models/simulate") return false;
      const sent = response.request().postDataJSON() as { name?: string; model_name?: string; current: number };
      return (sent.name ?? sent.model_name) === experiment.model && sent.current === experiment.current;
    }),
    page.getByRole("button", { name: "Open project " + project + " r1", exact: true }).click(),
  ]);
  expect(baseline.ok()).toBe(true);
  expect((await baseline.json() as { spike_count: number }).spike_count).toBe(experiment.spikes);
}

/**
 * Record attempts even when there is no response.
 *
 * @param page - The installed Studio page.
 * @returns The bodies of HTTP characterisation requests in order.
 */
function characterisationPosts(page: Page): string[] {
  const requests: string[] = [];
  page.on("request", (request) => {
    if (request.method() === "POST" && new URL(request.url()).pathname === "/api/characterize") {
      requests.push(request.postData() ?? "");
    }
  });
  return requests;
}

for (const [title, journey, experiment] of cases) {
  test("characterisation keeps " + title, { tag: `@installed-journey:${journey}` }, async ({ page, baseURL }, testInfo) => {
    const commands: string[] = [];
    const requests = characterisationPosts(page);
    let fallbackCount = 0;
    page.on("response", (response) => {
      if (new URL(response.url()).pathname === "/api/characterize") fallbackCount++;
    });
    if (experiment.fallback) {
      await page.routeWebSocket("**/ws/progress", async (socket) => {
        socket.onMessage((data) => { commands.push(data.toString()); });
        await socket.close({ code: 1011, reason: "Test forces the HTTP fallback" });
      });
    }
    let withheld = 0;
    if (experiment.loseCompletion) {
      await page.routeWebSocket("**/ws/progress", (socket) => {
        const upstream = socket.connectToServer();
        socket.onMessage((data) => { commands.push(data.toString()); upstream.send(data); });
        upstream.onMessage((data) => {
          const frame = JSON.parse(data.toString()) as { type: string };
          if (frame.type === "complete" && withheld === 0) {
            withheld++;
            void socket.close({ code: 1011, reason: "Completed result lost in transit" });
            void upstream.close();
          } else socket.send(data);
        });
      });
    } else if (!experiment.fallback) {
      page.on("websocket", (socket) => {
        if (new URL(socket.url()).pathname !== "/ws/progress") return;
        socket.on("framesent", ({ payload }) => { commands.push(payload.toString()); });
      });
    }
    await openExperiment(page, baseURL, testInfo.title, experiment);
    const svgButton = page.getByRole("group", { name: "Import and export" }).getByRole("button", { name: "SVG", exact: true });
    await page.getByRole("tab", { name: "Trace", exact: true }).click();
    const trace = await downloadSvg(page, svgButton);
    const characterize = page.getByRole("banner").getByRole("button", { name: "Characterize", exact: true });
    await characterize.click();
    if (experiment.loseCompletion) {
      await expect(page.getByRole("alert").filter({ hasText: "Progress connection lost after submission" })).toBeVisible();
      expect(withheld).toBe(1);
      expect(commands).toHaveLength(1);
      expect(requests).toHaveLength(0);
      expect(fallbackCount).toBe(0);
      await expect(page.locator('canvas[aria-label*="currents measured"]')).toHaveCount(0);
      await characterize.click();
    }
    const canvas = page.locator('canvas[role="img"]');
    await expect(canvas).toHaveAttribute("aria-label", new RegExp(`${experiment.measured} of 20 currents measured`));
    expect(fallbackCount).toBe(experiment.fallback ? 1 : 0);
    if (experiment.loseCompletion) expect(commands).toHaveLength(2);
    if (experiment.onset !== "") {
      expect(await canvas.getAttribute("aria-label")).toContain(experiment.onset);
    }
    await page.getByRole("button", { name: "Data table", exact: true }).click();
    const table = page.getByRole("table").last();
    await expect(table).toContainText("0 Hz · measured");
    if (experiment.measured < 20) await expect(table).toContainText("refused");
    const chart = await downloadSvg(page, svgButton);
    expect(chart.name).toBe("characterisation.svg");
    expect(chart.text).not.toBe(trace.text);
    const decoded = await readChart(page, chart.text);
    expect(decoded.axes).toContain("Current (model units)");
    expect(decoded.measured).toBe(experiment.measured);
    expect(decoded.refused).toBe(20 - experiment.measured);
    expect(decoded.samples.filter(({ status, rate }) => status === "measured" && rate === 0)).toHaveLength(experiment.zeros);
    expect(decoded.samples.filter(({ status }) => status === "refused")
      .every(({ rate, reason }) => rate === null && typeof reason === "string")).toBe(true);
    expect(decoded.base_run.current).toBe(experiment.current);
    expect(decoded.base_run.protocol.kind).toBe(experiment.protocol);
    expect(decoded.base_run.rate_hz).toBeCloseTo(experiment.spikes * 1000 / experiment.duration);

    // Still count at export so that a second request cannot hide behind the first result.
    const config = {
      name: experiment.model, params: experiment.params, current: experiment.current,
      dt: experiment.dt, duration: experiment.duration, protocol: experiment.protocol,
      frequency_hz: 10, trial: "replay",
    };
    const command = { op: "characterize", config };
    expect(commands.map((body) => JSON.parse(body) as unknown)).toMatchObject(
      experiment.fallback ? [] : experiment.loseCompletion ? [command, command] : [command],
    );
    expect(requests.map((body) => JSON.parse(body) as unknown)).toMatchObject(experiment.fallback ? [config] : []);
  });
}

test("characterisation withdraws a late result after the current changes", {
  tag: "@installed-journey:characterisation-late-result",
}, async ({ page, baseURL }, testInfo) => {
  const requests = characterisationPosts(page);
  const commands: string[] = [];
  const completed: CharacterizeResponse[] = [];
  const delayed: (() => void)[] = [];
  let connections = 0;
  await page.routeWebSocket("**/ws/progress", (socket) => {
    const upstream = socket.connectToServer();
    const first = ++connections === 1;
    socket.onMessage((data) => { commands.push(data.toString()); upstream.send(data); });
    upstream.onMessage((data) => {
      const frame = JSON.parse(data.toString()) as { type: string; result: CharacterizeResponse };
      if (frame.type === "complete") {
        completed.push(frame.result);
        if (first) { delayed.push(() => { socket.send(data); }); return; }
      }
      socket.send(data);
    });
    // Deliver the service's own completion and close, in order, once the edit is visible.
    if (first) upstream.onClose((code, reason) => {
      delayed.push(() => { void socket.close({ code, reason }); });
    });
  });

  await openExperiment(page, baseURL, testInfo.title, { ...integral, fallback: false });
  const run = page.getByRole("banner").getByRole("button", { name: "Characterize", exact: true });
  const notice = page.getByTestId("withdrawn-run");
  const plot = page.locator('canvas[aria-label*="currents measured"]');
  // Start from the empty view, then retry from the toolbar after editing.
  await page.getByRole("tab", { name: "Characterization", exact: true }).click();
  const panel = page.getByRole("tabpanel");
  await expect(panel.getByRole("heading", { name: "No characterization yet", exact: true })).toBeVisible();
  const start = panel.getByRole("button", { name: "Characterize", exact: true });
  await start.click();
  await expect.poll(() => delayed.length).toBe(2);
  await expect(start).toBeDisabled();
  await expect(run).toBeDisabled();
  expect(completed).toMatchObject([{ base_run: { current: 100, rate_hz: 500 } }]);
  const current = page.getByTestId("slider-I");
  await current.fill("19");
  await expect(current).toHaveValue("19");
  for (const deliver of delayed) deliver();
  await expect(notice).toContainText("the settings changed during the run");
  await expect(plot).toHaveCount(0);
  expect(commands).toHaveLength(1);
  expect(requests).toHaveLength(0);

  // The edit also asks for a simulation. Wait for its new trace before the button is available again.
  await expect(page.locator("#studio-run-status")).toContainText("4 spikes");
  await expect(run).toBeEnabled();
  await run.click();
  await expect(notice).toHaveText("");
  await expect(plot).toHaveAttribute("aria-label", /20 of 20 currents measured/);
  const chart = await downloadSvg(page, page.getByRole("group", { name: "Import and export" })
    .getByRole("button", { name: "SVG", exact: true }));
  expect(chart.name).toBe("characterisation.svg");
  expect(await readChart(page, chart.text)).toMatchObject({
    base_run: { current: 19, rate_hz: 125 }, measured: 20, refused: 0,
  });
  expect(connections).toBe(2);
  expect(completed).toMatchObject([
    { base_run: { current: 100, rate_hz: 500 } },
    { base_run: { current: 19, rate_hz: 125 } },
  ]);
  expect(commands.map((body) => JSON.parse(body) as unknown)).toMatchObject([
    { op: "characterize", config: { name: integral.model, current: 100 } },
    { op: "characterize", config: { name: integral.model, current: 19 } },
  ]);
  expect(requests).toHaveLength(0);
});
