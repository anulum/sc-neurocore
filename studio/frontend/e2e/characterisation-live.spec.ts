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

for (const [title, journey, experiment] of cases) {
  test("characterisation keeps " + title, { tag: `@installed-journey:${journey}` }, async ({ page, baseURL }, testInfo) => {
    const origin = new URL(baseURL ?? "").origin;
    const project = `characterisation-${testInfo.title.replaceAll(" ", "-")}-${Date.now()}`;
    let fallbackCount = 0;
    page.on("response", (response) => {
      if (new URL(response.url()).pathname === "/api/characterize") fallbackCount++;
    });
    if (experiment.fallback) {
      await page.routeWebSocket("**/ws/progress", async (socket) => {
        await socket.close({ code: 1011, reason: "Test forces the HTTP fallback" });
      });
    }
    let submissions = 0;
    let withheld = 0;
    if (experiment.loseCompletion) {
      await page.routeWebSocket("**/ws/progress", (socket) => {
        const upstream = socket.connectToServer();
        socket.onMessage((data) => { submissions++; upstream.send(data); });
        upstream.onMessage((data) => {
          const frame = JSON.parse(data.toString()) as { type: string };
          if (frame.type === "complete" && withheld === 0) {
            withheld++;
            void socket.close({ code: 1011, reason: "Completed result lost in transit" });
            void upstream.close();
          } else socket.send(data);
        });
      });
    }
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
      page.getByRole("button", { name: "Open project " + project + " revision 1", exact: true }).click(),
    ]);
    expect(baseline.ok()).toBe(true);
    expect((await baseline.json() as { spike_count: number }).spike_count).toBe(experiment.spikes);

    const svgButton = page.getByRole("group", { name: "Import and export" }).getByRole("button", { name: "SVG", exact: true });
    await page.getByRole("tab", { name: "Trace", exact: true }).click();
    const trace = await downloadSvg(page, svgButton);
    const characterize = page.getByRole("banner").getByRole("button", { name: "Characterize", exact: true });
    await characterize.click();
    if (experiment.loseCompletion) {
      await expect(page.getByRole("alert").filter({ hasText: "Progress connection lost after submission" })).toBeVisible();
      expect(withheld).toBe(1);
      expect(submissions).toBe(1);
      expect(fallbackCount).toBe(0);
      await expect(page.locator('canvas[aria-label*="currents measured"]')).toHaveCount(0);
      await characterize.click();
    }
    const canvas = page.locator('canvas[role="img"]');
    await expect(canvas).toHaveAttribute("aria-label", new RegExp(`${experiment.measured} of 20 currents measured`));
    expect(fallbackCount).toBe(experiment.fallback ? 1 : 0);
    if (experiment.loseCompletion) expect(submissions).toBe(2);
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
    const decoded = await page.evaluate((text) => {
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
    }, chart.text);
    expect(decoded.axes).toContain("Current (model units)");
    expect(decoded.measured).toBe(experiment.measured);
    expect(decoded.refused).toBe(20 - experiment.measured);
    expect(decoded.samples.filter(({ status, rate }) => status === "measured" && rate === 0)).toHaveLength(experiment.zeros);
    expect(decoded.samples.filter(({ status }) => status === "refused")
      .every(({ rate, reason }) => rate === null && typeof reason === "string")).toBe(true);
    expect(decoded.base_run.protocol.kind).toBe(experiment.protocol);
    expect(decoded.base_run.rate_hz).toBeCloseTo(experiment.spikes * 1000 / experiment.duration);
  });
}
