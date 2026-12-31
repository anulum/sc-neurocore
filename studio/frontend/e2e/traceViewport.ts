// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Trace measurements in a workbench that changes size

import { expect, type Locator, type Page } from "@playwright/test";
import type { SimulateResponse } from "../src/api/types";
import { parseStudioJson } from "../src/studioJson";

/**
 * Return the rendered size and whether the curve is actually on the canvas.
 *
 * @param plot - The live canvas, including when its holder is hidden.
 * @returns CSS dimensions and the presence of the blue voltage trace.
 */
async function drawing(plot: Locator) {
  return plot.evaluate((canvas: HTMLCanvasElement) => {
    const { width, height } = canvas.getBoundingClientRect();
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("No trace context");
    const painted = canvas.width > 0 && canvas.height > 0 &&
      ctx.getImageData(0, 0, canvas.width, canvas.height).data.some((red, index, pixels) =>
        index % 4 === 0 && (pixels[index + 2] ?? 0) - red > 80);
    return { width, height, painted };
  });
}
/**
 * Locate the trace and remember its real layout and the point to compare after each change.
 *
 * @param page - Workbench with a displayed trace.
 * @returns The controls and measurements for this particular layout.
 */
async function viewport(page: Page) {
  const plot = page.getByRole("tabpanel").locator("canvas");
  const reading = page.getByText(/^t=.* step=\d+ /);
  const box = await plot.boundingBox();
  if (box === null) throw new Error("No trace on the page");
  const panel = plot.locator("..");
  const original = await panel.evaluate(node => node.style.cssText);
  const x = box.x + 60, y = box.y + 40;
  const cursor = box.x + 52 + Math.floor((box.width - 64) * 0.7);

  /** Let layout and its resize observer finish before using a new coordinate system. */
  const layout = async () => {
    await page.evaluate(() => new Promise<void>(resolve => {
      requestAnimationFrame(() => { requestAnimationFrame(() => { resolve(); }); });
    }));
  };
  /** Read the same sample location every time, from a fresh pointer move. */
  const sample = async () => {
    await page.mouse.move(cursor - 1, y);
    await page.mouse.move(cursor, y);
    await layout();
    await expect(reading).toBeVisible();
    return reading.innerText();
  };
  /** Restore the actual flex layout, including its original overflow rule. */
  const restore = async () => {
    await panel.evaluate((node, css) => { node.style.cssText = css; }, original);
    await layout();
    await expect.poll(() => drawing(plot)).toEqual({ width: box.width, height: box.height, painted: true });
  };
  return { page, plot, panel, reading, x, y, layout, sample, restore };
}

type Viewport = Awaited<ReturnType<typeof viewport>>;

/**
 * A pending drag ends at a resize. Interacting with the blank panel keeps the same sample.
 *
 * @param view - The live plot and its original size.
 * @param zoomed - Reading taken after the first zoom.
 */
async function checkCollapsed(view: Viewport, zoomed: string): Promise<void> {
  const { page, plot, panel, reading, x, y, layout, sample, restore } = view;
  // Lose the panel with a pan still pending. The first movement after it returns must be a reading.
  await page.mouse.down();
  await panel.evaluate(node => { node.style.display = "none"; });
  await layout();
  await expect(reading).toHaveCount(0);
  expect(await drawing(plot)).toEqual({ width: 0, height: 0, painted: false });
  await restore();
  expect(await sample()).toBe(zoomed);
  await page.mouse.up();

  for (const [width, height, gesture] of [
    [96, 92, "wheel"], [99, 400, "drag"], [400, 99, "reset"], [0, 300, "none"],
    [400, 0, "none"], [400, 100, "wheel"], [100, 100, "reset"],
  ] as const) {
    await panel.evaluate((node, size) => {
      node.style.flex = "none";
      node.style.width = String(size.width) + "px";
      node.style.height = String(size.height) + "px";
    }, { width, height });
    await layout();
    await expect(reading).toHaveCount(0);
    const collapsed = await drawing(plot);
    if (gesture !== "none") {
      await page.mouse.move(x, y);
      if (gesture === "wheel") await page.mouse.wheel(0, -100);
      if (gesture === "drag") {
        await page.mouse.down();
        await page.mouse.move(x + 12, y);
        await page.mouse.up();
      }
      if (gesture === "reset") await page.mouse.dblclick(x, y);
      await page.mouse.move(x + 5, y);
      await layout();
    }
    const labels = await reading.allTextContents();
    await restore();
    expect({ width, height, collapsed, labels, sample: await sample() }, gesture).toEqual({
      width, height, collapsed: { width, height, painted: false }, labels: [], sample: zoomed,
    });
  }
}

/**
 * Check that the host scrolls only when the plot cannot use the wheel.
 *
 * @param view - A zoomed trace.
 * @param zoomed - Reading before the change of layout.
 */
async function checkScrolling(view: Viewport, zoomed: string): Promise<void> {
  const { page, plot, panel, reading, x, y, layout, sample, restore } = view;
  // A wheel over an unusable plot scrolls its host. Give the real holder some overflow.
  const style = await page.addStyleTag({ content: `
    div:has(> canvas[role="img"])::after { content: ""; display: block; height: 800px; }
  ` });
  await panel.evaluate(node => { node.style.cssText += ";flex:none;width:400px;height:96px;overflow:auto"; });
  await layout();
  await page.mouse.move(x, y);
  await page.mouse.wheel(0, 70);
  await expect.poll(() => panel.evaluate(node => node.scrollTop)).toBeGreaterThan(0);
  await panel.evaluate(node => { node.scrollTop = 0; });
  await restore();
  expect(await sample()).toBe(zoomed);

  // The same scrollable holder stays still during a real zoom on its trace.
  await panel.evaluate(node => { node.style.overflow = "auto"; });
  await layout();
  expect(await panel.evaluate(node => node.scrollHeight > node.clientHeight)).toBe(true);
  await page.mouse.move(x, y);
  await page.mouse.wheel(0, 70);
  await expect(reading).toHaveCount(0);
  await layout();
  expect(await panel.evaluate(node => node.scrollTop)).toBe(0);
  await style.evaluate(node => { node.parentNode?.removeChild(node); });
  await restore();
  const expanded = await sample();
  expect(expanded).not.toBe(zoomed);

  // At the minimum width a tall panel still has room. At the minimum height it does not.
  await panel.evaluate(node => { node.style.cssText += ";flex:none;width:100px;height:450px"; });
  await layout();
  expect(await drawing(plot)).toEqual({ width: 100, height: 450, painted: true });
  await page.mouse.move(x, y);
  await expect(reading).toBeVisible();
  await page.mouse.wheel(0, -100);
  await expect(reading).toHaveCount(0);
  await restore();
  const again = await sample();
  expect(again).not.toBe(expanded);

  await page.getByRole("tab", { name: "f-I curve", exact: true }).click();
  await expect(reading).toHaveCount(0);
  await page.getByRole("tab", { name: "Trace", exact: true }).click();
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  expect(await sample()).toBe(again);
}

/**
 * Check the difference between receiving new data and drawing it.
 *
 * @param view - The chart that will display the next run.
 */
async function checkDeferredDrawing(view: Viewport): Promise<void> {
  const { page, plot, panel, layout, sample, restore } = view;
  /** Count the actual draws of new results on the browser timeline. */
  const marks = () => page.evaluate(() => performance.getEntriesByName("studio:trace-drawn", "mark").length);
  const previousMarks = await marks();
  expect(previousMarks).toBeGreaterThan(0);
  await panel.evaluate(node => { node.style.cssText += ";flex:none;width:400px;height:100px"; });
  await layout();
  const updated = page.waitForResponse(response => {
    if (new URL(response.url()).pathname !== "/api/models/simulate" || !response.ok()) return false;
    const input = response.request().postDataJSON() as Record<string, unknown>;
    return input.duration === 120;
  });
  await page.getByTestId("slider-T (ms)").fill("120");
  const result = parseStudioJson(await (await updated).text()) as SimulateResponse;
  expect(result.n_steps).toBe(Math.round(120 / result.dt));
  await expect(plot).toHaveAccessibleName(new RegExp(String(result.n_steps) + " steps"));
  const data = page.getByRole("button", { name: "Data table", exact: true });
  await data.click();
  const table = page.getByRole("table", { name: new RegExp("^Trace data: " + String(result.n_steps) + " steps") });
  await expect(table).toBeVisible();
  const row = table.getByRole("row").filter({ has: page.getByRole("rowheader", { name: "v", exact: true }) });
  await expect(row.getByRole("cell").first()).toHaveText(String(result.time.length));
  await data.click();
  expect(await drawing(plot)).toEqual({ width: 400, height: 100, painted: false });
  expect(await marks()).toBe(previousMarks);
  await restore();
  await expect.poll(marks).toBe(previousMarks + 1);
  await sample();
  expect(await marks()).toBe(previousMarks + 1);
}

/**
 * Exercise a real zoom, a lost viewport and its recovery within the same run.
 *
 * @param page - The running workbench with the just-tested spike raster.
 */
export async function checkTraceViewport(page: Page): Promise<void> {
  const view = await viewport(page);
  const { x, y, reading, sample } = view;
  await page.mouse.dblclick(x, y);
  const full = await sample();
  await page.mouse.move(x, y);
  await page.mouse.wheel(0, -110);
  await expect(reading).toHaveCount(0);
  const zoomed = await sample();
  expect(zoomed).not.toBe(full);
  await checkCollapsed(view, zoomed);
  await checkScrolling(view, zoomed);
  await page.mouse.dblclick(x, y);
  expect(await sample()).toBe(full);
  await checkDeferredDrawing(view);
}
