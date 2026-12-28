// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — live Network Canvas browser and accessibility contract

/**
 * What the canvas offers a keyboard and a screen reader, in a real browser,
 * against a real server.
 *
 * Component tests assert the markup a component renders. They cannot assert
 * what a browser *computes* from it: the accessible name of a control after
 * labels, `aria-label` and text content have been reconciled; whether a
 * control is reachable by Tab; whether a hidden region leaves the tab order.
 * Those are the properties an assistive technology actually consumes, and only
 * a browser produces them.
 *
 * The server here is a real Studio backend and the bundle is the built one, so
 * the accessible surface is checked against the graph that is actually
 * validated and run, not against a mock that could agree with a wrong client.
 *
 * Colour contrast is covered too, and it is the one property here that has to
 * be *computed* rather than queried: a background read from the element itself
 * is `rgba(0,0,0,0)` almost everywhere, so the colour a reader actually sees is
 * composited from the ancestor chain. An element whose background cannot be
 * resolved is reported, never scored — assuming white would manufacture a pass
 * for dark text on an unknown ground.
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { expect, test, type Locator, type Page } from "@playwright/test";

import {
  compareWithBaseline,
  judge,
  parseRgba,
  resolveBackground,
  type ContrastBaselineEntry,
  type ContrastSample,
} from "../src/contrastAudit";

/** The recorded contrast failures this run is compared against. */
const BASELINE = JSON.parse(
  readFileSync(fileURLToPath(new URL("../contrast-baseline.json", import.meta.url)), "utf8"),
) as { failures: ContrastBaselineEntry[] };

test.describe.configure({ mode: "serial" });

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
});

/**
 * Open the Studio on the Canvas tab, with the live model list loaded.
 *
 * The wait is on the response rather than on a rendered element: the canvas
 * renders before its models arrive, and acting in between would test a state
 * no user ever meets.
 */
async function openCanvas(page: Page): Promise<void> {
  await page.goto("./");
  const models = page.waitForResponse(
    (response) => new URL(response.url()).pathname === "/api/graph/models" && response.ok(),
  );
  await page.getByRole("tab", { name: "Network canvas" }).click();
  await models;
}

/** Add one excitatory and one inhibitory population through the toolbar. */
async function addTwoConnectedPopulations(page: Page): Promise<void> {
  await page.getByRole("button", { name: "+ Exc", exact: true }).click();
  await page.getByRole("button", { name: "+ Inh", exact: true }).click();
  await expect(page.locator(".react-flow__node")).toHaveCount(2);
}

/**
 * Open the table view, which is the canvas's keyboard equivalent.
 *
 * The table is found by its accessible name, which is its caption. That is
 * also the point of the caption: the page carries other tables, and a reader
 * has to be able to tell which one states the topology.
 */
function graphTable(page: Page) {
  return page.getByRole("table", { name: /^Network topology: / });
}

/** The label of a projection on the canvas. The sign of the weight in it tells which population sends. */
function projectionLabel(page: Page, from: "excitatory" | "inhibitory"): Locator {
  return page.locator(".react-flow").getByText(from === "excitatory" ? /w=\d/ : /w=-/);
}

/** Tell whether two things on the page are drawn clear of each other. */
async function drawnApart(one: Locator, other: Locator): Promise<boolean> {
  const a = await one.boundingBox(), b = await other.boundingBox();
  if (a === null || b === null) return false;
  return a.x + a.width <= b.x || b.x + b.width <= a.x || a.y + a.height <= b.y || b.y + b.height <= a.y;
}

/** Read the numbers of a drawn line, in the order of its path. */
async function pathNumbers(line: Locator): Promise<number[]> {
  return (await line.getAttribute("d") ?? "").match(/-?\d+(?:\.\d+)?(?:e-?\d+)?/g)?.map(Number) ?? [];
}

/** Tell how far a drawn line is from the numbers of another one, in canvas pixels. */
async function farthestFrom(line: Locator, other: readonly number[]): Promise<number> {
  const drawn = await pathNumbers(line);
  if (drawn.length !== other.length) return Infinity;
  return Math.max(...drawn.map((value, i) => Math.abs(value - (other[i] ?? Infinity))));
}

/** Switch to the table view and wait for the topology table itself. */
async function openTableView(page: Page): Promise<void> {
  await page.getByRole("button", { name: "Table view", exact: true }).click();
  await expect(graphTable(page)).toBeVisible();
}

test("the canvas builds a graph the live server validates and runs", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);

  const simulated = page.waitForResponse(
    (response) => new URL(response.url()).pathname === "/api/graph/simulate",
  );
  await page.getByRole("button", { name: "Simulate", exact: true }).click();
  const response = await simulated;

  expect(response.ok()).toBe(true);
  const body = (await response.json()) as { spec?: { graph_sha256?: string } };
  // The server resolved the canvas's own JSON into a specification: the graph
  // the browser drew is the graph that ran.
  expect(body.spec?.graph_sha256).toMatch(/^[0-9a-f]{64}$/);
});

for (const colorScheme of ["light", "dark"] as const) {
  test(`the canvas and its zoom buttons look the same on a computer set to ${colorScheme}`, async ({ page }) => {
    await page.emulateMedia({ colorScheme, reducedMotion: "reduce" });
    await openCanvas(page);
    await addTwoConnectedPopulations(page);
    const canvas = page.locator(".react-flow");
    const style = (element: Locator, name: string) => element.evaluate((node, property) => getComputedStyle(node).getPropertyValue(property), name);
    /** The colour of one of the page's own variables, as the browser gives it for an element. */
    const own = (name: string) => canvas.evaluate((node, variable) => {
      const sample = node.appendChild(document.createElement("i"));
      sample.style.color = `var(${variable})`;
      const { color } = getComputedStyle(sample);
      sample.remove();
      return color;
    }, name);
    const [ground, text, plate, line] = [await own("--bg-primary"), await own("--text-primary"), await own("--bg-tertiary"), await own("--control-border")];
    expect(new Set([ground, text, plate, line]).size).toBe(4);

    const frame = await canvas.boundingBox();
    const boxes: { across: number; down: number; width: number; height: number }[] = [];
    if (frame === null) throw new Error("The canvas is not drawn.");
    for (const name of ["Zoom In", "Zoom Out", "Fit View"]) {
      const button = canvas.getByRole("button", { name, exact: true });
      expect([await style(button, "background-color"), await style(button, "color"), await style(button, "border-bottom-color")], name).toEqual([plate, text, line]);
      expect([await style(button, "padding-top"), await style(button, "border-bottom-width")], name).toEqual(["4px", "1px"]);
      const box = await button.boundingBox();
      if (box === null) throw new Error(`The button ${name} is not drawn.`);
      boxes.push({ across: Math.round(frame.x + frame.width - box.x - box.width), down: Math.round(box.y - (boxes[0]?.down ?? 0)), width: box.width, height: box.height });
    }
    // Square buttons, one under the other, 15 pixels from the right edge of the canvas.
    const top = boxes[0]?.down ?? 0;
    expect(boxes).toEqual([top, 26, 52].map((down) => ({ across: 15, down, width: 26, height: 26 })));
    // The page's ground is seen through the canvas, and a ring marks where a projection is drawn from.
    const drawnFrom = canvas.getByLabel("Drag a projection from Exc 0", { exact: true });
    expect([await style(drawnFrom, "background-color"), await style(drawnFrom, "border-top-color")]).toEqual([ground, text]);
    expect(await canvas.evaluate((node) => {
      let element: Element | null = node;
      while (element !== null && getComputedStyle(element).backgroundColor === "rgba(0, 0, 0, 0)") element = element.parentElement;
      return element === null ? null : getComputedStyle(element).backgroundColor;
    })).toBe(ground);

    const width = async () => (await page.locator(".react-flow__node").first().boundingBox())?.width ?? 0;
    const fitted = await width();
    await canvas.getByRole("button", { name: "Zoom Out", exact: true }).click();
    await expect.poll(width).toBeLessThan(fitted);
    await canvas.getByRole("button", { name: "Fit View", exact: true }).click();
    await expect.poll(async () => Math.abs(await width() - fitted)).toBeLessThan(0.5);
  });
}

test("a population asked for just before another session is opened stays out of its network", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  await page.getByRole("button", { name: "Save session", exact: true }).click();
  await page.getByRole("textbox", { name: "Session name", exact: true }).fill("two populations");
  await page.getByRole("dialog", { name: "Save session" }).getByRole("button", { name: "Save", exact: true }).click();
  const size = page.getByRole("status").filter({ hasText: / pop · / });
  await expect(size).toHaveText("2 pop · 0 proj");

  // The server answers at once; only the delivery of its answer waits, unchanged.
  let deliver!: () => void;
  const until = new Promise<void>((resolve) => { deliver = resolve; });
  await page.route("**/api/graph/population", async (route) => {
    const response = await route.fetch();
    await until;
    await route.fulfill({ response });
  }, { times: 1 });
  const answered = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/graph/population" && response.ok());
  await page.getByRole("button", { name: "+ Exc", exact: true }).click();
  await page.getByRole("button", { name: "Open session two populations", exact: true }).click();
  await expect(page.locator(".react-flow__node")).toHaveCount(2);
  deliver();
  await (await answered).finished();

  // The next edit is numbered after the two the session holds, and is the only one that joins them.
  await page.getByRole("button", { name: "+ Inh", exact: true }).click();
  await expect(size).toHaveText("3 pop · 0 proj");
  await expect(page.locator(".react-flow__node").filter({ hasText: "Inh 2" })).toHaveCount(1);
  // One step back is the network as it was opened: the late answer has left nothing to undo.
  const undo = page.getByLabel("Undo the last graph edit");
  await undo.click();
  await expect(size).toHaveText("2 pop · 0 proj");
  await expect(undo).toBeDisabled();
});

test("network history yields to the active dialogue and the native text editor", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  await openTableView(page);
  const table = page.getByRole("table", { name: /^Network topology: /, includeHidden: true });
  const rows = table.getByRole("rowheader", { includeHidden: true });
  await expect(rows).toHaveCount(2);

  await page.keyboard.press("?");
  const help = page.getByRole("dialog", { name: "Keyboard shortcuts", exact: true });
  await expect(help.getByRole("button", { name: "Close keyboard shortcuts" })).toBeFocused();
  await page.keyboard.press("Control+z");
  await expect(rows).toHaveCount(2);
  await page.keyboard.press("Escape");
  await expect(help).toHaveCount(0);

  const search = page.getByPlaceholder("Search models...");
  await search.focus();
  await page.keyboard.insertText("temporary filter");
  await expect(search).toHaveValue("temporary filter");
  await page.keyboard.press("Control+z");
  await expect(search).toHaveValue("");
  await expect(rows).toHaveCount(2);

  const canvasTab = page.getByRole("tab", { name: "Network canvas", exact: true });
  await canvasTab.focus();
  await page.keyboard.press("Control+z");
  await expect(rows).toHaveCount(1);
  await page.keyboard.press("?");
  await expect(help.getByRole("button", { name: "Close keyboard shortcuts" })).toBeFocused();
  await page.keyboard.press("Meta+Shift+z");
  await expect(rows).toHaveCount(1);
  await page.keyboard.press("Escape");
  await expect(help).toHaveCount(0);
  await page.keyboard.press("Meta+Shift+z");
  await expect(rows).toHaveCount(2);
});

test("projections are drawn, can be dragged, and the default network does not run away", async ({
  page,
}) => {
  const warnings: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "warning" && message.text().includes("reactflow.dev/error#008")) {
      warnings.push(message.text());
    }
  });
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  // Two connection points per node: projections enter left and leave right.
  await expect(page.locator(".react-flow__handle")).toHaveCount(4);
  // Every population is in view: the first node used to be fitted at twice
  // its size and the second landed outside the canvas.
  await expect.poll(async () => {
    const pane = await page.locator(".react-flow").boundingBox();
    const boxes = await Promise.all(
      (await page.locator(".react-flow__node").all()).map((node) => node.boundingBox()),
    );
    return pane !== null && boxes.every((box) => box !== null
      && box.x >= pane.x && box.y >= pane.y
      && box.x + box.width <= pane.x + pane.width && box.y + box.height <= pane.y + pane.height);
  }).toBe(true);

  // One projection from the table, one dragged on the canvas.
  await openTableView(page);
  await page.getByLabel("Projection source population").selectOption({ label: "Exc 0" });
  await page.getByLabel("Projection target population").selectOption({ label: "Inh 1" });
  await page.getByRole("button", { name: /^Connect the chosen/ }).click();
  await page.getByRole("button", { name: "Table view", exact: true }).click();
  await expect(page.locator(".react-flow__edge")).toHaveCount(1);
  const from = page.locator(".react-flow__node").filter({ hasText: "Inh 1" }).locator(".react-flow__handle.source");
  const to = page.locator(".react-flow__node").filter({ hasText: "Exc 0" }).locator(".react-flow__handle.target");
  await from.dragTo(to);
  await expect(page.locator(".react-flow__edge")).toHaveCount(2);
  expect(warnings).toEqual([]);

  const simulated = page.waitForResponse(
    (response) => new URL(response.url()).pathname === "/api/graph/simulate",
  );
  await page.getByRole("button", { name: "Simulate", exact: true }).click();
  const body = (await (await simulated).json()) as {
    dt: number;
    populations: { label: string; mean_rate_hz: number }[];
  };
  // The defaults once ran at 1290 Hz per neuron. Now each spike moves its
  // target by a fifth of threshold at any dt and inhibition is four times
  // stronger, which keeps both populations in a physiological range.
  for (const population of body.populations) {
    expect(population.mean_rate_hz, population.label).toBeLessThan(200);
  }
  await expect(page.getByTestId("graph-saturation-warning")).toHaveCount(0);
});

test("a network exported as NIR reads back as the same network", async ({ page }, testInfo) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);

  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export NIR", exact: true }).click();
  const exported = await download;
  expect(exported.suggestedFilename()).toBe("network.nir");
  const path = testInfo.outputPath("network.nir");
  await exported.saveAs(path);
  // A real NIR file is HDF5, whatever the route's JSON wrapped it in.
  expect([...readFileSync(path).subarray(0, 8)]).toEqual([
    0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a,
  ]);
  await expect(page.getByRole("status").filter({ hasText: "Exported network.nir" }))
    .toContainText("Not carried exactly");

  // Change the canvas, then read the file back: the import replaces it.
  await page.getByRole("button", { name: "+ Exc", exact: true }).click();
  await expect(page.locator(".react-flow__node")).toHaveCount(3);
  const imported = page.waitForResponse(
    (response) => new URL(response.url()).pathname === "/api/graph/import-nir",
  );
  await page.getByLabel("Import NIR network file").setInputFiles(path);
  expect((await imported).ok()).toBe(true);
  await expect(page.locator(".react-flow__node")).toHaveCount(2);
  await expect(page.getByRole("status").filter({ hasText: "Imported" }))
    .toContainText("every tensor matched its recorded network");

  // Undo brings back the network the file replaced, and Redo the file.
  await page.getByLabel("Undo the last graph edit").click();
  await expect(page.locator(".react-flow__node")).toHaveCount(3);
  await page.getByLabel("Redo the last undone graph edit").click();
  await expect(page.locator(".react-flow__node")).toHaveCount(2);
});

test("every toolbar control has an accessible name the browser can compute", async ({
  page,
}) => {
  await openCanvas(page);

  // All in one look: the page holds hundreds of buttons, and its lists may change between two questions.
  const { seen, unnamed } = await page.locator("button").evaluateAll((buttons) => {
    const visible = buttons.filter((button) => button.checkVisibility({ visibilityProperty: true }));
    // The name is the button's label or else the text that is drawn in it.
    const nameless = visible.filter((button) =>
      (button.getAttribute("aria-label") ?? (button as HTMLElement).innerText).trim() === "");
    return { seen: visible.length, unnamed: nameless.map((button) => button.outerHTML) };
  });
  expect(seen).toBeGreaterThan(0);
  expect(unnamed).toEqual([]);
});

test("the table view states the topology and names what each delete removes", async ({
  page,
}) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  await openTableView(page);

  const table = graphTable(page);
  await expect(table.locator("caption")).toContainText("Network topology: 2 populations");
  // A row header means a screen reader announces which population a cell is
  // about; without it the cells are anonymous.
  await expect(table.getByRole("rowheader")).toHaveCount(2);
  const columns = await table.getByRole("columnheader").allInnerTexts();
  expect(columns).toEqual([
    "Population",
    "Model",
    "Neurons",
    "Type",
    "Input",
    "Incoming",
    "Outgoing",
    "Problems",
    "Actions",
  ]);
  await expect(table.getByRole("button", { name: /^Delete population / })).toHaveCount(2);
});

test("the canvas leaves the tab order while the table stands in for it", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);

  const nodesVisible = await page.locator(".react-flow__node").first().isVisible();
  expect(nodesVisible).toBe(true);

  await openTableView(page);

  // Hidden, so a keyboard user tabbing through the table never lands inside a
  // canvas they cannot see.
  await expect(page.locator(".react-flow__node").first()).toBeHidden();

  await page.getByRole("button", { name: "Table view", exact: true }).click();
  await expect(page.locator(".react-flow__node").first()).toBeVisible();
});

test("a reader who asked for less motion gets none, inline styles included", async ({
  page,
}) => {
  await openCanvas(page);

  // Three progress indicators animate their width from an inline `style`
  // attribute, which a stylesheet reaches only through `!important`. Measuring
  // the shipped stylesheet against an inline declaration is the only way to
  // know the rule is written widely enough; a component test can read the CSS
  // text but not what a browser computes from it.
  const probe = async () =>
    page.evaluate(() => {
      const element = document.createElement("div");
      element.setAttribute("style", "transition: width 0.3s; animation: spin 2s linear infinite");
      document.body.append(element);
      const computed = getComputedStyle(element);
      const measured = {
        transition: computed.transitionDuration,
        animation: computed.animationDuration,
      };
      element.remove();
      return measured;
    });

  await page.emulateMedia({ reducedMotion: "no-preference" });
  expect((await probe()).transition).toBe("0.3s");

  await page.emulateMedia({ reducedMotion: "reduce" });
  const reduced = await probe();
  expect(Number.parseFloat(reduced.transition)).toBeLessThan(0.001);
  expect(Number.parseFloat(reduced.animation)).toBeLessThan(0.001);
});

test("the population editor labels every input and states its contract", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);

  const contract = page.waitForResponse(
    (response) =>
      new URL(response.url()).pathname.startsWith("/api/graph/models/") && response.ok(),
  );
  await page.locator(".react-flow__node").first().click();
  await contract;

  const editor = page.getByRole("region", { name: /^Population / });
  await expect(editor).toBeVisible();
  // getByLabel uses the browser's label association, so this fails if the
  // label is merely adjacent text rather than actually bound to the input.
  await expect(editor.getByLabel("Neurons")).toBeVisible();
  await expect(editor.getByLabel("Model")).toBeVisible();
  await expect(editor.getByLabel("Input")).toBeVisible();

  const count = editor.getByLabel("Neurons");
  const described = await count.getAttribute("aria-describedby");
  expect(described).not.toBeNull();
  await expect(page.locator(`#${described}`)).toContainText("positive whole number");

  // The parameters come from the live contract, so at least one real
  // constructor field of the chosen model must be offered.
  await expect(editor.locator('input[id^="population-params-"]')).not.toHaveCount(0);
});

test("a refused value carries the server's own message to the input that caused it", async ({
  page,
}) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  await page.locator(".react-flow__node").first().click();
  const editor = page.getByRole("region", { name: /^Population / });
  await expect(editor).toBeVisible();

  const validated = page.waitForResponse(
    (response) => new URL(response.url()).pathname === "/api/graph/validate",
  );
  await editor.getByLabel("Neurons").fill("0");
  await validated;

  const count = editor.getByLabel("Neurons");
  await expect(count).toHaveAttribute("aria-invalid", "true");
  const described = await count.getAttribute("aria-describedby");
  expect(described).toContain("population-count-error");
  // The server's own words, not a paraphrase: the browser shows what the
  // graph specification said, so this pins the message it actually sends.
  await expect(page.locator("#population-count-error")).toContainText("count must be at least 1");
});

test("an editor shows what the network runs with, and all that the server refuses", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  await openTableView(page);
  await page.getByLabel("Projection source population", { exact: true }).selectOption({ index: 1 });
  await page.getByLabel("Projection target population", { exact: true }).selectOption({ index: 2 });
  await page.getByTestId("graph-connect-submit").click();

  await graphTable(page).getByRole("button", { name: /^Edit projection / }).first().click();
  const probability = page.locator("#projection-probability");
  await probability.fill("0.30");
  await page.locator("#projection-rule").selectOption("all_to_all");
  await expect(probability).toBeDisabled();
  await page.locator("#projection-rule").selectOption("random");
  await expect(probability).toHaveValue("");
  await expect(page.locator("#projection-probability-error")).toContainText("needs an explicit probability");
  await probability.fill("0.25");
  await expect(probability).toHaveAttribute("aria-invalid", "false");

  await graphTable(page).getByRole("button", { name: /^Edit population / }).first().click();
  const editor = page.getByRole("region", { name: /^Population / });
  const current = page.locator("#population-drive-current");
  await current.fill("1.50");
  await expect(current).toHaveValue("1.50");
  await page.locator("#population-drive-kind").selectOption("none");
  await expect(current).toHaveCount(0);
  await page.locator("#population-drive-kind").selectOption("constant");
  await expect(current).toHaveValue("0");

  const simulated = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/graph/simulate");
  await page.getByRole("button", { name: "Simulate", exact: true }).click();
  const response = await simulated;
  expect(response.ok()).toBe(true);
  const sent = response.request().postDataJSON() as {
    populations: { drive?: unknown }[]; projections: { probability?: number }[];
  };
  expect([sent.populations[0]?.drive, sent.projections[0]?.probability]).toEqual([{ kind: "constant", current: 0 }, 0.25]);

  // What the server refuses of several parameters together belongs to no single input.
  await page.locator("#population-model").selectOption("GammaMotorNeuron");
  await page.locator("#population-params-v_reset").fill("0");
  await expect(editor.getByRole("alert")).toContainText("the model cannot accept these parameters");
  await page.locator("#population-params-v_reset").fill("-70");
  await expect(editor.getByRole("alert")).toHaveCount(0);
});

test("every editor input is reachable by keyboard alone", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  await page.locator(".react-flow__node").first().click();
  const editor = page.getByRole("region", { name: /^Population / });
  await expect(editor).toBeVisible();

  const inputs = editor.locator("input, select");
  const count = await inputs.count();
  expect(count).toBeGreaterThan(3);
  for (let index = 0; index < count; index += 1) {
    const control = inputs.nth(index);
    await control.focus();
    // A control that cannot take focus cannot be used without a mouse.
    await expect(control).toBeFocused();
  }
});

/**
 * Collect every text-bearing element with the colours a reader sees.
 *
 * The background is gathered as the whole ancestor chain rather than one
 * element's own, because the composite is what the eye receives.
 */
async function collectContrastSamples(page: Page): Promise<ContrastSample[]> {
  const raw = await page.evaluate(() => {
    const collected: {
      label: string;
      text: string;
      colour: string;
      layers: string[];
      fontSize: string;
      fontWeight: string;
    }[] = [];
    for (const element of Array.from(document.querySelectorAll<HTMLElement>("body *"))) {
      const own = Array.from(element.childNodes)
        .filter((node) => node.nodeType === Node.TEXT_NODE)
        .map((node) => node.textContent ?? "")
        .join("")
        .trim();
      if (own.length === 0) continue;
      const box = element.getBoundingClientRect();
      if (box.width === 0 || box.height === 0) continue;
      const style = window.getComputedStyle(element);
      if (style.visibility === "hidden" || style.opacity === "0") continue;
      const layers: string[] = [];
      let node: HTMLElement | null = element;
      while (node !== null) {
        const nodeStyle = window.getComputedStyle(node);
        // A background image hides whatever is behind it and has no single
        // colour, so the chain stops here and stays unresolved.
        layers.push(nodeStyle.backgroundImage === "none" ? nodeStyle.backgroundColor : "image");
        node = node.parentElement;
      }
      layers.push(window.getComputedStyle(document.documentElement).backgroundColor);
      collected.push({
        colour: style.color,
        fontSize: style.fontSize,
        fontWeight: style.fontWeight,
        label: `${element.tagName.toLowerCase()}${element.id === "" ? "" : `#${element.id}`}`,
        layers,
        text: own,
      });
    }
    return collected;
  });
  return raw.map((entry) => {
    // The browser side only gathers; compositing lives in the audited module.
    const background = resolveBackground(entry.layers.map((layer) => parseRgba(layer)));
    return {
      background,
      bold: Number(entry.fontWeight) >= 700,
      fontSize: Number.parseFloat(entry.fontSize),
      foreground: parseRgba(entry.colour) ?? { a: 1, b: 0, g: 0, r: 0 },
      label: entry.label,
      text: entry.text,
    };
  });
}

test("no text falls below its WCAG AA contrast threshold for the first time", async ({
  page,
}) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);

  const samples = await collectContrastSamples(page);
  expect(samples.length).toBeGreaterThan(10);
  const results = samples.map(judge);
  const comparison = compareWithBaseline(results, BASELINE.failures);

  // A background that could not be resolved is never scored, so it must never
  // be silently absent from the report either.
  expect(comparison.unresolved).toEqual([]);
  // Anything failing that the baseline does not list is a new defect.
  expect(comparison.regressions).toEqual([]);
  // Anything the baseline lists that no longer fails means the list is stale;
  // a baseline allowed to drift becomes a blanket permission.
  expect(comparison.fixed).toEqual([]);
  // The failures the baseline does record are real, user-facing defects,
  // tracked in the private TODO rather than accepted.
  expect(Array.isArray(BASELINE.failures)).toBe(true);
});

/** Activate a control the way a keyboard does: focus it, then press Enter. */
async function pressWithKeyboard(page: Page, control: Locator): Promise<void> {
  await control.focus();
  await expect(control).toBeFocused();
  await page.keyboard.press("Enter");
}

test("a network built, edited, deleted from and undone by keyboard survives save and reload", async ({
  page,
}) => {
  await openCanvas(page);
  await pressWithKeyboard(page, page.getByRole("button", { name: "+ Exc", exact: true }));
  await pressWithKeyboard(page, page.getByRole("button", { name: "+ Inh", exact: true }));
  await pressWithKeyboard(page, page.getByRole("button", { name: "Table view", exact: true }));
  const table = graphTable(page);
  await expect(table.getByRole("rowheader")).toHaveCount(2);
  const headers = table.getByRole("rowheader");
  const source = await headers.nth(0).locator("span").first().innerText();
  const target = await headers.nth(1).locator("span").first().innerText();
  /** The row whose header is `label`, found by that header rather than by position. */
  const rowOf = (label: string) =>
    graphTable(page)
      .getByRole("row")
      .filter({ has: page.getByRole("rowheader", { name: new RegExp(`^${label} `) }) });

  // Connect by name, the table's stand-in for dragging between handles.
  await page.getByLabel("Projection source population", { exact: true }).selectOption({ label: source });
  await page.getByLabel("Projection target population", { exact: true }).selectOption({ label: target });
  await pressWithKeyboard(
    page,
    page.getByRole("button", {
      name: "Connect the chosen source population to the chosen target population",
      exact: true,
    }),
  );
  await expect(table.locator("caption")).toContainText("connected by 1 projection");

  // Edit a population from its row: the editor takes the focus.
  await pressWithKeyboard(page, table.getByRole("button", { name: `Edit population ${source}` }));
  const populationEditor = page.getByRole("region", { name: `Population ${source}` });
  await expect(populationEditor).toBeVisible();
  expect(await populationEditor.evaluate((region) => region.contains(document.activeElement))).toBe(
    true,
  );
  await page.locator("#population-count").fill("37");
  await expect(rowOf(source).locator("td").nth(1)).toHaveText("37");

  // Edit the projection from its source row, then delete it and undo.
  const projectionEdit = table.getByRole("button", { name: new RegExp(`^Edit projection ${source} to ${target} `) });
  await pressWithKeyboard(page, projectionEdit);
  await page.locator("#projection-weight").fill("0.75");
  await expect(table).toContainText("w=0.75");
  await pressWithKeyboard(
    page,
    table.getByRole("button", { name: new RegExp(`^Delete projection ${source} to ${target} `) }),
  );
  await expect(table.locator("caption")).toContainText("connected by 0 projections");
  await page.evaluate(() => { (document.activeElement as HTMLElement | null)?.blur(); });
  await page.keyboard.press("Control+z");
  await expect(table.locator("caption")).toContainText("connected by 1 projection");
  await expect(table).toContainText("w=0.75");

  // Save through the keyboard; the name is asked for in a dialog.
  const name = `keyboard-${Date.now()}`;
  const saved = page.waitForResponse(
    (response) => new URL(response.url()).pathname.startsWith("/api/project/save") && response.ok(),
  );
  // The project list's own Save; the operator workbench offers another by the same name.
  await pressWithKeyboard(page, page.getByLabel("Save project", { exact: true }));
  // The name field has the focus; typing and Enter save without the pointer.
  await expect(page.getByRole("dialog", { name: "Save project" }).getByLabel("Project name")).toBeFocused();
  await page.keyboard.type(name);
  await page.keyboard.press("Enter");
  await saved;

  await page.reload();
  await openCanvas(page);
  await pressWithKeyboard(page, page.getByRole("button", { name: "Refresh projects", exact: true }));
  const loaded = page.waitForResponse(
    (response) => new URL(response.url()).pathname === `/api/project/load/${name}` && response.ok(),
  );
  await pressWithKeyboard(page, page.getByRole("button", { name: new RegExp(`^Open project ${name}`) }));
  await loaded;
  await pressWithKeyboard(page, page.getByRole("button", { name: "Table view", exact: true }));
  await expect(graphTable(page).locator("caption")).toContainText(
    "2 populations holding",
  );
  await expect(graphTable(page).locator("caption")).toContainText("connected by 1 projection");
  await expect(rowOf(source).locator("td").nth(1)).toHaveText("37");
  await expect(graphTable(page)).toContainText("w=0.75");
});

test("dragging a node moves the picture and leaves the run's digest unchanged", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);

  const digestOfRun = async (): Promise<string> => {
    const simulated = page.waitForResponse(
      (response) => new URL(response.url()).pathname === "/api/graph/simulate" && response.ok(),
    );
    await page.getByRole("button", { name: "Simulate", exact: true }).click();
    const body = (await (await simulated).json()) as { spec?: { graph_sha256?: string } };
    return body.spec?.graph_sha256 ?? "";
  };

  const before = await digestOfRun();
  const node = page.locator(".react-flow__node").first();
  const start = await node.boundingBox();
  expect(start).not.toBeNull();
  if (start === null) return;
  await page.mouse.move(start.x + start.width / 2, start.y + start.height / 2);
  await page.mouse.down();
  await page.mouse.move(start.x + start.width / 2 + 160, start.y + start.height / 2 + 90, {
    steps: 12,
  });
  await page.mouse.up();
  await expect.poll(async () => Math.abs(((await node.boundingBox())?.x ?? start.x) - start.x)).toBeGreaterThan(50);

  expect(before).toMatch(/^[0-9a-f]{64}$/);
  expect(await digestOfRun()).toBe(before);
});

test("a connected canvas selection duplicates as one edit and survives reopening", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  const nodes = page.locator(".react-flow__node");
  const edges = page.locator(".react-flow__edge");
  const selected = page.locator(".react-flow__node.selected");
  const source = nodes.filter({ hasText: "Exc 0" });
  const target = nodes.filter({ hasText: "Inh 1" });
  await source.locator(".react-flow__handle.source").dragTo(target.locator(".react-flow__handle.target"));
  await expect(edges).toHaveCount(1);
  await source.press("Enter");
  await expect(selected).toHaveCount(1);
  await target.press("Control+Enter");
  await expect(selected).toHaveCount(2);
  const duplicate = page.getByRole("button", { name: /^Duplicate the / });
  await duplicate.click();
  await expect(nodes).toHaveCount(4);
  await expect(edges).toHaveCount(2);
  await expect(selected).toHaveCount(2);
  await expect(selected.filter({ hasText: "copy" })).toHaveCount(2);
  await page.getByLabel("Undo the last graph edit").click();
  await expect(nodes).toHaveCount(2);
  await expect(edges).toHaveCount(1);
  await expect(duplicate).toBeDisabled();
  await page.getByLabel("Redo the last undone graph edit").click();
  await expect(nodes).toHaveCount(4);
  await expect(edges).toHaveCount(2);

  const name = `motif-${Date.now()}`;
  await page.getByLabel("Save project", { exact: true }).click();
  await page.getByLabel("Project name", { exact: true }).fill(name);
  await page.getByRole("dialog", { name: "Save project" }).getByRole("button", { name: "Save" }).click();
  const open = page.getByLabel(`Open project ${name} r1`, { exact: true });
  await expect(open).toBeVisible();
  await openCanvas(page);
  await page.getByLabel("Refresh projects", { exact: true }).click();
  await open.click();
  await expect(nodes).toHaveCount(4);
  await expect(edges).toHaveCount(2);
  await expect(duplicate).toBeDisabled();
  await openTableView(page);
  const table = graphTable(page);
  await expect(table.getByRole("button", { name: /^Edit projection Exc 0 copy to Inh 1 copy / })).toBeVisible();
  await expect(table.getByRole("button", { name: /^Edit projection Exc 0 to Inh 1 / })).toBeVisible();
});

test("a deletion on the canvas is one edit for undo, redo and a saved project", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  const nodes = page.locator(".react-flow__node");
  const edges = page.locator(".react-flow__edge");
  await page.getByRole("button", { name: "+ Exc", exact: true }).click();
  await expect(nodes).toHaveCount(3);
  const node = (label: string) => nodes.filter({ hasText: label });
  let drawn = 0;
  for (const [from, to] of [["Exc 0", "Inh 1"], ["Inh 1", "Exc 2"], ["Exc 2", "Exc 0"]] as const) {
    await node(from).locator(".react-flow__handle.source").dragTo(node(to).locator(".react-flow__handle.target"));
    drawn += 1;
    await expect(edges).toHaveCount(drawn);
  }
  /**
   * Check what the canvas draws.
   *
   * @param populations - How many populations.
   * @param projections - How many projections.
   */
  const draws = async (populations: number, projections: number): Promise<void> => {
    await expect(nodes).toHaveCount(populations);
    await expect(edges).toHaveCount(projections);
  };

  await node("Inh 1").press("Enter");
  await page.keyboard.press("Backspace");
  await draws(2, 1);
  await page.keyboard.press("Control+z");
  await draws(3, 3);
  await page.keyboard.press("Control+Shift+Z");
  await draws(2, 1);
  await page.keyboard.press("Control+z");
  await draws(3, 3);

  await node("Inh 1").press("Enter");
  await node("Exc 2").press("Control+Enter");
  await expect(page.locator(".react-flow__node.selected")).toHaveCount(2);
  await page.keyboard.press("Backspace");
  await draws(1, 0);
  await page.keyboard.press("Control+z");
  await draws(3, 3);

  // Saved after that one step back, the project holds every projection.
  const name = `deletion-${Date.now()}`;
  await page.getByLabel("Save project", { exact: true }).click();
  await page.getByLabel("Project name", { exact: true }).fill(name);
  await page.getByRole("dialog", { name: "Save project" }).getByRole("button", { name: "Save" }).click();
  const open = page.getByLabel(`Open project ${name} r1`, { exact: true });
  await expect(open).toBeVisible();
  await openCanvas(page);
  await page.getByLabel("Refresh projects", { exact: true }).click();
  await open.click();
  await draws(3, 3);
});

test("the delete key leaves the network alone behind a dialogue and in the table view", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  const nodes = page.locator(".react-flow__node");
  const edges = page.locator(".react-flow__edge");
  const source = nodes.filter({ hasText: "Exc 0" });
  const target = nodes.filter({ hasText: "Inh 1" });
  await source.locator(".react-flow__handle.source").dragTo(target.locator(".react-flow__handle.target"));
  await expect(edges).toHaveCount(1);
  await target.press("Enter");
  const caption = graphTable(page).locator("caption");
  const ids = await nodes.evaluateAll((all) => all.map((one) => one.getAttribute("data-id") ?? ""));
  expect(ids).toHaveLength(2);

  // The project saved from the dialogue holds the network the reader sees behind it.
  const name = `kept-${Date.now()}`;
  await page.getByLabel("Save project", { exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Save project" });
  await dialog.getByLabel("Project name").fill(name);
  await dialog.getByRole("button", { name: "Cancel" }).focus();
  await page.keyboard.press("Backspace");
  const sent = page.waitForRequest((request) => new URL(request.url()).pathname.startsWith("/api/project/save"));
  await dialog.getByRole("button", { name: "Save", exact: true }).click();
  const body = (await sent).postData() ?? "";
  for (const id of ids) expect(body).toContain(id);
  await expect(page.getByLabel(`Open project ${name} r1`, { exact: true })).toBeVisible();
  await expect(nodes).toHaveCount(2);
  await expect(edges).toHaveCount(1);

  await page.getByRole("button", { name: "Table view", exact: true }).press("Enter");
  await expect(caption).toContainText("connected by 1 projection");
  await page.keyboard.press("Backspace");
  await page.getByRole("button", { name: "Table view", exact: true }).press("Enter");
  await expect(nodes).toHaveCount(2);
  await expect(edges).toHaveCount(1);

  // The choice is still there, and on the canvas the key deletes it.
  await expect(page.locator(".react-flow__node.selected")).toHaveCount(1);
  await page.keyboard.press("Backspace");
  await expect(nodes).toHaveCount(1);
  await expect(edges).toHaveCount(0);
  await page.getByLabel("Undo the last graph edit").click();
  await expect(nodes).toHaveCount(2);
  await expect(edges).toHaveCount(1);
});

test("a projection chosen on the canvas is marked, edited and deleted alone", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  const nodes = page.locator(".react-flow__node");
  const edges = page.locator(".react-flow__edge");
  const chosen = page.locator(".react-flow__edge.selected");
  const editor = page.getByRole("region", { name: /^Projection / });
  const node = (label: string) => nodes.filter({ hasText: label });
  let drawn = 0;
  for (const [from, to] of [["Exc 0", "Inh 1"], ["Inh 1", "Exc 0"]] as const) {
    await node(from).locator(".react-flow__handle.source").dragTo(node(to).locator(".react-flow__handle.target"));
    drawn += 1;
    await expect(edges).toHaveCount(drawn);
    // A screen reader hears the labels, on the canvas as in the editors.
    await expect(page.getByRole("group", { name: `Population ${from}`, exact: true })).toHaveCount(1);
    await expect(page.getByRole("group", { name: `Projection ${from} → ${to}`, exact: true })).toHaveCount(1);
  }
  await expect(chosen).toHaveCount(0);

  for (const [choose, key] of [["Enter", "Delete"], ["Space", "Backspace"]] as const) {
    await edges.first().focus();
    await page.keyboard.press(choose);
    await expect(chosen).toHaveCount(1);
    await expect(editor).toBeVisible();
    await expect(editor).toHaveAccessibleName(await chosen.getAttribute("aria-label") ?? "");
    // The line shows what the key will take.
    const line = chosen.locator(".react-flow__edge-path");
    await expect(line).toHaveCSS("stroke", "rgb(79, 195, 247)");
    await expect(line).toHaveCSS("stroke-width", "3px");
    await page.keyboard.press(key);
    await expect(edges).toHaveCount(1);
    await expect(nodes).toHaveCount(2);
    await expect(editor).toHaveCount(0);
    await page.keyboard.press("Control+z");
    await expect(edges).toHaveCount(2);
    await expect(chosen).toHaveCount(0);
  }

  // Escape lets go of it, and then the key takes nothing.
  await edges.last().focus();
  await page.keyboard.press("Enter");
  await expect(chosen).toHaveCount(1);
  await page.keyboard.press("Escape");
  await expect(chosen).toHaveCount(0);
  await expect(editor).toHaveCount(0);
  await page.keyboard.press("Delete");
  await expect(edges).toHaveCount(2);

  // A click on its label chooses it as well; typing in its editor deletes figures, not the projection.
  await projectionLabel(page, "inhibitory").click();
  await expect(chosen).toHaveCount(1);
  await page.locator("#projection-weight").press("Backspace");
  await expect(edges).toHaveCount(2);
  await edges.last().focus();
  await page.keyboard.press("Delete");
  await expect(edges).toHaveCount(1);
});

test("both labels of a projection each way can be read and clicked", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  const nodes = page.locator(".react-flow__node");
  const edges = page.locator(".react-flow__edge");
  const lines = page.locator(".react-flow__edge-path");
  const editor = page.getByRole("region", { name: /^Projection / });
  const node = (label: string) => nodes.filter({ hasText: label });
  // The steep line from left to right is drawn last, over the place of the other one's label.
  await node("Inh 1").locator(".react-flow__handle.source").dragTo(node("Exc 0").locator(".react-flow__handle.target"));
  await expect(edges).toHaveCount(1);
  const alone = await pathNumbers(lines);
  // Two ends and two control points.
  expect(alone).toHaveLength(8);
  await node("Exc 0").locator(".react-flow__handle.source").dragTo(node("Inh 1").locator(".react-flow__handle.target"));
  await expect(edges).toHaveCount(2);

  const there = projectionLabel(page, "excitatory"), back = projectionLabel(page, "inhibitory");
  await expect(there).toHaveCount(1);
  await expect(back).toHaveCount(1);
  await expect.poll(() => drawnApart(there, back)).toBe(true);
  for (const [label, name] of [
    [there, "Projection Exc 0 → Inh 1"], [back, "Projection Inh 1 → Exc 0"], [there, "Projection Exc 0 → Inh 1"],
  ] as const) {
    await label.click();
    await expect(editor).toHaveAccessibleName(name);
    await expect(page.locator(".react-flow__edge.selected")).toHaveAttribute("aria-label", name);
  }

  // Without its counterpart a projection has the line that it had before. The canvas measures the populations
  // again, so the last decimals may differ; a lane of its own would be many pixels away.
  await page.getByLabel("Undo the last graph edit").click();
  await expect(edges).toHaveCount(1);
  await expect.poll(() => farthestFrom(lines, alone)).toBeLessThan(0.01);
});

test("the label of a projection of a population to itself stands clear of the population", async ({ page }) => {
  await openCanvas(page);
  await page.getByRole("button", { name: "+ Exc", exact: true }).click();
  const node = page.locator(".react-flow__node");
  await expect(node).toHaveCount(1);
  await node.locator(".react-flow__handle.source").dragTo(node.locator(".react-flow__handle.target"));
  await expect(page.locator(".react-flow__edge")).toHaveCount(1);
  const label = projectionLabel(page, "excitatory");
  await expect(label).toHaveCount(1);
  await expect.poll(() => drawnApart(label, node)).toBe(true);
  await label.click();
  await expect(page.getByRole("region", { name: "Projection Exc 0 → Exc 0", exact: true })).toBeVisible();
});

test("labels of different populations can be read and clicked wherever the populations are put", async ({ page }) => {
  await openCanvas(page);
  for (const kind of ["+ Exc", "+ Inh", "+ Exc", "+ Inh"]) {
    await page.getByRole("button", { name: kind, exact: true }).click();
  }
  const nodes = page.locator(".react-flow__node");
  await expect(nodes).toHaveCount(4);
  const node = (label: string) => nodes.filter({ hasText: label });
  // Where the toolbar puts them, both lines have the same middle.
  for (const [from, to] of [["Exc 0", "Inh 3"], ["Inh 1", "Exc 2"]] as const) {
    await node(from).locator(".react-flow__handle.source").dragTo(node(to).locator(".react-flow__handle.target"));
  }
  await expect(page.locator(".react-flow__edge")).toHaveCount(2);
  const there = projectionLabel(page, "excitatory"), up = projectionLabel(page, "inhibitory");
  await expect(there).toHaveCount(1);
  await expect(up).toHaveCount(1);

  const clear = async () => {
    // A label over a point where projections begin or end would take the drag that draws one.
    const things = [there, up, ...await nodes.all(), ...await nodes.locator(".react-flow__handle").all()];
    const apart = await Promise.all([there, up].flatMap((label, i) =>
      things.slice(i + 1).map((thing) => drawnApart(label, thing))));
    return apart.every(Boolean);
  };
  const editor = page.getByRole("region", { name: /^Projection / });
  const bothAnswer = async () => {
    await expect.poll(clear).toBe(true);
    for (const [label, name] of [[there, "Projection Exc 0 → Inh 3"], [up, "Projection Inh 1 → Exc 2"]] as const) {
      await label.click();
      await expect(editor).toHaveAccessibleName(name);
    }
  };
  await bothAnswer();
  // Then the end of one line is moved onto the place of the labels, and past it.
  for (let step = 0; step < 3; step += 1) {
    const box = await node("Inh 3").boundingBox();
    if (box === null) throw new Error("The population is not drawn.");
    await page.mouse.move(box.x + box.width / 2, box.y + 10);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2 - 70, box.y - 15, { steps: 8 });
    await page.mouse.up();
    await expect.poll(async () => (await node("Inh 3").boundingBox())?.x ?? box.x).toBeLessThan(box.x - 40);
    await bothAnswer();
  }
});

test("the label of a projection that runs behind a population stands clear of it", async ({ page }) => {
  await openCanvas(page);
  const nodes = page.locator(".react-flow__node");
  for (let i = 0; i < 3; i += 1) await page.getByRole("button", { name: "+ Exc", exact: true }).click();
  await expect(nodes).toHaveCount(3);
  const node = (label: string) => nodes.filter({ hasText: label });
  await node("Exc 0").locator(".react-flow__handle.source").dragTo(node("Exc 2").locator(".react-flow__handle.target"));
  await expect(page.locator(".react-flow__edge")).toHaveCount(1);
  const label = projectionLabel(page, "excitatory");
  await expect(label).toHaveCount(1);
  for (const thing of [...await nodes.all(), ...await nodes.locator(".react-flow__handle").all()]) {
    await expect.poll(() => drawnApart(label, thing)).toBe(true);
  }
  await label.click();
  await expect(page.getByRole("region", { name: "Projection Exc 0 → Exc 2", exact: true })).toBeVisible();
});

test("a frame around populations chooses them and opens no projection", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  const nodes = page.locator(".react-flow__node");
  const edges = page.locator(".react-flow__edge");
  const source = nodes.filter({ hasText: "Exc 0" }), target = nodes.filter({ hasText: "Inh 1" });
  await source.locator(".react-flow__handle.source").dragTo(target.locator(".react-flow__handle.target"));
  await expect(edges).toHaveCount(1);
  const pane = await page.locator(".react-flow__pane").boundingBox();
  if (pane === null) throw new Error("The canvas is not drawn.");
  await page.keyboard.down("Shift");
  await page.mouse.move(pane.x + 5, pane.y + 5);
  await page.mouse.down();
  await page.mouse.move(pane.x + pane.width / 2, pane.y + pane.height / 2, { steps: 5 });
  await page.mouse.move(pane.x + pane.width - 60, pane.y + pane.height - 5, { steps: 5 });
  await page.mouse.up();
  await page.keyboard.up("Shift");
  await expect(page.locator(".react-flow__node.selected")).toHaveCount(2);
  await expect(page.locator(".react-flow__edge.selected")).toHaveCount(0);
  await expect(page.getByRole("region", { name: /^Projection / })).toHaveCount(0);

  // After the frame a projection can be chosen again.
  await edges.first().focus();
  await page.keyboard.press("Enter");
  await expect(page.locator(".react-flow__edge.selected")).toHaveCount(1);
  await expect(page.locator(".react-flow__node.selected")).toHaveCount(0);
});

test("work that changes while a project loads stays on the page, which says why the project was not opened", async ({ page }) => {
  await openCanvas(page);
  await addTwoConnectedPopulations(page);
  const nodes = page.locator(".react-flow__node");
  const duration = page.getByRole("slider", { name: "T (ms)", exact: true });
  const name = `late-${Date.now()}`;
  await page.getByLabel("Save project", { exact: true }).click();
  await page.getByLabel("Project name", { exact: true }).fill(name);
  await page.getByRole("dialog", { name: "Save project" }).getByRole("button", { name: "Save" }).click();
  const open = page.getByLabel(`Open project ${name} r1`, { exact: true });
  await expect(open).toBeVisible();
  await expect(duration).toHaveValue("100");

  /**
   * Open the project and do something before the service's answer reaches the page.
   *
   * @param act - What to do meanwhile.
   */
  const whileOpening = async (act: () => Promise<void>): Promise<void> => {
    let answered: () => void = () => undefined, letGo: () => void = () => undefined;
    const waiting = new Promise<void>((resolve) => { answered = resolve; });
    const gate = new Promise<void>((resolve) => { letGo = resolve; });
    await page.route(`**/api/project/load/${name}`, async (route) => {
      const response = await route.fetch();
      answered();
      await gate;
      await route.fulfill({ response });
    }, { times: 1 });
    await open.click();
    await waiting;
    await act();
    letGo();
  };
  const notOpened = page.getByRole("alert").filter({
    hasText: `The project "${name}" was not opened: the work on the page was changed while the project was loading.`,
  });

  const rerun = page.waitForResponse((response) => {
    if (new URL(response.url()).pathname !== "/api/models/simulate" || !response.ok()) return false;
    return (response.request().postDataJSON() as { duration?: number }).duration === 110;
  });
  await whileOpening(() => duration.fill("110"));
  await expect(notOpened).toBeVisible();
  // The run that follows the edit clears the error of the page, and leaves this.
  await rerun;
  await expect(notOpened).toBeVisible();
  await expect(duration).toHaveValue("110");

  // Asked for again, it replaces the work and takes the notice with it.
  await open.click();
  await expect(duration).toHaveValue("100");
  await expect(notOpened).toHaveCount(0);

  await whileOpening(async () => {
    await page.getByRole("button", { name: "+ Exc", exact: true }).click();
    await expect(nodes).toHaveCount(3);
  });
  await expect(notOpened).toBeVisible();
  await expect(nodes).toHaveCount(3);
  await notOpened.getByRole("button", { name: "Dismiss" }).click();
  await expect(notOpened).toHaveCount(0);
  await page.getByLabel("Undo the last graph edit").click();
  await expect(nodes).toHaveCount(2);

  // What was changed before the project was asked for does not hold it up.
  await duration.fill("120");
  await whileOpening(() => Promise.resolve());
  await expect(duration).toHaveValue("100");
  await expect(notOpened).toHaveCount(0);
});
