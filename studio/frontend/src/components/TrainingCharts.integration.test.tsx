// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the charts of a real training run and the numbers beside them

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { fetchTrainingStatus, startTraining } from "../api/client";
import type { TrainingEpochMetrics } from "../api/client";
import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { trainingRequestBody } from "../trainingRequest";
import TrainingMonitor, { metricChartDescription } from "./TrainingMonitor";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const originalHeaders = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The runs by the number of their epochs. */
const runs = new Map<number, string>();
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  for (const epochs of [1, 3]) {
    const { job_id: job } = await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs }));
    await jobReaches(() => fetchTrainingStatus(job), "completed");
    runs.set(epochs, job);
  }
});

beforeEach(() => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<TrainingMonitor />);
});

afterEach(async () => {
  root.unmount();
  await dom.happyDOM.abort();
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = originalHeaders;
  await server?.stop();
});

/** Choose a run in the page's own list and wait for its charts. */
async function open(epochs: number): Promise<TrainingEpochMetrics[]> {
  const job = runs.get(epochs) ?? "";
  const picker = () => host.querySelector<HTMLSelectElement>("#training-retained-job");
  await expect.poll(() => [...picker()?.options ?? []].some(({ value }) => value === job), { interval: 20 }).toBe(true);
  const list = picker();
  if (list === null) throw new Error("The page has no list of runs.");
  list.value = job;
  list.dispatchEvent(new Event("change", { bubbles: true }));
  await expect.poll(() => get().trainingEpochs.length, { interval: 20 }).toBe(epochs);
  await expect.poll(() => host.querySelectorAll("svg[role=img]").length, { interval: 20 }).toBe(2);
  return get().trainingEpochs;
}

/** The chart of a metric. */
function chart(name: string): Element {
  const found = host.querySelector(`svg[aria-label^="${name} by epoch"]`);
  if (found === null) throw new Error(`The page has no chart of ${name}.`);
  return found;
}

/** The numbers beside the vertical axis of a chart, each with the height of its mark. */
const marks = (svg: Element) => [...svg.querySelectorAll("[data-axis=y]")].map((mark) => ({
  text: mark.querySelector("text")?.textContent ?? "", y: Number(mark.querySelector("line")?.getAttribute("y1")),
}));

/** The points of a chart's lines. */
const points = (svg: Element) => [...svg.querySelectorAll("path")].map((line) =>
  (line.getAttribute("d") ?? "").slice(1).split(" L").map((point) => point.split(",").map(Number)));

it.each([
  ["loss", ["train_loss", "val_loss"]],
  ["accuracy", ["train_accuracy", "val_accuracy"]],
] as const)("gives each mark of the %s its own number, which is the value drawn at its height", async (name, keys) => {
  const epochs = await open(3);
  const svg = chart(name), numbered = marks(svg);
  expect(numbered.length).toBeGreaterThanOrEqual(2);
  expect(new Set(numbered.map(({ text }) => text)).size).toBe(numbered.length);

  const values = keys.flatMap((key) => epochs.map((epoch) => epoch[key]));
  const heights = points(svg).flat().map(([, y = Number.NaN]) => y);
  expect(heights).toHaveLength(values.length);
  const low = Math.min(...values), high = Math.max(...values), bottom = Math.max(...heights), top = Math.min(...heights);
  for (const { text, y } of numbered) {
    expect(Number(text)).toBeGreaterThanOrEqual(low);
    expect(Number(text)).toBeLessThanOrEqual(high);
    // A tenth of a pixel, to which the lines are written, is less than a hundredth of the axis.
    expect(Math.abs(low + ((bottom - y) / (bottom - top)) * (high - low) - Number(text))).toBeLessThan((high - low) / 100);
  }
});

it("draws a run of one epoch as a point for each of its values", async () => {
  const [epoch] = await open(1);
  expect(epoch?.train_loss).not.toBe(epoch?.val_loss);
  for (const name of ["loss", "accuracy"]) {
    const drawn = [...chart(name).querySelectorAll("circle")].map((point) => ["cx", "cy"].map((place) => Number(point.getAttribute(place))));
    expect(drawn).toHaveLength(2);
    expect(drawn.flat().every(Number.isFinite)).toBe(true);
    expect(points(chart(name))).toEqual([]);
  }
  const [trained = 0, validated = 0] = [...chart("loss").querySelectorAll("circle")].map((point) => Number(point.getAttribute("cy")));
  // The greater loss is drawn higher.
  expect(trained < validated).toBe((epoch?.train_loss ?? 0) > (epoch?.val_loss ?? 0));
});

/** An epoch with the same two numbers for its losses and for its accuracies. */
const epochOf = (epoch: number, trained: number, validated: number): TrainingEpochMetrics => ({
  epoch, train_loss: trained, val_loss: validated, train_accuracy: trained, val_accuracy: validated,
  layer_spike_rates: {}, param_snapshot: {},
});

/** Put epochs with chosen numbers into the page's store and wait until its charts end with the last of them. */
async function show(...epochs: TrainingEpochMetrics[]): Promise<void> {
  useStudioStore.setState({ trainingEpochs: epochs });
  const end = `${String(epochs.at(-1)?.epoch)}.`;
  for (const name of ["loss", "accuracy"]) {
    await expect.poll(() => chart(name).getAttribute("aria-label")?.endsWith(end), { interval: 20 }).toBe(true);
  }
}

/** Numbers that an element is drawn with. */
const numbers = (element: Element, ...names: string[]) => names.map((name) => Number(element.getAttribute(name)));

it.each([
  ["two values", 0.75, 0.25],
  ["one value twice", 0.5, 0.5],
  ["a full score twice", 1, 1],
  ["zero twice", 0, 0],
])("keeps the points of one epoch off the axes and at the height of their numbers: %s", async (_case, trained, validated) => {
  await open(1);
  await show(epochOf(7, trained, validated));
  for (const name of ["loss", "accuracy"]) {
    const svg = chart(name);
    const [upright, level] = [...svg.children].filter(({ localName }) => localName === "line");
    if (upright === undefined || level === undefined) throw new Error("The chart has no axes.");
    const [axisX = Number.NaN, top = Number.NaN] = numbers(upright, "x1", "y1");
    const [axisY = Number.NaN, right = Number.NaN] = numbers(level, "y1", "x2");
    const [low, high] = marks(svg);
    if (low === undefined || high === undefined) throw new Error("The axis has fewer than two numbers.");

    const drawn = [...svg.querySelectorAll("circle")].map((point) => numbers(point, "cx", "cy", "r"));
    expect(drawn).toHaveLength(2);
    const read = drawn.map(([x = Number.NaN, y = Number.NaN, r = Number.NaN]) => {
      expect(r).toBeGreaterThan(0);
      expect(x - r).toBeGreaterThan(axisX);
      expect(x + r).toBeLessThan(right);
      expect(y - r).toBeGreaterThan(top);
      expect(y + r).toBeLessThan(axisY);
      // The value that a reader takes from the numbers of the axis.
      return Number(low.text) + ((low.y - y) / (low.y - high.y)) * (Number(high.text) - Number(low.text));
    });
    expect(read[0]).toBeCloseTo(trained, 6);
    expect(read[1]).toBeCloseTo(validated, 6);
    // The first is drawn below the second and is larger, so it shows also where both are the same.
    expect(drawn[0]?.[2]).toBeGreaterThan(drawn[1]?.[2] ?? Number.NaN);
    // Neither a loss nor an accuracy goes below zero, and no accuracy above one.
    for (const { text } of marks(svg)) {
      expect(Number(text)).toBeGreaterThanOrEqual(0);
      expect(Number(text)).toBeLessThanOrEqual(1);
    }
    expect(svg.getAttribute("aria-label")).toBe(
      `${name} by epoch: train ${name} ${trained.toPrecision(4)}; val ${name} ${validated.toPrecision(4)}, at epoch 7.`,
    );
  }
});

it("draws two epochs as lines from one axis to the other end", async () => {
  await open(1);
  await show(epochOf(3, 2, 1.5), epochOf(4, 1, 1.25));
  const svg = chart("loss");
  expect(svg.querySelectorAll("circle")).toHaveLength(0);
  expect([...svg.querySelectorAll("path")].map((line) => line.getAttribute("d"))).toEqual([
    "M52.0,18.0 L330.0,130.0", "M52.0,74.0 L330.0,102.0",
  ]);
  expect(marks(svg)).toEqual([{ text: "1.0", y: 130 }, { text: "1.5", y: 74 }, { text: "2.0", y: 18 }]);
  expect(svg.getAttribute("aria-label")).toBe(
    "loss by epoch: train loss from 2.000 to 1.000; val loss from 1.500 to 1.250, over epochs 3–4.",
  );
});

it.each([
  ["a full score", 1],
  ["one value", 0.5],
  ["zero", 0],
])("draws lines that never leave their value off the axis and at the height of its number: %s", async (_case, value) => {
  await open(1);
  await show(epochOf(3, value, value), epochOf(4, value, value), epochOf(5, value, value));
  for (const name of ["loss", "accuracy"]) {
    const svg = chart(name);
    const [upright, level] = [...svg.children].filter(({ localName }) => localName === "line");
    if (upright === undefined || level === undefined) throw new Error("The chart has no axes.");
    const [top = Number.NaN] = numbers(upright, "y1");
    const [axisY = Number.NaN] = numbers(level, "y1");
    const [low, high] = marks(svg);
    if (low === undefined || high === undefined) throw new Error("The axis has fewer than two numbers.");

    const lines = [...svg.querySelectorAll("path")];
    expect(lines).toHaveLength(2);
    for (const line of lines) {
      const heights = [...(line.getAttribute("d") ?? "").matchAll(/,([\d.]+)/g)].map(([, y]) => Number(y));
      expect(heights).toHaveLength(3);
      expect(new Set(heights).size).toBe(1);
      const [y = Number.NaN] = heights;
      expect(y).toBeGreaterThan(top + 5);
      expect(y).toBeLessThan(axisY - 5);
      expect(Number(low.text) + ((low.y - y) / (low.y - high.y)) * (Number(high.text) - Number(low.text))).toBeCloseTo(value, 2);
    }
    // Both lie on one another, so the first is wider and shows on both sides of the second.
    const [first = Number.NaN, second = Number.NaN] = lines.flatMap((line) => numbers(line, "stroke-width"));
    expect(first).toBeGreaterThan(second);
    // Neither a loss nor an accuracy goes below zero, and no accuracy above one.
    for (const { text } of marks(svg)) {
      expect(Number(text)).toBeGreaterThanOrEqual(0);
      expect(Number(text)).toBeLessThanOrEqual(1);
    }
  }
});

it("says of a series without a number that it has none, and names no epoch where there is none", () => {
  const lost = [epochOf(0, 0, Number.NaN), epochOf(1, 1, Number.NaN)].map((epoch) => ({ ...epoch }));
  expect(metricChartDescription(lost, "epoch", ["train_loss", "val_loss"]))
    .toBe("train loss from 0.000 to 1.000; val loss: no values, over epochs 0–1.");
  expect(metricChartDescription([], "epoch", ["val_loss"])).toBe("val loss: no values, over epochs –.");
});
