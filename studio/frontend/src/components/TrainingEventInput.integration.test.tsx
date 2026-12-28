// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the event declaration in the training view, from a file or typed

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { mkdtemp, openAsBlob } from "node:fs";
import { rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { readEventTrainingData } from "../studioEventTrainingData";
import eventData from "../studioEventTrainingData.fixture.json";
import TrainingMonitor from "./TrainingMonitor";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const headers = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const APPLIED = readEventTrainingData(eventData, "nmnist", 4);
let server: CandidateTestServer | undefined;
/** Where the files of the cases lie. */
let folder = "";
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  [server, folder] = await Promise.all([startCandidateTestServer(), promisify(mkdtemp)(join(tmpdir(), "event-input-"))]);
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

beforeEach(async () => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  await act(async () => { root.render(<TrainingMonitor />); await dom.happyDOM.waitUntilComplete(); });
  await choose("nmnist");
});

afterEach(async () => {
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = headers;
  await Promise.all([server?.stop(), rm(folder, { recursive: true, force: true })]);
});

/**
 * Find a control of the page.
 *
 * @param kind - What it is.
 * @param selector - Its selector.
 * @returns The control.
 */
function control<T extends HTMLElement>(kind: new () => T, selector: string): T {
  const found = host.querySelector(selector);
  if (!(found instanceof kind)) throw new Error(`The page has no ${selector}.`);
  return found;
}

/** The text of the declaration. */
const field = () => control(HTMLTextAreaElement, 'textarea[aria-label="Event input JSON"]');

/** Choose the dataset of the run. */
async function choose(dataset: string): Promise<void> {
  const list = control(HTMLSelectElement, 'select[aria-label="Dataset"]');
  list.value = dataset;
  await act(async () => { list.dispatchEvent(new Event("change", { bubbles: true })); await Promise.resolve(); });
}

/** Write a text into the field, as typing does; the reader's own hands come before anything else on the way. */
function write(text: string): void {
  Reflect.set(HTMLTextAreaElement.prototype, "value", text, field());
  field().dispatchEvent(new Event("input", { bubbles: true }));
}

/** Write a text, and let the page follow. */
const type = (text: string) => act(async () => { write(text); await Promise.resolve(); });

/** Press a button by its name. */
async function press(name: string): Promise<void> {
  const button = [...host.querySelectorAll("button")].find(({ textContent }) => textContent === name);
  if (button === undefined) throw new Error(`The page has no button ${name}.`);
  await act(async () => { button.click(); await Promise.resolve(); });
}

/** Pick files as the dialog of the browser hands them over. */
function pick(files: Blob[]): HTMLInputElement {
  const input = control(HTMLInputElement, 'input[aria-label="Event input file"]');
  Object.assign(input, { files });
  input.dispatchEvent(new Event("change", { bubbles: true }));
  return input;
}

/** Wait until the page shows something; what a file brings is drawn between two looks. */
async function shows(seen: () => boolean): Promise<void> {
  await expect.poll(async () => {
    await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); });
    return seen();
  }, { interval: 20 }).toBe(true);
}

/**
 * Let files be read to their end where the page shows nothing of it. The same files are read here once more: that
 * begins later than the page's own reading and is as slow as it on a busy host.
 *
 * @param files - What was picked.
 */
async function read(files: Blob[]): Promise<void> {
  await Promise.allSettled(files.map((file) => file.text()));
  await new Promise((resolve) => { setTimeout(resolve, 100); });
}

/**
 * Put a declaration on the disk.
 *
 * @param text - What it says.
 * @param changed - Whether somebody writes it anew after it was picked, so that it cannot be read any more.
 * @returns The file as the page gets it.
 */
async function onDisk(text: string, changed = false): Promise<Blob> {
  const path = join(folder, `${crypto.randomUUID()}.json`);
  await writeFile(path, text);
  const file = await openAsBlob(path);
  if (changed) await writeFile(path, `${text} and more`);
  return file;
}

const alert = () => host.querySelector('section[aria-label="Event training input"] [role="alert"]')?.textContent ?? null;
/** Whether a run could be started: not while the declaration is a draft. */
const startable = () => [...host.querySelectorAll("button")].find(({ textContent }) => textContent === "Train")?.disabled === false;

describe("the event declaration of a run", () => {
  it("is empty at first, and no run starts without it", () => {
    expect([field().value, alert(), startable(), host.querySelector("dl dt")?.textContent]).toEqual(["", null, false, undefined]);
  });

  it("is applied with its window and shown with its identity, and an edit makes it a draft again", async () => {
    await type(JSON.stringify(eventData));
    expect(startable()).toBe(false);
    await press("Apply event input");
    expect(get().trainingConfig).toMatchObject({ timesteps: 4, event_data: APPLIED });
    expect([alert(), startable()]).toEqual([null, true]);
    expect(JSON.parse(field().value)).toEqual(APPLIED);
    const section = control(HTMLElement, 'section[aria-label="Event training input"]');
    expect([...section.querySelectorAll("dd")].map(({ textContent }) => textContent)).toEqual(
      ["nmnist", "4 steps × 1.002 ms", "train / evaluation", APPLIED?.digests.manifest, APPLIED?.digests.encoder]);

    await type(`${field().value} `);
    expect([startable(), get().trainingConfig.event_data]).toEqual([false, APPLIED]);
    await press("Apply event input");
    expect(startable()).toBe(true);
    await press("Clear event input");
    expect([field().value, get().trainingConfig.event_data, startable()]).toEqual(["", undefined, false]);
  });

  it("stays a draft when it is no JSON, and the page says why", async () => {
    await type("not json");
    await press("Apply event input");
    expect(alert()).toMatch(/JSON|token/);
    expect([field().value, get().trainingConfig.event_data, startable()]).toEqual(["not json", undefined, false]);
    // The next key takes the refusal of the former text away.
    await type("not json either");
    expect(alert()).toBeNull();
  });

  it.each([
    ["a number", 3], ["null", null], ["no encoder", { manifest: {} }], ["a null encoder", { encoder: null }],
    ["no window", { encoder: {} }], ["a window in text", { encoder: { n_steps: "4" } }],
    ["a fractional window", { encoder: { n_steps: 2.5 } }], ["an empty window", { encoder: { n_steps: 0 } }],
  ])("is refused with %s in place of a window of whole steps", async (_name, value) => {
    await type(JSON.stringify(value));
    await press("Apply event input");
    expect(alert()).toBe("Event input needs a positive integer encoder window");
    expect(get().trainingConfig).toEqual({ ...initial.trainingConfig, dataset: "nmnist", event_data: undefined });
  });

  it("is refused for another dataset than its own", async () => {
    await choose("shd");
    await type(JSON.stringify(eventData));
    await press("Apply event input");
    expect(alert()).toBe("Event training input is missing or incompatible with this configuration");
    expect(get().trainingConfig.event_data).toBeUndefined();
  });

  it("follows what is applied elsewhere, without the refusal of the draft it replaces", async () => {
    await type("not json");
    await press("Apply event input");
    expect(alert()).not.toBeNull();
    act(() => { get().setTrainingConfig("timesteps", 4); get().setTrainingConfig("event_data", APPLIED); });
    expect([alert(), JSON.parse(field().value), startable()]).toEqual([null, APPLIED, true]);
  });
});

describe("a file with the event declaration", () => {
  it("becomes a draft, takes the refusal of the former one away and can be picked again", async () => {
    await type("not json");
    await press("Apply event input");
    const file = await onDisk(JSON.stringify(eventData));
    let input: HTMLInputElement | undefined;
    await act(async () => { input = pick([file]); await Promise.resolve(); });
    await shows(() => field().value === JSON.stringify(eventData));
    expect([field().value, alert(), startable(), input?.value]).toEqual([JSON.stringify(eventData), null, false, ""]);
    await press("Apply event input");
    expect(get().trainingConfig.event_data).toEqual(APPLIED);

    // The next file puts the applied one aside at once, before it is read.
    await act(async () => { pick([file]); await Promise.resolve(); });
    await shows(() => field().value === JSON.stringify(eventData));
    expect(startable()).toBe(false);
  });

  it("changes nothing when the dialog was left without one", async () => {
    act(() => { get().setTrainingConfig("timesteps", 4); get().setTrainingConfig("event_data", APPLIED); });
    await act(async () => { pick([]); await read([]); });
    expect([startable(), JSON.parse(field().value)]).toEqual([true, APPLIED]);
  });

  it("says why it cannot be read once it was written anew", async () => {
    const file = await onDisk("{}", true);
    await act(async () => { pick([file]); await Promise.resolve(); });
    await shows(() => alert() !== null);
    await expect(file.text()).rejects.toThrow();
    const reason: unknown = await file.text().catch((error: unknown) => error);
    expect(alert()).toBe(reason instanceof Error ? reason.message : "no reason");
    expect(field().value).toBe("");
  });

  it.each([["", false], [", nor does its failure", true]])("does not reach the field once something was typed%s", async (_name, changed) => {
    const file = await onDisk("{}", changed);
    await act(async () => { pick([file]); write("typed later"); await read([file]); });
    expect([field().value, alert()]).toEqual(["typed later", null]);
  });
});
