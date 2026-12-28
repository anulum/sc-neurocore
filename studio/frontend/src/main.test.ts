// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Startup from a catalogue link while the service is unavailable
// @vitest-environment happy-dom

import { readFileSync } from "node:fs";
import { createServer } from "node:net";
import { resolve } from "node:path";

import type { Window } from "happy-dom";
import { expect, it } from "vitest";

import { startCandidateTestServer } from "./candidateTestServer";
import { hostTime } from "./hostTime";

const wait = { timeout: hostTime(30_000), interval: 50 };

/**
 * Read the shipped entry document and keep its loading notice in place for React.
 *
 * @returns The mount point of this copy of the Studio page.
 */
function loadPage(): HTMLElement {
  const html = readFileSync(resolve(import.meta.dirname, "../index.html"), "utf8");
  const page = new DOMParser().parseFromString(html, "text/html");
  expect(page.querySelector('script[type="module"]')?.getAttribute("src")).toBe("/src/main.tsx");
  const root = page.getElementById("root");
  if (root === null) throw new Error("The Studio page has no workspace.");
  document.body.append(root);
  expect(root.querySelector('[role="status"]')?.textContent).toBe("Loading SC-NeuroCore Studio…");
  return root;
}

/**
 * Find a loopback address where the first connection will be refused.
 *
 * @returns The address of a listener that has already closed.
 */
async function closedOrigin(): Promise<string> {
  const listener = createServer();
  await new Promise<void>((resolve, reject) => {
    listener.once("error", reject);
    listener.listen(0, "127.0.0.1", resolve);
  });
  const address = listener.address();
  await new Promise<void>((resolve, reject) => {
    listener.close((error) => { if (error) reject(error); else resolve(); });
  });
  if (address === null || typeof address === "string") throw new Error("Expected a TCP port.");
  return `http://127.0.0.1:${String(address.port)}`;
}

/**
 * Press a named, enabled control once it is available.
 *
 * @param root - The part of the page that owns the control.
 * @param name - The text on its button or tab.
 */
async function press(root: HTMLElement, name: string): Promise<void> {
  const control = () => Array.from(root.querySelectorAll("button")).find(
    (button) => button.textContent.trim() === name && !button.disabled,
  );
  await expect.poll(() => control() !== undefined, { ...wait, message: name }).toBe(true);
  const button = control();
  if (!button) throw new Error(`Lost the ${name} control.`);
  button.click();
}

/**
 * Check the model's identity through the service, the preview and the validated draft.
 *
 * @param root - The running Studio workspace.
 */
async function checkLinkedDraft(root: HTMLElement): Promise<void> {
  await press(root, "Candidate model");
  const source = '[aria-label="Start candidate from catalogue"]';
  await expect.poll(() => root.querySelector(source)?.textContent, wait).toContain("Selected catalogue model: AdExNeuron");
  const response = await fetch("/api/candidates/from-catalogue/AdExNeuron");
  expect(response.status).toBe(200);
  const record: unknown = await response.json();
  expect(record).toMatchObject({ parent_model: "AdExNeuron", parent_schema: "adex" });
  if (!record || typeof record !== "object" || !("candidate_text" in record)
    || typeof record.candidate_text !== "string" || !record.candidate_text) throw new Error("No draft in the catalogue.");
  const draft = () => root.querySelector<HTMLTextAreaElement>("#candidate-draft")?.value;
  await press(root, "Prepare catalogue draft");
  await expect.poll(() => root.querySelector<HTMLTextAreaElement>('[aria-label="Catalogue candidate preview"]')?.value,
    wait).toBe(record.candidate_text);
  expect(draft()).toBe("");
  await press(root, "Use catalogue draft");
  await expect.poll(draft, wait).toBe(record.candidate_text);
  await press(root, "Validate");
  const problems = () => root.querySelector('[aria-label="Candidate problems"]')?.textContent;
  await expect.poll(problems, wait).toContain("/authors");
  expect(problems()).toContain("/units/current");
  expect(draft()).toBe(record.candidate_text);
}

it("keeps the linked model through a failed boot and recovers a reviewable draft on retry", async () => {
  const dom = window as unknown as Window;
  const server = await startCandidateTestServer();
  const settings = dom.happyDOM.settings.fetch;
  const original = settings.requestHeaders;
  try {
    // Match the browser's Fetch Metadata on the Studio service. No request is intercepted.
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api\//u, headers: { "sec-fetch-site": "same-origin" } }];
    dom.happyDOM.setURL(`${await closedOrigin()}/#model=AdExNeuron`);
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    const root = loadPage();
    await import("./main");
    const banner = () => root.querySelector<HTMLElement>('[role="alert"][data-testid="api-unreachable"]');
    await expect.poll(() => banner()?.textContent, wait).toContain("Controls that need the server stay disabled");
    expect(root.textContent).not.toContain("Loading SC-NeuroCore Studio");
    expect(root.querySelectorAll('[aria-label="Save project"]')).toHaveLength(1);
    const trace = () => root.querySelector<HTMLButtonElement>('button[role="tab"]#studio-view-tab-trace');
    expect(trace()?.disabled).toBe(true);
    const notice = banner();
    if (!notice) throw new Error("The retry notice disappeared before the service recovered.");
    expect(window.location.hash).toBe("#model=AdExNeuron");
    dom.happyDOM.setURL(server.origin + window.location.pathname + window.location.hash);
    await press(notice, "Retry");
    await expect.poll(() => banner() === null, wait).toBe(true);
    await expect.poll(() => trace()?.disabled, wait).toBe(false);
    const presets = () => root.querySelectorAll('[aria-label="Load experiment Threshold Behaviour"]');
    await expect.poll(() => presets().length, wait).toBe(1);
    await checkLinkedDraft(root);
    await dom.happyDOM.waitUntilComplete();
  } finally {
    settings.requestHeaders = original;
    localStorage.removeItem("sc-studio-onboarding-dismissed");
    await server.stop();
  }
}, hostTime(120_000));
