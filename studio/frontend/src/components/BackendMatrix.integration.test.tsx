// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The compute backends the live catalogue declares for a model

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { renderToStaticMarkup } from "react-dom/server";
import { afterAll, beforeAll, expect, it } from "vitest";

import { fetchModelDetail } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import BackendMatrix from "./BackendMatrix";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = settings.requestHeaders;
let server: CandidateTestServer | undefined;

beforeAll(async () => {
  server = await startCandidateTestServer();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  dom.happyDOM.setURL(server.origin);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original;
  await server?.stop();
});

/**
 * Read what the panel shows of a model.
 *
 * @param name - The model.
 * @returns The panel's heading, and each backend with its label, its parity and what the pointer is told.
 */
async function shown(name: string): Promise<{ heading: string; backends: (string | null)[][] }> {
  const { backends } = await fetchModelDetail(name);
  const panel = document.createElement("div");
  panel.innerHTML = renderToStaticMarkup(<BackendMatrix backends={backends} />);
  return {
    heading: panel.querySelector(".panel-header")?.textContent ?? "",
    backends: Array.from(panel.querySelectorAll("[title]"), (entry) => [
      entry.firstChild?.textContent ?? "", entry.querySelector("span")?.textContent ?? "", entry.getAttribute("title"),
    ]),
  };
}

const REFERENCE = ["python", "ref", "python: the reference the other backends are compared with"];

it("puts the reference first, then the Rust backends under the names they have today", async () => {
  // The descriptor of this model still calls the binding of the production engine by its earlier name.
  expect((await fetchModelDetail("MorrisLecarNeuron")).backends.map(({ name }) => name)).toContain("rust_engine");
  expect(await shown("MorrisLecarNeuron")).toEqual({
    heading: "Compute backends (6)",
    backends: [
      REFERENCE,
      ["rust", "ulp-bounded", "rust: ulp-bounded parity vs the Python reference"],
      ["rust_safety", "approximate", "rust_safety: approximate parity vs the Python reference"],
      ["julia", "approximate", "julia: approximate parity vs the Python reference"],
      ["go", "approximate", "go: approximate parity vs the Python reference"],
      ["mojo", "approximate", "mojo: approximate parity vs the Python reference"],
    ],
  });
}, 60_000);

it("does not speak of a parity where a backend claims none", async () => {
  const { backends } = await shown("ButeraRespiratoryNeuron");
  expect(backends).toEqual([
    REFERENCE,
    ...["rust", "rust_safety", "julia", "go", "mojo"].map((name) => [
      name, "n/a", `${name}: no parity with the Python reference is claimed`,
    ]),
  ]);
}, 60_000);

it("shows nothing for a model that Python alone implements", async () => {
  expect((await fetchModelDetail("ATypeKNeuron")).backends).toHaveLength(1);
  expect(await shown("ATypeKNeuron")).toEqual({ heading: "", backends: [] });
}, 60_000);
