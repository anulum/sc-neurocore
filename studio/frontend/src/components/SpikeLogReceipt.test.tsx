// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Spike Log receipt browser presentation tests
// @vitest-environment happy-dom

import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";

import type { SpikeLogRecordingResult } from "../api/recordingsApi";
import SpikeLogReceipt from "./SpikeLogReceipt";

const verification = {
  authenticity: "unsigned",
  common: "eligible",
  current: "refused",
  domain: "not_evaluated",
  manifest: { digest: "manifest-digest" },
  registry: { digest: "registry-digest" },
  policy: { digest: "policy-digest" },
} as const;

const declaredHeader = {
  capture_lane: "simulator",
  declared_order: "per_stream_nondecreasing",
  timebase: { origin_ticks: "-6", ticks_per_second: "1000", source_unit: "modeled_time_step" },
  run_plan_ref: { digest: "plan-digest" },
  capture_provenance_ref: { digest: "provenance-digest" },
} as const;

/**
 * Read the actual receipt component as an accessible region and its definition lists.
 *
 * @param header - Declared metadata returned by the inspection response.
 * @returns The rendered receipt.
 */
function renderReceipt(header: SpikeLogRecordingResult["spike_log"]["declared_header"]): HTMLElement {
  const result: SpikeLogRecordingResult = {
    source_kind: "slog",
    source_bytes: 9834,
    spike_log: {
      scope: "common",
      verification,
      raw_digest: "raw-digest",
      event_count: "9007199254740993",
      chunk_count: "8",
      index_digest: "index-digest",
      chain_root: "chain-digest",
      declared_header: header,
    },
  };
  const host = document.createElement("div");
  host.innerHTML = renderToStaticMarkup(<SpikeLogReceipt result={result} />);
  const region = host.querySelector<HTMLElement>('section[aria-label="Spike Log inspection"]');
  expect(region).not.toBeNull();
  if (region === null) throw new Error("Spike Log receipt region missing");
  return region;
}

/**
 * Read the visible value for each term in the receipt.
 *
 * @param region - The rendered receipt.
 * @returns Values keyed by their presented terms.
 */
function definitions(region: HTMLElement): Map<string, string> {
  return new Map(Array.from(region.querySelectorAll("dt"), (term) => [
    term.textContent, term.nextElementSibling?.textContent ?? "",
  ]));
}

it("displays reproduction scope, exact decimal counts and the bound evidence identities", () => {
  const region = renderReceipt(declaredHeader);
  const fields = definitions(region);
  expect(region.querySelector("p")?.textContent).toBe("Unsigned source verified for reproduction.");
  expect(fields.get("Authenticity")).toBe("unsigned");
  expect(fields.get("Common")).toBe("eligible");
  expect(fields.get("Current eligibility")).toBe("refused");
  expect(fields.get("Domain")).toBe("Not evaluated");
  expect(fields.get("Events")).toBe("9007199254740993");
  expect(fields.get("Checked chunks")).toBe("8");
  expect(fields.get("Input size")).toBe(`${(9834).toLocaleString()} bytes`);
  expect(fields.get("Capture lane")).toBe("simulator");
  expect(fields.get("Event order")).toBe(declaredHeader.declared_order);
  expect(fields.get("Origin ticks")).toBe("-6");
  expect(fields.get("Ticks per second")).toBe("1000");
  expect(fields.get("Source time unit")).toBe("modeled_time_step");
  expect(fields.get("Raw file")).toBe("raw-digest");
  expect(fields.get("Index")).toBe("index-digest");
  expect(fields.get("Chain root")).toBe("chain-digest");
  expect(fields.get("Manifest")).toBe("manifest-digest");
  expect(fields.get("Registry")).toBe("registry-digest");
  expect(fields.get("Policy")).toBe("policy-digest");
  expect(fields.get("Declared run plan")).toBe("plan-digest");
  expect(fields.get("Declared capture provenance")).toBe("provenance-digest");
});

it("withholds optional references without dropping declared timebase metadata", () => {
  const region = renderReceipt({
    ...declaredHeader, run_plan_ref: null, capture_provenance_ref: null,
  });
  const fields = definitions(region);
  expect(fields.get("Source time unit")).toBe("modeled_time_step");
  expect(fields.has("Declared run plan")).toBe(false);
  expect(fields.has("Declared capture provenance")).toBe(false);
  expect(fields.get("Policy")).toBe("policy-digest");
});

it("keeps detached evidence visible when the recording declares no header", () => {
  const region = renderReceipt(null);
  const fields = definitions(region);
  expect(region.querySelector("h3")).toBeNull();
  expect(fields.has("Capture lane")).toBe(false);
  expect(fields.get("Manifest")).toBe("manifest-digest");
  expect(fields.get("Events")).toBe("9007199254740993");
});
