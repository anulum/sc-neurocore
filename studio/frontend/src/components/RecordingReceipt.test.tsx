// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — receipt of a sampled recording, from its plain data

// @vitest-environment happy-dom

import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";

import type { SampleRecordingResult } from "../api/recordingsApi";
import RecordingReceipt from "./RecordingReceipt";

/** The receipt a reader sees for a result. */
function receipt(result: SampleRecordingResult): HTMLElement {
  const host = document.createElement("div");
  host.innerHTML = renderToStaticMarkup(<RecordingReceipt result={result} />);
  return host;
}

it("shows a value the service could not put into a number as unavailable, and never as nought", () => {
  const shown = receipt({ rows: 2, channels: 2, sample_rate_hz: null, source_bytes: 4, preview: { power: [[0, null], [null, 1.5]] } });
  expect([...shown.querySelectorAll("td")].map((cell) => cell.textContent)).toEqual(["0", "Unavailable", "Unavailable", "1.5"]);
  expect([...shown.querySelectorAll("tbody th")].map((cell) => cell.textContent)).toEqual(["0", "1"]);
  expect(shown.querySelector("summary")?.textContent).toBe("Preview power");
});

it("shows only what was measured, large numbers in groups", () => {
  const shown = receipt({ rows: 12_000, channels: 3, sample_rate_hz: 1000, source_bytes: 72_000, artifact_bytes: 1_234_567, frames: 4321,
    decode_seconds: 0.0154, decode_backend: "rust" });
  expect([...shown.querySelectorAll("dt,dd")].map((part) => part.textContent)).toEqual([
    "Samples", `${(12_000).toLocaleString()} × 3 channels`, "Sample rate", "1000 Hz", "Input size", `${(72_000).toLocaleString()} bytes`,
    "Output size", `${(1_234_567).toLocaleString()} bytes`, "Verified frames", (4321).toLocaleString(), "Decode", "0.015 s (rust)",
  ]);
  expect(shown.querySelector("details")).toBeNull();
});
