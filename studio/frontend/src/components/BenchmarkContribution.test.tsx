// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for contributing a benchmark measurement

import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { StudioRequestError, type BenchmarkSubmission } from "../api/client";
import { contributionFailure, contributionPreview, contributionStatus, Measurement } from "./BenchmarkContribution";

const submission: BenchmarkSubmission = {
  schema_version: "scpn.benchmark.submission.v1",
  kernel: "dcls_max_forward_batch_q88",
  workload: { n_channels: 512, n_taps: 32, elements: 16384, spike_density: 0.5 },
  backends: [
    { backend: "rust", median_call_ms: 1.3, channels_per_s: 1, speedup_over_python: 85, repeats: 12, bit_exact: true },
    { backend: "python", median_call_ms: 112, channels_per_s: 1, speedup_over_python: 1, repeats: 12, bit_exact: true },
  ],
  parity: { reference: "python", tolerance: 0, bit_exact_all: true },
  environment: { cpu: "Test CPU", os: "Linux 6", python: "3.12.3", numpy: "2.2", toolchains: {} },
  hardware_measurement_claimed: false,
  contributor: { handle: "" },
};

describe("contributionPreview", () => {
  it.each(["", "timing-lab"])("shows every submitted field with handle '%s'", (handle) => {
    const preview: unknown = JSON.parse(contributionPreview(submission, handle));
    expect(preview).toEqual({ submission, handle });
  });

  it("never includes machine-identifying fields", () => {
    const preview = contributionPreview(submission, "").toLowerCase();
    for (const forbidden of ["hostname", "username", "ip", "mac", "machine_id"]) {
      expect(preview).not.toContain(forbidden);
    }
  });
});

describe("contributionStatus", () => {
  it("requires a boolean storage acknowledgment before dismissing the preview", () => {
    expect(contributionStatus({ stored: true })).toEqual({ phase: "saved", reason: null });
    for (const receipt of [{ stored: false }, { stored: "false" }, {}, null, "saved"]) {
      expect(contributionStatus(receipt)).toEqual({ phase: "unconfirmed", reason: "The service did not say that it was saved." });
    }
  });
});

describe("contributionFailure", () => {
  it("is certain that nothing was saved only when the service blames the request", () => {
    expect(contributionFailure(new StudioRequestError("no such field", 400, null))).toEqual({ phase: "refused", reason: "no such field" });
    expect(contributionFailure(new StudioRequestError("too many", 499, null)).phase).toBe("refused");
    expect(contributionFailure(new StudioRequestError("Internal error", 500, null))).toEqual({ phase: "unconfirmed", reason: "Internal error" });
    expect(contributionFailure(new TypeError("Failed to fetch"))).toEqual({ phase: "unconfirmed", reason: "Failed to fetch" });
  });
});

describe("Measurement", () => {
  it("draws the fastest backend over the whole width, and says when the backends disagree", () => {
    const agreed = renderToStaticMarkup(<Measurement result={submission} />);
    expect(agreed).toContain("width:100%;height:100%");
    expect(agreed).toContain("Test CPU · Linux 6 · all bit-exact");
    const parity = { ...submission.parity, bit_exact_all: false };
    expect(renderToStaticMarkup(<Measurement result={{ ...submission, parity }} />)).toContain("⚠ parity differs");
    const backends = submission.backends.map((backend) => ({ ...backend, speedup_over_python: 0.5 }));
    expect(renderToStaticMarkup(<Measurement result={{ ...submission, backends }} />)).toContain("width:50%;height:100%");
  });
});
