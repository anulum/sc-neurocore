// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the learnable delays panel: backends, parity and benchmark

import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { DclsBackendStatus, DclsBenchmark } from "../api/client";
import { backendColor, backendLabel, KernelParity, RecordedBenchmark } from "./DclsPanel";

const status = (o: Partial<DclsBackendStatus>): DclsBackendStatus =>
  ({ backend: "x", available: true, live: true, ...o });

describe("DclsPanel backend display", () => {
  it("labels a live bit-exact backend", () => {
    const b = status({ bit_exact: true });
    expect(backendLabel(b)).toBe("bit-exact");
    expect(backendColor(b)).toBe("var(--success)");
  });

  it("flags a live divergent backend as a warning", () => {
    const b = status({ bit_exact: false });
    expect(backendLabel(b)).toBe("DIVERGES");
    expect(backendColor(b)).toBe("var(--warning)");
  });

  it("marks a declared-but-not-run backend as verified offline", () => {
    const b = status({ live: false });
    expect(backendLabel(b)).toBe("offline ✓");
    expect(backendColor(b)).toBe("var(--accent)");
  });

  it("shows an unavailable backend muted", () => {
    const b = status({ available: false });
    expect(backendLabel(b)).toBe("—");
    expect(backendColor(b)).toBe("var(--text-muted)");
  });
});

describe("KernelParity", () => {
  const forward = {
    reference_output_q88: 664, reference_output: 2.59375, active_tap_count: 12, max_gate_q88: 256, overflow: false, bit_exact: true,
  };

  it("marks a kernel on which every backend agrees, and gives the outputs of those that ran", () => {
    const html = renderToStaticMarkup(<KernelParity forward={{ ...forward, backends: [
      status({ backend: "rust", bit_exact: true, output: 2.5 }),
      status({ backend: "julia", live: false, output: 3.5 }),
      status({ backend: "go", available: false, output: 4.5 }),
    ] }} />);
    expect(html).toContain("border:1px solid var(--success)");
    expect(html).toContain("output = 2.594 (664 Q8.8) · 12 active taps</div>");
    expect(html).toContain("2.500");
    expect(html).not.toContain("3.500");
    expect(html).not.toContain("4.500");
  });

  it("does not mark one on which they disagree, and says when the sum ran over", () => {
    const html = renderToStaticMarkup(
      <KernelParity forward={{ ...forward, overflow: true, bit_exact: false, backends: [status({ bit_exact: false })] }} />);
    expect(html).not.toContain("var(--success)");
    expect(html).toContain(" · overflow");
    expect(html).toContain("DIVERGES");
  });
});

describe("RecordedBenchmark", () => {
  const benchmark: DclsBenchmark = {
    date_utc: "2026-06-20T21:18:56Z", cpu: "Test CPU", isolation_mode: "none", hardware_measurement_claimed: false,
    workload: { n_channels: 64, n_taps: 8, elements: 512, spike_density: 0.5 },
    backends: [
      { backend: "rust", median_call_ms: 1, channels_per_s: 1, speedup_over_python: 80 },
      { backend: "zig", median_call_ms: 2, channels_per_s: 1, speedup_over_python: 40 },
    ],
  };

  it("measures every bar against the first, and says that it is no silicon", () => {
    const html = renderToStaticMarkup(<RecordedBenchmark benchmark={benchmark} />);
    expect(html).toContain("width:100%;height:100%;background:#dea584");
    expect(html).toContain("width:50%;height:100%;background:var(--accent)");
    expect(html).toContain("Test CPU · none · software measurement, not silicon · 2026-06-20");
  });

  it("draws a record without a usable first figure, and names silicon where it was measured", () => {
    const backends = benchmark.backends.map((backend) => ({ ...backend, speedup_over_python: 0 }));
    const html = renderToStaticMarkup(
      <RecordedBenchmark benchmark={{ ...benchmark, backends, hardware_measurement_claimed: true }} />);
    expect(html).toContain("width:0%;height:100%");
    expect(html).not.toContain("NaN");
    expect(html).toContain(" · silicon · ");
    expect(renderToStaticMarkup(<RecordedBenchmark benchmark={{ ...benchmark, backends: [] }} />)).toContain("recorded 64 channels");
  });
});
