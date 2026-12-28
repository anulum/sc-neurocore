// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the order and look of a model's backends

import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { ModelBackendSupport } from "../api/client";
import BackendMatrix, { orderedBackends } from "./BackendMatrix";

const b = (name: string, status: string, parity: string): ModelBackendSupport =>
  ({ name, status, parity });

describe("orderedBackends", () => {
  it("keeps only implemented backends, Python reference first", () => {
    const result = orderedBackends([
      b("mojo", "implemented", "ulp-bounded"),
      b("rust", "planned", "exact"),
      b("python", "implemented", "exact"),
      b("julia", "implemented", "exact"),
    ]);
    expect(result.map((x) => x.name)).toEqual(["python", "julia", "mojo"]);
  });

  it("puts a lane this page does not know behind those it does, and a parity it does not know in plain colours", () => {
    const later = [b("zig", "implemented", "bit-true"), b("mojo", "implemented", "exact"), b("python", "implemented", "exact")];
    expect(orderedBackends(later).map(({ name }) => name)).toEqual(["python", "mojo", "zig"]);
    const html = renderToStaticMarkup(<BackendMatrix backends={later} />);
    expect(html).toContain('title="zig: bit-true parity vs the Python reference" style="font-size:var(--fs-meta);padding:1px 5px;'
      + 'border-radius:3px;font-family:var(--font-mono);background:var(--bg-tertiary);border:1px solid var(--border);');
    expect(html).toContain('<span style="color:var(--text-muted);margin-left:4px">bit-true</span>');
  });

  it("returns a single backend for Python-only models", () => {
    const result = orderedBackends([b("python", "implemented", "exact")]);
    expect(result.map((x) => x.name)).toEqual(["python"]);
  });
});
