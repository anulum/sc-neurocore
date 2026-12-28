// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Implemented backends of a model and their parity

import type { ModelBackendSupport } from "../api/client";

const PARITY_COLOR: Record<string, string> = {
  exact: "var(--success)",
  "ulp-bounded": "var(--accent)",
  approximate: "var(--warning)",
  "n/a": "var(--text-muted)",
};

/** Every lane a model descriptor can declare: the reference (python) first, then the accelerated tiers. */
const ORDER = ["python", "rust", "rust_safety", "julia", "go", "mojo"];

/** The name older descriptors have for the lane that is called `rust` today, the production engine's binding. */
const EARLIER_RUST = "rust_engine";

/**
 * Order the implemented backends so the ones a reader cares about come first.
 *
 * @param backends - The backends as the server listed them.
 * @returns The implemented ones under their names of today, ordered. A lane this page does not know comes last.
 */
export function orderedBackends(backends: ModelBackendSupport[]): ModelBackendSupport[] {
  const place = ({ name }: ModelBackendSupport) => ORDER.includes(name) ? ORDER.indexOf(name) : ORDER.length;
  return backends
    .filter((b) => b.status === "implemented")
    .map((b) => b.name === EARLIER_RUST ? { ...b, name: "rust" } : b)
    .sort((a, b) => place(a) - place(b));
}

/**
 * Say how closely one backend matches the reference.
 *
 * @param backend - The backend, under its name of today.
 * @returns The sentence shown to the pointer.
 */
function paritySentence({ name, parity }: ModelBackendSupport): string {
  if (name === "python") return "python: the reference the other backends are compared with";
  return parity === "n/a"
    ? `${name}: no parity with the Python reference is claimed`
    : `${name}: ${parity} parity vs the Python reference`;
}

/**
 * Which backends implement a model, and how closely each matches.
 *
 * @param props - The model's backend support.
 * @returns The matrix.
 */
export default function BackendMatrix({ backends }: { backends: ModelBackendSupport[] }) {
  const impl = orderedBackends(backends);
  if (impl.length < 2) return null;
  return (
    <div className="panel-section">
      <div className="panel-header">Compute backends ({impl.length})</div>
      <div style={{ display: "flex", gap: 4, flexWrap: "wrap", padding: "2px 0" }}>
        {impl.map((b) => (
          <span
            key={b.name}
            title={paritySentence(b)}
            style={{
              fontSize: "var(--fs-meta)", padding: "1px 5px", borderRadius: 3,
              fontFamily: "var(--font-mono)",
              background: "var(--bg-tertiary)",
              border: `1px solid ${PARITY_COLOR[b.parity] ?? "var(--border)"}`,
              color: "var(--text-secondary)",
            }}
          >
            {b.name}
            <span style={{ color: PARITY_COLOR[b.parity] ?? "var(--text-muted)", marginLeft: 4 }}>
              {b.name === "python" ? "ref" : b.parity}
            </span>
          </span>
        ))}
      </div>
    </div>
  );
}
